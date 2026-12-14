"""Pipeline runner with stages.

Stages (DAG):
  prep    --> download data, detect hidden categoricals, save stats
  gbt     --> train GBT baselines (CatBoost / XGBoost / LightGBM)
  mlp     --> train MLP variants (baseline, emb_explicit, emb_all, PLR)
  noise   --> train GBT on noisy data (Gaussian noise on hidden cats)
  combine --> merge stage results, compute gaps & significance
  all     --> run all stages sequentially

  prep ──> gbt   ──┐
       ├─> mlp   ──┼─> combine ──> (analysis.py)
       └─> noise ──┘

Usage:
    python run.py --stage prep
    python run.py --stage gbt --hpo-iters 20
    python run.py --stage mlp --no-plr
    python run.py --stage noise
    python run.py --stage combine
    python run.py                                  # all stages
    python run.py --datasets covertype adult        # subset of datasets
"""
import argparse, json, os, time
import numpy as np
import torch

from config import (
    DATASETS,
    GBT_MODELS,
    PLR_PARAMS,
    N_FOLDS,
    DEFAULT_THRESHOLD,
    DEFAULT_NOISE_SCALE,
    GAP_ATOL,
    GAP_RTOL,
    MLP_ARCHITECTURES,
    DL_MODELS,
)
from synthetic import get_synthetic_datasets, load_synthetic
from data import (
    load_dataset,
    load_pmlb_dataset,
    dataset_stats,
    kfold_splits,
    prepare_all_numeric,
    prepare_catboost,
    prepare_emb_data,
    prepare_emb_explicit_only,
    add_noise,
)
from models import (
    MLP, ResNet, FTTransformer, TabNet, EmbeddingWrapper,
    MLPWithEmbeddings,
    MLPPLR,
    train_model,
    predict_model,
    evaluate, evaluate_primary,
    get_device,
)
from gbt import train_eval_gbt, train_gbt_with_importance


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def _all_datasets(args):
    """Merge real DATASETS + synthetic, filtered by --datasets."""
    all_ds = dict(DATASETS)
    all_ds.update(get_synthetic_datasets())
    if args.datasets != list(DATASETS):
        # User specified explicit list — filter
        return {k: v for k, v in all_ds.items() if k in args.datasets}
    return all_ds


def _load_any(ds_name, cfg):
    """Load dataset — OpenML, PMLB, or synthetic."""
    if cfg.get('synthetic'):
        return load_synthetic(cfg)
    if cfg.get('pmlb_name'):
        return load_pmlb_dataset(cfg['pmlb_name'], cfg['task'])
    return load_dataset(cfg['openml_id'], cfg['task'])


def _cached(path):
    """Check if result file already exists (skip recomputation)."""
    return os.path.exists(path)


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _save(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2, cls=_NumpyEncoder)


def _load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Multi-metric evaluation helper
# ---------------------------------------------------------------------------

def _eval_all(preds, y_true, task, prefix):
    """Evaluate and return dict with prefixed metric keys.

    E.g. prefix='mlp' -> {'mlp': 0.85, 'mlp_roc_auc': 0.91} for binary.
    Primary metric (accuracy/rmse) goes under prefix key.
    """
    metrics = evaluate(preds, y_true, task)
    result = {}
    if task == 'regression':
        result[prefix] = metrics['rmse']
    else:
        result[prefix] = metrics['accuracy']
        for k, v in metrics.items():
            if k != 'accuracy':
                result[f'{prefix}_{k}'] = v
    return result


# ---------------------------------------------------------------------------
# MLP training helpers
# ---------------------------------------------------------------------------

def _train_eval_mlp(X_tr, y_tr, X_te, y_te, task, n_classes, seed):
    d_out = n_classes if task != 'regression' else 1
    model = MLP(X_tr.shape[1], d_out)
    model = train_model(model, [X_tr], y_tr, task, seed)
    return evaluate(predict_model(model, [X_te]), y_te, task)


def _train_eval_mlp_emb(X_tr_c, X_tr_cat, y_tr, X_te_c, X_te_cat, y_te,
                         task, n_classes, cardinalities, seed):
    d_out = n_classes if task != 'regression' else 1
    model = MLPWithEmbeddings(X_tr_c.shape[1], cardinalities, d_out)
    model = train_model(model, [X_tr_c, X_tr_cat], y_tr, task, seed)
    return evaluate(predict_model(model, [X_te_c, X_te_cat]), y_te, task)


def _train_eval_mlp_plr(X_tr, y_tr, X_te, y_te, task, n_classes, seed):
    import warnings
    warnings.filterwarnings('ignore', module='rtdl_num_embeddings')
    from rtdl_num_embeddings import compute_bins
    d_out = n_classes if task != 'regression' else 1
    # Drop columns that became constant in this fold's train split
    col_std = X_tr.std(axis=0)
    keep = col_std > 0
    if not keep.all():
        X_tr = X_tr[:, keep]
        X_te = X_te[:, keep]
    bins = compute_bins(torch.tensor(X_tr), n_bins=PLR_PARAMS['n_bins'])
    model = MLPPLR(X_tr.shape[1], d_out, bins)
    model = train_model(model, [X_tr], y_tr, task, seed)
    return evaluate(predict_model(model, [X_te]), y_te, task)


# ---------------------------------------------------------------------------
# MLP HPO (optuna)
# ---------------------------------------------------------------------------

def _mlp_hpo(train_fn, X_parts_tr, y_tr, X_parts_te, y_te,
             task, n_classes, seed, hpo_iters):
    """Tune MLP hyperparams (lr, dropout, hidden) via optuna, then eval on test.

    train_fn: callable(model, X_parts, y, task, seed) -> trained model
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    from sklearn.model_selection import train_test_split
    n = len(y_tr)
    n_val = min(5000, max(100, int(n * 0.2)))
    idx = np.arange(n)
    try:
        ti, vi = train_test_split(idx, test_size=n_val, random_state=seed, stratify=y_tr)
    except ValueError:
        ti, vi = train_test_split(idx, test_size=n_val, random_state=seed)

    Xp_t = [x[ti] for x in X_parts_tr]
    Xp_v = [x[vi] for x in X_parts_tr]
    y_t, y_v = y_tr[ti], y_tr[vi]

    higher_is_better = task != 'regression'
    d_out = n_classes if task != 'regression' else 1

    def objective(trial):
        lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
        dropout = trial.suggest_float('dropout', 0.0, 0.3)
        n_layers = trial.suggest_int('n_layers', 2, 4)
        hidden_size = trial.suggest_categorical('hidden_size', [128, 256, 512])
        hidden = [hidden_size] * n_layers

        d_in = Xp_t[0].shape[1]
        if len(Xp_t) > 1:
            # Embedding model — need cardinalities, stored in closure
            return float('nan')  # skip HPO for emb models for now

        model = _build_trunk_model(d_in, d_out, hidden, dropout)
        from models import train_model as _tm
        model = _tm(model, Xp_t, y_t, task, seed, lr=lr)
        preds = predict_model(model, Xp_v)
        return evaluate(preds, y_v, task)

    direction = 'maximize' if higher_is_better else 'minimize'
    study = optuna.create_study(direction=direction)
    study.optimize(objective, n_trials=hpo_iters, show_progress_bar=False)

    # Retrain with best params on full train, eval on test
    bp = study.best_params
    hidden = [bp['hidden_size']] * bp['n_layers']
    d_in = X_parts_tr[0].shape[1]
    model = _build_trunk_model(d_in, d_out, hidden, bp['dropout'])
    from models import train_model as _tm
    model = _tm(model, X_parts_tr, y_tr, task, seed, lr=bp['lr'])
    return evaluate(predict_model(model, X_parts_te), y_te, task)


def _build_trunk_model(d_in, d_out, hidden, dropout):
    """Build MLP with given hyperparams."""
    return MLP(d_in, d_out, hidden=hidden, dropout=dropout)


# ---------------------------------------------------------------------------
# Gap computation & significance
# ---------------------------------------------------------------------------

def compute_gap(metric_a, metric_b, task):
    """How much better model A is than B (positive = A wins)."""
    if task == 'regression':
        return metric_b - metric_a
    return metric_a - metric_b


def is_significant(value, reference, atol=GAP_ATOL, rtol=GAP_RTOL):
    """Check if |value| > atol + rtol * |reference|."""
    return abs(value) > atol + rtol * abs(reference)


def paired_ttest(values, alpha=0.05):
    """One-sample t-test: is mean(values) significantly != 0?

    Returns (p_value, significant_bool).
    """
    from scipy import stats
    values = [v for v in values if v is not None and np.isfinite(v)]
    if len(values) < 2:
        return 1.0, False
    t_stat, p_val = stats.ttest_1samp(values, 0.0)
    return float(p_val), p_val < alpha


# ===================================================================
# STAGE: prep
# ===================================================================

def stage_prep(args):
    """Download data, detect hidden categoricals, save stats."""
    out = os.path.join(args.output_dir, f't{args.threshold}', 'prep')
    print('=== Stage: prep ===')

    for ds in args.datasets:
        cfg = args._all_configs.get(ds)
        if not cfg:
            print(f'    SKIP (unknown dataset {ds})')
            continue
        print(f'  {ds} ...', end=' ', flush=True)
        try:
            X, _, nc, col_info = _load_any(ds, cfg)
        except Exception as e:
            print(f'SKIP ({e})')
            continue

        stats = dataset_stats(X, col_info, args.threshold)

        # Per-column nunique for numeric columns
        nuniques = {}
        for col in col_info['numeric']:
            nuniques[col] = int(X[col].nunique())

        info = {
            'dataset': ds,
            'task': cfg['task'],
            'n_classes': int(nc),
            'source': cfg.get('pmlb_name') or cfg.get('openml_id') or 'synthetic',
            'n_rows': len(X),
            'frac_hidden_cat': stats['frac_hidden_cat'],
            'n_hidden_cat': stats['n_hidden_cat'],
            'n_continuous': stats['n_continuous'],
            'n_explicit_cat': stats['n_explicit_cat'],
            'n_total': stats['n_total'],
            'hidden_cat_cols': stats['hidden_cat_cols'],
            'continuous_cols': stats['continuous_cols'],
            'explicit_cat_cols': stats['explicit_cat_cols'],
            'nuniques': nuniques,
        }
        _save(info, os.path.join(out, f'{ds}.json'))
        n_const = sum(1 for v in nuniques.values() if v <= 1)
        const_note = f'  ({n_const} constant dropped)' if n_const else ''
        print(f'hidden-cat: {stats["n_hidden_cat"]}/{stats["n_total"]} '
              f'({stats["frac_hidden_cat"]:.2%}){const_note}')

        # Print nunique distribution for numeric columns (skip constants)
        hc = set(stats['hidden_cat_cols'])
        sorted_cols = sorted(
            ((c, v) for c, v in nuniques.items() if v > 1),
            key=lambda kv: kv[1])
        parts = []
        for col, nu in sorted_cols:
            marker = '*' if col in hc else ' '
            parts.append(f'{col}={nu}{marker}')
        print(f'    nuniques: {", ".join(parts)}')


# ===================================================================
# STAGE: gbt
# ===================================================================

def stage_gbt(args):
    """Train GBT baselines for all datasets / folds."""
    base = os.path.join(args.output_dir, f't{args.threshold}')
    out = os.path.join(base, 'gbt')
    print(f'\n=== Stage: gbt  |  models: {args.gbt}  |  HPO: {args.hpo_iters} ===')

    for ds in args.datasets:
        cfg = args._all_configs.get(ds)
        if not cfg:
            print(f'    SKIP (unknown dataset {ds})')
            continue
        result_path = os.path.join(out, f'{ds}.json')
        if _cached(result_path):
            print(f'  {ds} ... cached')
            continue
        print(f'\n  {ds}')
        try:
            X, y, nc, col_info = _load_any(ds, cfg)
        except Exception as e:
            print(f'    SKIP ({e})')
            continue

        fold_results = []
        for fold_idx, (X_tr, X_te, y_tr, y_te) in enumerate(
            kfold_splits(X, y, cfg['task'], args.folds)
        ):
            X_tr_cb, X_te_cb, _ = prepare_catboost(X_tr, X_te, col_info)
            print(f'    fold {fold_idx} ...', end=' ', flush=True)
            t0 = time.time()

            fr = {}
            try:
                for g in args.gbt:
                    fr[g] = train_eval_gbt(
                        g, X_tr_cb, y_tr, X_te_cb, y_te,
                        cfg['task'], nc, fold_idx, hpo_iters=args.hpo_iters)
            except (ValueError, Exception) as e:
                print(f'ERROR ({e})')
                continue

            dt = time.time() - t0
            scores = '  '.join(f'{g}={fr[g]:.4f}' for g in args.gbt)
            print(f'{dt:.0f}s | {scores}')
            fold_results.append(fr)

        if fold_results:
            _save(fold_results, os.path.join(out, f'{ds}.json'))


# ===================================================================
# STAGE: mlp
# ===================================================================

def stage_mlp(args):
    """Train MLP variants for all datasets / folds / architectures."""
    base = os.path.join(args.output_dir, f't{args.threshold}')
    archs = args.mlp_arch if hasattr(args, 'mlp_arch') else ['base']

    skip_plr = args.no_plr
    if not skip_plr:
        try:
            import rtdl_num_embeddings  # noqa: F401
        except ImportError:
            print('  WARNING: rtdl_num_embeddings not installed, skipping PLR')
            skip_plr = True

    for arch_name in archs:
        arch_cfg = MLP_ARCHITECTURES[arch_name]
        out = os.path.join(base, 'mlp' if arch_name == 'base' else f'mlp_{arch_name}')
        print(f'\n=== Stage: mlp ({arch_name}: {arch_cfg["hidden"]})  |  PLR: {not skip_plr} ===')

        for ds in args.datasets:
            cfg = args._all_configs.get(ds)
            if not cfg:
                print(f'    SKIP (unknown dataset {ds})')
                continue
            result_path = os.path.join(out, f'{ds}.json')
            if _cached(result_path):
                print(f'  {ds} ... cached')
                continue
            print(f'\n  {ds}')
            try:
                X, y, nc, col_info = _load_any(ds, cfg)
            except Exception as e:
                print(f'    SKIP ({e})')
                continue

            stats = dataset_stats(X, col_info, args.threshold)
            fold_results = []

            for fold_idx, (X_tr, X_te, y_tr, y_te) in enumerate(
                kfold_splits(X, y, cfg['task'], args.folds)
            ):
                print(f'    fold {fold_idx} ...', end=' ', flush=True)
                t0 = time.time()
                fr = {}
                d_out = nc if cfg['task'] != 'regression' else 1
                h, dr = arch_cfg['hidden'], arch_cfg['dropout']

                # MLP baseline (all numeric)
                X_tr_num, X_te_num = prepare_all_numeric(X_tr, X_te, col_info)
                if args.mlp_hpo_iters > 0:
                    fr['mlp'] = _mlp_hpo(
                        None, [X_tr_num], y_tr, [X_te_num], y_te,
                        cfg['task'], nc, fold_idx, args.mlp_hpo_iters)
                else:
                    model = MLP(X_tr_num.shape[1], d_out, hidden=h, dropout=dr)
                    model = train_model(model, [X_tr_num], y_tr, cfg['task'], fold_idx)
                    fr.update(_eval_all(predict_model(model, [X_te_num]), y_te, cfg['task'], 'mlp'))

                # MLP + emb(explicit only)
                if stats['explicit_cat_cols']:
                    X_tr_c, X_te_c, X_tr_cat, X_te_cat, cards = \
                        prepare_emb_explicit_only(X_tr, X_te, stats)
                    model = MLPWithEmbeddings(X_tr_c.shape[1], cards, d_out, hidden=h, dropout=dr)
                    model = train_model(model, [X_tr_c, X_tr_cat], y_tr, cfg['task'], fold_idx)
                    fr.update(_eval_all(predict_model(model, [X_te_c, X_te_cat]), y_te, cfg['task'], 'mlp_emb_explicit'))

                # MLP + emb(all cats)
                all_cats = stats['hidden_cat_cols'] + stats['explicit_cat_cols']
                if all_cats:
                    X_tr_c, X_te_c, X_tr_cat, X_te_cat, cards = \
                        prepare_emb_data(X_tr, X_te, stats)
                    model = MLPWithEmbeddings(X_tr_c.shape[1], cards, d_out, hidden=h, dropout=dr)
                    model = train_model(model, [X_tr_c, X_tr_cat], y_tr, cfg['task'], fold_idx)
                    fr.update(_eval_all(predict_model(model, [X_te_c, X_te_cat]), y_te, cfg['task'], 'mlp_emb'))

                    # MLP + emb(all cats) with param-matched trunk
                    # Reduce hidden size to compensate for embedding parameters
                    from config import emb_dim
                    total_emb_params = sum(c * emb_dim(c) for c in cards)
                    base_trunk_params = sum(p.numel() for p in MLP(X_tr_num.shape[1], d_out, hidden=h, dropout=dr).parameters())
                    # Shrink trunk by ratio
                    ratio = max(0.3, 1.0 - total_emb_params / max(base_trunk_params, 1))
                    h_matched = [max(32, int(s * ratio)) for s in h]
                    model_m = MLPWithEmbeddings(X_tr_c.shape[1], cards, d_out,
                                                hidden=h_matched, dropout=dr)
                    model_m = train_model(model_m, [X_tr_c, X_tr_cat], y_tr, cfg['task'], fold_idx)
                    fr['mlp_emb_matched'] = evaluate(
                        predict_model(model_m, [X_te_c, X_te_cat]), y_te, cfg['task'])

                # MLP + PLR (only for base arch)
                if not skip_plr and arch_name == 'base':
                    fr['mlp_plr'] = _train_eval_mlp_plr(
                        X_tr_num, y_tr, X_te_num, y_te, cfg['task'], nc, fold_idx)

                dt = time.time() - t0
                parts = [f'mlp={fr["mlp"]:.4f}']
                if 'mlp_emb_explicit' in fr:
                    parts.append(f'emb_expl={fr["mlp_emb_explicit"]:.4f}')
                if 'mlp_emb' in fr:
                    parts.append(f'emb_all={fr["mlp_emb"]:.4f}')
                if 'mlp_plr' in fr:
                    parts.append(f'plr={fr["mlp_plr"]:.4f}')
                print(f'{dt:.0f}s | {"  ".join(parts)}')
                fold_results.append(fr)

            if fold_results:
                _save(fold_results, os.path.join(out, f'{ds}.json'))


# ===================================================================
# STAGE: dl (ResNet, FT-Transformer, TabNet)
# ===================================================================

class _PLRWrapper(torch.nn.Module):
    """PLR front-end + any backbone model."""
    def __init__(self, d_in, bins, d_emb, backbone):
        super().__init__()
        from rtdl_num_embeddings import PiecewiseLinearEmbeddings
        self.plr = PiecewiseLinearEmbeddings(bins, d_emb, activation=True)
        self.backbone = backbone

    def forward(self, x):
        return self.backbone(self.plr(x).flatten(1))


_DL_BUILDERS = {
    'resnet': lambda d_in, d_out, cfg: ResNet(
        d_in, d_out, d_hidden=cfg.get('d_hidden', 256),
        n_blocks=cfg.get('n_blocks', 3), dropout=cfg.get('dropout', 0.1)),
    'ft_transformer': lambda d_in, d_out, cfg: FTTransformer(
        d_in, d_out, d_token=cfg.get('d_token', 64),
        n_heads=cfg.get('n_heads', 4), n_layers=cfg.get('n_layers', 3),
        dropout=cfg.get('dropout', 0.1)),
    'tabnet': lambda d_in, d_out, cfg: TabNet(
        d_in, d_out, d_hidden=cfg.get('d_hidden', 128),
        n_steps=cfg.get('n_steps', 3), dropout=cfg.get('dropout', 0.1)),
}


def stage_dl(args):
    """Train non-MLP DL models (ResNet, FT-Transformer, TabNet) +/- embeddings."""
    base = os.path.join(args.output_dir, f't{args.threshold}')
    dl_models = args.dl_models if hasattr(args, 'dl_models') else ['resnet', 'ft_transformer', 'tabnet']

    for model_name in dl_models:
        model_cfg = DL_MODELS[model_name]
        builder = _DL_BUILDERS[model_name]
        out = os.path.join(base, f'dl_{model_name}')
        print(f'\n=== Stage: dl ({model_name}) ===')

        for ds in args.datasets:
            cfg = args._all_configs.get(ds)
            if not cfg:
                continue
            result_path = os.path.join(out, f'{ds}.json')
            if _cached(result_path):
                print(f'  {ds} ... cached')
                continue
            print(f'\n  {ds}')
            try:
                X, y, nc, col_info = _load_any(ds, cfg)
            except Exception as e:
                print(f'    SKIP ({e})')
                continue

            stats = dataset_stats(X, col_info, args.threshold)
            fold_results = []

            for fold_idx, (X_tr, X_te, y_tr, y_te) in enumerate(
                kfold_splits(X, y, cfg['task'], args.folds)
            ):
                print(f'    fold {fold_idx} ...', end=' ', flush=True)
                t0 = time.time()
                fr = {}
                d_out = nc if cfg['task'] != 'regression' else 1

                try:
                    # Baseline (all numeric)
                    X_tr_num, X_te_num = prepare_all_numeric(X_tr, X_te, col_info)
                    model = builder(X_tr_num.shape[1], d_out, model_cfg)
                    model = train_model(model, [X_tr_num], y_tr, cfg['task'], fold_idx)
                    fr[model_name] = evaluate(predict_model(model, [X_te_num]), y_te, cfg['task'])

                    # + emb(all cats) — same DL architecture but with embedding input
                    all_cats = stats['hidden_cat_cols'] + stats['explicit_cat_cols']
                    if all_cats:
                        X_tr_c, X_te_c, X_tr_cat, X_te_cat, cards = \
                            prepare_emb_data(X_tr, X_te, stats)
                        emb_model = EmbeddingWrapper(X_tr_c.shape[1], cards, builder, d_out, model_cfg)
                        emb_model = train_model(emb_model, [X_tr_c, X_tr_cat], y_tr, cfg['task'], fold_idx)
                        fr[f'{model_name}_emb'] = evaluate(
                            predict_model(emb_model, [X_te_c, X_te_cat]), y_te, cfg['task'])

                    # + PLR — piecewise-linear embeddings for all numeric
                    if not args.no_plr:
                        import warnings
                        warnings.filterwarnings('ignore', module='rtdl_num_embeddings')
                        from rtdl_num_embeddings import compute_bins
                        X_plr_tr, X_plr_te = X_tr_num.copy(), X_te_num.copy()
                        col_std = X_plr_tr.std(axis=0)
                        keep = col_std > 0
                        if not keep.all():
                            X_plr_tr, X_plr_te = X_plr_tr[:, keep], X_plr_te[:, keep]
                        bins = compute_bins(torch.tensor(X_plr_tr), n_bins=PLR_PARAMS['n_bins'])
                        d_emb = PLR_PARAMS['d_embedding']
                        plr_model = builder(X_plr_tr.shape[1] * d_emb, d_out, model_cfg)
                        # Wrap with PLR front-end
                        plr_wrapped = _PLRWrapper(X_plr_tr.shape[1], bins, d_emb, plr_model)
                        plr_wrapped = train_model(plr_wrapped, [X_plr_tr], y_tr, cfg['task'], fold_idx)
                        fr[f'{model_name}_plr'] = evaluate(
                            predict_model(plr_wrapped, [X_plr_te]), y_te, cfg['task'])

                except Exception as e:
                    print(f'ERROR ({e})')
                    continue

                dt = time.time() - t0
                parts = [f'{model_name}={fr[model_name]:.4f}']
                if f'{model_name}_emb' in fr:
                    parts.append(f'emb={fr[f"{model_name}_emb"]:.4f}')
                if f'{model_name}_plr' in fr:
                    parts.append(f'plr={fr[f"{model_name}_plr"]:.4f}')
                print(f'{dt:.0f}s | {"  ".join(parts)}')
                fold_results.append(fr)

            if fold_results:
                _save(fold_results, os.path.join(out, f'{ds}.json'))


# ===================================================================
# STAGE: noise
# ===================================================================

def stage_noise(args):
    """Train GBT on noisy data (Gaussian noise on hidden-cat columns)."""
    base = os.path.join(args.output_dir, f't{args.threshold}')
    out = os.path.join(base, 'noise')
    print(f'\n=== Stage: noise  |  scale: {args.noise_scale} ===')

    for ds in args.datasets:
        cfg = args._all_configs.get(ds)
        if not cfg:
            print(f'    SKIP (unknown dataset {ds})')
            continue
        result_path = os.path.join(out, f'{ds}.json')
        if _cached(result_path):
            print(f'  {ds} ... cached')
            continue
        print(f'\n  {ds}')
        try:
            X, y, nc, col_info = _load_any(ds, cfg)
        except Exception as e:
            print(f'    SKIP ({e})')
            continue

        stats = dataset_stats(X, col_info, args.threshold)
        if not stats['hidden_cat_cols']:
            print(f'    no hidden categoricals, skipping')
            _save([], os.path.join(out, f'{ds}.json'))
            continue

        fold_results = []
        for fold_idx, (X_tr, X_te, y_tr, y_te) in enumerate(
            kfold_splits(X, y, cfg['task'], args.folds)
        ):
            X_tr_cb, X_te_cb, all_cols = prepare_catboost(X_tr, X_te, col_info)
            hidden_idx = [all_cols.index(c) for c in stats['hidden_cat_cols']
                          if c in all_cols]

            X_tr_noisy = add_noise(X_tr_cb, hidden_idx, args.noise_scale, fold_idx)
            X_te_noisy = add_noise(X_te_cb, hidden_idx, args.noise_scale, fold_idx + 10000)

            print(f'    fold {fold_idx} ...', end=' ', flush=True)
            t0 = time.time()

            fr = {}
            try:
                for g in args.gbt:
                    # Noise in train+test
                    fr[f'{g}_noisy'] = train_eval_gbt(
                        g, X_tr_noisy, y_tr, X_te_noisy, y_te,
                        cfg['task'], nc, fold_idx, hpo_iters=args.hpo_iters)
                    # Noise only in train, clean test
                    fr[f'{g}_noisy_train'] = train_eval_gbt(
                        g, X_tr_noisy, y_tr, X_te_cb, y_te,
                        cfg['task'], nc, fold_idx, hpo_iters=args.hpo_iters)
            except (ValueError, Exception) as e:
                print(f'ERROR ({e})')
                continue

            dt = time.time() - t0
            scores = '  '.join(f'{g}={fr[f"{g}_noisy"]:.4f}' for g in args.gbt)
            print(f'{dt:.0f}s | {scores}')
            fold_results.append(fr)

        if fold_results:
            _save(fold_results, os.path.join(out, f'{ds}.json'))


# ===================================================================
# STAGE: importance
# ===================================================================

def stage_importance(args):
    """Compute GBT feature importance, split by hidden-cat vs continuous."""
    base = os.path.join(args.output_dir, f't{args.threshold}')
    out = os.path.join(base, 'importance')
    print(f'\n=== Stage: importance  |  model: {args.gbt[0]} ===')

    gbt_name = args.gbt[0]  # use first GBT model for importance

    for ds in args.datasets:
        cfg = args._all_configs.get(ds)
        if not cfg:
            print(f'    SKIP (unknown dataset {ds})')
            continue
        result_path = os.path.join(out, f'{ds}.json')
        if _cached(result_path):
            print(f'  {ds} ... cached')
            continue
        print(f'\n  {ds}')
        try:
            X, y, nc, col_info = _load_any(ds, cfg)
        except Exception as e:
            print(f'    SKIP ({e})')
            continue

        stats = dataset_stats(X, col_info, args.threshold)
        hc_set = set(stats['hidden_cat_cols'])

        fold_results = []
        for fold_idx, (X_tr, X_te, y_tr, y_te) in enumerate(
            kfold_splits(X, y, cfg['task'], args.folds)
        ):
            X_tr_cb, _, all_cols = prepare_catboost(X_tr, X_te, col_info)  # noqa: need X_te for encoding

            print(f'    fold {fold_idx} ...', end=' ', flush=True)
            t0 = time.time()

            try:
                imp = train_gbt_with_importance(
                    gbt_name, X_tr_cb, y_tr, cfg['task'], nc, fold_idx)
            except (ValueError, Exception) as e:
                print(f'ERROR ({e})')
                continue

            # Per-feature importance
            per_feature = {col: float(imp[i]) for i, col in enumerate(all_cols)}

            # Aggregate by group
            imp_hidden_cat = sum(per_feature[c] for c in all_cols if c in hc_set)
            imp_continuous = sum(per_feature[c] for c in all_cols if c not in hc_set
                                and c in set(stats['continuous_cols']))
            imp_explicit_cat = sum(per_feature[c] for c in all_cols if c in
                                  set(stats['explicit_cat_cols']))

            fr = {
                'model': gbt_name,
                'imp_hidden_cat': round(imp_hidden_cat, 6),
                'imp_continuous': round(imp_continuous, 6),
                'imp_explicit_cat': round(imp_explicit_cat, 6),
                'per_feature': per_feature,
            }

            dt = time.time() - t0
            print(f'{dt:.0f}s | hidden_cat={imp_hidden_cat:.3f}  '
                  f'continuous={imp_continuous:.3f}  explicit={imp_explicit_cat:.3f}')
            fold_results.append(fr)

        if fold_results:
            _save(fold_results, os.path.join(out, f'{ds}.json'))


# ===================================================================
# STAGE: combine
# ===================================================================

def stage_combine(args):
    """Merge all stage results, compute gaps & significance."""
    base = os.path.join(args.output_dir, f't{args.threshold}')
    prep_dir = os.path.join(base, 'prep')
    print('\n=== Stage: combine ===')

    if not os.path.exists(prep_dir):
        print('  No prep results found. Run --stage prep first.')
        return

    datasets = sorted(f.replace('.json', '')
                       for f in os.listdir(prep_dir) if f.endswith('.json'))

    all_res = {}
    for ds in datasets:
        prep = _load(os.path.join(prep_dir, f'{ds}.json'))
        gbt = _load(os.path.join(base, 'gbt', f'{ds}.json')) or []
        mlp = _load(os.path.join(base, 'mlp', f'{ds}.json')) or []
        noise = _load(os.path.join(base, 'noise', f'{ds}.json')) or []
        imp = _load(os.path.join(base, 'importance', f'{ds}.json')) or []
        # DL models (ResNet, FT-Transformer, TabNet)
        dl_data = {}
        for dm in ['resnet', 'ft_transformer', 'tabnet']:
            dl_data[dm] = _load(os.path.join(base, f'dl_{dm}', f'{ds}.json')) or []
        task = prep['task']

        all_lens = [len(gbt), len(mlp), len(noise), len(imp)]
        all_lens += [len(v) for v in dl_data.values()]
        n_folds = max(*all_lens, 1)
        if n_folds <= 1 and not gbt and not mlp:
            continue

        runs = []
        for i in range(n_folds):
            r = {
                'task': task,
                'frac_hidden_cat': round(prep['frac_hidden_cat'], 4),
                'n_hidden_cat': prep['n_hidden_cat'],
                'n_total': prep['n_total'],
            }
            if i < len(gbt):
                r.update(gbt[i])
            if i < len(mlp):
                r.update(mlp[i])
            if i < len(noise):
                r.update(noise[i])
            for dm, dm_folds in dl_data.items():
                if i < len(dm_folds):
                    r.update(dm_folds[i])
            if i < len(imp):
                # importance (exclude per_feature detail from combined)
                r['imp_hidden_cat'] = imp[i].get('imp_hidden_cat')
                r['imp_continuous'] = imp[i].get('imp_continuous')
                r['imp_explicit_cat'] = imp[i].get('imp_explicit_cat')

            # Best GBT
            gbt_present = [g for g in GBT_MODELS if g in r]
            if gbt_present:
                if task == 'regression':
                    best = min(gbt_present, key=lambda g: r[g])
                else:
                    best = max(gbt_present, key=lambda g: r[g])
                r['best_gbt'] = best
                r['best_gbt_score'] = r[best]

                # Gaps vs MLP
                if 'mlp' in r:
                    r['gap_base'] = round(
                        compute_gap(r[best], r['mlp'], task), 6)

                    if 'mlp_emb_explicit' in r:
                        r['gap_emb_explicit'] = round(
                            compute_gap(r[best], r['mlp_emb_explicit'], task), 6)

                    if 'mlp_emb' in r:
                        r['gap_emb'] = round(
                            compute_gap(r[best], r['mlp_emb'], task), 6)
                        r['gap_reduction_emb'] = round(
                            r['gap_base'] - r['gap_emb'], 6)
                        r['gap_reduction_emb_sig'] = is_significant(
                            r['gap_reduction_emb'], r['gap_base'])

                        if 'gap_emb_explicit' in r:
                            r['gap_reduction_hidden_only'] = round(
                                r['gap_emb_explicit'] - r['gap_emb'], 6)

                    if 'mlp_plr' in r:
                        r['gap_plr'] = round(
                            compute_gap(r[best], r['mlp_plr'], task), 6)
                        r['gap_reduction_plr'] = round(
                            r['gap_base'] - r['gap_plr'], 6)

                # Noise degradation
                for g in gbt_present:
                    noisy_key = f'{g}_noisy'
                    if noisy_key in r:
                        degrad = round(compute_gap(r[g], r[noisy_key], task), 6)
                        r[f'{g}_noise_degrad'] = degrad
                        r[f'{g}_noise_degrad_sig'] = is_significant(degrad, r[g])
                    # Train-only noise variant
                    noisy_tr_key = f'{g}_noisy_train'
                    if noisy_tr_key in r:
                        degrad_tr = round(compute_gap(r[g], r[noisy_tr_key], task), 6)
                        r[f'{g}_noise_train_degrad'] = degrad_tr

            runs.append(r)

        # Paired t-tests across folds (dataset-level significance)
        red_vals = [r.get('gap_reduction_emb') for r in runs]
        p_red, sig_red = paired_ttest(red_vals)
        for r in runs:
            r['gap_reduction_emb_pval'] = round(p_red, 6)
            r['gap_reduction_emb_sig'] = sig_red

        for g in GBT_MODELS:
            deg_vals = [r.get(f'{g}_noise_degrad') for r in runs]
            p_deg, sig_deg = paired_ttest(deg_vals)
            for r in runs:
                r[f'{g}_noise_degrad_pval'] = round(p_deg, 6)
                r[f'{g}_noise_degrad_sig'] = sig_deg

        all_res[ds] = runs
        print(f'  {ds}: {len(runs)} folds merged')

    _save(all_res, os.path.join(base, 'all.json'))
    print(f'\n  Saved to {base}/all.json')

    # Print summary
    _print_summary(all_res)


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------

def _print_summary(all_res):
    gbt_models = [g for g in GBT_MODELS
                  if any(g in r for runs in all_res.values() for r in runs)]

    metric_cols = gbt_models + ['mlp', 'mlp_emb_explicit', 'mlp_emb', 'mlp_plr']
    gap_cols = ['gap_base', 'gap_emb', 'gap_reduction_emb', 'gap_reduction_hidden_only']
    for g in gbt_models:
        gap_cols.append(f'{g}_noise_degrad')
    gap_cols.append('gap_reduction_plr')
    imp_cols = ['imp_hidden_cat', 'imp_continuous', 'imp_explicit_cat']

    all_cols = metric_cols + gap_cols + imp_cols
    present = [c for c in all_cols
               if any(c in r for runs in all_res.values() for r in runs)]

    print(f'\n{"=" * 160}')
    print('RESULTS  (clf: accuracy  |  reg: RMSE)')
    print('gap = best GBT - MLP;  reduction = gap closed by treatment')
    print(f'{"=" * 160}')
    hdr = f'{"dataset":>15} {"frac_hc":>7}'
    for c in present:
        hdr += f' | {c:>18}'
    print(hdr)
    print('-' * len(hdr))

    for ds, runs in sorted(all_res.items()):
        frac = np.mean([r.get('frac_hidden_cat', 0) for r in runs])
        row = f'{ds:>15} {frac:>7.2f}'
        for c in present:
            vals = [r[c] for r in runs if c in r]
            if vals:
                m, s = np.mean(vals), np.std(vals)
                sig_key = f'{c}_sig'
                sigs = [r.get(sig_key) for r in runs if sig_key in r]
                marker = '*' if sigs and all(sigs) else ''
                row += f' | {m:8.4f}+/-{s:.4f}{marker:1}'
            else:
                row += f' |{"n/a":>19}'
        print(row)
    print()
    print('  * = significant across all folds')


# ===================================================================
# Main
# ===================================================================

STAGES = ['prep', 'gbt', 'mlp', 'dl', 'noise', 'importance', 'combine']


def main():
    ap = argparse.ArgumentParser(description='Hidden-categoricals pipeline')
    ap.add_argument('--stage', choices=STAGES + ['all'], default='all',
                    help='Pipeline stage to run (default: all)')
    _default_datasets = list(DATASETS) + list(get_synthetic_datasets())
    ap.add_argument('--datasets', nargs='+', default=_default_datasets)
    ap.add_argument('--no-synth', action='store_true',
                    help='Exclude synthetic datasets')
    ap.add_argument('--folds', type=int, default=N_FOLDS)
    ap.add_argument('--threshold', type=int, default=DEFAULT_THRESHOLD)
    ap.add_argument('--noise-scale', type=float, default=DEFAULT_NOISE_SCALE)
    ap.add_argument('--gbt', nargs='+', default=GBT_MODELS,
                    choices=GBT_MODELS, help='GBT models to train')
    ap.add_argument('--hpo-iters', type=int, default=0,
                    help='Optuna HPO trials per GBT model (0 = no tuning)')
    ap.add_argument('--mlp-hpo-iters', type=int, default=0,
                    help='Optuna HPO trials for MLP (0 = default params)')
    ap.add_argument('--mlp-arch', nargs='+', default=['base'],
                    choices=list(MLP_ARCHITECTURES),
                    help='MLP architectures to test (default: base)')
    ap.add_argument('--dl-models', nargs='+', default=['resnet', 'ft_transformer', 'tabnet'],
                    choices=list(_DL_BUILDERS),
                    help='DL models for --stage dl')
    ap.add_argument('--no-plr', action='store_true')
    ap.add_argument('--output-dir', default='results')
    args = ap.parse_args()

    # Build dataset list
    synth_names = set(get_synthetic_datasets())
    if args.no_synth:
        args.datasets = [d for d in args.datasets if d not in synth_names]
    # Build config lookup (real + synthetic)
    args._all_configs = dict(DATASETS)
    args._all_configs.update(get_synthetic_datasets())

    device = get_device()
    print(f'Device: {device}  |  threshold: {args.threshold}  |  folds: {args.folds}'
          f'  |  datasets: {len(args.datasets)}')

    stage_fns = {
        'prep': stage_prep,
        'gbt': stage_gbt,
        'mlp': stage_mlp,
        'dl': stage_dl,
        'noise': stage_noise,
        'importance': stage_importance,
        'combine': stage_combine,
    }

    if args.stage == 'all':
        for name in STAGES:
            stage_fns[name](args)
    else:
        stage_fns[args.stage](args)


if __name__ == '__main__':
    main()
