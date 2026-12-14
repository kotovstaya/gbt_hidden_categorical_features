"""
Minimal self-contained demo of the hidden-categoricals hypothesis.

Tests 3 datasets with 3-fold CV:
  - covertype  (many hidden categoricals -- 44 binary soil/wilderness cols)
  - adult      (some hidden categoricals -- education-num, etc.)
  - miniboone  (all continuous -- no hidden categoricals)

For each dataset:
  1. Detect hidden categoricals (numeric cols with <= 20 unique values)
  2. Baselines:   CatBoost / XGBoost / LightGBM vs MLP (all numeric)
  3. MLP + emb(explicit):  embeddings only for explicit categoricals
  4. MLP + emb(all):       embeddings for hidden + explicit categoricals
  5. GBT + noise: Gaussian noise on hidden-categorical columns

Usage:
    python run_mini.py
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, KFold
import time

# ── Config ──────────────────────────────────────────────────────────────────

DATASETS = {
    'covertype': {'openml_id': 1596, 'task': 'multiclass'},
    'adult':     {'openml_id': 1590, 'task': 'binary'},
    'miniboone': {'openml_id': 41150, 'task': 'binary'},
}

THRESHOLD = 20
NOISE_SCALE = 0.3
N_FOLDS = 3
MAX_TRAIN = 5_000

GAP_ATOL = 0.005
GAP_RTOL = 0.01

MLP_CFG = {
    'hidden': [128, 128],
    'dropout': 0.1,
    'lr': 1e-3,
    'wd': 1e-5,
    'batch': 256,
    'epochs': 100,
    'patience': 15,
}


# ── Device ──────────────────────────────────────────────────────────────────

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


# ── Data ────────────────────────────────────────────────────────────────────

def load_data(openml_id, task):
    data = fetch_openml(data_id=openml_id, as_frame=True, parser='auto')
    X, y = data.data.copy(), data.target.copy()
    mask = y.notna()
    X, y = X[mask].reset_index(drop=True), y[mask].reset_index(drop=True)

    explicit_cat = list(X.select_dtypes(include=['category', 'object']).columns)
    numeric = list(X.select_dtypes(include=[np.number]).columns)
    for col in list(X.columns):
        if col not in explicit_cat and col not in numeric:
            try:
                X[col] = pd.to_numeric(X[col])
                numeric.append(col)
            except (ValueError, TypeError):
                explicit_cat.append(col)

    if task in ('binary', 'multiclass'):
        le = LabelEncoder()
        y = le.fit_transform(y).astype(np.int64)
        n_classes = len(le.classes_)
    else:
        y = pd.to_numeric(y, errors='coerce').values.astype(np.float32)
        n_classes = 1

    return X, y, n_classes, {'explicit_cat': explicit_cat, 'numeric': numeric}


def detect_hidden_cats(X_df, numeric_cols, threshold=THRESHOLD):
    hidden, continuous, cards = [], [], {}
    for col in numeric_cols:
        nu = int(X_df[col].nunique())
        if nu <= threshold:
            hidden.append(col)
            cards[col] = nu
        else:
            continuous.append(col)
    return hidden, continuous, cards


def kfold_splits(X_df, y, task, n_folds=N_FOLDS, seed=0):
    try:
        if task != 'regression':
            kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            splits = list(kf.split(X_df, y))
        else:
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
            splits = list(kf.split(X_df))
    except ValueError:
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = list(kf.split(X_df))

    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        X_tr = X_df.iloc[train_idx].reset_index(drop=True)
        X_te = X_df.iloc[test_idx].reset_index(drop=True)
        y_tr, y_te = y[train_idx].copy(), y[test_idx].copy()

        if len(X_tr) > MAX_TRAIN:
            rng = np.random.RandomState(seed + fold_idx)
            sub = rng.choice(len(X_tr), MAX_TRAIN, replace=False)
            X_tr = X_tr.iloc[sub].reset_index(drop=True)
            y_tr = y_tr[sub].copy()

        yield X_tr, X_te, y_tr, y_te


def ordinal_encode(Xtr, Xte, cat_cols):
    Xtr, Xte = Xtr.copy(), Xte.copy()
    for col in cat_cols:
        combined = pd.concat([Xtr[col], Xte[col]]).astype(str)
        cats = sorted(combined.unique())
        m = {v: i for i, v in enumerate(cats)}
        Xtr[col] = Xtr[col].astype(str).map(m)
        Xte[col] = Xte[col].astype(str).map(m)
    return Xtr, Xte


def to_float(df, cols, medians=None):
    d = df[cols].copy()
    for c in cols:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    if medians is None:
        medians = d.median()
    return d.fillna(medians).values.astype(np.float32), medians


def prep_all_numeric(Xtr, Xte, col_info):
    all_cols = col_info['numeric'] + col_info['explicit_cat']
    Xtr, Xte = ordinal_encode(Xtr, Xte, col_info['explicit_cat'])
    a, med = to_float(Xtr, all_cols)
    b, _ = to_float(Xte, all_cols, med)
    sc = StandardScaler()
    return sc.fit_transform(a).astype(np.float32), sc.transform(b).astype(np.float32)


def prep_catboost(Xtr, Xte, col_info):
    all_cols = col_info['numeric'] + col_info['explicit_cat']
    Xtr, Xte = ordinal_encode(Xtr, Xte, col_info['explicit_cat'])
    a, med = to_float(Xtr, all_cols)
    b, _ = to_float(Xte, all_cols, med)
    return a, b, all_cols


def _prep_emb(Xtr, Xte, cont_cols, cat_cols):
    if cont_cols:
        a, med = to_float(Xtr, cont_cols)
        b, _ = to_float(Xte, cont_cols, med)
        sc = StandardScaler()
        a = sc.fit_transform(a).astype(np.float32)
        b = sc.transform(b).astype(np.float32)
    else:
        a = np.empty((len(Xtr), 0), np.float32)
        b = np.empty((len(Xte), 0), np.float32)

    cards = []
    arrs_tr, arrs_te = [], []
    for col in cat_cols:
        combined = pd.concat([Xtr[col], Xte[col]]).astype(str)
        cats = sorted(combined.unique())
        m = {v: i for i, v in enumerate(cats)}
        arrs_tr.append(Xtr[col].astype(str).map(m).fillna(0).values.astype(np.int64))
        arrs_te.append(Xte[col].astype(str).map(m).fillna(0).values.astype(np.int64))
        cards.append(len(cats))

    if cat_cols:
        c_tr = np.column_stack(arrs_tr)
        c_te = np.column_stack(arrs_te)
    else:
        c_tr = np.empty((len(Xtr), 0), np.int64)
        c_te = np.empty((len(Xte), 0), np.int64)

    return a, b, c_tr, c_te, cards


def prep_emb_explicit(Xtr, Xte, hidden_cats, continuous, explicit_cats):
    return _prep_emb(Xtr, Xte, continuous + hidden_cats, explicit_cats)


def prep_emb_all(Xtr, Xte, hidden_cats, continuous, explicit_cats):
    return _prep_emb(Xtr, Xte, continuous, hidden_cats + explicit_cats)


def add_noise(X, col_idx, scale, seed):
    rng = np.random.RandomState(seed)
    X = X.copy()
    for i in col_idx:
        s = max(float(np.std(X[:, i])), 1e-8)
        X[:, i] += rng.normal(0, scale * s, len(X)).astype(np.float32)
    return X


# ── Models ──────────────────────────────────────────────────────────────────

def emb_dim(card):
    return min(50, max(2, (card + 1) // 2))


def _trunk(d_in, d_out):
    layers = []
    prev = d_in
    for h in MLP_CFG['hidden']:
        layers += [nn.Linear(prev, h), nn.ReLU(),
                   nn.BatchNorm1d(h), nn.Dropout(MLP_CFG['dropout'])]
        prev = h
    layers.append(nn.Linear(prev, d_out))
    return nn.Sequential(*layers)


class MLP(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.net = _trunk(d_in, d_out)
    def forward(self, x):
        return self.net(x)


class MLPEmb(nn.Module):
    def __init__(self, d_cont, cards, d_out):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, emb_dim(c)) for c in cards])
        total = d_cont + sum(emb_dim(c) for c in cards)
        self.net = _trunk(total, d_out)
    def forward(self, x_cont, x_cat):
        parts = []
        if x_cont.shape[1] > 0:
            parts.append(x_cont)
        for i, emb in enumerate(self.embs):
            parts.append(emb(x_cat[:, i]))
        return self.net(torch.cat(parts, 1))


# ── Training ────────────────────────────────────────────────────────────────

def _loss(logits, y, task):
    if task == 'regression':
        return F.mse_loss(logits.squeeze(-1), y)
    return F.cross_entropy(logits, y)


def train_nn(model, X_parts, y, task, seed=0):
    device = get_device()
    model = model.to(device)
    n = len(y)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    nv = min(2000, max(50, int(n * 0.2)))
    vi, ti = idx[:nv], idx[nv:]

    tts = [torch.as_tensor(x[ti], device=device) for x in X_parts]
    tts.append(torch.as_tensor(y[ti], device=device))
    loader = DataLoader(TensorDataset(*tts), batch_size=MLP_CFG['batch'], shuffle=True)

    vxs = [torch.as_tensor(x[vi], device=device) for x in X_parts]
    vy = torch.as_tensor(y[vi], device=device)

    opt = torch.optim.Adam(model.parameters(), lr=MLP_CFG['lr'], weight_decay=MLP_CFG['wd'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, MLP_CFG['epochs'])
    best, bstate, wait = float('inf'), None, 0

    for _ in range(MLP_CFG['epochs']):
        model.train()
        for batch in loader:
            *xs, yb = batch
            opt.zero_grad()
            _loss(model(*xs), yb, task).backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = _loss(model(*vxs), vy, task).item()
        if vl < best:
            best = vl
            bstate = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= MLP_CFG['patience']:
                break

    model.load_state_dict(bstate)
    return model.eval()


@torch.no_grad()
def predict_nn(model, X_parts):
    device = get_device()
    out = []
    n = len(X_parts[0])
    for i in range(0, n, 4096):
        xs = [torch.as_tensor(x[i:i+4096], device=device) for x in X_parts]
        out.append(model(*xs).cpu())
    out = torch.cat(out)
    if out.dim() == 2 and out.shape[1] > 1:
        return F.softmax(out, -1).numpy()
    return out.squeeze(-1).numpy()


def evaluate(preds, y, task):
    if task == 'regression':
        return float(np.sqrt(((preds - y) ** 2).mean()))
    if preds.ndim == 2:
        return float((preds.argmax(1) == y).mean())
    return float(((preds > 0.5).astype(int) == y).mean())


def gap(a, b, task):
    return (b - a) if task == 'regression' else (a - b)


def is_significant(value, reference):
    return abs(value) > GAP_ATOL + GAP_RTOL * abs(reference)


# ── GBT models ──────────────────────────────────────────────────────────────

def _val_split(X, y, seed):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(X))
    nv = min(2000, max(50, int(len(X) * 0.2)))
    vi, ti = idx[:nv], idx[nv:]
    return X[ti], y[ti], X[vi], y[vi]


def train_eval_gbt(model_name, Xtr, ytr, Xte, yte, task, nc, seed=0):
    Xt, yt, Xv, yv = _val_split(Xtr, ytr, seed)
    is_clf = task != 'regression'

    if model_name == 'catboost':
        from catboost import CatBoostClassifier, CatBoostRegressor
        Cls = CatBoostClassifier if is_clf else CatBoostRegressor
        p = {'iterations': 1000, 'learning_rate': 0.05, 'depth': 6,
             'early_stopping_rounds': 30, 'random_seed': seed, 'verbose': 0}
        if is_clf and nc > 2:
            p['loss_function'] = 'MultiClass'
        m = Cls(**p)
        m.fit(Xt, yt, eval_set=(Xv, yv), verbose=0)

    elif model_name == 'xgboost':
        import xgboost as xgb
        p = {'n_estimators': 1000, 'learning_rate': 0.05, 'max_depth': 6,
             'random_state': seed, 'verbosity': 0, 'early_stopping_rounds': 30}
        if task == 'regression':
            m = xgb.XGBRegressor(**p)
        else:
            m = xgb.XGBClassifier(**p)
        m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)

    elif model_name == 'lightgbm':
        import lightgbm as lgb
        p = {'n_estimators': 1000, 'learning_rate': 0.05, 'max_depth': 6,
             'random_state': seed, 'verbose': -1}
        if task == 'regression':
            m = lgb.LGBMRegressor(**p)
        else:
            if nc > 2:
                p['objective'] = 'multiclass'
                p['num_class'] = nc
            m = lgb.LGBMClassifier(**p)
        m.fit(Xt, yt, eval_set=[(Xv, yv)],
              callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)])

    preds = m.predict_proba(Xte) if is_clf else m.predict(Xte)
    return evaluate(preds, yte, task)


# ── Main ────────────────────────────────────────────────────────────────────

GBT_MODELS = ['catboost', 'xgboost', 'lightgbm']


def main():
    device = get_device()
    print(f'Device: {device}\n')

    results = {}

    for ds_name, cfg in DATASETS.items():
        task = cfg['task']
        print(f'=== {ds_name} ===')
        X, y, nc, col_info = load_data(cfg['openml_id'], task)

        hidden_cats, continuous, cards_dict = detect_hidden_cats(X, col_info['numeric'])
        explicit_cats = col_info['explicit_cat']
        n_total = len(col_info['numeric']) + len(explicit_cats)
        frac = len(hidden_cats) / n_total if n_total else 0
        print(f'  Hidden-categorical: {len(hidden_cats)}/{n_total} ({frac:.0%})')

        fold_results = []
        for fold_idx, (Xtr, Xte, ytr, yte) in enumerate(kfold_splits(X, y, task)):
            d_out = nc if task != 'regression' else 1
            t0 = time.time()

            Xtr_num, Xte_num = prep_all_numeric(Xtr, Xte, col_info)
            Xtr_cb, Xte_cb, all_cols = prep_catboost(Xtr, Xte, col_info)
            h_idx = [all_cols.index(c) for c in hidden_cats if c in all_cols]

            fr = {'frac_hc': frac}

            # GBT baselines
            for gbt_name in GBT_MODELS:
                fr[gbt_name] = train_eval_gbt(gbt_name, Xtr_cb, ytr, Xte_cb, yte, task, nc, fold_idx)

            if task == 'regression':
                best_gbt = min(GBT_MODELS, key=lambda g: fr[g])
            else:
                best_gbt = max(GBT_MODELS, key=lambda g: fr[g])
            fr['best_gbt'] = best_gbt
            best_score = fr[best_gbt]

            # MLP baseline
            mlp_score = evaluate(
                predict_nn(train_nn(MLP(Xtr_num.shape[1], d_out), [Xtr_num], ytr, task, fold_idx),
                           [Xte_num]),
                yte, task)
            fr['mlp'] = mlp_score
            g_base = gap(best_score, mlp_score, task)
            fr['gap_base'] = g_base

            # MLP + emb(explicit only)
            if explicit_cats:
                Xtr_c, Xte_c, Xtr_cat, Xte_cat, em_cards = prep_emb_explicit(
                    Xtr, Xte, hidden_cats, continuous, explicit_cats)
                emb_model = MLPEmb(Xtr_c.shape[1], em_cards, d_out)
                emb_model = train_nn(emb_model, [Xtr_c, Xtr_cat], ytr, task, fold_idx)
                fr['mlp_emb_explicit'] = evaluate(
                    predict_nn(emb_model, [Xte_c, Xte_cat]), yte, task)

            # MLP + emb(all)
            all_cat_cols = hidden_cats + explicit_cats
            if all_cat_cols:
                Xtr_c, Xte_c, Xtr_cat, Xte_cat, em_cards = prep_emb_all(
                    Xtr, Xte, hidden_cats, continuous, explicit_cats)
                emb_model = MLPEmb(Xtr_c.shape[1], em_cards, d_out)
                emb_model = train_nn(emb_model, [Xtr_c, Xtr_cat], ytr, task, fold_idx)
                emb_score = evaluate(predict_nn(emb_model, [Xte_c, Xte_cat]), yte, task)
                fr['mlp_emb'] = emb_score
                g_emb = gap(best_score, emb_score, task)
                fr['gap_reduction_emb'] = g_base - g_emb
                fr['gap_reduction_emb_sig'] = is_significant(g_base - g_emb, g_base)

            # GBT + noise
            if h_idx:
                Xtr_n = add_noise(Xtr_cb, h_idx, NOISE_SCALE, fold_idx)
                Xte_n = add_noise(Xte_cb, h_idx, NOISE_SCALE, fold_idx + 10000)
                for gbt_name in GBT_MODELS:
                    noisy_score = train_eval_gbt(gbt_name, Xtr_n, ytr, Xte_n, yte, task, nc, fold_idx)
                    fr[f'{gbt_name}_noisy'] = noisy_score
                    degrad = gap(fr[gbt_name], noisy_score, task)
                    fr[f'{gbt_name}_noise_degrad'] = degrad
                    fr[f'{gbt_name}_noise_degrad_sig'] = is_significant(degrad, fr[gbt_name])

            dt = time.time() - t0
            sig = '*' if fr.get('gap_reduction_emb_sig') else ''
            print(f'  fold {fold_idx}: {dt:.0f}s | {best_gbt}={best_score:.4f}  mlp={mlp_score:.4f}'
                  f'  gap={g_base:+.4f}  red={fr.get("gap_reduction_emb", 0):+.4f}{sig}')
            fold_results.append(fr)

        results[ds_name] = fold_results

    # Summary
    print(f'\n{"=" * 120}')
    hdr = (f'{"dataset":>12} {"frac_hc":>7}')
    for g in GBT_MODELS:
        hdr += f' {g:>10}'
    hdr += f' {"MLP":>8} {"emb_expl":>8} {"emb_all":>8} {"gap":>7} {"red_emb":>7}'
    for g in GBT_MODELS:
        hdr += f' {g+"_deg":>10}'
    print(hdr)
    print('-' * len(hdr))
    for ds, folds in results.items():
        frac = np.mean([f['frac_hc'] for f in folds])
        line = f'{ds:>12} {frac:>7.2f}'
        for g in GBT_MODELS:
            line += f' {np.mean([f[g] for f in folds]):>10.4f}'
        line += f' {np.mean([f["mlp"] for f in folds]):>8.4f}'
        vals = [f.get('mlp_emb_explicit') for f in folds if 'mlp_emb_explicit' in f]
        line += f' {np.mean(vals):>8.4f}' if vals else f' {"n/a":>8}'
        vals = [f.get('mlp_emb') for f in folds if 'mlp_emb' in f]
        line += f' {np.mean(vals):>8.4f}' if vals else f' {"n/a":>8}'
        line += f' {np.mean([f["gap_base"] for f in folds]):>+7.4f}'
        vals = [f.get('gap_reduction_emb', 0) for f in folds]
        sigs = [f.get('gap_reduction_emb_sig') for f in folds if 'gap_reduction_emb_sig' in f]
        sig = '*' if sigs and all(sigs) else ''
        line += f' {np.mean(vals):>+7.4f}{sig}'
        for g in GBT_MODELS:
            dvals = [f.get(f'{g}_noise_degrad', 0) for f in folds]
            dsigs = [f.get(f'{g}_noise_degrad_sig') for f in folds if f'{g}_noise_degrad_sig' in f]
            dsig = '*' if dsigs and all(dsigs) else ''
            line += f' {np.mean(dvals):>+9.4f}{dsig}'
        print(line)

    print()
    print('  * = significant (|value| > atol + rtol * |ref|)')
    print('  gap > 0 => GBT beats MLP;  red_emb > 0 => embeddings helped;  deg > 0 => noise hurt GBT')


if __name__ == '__main__':
    main()
