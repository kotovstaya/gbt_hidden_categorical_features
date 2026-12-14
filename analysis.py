"""Analyse results and produce summary tables + correlation plots.

Outputs:
  - Overall table + per-task-type tables (binary / multiclass / regression)
  - Correlation plots (overall + per task type)
  - CSV exports

Usage:
    python analysis.py                            # default threshold=20
    python analysis.py --thresholds 10 20 50      # compare thresholds
    python analysis.py --output-dir results       # custom results dir
"""
import argparse, json, os
import numpy as np

from config import GAP_ATOL, GAP_RTOL, DATASETS


def load_results(results_dir, threshold):
    """Load all.json for a given threshold.  Returns {ds: [runs]}."""
    path = os.path.join(results_dir, f't{threshold}', 'all.json')
    if not os.path.exists(path):
        print(f'  No results found at {path}')
        return {}
    with open(path) as f:
        return json.load(f)


def _mean(vals):
    return np.mean(vals) if vals else float('nan')


def _detect_gbt_models(all_res):
    """Detect which GBT models are present in results."""
    known = ['catboost', 'xgboost', 'lightgbm']
    return [g for g in known
            if any(g in r for runs in all_res.values() for r in runs)]


def _get_task(ds, runs):
    """Get task type for a dataset from results or config."""
    for r in runs:
        if 'task' in r:
            return r['task']
    if ds in DATASETS:
        return DATASETS[ds]['task']
    return 'unknown'


def _split_by_task(all_res):
    """Split {ds: runs} into {task_type: {ds: runs}}."""
    by_task = {}
    for ds, runs in all_res.items():
        task = _get_task(ds, runs)
        by_task.setdefault(task, {})[ds] = runs
    return by_task


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def _col_key(col_name):
    """Map short display name to result dict key."""
    mapping = {
        'gap_red_emb': 'gap_reduction_emb',
        'gap_red_hid': 'gap_reduction_hidden_only',
        'imp_hc': 'imp_hidden_cat',
        'imp_cont': 'imp_continuous',
    }
    for g in ['catboost', 'xgboost', 'lightgbm']:
        mapping[f'{g}_deg'] = f'{g}_noise_degrad'
    return mapping.get(col_name, col_name)


def print_table(all_res, title, gbt_models=None):
    """Print per-dataset table averaged over folds.  Returns row dicts."""
    if not all_res:
        return []
    if gbt_models is None:
        gbt_models = _detect_gbt_models(all_res)

    model_cols = gbt_models + ['mlp', 'mlp_emb_explicit', 'mlp_emb', 'mlp_plr']
    gap_cols = ['gap_base', 'gap_emb', 'gap_red_emb', 'gap_red_hid']
    for g in gbt_models:
        gap_cols.append(f'{g}_deg')
    imp_cols = ['imp_hc', 'imp_cont']

    all_cols = model_cols + gap_cols + imp_cols
    present = [c for c in all_cols
               if any(_col_key(c) in r for runs in all_res.values() for r in runs)]

    print(f'\n{"=" * 170}')
    print(f'  {title}  |  atol={GAP_ATOL}  rtol={GAP_RTOL}')
    print(f'{"=" * 170}')

    header = f'{"dataset":>15} {"task":>10} {"frac_hc":>7} {"n_hc":>4}'
    for c in present:
        header += f' | {c:>10}'
    print(header)
    print('-' * len(header))

    rows = []
    for ds, runs in sorted(all_res.items()):
        task = _get_task(ds, runs)
        frac = _mean([r.get('frac_hidden_cat', 0) for r in runs])
        n_hc = int(_mean([r.get('n_hidden_cat', 0) for r in runs]))

        row_data = {'dataset': ds, 'task': task, 'frac_hc': frac, 'n_hc': n_hc}
        line = f'{ds:>15} {task:>10} {frac:>7.2f} {n_hc:>4}'

        for c in present:
            key = _col_key(c)
            vals = [r[key] for r in runs if key in r]
            v = _mean(vals)
            row_data[c] = v

            sig_key = f'{key}_sig'
            sigs = [r.get(sig_key) for r in runs if sig_key in r]
            marker = '*' if sigs and all(sigs) else ' '

            if np.isfinite(v):
                line += f' | {v:9.4f}{marker}'
            else:
                line += f' |{"n/a":>10} '
        print(line)
        rows.append(row_data)

    print()
    print('  * = significant across all folds')
    return rows


# ---------------------------------------------------------------------------
# Correlation plots
# ---------------------------------------------------------------------------

def _scatter(ax, xs, ys, names, ylabel, title_prefix, color='tab:blue'):
    """Draw a scatter plot with optional trend line."""
    ax.scatter(xs, ys, s=60, zorder=5, color=color)
    for x, y, name in zip(xs, ys, names):
        ax.annotate(name, (x, y), textcoords='offset points',
                    xytext=(5, 5), fontsize=7)
    if len(xs) >= 3:
        z = np.polyfit(xs, ys, 1)
        xline = np.linspace(min(xs), max(xs), 100)
        ax.plot(xline, np.polyval(z, xline), '--', color='grey', alpha=0.7)
        corr = np.corrcoef(xs, ys)[0, 1]
        ax.set_title(f'{title_prefix}  |  r = {corr:.3f}')
    else:
        ax.set_title(title_prefix)
    ax.set_xlabel('Fraction of hidden-categorical features')
    ax.set_ylabel(ylabel)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.grid(alpha=0.3)


def _extract(rows, x_key, y_key):
    """Extract finite (x, y, name) triples from rows."""
    xs, ys, names = [], [], []
    for r in rows:
        x, y = r.get(x_key, float('nan')), r.get(y_key, float('nan'))
        if np.isfinite(x) and np.isfinite(y):
            xs.append(x)
            ys.append(y)
            names.append(r['dataset'])
    return xs, ys, names


def plot_correlation(rows, output_path, gbt_models, label=''):
    """Generate all scatter plots. `label` is added to titles (e.g. 'binary')."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not installed, skipping plots')
        return

    suffix = f' [{label}]' if label else ''

    # --- gap reduction from embeddings ---
    xs, ys, names = _extract(rows, 'frac_hc', 'gap_red_emb')
    if len(xs) >= 2:
        fig, ax = plt.subplots(figsize=(8, 6))
        _scatter(ax, xs, ys, names,
                 'Gap reduction (emb vs baseline MLP)',
                 f'Gap reduction (emb) vs frac hidden-cat{suffix}')
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        print(f'  {output_path}')
        plt.close(fig)

    # --- GBT noise degradation ---
    for gbt_name in gbt_models:
        xs, ys, names = _extract(rows, 'frac_hc', f'{gbt_name}_deg')
        if len(xs) < 2:
            continue
        fig, ax = plt.subplots(figsize=(8, 6))
        _scatter(ax, xs, ys, names,
                 f'{gbt_name} degradation from noise',
                 f'{gbt_name} noise degradation{suffix}',
                 color='tab:orange')
        fig.tight_layout()
        path = output_path.replace('.png', f'_{gbt_name}_noise.png')
        fig.savefig(path, dpi=150)
        print(f'  {path}')
        plt.close(fig)

    # --- hidden-only isolation ---
    xs, ys, names = _extract(rows, 'frac_hc', 'gap_red_hid')
    if len(xs) >= 2:
        fig, ax = plt.subplots(figsize=(8, 6))
        _scatter(ax, xs, ys, names,
                 'Gap reduction: emb(explicit) -> emb(all)',
                 f'Pure hidden-cat effect{suffix}',
                 color='tab:green')
        fig.tight_layout()
        path = output_path.replace('.png', '_hidden_only.png')
        fig.savefig(path, dpi=150)
        print(f'  {path}')
        plt.close(fig)

    # --- Plot 4: GBT importance of hidden cats vs gap_reduction ---
    xs, ys, names = _extract(rows, 'imp_hc', 'gap_red_emb')
    if len(xs) >= 2:
        fig, ax = plt.subplots(figsize=(8, 6))
        _scatter(ax, xs, ys, names,
                 'Gap reduction (emb vs baseline MLP)',
                 f'GBT feature importance (hidden cats) vs gap reduction{suffix}',
                 color='tab:purple')
        ax.set_xlabel('GBT feature importance share (hidden cats)')
        fig.tight_layout()
        path = output_path.replace('.png', '_importance.png')
        fig.savefig(path, dpi=150)
        print(f'  {path}')
        plt.close(fig)


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def save_csv(rows, output_path):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(output_path, 'w') as f:
        f.write(','.join(keys) + '\n')
        for r in rows:
            vals = []
            for k in keys:
                v = r.get(k, '')
                if isinstance(v, float) and np.isfinite(v):
                    vals.append(f'{v:.6f}')
                elif isinstance(v, (int, np.integer)):
                    vals.append(str(v))
                else:
                    vals.append(str(v) if v != '' else '')
            f.write(','.join(vals) + '\n')
    print(f'  {output_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description='Analyse hidden-categoricals results')
    ap.add_argument('--thresholds', nargs='+', type=int, default=[20])
    ap.add_argument('--output-dir', default='results')
    args = ap.parse_args()

    for t in args.thresholds:
        all_res = load_results(args.output_dir, t)
        if not all_res:
            continue

        gbt_models = _detect_gbt_models(all_res)
        tdir = os.path.join(args.output_dir, f't{t}')

        # ── Overall ──
        rows = print_table(all_res, f'ALL TASKS  |  threshold={t}', gbt_models)
        print('\nPlots:')
        plot_correlation(rows, os.path.join(tdir, 'correlation.png'), gbt_models)
        print('CSV:')
        save_csv(rows, os.path.join(tdir, 'summary.csv'))

        # ── Per task type ──
        by_task = _split_by_task(all_res)
        for task_type in ['binary', 'multiclass', 'regression']:
            subset = by_task.get(task_type, {})
            if not subset:
                continue
            task_rows = print_table(
                subset, f'{task_type.upper()}  |  threshold={t}', gbt_models)
            task_dir = os.path.join(tdir, f'by_task')
            os.makedirs(task_dir, exist_ok=True)
            print(f'\nPlots ({task_type}):')
            plot_correlation(
                task_rows,
                os.path.join(task_dir, f'correlation_{task_type}.png'),
                gbt_models, label=task_type)
            print(f'CSV ({task_type}):')
            save_csv(task_rows, os.path.join(task_dir, f'summary_{task_type}.csv'))


if __name__ == '__main__':
    main()
