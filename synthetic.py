"""Synthetic dataset generator for controlled hidden-categoricals experiments.

5 scenarios × 3 task types = 15 datasets.
Each dataset has ~15K rows, ~20 features.
"""
import numpy as np
import pandas as pd


N_ROWS = 15_000
N_CONTINUOUS = 5
N_LOW_CARD = 5     # hidden categoricals (nunique ≤ threshold)
N_HIGH_CARD = 5    # high-cardinality categoricals (nunique > threshold)
LOW_CARD_VALUES = [2, 3, 5, 8, 15]      # nunique per low-card feature
HIGH_CARD_VALUES = [30, 50, 80, 120, 200]  # nunique per high-card feature
NOISE_STD = 0.3


def _make_continuous(rng, n):
    """Generate N_CONTINUOUS continuous features."""
    return rng.randn(n, N_CONTINUOUS).astype(np.float32)


def _make_low_card(rng, n):
    """Generate N_LOW_CARD low-cardinality integer features (hidden categoricals)."""
    cols = []
    for k in LOW_CARD_VALUES:
        cols.append(rng.randint(0, k, size=n))
    return np.column_stack(cols).astype(np.float32)


def _make_high_card(rng, n):
    """Generate N_HIGH_CARD high-cardinality integer features."""
    cols = []
    for k in HIGH_CARD_VALUES:
        cols.append(rng.randint(0, k, size=n))
    return np.column_stack(cols).astype(np.float32)


def _signal(X, rng):
    """Non-linear signal from features: sum of pairwise interactions + non-monotone transforms."""
    n_feat = X.shape[1]
    s = np.zeros(len(X), dtype=np.float64)
    # Each feature contributes via a non-linear transform
    for i in range(n_feat):
        coef = rng.randn()
        # Mix of sin, square, and linear to make it non-trivial
        transform = rng.choice(['sin', 'sq', 'lin'])
        if transform == 'sin':
            s += coef * np.sin(X[:, i])
        elif transform == 'sq':
            s += coef * (X[:, i] ** 2)
        else:
            s += coef * X[:, i]
    # Add one interaction term
    if n_feat >= 2:
        s += rng.randn() * X[:, 0] * X[:, 1]
    return s


def _to_regression(signal, rng):
    return (signal + rng.randn(len(signal)) * NOISE_STD * signal.std()).astype(np.float32)


def _to_binary(signal, rng):
    threshold = np.median(signal)
    noise = rng.randn(len(signal)) * NOISE_STD * signal.std()
    return ((signal + noise) > threshold).astype(np.int64)


def _to_multiclass(signal, rng, n_classes=5):
    noise = rng.randn(len(signal)) * NOISE_STD * signal.std()
    noisy = signal + noise
    quantiles = np.linspace(0, 100, n_classes + 1)[1:-1]
    thresholds = np.percentile(noisy, quantiles)
    return np.digitize(noisy, thresholds).astype(np.int64)


def _build_df(parts, col_prefix_map):
    """Combine feature arrays into a DataFrame with named columns."""
    all_cols = []
    all_data = []
    for arr, prefix in zip(parts, col_prefix_map):
        for i in range(arr.shape[1]):
            all_cols.append(f'{prefix}_{i}')
        all_data.append(arr)
    X = np.hstack(all_data)
    return pd.DataFrame(X, columns=all_cols)


# ---------------------------------------------------------------------------
# 5 scenarios
# ---------------------------------------------------------------------------

def make_irrelevant_cat(task, seed=42):
    """Hidden cats present but DON'T influence target. Only continuous is informative."""
    rng = np.random.RandomState(seed)
    n = N_ROWS
    cont = _make_continuous(rng, n)
    low = _make_low_card(rng, n)

    signal = _signal(cont, rng)  # only continuous
    X = _build_df([cont, low], ['cont', 'hid_cat'])
    return X, _make_target(signal, task, rng)


def make_high_card_only(task, seed=42):
    """High-card cats + continuous are informative. No hidden cats."""
    rng = np.random.RandomState(seed)
    n = N_ROWS
    cont = _make_continuous(rng, n)
    high = _make_high_card(rng, n)

    signal = _signal(np.hstack([cont, high]), rng)
    X = _build_df([cont, high], ['cont', 'high_cat'])
    return X, _make_target(signal, task, rng)


def make_low_card_only(task, seed=42):
    """Hidden cats + continuous are informative. No high-card cats."""
    rng = np.random.RandomState(seed)
    n = N_ROWS
    cont = _make_continuous(rng, n)
    low = _make_low_card(rng, n)

    signal = _signal(np.hstack([cont, low]), rng)
    X = _build_df([cont, low], ['cont', 'hid_cat'])
    return X, _make_target(signal, task, rng)


def make_mixed_cat(task, seed=42):
    """Hidden cats + high-card cats + continuous all informative."""
    rng = np.random.RandomState(seed)
    n = N_ROWS
    cont = _make_continuous(rng, n)
    low = _make_low_card(rng, n)
    high = _make_high_card(rng, n)

    signal = _signal(np.hstack([cont, low, high]), rng)
    X = _build_df([cont, low, high], ['cont', 'hid_cat', 'high_cat'])
    return X, _make_target(signal, task, rng)


def make_cats_only(task, seed=42):
    """ONLY hidden cats are informative. Continuous features are noise."""
    rng = np.random.RandomState(seed)
    n = N_ROWS
    cont = _make_continuous(rng, n)  # noise
    low = _make_low_card(rng, n)

    signal = _signal(low, rng)  # only low-card cats
    X = _build_df([cont, low], ['noise', 'hid_cat'])
    return X, _make_target(signal, task, rng)


def _make_target(signal, task, rng):
    if task == 'regression':
        return _to_regression(signal, rng)
    elif task == 'binary':
        return _to_binary(signal, rng)
    else:
        return _to_multiclass(signal, rng)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

SCENARIOS = {
    'irrelevant_cat': make_irrelevant_cat,
    'high_card_only': make_high_card_only,
    'low_card_only':  make_low_card_only,
    'mixed_cat':      make_mixed_cat,
    'cats_only':      make_cats_only,
}

TASK_TYPES = ['binary', 'multiclass', 'regression']


def get_synthetic_datasets():
    """Return dict of synthetic dataset configs, compatible with DATASETS format."""
    datasets = {}
    for scenario in SCENARIOS:
        for task in TASK_TYPES:
            name = f'synth_{scenario}_{task}'
            datasets[name] = {
                'synthetic': True,
                'scenario': scenario,
                'task': task,
                'seed': 42,
            }
    return datasets


def load_synthetic(config):
    """Load a synthetic dataset. Returns (X_df, y_array, n_classes, col_info)."""
    scenario = config['scenario']
    task = config['task']
    seed = config.get('seed', 42)

    X_df, y = SCENARIOS[scenario](task, seed)

    # Classify columns
    numeric = list(X_df.columns)
    explicit_cat = []

    n_classes = 1
    if task == 'binary':
        n_classes = 2
    elif task == 'multiclass':
        n_classes = len(np.unique(y))

    print(f"  {len(X_df)} rows, {len(numeric)} features (synthetic: {scenario}), "
          f"{n_classes} classes")
    return X_df, y, n_classes, {'explicit_cat': explicit_cat, 'numeric': numeric}
