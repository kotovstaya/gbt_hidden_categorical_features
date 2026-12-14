"""Data loading, hidden-categorical detection, and preprocessing."""
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
try:
    import pmlb as _pmlb
except ImportError:
    _pmlb = None
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, KFold

from config import MAX_TRAIN, DEFAULT_THRESHOLD


# ---------------------------------------------------------------------------
# Safe type conversion (handles Categorical, nullable dtypes, NaN)
# ---------------------------------------------------------------------------

def _to_str(s):
    """Convert any Series to plain strings.  Handles Categorical, bool, NaN."""
    return s.astype(object).fillna('__nan__').astype(str)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_dataset(openml_id, task):
    """Load from OpenML.

    Returns (X DataFrame, y array, n_classes, col_info dict).
    """
    data = fetch_openml(data_id=openml_id, as_frame=True, parser='auto')
    X, y = data.data.copy(), data.target.copy()

    mask = y.notna()
    X, y = X[mask].reset_index(drop=True), y[mask].reset_index(drop=True)

    # Classify columns: try to convert to numeric, otherwise categorical.
    # .astype(object) first to escape Categorical / nullable / bool dtypes.
    explicit_cat, numeric = [], []
    for col in X.columns:
        try:
            X[col] = pd.to_numeric(X[col].astype(object), errors='raise')
            numeric.append(col)
        except (ValueError, TypeError):
            explicit_cat.append(col)

    # Drop constant numeric columns (nunique <= 1) — zero information, break StandardScaler
    const_cols = [c for c in numeric if X[c].nunique() <= 1]
    if const_cols:
        X = X.drop(columns=const_cols)
        numeric = [c for c in numeric if c not in set(const_cols)]

    # Encode target  (.astype(object) to escape Categorical)
    if task in ('binary', 'multiclass'):
        le = LabelEncoder()
        y = le.fit_transform(y.astype(object).astype(str)).astype(np.int64)
        n_classes = len(le.classes_)
    else:
        y = pd.to_numeric(y.astype(object), errors='coerce').values.astype(np.float32)
        n_classes = 1
        # Drop rows where target became NaN after coercion
        valid = ~np.isnan(y)
        if not valid.all():
            X, y = X[valid].reset_index(drop=True), y[valid]

    n_feat = len(numeric) + len(explicit_cat)
    const_note = f', {len(const_cols)} constant dropped' if const_cols else ''
    print(f"  {len(X)} rows, {n_feat} features "
          f"({len(numeric)} numeric, {len(explicit_cat)} explicit cat{const_note}), "
          f"{n_classes} classes")
    return X, y, n_classes, {'explicit_cat': explicit_cat, 'numeric': numeric}


def load_pmlb_dataset(pmlb_name, task):
    """Load from PMLB.  Returns same format as load_dataset."""
    if _pmlb is None:
        raise ImportError('pmlb not installed: uv pip install pmlb')
    df = _pmlb.fetch_data(pmlb_name, local_cache_dir='/tmp/pmlb')
    y_col = 'target'
    X = df.drop(columns=[y_col]).copy()
    y_raw = df[y_col]

    # All PMLB features are numeric
    numeric = list(X.columns)
    explicit_cat = []

    # Drop constant columns
    const_cols = [c for c in numeric if X[c].nunique() <= 1]
    if const_cols:
        X = X.drop(columns=const_cols)
        numeric = [c for c in numeric if c not in set(const_cols)]

    if task in ('binary', 'multiclass'):
        le = LabelEncoder()
        y = le.fit_transform(y_raw.astype(object).astype(str)).astype(np.int64)
        n_classes = len(le.classes_)
    else:
        y = y_raw.values.astype(np.float32)
        valid = ~np.isnan(y)
        if not valid.all():
            X, y = X[valid].reset_index(drop=True), y[valid]
        n_classes = 1

    n_feat = len(numeric)
    const_note = f', {len(const_cols)} constant dropped' if const_cols else ''
    print(f"  {len(X)} rows, {n_feat} features "
          f"({len(numeric)} numeric, 0 explicit cat{const_note}), "
          f"{n_classes} classes  [PMLB]")
    return X, y, n_classes, {'explicit_cat': explicit_cat, 'numeric': numeric}


# ---------------------------------------------------------------------------
# Hidden-categorical detection
# ---------------------------------------------------------------------------

def detect_hidden_categoricals(X_df, numeric_cols, threshold=DEFAULT_THRESHOLD):
    """Split numeric columns into hidden-categorical, continuous, and constant.

    Constant columns (nunique <= 1) are excluded — they carry no information.
    """
    hidden_cat, continuous, cardinalities = [], [], {}
    for col in numeric_cols:
        n_uniq = int(X_df[col].nunique())
        if n_uniq <= 1:
            continue  # constant column, skip
        if n_uniq <= threshold:
            hidden_cat.append(col)
            cardinalities[col] = n_uniq
        else:
            continuous.append(col)
    return hidden_cat, continuous, cardinalities


def dataset_stats(X_df, col_info, threshold=DEFAULT_THRESHOLD):
    """Return dict describing hidden-categorical composition."""
    hidden_cat, continuous, cards = detect_hidden_categoricals(
        X_df, col_info['numeric'], threshold,
    )
    # n_total excludes constant columns (they're in neither hidden_cat nor continuous)
    n_informative = len(hidden_cat) + len(continuous) + len(col_info['explicit_cat'])
    return {
        'hidden_cat_cols': hidden_cat,
        'continuous_cols': continuous,
        'explicit_cat_cols': col_info['explicit_cat'],
        'hidden_cat_cardinalities': cards,
        'n_hidden_cat': len(hidden_cat),
        'n_continuous': len(continuous),
        'n_explicit_cat': len(col_info['explicit_cat']),
        'n_total': n_informative,
        'frac_hidden_cat': len(hidden_cat) / n_informative if n_informative > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# K-fold splitting
# ---------------------------------------------------------------------------

def kfold_splits(X_df, y, task, n_folds, seed=0):
    """Yield (X_tr, X_te, y_tr, y_te) for each fold, capping train at MAX_TRAIN."""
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
            from sklearn.model_selection import train_test_split
            idx = np.arange(len(X_tr))
            try:
                sub, _ = train_test_split(
                    idx, train_size=MAX_TRAIN, random_state=seed + fold_idx,
                    stratify=y_tr if task != 'regression' else None)
            except ValueError:
                sub, _ = train_test_split(
                    idx, train_size=MAX_TRAIN, random_state=seed + fold_idx)
            X_tr = X_tr.iloc[sub].reset_index(drop=True)
            y_tr = y_tr[sub].copy()

        yield X_tr, X_te, y_tr, y_te


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ordinal_encode(X_tr_df, X_te_df, cat_cols):
    """Ordinal-encode categorical columns consistently across train and test."""
    X_tr, X_te = X_tr_df.copy(), X_te_df.copy()
    for col in cat_cols:
        combined = _to_str(pd.concat([X_tr[col], X_te[col]]))
        cats = sorted(combined.unique())
        mapping = {v: i for i, v in enumerate(cats)}
        X_tr[col] = _to_str(X_tr[col]).map(mapping)
        X_te[col] = _to_str(X_te[col]).map(mapping)
    return X_tr, X_te


def _to_float_array(X_df, cols, fill_medians=None):
    """Convert selected columns to float32, fill NaN with medians."""
    df = X_df[cols].copy()
    for col in cols:
        df[col] = pd.to_numeric(df[col].astype(object), errors='coerce')
    if fill_medians is None:
        fill_medians = df.median()
    return df.fillna(fill_medians).values.astype(np.float32), fill_medians


# ---------------------------------------------------------------------------
# Representation builders
# ---------------------------------------------------------------------------

def prepare_all_numeric(X_tr_df, X_te_df, col_info):
    """All features -> standardised float32 arrays.  For baseline MLP."""
    all_cols = col_info['numeric'] + col_info['explicit_cat']
    X_tr, X_te = _ordinal_encode(X_tr_df, X_te_df, col_info['explicit_cat'])
    X_tr_arr, med = _to_float_array(X_tr, all_cols)
    X_te_arr, _   = _to_float_array(X_te, all_cols, med)
    sc = StandardScaler()
    return sc.fit_transform(X_tr_arr).astype(np.float32), sc.transform(X_te_arr).astype(np.float32)


def prepare_catboost(X_tr_df, X_te_df, col_info):
    """All features -> float32 arrays (NO standardisation).  For GBT.

    Returns (X_tr, X_te, ordered_col_list).
    """
    all_cols = col_info['numeric'] + col_info['explicit_cat']
    X_tr, X_te = _ordinal_encode(X_tr_df, X_te_df, col_info['explicit_cat'])
    X_tr_arr, med = _to_float_array(X_tr, all_cols)
    X_te_arr, _   = _to_float_array(X_te, all_cols, med)
    return X_tr_arr, X_te_arr, all_cols


def prepare_emb_explicit_only(X_tr_df, X_te_df, stats):
    """Embeddings ONLY for explicit categoricals; hidden cats stay numeric.

    Returns (X_tr_cont, X_te_cont, X_tr_cat, X_te_cat, cardinalities).
    """
    cont_cols = stats['continuous_cols'] + stats['hidden_cat_cols']
    cat_cols  = stats['explicit_cat_cols']
    return _prepare_emb(X_tr_df, X_te_df, cont_cols, cat_cols)


def prepare_emb_data(X_tr_df, X_te_df, stats):
    """Embeddings for ALL categoricals (hidden + explicit); rest numeric.

    Returns (X_tr_cont, X_te_cont, X_tr_cat, X_te_cat, cardinalities).
    """
    cont_cols = stats['continuous_cols']
    cat_cols  = stats['hidden_cat_cols'] + stats['explicit_cat_cols']
    return _prepare_emb(X_tr_df, X_te_df, cont_cols, cat_cols)


def _prepare_emb(X_tr_df, X_te_df, cont_cols, cat_cols):
    """Shared logic: continuous -> standardised float32, categorical -> int64 indices."""

    # --- continuous ---
    if cont_cols:
        X_tr_c, med = _to_float_array(X_tr_df, cont_cols)
        X_te_c, _   = _to_float_array(X_te_df, cont_cols, med)
        sc = StandardScaler()
        X_tr_c = sc.fit_transform(X_tr_c).astype(np.float32)
        X_te_c = sc.transform(X_te_c).astype(np.float32)
    else:
        X_tr_c = np.empty((len(X_tr_df), 0), np.float32)
        X_te_c = np.empty((len(X_te_df), 0), np.float32)

    # --- categorical ---
    cardinalities = []
    arrs_tr, arrs_te = [], []
    for col in cat_cols:
        combined = _to_str(pd.concat([X_tr_df[col], X_te_df[col]]))
        cats = sorted(combined.unique())
        mapping = {v: i for i, v in enumerate(cats)}
        arrs_tr.append(_to_str(X_tr_df[col]).map(mapping).fillna(0).values.astype(np.int64))
        arrs_te.append(_to_str(X_te_df[col]).map(mapping).fillna(0).values.astype(np.int64))
        cardinalities.append(len(cats))

    if cat_cols:
        X_tr_cat = np.column_stack(arrs_tr)
        X_te_cat = np.column_stack(arrs_te)
    else:
        X_tr_cat = np.empty((len(X_tr_df), 0), np.int64)
        X_te_cat = np.empty((len(X_te_df), 0), np.int64)

    return X_tr_c, X_te_c, X_tr_cat, X_te_cat, cardinalities


# ---------------------------------------------------------------------------
# Noise injection for Step 5
# ---------------------------------------------------------------------------

def add_noise(X_arr, col_indices, noise_scale, seed):
    """Add Gaussian noise to specified columns.  Returns a copy."""
    rng = np.random.RandomState(seed)
    X = X_arr.copy()
    for idx in col_indices:
        std = max(float(np.std(X[:, idx])), 1e-8)
        X[:, idx] += rng.normal(0, noise_scale * std, len(X)).astype(np.float32)
    return X
