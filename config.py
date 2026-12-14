"""Configuration for hidden-categoricals experiment."""

DATASETS = {
    # Binary classification  (sorted by frac_hidden_cat)
    'adult':          {'openml_id': 1590,  'task': 'binary'},      # 48K,  14f, hidden_cat=7%
    'electricity':    {'openml_id': 151,   'task': 'binary'},      # 45K,   8f, hidden_cat=12%
    'kick':           {'openml_id': 41162, 'task': 'binary'},      # 73K,  32f, hidden_cat=12%
    'higgs':          {'openml_id': 23512, 'task': 'binary'},      # 98K,  28f, hidden_cat=14%
    'mc1':            {'openml_id': 1056,  'task': 'binary'},      # 9.5K, 38f, hidden_cat=16%
    'Click_prediction': {'openml_id': 1218, 'task': 'binary'},     # 2M,   11f, hidden_cat=18%
    'KDDCup09_app':   {'openml_id': 1114,  'task': 'binary'},      # 50K, 211f, hidden_cat=27%
    'SpeedDating':    {'openml_id': 40536, 'task': 'binary'},      # 8K,  120f, hidden_cat=37%
    'default-credit': {'openml_id': 42477, 'task': 'binary'},      # 30K,  23f, hidden_cat=39%
    'nomao':          {'openml_id': 1486,  'task': 'binary'},      # 34K, 118f, hidden_cat=43%
    'road-safety':    {'openml_id': 44161, 'task': 'binary'},      # 112K, 32f, hidden_cat=50%
    'compas':         {'openml_id': 44162, 'task': 'binary'},      # 17K,  16f, hidden_cat=69%
    'amazon':         {'openml_id': 44159, 'task': 'binary'},      # 424K, 49f, hidden_cat=80%
    'porto-seguro':   {'openml_id': 42742, 'task': 'binary'},      # 595K, 57f, hidden_cat=88%
    'phishing':       {'openml_id': 4534,  'task': 'binary'},      # 11K,  30f, hidden_cat=100%
    # Multiclass classification
    'ldpa':           {'openml_id': 1483,  'task': 'multiclass'},  # 165K,  7f, hidden_cat=29%
    'eye_movements':  {'openml_id': 1044,  'task': 'multiclass'},  # 10K,  27f, hidden_cat=33%
    'covertype':      {'openml_id': 1596,  'task': 'multiclass'},  # 581K, 54f, hidden_cat=81%
    'letter':         {'openml_id': 6,     'task': 'multiclass'},  # 20K,  16f, hidden_cat=100%
    'connect-4':      {'openml_id': 40668, 'task': 'multiclass'},  # 67K,  42f, hidden_cat=100%
    'jungle_chess':   {'openml_id': 41027, 'task': 'multiclass'},  # 44K,   6f, hidden_cat=100%
    # Regression  (sorted by frac_hidden_cat)
    'bank8FM':        {'openml_id': 572,   'task': 'regression'},  # 8K,    8f, hidden_cat=12%
    'bank32nh':       {'openml_id': 558,   'task': 'regression'},  # 8K,   32f, hidden_cat=12%
    'wind':           {'openml_id': 503,   'task': 'regression'},  # 6.5K, 14f, hidden_cat=14%
    'miami_housing':  {'openml_id': 43093, 'task': 'regression'},  # 14K,  16f, hidden_cat=19%
    'Brazilian_houses': {'openml_id': 42688, 'task': 'regression'}, # 10K, 12f, hidden_cat=25%
    'house_sales':    {'openml_id': 42092, 'task': 'regression'},  # 21K,  19f, hidden_cat=32%
    'nyc-taxi-green': {'openml_id': 42729, 'task': 'regression'},  # 582K, 18f, hidden_cat=39%
    'Bike_Sharing':   {'openml_id': 44063, 'task': 'regression'},  # 17K,  11f, hidden_cat=55%
    # 'elevators':      {'openml_id': 846,   'task': 'regression'},  # target not parseable as float [BROKEN]
    # 'ailerons':       {'openml_id': 734,   'task': 'regression'},  # target not parseable as float [BROKEN]

    # ── PMLB datasets ──
    # Binary
    'coil2000':       {'pmlb_name': 'coil2000',          'task': 'binary'},      # 10K,  85f, hidden_cat=99%
    'agaricus':       {'pmlb_name': 'agaricus_lepiota',  'task': 'binary'},      # 8K,   22f, hidden_cat=100%
    # Multiclass
    'ann_thyroid':    {'pmlb_name': 'ann_thyroid',        'task': 'multiclass'},  # 7.2K, 21f, hidden_cat=71%
    'fars':           {'pmlb_name': 'fars',               'task': 'multiclass'},  # 101K, 29f, hidden_cat=66%
    'sleep':          {'pmlb_name': 'sleep',              'task': 'multiclass'},  # 106K, 13f, hidden_cat=100%
    'nursery':        {'pmlb_name': 'nursery',            'task': 'multiclass'},  # 13K,   8f, hidden_cat=100%
    'krkopt':         {'pmlb_name': 'krkopt',             'task': 'multiclass'},  # 28K,   6f, hidden_cat=100%
    # Regression
    '344_mv':         {'pmlb_name': '344_mv',             'task': 'regression'},  # 41K,  10f, hidden_cat=30%
    'BNG_lowbwt':     {'pmlb_name': '1193_BNG_lowbwt',    'task': 'regression'},  # 31K,   9f, hidden_cat=78%
    'BNG_echoMonths': {'pmlb_name': '1199_BNG_echoMonths','task': 'regression'},  # 17K,   9f, hidden_cat=33%
    '2dplanes':       {'pmlb_name': '215_2dplanes',       'task': 'regression'},  # 41K,  10f, hidden_cat=100%

    # ── No hidden categoricals (controls) ──
    # 'miniboone':      {'openml_id': 41150, 'task': 'binary'},      # 130K, 50f, hidden_cat=0%  [NO HIDDEN CAT]
    # 'MagicTelescope': {'openml_id': 1120,  'task': 'binary'},      # 19K,  10f, hidden_cat=0%  [NO HIDDEN CAT]
    # 'bank-marketing': {'openml_id': 1461,  'task': 'binary'},      # 45K,  16f, hidden_cat=0%  [NO HIDDEN CAT]
    # 'jannis':         {'openml_id': 41168, 'task': 'multiclass'},  # 83K,  54f, hidden_cat=0%  [NO HIDDEN CAT]
    # 'helena':         {'openml_id': 41169, 'task': 'multiclass'},  # 65K,  27f, hidden_cat=0%  [NO HIDDEN CAT]
    # 'house_16H':      {'openml_id': 574,   'task': 'regression'},  # 22K,  16f, hidden_cat=0%  [NO HIDDEN CAT]
    # 'pol':            {'openml_id': 722,   'task': 'regression'},  # 15K,  48f, hidden_cat=0% (22 constants)  [NO HIDDEN CAT]
}

# ---------------------------------------------------------------------------
# Experiment settings
# ---------------------------------------------------------------------------

UNIQUE_THRESHOLDS = [10, 20, 50]
DEFAULT_THRESHOLD = 20

NOISE_SCALES = [0.1, 0.3, 0.5]
DEFAULT_NOISE_SCALE = 0.3

N_FOLDS = 5
MAX_TRAIN = 10_000

# Gap significance thresholds
GAP_ATOL = 0.005   # absolute tolerance
GAP_RTOL = 0.01    # relative tolerance (fraction of baseline score)

# ---------------------------------------------------------------------------
# GBT models
# ---------------------------------------------------------------------------

GBT_MODELS = ['catboost', 'xgboost', 'lightgbm']

CB_PARAMS = {
    'iterations': 2000,
    'learning_rate': 0.05,
    'depth': 6,
    'early_stopping_rounds': 50,
    'verbose': 0,
}

XGB_PARAMS = {
    'n_estimators': 2000,
    'learning_rate': 0.05,
    'max_depth': 6,
    'early_stopping_rounds': 50,
    'verbosity': 0,
}

LGB_PARAMS = {
    'n_estimators': 2000,
    'learning_rate': 0.05,
    'max_depth': 6,
    'verbose': -1,
}

# Optuna search spaces for HPO  {param: (low, high)}
HPO_SPACES = {
    'catboost': {
        'learning_rate': (0.01, 0.3, 'log'),
        'depth': (3, 10, 'int'),
        'l2_leaf_reg': (1.0, 10.0, 'float'),
    },
    'xgboost': {
        'learning_rate': (0.01, 0.3, 'log'),
        'max_depth': (3, 10, 'int'),
        'reg_lambda': (1.0, 10.0, 'float'),
        'subsample': (0.5, 1.0, 'float'),
    },
    'lightgbm': {
        'learning_rate': (0.01, 0.3, 'log'),
        'max_depth': (3, 10, 'int'),
        'reg_lambda': (1.0, 10.0, 'float'),
        'subsample': (0.5, 1.0, 'float'),
    },
}

# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------

MLP_PARAMS = {
    'hidden': [256, 256, 256],
    'dropout': 0.1,
    'lr': 1e-3,
    'wd': 1e-5,
    'batch': 256,
    'epochs': 200,
    'patience': 20,
}

# Architecture variants for robustness check
MLP_ARCHITECTURES = {
    'small':  {'hidden': [128, 128],           'dropout': 0.1},
    'base':   {'hidden': [256, 256, 256],      'dropout': 0.1},
    'large':  {'hidden': [512, 512, 512],      'dropout': 0.2},
    'deep':   {'hidden': [256, 256, 256, 256], 'dropout': 0.15},
}

# Deep learning model types (beyond MLP)
DL_MODELS = {
    'mlp':            {'type': 'mlp'},
    'resnet':         {'type': 'resnet',         'd_hidden': 256, 'n_blocks': 3, 'dropout': 0.1},
    'ft_transformer': {'type': 'ft_transformer', 'd_token': 64,  'n_heads': 4, 'n_layers': 3, 'dropout': 0.1},
    'tabnet':         {'type': 'tabnet',         'd_hidden': 128, 'n_steps': 3,  'dropout': 0.1},
}

PLR_PARAMS = {
    'd_embedding': 16,
    'n_bins': 48,
}


def emb_dim(cardinality):
    """Embedding dimension for a categorical feature."""
    return min(50, max(2, (cardinality + 1) // 2))
