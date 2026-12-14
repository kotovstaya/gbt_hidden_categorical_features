"""GBT models: CatBoost, XGBoost, LightGBM + optuna hyperparameter tuning."""
import numpy as np
from config import CB_PARAMS, XGB_PARAMS, LGB_PARAMS, HPO_SPACES
from models import evaluate_primary as evaluate


# ---------------------------------------------------------------------------
# CatBoost
# ---------------------------------------------------------------------------

def _catboost_cls(task, n_classes):
    from catboost import CatBoostClassifier, CatBoostRegressor
    if task == 'regression':
        return CatBoostRegressor
    return CatBoostClassifier


def _train_catboost(X_tr, y_tr, X_val, y_val, X_te, y_te, task, n_classes, seed,
                    overrides=None):
    from catboost import CatBoostClassifier, CatBoostRegressor
    is_clf = task != 'regression'
    Cls = CatBoostClassifier if is_clf else CatBoostRegressor
    params = {**CB_PARAMS, 'random_seed': seed}
    if is_clf and n_classes > 2:
        params['loss_function'] = 'MultiClass'
    if overrides:
        params.update(overrides)

    m = Cls(**params)
    m.fit(X_tr, y_tr, eval_set=(X_val, y_val), verbose=0)
    preds = m.predict_proba(X_te) if is_clf else m.predict(X_te)
    return evaluate(preds, y_te, task)


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------

def _train_xgboost(X_tr, y_tr, X_val, y_val, X_te, y_te, task, n_classes, seed,
                   overrides=None):
    import xgboost as xgb
    params = {**XGB_PARAMS, 'random_state': seed}
    if task == 'regression':
        params['objective'] = 'reg:squarederror'
    elif n_classes > 2:
        params['objective'] = 'multi:softprob'
        params['num_class'] = n_classes
    else:
        params['objective'] = 'binary:logistic'
    if overrides:
        params.update(overrides)

    es_rounds = params.pop('early_stopping_rounds', 50)
    Cls = xgb.XGBClassifier if task != 'regression' else xgb.XGBRegressor
    m = Cls(n_jobs=1, **params)
    m.set_params(early_stopping_rounds=es_rounds)
    m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

    if task != 'regression':
        preds = m.predict_proba(X_te)
    else:
        preds = m.predict(X_te)
    return evaluate(preds, y_te, task)


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------

def _train_lightgbm(X_tr, y_tr, X_val, y_val, X_te, y_te, task, n_classes, seed,
                    overrides=None):
    import lightgbm as lgb
    params = {**LGB_PARAMS, 'random_state': seed}
    if task == 'regression':
        params['objective'] = 'regression'
    elif n_classes > 2:
        params['objective'] = 'multiclass'
        params['num_class'] = n_classes
    else:
        params['objective'] = 'binary'
    if overrides:
        params.update(overrides)

    Cls = lgb.LGBMClassifier if task != 'regression' else lgb.LGBMRegressor
    m = Cls(n_jobs=1, **params)
    m.fit(X_tr, y_tr, eval_X=X_val, eval_y=y_val,
          callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=0)])

    if task != 'regression':
        preds = m.predict_proba(X_te)
    else:
        preds = m.predict(X_te)
    return evaluate(preds, y_te, task)


_TRAIN_FNS = {
    'catboost': _train_catboost,
    'xgboost': _train_xgboost,
    'lightgbm': _train_lightgbm,
}


# ---------------------------------------------------------------------------
# Validation split (shared logic)
# ---------------------------------------------------------------------------

def _val_split(X_tr, y_tr, seed):
    from sklearn.model_selection import train_test_split
    n = len(X_tr)
    n_val = min(5000, max(100, int(n * 0.2)))
    idx = np.arange(n)
    try:
        ti, vi = train_test_split(idx, test_size=n_val, random_state=seed, stratify=y_tr)
    except ValueError:
        ti, vi = train_test_split(idx, test_size=n_val, random_state=seed)
    return X_tr[ti], y_tr[ti], X_tr[vi], y_tr[vi]


# ---------------------------------------------------------------------------
# Optuna HPO
# ---------------------------------------------------------------------------

def _sample_params(trial, model_name):
    space = HPO_SPACES[model_name]
    params = {}
    for name, spec in space.items():
        low, high, kind = spec
        if kind == 'log':
            params[name] = trial.suggest_float(name, low, high, log=True)
        elif kind == 'int':
            params[name] = trial.suggest_int(name, int(low), int(high))
        else:
            params[name] = trial.suggest_float(name, low, high)
    return params


def _hpo(model_name, X_tr_full, y_tr_full, X_te, y_te, task, n_classes, seed,
         hpo_iters):
    """Run optuna HPO, return best test metric."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    X_tr, y_tr, X_val, y_val = _val_split(X_tr_full, y_tr_full, seed)
    train_fn = _TRAIN_FNS[model_name]

    higher_is_better = task != 'regression'

    def objective(trial):
        overrides = _sample_params(trial, model_name)
        score = train_fn(X_tr, y_tr, X_val, y_val, X_val, y_val,
                         task, n_classes, seed, overrides)
        return score

    direction = 'maximize' if higher_is_better else 'minimize'
    study = optuna.create_study(direction=direction)
    study.optimize(objective, n_trials=hpo_iters, show_progress_bar=False)

    # Retrain best on full train, evaluate on test
    return train_fn(X_tr, y_tr, X_val, y_val, X_te, y_te,
                    task, n_classes, seed, study.best_params)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def train_eval_gbt(model_name, X_tr, y_tr, X_te, y_te, task, n_classes, seed,
                   hpo_iters=0):
    """Train and evaluate a GBT model with optional HPO.

    Returns test metric (accuracy for clf, RMSE for reg).
    """
    if hpo_iters > 0:
        return _hpo(model_name, X_tr, y_tr, X_te, y_te, task, n_classes, seed,
                    hpo_iters)

    X_t, y_t, X_v, y_v = _val_split(X_tr, y_tr, seed)
    return _TRAIN_FNS[model_name](X_t, y_t, X_v, y_v, X_te, y_te,
                                  task, n_classes, seed)


def train_gbt_with_importance(model_name, X_tr, y_tr, task, n_classes, seed):
    """Train GBT and return feature importance array (normalized, sum=1)."""
    X_t, y_t, X_v, y_v = _val_split(X_tr, y_tr, seed)
    is_clf = task != 'regression'

    if model_name == 'catboost':
        from catboost import CatBoostClassifier, CatBoostRegressor
        Cls = CatBoostClassifier if is_clf else CatBoostRegressor
        params = {**CB_PARAMS, 'random_seed': seed}
        if is_clf and n_classes > 2:
            params['loss_function'] = 'MultiClass'
        m = Cls(**params)
        m.fit(X_t, y_t, eval_set=(X_v, y_v), verbose=0)
        imp = np.array(m.get_feature_importance())

    elif model_name == 'xgboost':
        import xgboost as xgb
        params = {**XGB_PARAMS, 'random_state': seed}
        if task == 'regression':
            params['objective'] = 'reg:squarederror'
        elif n_classes > 2:
            params['objective'] = 'multi:softprob'
            params['num_class'] = n_classes
        else:
            params['objective'] = 'binary:logistic'
        es = params.pop('early_stopping_rounds', 50)
        Cls = xgb.XGBClassifier if is_clf else xgb.XGBRegressor
        params['n_jobs'] = 1
        m = Cls(**params, early_stopping_rounds=es)
        m.fit(X_t, y_t, eval_set=[(X_v, y_v)], verbose=False)
        imp = m.feature_importances_.astype(float)

    elif model_name == 'lightgbm':
        import lightgbm as lgb
        params = {**LGB_PARAMS, 'random_state': seed}
        if task == 'regression':
            params['objective'] = 'regression'
        elif n_classes > 2:
            params['objective'] = 'multiclass'
            params['num_class'] = n_classes
        else:
            params['objective'] = 'binary'
        Cls = lgb.LGBMClassifier if is_clf else lgb.LGBMRegressor
        params['n_jobs'] = 1
        m = Cls(**params)
        m.fit(X_t, y_t, eval_X=X_v, eval_y=y_v,
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
        imp = m.feature_importances_.astype(float)

    total = imp.sum()
    if total > 0:
        imp = imp / total
    return imp
