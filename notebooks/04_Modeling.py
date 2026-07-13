# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 04 — Modeling & MLflow Tracking
#
# > **Hurdle Model (Two-Stage Prediction)**
# >
# > - **Stage 1 (Classification)**: Predict `P(sold_to_third_party)` for all offered lots
# > - **Stage 2 (Regression)**: Predict `log_price_detrended` (`log_price_gns − log_year_median_price_prior`)
# > - **Combined**: `E[price] = P(sold) × exp(pred_detrended + log_year_median + σ²/2)`
#
# ## Detrending Rationale
#
# Stage 2 target is **detrended**: `log_price_detrended = log_price_gns − log_year_median_price_prior`.
# This removes the +60% nominal drift (2009–2025), letting the model focus on relative horse value.
# At prediction time, the trend is re-added: `log_price_nominal = pred_detrended + log_year_median_price_prior`.
# See §3.2 in `03_FeatureEngineering.ipynb` for details.
#
# ---
#
# ## Experimental Setup
#
# | Aspect | Setting |
# |---|---|
# | **Metric** | PR-AUC (dev), AUC-ROC (report) — Stage 1 · RMSE log (opt), MAPE/MdAPE (report) — Stage 2 |
# | **Temporal Split** | Train 2009–2019 · Val 2020–2021 · Test 2022–2025 (OOT, touched once) |
# | **Reproducibility** | Seed = 42 (PYTHONHASHSEED, numpy, random) |
# | **MLflow** | Tracking URI `./mlruns/` — full hyperparameter & metric logging |
# | **Optuna** | TPE sampler, TimeSeriesSplit(4) or early-stopping eval set |
# | **Pruning** | MedianPruner on XGBoost, LightGBM, CatBoost trials |
#
# ## Models Compared
#
# | Stage 1 (Classification) | Stage 2 (Regression) |
# |---|---|
# | Logistic Regression (baseline) | Ridge Regression (baseline) |
# | Random Forest | Random Forest Regressor |
# | XGBoost (hist, n_jobs=-1) | XGBoost Regressor |
# | LightGBM (n_jobs=-1) | LightGBM Regressor |
# | CatBoost (thread_count=-1) | CatBoost Regressor |
# | **Stacking** (LR meta) | **Stacking** (Ridge meta) |

# %%


import os, sys, warnings, random, json, math, time
from datetime import datetime

# reproducibility
RANDOM_SEED = 42
os.environ["PYTHONHASHSEED"] = str(RANDOM_SEED)
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
random.seed(RANDOM_SEED)

# core
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# sklearn
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    f1_score, confusion_matrix, precision_recall_curve, roc_curve,
    mean_squared_error, r2_score, mean_absolute_error
)

# boosting frameworks
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
import xgboost as xgb
import lightgbm as lgb

# optuna + mlflow
import optuna
from optuna.integration.mlflow import MLflowCallback
from optuna.pruners import MedianPruner
from mlflow.tracking import MlflowClient
import mlflow

# project imports
from pathlib import Path
PROJECT_ROOT = Path('').resolve()
if not (PROJECT_ROOT / 'src').exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))
import joblib
from src.model_wrappers import StackingClassifierWrapper, StackingRegressorWrapper
from src.constants import TRAIN_MAX_YEAR, VAL_MIN_YEAR, VAL_MAX_YEAR, TEST_MIN_YEAR



optuna.logging.set_verbosity(optuna.logging.WARNING)
mlflow.set_tracking_uri("./mlruns")

# suppress
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

print(f"xgboost  : {xgb.__version__}")
print(f"lightgbm : {lgb.__version__}")


# %%


# ── paths ──
DATA_DIR = "../data/processed"
CLASS_PATH = f"{DATA_DIR}/classification_ready.parquet"
REG_PATH    = f"{DATA_DIR}/regression_ready.parquet"
UNIV_PATH   = f"{DATA_DIR}/inference_universe.parquet"

# ── Derive features from parquet columns ──
# feature_documentation.csv no longer exported; feature lists come from
# the parquet columns minus known metadata column sets.
REG_META = {'sold_to_third_party', 'vendor_buyback', 'sale_year', 'lot_uid',
            'log_price_gns', 'log_year_median_price_prior', 'log_price_detrended'}
CLF_META = {'sale_year', 'sold_to_third_party', 'lot_uid', 'vendor_buyback', 'lot_not_sold'}


import pyarrow.parquet as pq
clf_cols = pq.read_schema(CLASS_PATH).names
reg_cols = pq.read_schema(REG_PATH).names

features_clf = [c for c in clf_cols if c not in CLF_META]
features_reg = [c for c in reg_cols if c not in REG_META]

print(f"features_clf: {len(features_clf)}")
print(f"features_reg: {len(features_reg)}")

# ── MLflow experiments ──
MLFLOW_EXP_CLF = "stage1_classification"
MLFLOW_EXP_REG = "stage2_regression"


# %%


# Load datasets
clf_df = pd.read_parquet(CLASS_PATH)
reg_df = pd.read_parquet(REG_PATH)
univ_df = pd.read_parquet(UNIV_PATH)

print("classification_ready:", clf_df.shape)
print("regression_ready   :", reg_df.shape)
print("inference_universe :", univ_df.shape)
print("Year ranges:", clf_df['sale_year'].min(), "-", clf_df['sale_year'].max())


# %%


# ── Stage 1 splits ──
clf_train = clf_df[clf_df['sale_year'] <= TRAIN_MAX_YEAR].copy()
clf_val   = clf_df[(clf_df['sale_year'] >= VAL_MIN_YEAR) & (clf_df['sale_year'] <= VAL_MAX_YEAR)].copy()
clf_test  = clf_df[clf_df['sale_year'] >= TEST_MIN_YEAR].copy()

# ── Stage 2 splits ──
reg_train = reg_df[reg_df['sale_year'] <= TRAIN_MAX_YEAR].copy()
reg_val   = reg_df[(reg_df['sale_year'] >= VAL_MIN_YEAR) & (reg_df['sale_year'] <= VAL_MAX_YEAR)].copy()
reg_test  = reg_df[reg_df['sale_year'] >= TEST_MIN_YEAR].copy()

print("=== Stage 1 ===")
print(f"Train: {clf_train.shape[0]} rows ({clf_train['sale_year'].min()}-{clf_train['sale_year'].max()})")
print(f"Val  : {clf_val.shape[0]} rows ({clf_val['sale_year'].min()}-{clf_val['sale_year'].max()})")
print(f"Test : {clf_test.shape[0]} rows ({clf_test['sale_year'].min()}-{clf_test['sale_year'].max()})")
print("\n=== Stage 2 ===")
print(f"Train: {reg_train.shape[0]} rows ({reg_train['sale_year'].min()}-{reg_train['sale_year'].max()})")
print(f"Val  : {reg_val.shape[0]} rows ({reg_val['sale_year'].min()}-{reg_val['sale_year'].max()})")
print(f"Test : {reg_test.shape[0]} rows ({reg_test['sale_year'].min()}-{reg_test['sale_year'].max()})")
print("Sold ratio (reg_train):", reg_train['sold_to_third_party'].mean().round(3))
print("Sold ratio (reg_val)  :", reg_val['sold_to_third_party'].mean().round(3))
print("Sold ratio (reg_test) :", reg_test['sold_to_third_party'].mean().round(3))
print("\n\nSold ratio (clf_train):", clf_train['sold_to_third_party'].mean().round(3))
print("Sold ratio (clf_val)  :", clf_val['sold_to_third_party'].mean().round(3))
print("Sold ratio (clf_test) :", clf_test['sold_to_third_party'].mean().round(3))
# Ensure chronologically sorted for TimeSeriesSplit later
# FIX: sort_cols must be computed per-dataframe — 'lot' entered clf_signal_selected
# after the leakage fix (03_FeatureEngineering) but is not a regression feature,
# so reusing one shared list crashed reg_train.sort_values with KeyError('lot').
sort_cols_clf = ['sale_year'] + (['lot'] if 'lot' in clf_train.columns else [])
sort_cols_reg = ['sale_year'] + (['lot'] if 'lot' in reg_train.columns else [])
clf_train = clf_train.sort_values(by=sort_cols_clf)
reg_train = reg_train.sort_values(by=sort_cols_reg)


# %% [markdown]
# ## FAST PATH — reuse models already trained & logged in MLflow
#
# The full Optuna tuning below (~310 trials across both stages) only needs to run
# once. If FINISHED runs tagged `leakage_fix_v1=true` already exist for all 12
# top-level model names, this cell reloads every model from MLflow and rebuilds
# every variable the evaluation cells expect (predictions, σ², stacking wrapper).
# When it succeeds, skip straight to the **"Stage 1 comparison"** cell and skip all
# the individual training cells (Random Forest / XGBoost / LightGBM / CatBoost /
# Stacking, for both stages) — they are left intact below for when a real retrain
# is needed (new data, new features, or missing tagged runs).

# %%


# ── FAST_PATH decision criteria (documented here for the TFM memoria) ──
#
# FORCE_RETRAIN (manual override, priority 1):
#   True  -> always retrain, ignore every automatic check below.
#   False (default) -> proceed to the automatic checks in priority order:
#
#     a) COMPLETENESS — all 12 top-level run names (6 per stage) must have a
#        FINISHED run tagged leakage_fix_v1="true" in MLflow. Missing any one
#        of them (e.g. a stage was never trained, or a run crashed) forces a
#        retrain, because the fast path has nothing to load for that model.
#
#     b) FRESHNESS — the most recent of those 12 runs (by start_time) must be
#        younger than MAX_RUN_AGE_HOURS. This guards against silently reusing
#        a stale tuning result months later just because it happens to still
#        be tagged FINISHED — Optuna search spaces, feature sets, or code may
#        have moved on since then even if nothing else changed.
#
#     c) DATA FRESHNESS — classification_ready.parquet and regression_ready.parquet
#        must NOT have been modified (mtime) after the oldest of the 12 runs'
#        start_time. If a parquet is newer than a run, the run was trained on
#        data that has since changed (e.g. 03_FeatureEngineering re-exported
#        it) and is therefore stale regardless of its age.
#
#   FAST_PATH is only set True when (a) AND (b) AND (c) all hold. Any failure
#   falls back to the full training cells below and prints the specific reason,
#   so a from-scratch run months from now (or a reviewer's run) never silently
#   uses outdated models — and never waits ~40 min for tuning it doesn't need.

FORCE_RETRAIN = False
MAX_RUN_AGE_HOURS = 24

TOP_CLF_RUNS = {
    "baseline_logistic_regression", "random_forest_optuna", "xgboost_optuna",
    "lightgbm_optuna", "catboost_optuna", "stacking_classifier",
}
TOP_REG_RUNS = {
    "baseline_ridge_regression", "random_forest_reg_optuna", "xgboost_reg_optuna",
    "lightgbm_reg_optuna", "catboost_reg_optuna", "stacking_regressor",
}

client = MlflowClient()


def select_latest_finished_top_level_runs(experiment_id, top_run_names):
    """Return {run_name: latest tagged FINISHED MLflow run} — one per top-level name."""
    # Filter at the tracking store: the experiment contains hundreds of legacy
    # Optuna trial runs that must not be loaded merely to discard them locally.
    tagged_finished_runs = client.search_runs(
        experiment_id,
        filter_string='attributes.status = "FINISHED" AND tags.leakage_fix_v1 = "true"',
        order_by=["attributes.start_time DESC"],
    )
    candidates = [r for r in tagged_finished_runs if r.info.run_name in top_run_names]
    latest_by_name = {}
    for run in candidates:
        latest_by_name.setdefault(run.info.run_name, run)
    missing = top_run_names.difference(latest_by_name)
    if missing:
        print(f"WARNING: missing FINISHED leakage_fix_v1 runs: {sorted(missing)}")
    return latest_by_name


def _load_model(run_id, loader):
    """Load the single MLflow-3 logged model attached to a run."""
    exp_id = client.get_run(run_id).info.experiment_id
    logged = client.search_logged_models(
        experiment_ids=[exp_id], filter_string=f"source_run_id = '{run_id}'"
    )
    if not logged:
        raise RuntimeError(f"No logged model found for run_id={run_id}")
    return loader(f"models:/{logged[0].model_id}")


def _decide_fast_path():
    """Apply the FORCE_RETRAIN / completeness / freshness / data-freshness criteria above."""
    if FORCE_RETRAIN:
        return False, {}, {}, "FORCE_RETRAIN=True — retraining as requested."

    exp_clf = mlflow.get_experiment_by_name(MLFLOW_EXP_CLF)
    exp_reg = mlflow.get_experiment_by_name(MLFLOW_EXP_REG)
    clf_by_name = select_latest_finished_top_level_runs(exp_clf.experiment_id, TOP_CLF_RUNS) if exp_clf else {}
    reg_by_name = select_latest_finished_top_level_runs(exp_reg.experiment_id, TOP_REG_RUNS) if exp_reg else {}

    # (a) completeness
    missing_clf = TOP_CLF_RUNS.difference(clf_by_name)
    missing_reg = TOP_REG_RUNS.difference(reg_by_name)
    if missing_clf or missing_reg:
        missing = sorted(missing_clf | missing_reg)
        return False, clf_by_name, reg_by_name, f"Reentrenando: no se encontró run FINISHED reciente para {missing}."

    all_runs = list(clf_by_name.values()) + list(reg_by_name.values())
    start_times_ms = [r.info.start_time for r in all_runs]
    newest_start = max(start_times_ms) / 1000.0
    oldest_start = min(start_times_ms) / 1000.0

    # (b) freshness — most recent run must be within MAX_RUN_AGE_HOURS
    age_hours = (time.time() - newest_start) / 3600.0
    if age_hours > MAX_RUN_AGE_HOURS:
        return False, clf_by_name, reg_by_name, (
            f"Reentrenando: el run más reciente tiene {age_hours:.1f}h de antigüedad "
            f"(> MAX_RUN_AGE_HOURS={MAX_RUN_AGE_HOURS})."
        )

    # (c) data freshness — parquet mtime must not be newer than the oldest run
    for path in (CLASS_PATH, REG_PATH):
        parquet_mtime = os.path.getmtime(path)
        if parquet_mtime > oldest_start:
            return False, clf_by_name, reg_by_name, (
                f"Reentrenando: el parquet fue modificado después del último run "
                f"({path}, mtime={datetime.fromtimestamp(parquet_mtime)} > "
                f"run start={datetime.fromtimestamp(oldest_start)})."
            )

    return True, clf_by_name, reg_by_name, "FAST_PATH activo: runs completos, recientes y consistentes con los datos actuales."


FAST_PATH, clf_by_name, reg_by_name, _fast_path_reason = _decide_fast_path()
print(_fast_path_reason)
print(f"FAST_PATH active: {FAST_PATH}")

# %%


if FAST_PATH:
    mlflow.end_run()

    X_train = clf_train[features_clf]
    X_val   = clf_val[features_clf]
    X_test  = clf_test[features_clf]
    y_train = clf_train['sold_to_third_party']
    y_val   = clf_val['sold_to_third_party']
    y_test  = clf_test['sold_to_third_party']

    XR_train = reg_train[features_reg]
    XR_val   = reg_val[features_reg]
    XR_test  = reg_test[features_reg]
    yR_train = reg_train['log_price_detrended']
    yR_val   = reg_val['log_price_detrended']
    yR_test  = reg_test['log_price_detrended']
    lym_train = reg_train['log_year_median_price_prior']
    lym_val   = reg_val['log_year_median_price_prior']
    lym_test  = reg_test['log_year_median_price_prior']
    price_test_nominal = np.exp(reg_test['log_price_gns'])

    # ── Stage 1 base models ──
    lr        = _load_model(clf_by_name["baseline_logistic_regression"].info.run_id, mlflow.sklearn.load_model)
    rf_best   = _load_model(clf_by_name["random_forest_optuna"].info.run_id, mlflow.sklearn.load_model)
    xgb_best  = _load_model(clf_by_name["xgboost_optuna"].info.run_id, mlflow.xgboost.load_model)
    lgbm_best = _load_model(clf_by_name["lightgbm_optuna"].info.run_id, mlflow.lightgbm.load_model)
    cb_best   = _load_model(clf_by_name["catboost_optuna"].info.run_id, mlflow.catboost.load_model)
    meta_clf  = _load_model(clf_by_name["stacking_classifier"].info.run_id, mlflow.sklearn.load_model)

    prob_val,      prob_test      = lr.predict_proba(X_val)[:, 1],        lr.predict_proba(X_test)[:, 1]
    prob_val_rf,   prob_test_rf   = rf_best.predict_proba(X_val)[:, 1],   rf_best.predict_proba(X_test)[:, 1]
    prob_val_xgb,  prob_test_xgb  = xgb_best.predict_proba(X_val)[:, 1],  xgb_best.predict_proba(X_test)[:, 1]
    prob_val_lgbm, prob_test_lgbm = lgbm_best.predict_proba(X_val)[:, 1], lgbm_best.predict_proba(X_test)[:, 1]
    prob_val_cb,   prob_test_cb   = cb_best.predict_proba(X_val)[:, 1],   cb_best.predict_proba(X_test)[:, 1]

    Z_val_clf  = np.column_stack([prob_val_rf,  prob_val_xgb,  prob_val_lgbm,  prob_val_cb])
    Z_test_clf = np.column_stack([prob_test_rf, prob_test_xgb, prob_test_lgbm, prob_test_cb])
    prob_val_stk  = meta_clf.predict_proba(Z_val_clf)[:, 1]
    prob_test_stk = meta_clf.predict_proba(Z_test_clf)[:, 1]

    roc_val   = roc_auc_score(y_val, prob_val)
    pr_val    = average_precision_score(y_val, prob_val)
    brier_val = brier_score_loss(y_val, prob_val)
    print(f"LR  | Val  ROC-AUC={roc_val:.4f}  PR-AUC={pr_val:.4f}  Brier={brier_val:.4f}")

    # ── Stage 2 base models ──
    ridge       = _load_model(reg_by_name["baseline_ridge_regression"].info.run_id, mlflow.sklearn.load_model)
    rf_best_r   = _load_model(reg_by_name["random_forest_reg_optuna"].info.run_id, mlflow.sklearn.load_model)
    xgb_best_r  = _load_model(reg_by_name["xgboost_reg_optuna"].info.run_id, mlflow.xgboost.load_model)
    lgbm_best_r = _load_model(reg_by_name["lightgbm_reg_optuna"].info.run_id, mlflow.lightgbm.load_model)
    cb_best_r   = _load_model(reg_by_name["catboost_reg_optuna"].info.run_id, mlflow.catboost.load_model)
    meta_reg    = _load_model(reg_by_name["stacking_regressor"].info.run_id, mlflow.sklearn.load_model)

    pred_val_r      = ridge.predict(XR_val)
    pred_val_rf_r   = rf_best_r.predict(XR_val)
    pred_val_xgb_r  = xgb_best_r.predict(XR_val)
    pred_val_lgbm_r = lgbm_best_r.predict(XR_val)
    pred_val_cb_r   = cb_best_r.predict(XR_val)

    pred_test_rf_r   = rf_best_r.predict(XR_test)
    pred_test_xgb_r  = xgb_best_r.predict(XR_test)
    pred_test_lgbm_r = lgbm_best_r.predict(XR_test)
    pred_test_cb_r   = cb_best_r.predict(XR_test)

    Z_val_reg  = np.column_stack([pred_val_rf_r,  pred_val_xgb_r,  pred_val_lgbm_r,  pred_val_cb_r])
    Z_test_reg = np.column_stack([pred_test_rf_r, pred_test_xgb_r, pred_test_lgbm_r, pred_test_cb_r])
    pred_val_stk_r  = meta_reg.predict(Z_val_reg)
    pred_test_stk_r = meta_reg.predict(Z_test_reg)

    sigma2_ridge = np.var(yR_val - pred_val_r)
    sigma2_rf    = np.var(yR_val - pred_val_rf_r)
    sigma2_xgbr  = float(np.var(yR_val - pred_val_xgb_r))
    sigma2_lgbmr = float(np.var(yR_val - pred_val_lgbm_r))
    sigma2_cb    = np.var(yR_val - pred_val_cb_r)
    sigma2_stkr  = float(np.var(yR_val - pred_val_stk_r))

    rmse_val = np.sqrt(np.mean((yR_val - pred_val_r)**2))
    r2_val   = ridge.score(XR_val, yR_val)
    print(f"Ridge | Val  RMSE_detrended={rmse_val:.4f}  R²={r2_val:.4f}  sigma²={sigma2_ridge:.4f}")

    stacking_reg_wrapper = StackingRegressorWrapper(
        base_models={"rf": rf_best_r, "xgb": xgb_best_r, "lgbm": lgbm_best_r, "cb": cb_best_r},
        meta=meta_reg,
        base_keys=["rf", "xgb", "lgbm", "cb"],
    )

    print("FAST PATH complete — skip to the 'Stage 1 comparison' cell below.")
else:
    print("FAST PATH inactive (missing tagged MLflow runs) — run the full training cells below.")


# %% [markdown]
# # Stage 1 — Classification: P(sold_to_third_party)
#
# > **If FAST_PATH is active above, these training cells are optional** — skip to
# > "Stage 1 comparison" further down. They remain here for reproducibility and for
# > when a real retrain is needed.
#
# ## Strategy
#
# Six models are trained and compared:
#
# 1. **Logistic Regression** — calibrated baseline (balanced weights, saga solver)
# 2. **Random Forest** — 25 Optuna trials, 4-fold temporal CV on PR-AUC, parallel via `n_jobs=-1`
# 3. **XGBoost** — 50 Optuna trials, hist tree method, early stopping + MedianPruner, class weight via `scale_pos_weight`
# 4. **LightGBM** — 50 Optuna trials, native PR-AUC eval metric, early stopping + MedianPruner
# 5. **CatBoost** — 30 Optuna trials, auto-class-weights, temporal 80/20 eval for early stopping + MedianPruner
# 6. **Stacking Classifier** — val-based meta-learner (Logistic Regression) over the four tree-model predictions; avoids OOF to preserve temporal integrity

# %%


mlflow.end_run()
mlflow.set_experiment(MLFLOW_EXP_CLF)

X_train = clf_train[features_clf]
X_val   = clf_val[features_clf]
X_test  = clf_test[features_clf]
y_train = clf_train['sold_to_third_party']
y_val   = clf_val['sold_to_third_party']
y_test  = clf_test['sold_to_third_party']

with mlflow.start_run(run_name="baseline_logistic_regression", tags={"leakage_fix_v1": "true"}):
    # saga converges faster than lbfgs on large datasets with many features
    lr = LogisticRegression(class_weight='balanced', max_iter=5000,
                             solver='saga', random_state=RANDOM_SEED, C=1.0)
    lr.fit(X_train, y_train)

    prob_val  = lr.predict_proba(X_val)[:, 1]
    prob_test = lr.predict_proba(X_test)[:, 1]

    roc_val   = roc_auc_score(y_val, prob_val)
    pr_val    = average_precision_score(y_val, prob_val)
    brier_val = brier_score_loss(y_val, prob_val)

    mlflow.log_params({"C": 1.0, "solver": "saga", "class_weight": "balanced", "model": "LogisticRegression"})
    mlflow.log_metrics({"val_roc_auc": roc_val, "val_pr_auc": pr_val, "val_brier": brier_val})
    mlflow.sklearn.log_model(lr, "model")

    print(f"LR  | Val  ROC-AUC={roc_val:.4f}  PR-AUC={pr_val:.4f}  Brier={brier_val:.4f}")


# %%


if not FAST_PATH:
    def objective_rf(trial):
        n_estimators = trial.suggest_int("n_estimators", 100, 600)
        max_depth = trial.suggest_int("max_depth", 4, 20)
        min_samples_split = trial.suggest_int("min_samples_split", 2, 20)
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 10)
        max_features = trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5])

        rf = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth if max_depth < 20 else None,
            min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
            max_features=max_features, class_weight="balanced",
            random_state=RANDOM_SEED, n_jobs=-1,
        )
        tscv = TimeSeriesSplit(n_splits=4)
        scores = cross_val_score(rf, clf_train[features_clf], y_train,
                                  cv=tscv, scoring="average_precision", n_jobs=1)
        return scores.mean()

    mlflow.end_run()
    mlflow.set_experiment(MLFLOW_EXP_CLF)
    _exp_id_clf = mlflow.get_experiment_by_name(MLFLOW_EXP_CLF).experiment_id
    mlf_cb = MLflowCallback(
        metric_name="val_pr_auc",
        mlflow_kwargs={"nested": True, "experiment_id": _exp_id_clf}
    )

    with mlflow.start_run(run_name="random_forest_optuna", tags={"leakage_fix_v1": "true"}) as run:
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
        study.optimize(objective_rf, n_trials=25, callbacks=[mlf_cb])

        best = study.best_params
        mlflow.log_params({"model": "RandomForest", **best})
        print("Best RF params:", best)

        rf_best = RandomForestClassifier(
            n_estimators=best["n_estimators"],
            max_depth=best["max_depth"] if best["max_depth"] < 20 else None,
            min_samples_split=best["min_samples_split"],
            min_samples_leaf=best["min_samples_leaf"],
            max_features=best["max_features"],
            class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1,
        )
        rf_best.fit(X_train, y_train)

        prob_val_rf  = rf_best.predict_proba(X_val)[:, 1]
        prob_test_rf = rf_best.predict_proba(X_test)[:, 1]

        roc_val_rf   = roc_auc_score(y_val, prob_val_rf)
        pr_val_rf    = average_precision_score(y_val, prob_val_rf)
        brier_val_rf = brier_score_loss(y_val, prob_val_rf)

        mlflow.log_metrics({"val_roc_auc": roc_val_rf, "val_pr_auc": pr_val_rf, "val_brier": brier_val_rf})
        mlflow.sklearn.log_model(rf_best, "model")

        print(f"RF  | Val  ROC-AUC={roc_val_rf:.4f}  PR-AUC={pr_val_rf:.4f}  Brier={brier_val_rf:.4f}")


# %%


if not FAST_PATH:
    # ── XGBoost (Stage 1) — CPU multi-thread, hist tree method, early stopping ──
    _split_idx_clf = int(len(X_train) * 0.8)
    _yr_train = clf_train['sale_year']
    assert _yr_train.iloc[:_split_idx_clf].max() <= _yr_train.iloc[_split_idx_clf:].min(), \
        "XGBoost split violates temporal order"

    X_tr_xgb, X_ev_xgb = X_train.iloc[:_split_idx_clf], X_train.iloc[_split_idx_clf:]
    y_tr_xgb, y_ev_xgb = y_train.iloc[:_split_idx_clf], y_train.iloc[_split_idx_clf:]
    _scale_pos = (y_tr_xgb == 0).sum() / max((y_tr_xgb == 1).sum(), 1)

    def objective_xgb(trial):
        params = {
            "n_estimators":     trial.suggest_int("n_estimators", 200, 1000),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth":        trial.suggest_int("max_depth", 3, 10),
            "reg_lambda":       trial.suggest_float("reg_lambda", 0.1, 10, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        }
        pruning_cb = optuna.integration.XGBoostPruningCallback(trial, "validation_0-aucpr")
        model = xgb.XGBClassifier(
            **params,
            tree_method="hist", device="cpu", n_jobs=-1,
            scale_pos_weight=_scale_pos, eval_metric="aucpr",
            random_state=RANDOM_SEED, early_stopping_rounds=30, verbosity=0,
            callbacks=[pruning_cb],
        )
        model.fit(X_tr_xgb, y_tr_xgb, eval_set=[(X_ev_xgb, y_ev_xgb)], verbose=False)
        prob = model.predict_proba(X_ev_xgb)[:, 1]
        return average_precision_score(y_ev_xgb, prob)

    mlflow.end_run()
    mlflow.set_experiment(MLFLOW_EXP_CLF)
    _exp_id_clf = mlflow.get_experiment_by_name(MLFLOW_EXP_CLF).experiment_id
    mlf_cb_xgb = MLflowCallback(
        metric_name="val_pr_auc",
        mlflow_kwargs={"nested": True, "experiment_id": _exp_id_clf}
    )

    with mlflow.start_run(run_name="xgboost_optuna", tags={"leakage_fix_v1": "true"}) as run:
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=20),
        )
        study.optimize(objective_xgb, n_trials=50, callbacks=[mlf_cb_xgb])

        bp_xgb = study.best_params
        mlflow.log_params({"model": "XGBoost", **bp_xgb})
        print("Best XGB params:", bp_xgb)

        xgb_best = xgb.XGBClassifier(
            **bp_xgb,
            tree_method="hist", device="cpu", n_jobs=-1,
            scale_pos_weight=_scale_pos, eval_metric="aucpr",
            random_state=RANDOM_SEED, verbosity=0,
        )
        xgb_best.fit(X_train, y_train, verbose=False)

        prob_val_xgb  = xgb_best.predict_proba(X_val)[:, 1]
        prob_test_xgb = xgb_best.predict_proba(X_test)[:, 1]

        roc_val_xgb   = roc_auc_score(y_val, prob_val_xgb)
        pr_val_xgb    = average_precision_score(y_val, prob_val_xgb)
        brier_val_xgb = brier_score_loss(y_val, prob_val_xgb)

        mlflow.log_metrics({"val_roc_auc": roc_val_xgb, "val_pr_auc": pr_val_xgb, "val_brier": brier_val_xgb})
        mlflow.xgboost.log_model(xgb_best, "model")

        print(f"XGB | Val  ROC-AUC={roc_val_xgb:.4f}  PR-AUC={pr_val_xgb:.4f}  Brier={brier_val_xgb:.4f}")


# %%


if not FAST_PATH:
    # ── LightGBM (Stage 1) — CPU multi-thread, native PR-AUC eval ──
    def objective_lgbm(trial):
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 200, 1000),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves":        trial.suggest_int("num_leaves", 20, 300),
            "reg_lambda":        trial.suggest_float("reg_lambda", 0.1, 10, log=True),
            "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        }
        pruning_cb = optuna.integration.LightGBMPruningCallback(trial, "average_precision")
        model = lgb.LGBMClassifier(
            **params,
            objective="binary", metric="average_precision",
            class_weight="balanced", random_state=RANDOM_SEED,
            n_jobs=-1, subsample_freq=1, verbose=-1,
        )
        model.fit(
            X_tr_xgb, y_tr_xgb,
            eval_set=[(X_ev_xgb, y_ev_xgb)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(30, verbose=False), pruning_cb],
        )
        prob = model.predict_proba(X_ev_xgb)[:, 1]
        return average_precision_score(y_ev_xgb, prob)

    mlflow.end_run()
    mlflow.set_experiment(MLFLOW_EXP_CLF)
    _exp_id_clf = mlflow.get_experiment_by_name(MLFLOW_EXP_CLF).experiment_id
    mlf_cb_lgbm = MLflowCallback(
        metric_name="val_pr_auc",
        mlflow_kwargs={"nested": True, "experiment_id": _exp_id_clf}
    )

    with mlflow.start_run(run_name="lightgbm_optuna", tags={"leakage_fix_v1": "true"}) as run:
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=20),
        )
        study.optimize(objective_lgbm, n_trials=50, callbacks=[mlf_cb_lgbm])

        bp_lgbm = study.best_params
        mlflow.log_params({"model": "LightGBM", **bp_lgbm})
        print("Best LGBM params:", bp_lgbm)

        lgbm_best = lgb.LGBMClassifier(
            **bp_lgbm,
            objective="binary", class_weight="balanced",
            random_state=RANDOM_SEED, n_jobs=-1, subsample_freq=1, verbose=-1,
        )
        lgbm_best.fit(X_train, y_train)

        prob_val_lgbm  = lgbm_best.predict_proba(X_val)[:, 1]
        prob_test_lgbm = lgbm_best.predict_proba(X_test)[:, 1]

        roc_val_lgbm   = roc_auc_score(y_val, prob_val_lgbm)
        pr_val_lgbm    = average_precision_score(y_val, prob_val_lgbm)
        brier_val_lgbm = brier_score_loss(y_val, prob_val_lgbm)

        mlflow.log_metrics({"val_roc_auc": roc_val_lgbm, "val_pr_auc": pr_val_lgbm, "val_brier": brier_val_lgbm})
        mlflow.lightgbm.log_model(lgbm_best, "model")

        print(f"LGBM | Val  ROC-AUC={roc_val_lgbm:.4f}  PR-AUC={pr_val_lgbm:.4f}  Brier={brier_val_lgbm:.4f}")


# %%


if not FAST_PATH:
    def objective_cb(trial):
        iterations = trial.suggest_int("iterations", 200, 1000)
        learning_rate = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        depth = trial.suggest_int("depth", 4, 10)
        l2_leaf_reg = trial.suggest_float("l2_leaf_reg", 1, 10, log=True)
        bagging_temp = trial.suggest_float("bagging_temperature", 0.0, 1.0)

        split_idx = int(len(X_train) * 0.8)
        X_tr, X_ev = X_train.iloc[:split_idx], X_train.iloc[split_idx:]
        y_tr, y_ev = y_train.iloc[:split_idx], y_train.iloc[split_idx:]

        train_years = clf_train['sale_year']
        first_half_max = train_years.iloc[:split_idx].max()
        second_half_min = train_years.iloc[split_idx:].min()
        assert first_half_max <= second_half_min, (
            f"CatBoost split violates temporal order: "
            f"first 80% max year={first_half_max}, last 20% min year={second_half_min}"
        )

        cb = CatBoostClassifier(
            iterations=iterations, learning_rate=learning_rate, depth=depth,
            l2_leaf_reg=l2_leaf_reg, bagging_temperature=bagging_temp,
            loss_function="Logloss", eval_metric="AUC",
            random_seed=RANDOM_SEED, verbose=False, thread_count=-1,
            auto_class_weights="Balanced", early_stopping_rounds=50,
        )
        cb.fit(X_tr, y_tr, eval_set=(X_ev, y_ev), use_best_model=True)
        return cb.best_score_['validation']['AUC']

    mlflow.end_run()
    mlflow.set_experiment(MLFLOW_EXP_CLF)
    _exp_id_clf = mlflow.get_experiment_by_name(MLFLOW_EXP_CLF).experiment_id
    mlf_cb_clf = MLflowCallback(
        metric_name="val_pr_auc",
        mlflow_kwargs={"nested": True, "experiment_id": _exp_id_clf}
    )

    with mlflow.start_run(run_name="catboost_optuna", tags={"leakage_fix_v1": "true"}) as run:
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=20),
        )
        study.optimize(objective_cb, n_trials=30, callbacks=[mlf_cb_clf])

        best_cb = study.best_params
        mlflow.log_params({"model": "CatBoost", **best_cb})
        print("Best CB params:", best_cb)

        cb_best = CatBoostClassifier(
            iterations=best_cb["iterations"], learning_rate=best_cb["learning_rate"],
            depth=best_cb["depth"], l2_leaf_reg=best_cb["l2_leaf_reg"],
            bagging_temperature=best_cb["bagging_temperature"],
            loss_function="Logloss", eval_metric="AUC",
            random_seed=RANDOM_SEED, verbose=False, thread_count=-1,
            auto_class_weights="Balanced", early_stopping_rounds=50,
        )
        cb_best.fit(X_train, y_train, verbose=False)

        prob_val_cb  = cb_best.predict_proba(X_val)[:, 1]
        prob_test_cb = cb_best.predict_proba(X_test)[:, 1]

        roc_val_cb   = roc_auc_score(y_val, prob_val_cb)
        pr_val_cb    = average_precision_score(y_val, prob_val_cb)
        brier_val_cb = brier_score_loss(y_val, prob_val_cb)

        mlflow.log_metrics({"val_roc_auc": roc_val_cb, "val_pr_auc": pr_val_cb, "val_brier": brier_val_cb})
        mlflow.catboost.log_model(cb_best, "model")

        print(f"CatBoost | Val  ROC-AUC={roc_val_cb:.4f}  PR-AUC={pr_val_cb:.4f}  Brier={brier_val_cb:.4f}")


# %%


if not FAST_PATH:
    # ── Stage 1 Stacking — val-based, temporal-clean ──
    # Base models trained on TRAIN; their VAL predictions become meta-features for an LR meta-learner.
    # Avoids OOF (which would leak across temporal folds) while still letting the meta-learner
    # learn optimal weights between base models.

    base_clf_runs = {
        "rf":   prob_val_rf,
        "xgb":  prob_val_xgb,
        "lgbm": prob_val_lgbm,
        "cb":   prob_val_cb,
    }
    base_clf_test = {
        "rf":   prob_test_rf,
        "xgb":  prob_test_xgb,
        "lgbm": prob_test_lgbm,
        "cb":   prob_test_cb,
    }

    Z_val_clf  = np.column_stack([base_clf_runs[k]  for k in ["rf", "xgb", "lgbm", "cb"]])
    Z_test_clf = np.column_stack([base_clf_test[k] for k in ["rf", "xgb", "lgbm", "cb"]])

    mlflow.end_run()
    mlflow.set_experiment(MLFLOW_EXP_CLF)
    with mlflow.start_run(run_name="stacking_classifier", tags={"leakage_fix_v1": "true"}):
        meta_clf = LogisticRegression(max_iter=2000, random_state=RANDOM_SEED)
        meta_clf.fit(Z_val_clf, y_val)

        prob_val_stk  = meta_clf.predict_proba(Z_val_clf)[:, 1]
        prob_test_stk = meta_clf.predict_proba(Z_test_clf)[:, 1]

        roc_val_stk   = roc_auc_score(y_val, prob_val_stk)
        pr_val_stk    = average_precision_score(y_val, prob_val_stk)
        brier_val_stk = brier_score_loss(y_val, prob_val_stk)

        weights = dict(zip(["rf", "xgb", "lgbm", "cb"], meta_clf.coef_[0].round(4)))
        mlflow.log_params({"model": "StackingClassifier", "meta": "LogisticRegression", **{f"w_{k}": v for k, v in weights.items()}})
        mlflow.log_metrics({"val_roc_auc": roc_val_stk, "val_pr_auc": pr_val_stk, "val_brier": brier_val_stk})
        mlflow.sklearn.log_model(meta_clf, "model")

        print(f"Stacking | Val  ROC-AUC={roc_val_stk:.4f}  PR-AUC={pr_val_stk:.4f}  Brier={brier_val_stk:.4f}")
        print(f"Meta-learner weights: {weights}")


# %%


# Stage 1 comparison — val metrics only (test set touched once in final eval cell)
# IMPORTANT: filter out nested Optuna trial runs — keep only the 6 top-level.
TOP_CLF_RUNS = {
    "baseline_logistic_regression",
    "random_forest_optuna",
    "xgboost_optuna",
    "lightgbm_optuna",
    "catboost_optuna",
    "stacking_classifier",
}

client = MlflowClient()


def select_latest_finished_top_level_runs(experiment_id, top_run_names):
    """Return one tagged FINISHED MLflow run per top-level name, newest first."""
    # Filter at the tracking store: the experiment contains hundreds of legacy
    # Optuna runs that must not be loaded merely to discard them locally.
    tagged_finished_runs = client.search_runs(
        experiment_id,
        filter_string='attributes.status = "FINISHED" AND tags.leakage_fix_v1 = "true"',
        order_by=["attributes.start_time DESC"],
    )
    candidates = [
        run
        for run in tagged_finished_runs
        if run.info.run_name in top_run_names
    ]

    latest_by_name = {}
    for run in candidates:
        latest_by_name.setdefault(run.info.run_name, run)

    missing = top_run_names.difference(latest_by_name)
    if missing:
        print(f"WARNING: missing FINISHED leakage_fix_v1 runs: {sorted(missing)}")

    return list(latest_by_name.values())


exp = client.get_experiment_by_name(MLFLOW_EXP_CLF)
# A re-run may leave multiple tagged runs with the same name.  Select only the
# most recent FINISHED instance of each model; keep all historical runs in MLflow.
runs = select_latest_finished_top_level_runs(exp.experiment_id, TOP_CLF_RUNS)

data = []
for r in runs:
    p = r.data.params
    m = r.data.metrics
    data.append({
        "run": r.info.run_name,
        "model": p.get("model", "?"),
        "val_roc_auc": round(m.get("val_roc_auc", 0), 4),
        "val_pr_auc":  round(m.get("val_pr_auc", 0), 4),
        "val_brier":   round(m.get("val_brier", float("nan")), 4),
    })

display(pd.DataFrame(data).sort_values("val_pr_auc", ascending=False))


# %%


# Determine the Stage 1 winner by validation Brier score (lower is better).
# In this hurdle model, P(sold_to_third_party) continuously weights the Stage 2
# conditional price to produce expected price. Probability calibration therefore
# matters more for the final product than pure ranking discrimination (PR-AUC).

stacking_clf_wrapper = StackingClassifierWrapper(
    base_models={"rf": rf_best, "xgb": xgb_best, "lgbm": lgbm_best, "cb": cb_best},
    meta=meta_clf,
    base_keys=["rf", "xgb", "lgbm", "cb"],
)

all_clf_candidates = {
    "baseline_logistic_regression": (prob_val,      prob_test,      lr,                   True),
    "random_forest_optuna":         (prob_val_rf,   prob_test_rf,   rf_best,              False),
    "xgboost_optuna":               (prob_val_xgb,  prob_test_xgb,  xgb_best,             False),
    "lightgbm_optuna":              (prob_val_lgbm, prob_test_lgbm, lgbm_best,            False),
    "catboost_optuna":              (prob_val_cb,   prob_test_cb,   cb_best,              False),
    "stacking_classifier":          (prob_val_stk,  prob_test_stk,  stacking_clf_wrapper, True),
}

# ── Calibration-first selection: Brier is the primary Stage 1 metric ──
_brier_in_memory = {
    name: brier_score_loss(y_val, values[0])
    for name, values in all_clf_candidates.items()
}
best_run_name = min(_brier_in_memory, key=_brier_in_memory.get)
print(f"Best Stage 1 model (minimum val Brier): {best_run_name} "
      f"(Brier={_brier_in_memory[best_run_name]:.4f})")

# Look up MLflow run for run_id export (Cell 30)
best_run = next((r for r in runs if r.info.run_name == best_run_name), None)

best_prob_val, best_prob_test, clf_best_artifact, already_calibrated = all_clf_candidates[best_run_name]

if not already_calibrated:
    print("Calibrating with isotonic regression...")
    clf_calibrated = CalibratedClassifierCV(clf_best_artifact, method="isotonic", cv=3)
    clf_calibrated.fit(X_val, y_val)
    best_prob_val_cal  = clf_calibrated.predict_proba(X_val)[:, 1]
    best_prob_test_cal = clf_calibrated.predict_proba(X_test)[:, 1]
    clf_final = clf_calibrated

    brier_before = brier_score_loss(y_val, best_prob_val)
    brier_after  = brier_score_loss(y_val, best_prob_val_cal)
    print(f"Brier (val): {brier_before:.4f} -> {brier_after:.4f}")
    best_prob_val, best_prob_test = best_prob_val_cal, best_prob_test_cal
else:
    print(f"{best_run_name} already calibrated — skipping.")
    clf_final = clf_best_artifact


# %%


# Youden's J threshold on val set — using RAW winner probabilities (not calibrated)
prob_val_winner = clf_best_artifact.predict_proba(X_val)[:, 1]
fpr, tpr, thresholds = roc_curve(y_val, prob_val_winner)
j_scores = tpr - fpr
best_idx = np.argmax(j_scores)
threshold_youden = thresholds[best_idx]
youden_j = j_scores[best_idx]

# F1 curve for comparison
f1s = [f1_score(y_val, (prob_val_winner >= t).astype(int)) for t in thresholds]
best_f1_idx = np.nanargmax(f1s)

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].plot(fpr, tpr, label="ROC curve")
ax[0].scatter(fpr[best_idx], tpr[best_idx], c="red", zorder=5, label=f"Youden J={youden_j:.3f}")
ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR")
ax[0].set_title("ROC Curve (Val)"); ax[0].legend(); ax[0].grid(True)

ax[1].plot(thresholds, f1s, label="F1"); ax[1].axvline(threshold_youden, color="r", linestyle="--", label=f"Youden thr={threshold_youden:.3f}")
ax[1].set_xlabel("Threshold"); ax[1].set_ylabel("F1"); ax[1].set_xlim(0, 1); ax[1].set_title("F1 vs Threshold (Val)"); ax[1].legend(); ax[1].grid(True)
plt.tight_layout(); plt.show()

print(f"Threshold Youden: {threshold_youden:.4f}   J={youden_j:.4f}")


# %%


# ── Stage 1 Final Evaluation on TEST OOT — using RAW winner (not calibrated) ──
prob_test_winner = clf_best_artifact.predict_proba(X_test)[:, 1]
pred_test = (prob_test_winner >= threshold_youden).astype(int)

roc_test_final = roc_auc_score(y_test, prob_test_winner)
pr_test_final  = average_precision_score(y_test, prob_test_winner)
f1_test_final  = f1_score(y_test, pred_test)
brier_test_final = brier_score_loss(y_test, prob_test_winner)

print("=" * 50)
print("STAGE 1 — Test OOT Evaluation")
print("=" * 50)
print(f"ROC-AUC : {roc_test_final:.4f}")
print(f"PR-AUC  : {pr_test_final:.4f}")
print(f"F1 (thr={threshold_youden:.3f}) : {f1_test_final:.4f}")
print(f"Brier   : {brier_test_final:.4f}")
print()
print("Confusion matrix:")
print(confusion_matrix(y_test, pred_test))


# %%


# ═══ Ablation — Stage 1: All models on OOT (2022-2025) ═══
from sklearn.metrics import recall_score, precision_score

models_clf_oot = {
    "Random Forest": prob_test_rf,
    "XGBoost":       prob_test_xgb,
    "LightGBM":      prob_test_lgbm,
    "CatBoost":      prob_test_cb,
    "Stacking (4)":  prob_test_stk,
}

rows = []
for name, probs in models_clf_oot.items():
    preds = (probs >= threshold_youden).astype(int)
    rows.append({
        "Model": name,
        "AUC-ROC": roc_auc_score(y_test, probs),
        "AUC-PR":  average_precision_score(y_test, probs),
        "Brier":   brier_score_loss(y_test, probs),
        "F1":      f1_score(y_test, preds),
        "Precision": precision_score(y_test, preds, zero_division=0),
        "Recall":  recall_score(y_test, preds, zero_division=0),
    })

abl_clf = pd.DataFrame(rows).sort_values("AUC-PR", ascending=False)
non_stk = abl_clf[abl_clf["Model"] != "Stacking (4)"]
best = non_stk.iloc[0]
stk  = abl_clf[abl_clf["Model"] == "Stacking (4)"].iloc[0]

print("═" * 75)
print("   ABLATION — Stage 1 (OOT 2022-2025)")
print(abl_clf.to_string(index=False))
print(f"\nBest single: {best['Model']} (AUC-PR={best['AUC-PR']:.4f})")
print(f"Stacking Δ AUC-PR: {stk['AUC-PR'] - best['AUC-PR']:+.4f}")


# ## Stage 2 — Regression: log_price_gns
# 
# ### Strategy
# 
# Six models are trained on the regression subset (lots with recorded price) and compared on validation RMSE:
# 
# 1. **Ridge Regression** — calibrated baseline (σ² estimated from out-of-sample residuals)
# 2. **Random Forest Regressor** — 25 Optuna trials, 4-fold temporal CV on RMSE
# 3. **XGBoost Regressor** — 50 Optuna trials, hist tree method, early stopping + MedianPruner
# 4. **LightGBM Regressor** — 50 Optuna trials, RMSE eval metric, early stopping + MedianPruner
# 5. **CatBoost Regressor** — 30 Optuna trials, temporal 80/20 eval for early stopping + MedianPruner
# 6. **Stacking Regressor** — Ridge meta-learner over the top 4 tree-model predictions on validation set
# 
# ### Important Notes
# 
# - Stage 2 is evaluated **only on sold lots** (`sold_to_third_party == True`) in the test set
# - σ² (residual variance) is estimated from out-of-sample validation predictions — never from training data
# - Nominal price is computed as `exp(log_pred + σ² / 2)` (log-normal bias correction)

# %%


# ── Stage 2: Regression target = log_price_detrended ──
# log_price_detrended = log_price_gns − log_year_median_price_prior
# This removes the 78% nominal market drift, letting the model focus on
# relative horse value. The trend is re-added at prediction time.
# log_year_median_price_prior is available in the dataset for re-addition.
XR_train = reg_train[features_reg]
XR_val   = reg_val[features_reg]
XR_test  = reg_test[features_reg]
yR_train = reg_train['log_price_detrended']
yR_val   = reg_val['log_price_detrended']
yR_test  = reg_test['log_price_detrended']

# Keep trend column for prediction re-addition
lym_train = reg_train['log_year_median_price_prior']
lym_val   = reg_val['log_year_median_price_prior']
lym_test  = reg_test['log_year_median_price_prior']

# Actual test prices (raw GNS) — for benchmark comparison only
price_test_nominal = np.exp(reg_test['log_price_gns'])

mlflow.end_run()
mlflow.set_experiment(MLFLOW_EXP_REG)
with mlflow.start_run(run_name="baseline_ridge_regression", tags={"leakage_fix_v1": "true"}):
    alpha = 1.0
    ridge = Ridge(alpha=alpha, random_state=RANDOM_SEED)
    ridge.fit(XR_train, yR_train)

    pred_val_r = ridge.predict(XR_val)
    rmse_val   = np.sqrt(np.mean((yR_val - pred_val_r)**2))
    r2_val     = ridge.score(XR_val, yR_val)
    sigma2_ridge = np.var(yR_val - pred_val_r)

    mlflow.log_params({"alpha": alpha, "model": "Ridge"})
    mlflow.log_metrics({"val_rmse_log": rmse_val, "val_r2": r2_val})
    mlflow.sklearn.log_model(ridge, "model")

    print(f"Ridge | Val  RMSE_detrended={rmse_val:.4f}  R²={r2_val:.4f}  sigma²={sigma2_ridge:.4f}")


# %%


if not FAST_PATH:
    def objective_rf_reg(trial):
        n_estimators = trial.suggest_int("n_estimators", 100, 600)
        max_depth = trial.suggest_int("max_depth", 4, 20)
        min_samples_split = trial.suggest_int("min_samples_split", 2, 20)
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 10)
        max_features = trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5])

        rf = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth if max_depth < 20 else None,
            min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
            max_features=max_features, random_state=RANDOM_SEED, n_jobs=-1,
        )
        tscv = TimeSeriesSplit(n_splits=4)
        scores = -cross_val_score(rf, XR_train, yR_train, cv=tscv,
                                   scoring="neg_root_mean_squared_error", n_jobs=1)
        return scores.mean()

    mlflow.end_run()
    mlflow.set_experiment(MLFLOW_EXP_REG)
    _exp_id_reg = mlflow.get_experiment_by_name(MLFLOW_EXP_REG).experiment_id
    mlf_cb_reg = MLflowCallback(
        metric_name="val_rmse_log",
        mlflow_kwargs={"nested": True, "experiment_id": _exp_id_reg}
    )

    with mlflow.start_run(run_name="random_forest_reg_optuna", tags={"leakage_fix_v1": "true"}):
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
        study.optimize(objective_rf_reg, n_trials=25, callbacks=[mlf_cb_reg])

        bp = study.best_params
        mlflow.log_params({"model": "RandomForestRegressor", **bp})

        rf_best_r = RandomForestRegressor(
            n_estimators=bp["n_estimators"], max_depth=bp["max_depth"] if bp["max_depth"] < 20 else None,
            min_samples_split=bp["min_samples_split"], min_samples_leaf=bp["min_samples_leaf"],
            max_features=bp["max_features"], random_state=RANDOM_SEED, n_jobs=-1
        )
        rf_best_r.fit(XR_train, yR_train)

        pred_val_rf_r = rf_best_r.predict(XR_val)
        rmse_val_rf   = np.sqrt(np.mean((yR_val - pred_val_rf_r)**2))
        r2_val_rf     = rf_best_r.score(XR_val, yR_val)
        sigma2_rf     = np.var(yR_val - pred_val_rf_r)

        mlflow.log_metrics({"val_rmse_log": rmse_val_rf, "val_r2": r2_val_rf})
        mlflow.sklearn.log_model(rf_best_r, "model")

        print(f"RF-Reg | Val  RMSE={rmse_val_rf:.4f}  R²={r2_val_rf:.4f}")


# %%


if not FAST_PATH:
    # ── XGBoost (Stage 2) — CPU multi-thread, hist tree method, early stopping ──
    _split_idx_reg = int(len(XR_train) * 0.8)
    _yr_reg = reg_train['sale_year']
    assert _yr_reg.iloc[:_split_idx_reg].max() <= _yr_reg.iloc[_split_idx_reg:].min(), \
        "XGBoost reg split violates temporal order"

    XR_tr, XR_ev = XR_train.iloc[:_split_idx_reg], XR_train.iloc[_split_idx_reg:]
    yR_tr, yR_ev = yR_train.iloc[:_split_idx_reg], yR_train.iloc[_split_idx_reg:]

    def objective_xgb_reg(trial):
        params = {
            "n_estimators":     trial.suggest_int("n_estimators", 200, 1000),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth":        trial.suggest_int("max_depth", 3, 10),
            "reg_lambda":       trial.suggest_float("reg_lambda", 0.1, 10, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        }
        pruning_cb = optuna.integration.XGBoostPruningCallback(trial, "validation_0-rmse")
        model = xgb.XGBRegressor(
            **params,
            tree_method="hist", device="cpu", n_jobs=-1,
            objective="reg:squarederror", eval_metric="rmse",
            random_state=RANDOM_SEED, early_stopping_rounds=30, verbosity=0,
            callbacks=[pruning_cb],
        )
        model.fit(XR_tr, yR_tr, eval_set=[(XR_ev, yR_ev)], verbose=False)
        pred = model.predict(XR_ev)
        return float(np.sqrt(np.mean((yR_ev - pred) ** 2)))

    mlflow.end_run()
    mlflow.set_experiment(MLFLOW_EXP_REG)
    _exp_id_reg = mlflow.get_experiment_by_name(MLFLOW_EXP_REG).experiment_id
    mlf_cb_xgbreg = MLflowCallback(
        metric_name="val_rmse_log",
        mlflow_kwargs={"nested": True, "experiment_id": _exp_id_reg}
    )

    with mlflow.start_run(run_name="xgboost_reg_optuna", tags={"leakage_fix_v1": "true"}):
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=20),
        )
        study.optimize(objective_xgb_reg, n_trials=50, callbacks=[mlf_cb_xgbreg])

        bp = study.best_params
        mlflow.log_params({"model": "XGBoostRegressor", **bp})

        xgb_best_r = xgb.XGBRegressor(
            **bp,
            tree_method="hist", device="cpu", n_jobs=-1,
            objective="reg:squarederror",
            random_state=RANDOM_SEED, verbosity=0,
        )
        xgb_best_r.fit(XR_train, yR_train, verbose=False)

        pred_val_xgb_r = xgb_best_r.predict(XR_val)
        rmse_val_xgbr  = float(np.sqrt(np.mean((yR_val - pred_val_xgb_r) ** 2)))
        r2_val_xgbr    = xgb_best_r.score(XR_val, yR_val)
        sigma2_xgbr    = float(np.var(yR_val - pred_val_xgb_r))

        mlflow.log_metrics({"val_rmse_log": rmse_val_xgbr, "val_r2": r2_val_xgbr})
        mlflow.xgboost.log_model(xgb_best_r, "model")

        print(f"XGB-Reg | Val  RMSE={rmse_val_xgbr:.4f}  R²={r2_val_xgbr:.4f}")


# %%


if not FAST_PATH:
    # ── LightGBM (Stage 2) — CPU multi-thread, RMSE eval ──
    def objective_lgbm_reg(trial):
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 200, 1000),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves":        trial.suggest_int("num_leaves", 20, 300),
            "reg_lambda":        trial.suggest_float("reg_lambda", 0.1, 10, log=True),
            "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        }
        pruning_cb = optuna.integration.LightGBMPruningCallback(trial, "rmse")
        model = lgb.LGBMRegressor(
            **params,
            objective="regression", metric="rmse",
            random_state=RANDOM_SEED, n_jobs=-1, subsample_freq=1, verbose=-1,
        )
        model.fit(
            XR_tr, yR_tr,
            eval_set=[(XR_ev, yR_ev)],
            eval_metric="rmse",
            callbacks=[lgb.early_stopping(30, verbose=False), pruning_cb],
        )
        pred = model.predict(XR_ev)
        return float(np.sqrt(np.mean((yR_ev - pred) ** 2)))

    mlflow.end_run()
    mlflow.set_experiment(MLFLOW_EXP_REG)
    _exp_id_reg = mlflow.get_experiment_by_name(MLFLOW_EXP_REG).experiment_id
    mlf_cb_lgbmreg = MLflowCallback(
        metric_name="val_rmse_log",
        mlflow_kwargs={"nested": True, "experiment_id": _exp_id_reg}
    )

    with mlflow.start_run(run_name="lightgbm_reg_optuna", tags={"leakage_fix_v1": "true"}):
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=20),
        )
        study.optimize(objective_lgbm_reg, n_trials=50, callbacks=[mlf_cb_lgbmreg])

        bp = study.best_params
        mlflow.log_params({"model": "LightGBMRegressor", **bp})

        lgbm_best_r = lgb.LGBMRegressor(
            **bp,
            objective="regression",
            random_state=RANDOM_SEED, n_jobs=-1, subsample_freq=1, verbose=-1,
        )
        lgbm_best_r.fit(XR_train, yR_train)

        pred_val_lgbm_r = lgbm_best_r.predict(XR_val)
        rmse_val_lgbmr  = float(np.sqrt(np.mean((yR_val - pred_val_lgbm_r) ** 2)))
        r2_val_lgbmr    = lgbm_best_r.score(XR_val, yR_val)
        sigma2_lgbmr    = float(np.var(yR_val - pred_val_lgbm_r))

        mlflow.log_metrics({"val_rmse_log": rmse_val_lgbmr, "val_r2": r2_val_lgbmr})
        mlflow.lightgbm.log_model(lgbm_best_r, "model")

        print(f"LGBM-Reg | Val  RMSE={rmse_val_lgbmr:.4f}  R²={r2_val_lgbmr:.4f}")


# %%


if not FAST_PATH:
    def objective_cb_reg(trial):
        iterations = trial.suggest_int("iterations", 200, 1000)
        lr = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        depth = trial.suggest_int("depth", 4, 10)
        l2_leaf_reg = trial.suggest_float("l2_leaf_reg", 1, 10, log=True)

        split_idx = int(len(XR_train) * 0.8)

        train_years_reg = reg_train['sale_year']
        first_half_max = train_years_reg.iloc[:split_idx].max()
        second_half_min = train_years_reg.iloc[split_idx:].min()
        assert first_half_max <= second_half_min, (
            f"CatBoost reg split violates temporal order: "
            f"first 80% max year={first_half_max}, last 20% min year={second_half_min}"
        )

        cb = CatBoostRegressor(
            iterations=iterations, learning_rate=lr, depth=depth, l2_leaf_reg=l2_leaf_reg,
            loss_function="RMSE", random_seed=RANDOM_SEED, verbose=False,
            thread_count=-1, early_stopping_rounds=50,
        )
        cb.fit(XR_train.iloc[:split_idx], yR_train.iloc[:split_idx],
               eval_set=(XR_train.iloc[split_idx:], yR_train.iloc[split_idx:]), use_best_model=True)
        return cb.best_score_['validation']['RMSE']

    mlflow.end_run()
    mlflow.set_experiment(MLFLOW_EXP_REG)
    _exp_id_reg = mlflow.get_experiment_by_name(MLFLOW_EXP_REG).experiment_id
    mlf_cb_reg2 = MLflowCallback(
        metric_name="val_rmse_log",
        mlflow_kwargs={"nested": True, "experiment_id": _exp_id_reg}
    )

    with mlflow.start_run(run_name="catboost_reg_optuna", tags={"leakage_fix_v1": "true"}):
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=20),
        )
        study.optimize(objective_cb_reg, n_trials=30, callbacks=[mlf_cb_reg2])

        bp = study.best_params
        mlflow.log_params({"model": "CatBoostRegressor", **bp})

        cb_best_r = CatBoostRegressor(
            iterations=bp["iterations"], learning_rate=bp["learning_rate"],
            depth=bp["depth"], l2_leaf_reg=bp["l2_leaf_reg"],
            loss_function="RMSE", random_seed=RANDOM_SEED, verbose=False,
            thread_count=-1, early_stopping_rounds=50,
        )
        cb_best_r.fit(XR_train, yR_train, verbose=False)

        pred_val_cb_r = cb_best_r.predict(XR_val)
        rmse_val_cb   = np.sqrt(np.mean((yR_val - pred_val_cb_r)**2))
        r2_val_cb     = cb_best_r.score(XR_val, yR_val)
        sigma2_cb     = np.var(yR_val - pred_val_cb_r)

        mlflow.log_metrics({"val_rmse_log": rmse_val_cb, "val_r2": r2_val_cb})
        mlflow.catboost.log_model(cb_best_r, "model")

        print(f"CB-Reg | Val  RMSE={rmse_val_cb:.4f}  R²={r2_val_cb:.4f}")


# %%


if not FAST_PATH:
    # ── Stage 2 Stacking — val-based, Ridge meta-learner ──
    pred_test_rf_r   = rf_best_r.predict(XR_test)
    pred_test_xgb_r  = xgb_best_r.predict(XR_test)
    pred_test_lgbm_r = lgbm_best_r.predict(XR_test)
    pred_test_cb_r   = cb_best_r.predict(XR_test)

    Z_val_reg  = np.column_stack([pred_val_rf_r,  pred_val_xgb_r,  pred_val_lgbm_r,  pred_val_cb_r])
    Z_test_reg = np.column_stack([pred_test_rf_r, pred_test_xgb_r, pred_test_lgbm_r, pred_test_cb_r])

    mlflow.end_run()
    mlflow.set_experiment(MLFLOW_EXP_REG)
    with mlflow.start_run(run_name="stacking_regressor", tags={"leakage_fix_v1": "true"}):
        meta_reg = Ridge(alpha=1.0, random_state=RANDOM_SEED)
        meta_reg.fit(Z_val_reg, yR_val)

        pred_val_stk_r  = meta_reg.predict(Z_val_reg)
        pred_test_stk_r = meta_reg.predict(Z_test_reg)

        rmse_val_stkr = float(np.sqrt(np.mean((yR_val - pred_val_stk_r) ** 2)))
        r2_val_stkr   = meta_reg.score(Z_val_reg, yR_val)
        sigma2_stkr   = float(np.var(yR_val - pred_val_stk_r))

        weights_r = dict(zip(["rf", "xgb", "lgbm", "cb"], meta_reg.coef_.round(4)))
        mlflow.log_params({"model": "StackingRegressor", "meta": "Ridge", **{f"w_{k}": v for k, v in weights_r.items()}})
        mlflow.log_metrics({"val_rmse_log": rmse_val_stkr, "val_r2": r2_val_stkr, "val_sigma2_log": sigma2_stkr})
        mlflow.sklearn.log_model(meta_reg, "model")

        print(f"Stacking-Reg | Val  RMSE={rmse_val_stkr:.4f}  R\u00b2={r2_val_stkr:.4f}")
        print(f"Meta-learner weights: {weights_r}")

    # Build stacking wrapper for persistence (wraps base models + meta-learner)
    stacking_reg_wrapper = StackingRegressorWrapper(
        base_models={"rf": rf_best_r, "xgb": xgb_best_r, "lgbm": lgbm_best_r, "cb": cb_best_r},
        meta=meta_reg,
        base_keys=["rf", "xgb", "lgbm", "cb"],
    )


# %%


# Stage 2 comparison — val metrics across all 6 models (Ridge, RF, XGB, LGBM, CB, Stacking)
# IMPORTANT: filter out nested Optuna trial runs — keep only the 6 top-level.
TOP_REG_RUNS = {
    "baseline_ridge_regression",
    "random_forest_reg_optuna",
    "xgboost_reg_optuna",
    "lightgbm_reg_optuna",
    "catboost_reg_optuna",
    "stacking_regressor",
}

exp2 = client.get_experiment_by_name(MLFLOW_EXP_REG)
# Use the same latest-per-name rule as Stage 1 so duplicate historical runs
# cannot influence the final comparison.
runs2 = select_latest_finished_top_level_runs(exp2.experiment_id, TOP_REG_RUNS)

data2 = []
for r in runs2:
    p = r.data.params
    m = r.data.metrics
    data2.append({
        "run": r.info.run_name,
        "model": p.get("model", "?"),
        "val_rmse_log": round(m.get("val_rmse_log", 0), 4),
        "val_r2": round(m.get("val_r2", 0), 4),
    })

display(pd.DataFrame(data2).sort_values("val_rmse_log", ascending=True))

# ── Winner selection: RMSE-log is the Stage 2 calibrated-error criterion ──
# Unlike Stage 1 probabilities, regression calibration is assessed by the
# conditional detrended-price error itself; lower validation RMSE-log wins.
# This is independent of MLflow query state.
def _rmse(y_true, y_pred): return np.sqrt(np.mean((np.array(y_true) - np.array(y_pred))**2))
_rmse_in_memory = {
    "baseline_ridge_regression": _rmse(yR_val, ridge.predict(XR_val)),
    "random_forest_reg_optuna":  _rmse(yR_val, rf_best_r.predict(XR_val)),
    "xgboost_reg_optuna":        _rmse(yR_val, xgb_best_r.predict(XR_val)),
    "lightgbm_reg_optuna":       _rmse(yR_val, lgbm_best_r.predict(XR_val)),
    "catboost_reg_optuna":       _rmse(yR_val, cb_best_r.predict(XR_val)),
    "stacking_regressor":        _rmse(yR_val, pred_val_stk_r),
}
best_reg_run_name = min(_rmse_in_memory, key=_rmse_in_memory.get)
print(f"\nStage 2 winner: {best_reg_run_name}  (val_rmse_log={_rmse_in_memory[best_reg_run_name]:.4f})")
best_reg_run = next((r for r in runs2 if r.info.run_name == best_reg_run_name), None)

# ── Set winner artifact and sigma² for downstream cells ──
_reg_artifacts = {
    "baseline_ridge_regression": (ridge, sigma2_ridge),
    "random_forest_reg_optuna":  (rf_best_r, sigma2_rf),
    "xgboost_reg_optuna":        (xgb_best_r, sigma2_xgbr),
    "lightgbm_reg_optuna":       (lgbm_best_r, sigma2_lgbmr),
    "catboost_reg_optuna":       (cb_best_r, sigma2_cb),
    "stacking_regressor":        (stacking_reg_wrapper, sigma2_stkr),
}
reg_best_model, sigma2_reg = _reg_artifacts[best_reg_run_name]
print(f"sigma\u00b2 (winner, val residuals): {sigma2_reg:.4f}")

if best_reg_run:
    client.set_tag(best_reg_run.info.run_id, "winner", "stage2")


# %%


# ── Stage 2 Final Evaluation on TEST OOT — sold_to_third_party only ──
# regression_ready includes vendor buybacks (price recorded but not a third-party sale).
# sold_to_third_party lives in classification_ready; merge it in via sale_year+day+lot.
_keys = ['lot_uid'] if 'lot_uid' in reg_test.columns and 'lot_uid' in clf_test.columns else ['sale_name', 'sale_year', 'day', 'lot']
_sold_info = clf_test[_keys + ['sold_to_third_party']].copy()
_aug = reg_test[_keys].merge(_sold_info, on=_keys, how='left')
sold_mask = _aug['sold_to_third_party'].fillna(False).to_numpy().astype(bool)

XR_test_sold = XR_test[sold_mask]
yR_test_sold = yR_test[sold_mask]
lym_test_sold = lym_test[sold_mask]  # log_year_median for these lots
print(f"reg_test rows: {len(reg_test)} | sold-to-third-party: {sold_mask.sum()} | vendor buyback filtered: {(~sold_mask).sum()}")

# reg_best_model and sigma2_reg were set in the previous winner-selection cell
print(f"Stage 2 winner artifact: {type(reg_best_model).__name__}  |  sigma²={sigma2_reg:.4f}")

# Predict in detrended space, then re-add trend
reg_best_pred    = reg_best_model.predict(XR_test_sold)
price_test_sold  = np.exp(yR_test_sold + lym_test_sold)  # detrended_true + trend = raw log_price
price_pred_final = np.exp(reg_best_pred + lym_test_sold + sigma2_reg / 2)

# RMSE & R² are computed in detrended space (model's native scale)
rmse_final  = np.sqrt(np.mean((yR_test_sold - reg_best_pred)**2))
r2_final    = 1 - np.sum((yR_test_sold - reg_best_pred)**2) / np.sum((yR_test_sold - yR_test_sold.mean())**2)
mape_final  = np.mean(np.abs(price_test_sold - price_pred_final) / price_test_sold) * 100
mdape_final = np.median(np.abs(price_test_sold - price_pred_final) / price_test_sold) * 100

print("=" * 50)
print("STAGE 2 — Test OOT (SOLD TO THIRD PARTY ONLY)")
print("=" * 50)
print(f"RMSE (detrended log) : {rmse_final:.4f}")
print(f"R²   (detrended log) : {r2_final:.4f}")
print(f"MAPE (GNS)           : {mape_final:.2f}%")
print(f"MdAPE (GNS)          : {mdape_final:.2f}%")
print(f"N rows               : {sold_mask.sum()}")
print(f"  (prices re-detrended: pred_detrended + log_year_median_price_prior)")


# %%


# ═══ Ablation — Stage 2: All models on OOT (sold-only, detrended) ═══
models_reg_oot = {
    "Ridge (hedonic)": ridge.predict(XR_test_sold),
    "Random Forest":   rf_best_r.predict(XR_test_sold),
    "XGBoost":         xgb_best_r.predict(XR_test_sold),
    "LightGBM":        lgbm_best_r.predict(XR_test_sold),
    "CatBoost":        cb_best_r.predict(XR_test_sold),
    "Stacking (4)":    reg_best_model.predict(XR_test_sold),
}

rows_r = []
for name, p in models_reg_oot.items():
    p = np.asarray(p).ravel()
    rmse = float(np.sqrt(np.mean((yR_test_sold - p)**2)))
    r2   = float(1 - np.sum((yR_test_sold - p)**2) / np.sum((yR_test_sold - yR_test_sold.mean())**2))
    bias = float(np.mean(yR_test_sold - p))
    # Raw-scale MAPE / MdAPE (re-add trend + sigma²/2)
    price_true = np.exp(yR_test_sold + lym_test_sold)
    price_pred = np.exp(p + lym_test_sold + sigma2_reg / 2)
    mape  = np.mean(np.abs(price_true - price_pred) / (price_true + 1e-9)) * 100
    mdape = np.median(np.abs(price_true - price_pred) / (price_true + 1e-9)) * 100
    rows_r.append({"Model": name, "RMSE(detr)": rmse, "R²(detr)": r2,
                   "Bias": bias, "MAPE": mape, "MdAPE": mdape})

abl_reg = pd.DataFrame(rows_r).sort_values("RMSE(detr)")
non_stk_reg = abl_reg[~abl_reg["Model"].isin(["Stacking (4)", "Ridge (hedonic)"])]
best_r = non_stk_reg.iloc[0]
stk_r  = abl_reg[abl_reg["Model"] == "Stacking (4)"].iloc[0]

print("═" * 90)
print("   ABLATION — Stage 2 (OOT 2022-2025)")
print(abl_reg.to_string(index=False))
print(f"\nBest single: {best_r['Model']} (RMSE={best_r['RMSE(detr)']:.4f})")
print(f"Stacking Δ RMSE: {stk_r['RMSE(detr)'] - best_r['RMSE(detr)']:+.4f}")


# ## Qualitative Analysis — RNA / Buyback Horses
# 
# ### What Are We Testing?
# 
# RNA ("Reserve Not Attained") lots have no observable transaction price — only a final bid below the reserve. This creates a **selection bias**: lots that fail to sell may systematically differ in quality from those that do.
# 
# ### Approach
# 
# We apply the trained Stage 2 regressor to the full `inference_universe` (~18,966 lots, sold + RNA) and compare predicted latent-price distributions:
# 
# | Population | Observable Price? | What We Measure |
# |---|---|---|
# | **Sold** | Yes | Model prediction vs. ground truth (calibration check) |
# | **RNA / Buyback** | No | Latent price predicted by the model |
# 
# ### Key Questions
# 
# - Does the model assign systematically lower predicted prices to RNA horses?
# - How do `P(sold)` and predicted price interact? (Hurdle diagnostic)
# - Which RNA lots does the model flag as high-value despite not selling?

# %%


# ═══ Benchmark hedónico en unidades reales (GNS) ═══════════════════════════
# Estos cálculos permiten comparar con la literatura (Freeborn 2009, Mouncey 2024),
# que reportan métricas en precio nominal (guineas), no en log-scale.
# El target es log_price_detrended; re-añadimos log_year_median_price_prior
# para obtener precios nominales en GNS.

# ── Precio real observado en GNS (detrended_true + trend = raw log, luego exp) ──
y_test_nominal_gns = np.exp(yR_test + lym_test)

# ── 1. Ridge (hedónico OLS) en unidades reales ──────────────────
ridge_pred_log = ridge.predict(XR_test)  # detrended
ridge_pred_gns = np.exp(ridge_pred_log + lym_test)  # re-add trend

r2_raw_ridge = r2_score(y_test_nominal_gns, ridge_pred_gns)
mae_raw_ridge = mean_absolute_error(y_test_nominal_gns, ridge_pred_gns)
rmse_raw_ridge = np.sqrt(mean_squared_error(y_test_nominal_gns, ridge_pred_gns))

# ── 2. Stacking en unidades reales ────────────────────────────
stack_pred_log = reg_best_model.predict(XR_test_sold)  # detrended
stack_pred_gns = np.exp(stack_pred_log + lym_test_sold + sigma2_reg / 2)

y_test_sold_gns = y_test_nominal_gns[sold_mask]
r2_raw_stack = r2_score(y_test_sold_gns, stack_pred_gns)
mae_raw_stack = mean_absolute_error(y_test_sold_gns, stack_pred_gns)
rmse_raw_stack = np.sqrt(mean_squared_error(y_test_sold_gns, stack_pred_gns))

# ── 3. Error relativo (MAE / mediana) comparable con Mouncey 2024 ────
median_price = float(np.median(y_test_sold_gns))
mae_rel_ridge = mae_raw_ridge / median_price * 100
mae_rel_stack = mae_raw_stack / median_price * 100

print("═" * 70)
print("   BENCHMARK EN UNIDADES REALES (GNS nominales)  ")
print("═" * 70)
print("  Mediana precio test:     {:,.0f} GNS".format(median_price))
print("  n_test (sold):           {}".format(len(yR_test_sold)))
print("")
print("  {:<35} {:<20} {:<20} {:<10}".format('Métrica', 'Ridge (hedónico)', 'Stacking', 'Mejora'))
print("  " + "-"*3)


# %%


# Apply Stage 2 to the full inference universe (sold + RNA lots)
# Safety check: all reg features must exist in the inference universe
missing = [f for f in features_reg if f not in univ_df.columns]
assert len(missing) == 0, f"Missing features in inference_universe: {missing}"
# Also check for NaN values in feature columns
nan_counts = univ_df[features_reg].isna().sum()
if nan_counts.sum() > 0:
    cols_with_nan = nan_counts[nan_counts > 0]
    print(f"WARNING: {len(cols_with_nan)} features have NaN values in inference_universe:")
    for col, cnt in cols_with_nan.items():
        print(f"  {col}: {cnt} NaN(s)")
    print("Filling NaN with 0 — verify this is appropriate for each feature.")
X_univ = univ_df[features_reg].fillna(0)
# Use stacking ensemble for inference — combines all 4 base models
log_price_all = reg_best_model.predict(X_univ)  # detrended

# Compute sigma² from stacking residuals on val set
sigma2_used = sigma2_reg
print(f"sigma² (stacking regressor): {sigma2_used:.4f}")

# log_year_median_price_prior is available in inference_universe for re-detrending
univ_lym = univ_df['log_year_median_price_prior'].fillna(univ_df['log_year_median_price_prior'].median())

univ_df['log_price_pred']     = log_price_all  # detrended
univ_df['price_nominal_pred'] = np.exp(log_price_all + univ_lym + sigma2_used / 2)

# Stage 1 — ensemble probabilities on the full universe
clf_best_proba_all = clf_best_artifact.predict_proba(univ_df[features_clf])[:, 1]
univ_df['prob_sold'] = clf_best_proba_all

print(univ_df[['sale_year', 'sold_to_third_party', 'prob_sold', 'price_nominal_pred']].head())


# %%


# Hurdle combined price expectation
univ_df['expected_price'] = univ_df['prob_sold'] * univ_df['price_nominal_pred']

# Define masks for sold vs RNA lots
sold_mask_all = univ_df['sold_to_third_party'].values
rna_mask_all = ~sold_mask_all

fig, ax = plt.subplots(figsize=(8, 6))
scatter = ax.scatter(univ_df['prob_sold'], univ_df['price_nominal_pred'],
                     c=univ_df['sold_to_third_party'], cmap='coolwarm', alpha=0.4, s=10)
ax.set_xlabel("P(sold_to_third_party)")
ax.set_ylabel("Pred. nominal price (guineas)")
ax.set_title("Hurdle Model Diagnostics: P(sold) vs Price_latent")
plt.colorbar(scatter, label="1=Sold, 0=RNA")
plt.show()

# E[price] distribution
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(univ_df.loc[sold_mask_all, 'expected_price'], bins=60, alpha=0.6, label='Sold', density=True)
ax.hist(univ_df.loc[rna_mask_all,  'expected_price'], bins=60, alpha=0.6, label='RNA', density=True)
ax.set_xlabel("Expected price (guineas)"); ax.set_ylabel("Density"); ax.set_title("E[price] = P(sold) * price_latent")
# Add a legend for knowing which color corresponds to sold vs RNA
ax.legend()
plt.tight_layout()
plt.show()


# %%


top_rna = univ_df[~sold_mask_all].nlargest(10, 'price_nominal_pred')
print("Top 10 RNA lots by predicted latent price:")
print(top_rna[['price_nominal_pred', 'prob_sold', 'expected_price', 'sale_year']].head(10))


# %%


# ═══ Surrogate LGBM for SHAP on Stacking Ensembles ════════════════════════════════════
# Train a single LightGBM model to imitate each stacking ensemble's predictions.
# SHAP is then computed on the surrogate (TreeExplainer) — a standard approach
# in the literature for explaining stacked ensembles (Hasnat et al. 2025,
# Choudhary et al. 2025, Ganie et al. 2025).
# Surrogate fidelity (R² on OOT) is measured as a diagnostic.

models_dir = Path("../models")
models_dir.mkdir(parents=True, exist_ok=True)

# ── Stage 1 surrogate: imitate stacking probabilities ─────────────────
print("Training Stage 1 surrogate (LGBM to imitate stacking probabilities)...")
surrogate_clf = lgb.LGBMRegressor(
    n_estimators=500, max_depth=8, learning_rate=0.05,
    num_leaves=64, min_child_samples=10,
    random_state=42, n_jobs=-1, verbose=-1,
)
y_stack_clf_test = stacking_clf_wrapper.predict_proba(X_test)[:, 1]
surrogate_clf.fit(X_test, y_stack_clf_test)
y_surr_clf = surrogate_clf.predict(X_test)
r2_surr_clf = r2_score(y_stack_clf_test, y_surr_clf)
print(f"  Surrogate CLF fidelity R² (OOT): {r2_surr_clf:.4f}")
if r2_surr_clf < 0.95:
    print("  Fidelity below 0.95 — consider increasing surrogate capacity")
else:
    print("  Surrogate fidelity adequate")

# ── Stage 2 surrogate: imitate stacking log-price predictions ──────────
print("Training Stage 2 surrogate (LGBM to imitate stacking regressor)...")
surrogate_reg = lgb.LGBMRegressor(
    n_estimators=500, max_depth=8, learning_rate=0.05,
    num_leaves=64, min_child_samples=10,
    random_state=42, n_jobs=-1, verbose=-1,
)
y_stack_reg_test = stacking_reg_wrapper.predict(XR_test)
surrogate_reg.fit(XR_test, y_stack_reg_test)
y_surr_reg = surrogate_reg.predict(XR_test)
r2_surr_reg = r2_score(y_stack_reg_test, y_surr_reg)
print(f"  Surrogate REG fidelity R² (OOT): {r2_surr_reg:.4f}")
if r2_surr_reg < 0.95:
    print("  Fidelity below 0.95 — consider increasing surrogate capacity")
else:
    print("  Surrogate fidelity adequate")

# Persist surrogates for SHAP computation in 05_Model_Audit
joblib.dump(surrogate_clf, models_dir / "surrogate_clf_lgbm.joblib")
joblib.dump(surrogate_reg, models_dir / "surrogate_reg_lgbm.joblib")
print("Surrogates saved to ../models/surrogate_clf_lgbm.joblib and surrogate_reg_lgbm.joblib")


# ## Modeling Conclusions & Future Directions
# 
# ### 1. The Hurdle Model Architecture Validated
# The two-stage approach successfully disentangles a horse's **intrinsic market value** (Stage 2) from its **market liquidity / sale risk** (Stage 1). A standard regression on all lots (e.g., filling RNA with zeros) would have destroyed the mathematical distribution, while entirely ignoring RNA lots would have yielded a model blind to market risk.
# 
# ### 2. The RNA Paradox (Microeconomics of the Auction)
# The model assigns **higher nominal predicted prices** (`price_nominal_pred`) to some RNA lots than to sold lots — horses with strong catalogue characteristics that did not find a buyer that day. However, when expected price is computed correctly as `expected_price = prob_sold × price_nominal_pred`, the result inverts: **sold lots have higher expected price than RNA lots**. This is the coherent finding: RNA lots have lower `prob_sold`, which discounts their nominal prediction enough to place their expected price below sold lots.
# 
# This is consistent with the hypothesis of **high reserve prices in premium segments** — not with market inefficiency. The model assigns a high nominal value to these horses and a low sale probability, precisely because elite-pedigree sellers set aggressive reserves that the room cannot always meet.
# 
# ### 3. The Limits of Tabular Data (Stage 1 Stochasticity)
# Stage 1 Classification yields a conservative ROC curve and PR-AUC. This is not a model failure, but a reflection of the domain: a sale's completion depends heavily on hidden variables—specifically, the **seller's secret reserve price** and the real-time emotional state of the auction room. Tabular data establishes a strong theoretical baseline, but the final hammer drop is highly stochastic.
# 
# ### 4. Future Work: Multimodal Deep Learning
# To capture the undocumented variables that dictate auction outcomes, future work should transition from purely tabular models to **Multimodal Deep Learning** using Tattersalls auction video and audio feeds:
# * **Computer Vision (Conformation & Biomechanics):** Using Pose Estimation networks or Video Transformers (e.g., Video Swin) to analyze the horse's gait, physical symmetry, and temperament (e.g., nervousness) while walking the ring.
# * **Audio Analysis (Auction Dynamics):** Processing the auctioneer's cadence and pitch, alongside audience noise levels, to detect real-time bidding wars and room expectation.
# 
# Integrating these multimodal embeddings with our current tabular features would bridge the gap between theoretical pedigree value and real-world auction liquidity.

# %%


# Vendor buybacks tienen precio registrado pero sold_to_third_party == False
vb_mask = (univ_df['vendor_buyback'] == True)  # o como esté codificado

vb = univ_df[vb_mask].copy()
vb['model_above_buyback'] = vb['price_nominal_pred'] > vb['price_gns']

print(f"Vendor buybacks: {len(vb)}")
print(f"Modelo predice > precio buyback: {vb['model_above_buyback'].mean():.1%}")
print(f"Ratio mediano (pred/buyback): {(vb['price_nominal_pred'] / vb['price_gns']).median():.2f}")


# %%


# ═══════════════════════════════════════════════════════════════════════════════
# FINAL EXPORT CELL — must run after all modeling is complete.
# Generates: models/ (joblib + metadata), outputs/analyses/ (3 audit parquets)
# Contract for 05_Model_Audit.ipynb, src/save_model_artifacts.py, src/final_audit.py
# ═══════════════════════════════════════════════════════════════════════════════

ANALYSIS_DIR = Path("../outputs/analyses")
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
models_dir = Path("../models")
models_dir.mkdir(parents=True, exist_ok=True)

# ── 1. ID keys and sold mask (shared by all exports) ──────────────────
_keys = ['lot_uid'] if 'lot_uid' in reg_test.columns and 'lot_uid' in clf_test.columns else ['sale_name', 'sale_year', 'day', 'lot']
_sold_info = clf_test[_keys + ['sold_to_third_party']].copy()
_aug = reg_test[_keys].merge(_sold_info, on=_keys, how='left')
sold_mask = _aug['sold_to_third_party'].fillna(False).to_numpy().astype(bool)

XR_test_sold = XR_test[sold_mask]
yR_test_sold = yR_test[sold_mask]
lym_test_sold = lym_test[sold_mask]

# ── 2. Stage 1 OOT predictions (classification) ─────────────────────
clf_export = clf_test[_keys].copy()
clf_export["sold_to_third_party"] = y_test.values
clf_export["prob_rf"]        = prob_test_rf
clf_export["prob_xgb"]       = prob_test_xgb
clf_export["prob_lgbm"]      = prob_test_lgbm
clf_export["prob_cb"]        = prob_test_cb
clf_export["prob_stacking"]  = prob_test_stk
clf_export.to_parquet(ANALYSIS_DIR / "audit_clf_predictions.parquet", index=False)
print(f"OK: audit_clf_predictions.parquet ({len(clf_export):,} rows)")

# ── 3. Stage 2 OOT predictions (regression, sold only) ──────────────
# log_price_true = actual log_price_gns (for GNS-scale metrics)
# log_price_detrended_true = target model trained on (for log-scale metrics)
# log_price_pred_* = detrended outputs (add log_year_median + σ²/2 for GNS)
reg_export = reg_test.loc[sold_mask, _keys].copy()
reg_export["log_year_median"] = lym_test_sold.values
reg_export["log_price_true"] = reg_test.loc[sold_mask, "log_price_gns"].values
reg_export["log_price_detrended_true"] = yR_test_sold.values
reg_export["log_price_pred_rf"]   = rf_best_r.predict(XR_test_sold)
reg_export["log_price_pred_xgb"]  = xgb_best_r.predict(XR_test_sold)
reg_export["log_price_pred_lgbm"] = lgbm_best_r.predict(XR_test_sold)
reg_export["log_price_pred_cb"]   = cb_best_r.predict(XR_test_sold)
reg_export["log_price_pred_stacking"] = reg_best_model.predict(XR_test_sold)
reg_export.to_parquet(ANALYSIS_DIR / "audit_reg_predictions.parquet", index=False)
print(f"OK: audit_reg_predictions.parquet ({len(reg_export):,} rows)")

# ── 4. Universe predictions (sold + RNA, hurdle model output) ───────
# These columns already exist on univ_df from the inference cell.
univ_export = univ_df[[
    "lot_uid", "sale_year",
    "sold_to_third_party", "vendor_buyback", "lot_not_sold",
    "price_gns", "prob_sold", "log_price_pred",
    "price_nominal_pred", "expected_price",
]].copy()
univ_export.to_parquet(ANALYSIS_DIR / "audit_universe_predictions.parquet", index=False)
print(f"OK: audit_universe_predictions.parquet ({len(univ_export):,} rows)")

# ── 5. Model artifacts (joblib + metadata JSON) ──────────────────────
BEST_CLF_RUN_ID = best_run.info.run_id
BEST_REG_RUN_ID = best_reg_run.info.run_id

# Log metrics to MLflow for downstream scripts
client = MlflowClient()
client.log_metric(BEST_CLF_RUN_ID, "threshold_youden", float(threshold_youden))
client.log_metric(BEST_REG_RUN_ID, "val_sigma2_log", float(sigma2_reg))

# Persist models
joblib.dump(clf_best_artifact, models_dir / "stage1_final_model.joblib")
joblib.dump(reg_best_model, models_dir / "stage2_final_model.joblib")

# Single source of truth metadata
with open(models_dir / "final_model_metadata.json", "w") as f:
    json.dump({
        "stage1_model": best_run.info.run_name,
        "stage1_run_id": BEST_CLF_RUN_ID,
        "stage2_model": best_reg_run.info.run_name,
        "stage2_run_id": BEST_REG_RUN_ID,
        "threshold_youden": float(threshold_youden),
        "sigma2_reg": float(sigma2_reg),
        "features_clf": features_clf,
        "features_reg": features_reg,
    }, f, indent=2)

print(f"OK: models/stage1_final_model.joblib ({type(clf_best_artifact).__name__})")
print(f"OK: models/stage2_final_model.joblib ({type(reg_best_model).__name__})")
print(f"OK: models/final_model_metadata.json (source of truth)")
print(f"\nAll exports complete. 05_Model_Audit can now run.")
