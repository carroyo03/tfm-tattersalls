"""Single-node Pandas orchestration for Stage 1 & Stage 2 training, MLflow, and UC Registry.

Translates ``notebooks/04_Modeling.py`` into a reproducible CLI-ready module backed by
``PlatformIO``, using deterministic golden hyperparameters extracted from ``notebooks/mlruns/``
by default (~1-2 min on CPU) with an optional ``--run-hpo`` Optuna mode.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from src.constants import TEST_MIN_YEAR, TRAIN_MAX_YEAR, VAL_MAX_YEAR, VAL_MIN_YEAR
from src.model_wrappers import StackingClassifierWrapper, StackingRegressorWrapper
from src.pipeline_data import CLF_META, REG_META
from src.platform_io import PlatformIO
from src.sensors import temporal_split_validator

RANDOM_SEED = 42
BASE_MODEL_KEYS: tuple[str, ...] = ("rf", "xgb", "lgbm", "cb")

# Winning hyperparameters extracted from notebooks/mlruns/ (leakage_fix_v1="true", FINISHED)
STAGE1_BEST_PARAMS: dict[str, dict[str, Any]] = {
    "lr": {"C": 1.0, "solver": "saga", "class_weight": "balanced", "max_iter": 5000},
    "rf": {
        "n_estimators": 374,
        "max_depth": 4,
        "min_samples_split": 20,
        "min_samples_leaf": 7,
        "max_features": 0.5,
    },
    "xgb": {
        "n_estimators": 595,
        "learning_rate": 0.08067899120807208,
        "max_depth": 5,
        "reg_lambda": 0.15848102647221043,
        "subsample": 0.9054989579659412,
        "colsample_bytree": 0.521357498807552,
    },
    "lgbm": {
        "n_estimators": 642,
        "learning_rate": 0.10328278173155184,
        "num_leaves": 41,
        "reg_lambda": 1.434777345296932,
        "subsample": 0.7434931836566939,
        "colsample_bytree": 0.8075611717109596,
        "min_child_samples": 91,
    },
    "cb": {
        "iterations": 996,
        "learning_rate": 0.10709860038189882,
        "depth": 6,
        "l2_leaf_reg": 1.1364560358397648,
        "bagging_temperature": 0.7416843018358488,
    },
}

STAGE2_BEST_PARAMS: dict[str, dict[str, Any]] = {
    "ridge": {"alpha": 1.0},
    "rf": {
        "n_estimators": 463,
        "max_depth": 14,
        "min_samples_split": 20,
        "min_samples_leaf": 9,
        "max_features": "log2",
    },
    "xgb": {
        "n_estimators": 707,
        "learning_rate": 0.11624140934079237,
        "max_depth": 5,
        "reg_lambda": 4.298448134100249,
        "subsample": 0.9758703442915816,
        "colsample_bytree": 0.7929470770627556,
    },
    "lgbm": {
        "n_estimators": 545,
        "learning_rate": 0.06731980895855,
        "num_leaves": 181,
        "reg_lambda": 0.9935943607501511,
        "subsample": 0.6006766414167034,
        "colsample_bytree": 0.988589994834651,
        "min_child_samples": 71,
    },
    "cb": {
        "iterations": 423,
        "learning_rate": 0.07619314990248222,
        "depth": 7,
        "l2_leaf_reg": 1.252751261686309,
    },
}

SURROGATE_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 500,
    "max_depth": 8,
    "learning_rate": 0.05,
    "num_leaves": 64,
    "min_child_samples": 10,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbose": -1,
}


def _split_temporal(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into train/val/oot preserving chronological order and validating splits."""
    train = df[df["sale_year"] <= TRAIN_MAX_YEAR].copy()
    val = df[(df["sale_year"] >= VAL_MIN_YEAR) & (df["sale_year"] <= VAL_MAX_YEAR)].copy()
    oot = df[df["sale_year"] >= TEST_MIN_YEAR].copy()

    sort_cols = ["sale_year"] + (["lot"] if "lot" in train.columns else [])
    train = train.sort_values(by=sort_cols, kind="mergesort").reset_index(drop=True)
    val = val.reset_index(drop=True)
    oot = oot.reset_index(drop=True)

    temporal_split_validator(train, val, oot, year_col="sale_year")
    return train, val, oot


def _numeric_matrix(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Cast feature columns cleanly to float64 for MLflow signature and model compatibility."""
    return df[feature_cols].apply(pd.to_numeric, errors="coerce").astype(float)


def _compute_youden_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Return Youden's J optimal probability threshold on validation probabilities."""
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    best_idx = int(np.argmax(tpr - fpr))
    return float(thresholds[best_idx])


def _tune_stage1_params(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_years: pd.Series,
    scale_pos_weight: float,
    n_trials_override: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Run optional live Optuna HPO for Stage 1 tree base models."""
    import optuna
    from optuna.pruners import MedianPruner

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    params = {k: dict(v) for k, v in STAGE1_BEST_PARAMS.items()}

    split_idx = int(len(X_train) * 0.8)
    assert train_years.iloc[:split_idx].max() <= train_years.iloc[split_idx:].min(), (
        "Temporal order violated in Stage 1 inner validation split"
    )
    X_tr, X_ev = X_train.iloc[:split_idx], X_train.iloc[split_idx:]
    y_tr, y_ev = y_train.iloc[:split_idx], y_train.iloc[split_idx:]

    rf_trials = n_trials_override or 25
    xgb_trials = n_trials_override or 50
    lgbm_trials = n_trials_override or 50
    cb_trials = n_trials_override or 30
    n_splits = min(4, max(2, len(X_train) // 4))

    def obj_rf(trial: optuna.Trial) -> float:
        max_depth = trial.suggest_int("max_depth", 4, 20)
        rf = RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 600),
            max_depth=max_depth if max_depth < 20 else None,
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
            max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        tscv = TimeSeriesSplit(n_splits=n_splits)
        return float(
            cross_val_score(rf, X_train, y_train, cv=tscv, scoring="average_precision", n_jobs=1).mean()
        )

    study_rf = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study_rf.optimize(obj_rf, n_trials=rf_trials)
    params["rf"] = dict(study_rf.best_params)

    def obj_xgb(trial: optuna.Trial) -> float:
        cand = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        }
        model = xgb.XGBClassifier(
            **cand,
            tree_method="hist",
            device="cpu",
            n_jobs=-1,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            random_state=RANDOM_SEED,
            early_stopping_rounds=30,
            verbosity=0,
        )
        model.fit(X_tr, y_tr, eval_set=[(X_ev, y_ev)], verbose=False)
        return float(average_precision_score(y_ev, model.predict_proba(X_ev)[:, 1]))

    study_xgb = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=20),
    )
    study_xgb.optimize(obj_xgb, n_trials=xgb_trials)
    params["xgb"] = dict(study_xgb.best_params)

    def obj_lgbm(trial: optuna.Trial) -> float:
        cand = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 20, 300),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        }
        model = lgb.LGBMClassifier(
            **cand,
            objective="binary",
            metric="average_precision",
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
            subsample_freq=1,
            verbose=-1,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_ev, y_ev)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        return float(average_precision_score(y_ev, model.predict_proba(X_ev)[:, 1]))

    study_lgbm = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=20),
    )
    study_lgbm.optimize(obj_lgbm, n_trials=lgbm_trials)
    params["lgbm"] = dict(study_lgbm.best_params)

    def obj_cb(trial: optuna.Trial) -> float:
        cand = {
            "iterations": trial.suggest_int("iterations", 200, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "depth": trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        }
        cb = CatBoostClassifier(
            **cand,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=RANDOM_SEED,
            verbose=False,
            thread_count=-1,
            auto_class_weights="Balanced",
            early_stopping_rounds=50,
            allow_writing_files=False,
        )
        cb.fit(X_tr, y_tr, eval_set=(X_ev, y_ev), use_best_model=True)
        return float(cb.best_score_["validation"]["AUC"])

    study_cb = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=20),
    )
    study_cb.optimize(obj_cb, n_trials=cb_trials)
    params["cb"] = dict(study_cb.best_params)
    return params


def _tune_stage2_params(
    XR_train: pd.DataFrame,
    yR_train: pd.Series,
    train_years: pd.Series,
    n_trials_override: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Run optional live Optuna HPO for Stage 2 tree base models."""
    import optuna
    from optuna.pruners import MedianPruner

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    params = {k: dict(v) for k, v in STAGE2_BEST_PARAMS.items()}

    split_idx = int(len(XR_train) * 0.8)
    assert train_years.iloc[:split_idx].max() <= train_years.iloc[split_idx:].min(), (
        "Temporal order violated in Stage 2 inner validation split"
    )
    XR_tr, XR_ev = XR_train.iloc[:split_idx], XR_train.iloc[split_idx:]
    yR_tr, yR_ev = yR_train.iloc[:split_idx], yR_train.iloc[split_idx:]

    rf_trials = n_trials_override or 25
    xgb_trials = n_trials_override or 50
    lgbm_trials = n_trials_override or 50
    cb_trials = n_trials_override or 30
    n_splits = min(4, max(2, len(XR_train) // 4))

    def obj_rf(trial: optuna.Trial) -> float:
        max_depth = trial.suggest_int("max_depth", 4, 20)
        rf = RandomForestRegressor(
            n_estimators=trial.suggest_int("n_estimators", 100, 600),
            max_depth=max_depth if max_depth < 20 else None,
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
            max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        tscv = TimeSeriesSplit(n_splits=n_splits)
        return float(
            -cross_val_score(
                rf, XR_train, yR_train, cv=tscv, scoring="neg_root_mean_squared_error", n_jobs=1
            ).mean()
        )

    study_rf = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study_rf.optimize(obj_rf, n_trials=rf_trials)
    params["rf"] = dict(study_rf.best_params)

    def obj_xgb(trial: optuna.Trial) -> float:
        cand = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        }
        model = xgb.XGBRegressor(
            **cand,
            tree_method="hist",
            device="cpu",
            n_jobs=-1,
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=RANDOM_SEED,
            early_stopping_rounds=30,
            verbosity=0,
        )
        model.fit(XR_tr, yR_tr, eval_set=[(XR_ev, yR_ev)], verbose=False)
        pred = model.predict(XR_ev)
        return float(np.sqrt(np.mean((yR_ev - pred) ** 2)))

    study_xgb = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=20),
    )
    study_xgb.optimize(obj_xgb, n_trials=xgb_trials)
    params["xgb"] = dict(study_xgb.best_params)

    def obj_lgbm(trial: optuna.Trial) -> float:
        cand = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 20, 300),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        }
        model = lgb.LGBMRegressor(
            **cand,
            objective="regression",
            metric="rmse",
            random_state=RANDOM_SEED,
            n_jobs=-1,
            subsample_freq=1,
            verbose=-1,
        )
        model.fit(
            XR_tr,
            yR_tr,
            eval_set=[(XR_ev, yR_ev)],
            eval_metric="rmse",
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        pred = model.predict(XR_ev)
        return float(np.sqrt(np.mean((yR_ev - pred) ** 2)))

    study_lgbm = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=20),
    )
    study_lgbm.optimize(obj_lgbm, n_trials=lgbm_trials)
    params["lgbm"] = dict(study_lgbm.best_params)

    def obj_cb(trial: optuna.Trial) -> float:
        cand = {
            "iterations": trial.suggest_int("iterations", 200, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "depth": trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10, log=True),
        }
        cb = CatBoostRegressor(
            **cand,
            loss_function="RMSE",
            random_seed=RANDOM_SEED,
            verbose=False,
            thread_count=-1,
            early_stopping_rounds=50,
            allow_writing_files=False,
        )
        cb.fit(XR_tr, yR_tr, eval_set=(XR_ev, yR_ev), use_best_model=True)
        pred = cb.predict(XR_ev)
        return float(np.sqrt(np.mean((yR_ev - pred) ** 2)))

    study_cb = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=20),
    )
    study_cb.optimize(obj_cb, n_trials=cb_trials)
    params["cb"] = dict(study_cb.best_params)
    return params


def _train_stage1(
    io: PlatformIO,
    clf_df: pd.DataFrame,
    features_clf: list[str],
    run_hpo: bool = False,
    n_trials_override: int | None = None,
) -> dict[str, Any]:
    """Train Stage 1 base models + StackingClassifierWrapper and log/register in MLflow."""
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature
    clf_train, clf_val, clf_test = _split_temporal(clf_df)
    X_train = _numeric_matrix(clf_train, features_clf)
    X_val = _numeric_matrix(clf_val, features_clf)
    X_test = _numeric_matrix(clf_test, features_clf)

    y_train = clf_train["sold_to_third_party"].astype(bool).astype(int)
    y_val = clf_val["sold_to_third_party"].astype(bool).astype(int)
    y_test = clf_test["sold_to_third_party"].astype(bool).astype(int)

    split_idx = int(len(X_train) * 0.8)
    y_tr_xgb = y_train.iloc[:split_idx]
    scale_pos_weight = float((y_tr_xgb == 0).sum() / max((y_tr_xgb == 1).sum(), 1))

    params = (
        _tune_stage1_params(
            X_train,
            y_train,
            clf_train["sale_year"],
            scale_pos_weight,
            n_trials_override=n_trials_override,
        )
        if run_hpo
        else {k: dict(v) for k, v in STAGE1_BEST_PARAMS.items()}
    )

    if mlflow.active_run() is not None:
        mlflow.end_run()

    # Baseline Logistic Regression
    with mlflow.start_run(run_name="baseline_logistic_regression", tags={"stage": "stage1", "leakage_fix_v1": "true"}):
        lr_model = LogisticRegression(random_state=RANDOM_SEED, **params["lr"])
        lr_model.fit(X_train, y_train)
        prob_val_lr = lr_model.predict_proba(X_val)[:, 1]
        mlflow.log_params({"model": "LogisticRegression", **params["lr"]})
        mlflow.log_metrics(
            {
                "val_roc_auc": float(roc_auc_score(y_val, prob_val_lr)),
                "val_pr_auc": float(average_precision_score(y_val, prob_val_lr)),
                "val_brier": float(brier_score_loss(y_val, prob_val_lr)),
            }
        )

    rf_params = dict(params["rf"])
    rf_max_depth = rf_params.pop("max_depth")
    rf_model = RandomForestClassifier(
        **rf_params,
        max_depth=rf_max_depth if rf_max_depth is not None and rf_max_depth < 20 else None,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    xgb_model = xgb.XGBClassifier(
        **params["xgb"],
        tree_method="hist",
        device="cpu",
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=RANDOM_SEED,
        verbosity=0,
    )
    xgb_model.fit(X_train, y_train, verbose=False)

    lgbm_model = lgb.LGBMClassifier(
        **params["lgbm"],
        objective="binary",
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        subsample_freq=1,
        verbose=-1,
    )
    lgbm_model.fit(X_train, y_train)

    cb_model = CatBoostClassifier(
        **params["cb"],
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=RANDOM_SEED,
        verbose=False,
        thread_count=-1,
        auto_class_weights="Balanced",
        early_stopping_rounds=50,
        allow_writing_files=False,
    )
    cb_model.fit(X_train, y_train, verbose=False)

    base_models = {
        "rf": rf_model,
        "xgb": xgb_model,
        "lgbm": lgbm_model,
        "cb": cb_model,
    }

    val_preds: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}
    for key in BASE_MODEL_KEYS:
        model = base_models[key]
        val_preds[key] = model.predict_proba(X_val)[:, 1]
        test_preds[key] = model.predict_proba(X_test)[:, 1]
        with mlflow.start_run(
            run_name=f"{key}_stage1",
            tags={"stage": "stage1", "hpo": str(run_hpo).lower(), "leakage_fix_v1": "true"},
        ):
            mlflow.log_params({"model": key, **params[key]})
            mlflow.log_metrics(
                {
                    "val_roc_auc": float(roc_auc_score(y_val, val_preds[key])),
                    "val_pr_auc": float(average_precision_score(y_val, val_preds[key])),
                    "val_brier": float(brier_score_loss(y_val, val_preds[key])),
                }
            )

    Z_val = np.column_stack([val_preds[k] for k in BASE_MODEL_KEYS])
    meta_clf = LogisticRegression(max_iter=2000, random_state=RANDOM_SEED)
    meta_clf.fit(Z_val, y_val)

    stacking_clf = StackingClassifierWrapper(
        base_models=base_models,
        meta=meta_clf,
        base_keys=list(BASE_MODEL_KEYS),
    )

    prob_val_stk = stacking_clf.predict_proba(X_val)[:, 1]
    prob_test_stk = stacking_clf.predict_proba(X_test)[:, 1]
    threshold_youden = _compute_youden_threshold(y_val.to_numpy(), prob_val_stk)

    val_roc_auc = float(roc_auc_score(y_val, prob_val_stk))
    val_pr_auc = float(average_precision_score(y_val, prob_val_stk))
    val_brier = float(brier_score_loss(y_val, prob_val_stk))

    oot_preds = (prob_test_stk >= threshold_youden).astype(int)
    oot_roc_auc = float(roc_auc_score(y_test, prob_test_stk))
    oot_pr_auc = float(average_precision_score(y_test, prob_test_stk))
    oot_brier = float(brier_score_loss(y_test, prob_test_stk))
    oot_f1 = float(f1_score(y_test, oot_preds))

    weights = {k: float(round(w, 4)) for k, w in zip(BASE_MODEL_KEYS, meta_clf.coef_[0])}
    registered_name = (
        io.config.table_fqn("stage1_final_model")
        if io.config.execution_mode == "databricks"
        else None
    )

    registered_fqn: str | None = None
    registered_version: str | None = None
    with mlflow.start_run(
        run_name="stacking_classifier",
        tags={"stage": "stage1", "hpo": str(run_hpo).lower(), "leakage_fix_v1": "true"},
    ) as run:
        run_id = run.info.run_id
        mlflow.log_params(
            {
                "model": "StackingClassifier",
                "meta": "LogisticRegression",
                **{f"w_{k}": v for k, v in weights.items()},
            }
        )
        mlflow.log_metrics(
            {
                "val_roc_auc": val_roc_auc,
                "val_pr_auc": val_pr_auc,
                "val_brier": val_brier,
                "threshold_youden": threshold_youden,
                "oot_roc_auc": oot_roc_auc,
                "oot_pr_auc": oot_pr_auc,
                "oot_brier": oot_brier,
                "oot_f1": oot_f1,
            }
        )
        signature = infer_signature(X_val, stacking_clf.predict_proba(X_val))
        model_info = mlflow.sklearn.log_model(
            stacking_clf,
            artifact_path="model",
            signature=signature,
            registered_model_name=registered_name,
        )
        if io.config.execution_mode == "databricks":
            registered_fqn, registered_version = io.register_uc_model_candidate(
                model_info,
                model_name="stage1_final_model",
                run_id=run_id,
            )

    return {
        "model": stacking_clf,
        "run_id": run_id,
        "run_name": "stacking_classifier",
        "registered_model": registered_fqn,
        "model_version": registered_version,
        "threshold_youden": threshold_youden,
        "clf_test": clf_test,
        "X_test": X_test,
        "y_test": y_test,
        "test_preds": test_preds,
        "prob_test_stk": prob_test_stk,
        "metrics": {
            "val_roc_auc": val_roc_auc,
            "val_pr_auc": val_pr_auc,
            "val_brier": val_brier,
            "oot_roc_auc": oot_roc_auc,
            "oot_pr_auc": oot_pr_auc,
            "oot_brier": oot_brier,
            "oot_f1": oot_f1,
        },
    }


def _train_stage2(
    io: PlatformIO,
    reg_df: pd.DataFrame,
    features_reg: list[str],
    run_hpo: bool = False,
    n_trials_override: int | None = None,
) -> dict[str, Any]:
    """Train Stage 2 base models + StackingRegressorWrapper and log/register in MLflow."""
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature
    reg_train, reg_val, reg_test = _split_temporal(reg_df)
    XR_train = _numeric_matrix(reg_train, features_reg)
    XR_val = _numeric_matrix(reg_val, features_reg)
    XR_test = _numeric_matrix(reg_test, features_reg)

    yR_train = reg_train["log_price_detrended"].astype(float)
    yR_val = reg_val["log_price_detrended"].astype(float)
    yR_test = reg_test["log_price_detrended"].astype(float)

    params = (
        _tune_stage2_params(
            XR_train,
            yR_train,
            reg_train["sale_year"],
            n_trials_override=n_trials_override,
        )
        if run_hpo
        else {k: dict(v) for k, v in STAGE2_BEST_PARAMS.items()}
    )

    if mlflow.active_run() is not None:
        mlflow.end_run()

    # Baseline Ridge Regression
    with mlflow.start_run(run_name="baseline_ridge_regression", tags={"stage": "stage2", "leakage_fix_v1": "true"}):
        ridge_model = Ridge(random_state=RANDOM_SEED, **params["ridge"])
        ridge_model.fit(XR_train, yR_train)
        pred_val_ridge = ridge_model.predict(XR_val)
        mlflow.log_params({"model": "Ridge", **params["ridge"]})
        mlflow.log_metrics(
            {
                "val_rmse_log": float(np.sqrt(np.mean((yR_val - pred_val_ridge) ** 2))),
                "val_r2": float(r2_score(yR_val, pred_val_ridge)),
            }
        )

    rf_params = dict(params["rf"])
    rf_max_depth = rf_params.pop("max_depth")
    rf_reg = RandomForestRegressor(
        **rf_params,
        max_depth=rf_max_depth if rf_max_depth is not None and rf_max_depth < 20 else None,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf_reg.fit(XR_train, yR_train)

    xgb_reg = xgb.XGBRegressor(
        **params["xgb"],
        tree_method="hist",
        device="cpu",
        n_jobs=-1,
        objective="reg:squarederror",
        random_state=RANDOM_SEED,
        verbosity=0,
    )
    xgb_reg.fit(XR_train, yR_train, verbose=False)

    lgbm_reg = lgb.LGBMRegressor(
        **params["lgbm"],
        objective="regression",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        subsample_freq=1,
        verbose=-1,
    )
    lgbm_reg.fit(XR_train, yR_train)

    cb_reg = CatBoostRegressor(
        **params["cb"],
        loss_function="RMSE",
        random_seed=RANDOM_SEED,
        verbose=False,
        thread_count=-1,
        early_stopping_rounds=50,
        allow_writing_files=False,
    )
    cb_reg.fit(XR_train, yR_train, verbose=False)

    base_models = {
        "rf": rf_reg,
        "xgb": xgb_reg,
        "lgbm": lgbm_reg,
        "cb": cb_reg,
    }

    val_preds: dict[str, np.ndarray] = {}
    for key in BASE_MODEL_KEYS:
        model = base_models[key]
        val_preds[key] = model.predict(XR_val)
        with mlflow.start_run(
            run_name=f"{key}_stage2",
            tags={"stage": "stage2", "hpo": str(run_hpo).lower(), "leakage_fix_v1": "true"},
        ):
            mlflow.log_params({"model": f"{key}_reg", **params[key]})
            mlflow.log_metrics(
                {
                    "val_rmse_log": float(np.sqrt(np.mean((yR_val - val_preds[key]) ** 2))),
                    "val_r2": float(r2_score(yR_val, val_preds[key])),
                }
            )

    Z_val = np.column_stack([val_preds[k] for k in BASE_MODEL_KEYS])
    meta_reg = Ridge(alpha=1.0, random_state=RANDOM_SEED)
    meta_reg.fit(Z_val, yR_val)

    stacking_reg = StackingRegressorWrapper(
        base_models=base_models,
        meta=meta_reg,
        base_keys=list(BASE_MODEL_KEYS),
    )

    pred_val_stk = stacking_reg.predict(XR_val)
    val_rmse_log = float(np.sqrt(np.mean((yR_val - pred_val_stk) ** 2)))
    val_r2 = float(r2_score(yR_val, pred_val_stk))
    sigma2_reg = float(np.var(yR_val.to_numpy() - pred_val_stk))

    sold_mask_test = reg_test["sold_to_third_party"].astype(bool).to_numpy()
    XR_test_sold = XR_test.loc[sold_mask_test]
    yR_test_sold = yR_test.loc[sold_mask_test]
    pred_test_sold = stacking_reg.predict(XR_test_sold)
    oot_rmse_log = float(np.sqrt(np.mean((yR_test_sold - pred_test_sold) ** 2)))
    oot_r2 = float(r2_score(yR_test_sold, pred_test_sold))

    weights_r = {k: float(round(w, 4)) for k, w in zip(BASE_MODEL_KEYS, meta_reg.coef_)}
    registered_name = (
        io.config.table_fqn("stage2_final_model")
        if io.config.execution_mode == "databricks"
        else None
    )

    registered_fqn: str | None = None
    registered_version: str | None = None
    with mlflow.start_run(
        run_name="stacking_regressor",
        tags={"stage": "stage2", "hpo": str(run_hpo).lower(), "leakage_fix_v1": "true"},
    ) as run:
        run_id = run.info.run_id
        mlflow.log_params(
            {
                "model": "StackingRegressor",
                "meta": "Ridge",
                **{f"w_{k}": v for k, v in weights_r.items()},
            }
        )
        mlflow.log_metrics(
            {
                "val_rmse_log": val_rmse_log,
                "val_r2": val_r2,
                "val_sigma2_log": sigma2_reg,
                "oot_rmse_log": oot_rmse_log,
                "oot_r2": oot_r2,
            }
        )
        signature = infer_signature(XR_val, pred_val_stk)
        model_info = mlflow.sklearn.log_model(
            stacking_reg,
            artifact_path="model",
            signature=signature,
            registered_model_name=registered_name,
        )
        if io.config.execution_mode == "databricks":
            registered_fqn, registered_version = io.register_uc_model_candidate(
                model_info,
                model_name="stage2_final_model",
                run_id=run_id,
            )

    return {
        "model": stacking_reg,
        "base_models": base_models,
        "run_id": run_id,
        "run_name": "stacking_regressor",
        "registered_model": registered_fqn,
        "model_version": registered_version,
        "sigma2_reg": sigma2_reg,
        "reg_test": reg_test,
        "XR_test": XR_test,
        "yR_test": yR_test,
        "metrics": {
            "val_rmse_log": val_rmse_log,
            "val_r2": val_r2,
            "val_sigma2_log": sigma2_reg,
            "oot_rmse_log": oot_rmse_log,
            "oot_r2": oot_r2,
        },
    }


def _train_surrogates(
    stacking_clf: StackingClassifierWrapper,
    stacking_reg: StackingRegressorWrapper,
    X_test: pd.DataFrame,
    XR_test: pd.DataFrame,
) -> tuple[lgb.LGBMRegressor, lgb.LGBMRegressor, float, float]:
    """Train LightGBM surrogate explainers on OOT predictions for downstream SHAP auditing."""
    surrogate_clf = lgb.LGBMRegressor(**SURROGATE_LGBM_PARAMS)
    y_stack_clf = stacking_clf.predict_proba(X_test)[:, 1]
    surrogate_clf.fit(X_test, y_stack_clf)
    r2_clf = float(r2_score(y_stack_clf, surrogate_clf.predict(X_test)))

    surrogate_reg = lgb.LGBMRegressor(**SURROGATE_LGBM_PARAMS)
    y_stack_reg = stacking_reg.predict(XR_test)
    surrogate_reg.fit(XR_test, y_stack_reg)
    r2_reg = float(r2_score(y_stack_reg, surrogate_reg.predict(XR_test)))
    return surrogate_clf, surrogate_reg, r2_clf, r2_reg


def run_training(
    io: PlatformIO,
    run_hpo: bool = False,
    n_trials_override: int | None = None,
) -> dict[str, Any]:
    """Execute Stage 04 (`tfm-train`): train Stage 1 & 2, log MLflow/UC, write 8 artifacts."""
    io.ensure_uc_namespace()
    experiment_name = io.configure_mlflow()

    clf_df = io.read_table("classification_ready")
    reg_df = io.read_table("regression_ready")
    univ_df = io.read_table("inference_universe").copy()

    features_clf = [c for c in clf_df.columns if c not in set(CLF_META)]
    features_reg = [c for c in reg_df.columns if c not in set(REG_META)]

    stage1 = _train_stage1(
        io,
        clf_df,
        features_clf,
        run_hpo=run_hpo,
        n_trials_override=n_trials_override,
    )
    stage2 = _train_stage2(
        io,
        reg_df,
        features_reg,
        run_hpo=run_hpo,
        n_trials_override=n_trials_override,
    )

    stacking_clf: StackingClassifierWrapper = stage1["model"]
    stacking_reg: StackingRegressorWrapper = stage2["model"]

    surrogate_clf, surrogate_reg, r2_surr_clf, r2_surr_reg = _train_surrogates(
        stacking_clf,
        stacking_reg,
        stage1["X_test"],
        stage2["XR_test"],
    )

    # ── Build the 3 OOT / Universe prediction Parquets ──
    clf_test: pd.DataFrame = stage1["clf_test"]
    reg_test: pd.DataFrame = stage2["reg_test"]
    id_keys = (
        ["lot_uid"]
        if "lot_uid" in reg_test.columns and "lot_uid" in clf_test.columns
        else ["sale_name", "sale_year", "day", "lot"]
    )
    sold_info = clf_test[id_keys + ["sold_to_third_party"]].copy()
    aug = reg_test[id_keys].merge(sold_info, on=id_keys, how="left")
    sold_mask = aug["sold_to_third_party"].fillna(False).to_numpy(dtype=bool)

    XR_test_sold = stage2["XR_test"].loc[sold_mask]
    yR_test_sold = stage2["yR_test"].loc[sold_mask]
    lym_test_sold = reg_test.loc[sold_mask, "log_year_median_price_prior"].astype(float)

    clf_export = clf_test[id_keys].copy()
    clf_export["sold_to_third_party"] = stage1["y_test"].to_numpy(dtype=bool)
    clf_export["prob_rf"] = stage1["test_preds"]["rf"]
    clf_export["prob_xgb"] = stage1["test_preds"]["xgb"]
    clf_export["prob_lgbm"] = stage1["test_preds"]["lgbm"]
    clf_export["prob_cb"] = stage1["test_preds"]["cb"]
    clf_export["prob_stacking"] = stage1["prob_test_stk"]

    reg_export = reg_test.loc[sold_mask, id_keys].copy()
    reg_export["log_year_median"] = lym_test_sold.to_numpy()
    reg_export["log_price_true"] = reg_test.loc[sold_mask, "log_price_gns"].to_numpy(dtype=float)
    reg_export["log_price_detrended_true"] = yR_test_sold.to_numpy(dtype=float)
    reg_export["log_price_pred_rf"] = stage2["base_models"]["rf"].predict(XR_test_sold)
    reg_export["log_price_pred_xgb"] = stage2["base_models"]["xgb"].predict(XR_test_sold)
    reg_export["log_price_pred_lgbm"] = stage2["base_models"]["lgbm"].predict(XR_test_sold)
    reg_export["log_price_pred_cb"] = stage2["base_models"]["cb"].predict(XR_test_sold)
    reg_export["log_price_pred_stacking"] = stacking_reg.predict(XR_test_sold)

    sigma2_reg = float(stage2["sigma2_reg"])
    X_univ_reg = _numeric_matrix(univ_df, features_reg).fillna(0.0)
    log_price_all = stacking_reg.predict(X_univ_reg)
    univ_lym = (
        univ_df["log_year_median_price_prior"]
        .astype(float)
        .fillna(univ_df["log_year_median_price_prior"].astype(float).median())
    )
    univ_df["log_price_pred"] = log_price_all
    univ_df["price_nominal_pred"] = np.exp(log_price_all + univ_lym + sigma2_reg / 2.0)
    univ_df["prob_sold"] = stacking_clf.predict_proba(_numeric_matrix(univ_df, features_clf))[:, 1]
    univ_df["expected_price"] = univ_df["prob_sold"] * univ_df["price_nominal_pred"]

    univ_export = univ_df[
        [
            "lot_uid",
            "sale_year",
            "sold_to_third_party",
            "vendor_buyback",
            "lot_not_sold",
            "price_gns",
            "prob_sold",
            "log_price_pred",
            "price_nominal_pred",
            "expected_price",
        ]
    ].copy()

    metadata: dict[str, Any] = {
        "stage1_model": stage1["run_name"],
        "stage1_run_id": stage1["run_id"],
        "stage2_model": stage2["run_name"],
        "stage2_run_id": stage2["run_id"],
        "threshold_youden": float(stage1["threshold_youden"]),
        "sigma2_reg": sigma2_reg,
        "features_clf": features_clf,
        "features_reg": features_reg,
        "stage1_registered_model": stage1["registered_model"],
        "stage1_model_version": stage1["model_version"],
        "stage2_registered_model": stage2["registered_model"],
        "stage2_model_version": stage2["model_version"],
    }

    # ── Persist all 8 artifacts via PlatformIO ──
    stage1_joblib_dest = io.write_joblib(stacking_clf, io.resolve_model_path("stage1_final_model.joblib"))
    stage2_joblib_dest = io.write_joblib(stacking_reg, io.resolve_model_path("stage2_final_model.joblib"))
    surr_clf_dest = io.write_joblib(surrogate_clf, io.resolve_model_path("surrogate_clf_lgbm.joblib"))
    surr_reg_dest = io.write_joblib(surrogate_reg, io.resolve_model_path("surrogate_reg_lgbm.joblib"))
    metadata_dest = io.write_json(metadata, io.resolve_model_path("final_model_metadata.json"))

    clf_preds_dest = io.write_parquet_artifact(
        clf_export, io.resolve_analysis_path("audit_clf_predictions.parquet")
    )
    reg_preds_dest = io.write_parquet_artifact(
        reg_export, io.resolve_analysis_path("audit_reg_predictions.parquet")
    )
    univ_preds_dest = io.write_parquet_artifact(
        univ_export, io.resolve_analysis_path("audit_universe_predictions.parquet")
    )

    return {
        "experiment_name": experiment_name,
        "run_hpo": run_hpo,
        "stage1_run_id": stage1["run_id"],
        "stage2_run_id": stage2["run_id"],
        "stage1_registered_model": stage1["registered_model"],
        "stage1_model_version": stage1["model_version"],
        "stage2_registered_model": stage2["registered_model"],
        "stage2_model_version": stage2["model_version"],
        "stage1_metrics": stage1["metrics"],
        "stage2_metrics": stage2["metrics"],
        "surrogate_r2_clf": r2_surr_clf,
        "surrogate_r2_reg": r2_surr_reg,
        "artifacts": {
            "stage1_final_model": stage1_joblib_dest,
            "stage2_final_model": stage2_joblib_dest,
            "surrogate_clf_lgbm": surr_clf_dest,
            "surrogate_reg_lgbm": surr_reg_dest,
            "final_model_metadata": metadata_dest,
            "audit_clf_predictions": clf_preds_dest,
            "audit_reg_predictions": reg_preds_dest,
            "audit_universe_predictions": univ_preds_dest,
        },
    }
