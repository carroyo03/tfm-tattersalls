"""Single-node Pandas orchestration for Stage 05 (`tfm-audit`) Quality Gate & UC Promotion.

Reuses structural checks from ``src.final_audit``, metrics from ``src.evaluation``,
and subgroup slicing from ``src.audit`` without altering them. Computes native LightGBM
TreeSHAP importances (``pred_contrib=True``) without requiring the ``shap`` package,
generates headless diagnostic reports, and atomically promotes ``@candidate`` -> ``@champion``
in Unity Catalog only when 100% of gates pass.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, r2_score

from src.audit import subgroup_stability_slice
from src.constants import TEST_MIN_YEAR
from src.evaluation import (
    classification_discrimination,
    expected_calibration_error,
    regression_metrics,
)
from src.final_audit import _check_ids, _check_regression_universe, _require_columns
from src.platform_io import PlatformIO

# Immutable production Quality & Drift Gate thresholds (README §5 golden baseline)
BASELINE_OOT_RMSE_LOG = 1.1229
MAX_OOT_RMSE_LOG = BASELINE_OOT_RMSE_LOG * 1.05  # 1.179045 (+5% max drift)
MIN_OOT_R2_LOG = 0.0

BASELINE_OOT_AUC_PR = 0.9214
MIN_OOT_AUC_PR = BASELINE_OOT_AUC_PR * 0.95  # 0.87533
MIN_OOT_AUC_ROC = 0.55
MAX_OOT_ECE = 0.10

MIN_SURROGATE_R2 = 0.95
SUBGROUP_N_BOOT = 500
SURROGATE_SAMPLE_MAX = 1500
RANDOM_SEED = 42


def _compute_native_treeshap_importance(
    surrogate: Any,
    X_sample: pd.DataFrame,
    feature_names: list[str],
) -> dict[str, float]:
    """Compute mean(|SHAP|) per feature using LightGBM native pred_contrib=True."""
    contribs = np.asarray(surrogate.booster_.predict(X_sample, pred_contrib=True), dtype=float)
    if contribs.ndim != 2 or contribs.shape[1] != len(feature_names) + 1:
        raise AssertionError(
            f"Unexpected TreeSHAP pred_contrib shape {contribs.shape}; "
            f"expected ({len(X_sample)}, {len(feature_names) + 1})."
        )
    # Exclude the trailing base_value / bias column
    shap_values = contribs[:, :-1]
    mean_abs = np.abs(shap_values).mean(axis=0)
    ranked = sorted(
        zip(feature_names, mean_abs.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )
    return {feat: float(val) for feat, val in ranked}


def _attach_sale_year(
    preds_df: pd.DataFrame,
    source_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach sale_year to prediction DataFrame via lot_uid when absent."""
    if "sale_year" in preds_df.columns:
        return preds_df.copy()
    if "lot_uid" not in preds_df.columns or "lot_uid" not in source_df.columns:
        return preds_df.copy()
    return preds_df.merge(
        source_df[["lot_uid", "sale_year"]].drop_duplicates(subset=["lot_uid"]),
        on="lot_uid",
        how="left",
    )


def _write_diagnostic_figure(
    io: PlatformIO,
    shap_clf: dict[str, float],
    shap_reg: dict[str, float],
    r2_clf: float,
    r2_reg: float,
) -> str:
    """Render headless 2-panel native TreeSHAP summary figure to PNG."""
    os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    panels = [
        (axes[0], shap_clf, f"Stage 1 Native TreeSHAP (Surrogate R²={r2_clf:.3f})"),
        (axes[1], shap_reg, f"Stage 2 Native TreeSHAP (Surrogate R²={r2_reg:.3f})"),
    ]
    for ax, imp_map, title in panels:
        top_items = list(imp_map.items())[:10]
        feats = [item[0] for item in reversed(top_items)]
        vals = [item[1] for item in reversed(top_items)]
        ax.barh(feats, vals, color="#2563eb", alpha=0.85)
        ax.set_title(title)
        ax.set_xlabel("Mean |SHAP value|")
        ax.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    dest = Path(io.resolve_report_path("audit_shap_summary.png"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return str(dest)


def run_audit(io: PlatformIO) -> dict[str, Any]:
    """Execute Stage 05 (`tfm-audit`) blocking gates, reporting, and UC @champion promotion."""
    io.ensure_uc_namespace()

    clf_df = io.read_table("classification_ready")
    reg_df = io.read_table("regression_ready")
    univ_df = io.read_table("inference_universe")

    # ── [GATE 1/5] Structural IDs & universe consistency ──
    id_key = _check_ids(clf_df, reg_df, univ_df)
    print(f"[GATE 1/5] PASS — ID key={id_key}, universe consistency verified")

    # ── [GATE 2/5] Sold-only regression universe ──
    _check_regression_universe(reg_df)
    print("[GATE 2/5] PASS — regression_ready is strictly sold-only (0 non-sold / 0 buybacks)")

    # ── [GATE 3/5] 8 training artifacts present, readable, and 0 NaNs in predictions ──
    stacking_clf = io.read_joblib(io.resolve_model_path("stage1_final_model.joblib"))
    stacking_reg = io.read_joblib(io.resolve_model_path("stage2_final_model.joblib"))
    surrogate_clf = io.read_joblib(io.resolve_model_path("surrogate_clf_lgbm.joblib"))
    surrogate_reg = io.read_joblib(io.resolve_model_path("surrogate_reg_lgbm.joblib"))
    metadata = io.read_json(io.resolve_model_path("final_model_metadata.json"))

    clf_preds = io.read_parquet_artifact(io.resolve_analysis_path("audit_clf_predictions.parquet"))
    reg_preds = io.read_parquet_artifact(io.resolve_analysis_path("audit_reg_predictions.parquet"))
    univ_preds = io.read_parquet_artifact(io.resolve_analysis_path("audit_universe_predictions.parquet"))

    _require_columns(
        metadata_df := pd.DataFrame([metadata]),
        [
            "stage1_model",
            "stage1_run_id",
            "stage2_model",
            "stage2_run_id",
            "threshold_youden",
            "sigma2_reg",
            "features_clf",
            "features_reg",
        ],
        "final_model_metadata",
    )
    del metadata_df

    clf_req_cols = ["lot_uid", "sold_to_third_party", "prob_stacking"]
    reg_req_cols = ["lot_uid", "log_price_detrended_true", "log_price_pred_stacking"]
    univ_req_cols = [
        "lot_uid",
        "sale_year",
        "sold_to_third_party",
        "prob_sold",
        "log_price_pred",
        "price_nominal_pred",
        "expected_price",
    ]
    _require_columns(clf_preds, clf_req_cols, "audit_clf_predictions")
    _require_columns(reg_preds, reg_req_cols, "audit_reg_predictions")
    _require_columns(univ_preds, univ_req_cols, "audit_universe_predictions")

    for label, df_check, cols_check in [
        ("audit_clf_predictions", clf_preds, clf_req_cols),
        ("audit_reg_predictions", reg_preds, reg_req_cols),
        ("audit_universe_predictions", univ_preds, univ_req_cols),
    ]:
        nan_counts = df_check[cols_check].isna().sum()
        bad_cols = {col: int(cnt) for col, cnt in nan_counts.items() if cnt > 0}
        if bad_cols:
            raise AssertionError(f"NaN values detected in {label}: {bad_cols}")
    print("[GATE 3/5] PASS — all 8 training artifacts loaded with 0 NaNs in predictions")

    # ── [GATE 4/5] Quantitative Quality & Drift Gate (immutable thresholds) ──
    disc = classification_discrimination(
        clf_preds["sold_to_third_party"],
        clf_preds["prob_stacking"],
        n_boot=0,
    )
    ece = float(expected_calibration_error(clf_preds["sold_to_third_party"], clf_preds["prob_stacking"]))
    reg_met = regression_metrics(
        reg_preds["log_price_detrended_true"],
        reg_preds["log_price_pred_stacking"],
        n_boot=0,
    )

    oot_auc_roc = float(disc["auc_roc"])
    oot_auc_pr = float(disc["auc_pr"])
    oot_brier = float(disc["brier"])
    oot_rmse_log = float(reg_met["rmse_log"])
    oot_r2_log = float(reg_met["r2_log"])
    oot_bias_log = float(reg_met["bias_log"])

    if oot_rmse_log > MAX_OOT_RMSE_LOG:
        raise AssertionError(
            f"DRIFT GATE FAILED (Stage 2): oot_rmse_log={oot_rmse_log:.4f} > "
            f"max allowed {MAX_OOT_RMSE_LOG:.4f} (baseline {BASELINE_OOT_RMSE_LOG:.4f} + 5%)."
        )
    if oot_r2_log <= MIN_OOT_R2_LOG:
        raise AssertionError(
            f"QUALITY GATE FAILED (Stage 2): oot_r2_log={oot_r2_log:.4f} <= {MIN_OOT_R2_LOG:.4f}."
        )
    if oot_auc_pr < MIN_OOT_AUC_PR:
        raise AssertionError(
            f"QUALITY GATE FAILED (Stage 1): oot_auc_pr={oot_auc_pr:.4f} < "
            f"min required {MIN_OOT_AUC_PR:.4f} (baseline {BASELINE_OOT_AUC_PR:.4f} - 5%)."
        )
    if oot_auc_roc < MIN_OOT_AUC_ROC:
        raise AssertionError(
            f"QUALITY GATE FAILED (Stage 1): oot_auc_roc={oot_auc_roc:.4f} < {MIN_OOT_AUC_ROC:.4f}."
        )
    if ece > MAX_OOT_ECE:
        raise AssertionError(
            f"CALIBRATION GATE FAILED (Stage 1): oot_ece={ece:.4f} > max allowed {MAX_OOT_ECE:.4f}."
        )
    print(
        f"[GATE 4/5] PASS — OOT AUC-PR={oot_auc_pr:.4f}, AUC-ROC={oot_auc_roc:.4f}, "
        f"ECE={ece:.4f}, RMSE_log={oot_rmse_log:.4f}, R²_log={oot_r2_log:.4f}"
    )

    # ── [GATE 5/5] Surrogate fidelity & native LightGBM TreeSHAP ──
    features_clf: list[str] = list(metadata["features_clf"])
    features_reg: list[str] = list(metadata["features_reg"])
    _require_columns(clf_df, features_clf, "classification_ready")
    _require_columns(reg_df, features_reg, "regression_ready")

    clf_oot = clf_df[clf_df["sale_year"] >= TEST_MIN_YEAR]
    reg_oot = reg_df[reg_df["sale_year"] >= TEST_MIN_YEAR]
    if clf_oot.empty or reg_oot.empty:
        raise AssertionError(f"Empty OOT slice for sale_year >= {TEST_MIN_YEAR}.")

    clf_sample_X = (
        clf_oot[features_clf]
        .sample(min(SURROGATE_SAMPLE_MAX, len(clf_oot)), random_state=RANDOM_SEED)
        .apply(pd.to_numeric, errors="coerce")
        .astype(float)
    )
    reg_sample_X = (
        reg_oot[features_reg]
        .sample(min(SURROGATE_SAMPLE_MAX, len(reg_oot)), random_state=RANDOM_SEED)
        .apply(pd.to_numeric, errors="coerce")
        .astype(float)
    )

    y_stack_clf = stacking_clf.predict_proba(clf_sample_X)[:, 1]
    y_surr_clf = surrogate_clf.predict(clf_sample_X)
    surrogate_r2_clf = float(r2_score(y_stack_clf, y_surr_clf))

    y_stack_reg = stacking_reg.predict(reg_sample_X)
    y_surr_reg = surrogate_reg.predict(reg_sample_X)
    surrogate_r2_reg = float(r2_score(y_stack_reg, y_surr_reg))

    if surrogate_r2_clf < MIN_SURROGATE_R2:
        raise AssertionError(
            f"SURROGATE FIDELITY GATE FAILED (Stage 1): R²={surrogate_r2_clf:.4f} < {MIN_SURROGATE_R2:.2f}."
        )
    if surrogate_r2_reg < MIN_SURROGATE_R2:
        raise AssertionError(
            f"SURROGATE FIDELITY GATE FAILED (Stage 2): R²={surrogate_r2_reg:.4f} < {MIN_SURROGATE_R2:.2f}."
        )

    shap_clf = _compute_native_treeshap_importance(surrogate_clf, clf_sample_X, features_clf)
    shap_reg = _compute_native_treeshap_importance(surrogate_reg, reg_sample_X, features_reg)
    print(
        f"[GATE 5/5] PASS — Surrogate R² CLF={surrogate_r2_clf:.4f}, REG={surrogate_r2_reg:.4f}"
    )

    # ── Subgroup stability by sale_year (n_boot=500) ──
    clf_with_yr = _attach_sale_year(clf_preds, clf_df)
    reg_with_yr = _attach_sale_year(reg_preds, reg_df)

    clf_min_n = min(30, max(5, len(clf_with_yr) // max(1, clf_with_yr["sale_year"].nunique() * 2)))
    reg_min_n = min(30, max(5, len(reg_with_yr) // max(1, reg_with_yr["sale_year"].nunique() * 2)))

    clf_yearly_stab = subgroup_stability_slice(
        clf_with_yr,
        slice_col="sale_year",
        metric_fn=lambda g: float(average_precision_score(g["sold_to_third_party"], g["prob_stacking"])),
        min_n=clf_min_n,
        n_boot=SUBGROUP_N_BOOT,
        random_state=RANDOM_SEED,
    )
    reg_yearly_stab = subgroup_stability_slice(
        reg_with_yr,
        slice_col="sale_year",
        metric_fn=lambda g: float(
            np.sqrt(np.mean((g["log_price_detrended_true"] - g["log_price_pred_stacking"]) ** 2))
        ),
        min_n=reg_min_n,
        n_boot=SUBGROUP_N_BOOT,
        random_state=RANDOM_SEED,
    )

    # ── Atomic @candidate -> @champion promotion in UC (verify BOTH before promoting either) ──
    experiment_name = io.configure_mlflow()
    promoted_models: dict[str, dict[str, str]] = {}
    if io.config.execution_mode == "databricks":
        s1_fqn, s1_ver = io.verify_uc_candidate_version(
            "stage1_final_model",
            metadata.get("stage1_model_version"),
        )
        s2_fqn, s2_ver = io.verify_uc_candidate_version(
            "stage2_final_model",
            metadata.get("stage2_model_version"),
        )
        io.promote_uc_model_champion("stage1_final_model", s1_ver)
        io.promote_uc_model_champion("stage2_final_model", s2_ver)
        promoted_models = {
            "stage1_final_model": {"registered_model": s1_fqn, "version": s1_ver, "alias": "champion"},
            "stage2_final_model": {"registered_model": s2_fqn, "version": s2_ver, "alias": "champion"},
        }

    # ── Persist headless diagnostic figure & audit_report.json ──
    figure_path = _write_diagnostic_figure(
        io,
        shap_clf=shap_clf,
        shap_reg=shap_reg,
        r2_clf=surrogate_r2_clf,
        r2_reg=surrogate_r2_reg,
    )
    report_payload: dict[str, Any] = {
        "execution_mode": io.config.execution_mode,
        "gates_passed": 5,
        "id_key": id_key,
        "dataset_rows": {
            "classification_ready": int(len(clf_df)),
            "regression_ready": int(len(reg_df)),
            "inference_universe": int(len(univ_df)),
            "oot_clf": int(len(clf_preds)),
            "oot_reg": int(len(reg_preds)),
        },
        "metrics": {
            "oot_auc_roc": oot_auc_roc,
            "oot_auc_pr": oot_auc_pr,
            "oot_brier": oot_brier,
            "oot_ece": ece,
            "oot_rmse_log": oot_rmse_log,
            "oot_r2_log": oot_r2_log,
            "oot_bias_log": oot_bias_log,
            "surrogate_r2_clf": surrogate_r2_clf,
            "surrogate_r2_reg": surrogate_r2_reg,
        },
        "thresholds": {
            "max_oot_rmse_log": MAX_OOT_RMSE_LOG,
            "min_oot_r2_log": MIN_OOT_R2_LOG,
            "min_oot_auc_pr": MIN_OOT_AUC_PR,
            "min_oot_auc_roc": MIN_OOT_AUC_ROC,
            "max_oot_ece": MAX_OOT_ECE,
            "min_surrogate_r2": MIN_SURROGATE_R2,
        },
        "treeshap_top10": {
            "stage1": dict(list(shap_clf.items())[:10]),
            "stage2": dict(list(shap_reg.items())[:10]),
        },
        "subgroup_stability": {
            "stage1_auc_pr_by_year": clf_yearly_stab.to_dict(orient="records"),
            "stage2_rmse_log_by_year": reg_yearly_stab.to_dict(orient="records"),
        },
        "promoted_models": promoted_models,
        "figure_path": figure_path,
    }
    report_path = io.write_json(report_payload, io.resolve_report_path("audit_report.json"))

    # ── Log MLflow audit run ──
    import mlflow

    if mlflow.active_run() is not None:
        mlflow.end_run()
    with mlflow.start_run(
        run_name="model_audit_gate",
        tags={"stage": "audit_gate", "execution_mode": io.config.execution_mode},
    ) as run:
        audit_run_id = run.info.run_id
        mlflow.log_metrics(
            {
                "audit_passed": 1.0,
                "oot_auc_roc": oot_auc_roc,
                "oot_auc_pr": oot_auc_pr,
                "oot_brier": oot_brier,
                "oot_ece": ece,
                "oot_rmse_log": oot_rmse_log,
                "oot_r2_log": oot_r2_log,
                "oot_bias_log": oot_bias_log,
                "surrogate_r2_clf": surrogate_r2_clf,
                "surrogate_r2_reg": surrogate_r2_reg,
            }
        )
        mlflow.log_artifact(report_path)
        mlflow.log_artifact(figure_path)

    return {
        "experiment_name": experiment_name,
        "audit_run_id": audit_run_id,
        "gates_passed": 5,
        "metrics": report_payload["metrics"],
        "promoted_models": promoted_models,
        "report_path": report_path,
        "figure_path": figure_path,
    }
