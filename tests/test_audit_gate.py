"""Unit, integration, and sabotage tests for Spec 05: Model Audit Gate & UC @champion."""

from __future__ import annotations

import json
import shutil
import sys
import types
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge

from src import cli
from src.model_wrappers import StackingClassifierWrapper, StackingRegressorWrapper
from src.pipeline_audit import run_audit
from src.pipeline_data import CLF_FEATURES, INF_META, REG_FEATURES
from src.platform_io import PlatformConfig, PlatformIO

REPO_ROOT = Path(__file__).resolve().parent.parent


def _build_calibrated_audit_bundle(
    root: Path,
    *,
    uc_catalog: str = "workspace",
    uc_schema: str = "tattersalls_dev",
    s1_version: str | None = None,
    s2_version: str | None = None,
) -> tuple[Path, Path, Path]:
    """Build synthetic datasets, models, surrogates, and OOT predictions passing all real gates."""
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    lot_counter = 1
    for yr, n_rows in [(2019, 150), (2020, 150), (2021, 150), (2022, 150), (2023, 150)]:
        for i in range(n_rows):
            # ~78-80% positive rate matching Tattersalls distribution, strongly driven by latent x
            x_sig = float(rng.normal(0.0, 1.0))
            prob_true = 1.0 / (1.0 + np.exp(-(1.6 + 1.5 * x_sig)))
            sold = bool(rng.random() < prob_true)
            vendor_bb = (not sold) and (i % 2 == 0)
            lot_ns = (not sold) and (not vendor_bb)

            log_med = 9.2 + 0.03 * (yr - 2019)
            log_detr = 0.8 * x_sig + float(rng.normal(0.0, 0.25))
            log_price = log_med + log_detr if (sold or vendor_bb) else np.nan
            price_gns = float(np.exp(log_price)) if pd.notna(log_price) else np.nan

            row: dict[str, object] = {
                "lot_uid": f"{yr}-1-{lot_counter}",
                "sale_year": yr,
                "sold_to_third_party": sold,
                "vendor_buyback": vendor_bb,
                "lot_not_sold": lot_ns,
                "price_gns": price_gns,
                "log_price_gns": log_price,
                "log_year_median_price_prior": log_med,
                "log_price_detrended": log_detr if (sold or vendor_bb) else np.nan,
            }
            for idx, col in enumerate(dict.fromkeys(CLF_FEATURES + REG_FEATURES)):
                if idx == 0 or col in {"intraday_position", "consignor_frequency"}:
                    row[col] = x_sig
                elif col in {"is_novel_cross", "colour_Gr", "sex_F"}:
                    row[col] = int(x_sig > 0)
                elif col == "lot":
                    row[col] = lot_counter
                elif col == "age_at_sale":
                    row[col] = 3 + (i % 3)
                else:
                    row[col] = round(0.5 * x_sig + float(rng.normal(0.0, 0.2)), 6)
            rows.append(row)
            lot_counter += 1

    full_df = pd.DataFrame(rows)
    clf_cols = CLF_FEATURES + ["sale_year", "sold_to_third_party", "lot_uid", "vendor_buyback", "lot_not_sold"]
    reg_cols = REG_FEATURES + [
        "sold_to_third_party",
        "vendor_buyback",
        "sale_year",
        "lot_uid",
        "log_price_gns",
        "log_year_median_price_prior",
        "log_price_detrended",
    ]
    inf_cols = list(dict.fromkeys(REG_FEATURES + CLF_FEATURES + INF_META))

    clf_df = full_df[clf_cols].copy()
    reg_df = full_df[full_df["sold_to_third_party"] == True][reg_cols].copy()  # noqa: E712
    inf_df = full_df[inf_cols].copy()

    # Train lightweight real base models + stacking wrappers + LGBM surrogates
    clf_train = clf_df[clf_df["sale_year"] <= 2019]
    clf_val = clf_df[(clf_df["sale_year"] >= 2020) & (clf_df["sale_year"] <= 2021)]
    clf_oot = clf_df[clf_df["sale_year"] >= 2022]

    reg_train = reg_df[reg_df["sale_year"] <= 2019]
    reg_val = reg_df[(reg_df["sale_year"] >= 2020) & (reg_df["sale_year"] <= 2021)]
    reg_oot = reg_df[reg_df["sale_year"] >= 2022]

    base_clf = LogisticRegression(random_state=42, max_iter=1000).fit(
        clf_train[CLF_FEATURES].astype(float), clf_train["sold_to_third_party"].astype(int)
    )
    z_val_c = np.column_stack([base_clf.predict_proba(clf_val[CLF_FEATURES].astype(float))[:, 1]])
    meta_clf = LogisticRegression(random_state=42, max_iter=1000).fit(
        z_val_c, clf_val["sold_to_third_party"].astype(int)
    )
    stacking_clf = StackingClassifierWrapper(base_models={"lr": base_clf}, meta=meta_clf, base_keys=["lr"])

    base_reg = Ridge(alpha=1.0, random_state=42).fit(
        reg_train[REG_FEATURES].astype(float), reg_train["log_price_detrended"].astype(float)
    )
    z_val_r = np.column_stack([base_reg.predict(reg_val[REG_FEATURES].astype(float))])
    meta_reg = Ridge(alpha=1.0, random_state=42).fit(z_val_r, reg_val["log_price_detrended"].astype(float))
    stacking_reg = StackingRegressorWrapper(base_models={"ridge": base_reg}, meta=meta_reg, base_keys=["ridge"])

    x_clf_oot = clf_oot[CLF_FEATURES].astype(float)
    x_reg_oot = reg_oot[REG_FEATURES].astype(float)
    prob_oot = stacking_clf.predict_proba(x_clf_oot)[:, 1]
    pred_reg_oot = stacking_reg.predict(x_reg_oot)

    surr_clf = lgb.LGBMRegressor(
        n_estimators=150, max_depth=6, learning_rate=0.08, num_leaves=31, min_child_samples=5, random_state=42, verbose=-1
    ).fit(x_clf_oot, prob_oot)
    surr_reg = lgb.LGBMRegressor(
        n_estimators=150, max_depth=6, learning_rate=0.08, num_leaves=31, min_child_samples=5, random_state=42, verbose=-1
    ).fit(x_reg_oot, pred_reg_oot)

    sigma2_reg = float(np.var(reg_val["log_price_detrended"].astype(float) - stacking_reg.predict(reg_val[REG_FEATURES].astype(float))))

    clf_preds = pd.DataFrame(
        {
            "lot_uid": clf_oot["lot_uid"].to_numpy(),
            "sold_to_third_party": clf_oot["sold_to_third_party"].to_numpy(dtype=bool),
            "prob_rf": prob_oot,
            "prob_xgb": prob_oot,
            "prob_lgbm": prob_oot,
            "prob_cb": prob_oot,
            "prob_stacking": prob_oot,
        }
    )
    reg_preds = pd.DataFrame(
        {
            "lot_uid": reg_oot["lot_uid"].to_numpy(),
            "log_year_median": reg_oot["log_year_median_price_prior"].to_numpy(dtype=float),
            "log_price_true": reg_oot["log_price_gns"].to_numpy(dtype=float),
            "log_price_detrended_true": reg_oot["log_price_detrended"].to_numpy(dtype=float),
            "log_price_pred_rf": pred_reg_oot,
            "log_price_pred_xgb": pred_reg_oot,
            "log_price_pred_lgbm": pred_reg_oot,
            "log_price_pred_cb": pred_reg_oot,
            "log_price_pred_stacking": pred_reg_oot,
        }
    )
    log_price_all = stacking_reg.predict(inf_df[REG_FEATURES].astype(float))
    prob_all = stacking_clf.predict_proba(inf_df[CLF_FEATURES].astype(float))[:, 1]
    nom_all = np.exp(log_price_all + inf_df["log_year_median_price_prior"].to_numpy(dtype=float) + sigma2_reg / 2.0)
    univ_preds = pd.DataFrame(
        {
            "lot_uid": inf_df["lot_uid"].to_numpy(),
            "sale_year": inf_df["sale_year"].to_numpy(),
            "sold_to_third_party": inf_df["sold_to_third_party"].to_numpy(dtype=bool),
            "vendor_buyback": inf_df["vendor_buyback"].to_numpy(dtype=bool),
            "lot_not_sold": inf_df["lot_not_sold"].to_numpy(dtype=bool),
            "price_gns": inf_df["price_gns"].to_numpy(dtype=float),
            "prob_sold": prob_all,
            "log_price_pred": log_price_all,
            "price_nominal_pred": nom_all,
            "expected_price": prob_all * nom_all,
        }
    )

    data_dir = root / "processed"
    models_dir = root / "models"
    artifacts_dir = root / "outputs"
    analyses_dir = artifacts_dir / "analyses"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    analyses_dir.mkdir(parents=True, exist_ok=True)

    clf_df.to_parquet(data_dir / "classification_ready.parquet", index=False)
    reg_df.to_parquet(data_dir / "regression_ready.parquet", index=False)
    inf_df.to_parquet(data_dir / "inference_universe.parquet", index=False)

    clf_preds.to_parquet(analyses_dir / "audit_clf_predictions.parquet", index=False)
    reg_preds.to_parquet(analyses_dir / "audit_reg_predictions.parquet", index=False)
    univ_preds.to_parquet(analyses_dir / "audit_universe_predictions.parquet", index=False)

    import joblib

    joblib.dump(stacking_clf, models_dir / "stage1_final_model.joblib")
    joblib.dump(stacking_reg, models_dir / "stage2_final_model.joblib")
    joblib.dump(surr_clf, models_dir / "surrogate_clf_lgbm.joblib")
    joblib.dump(surr_reg, models_dir / "surrogate_reg_lgbm.joblib")

    metadata = {
        "stage1_model": "stacking_classifier",
        "stage1_run_id": "run_s1_synth",
        "stage2_model": "stacking_regressor",
        "stage2_run_id": "run_s2_synth",
        "threshold_youden": 0.85,
        "sigma2_reg": sigma2_reg,
        "features_clf": CLF_FEATURES,
        "features_reg": REG_FEATURES,
        "stage1_registered_model": f"{uc_catalog}.{uc_schema}.stage1_final_model" if s1_version else None,
        "stage1_model_version": s1_version,
        "stage2_registered_model": f"{uc_catalog}.{uc_schema}.stage2_final_model" if s2_version else None,
        "stage2_model_version": s2_version,
    }
    (models_dir / "final_model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return data_dir, models_dir, artifacts_dir


def _setup_mocked_databricks_audit(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    meta_s1_version: str | None = "7",
    meta_s2_version: str | None = "12",
    uc_candidate_s1: str = "7",
    uc_candidate_s2: str = "12",
) -> tuple[PlatformIO, list[tuple[str, str, str]]]:
    """Configure mocked Databricks IO + MLflow UC client returning champion promotion calls."""
    import mlflow

    data_dir, models_dir, artifacts_dir = _build_calibrated_audit_bundle(
        root,
        s1_version=meta_s1_version,
        s2_version=meta_s2_version,
    )

    cfg = PlatformConfig(
        execution_mode="databricks",
        uc_catalog="workspace",
        uc_schema="tattersalls_dev",
        uc_volume="artifacts",
    )
    io = PlatformIO(cfg)

    class FakeSpark:
        def sql(self, query: str):
            if "SELECT current_user()" in query:
                return types.SimpleNamespace(collect=lambda: [("charlie@unav.es",)])
            raise AssertionError(f"Unexpected SQL: {query}")

    monkeypatch.setattr(io, "_get_spark", lambda: FakeSpark())
    monkeypatch.setattr(io, "ensure_uc_namespace", lambda: None)
    monkeypatch.setattr(io, "read_table", lambda name: pd.read_parquet(data_dir / f"{name}.parquet"))

    volume_prefix = "/Volumes/workspace/tattersalls_dev/artifacts/"

    def _map_vol_read(path: str | Path) -> Path:
        s = str(path)
        assert s.startswith(volume_prefix), s
        rel = s.removeprefix(volume_prefix)
        if rel.startswith("models/"):
            return models_dir / rel.removeprefix("models/")
        if rel.startswith("analyses/"):
            return artifacts_dir / "analyses" / rel.removeprefix("analyses/")
        return root / "volume_out" / rel

    assert io.resolve_report_path("audit_report.json") == (
        "/Volumes/workspace/tattersalls_dev/artifacts/reports/audit/audit_report.json"
    )
    assert io.resolve_report_path("audit_shap_summary.png") == (
        "/Volumes/workspace/tattersalls_dev/artifacts/reports/audit/audit_shap_summary.png"
    )

    real_read_joblib = io.read_joblib
    real_read_json = io.read_json
    real_read_pq = io.read_parquet_artifact

    monkeypatch.setattr(io, "read_joblib", lambda p: real_read_joblib(_map_vol_read(p)))
    monkeypatch.setattr(io, "read_json", lambda p: real_read_json(_map_vol_read(p)))
    monkeypatch.setattr(io, "read_parquet_artifact", lambda p: real_read_pq(_map_vol_read(p)))

    # Redirect report path directly to tmp volume_out so report JSON and matplotlib write cleanly
    monkeypatch.setattr(
        io,
        "resolve_report_path",
        lambda fname: str(root / "volume_out" / "reports" / "audit" / fname.lstrip("/")),
    )

    alias_calls: list[tuple[str, str, str]] = []
    candidate_map = {
        "workspace.tattersalls_dev.stage1_final_model": uc_candidate_s1,
        "workspace.tattersalls_dev.stage2_final_model": uc_candidate_s2,
    }

    class FakeMlflowClient:
        def get_model_version_by_alias(self, name: str, alias: str):
            assert alias == "candidate"
            return types.SimpleNamespace(version=candidate_map[name])

        def set_registered_model_alias(self, name: str, alias: str, version: str) -> None:
            alias_calls.append((name, alias, version))

    class FakeRun:
        def __init__(self, run_id: str) -> None:
            self.info = types.SimpleNamespace(run_id=run_id)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

    monkeypatch.setattr(mlflow, "set_registry_uri", lambda uri: None)
    monkeypatch.setattr(mlflow, "set_experiment", lambda name: None)
    monkeypatch.setattr(mlflow, "active_run", lambda: None)
    monkeypatch.setattr(mlflow, "start_run", lambda run_name=None, tags=None: FakeRun("audit_run_1"))
    monkeypatch.setattr(mlflow, "log_metrics", lambda metrics: None)
    monkeypatch.setattr(mlflow, "log_artifact", lambda path: None)
    monkeypatch.setitem(sys.modules, "mlflow.tracking", types.SimpleNamespace(MlflowClient=FakeMlflowClient))

    return io, alias_calls


def test_audit_gate_happy_path_local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir, models_dir, artifacts_dir = _build_calibrated_audit_bundle(tmp_path)
    monkeypatch.setenv("TFM_LOCAL_DATA_DIR", str(data_dir))
    monkeypatch.setenv("TFM_LOCAL_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("TFM_LOCAL_ARTIFACTS_DIR", str(artifacts_dir))
    monkeypatch.delenv("TFM_LOCAL_MLFLOW_TRACKING_URI", raising=False)

    assert cli.audit_main(["--execution-mode", "local"]) == 0

    report_file = artifacts_dir / "reports" / "audit" / "audit_report.json"
    fig_file = artifacts_dir / "reports" / "audit" / "audit_shap_summary.png"
    assert report_file.exists()
    assert fig_file.exists()
    assert fig_file.stat().st_size > 0

    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["gates_passed"] == 5
    assert report["promoted_models"] == {}
    assert set(report["treeshap_top10"]["stage1"]).issubset(set(CLF_FEATURES))
    assert set(report["treeshap_top10"]["stage2"]).issubset(set(REG_FEATURES))
    assert len(report["subgroup_stability"]["stage1_auc_pr_by_year"]) >= 2
    assert len(report["subgroup_stability"]["stage2_rmse_log_by_year"]) >= 2


def test_audit_gate_happy_path_databricks_promotes_champion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    io, alias_calls = _setup_mocked_databricks_audit(
        tmp_path,
        monkeypatch,
        meta_s1_version="7",
        meta_s2_version="12",
        uc_candidate_s1="7",
        uc_candidate_s2="12",
    )

    summary = run_audit(io)
    assert summary["gates_passed"] == 5
    assert alias_calls == [
        ("workspace.tattersalls_dev.stage1_final_model", "champion", "7"),
        ("workspace.tattersalls_dev.stage2_final_model", "champion", "12"),
    ]
    assert summary["promoted_models"] == {
        "stage1_final_model": {
            "registered_model": "workspace.tattersalls_dev.stage1_final_model",
            "version": "7",
            "alias": "champion",
        },
        "stage2_final_model": {
            "registered_model": "workspace.tattersalls_dev.stage2_final_model",
            "version": "12",
            "alias": "champion",
        },
    }
    assert Path(summary["report_path"]).exists()
    assert Path(summary["figure_path"]).exists()


def test_audit_gate_happy_path_real_local_data(tmp_path: Path) -> None:
    data_dir = REPO_ROOT / "data" / "processed"
    models_dir = REPO_ROOT / "models"
    analyses_dir = REPO_ROOT / "outputs" / "analyses"
    required = [
        data_dir / "classification_ready.parquet",
        data_dir / "regression_ready.parquet",
        data_dir / "inference_universe.parquet",
        models_dir / "stage1_final_model.joblib",
        models_dir / "stage2_final_model.joblib",
        models_dir / "surrogate_clf_lgbm.joblib",
        models_dir / "surrogate_reg_lgbm.joblib",
        models_dir / "final_model_metadata.json",
        analyses_dir / "audit_clf_predictions.parquet",
        analyses_dir / "audit_reg_predictions.parquet",
        analyses_dir / "audit_universe_predictions.parquet",
    ]
    if not all(p.exists() for p in required):
        pytest.skip("Real local golden artifacts not present.")

    out_dir = tmp_path / "outputs"
    (out_dir / "analyses").mkdir(parents=True, exist_ok=True)
    for fname in (
        "audit_clf_predictions.parquet",
        "audit_reg_predictions.parquet",
        "audit_universe_predictions.parquet",
    ):
        shutil.copy2(analyses_dir / fname, out_dir / "analyses" / fname)

    io = PlatformIO(
        PlatformConfig(
            execution_mode="local",
            local_data_dir=data_dir,
            local_models_dir=models_dir,
            local_artifacts_dir=out_dir,
        )
    )
    summary = run_audit(io)
    assert summary["gates_passed"] == 5
    assert summary["metrics"]["surrogate_r2_clf"] >= 0.95
    assert summary["metrics"]["surrogate_r2_reg"] >= 0.95


def test_sabotage_a_stage2_drift_blocks_champion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    io, alias_calls = _setup_mocked_databricks_audit(tmp_path, monkeypatch)
    reg_pq = tmp_path / "outputs" / "analyses" / "audit_reg_predictions.parquet"
    reg_preds = pd.read_parquet(reg_pq)
    rng = np.random.default_rng(123)
    reg_preds["log_price_pred_stacking"] = reg_preds["log_price_pred_stacking"] + rng.normal(0.0, 2.0, len(reg_preds))
    reg_preds.to_parquet(reg_pq, index=False)

    with pytest.raises(AssertionError, match="DRIFT GATE FAILED"):
        run_audit(io)
    assert alias_calls == []


def test_sabotage_b_stage1_degradation_blocks_champion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    io, alias_calls = _setup_mocked_databricks_audit(tmp_path, monkeypatch)
    clf_pq = tmp_path / "outputs" / "analyses" / "audit_clf_predictions.parquet"
    clf_preds = pd.read_parquet(clf_pq)
    # Invert probabilities to degrade AUC-PR / AUC-ROC / ECE
    clf_preds["prob_stacking"] = 1.0 - clf_preds["prob_stacking"]
    clf_preds.to_parquet(clf_pq, index=False)

    with pytest.raises(AssertionError, match="(QUALITY|CALIBRATION) GATE FAILED"):
        run_audit(io)
    assert alias_calls == []


def test_sabotage_c_vendor_buyback_in_regression_ready_blocks_champion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    io, alias_calls = _setup_mocked_databricks_audit(tmp_path, monkeypatch)
    reg_ready_pq = tmp_path / "processed" / "regression_ready.parquet"
    reg_df = pd.read_parquet(reg_ready_pq)
    reg_df.loc[reg_df.index[0], "sold_to_third_party"] = False
    reg_df.loc[reg_df.index[0], "vendor_buyback"] = True
    reg_df.to_parquet(reg_ready_pq, index=False)

    with pytest.raises(AssertionError, match="sold-only"):
        run_audit(io)
    assert alias_calls == []


def test_sabotage_d_missing_artifact_and_nan_predictions_block_champion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    io, alias_calls = _setup_mocked_databricks_audit(tmp_path, monkeypatch)
    clf_pq = tmp_path / "outputs" / "analyses" / "audit_clf_predictions.parquet"
    clf_preds = pd.read_parquet(clf_pq)
    clf_preds.loc[clf_preds.index[0], "prob_stacking"] = np.nan
    clf_preds.to_parquet(clf_pq, index=False)

    with pytest.raises(AssertionError, match="NaN values detected"):
        run_audit(io)
    assert alias_calls == []

    # Missing model artifact also blocks promotion
    (tmp_path / "models" / "surrogate_reg_lgbm.joblib").unlink()
    with pytest.raises(AssertionError, match="Missing required artifact"):
        run_audit(io)
    assert alias_calls == []


def test_sabotage_e_candidate_version_mismatch_blocks_champion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Stage 1 matches ("7" == "7"), Stage 2 mismatches ("12" != "99") -> atomic 0 champion promotions
    io, alias_calls = _setup_mocked_databricks_audit(
        tmp_path,
        monkeypatch,
        meta_s1_version="7",
        meta_s2_version="12",
        uc_candidate_s1="7",
        uc_candidate_s2="99",
    )

    with pytest.raises(AssertionError, match="Candidate version mismatch"):
        run_audit(io)
    assert alias_calls == []
