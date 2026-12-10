"""Unit and integration tests for Spec 04: Stage 1 & 2 training, MLflow, and UC Registry."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src import cli
from src.model_wrappers import StackingClassifierWrapper, StackingRegressorWrapper
from src.pipeline_data import CLF_FEATURES, INF_META, REG_FEATURES
from src.pipeline_train import run_training
from src.platform_io import PlatformConfig, PlatformIO


def _make_synthetic_ready_tables(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create minimal synthetic classification_ready, regression_ready, and inference_universe."""
    rng = np.random.default_rng(42)
    years = [2018, 2019, 2020, 2021, 2022, 2023]
    rows: list[dict[str, object]] = []
    lot_counter = 1
    for yr in years:
        for i in range(16):
            sold = i < 12  # 75% sold, 25% RNA in every year
            vendor_bb = (not sold) and (i % 2 == 0)
            lot_ns = (not sold) and (not vendor_bb)
            signal = float(rng.normal(0.5 if sold else -0.5, 0.4))
            log_med = 9.2 + 0.03 * (yr - 2018)
            log_detr = 0.4 * signal + float(rng.normal(0.0, 0.15))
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
                if col in {"is_novel_cross", "colour_Gr", "sex_F"}:
                    row[col] = int((i + idx) % 2 == 0)
                elif col == "lot":
                    row[col] = lot_counter
                elif col == "age_at_sale":
                    row[col] = 3 + (i % 3)
                else:
                    row[col] = round(signal + 0.05 * ((idx % 5) - 2) + float(rng.normal(0, 0.1)), 6)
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
    reg_df = full_df[full_df["sold_to_third_party"] == True][reg_cols].dropna(  # noqa: E712
        subset=["log_price_detrended"]
    ).copy()
    inf_df = full_df[inf_cols].copy()

    data_dir.mkdir(parents=True, exist_ok=True)
    clf_df.to_parquet(data_dir / "classification_ready.parquet", index=False)
    reg_df.to_parquet(data_dir / "regression_ready.parquet", index=False)
    inf_df.to_parquet(data_dir / "inference_universe.parquet", index=False)
    return clf_df, reg_df, inf_df


def test_run_training_local_end_to_end_and_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "outputs"
    models_dir = tmp_path / "models"
    _make_synthetic_ready_tables(data_dir)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TFM_LOCAL_DATA_DIR", str(data_dir))
    monkeypatch.setenv("TFM_LOCAL_ARTIFACTS_DIR", str(artifacts_dir))
    monkeypatch.setenv("TFM_LOCAL_MODELS_DIR", str(models_dir))
    monkeypatch.delenv("TFM_LOCAL_MLFLOW_TRACKING_URI", raising=False)

    rc = cli.train_main(["--execution-mode", "local"])
    assert rc == 0

    # CatBoost must not emit catboost_info/
    assert not (tmp_path / "catboost_info").exists()

    # All 8 artifacts exist under tmp_path (without touching repo models/)
    expected_models = [
        "stage1_final_model.joblib",
        "stage2_final_model.joblib",
        "surrogate_clf_lgbm.joblib",
        "surrogate_reg_lgbm.joblib",
        "final_model_metadata.json",
    ]
    for fname in expected_models:
        assert (models_dir / fname).exists(), f"Missing model artifact: {fname}"

    expected_analyses = [
        "audit_clf_predictions.parquet",
        "audit_reg_predictions.parquet",
        "audit_universe_predictions.parquet",
    ]
    for fname in expected_analyses:
        assert (artifacts_dir / "analyses" / fname).exists(), f"Missing analysis artifact: {fname}"

    s1_model = joblib.load(models_dir / "stage1_final_model.joblib")
    s2_model = joblib.load(models_dir / "stage2_final_model.joblib")
    assert isinstance(s1_model, StackingClassifierWrapper)
    assert isinstance(s2_model, StackingRegressorWrapper)

    metadata = json.loads((models_dir / "final_model_metadata.json").read_text(encoding="utf-8"))
    for key in (
        "stage1_model",
        "stage1_run_id",
        "stage2_model",
        "stage2_run_id",
        "threshold_youden",
        "sigma2_reg",
        "features_clf",
        "features_reg",
        "stage1_registered_model",
        "stage1_model_version",
        "stage2_registered_model",
        "stage2_model_version",
    ):
        assert key in metadata
    assert metadata["stage1_registered_model"] is None
    assert metadata["stage1_model_version"] is None
    assert metadata["features_clf"] == CLF_FEATURES
    assert metadata["features_reg"] == REG_FEATURES

    clf_preds = pd.read_parquet(artifacts_dir / "analyses" / "audit_clf_predictions.parquet")
    assert list(clf_preds.columns) == [
        "lot_uid",
        "sold_to_third_party",
        "prob_rf",
        "prob_xgb",
        "prob_lgbm",
        "prob_cb",
        "prob_stacking",
    ]
    assert clf_preds["prob_stacking"].between(0.0, 1.0).all()

    reg_preds = pd.read_parquet(artifacts_dir / "analyses" / "audit_reg_predictions.parquet")
    assert list(reg_preds.columns) == [
        "lot_uid",
        "log_year_median",
        "log_price_true",
        "log_price_detrended_true",
        "log_price_pred_rf",
        "log_price_pred_xgb",
        "log_price_pred_lgbm",
        "log_price_pred_cb",
        "log_price_pred_stacking",
    ]

    univ_preds = pd.read_parquet(artifacts_dir / "analyses" / "audit_universe_predictions.parquet")
    assert list(univ_preds.columns) == [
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
    assert np.isfinite(univ_preds["expected_price"]).all()


def test_run_training_databricks_mlflow_uc_registry_and_candidate_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mlflow
    from mlflow.models import ModelSignature

    clf_df, reg_df, inf_df = _make_synthetic_ready_tables(tmp_path / "processed")

    cfg = PlatformConfig(
        execution_mode="databricks",
        uc_catalog="workspace",
        uc_schema="tattersalls_dev",
        uc_volume="artifacts",
    )
    io = PlatformIO(cfg)

    class ForbiddenSparkContext:
        def __getattr__(self, name: str) -> None:
            raise AssertionError(f"spark.sparkContext.{name} is forbidden in Serverless!")

    class FakeSpark:
        sparkContext = ForbiddenSparkContext()

        def sql(self, query: str):
            if "SELECT current_user()" in query:
                return types.SimpleNamespace(collect=lambda: [("charlie@unav.es",)])
            raise AssertionError(f"Unexpected SQL: {query}")

    monkeypatch.setattr(io, "_get_spark", lambda: FakeSpark())
    monkeypatch.setattr(io, "ensure_uc_namespace", lambda: None)

    table_map = {
        "classification_ready": clf_df,
        "regression_ready": reg_df,
        "inference_universe": inf_df,
    }
    monkeypatch.setattr(io, "read_table", lambda name: table_map[name].copy())

    # Redirect POSIX Volume paths into tmp_path after asserting exact /Volumes/... paths
    written_volume_paths: list[str] = []
    real_write_joblib = io.write_joblib
    real_write_json = io.write_json
    real_write_pq = io.write_parquet_artifact

    def _redirect_volume(path: str | Path) -> Path:
        s = str(path)
        assert s.startswith("/Volumes/workspace/tattersalls_dev/artifacts/"), s
        written_volume_paths.append(s)
        rel = s.removeprefix("/Volumes/workspace/tattersalls_dev/artifacts/")
        return tmp_path / "volume_out" / rel

    monkeypatch.setattr(io, "write_joblib", lambda obj, p: real_write_joblib(obj, _redirect_volume(p)))
    monkeypatch.setattr(io, "write_json", lambda obj, p: real_write_json(obj, _redirect_volume(p)))
    monkeypatch.setattr(io, "write_parquet_artifact", lambda df, p: real_write_pq(df, _redirect_volume(p)))

    registry_uris: list[str] = []
    experiments: list[str] = []
    logged_models: list[dict[str, object]] = []
    alias_calls: list[tuple[str, str, str]] = []
    run_counter = 0

    class FakeRun:
        def __init__(self, run_id: str) -> None:
            self.info = types.SimpleNamespace(run_id=run_id)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

    def fake_start_run(run_name: str | None = None, tags: dict | None = None):
        nonlocal run_counter
        run_counter += 1
        return FakeRun(f"run_{run_counter}_{run_name}")

    def fake_log_model(sk_model, artifact_path=None, signature=None, registered_model_name=None, **kwargs):
        version = "7" if registered_model_name and "stage1" in registered_model_name else "12"
        logged_models.append(
            {
                "model": sk_model,
                "artifact_path": artifact_path,
                "signature": signature,
                "registered_model_name": registered_model_name,
                "version": version,
            }
        )
        return types.SimpleNamespace(registered_model_version=version)

    class FakeMlflowClient:
        def set_registered_model_alias(self, name: str, alias: str, version: str) -> None:
            alias_calls.append((name, alias, version))

    monkeypatch.setattr(mlflow, "set_registry_uri", lambda uri: registry_uris.append(uri))
    monkeypatch.setattr(mlflow, "set_experiment", lambda name: experiments.append(name))
    monkeypatch.setattr(mlflow, "active_run", lambda: None)
    monkeypatch.setattr(mlflow, "start_run", fake_start_run)
    monkeypatch.setattr(mlflow, "log_params", lambda params: None)
    monkeypatch.setattr(mlflow, "log_metrics", lambda metrics: None)
    monkeypatch.setattr(mlflow.sklearn, "log_model", fake_log_model)
    monkeypatch.setitem(
        sys.modules,
        "mlflow.tracking",
        types.SimpleNamespace(MlflowClient=FakeMlflowClient),
    )

    summary = run_training(io, run_hpo=False)

    assert registry_uris == ["databricks-uc"]
    assert experiments == ["/Users/charlie@unav.es/tfm-tattersalls-tattersalls_dev"]
    assert len(logged_models) == 2

    assert isinstance(logged_models[0]["model"], StackingClassifierWrapper)
    assert isinstance(logged_models[1]["model"], StackingRegressorWrapper)
    assert isinstance(logged_models[0]["signature"], ModelSignature)
    assert isinstance(logged_models[1]["signature"], ModelSignature)
    assert logged_models[0]["registered_model_name"] == "workspace.tattersalls_dev.stage1_final_model"
    assert logged_models[1]["registered_model_name"] == "workspace.tattersalls_dev.stage2_final_model"

    assert alias_calls == [
        ("workspace.tattersalls_dev.stage1_final_model", "candidate", "7"),
        ("workspace.tattersalls_dev.stage2_final_model", "candidate", "12"),
    ]
    assert summary["stage1_model_version"] == "7"
    assert summary["stage2_model_version"] == "12"
    assert len(written_volume_paths) == 8

    metadata = json.loads(
        (tmp_path / "volume_out" / "models" / "final_model_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["stage1_registered_model"] == "workspace.tattersalls_dev.stage1_final_model"
    assert metadata["stage1_model_version"] == "7"
    assert metadata["stage2_registered_model"] == "workspace.tattersalls_dev.stage2_final_model"
    assert metadata["stage2_model_version"] == "12"

    # Verify fallback to /Shared when /Users/<user> raises
    fallback_experiments: list[str] = []

    def failing_user_exp(name: str) -> None:
        fallback_experiments.append(name)
        if name.startswith("/Users/"):
            raise RuntimeError("Permission denied")

    monkeypatch.setattr(mlflow, "set_experiment", failing_user_exp)
    resolved = io.configure_mlflow()
    assert resolved == "/Shared/tfm-tattersalls-tattersalls_dev"
    assert fallback_experiments == [
        "/Users/charlie@unav.es/tfm-tattersalls-tattersalls_dev",
        "/Shared/tfm-tattersalls-tattersalls_dev",
    ]
