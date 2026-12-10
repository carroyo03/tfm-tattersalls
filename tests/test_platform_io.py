"""Local unit tests for Spec 01: PlatformIO, CLI smoke entrypoints, and databricks.yml."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import pytest

from src import cli, platform_io

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_no_databricks_or_pyspark_imported_at_module_load() -> None:
    assert "pyspark" not in sys.modules
    assert "databricks" not in sys.modules
    assert "databricks.feature_engineering" not in sys.modules


def test_platform_config_defaults_and_env_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "TFM_EXECUTION_MODE",
        "TFM_UC_CATALOG",
        "TFM_UC_SCHEMA",
        "TFM_UC_VOLUME",
        "TFM_LOCAL_DATA_DIR",
        "TFM_LOCAL_ARTIFACTS_DIR",
    ):
        monkeypatch.delenv(var, raising=False)

    default_cfg = platform_io.PlatformConfig.from_env()
    assert default_cfg.execution_mode == "local"
    assert default_cfg.uc_catalog == "workspace"
    assert default_cfg.uc_schema == "tattersalls_dev"
    assert default_cfg.uc_volume == "artifacts"
    assert default_cfg.table_fqn("clean_data") == "workspace.tattersalls_dev.clean_data"
    assert default_cfg.volume_path("/models/clf.joblib") == (
        "/Volumes/workspace/tattersalls_dev/artifacts/models/clf.joblib"
    )

    monkeypatch.setenv("TFM_EXECUTION_MODE", "databricks")
    monkeypatch.setenv("TFM_UC_SCHEMA", "tattersalls_prod")
    env_cfg = platform_io.PlatformConfig.from_env()
    assert env_cfg.execution_mode == "databricks"
    assert env_cfg.uc_schema == "tattersalls_prod"

    override_cfg = platform_io.PlatformConfig.from_env(
        execution_mode="local",
        uc_catalog="custom_cat",
        uc_schema="custom_schema",
        uc_volume="custom_vol",
    )
    assert override_cfg.execution_mode == "local"
    assert override_cfg.uc_catalog == "custom_cat"
    assert override_cfg.uc_schema == "custom_schema"
    assert override_cfg.uc_volume == "custom_vol"


def test_platform_config_rejects_invalid_mode() -> None:
    with pytest.raises(ValueError, match="Invalid execution_mode"):
        platform_io.PlatformConfig(execution_mode="spark_cluster")


def test_platform_io_local_parquet_roundtrip_and_artifact_paths(tmp_path: Path) -> None:
    cfg = platform_io.PlatformConfig(
        execution_mode="local",
        local_data_dir=tmp_path / "processed",
        local_artifacts_dir=tmp_path / "outputs",
    )
    io = platform_io.PlatformIO(cfg)
    df_in = pd.DataFrame({"lot_uid": ["2024-1-1", "2024-1-2"], "price": [10000.0, 25000.0]})

    written_path = io.write_table(df_in, "clean_data")
    assert Path(written_path).exists()

    df_out = io.read_table("clean_data")
    pd.testing.assert_frame_equal(df_out, df_in)

    assert io.resolve_artifact_path("reports/audit.json") == str(
        tmp_path / "outputs" / "reports/audit.json"
    )

    db_cfg = platform_io.PlatformConfig(execution_mode="databricks")
    db_io = platform_io.PlatformIO(db_cfg)
    assert db_io.resolve_artifact_path("reports/audit.json") == (
        "/Volumes/workspace/tattersalls_dev/artifacts/reports/audit.json"
    )


def test_databricks_lazy_imports_raise_clear_runtime_error_locally() -> None:
    io = platform_io.PlatformIO(platform_io.PlatformConfig(execution_mode="databricks"))

    with pytest.raises(RuntimeError, match="pyspark is required"):
        io._get_spark()

    with pytest.raises(RuntimeError, match="databricks-feature-engineering is required"):
        io.get_feature_engineering_client()


@pytest.mark.parametrize(
    ("fn", "stage"),
    [
        (cli.prep_main, "prep"),
        (cli.features_main, "features"),
        (cli.leakage_gate_main, "leakage-gate"),
        (cli.train_main, "train"),
        (cli.audit_main, "audit"),
    ],
)
def test_cli_entrypoints_smoke_defaults_and_flags(
    fn,
    stage: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("TFM_EXECUTION_MODE", raising=False)
    monkeypatch.delenv("TFM_UC_CATALOG", raising=False)
    monkeypatch.delenv("TFM_UC_SCHEMA", raising=False)
    monkeypatch.delenv("TFM_UC_VOLUME", raising=False)

    assert fn([]) == 0
    out_default = capsys.readouterr().out
    assert f"[tfm-{stage}] smoke ok" in out_default
    assert "mode=local" in out_default

    assert (
        fn(
            [
                "--execution-mode",
                "databricks",
                "--uc-catalog",
                "workspace",
                "--uc-schema",
                "tattersalls_prod",
                "--uc-volume",
                "artifacts",
            ]
        )
        == 0
    )
    out_flags = capsys.readouterr().out
    assert f"[tfm-{stage}] smoke ok" in out_flags
    assert "mode=databricks" in out_flags
    assert "target=workspace.tattersalls_prod" in out_flags
    assert "volume=/Volumes/workspace/tattersalls_prod/artifacts/" in out_flags


def test_databricks_yml_skeleton_structure() -> None:
    dab_text = (REPO_ROOT / "databricks.yml").read_text(encoding="utf-8")

    assert "environments:" in dab_text
    assert "environment_key: default_serverless" in dab_text
    assert "build: uv build" in dab_text
    assert re.search(r"^\s*libraries:", dab_text, flags=re.MULTILINE) is None
    assert "num_workers" not in dab_text
    assert "job_clusters" not in dab_text

    for excluded in (
        "data/",
        "raw/",
        "models/",
        "outputs/",
        "catboost_info/",
        "repomix-output.*",
        "*.egg-info/",
        "dist/",
        ".venv/",
    ):
        assert excluded in dab_text

    for entry_point in (
        "tfm-prep",
        "tfm-features",
        "tfm-leakage-gate",
        "tfm-train",
        "tfm-audit",
    ):
        assert entry_point in dab_text
