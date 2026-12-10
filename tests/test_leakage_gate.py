"""Blocking leakage-gate and synthetic sabotage tests for Spec 03."""

from __future__ import annotations

import datetime
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import cli
from src.pipeline_data import DEFAULT_RAW_FILENAME
from src.pipeline_leakage_gate import audit_pit_encodings
from tests.test_pipeline_data_parity import _make_synthetic_macro, _make_synthetic_raw_csv

REPO_ROOT = Path(__file__).resolve().parent.parent


def _setup_synthetic_stage2_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Run tfm-prep and tfm-features on synthetic data in tmp_path and return processed dir."""
    raw_dir = tmp_path / "raw_in"
    processed_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "outputs"
    raw_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)

    raw_csv = raw_dir / DEFAULT_RAW_FILENAME
    _make_synthetic_raw_csv(raw_csv)
    _make_synthetic_macro([2017, 2018, 2019, 2020, 2021, 2022]).to_parquet(
        processed_dir / "macro_data.parquet", index=False
    )

    monkeypatch.setenv("TFM_LOCAL_DATA_DIR", str(processed_dir))
    monkeypatch.setenv("TFM_LOCAL_ARTIFACTS_DIR", str(artifacts_dir))
    monkeypatch.setenv("TFM_LOCAL_RAW_DIR", str(raw_dir))

    assert cli.prep_main(["--execution-mode", "local", "--raw-path", str(raw_csv)]) == 0
    assert cli.features_main(["--execution-mode", "local"]) == 0
    return processed_dir


def test_leakage_gate_happy_path_synthetic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _setup_synthetic_stage2_workspace(tmp_path, monkeypatch)
    assert cli.leakage_gate_main(["--execution-mode", "local"]) == 0
    out = capsys.readouterr().out
    for tag in ("[GATE 1/4]", "[GATE 2/4]", "[GATE 3/4]", "[GATE 4/4]", "gates_passed=4"):
        assert tag in out


def test_sabotage_1a_effective_date_shift_leaks_current_year(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shifting effective_date back 1 year simulates <= reading year t instead of < t."""
    processed_dir = _setup_synthetic_stage2_workspace(tmp_path, monkeypatch)
    sire_pq = processed_dir / "feat_sire_yearly.parquet"
    sire_df = pd.read_parquet(sire_pq)
    sire_df["effective_date"] = [
        datetime.date(pd.Timestamp(d).year - 1, 1, 1) for d in sire_df["effective_date"]
    ]
    sire_df.to_parquet(sire_pq, index=False)

    with pytest.raises(AssertionError, match="ENCODING LEAKAGE RISK"):
        cli.leakage_gate_main(["--execution-mode", "local"])


def test_sabotage_1b_intra_year_row_variance() -> None:
    """Injecting row-level target noise within the same (sale_year, entity) must fail Gate 1."""
    df = pd.DataFrame(
        {
            "sale_year": [2019, 2019, 2020, 2020],
            "sire_entity": ["SIRE_A", "SIRE_A", "SIRE_A", "SIRE_A"],
            "consignor_model": ["C1", "C1", "C1", "C1"],
            "damsire_entity": ["DS1", "DS1", "DS1", "DS1"],
            "horse_name_country": ["GB", "GB", "GB", "GB"],
            "dam_entity": ["D1", "D2", "D3", "D4"],
            "sold_to_third_party": [True, True, True, True],
            "log_price_gns": [9.0, 10.0, 9.5, 9.5],
            "sire_target_enc": [9.5, 9.8, 9.5, 9.5],  # variance within (2019, SIRE_A)
            "consignor_target_enc": [9.5, 9.5, 9.5, 9.5],
            "damsire_target_enc": [9.5, 9.5, 9.5, 9.5],
            "country_target_enc": [9.5, 9.5, 9.5, 9.5],
            "dam_target_enc": [9.5, 9.5, 9.5, 9.5],
            "sire_sale_rate_enc": [1.0, 1.0, 1.0, 1.0],
            "consignor_sale_rate_enc": [1.0, 1.0, 1.0, 1.0],
            "damsire_sale_rate_enc": [1.0, 1.0, 1.0, 1.0],
        }
    )

    with pytest.raises(AssertionError, match="within-group"):
        audit_pit_encodings(df)


def test_sabotage_2_temporal_split_violation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Corrupting sale_year to break train < val <= val < oot must fail Gate 2."""
    processed_dir = _setup_synthetic_stage2_workspace(tmp_path, monkeypatch)
    reg_pq = processed_dir / "regression_ready.parquet"
    reg_df = pd.read_parquet(reg_pq)
    # Move all validation rows (2020-2021) into train (2019) -> empty validation split
    reg_df["sale_year"] = reg_df["sale_year"].replace({2020: 2019, 2021: 2019})
    reg_df.to_parquet(reg_pq, index=False)

    with pytest.raises(AssertionError, match="TEMPORAL SPLIT GATE FAILED"):
        cli.leakage_gate_main(["--execution-mode", "local"])

    # Also verify temporal_split_validator catches overlapping splits directly
    from src.sensors import temporal_split_validator

    with pytest.raises(AssertionError, match="TEMPORAL LEAKAGE RISK"):
        temporal_split_validator(
            pd.DataFrame({"sale_year": [2018, 2020]}),
            pd.DataFrame({"sale_year": [2020, 2021]}),
            pd.DataFrame({"sale_year": [2022]}),
        )


def test_sabotage_3_cold_start_nan_contamination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NaN in persisted Feature Tables or final model features must fail the gate."""
    processed_dir = _setup_synthetic_stage2_workspace(tmp_path, monkeypatch)

    # Case 3a: NaN in persisted feat_sire_yearly
    sire_pq = processed_dir / "feat_sire_yearly.parquet"
    sire_orig = pd.read_parquet(sire_pq)
    sire_bad = sire_orig.copy()
    sire_bad.loc[0, "sire_target_enc"] = np.nan
    sire_bad.to_parquet(sire_pq, index=False)

    with pytest.raises(AssertionError, match="PIT FEATURE TABLE GATE FAILED"):
        cli.leakage_gate_main(["--execution-mode", "local"])

    # Restore clean Feature Table, then sabotage Case 3b: NaN in classification_ready feature
    sire_orig.to_parquet(sire_pq, index=False)
    clf_pq = processed_dir / "classification_ready.parquet"
    clf_df = pd.read_parquet(clf_pq)
    clf_df.loc[0, "sire_target_enc"] = np.nan
    clf_df.to_parquet(clf_pq, index=False)

    with pytest.raises(AssertionError, match="NULLABILITY GATE FAILED"):
        cli.leakage_gate_main(["--execution-mode", "local"])


def test_sabotage_4_universe_consistency_violation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dropping a regression_ready lot_uid from inference_universe or duplicating must fail Gate 3."""
    processed_dir = _setup_synthetic_stage2_workspace(tmp_path, monkeypatch)
    inf_pq = processed_dir / "inference_universe.parquet"
    reg_pq = processed_dir / "regression_ready.parquet"

    inf_orig = pd.read_parquet(inf_pq)
    reg_df = pd.read_parquet(reg_pq)
    target_uid = reg_df["lot_uid"].iloc[0]

    # Case 4a: regression_ready ID missing from inference_universe
    inf_missing = inf_orig[inf_orig["lot_uid"] != target_uid].copy()
    inf_missing.to_parquet(inf_pq, index=False)
    with pytest.raises(AssertionError, match="Universe consistency violated"):
        cli.leakage_gate_main(["--execution-mode", "local"])

    # Case 4b: duplicate lot_uid in inference_universe
    inf_dup = pd.concat([inf_orig, inf_orig.iloc[[0]]], ignore_index=True)
    inf_dup.to_parquet(inf_pq, index=False)
    with pytest.raises(AssertionError, match="duplicate"):
        cli.leakage_gate_main(["--execution-mode", "local"])


def test_leakage_gate_happy_path_real_local_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify zero false positives across all 4 gates on the real Tattersalls dataset."""
    raw_csv = REPO_ROOT / "data" / DEFAULT_RAW_FILENAME
    macro_pq = REPO_ROOT / "data" / "processed" / "macro_data.parquet"
    if not raw_csv.exists() or not macro_pq.exists():
        pytest.skip("Real local raw CSV or macro_data.parquet not present.")

    processed_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "outputs"
    processed_dir.mkdir(parents=True)
    shutil.copy(macro_pq, processed_dir / "macro_data.parquet")

    monkeypatch.setenv("TFM_LOCAL_DATA_DIR", str(processed_dir))
    monkeypatch.setenv("TFM_LOCAL_ARTIFACTS_DIR", str(artifacts_dir))
    monkeypatch.setenv("TFM_LOCAL_RAW_DIR", str(REPO_ROOT / "data"))

    assert cli.prep_main(["--execution-mode", "local", "--raw-path", str(raw_csv)]) == 0
    assert cli.features_main(["--execution-mode", "local"]) == 0
    assert cli.leakage_gate_main(["--execution-mode", "local"]) == 0
