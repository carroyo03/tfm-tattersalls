"""Fail-fast temporal leakage gate stage (tfm-leakage-gate).

Audits persisted preparation and feature tables and Unity Catalog Feature Tables using
``src.sensors`` invariants before allowing ``tfm-train`` to execute.
Never catches or silences ``AssertionError`` so failures immediately halt the workflow.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.constants import TEST_MIN_YEAR, TRAIN_MAX_YEAR, VAL_MAX_YEAR, VAL_MIN_YEAR
from src.pipeline_data import (
    CLF_FEATURES,
    REG_FEATURES,
    build_feature_lookups_spec,
    prepare_modelling_spine,
)
from src.platform_io import PlatformIO
from src.sensors import (
    encoding_leakage_check,
    temporal_split_validator,
    universe_consistency_check,
)

PRICE_ENTITY_PAIRS: list[tuple[str, str] | tuple[str, str, float]] = [
    ("sire_entity", "sire_target_enc"),
    ("consignor_model", "consignor_target_enc"),
    ("damsire_entity", "damsire_target_enc"),
    ("horse_name_country", "country_target_enc"),
    ("dam_entity", "dam_target_enc", 20),
]

SALE_RATE_ENTITY_PAIRS: list[tuple[str, str]] = [
    ("sire_entity", "sire_sale_rate_enc"),
    ("consignor_model", "consignor_sale_rate_enc"),
    ("damsire_entity", "damsire_sale_rate_enc"),
]

ENTITY_FEATURE_TABLES: dict[str, list[str]] = {
    "feat_sire_yearly": ["sire_target_enc", "sire_sale_rate_enc", "sire_frequency"],
    "feat_dam_yearly": ["dam_target_enc"],
    "feat_consignor_yearly": [
        "consignor_target_enc",
        "consignor_sale_rate_enc",
        "consignor_frequency",
    ],
    "feat_damsire_yearly": ["damsire_target_enc", "damsire_sale_rate_enc"],
    "feat_country_yearly": ["country_target_enc"],
}


def audit_pit_encodings(
    df_looked_up: pd.DataFrame,
    sample_n: int = 500,
    tol: float = 1e-6,
) -> None:
    """Validate PIT target encodings (price with m=20 on dam, and sale-rate)."""
    price_mask = df_looked_up["sold_to_third_party"] == True  # noqa: E712
    encoding_leakage_check(
        df_looked_up,
        PRICE_ENTITY_PAIRS,
        year_col="sale_year",
        target_col="log_price_gns",
        sample_n=sample_n,
        tol=tol,
        encoding_mask=price_mask,
    )
    encoding_leakage_check(
        df_looked_up,
        SALE_RATE_ENTITY_PAIRS,
        year_col="sale_year",
        target_col=None,
        tol=tol,
    )


def audit_temporal_splits(datasets: dict[str, pd.DataFrame]) -> None:
    """Verify non-empty, strictly ordered train/val/oot splits across all modelling datasets."""
    for name, df in datasets.items():
        if "sale_year" not in df.columns:
            raise AssertionError(
                f"TEMPORAL SPLIT GATE FAILED: '{name}' is missing required column 'sale_year'."
            )
        train = df[df["sale_year"] <= TRAIN_MAX_YEAR]
        val = df[(df["sale_year"] >= VAL_MIN_YEAR) & (df["sale_year"] <= VAL_MAX_YEAR)]
        oot = df[df["sale_year"] >= TEST_MIN_YEAR]
        years_present = sorted(df["sale_year"].dropna().unique().tolist())

        if train.empty:
            raise AssertionError(
                f"TEMPORAL SPLIT GATE FAILED: '{name}' has empty train split "
                f"(sale_year <= {TRAIN_MAX_YEAR}). Years present: {years_present}"
            )
        if val.empty:
            raise AssertionError(
                f"TEMPORAL SPLIT GATE FAILED: '{name}' has empty validation split "
                f"({VAL_MIN_YEAR} <= sale_year <= {VAL_MAX_YEAR}). Years present: {years_present}"
            )
        if oot.empty:
            raise AssertionError(
                f"TEMPORAL SPLIT GATE FAILED: '{name}' has empty OOT split "
                f"(sale_year >= {TEST_MIN_YEAR}). Years present: {years_present}"
            )

        temporal_split_validator(train, val, oot, year_col="sale_year")


def audit_universes(
    classification_ready: pd.DataFrame,
    regression_ready: pd.DataFrame,
    inference_universe: pd.DataFrame,
) -> None:
    """Verify regression_ready ⊂ inference_universe and lot_uid parity with classification_ready."""
    universe_consistency_check(inference_universe, regression_ready, id_cols=("lot_uid",))

    if "lot_uid" not in classification_ready.columns:
        raise AssertionError(
            "UNIVERSE GATE FAILED: 'classification_ready' is missing required column 'lot_uid'."
        )
    n_clf_dup = int(classification_ready.duplicated(["lot_uid"]).sum())
    if n_clf_dup > 0:
        raise AssertionError(
            f"UNIVERSE GATE FAILED: 'classification_ready' has {n_clf_dup} duplicate 'lot_uid' rows."
        )

    clf_ids = set(classification_ready["lot_uid"].astype(str))
    inf_ids = set(inference_universe["lot_uid"].astype(str))
    if clf_ids != inf_ids:
        only_clf = sorted(clf_ids - inf_ids)[:5]
        only_inf = sorted(inf_ids - clf_ids)[:5]
        raise AssertionError(
            f"UNIVERSE GATE FAILED: lot_uid mismatch between classification_ready ({len(clf_ids)}) "
            f"and inference_universe ({len(inf_ids)}). "
            f"only_in_clf={only_clf}, only_in_inf={only_inf}"
        )


def audit_final_feature_nulls(
    classification_ready: pd.DataFrame,
    regression_ready: pd.DataFrame,
) -> None:
    """Assert zero nulls across all final model feature columns."""
    checks = [
        ("classification_ready", classification_ready, CLF_FEATURES),
        ("regression_ready", regression_ready, REG_FEATURES),
    ]
    for table_name, df, feature_cols in checks:
        missing_cols = [c for c in feature_cols if c not in df.columns]
        if missing_cols:
            raise AssertionError(
                f"NULLABILITY GATE FAILED: '{table_name}' missing expected feature columns: "
                f"{missing_cols}"
            )
        null_counts = {c: int(df[c].isna().sum()) for c in feature_cols if df[c].isna().any()}
        if null_counts:
            raise AssertionError(
                f"NULLABILITY GATE FAILED: '{table_name}' contains nulls in final feature "
                f"columns: {null_counts}"
            )


def _assert_persisted_feature_tables_clean(io: PlatformIO) -> None:
    """Verify persisted UC/Parquet entity Feature Tables have no null feature entries."""
    for table_name, feature_cols in ENTITY_FEATURE_TABLES.items():
        feat_df = io.read_table(table_name)
        missing = [c for c in feature_cols if c not in feat_df.columns]
        if missing:
            raise AssertionError(
                f"PIT FEATURE TABLE GATE FAILED: '{table_name}' missing columns {missing}."
            )
        null_counts = {c: int(feat_df[c].isna().sum()) for c in feature_cols if feat_df[c].isna().any()}
        if null_counts:
            raise AssertionError(
                f"PIT FEATURE TABLE GATE FAILED: persisted '{table_name}' contains null "
                f"feature values (cold-start/corrupt rows): {null_counts}"
            )


def run_leakage_gate(
    io: PlatformIO,
    sample_n: int = 500,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Execute all 4 blocking leakage-gate checks against persisted feature outputs."""
    print("[GATE 1/4] Auditing persisted PIT Feature Tables via encoding_leakage_check...")
    try:
        clean_df = io.read_table("clean_lots")
    except FileNotFoundError:
        if io.config.execution_mode == "local":
            clean_df = io.read_table("clean_data")
        else:
            raise

    _assert_persisted_feature_tables_clean(io)
    spine_df = prepare_modelling_spine(clean_df)

    # Match exact global_mean reference recomputed internally by src.sensors.encoding_leakage_check
    price_base = spine_df.loc[
        spine_df["sold_to_third_party"] == True, "log_price_gns"  # noqa: E712
    ].dropna()
    price_mean = float(price_base.mean())
    sale_mean = float(spine_df["sold_to_third_party"].astype(int).mean())

    defaults = {
        "feat_sire_yearly": {
            "sire_target_enc": price_mean,
            "sire_sale_rate_enc": sale_mean,
            "sire_frequency": 0,
        },
        "feat_dam_yearly": {"dam_target_enc": price_mean},
        "feat_consignor_yearly": {
            "consignor_target_enc": price_mean,
            "consignor_sale_rate_enc": sale_mean,
            "consignor_frequency": 0,
        },
        "feat_damsire_yearly": {
            "damsire_target_enc": price_mean,
            "damsire_sale_rate_enc": sale_mean,
        },
        "feat_country_yearly": {"country_target_enc": price_mean},
    }
    entity_lookups = [
        lkp
        for lkp in build_feature_lookups_spec(tables=None, defaults=defaults)
        if lkp["table_name"] in ENTITY_FEATURE_TABLES
    ]
    looked_up_df = io.lookup_pit_features(spine_df, entity_lookups)
    audit_pit_encodings(looked_up_df, sample_n=sample_n, tol=tol)
    print(f"[GATE 1/4] PASSED ({len(looked_up_df)} spine rows audited)")

    print("[GATE 2/4] Auditing temporal splits via temporal_split_validator...")
    clf_df = io.read_table("classification_ready")
    reg_df = io.read_table("regression_ready")
    inf_df = io.read_table("inference_universe")
    audit_temporal_splits(
        {
            "classification_ready": clf_df,
            "regression_ready": reg_df,
            "inference_universe": inf_df,
        }
    )
    print("[GATE 2/4] PASSED (strict train < val <= val < oot verified)")

    print("[GATE 3/4] Auditing universe consistency via universe_consistency_check...")
    audit_universes(clf_df, reg_df, inf_df)
    print(
        f"[GATE 3/4] PASSED (reg={len(reg_df)} ⊂ inf={len(inf_df)} == clf={len(clf_df)})"
    )

    print("[GATE 4/4] Auditing final feature nullability (0 nulls required)...")
    audit_final_feature_nulls(clf_df, reg_df)
    print("[GATE 4/4] PASSED (0 nulls across all final CLF/REG features)")

    return {
        "gates_passed": 4,
        "spine_rows": len(looked_up_df),
        "classification_rows": len(clf_df),
        "regression_rows": len(reg_df),
        "inference_rows": len(inf_df),
    }
