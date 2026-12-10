"""Parity and integration tests for Spec 02: Data Prep & PIT Feature Store."""

from __future__ import annotations

import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import cli
from src.constants import TRAIN_MAX_YEAR, VAL_MAX_YEAR, VAL_MIN_YEAR, TEST_MIN_YEAR
from src.features import m_estimate_encoding
from src.pipeline_data import (
    DEFAULT_RAW_FILENAME,
    build_feature_lookups_spec,
    build_final_universes,
    build_pit_feature_tables,
    clean_raw_lots,
    compute_post_lookup_features,
    prepare_modelling_spine,
)
from src.platform_io import PlatformConfig, PlatformIO
from src.sensors import encoding_leakage_check, temporal_split_validator

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_raw_csv(path: Path) -> None:
    """Create a realistic synthetic raw CSV spanning 2017-2023 with cold starts & gaps."""
    rows = [
        # 2017
        (1, "1", "ALPHA ONE (GB)", "C", "B", "SIRE_A (GB)", "DAM_A", 2015, "15/02/2015", "GS_A", "DS_A", "", "CONSIGNOR_1", "Buyer 1", "10.000", "", 2017, "Autumn HIT", "12000", "2015-SIRE_A-DAM_A", "SIRE_A", "DAM_A", "DS_A", "CONSIGNOR_1"),
        (2, "2", "BETA TWO (IRE)", "F", "Ch", "SIRE_B (IRE)", "DAM_B", 2014, "10/03/2014", "GS_B", "DS_B", "", "CONSIGNOR_2", "Vendor", "20.000", "", 2017, "Autumn HIT", "24000", "2014-SIRE_B-DAM_B", "SIRE_B", "DAM_B", "DS_B", "CONSIGNOR_2"),
        # 2018 (SIRE_A absent in 2018 to test sparse year gap; SIRE_B sold in 2018)
        (1, "3", "GAMMA THREE", "G", "Gr", "SIRE_B (IRE)", "DAM_C", 2016, "01/04/2016", "GS_B", "DS_A", "", "CONSIGNOR_1", "Buyer 2", "30.000", "", 2018, "Autumn HIT", "35000", "2016-SIRE_B-DAM_C", "SIRE_B", "DAM_C", "DS_A", "CONSIGNOR_1"),
        (2, "4", "DELTA FOUR (GB)", "F", "B", "SIRE_C (GB)", "DAM_A", 2016, "05/05/2016", "GS_C", "DS_B", "", "CONSIGNOR_2", "Lot Not Sold", "-", "", 2018, "Autumn HIT", "", "2016-SIRE_C-DAM_A", "SIRE_C", "DAM_A", "DS_B", "CONSIGNOR_2"),
        # 2019 (SIRE_A returns after 1-year gap; cold-start SIRE_D)
        (1, "5", "EPSILON FIVE (FR)", "C", "B", "SIRE_A (GB)", "DAM_D", 2017, "12/02/2017", "GS_A", "DS_C", "", "CONSIGNOR_1", "Buyer 3", "45.000", "", 2019, "Autumn HIT", "50000", "2017-SIRE_A-DAM_D", "SIRE_A", "DAM_D", "DS_C", "CONSIGNOR_1"),
        (2, "6", "ZETA SIX (GB)", "G", "Gr", "SIRE_D (GB)", "DAM_B", 2017, "20/03/2017", "GS_D", "DS_A", "", "CONSIGNOR_3", "Buyer 4", "15.000", "", 2019, "Autumn HIT", "17000", "2017-SIRE_D-DAM_B", "SIRE_D", "DAM_B", "DS_A", "CONSIGNOR_3"),
        # 2020-2022 for train/val/oot splits
        (1, "7", "ETA SEVEN (GB)", "F", "B", "SIRE_A (GB)", "DAM_A", 2018, "10/04/2018", "GS_A", "DS_A", "", "CONSIGNOR_1", "Buyer 5", "55.000", "", 2020, "Autumn HIT", "62000", "2018-SIRE_A-DAM_A", "SIRE_A", "DAM_A", "DS_A", "CONSIGNOR_1"),
        (2, "8", "THETA EIGHT (IRE)", "C", "Ch", "SIRE_B (IRE)", "DAM_D", 2019, "18/05/2019", "GS_B", "DS_B", "", "CONSIGNOR_2", "Buyer 6", "25.000", "", 2021, "Autumn HIT", "28000", "2019-SIRE_B-DAM_D", "SIRE_B", "DAM_D", "DS_B", "CONSIGNOR_2"),
        (1, "9A", "IOTA NINE (GB)", "G", "Gr", "SIRE_C (GB)", "DAM_C", 2020, "22/02/2020", "GS_C", "DS_C", "", "CONSIGNOR_3", "Buyer 7", "60.000", "", 2022, "Autumn HIT", "70000", "2020-SIRE_C-DAM_C", "SIRE_C", "DAM_C", "DS_C", "CONSIGNOR_3"),
        (3, "10", "WITHDRAWN LOT", "C", "B", "SIRE_A (GB)", "DAM_A", 2020, "01/01/2020", "GS_A", "DS_A", "", "CONSIGNOR_1", "Lot Withdrawn", "-", "", 2022, "Autumn HIT", "", "2020-SIRE_A-DAM_A", "SIRE_A", "DAM_A", "DS_A", "CONSIGNOR_1"),
    ]
    cols = [
        "Day", "Lot", "Name", "Sex", "Colour", "Sire", "Dam", "Year Foaled", "Date Foaled",
        "Grandsire", "Damsire", "Covered by", "Consignor", "Purchaser", "Price (gns)",
        "Stabling", "Año Subasta", "Nombre Subasta", "Price (€)", "ORIG",
        "SIRE_N", "DAM_N", "SIREDAM_N", "BREEDER_N",
    ]
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)


def _make_synthetic_macro(years: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sale_year": years,
            "gbp_eur_rate": [1.10 + 0.01 * i for i in range(len(years))],
            "boe_base_rate": [0.50 + 0.25 * i for i in range(len(years))],
        }
    )


def test_pit_lookup_strict_lt_and_cold_start_parity(tmp_path: Path) -> None:
    raw_csv = tmp_path / DEFAULT_RAW_FILENAME
    _make_synthetic_raw_csv(raw_csv)
    clean_df = clean_raw_lots(pd.read_csv(raw_csv))
    spine_df = prepare_modelling_spine(clean_df)
    macro_df = _make_synthetic_macro(sorted(spine_df["sale_year"].unique()))

    tables, defaults = build_pit_feature_tables(spine_df, macro_df)

    # UC requires NOT NULL primary keys and timeseries keys
    pk_checks = {
        "feat_sire_yearly": ["sire_entity", "effective_date"],
        "feat_dam_yearly": ["dam_entity", "effective_date"],
        "feat_consignor_yearly": ["consignor_model", "effective_date"],
        "feat_damsire_yearly": ["damsire_entity", "effective_date"],
        "feat_country_yearly": ["horse_name_country", "effective_date"],
        "feat_market_yearly": ["sale_year"],
    }
    for tbl_name, pks in pk_checks.items():
        for pk in pks:
            assert not tables[tbl_name][pk].isna().any(), f"Null PK {pk} in {tbl_name}"

    io = PlatformIO(
        PlatformConfig(
            execution_mode="local",
            local_data_dir=tmp_path / "processed",
            local_artifacts_dir=tmp_path / "outputs",
        )
    )
    lookups = build_feature_lookups_spec(tables=tables, defaults=defaults)
    looked_up = io.lookup_pit_features(spine_df, lookups)

    df_price = spine_df[spine_df["sold_to_third_party"] == True].copy()  # noqa: E712
    df_all_int = spine_df.copy()
    df_all_int["sold_int"] = df_all_int["sold_to_third_party"].astype(int)

    expected_pairs = [
        ("sire_entity", "sire_target_enc", df_price, "log_price_gns", 10.0),
        ("dam_entity", "dam_target_enc", df_price, "log_price_gns", 20.0),
        ("consignor_model", "consignor_target_enc", df_price, "log_price_gns", 10.0),
        ("damsire_entity", "damsire_target_enc", df_price, "log_price_gns", 10.0),
        ("horse_name_country", "country_target_enc", df_price, "log_price_gns", 10.0),
        ("sire_entity", "sire_sale_rate_enc", df_all_int, "sold_int", 10.0),
        ("consignor_model", "consignor_sale_rate_enc", df_all_int, "sold_int", 10.0),
        ("damsire_entity", "damsire_sale_rate_enc", df_all_int, "sold_int", 10.0),
    ]
    for entity_col, feat_col, base_df, target_col, m_val in expected_pairs:
        expected = m_estimate_encoding(
            base_df, spine_df, entity_col, target_col, time_col="sale_year", m=m_val
        )
        np.testing.assert_allclose(looked_up[feat_col].to_numpy(), expected, atol=1e-12)


def test_market_yearly_no_macro_shift_and_strict_prior_stats(tmp_path: Path) -> None:
    raw_csv = tmp_path / DEFAULT_RAW_FILENAME
    _make_synthetic_raw_csv(raw_csv)
    spine_df = prepare_modelling_spine(clean_raw_lots(pd.read_csv(raw_csv)))
    macro_df = _make_synthetic_macro([2017, 2018, 2019, 2020, 2021, 2022])

    tables, _ = build_pit_feature_tables(spine_df, macro_df)
    market = tables["feat_market_yearly"].set_index("sale_year")

    # Macro stays aligned to the exact sale_year (no +1 shift)
    assert market.loc[2018, "gbp_eur_rate"] == pytest.approx(1.11)
    assert market.loc[2018, "boe_base_rate"] == pytest.approx(0.75)

    # First year has NaN prior market stats; 2018 uses 2017 sold lot (10,000 gns)
    assert pd.isna(market.loc[2017, "year_median_price_prior"])
    assert market.loc[2018, "year_median_price_prior"] == pytest.approx(10000.0)


def test_cli_prep_and_features_end_to_end_local(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    assert (processed_dir / "clean_lots.parquet").exists()

    assert cli.features_main(["--execution-mode", "local"]) == 0
    for name in (
        "feat_sire_yearly",
        "feat_dam_yearly",
        "feat_consignor_yearly",
        "feat_damsire_yearly",
        "feat_country_yearly",
        "feat_market_yearly",
        "classification_ready",
        "regression_ready",
        "inference_universe",
    ):
        assert (processed_dir / f"{name}.parquet").exists()

    clf = pd.read_parquet(processed_dir / "classification_ready.parquet")
    reg = pd.read_parquet(processed_dir / "regression_ready.parquet")
    inf = pd.read_parquet(processed_dir / "inference_universe.parquet")

    assert "sale_date" not in clf.columns
    assert "sale_date" not in reg.columns
    assert "sale_date" not in inf.columns
    assert len(inf) >= len(reg)
    assert set(reg["lot_uid"]).issubset(set(inf["lot_uid"]))


def test_databricks_publish_and_lookup_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    sql_calls: list[str] = []
    fe_calls: list[tuple[str, str, list[str], str | None]] = []
    lookup_records: list[dict[str, object]] = []
    training_spine_schemas: list[object] = []

    class FakeDataType:
        pass

    class FakeDateType(FakeDataType):
        pass

    class FakeStringType(FakeDataType):
        pass

    class FakeDoubleType(FakeDataType):
        pass

    class FakeLongType(FakeDataType):
        pass

    class FakeStructField:
        def __init__(self, name: str, dataType: FakeDataType, nullable: bool = True) -> None:
            self.name = name
            self.dataType = dataType
            self.nullable = nullable

    class FakeStructType:
        def __init__(self, fields: list[FakeStructField]) -> None:
            self.fields = fields

    def _infer_dtype(series: pd.Series) -> FakeDataType:
        if pd.api.types.is_integer_dtype(series):
            return FakeLongType()
        if pd.api.types.is_float_dtype(series):
            return FakeDoubleType()
        return FakeStringType()

    class FakeSparkDF:
        def __init__(self, pdf: pd.DataFrame, schema: FakeStructType) -> None:
            self._pdf = pdf
            self.schema = schema
            self.write = types.SimpleNamespace(
                mode=lambda m: types.SimpleNamespace(saveAsTable=lambda fqn: None)
            )

        def toPandas(self) -> pd.DataFrame:  # noqa: N802
            return self._pdf.copy()

    class FakeCatalog:
        def __init__(self) -> None:
            self.existing: set[str] = set()

        def tableExists(self, fqn: str) -> bool:  # noqa: N802
            return fqn in self.existing

    fake_catalog = FakeCatalog()

    class FakeSpark:
        catalog = fake_catalog

        def sql(self, query: str) -> None:
            sql_calls.append(query)

        def createDataFrame(
            self, df: pd.DataFrame, schema: FakeStructType | None = None
        ) -> FakeSparkDF:  # noqa: N802
            resolved_schema = schema or FakeStructType(
                [FakeStructField(col, _infer_dtype(df[col]), nullable=True) for col in df.columns]
            )
            return FakeSparkDF(df, resolved_schema)

    class FakeFEClient:
        def create_table(
            self,
            name: str,
            primary_keys,
            df=None,
            timeseries_column=None,
            partition_columns=None,
            schema=None,
            description="",
            tags=None,
        ) -> None:
            pk_list = [primary_keys] if isinstance(primary_keys, str) else list(primary_keys)
            if timeseries_column is not None and timeseries_column not in pk_list:
                raise ValueError(
                    f"Timeseries column '{timeseries_column}' is not in primary_keys. "
                    "Timeseries columns must be primary keys."
                )
            tbl_schema = schema or df.schema
            field_map = {f.name: f for f in tbl_schema.fields}
            for pk in pk_list:
                assert pk in field_map, f"Missing primary key {pk} in schema"
                assert field_map[pk].nullable is False, f"PK {pk} must have nullable=False"
            if timeseries_column is not None:
                assert isinstance(field_map[timeseries_column].dataType, FakeDateType), (
                    f"Timeseries column {timeseries_column} must be DateType"
                )
            fe_calls.append(("create_table", name, pk_list, timeseries_column))
            fake_catalog.existing.add(name)

        def write_table(self, name: str, df=None, mode="merge") -> None:
            if mode != "merge":
                raise ValueError(
                    f"Unsupported mode {mode!r}. 'merge' is the only supported mode. "
                    "If you want to overwrite a table, run SQL 'DELETE FROM <table name>;' "
                    "to delete all rows, or drop and recreate the table before calling this method."
                )
            field_map = {f.name: f for f in df.schema.fields}
            assert any(f.nullable is False for f in field_map.values())
            fe_calls.append(("write_table", name, [], None))

        def create_training_set(self, df, feature_lookups, label=None):
            training_spine_schemas.append(df.schema)
            pdf = df.toPandas()
            for fl in feature_lookups:
                lookup_records.append(
                    {
                        "table_name": fl.table_name,
                        "feature_names": fl.feature_names,
                        "lookup_key": fl.lookup_key,
                        "timestamp_lookup_key": fl.timestamp_lookup_key,
                    }
                )
                for feat in fl.feature_names:
                    pdf[feat] = [np.nan] * len(pdf) if feat == "sire_target_enc" else [1.12] * len(pdf)
            return types.SimpleNamespace(load_df=lambda: FakeSparkDF(pdf, df.schema))

    class FakeFeatureLookup:
        def __init__(self, table_name, feature_names, lookup_key, timestamp_lookup_key=None) -> None:
            self.table_name = table_name
            self.feature_names = feature_names
            self.lookup_key = lookup_key
            self.timestamp_lookup_key = timestamp_lookup_key

    fake_pyspark = types.ModuleType("pyspark")
    fake_pyspark_sql = types.ModuleType("pyspark.sql")
    fake_pyspark_sql.SparkSession = object
    fake_pyspark_sql_types = types.ModuleType("pyspark.sql.types")
    fake_pyspark_sql_types.StructType = FakeStructType
    fake_pyspark_sql_types.StructField = FakeStructField
    fake_pyspark_sql_types.DateType = FakeDateType
    fake_pyspark_sql_types.StringType = FakeStringType
    fake_pyspark_sql_types.DoubleType = FakeDoubleType
    fake_pyspark_sql_types.LongType = FakeLongType
    fake_db = types.ModuleType("databricks")
    fake_fe = types.ModuleType("databricks.feature_engineering")
    fake_fe.FeatureEngineeringClient = FakeFEClient
    fake_fe.FeatureLookup = FakeFeatureLookup

    monkeypatch.setitem(sys.modules, "pyspark", fake_pyspark)
    monkeypatch.setitem(sys.modules, "pyspark.sql", fake_pyspark_sql)
    monkeypatch.setitem(sys.modules, "pyspark.sql.types", fake_pyspark_sql_types)
    monkeypatch.setitem(sys.modules, "databricks", fake_db)
    monkeypatch.setitem(sys.modules, "databricks.feature_engineering", fake_fe)

    io = PlatformIO(PlatformConfig(execution_mode="databricks", uc_catalog="workspace", uc_schema="tattersalls_dev"))
    monkeypatch.setattr(io, "_get_spark", lambda: FakeSpark())

    io.ensure_uc_namespace()
    assert any("CREATE SCHEMA IF NOT EXISTS workspace.tattersalls_dev" in q for q in sql_calls)
    assert any("CREATE VOLUME IF NOT EXISTS workspace.tattersalls_dev.artifacts" in q for q in sql_calls)

    tbl_df = pd.DataFrame(
        {"sire_entity": ["SIRE_A"], "effective_date": [pd.Timestamp("2020-01-01").date()], "sire_target_enc": [9.5]}
    )
    fqn1 = io.publish_feature_table(
        tbl_df, "feat_sire_yearly", primary_keys=["sire_entity"], timeseries_key="effective_date"
    )
    fqn2 = io.publish_feature_table(
        tbl_df, "feat_sire_yearly", primary_keys=["sire_entity"], timeseries_key="effective_date"
    )
    market_df = pd.DataFrame({"sale_year": [2020], "gbp_eur_rate": [1.12]})
    fqn_market = io.publish_feature_table(
        market_df, "feat_market_yearly", primary_keys=["sale_year"], timeseries_key=None
    )
    assert fqn1 == "workspace.tattersalls_dev.feat_sire_yearly"
    assert fqn2 == fqn1
    assert fqn_market == "workspace.tattersalls_dev.feat_market_yearly"
    assert fe_calls == [
        ("create_table", "workspace.tattersalls_dev.feat_sire_yearly", ["sire_entity", "effective_date"], "effective_date"),
        ("write_table", "workspace.tattersalls_dev.feat_sire_yearly", [], None),
        ("create_table", "workspace.tattersalls_dev.feat_market_yearly", ["sale_year"], None),
    ]
    assert "DELETE FROM workspace.tattersalls_dev.feat_sire_yearly" in sql_calls

    with pytest.raises(ValueError, match="null values"):
        io.publish_feature_table(
            pd.DataFrame({"sire_entity": [None], "effective_date": [pd.Timestamp("2020-01-01").date()], "x": [1.0]}),
            "feat_sire_yearly",
            primary_keys=["sire_entity"],
            timeseries_key="effective_date",
        )

    with pytest.raises(ValueError, match="null values"):
        io.publish_feature_table(
            pd.DataFrame({"sire_entity": ["SIRE_A"], "effective_date": [None], "x": [1.0]}),
            "feat_sire_yearly",
            primary_keys=["sire_entity"],
            timeseries_key="effective_date",
        )

    spine = pd.DataFrame(
        {
            "lot_uid": ["L1"],
            "sire_entity": ["COLD_SIRE"],
            "sale_year": [2020],
            "sale_date": [pd.Timestamp("2020-01-01").date()],
        }
    )
    res = io.lookup_pit_features(
        spine,
        [
            {
                "table_name": "feat_market_yearly",
                "lookup_key": "sale_year",
                "timestamp_lookup_key": None,
                "timeseries_key": None,
                "feature_names": ["gbp_eur_rate"],
                "default_values": {},
            },
            {
                "table_name": "feat_sire_yearly",
                "lookup_key": "sire_entity",
                "timestamp_lookup_key": "sale_date",
                "timeseries_key": "effective_date",
                "feature_names": ["sire_target_enc"],
                "default_values": {"sire_target_enc": 9.375},
            },
        ],
    )
    assert res["sire_target_enc"].iloc[0] == pytest.approx(9.375)
    assert res["gbp_eur_rate"].iloc[0] == pytest.approx(1.12)
    assert lookup_records == [
        {
            "table_name": "workspace.tattersalls_dev.feat_market_yearly",
            "feature_names": ["gbp_eur_rate"],
            "lookup_key": "sale_year",
            "timestamp_lookup_key": None,
        },
        {
            "table_name": "workspace.tattersalls_dev.feat_sire_yearly",
            "feature_names": ["sire_target_enc"],
            "lookup_key": "sire_entity",
            "timestamp_lookup_key": "sale_date",
        },
    ]
    spine_field_map = {f.name: f for f in training_spine_schemas[0].fields}
    assert isinstance(spine_field_map["sale_date"].dataType, FakeDateType)


def test_full_local_parquet_parity_1e12(tmp_path: Path) -> None:
    raw_csv = REPO_ROOT / "data" / DEFAULT_RAW_FILENAME
    macro_pq = REPO_ROOT / "data" / "processed" / "macro_data.parquet"
    ref_clf_pq = REPO_ROOT / "data" / "processed" / "classification_ready.parquet"
    ref_reg_pq = REPO_ROOT / "data" / "processed" / "regression_ready.parquet"
    ref_inf_pq = REPO_ROOT / "data" / "processed" / "inference_universe.parquet"

    if not all(p.exists() for p in (raw_csv, macro_pq, ref_clf_pq, ref_reg_pq, ref_inf_pq)):
        pytest.skip("Full local raw/processed reference files not present.")

    out_dir = tmp_path / "processed"
    out_dir.mkdir(parents=True)
    shutil.copy2(macro_pq, out_dir / "macro_data.parquet")

    io = PlatformIO(
        PlatformConfig(
            execution_mode="local",
            local_data_dir=out_dir,
            local_artifacts_dir=tmp_path / "outputs",
            local_raw_dir=REPO_ROOT / "data",
        )
    )
    clean_df = clean_raw_lots(pd.read_csv(raw_csv))
    spine_df = prepare_modelling_spine(clean_df)
    macro_df = pd.read_parquet(macro_pq)
    tables, defaults = build_pit_feature_tables(spine_df, macro_df)

    for tbl_name, tbl_df in tables.items():
        pks = ["sale_year"] if tbl_name == "feat_market_yearly" else [tbl_df.columns[0]]
        ts_key = None if tbl_name == "feat_market_yearly" else "effective_date"
        io.publish_feature_table(tbl_df, tbl_name, primary_keys=pks, timeseries_key=ts_key)

    lookups = build_feature_lookups_spec(tables=tables, defaults=defaults)
    looked_up = io.lookup_pit_features(spine_df, lookups)
    featured = compute_post_lookup_features(looked_up)

    # Validate domain sensors before building final universes
    temporal_split_validator(
        featured[featured["sale_year"] <= TRAIN_MAX_YEAR],
        featured[(featured["sale_year"] >= VAL_MIN_YEAR) & (featured["sale_year"] <= VAL_MAX_YEAR)],
        featured[featured["sale_year"] >= TEST_MIN_YEAR],
    )
    encoding_leakage_check(
        featured,
        [
            ("sire_entity", "sire_target_enc"),
            ("consignor_model", "consignor_target_enc"),
            ("damsire_entity", "damsire_target_enc"),
            ("dam_entity", "dam_target_enc", 20),
        ],
        target_col="log_price_gns",
        encoding_mask=(featured["sold_to_third_party"] == True),  # noqa: E712
    )

    clf_df, reg_df, inf_df = build_final_universes(featured)

    for label, got_df, ref_path in [
        ("classification_ready", clf_df, ref_clf_pq),
        ("regression_ready", reg_df, ref_reg_pq),
        ("inference_universe", inf_df, ref_inf_pq),
    ]:
        ref_df = pd.read_parquet(ref_path)
        assert list(got_df.columns) == list(ref_df.columns), f"{label} columns mismatch"
        assert got_df.shape == ref_df.shape, f"{label} shape mismatch"
        assert set(got_df["lot_uid"]) == set(ref_df["lot_uid"]), f"{label} lot_uid mismatch"

        got_aligned = got_df.sort_values("lot_uid").reset_index(drop=True)
        ref_aligned = ref_df.sort_values("lot_uid").reset_index(drop=True)

        for col in ref_aligned.columns:
            if pd.api.types.is_bool_dtype(ref_aligned[col]):
                assert (got_aligned[col].astype(bool) == ref_aligned[col].astype(bool)).all(), (
                    f"{label}.{col} bool mismatch"
                )
            elif pd.api.types.is_numeric_dtype(ref_aligned[col]):
                np.testing.assert_allclose(
                    got_aligned[col].to_numpy(dtype=float),
                    ref_aligned[col].to_numpy(dtype=float),
                    atol=1e-12,
                    equal_nan=True,
                    err_msg=f"{label}.{col} numeric mismatch",
                )
            else:
                assert (got_aligned[col].astype(str) == ref_aligned[col].astype(str)).all(), (
                    f"{label}.{col} string mismatch"
                )


def test_clean_raw_lots_nullable_boolean_masks_for_np_select(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_select = np.select
    select_calls = 0

    def strict_select(condlist, choicelist, default=0):
        nonlocal select_calls
        select_calls += 1
        for i, cond in enumerate(condlist):
            if not isinstance(cond, np.ndarray) or cond.dtype != np.bool_:
                raise TypeError(
                    f"invalid entry {i} in condlist: should be boolean ndarray"
                )
        return real_select(condlist, choicelist, default=default)

    monkeypatch.setattr(np, "select", strict_select)

    nullable_series = pd.Series([True, False, pd.NA], dtype="boolean")
    converted = nullable_series.fillna(False).to_numpy(dtype=bool)
    assert isinstance(converted, np.ndarray)
    assert converted.dtype == np.bool_
    np.testing.assert_array_equal(
        np.select([converted], ["yes"], default="no"),
        np.array(["yes", "no", "no"]),
    )
    select_calls = 0

    cols = [
        "Day", "Lot", "Name", "Sex", "Colour", "Sire", "Dam", "Year Foaled", "Date Foaled",
        "Grandsire", "Damsire", "Covered by", "Consignor", "Purchaser", "Price (gns)",
        "Stabling", "Año Subasta", "Nombre Subasta", "Price (€)", "ORIG",
        "SIRE_N", "DAM_N", "SIREDAM_N", "BREEDER_N",
    ]
    rows = [
        (1, "1", "ALPHA (GB)", "C", "B", "SIRE_A (GB)", "DAM_A", 2019, "15/02/2019", "GS_A", "DS_A", "", "CONSIGNOR_1", "Lot Withdrawn", "", "", 2022, "Autumn HIT", "", "2019-SIRE_A-DAM_A", "SIRE_A", "DAM_A", "DS_A", "CONSIGNOR_1"),
        (1, "2", "BETA (IRE)", "F", "Ch", "SIRE_B (IRE)", "DAM_B", 2019, "10/03/2019", "GS_B", "DS_B", "", "CONSIGNOR_2", "Lot Not Sold", "-", "", 2022, "Autumn HIT", "", "2019-SIRE_B-DAM_B", "SIRE_B", "DAM_B", "DS_B", "CONSIGNOR_2"),
        (2, "3", "GAMMA (GB)", "G", "Gr", "SIRE_A (GB)", "DAM_C", 2019, "01/04/2019", "GS_A", "DS_A", "", "CONSIGNOR_1", "Vendor", "20.000", "", 2022, "Autumn HIT", "24000", "2019-SIRE_A-DAM_C", "SIRE_A", "DAM_C", "DS_A", "CONSIGNOR_1"),
        (2, "4", "DELTA (GB)", "C", "B", "SIRE_C (GB)", "DAM_A", 2019, "05/05/2019", "GS_C", "DS_B", "", "CONSIGNOR_2", "Buyer 1", "10.000", "", 2022, "Autumn HIT", "12000", "2019-SIRE_C-DAM_A", "SIRE_C", "DAM_A", "DS_B", "CONSIGNOR_2"),
        (3, "5", "EPSILON (FR)", "F", "B", "SIRE_A (GB)", "DAM_D", 2019, "12/02/2019", "GS_A", "DS_C", "", "CONSIGNOR_1", pd.NA, None, "", 2022, "Autumn HIT", "", "2019-SIRE_A-DAM_D", "SIRE_A", "DAM_D", "DS_C", "CONSIGNOR_1"),
        (3, "6", "ZETA (GB)", "G", "Gr", "SIRE_D (GB)", "DAM_B", 2019, "20/03/2019", "GS_D", "DS_A", "", "CONSIGNOR_3", None, "", "", 2022, "Autumn HIT", "", "2019-SIRE_D-DAM_B", "SIRE_D", "DAM_B", "DS_A", "CONSIGNOR_3"),
    ]
    raw_df = pd.DataFrame(rows, columns=cols)
    raw_df["Purchaser"] = raw_df["Purchaser"].astype("string")

    clean_df = clean_raw_lots(raw_df)
    assert select_calls >= 1
    assert clean_df["sale_outcome"].tolist() == [
        "withdrawn",
        "not_sold",
        "vendor_buyback",
        "sold_to_third_party",
        "other_or_inconsistent",
        "other_or_inconsistent",
    ]
