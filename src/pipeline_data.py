"""Single-node Pandas orchestration for Tattersalls data prep and PIT features.

Translates the data-preparation (notebook 01) and feature-engineering (notebook 03)
pipelines into reusable functions backed by ``PlatformIO``, reusing intact helpers
from ``src.data_prep`` and ``src.features`` without altering mathematical logic.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.constants import TRAIN_MAX_YEAR
from src.data_prep import (
    extract_country_suffix,
    get_macro_data,
    normalize_root_entity,
    parse_numeric_series,
    strip_country_suffix,
    title_from_canonical,
)
from src.platform_io import PlatformIO

DEFAULT_RAW_FILENAME = "Autumn Horses In Training Sale 2009-2024.csv"

CLF_FEATURES: list[str] = [
    "consignor_frequency",
    "consignor_sale_rate_enc",
    "consignor_target_enc",
    "is_novel_cross",
    "day_supply",
    "country_target_enc",
    "gbp_eur_rate",
    "dam_target_enc",
    "sex_sire_interaction",
    "year_median_price_prior",
    "sex_day_interaction",
    "age_at_sale",
    "consignor_day_interaction",
    "colour_Gr",
    "damsire_target_enc",
    "sex_F",
    "sire_target_enc",
    "lot",
    "name_word_count",
    "name_length",
]

CLF_META: list[str] = [
    "sale_year",
    "sold_to_third_party",
    "lot_uid",
    "vendor_buyback",
    "lot_not_sold",
]

REG_FEATURES: list[str] = [
    "intraday_position",
    "consignor_day_interaction",
    "sex_day_interaction",
    "sex_sire_interaction",
    "age_sex_interaction",
    "consignor_target_enc",
    "consignor_sale_rate_enc",
    "consignor_frequency",
    "sire_frequency",
    "sire_sale_rate_enc",
    "year_median_price_prior",
    "age_at_sale",
]

REG_META: list[str] = [
    "sold_to_third_party",
    "vendor_buyback",
    "sale_year",
    "lot_uid",
    "log_price_gns",
    "log_year_median_price_prior",
    "log_price_detrended",
]

INF_FEATURES: list[str] = list(dict.fromkeys(REG_FEATURES + CLF_FEATURES))

INF_META: list[str] = [
    "lot_uid",
    "log_price_gns",
    "price_gns",
    "sale_year",
    "sold_to_third_party",
    "vendor_buyback",
    "lot_not_sold",
    "log_year_median_price_prior",
]

_CONSIGNOR_STOPWORDS = {
    "LTD",
    "LIMITED",
    "LLP",
    "INC",
    "COMPANY",
    "CO",
    "AGENT",
    "IRELAND",
    "STABLES",
    "STABLE",
    "RACING",
}
_CONSIGNOR_ALIASES = {"JUDDMONTE FARMS": "JUDDMONTE"}
_SEX_CODE_MAP = {"C": 2, "G": 1, "F": 0, "H": 1.5, "M": -0.5}
_NOBLE_PREFIXES = {"MR", "MRS", "LADY", "KING", "QUEEN", "PRINCE", "LORD", "SIR", "DUKE", "COUNT"}


def _get_day_norm_ratio(day_series: pd.Series) -> pd.Series | float:
    max_day = day_series.max()
    if max_day <= 1:
        return 0.0
    return (day_series - 1) / (max_day - 1)


def clean_raw_lots(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Tattersalls catalogue data matching notebook 01_Data_Preparation."""
    df = raw_df.copy()
    df.columns = [col.strip() for col in df.columns]
    df.columns = df.columns.str.lower()

    columns_to_rename = {
        "name": "horse_name",
        "year foaled": "birth_year",
        "date foaled": "date_foaled",
        "price (gns)": "price_gns",
        "price (€)": "price_euros_raw",
        "año subasta": "sale_year",
        "nombre subasta": "sale_name",
        "covered by": "stallion",
        "breeder_n": "consignor_n",
        "siredam_n": "damsire_n",
    }
    df = df.rename(columns=columns_to_rename)
    df["price_gns"] = parse_numeric_series(df["price_gns"])

    string_columns = [
        "horse_name",
        "sex",
        "colour",
        "sire",
        "dam",
        "grandsire",
        "damsire",
        "stallion",
        "consignor",
        "purchaser",
        "sale_name",
        "orig",
        "sire_n",
        "dam_n",
        "damsire_n",
        "consignor_n",
        "price_euros_raw",
    ]
    for col in string_columns:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    entity_columns = ["horse_name", "sire", "dam", "grandsire", "damsire", "stallion"]
    for col in entity_columns:
        df[f"{col}_country"] = extract_country_suffix(df[col])
        df[f"{col}_clean"] = strip_country_suffix(df[col])

    df["horse_name_clean"] = df["horse_name_clean"].fillna(df["horse_name"])
    df["consignor_display"] = (
        df["consignor"].str.replace(r"\s+", " ", regex=True).str.strip()
    )
    df["sire_entity"] = df["sire_n"]
    df["dam_entity"] = df["dam_n"]
    df["damsire_entity"] = df["damsire_n"]
    df["consignor_entity_exact"] = df["consignor_n"].fillna(df["consignor"].str.upper())
    df["consignor_entity"] = df["consignor_entity_exact"]

    df["sire_clean"] = df["sire_clean"].fillna(title_from_canonical(df["sire_entity"]))
    df["dam_clean"] = df["dam_clean"].fillna(title_from_canonical(df["dam_entity"]))
    df["damsire_clean"] = df["damsire_clean"].fillna(title_from_canonical(df["damsire_entity"]))
    df["consignor_label"] = title_from_canonical(df["consignor_entity_exact"]).fillna(
        df["consignor_display"]
    )

    df["day"] = pd.to_numeric(df["day"], errors="coerce").astype("Int64")
    df["day_norm_ratio"] = df.groupby("sale_year")["day"].transform(_get_day_norm_ratio)
    df["day_normalized"] = np.round(df["day_norm_ratio"] * 3 + 1).astype(int)

    df["consignor_family"] = (
        df["consignor_entity_exact"]
        .map(
            lambda x: normalize_root_entity(
                x, stopwords=_CONSIGNOR_STOPWORDS, aliases=_CONSIGNOR_ALIASES
            )
        )
        .fillna(df["consignor_label"])
    )
    df["consignor_clean"] = df["consignor_label"]
    df["consignor_model"] = df["consignor_entity_exact"]
    df["birth_year"] = pd.to_numeric(df["birth_year"], errors="coerce").astype("Int64")
    df["sale_year"] = pd.to_numeric(df["sale_year"], errors="coerce").astype("Int64")
    df["date_foaled"] = pd.to_datetime(df["date_foaled"], dayfirst=True, errors="coerce")

    df["age_at_sale"] = df["sale_year"] - df["birth_year"]
    df["foaled_month"] = df["date_foaled"].dt.month.astype("Int64")
    df["foaled_quarter"] = df["date_foaled"].dt.quarter.astype("Int64")
    df["is_late_catalogue_day"] = df["day"].isin([4, 5])
    df["sire_dam_combo"] = (
        df["sire_entity"].fillna("UNKNOWN") + "_x_" + df["dam_entity"].fillna("UNKNOWN")
    )

    withdrawn_mask = df["purchaser"].eq("Lot Withdrawn").fillna(False)
    not_sold_mask = df["purchaser"].eq("Lot Not Sold").fillna(False)
    vendor_mask = df["purchaser"].eq("Vendor").fillna(False)
    sold_to_third_party_mask = (
        (~withdrawn_mask & ~not_sold_mask & ~vendor_mask) & df["price_gns"].notna()
    ).fillna(False)

    df["sale_outcome"] = np.select(
        [
            withdrawn_mask.fillna(False).to_numpy(dtype=bool),
            not_sold_mask.fillna(False).to_numpy(dtype=bool),
            vendor_mask.fillna(False).to_numpy(dtype=bool),
            sold_to_third_party_mask.fillna(False).to_numpy(dtype=bool),
        ],
        ["withdrawn", "not_sold", "vendor_buyback", "sold_to_third_party"],
        default="other_or_inconsistent",
    )
    df["sale_outcome"] = pd.Categorical(
        df["sale_outcome"],
        categories=[
            "sold_to_third_party",
            "vendor_buyback",
            "not_sold",
            "withdrawn",
            "other_or_inconsistent",
        ],
        ordered=False,
    )
    df["has_price_quote"] = df["price_gns"].notna()
    df["is_offered_for_sale"] = ~withdrawn_mask
    df["sold_to_third_party"] = sold_to_third_party_mask
    df["vendor_buyback"] = vendor_mask
    df["lot_not_sold"] = not_sold_mask
    df["lot_withdrawn"] = withdrawn_mask
    df["sold"] = df["sold_to_third_party"]
    df["log_price_gns"] = np.nan
    positive_log_mask = df["sold_to_third_party"] & df["price_gns"].gt(0)
    df.loc[positive_log_mask, "log_price_gns"] = np.log(df.loc[positive_log_mask, "price_gns"])
    return df


def prepare_modelling_spine(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Apply quality gates, universe filtering, and create unique lot_uid + sale_date."""
    df = clean_df.copy()

    # Empty strings in canonical entity columns behave as missing after CSV round-trip
    for col in ["sex", "sire_entity", "dam_entity", "damsire_entity", "consignor_model"]:
        if col in df.columns:
            df[col] = df[col].replace("", pd.NA)

    key_cols = ["sale_year", "day", "lot", "horse_name_clean"]
    dups = df.duplicated(subset=key_cols, keep=False)
    if dups.sum() > 0:
        df = df.drop_duplicates(subset=key_cols, keep="first")

    critical = ["sex", "sire_entity", "dam_entity", "damsire_entity", "consignor_model", "age_at_sale"]
    df = df.dropna(subset=critical)

    df = df[df["lot_withdrawn"] == False].copy()  # noqa: E712
    df = df[df["sex"] != "R"].copy()
    if "stallion" in df.columns:
        covered = df["stallion"].notna() & (df["stallion"].astype(str).str.strip() != "")
        df = df[~covered].copy()
    if "stabling" in df.columns:
        df = df.drop(columns=["stabling"])

    df["lot_uid"] = (
        df["sale_name"].astype(str).str.strip()
        + "__"
        + df["sale_year"].astype(int).astype(str)
        + "__d"
        + df["day"].astype(int).astype(str)
        + "__l"
        + df["lot"].astype(str).str.strip()
    )
    if not df["lot_uid"].is_unique:
        raise AssertionError("lot_uid must be unique after modelling-universe filters")

    vb_mask = (df["vendor_buyback"] == True) & df["price_gns"].gt(0)  # noqa: E712
    df.loc[vb_mask, "log_price_gns"] = np.log(df.loc[vb_mask, "price_gns"])

    df["horse_name_country"] = df["horse_name_country"].fillna("UNKNOWN").astype(str)
    for pk_col in ["sire_entity", "dam_entity", "damsire_entity", "consignor_model"]:
        df[pk_col] = df[pk_col].astype(str)

    df["sale_year"] = pd.to_numeric(df["sale_year"], errors="raise").astype(int)
    df = df.sort_values("sale_year", kind="mergesort").reset_index(drop=True)
    df["sale_date"] = [datetime.date(int(y), 1, 1) for y in df["sale_year"]]
    return df


def _build_entity_m_estimate_table(
    df_base: pd.DataFrame,
    entity_col: str,
    target_col: str,
    out_col: str,
    m: float = 10.0,
) -> tuple[pd.DataFrame, float]:
    """Compute cumulative M-estimate snapshots keyed by effective_date = DATE(year + 1, 1, 1)."""
    global_mean = float(df_base[target_col].mean())
    valid = df_base.loc[
        df_base[entity_col].notna() & df_base[target_col].notna(),
        [entity_col, "sale_year", target_col],
    ].copy()

    if valid.empty:
        empty = pd.DataFrame(columns=[entity_col, "effective_date", out_col])
        return empty, global_mean

    yearly = (
        valid.groupby([entity_col, "sale_year"], sort=False)[target_col]
        .agg(yr_sum="sum", yr_count="count")
        .reset_index()
        .sort_values([entity_col, "sale_year"], kind="mergesort")
    )
    yearly["cum_sum"] = yearly.groupby(entity_col, sort=False)["yr_sum"].cumsum()
    yearly["cum_n"] = yearly.groupby(entity_col, sort=False)["yr_count"].cumsum()
    yearly[out_col] = (yearly["cum_sum"] + m * global_mean) / (yearly["cum_n"] + m)
    yearly["effective_date"] = [
        datetime.date(int(y) + 1, 1, 1) for y in yearly["sale_year"]
    ]
    return yearly[[entity_col, "effective_date", out_col]].reset_index(drop=True), global_mean


def _build_entity_frequency_table(
    df_all: pd.DataFrame,
    entity_col: str,
    out_col: str,
) -> pd.DataFrame:
    """Compute cumulative prior-year entity frequency keyed by effective_date = DATE(year + 1, 1, 1)."""
    valid = df_all.loc[df_all[entity_col].notna(), [entity_col, "sale_year"]].copy()
    yearly = (
        valid.groupby([entity_col, "sale_year"], sort=False)
        .size()
        .reset_index(name="yr_count")
        .sort_values([entity_col, "sale_year"], kind="mergesort")
    )
    yearly[out_col] = yearly.groupby(entity_col, sort=False)["yr_count"].cumsum().astype(int)
    yearly["effective_date"] = [
        datetime.date(int(y) + 1, 1, 1) for y in yearly["sale_year"]
    ]
    return yearly[[entity_col, "effective_date", out_col]].reset_index(drop=True)


def _merge_entity_snapshots(
    entity_col: str,
    tables_with_defaults: list[tuple[pd.DataFrame, dict[str, Any]]],
) -> pd.DataFrame:
    """Outer-merge entity PIT tables on (entity_col, effective_date) with forward-fill."""
    merged: pd.DataFrame | None = None
    all_defaults: dict[str, Any] = {}
    for tbl, defaults in tables_with_defaults:
        all_defaults.update(defaults)
        if merged is None:
            merged = tbl.copy()
        else:
            merged = merged.merge(tbl, on=[entity_col, "effective_date"], how="outer")

    assert merged is not None
    merged = merged.dropna(subset=[entity_col, "effective_date"]).sort_values(
        [entity_col, "effective_date"], kind="mergesort"
    )
    for col, default_val in all_defaults.items():
        merged[col] = merged.groupby(entity_col, sort=False)[col].ffill().fillna(default_val)
    return merged.reset_index(drop=True)


def build_pit_feature_tables(
    spine_df: pd.DataFrame,
    macro_df: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    """Build the 6 Unity Catalog Feature Tables and their cold-start default mappings."""
    df_all = spine_df.copy()
    df_all["sold_int"] = df_all["sold_to_third_party"].astype(int)
    df_price = df_all[df_all["sold_to_third_party"] == True].copy()  # noqa: E712

    sire_price_tbl, price_mean = _build_entity_m_estimate_table(
        df_price, "sire_entity", "log_price_gns", "sire_target_enc", m=10.0
    )
    sire_sale_tbl, sale_mean = _build_entity_m_estimate_table(
        df_all, "sire_entity", "sold_int", "sire_sale_rate_enc", m=10.0
    )
    sire_freq_tbl = _build_entity_frequency_table(df_all, "sire_entity", "sire_frequency")
    feat_sire_yearly = _merge_entity_snapshots(
        "sire_entity",
        [
            (sire_price_tbl, {"sire_target_enc": price_mean}),
            (sire_sale_tbl, {"sire_sale_rate_enc": sale_mean}),
            (sire_freq_tbl, {"sire_frequency": 0}),
        ],
    )
    feat_sire_yearly["sire_frequency"] = feat_sire_yearly["sire_frequency"].astype(int)

    feat_dam_yearly, dam_price_mean = _build_entity_m_estimate_table(
        df_price, "dam_entity", "log_price_gns", "dam_target_enc", m=20.0
    )

    cons_price_tbl, _ = _build_entity_m_estimate_table(
        df_price, "consignor_model", "log_price_gns", "consignor_target_enc", m=10.0
    )
    cons_sale_tbl, _ = _build_entity_m_estimate_table(
        df_all, "consignor_model", "sold_int", "consignor_sale_rate_enc", m=10.0
    )
    cons_freq_tbl = _build_entity_frequency_table(df_all, "consignor_model", "consignor_frequency")
    feat_consignor_yearly = _merge_entity_snapshots(
        "consignor_model",
        [
            (cons_price_tbl, {"consignor_target_enc": price_mean}),
            (cons_sale_tbl, {"consignor_sale_rate_enc": sale_mean}),
            (cons_freq_tbl, {"consignor_frequency": 0}),
        ],
    )
    feat_consignor_yearly["consignor_frequency"] = feat_consignor_yearly[
        "consignor_frequency"
    ].astype(int)

    ds_price_tbl, _ = _build_entity_m_estimate_table(
        df_price, "damsire_entity", "log_price_gns", "damsire_target_enc", m=10.0
    )
    ds_sale_tbl, _ = _build_entity_m_estimate_table(
        df_all, "damsire_entity", "sold_int", "damsire_sale_rate_enc", m=10.0
    )
    feat_damsire_yearly = _merge_entity_snapshots(
        "damsire_entity",
        [
            (ds_price_tbl, {"damsire_target_enc": price_mean}),
            (ds_sale_tbl, {"damsire_sale_rate_enc": sale_mean}),
        ],
    )

    feat_country_yearly, country_price_mean = _build_entity_m_estimate_table(
        df_price, "horse_name_country", "log_price_gns", "country_target_enc", m=10.0
    )

    # Annual market features: year_*_prior use strictly sale_year < yr; macro aligns to sale_year.
    year_stats: list[dict[str, Any]] = []
    for yr in sorted(df_all["sale_year"].unique()):
        prior_sold = df_all[
            (df_all["sale_year"] < yr) & (df_all["sold_to_third_party"] == True)  # noqa: E712
        ]
        if len(prior_sold) == 0:
            year_stats.append(
                {
                    "sale_year": int(yr),
                    "year_supply_prior": np.nan,
                    "year_demand_prior": np.nan,
                    "year_sale_rate_prior": np.nan,
                    "year_median_price_prior": np.nan,
                }
            )
            continue
        prev_yr_sold = df_all[
            (df_all["sale_year"] == yr - 1) & (df_all["sold_to_third_party"] == True)  # noqa: E712
        ]
        if len(prev_yr_sold) == 0:
            prev_yr_sold = prior_sold
        supply = len(prev_yr_sold)
        demand = int(prev_yr_sold["sold_to_third_party"].sum())
        sale_rate = demand / supply if supply > 0 else np.nan
        med_price = float(prev_yr_sold["price_gns"].median())
        year_stats.append(
            {
                "sale_year": int(yr),
                "year_supply_prior": float(supply),
                "year_demand_prior": float(demand),
                "year_sale_rate_prior": float(sale_rate),
                "year_median_price_prior": med_price,
            }
        )

    year_stats_df = pd.DataFrame(year_stats)
    macro_clean = macro_df[["sale_year", "gbp_eur_rate", "boe_base_rate"]].drop_duplicates(
        subset=["sale_year"]
    )
    feat_market_yearly = year_stats_df.merge(macro_clean, on="sale_year", how="left")
    feat_market_yearly["sale_year"] = feat_market_yearly["sale_year"].astype(int)

    tables = {
        "feat_sire_yearly": feat_sire_yearly,
        "feat_dam_yearly": feat_dam_yearly,
        "feat_consignor_yearly": feat_consignor_yearly,
        "feat_damsire_yearly": feat_damsire_yearly,
        "feat_country_yearly": feat_country_yearly,
        "feat_market_yearly": feat_market_yearly,
    }
    defaults = {
        "feat_sire_yearly": {
            "sire_target_enc": price_mean,
            "sire_sale_rate_enc": sale_mean,
            "sire_frequency": 0,
        },
        "feat_dam_yearly": {"dam_target_enc": dam_price_mean},
        "feat_consignor_yearly": {
            "consignor_target_enc": price_mean,
            "consignor_sale_rate_enc": sale_mean,
            "consignor_frequency": 0,
        },
        "feat_damsire_yearly": {
            "damsire_target_enc": price_mean,
            "damsire_sale_rate_enc": sale_mean,
        },
        "feat_country_yearly": {"country_target_enc": country_price_mean},
        "feat_market_yearly": {},
    }
    return tables, defaults


def build_feature_lookups_spec(
    tables: dict[str, pd.DataFrame] | None,
    defaults: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build the ordered FeatureLookup specification list for PlatformIO.lookup_pit_features."""
    specs = [
        ("feat_market_yearly", "sale_year", None, None, [
            "gbp_eur_rate",
            "boe_base_rate",
            "year_supply_prior",
            "year_demand_prior",
            "year_sale_rate_prior",
            "year_median_price_prior",
        ]),
        ("feat_sire_yearly", "sire_entity", "sale_date", "effective_date", [
            "sire_target_enc",
            "sire_sale_rate_enc",
            "sire_frequency",
        ]),
        ("feat_dam_yearly", "dam_entity", "sale_date", "effective_date", ["dam_target_enc"]),
        ("feat_consignor_yearly", "consignor_model", "sale_date", "effective_date", [
            "consignor_target_enc",
            "consignor_sale_rate_enc",
            "consignor_frequency",
        ]),
        ("feat_damsire_yearly", "damsire_entity", "sale_date", "effective_date", [
            "damsire_target_enc",
            "damsire_sale_rate_enc",
        ]),
        ("feat_country_yearly", "horse_name_country", "sale_date", "effective_date", [
            "country_target_enc",
        ]),
    ]
    lookups: list[dict[str, Any]] = []
    for table_name, lookup_key, ts_lookup, ts_key, feature_names in specs:
        lookups.append(
            {
                "table_name": table_name,
                "lookup_key": lookup_key,
                "timestamp_lookup_key": ts_lookup,
                "timeseries_key": ts_key,
                "feature_names": feature_names,
                "default_values": defaults.get(table_name, {}),
                "feature_df": tables[table_name] if tables is not None else None,
            }
        )
    return lookups


def compute_post_lookup_features(df_looked_up: pd.DataFrame) -> pd.DataFrame:
    """Compute detrending, intraday features, interactions, and dummies after PIT lookup."""
    df = df_looked_up.copy()
    if "sale_date" in df.columns:
        df = df.drop(columns=["sale_date"])

    df["sire_frequency"] = df["sire_frequency"].astype(int)
    df["consignor_frequency"] = df["consignor_frequency"].astype(int)

    median_prior = df["year_median_price_prior"].median()
    df["log_year_median_price_prior"] = np.log1p(
        df["year_median_price_prior"].fillna(median_prior)
    )
    df["log_price_detrended"] = df["log_price_gns"] - df["log_year_median_price_prior"]

    df["lot"] = pd.to_numeric(df["lot"], errors="coerce")
    df["day"] = pd.to_numeric(df["day"], errors="coerce")

    day_supply = df.groupby(["sale_year", "day"]).size().rename("day_supply").reset_index()
    df = df.merge(day_supply, on=["sale_year", "day"], how="left")

    day_year_stats = (
        df.groupby(["day", "sale_year"])
        .agg(yr_supply=("lot_uid", "size"), yr_sold=("sold_to_third_party", "sum"))
        .reset_index()
        .sort_values(["day", "sale_year"], kind="mergesort")
    )
    day_year_stats["cum_supply"] = day_year_stats.groupby("day")["yr_supply"].cumsum()
    day_year_stats["cum_sold"] = day_year_stats.groupby("day")["yr_sold"].cumsum()
    day_year_stats["supply_prior"] = day_year_stats.groupby("day")["cum_supply"].shift(1)
    day_year_stats["sold_prior"] = day_year_stats.groupby("day")["cum_sold"].shift(1)
    day_year_stats["day_sale_rate_historical"] = (
        day_year_stats["sold_prior"] / day_year_stats["supply_prior"]
    )
    df = df.merge(
        day_year_stats[["day", "sale_year", "day_sale_rate_historical"]],
        on=["day", "sale_year"],
        how="left",
    )

    lot_num = df["lot"].astype(float)
    day_max_lot = df.groupby(["sale_year", "day"])["lot"].transform("max").astype(float)
    day_min_lot = df.groupby(["sale_year", "day"])["lot"].transform("min").astype(float)
    df["intraday_position"] = (lot_num - day_min_lot) / (day_max_lot - day_min_lot + 1e-9)
    df["is_prime_time"] = (
        ((df["intraday_position"] >= 0.6) & (df["intraday_position"] <= 0.8))
        | (
            (df["intraday_position"] <= 0.4)
            & (df["intraday_position"] >= 0.2)
            & (df["day"] == 2)
        )
    ).astype(int)

    df["sex_code"] = df["sex"].map(_SEX_CODE_MAP).fillna(0)
    df["sex_day_interaction"] = df["sex_code"] * df["day"]

    train_years = df.loc[df["sale_year"] <= TRAIN_MAX_YEAR, "sale_year"]
    if len(train_years) == 0:
        train_years = df["sale_year"]
    train_mean_year = float(train_years.mean())
    train_std_year = float(train_years.std())
    if pd.isna(train_std_year) or train_std_year == 0.0:
        sale_year_norm = pd.Series(0.0, index=df.index)
    else:
        sale_year_norm = (df["sale_year"] - train_mean_year) / train_std_year
    df["sire_quality_year"] = df["sire_target_enc"] * sale_year_norm

    df["age_sex_interaction"] = df["age_at_sale"].astype(float) * df["sex_code"]
    df["consignor_day_interaction"] = df["consignor_target_enc"] * df["day"]
    df["sex_sire_interaction"] = df["sex_code"] * df["sire_target_enc"]

    combo_freq = df["sire_dam_combo"].value_counts().rename("sire_dam_combo_freq")
    df["sire_dam_combo_freq"] = df["sire_dam_combo"].map(combo_freq).fillna(1)
    df["sire_dam_combo_log_freq"] = np.log1p(df["sire_dam_combo_freq"])
    df["is_novel_cross"] = (df["sire_dam_combo_freq"] == 1).astype(int)

    names = df["horse_name_clean"].fillna("")
    df["name_length"] = names.str.len()
    df["name_word_count"] = names.str.split().str.len()
    df["name_has_noble_prefix"] = (
        names.str.upper().str.split().str[0].isin(_NOBLE_PREFIXES).astype(int)
    )

    sex_dummies = pd.get_dummies(df["sex"], prefix="sex", drop_first=False).astype(int)
    df = pd.concat([df, sex_dummies], axis=1)
    if "sex_F" not in df.columns:
        df["sex_F"] = 0

    top_colours = df["colour"].value_counts().head(7).index
    df["colour_clean"] = df["colour"].where(df["colour"].isin(top_colours), other="OTHER")
    colour_dummies = pd.get_dummies(df["colour_clean"], prefix="colour", drop_first=False).astype(int)
    df = pd.concat([df, colour_dummies], axis=1)
    if "colour_Gr" not in df.columns:
        df["colour_Gr"] = 0

    df["age_at_sale"] = pd.to_numeric(df["age_at_sale"], errors="coerce").astype("int64")
    return df


def _temporal_safe_median_impute(
    df: pd.DataFrame,
    skip_cols: set[str],
) -> pd.DataFrame:
    """Impute missing feature values using strictly prior-year medians (fallback: global median)."""
    out = df.copy()
    null_cols = out.columns[out.isna().any()].tolist()
    for col in null_cols:
        if col in skip_cols:
            continue
        for yr in sorted(out["sale_year"].unique()):
            mask = out["sale_year"] == yr
            prior_median = out.loc[out["sale_year"] < yr, col].median()
            if pd.isna(prior_median):
                prior_median = out[col].median()
            out.loc[mask, col] = out.loc[mask, col].fillna(prior_median)
    return out


def build_final_universes(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Produce classification_ready, regression_ready, and inference_universe DataFrames."""
    classification_ready = _temporal_safe_median_impute(
        df[CLF_FEATURES + CLF_META],
        skip_cols=set(),
    )

    reg_subset = df[df["sold_to_third_party"] == True][REG_FEATURES + REG_META].dropna(  # noqa: E712
        subset=["log_price_detrended"]
    )
    regression_ready = _temporal_safe_median_impute(reg_subset, skip_cols=set(REG_META))

    inf_cols = INF_FEATURES + [c for c in INF_META if c not in INF_FEATURES]
    inference_universe = _temporal_safe_median_impute(df[inf_cols], skip_cols=set(INF_META))

    return classification_ready, regression_ready, inference_universe


def _load_macro_table(io: PlatformIO) -> pd.DataFrame:
    """Load macro_data from cached Parquet when available, or via get_macro_data."""
    cache_path = Path(io.resolve_macro_cache_path())
    if cache_path.exists():
        return pd.read_parquet(cache_path)
    if io.config.execution_mode == "databricks":
        return io.read_table("macro_data")
    return get_macro_data(cache_path=cache_path)


def run_prep(io: PlatformIO, raw_path: str | None = None) -> dict[str, Any]:
    """Execute Stage 01 (tfm-prep): ingest raw CSV, clean, cache macro_data, write clean_lots."""
    io.ensure_uc_namespace()
    resolved_raw = io.resolve_raw_path(DEFAULT_RAW_FILENAME, override=raw_path)
    raw_df = pd.read_csv(resolved_raw)
    clean_df = clean_raw_lots(raw_df)
    clean_dest = io.write_table(clean_df, "clean_lots")

    macro_cache = Path(io.resolve_macro_cache_path())
    macro_cache.parent.mkdir(parents=True, exist_ok=True)
    if macro_cache.exists() and io.config.execution_mode == "databricks":
        macro_df = pd.read_parquet(macro_cache)
    else:
        macro_df = get_macro_data(cache_path=macro_cache)
    macro_dest = io.write_table(macro_df, "macro_data")

    return {
        "raw_path": resolved_raw,
        "clean_lots_dest": clean_dest,
        "clean_rows": len(clean_df),
        "macro_cache": str(macro_cache),
        "macro_dest": macro_dest,
        "macro_rows": len(macro_df),
    }


def run_features(io: PlatformIO) -> dict[str, Any]:
    """Execute Stage 02 (tfm-features): publish PIT Feature Tables, lookup, and persist universes."""
    io.ensure_uc_namespace()
    try:
        clean_df = io.read_table("clean_lots")
    except FileNotFoundError:
        if io.config.execution_mode == "local":
            clean_df = io.read_table("clean_data")
        else:
            raise

    macro_df = _load_macro_table(io)
    spine_df = prepare_modelling_spine(clean_df)
    tables, defaults = build_pit_feature_tables(spine_df, macro_df)

    published: dict[str, str] = {}
    pk_map = {
        "feat_sire_yearly": (["sire_entity", "effective_date"], "effective_date"),
        "feat_dam_yearly": (["dam_entity", "effective_date"], "effective_date"),
        "feat_consignor_yearly": (["consignor_model", "effective_date"], "effective_date"),
        "feat_damsire_yearly": (["damsire_entity", "effective_date"], "effective_date"),
        "feat_country_yearly": (["horse_name_country", "effective_date"], "effective_date"),
        "feat_market_yearly": (["sale_year"], None),
    }
    for tbl_name, tbl_df in tables.items():
        pks, ts_key = pk_map[tbl_name]
        published[tbl_name] = io.publish_feature_table(
            tbl_df,
            table_name=tbl_name,
            primary_keys=pks,
            timeseries_key=ts_key,
            description=f"Tattersalls PIT feature table: {tbl_name}",
        )

    lookups = build_feature_lookups_spec(
        tables=tables if io.config.execution_mode == "local" else None,
        defaults=defaults,
    )
    looked_up_df = io.lookup_pit_features(spine_df, lookups)
    featured_df = compute_post_lookup_features(looked_up_df)
    clf_df, reg_df, inf_df = build_final_universes(featured_df)

    clf_dest = io.write_table(clf_df, "classification_ready")
    reg_dest = io.write_table(reg_df, "regression_ready")
    inf_dest = io.write_table(inf_df, "inference_universe")

    return {
        "published_tables": published,
        "classification_ready_dest": clf_dest,
        "classification_rows": len(clf_df),
        "regression_ready_dest": reg_dest,
        "regression_rows": len(reg_df),
        "inference_universe_dest": inf_dest,
        "inference_rows": len(inf_df),
    }
