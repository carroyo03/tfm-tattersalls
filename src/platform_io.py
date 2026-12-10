"""Platform I/O adapter isolating local filesystem vs. Databricks Unity Catalog.

PySpark and Databricks SDK imports are strictly deferred inside methods that
run only when ``execution_mode == "databricks"``, so local tests and runs
execute without Spark installed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

VALID_EXECUTION_MODES = ("local", "databricks")


@dataclass(frozen=True)
class PlatformConfig:
    """Resolved execution and storage configuration for local or Databricks runs."""

    execution_mode: str = "local"
    uc_catalog: str = "workspace"
    uc_schema: str = "tattersalls_dev"
    uc_volume: str = "artifacts"
    local_data_dir: Path = Path("data/processed")
    local_artifacts_dir: Path = Path("outputs")
    local_raw_dir: Path = Path("data")
    local_models_dir: Path = Path("models")
    local_mlflow_tracking_uri: str | None = None

    def __post_init__(self) -> None:
        if self.execution_mode not in VALID_EXECUTION_MODES:
            raise ValueError(
                f"Invalid execution_mode {self.execution_mode!r}; "
                f"expected one of {VALID_EXECUTION_MODES}."
            )

    @classmethod
    def from_env(
        cls,
        execution_mode: str | None = None,
        uc_catalog: str | None = None,
        uc_schema: str | None = None,
        uc_volume: str | None = None,
        local_data_dir: str | Path | None = None,
        local_artifacts_dir: str | Path | None = None,
        local_raw_dir: str | Path | None = None,
        local_models_dir: str | Path | None = None,
        local_mlflow_tracking_uri: str | None = None,
    ) -> PlatformConfig:
        """Build config preferring explicit overrides over environment variables."""
        resolved_mode = (
            execution_mode
            if execution_mode is not None
            else os.environ.get("TFM_EXECUTION_MODE", "local")
        )
        resolved_catalog = (
            uc_catalog
            if uc_catalog is not None
            else os.environ.get("TFM_UC_CATALOG", "workspace")
        )
        resolved_schema = (
            uc_schema
            if uc_schema is not None
            else os.environ.get("TFM_UC_SCHEMA", "tattersalls_dev")
        )
        resolved_volume = (
            uc_volume
            if uc_volume is not None
            else os.environ.get("TFM_UC_VOLUME", "artifacts")
        )
        resolved_data_dir = Path(
            local_data_dir
            if local_data_dir is not None
            else os.environ.get("TFM_LOCAL_DATA_DIR", "data/processed")
        )
        resolved_artifacts_dir = Path(
            local_artifacts_dir
            if local_artifacts_dir is not None
            else os.environ.get("TFM_LOCAL_ARTIFACTS_DIR", "outputs")
        )
        resolved_raw_dir = Path(
            local_raw_dir
            if local_raw_dir is not None
            else os.environ.get("TFM_LOCAL_RAW_DIR", "data")
        )
        resolved_models_dir = Path(
            local_models_dir
            if local_models_dir is not None
            else os.environ.get("TFM_LOCAL_MODELS_DIR", "models")
        )
        resolved_mlflow_uri = (
            local_mlflow_tracking_uri
            if local_mlflow_tracking_uri is not None
            else os.environ.get("TFM_LOCAL_MLFLOW_TRACKING_URI")
        )
        return cls(
            execution_mode=resolved_mode,
            uc_catalog=resolved_catalog,
            uc_schema=resolved_schema,
            uc_volume=resolved_volume,
            local_data_dir=resolved_data_dir,
            local_artifacts_dir=resolved_artifacts_dir,
            local_raw_dir=resolved_raw_dir,
            local_models_dir=resolved_models_dir,
            local_mlflow_tracking_uri=resolved_mlflow_uri,
        )

    def table_fqn(self, table_name: str) -> str:
        """Return the three-part Unity Catalog table name."""
        return f"{self.uc_catalog}.{self.uc_schema}.{table_name}"

    def volume_path(self, relative_path: str) -> str:
        """Return the Unity Catalog Volume POSIX path for an artifact."""
        clean = relative_path.lstrip("/")
        return f"/Volumes/{self.uc_catalog}/{self.uc_schema}/{self.uc_volume}/{clean}"

    def local_table_path(self, table_name: str) -> Path:
        """Return the local Parquet path for a logical table name."""
        return self.local_data_dir / f"{table_name}.parquet"

    def local_artifact_path(self, relative_path: str) -> Path:
        """Return the local filesystem path for an artifact."""
        return self.local_artifacts_dir / relative_path.lstrip("/")


class PlatformIO:
    """Thin I/O boundary bridging Pandas single-node logic with local or UC storage."""

    def __init__(self, config: PlatformConfig) -> None:
        self.config = config

    def _get_spark(self) -> Any:
        """Return the active SparkSession via a lazy PySpark import."""
        try:
            from pyspark.sql import SparkSession
        except ImportError as exc:
            raise RuntimeError("pyspark is required when execution_mode='databricks'") from exc

        return SparkSession.getActiveSession() or SparkSession.builder.getOrCreate()

    def get_feature_engineering_client(self) -> Any:
        """Return a Databricks FeatureEngineeringClient via a lazy import."""
        try:
            from databricks.feature_engineering import FeatureEngineeringClient
        except ImportError as exc:
            raise RuntimeError(
                "databricks-feature-engineering is required when execution_mode='databricks'"
            ) from exc

        return FeatureEngineeringClient()

    def _to_spark_df(
        self,
        df: pd.DataFrame,
        non_nullable_cols: set[str] | None = None,
        date_cols: set[str] | None = None,
    ) -> Any:
        """Convert a Pandas DataFrame to Spark DataFrame safely."""
        spark = self._get_spark()
        df_safe = df.copy()
        date_set = date_cols or set()
        non_null_set = non_nullable_cols or set()

        for col in df_safe.columns:
            if isinstance(df_safe[col].dtype, pd.CategoricalDtype):
                df_safe[col] = df_safe[col].astype(object)
            if col in date_set:
                df_safe[col] = pd.to_datetime(df_safe[col]).dt.date

        if not non_null_set and not date_set:
            return spark.createDataFrame(df_safe)

        from pyspark.sql.types import DateType, StructField, StructType

        base_schema = spark.createDataFrame(df_safe).schema
        strict_schema = StructType(
            [
                StructField(
                    f.name,
                    DateType() if f.name in date_set else f.dataType,
                    nullable=(f.name not in non_null_set),
                )
                for f in base_schema.fields
            ]
        )
        return spark.createDataFrame(df_safe, schema=strict_schema)

    def ensure_uc_namespace(self) -> None:
        """Idempotently ensure target storage namespaces exist."""
        if self.config.execution_mode == "local":
            self.config.local_data_dir.mkdir(parents=True, exist_ok=True)
            self.config.local_artifacts_dir.mkdir(parents=True, exist_ok=True)
            return

        spark = self._get_spark()
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS {self.config.uc_catalog}.{self.config.uc_schema}")
        spark.sql(
            f"CREATE VOLUME IF NOT EXISTS "
            f"{self.config.uc_catalog}.{self.config.uc_schema}.{self.config.uc_volume}"
        )

    def resolve_raw_path(self, filename: str, override: str | None = None) -> str:
        """Resolve raw input file path for local or Unity Catalog Volume execution."""
        if override is not None:
            return override
        if self.config.execution_mode == "databricks":
            return self.config.volume_path(f"raw/{filename}")

        nested = self.config.local_raw_dir / "raw" / filename
        if nested.exists():
            return str(nested)
        direct = self.config.local_raw_dir / filename
        return str(direct)

    def resolve_macro_cache_path(self) -> str:
        """Resolve the cached macro_data.parquet path."""
        if self.config.execution_mode == "local":
            return str(self.config.local_table_path("macro_data"))
        return self.config.volume_path("macro_data.parquet")

    def read_table(self, table_name: str) -> pd.DataFrame:
        """Read a logical table as a single-node Pandas DataFrame."""
        if self.config.execution_mode == "local":
            return pd.read_parquet(self.config.local_table_path(table_name))

        spark = self._get_spark()
        return spark.table(self.config.table_fqn(table_name)).toPandas()

    def write_table(self, df: pd.DataFrame, table_name: str, mode: str = "overwrite") -> str:
        """Persist a single-node Pandas DataFrame to Parquet or a UC Delta table."""
        if self.config.execution_mode == "local":
            path = self.config.local_table_path(table_name)
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=False)
            return str(path)

        fqn = self.config.table_fqn(table_name)
        self._to_spark_df(df).write.mode(mode).saveAsTable(fqn)
        return fqn

    def publish_feature_table(
        self,
        df: pd.DataFrame,
        table_name: str,
        primary_keys: list[str],
        timeseries_key: str | None = None,
        description: str = "",
    ) -> str:
        """Publish a Feature Table locally as Parquet or in UC Feature Store."""
        effective_pks = list(primary_keys)
        if timeseries_key is not None and timeseries_key not in effective_pks:
            effective_pks.append(timeseries_key)

        for pk in effective_pks:
            if df[pk].isna().any():
                if pk == timeseries_key:
                    raise ValueError(
                        f"Timeseries key '{timeseries_key}' for '{table_name}' contains null values."
                    )
                raise ValueError(f"Primary key '{pk}' for '{table_name}' contains null values.")

        if self.config.execution_mode == "local":
            return self.write_table(df, table_name)

        spark = self._get_spark()
        fe = self.get_feature_engineering_client()
        fqn = self.config.table_fqn(table_name)
        sdf = self._to_spark_df(
            df,
            non_nullable_cols=set(effective_pks),
            date_cols={timeseries_key} if timeseries_key is not None else None,
        )

        if not spark.catalog.tableExists(fqn):
            create_kwargs: dict[str, Any] = {
                "name": fqn,
                "primary_keys": effective_pks,
                "df": sdf,
                "description": description,
            }
            if timeseries_key is not None:
                create_kwargs["timeseries_column"] = timeseries_key
            fe.create_table(**create_kwargs)
        else:
            spark.sql(f"DELETE FROM {fqn}")
            fe.write_table(name=fqn, df=sdf, mode="merge")
        return fqn

    def lookup_pit_features(
        self,
        spine_df: pd.DataFrame,
        lookups: list[dict[str, Any]],
    ) -> pd.DataFrame:
        """Resolve Point-in-Time feature lookups locally (merge_asof) or via UC Feature Store."""
        if self.config.execution_mode == "local":
            result = spine_df.copy()
            result["_row_idx"] = range(len(result))

            for lkp in lookups:
                feat_df = (
                    lkp["feature_df"].copy()
                    if lkp.get("feature_df") is not None
                    else self.read_table(lkp["table_name"])
                )
                lookup_key = lkp["lookup_key"]
                key_cols = [lookup_key] if isinstance(lookup_key, str) else list(lookup_key)
                feature_names = list(lkp["feature_names"])
                ts_lookup = lkp.get("timestamp_lookup_key")
                ts_key = lkp.get("timeseries_key")
                defaults = lkp.get("default_values") or {}

                existing_overlap = [c for c in feature_names if c in result.columns]
                if existing_overlap:
                    result = result.drop(columns=existing_overlap)

                if ts_lookup is None:
                    sub_feat = feat_df[key_cols + feature_names].drop_duplicates(subset=key_cols)
                    result = result.merge(sub_feat, on=key_cols, how="left")
                else:
                    if ts_key is None:
                        raise ValueError(
                            f"timeseries_key is required when timestamp_lookup_key is set ({lkp['table_name']})."
                        )
                    valid_mask = result[key_cols].notna().all(axis=1) & result[ts_lookup].notna()
                    valid_rows = result.loc[valid_mask].copy()
                    invalid_rows = result.loc[~valid_mask].copy()

                    sub_feat = feat_df[key_cols + [ts_key] + feature_names].dropna(
                        subset=key_cols + [ts_key]
                    ).copy()
                    if valid_rows.empty or sub_feat.empty:
                        merged_valid = valid_rows.copy()
                        for col in feature_names:
                            merged_valid[col] = np.nan
                    else:
                        valid_rows["_ts_left"] = pd.to_datetime(valid_rows[ts_lookup])
                        sub_feat["_ts_right"] = pd.to_datetime(sub_feat[ts_key])

                        valid_rows = valid_rows.sort_values("_ts_left", kind="mergesort")
                        sub_feat = sub_feat.sort_values("_ts_right", kind="mergesort")

                        merged_valid = pd.merge_asof(
                            valid_rows,
                            sub_feat[key_cols + ["_ts_right"] + feature_names],
                            left_on="_ts_left",
                            right_on="_ts_right",
                            by=lookup_key if isinstance(lookup_key, str) else key_cols,
                            direction="backward",
                            allow_exact_matches=True,
                        ).drop(columns=["_ts_left", "_ts_right"])

                    if invalid_rows.empty:
                        result = merged_valid
                    else:
                        for col in feature_names:
                            if col not in invalid_rows.columns:
                                invalid_rows[col] = np.nan
                        result = pd.concat([merged_valid, invalid_rows], ignore_index=True)
                    result = result.sort_values("_row_idx", kind="mergesort").reset_index(drop=True)

                for col, val in defaults.items():
                    if col in result.columns:
                        result[col] = result[col].fillna(val)

            return result.drop(columns=["_row_idx"]).reset_index(drop=True)

        from databricks.feature_engineering import FeatureLookup

        fe = self.get_feature_engineering_client()
        feature_lookups = []
        ts_lookup_cols: set[str] = set()
        for lkp in lookups:
            fl_kwargs: dict[str, Any] = {
                "table_name": self.config.table_fqn(lkp["table_name"]),
                "feature_names": list(lkp["feature_names"]),
                "lookup_key": lkp["lookup_key"],
            }
            ts_lookup = lkp.get("timestamp_lookup_key")
            if ts_lookup is not None:
                fl_kwargs["timestamp_lookup_key"] = ts_lookup
                ts_lookup_cols.add(ts_lookup)
            feature_lookups.append(FeatureLookup(**fl_kwargs))

        training_set = fe.create_training_set(
            df=self._to_spark_df(spine_df, date_cols=ts_lookup_cols or None),
            feature_lookups=feature_lookups,
            label=None,
        )
        result = training_set.load_df().toPandas()
        for lkp in lookups:
            for col, val in (lkp.get("default_values") or {}).items():
                if col in result.columns:
                    result[col] = result[col].fillna(val)
        return result

    def resolve_artifact_path(self, relative_path: str) -> str:
        """Resolve an artifact path for either local outputs/ or a UC Volume."""
        if self.config.execution_mode == "local":
            return str(self.config.local_artifact_path(relative_path))

        return self.config.volume_path(relative_path)

    def resolve_model_path(self, filename: str) -> str:
        """Resolve a serialized model/metadata path for local models/ or UC Volume."""
        clean = filename.lstrip("/")
        if self.config.execution_mode == "local":
            return str(self.config.local_models_dir / clean)
        return self.config.volume_path(f"models/{clean}")

    def resolve_analysis_path(self, filename: str) -> str:
        """Resolve an audit prediction Parquet path for local outputs/analyses/ or UC Volume."""
        clean = filename.lstrip("/")
        if self.config.execution_mode == "local":
            return str(self.config.local_artifact_path(f"analyses/{clean}"))
        return self.config.volume_path(f"analyses/{clean}")

    def resolve_report_path(self, filename: str) -> str:
        """Resolve an audit report/figure path for local outputs/reports/audit/ or UC Volume."""
        clean = filename.lstrip("/")
        if self.config.execution_mode == "local":
            return str(self.config.local_artifact_path(f"reports/audit/{clean}"))
        return self.config.volume_path(f"reports/audit/{clean}")

    def read_joblib(self, path: str | Path) -> Any:
        """Load a persisted joblib artifact, raising AssertionError if missing."""
        src_path = Path(path)
        if not src_path.exists():
            raise AssertionError(f"Missing required artifact: {src_path}")
        return joblib.load(src_path)

    def read_json(self, path: str | Path) -> dict[str, Any]:
        """Load a JSON artifact, raising AssertionError if missing."""
        src_path = Path(path)
        if not src_path.exists():
            raise AssertionError(f"Missing required artifact: {src_path}")
        with open(src_path, "r", encoding="utf-8") as fh:
            return dict(json.load(fh))

    def read_parquet_artifact(self, path: str | Path) -> pd.DataFrame:
        """Load a Parquet artifact, raising AssertionError if missing."""
        src_path = Path(path)
        if not src_path.exists():
            raise AssertionError(f"Missing required artifact: {src_path}")
        return pd.read_parquet(src_path)

    def write_joblib(self, obj: Any, path: str | Path) -> str:
        """Persist a Python object with joblib, creating parent directories if needed."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(obj, dest)
        return str(dest)

    def write_json(self, payload: dict[str, Any], path: str | Path) -> str:
        """Persist a JSON-serializable dict, creating parent directories if needed."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        return str(dest)

    def write_parquet_artifact(self, df: pd.DataFrame, path: str | Path) -> str:
        """Persist a Parquet artifact, creating parent directories if needed."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(dest, index=False)
        return str(dest)

    def get_current_user(self) -> str | None:
        """Resolve current Databricks user safely for Serverless / Spark Connect."""
        if self.config.execution_mode != "databricks":
            return None
        try:
            rows = self._get_spark().sql("SELECT current_user()").collect()
            if rows and rows[0][0]:
                return str(rows[0][0]).strip()
        except Exception:
            pass
        env_user = os.environ.get("DATABRICKS_USER")
        return env_user.strip() if env_user else None

    def configure_mlflow(self) -> str:
        """Configure MLflow tracking/registry URIs and active experiment for local or Databricks."""
        import mlflow

        if self.config.execution_mode == "local":
            if self.config.local_mlflow_tracking_uri:
                tracking_uri = self.config.local_mlflow_tracking_uri
            else:
                db_path = (self.config.local_artifacts_dir / "mlflow.db").resolve()
                db_path.parent.mkdir(parents=True, exist_ok=True)
                tracking_uri = f"sqlite:///{db_path}"
            mlflow.set_tracking_uri(tracking_uri)
            exp_name = f"tfm-tattersalls-{self.config.uc_schema}"
            mlflow.set_experiment(exp_name)
            return exp_name

        mlflow.set_registry_uri("databricks-uc")
        shared_exp = f"/Shared/tfm-tattersalls-{self.config.uc_schema}"
        user = self.get_current_user()
        if user:
            user_exp = f"/Users/{user}/tfm-tattersalls-{self.config.uc_schema}"
            try:
                mlflow.set_experiment(user_exp)
                return user_exp
            except Exception:
                pass
        mlflow.set_experiment(shared_exp)
        return shared_exp

    def register_uc_model_candidate(
        self,
        model_info: Any,
        model_name: str,
        run_id: str,
    ) -> tuple[str, str]:
        """Assign the 'candidate' alias to the exact newly registered UC model version."""
        from mlflow.tracking import MlflowClient

        fqn = self.config.table_fqn(model_name)
        client = MlflowClient()
        version = getattr(model_info, "registered_model_version", None)
        if version is None:
            versions = client.search_model_versions(f"name='{fqn}'")
            matching = [mv for mv in versions if getattr(mv, "run_id", None) == run_id]
            pool = matching or versions
            if not pool:
                raise RuntimeError(
                    f"No registered model version found for '{fqn}' (run_id={run_id})."
                )
            version = max(pool, key=lambda mv: int(mv.version)).version

        version_str = str(version)
        client.set_registered_model_alias(fqn, "candidate", version_str)
        return fqn, version_str

    def verify_uc_candidate_version(
        self,
        model_name: str,
        expected_version: str | None,
    ) -> tuple[str, str]:
        """Verify that UC @candidate alias exists and matches expected metadata version."""
        from mlflow.tracking import MlflowClient

        if expected_version is None:
            raise AssertionError(
                f"Missing expected UC model version in final_model_metadata.json for '{model_name}'."
            )

        fqn = self.config.table_fqn(model_name)
        client = MlflowClient()
        try:
            mv = client.get_model_version_by_alias(fqn, "candidate")
        except Exception as exc:
            raise AssertionError(
                f"Failed to resolve '@candidate' alias for '{fqn}' in Unity Catalog: {exc}"
            ) from exc

        actual_version = str(mv.version)
        expected_str = str(expected_version)
        if actual_version != expected_str:
            raise AssertionError(
                f"Candidate version mismatch for '{fqn}': "
                f"metadata specifies v{expected_str}, but UC '@candidate' points to v{actual_version}."
            )
        return fqn, actual_version

    def promote_uc_model_champion(self, model_name: str, version: str) -> tuple[str, str]:
        """Promote the verified model version to the '@champion' alias in Unity Catalog."""
        from mlflow.tracking import MlflowClient

        fqn = self.config.table_fqn(model_name)
        version_str = str(version)
        MlflowClient().set_registered_model_alias(fqn, "champion", version_str)
        return fqn, version_str
