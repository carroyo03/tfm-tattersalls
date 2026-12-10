"""Platform I/O adapter isolating local filesystem vs. Databricks Unity Catalog.

PySpark and Databricks SDK imports are strictly deferred inside methods that
run only when ``execution_mode == "databricks"``, so local tests and runs
execute without Spark installed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
        return cls(
            execution_mode=resolved_mode,
            uc_catalog=resolved_catalog,
            uc_schema=resolved_schema,
            uc_volume=resolved_volume,
            local_data_dir=resolved_data_dir,
            local_artifacts_dir=resolved_artifacts_dir,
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
        spark = self._get_spark()
        spark.createDataFrame(df).write.mode(mode).saveAsTable(fqn)
        return fqn

    def resolve_artifact_path(self, relative_path: str) -> str:
        """Resolve an artifact path for either local outputs/ or a UC Volume."""
        if self.config.execution_mode == "local":
            return str(self.config.local_artifact_path(relative_path))

        return self.config.volume_path(relative_path)
