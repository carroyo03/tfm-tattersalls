"""CLI entrypoints packaged in the wheel for Databricks python_wheel_task stages.

`tfm-prep`, `tfm-features`, `tfm-leakage-gate`, and `tfm-train` run the
Specs 02-04 pipeline stages; `tfm-audit` remains a smoke stage until Spec 05.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from src.pipeline_data import run_features, run_prep
from src.pipeline_leakage_gate import run_leakage_gate
from src.pipeline_train import run_training
from src.platform_io import VALID_EXECUTION_MODES, PlatformConfig, PlatformIO


def build_parser(stage: str) -> argparse.ArgumentParser:
    """Create the shared CLI parser for a pipeline stage."""
    parser = argparse.ArgumentParser(
        prog=f"tfm-{stage}",
        description=f"Tattersalls TFM pipeline stage: {stage} (Spec 01 smoke wiring).",
    )
    parser.add_argument(
        "--execution-mode",
        choices=list(VALID_EXECUTION_MODES),
        default=None,
        help="Execution backend ('local' or 'databricks'). Defaults to TFM_EXECUTION_MODE or 'local'.",
    )
    parser.add_argument(
        "--uc-catalog",
        default=None,
        help="Unity Catalog name. Defaults to TFM_UC_CATALOG or 'workspace'.",
    )
    parser.add_argument(
        "--uc-schema",
        default=None,
        help="Unity Catalog schema name. Defaults to TFM_UC_SCHEMA or 'tattersalls_dev'.",
    )
    parser.add_argument(
        "--uc-volume",
        default=None,
        help="Unity Catalog volume name. Defaults to TFM_UC_VOLUME or 'artifacts'.",
    )
    if stage == "prep":
        parser.add_argument(
            "--raw-path",
            default=None,
            help="Optional override path for the raw Tattersalls CSV file.",
        )
    if stage == "train":
        parser.add_argument(
            "--run-hpo",
            action="store_true",
            default=False,
            help="Run live Optuna HPO instead of the deterministic golden hyperparameters.",
        )
    return parser


def parse_platform_config(stage: str, argv: Sequence[str] | None = None) -> PlatformConfig:
    """Parse CLI parameters with environment-variable and local-default fallbacks."""
    args = build_parser(stage).parse_args(list(argv) if argv is not None else None)
    return PlatformConfig.from_env(
        execution_mode=args.execution_mode,
        uc_catalog=args.uc_catalog,
        uc_schema=args.uc_schema,
        uc_volume=args.uc_volume,
    )


def _run_smoke_stage(stage: str, argv: Sequence[str] | None = None) -> int:
    """Validate CLI configuration and PlatformIO wiring without executing ETL/training."""
    config = parse_platform_config(stage, argv)
    io = PlatformIO(config)
    target = f"{config.uc_catalog}.{config.uc_schema}"
    volume_root = io.resolve_artifact_path("")
    print(f"[tfm-{stage}] smoke ok | mode={config.execution_mode} | target={target} | volume={volume_root}")
    return 0


def prep_main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the data preparation stage (`tfm-prep`)."""
    args = build_parser("prep").parse_args(list(argv) if argv is not None else None)
    config = PlatformConfig.from_env(
        execution_mode=args.execution_mode,
        uc_catalog=args.uc_catalog,
        uc_schema=args.uc_schema,
        uc_volume=args.uc_volume,
    )
    io = PlatformIO(config)
    summary = run_prep(io, raw_path=args.raw_path)
    print(
        f"[tfm-prep] ok | mode={config.execution_mode} | "
        f"clean_rows={summary['clean_rows']} | dest={summary['clean_lots_dest']}"
    )
    return 0


def features_main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the feature engineering stage (`tfm-features`)."""
    config = parse_platform_config("features", argv)
    io = PlatformIO(config)
    summary = run_features(io)
    print(
        f"[tfm-features] ok | mode={config.execution_mode} | "
        f"clf={summary['classification_rows']} | "
        f"reg={summary['regression_rows']} | "
        f"inf={summary['inference_rows']}"
    )
    return 0


def leakage_gate_main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the blocking temporal leakage gate stage (`tfm-leakage-gate`)."""
    config = parse_platform_config("leakage-gate", argv)
    io = PlatformIO(config)
    summary = run_leakage_gate(io)
    print(
        f"[tfm-leakage-gate] ok | mode={config.execution_mode} | "
        f"gates_passed={summary['gates_passed']} | "
        f"spine={summary['spine_rows']}"
    )
    return 0


def train_main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the model training stage (`tfm-train`)."""
    args = build_parser("train").parse_args(list(argv) if argv is not None else None)
    config = PlatformConfig.from_env(
        execution_mode=args.execution_mode,
        uc_catalog=args.uc_catalog,
        uc_schema=args.uc_schema,
        uc_volume=args.uc_volume,
    )
    io = PlatformIO(config)
    summary = run_training(io, run_hpo=args.run_hpo)
    s1 = summary["stage1_metrics"]
    s2 = summary["stage2_metrics"]
    print(
        f"[tfm-train] ok | mode={config.execution_mode} | "
        f"exp={summary['experiment_name']} | "
        f"s1_run={summary['stage1_run_id']} (val_pr_auc={s1['val_pr_auc']:.4f}, v={summary['stage1_model_version']}) | "
        f"s2_run={summary['stage2_run_id']} (val_rmse_log={s2['val_rmse_log']:.4f}, v={summary['stage2_model_version']})"
    )
    return 0


def audit_main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the model audit stage (`tfm-audit`)."""
    return _run_smoke_stage("audit", argv)
