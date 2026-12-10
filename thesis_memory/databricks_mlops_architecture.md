# ADR — Databricks Serverless & Unity Catalog MLOps Architecture (Specs 01–05)

## 1. Context & Constraints
- **Domain:** Two-stage hurdle pipeline for Tattersalls Autumn HIT Sale (2009–2025, 26,076 catalogued lots; Stage 1 `sold_to_third_party`, Stage 2 `log_price_detrended` on sold-only lots).
- **Goal:** Industrialize the post-TFM research notebooks into a production Databricks Asset Bundle (`databricks.yml`) targeting **Databricks Serverless Free Edition** and **Unity Catalog** (`workspace.tattersalls_dev`), with **100% local CLI parity** (`uv run`) and zero dilution of temporal/statistical invariants.

## 2. Five-Stage Pipeline Architecture (Specs 01–05)
| Spec | Stage / Entrypoint | Responsibility | Key Outputs |
|---|---|---|---|
| **01** | `PlatformIO` & `databricks.yml` | Dual local/UC adapter, lazy Spark/SDK imports, DABs wheel job (`ALL_SUCCESS`) | `src/platform_io.py`, `src/cli.py`, `databricks.yml` |
| **02** | `tfm-prep` & `tfm-features` | Raw cleaning, macro cache, 6 UC PIT Feature Tables, 3 model-ready Delta tables | `clean_lots`, `feat_*_yearly`, `classification_ready`, `regression_ready`, `inference_universe` |
| **03** | `tfm-leakage-gate` | Blocking pre-training sensor gate (`[GATE 1/4..4/4]`) | Fail-fast `AssertionError` blocking `tfm-train` |
| **04** | `tfm-train` | Deterministic Stage 1 & 2 stacking + surrogates, MLflow tracking, UC `@candidate` | `stage1_final_model` & `stage2_final_model` (`@candidate`), 8 Volume artifacts |
| **05** | `tfm-audit` | Structural + OOT drift + surrogate fidelity gates (`[GATE 1/5..5/5]`), native TreeSHAP, atomic UC promotion | `audit_report.json`, `audit_shap_summary.png`, `@candidate` → `@champion` |

## 3. Key Architectural Decisions & Rationale

1. **Pandas Single-Node Compute with Lazy Platform Boundary (`src/platform_io.py`):**
   - At ~26k rows, distributed Spark ML/UDFs add cluster overhead without benefit and risk diverging from scikit-learn/GBDT semantics. All math reuses `src/` in single-node Pandas; `pyspark`, `databricks.feature_engineering`, and `mlflow` UC calls are deferred inside `PlatformIO` methods so `uv run pytest` passes without Spark installed.
   - Spark Connect / Serverless compatibility constraints observed and resolved: use `spark.sql("SELECT current_user()")` (never `spark.sparkContext`), pass explicit `StructType` schemas with `nullable=False` on PKs (no `.rdd`), and force `allow_writing_files=False` on CatBoost estimators to avoid read-only CWD failures.

2. **Strict `<` Point-in-Time Semantics on UC Feature Store:**
   - `FeatureLookup` performs `<=` matching on `timeseries_column`. Keying all 5 entity Feature Tables by `effective_date = DATE(sale_year + 1, 1, 1)` (`DateType`, `nullable=False`, included in `primary_keys`) guarantees that a lot on `sale_date = DATE(sale_year, 1, 1)` only joins snapshots built strictly from `year < sale_year`, reproducing the local `m_estimate_encoding` baseline to `1e-12`.
   - Re-runs on existing UC Feature Tables execute `DELETE FROM <fqn>` followed by `fe.write_table(..., mode="merge")` (the only mode supported by `databricks-feature-engineering`), keeping UC PK constraints and lineage intact idempotently.

3. **Deterministic Golden Hyperparameters + Optional `--run-hpo`:**
   - Re-running 310 Optuna trials takes ~40 minutes on CPU. `tfm-train` defaults to the exact winning hyperparameters extracted from the golden `notebooks/mlruns/` (`leakage_fix_v1="true"`) with `random_state=42` (~1–2 min on Serverless CPU), while preserving `--run-hpo` for on-demand tuning.

4. **Native LightGBM TreeSHAP (`pred_contrib=True`) & Headless Diagnostics:**
   - Rather than adding `shap` (and transitive `numba`/`llvmlite`) to `pyproject.toml`, `tfm-audit` verifies surrogate fidelity (`R² >= 0.95`) and computes exact TreeSHAP values via `surrogate.booster_.predict(X, pred_contrib=True)[:, :-1]` (stripping the trailing bias column), rendering `audit_shap_summary.png` with `matplotlib.use("Agg")` and `MPLCONFIGDIR` pointed to a writable temp directory.

5. **All-or-Nothing Atomic `@champion` Promotion:**
   - Both `stage1_final_model` and `stage2_final_model` must pass all 5 gates in `tfm-audit` and have their UC `@candidate` versions verified against `final_model_metadata.json` **before** either model receives the `@champion` alias, preventing cross-stage version skew in the two-stage hurdle system.

## 4. Verification & OOT Parity Summary
- **Automated Verification (`uv run pytest -v`):** 42 tests passing locally without Spark, including `1e-12` PIT numerical parity, 4 pre-training anti-leakage sabotage tests, 5 post-training anti-drift/anti-contamination/version-mismatch sabotage tests asserting `0` `@champion` promotions, and integration verification over the local golden baseline artifacts.
- **Databricks Serverless End-to-End Parity (`workspace.tattersalls_dev`, `Version 2` promoted to `@champion`):**

| Metric | Golden Baseline (Local) | Databricks Serverless UC |
|---|---|---|
| Stage 1 `OOT AUC-PR` | `0.9214` | `0.9226` |
| Stage 1 `OOT AUC-ROC` | `0.6160` | `0.6223` |
| Stage 1 `OOT ECE` | `0.0283` | `0.0269` |
| Stage 2 `OOT RMSE_log` | `1.1229` | `1.1233` |
| Stage 2 `OOT R²_log` | `0.2821` | `0.2817` |
| Surrogate Fidelity `R²` (`CLF` / `REG`) | `0.995 / 0.998` | `0.9972 / 0.9987` |
