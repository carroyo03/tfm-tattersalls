# Impact of Leakage in Macro Variables

Local test (December 2026). Not deployed, and the code is not kept in the repository.

The annual averages of `gbp_eur_rate` and `boe_base_rate` include post-sale data.
They were recomputed using data from January 1 to September 30 and the models were retrained. OOT 2022–2025.

| Model | AUC-PR | AUC-ROC | Brier | ECE |
|---|---|---|---|---|
| Stacking | 0.9214 → 0.9223 | 0.6160 → 0.6216 | 0.1043 → 0.1038 | 0.0283 → 0.0274 |
| RF + Platt | 0.9227 → 0.9226 | 0.6214 → 0.6211 | 0.1041 → 0.1041 | 0.0286 → 0.0284 |
| XGB + Platt | 0.9140 → 0.9078 | 0.6044 → 0.5975 | 0.1042 → 0.1042 | 0.0264 → 0.0211 |
| LGBM + Platt | 0.9115 → 0.9118 | 0.5982 → 0.5985 | 0.1046 → 0.1044 | 0.0271 → 0.0252 |
| CB + Platt | 0.8954 → 0.8982 | 0.5644 → 0.5771 | 0.1052 → 0.1053 | 0.0232 → 0.0335 |

In the same run, Stage 2 went from RMSE_log 1.1233 to 1.1291 and from R²_log 0.2817 to 0.2742.
It does not use these variables, and the cause of the change has not been investigated.
