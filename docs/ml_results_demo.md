# Run-efficiency prediction (synthetic demo data – not real results)

**Headline:** Gradient boosting cut prediction error by 52% vs the fitted Banister model (MAE 1.25% vs 2.63% of mean efficiency; 95% CI of the reduction 43% to 60%) and by 53% vs simply predicting the average, on 96 held-out sessions (21 May 2026 to 26 Nov 2026) after training on 286 earlier ones.

**Was it fair?** Fair comparison (same inputs): with training load only, gradient boosting scored 2.83% vs Banister's 2.63%, so flexible structure alone did not help. Giving Banister's linear structure the extra context (the session's distance, pace, climbing, season, recent efficiency) brought it to 1.42%: about 88% of the gap to the best model (1.25%) comes from extra information and 12% from model structure. Knowing only the session's own pace already gives 2.55%, so only an error below that is evidence that training history helps.

Sessions: 382 runs with heart rate · train 286 · held-out test 96 (21 May 2026 – 26 Nov 2026). Target: metres per heartbeat. Best model chosen by 5-fold expanding-window cross-validation on the training period only.

| Model | Hold-out MAE (% of mean) | RMSE | R² | vs Banister | vs mean baseline | CV MAE % (± sd) |
|---|---|---|---|---|---|---|
| Mean baseline | 2.68% | 0.0481 | -0.10 | -2% | +0% | 2.61 ± 0.52 |
| Recent form (last 5 sessions) | 2.81% | 0.0479 | -0.10 | -7% | -5% | 2.61 ± 0.25 |
| Pace only (linear) | 2.55% | 0.0446 | 0.05 | +3% | +5% | 2.08 ± 0.65 |
| Banister (fitted) | 2.63% | 0.0472 | -0.06 | +0% | +2% | 2.87 ± 0.49 |
| Ridge (load only) | 2.64% | 0.0475 | -0.08 | -0% | +2% | 2.90 ± 0.63 |
| Random forest (load only) | 2.91% | 0.0509 | -0.23 | -11% | -8% | 2.71 ± 0.37 |
| Gradient boosting (load only) | 2.83% | 0.0498 | -0.18 | -8% | -5% | 2.86 ± 0.48 |
| Banister + context (linear) | 1.42% | 0.0246 | 0.71 | +46% | +47% | 1.70 ± 0.25 |
| Ridge regression | 1.38% | 0.0242 | 0.72 | +48% | +49% | 1.65 ± 0.20 |
| Random forest | 1.28% | 0.0224 | 0.76 | +51% | +52% | 1.55 ± 0.43 |
| Gradient boosting **(best by CV)** | 1.25% | 0.0220 | 0.77 | +52% | +53% | 1.46 ± 0.35 |
| Banister + gradient boosting | 1.25% | 0.0221 | 0.77 | +53% | +53% | 1.52 ± 0.40 |

*Coded with the help of Claude Code.*
