~# AfriStockAI — results summary (run 2026-12-04)

## Data
| ticker   | source                   |   rows | first_date   | last_date   |
|:---------|:-------------------------|-------:|:-------------|:------------|
| MTNN.LG  | manual CSV (MTNN.LG.csv) |    726 | 2024-01-02   | 2026-12-03  |
| NPN.JO   | manual CSV (NPN.JO.csv)  |    732 | 2024-01-02   | 2026-12-03  |

| ticker   | note                                  |
|:---------|:--------------------------------------|
| MTNN.LG  | NO REAL SENTIMENT - placeholder zeros |
| NPN.JO   | NO REAL SENTIMENT - placeholder zeros |

## Tuned 5-fold CV AUC (training set)
| model         |   MTNN.LG |   NPN.JO |
|:--------------|----------:|---------:|
| LSTM_Baseline |     0.509 |    0.522 |
| LSTM_Hybrid   |     0.508 |    0.522 |
| RF_Baseline   |     0.516 |    0.491 |
| RF_Hybrid     |     0.532 |    0.469 |
| XGB_Baseline  |     0.441 |    0.476 |
| XGB_Hybrid    |     0.441 |    0.476 |

## Out-of-sample test
| model             |   MTNN.LG AUC |   NPN.JO AUC |   MTNN.LG F1 |   NPN.JO F1 |
|:------------------|--------------:|-------------:|-------------:|------------:|
| LSTM_Baseline     |         0.449 |        0.502 |        0     |       0.627 |
| LSTM_Hybrid       |         0.452 |        0.502 |        0     |       0.627 |
| Naive_Majority    |         0.5   |        0.5   |        0     |       0.628 |
| Naive_Persistence |         0.582 |        0.426 |        0.349 |       0.382 |
| RF_Baseline       |         0.408 |        0.494 |        0.226 |       0.571 |
| RF_Hybrid         |         0.403 |        0.473 |        0.252 |       0.562 |
| XGB_Baseline      |         0.348 |        0.494 |        0.082 |       0.525 |
| XGB_Hybrid        |         0.348 |        0.494 |        0.082 |       0.525 |

## Does sentiment help? (Hybrid - Baseline, bootstrap 95% CI)
| ticker   | algorithm   |   AUC_diff_Hybrid_minus_Baseline |   CI_low |   CI_high |   share_of_resamples_hybrid_better | significant_at_95   |
|:---------|:------------|---------------------------------:|---------:|----------:|-----------------------------------:|:--------------------|
| MTNN.LG  | RF          |                           -0.005 |   -0.08  |     0.072 |                              0.438 | False               |
| MTNN.LG  | XGB         |                            0     |    0     |     0     |                              0     | False               |
| MTNN.LG  | LSTM        |                            0.003 |   -0.001 |     0.009 |                              0.904 | False               |
| NPN.JO   | RF          |                           -0.02  |   -0.098 |     0.056 |                              0.312 | False               |
| NPN.JO   | XGB         |                            0     |    0     |     0     |                              0     | False               |
| NPN.JO   | LSTM        |                            0     |    0     |     0     |                              0     | False               |

## Selected model and pre-registered criteria
| ticker   | selected_model   |   CV_AUC |   test_AUC |   test_F1 | AUC_CI      | AUC >= 0.65   | F1 >= 0.60   | CI lower bound > 0.5   | meets_all_criteria   | runner_up   |
|:---------|:-----------------|---------:|-----------:|----------:|:------------|:--------------|:-------------|:-----------------------|:---------------------|:------------|
| MTNN.LG  | RF_Hybrid        |    0.532 |      0.403 |     0.252 | 0.282–0.521 | False         | False        | False                  | False                | RF_Baseline |
| NPN.JO   | LSTM_Baseline    |    0.522 |      0.502 |     0.627 | 0.408–0.597 | False         | True         | False                  | False                | LSTM_Hybrid |

## Sentiment in SHAP
| ticker   | model      | feature         |   shap_share |   rank |
|:---------|:-----------|:----------------|-------------:|-------:|
| MTNN.LG  | RF_Hybrid  | Sentiment_Score |            0 |      9 |
| MTNN.LG  | XGB_Hybrid | Sentiment_Score |            0 |      9 |
| NPN.JO   | RF_Hybrid  | Sentiment_Score |            0 |      9 |
| NPN.JO   | XGB_Hybrid | Sentiment_Score |            0 |      9 |

## Decision value
| ticker   | model         |   PD_cutoff |   approval_rate |   hit_rate_on_approved |   mean_assumed_EV |   strategy_cum_return |   buy_hold_cum_return |
|:---------|:--------------|------------:|----------------:|-----------------------:|------------------:|----------------------:|----------------------:|
| MTNN.LG  | RF_Hybrid     |       0.615 |               1 |                 0.2199 |            0.0177 |               -0.0467 |               -0.0467 |
| NPN.JO   | LSTM_Baseline |       0.615 |               1 |                 0.4577 |            0.0196 |               -0.2642 |               -0.2642 |

## Sensitivity
| ticker   | model         |   test_AUC |   worst_dropout_change | most_important_by_dropout   |   sub_period_AUC_gap |   seed_AUC_mean |   seed_AUC_sd |   lowest_AUC_any_test | robust   |
|:---------|:--------------|-----------:|-----------------------:|:----------------------------|---------------------:|----------------:|--------------:|----------------------:|:---------|
| MTNN.LG  | RF_Hybrid     |      0.403 |                 -0.082 | MACD                        |                0.193 |           0.39  |         0.027 |                 0.296 | False    |
| NPN.JO   | LSTM_Baseline |      0.502 |                 -0.045 | MACD                        |                0.042 |           0.476 |         0.048 |                 0.404 | False    |
