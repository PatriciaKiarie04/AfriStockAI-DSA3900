# AfriStockAI-DSA3900

Does news sentiment improve next-day stock direction prediction on African exchanges? A Baseline vs Hybrid machine-learning comparison on MTN Nigeria (NGX) and Naspers (JSE).

> **DSA 3900 / DSA 4900 Research Project** · USIU-Africa
> Patricia Njeri Kiarie (ID 669781) · Supervisor: Gabriel Okello · Fall Semester 2026

---

## Research question

Does a Hybrid model (technical indicators + news sentiment) outperform a Baseline model (technical indicators only) for binary next-day stock direction classification on African markets?

**Stocks:** MTN Nigeria, Nigerian Exchange (`MTNN.LG`) · Naspers, Johannesburg Stock Exchange (`NPN.JO`)

## Experimental design

| | Treatment A: Baseline | Treatment B: Hybrid |
|---|---|---|
| Features | 8 technical indicators | 8 technical indicators + news sentiment |
| Algorithms | Random Forest, XGBoost, LSTM | Random Forest, XGBoost, LSTM |
| Split | Chronological (no shuffling) | Chronological (no shuffling) |
| Target | Next-day close Up (1) / Down (0) | Same |

6 models per stock. Indicators: `SMA_5`, `SMA_20`, `EMA_10`, `RSI_14`, `MACD`, `MACD_Signal`, `BB_Width`, `Volume_Change`.

Success criteria were fixed before testing: test AUC ≥ 0.65, F1 ≥ 0.60, 95% bootstrap interval lower bound above 0.5, and a sensitivity drop of at most 0.03.

## Results (real data, 2 Jan 2024 to 3 Dec 2026)

| Stock | Selected model | Test AUC (95% CI) | F1 | Persistence benchmark AUC |
|---|---|---|---|---|
| MTNN.LG | Random Forest, Hybrid | 0.403 (0.282 to 0.521) | 0.252 | 0.582 |
| NPN.JO | LSTM, Baseline | 0.502 (0.408 to 0.597) | 0.627 | 0.426 |

- **No model met the pre-registered criteria.**
- On MTN, a simple "tomorrow repeats today" rule scored a higher AUC than every trained model.
- On Naspers, the F1 of 0.627 only matches always predicting "Up" (0.628), so it shows no skill.
- **Sentiment was not tested.** The GDELT free API blocked every collection attempt (HTTP 429), so the sentiment column was constant zero. The near-identical Baseline and Hybrid results reflect that, and the sentiment hypothesis remains open. The dashboard shows a warning when real sentiment is missing.

Full tables, robustness checks and discussion are in the project report.

## Repository contents

```
AfriStockAI-DSA3900/
├── AfriStockAI_Implementation.ipynb   # Full pipeline: data checks, features, models, evaluation
├── AfriStockAI_project/results/       # Output tables (test results, bootstrap intervals, sensitivity, SHAP)
├── streamlit_app.py                   # Dashboard
├── simulate_pilot_v2.py               # Simulated-data pilot (code check only, not evidence)
├── requirements.txt
└── README.md
```

**Not included:** the raw price files (investing.com terms limit redistribution), and the cleaned data and trained model files, which the notebook regenerates.

## Run the dashboard

The results tables are included in this repository, so the dashboard runs without re-running the models.

```bash
git clone https://github.com/PatriciaKiarie04/AfriStockAI-DSA3900.git
cd AfriStockAI-DSA3900
pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

The price-and-sentiment panel needs the cleaned data files, which are not included. Without them that panel shows "Feature file not found" and everything else works.

## Re-run the full pipeline

1. Open `AfriStockAI_Implementation.ipynb` in Google Colab.
2. Upload the daily price files for `MTNN.LG` and `NPN.JO` (investing.com or Yahoo Finance CSV export) when the notebook asks.
3. Run all cells. This rebuilds the cleaned data, models and results, and the last cell downloads `AfriStockAI_project.zip`.
4. Unzip it next to `streamlit_app.py` and reload the dashboard.

## About the pilot file

`simulate_pilot_v2.py` is an early simulated-data pilot used only to test the code. Its sentiment is generated from the next day's return, so a Hybrid advantage is built into it by design. **Its results are not evidence** and are not used in the project's findings.

## Tech stack

Python · pandas · NumPy · scikit-learn (Random Forest) · XGBoost · LSTM · SHAP · Streamlit · Matplotlib

## AI assistance

AI assistance (Claude, Anthropic) was used for code, drafting and charts. Each use is recorded in the AI-use log in Appendix F of the project report.

## Disclaimer

An educational research project. Not financial advice.
