"""
AfriStockAI — Prediction Dashboard (real-data version)
DSA 4900 · USIU-Africa · Patricia Njeri Kiarie (ID 669781)

Reads the outputs written by AfriStockAI_Implementation.ipynb.
Put the unzipped AfriStockAI_project/ folder next to this file, then run:
    streamlit run streamlit_app.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score, roc_curve

st.set_page_config(page_title="AfriStockAI — Prediction Dashboard", page_icon="📈",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
  .main-title { font-size:2.1rem; font-weight:700; color:#C9A84C; margin-bottom:0; }
  .subtitle   { font-size:1rem; color:#a0aec0; margin-bottom:1.2rem; }
  .pred-up    { font-size:2rem; font-weight:700; color:#34d399; margin:0; }
  .pred-down  { font-size:2rem; font-weight:700; color:#f87171; margin:0; }
  .section-header { font-size:1.15rem; font-weight:600; color:#C9A84C; border-bottom:2px solid #C9A84C;
                    padding-bottom:4px; margin:1.2rem 0 0.6rem 0; }
  footer { visibility:hidden; }
</style>""", unsafe_allow_html=True)

def show_df(data, **kw):
    """st.dataframe at full width on both old and new Streamlit versions."""
    try:
        st.dataframe(data, width="stretch", **kw)
    except TypeError:
        st.dataframe(data, use_container_width=True, **kw)

GOLD, NAVY, RED, GREY = "#C9A84C", "#1f4e79", "#c0504d", "#9ca3af"
MODEL_LABELS = {
    "RF_Hybrid": "Random Forest – Hybrid", "XGB_Hybrid": "XGBoost – Hybrid", "LSTM_Hybrid": "LSTM – Hybrid",
    "RF_Baseline": "Random Forest – Baseline", "XGB_Baseline": "XGBoost – Baseline", "LSTM_Baseline": "LSTM – Baseline",
}

# ── Locate results ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    project_dir = Path(st.text_input("Project folder", "AfriStockAI_project"))

RES = project_dir / "results"
required = ["test_results.csv", "test_predictions.csv", "latest_predictions.json", "model_selection.json"]
missing = [f for f in required if not (RES / f).exists()]
if missing:
    st.markdown('<p class="main-title">📈 AfriStockAI</p>', unsafe_allow_html=True)
    st.error(f"No results found in `{RES}` (missing: {', '.join(missing)}).\n\n"
             "Run **AfriStockAI_Implementation.ipynb** in Google Colab, download `AfriStockAI_project.zip` "
             "(Cell 22), unzip it next to this file and reload.")
    st.stop()


@st.cache_data
def load(path_str):
    p = Path(path_str)
    out = {
        "test": pd.read_csv(p / "test_results.csv"),
        "preds": pd.read_csv(p / "test_predictions.csv", parse_dates=["date"]),
        "latest": json.load(open(p / "latest_predictions.json")),
        "selection": json.load(open(p / "model_selection.json")),
    }
    for name in ["cv_tuned", "bootstrap_auc_ci", "bootstrap_hybrid_vs_baseline", "shap_importance",
                 "sensitivity_summary", "sentiment_coverage", "data_audit", "pilot_vs_real"]:
        f = p / f"{name}.csv"
        out[name] = pd.read_csv(f) if f.exists() else None
    return out


D = load(str(RES))
tickers = list(D["latest"]["predictions"].keys())

with st.sidebar:
    ticker = st.selectbox("Stock", tickers,
                          format_func=lambda t: f"{D['latest']['predictions'][t]['name']} — {t}")
    selected = D["selection"]["per_ticker"][ticker]
    order = [selected] + [m for m in MODEL_LABELS if m != selected]
    model = st.selectbox("Model to inspect", order,
                         format_func=lambda m: MODEL_LABELS[m] + ("  ✦ selected" if m == selected else ""))
    st.markdown("---")
    st.markdown("**Decision-value payoffs**")
    G = st.slider("Gain if right (G)", 0.01, 0.20, 0.08, 0.01)
    L = st.slider("Loss if wrong (L)", 0.01, 0.20, 0.05, 0.01)
    cost = st.slider("Transaction cost per trade", 0.0, 0.01, 0.0, 0.001, format="%.3f")
    st.markdown("---")
    st.caption(f"Results generated {D['latest']['generated']}")
    st.caption("DSA 4900 · USIU-Africa · Patricia Kiarie (669781)")

lp = D["latest"]["predictions"][ticker]
tr = D["test"][(D["test"].ticker == ticker)].set_index("model")
pr = D["preds"][(D["preds"].ticker == ticker) & (D["preds"].model == model)].sort_values("date")

# ── Header ────────────────────────────────────────────────────────
st.markdown('<p class="main-title">📈 AfriStockAI — Prediction Dashboard</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Technical indicators + news sentiment (GDELT) · NGX & JSE · '
            'all metrics are out-of-sample</p>', unsafe_allow_html=True)

_cov = D["sentiment_coverage"]
SENTIMENT_READY = _cov is not None and "trading_days_with_news_pct" in _cov.columns
if not SENTIMENT_READY:
    st.warning("**News sentiment has not been collected yet.** In this run the Sentiment Score is 0 on every day, "
               "so all **Hybrid** results below are not valid and equal the Baseline models. "
               "Only the **Baseline** (technical-indicator) results are meaningful.")

# ── Row 1: prediction + test metrics ─────────────────────────────
c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
with c1:
    st.markdown('<div class="section-header">🎯 Next-day signal</div>', unsafe_allow_html=True)
    up = lp["direction"] == "UP"
    st.markdown(f'<p class="{"pred-up" if up else "pred-down"}">{"▲" if up else "▼"} {lp["direction"]}</p>',
                unsafe_allow_html=True)
    st.write(f"P(Up) = **{lp['p_up']:.1%}** · model {MODEL_LABELS[lp['model']]}")
    st.write(f"Last close {lp['last_close']:,} on {lp['as_of']} · news tone {lp['sentiment_today']:+.2f} "
             f"({lp['articles_today']} articles)")
    pd_cut = G / (G + L)
    st.write(f"Decision rule at G={G:.2f}, L={L:.2f}: approve if P(Down) < {pd_cut:.3f} → "
             f"**{'APPROVE' if (1 - lp['p_up']) < pd_cut else 'NO TRADE'}**")
m = tr.loc[model]
for col, (k, label) in zip([c2, c3, c4, c5], [("AUC", "Test AUC"), ("F1", "Test F1"),
                                              ("Accuracy", "Accuracy"), ("Precision", "Precision")]):
    with col:
        st.markdown('<div class="section-header">&nbsp;</div>', unsafe_allow_html=True)
        delta = None
        if k == "AUC":
            delta = f"{m[k] - 0.5:+.3f} vs chance"
        st.metric(label, f"{m[k]:.3f}", delta)
st.caption(f"{MODEL_LABELS[model]} on {int(m['n_test'])} held-out test days.")

# ── Row 2: price & sentiment | ROC ───────────────────────────────
left, right = st.columns(2)
with left:
    st.markdown('<div class="section-header">📊 Price and news tone</div>', unsafe_allow_html=True)
    fpath = project_dir / "data" / "clean" / f"{ticker}_features.csv"
    if fpath.exists():
        f = pd.read_csv(fpath, parse_dates=["Date"], index_col="Date")
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.plot(f.index, f["Close"], color=NAVY, lw=1.2)
        ax.axvspan(pr["date"].min(), pr["date"].max(), color=GOLD, alpha=0.12, label="test period")
        ax.set_ylabel("Close"); ax.legend(loc="upper left", fontsize=8)
        ax2 = ax.twinx()
        ax2.plot(f.index, f["Sentiment_Score"].rolling(20).mean(), color=RED, lw=1)
        ax2.set_ylabel("News tone (20-day avg)", color=RED)
        fig.tight_layout(); st.pyplot(fig)
    else:
        st.info("Feature file not found.")
with right:
    st.markdown('<div class="section-header">📈 Test ROC: Hybrid vs Baseline</div>', unsafe_allow_html=True)
    algo = model.split("_")[0]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for mm, colr, ls in [(f"{algo}_Hybrid", GOLD, "-"), (f"{algo}_Baseline", GREY, "--")]:
        d = D["preds"][(D["preds"].ticker == ticker) & (D["preds"].model == mm)]
        fpr, tpr, _ = roc_curve(d["y"], d["p_up"])
        ax.plot(fpr, tpr, color=colr, ls=ls, lw=2, label=f"{MODEL_LABELS[mm]} (AUC {roc_auc_score(d['y'], d['p_up']):.3f})")
    ax.plot([0, 1], [0, 1], color="#d1d5db", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(fontsize=8)
    fig.tight_layout(); st.pyplot(fig)

# ── Row 3: model table ───────────────────────────────────────────
st.markdown('<div class="section-header">📋 All models — cross-validation and test</div>', unsafe_allow_html=True)
tbl = tr[["AUC", "F1", "Accuracy", "Precision", "Recall"]].rename(columns=lambda c: f"Test {c}")
if D["cv_tuned"] is not None:
    cv = D["cv_tuned"][D["cv_tuned"].ticker == ticker].set_index("model")[["CV_AUC", "CV_AUC_sd"]]
    tbl = cv.join(tbl, how="right")
if D["bootstrap_auc_ci"] is not None:
    ci = D["bootstrap_auc_ci"][D["bootstrap_auc_ci"].ticker == ticker].set_index("model")
    tbl["AUC 95% CI"] = ci.apply(lambda r: f"{r.CI_low:.3f}–{r.CI_high:.3f}", axis=1)
tbl.index = [MODEL_LABELS.get(i, i) + (" ✦" if i == selected else "") for i in tbl.index]
show_df(tbl.style.format(precision=3, na_rep="—"))

# ── Row 4: sentiment effect | SHAP ───────────────────────────────
a, b = st.columns(2)
with a:
    st.markdown('<div class="section-header">🧪 Does sentiment help? (Hybrid − Baseline AUC)</div>',
                unsafe_allow_html=True)
    hv = D["bootstrap_hybrid_vs_baseline"]
    if hv is not None:
        h = hv[hv.ticker == ticker][["algorithm", "AUC_diff_Hybrid_minus_Baseline", "CI_low", "CI_high",
                                     "significant_at_95"]]
        show_df(h.rename(columns={"AUC_diff_Hybrid_minus_Baseline": "Difference"}), hide_index=True)
        st.caption("A difference is significant only when its 95% bootstrap interval excludes zero.")
    if SENTIMENT_READY:
        r = _cov[_cov.ticker == ticker].iloc[0]
        st.caption(f"News coverage: {r['trading_days_with_news_pct']}% of trading days had at least one article "
                   f"({int(r['total_articles']):,} articles in total).")
    else:
        st.caption("No news data yet, so this comparison is not meaningful.")
with b:
    st.markdown('<div class="section-header">🔍 SHAP feature importance</div>', unsafe_allow_html=True)
    sh = D["shap_importance"]
    if sh is not None:
        shm = "XGB_Hybrid" if algo == "XGB" else "RF_Hybrid"
        s = sh[(sh.ticker == ticker) & (sh.model == shm)].sort_values("shap_share")
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.barh(s["feature"], s["shap_share"], color=[RED if x == "Sentiment_Score" else NAVY for x in s["feature"]])
        ax.set_xlabel("share of mean |SHAP|"); ax.set_title(MODEL_LABELS[shm], fontsize=9)
        fig.tight_layout(); st.pyplot(fig)

# ── Row 5: decision value ────────────────────────────────────────
st.markdown('<div class="section-header">💰 Decision value on the test period</div>', unsafe_allow_html=True)
pdown = 1 - pr["p_up"].values
approve = pdown < pd_cut
ret = pr["next_return"].values
strat = np.where(approve, ret - cost, 0.0)
x1, x2 = st.columns([2, 1])
with x1:
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(pr["date"], np.cumprod(1 + strat) - 1, color=GOLD, lw=2, label=f"{MODEL_LABELS[model]} signals")
    ax.plot(pr["date"], np.cumprod(1 + ret) - 1, color=GREY, lw=1.5, label="Buy & hold")
    ax.axhline(0, color="#d1d5db", lw=0.8); ax.set_ylabel("Cumulative return"); ax.legend(fontsize=8)
    fig.tight_layout(); st.pyplot(fig)
with x2:
    st.metric("Days approved", f"{approve.mean():.0%}")
    st.metric("Hit rate on approved days", f"{(ret[approve] > 0).mean():.0%}" if approve.any() else "—")
    st.metric("Strategy vs buy & hold", f"{np.prod(1 + strat) - 1:+.1%}", f"{np.prod(1 + strat) - np.prod(1 + ret):+.1%}")

# ── Row 6: robustness & pilot ────────────────────────────────────
r1, r2 = st.columns(2)
with r1:
    st.markdown('<div class="section-header">🛡️ Sensitivity analysis (selected model)</div>', unsafe_allow_html=True)
    if D["sensitivity_summary"] is not None:
        show_df(D["sensitivity_summary"].set_index("ticker").T.astype(str))
with r2:
    st.markdown('<div class="section-header">🧾 Pilot (simulated) vs real data</div>', unsafe_allow_html=True)
    if D["pilot_vs_real"] is not None:
        show_df(D["pilot_vs_real"].set_index(D["pilot_vs_real"].columns[0]))
        st.caption("The pilot's sentiment column was simulated from the next day's return, so its Hybrid advantage "
                   "was built in by design. Real-data figures are the ones to report.")

st.divider()
st.markdown("🎓 **DSA 4900 Implementation Semester** · Patricia Njeri Kiarie (ID 669781) · USIU-Africa  \n"
            "Data: Yahoo Finance (`yfinance`) prices · GDELT 2.0 news tone  \n"
            "⚠️ *Educational prototype. Not financial advice.*")