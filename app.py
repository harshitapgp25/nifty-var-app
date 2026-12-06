"""NIFTY 50 volatility forecasting and VaR: morning risk report (Streamlit)."""
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from pipeline import config as C

st.set_page_config(page_title="NIFTY 50 VaR: morning risk report", layout="wide")
APP, RES = C.APP_DATA, C.RESEARCH
INK, ACCENT, GREY, ALERT = "#1f2933", "#1f5f8b", "#9aa5b1", "#b42318"
MODEL_NAMES = {"Naive": "Naive", "HAR": "HAR", "GARCH": "GJR-GARCH", "HARX": "HAR-X", "LightGBM": "LightGBM", "Ensemble": "Ensemble"}


# ------------------------------------------------------------------ data
@st.cache_data(ttl=600)
def load(stamp):
    d = {"meta": json.loads((APP / "meta.json").read_text())}
    for name in ["live_stock_forecasts", "live_portfolio", "track_summary", "market_context", "forecast_log",
                 "lightgbm_importance", "data_quality"]:
        p = APP / f"{name}.csv"
        d[name] = pd.read_csv(p) if p.exists() else pd.DataFrame()
    for name in ["track_portfolio", "track_stock"]:
        p = APP / f"{name}.parquet"
        d[name] = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    for df in d.values():
        if isinstance(df, pd.DataFrame) and "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
    return d


def research(name):
    p = RES / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def lakh(x):
    return f"₹{x:,.1f} lakh"


def crore(x):
    return f"₹{x:,.2f} crore"


if not (APP / "meta.json").exists():
    st.title("NIFTY 50 VaR: morning risk report")
    st.warning("No forecast yet. Run the daily job once (GitHub Actions → Daily forecast → Run workflow), "
               "or press the button below.")
    if st.button("Run the models now"):
        from pipeline import run_daily
        with st.status("Downloading data and running the models (2 to 4 minutes)...", expanded=True) as s:
            run_daily.run(log=st.write)
            s.update(label="Done", state="complete")
        st.rerun()
    st.stop()

stamp = (APP / "meta.json").stat().st_mtime
D = load(stamp)
meta, memo = D["meta"], D["meta"]["memo"]

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Desk settings")
    models = [m for m in C.MODELS if m in set(D["live_portfolio"]["model"])]
    model = st.selectbox("Forecasting model", models, index=models.index(meta["recommended_model"]),
                         format_func=lambda m: MODEL_NAMES[m] + (" (recommended)" if m == meta["recommended_model"] else ""))
    book_cr = st.number_input("Book size (₹ crore)", 1.0, 10000.0, meta["notional_inr"] / 1e7, step=1.0)
    budget_lakh = st.number_input("Daily risk budget at 99% (₹ lakh)", 1.0, 100000.0,
                                  meta["risk_budget_99_inr"] / 1e5 * book_cr / (meta["notional_inr"] / 1e7), step=1.0)
    coc = st.slider("Cost of capital (% a year)", 4.0, 20.0, meta["cost_of_capital"] * 100, 0.5) / 100
    st.divider()
    st.caption(f"Data to the close of **{meta['data_to']}**  \nLast run: {meta['run_time_ist']} IST  \n"
               f"Runs automatically every weekday before the open.")
    if st.button("Run the models now", help="Downloads fresh data from yfinance and reruns every model (2 to 4 minutes)."):
        from pipeline import run_daily
        with st.status("Running the pipeline...", expanded=True) as s:
            run_daily.run(log=st.write)
            s.update(label="Done", state="complete")
        st.cache_data.clear()
        st.rerun()

scale = book_cr / (meta["notional_inr"] / 1e7)          # VaR scales in proportion to the book
lp = D["live_portfolio"].set_index("model")
row = lp.loc[model]
tp = D["track_portfolio"]
tr1 = tp[(tp["model"] == model) & (tp["h"] == 1)].sort_values("date")
breaches = int(tr1.dropna(subset=["pnl_lakh"])["breach99"].astype(float).tail(250).sum())
mult = C.BASEL_MULTIPLIER.get(breaches, 4.0)
zone = "green" if breaches <= 4 else ("yellow" if breaches <= 9 else "red")
v99 = row["VaR99_1d_lakh"] * scale
capital_cr = mult * np.mean(list(tr1["VaR99_lakh"].tail(59) * scale) + [v99]) * np.sqrt(10) / 100
carry = capital_cr * 1e7 * coc / 252
share = min(1.0, budget_lakh / v99)

# ------------------------------------------------------------------ header
st.title("NIFTY 50 volatility forecast and VaR")
st.markdown(f"**Morning risk report for {pd.Timestamp(meta['forecast_for']):%A %d %B %Y}** · "
            f"equal-weighted 20-stock NIFTY 50 portfolio, ₹{book_cr:,.0f} crore · model: **{MODEL_NAMES[model]}** · "
            f"data to the close of {pd.Timestamp(meta['data_to']):%d %b %Y}")

tabs = st.tabs(["Today", "Stocks", "Track record", "Model comparison", "How it works"])

# ------------------------------------------------------------------ Today
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Forecast portfolio volatility", f"{row['vol_1d_pct']:.2f}% a day")
    c[1].metric("Daily loss limit (99% VaR)", lakh(v99), help="Loss expected to be exceeded on 1 trading day in 100")
    c[2].metric("Early-warning level (95% VaR)", lakh(row["VaR95_1d_lakh"] * scale))
    c[3].metric(f"Week to {pd.Timestamp(meta['week'][1]):%d %b}: 99% VaR", lakh(row["VaR99_1w_lakh"] * scale))
    c = st.columns(4)
    c[0].metric("Capital to hold", crore(capital_cr), help="Basel multiplier × 60-day average 99% VaR × √10")
    c[1].metric("Cost of carrying it", f"₹{carry:,.0f} a day")
    c[2].metric("Book to deploy (risk budget)", f"{share:.0%}",
                help=f"₹{share * book_cr:,.2f} crore keeps the 99% VaR within the ₹{budget_lakh:,.1f} lakh budget")
    c[3].metric("Basel traffic light", f"{zone.upper()} · ×{mult}",
                help=f"{breaches} breaches of the 99% limit in the last 250 days; 5 or more = yellow, 10 or more = red")

    if share < 1:
        st.info(f"The forecast 99% VaR ({lakh(v99)}) is above the ₹{budget_lakh:,.1f} lakh budget: "
                f"cut exposure to **{share:.0%}** of the book (₹{share * book_cr:,.2f} crore) to stay within it.")
    if zone == "green" and breaches == 4:
        st.warning("One more 99% breach moves the desk into the Basel yellow zone (multiplier 3.0 → 3.4, about 13% more capital).")
    vix_now, vix_thr = memo.get("india_vix_now"), memo.get("india_vix_threshold")
    if vix_now:
        regime = "high-volatility" if memo["high_vol_regime"] else "normal"
        st.markdown(f"**Market regime:** India VIX {vix_now:.1f} against a 1-year 80th percentile of {vix_thr:.1f} → "
                    f"**{regime}** regime. The regime-switching policy would use "
                    f"**{MODEL_NAMES[memo['switch_model_today']]}** today (LightGBM in normal markets, HAR-X in stress).")

    st.subheader("All models side by side")
    show = lp.loc[[m for m in C.MODELS if m in lp.index]].copy()
    for col in ["VaR95_1d_lakh", "VaR99_1d_lakh", "VaR95_1w_lakh", "VaR99_1w_lakh"]:
        show[col] = show[col] * scale
    show.index = [MODEL_NAMES[m] for m in show.index]
    st.dataframe(show.rename(columns={"vol_1d_pct": "daily vol %", "VaR95_1d_lakh": "1-day 95% (₹ lakh)",
                                      "VaR99_1d_lakh": "1-day 99% (₹ lakh)", "VaR95_1w_lakh": "1-week 95% (₹ lakh)",
                                      "VaR99_1w_lakh": "1-week 99% (₹ lakh)"}).round(2), width="stretch")

    mk = D["market_context"]
    if len(mk):
        mk = mk[mk["date"] >= mk["date"].max() - pd.Timedelta(days=365)]
        c = st.columns(2)
        c[0].altair_chart(alt.Chart(mk).mark_line(color=INK, strokeWidth=1.5).encode(
            x=alt.X("date:T", title=None), y=alt.Y("nifty50_close:Q", title="NIFTY 50", scale=alt.Scale(zero=False)),
            tooltip=["date:T", alt.Tooltip("nifty50_close:Q", format=",.0f")]).properties(height=220, title="NIFTY 50, last year"),
            width="stretch")
        c[1].altair_chart(alt.Chart(mk).mark_line(color=ACCENT, strokeWidth=1.5).encode(
            x=alt.X("date:T", title=None), y=alt.Y("indiavix_close:Q", title="India VIX", scale=alt.Scale(zero=False)),
            tooltip=["date:T", alt.Tooltip("indiavix_close:Q", format=".1f")]).properties(height=220, title="India VIX, last year"),
            width="stretch")

# ------------------------------------------------------------------ Stocks
with tabs[1]:
    lf = D["live_stock_forecasts"]
    a = lf[(lf["model"] == model) & (lf["h"] == 1)].set_index("symbol")
    b = lf[(lf["model"] == model) & (lf["h"] == 5)].set_index("symbol")
    pos_lakh = book_cr * 100 / len(C.STOCKS)
    table = pd.DataFrame({"sector": a["sector"], "today's vol %": a["today_vol_pct"],
                          "1-month avg vol %": a["month_avg_vol_pct"], "next-day forecast vol %": a["vol_pct"],
                          "next-week forecast vol %": b["vol_pct"],
                          f"1-day 99% VaR on ₹{pos_lakh:.0f} lakh (₹ lakh)": a["VaR99_position_lakh"] * scale,
                          f"1-week 99% VaR (₹ lakh)": b["VaR99_position_lakh"] * scale}).sort_values("next-day forecast vol %", ascending=False)
    st.subheader(f"Forecast for each stock ({MODEL_NAMES[model]})")
    st.dataframe(table.round(2), width="stretch", height=600)

    st.subheader("How each morning's forecast compared with what happened")
    ts = D["track_stock"]
    sym = st.selectbox("Stock", sorted(lf["symbol"].unique()), index=sorted(lf["symbol"].unique()).index("HDFCBANK"))
    t = ts[(ts["ticker"] == f"{sym}.NS") & ts["model"].isin([model, "HAR"])]
    t = t[t["date"] >= t["date"].max() - pd.Timedelta(days=183)]
    real = t[t["model"] == model][["date", "realised_vol_pct"]].dropna().assign(series="Realised")
    real = real.rename(columns={"realised_vol_pct": "vol"})
    fcs = t[["date", "model", "forecast_vol_pct"]].rename(columns={"forecast_vol_pct": "vol"})
    fcs["series"] = fcs["model"].map(lambda m: f"{MODEL_NAMES[m]} forecast")
    long = pd.concat([real[["date", "vol", "series"]], fcs[["date", "vol", "series"]]]).drop_duplicates(["date", "series"])
    order = list(dict.fromkeys(["Realised", f"{MODEL_NAMES[model]} forecast", "HAR forecast"]))
    st.altair_chart(alt.Chart(long).mark_line(strokeWidth=1.6).encode(
        x=alt.X("date:T", title=None), y=alt.Y("vol:Q", title="Daily volatility, %"),
        color=alt.Color("series:N", sort=order, scale=alt.Scale(domain=order, range=[GREY, ACCENT, INK][:len(order)]),
                        legend=alt.Legend(title=None, orient="top")),
        strokeDash=alt.StrokeDash("series:N", sort=order, legend=None,
                                  scale=alt.Scale(domain=order, range=[[1, 0], [1, 0], [5, 3]][:len(order)])),
        tooltip=["date:T", "series:N", alt.Tooltip("vol:Q", format=".2f")]).properties(height=320),
        width="stretch")
    st.caption("Forecasts here are out of sample: each was made with models trained only on data before that month.")

# ------------------------------------------------------------------ Track record
with tabs[2]:
    st.subheader(f"Last year, day by day: next-day 99% limit vs actual P&L ({MODEL_NAMES[model]})")
    t = tr1.dropna(subset=["pnl_lakh"]).copy()
    t["P&L"] = t["pnl_lakh"] * scale
    t["99% limit"] = -t["VaR99_lakh"] * scale
    t["95% limit"] = -t["VaR95_lakh"] * scale
    t["breach"] = t["breach99"].astype(bool)
    base = alt.Chart(t).encode(x=alt.X("date:T", title=None))
    bars = base.mark_bar(color=GREY, opacity=0.8).encode(y=alt.Y("P&L:Q", title="₹ lakh"),
                                                          tooltip=["date:T", alt.Tooltip("P&L:Q", format=",.1f")])
    l99 = base.mark_line(color=INK, strokeWidth=1.6).encode(y="99% limit:Q", tooltip=[alt.Tooltip("99% limit:Q", format=",.1f")])
    l95 = base.mark_line(color=INK, strokeWidth=1, strokeDash=[4, 3]).encode(y="95% limit:Q")
    pts = alt.Chart(t[t["breach"]]).mark_point(shape="cross", size=90, color=ALERT, filled=True).encode(
        x="date:T", y="P&L:Q", tooltip=["date:T", alt.Tooltip("P&L:Q", format=",.1f")])
    st.altair_chart((bars + l99 + l95 + pts).properties(height=360), width="stretch")
    st.caption("Grey bars: next-day P&L. Solid line: 99% limit. Dashed: 95% limit. Red crosses: losses beyond the 99% limit.")

    s = D["track_summary"].copy()
    s["order"] = s["model"].map({m: i for i, m in enumerate(C.MODELS)})
    s = s.sort_values(["h", "order"]).drop(columns="order")
    s["model"] = s["model"].map(MODEL_NAMES)
    for h, label in [(1, "next day"), (5, "next week")]:
        st.markdown(f"**All models, {label}, over the last year (out of sample)**")
        st.dataframe(s[s["h"] == h].drop(columns="h").set_index("model")[
            ["QLIKE", "QLIKE_vs_HAR_pct", "RMSE_log_vol", "avg_VaR99_lakh", "breaches_99", "expected_99", "kupiec_p_99",
             "breaches_95", "expected_95"]].rename(columns={"QLIKE_vs_HAR_pct": "QLIKE vs HAR %", "kupiec_p_99": "Kupiec p (99%)",
                                                            "avg_VaR99_lakh": "avg 99% VaR (₹ lakh, ₹10 cr book)"}).round(3),
                     width="stretch")
    flog = D["forecast_log"]
    if len(flog):
        st.markdown("**Live forecast log** (one row per morning since the app went live)")
        f = flog[flog["model"] == model].sort_values("forecast_made", ascending=False).copy()
        f["breach99"] = f["breach99"].map({1.0: "yes", 0.0: "no", True: "yes", False: "no"}).fillna("pending")
        f["actual_pnl_lakh"] = f["actual_pnl_lakh"].round(2).astype(object).where(f["actual_pnl_lakh"].notna(), "pending")
        st.dataframe(f[["forecast_made", "forecast_for", "vol_1d_pct", "VaR99_1d_lakh", "actual_pnl_lakh", "breach99"]]
                     .round(2), width="stretch", hide_index=True)

# ------------------------------------------------------------------ Model comparison (research)
with tabs[3]:
    st.subheader("Research results, 2020 to 2026 (from the project notebook)")
    found = False
    for name, title in [("model_leaderboard", "Forecast accuracy: all models (Block 50b)"),
                        ("risk_scorecard_rupees", "Rupee scorecard: cost of each VaR policy (Block 55)"),
                        ("risk_scorecard_sensitivity", "Sensitivity of the cheapest policy to cost assumptions"),
                        ("position_sizing", "Position sizing within the risk budget"),
                        ("six_month_rolling_summary", "Six-month rolling demonstration (Block 54)"),
                        ("diebold_mariano", "Diebold-Mariano tests (Block 49)")]:
        df = research(name)
        if df is not None:
            found = True
            st.markdown(f"**{title}**")
            st.dataframe(df.round(3), width="stretch", hide_index=True)
    if not found:
        st.info("Copy the CSV files from the notebook's data/models folder into the research/ folder of this repo "
                "(model_leaderboard, risk_scorecard_rupees, risk_scorecard_sensitivity, position_sizing, "
                "six_month_rolling_summary, diebold_mariano) to show the full 2020 to 2026 results here.")
    imp = D["lightgbm_importance"]
    if len(imp):
        st.markdown("**What drives LightGBM today** (share of total gain, next-day model)")
        top = imp[imp["h"] == 1].nlargest(15, "gain_share_pct")
        st.altair_chart(alt.Chart(top).mark_bar(color=ACCENT).encode(
            x=alt.X("gain_share_pct:Q", title="share of gain, %"), y=alt.Y("feature:N", sort="-x", title=None),
            tooltip=["feature:N", alt.Tooltip("gain_share_pct:Q", format=".1f")]).properties(height=380),
            width="stretch")

# ------------------------------------------------------------------ Method
with tabs[4]:
    w = meta["ensemble_weights"]["1"]
    st.markdown(f"""
**Business question.** A risk desk sets the daily loss limit and capital buffer for an equity portfolio every morning.
Which volatility forecast gives the most reliable limit at the lowest cost?

**Every weekday before 09:15 IST** the app:
1. Downloads daily prices for 20 NIFTY 50 stocks, NIFTY 50, India VIX, sector indices, S&P 500, US VIX, USD/INR and Brent
   from yfinance (January 2015 onward), and cleans them (bad ticks, holiday placeholder bars, wrong highs and lows).
2. Measures each day's stock volatility as overnight gap² + Garman-Klass intraday variance, and builds {meta['n_features']} features
   (volatility over the last day, week, month and quarter; returns; India VIX; global markets; F&O expiry and holidays).
3. Retrains six models on all data: Naive, HAR, GJR-GARCH, HAR-X, LightGBM and an ensemble
   (current weights: HAR {w.get('HAR', 0):.2f}, GARCH {w.get('GARCH', 0):.2f}, LightGBM {w.get('LightGBM', 0):.2f}).
4. Re-runs a one-year out-of-sample backtest with monthly refits ({meta['eval_window'][0]} to {meta['eval_window'][1]}),
   which calibrates the forecasts and produces the track record.
5. Forecasts each stock's volatility for the next day and the next week, combines them with the last 126 days of
   correlations into a portfolio volatility, and converts it into rupee VaR limits, Basel-style capital and a position size.

**Timing rule.** A forecast for day *t*+1 uses only Indian data to the close of day *t* and global markets that closed before
the NSE opens. **Recommended model:** HAR-X, the most accurate in the 2020 to 2026 research and the most stable in stress;
in the rupee scorecard the leading models cost within ₹1 lakh a year of each other, and all beat the no-forecast benchmark.
The LSTM from the research notebook is not run here: it did not beat HAR and is too heavy for free hosting.
""")
    dq = D["data_quality"]
    if len(dq):
        with st.expander("Data quality for this run"):
            st.dataframe(dq, width="stretch", hide_index=True)
