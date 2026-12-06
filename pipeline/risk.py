"""From volatility forecasts to rupee risk decisions (notebook Blocks 53 to 55)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from . import config as C

Z = {0.95: norm.ppf(0.95), 0.99: norm.ppf(0.99)}


def basel_multiplier(k):
    return C.BASEL_MULTIPLIER.get(int(k), 4.0)


def basel_zone(k):
    return "green" if k <= 4 else ("yellow" if k <= 9 else "red")


def portfolio_sigma(sig_by_symbol, corr):
    syms = [s for s in sig_by_symbol.index if s in corr.columns and pd.notna(sig_by_symbol[s])]
    if not syms:
        return np.nan
    d = sig_by_symbol[syms].to_numpy()
    w = np.full(len(syms), 1 / len(syms))
    cov = np.nan_to_num(corr.loc[syms, syms].to_numpy()) * np.outer(d, d)
    return float(np.sqrt(w @ cov @ w))


def portfolio_returns(data):
    p = data[["date", "ret", "ret_fwd_h1", "ret_fwd_h5"]].copy()
    for c in ["ret", "ret_fwd_h1", "ret_fwd_h5"]:
        p[c] = np.expm1(p[c])
    out = p.groupby("date").agg(port_ret=("ret", "mean"), r1=("ret_fwd_h1", "mean"), r5=("ret_fwd_h5", "mean"),
                                n1=("ret_fwd_h1", "count"))
    out.loc[out["n1"] < 15, ["r1", "r5"]] = np.nan
    return out


def kupiec(x, n, p):
    if n == 0:
        return np.nan
    ph = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = 0.0 if x in (0, n) else (n - x) * np.log(1 - ph) + x * np.log(ph)
    return float(1 - chi2.cdf(-2 * (ll0 - ll1), 1))


def track_record(fc, returns_wide, port):
    """Portfolio VaR from each day's stock forecasts vs the P&L that followed (normal VaR, as recommended in Block 55)."""
    N = C.PORTFOLIO_NOTIONAL_INR
    fc = fc.dropna(subset=["sigma_hat"]).copy()
    fc["symbol"] = fc["ticker"].str.replace(".NS", "", regex=False)
    corr = {d: returns_wide.loc[:d].tail(C.CORR_WINDOW).corr() for d in fc["date"].unique()}
    rows = []
    for (d, h, m), g in fc.groupby(["date", "h", "model"]):
        s = portfolio_sigma(g.set_index("symbol")["sigma_hat"], corr[d]) * np.sqrt(h)
        r = port["r1" if h == 1 else "r5"].get(d, np.nan)
        rows.append({"date": d, "h": h, "model": m, "port_vol_pct": s * 100, "pnl_lakh": r * N / 1e5})
    t = pd.DataFrame(rows)
    for a in (0.95, 0.99):
        k = int(a * 100)
        t[f"VaR{k}_lakh"] = Z[a] * t["port_vol_pct"] / 100 * N / 1e5
        t[f"breach{k}"] = np.where(t["pnl_lakh"].notna(), t["pnl_lakh"] < -t[f"VaR{k}_lakh"], np.nan)
    return t


def summarise(fc_eval, track_eval):
    rows = []
    for (m, h), g in fc_eval.dropna(subset=["y_true"]).groupby(["model", "h"]):
        ratio = g["var_true"] / g["var_hat"]
        tr = track_eval[(track_eval["model"] == m) & (track_eval["h"] == h)].dropna(subset=["pnl_lakh"])
        b99, b95 = int(tr["breach99"].sum()), int(tr["breach95"].sum())
        rows.append({"model": m, "h": h, "stock_days": len(g),
                     "RMSE_log_vol": float(np.sqrt((g["resid"] ** 2).mean())),
                     "QLIKE": float((ratio - np.log(ratio) - 1).mean()),
                     "days": len(tr), "avg_VaR99_lakh": float(tr["VaR99_lakh"].mean()),
                     "breaches_99": b99, "expected_99": round(0.01 * len(tr), 1),
                     "kupiec_p_99": kupiec(b99, len(tr), 0.01),
                     "breaches_95": b95, "expected_95": round(0.05 * len(tr), 1)})
    out = pd.DataFrame(rows)
    har = out[out["model"] == "HAR"].set_index("h")["QLIKE"]
    out["QLIKE_vs_HAR_pct"] = (out["QLIKE"] / out["h"].map(har) - 1) * 100
    return out


def memo(live_fc, returns_wide, live_date, track, ivix_series, model=C.RECOMMENDED_MODEL):
    N = C.PORTFOLIO_NOTIONAL_INR
    corr = returns_wide.loc[:live_date].tail(C.CORR_WINDOW).corr()
    live_fc = live_fc.copy()
    live_fc["symbol"] = live_fc["ticker"].str.replace(".NS", "", regex=False)
    port = []
    for m in live_fc["model"].unique():
        s1 = portfolio_sigma(live_fc[(live_fc["model"] == m) & (live_fc["h"] == 1)].set_index("symbol")["sigma_hat"], corr)
        s5 = portfolio_sigma(live_fc[(live_fc["model"] == m) & (live_fc["h"] == 5)].set_index("symbol")["sigma_hat"], corr) * np.sqrt(5)
        port.append({"model": m, "vol_1d_pct": s1 * 100,
                     "VaR95_1d_lakh": Z[0.95] * s1 * N / 1e5, "VaR99_1d_lakh": Z[0.99] * s1 * N / 1e5,
                     "VaR95_1w_lakh": Z[0.95] * s5 * N / 1e5, "VaR99_1w_lakh": Z[0.99] * s5 * N / 1e5})
    port = pd.DataFrame(port).set_index("model")
    rec = port.loc[model]
    tr = track[(track["model"] == model) & (track["h"] == 1)].dropna(subset=["pnl_lakh"]).sort_values("date")
    k = int(tr["breach99"].tail(250).sum())
    mult = basel_multiplier(k)
    capital = mult * np.mean(tr["VaR99_lakh"].tail(59).tolist() + [rec["VaR99_1d_lakh"]]) * 1e5 * np.sqrt(10)
    budget_share = min(1.0, C.RISK_BUDGET_99 / (rec["VaR99_1d_lakh"] * 1e5))
    iv = ivix_series.dropna()
    thresh = iv.tail(252).quantile(C.SWITCH_PCTL) if len(iv) else np.nan
    high_vol = bool(len(iv) and iv.iloc[-1] > thresh)
    m = {"model": model,
         "vol_1d_pct": rec["vol_1d_pct"], "VaR95_1d_lakh": rec["VaR95_1d_lakh"], "VaR99_1d_lakh": rec["VaR99_1d_lakh"],
         "VaR95_1w_lakh": rec["VaR95_1w_lakh"], "VaR99_1w_lakh": rec["VaR99_1w_lakh"],
         "breaches_250": k, "basel_multiplier": mult, "basel_zone": basel_zone(k), "breaches_to_next_zone": max(0, 5 - k) if k <= 4 else max(0, 10 - k),
         "capital_crore": capital / 1e7, "carry_cost_per_day_inr": capital * C.COST_OF_CAPITAL / 252,
         "position_share": budget_share, "position_crore": budget_share * N / 1e7,
         "india_vix_now": float(np.exp(iv.iloc[-1]) * 100 * np.sqrt(252)) if len(iv) else None,
         "india_vix_threshold": float(np.exp(thresh) * 100 * np.sqrt(252)) if len(iv) else None,
         "high_vol_regime": high_vol, "switch_model_today": "HARX" if high_vol else "LightGBM"}
    return m, port.reset_index()
