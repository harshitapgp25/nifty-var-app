"""Targets and features (notebook Blocks 20 and 22 to 27). Same definitions, same timing rule:
a row dated t holds only what is known before the NSE opens on the next trading day."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

GK_C = 2 * np.log(2) - 1


def daily_variance(df, o, h, l, c, gap_ok=None):
    ln_hl = np.log(df[h] / df[l])
    ln_co = np.log(df[c] / df[o])
    var_gk = 0.5 * ln_hl ** 2 - GK_C * ln_co ** 2
    var_on = np.log(df[o] / df[c].shift(1)) ** 2
    if gap_ok is not None:
        var_on = var_on.where(gap_ok)
    return var_on, var_gk


def add_stock_variance(s):
    parts = []
    for _, g in s.sort_values(["ticker", "date"]).groupby("ticker", sort=False):
        on, gk = daily_variance(g, "adj_open", "adj_high", "adj_low", "adj_close", ~g["f_ret_spans_gap"].astype(bool))
        parts.append(g.assign(var_on=on, var_gk=gk))
    s = pd.concat(parts)
    s["var_day_raw"] = s["var_on"] + s["var_gk"]
    floors = s[s["date"] <= C.TRAIN_END].groupby("ticker")["var_day_raw"].quantile(0.01)
    s["var_floor"] = s["ticker"].map(floors)
    s["var_day"] = s["var_day_raw"].clip(lower=s["var_floor"])
    return s


def to_calendar_panel(s, cal_dates):
    parts = []
    for t, g in s.groupby("ticker", sort=True):
        dates = cal_dates[cal_dates >= g["date"].min()]
        g = g.set_index("date").reindex(dates)
        g.index.name = "date"
        g["ticker"] = t
        g["has_bar"] = g["close"].notna()
        parts.append(g.reset_index())
    p = pd.concat(parts, ignore_index=True)
    p["symbol"] = p["ticker"].str.replace(".NS", "", regex=False)
    p["sector"] = p["ticker"].map(C.PORTFOLIO)
    return p.sort_values(["ticker", "date"]).reset_index(drop=True)


def add_targets(p, next_date):
    p = p.sort_values(["ticker", "date"]).copy()
    g = p.groupby("ticker", sort=False)
    fv = [g["var_day"].shift(-k) for k in range(1, 6)]
    fr = [g["ret"].shift(-k) for k in range(1, 6)]
    p["var_h1"] = fv[0]
    p["var_h5"] = pd.concat(fv, axis=1).mean(axis=1, skipna=False)
    p["y_h1"] = 0.5 * np.log(p["var_h1"])
    p["y_h5"] = 0.5 * np.log(p["var_h5"])
    p["ret_fwd_h1"] = fr[0]
    p["ret_fwd_h5"] = pd.concat(fr, axis=1).sum(axis=1, skipna=False)
    p["target_date_h1"] = p["date"].map(next_date)
    return p


def _rlv(v, w, mp):
    return 0.5 * np.log(v.rolling(w, min_periods=mp).mean())


def make_stock_features(p):
    out = []
    for _, g in p.sort_values(["ticker", "date"]).groupby("ticker", sort=False):
        f = pd.DataFrame({"date": g["date"].values, "ticker": g["ticker"].values}, index=g.index)
        v = g["var_day"]
        f["lv_d"] = 0.5 * np.log(v)
        f["lv_d_lag1"] = f["lv_d"].shift(1)
        f["lv_w"], f["lv_m"], f["lv_q"] = _rlv(v, 5, 4), _rlv(v, 22, 18), _rlv(v, 63, 50)
        f["lv_max_22"] = f["lv_d"].rolling(22, min_periods=18).max()
        f["lgk_d"] = 0.5 * np.log(g["var_gk"].clip(lower=g["var_floor"]))
        f["overnight_share_w"] = g["var_on"].rolling(5, min_periods=4).sum() / g["var_day_raw"].rolling(5, min_periods=4).sum()
        r = g["ret"]
        f["ret"], f["abs_ret"], f["neg_ret"] = r, r.abs(), r.clip(upper=0)
        f["ret_5"], f["ret_22"] = r.rolling(5, min_periods=4).sum(), r.rolling(22, min_periods=18).sum()
        f["gap_ret"], f["abs_gap"] = g["gap_ret"], g["gap_ret"].abs()
        f["lvol_cc_22"] = np.log(r.rolling(22, min_periods=18).std())
        f["drawdown_252"] = np.log(g["adj_close"] / g["adj_close"].rolling(252, min_periods=126).max())
        lv = np.log1p(g["volume"])
        f["log_volume"], f["volume_surprise"] = lv, lv - lv.rolling(22, min_periods=18).mean()
        out.append(f)
    return pd.concat(out).sort_index()


def make_market_features(market, stock_feats):
    m = market.sort_values("date").set_index("date")
    f = pd.DataFrame(index=m.index)
    n = m[["nifty50_open", "nifty50_high", "nifty50_low", "nifty50_close"]].copy()
    n.columns = ["o", "h", "l", "c"]
    on, gk = daily_variance(n, "o", "h", "l", "c")
    var = (on + gk)
    var = var.clip(lower=var[var.index <= C.TRAIN_END].quantile(0.01))
    r = np.log(n["c"] / n["c"].shift(1))
    f["nifty_lv_d"], f["nifty_lv_w"], f["nifty_lv_m"] = 0.5 * np.log(var), _rlv(var, 5, 4), _rlv(var, 22, 18)
    f["nifty_ret"], f["nifty_neg_ret"], f["nifty_ret_5"] = r, r.clip(upper=0), r.rolling(5, min_periods=4).sum()
    xs = stock_feats.groupby("date")
    f["xs_lv_d"], f["xs_lv_w"], f["xs_ret_dispersion"] = xs["lv_d"].mean(), xs["lv_w"].mean(), xs["ret"].std()
    vix = m["indiavix_close"]
    f["ivix_lvol"] = np.log(vix / 100 / np.sqrt(252))
    f["ivix_chg"], f["ivix_chg_5"] = np.log(vix).diff(), np.log(vix).diff(5)
    f["vrp"] = f["ivix_lvol"] - f["nifty_lv_m"]
    return f.reset_index()


def make_sector_features(market):
    m = market.sort_values("date").set_index("date")
    rows = []
    for sector in sorted(set(C.PORTFOLIO.values())):
        name = f"sector_{sector.lower()}"
        cols = [f"{name}_{c}" for c in ["open", "high", "low", "close"]]
        if not all(c in m.columns for c in cols) or m[cols[3]].notna().sum() == 0:
            continue
        x = m[cols].copy(); x.columns = ["o", "h", "l", "c"]
        on, gk = daily_variance(x, "o", "h", "l", "c")
        var = (on + gk)
        var = var.clip(lower=var[var.index <= C.TRAIN_END].quantile(0.01))
        r = np.log(x["c"] / x["c"].shift(1))
        rows.append(pd.DataFrame({"date": m.index, "sector": sector, "sector_lv_w": _rlv(var, 5, 4).values,
                                  "sector_ret_5": r.rolling(5, min_periods=4).sum().values}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["date", "sector", "sector_lv_w", "sector_ret_5"])


def make_global_features(glob):
    g = glob.sort_values("date").set_index("date")
    f = pd.DataFrame(index=g.index)
    has = lambda n: f"{n}_close" in g.columns and g[f"{n}_close"].notna().any()
    if has("sp500"):
        r = np.log(g["sp500_close"]).diff()
        f["sp500_ret"], f["sp500_abs_ret"], f["sp500_ret_5"] = r, r.abs(), r.rolling(5, min_periods=4).sum()
        f["us_fresh_session"] = (g["sp500_asof"] > g["sp500_asof"].shift(1)).astype(float)
    if has("usvix"):
        f["usvix_log"] = np.log(g["usvix_close"])
        f["usvix_chg"] = f["usvix_log"].diff()
    for n in ["usdinr", "brent", "gold", "dxy"]:
        if has(n):
            r = np.log(g[f"{n}_close"]).diff()
            f[f"{n}_chg"] = r
            if n in ("usdinr", "brent"):
                f[f"{n}_lvol_22"] = np.log(r.rolling(22, min_periods=18).std())
    if has("us10y"):
        f["us10y_chg"] = g["us10y_close"].diff()
    return f.reset_index()


def _expiries(cal_dates):
    trading = pd.DatetimeIndex(sorted(cal_dates)).append(
        pd.bdate_range(max(cal_dates) + pd.Timedelta(days=1), periods=80))
    switch = pd.Timestamp(C.EXPIRY_SWITCH_DATE)
    to_td = lambda d: (trading[trading <= d][-1] if (trading <= d).any() else None)
    monthly, weekly = set(), set()
    for me in pd.date_range(trading.min(), trading.max(), freq="ME"):
        for wd in (3, 1):
            d = me - pd.Timedelta(days=(me.dayofweek - wd) % 7)
            if (1 if d >= switch else 3) == wd:
                td = to_td(d)
                if td is not None and td.month == d.month:
                    monthly.add(td)
                break
    for ws in pd.date_range(pd.Timestamp(C.WEEKLY_EXPIRY_START) - pd.Timedelta(days=7), trading.max(), freq="W-MON"):
        wd = 1 if ws + pd.Timedelta(days=1) >= switch else 3
        td = to_td(ws + pd.Timedelta(days=wd))
        if td is not None and td >= ws and td >= pd.Timestamp(C.WEEKLY_EXPIRY_START):
            weekly.add(td)
    return trading, monthly, weekly


def make_calendar_features(cal):
    c = cal[["date", "next_trading_date", "days_to_next", "pre_holiday"]].copy()
    trading, monthly, weekly = _expiries(cal["date"])
    events = set(pd.to_datetime(C.BUDGET_DAYS)) | set(pd.to_datetime(C.ELECTION_RESULT_DAYS))
    nxt = c["next_trading_date"]
    c["tgt_dow"], c["tgt_month"] = nxt.dt.dayofweek, nxt.dt.month
    c["tgt_is_monday"] = (nxt.dt.dayofweek == 0).astype(int)
    c["tgt_after_holiday"] = c["pre_holiday"].astype(int)
    c["tgt_monthly_expiry"] = nxt.isin(monthly).astype(int)
    c["tgt_weekly_expiry"] = nxt.isin(weekly).astype(int)
    c["tgt_budget_day"] = nxt.isin(pd.to_datetime(C.BUDGET_DAYS)).astype(int)
    c["tgt_election_result"] = nxt.isin(pd.to_datetime(C.ELECTION_RESULT_DAYS)).astype(int)
    is_m = trading.isin(list(monthly)).astype(int)
    is_e = trading.isin(list(events)).astype(int)
    mpos = np.flatnonzero(is_m)
    idx = np.arange(len(cal))
    k = np.searchsorted(mpos, idx + 1)
    c["days_to_monthly_expiry"] = np.where(k < len(mpos), mpos[np.minimum(k, len(mpos) - 1)] - idx, np.nan)
    c["monthly_expiry_next5"] = [is_m[i + 1:i + 6].max() for i in idx]
    c["event_next5"] = [is_e[i + 1:i + 6].max() for i in idx]
    return c.drop(columns=["next_trading_date", "pre_holiday"])


def build_panel(cal, stocks, market, glob):
    """Returns (model_panel, feature_sets)."""
    cal_dates = pd.DatetimeIndex(cal["date"])
    next_date = cal.set_index("date")["next_trading_date"]
    sv = add_stock_variance(stocks)
    panel = add_targets(to_calendar_panel(sv, cal_dates), next_date)
    sf = make_stock_features(panel)
    mf = make_market_features(market, sf)
    secf = make_sector_features(market)
    gf = make_global_features(glob)
    cf = make_calendar_features(cal)
    mp = (panel[["date", "ticker", "symbol", "sector", "has_bar", "var_day", "var_gk", "var_on", "adj_close", "ret",
                 "var_h1", "var_h5", "y_h1", "y_h5", "ret_fwd_h1", "ret_fwd_h5", "target_date_h1"]]
          .merge(sf.drop(columns=["ret"]), on=["date", "ticker"], how="left")
          .merge(mf, on="date", how="left")
          .merge(secf, on=["date", "sector"], how="left")
          .merge(gf, on="date", how="left")
          .merge(cf, on="date", how="left"))
    mp["ticker_id"] = mp["ticker"].map({t: i for i, t in enumerate(sorted(C.STOCKS))})
    mp["sector_id"] = mp["sector"].map({s: i for i, s in enumerate(sorted(set(C.PORTFOLIO.values())))})
    mp["warmup"] = mp.groupby("ticker").cumcount() < C.WARMUP_DAYS
    mp = mp.sort_values(["date", "ticker"]).reset_index(drop=True)

    stock_x = [c for c in sf.columns if c not in ("date", "ticker")]
    market_x = [c for c in mf.columns if c != "date"]
    sector_x = [c for c in ["sector_lv_w", "sector_ret_5"] if c in mp.columns and mp[c].notna().any()]
    global_x = [c for c in gf.columns if c != "date"]
    cal_x = [c for c in cf.columns if c != "date"]
    gbm = [c for c in stock_x + market_x + sector_x + global_x + cal_x + ["ticker_id", "sector_id"] if c != "ret"] + ["ret"]
    sets = {"HAR": ["lv_d", "lv_w", "lv_m"],
            "HARX": [c for c in ["lv_d", "lv_w", "lv_m", "neg_ret", "ivix_lvol", "sp500_abs_ret", "days_to_next"] if c in mp.columns],
            "GBM": gbm}
    returns_wide = mp.pivot(index="date", columns="symbol", values="ret")
    return mp, sets, returns_wide
