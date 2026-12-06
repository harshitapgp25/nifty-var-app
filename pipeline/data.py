"""Download from yfinance and clean (notebook Blocks 2, 3 and 6 to 11)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import config as C

RENAME = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Adj Close": "adj_close",
          "Volume": "volume", "Dividends": "dividends", "Stock Splits": "splits"}
RAW_COLUMNS = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "dividends", "splits"]
P = C.PRICE_COLS


# ---------------------------------------------------------------- download
def _yf_download(**kw):
    import yfinance as yf
    C.CACHE.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(C.CACHE))
    return yf.download(**kw)


def split_by_ticker(df, tickers):
    out = {}
    if df is None or df.empty:
        return out
    if isinstance(df.columns, pd.MultiIndex):
        level = 0 if set(df.columns.get_level_values(0)) & set(tickers) else 1
        available = set(df.columns.get_level_values(level))
        for t in tickers:
            if t in available:
                out[t] = df.xs(t, axis=1, level=level)
    elif len(tickers) == 1:
        out[tickers[0]] = df
    clean = {}
    for t, sub in out.items():
        sub = sub.rename(columns=RENAME)
        sub = sub[[c for c in RENAME.values() if c in sub.columns]].copy()
        idx = pd.DatetimeIndex(pd.to_datetime(sub.index))
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        sub.index = idx.normalize()
        sub = sub.dropna(how="all", subset=[c for c in P if c in sub.columns])
        if not sub.empty:
            clean[t] = sub
    return clean


def download_daily(tickers, start, end, fetch=_yf_download, log=print):
    frames = {}
    for i in range(0, len(tickers), C.CHUNK_SIZE):
        pending = list(tickers[i:i + C.CHUNK_SIZE])
        for attempt in range(1, C.MAX_RETRIES + 1):
            try:
                df = fetch(tickers=pending, start=start, end=end, interval="1d", auto_adjust=False, actions=True,
                           group_by="ticker", threads=True, progress=False, timeout=30, multi_level_index=True)
                got = split_by_ticker(df, pending)
            except Exception as exc:
                log(f"  download attempt {attempt} failed: {exc}")
                got = {}
            frames.update(got)
            pending = [t for t in pending if t not in got]
            if not pending:
                break
            time.sleep(C.BACKOFF_SECONDS * 2 ** (attempt - 1))
    failed = [t for t in tickers if t not in frames]
    parts = []
    for t, f in frames.items():
        f = f.copy()
        for c in ["adj_close", "volume", "dividends", "splits"]:
            if c not in f.columns:
                f[c] = np.nan if c == "adj_close" else 0.0
        f["ticker"] = t
        f.index.name = "date"
        parts.append(f.reset_index())
    long = pd.concat(parts, ignore_index=True)[RAW_COLUMNS] if parts else pd.DataFrame(columns=RAW_COLUMNS)
    long["date"] = pd.to_datetime(long["date"]).astype("datetime64[ns]")
    num = [c for c in RAW_COLUMNS if c not in ("date", "ticker")]
    long[num] = long[num].apply(pd.to_numeric, errors="coerce")
    return long.sort_values(["ticker", "date"]).reset_index(drop=True), failed


def drop_unfinished_bars(df, now):
    """Indian bars are final after 16:00 IST on their date; global bars after 06:00 IST the next day."""
    if df.empty:
        return df
    is_global = df["ticker"].isin(C.GLOBAL)
    final_after = df["date"] + pd.Timedelta(hours=16)
    final_after[is_global] = df.loc[is_global, "date"] + pd.Timedelta(days=1, hours=6)
    return df[final_after <= now].reset_index(drop=True)


def fetch_all(now, fetch=_yf_download, log=print):
    end = (now + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw, failed = {}, {}
    for group, tickers in C.GROUPS.items():
        log(f"Downloading {group} ({len(tickers)} tickers)")
        df, f = download_daily(tickers, C.START_DATE, end, fetch, log)
        raw[group] = drop_unfinished_bars(df, now)
        failed[group] = f
    required = [t for f in failed.values() for t in f if t not in C.OPTIONAL_TICKERS]
    if required:
        raise RuntimeError(f"Required tickers returned no data: {required}")
    return raw, failed


# ---------------------------------------------------------------- cleaning
def _valid_bar(df):
    ok = df[P].notna().all(axis=1) & (df[P] > 0).all(axis=1)
    flat = (df["open"] == df["high"]) & (df["high"] == df["low"]) & (df["low"] == df["close"])
    return ok & ~(flat & (df["volume"].fillna(0) == 0))


def build_calendar(raw_stocks, raw_market):
    valid = raw_stocks.loc[_valid_bar(raw_stocks), ["date", "ticker"]].drop_duplicates()
    first = valid.groupby("ticker")["date"].min()
    n_traded = valid.groupby("date")["ticker"].nunique()
    n_listed = pd.Series([(first <= d).sum() for d in n_traded.index], index=n_traded.index)
    stock_days = set(n_traded[(n_traded / n_listed) >= C.CALENDAR_MIN_SHARE].index)
    nifty = raw_market[raw_market["ticker"] == "^NSEI"]
    genuine = nifty[P].notna().all(axis=1) & (nifty["high"] > nifty["low"]) & (nifty["low"] > 0)
    index_days = {d for d in nifty.loc[genuine, "date"] if min(stock_days) <= d <= max(stock_days) and d.dayofweek < 5}
    cal = pd.DataFrame({"date": sorted(stock_days | index_days)})
    cal["date"] = cal["date"].astype("datetime64[ns]")
    cal["dow"] = cal["date"].dt.dayofweek
    cal["prev_trading_date"] = cal["date"].shift(1)
    cal["next_trading_date"] = cal["date"].shift(-1)
    holidays = pd.to_datetime(C.NSE_HOLIDAYS_AHEAD)
    nxt = cal["date"].iloc[-1] + pd.offsets.BDay(1)
    while nxt in set(holidays):
        nxt += pd.offsets.BDay(1)
    cal.loc[cal.index[-1], "next_trading_date"] = nxt
    cal["days_to_next"] = (cal["next_trading_date"] - cal["date"]).dt.days
    cal["pre_holiday"] = cal["next_trading_date"] > cal["date"] + pd.offsets.BDay(1)
    return cal


def _add_returns(g, prev_day):
    g = g.sort_values("date").copy()
    pc = g["adj_close"].shift(1)
    g["ret"] = np.log(g["adj_close"] / pc)
    g["gap_ret"] = np.log(g["adj_open"] / pc)
    g["log_range"] = np.log(g["high"] / g["low"])
    g["f_ret_spans_gap"] = g["date"].shift(1).ne(g["date"].map(prev_day)) & pc.notna()
    return g


def _run_length(s, n=5):
    return s.groupby(s.ne(s.shift()).cumsum()).transform("size") >= n


def clean_stocks(raw, cal):
    days = set(cal["date"])
    prev_day = cal.set_index("date")["prev_trading_date"]
    qc, parts = {}, []
    for t, g in raw.groupby("ticker"):
        q = {"rows_raw": len(g)}
        g = g.sort_values("date").drop_duplicates("date", keep="last")
        g = g[g["date"].isin(days)]
        g = g[g[P].notna().all(axis=1) & (g[P] > 0).all(axis=1)]
        flat = (g["open"] == g["high"]) & (g["high"] == g["low"]) & (g["low"] == g["close"])
        g = g[~(flat & (g["volume"].fillna(0) == 0))].copy()
        no_adj = g["adj_close"].isna() | (g["adj_close"] <= 0)
        g.loc[no_adj, "adj_close"] = g.loc[no_adj, "close"]
        g["high"], g["low"] = g[P].max(axis=1), g[P].min(axis=1)
        g["adj_factor"] = g["adj_close"] / g["close"]
        for c in ["open", "high", "low"]:
            g[f"adj_{c}"] = g[c] * g["adj_factor"]
        g[["volume", "dividends", "splits"]] = g[["volume", "dividends", "splits"]].fillna(0)
        qc[t] = q
        parts.append(_add_returns(g, prev_day))
    s = pd.concat(parts, ignore_index=True)
    # bad ticks
    s["mkt_ret"] = s["date"].map(s.groupby("date")["ret"].median())
    s = s.sort_values(["ticker", "date"])
    nxt = s.groupby("ticker")["ret"].shift(-1)
    bad = ((s["ret"].abs() > C.SPIKE_RET) & ((s["ret"] + nxt).abs() < C.SPIKE_REVERT)
           & (np.sign(s["ret"]) != np.sign(nxt)) & (s["mkt_ret"].abs() < C.SPIKE_MARKET_MAX))
    for t in qc:
        qc[t]["bad_ticks"] = int(bad[s["ticker"] == t].sum())
    s = s.loc[~bad].drop(columns="mkt_ret")
    s = pd.concat([_add_returns(g, prev_day) for _, g in s.groupby("ticker")], ignore_index=True)
    # bad high/low prints
    s = s.sort_values(["ticker", "date"]).reset_index(drop=True)
    own = s.groupby("ticker")["log_range"].transform(lambda x: x.rolling(22, min_periods=10).median().shift(1))
    xsec = s.groupby("date")["log_range"].transform("median")
    up = np.log(s["high"] / s[["open", "close"]].max(axis=1))
    lo = np.log(s[["open", "close"]].min(axis=1) / s["low"])
    share = np.maximum(up, lo) / s["log_range"].replace(0, np.nan)
    br = ((s["log_range"] > C.RANGE_MIN) & (s["log_range"] > C.RANGE_MULT * own)
          & (s["log_range"] > C.RANGE_XSEC_MULT * xsec) & (share > C.RANGE_WICK_SHARE))
    cap = np.exp(C.RANGE_MULT * own[br] / 2)
    s.loc[br, "high"] = np.minimum(s.loc[br, "high"], s.loc[br, ["open", "close"]].max(axis=1) * cap)
    s.loc[br, "low"] = np.maximum(s.loc[br, "low"], s.loc[br, ["open", "close"]].min(axis=1) / cap)
    for c in ["high", "low"]:
        s.loc[br, f"adj_{c}"] = s.loc[br, c] * s.loc[br, "adj_factor"]
    s["log_range"] = np.log(s["high"] / s["low"])
    for t, g in s.groupby("ticker"):
        qc[t].update(range_capped=int(br[g.index].sum()), rows_clean=len(g), last_date=str(g["date"].max().date()))
    s["symbol"] = s["ticker"].str.replace(".NS", "", regex=False)
    s["sector"] = s["ticker"].map(C.PORTFOLIO)
    return s.sort_values(["date", "ticker"]).reset_index(drop=True), qc


def _hampel_reversal(close):
    r = np.log(close).diff()
    med = r.rolling(C.HAMPEL_WINDOW, min_periods=5).median()
    mad = (r - med).abs().rolling(C.HAMPEL_WINDOW, min_periods=5).median() * 1.4826
    return (((r - med).abs() > C.HAMPEL_NSIGMA * mad.clip(lower=1e-4)) & ((r + r.shift(-1)).abs() < 0.5 * r.abs())).fillna(False)


def clean_india_market(raw, cal):
    days = set(cal["date"])
    out, qc = cal[["date"]].copy(), {}
    for t, g in raw.groupby("ticker"):
        g = g.sort_values("date").drop_duplicates("date", keep="last")
        g = g[g["date"].isin(days) & g["close"].notna() & (g["close"] > 0)].copy()
        full = g[P].notna().all(axis=1) & (g[P] > 0).all(axis=1)
        g.loc[~full, ["open", "high", "low"]] = np.nan
        g.loc[full, "high"] = g.loc[full, P].max(axis=1)
        g.loc[full, "low"] = g.loc[full, P].min(axis=1)
        spikes = _hampel_reversal(g["close"].reset_index(drop=True)).values
        g = g[~spikes]
        name = C.series_name(t)
        cols = {c: f"{name}_{c}" for c in P + ["volume"]}
        out = out.merge(g[["date"] + list(cols)].rename(columns=cols), on="date", how="left")
        qc[t] = {"rows_clean": len(g), "last_date": str(g["date"].max().date()) if len(g) else None}
    return out, qc


def clean_global(raw, cal):
    out, qc = cal[["date"]].copy(), {}
    for t, g in raw.groupby("ticker"):
        name = C.series_name(t)
        g = g.sort_values("date").drop_duplicates("date", keep="last")
        g = g[g["date"].dt.dayofweek < 5]
        lo, hi = C.GLOBAL_BOUNDS.get(name, (0, np.inf))
        g = g[g["close"].notna() & (g["close"] > lo) & (g["close"] < hi)].reset_index(drop=True)
        g = g[~_hampel_reversal(g["close"])]
        src = g[["date", "close"]].rename(columns={"date": f"{name}_asof", "close": f"{name}_close"})
        out = pd.merge_asof(out.sort_values("date"), src.sort_values(f"{name}_asof"), left_on="date",
                            right_on=f"{name}_asof", direction="backward",
                            tolerance=pd.Timedelta(days=C.GLOBAL_MAX_STALENESS_DAYS))
        qc[t] = {"rows_clean": len(g), "last_date": str(g["date"].max().date()) if len(g) else None}
    return out.reset_index(drop=True), qc


def clean_all(raw):
    cal = build_calendar(raw["stocks"], raw["india_market"])
    stocks, q1 = clean_stocks(raw["stocks"], cal)
    market, q2 = clean_india_market(raw["india_market"], cal)
    glob, q3 = clean_global(raw["global"], cal)
    quality = pd.DataFrame([{"ticker": t, "series": C.series_name(t), **v} for t, v in {**q1, **q2, **q3}.items()])
    return cal, stocks, market, glob, quality
