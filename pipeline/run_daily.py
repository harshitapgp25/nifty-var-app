"""Daily run: download -> clean -> features -> rolling backtest -> final models -> forecasts, VaR and memo.

    python -m pipeline.run_daily              # normal daily run (used by GitHub Actions)
    python -m pipeline.run_daily --retune     # re-tune LightGBM on the 2019 validation year
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import features as F
from . import models as M
from . import risk as R


def run(now=None, fetch=None, out_dir=None, retune=False, log=print):
    t0 = time.time()
    now = now if now is not None else pd.Timestamp.now(tz=C.TIMEZONE).tz_localize(None)
    out = out_dir or C.APP_DATA
    out.mkdir(parents=True, exist_ok=True)

    # 1. Data
    raw, failed = D.fetch_all(now, fetch or D._yf_download, log)
    cal, stocks, market, glob, quality = D.clean_all(raw)
    log(f"Data to {cal['date'].max().date()} | {len(stocks):,} stock-days | {time.time() - t0:.0f}s")

    # 2. Features and targets
    panel, sets, returns_wide = F.build_panel(cal, stocks, market, glob)
    data = panel[~panel["warmup"] & panel["has_bar"]].copy()
    all_dates = pd.DatetimeIndex(sorted(panel.loc[panel["y_h1"].notna(), "date"].unique()))
    returns_pct = panel[panel["ret"].notna()].pivot(index="date", columns="ticker", values="ret") * 100
    live_date = panel["date"].max()
    live = panel[(panel["date"] == live_date) & panel["has_bar"]].copy()
    next_day = live["target_date_h1"].iloc[0]
    log(f"Features: {len(sets['GBM'])} | modelling rows: {len(data):,} | {time.time() - t0:.0f}s")

    # 3. Models: rolling one-year backtest (out of sample), then final models on all data
    ctx = {"lgb": M.load_or_tune_lgb(data, sets, all_dates, out / "lgbm_params.json", retune, log)}
    fc = M.add_truth_and_variance(M.rolling_backtest(data, sets, returns_pct, all_dates, ctx, log), data)
    live_fc, weights = M.final_forecast(data, live, sets, returns_pct, fc, ctx)
    log(f"Models done | {time.time() - t0:.0f}s")

    # 4. Risk: track record, summary, memo
    port = R.portfolio_returns(data)
    eval_start = all_dates[-C.EVAL_DAYS]
    fc_eval = fc[fc["date"] >= eval_start]
    track = R.track_record(fc_eval, returns_wide, port)
    summary = R.summarise(fc_eval, track)
    ivix = panel.groupby("date")["ivix_lvol"].first()
    memo, live_port = R.memo(live_fc, returns_wide, live_date, track, ivix)

    # 5. Outputs for the app
    live_fc["symbol"] = live_fc["ticker"].str.replace(".NS", "", regex=False)
    live_fc["sector"] = live_fc["ticker"].map(C.PORTFOLIO)
    live_fc["vol_pct"] = live_fc["sigma_hat"] * 100
    live_fc["VaR99_position_lakh"] = (R.Z[0.99] * live_fc["sigma_hat"] * np.sqrt(live_fc["h"])
                                      * C.PORTFOLIO_NOTIONAL_INR / len(C.STOCKS) / 1e5)
    latest = live.set_index("ticker")[["lv_d", "lv_m"]]
    live_fc["today_vol_pct"] = live_fc["ticker"].map(np.exp(latest["lv_d"]) * 100)
    live_fc["month_avg_vol_pct"] = live_fc["ticker"].map(np.exp(latest["lv_m"]) * 100)
    live_fc.drop(columns=["y_hat", "s2", "var_hat"]).to_csv(out / "live_stock_forecasts.csv", index=False)
    live_port.to_csv(out / "live_portfolio.csv", index=False)
    track.to_parquet(out / "track_portfolio.parquet", index=False)
    stock_track = fc_eval[fc_eval["h"] == 1][["date", "ticker", "model", "sigma_hat", "var_true"]].copy()
    stock_track["forecast_vol_pct"] = stock_track["sigma_hat"] * 100
    stock_track["realised_vol_pct"] = np.sqrt(stock_track["var_true"]) * 100
    stock_track.drop(columns=["sigma_hat", "var_true"]).round(4).to_parquet(out / "track_stock.parquet", index=False)
    summary.to_csv(out / "track_summary.csv", index=False)
    quality.to_csv(out / "data_quality.csv", index=False)
    ctx_imp = pd.DataFrame([{"h": h, "feature": f, "gain": g} for h, d in ctx.get("importance", {}).items() for f, g in d.items()])
    if len(ctx_imp):
        ctx_imp["gain_share_pct"] = ctx_imp.groupby("h")["gain"].transform(lambda x: x / x.sum() * 100)
        ctx_imp.to_csv(out / "lightgbm_importance.csv", index=False)
    mk = market[["date", "nifty50_close", "indiavix_close"]].merge(port["port_ret"].reset_index(), on="date", how="left")
    mk[mk["date"] >= live_date - pd.Timedelta(days=3 * 365)].to_csv(out / "market_context.csv", index=False)

    # Forecast log: one row per day, model and horizon (the live track record from go-live onwards)
    log_path = out / "forecast_log.csv"
    new = live_port.assign(forecast_made=str(live_date.date()), forecast_for=str(next_day.date()))
    old = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
    flog = pd.concat([old, new], ignore_index=True).drop_duplicates(["forecast_made", "model"], keep="last")
    pnl1 = (port["r1"] * C.PORTFOLIO_NOTIONAL_INR / 1e5)
    flog["actual_pnl_lakh"] = pd.to_datetime(flog["forecast_made"]).map(pnl1)
    flog["breach99"] = np.where(flog["actual_pnl_lakh"].notna(), flog["actual_pnl_lakh"] < -flog["VaR99_1d_lakh"], np.nan)
    flog.to_csv(log_path, index=False)

    week = pd.bdate_range(next_day, periods=5)
    meta = {"run_time_ist": str(now.replace(microsecond=0)), "data_to": str(live_date.date()),
            "forecast_for": str(next_day.date()), "week": [str(week[0].date()), str(week[-1].date())],
            "notional_inr": C.PORTFOLIO_NOTIONAL_INR, "risk_budget_99_inr": C.RISK_BUDGET_99,
            "cost_of_capital": C.COST_OF_CAPITAL, "recommended_model": C.RECOMMENDED_MODEL,
            "memo": {k: (round(v, 4) if isinstance(v, (float, np.floating)) else v) for k, v in memo.items()},
            "ensemble_weights": {str(h): w for h, w in weights.items()},
            "harx_coefficients": {str(h): v for h, v in ctx.get("harx_coefs", {}).items()},
            "lightgbm": ctx["lgb"], "failed_optional_tickers": [t for f in failed.values() for t in f],
            "eval_window": [str(eval_start.date()), str(all_dates[-1].date())],
            "n_features": len(sets["GBM"]), "runtime_seconds": round(time.time() - t0)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    log(f"Done in {time.time() - t0:.0f}s. Forecast for {next_day.date()}: {C.RECOMMENDED_MODEL} 99% VaR "
        f"Rs {memo['VaR99_1d_lakh']:.1f} lakh")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retune", action="store_true")
    run(retune=ap.parse_args().retune)
