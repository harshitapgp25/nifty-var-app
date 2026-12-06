"""Forecasting models (notebook Blocks 38 to 47): Naive, HAR, GJR-GARCH, HAR-X, LightGBM and the ensemble.
Each model forecasts y = log daily volatility for the next day (h=1) and the next five days (h=5)."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from . import config as C

warnings.filterwarnings("ignore")


def _ols(X, y):
    X1 = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return beta


def _ols_pred(beta, X):
    return beta[0] + np.asarray(X) @ beta[1:]


def naive(train, test, h, sets, ctx):
    return (test["lv_d"] if h == 1 else test["lv_w"]).to_numpy()


def har(train, test, h, sets, ctx):
    X, y = sets["HAR"], f"y_h{h}"
    out = pd.Series(np.nan, index=test.index)
    for t, te in test.groupby("ticker"):
        tr = train[train["ticker"] == t].dropna(subset=X)
        if len(tr) < 100:
            continue
        out[te.index] = _ols_pred(_ols(tr[X].to_numpy(), tr[y].to_numpy()), te[X].to_numpy())
    return out.to_numpy()


def harx(train, test, h, sets, ctx):
    X, y = sets["HARX"], f"y_h{h}"
    tr = train.dropna(subset=sets["HAR"])
    means = tr[X].mean()
    beta = _ols(tr[X].fillna(means).to_numpy(), tr[y].to_numpy())
    ctx.setdefault("harx_coefs", {})[h] = dict(zip(["const"] + X, np.round(beta, 4).tolist()))
    return _ols_pred(beta, test[X].fillna(means).to_numpy())


def _lgb_dataset(df, h, X):
    import lightgbm as lgb
    cats = [c for c in ["ticker_id", "sector_id"] if c in X]
    return lgb.Dataset(df[X], df[f"y_h{h}"], categorical_feature=cats, free_raw_data=False)


def lightgbm(train, test, h, sets, ctx):
    import lightgbm as lgb
    p = ctx["lgb"][str(h)]
    booster = lgb.train(p["params"], _lgb_dataset(train, h, sets["GBM"]), num_boost_round=p["rounds"])
    if ctx.get("keep_importance"):
        ctx.setdefault("importance", {})[h] = dict(zip(sets["GBM"], booster.feature_importance("gain").tolist()))
    return booster.predict(test[sets["GBM"]])


def tune_lightgbm(data, sets, all_dates, log=print):
    """Small grid on the 2019 validation year (as Block 42); the result is cached in app_data."""
    import lightgbm as lgb
    valid_dates = all_dates[(all_dates > pd.Timestamp(C.TRAIN_END) - pd.Timedelta(days=365)) & (all_dates <= C.TRAIN_END)]
    best = {}
    for h in C.HORIZONS:
        y = f"y_h{h}"
        start_i = all_dates.get_loc(valid_dates[0])
        tr = data[(data["date"] <= all_dates[start_i - 1 - h]) & data[y].notna()]
        va = data[data["date"].isin(valid_dates) & data[y].notna()]
        dtr = _lgb_dataset(tr, h, sets["GBM"])
        dva = lgb.Dataset(va[sets["GBM"]], va[y], reference=dtr)
        results = []
        for leaves, min_leaf, l2 in C.LGB_GRID:
            params = {**C.LGB_BASE, "num_leaves": leaves, "min_data_in_leaf": min_leaf, "lambda_l2": l2}
            b = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            results.append((b.best_score["valid_0"]["l2"], params, max(int(b.best_iteration), 50)))
        score, params, rounds = min(results, key=lambda r: r[0])
        best[str(h)] = {"params": params, "rounds": rounds, "valid_rmse": round(score ** 0.5, 4)}
        log(f"  LightGBM h={h}: leaves={params['num_leaves']}, min_leaf={params['min_data_in_leaf']}, "
            f"l2={params['lambda_l2']}, trees={rounds}")
    return best


def load_or_tune_lgb(data, sets, all_dates, path, retune=False, log=print):
    if path.exists() and not retune:
        return json.loads(path.read_text())
    log("Tuning LightGBM on the 2019 validation year")
    best = tune_lightgbm(data, sets, all_dates, log)
    path.write_text(json.dumps(best, indent=2))
    return best


def garch(returns_pct, tickers, train_end, forecast_dates, targets):
    """GJR-GARCH(1,1)-t per stock fitted on returns up to train_end; forecasts (h=1 and h=5) for forecast_dates,
    level-adjusted to the target scale with training data only (as Block 40)."""
    from arch import arch_model
    rows = []
    for t in tickers:
        r = returns_pct[t].dropna()
        last_obs = int(r.index.searchsorted(train_end, side="right"))
        if last_obs < 250:
            continue
        try:
            res = arch_model(r, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t").fit(
                last_obs=last_obs, disp="off", show_warning=False)
        except Exception:
            continue
        v_in = res.conditional_volatility ** 2 / 1e4
        ins = pd.DataFrame({"g1": 0.5 * np.log(v_in.shift(-1)),
                            "g5": 0.5 * np.log(pd.concat([v_in.shift(-k) for k in range(1, 6)], axis=1).mean(axis=1, skipna=False))})
        ins = ins.join(targets.loc[t], how="inner")
        ins = ins[ins.index <= train_end]
        adj = {1: (ins["y_h1"] - ins["g1"]).mean(), 5: (ins["y_h5"] - ins["g5"]).mean()}
        fd = [d for d in forecast_dates if d in r.index]
        if not fd:
            continue
        start = max(fd[0], r.index[last_obs - 1])
        var_fc = res.forecast(horizon=5, start=start, reindex=False, method="analytic").variance / 1e4
        var_fc = var_fc[var_fc.index.isin(fd)]
        rows.append(pd.DataFrame({"date": var_fc.index, "ticker": t,
                                  "g1": 0.5 * np.log(var_fc["h.1"]).values + adj[1],
                                  "g5": 0.5 * np.log(var_fc.mean(axis=1)).values + adj[5]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["date", "ticker", "g1", "g5"])


MODEL_FUNCS = {"Naive": naive, "HAR": har, "HARX": harx, "LightGBM": lightgbm}


def rolling_backtest(data, sets, returns_pct, all_dates, ctx, log=print):
    """Out-of-sample forecasts for the last EVAL_DAYS (+ warm-up) trading days, refitting every REFIT_EVERY days
    on the expanding window, with the last h days before each block left out of training."""
    targets = data.set_index(["ticker", "date"])[["y_h1", "y_h5"]]
    window = all_dates[-(C.EVAL_DAYS + C.WARMUP_EVAL_DAYS):]
    starts = list(window[::C.REFIT_EVERY])
    parts = []
    for k, start in enumerate(starts):
        end = starts[k + 1] - pd.Timedelta(days=1) if k + 1 < len(starts) else window[-1]
        i0 = all_dates.get_loc(start)
        fold_dates = all_dates[(all_dates >= start) & (all_dates <= end)]
        for h in C.HORIZONS:
            y = f"y_h{h}"
            train_end = all_dates[i0 - 1 - h]
            tr = data[(data["date"] <= train_end) & data[y].notna()]
            te = data[data["date"].isin(fold_dates) & data[y].notna()]
            for name, fn in MODEL_FUNCS.items():
                parts.append(pd.DataFrame({"date": te["date"].values, "ticker": te["ticker"].values, "fold": k,
                                           "h": h, "model": name, "y_hat": fn(tr, te, h, sets, ctx)}))
        g = garch(returns_pct, C.STOCKS, all_dates[i0 - 2], fold_dates, targets)
        for h in C.HORIZONS:
            parts.append(g.assign(fold=k, h=h, model="GARCH", y_hat=g[f"g{h}"])[["date", "ticker", "fold", "h", "model", "y_hat"]])
        log(f"  backtest fold {k + 1}/{len(starts)} ({start.date()} to {pd.Timestamp(end).date()})")
    fc = pd.concat(parts, ignore_index=True)
    return add_ensemble(fc, targets)


def ensemble_weights(past):
    """Inverse-MSE weights (Block 46) from out-of-sample rows with y_true."""
    mse = {m: ((past["y_true"] - past[m]) ** 2).mean() for m in C.ENSEMBLE_MEMBERS if m in past}
    w = pd.Series({m: 1 / v for m, v in mse.items() if v and np.isfinite(v)})
    return (w / w.sum()) if len(w) else pd.Series(1 / len(C.ENSEMBLE_MEMBERS), index=C.ENSEMBLE_MEMBERS)


def add_ensemble(fc, targets):
    truth = targets.reset_index()
    wide = fc.pivot_table(index=["date", "ticker", "fold", "h"], columns="model", values="y_hat").reset_index()
    wide = wide.merge(truth, on=["date", "ticker"], how="left")
    wide["y_true"] = np.where(wide["h"] == 1, wide["y_h1"], wide["y_h5"])
    rows = []
    for (k, h), cur in wide.groupby(["fold", "h"]):
        past = wide[(wide["h"] == h) & (wide["fold"] < k)]
        w = ensemble_weights(past) if len(past) else pd.Series(1 / 3, index=C.ENSEMBLE_MEMBERS)
        avail = cur[w.index].notna().mul(w, axis=1)
        y_hat = (cur[w.index].fillna(0) * avail).sum(axis=1) / avail.sum(axis=1)
        rows.append(pd.DataFrame({"date": cur["date"].values, "ticker": cur["ticker"].values, "fold": k,
                                  "h": h, "model": "Ensemble", "y_hat": y_hat.values}))
    return pd.concat([fc] + rows, ignore_index=True)


def add_truth_and_variance(fc, data):
    """Join realised values and convert log-vol forecasts to variance with the trailing error variance (Block 47)."""
    truth = data[["date", "ticker", "y_h1", "y_h5", "var_h1", "var_h5"]]
    fc = fc.merge(truth, on=["date", "ticker"], how="left")
    fc["y_true"] = np.where(fc["h"] == 1, fc["y_h1"], fc["y_h5"])
    fc["var_true"] = np.where(fc["h"] == 1, fc["var_h1"], fc["var_h5"])
    fc = fc.drop(columns=["y_h1", "y_h5", "var_h1", "var_h5"])
    fc["resid"] = fc["y_true"] - fc["y_hat"]
    s2 = []
    for (m, h), g in fc.groupby(["model", "h"]):
        for k in sorted(g["fold"].unique()):
            past = g[g["fold"] < k]["resid"]
            past = past.iloc[-C.EVAL_DAYS * 20:] if len(past) else g[g["fold"] == k]["resid"]
            s2.append({"model": m, "h": h, "fold": k, "s2": past.var()})
    fc = fc.merge(pd.DataFrame(s2), on=["model", "h", "fold"], how="left")
    fc["var_hat"] = np.exp(2 * fc["y_hat"] + 2 * fc["s2"])
    fc["sigma_hat"] = np.sqrt(fc["var_hat"])
    return fc


def final_forecast(data, live, sets, returns_pct, fc_bt, ctx):
    """Train every model on all rows whose target is known and forecast from the latest row (Block 53)."""
    targets = data.set_index(["ticker", "date"])[["y_h1", "y_h5"]]
    rows = []
    ctx["keep_importance"] = True
    for h in C.HORIZONS:
        tr = data[data[f"y_h{h}"].notna()]
        for name, fn in MODEL_FUNCS.items():
            rows.append(pd.DataFrame({"ticker": live["ticker"].values, "h": h, "model": name,
                                      "y_hat": fn(tr, live, h, sets, ctx)}))
    ctx["keep_importance"] = False
    live_date = live["date"].iloc[0]
    g = garch(returns_pct, list(live["ticker"]), live_date, [live_date], targets)
    for h in C.HORIZONS:
        rows.append(pd.DataFrame({"ticker": g["ticker"], "h": h, "model": "GARCH", "y_hat": g[f"g{h}"]}))
    lf = pd.concat(rows, ignore_index=True)
    weights = {}
    recent = fc_bt[fc_bt["date"] >= fc_bt["date"].max() - pd.Timedelta(days=370)]
    for h in C.HORIZONS:
        past = recent[recent["h"] == h].pivot_table(index=["date", "ticker"], columns="model", values="y_hat").join(
            recent[recent["h"] == h].groupby(["date", "ticker"])["y_true"].first())
        w = ensemble_weights(past.dropna(subset=["y_true"]))
        weights[h] = w.round(3).to_dict()
        p = lf[(lf["h"] == h) & lf["model"].isin(w.index)].pivot(index="ticker", columns="model", values="y_hat")
        rows.append(pd.DataFrame({"ticker": p.index, "h": h, "model": "Ensemble", "y_hat": (p[w.index] * w).sum(axis=1).values}))
    lf = pd.concat(rows, ignore_index=True)
    s2 = recent.groupby(["model", "h"])["resid"].var().rename("s2").reset_index()
    lf = lf.merge(s2, on=["model", "h"], how="left")
    lf["var_hat"] = np.exp(2 * lf["y_hat"] + 2 * lf["s2"])
    lf["sigma_hat"] = np.sqrt(lf["var_hat"])
    return lf, weights
