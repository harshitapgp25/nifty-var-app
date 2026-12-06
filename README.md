# NIFTY 50 volatility forecast and VaR: live web app

A morning risk report for an equal-weighted ₹10 crore portfolio of 20 NIFTY 50 stocks. Every weekday before the
NSE opens, a scheduled job downloads fresh data from yfinance, retrains the models and publishes:

* the forecast volatility of each stock and of the portfolio for the next trading day and the next week
* the daily loss limit (99% and 95% VaR), capital to hold, its carrying cost and the position size within a risk budget
* the out-of-sample track record over the last year: each morning's limit against the P&L that followed

Models (same specifications as the research notebook): Naive, HAR, GJR-GARCH, HAR-X, LightGBM and an
inverse-error-weighted ensemble. HAR-X is the recommended model.

## How it runs

```
GitHub Actions, weekdays 07:30 IST
  └─ python -m pipeline.run_daily
       1. download 2015 → today from yfinance, drop bars whose session is not finished
       2. clean (bad ticks, holiday placeholder bars, wrong highs/lows), build the NSE calendar
       3. targets and features (overnight gap² + Garman-Klass variance; HAR terms, India VIX, global, calendar)
       4. one-year rolling backtest with monthly refits (out of sample; calibrates and scores the models)
       5. final models on all data → next-day and next-week forecasts → portfolio VaR, capital, memo
       6. writes app_data/ and commits it
Streamlit Cloud
  └─ app.py reads app_data/ (and research/ if present); "Run the models now" reruns the pipeline on demand
```

A full run takes about 1 to 3 minutes. The first run also tunes LightGBM on the 2019 validation year and saves the
settings to `app_data/lgbm_params.json` (delete that file, or run `python -m pipeline.run_daily --retune`, to retune).

## Folder layout

| Path | What it is |
|---|---|
| `app.py` | the Streamlit app |
| `pipeline/config.py` | portfolio, tickers, thresholds, model and risk settings |
| `pipeline/data.py` | yfinance download and cleaning (notebook Blocks 2 to 11) |
| `pipeline/features.py` | targets and features (Blocks 20 to 27) |
| `pipeline/models.py` | models, rolling backtest, final forecast (Blocks 38 to 47, 53) |
| `pipeline/risk.py` | portfolio VaR, Basel multiplier, morning memo (Blocks 54 and 55) |
| `pipeline/run_daily.py` | runs everything; the daily job calls this |
| `app_data/` | outputs written by the daily job (do not edit) |
| `research/` | optional: CSVs from the notebook's `data/models` folder, shown in the "Model comparison" tab |
| `.github/workflows/daily.yml` | the weekday schedule |

## Deploy (about 15 minutes, once)

**1. Put the code on GitHub**

Create a new repository on github.com (for example `nifty-var-app`), then from this folder:

```bash
git init
git add .
git commit -m "NIFTY 50 VaR app"
git branch -M main
git remote add origin https://github.com/<your-username>/nifty-var-app.git
git push -u origin main
```

(Uploading through the GitHub website also works, but make sure the hidden `.github` and `.streamlit` folders are included.)

**2. Let the daily job save its results**

Repository → Settings → Actions → General → Workflow permissions → **Read and write permissions** → Save.

**3. Run the job once by hand**

Repository → Actions → **Daily forecast** → **Run workflow**. Wait for the green tick (about 3 to 5 minutes the first
time). It commits the first forecast into `app_data/`. After that it runs by itself at 07:30 IST every weekday.

**4. Add the research results (optional, recommended)**

Copy these files from the notebook's `data/models` folder into `research/` and push them:
`model_leaderboard.csv`, `risk_scorecard_rupees.csv`, `risk_scorecard_sensitivity.csv`, `position_sizing.csv`,
`six_month_rolling_summary.csv`, `diebold_mariano.csv`.

**5. Publish the app**

Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub → **Create app** → choose the repository,
branch `main`, main file `app.py` → **Deploy**. You get a public link (you can pick the sub-domain). Each daily commit
updates the app automatically.

## Run it on your own computer

```bash
pip install -r requirements.txt
python -m pipeline.run_daily      # creates app_data/
streamlit run app.py
```

## Notes

* **If a daily run fails** (Yahoo sometimes rate-limits shared servers), the app keeps showing the last forecast. Rerun
  it from the Actions tab or press "Run the models now" in the app. Results from that button live only until the app
  restarts; the scheduled job is what saves them.
* **Holidays after the last data date** are not known from the data. Add upcoming NSE holidays to
  `NSE_HOLIDAYS_AHEAD` in `pipeline/config.py` so the report names the right session.
* **GitHub pauses scheduled jobs** in repositories with no activity for 60 days; the daily commit keeps it active.
* The LSTM from the research notebook is not part of the live app: it did not beat HAR in the 2020 to 2026 tests, and
  PyTorch is too heavy for free hosting.
