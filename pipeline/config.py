"""Settings for the daily pipeline and the web app (same values as Block 1 of the research notebook)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_DATA = ROOT / "app_data"          # outputs read by the web app (committed by the daily job)
RESEARCH = ROOT / "research"          # CSVs copied from the notebook's data/models folder
CACHE = ROOT / ".cache"               # yfinance cache (not committed)

TIMEZONE = "Asia/Kolkata"
START_DATE = "2015-01-01"
TRAIN_END = "2019-12-31"              # used for the variance floor and the LightGBM tuning split
HORIZONS = [1, 5]

PORTFOLIO = {
    "HDFCBANK.NS": "Financials", "ICICIBANK.NS": "Financials", "SBIN.NS": "Financials",
    "KOTAKBANK.NS": "Financials", "AXISBANK.NS": "Financials", "BAJFINANCE.NS": "Financials",
    "TCS.NS": "IT", "INFY.NS": "IT", "HCLTECH.NS": "IT",
    "RELIANCE.NS": "Energy", "ONGC.NS": "Energy", "NTPC.NS": "Energy",
    "HINDUNILVR.NS": "FMCG", "ITC.NS": "FMCG",
    "MARUTI.NS": "Auto", "M&M.NS": "Auto",
    "BHARTIARTL.NS": "Telecom_Infra", "LT.NS": "Telecom_Infra",
    "SUNPHARMA.NS": "Pharma",
    "TATASTEEL.NS": "Metals",
}
STOCKS = list(PORTFOLIO)
INDIA_MARKET = {"^NSEI": "nifty50", "^INDIAVIX": "indiavix"}
SECTOR_INDICES = {
    "^NSEBANK": "sector_financials", "^CNXIT": "sector_it", "^CNXENERGY": "sector_energy",
    "^CNXFMCG": "sector_fmcg", "^CNXAUTO": "sector_auto", "^CNXINFRA": "sector_telecom_infra",
    "^CNXPHARMA": "sector_pharma", "^CNXMETAL": "sector_metals",
}
GLOBAL = {"^GSPC": "sp500", "^VIX": "usvix", "INR=X": "usdinr", "BZ=F": "brent",
          "^TNX": "us10y", "DX-Y.NYB": "dxy", "GC=F": "gold"}
OPTIONAL_TICKERS = set(SECTOR_INDICES) | {"^TNX", "DX-Y.NYB", "GC=F"}
GLOBAL_BOUNDS = {"sp500": (500, 20000), "usvix": (5, 100), "usdinr": (40, 150), "brent": (5, 300),
                 "us10y": (0, 20), "dxy": (50, 200), "gold": (500, 10000)}
GROUPS = {"stocks": STOCKS, "india_market": list(INDIA_MARKET) + list(SECTOR_INDICES), "global": list(GLOBAL)}

# Known NSE trading holidays after the data ends (used only to name the next session). Add new ones as NSE publishes them.
NSE_HOLIDAYS_AHEAD = ["2026-12-25"]

# Download
CHUNK_SIZE, MAX_RETRIES, BACKOFF_SECONDS = 10, 4, 5

# Cleaning (same thresholds as the notebook)
CALENDAR_MIN_SHARE = 0.5
SPIKE_RET, SPIKE_REVERT, SPIKE_MARKET_MAX = 0.15, 0.03, 0.05
RANGE_MULT, RANGE_MIN, RANGE_XSEC_MULT, RANGE_WICK_SHARE = 10, 0.15, 4, 0.75
HAMPEL_WINDOW, HAMPEL_NSIGMA = 21, 8
GLOBAL_MAX_STALENESS_DAYS = 7
PRICE_COLS = ["open", "high", "low", "close"]

# Events known in advance
BUDGET_DAYS = ["2015-02-28", "2016-02-29", "2017-02-01", "2018-02-01", "2019-02-01", "2019-07-05",
               "2020-02-01", "2021-02-01", "2022-02-01", "2023-02-01", "2024-02-01", "2024-07-23",
               "2025-02-01", "2026-02-01"]
ELECTION_RESULT_DAYS = ["2019-05-23", "2024-06-04"]
EXPIRY_SWITCH_DATE = "2025-09-01"
WEEKLY_EXPIRY_START = "2016-06-01"
WARMUP_DAYS = 63

# Models
MODELS = ["Naive", "HAR", "GARCH", "HARX", "LightGBM", "Ensemble"]
ENSEMBLE_MEMBERS = ["HAR", "GARCH", "LightGBM"]
RECOMMENDED_MODEL = "HARX"            # most accurate in the research notebook and most stable in stress
EVAL_DAYS = 250                       # rolling track record: last year, out of sample
WARMUP_EVAL_DAYS = 63                 # extra quarter before it, used only to calibrate the first month
REFIT_EVERY = 21                      # refit monthly inside the rolling track record
LGB_BASE = dict(objective="regression", learning_rate=0.03, feature_fraction=0.7, bagging_fraction=0.8,
                bagging_freq=1, verbose=-1, seed=42, n_jobs=-1)
LGB_GRID = [(15, 50, 0.0), (15, 50, 5.0), (31, 50, 5.0), (31, 200, 5.0), (63, 200, 5.0)]

# Risk
PORTFOLIO_NOTIONAL_INR = 10_00_00_000
CORR_WINDOW = 126
COST_OF_CAPITAL = 0.12
RISK_BUDGET_99 = 20_00_000
BASEL_MULTIPLIER = {0: 3.0, 1: 3.0, 2: 3.0, 3: 3.0, 4: 3.0, 5: 3.4, 6: 3.5, 7: 3.65, 8: 3.75, 9: 3.85}   # 10+ -> 4.0
SWITCH_PCTL = 0.80


def series_name(ticker: str) -> str:
    return {**INDIA_MARKET, **SECTOR_INDICES, **GLOBAL}.get(ticker, ticker.replace(".NS", ""))
