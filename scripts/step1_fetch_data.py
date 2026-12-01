import argparse
import time
from datetime import timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

# Paths & Config
UNIVERSE_CSV = Path("config/nifty100_list.csv")
RAW_DIR = Path("data/raw")
STOCKS_PARQUET = RAW_DIR / "nifty100_ohlcv.parquet"
BENCHMARK_PARQUET = RAW_DIR / "nifty_benchmark.parquet"

BENCHMARK_TICKER = "^NSEI"  # Nifty 50 benchmark (use "^CNX100" for Nifty 100 index)
OVERLAP_DAYS = 5
BATCH_SIZE = 25
ADJUSTMENT_TOLERANCE = 0.005  # 0.5% diff on overlap triggers single-stock full refresh


def load_symbols(csv_path: Path) -> list[str]:
    df = pd.read_csv(csv_path)
    symbols = df["Symbol"].dropna().astype(str).str.strip().unique().tolist()
    return sorted(symbols)


def fetch_batch_ohlcv(tickers: list[str], start: str | None = None) -> pd.DataFrame:
    """Download daily OHLCV for a batch of tickers and return a tidy long DataFrame."""
    dl_kwargs = {
        "tickers": tickers,
        "interval": "1d",
        "auto_adjust": True,
        "progress": False,
        "threads": True,
        "group_by": "ticker",
        "multi_level_index": True,
    }
    if start is not None:
        dl_kwargs["start"] = start
    else:
        dl_kwargs["period"] = "max"

    raw = yf.download(**dl_kwargs)
    if raw is None or raw.empty:
        return pd.DataFrame()

    frames = []
    available_tickers = raw.columns.get_level_values(0).unique()

    for ticker in available_tickers:
        sub = raw[ticker].copy()
        if sub.empty or "Close" not in sub.columns:
            continue

        sub = sub.dropna(subset=["Close"])
        if sub.empty:
            continue

        sub = sub.reset_index()
        date_col = "Date" if "Date" in sub.columns else sub.columns[0]
        sub = sub.rename(
            columns={
                date_col: "date",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            }
        )
        sub["date"] = pd.to_datetime(sub["date"]).dt.tz_localize(None).dt.normalize()
        sub["symbol"] = ticker.removesuffix(".NS")
        frames.append(sub[["date", "symbol", "open", "high", "low", "close", "volume"]])

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    for col in ["open", "high", "
