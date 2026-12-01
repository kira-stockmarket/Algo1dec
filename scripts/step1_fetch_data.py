import argparse
import time
from datetime import timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

# Paths & Config
UNIVERSE_CSV = Path("config/ind_nifty100list 2.csv
")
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
    for col in ["open", "high", "low", "close"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    out["volume"] = pd.to_numeric(out["volume"], errors="coerce").fillna(0).astype("int64")
    return out


def fetch_all_stocks(symbols: list[str], start: str | None = None) -> pd.DataFrame:
    yf_tickers = [f"{s}.NS" for s in symbols]
    chunks = []

    for i in range(0, len(yf_tickers), BATCH_SIZE):
        batch = yf_tickers[i : i + BATCH_SIZE]
        df_batch = fetch_batch_ohlcv(batch, start=start)
        if not df_batch.empty:
            chunks.append(df_batch)
        if i + BATCH_SIZE < len(yf_tickers):
            time.sleep(1.0)

    if not chunks:
        return pd.DataFrame(columns=["date", "symbol", "open", "high", "low", "close", "volume"])
    return pd.concat(chunks, ignore_index=True)


def update_stocks(full_refresh: bool = False) -> None:
    symbols = load_symbols(UNIVERSE_CSV)
    print(f"Loaded {len(symbols)} symbols from {UNIVERSE_CSV}")

    if full_refresh or not STOCKS_PARQUET.exists():
        print("Running full stock download (period='max')...")
        df = fetch_all_stocks(symbols, start=None)
        if df.empty:
            raise RuntimeError("No stock data downloaded.")
        df = (
            df.drop_duplicates(subset=["symbol", "date"], keep="last")
            .sort_values(["symbol", "date"])
            .reset_index(drop=True)
        )
        df.to_parquet(STOCKS_PARQUET, index=False, compression="snappy")
        print(
            f"Saved {len(df):,} rows to {STOCKS_PARQUET} "
            f"({df['date'].min().date()} to {df['date'].max().date()})"
        )
        return

    existing = pd.read_parquet(STOCKS_PARQUET)
    existing["date"] = pd.to_datetime(existing["date"]).dt.normalize()
    last_date = existing["date"].max()
    fetch_start = (last_date - timedelta(days=OVERLAP_DAYS)).strftime("%Y-%m-%d")

    existing_symbols = set(existing["symbol"].unique())
    new_symbols = [s for s in symbols if s not in existing_symbols]

    print(f"Incremental stock update from {fetch_start} (stored latest: {last_date.date()})...")
    recent = fetch_all_stocks(symbols, start=fetch_start)
    if recent.empty:
        print("No new stock rows returned.")
        return

    # Detect corporate actions (splits/bonuses/dividends) that shifted adjusted close
    overlap = existing.merge(
        recent[["date", "symbol", "close"]],
        on=["date", "symbol"],
        suffixes=("_old", "_new"),
    )
    adjusted_symbols = []
    if not overlap.empty:
        pct_diff = (overlap["close_new"] - overlap["close_old"]).abs() / overlap["close_old"].replace(0, pd.NA)
        adjusted_symbols = overlap.loc[pct_diff > ADJUSTMENT_TOLERANCE, "symbol"].unique().tolist()

    refetch_symbols = sorted(set(new_symbols + adjusted_symbols))
    if refetch_symbols:
        print(f"Refreshing max history for {len(refetch_symbols)} symbol(s): {refetch_symbols}")
        refreshed = fetch_all_stocks(refetch_symbols, start=None)
        existing = existing[~existing["symbol"].isin(refetch_symbols)]
        recent = recent[~recent["symbol"].isin(refetch_symbols)]
        combined = pd.concat([existing, recent, refreshed], ignore_index=True)
    else:
        combined = pd.concat([existing, recent], ignore_index=True)

    combined = (
        combined.drop_duplicates(subset=["symbol", "date"], keep="last")
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )
    combined.to_parquet(STOCKS_PARQUET, index=False, compression="snappy")
    print(f"Updated {STOCKS_PARQUET}: {len(combined):,} rows (latest: {combined['date'].max().date()})")


def update_benchmark(full_refresh: bool = False) -> None:
    if full_refresh or not BENCHMARK_PARQUET.exists():
        print(f"Running full benchmark ({BENCHMARK_TICKER}) download (period='max')...")
        df = fetch_batch_ohlcv([BENCHMARK_TICKER], start=None)
        if df.empty:
            raise RuntimeError(f"No benchmark data downloaded for {BENCHMARK_TICKER}.")
        df = (
            df.drop(columns=["symbol"])
            .drop_duplicates(subset=["date"], keep="last")
            .sort_values("date")
            .reset_index(drop=True)
        )
        df.to_parquet(BENCHMARK_PARQUET, index=False, compression="snappy")
        print(
            f"Saved {len(df):,} rows to {BENCHMARK_PARQUET} "
            f"({df['date'].min().date()} to {df['date'].max().date()})"
        )
        return

    existing = pd.read_parquet(BENCHMARK_PARQUET)
    existing["date"] = pd.to_datetime(existing["date"]).dt.normalize()
    last_date = existing["date"].max()
    fetch_start = (last_date - timedelta(days=OVERLAP_DAYS)).strftime("%Y-%m-%d")

    print(f"Incremental benchmark ({BENCHMARK_TICKER}) update from {fetch_start}...")
    recent = fetch_batch_ohlcv([BENCHMARK_TICKER], start=fetch_start)
    if recent.empty:
        print("No new benchmark rows returned.")
        return

    recent = recent.drop(columns=["symbol"])
    combined = (
        pd.concat([existing, recent], ignore_index=True)
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    combined.to_parquet(BENCHMARK_PARQUET, index=False, compression="snappy")
    print(f"Updated {BENCHMARK_PARQUET}: {len(combined):,} rows (latest: {combined['date'].max().date()})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Nifty 100 and benchmark OHLCV incrementally.")
    parser.add_argument("--full-refresh", action="store_true", help="Re-download max history from scratch.")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    update_stocks(full_refresh=args.full_refresh)
    update_benchmark(full_refresh=args.full_refresh)


if __name__ == "__main__":
    main()
