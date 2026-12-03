import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT_DIR = Path(".")
RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
DEFAULT_UNIVERSE_CSV = Path("ind_nifty100list 2.csv")

BATCH_SIZE = 50
BENCHMARK_TICKER = "^NSEI"


def find_universe_csv() -> Path:
    if DEFAULT_UNIVERSE_CSV.exists():
        return DEFAULT_UNIVERSE_CSV
    for folder in [ROOT_DIR, Path("data"), Path("data/raw")]:
        if not folder.exists():
            continue
        matches = sorted(folder.glob("ind_nifty*.csv"))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Universe CSV not found (expected {DEFAULT_UNIVERSE_CSV}).")


def load_symbols() -> list[str]:
    csv_path = find_universe_csv()
    df = pd.read_csv(csv_path)
    cols_lower = {c.strip().lower(): c for c in df.columns}
    sym_col = cols_lower.get("symbol") or cols_lower.get("ticker")
    if sym_col is None:
        raise ValueError(f"No 'Symbol' column found in {csv_path}. Columns: {list(df.columns)}")

    symbols = (
        df[sym_col]
        .dropna()
        .astype(str)
        .str.strip()
        .str.upper()
        .loc[lambda s: (s != "") & (~s.str.startswith("DUMMY"))]
        .drop_duplicates()
        .tolist()
    )
    print(f"Loaded {len(symbols)} symbols from {csv_path.name}", flush=True)
    return symbols


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)

    if "Date" not in out.columns and "date" not in out.columns:
        out = out.reset_index()

    rename_map = {}
    for col in out.columns:
        cl = str(col).strip().lower()
        if cl in ("date", "datetime", "index"):
            rename_map[col] = "date"
        elif cl == "open":
            rename_map[col] = "open"
        elif cl == "high":
            rename_map[col] = "high"
        elif cl == "low":
            rename_map[col] = "low"
        elif cl == "close":
            rename_map[col] = "close"
        elif cl == "volume":
            rename_map[col] = "volume"

    out = out.rename(columns=rename_map)
    req = ["date", "open", "high", "low", "close"]
    if any(c not in out.columns for c in req):
        return pd.DataFrame()

    keep = req + (["volume"] if "volume" in out.columns else [])
    out = out[keep].copy()
    if "volume" not in out.columns:
        out["volume"] = 0.0

    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    if getattr(out["date"].dt, "tz", None) is not None:
        out["date"] = out["date"].dt.tz_localize(None)
    out["date"] = out["date"].dt.normalize().astype("datetime64[ns]")

    for c in ["open", "high", "low", "close", "volume"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    out = out.dropna(subset=["date", "open", "high", "low", "close"])
    out = out.loc[(out["open"] > 0) & (out["close"] > 0)]
    out["volume"] = out["volume"].fillna(0.0)
    out = out.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    return out


def download_batch(
    symbols: list[str],
    period: str | None = None,
    start: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Downloads a batch of NSE symbols via yfinance and returns {symbol: cleaned_df}."""
    if not symbols:
        return {}

    tickers = [f"{s}.NS" for s in symbols]
    kwargs = dict(
        tickers=tickers if len(tickers) > 1 else tickers[0],
        interval="1d",
        auto_adjust=True,
        threads=True,
        progress=False,
    )
    if period is not None:
        kwargs["period"] = period
    elif start is not None:
        kwargs["start"] = start

    if len(tickers) > 1:
        kwargs["group_by"] = "ticker"

    try:
        raw = yf.download(**kwargs)
    except Exception as exc:
        print(f"Warning: batch download error ({len(symbols)} symbols): {exc}", flush=True)
        return {}

    if raw is None or raw.empty:
        return {}

    results: dict[str, pd.DataFrame] = {}
    if len(symbols) == 1:
        sym = symbols[0]
        cleaned = clean_ohlcv(raw)
        if not cleaned.empty:
            results[sym] = cleaned
        return results

    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        lvl1 = set(raw.columns.get_level_values(1))
        for sym, tk in zip(symbols, tickers):
            sub = None
            if tk in lvl0:
                sub = raw[tk]
            elif tk in lvl1:
                sub = raw.xs(tk, axis=1, level=1)
            if sub is not None:
                cleaned = clean_ohlcv(sub)
                if not cleaned.empty:
                    results[sym] = cleaned
    return results


def save_or_merge_parquet(path: Path, new_df: pd.DataFrame, full_refresh: bool) -> bool:
    if new_df is None or new_df.empty:
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    if not full_refresh and path.exists():
        try:
            old_df = clean_ohlcv(pd.read_parquet(path))
            merged = pd.concat([old_df, new_df], ignore_index=True)
            merged = merged.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        except Exception:
            merged = new_df
    else:
        merged = new_df

    merged.to_parquet(path, index=False)
    return True


def update_stocks(full_refresh: bool = False) -> None:
    RAW_STOCKS_DIR.mkdir(parents=True, exist_ok=True)
    symbols = load_symbols()

    if full_refresh:
        to_full = symbols
        to_inc: list[str] = []
    else:
        to_full = [s for s in symbols if not (RAW_STOCKS_DIR / f"{s}.parquet").exists()]
        to_inc = [s for s in symbols if (RAW_STOCKS_DIR / f"{s}.parquet").exists()]

    saved_full = 0
    if to_full:
        print(f"Downloading max history for {len(to_full)} symbol(s)...", flush=True)
        for i in range(0, len(to_full), BATCH_SIZE):
            batch = to_full[i : i + BATCH_SIZE]
            data_map = download_batch(batch, period="max")
            for sym, df in data_map.items():
                if save_or_merge_parquet(RAW_STOCKS_DIR / f"{sym}.parquet", df, full_refresh=True):
                    saved_full += 1

        if saved_full == 0:
            if full_refresh:
                raise RuntimeError("No stock data downloaded during full fetch.")
            print(
                f"Warning: skipped {len(to_full)} missing/delisted symbol(s) with no Yahoo data during incremental run.",
                flush=True,
            )

    saved_inc = 0
    if to_inc:
        print(f"Updating recent history (last 15d) for {len(to_inc)} existing symbol(s)...", flush=True)
        for i in range(0, len(to_inc), BATCH_SIZE):
            batch = to_inc[i : i + BATCH_SIZE]
            data_map = download_batch(batch, period="15d")
            for sym, df in data_map.items():
                if save_or_merge_parquet(RAW_STOCKS_DIR / f"{sym}.parquet", df, full_refresh=False):
                    saved_inc += 1

        if saved_inc == 0:
            raise RuntimeError("No stock data downloaded during incremental update.")

    print(f"Stocks updated: {saved_full} full, {saved_inc} incremental.", flush=True)


def update_benchmark(full_refresh: bool = False) -> None:
    BENCHMARK_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    do_full = full_refresh or not BENCHMARK_PARQUET.exists()
    period = "max" if do_full else "1mo"

    print(f"Fetching Nifty 50 benchmark ({BENCHMARK_TICKER}, period={period})...", flush=True)
    raw = yf.download(BENCHMARK_TICKER, period=period, interval="1d", auto_adjust=True, progress=False)
    cleaned = clean_ohlcv(raw)
    if cleaned.empty:
        raise RuntimeError(f"Failed to download benchmark data for {BENCHMARK_TICKER}.")

    save_or_merge_parquet(BENCHMARK_PARQUET, cleaned, full_refresh=do_full)
    print(
        f"Benchmark saved: {len(cleaned)} new rows | latest date: {cleaned['date'].max().date()}",
        flush=True,
    )


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 1: Fetch NSE stock OHLCV and Nifty 50 benchmark.")
    parser.add_argument(
        "--full-refresh",
        action="store_true",
        help="Re-download full max history for all symbols instead of incremental 15-day update.",
    )
    args = parser.parse_args()

    update_stocks(full_refresh=args.full_refresh)
    update_benchmark(full_refresh=args.full_refresh)
    print(f"Step 1 completed in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
