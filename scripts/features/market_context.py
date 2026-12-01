from pathlib import Path
import numpy as np
import pandas as pd

UNIVERSE_CSV = Path("config/nifty100_list.csv")
RAW_DIR = Path("data/raw")
STOCKS_DIR = RAW_DIR / "stocks"
BENCHMARK_PARQUET = RAW_DIR / "nifty_benchmark.parquet"


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    return df


def load_industry_map(csv_path: Path = UNIVERSE_CSV) -> dict[str, str]:
    df = pd.read_csv(csv_path)
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    df["Industry"] = df["Industry"].fillna("Unknown").astype(str).str.strip()
    return dict(zip(df["Symbol"], df["Industry"]))


def build_market_and_sector_context(
    stocks_dir: Path = STOCKS_DIR,
    benchmark_path: Path = BENCHMARK_PARQUET,
    universe_csv: Path = UNIVERSE_CSV,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, str]]:
    industry_map = load_industry_map(universe_csv)

    bench = normalize_dates(pd.read_parquet(benchmark_path)).sort_values("date")
    bench = bench.drop_duplicates("date", keep="last").set_index("date")
    b_close = bench["close"].astype(np.float64)
    b_ret = b_close.pct_change()
    b_log_ret = np.log(b_close / b_close.shift(1))

    close_series = {}
    ret_series = {}
    for p in sorted(stocks_dir.glob("*.parquet")):
        sym = p.stem
        sdf = normalize_dates(pd.read_parquet(p, columns=["date", "close"]))
        sdf = sdf.drop_duplicates("date", keep="last").set_index("date").sort_index()
        s_close = sdf["close"].astype(np.float64)
        close_series[sym] = s_close
        ret_series[sym] = s_close.pct_change()

    close_panel = pd.DataFrame(close_series).sort_index()
    ret_panel = pd.DataFrame(ret_series).sort_index()

    idx = bench.index
    close_panel = close_panel.reindex(idx)
    ret_panel = ret_panel.reindex(idx)

    valid_cnt = ret_panel.notna().sum(axis=1).replace(0, np.nan)
    advancers = (ret_panel > 0).sum(axis=1)
    decliners = (ret_panel < 0).sum(axis=1)

    mkt = pd.DataFrame(index=idx)
    mkt["bench_close"] = b_close
    mkt["bench_ret_1"] = b_ret
    mkt["bench_log_ret_1"] = b_log_ret
    mkt["adv_dec_ratio"] = advancers / (decliners + 1.0)
    mkt["adv_pct"] = advancers / valid_cnt
    mkt["mkt_dispersion"] = ret_panel.std(axis=1)

    for w in (20, 50, 200):
        sma = close_panel.rolling(w, min_periods=max(5, w // 2)).mean()
        mkt[f"pct_above_sma_{w}"] = (close_panel > sma).sum(axis=1) / valid_cnt

    for w in (20, 60, 252):
        prev_hi = close_panel.shift(1).rolling(w, min_periods=max(5, w // 2)).max()
        prev_lo = close_panel.shift(1).rolling(w, min_periods=max(5, w // 2)).min()
        nh = (close_panel > prev_hi).sum(axis=1)
        nl = (close_panel < prev_lo).sum(axis=1)
        mkt[f"new_hl_ratio_{w}"] = (nh + 1.0) / (nl + 1.0)
        mkt[f"new_high_pct_{w}"] = nh / valid_cnt

    sector_dfs: dict[str, pd.DataFrame] = {}
    sectors = sorted(set(industry_map.values()))
    for sec in sectors:
        syms = [s for s, ind in industry_map.items() if ind == sec and s in ret_panel.columns]
        if not syms:
            continue
        s_rets = ret_panel[syms]
        sec_ret = s_rets.mean(axis=1).fillna(0.0)
        sec_idx = (1.0 + sec_ret).cumprod() * 100.0
        sec_valid = s_rets.notna().sum(axis=1).replace(0, np.nan)
        sec_breadth = (s_rets > 0).sum(axis=1) / sec_valid

        sector_dfs[sec] = pd.DataFrame(
            {
                "sec_close": sec_idx,
                "sec_ret_1": sec_ret,
                "sec_breadth": sec_breadth,
            },
            index=idx,
        )

    return mkt, sector_dfs, industry_map
