import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features.generator import generate_all_features
from features.market_context import (
    BENCHMARK_PARQUET,
    STOCKS_DIR,
    UNIVERSE_CSV,
    build_market_and_sector_context,
    normalize_dates,
)

SELECTED_JSON = Path("artifacts/selected_features.json")
FEATURES_DIR = Path("data/features/stocks")
LABELS_DIR = Path("data/labels/stocks")

WARMUP_ROWS = 450
ADJUSTMENT_TOLERANCE = 0.005


def build_labels(
    df: pd.DataFrame,
    horizon: int = 22,
    target_pct: float = 0.20,
    stop_pct: float = 0.08,
) -> pd.DataFrame:
    """
    Next-session Open (t+1) entry with conservative stop-first rule.
    Stores `close` alongside labels to detect upstream corporate-action refreshes.
    """
    df = df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    n = len(df)
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float32)

    entry = np.full(n, np.nan)
    if n > 1:
        entry[:-1] = o[1:]

    target_px = entry * (1.0 + target_pct)
    stop_px = entry * (1.0 - stop_pct)

    hit_target = np.zeros(n, dtype=bool)
    stopped = np.zeros(n, dtype=bool)
    max_h = np.full(n, -np.inf)
    min_l = np.full(n, np.inf)

    for step in range(1, horizon + 1):
        valid_len = n - step
        if valid_len <= 0:
            break
        hi_s = h[step:]
        lo_s = l[step:]

        max_h[:valid_len] = np.maximum(max_h[:valid_len], hi_s)
        min_l[:valid_len] = np.minimum(min_l[:valid_len], lo_s)

        active = (~stopped[:valid_len]) & (~hit_target[:valid_len]) & np.isfinite(entry[:valid_len])
        stop_now = active & (lo_s <= stop_px[:valid_len])
        stopped[:valid_len] |= stop_now

        tgt_now = active & (~stop_now) & (hi_s >= target_px[:valid_len])
        hit_target[:valid_len] |= tgt_now

    y = hit_target.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        mfe = (max_h / entry) - 1.0
        mae = (min_l / entry) - 1.0

    # Last `horizon` rows do not have complete forward windows yet
    cut = min(n, horizon)
    y[-cut:] = np.nan
    mfe[-cut:] = np.nan
    mae[-cut:] = np.nan

    return pd.DataFrame(
        {
            "date": df["date"],
            "close": c,
            "y": y,
            "mfe": mfe.astype(np.float32),
            "mae": mae.astype(np.float32),
        }
    )


def needs_corporate_action_rebuild(raw_df: pd.DataFrame, lbl_df: pd.DataFrame) -> bool:
    """Check if upstream Step 1 refreshed adjusted prices for this stock."""
    if lbl_df.empty or "close" not in lbl_df.columns:
        return True
    overlap = raw_df[["date", "close"]].merge(
        lbl_df[["date", "close"]].tail(10),
        on="date",
        suffixes=("_raw", "_stored"),
    )
    if overlap.empty:
        return False
    pct_diff = (overlap["close_raw"] - overlap["close_stored"]).abs() / overlap["close_stored"].replace(0, np.nan)
    return bool((pct_diff > ADJUSTMENT_TOLERANCE).any())


def update_stock_features(
    sym: str,
    raw_df: pd.DataFrame,
    market_df: pd.DataFrame,
    sector_df: pd.DataFrame | None,
    selected_cols: list[str],
    start_ts: pd.Timestamp,
    force_full: bool,
) -> tuple[bool, int]:
    feat_path = FEATURES_DIR / f"{sym}.parquet"

    if force_full or not feat_path.exists():
        feats, _ = generate_all_features(raw_df, market_df, sector_df, record_registry=False)
        out = feats[selected_cols].loc[feats.index >= start_ts].reset_index()
        out = out.rename(columns={"index": "date"})
        out.to_parquet(feat_path, index=False, compression="zstd")
        return True, len(out)

    existing = normalize_dates(pd.read_parquet(feat_path))
    last_date = existing["date"].max()
    raw_max = raw_df["date"].max()

    # Check if selected feature set changed since file was created
    if list(existing.columns) != ["date"] + selected_cols:
        return update_stock_features(sym, raw_df, market_df, sector_df, selected_cols, start_ts, force_full=True)

    if raw_max <= last_date:
        return False, 0

    new_days = int((raw_df["date"] > last_date).sum())
    tail_slice = raw_df.tail(WARMUP_ROWS + new_days).copy()
    feats_tail, _ = generate_all_features(tail_slice, market_df, sector_df, record_registry=False)
    new_rows = feats_tail[selected_cols].loc[feats_tail.index > last_date].reset_index()
    new_rows = new_rows.rename(columns={"index": "date"})

    if new_rows.empty:
        return False, 0

    combined = (
        pd.concat([existing, new_rows], ignore_index=True)
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    combined.to_parquet(feat_path, index=False, compression="zstd")
    return True, len(new_rows)


def update_stock_labels(
    sym: str,
    raw_df: pd.DataFrame,
    horizon: int,
    target_pct: float,
    stop_pct: float,
    start_ts: pd.Timestamp,
    force_full: bool,
) -> tuple[bool, int]:
    lbl_path = LABELS_DIR / f"{sym}.parquet"

    if force_full or not lbl_path.exists():
        lbls = build_labels(raw_df, horizon=horizon, target_pct=target_pct, stop_pct=stop_pct)
        lbls = lbls.loc[lbls["date"] >= start_ts].reset_index(drop=True)
        lbls.to_parquet(lbl_path, index=False, compression="zstd")
        return True, len(lbls)

    existing = normalize_dates(pd.read_parquet(lbl_path))
    raw_max = raw_df["date"].max()
    if raw_max <= existing["date"].max():
        return False, 0

    mature = existing.dropna(subset=["y"])
    if mature.empty:
        return update_stock_labels(sym, raw_df, horizon, target_pct, stop_pct, start_ts, force_full=True)

    last_mature_date = mature["date"].max()
    # Keep historical matured rows untouched; recompute only from last_mature_date forward
    tail_raw = raw_df.loc[raw_df["date"] >= last_mature_date].copy()
    tail_lbls = build_labels(tail_raw, horizon=horizon, target_pct=target_pct, stop_pct=stop_pct)
    new_tail = tail_lbls.loc[tail_lbls["date"] > last_mature_date]

    if new_tail.empty:
        return False, 0

    keep_old = existing.loc[existing["date"] <= last_mature_date]
    combined = (
        pd.concat([keep_old, new_tail], ignore_index=True)
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    combined.to_parquet(lbl_path, index=False, compression="zstd")
    newly_matured = int(new_tail["y"].notna().sum())
    return True, newly_matured


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 2B: Incremental feature & label store update.")
    parser.add_argument("--full-refresh", action="store_true", help="Rebuild all feature & label parquets.")
    parser.add_argument("--start-date", type=str, default="2010-01-01")
    args = parser.parse_args()

    if not SELECTED_JSON.exists():
        raise FileNotFoundError(f"Missing {SELECTED_JSON}. Run Step 2A first.")

    cfg = json.loads(SELECTED_JSON.read_text())
    selected_cols: list[str] = cfg["selected_features"]
    horizon = int(cfg.get("horizon_sessions", 22))
    target_pct = float(cfg.get("target_pct", 0.20))
    stop_pct = float(cfg.get("stop_pct", 0.08))
    start_ts = pd.Timestamp(args.start_date)

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"Loaded {len(selected_cols)} selected features "
        f"(horizon={horizon}d, target=+{target_pct:.0%}, stop=-{stop_pct:.0%})",
        flush=True,
    )
    print("Building market & sector context...", flush=True)
    market_df, sector_dfs, industry_map = build_market_and_sector_context(
        STOCKS_DIR, BENCHMARK_PARQUET, UNIVERSE_CSV
    )

    stock_files = sorted(STOCKS_DIR.glob("*.parquet"))
    feat_updated = 0
    lbl_updated = 0
    rebuilt_ca = []

    for i, path in enumerate(stock_files):
        sym = path.stem
        raw_df = normalize_dates(pd.read_parquet(path)).sort_values("date").drop_duplicates("date", keep="last")
        sec_df = sector_dfs.get(industry_map.get(sym, ""), None)

        force_stock_full = args.full_refresh
        lbl_path = LABELS_DIR / f"{sym}.parquet"
        if not force_stock_full and lbl_path.exists():
            existing_lbl = normalize_dates(pd.read_parquet(lbl_path))
            if needs_corporate_action_rebuild(raw_df, existing_lbl):
                force_stock_full = True
                rebuilt_ca.append(sym)

        f_chg, _ = update_stock_features(
            sym, raw_df, market_df, sec_df, selected_cols, start_ts, force_full=force_stock_full
        )
        l_chg, _ = update_stock_labels(
            sym, raw_df, horizon, target_pct, stop_pct, start_ts, force_full=force_stock_full
        )

        feat_updated += int(f_chg)
        lbl_updated += int(l_chg)

        if (i + 1) % 20 == 0 or (i + 1) == len(stock_files):
            print(f"  Processed {i + 1}/{len(stock_files)} stocks ({time.time() - t0:.1f}s)", flush=True)

    if rebuilt_ca:
        print(f"Corporate action detected; rebuilt full history for: {rebuilt_ca}", flush=True)
    print(
        f"Done in {time.time() - t0:.1f}s! "
        f"Updated {feat_updated} feature file(s) and {lbl_updated} label file(s).",
        flush=True,
    )


if __name__ == "__main__":
    main()
