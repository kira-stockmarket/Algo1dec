"""
Step 2B-V5 — Isolated Label Store Builder for V5 (30d / +25% / -8%)

Reuses the shared `data/features/stocks/` (zero duplicate feature computation or storage)
and builds/updates ONLY `data/labels_v5/stocks/*.parquet` for V5's 30d / +25% / -8% barrier.

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/raw/stocks/`.
  - Writes ONLY `data/labels_v5/stocks/*.parquet`.
  - Never touches `data/features/`, `data/labels/`, `data/signals/`, or `data/portfolio/`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAW_STOCKS_DIR = Path("data/raw/stocks")
LABELS_V5_DIR = Path("data/labels_v5/stocks")

ADJUSTMENT_TOLERANCE = 0.005


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    return df


def build_labels(
    df: pd.DataFrame,
    horizon: int = 30,
    target_pct: float = 0.25,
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


def update_stock_labels(
    sym: str,
    raw_df: pd.DataFrame,
    horizon: int,
    target_pct: float,
    stop_pct: float,
    start_ts: pd.Timestamp,
    force_full: bool,
) -> tuple[bool, int]:
    lbl_path = LABELS_V5_DIR / f"{sym}.parquet"

    if force_full or not lbl_path.exists():
        lbls = build_labels(raw_df, horizon=horizon, target_pct=target_pct, stop_pct=stop_pct)
        lbls = lbls.loc[lbls["date"] >= start_ts].reset_index(drop=True)
        lbls.to_parquet(lbl_path, index=False, compression="zstd")
        return True, len(lbls)

    existing = normalize_dates(pd.read_parquet(lbl_path))
    if raw_df["date"].max() <= existing["date"].max():
        return False, 0

    mature = existing.dropna(subset=["y"])
    if mature.empty:
        return update_stock_labels(sym, raw_df, horizon, target_pct, stop_pct, start_ts, force_full=True)

    last_mature_date = mature["date"].max()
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
    return True, int(new_tail["y"].notna().sum())


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 2B-V5: Build/update isolated V5 labels (30d / +25% / -8%).")
    parser.add_argument("--full-refresh", action="store_true", help="Rebuild all V5 label parquets.")
    parser.add_argument("--start-date", type=str, default="2010-01-01")
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--target-pct", type=float, default=0.25)
    parser.add_argument("--stop-pct", type=float, default=0.08)
    args = parser.parse_args()

    LABELS_V5_DIR.mkdir(parents=True, exist_ok=True)
    start_ts = pd.Timestamp(args.start_date)
    stock_files = sorted(RAW_STOCKS_DIR.glob("*.parquet"))

    print(
        f"Building V5 labels for {len(stock_files)} stocks "
        f"(horizon={args.horizon}d, target=+{args.target_pct:.0%}, stop=-{args.stop_pct:.0%})...",
        flush=True,
    )

    updated = 0
    rebuilt_ca = []
    for i, path in enumerate(stock_files):
        sym = path.stem
        raw_df = normalize_dates(pd.read_parquet(path)).sort_values("date").drop_duplicates("date", keep="last")
        force_stock = args.full_refresh
        lbl_path = LABELS_V5_DIR / f"{sym}.parquet"
        if not force_stock and lbl_path.exists():
            if needs_corporate_action_rebuild(raw_df, normalize_dates(pd.read_parquet(lbl_path))):
                force_stock = True
                rebuilt_ca.append(sym)

        chg, _ = update_stock_labels(
            sym, raw_df, args.horizon, args.target_pct, args.stop_pct, start_ts, force_full=force_stock
        )
        updated += int(chg)
        if (i + 1) % 25 == 0 or (i + 1) == len(stock_files):
            print(f"  Processed {i + 1}/{len(stock_files)} stocks ({time.time() - t0:.1f}s)", flush=True)

    if rebuilt_ca:
        print(f"Corporate action detected; rebuilt full V5 labels for: {rebuilt_ca}", flush=True)
    print(f"Done in {time.time() - t0:.1f}s! Updated {updated} V5 label file(s) in {LABELS_V5_DIR}/.", flush=True)


if __name__ == "__main__":
    main()
