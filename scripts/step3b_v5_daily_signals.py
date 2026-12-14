"""
Step 3B-V5 — Isolated Daily Signal Scoring for V5 (30d / +25% / -8%)

Reads shared `data/features/stocks/` + `data/raw/stocks/` and V5 model bundle
`models/v5/step3_ensemble_v5.joblib` + `artifacts/v5/step3_config_v5.json`.

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on shared `data/raw/` and `data/features/`.
  - Writes ONLY:
      - `data/signals_v5/daily_signals_v5.parquet`
      - `artifacts/v5/latest_signals_v5.csv`
      - `artifacts/v5/latest_signals_v5.md`
  - Never touches Live or Shadow V4 signals.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def find_universe_csv() -> Path:
    candidates = [
        Path("config/nifty100_list.csv"),
        Path("ind_nifty100list 2.csv"),
        *sorted(Path("config").glob("*nifty100*.csv")),
        *sorted(Path(".").glob("*nifty100*.csv")),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("Could not locate Nifty 100 CSV in repo root or config/.")


UNIVERSE_CSV = find_universe_csv()
RAW_STOCKS_DIR = Path("data/raw/stocks")
FEATURES_DIR = Path("data/features/stocks")
MODELS_PATH = Path("models/v5/step3_ensemble_v5.joblib")
CONFIG_PATH = Path("artifacts/v5/step3_config_v5.json")

SIGNALS_V5_DIR = Path("data/signals_v5")
SIGNALS_V5_PARQUET = SIGNALS_V5_DIR / "daily_signals_v5.parquet"
ARTIFACTS_V5_DIR = Path("artifacts/v5")

EXPECTED_COLS = [
    "date",
    "symbol",
    "sector",
    "ref_close",
    "med_to_20_cr",
    "p_hit",
    "pred_mae",
    "ev_score",
    "cs_rank",
    "action",
    "target_ref",
    "stop_ref",
]


def to_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    return df


def load_industry_map(csv_path: Path = UNIVERSE_CSV) -> dict[str, str]:
    df = pd.read_csv(csv_path)
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    df["Industry"] = df["Industry"].fillna("Unknown").astype(str).str.strip()
    return dict(zip(df["Symbol"], df["Industry"]))


def score_batch(bundle: dict, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = bundle["prod_model"]
    p_lgb = m["lgb_clf"].predict_proba(X)[:, 1]
    p_xgb = m["xgb_clf"].predict_proba(X)[:, 1]
    p_cat = m["cat_clf"].predict_proba(X)[:, 1]
    raw_probs = 0.35 * p_lgb + 0.35 * p_xgb + 0.30 * p_cat

    pred_maes = 0.50 * m["lgb_mae"].predict(X) + 0.50 * m["xgb_mae"].predict(X)
    cal_probs = bundle["calibrator"].predict_proba(to_logit(raw_probs))[:, 1]

    target_pct = bundle["target_pct"]
    cost = bundle["round_trip_cost"]
    non_hit_ret = bundle["non_hit_net_ret"]
    ev_score = cal_probs * (target_pct - cost) + (1.0 - cal_probs) * non_hit_ret
    return cal_probs, pred_maes, ev_score


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 3B-V5: Incremental daily signal scoring (30d / +25% / -8%).")
    parser.add_argument("--full-refresh", action="store_true")
    parser.add_argument("--start-date", type=str, default="2020-01-01")
    args = parser.parse_args()

    if not MODELS_PATH.exists() or not CONFIG_PATH.exists():
        raise FileNotFoundError("Missing V5 model or config. Run step3_v5_train_evaluate.py first.")

    SIGNALS_V5_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_V5_DIR.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(MODELS_PATH)
    cfg = json.loads(CONFIG_PATH.read_text())
    feature_cols: list[str] = bundle["feature_cols"]

    prob_thresh = float(cfg["selected_threshold"])
    max_mae_limit = float(cfg["max_mae_limit"])
    min_to_cr = float(cfg["min_turnover_cr"])
    target_pct = float(cfg["target_pct"])
    stop_pct = float(cfg["stop_pct"])
    horizon = int(cfg["horizon_sessions"])

    industry_map = load_industry_map(UNIVERSE_CSV)

    if not args.full_refresh and SIGNALS_V5_PARQUET.exists():
        existing = normalize_dates(pd.read_parquet(SIGNALS_V5_PARQUET))
        if list(existing.columns) != EXPECTED_COLS:
            existing = pd.DataFrame()
            cutoff_date = pd.Timestamp(args.start_date) - pd.Timedelta(days=1)
        else:
            cutoff_date = existing["date"].max()
    else:
        existing = pd.DataFrame()
        cutoff_date = pd.Timestamp(args.start_date) - pd.Timedelta(days=1)

    new_frames = []
    for fpath in sorted(FEATURES_DIR.glob("*.parquet")):
        sym = fpath.stem
        rpath = RAW_STOCKS_DIR / f"{sym}.parquet"
        if not rpath.exists():
            continue

        fdf = normalize_dates(pd.read_parquet(fpath))
        sub_f = fdf.loc[fdf["date"] > cutoff_date].copy()
        if sub_f.empty:
            continue

        rdf = normalize_dates(pd.read_parquet(rpath)).sort_values("date")
        rdf["turnover_cr"] = (rdf["close"] * rdf["volume"]) / 1e7
        rdf["med_to_20_cr"] = rdf["turnover_cr"].rolling(20, min_periods=5).median()

        merged = sub_f.merge(rdf[["date", "close", "med_to_20_cr"]], on="date", how="left")
        X_new = merged[feature_cols].astype(np.float32)
        p_hit, pred_mae, ev_score = score_batch(bundle, X_new)

        pass_gate = (
            (p_hit >= prob_thresh)
            & (ev_score > 0.0)
            & (pred_mae >= max_mae_limit)
            & (merged["med_to_20_cr"].fillna(0.0) >= min_to_cr)
        )

        out = pd.DataFrame(
            {
                "date": merged["date"],
                "symbol": sym,
                "sector": industry_map.get(sym, "Unknown"),
                "ref_close": merged["close"].astype(np.float32),
                "med_to_20_cr": merged["med_to_20_cr"].astype(np.float32),
                "p_hit": p_hit.astype(np.float32),
                "pred_mae": pred_mae.astype(np.float32),
                "ev_score": ev_score.astype(np.float32),
                "action": np.where(pass_gate, "BUY_NEXT_OPEN", "WATCH"),
                "target_ref": (merged["close"] * (1.0 + target_pct)).astype(np.float32),
                "stop_ref": (merged["close"] * (1.0 - stop_pct)).astype(np.float32),
            }
        )
        new_frames.append(out)

    if new_frames:
        new_df = pd.concat(new_frames, ignore_index=True)
        new_df["cs_rank"] = new_df.groupby("date")["p_hit"].rank(ascending=False, method="first").astype(np.int32)
        new_df = new_df[EXPECTED_COLS]

        combined = (
            pd.concat([existing, new_df], ignore_index=True)
            .drop_duplicates(subset=["date", "symbol"], keep="last")
            .sort_values(["date", "cs_rank"], ascending=[True, True])
            .reset_index(drop=True)
        )
        combined.to_parquet(SIGNALS_V5_PARQUET, index=False, compression="zstd")
        print(f"Appended {len(new_df):,} V5 signal rows (latest: {combined['date'].max().date()})", flush=True)
    else:
        combined = existing
        print("V5 signals already up to date.", flush=True)

    if combined.empty:
        return

    latest_date = combined["date"].max()
    latest = combined.loc[combined["date"] == latest_date].sort_values("cs_rank", ascending=True).copy()
    latest.to_csv(ARTIFACTS_V5_DIR / "latest_signals_v5.csv", index=False)

    buys = latest[latest["action"] == "BUY_NEXT_OPEN"]
    near_miss = latest[(latest["action"] != "BUY_NEXT_OPEN") & (latest["p_hit"] >= prob_thresh - 0.05)].head(5)
    top10 = latest.head(10)

    tgt_lbl = f"+{target_pct:.0%}"
    stp_lbl = f"-{stop_pct:.0%}"
    lines = [
        f"# V5 Daily Signals ({horizon}d / {tgt_lbl} / {stp_lbl}) — {latest_date.date()}",
        f"- **Entry Rule:** Next session Open (`t+1`) | **Target:** `{tgt_lbl}` | **Stop:** `{stp_lbl}` | **Max Hold:** {horizon} sessions",
        f"- **V5 Gate:** `p_hit >= {prob_thresh:.2f}`, `EV > 0`, `pred_mae >= {max_mae_limit:.1%}` (`-8.5%` if DD ≤ -7%), `20d Med TO >= ₹{min_to_cr:.1f} Cr`",
        f"- **Qualified BUY Signals Today:** **{len(buys)}**",
        "",
        "## Actionable BUY Candidates (Execute Next Session Open)",
    ]
    if buys.empty:
        lines.append("_No stocks cleared the V5 probability & risk gate today._")
    else:
        lines.extend(
            [
                f"| Rank | Symbol | Sector | Ref Close (₹) | `p_hit` | Pred MAE | Net EV | Target Ref ({tgt_lbl}) | Stop Ref ({stp_lbl}) |",
                "|---:|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in buys.itertuples(index=False):
            lines.append(
                f"| {r.cs_rank} | **{r.symbol}** | {r.sector} | {r.ref_close:.2f} | {r.p_hit:.1%} | "
                f"{r.pred_mae:.1%} | {r.ev_score:.2%} | {r.target_ref:.2f} | {r.stop_ref:.2f} |"
            )

    if not near_miss.empty:
        lines.extend(
            [
                "",
                "## Near-Miss Watchlist (Within 5% of Gate)",
                "| Rank | Symbol | Sector | Ref Close (₹) | `p_hit` | Pred MAE | Net EV |",
                "|---:|---|---|---:|---:|---:|---:|",
            ]
        )
        for r in near_miss.itertuples(index=False):
            lines.append(
                f"| {r.cs_rank} | {r.symbol} | {r.sector} | {r.ref_close:.2f} | {r.p_hit:.1%} | "
                f"{r.pred_mae:.1%} | {r.ev_score:.2%} |"
            )

    lines.extend(
        [
            "",
            "## Top 10 Ranked Universe Overview",
            "| Rank | Symbol | Action | Ref Close (₹) | `p_hit` | Pred MAE | Net EV | 20d Med TO (₹ Cr) |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in top10.itertuples(index=False):
        lines.append(
            f"| {r.cs_rank} | {r.symbol} | {r.action} | {r.ref_close:.2f} | {r.p_hit:.1%} | "
            f"{r.pred_mae:.1%} | {r.ev_score:.2%} | {r.med_to_20_cr:.1f} |"
        )

    (ARTIFACTS_V5_DIR / "latest_signals_v5.md").write_text("\n".join(lines))
    print(f"Done in {time.time() - t0:.1f}s! Updated {ARTIFACTS_V5_DIR}/latest_signals_v5.md", flush=True)


if __name__ == "__main__":
    main()
