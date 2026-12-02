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
MODELS_PATH = Path("models/step3_ensemble.joblib")
CONFIG_PATH = Path("artifacts/step3_config.json")

SIGNALS_DIR = Path("data/signals")
SIGNALS_PARQUET = SIGNALS_DIR / "daily_signals.parquet"
ARTIFACTS_DIR = Path("artifacts")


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
    parser = argparse.ArgumentParser(description="Step 3B v2: Incremental daily signal scoring with regime-adaptive gate.")
    parser.add_argument("--full-refresh", action="store_true")
    parser.add_argument("--start-date", type=str, default="2020-01-01")
    args = parser.parse_args()

    if not MODELS_PATH.exists() or not CONFIG_PATH.exists():
        raise FileNotFoundError("Missing Step 3 model or config. Run Step 3A first.")

    SIGNALS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(MODELS_PATH)
    cfg = json.loads(CONFIG_PATH.read_text())
    feature_cols: list[str] = bundle["feature_cols"]

    lift_mult = float(cfg["selected_lift_mult"])
    top_n_per_day = int(cfg["top_n_per_day"])
    min_ev = float(cfg["min_ev"])
    max_mae_limit = float(cfg["max_mae_limit"])
    min_to_cr = float(cfg["min_turnover_cr"])
    regime_win = int(cfg.get("regime_window_days", 252))
    target_pct = float(cfg["target_pct"])
    stop_pct = float(cfg["stop_pct"])

    industry_map = load_industry_map(UNIVERSE_CSV)

    if not args.full_refresh and SIGNALS_PARQUET.exists():
        existing = normalize_dates(pd.read_parquet(SIGNALS_PARQUET))
        # Auto full-refresh if upgrading from v1 schema (missing rel_lift / cs_rank)
        if "rel_lift" not in existing.columns or "cs_rank" not in existing.columns:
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
                "target_ref": (merged["close"] * (1.0 + target_pct)).astype(np.float32),
                "stop_ref": (merged["close"] * (1.0 - stop_pct)).astype(np.float32),
            }
        )
        new_frames.append(out)

    if new_frames:
        new_df = pd.concat(new_frames, ignore_index=True)

        # Compute strictly point-in-time rolling 252d regime baseline using existing + new dates
        if not existing.empty:
            prior_daily = existing.groupby("date")["p_hit"].mean().sort_index()
            new_daily = new_df.groupby("date")["p_hit"].mean().sort_index()
            full_daily = pd.concat([prior_daily, new_daily]).groupby(level=0).last().sort_index()
        else:
            full_daily = new_df.groupby("date")["p_hit"].mean().sort_index()

        roll_base = full_daily.rolling(regime_win, min_periods=1).mean()
        new_df["regime_p_base"] = new_df["date"].map(roll_base).astype(np.float32)
        new_df["rel_lift"] = (new_df["p_hit"] / np.maximum(new_df["regime_p_base"], 0.02)).astype(np.float32)
        new_df["cs_rank"] = new_df.groupby("date")["p_hit"].rank(ascending=False, method="first").astype(np.int32)

        pass_gate = (
            (new_df["cs_rank"] <= top_n_per_day)
            & (new_df["rel_lift"] >= lift_mult)
            & (new_df["ev_score"] >= min_ev)
            & (new_df["pred_mae"] >= max_mae_limit)
            & (new_df["med_to_20_cr"].fillna(0.0) >= min_to_cr)
        )
        new_df["action"] = np.where(pass_gate, "BUY_NEXT_OPEN", "WATCH")

        combined = (
            pd.concat([existing, new_df], ignore_index=True)
            .drop_duplicates(subset=["date", "symbol"], keep="last")
            .sort_values(["date", "ev_score"], ascending=[True, False])
            .reset_index(drop=True)
        )
        combined.to_parquet(SIGNALS_PARQUET, index=False, compression="zstd")
        print(f"Appended {len(new_df):,} signal rows (latest: {combined['date'].max().date()})", flush=True)
    else:
        combined = existing
        print("Signals already up to date.", flush=True)

    if combined.empty:
        return

    latest_date = combined["date"].max()
    latest = combined.loc[combined["date"] == latest_date].sort_values("cs_rank", ascending=True).copy()
    latest.to_csv(ARTIFACTS_DIR / "latest_signals.csv", index=False)

    regime_base_today = float(latest["regime_p_base"].iloc[0])
    buys = latest[latest["action"] == "BUY_NEXT_OPEN"]
    top10 = latest.head(10)

    lines = [
        f"# Nifty 100 Daily Signals (v2 Adaptive) — {latest_date.date()}",
        f"- **Entry Rule:** Execute at next session Open (`t+1`) | **Target:** `+{target_pct:.0%}` | **Stop:** `-{stop_pct:.0%}` | **Max Hold:** {cfg['horizon_sessions']} sessions",
        f"- **Current Regime Baseline (`252d avg p_hit`):** `{regime_base_today:.2%}` (effective `p_hit` threshold today: `>= {regime_base_today * lift_mult:.2%}`)",
        f"- **Active Gate:** `cs_rank <= {top_n_per_day}`, `rel_lift >= {lift_mult:.1f}x`, `EV >= {min_ev:.2%}`, `pred_mae >= {max_mae_limit:.1%}`, `20d Med Turnover >= ₹{min_to_cr:.1f} Cr`",
        f"- **Qualified BUY Signals Today:** **{len(buys)}**",
        "",
        "## Actionable BUY Candidates (Execute Next Session Open)",
    ]
    if buys.empty:
        lines.append("_No stocks passed all risk & regime-adaptive gates at today's close._")
    else:
        lines.extend(
            [
                "| Rank | Symbol | Sector | Ref Close (₹) | `p_hit` | Rel Lift | Pred MAE | Net EV | Target Ref (+20%) | Stop Ref (-8%) |",
                "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in buys.itertuples(index=False):
            lines.append(
                f"| {r.cs_rank} | **{r.symbol}** | {r.sector} | {r.ref_close:.2f} | {r.p_hit:.1%} | "
                f"{r.rel_lift:.2f}x | {r.pred_mae:.1%} | {r.ev_score:.2%} | {r.target_ref:.2f} | {r.stop_ref:.2f} |"
            )

    lines.extend(
        [
            "",
            "## Top 10 Ranked Universe Overview",
            "| Rank | Symbol | Action | Ref Close (₹) | `p_hit` | Rel Lift | Pred MAE | Net EV | 20d Med TO (₹ Cr) |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in top10.itertuples(index=False):
        lines.append(
            f"| {r.cs_rank} | {r.symbol} | {r.action} | {r.ref_close:.2f} | {r.p_hit:.1%} | "
            f"{r.rel_lift:.2f}x | {r.pred_mae:.1%} | {r.ev_score:.2%} | {r.med_to_20_cr:.1f} |"
        )

    (ARTIFACTS_DIR / "latest_signals.md").write_text("\n".join(lines))
    print(f"Done in {time.time() - t0:.1f}s! Updated {ARTIFACTS_DIR}/latest_signals.md", flush=True)


if __name__ == "__main__":
    main()
