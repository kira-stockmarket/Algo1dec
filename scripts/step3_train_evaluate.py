import argparse
import gc
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

# Paths & Config
UNIVERSE_CSV = Path("config/nifty100_list.csv")
RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
FEATURES_DIR = Path("data/features/stocks")
LABELS_DIR = Path("data/labels/stocks")
SELECTED_JSON = Path("artifacts/selected_features.json")

MODELS_DIR = Path("models")
ARTIFACTS_DIR = Path("artifacts")


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    return df


def load_industry_map(csv_path: Path = UNIVERSE_CSV) -> dict[str, str]:
    df = pd.read_csv(csv_path)
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    df["Industry"] = df["Industry"].fillna("Unknown").astype(str).str.strip()
    return dict(zip(df["Symbol"], df["Industry"]))


def compute_realized_trade_outcomes(
    raw_df: pd.DataFrame,
    horizon: int = 22,
    target_pct: float = 0.20,
    stop_pct: float = 0.08,
    round_trip_cost: float = 0.004,
) -> pd.DataFrame:
    """
    Exact day-by-day path simulation for each signal date t:
      - Enter at t+1 Open
      - Over t+1 .. t+horizon:
          * Conservative stop-first: if Low <= Entry*(1 - stop_pct), exit at -stop_pct
          * Else if High >= Entry*(1 + target_pct), exit at +target_pct
          * Else at t+horizon Close, exit at Close[t+horizon]/Entry - 1
      - Deduct round-trip transaction cost + slippage (default 0.40% for Indian equity delivery).
    """
    df = raw_df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    n = len(df)
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)

    turnover_cr = (c * v) / 1e7
    med_to_20_cr = pd.Series(turnover_cr).rolling(20, min_periods=5).median().to_numpy(dtype=np.float32)

    net_ret = np.full(n, np.nan, dtype=np.float32)
    hold_days = np.full(n, np.nan, dtype=np.float32)
    exit_reason = np.full(n, "", dtype=object)

    for i in range(n - horizon - 1):
        entry = o[i + 1]
        if not np.isfinite(entry) or entry <= 0:
            continue
        tgt_px = entry * (1.0 + target_pct)
        stp_px = entry * (1.0 - stop_pct)

        realized = np.nan
        days = horizon
        reason = "time"

        for step in range(1, horizon + 1):
            idx_d = i + step
            if l[idx_d] <= stp_px:
                realized = -stop_pct - round_trip_cost
                days = step
                reason = "stop"
                break
            if h[idx_d] >= tgt_px:
                realized = target_pct - round_trip_cost
                days = step
                reason = "target"
                break

        if np.isnan(realized):
            realized = (c[i + horizon] / entry) - 1.0 - round_trip_cost
            days = horizon
            reason = "time"

        net_ret[i] = float(realized)
        hold_days[i] = float(days)
        exit_reason[i] = reason

    return pd.DataFrame(
        {
            "date": df["date"],
            "med_to_20_cr": med_to_20_cr,
            "net_ret": net_ret,
            "hold_days": hold_days,
            "exit_reason": exit_reason,
        }
    )


def build_purged_folds(
    dates: pd.Series,
    n_folds: int = 5,
    purge_days: int = 22,
    embargo_days: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Chronological expanding-window folds with 22-session purge and 5-session embargo."""
    unique_dates = np.sort(dates.unique())
    total = len(unique_dates)
    init_train = int(total * 0.35)
    val_block = (total - init_train) // n_folds

    folds = []
    for i in range(n_folds):
        val_start_idx = init_train + i * val_block
        val_end_idx = total - 1 if i == n_folds - 1 else min(total - 1, val_start_idx + val_block - 1)
        train_end_idx = max(0, val_start_idx - purge_days - embargo_days)

        train_cutoff = unique_dates[train_end_idx]
        val_start = unique_dates[val_start_idx]
        val_end = unique_dates[val_end_idx]

        tr_mask = (dates <= train_cutoff).to_numpy()
        va_mask = ((dates >= val_start) & (dates <= val_end)).to_numpy()
        if tr_mask.sum() >= 2000 and va_mask.sum() >= 500:
            folds.append((np.where(tr_mask)[0], np.where(va_mask)[0]))
    return folds


def simulate_portfolio(
    signals_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    prob_threshold: float,
    max_mae_limit: float = -0.075,
    min_turnover_cr: float = 5.0,
    max_positions: int = 10,
    max_per_sector: int = 2,
    horizon: int = 22,
) -> dict:
    """
    Chronological slot-constrained portfolio simulation:
      - Ranks eligible signals at day t close by Expected Value (ev_score)
      - Enters at t+1 Open up to available slots (1 / max_positions per slot)
      - Enforces sector cap, liquidity floor, and no duplicate active positions
    """
    df = signals_df.sort_values(["date", "ev_score"], ascending=[True, False]).copy()
    eligible = df[
        (df["p_hit"] >= prob_threshold)
        & (df["ev_score"] > 0.0)
        & (df["pred_mae"] >= max_mae_limit)
        & (df["med_to_20_cr"] >= min_turnover_cr)
        & df["net_ret"].notna()
    ].copy()

    all_dates = np.sort(signals_df["date"].unique())
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    daily_pnl = np.zeros(len(all_dates), dtype=np.float64)

    # Active positions: list of dicts with exit_idx, symbol, sector
    active: list[dict] = []
    trades: list[dict] = []

    grouped = {d: grp for d, grp in eligible.groupby("date")}

    for d_idx, dt in enumerate(all_dates):
        # Release positions that exited on or before today
        active = [pos for pos in active if pos["exit_idx"] > d_idx]

        if dt not in grouped:
            continue

        slots_free = max_positions - len(active)
        if slots_free <= 0:
            continue

        held_symbols = {pos["symbol"] for pos in active}
        sector_counts: dict[str, int] = {}
        for pos in active:
            sector_counts[pos["sector"]] = sector_counts.get(pos["sector"], 0) + 1

        day_cands = grouped[dt]
        for row in day_cands.itertuples(index=False):
            if slots_free <= 0:
                break
            if row.symbol in held_symbols:
                continue
            if sector_counts.get(row.sector, 0) >= max_per_sector:
                continue

            h_days = int(max(1, min(horizon, round(row.hold_days))))
            exit_idx = min(len(all_dates) - 1, d_idx + h_days)

            active.append({"symbol": row.symbol, "sector": row.sector, "exit_idx": exit_idx})
            held_symbols.add(row.symbol)
            sector_counts[row.sector] = sector_counts.get(row.sector, 0) + 1
            slots_free -= 1

            # Book realized return evenly across holding days for realistic equity curve & drawdown
            slot_weight = 1.0 / max_positions
            span = max(1, exit_idx - d_idx)
            daily_contrib = (row.net_ret * slot_weight) / span
            daily_pnl[d_idx + 1 : exit_idx + 1] += daily_contrib

            trades.append(
                {
                    "date": row.date,
                    "symbol": row.symbol,
                    "sector": row.sector,
                    "p_hit": float(row.p_hit),
                    "pred_mae": float(row.pred_mae),
                    "ev_score": float(row.ev_score),
                    "net_ret": float(row.net_ret),
                    "hold_days": h_days,
                    "exit_reason": row.exit_reason,
                }
            )

    if not trades:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "target_hit_rate": 0.0,
            "stop_hit_rate": 0.0,
            "avg_net_ret": 0.0,
            "profit_factor": 0.0,
            "cagr": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "bench_cagr": 0.0,
            "bench_max_dd": 0.0,
        }

    tdf = pd.DataFrame(trades)
    wins = tdf[tdf["net_ret"] > 0]["net_ret"].sum()
    losses = -tdf[tdf["net_ret"] < 0]["net_ret"].sum()
    pf = float(wins / (losses + 1e-8))

    eq = np.cumprod(1.0 + daily_pnl)
    peak = np.maximum.accumulate(eq)
    dd = (eq / peak) - 1.0
    max_dd = float(dd.min())

    years = max(0.25, len(all_dates) / 252.0)
    cagr = float((eq[-1] ** (1.0 / years)) - 1.0)
    vol = float(np.std(daily_pnl) * np.sqrt(252.0))
    sharpe = float((np.mean(daily_pnl) * 252.0) / (vol + 1e-8))

    # Benchmark comparison over exact same dates
    b_sub = benchmark_df.set_index("date").reindex(all_dates)["close"].ffill().bfill()
    b_eq = (b_sub / b_sub.iloc[0]).to_numpy(dtype=np.float64)
    b_peak = np.maximum.accumulate(b_eq)
    b_max_dd = float(((b_eq / b_peak) - 1.0).min())
    b_cagr = float((b_eq[-1] ** (1.0 / years)) - 1.0)

    return {
        "trades": int(len(tdf)),
        "win_rate": round(float((tdf["net_ret"] > 0).mean()), 4),
        "target_hit_rate": round(float((tdf["exit_reason"] == "target").mean()), 4),
        "stop_hit_rate": round(float((tdf["exit_reason"] == "stop").mean()), 4),
        "avg_net_ret": round(float(tdf["net_ret"].mean()), 4),
        "profit_factor": round(pf, 3),
        "cagr": round(cagr, 4),
        "sharpe": round(sharpe, 3),
        "max_dd": round(max_dd, 4),
        "bench_cagr": round(b_cagr, 4),
        "bench_max_dd": round(b_max_dd, 4),
    }


def predict_with_bundle(bundle: dict, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate calibrated p_hit, pred_mae, and net ev_score using the trained fold ensemble."""
    raw_probs = np.zeros(len(X), dtype=np.float64)
    pred_maes = np.zeros(len(X), dtype=np.float64)

    n_models = len(bundle["fold_models"])
    for m in bundle["fold_models"]:
        p_lgb = m["lgb_clf"].predict_proba(X)[:, 1]
        p_xgb = m["xgb_clf"].predict_proba(X)[:, 1]
        p_cat = m["cat_clf"].predict_proba(X)[:, 1]
        raw_probs += (0.35 * p_lgb + 0.35 * p_xgb + 0.30 * p_cat) / n_models

        mae_lgb = m["lgb_mae"].predict(X)
        mae_xgb = m["xgb_mae"].predict(X)
        pred_maes += (0.50 * mae_lgb + 0.50 * mae_xgb) / n_models

    cal_probs = bundle["calibrator"].predict(raw_probs)

    target_pct = bundle["target_pct"]
    stop_pct = bundle["stop_pct"]
    cost = bundle["round_trip_cost"]
    expected_loss = np.clip(pred_maes, -stop_pct, -0.03)
    ev_score = cal_probs * (target_pct - cost) + (1.0 - cal_probs) * (expected_loss - cost)
    return cal_probs, pred_maes, ev_score


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 3A: Supervised Ensemble Training, Calibration & OOS Backtest.")
    parser.add_argument("--start-date", type=str, default="2010-01-01")
    parser.add_argument("--round-trip-cost", type=float, default=0.004, help="Total round-trip cost+slippage (0.004 = 0.40%)")
    parser.add_argument("--min-turnover-cr", type=float, default=5.0, help="Min 20d median turnover in Rs Crores")
    parser.add_argument("--max-positions", type=int, default=10)
    parser.add_argument("--evaluate-holdout", action="store_true", help="Unlock & score final holdout once frozen")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    if not SELECTED_JSON.exists():
        raise FileNotFoundError(f"Missing {SELECTED_JSON}. Run Step 2A first.")

    sel_cfg = json.loads(SELECTED_JSON.read_text())
    feature_cols: list[str] = sel_cfg["selected_features"]
    horizon = int(sel_cfg.get("horizon_sessions", 22))
    target_pct = float(sel_cfg.get("target_pct", 0.20))
    stop_pct = float(sel_cfg.get("stop_pct", 0.08))
    holdout_cutoff = pd.Timestamp(sel_cfg["holdout_locked_from"])
    start_ts = pd.Timestamp(args.start_date)

    industry_map = load_industry_map(UNIVERSE_CSV)
    benchmark_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date")

    print(f"1/5 Loading feature & label store ({len(feature_cols)} features)...", flush=True)
    feat_files = sorted(FEATURES_DIR.glob("*.parquet"))
    if not feat_files:
        raise FileNotFoundError(f"No parquet files found in {FEATURES_DIR}/. Run Step 2B first.")

    X_list, meta_list = [], []
    for fpath in feat_files:
        sym = fpath.stem
        lpath = LABELS_DIR / f"{sym}.parquet"
        rpath = RAW_STOCKS_DIR / f"{sym}.parquet"
        if not lpath.exists() or not rpath.exists():
            continue

        fdf = normalize_dates(pd.read_parquet(fpath))
        ldf = normalize_dates(pd.read_parquet(lpath, columns=["date", "y", "mfe", "mae"]))
        rdf = normalize_dates(pd.read_parquet(rpath))
        outcomes = compute_realized_trade_outcomes(
            rdf,
            horizon=horizon,
            target_pct=target_pct,
            stop_pct=stop_pct,
            round_trip_cost=args.round_trip_cost,
        )

        merged = fdf.merge(ldf, on="date", how="inner").merge(outcomes, on="date", how="inner")
        merged = merged.loc[(merged["date"] >= start_ts) & merged["y"].notna()].reset_index(drop=True)
        if merged.empty:
            continue

        meta = pd.DataFrame(
            {
                "date": merged["date"],
                "symbol": sym,
                "sector": industry_map.get(sym, "Unknown"),
                "y": merged["y"].to_numpy(dtype=np.int32),
                "mfe": merged["mfe"].to_numpy(dtype=np.float32),
                "mae": merged["mae"].to_numpy(dtype=np.float32),
                "med_to_20_cr": merged["med_to_20_cr"].to_numpy(dtype=np.float32),
                "net_ret": merged["net_ret"].to_numpy(dtype=np.float32),
                "hold_days": merged["hold_days"].to_numpy(dtype=np.float32),
                "exit_reason": merged["exit_reason"].to_numpy(),
            }
        )
        meta_list.append(meta)
        X_list.append(merged[feature_cols].astype(np.float32))

    X_all = pd.concat(X_list, ignore_index=True)
    meta_all = pd.concat(meta_list, ignore_index=True)
    del X_list, meta_list
    gc.collect()

    res_mask = (meta_all["date"] < holdout_cutoff).to_numpy()
    ho_mask = (meta_all["date"] >= holdout_cutoff).to_numpy()

    X_res = X_all.loc[res_mask].reset_index(drop=True)
    meta_res = meta_all.loc[res_mask].reset_index(drop=True)
    X_ho = X_all.loc[ho_mask].reset_index(drop=True)
    meta_ho = meta_all.loc[ho_mask].reset_index(drop=True)
    del X_all, meta_all
    gc.collect()

    y_res = meta_res["y"].to_numpy(dtype=np.int32)
    mae_res = meta_res["mae"].to_numpy(dtype=np.float32)
    base_rate = float(y_res.mean())
    print(
        f"Research set: {len(X_res):,} rows (base hit rate {base_rate:.2%}) | "
        f"Holdout set ({holdout_cutoff.date()}+): {len(X_ho):,} rows",
        flush=True,
    )

    # =========================================================================
    # 2/5 Purged Expanding-Window Ensemble Training (LightGBM + XGBoost + CatBoost)
    # =========================================================================
    print("2/5 Training 5-fold purged LightGBM + XGBoost + CatBoost ensemble...", flush=True)
    folds = build_purged_folds(meta_res["date"], n_folds=5, purge_days=horizon, embargo_days=5)

    oos_indices = []
    oos_raw_probs = []
    oos_pred_maes = []
    fold_models = []
    fold_summary = []

    for f_i, (tr_idx, va_idx) in enumerate(folds):
        X_tr, y_tr, mae_tr = X_res.iloc[tr_idx], y_res[tr_idx], mae_res[tr_idx]
        X_va, y_va, mae_va = X_res.iloc[va_idx], y_res[va_idx], mae_res[va_idx]

        # Mild exponential recency weighting so recent market dynamics carry slightly higher weight
        tr_dates = meta_res["date"].iloc[tr_idx]
        age_years = (tr_dates.max() - tr_dates).dt.days.to_numpy(dtype=np.float64) / 365.25
        sample_w = np.exp(-0.05 * age_years)

        # 1. LightGBM Classifier (subsample_freq=1 activates row bagging in LightGBM 4.x)
        lgb_clf = lgb.LGBMClassifier(
            n_estimators=450,
            learning_rate=0.025,
            num_leaves=31,
            max_depth=6,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.45,
            min_child_samples=120,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42 + f_i,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_clf.fit(
            X_tr,
            y_tr,
            sample_weight=sample_w,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        p_lgb = lgb_clf.predict_proba(X_va)[:, 1]

        # 2. XGBoost Classifier
        xgb_clf = xgb.XGBClassifier(
            n_estimators=450,
            learning_rate=0.025,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.45,
            min_child_weight=60,
            reg_alpha=1.0,
            reg_lambda=5.0,
            tree_method="hist",
            eval_metric="aucpr",
            early_stopping_rounds=40,
            random_state=142 + f_i,
            n_jobs=-1,
        )
        xgb_clf.fit(X_tr, y_tr, sample_weight=sample_w, eval_set=[(X_va, y_va)], verbose=False)
        p_xgb = xgb_clf.predict_proba(X_va)[:, 1]

        # 3. CatBoost Classifier (symmetric oblivious trees for structural diversity)
        cat_clf = CatBoostClassifier(
            iterations=500,
            learning_rate=0.035,
            depth=6,
            l2_leaf_reg=8.0,
            eval_metric="PRAUC",
            random_seed=242 + f_i,
            thread_count=-1,
            verbose=False,
        )
        cat_clf.fit(
            X_tr,
            y_tr,
            sample_weight=sample_w,
            eval_set=(X_va, y_va),
            early_stopping_rounds=40,
            verbose=False,
        )
        p_cat = cat_clf.predict_proba(X_va)[:, 1]

        # 4. Auxiliary Downside MAE Regressors (LightGBM + XGBoost)
        lgb_mae = lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            min_child_samples=120,
            reg_lambda=5.0,
            random_state=342 + f_i,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_mae.fit(
            X_tr,
            mae_tr,
            sample_weight=sample_w,
            eval_set=[(X_va, mae_va)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )

        xgb_mae = xgb.XGBRegressor(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.5,
            min_child_weight=60,
            reg_lambda=5.0,
            tree_method="hist",
            early_stopping_rounds=30,
            random_state=442 + f_i,
            n_jobs=-1,
        )
        xgb_mae.fit(X_tr, mae_tr, sample_weight=sample_w, eval_set=[(X_va, mae_va)], verbose=False)

        p_blend = 0.35 * p_lgb + 0.35 * p_xgb + 0.30 * p_cat
        mae_blend = 0.50 * lgb_mae.predict(X_va) + 0.50 * xgb_mae.predict(X_va)

        pr_lgb = average_precision_score(y_va, p_lgb)
        pr_xgb = average_precision_score(y_va, p_xgb)
        pr_cat = average_precision_score(y_va, p_cat)
        pr_ens = average_precision_score(y_va, p_blend)
        roc_ens = roc_auc_score(y_va, p_blend)

        oos_indices.append(va_idx)
        oos_raw_probs.append(p_blend)
        oos_pred_maes.append(mae_blend)

        fold_models.append(
            {
                "lgb_clf": lgb_clf,
                "xgb_clf": xgb_clf,
                "cat_clf": cat_clf,
                "lgb_mae": lgb_mae,
                "xgb_mae": xgb_mae,
            }
        )
        fold_summary.append(
            {
                "fold": f_i + 1,
                "val_start": str(meta_res["date"].iloc[va_idx].min().date()),
                "val_end": str(meta_res["date"].iloc[va_idx].max().date()),
                "pr_lgb": round(float(pr_lgb), 4),
                "pr_xgb": round(float(pr_xgb), 4),
                "pr_cat": round(float(pr_cat), 4),
                "pr_ens": round(float(pr_ens), 4),
                "roc_ens": round(float(roc_ens), 4),
            }
        )
        print(
            f"  Fold {f_i+1} ({fold_summary[-1]['val_start']} -> {fold_summary[-1]['val_end']}): "
            f"PR-AUC LGB={pr_lgb:.4f}, XGB={pr_xgb:.4f}, CAT={pr_cat:.4f} | ENS={pr_ens:.4f} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    # =========================================================================
    # 3/5 Out-of-Fold Probability Calibration & Threshold Optimization
    # =========================================================================
    print("3/5 Fitting out-of-fold Isotonic calibrator & optimizing entry threshold...", flush=True)
    oos_idx_all = np.concatenate(oos_indices)
    raw_p_all = np.concatenate(oos_raw_probs)
    pred_mae_all = np.concatenate(oos_pred_maes)
    y_oos = y_res[oos_idx_all]

    # Fit isotonic calibrator using cross-fitted OOS predictions (split first 60% OOS to fit, 40% to verify)
    split_pt = int(len(raw_p_all) * 0.60)
    calibrator = IsotonicRegression(y_min=0.001, y_max=0.95, out_of_bounds="clip")
    calibrator.fit(raw_p_all[:split_pt], y_oos[:split_pt])
    cal_p_all = calibrator.predict(raw_p_all)

    brier_raw = float(brier_score_loss(y_oos[split_pt:], raw_p_all[split_pt:]))
    brier_cal = float(brier_score_loss(y_oos[split_pt:], cal_p_all[split_pt:]))
    print(f"  Calibration Brier score (OOS check): raw={brier_raw:.5f} -> calibrated={brier_cal:.5f}", flush=True)

    # Refit calibrator on full OOS validation predictions for production inference
    calibrator.fit(raw_p_all, y_oos)
    cal_p_all = calibrator.predict(raw_p_all)

    expected_loss = np.clip(pred_mae_all, -stop_pct, -0.03)
    ev_all = cal_p_all * (target_pct - args.round_trip_cost) + (1.0 - cal_p_all) * (
        expected_loss - args.round_trip_cost
    )

    oos_df = meta_res.iloc[oos_idx_all].copy().reset_index(drop=True)
    oos_df["p_hit"] = cal_p_all
    oos_df["pred_mae"] = pred_mae_all
    oos_df["ev_score"] = ev_all

    # Threshold sweep on OOS folds (require at least 40 trades for statistical reliability)
    candidate_thresholds = [0.18, 0.22, 0.25, 0.28, 0.30, 0.33, 0.36, 0.40]
    sweep_rows = []
    best_thresh = 0.28
    best_obj = -1e9

    for th in candidate_thresholds:
        sim = simulate_portfolio(
            oos_df,
            benchmark_df,
            prob_threshold=th,
            max_mae_limit=-0.075,
            min_turnover_cr=args.min_turnover_cr,
            max_positions=args.max_positions,
            horizon=horizon,
        )
        sweep_rows.append({"threshold": th, **sim})
        # Objective: balance Sharpe, Profit Factor, and sufficient trade count
        if sim["trades"] >= 40:
            obj = sim["sharpe"] + 0.5 * min(sim["profit_factor"], 3.0) + 2.0 * sim["avg_net_ret"]
            if obj > best_obj:
                best_obj = obj
                best_thresh = th

    best_oos_sim = next(r for r in sweep_rows if r["threshold"] == best_thresh)
    print(
        f"4/5 Selected OOS threshold p_hit >= {best_thresh:.2f}: "
        f"Trades={best_oos_sim['trades']}, WinRate={best_oos_sim['win_rate']:.2%}, "
        f"AvgNetRet={best_oos_sim['avg_net_ret']:.2%}, PF={best_oos_sim['profit_factor']:.2f}, "
        f"Sharpe={best_oos_sim['sharpe']:.2f}, MaxDD={best_oos_sim['max_dd']:.2%}",
        flush=True,
    )

    # Save production ensemble bundle & config
    bundle = {
        "feature_cols": feature_cols,
        "horizon": horizon,
        "target_pct": target_pct,
        "stop_pct": stop_pct,
        "round_trip_cost": args.round_trip_cost,
        "fold_models": fold_models,
        "calibrator": calibrator,
    }
    joblib.dump(bundle, MODELS_DIR / "step3_ensemble.joblib", compress=3)

    step3_cfg = {
        "selected_threshold": best_thresh,
        "max_mae_limit": -0.075,
        "min_turnover_cr": args.min_turnover_cr,
        "max_positions": args.max_positions,
        "max_per_sector": 2,
        "horizon_sessions": horizon,
        "target_pct": target_pct,
        "stop_pct": stop_pct,
        "round_trip_cost": args.round_trip_cost,
        "holdout_locked_from": str(holdout_cutoff.date()),
        "oos_best_metrics": best_oos_sim,
    }
    (ARTIFACTS_DIR / "step3_config.json").write_text(json.dumps(step3_cfg, indent=2))

    # =========================================================================
    # 5/5 Optional Final Holdout Evaluation (Only when explicitly unlocked)
    # =========================================================================
    holdout_sim = None
    holdout_pr_auc = None
    if args.evaluate_holdout and len(X_ho) > 0:
        print(f"5/5 EVALUATING UNTOUCHED HOLDOUT ({holdout_cutoff.date()} to {meta_ho['date'].max().date()})...", flush=True)
        ho_p, ho_mae, ho_ev = predict_with_bundle(bundle, X_ho)
        ho_df = meta_ho.copy()
        ho_df["p_hit"] = ho_p
        ho_df["pred_mae"] = ho_mae
        ho_df["ev_score"] = ho_ev
        holdout_pr_auc = float(average_precision_score(ho_df["y"].to_numpy(), ho_p))
        holdout_sim = simulate_portfolio(
            ho_df,
            benchmark_df,
            prob_threshold=best_thresh,
            max_mae_limit=-0.075,
            min_turnover_cr=args.min_turnover_cr,
            max_positions=args.max_positions,
            horizon=horizon,
        )
    else:
        print("5/5 Holdout period kept LOCKED (pass --evaluate-holdout once model choices are frozen).", flush=True)

    # Write comprehensive Markdown report
    lines = [
        "# Step 3A Supervised Ensemble & Portfolio Backtest Report",
        f"- **Runtime:** {time.time() - t0:.1f}s",
        f"- **Features used:** {len(feature_cols)}",
        f"- **Target / Stop / Horizon:** +{target_pct:.0%} / -{stop_pct:.0%} within {horizon} sessions (t+1 Open entry)",
        f"- **Friction assumed:** {args.round_trip_cost:.2%} round-trip (STT + charges + slippage)",
        f"- **Base +20% / -8% hit rate:** {base_rate:.2%}",
        f"- **Selected Probability Gate:** `p_hit >= {best_thresh:.2f}` & `pred_mae >= -7.5%` & `Turnover >= ₹{args.min_turnover_cr:.1f} Cr`",
        "",
        "## 1. Purged Walk-Forward Model Comparison (OOS PR-AUC)",
        "| Fold | Validation Window | LightGBM | XGBoost | CatBoost | Blended Ensemble | Ensemble ROC-AUC |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for f in fold_summary:
        lines.append(
            f"| {f['fold']} | {f['val_start']} to {f['val_end']} | "
            f"{f['pr_lgb']:.4f} | {f['pr_xgb']:.4f} | {f['pr_cat']:.4f} | "
            f"**{f['pr_ens']:.4f}** | {f['roc_ens']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Out-of-Sample Portfolio Threshold Sweep (Max 10 Slots, Max 2/Sector)",
            "| Threshold (`p_hit`) | Trades | Win Rate | +20% Hit | -8% Stop | Avg Net Ret | Profit Factor | CAGR | Sharpe | Max DD | Nifty CAGR | Nifty Max DD |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in sweep_rows:
        mark = " **" if r["threshold"] == best_thresh else ""
        lines.append(
            f"| {r['threshold']:.2f}{mark} | {r['trades']} | {r['win_rate']:.1%} | "
            f"{r['target_hit_rate']:.1%} | {r['stop_hit_rate']:.1%} | {r['avg_net_ret']:.2%} | "
            f"{r['profit_factor']:.2f} | {r['cagr']:.1%} | {r['sharpe']:.2f} | "
            f"{r['max_dd']:.1%} | {r['bench_cagr']:.1%} | {r['bench_max_dd']:.1%} |"
        )

    if holdout_sim is not None:
        lines.extend(
            [
                "",
                f"## 3. Untouched Holdout Evaluation ({holdout_cutoff.date()} to {meta_ho['date'].max().date()})",
                f"- **Holdout Ensemble PR-AUC:** {holdout_pr_auc:.4f} (vs {meta_ho['y'].mean():.2%} holdout base rate)",
                f"- **Trades:** {holdout_sim['trades']} | **Win Rate:** {holdout_sim['win_rate']:.1%} "
                f"(+20% Hit: {holdout_sim['target_hit_rate']:.1%}, -8% Stop: {holdout_sim['stop_hit_rate']:.1%})",
                f"- **Avg Net Return / Trade:** {holdout_sim['avg_net_ret']:.2%} | **Profit Factor:** {holdout_sim['profit_factor']:.2f}",
                f"- **Portfolio CAGR:** {holdout_sim['cagr']:.1%} (Nifty: {holdout_sim['bench_cagr']:.1%}) | "
                f"**Sharpe:** {holdout_sim['sharpe']:.2f} | **Max DD:** {holdout_sim['max_dd']:.1%} (Nifty: {holdout_sim['bench_max_dd']:.1%})",
            ]
        )
    else:
        lines.extend(
            [
                "",
                f"## 3. Holdout Status: LOCKED (`{holdout_cutoff.date()}` onward)",
                "Re-run Step 3A with `evaluate_holdout: true` only after your model and threshold settings are frozen.",
            ]
        )

    (ARTIFACTS_DIR / "step3_report.md").write_text("\n".join(lines))
    print(f"Done in {time.time() - t0:.1f}s! Saved model bundle and report to {MODELS_DIR}/ and {ARTIFACTS_DIR}/", flush=True)


if __name__ == "__main__":
    main()
