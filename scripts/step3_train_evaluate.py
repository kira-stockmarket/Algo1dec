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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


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
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
FEATURES_DIR = Path("data/features/stocks")
LABELS_DIR = Path("data/labels/stocks")
SELECTED_JSON = Path("artifacts/selected_features.json")

MODELS_DIR = Path("models")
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


def add_regime_adaptive_cols(
    df: pd.DataFrame,
    prior_daily_mean: pd.Series | None = None,
    window: int = 252,
) -> pd.DataFrame:
    """
    Strictly point-in-time regime baseline and cross-sectional rank:
      - regime_p_base: trailing 252d mean of daily cross-sectional mean(p_hit)
      - rel_lift: p_hit / max(regime_p_base, 0.02)
      - cs_rank: daily rank of p_hit (1 = strongest setup on date t)
    """
    out = df.copy()
    cur_daily = out.groupby("date")["p_hit"].mean().sort_index()
    if prior_daily_mean is not None and not prior_daily_mean.empty:
        prior_only = prior_daily_mean.loc[prior_daily_mean.index < cur_daily.index.min()]
        full_daily = pd.concat([prior_only, cur_daily]).sort_index()
    else:
        full_daily = cur_daily

    roll_mean = full_daily.rolling(window, min_periods=1).mean()
    out["regime_p_base"] = out["date"].map(roll_mean).astype(np.float32)
    out["rel_lift"] = (out["p_hit"] / np.maximum(out["regime_p_base"], 0.02)).astype(np.float32)
    out["cs_rank"] = out.groupby("date")["p_hit"].rank(ascending=False, method="first").astype(np.int32)
    return out


def compute_realized_trade_outcomes(
    raw_df: pd.DataFrame,
    horizon: int = 22,
    target_pct: float = 0.20,
    stop_pct: float = 0.08,
    round_trip_cost: float = 0.004,
) -> pd.DataFrame:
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


def simulate_portfolio_adaptive(
    signals_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    lift_mult: float,
    top_n_per_day: int = 3,
    min_ev: float = 0.005,
    max_mae_limit: float = -0.095,
    min_turnover_cr: float = 5.0,
    max_positions: int = 6,
    max_per_sector: int = 2,
    horizon: int = 22,
) -> dict:
    df = signals_df.sort_values(["date", "ev_score"], ascending=[True, False]).copy()
    eligible = df[
        (df["cs_rank"] <= top_n_per_day)
        & (df["rel_lift"] >= lift_mult)
        & (df["ev_score"] >= min_ev)
        & (df["pred_mae"] >= max_mae_limit)
        & (df["med_to_20_cr"] >= min_turnover_cr)
        & df["net_ret"].notna()
    ].copy()

    all_dates = np.sort(signals_df["date"].unique())
    daily_pnl = np.zeros(len(all_dates), dtype=np.float64)

    active: list[dict] = []
    trades: list[dict] = []
    grouped = {d: grp for d, grp in eligible.groupby("date")}

    for d_idx, dt in enumerate(all_dates):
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

        for row in grouped[dt].itertuples(index=False):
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

            slot_weight = 1.0 / max_positions
            span = max(1, exit_idx - d_idx)
            daily_pnl[d_idx + 1 : exit_idx + 1] += (row.net_ret * slot_weight) / span

            trades.append(
                {
                    "date": row.date,
                    "symbol": row.symbol,
                    "sector": row.sector,
                    "p_hit": float(row.p_hit),
                    "rel_lift": float(row.rel_lift),
                    "pred_mae": float(row.pred_mae),
                    "ev_score": float(row.ev_score),
                    "net_ret": float(row.net_ret),
                    "hold_days": h_days,
                    "exit_reason": row.exit_reason,
                }
            )

    years = max(0.25, len(all_dates) / 252.0)
    b_sub = benchmark_df.set_index("date").reindex(all_dates)["close"].ffill().bfill()
    b_eq = (b_sub / b_sub.iloc[0]).to_numpy(dtype=np.float64)
    b_peak = np.maximum.accumulate(b_eq)
    b_max_dd = float(((b_eq / b_peak) - 1.0).min())
    b_cagr = float((b_eq[-1] ** (1.0 / years)) - 1.0)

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
            "bench_cagr": round(b_cagr, 4),
            "bench_max_dd": round(b_max_dd, 4),
        }

    tdf = pd.DataFrame(trades)
    wins = tdf[tdf["net_ret"] > 0]["net_ret"].sum()
    losses = -tdf[tdf["net_ret"] < 0]["net_ret"].sum()
    pf = float(wins / (losses + 1e-8))

    eq = np.cumprod(1.0 + daily_pnl)
    peak = np.maximum.accumulate(eq)
    max_dd = float(((eq / peak) - 1.0).min())

    cagr = float((eq[-1] ** (1.0 / years)) - 1.0)
    vol = float(np.std(daily_pnl) * np.sqrt(252.0))
    sharpe = float((np.mean(daily_pnl) * 252.0) / (vol + 1e-8))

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


def predict_with_prod_bundle(bundle: dict, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict using the single full-window production ensemble (no multi-era variance shrinkage)."""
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
    parser = argparse.ArgumentParser(description="Step 3A v2: Full-Window Production Model + Regime-Adaptive Gate.")
    parser.add_argument("--start-date", type=str, default="2010-01-01")
    parser.add_argument("--round-trip-cost", type=float, default=0.004)
    parser.add_argument("--min-turnover-cr", type=float, default=5.0)
    parser.add_argument("--max-positions", type=int, default=6)
    parser.add_argument("--max-mae-limit", type=float, default=-0.095)
    parser.add_argument("--top-n-per-day", type=int, default=3)
    parser.add_argument("--min-ev", type=float, default=0.005)
    parser.add_argument("--evaluate-holdout", action="store_true")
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

    print(f"1/6 Loading feature & label store ({len(feature_cols)} features)...", flush=True)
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
    # 2/6 Purged Walk-Forward Validation (to calibrate & size final trees)
    # =========================================================================
    print("2/6 Running 5-fold purged LightGBM + XGBoost + CatBoost validation...", flush=True)
    folds = build_purged_folds(meta_res["date"], n_folds=5, purge_days=horizon, embargo_days=5)

    oos_indices, oos_raw_probs, oos_pred_maes = [], [], []
    best_iters = {"lgb_clf": [], "xgb_clf": [], "cat_clf": [], "lgb_mae": [], "xgb_mae": []}
    fold_summary = []

    for f_i, (tr_idx, va_idx) in enumerate(folds):
        X_tr, y_tr, mae_tr = X_res.iloc[tr_idx], y_res[tr_idx], mae_res[tr_idx]
        X_va, y_va, mae_va = X_res.iloc[va_idx], y_res[va_idx], mae_res[va_idx]

        tr_dates = meta_res["date"].iloc[tr_idx]
        age_years = (tr_dates.max() - tr_dates).dt.days.to_numpy(dtype=np.float64) / 365.25
        sample_w = np.exp(-0.05 * age_years)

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
            X_tr, y_tr, sample_weight=sample_w, eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        p_lgb = lgb_clf.predict_proba(X_va)[:, 1]
        best_iters["lgb_clf"].append(int(lgb_clf.best_iteration_ or 200))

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
        xgb_bi = getattr(xgb_clf, "best_iteration", None)
        best_iters["xgb_clf"].append(int(xgb_bi + 1) if xgb_bi is not None else 200)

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
            X_tr, y_tr, sample_weight=sample_w, eval_set=(X_va, y_va),
            early_stopping_rounds=40, verbose=False,
        )
        p_cat = cat_clf.predict_proba(X_va)[:, 1]
        cat_bi = cat_clf.get_best_iteration()
        best_iters["cat_clf"].append(int(cat_bi + 1) if (cat_bi is not None and cat_bi >= 0) else 250)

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
            X_tr, mae_tr, sample_weight=sample_w, eval_set=[(X_va, mae_va)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        best_iters["lgb_mae"].append(int(lgb_mae.best_iteration_ or 150))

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
        xm_bi = getattr(xgb_mae, "best_iteration", None)
        best_iters["xgb_mae"].append(int(xm_bi + 1) if xm_bi is not None else 150)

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
    # 3/6 Calibration & Regime-Adaptive Gate Sweep on OOS Folds
    # =========================================================================
    print("3/6 Calibrating OOS probabilities & sweeping regime-adaptive lift gate...", flush=True)
    oos_idx_all = np.concatenate(oos_indices)
    raw_p_all = np.concatenate(oos_raw_probs)
    pred_mae_all = np.concatenate(oos_pred_maes)
    y_oos = y_res[oos_idx_all]

    split_pt = int(len(raw_p_all) * 0.60)
    calibrator = LogisticRegression(C=1.0)
    calibrator.fit(to_logit(raw_p_all[:split_pt]), y_oos[:split_pt])
    cal_check = calibrator.predict_proba(to_logit(raw_p_all[split_pt:]))[:, 1]
    print(
        f"  Calibration Brier (OOS check): raw={brier_score_loss(y_oos[split_pt:], raw_p_all[split_pt:]):.5f} -> "
        f"cal={brier_score_loss(y_oos[split_pt:], cal_check):.5f}",
        flush=True,
    )

    calibrator.fit(to_logit(raw_p_all), y_oos)
    cal_p_all = calibrator.predict_proba(to_logit(raw_p_all))[:, 1]

    oos_df = meta_res.iloc[oos_idx_all].copy().reset_index(drop=True)
    non_target_mask = (oos_df["y"] == 0) & oos_df["net_ret"].notna()
    non_hit_net_ret = float(np.clip(oos_df.loc[non_target_mask, "net_ret"].mean(), -stop_pct, -0.015))
    ev_all = cal_p_all * (target_pct - args.round_trip_cost) + (1.0 - cal_p_all) * non_hit_net_ret

    oos_df["p_hit"] = cal_p_all
    oos_df["pred_mae"] = pred_mae_all
    oos_df["ev_score"] = ev_all
    oos_df = add_regime_adaptive_cols(oos_df, window=252)
    oos_daily_mean = oos_df.groupby("date")["p_hit"].mean().sort_index()

    candidate_lifts = [1.8, 2.0, 2.2, 2.5, 2.8, 3.0, 3.2]
    sweep_rows = []
    best_lift = 2.5
    best_obj = -1e9

    for lm in candidate_lifts:
        sim = simulate_portfolio_adaptive(
            oos_df,
            benchmark_df,
            lift_mult=lm,
            top_n_per_day=args.top_n_per_day,
            min_ev=args.min_ev,
            max_mae_limit=args.max_mae_limit,
            min_turnover_cr=args.min_turnover_cr,
            max_positions=args.max_positions,
            horizon=horizon,
        )
        sweep_rows.append({"lift_mult": lm, **sim})
        if sim["trades"] >= 80:
            obj = sim["sharpe"] + 4.0 * sim["cagr"] + 0.4 * min(sim["profit_factor"], 3.0)
            if obj > best_obj:
                best_obj = obj
                best_lift = lm

    best_oos_sim = next(r for r in sweep_rows if r["lift_mult"] == best_lift)
    print(
        f"4/6 Selected OOS adaptive gate (top {args.top_n_per_day}/day, rel_lift >= {best_lift:.1f}x, EV >= {args.min_ev:.2%}): "
        f"Trades={best_oos_sim['trades']}, WinRate={best_oos_sim['win_rate']:.1%}, "
        f"AvgNetRet={best_oos_sim['avg_net_ret']:.2%}, PF={best_oos_sim['profit_factor']:.2f}, "
        f"CAGR={best_oos_sim['cagr']:.1%}, Sharpe={best_oos_sim['sharpe']:.2f}, MaxDD={best_oos_sim['max_dd']:.1%}",
        flush=True,
    )

    # =========================================================================
    # 5/6 Fit Single Full-Window Production Model on All Research Data
    # =========================================================================
    prod_iters = {k: max(60, int(np.median(v))) for k, v in best_iters.items()}
    print(f"5/6 Training single full-window production ensemble (median OOS iters: {prod_iters})...", flush=True)

    full_age_years = (meta_res["date"].max() - meta_res["date"]).dt.days.to_numpy(dtype=np.float64) / 365.25
    full_w = np.exp(-0.05 * full_age_years)

    prod_lgb_clf = lgb.LGBMClassifier(
        n_estimators=prod_iters["lgb_clf"],
        learning_rate=0.025,
        num_leaves=31,
        max_depth=6,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.45,
        min_child_samples=120,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=1001,
        n_jobs=-1,
        verbose=-1,
    )
    prod_lgb_clf.fit(X_res, y_res, sample_weight=full_w)

    prod_xgb_clf = xgb.XGBClassifier(
        n_estimators=prod_iters["xgb_clf"],
        learning_rate=0.025,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.45,
        min_child_weight=60,
        reg_alpha=1.0,
        reg_lambda=5.0,
        tree_method="hist",
        random_state=1002,
        n_jobs=-1,
    )
    prod_xgb_clf.fit(X_res, y_res, sample_weight=full_w)

    prod_cat_clf = CatBoostClassifier(
        iterations=prod_iters["cat_clf"],
        learning_rate=0.035,
        depth=6,
        l2_leaf_reg=8.0,
        random_seed=1003,
        thread_count=-1,
        verbose=False,
    )
    prod_cat_clf.fit(X_res, y_res, sample_weight=full_w, verbose=False)

    prod_lgb_mae = lgb.LGBMRegressor(
        n_estimators=prod_iters["lgb_mae"],
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        min_child_samples=120,
        reg_lambda=5.0,
        random_state=1004,
        n_jobs=-1,
        verbose=-1,
    )
    prod_lgb_mae.fit(X_res, mae_res, sample_weight=full_w)

    prod_xgb_mae = xgb.XGBRegressor(
        n_estimators=prod_iters["xgb_mae"],
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.5,
        min_child_weight=60,
        reg_lambda=5.0,
        tree_method="hist",
        random_state=1005,
        n_jobs=-1,
    )
    prod_xgb_mae.fit(X_res, mae_res, sample_weight=full_w)

    bundle = {
        "version": "v2_full_window_adaptive",
        "feature_cols": feature_cols,
        "horizon": horizon,
        "target_pct": target_pct,
        "stop_pct": stop_pct,
        "round_trip_cost": args.round_trip_cost,
        "non_hit_net_ret": non_hit_net_ret,
        "prod_model": {
            "lgb_clf": prod_lgb_clf,
            "xgb_clf": prod_xgb_clf,
            "cat_clf": prod_cat_clf,
            "lgb_mae": prod_lgb_mae,
            "xgb_mae": prod_xgb_mae,
        },
        "calibrator": calibrator,
    }
    joblib.dump(bundle, MODELS_DIR / "step3_ensemble.joblib", compress=3)

    step3_cfg = {
        "version": "v2_full_window_adaptive",
        "selected_lift_mult": best_lift,
        "top_n_per_day": args.top_n_per_day,
        "min_ev": args.min_ev,
        "max_mae_limit": args.max_mae_limit,
        "min_turnover_cr": args.min_turnover_cr,
        "max_positions": args.max_positions,
        "max_per_sector": 2,
        "regime_window_days": 252,
        "oos_mean_p_hit": round(float(oos_df["p_hit"].mean()), 5),
        "horizon_sessions": horizon,
        "target_pct": target_pct,
        "stop_pct": stop_pct,
        "round_trip_cost": args.round_trip_cost,
        "non_hit_net_ret": round(non_hit_net_ret, 5),
        "prod_iters": prod_iters,
        "holdout_locked_from": str(holdout_cutoff.date()),
        "oos_best_metrics": best_oos_sim,
    }
    (ARTIFACTS_DIR / "step3_config.json").write_text(json.dumps(step3_cfg, indent=2))

    # =========================================================================
    # 6/6 Optional Holdout Verification
    # =========================================================================
    holdout_sim = None
    holdout_pr_auc = None
    if args.evaluate_holdout and len(X_ho) > 0:
        print(f"6/6 Evaluating holdout ({holdout_cutoff.date()} to {meta_ho['date'].max().date()})...", flush=True)
        ho_p, ho_mae, ho_ev = predict_with_prod_bundle(bundle, X_ho)
        ho_df = meta_ho.copy()
        ho_df["p_hit"] = ho_p
        ho_df["pred_mae"] = ho_mae
        ho_df["ev_score"] = ho_ev
        ho_df = add_regime_adaptive_cols(ho_df, prior_daily_mean=oos_daily_mean, window=252)

        holdout_pr_auc = float(average_precision_score(ho_df["y"].to_numpy(), ho_p))
        holdout_sim = simulate_portfolio_adaptive(
            ho_df,
            benchmark_df,
            lift_mult=best_lift,
            top_n_per_day=args.top_n_per_day,
            min_ev=args.min_ev,
            max_mae_limit=args.max_mae_limit,
            min_turnover_cr=args.min_turnover_cr,
            max_positions=args.max_positions,
            horizon=horizon,
        )
    else:
        print("6/6 Holdout evaluation skipped (pass --evaluate-holdout to run).", flush=True)

    lines = [
        "# Step 3A v2 Supervised Ensemble & Regime-Adaptive Backtest Report",
        f"- **Runtime:** {time.time() - t0:.1f}s",
        f"- **Production Model:** Single full-window LightGBM + XGBoost + CatBoost (`iters={prod_iters}`)",
        f"- **Target / Stop / Horizon:** +{target_pct:.0%} / -{stop_pct:.0%} within {horizon} sessions (t+1 Open entry)",
        f"- **Friction assumed:** {args.round_trip_cost:.2%} round-trip | **Empirical non-target return:** {non_hit_net_ret:.2%}",
        f"- **Base +20% / -8% hit rate:** {base_rate:.2%}",
        f"- **Selected Adaptive Gate:** `cs_rank <= {args.top_n_per_day}` & `rel_lift >= {best_lift:.1f}x` & `EV >= {args.min_ev:.2%}` & `pred_mae >= {args.max_mae_limit:.1%}` & `Turnover >= ₹{args.min_turnover_cr:.1f} Cr`",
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
            f"## 2. Out-of-Sample Regime-Adaptive Lift Sweep (Top {args.top_n_per_day}/Day, Max {args.max_positions} Slots, Max 2/Sector)",
            "| Lift Gate (`rel_lift`) | Trades | Win Rate | +20% Hit | -8% Stop | Avg Net Ret | Profit Factor | CAGR | Sharpe | Max DD | Nifty CAGR | Nifty Max DD |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in sweep_rows:
        mark = " **" if r["lift_mult"] == best_lift else ""
        lines.append(
            f"| {r['lift_mult']:.1f}x{mark} | {r['trades']} | {r['win_rate']:.1%} | "
            f"{r['target_hit_rate']:.1%} | {r['stop_hit_rate']:.1%} | {r['avg_net_ret']:.2%} | "
            f"{r['profit_factor']:.2f} | {r['cagr']:.1%} | {r['sharpe']:.2f} | "
            f"{r['max_dd']:.1%} | {r['bench_cagr']:.1%} | {r['bench_max_dd']:.1%} |"
        )

    if holdout_sim is not None:
        lines.extend(
            [
                "",
                f"## 3. Holdout Verification ({holdout_cutoff.date()} to {meta_ho['date'].max().date()})",
                f"- **Holdout Ensemble PR-AUC:** {holdout_pr_auc:.4f} (vs {meta_ho['y'].mean():.2%} holdout base rate)",
                f"- **Trades:** {holdout_sim['trades']} | **Win Rate:** {holdout_sim['win_rate']:.1%} "
                f"(+20% Hit: {holdout_sim['target_hit_rate']:.1%}, -8% Stop: {holdout_sim['stop_hit_rate']:.1%})",
                f"- **Avg Net Return / Trade:** {holdout_sim['avg_net_ret']:.2%} | **Profit Factor:** {holdout_sim['profit_factor']:.2f}",
                f"- **Portfolio CAGR:** {holdout_sim['cagr']:.1%} (Nifty: {holdout_sim['bench_cagr']:.1%}) | "
                f"**Sharpe:** {holdout_sim['sharpe']:.2f} | **Max DD:** {holdout_sim['max_dd']:.1%} (Nifty: {holdout_sim['bench_max_dd']:.1%})",
            ]
        )

    (ARTIFACTS_DIR / "step3_report.md").write_text("\n".join(lines))
    print(f"Done in {time.time() - t0:.1f}s! Saved v2 production model and report.", flush=True)


if __name__ == "__main__":
    main()
