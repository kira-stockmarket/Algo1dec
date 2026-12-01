import argparse
import gc
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import average_precision_score

from features.generator import generate_all_features
from features.market_context import (
    BENCHMARK_PARQUET,
    STOCKS_DIR,
    UNIVERSE_CSV,
    build_market_and_sector_context,
    normalize_dates,
)

ARTIFACTS_DIR = Path("artifacts")


def build_labels(
    df: pd.DataFrame,
    horizon: int = 22,
    target_pct: float = 0.20,
    stop_pct: float = 0.08,
) -> pd.DataFrame:
    """
    Point-in-time labels using next-session Open (t+1) as entry price.
    Conservative rule: if both stop (-stop_pct) and target (+target_pct) trigger on
    the same daily candle, stop is assumed to hit first (label = 0).
    """
    df = df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    n = len(df)
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)

    # Entry at t+1 Open
    entry = np.full(n, np.nan)
    entry[:-1] = o[1:]

    target_px = entry * (1.0 + target_pct)
    stop_px = entry * (1.0 - stop_pct)

    hit_target = np.zeros(n, dtype=bool)
    stopped = np.zeros(n, dtype=bool)
    max_h = np.full(n, -np.inf)
    min_l = np.full(n, np.inf)

    # Walk forward h = 1..horizon trading sessions (t+1 to t+horizon)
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

        # Target counts only if NOT stopped on or before this candle
        tgt_now = active & (~stop_now) & (hi_s >= target_px[:valid_len])
        hit_target[:valid_len] |= tgt_now

    y = hit_target.astype(np.float32)
    mfe = (max_h / entry) - 1.0
    mae = (min_l / entry) - 1.0

    # Last `horizon` rows do not have complete forward windows
    y[-horizon:] = np.nan
    mfe[-horizon:] = np.nan
    mae[-horizon:] = np.nan

    return pd.DataFrame(
        {"date": df["date"], "y": y, "mfe": mfe.astype(np.float32), "mae": mae.astype(np.float32)}
    )


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, frac: float = 0.05) -> float:
    k = max(10, int(len(y_true) * frac))
    top_idx = np.argpartition(scores, -k)[-k:]
    return float(np.mean(y_true[top_idx]))


def build_purged_folds(
    dates: pd.Series,
    n_folds: int = 4,
    purge_days: int = 22,
    embargo_days: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Chronological expanding-window folds with 22-session purge and 5-session embargo."""
    unique_dates = np.sort(dates.unique())
    total = len(unique_dates)
    # Use first 40% as minimum train, split remaining 60% into n_folds validation blocks
    init_train = int(total * 0.40)
    val_block = (total - init_train) // n_folds

    folds = []
    for i in range(n_folds):
        val_start_idx = init_train + i * val_block
        val_end_idx = min(total - 1, val_start_idx + val_block - 1)
        train_end_idx = max(0, val_start_idx - purge_days - embargo_days)

        train_cutoff = unique_dates[train_end_idx]
        val_start = unique_dates[val_start_idx]
        val_end = unique_dates[val_end_idx]

        tr_mask = (dates <= train_cutoff).to_numpy()
        va_mask = ((dates >= val_start) & (dates <= val_end)).to_numpy()
        if tr_mask.sum() > 1000 and va_mask.sum() > 500:
            folds.append((np.where(tr_mask)[0], np.where(va_mask)[0]))
    return folds


def univariate_pr_auc(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x)
    if mask.sum() < 500:
        return 0.0
    xv = x[mask]
    yv = y[mask]
    if np.std(xv) < 1e-8 or yv.sum() < 10:
        return 0.0
    # Check both directions since a feature can be negatively predictive
    p_pos = average_precision_score(yv, xv)
    p_neg = average_precision_score(yv, -xv)
    return float(max(p_pos, p_neg))


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2A: Build 1,425+ features and select top 200–400.")
    parser.add_argument("--start-date", type=str, default="2010-01-01")
    parser.add_argument("--holdout-months", type=int, default=18)
    parser.add_argument("--target-features", type=int, default=250)
    parser.add_argument("--horizon", type=int, default=22)
    parser.add_argument("--target-pct", type=float, default=0.20)
    parser.add_argument("--stop-pct", type=float, default=0.08)
    parser.add_argument("--corr-threshold", type=float, default=0.85)
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    start_ts = pd.Timestamp(args.start_date)

    print("1/6 Building market & sector context...")
    market_df, sector_dfs, industry_map = build_market_and_sector_context(
        STOCKS_DIR, BENCHMARK_PARQUET, UNIVERSE_CSV
    )

    print("2/6 Generating 1,425+ features and labels across Nifty 100...")
    stock_files = sorted(STOCKS_DIR.glob("*.parquet"))
    all_X, all_meta = [], []
    registry_rows: list[dict] = []

    for i, path in enumerate(stock_files):
        sym = path.stem
        sdf = normalize_dates(pd.read_parquet(path))
        sec_df = sector_dfs.get(industry_map.get(sym, ""), None)

        feats, reg = generate_all_features(
            sdf, market_df, sec_df, record_registry=(i == 0)
        )
        if i == 0:
            registry_rows = reg

        lbls = build_labels(
            sdf, horizon=args.horizon, target_pct=args.target_pct, stop_pct=args.stop_pct
        ).set_index("date")

        joined = feats.join(lbls, how="inner")
        joined = joined.loc[joined.index >= start_ts]
        joined = joined.dropna(subset=["y"])
        if joined.empty:
            continue

        meta = pd.DataFrame(
            {
                "date": joined.index.to_numpy(),
                "symbol": sym,
                "y": joined["y"].to_numpy(dtype=np.float32),
                "mfe": joined["mfe"].to_numpy(dtype=np.float32),
                "mae": joined["mae"].to_numpy(dtype=np.float32),
            }
        )
        all_meta.append(meta)
        all_X.append(joined.drop(columns=["y", "mfe", "mae"]).reset_index(drop=True))

    X_full = pd.concat(all_X, ignore_index=True)
    meta_full = pd.concat(all_meta, ignore_index=True)
    del all_X, all_meta
    gc.collect()

    # Keep final holdout period completely untouched
    max_date = meta_full["date"].max()
    holdout_cutoff = max_date - pd.DateOffset(months=args.holdout_months)
    res_mask = (meta_full["date"] < holdout_cutoff).to_numpy()
    X = X_full.loc[res_mask].reset_index(drop=True)
    meta = meta_full.loc[res_mask].reset_index(drop=True)
    del X_full, meta_full
    gc.collect()

    reg_df = pd.DataFrame(registry_rows).set_index("feature_id")
    reg_df["stage_status"] = "initial"
    reg_df["nan_rate"] = np.nan
    reg_df["cluster_id"] = -1
    reg_df["oos_pr_auc"] = np.nan
    reg_df["oos_stability"] = np.nan
    reg_df["ml_score"] = np.nan

    y = meta["y"].to_numpy(dtype=np.int32)
    base_rate = float(y.mean())
    print(
        f"Research dataset: {len(X):,} rows, {X.shape[1]} candidate features, "
        f"holdout locked from {holdout_cutoff.date()}, base hit rate: {base_rate:.2%}"
    )

    # =========================================================================
    # STAGE 1: Data-Quality Screening (~1,425 -> ~1,000)
    # =========================================================================
    print("3/6 Stage 1: Data-quality screening...")
    stage1_keep = []
    for col in X.columns:
        arr = X[col].to_numpy(dtype=np.float32)
        nan_rate = float(np.isnan(arr).mean())
        reg_df.loc[col, "nan_rate"] = nan_rate
        if nan_rate > 0.35:
            reg_df.loc[col, "stage_status"] = "dropped_stage1_nan"
            continue
        valid = arr[np.isfinite(arr)]
        if len(valid) < 1000 or np.std(valid) < 1e-7:
            reg_df.loc[col, "stage_status"] = "dropped_stage1_const"
            continue
        stage1_keep.append(col)
        reg_df.loc[col, "stage_status"] = "passed_stage1"

    print(f"Stage 1 passed: {len(stage1_keep)} / {X.shape[1]}")

    # =========================================================================
    # STAGE 2: Redundancy Screening via Hierarchical Correlation Clustering
    # =========================================================================
    print("4/6 Stage 2: Redundancy clustering...")
    # Sample up to 60k rows chronologically for fast correlation matrix
    rng = np.random.default_rng(42)
    sample_idx = np.sort(rng.choice(len(X), size=min(60_000, len(X)), replace=False))
    X_s1_sample = X.loc[sample_idx, stage1_keep]
    y_sample = y[sample_idx]

    # Quick univariate PR-AUC on sample to pick cluster representatives
    uni_scores = {c: univariate_pr_auc(X_s1_sample[c].to_numpy(), y_sample) for c in stage1_keep}

    corr = X_s1_sample.corr(method="spearman").abs().fillna(0.0).to_numpy()
    np.fill_diagonal(corr, 1.0)
    dist = np.clip(1.0 - corr, 0.0, 1.0)
    Z = linkage(squareform(dist, checks=False), method="average")
    clusters = fcluster(Z, t=1.0 - args.corr_threshold, criterion="distance")

    cluster_map: dict[int, list[str]] = {}
    for col, cid in zip(stage1_keep, clusters):
        reg_df.loc[col, "cluster_id"] = int(cid)
        cluster_map.setdefault(int(cid), []).append(col)

    stage2_keep = []
    for cid, cols in cluster_map.items():
        best_col = max(cols, key=lambda c: uni_scores[c])
        stage2_keep.append(best_col)
        for c in cols:
            if c == best_col:
                reg_df.loc[c, "stage_status"] = "passed_stage2"
            else:
                reg_df.loc[c, "stage_status"] = "dropped_stage2_redundant"

    print(f"Stage 2 passed (unique clusters at |r|<{args.corr_threshold}): {len(stage2_keep)}")

    # =========================================================================
    # STAGE 3: Chronological Purged Walk-Forward Predictive Screening
    # =========================================================================
    print("5/6 Stage 3: Purged walk-forward OOS screening...")
    folds = build_purged_folds(meta["date"], n_folds=4, purge_days=args.horizon, embargo_days=5)

    stage3_scores = {}
    for col in stage2_keep:
        arr = X[col].to_numpy(dtype=np.float32)
        fold_aucs = []
        for _, va_idx in folds:
            fold_aucs.append(univariate_pr_auc(arr[va_idx], y[va_idx]))
        mean_auc = float(np.mean(fold_aucs))
        std_auc = float(np.std(fold_aucs))
        # Stability-penalized OOS lift over base rate
        stab_score = (mean_auc - base_rate) - 0.5 * std_auc
        reg_df.loc[col, "oos_pr_auc"] = mean_auc
        reg_df.loc[col, "oos_stability"] = stab_score
        stage3_scores[col] = stab_score

    # Keep top ~450 (or at least 1.5x target) for joint LightGBM + XGBoost modeling
    s3_limit = min(len(stage2_keep), max(450, int(args.target_features * 1.6)))
    stage3_keep = sorted(stage2_keep, key=lambda c: stage3_scores[c], reverse=True)[:s3_limit]
    for col in stage2_keep:
        reg_df.loc[col, "stage_status"] = "passed_stage3" if col in stage3_keep else "dropped_stage3_weak_oos"

    print(f"Stage 3 passed: {len(stage3_keep)}")

    # =========================================================================
    # STAGE 4: Complementary & Risk-Aware Selection (LightGBM + XGBoost)
    # =========================================================================
    print("6/6 Stage 4: Joint LightGBM + XGBoost purged walk-forward selection...")
    X_s3 = X[stage3_keep]
    lgb_imp = np.zeros(len(stage3_keep), dtype=np.float64)
    xgb_imp = np.zeros(len(stage3_keep), dtype=np.float64)
    fold_metrics = []

    for f_i, (tr_idx, va_idx) in enumerate(folds):
        X_tr, y_tr = X_s3.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X_s3.iloc[va_idx], y[va_idx]

        # LightGBM
        lgb_model = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.5,
            min_child_samples=100,
            random_state=42 + f_i,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        p_lgb = lgb_model.predict_proba(X_va)[:, 1]
        g_lgb = lgb_model.booster_.feature_importance(importance_type="gain")
        lgb_imp += g_lgb / (g_lgb.sum() + 1e-12)

        # XGBoost
        xgb_model = xgb.XGBClassifier(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.5,
            min_child_weight=50,
            tree_method="hist",
            eval_metric="aucpr",
            early_stopping_rounds=40,
            random_state=142 + f_i,
            n_jobs=-1,
        )
        xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        p_xgb = xgb_model.predict_proba(X_va)[:, 1]
        g_xgb = xgb_model.feature_importances_
        xgb_imp += g_xgb / (g_xgb.sum() + 1e-12)

        p_ens = 0.5 * p_lgb + 0.5 * p_xgb
        pr_auc = average_precision_score(y_va, p_ens)
        p_at_5 = precision_at_k(y_va, p_ens, frac=0.05)

        # Risk metrics on top 5% predictions
        k = max(10, int(len(y_va) * 0.05))
        top_mask = np.argpartition(p_ens, -k)[-k:]
        top_mfe = float(np.nanmedian(meta["mfe"].to_numpy()[va_idx][top_mask]))
        top_mae = float(np.nanmedian(meta["mae"].to_numpy()[va_idx][top_mask]))

        fold_metrics.append(
            {
                "fold": f_i + 1,
                "pr_auc": round(float(pr_auc), 4),
                "precision_at_5pct": round(float(p_at_5), 4),
                "median_mfe_top5": round(top_mfe, 4),
                "median_mae_top5": round(top_mae, 4),
            }
        )
        print(f"  Fold {f_i+1}: PR-AUC={pr_auc:.4f}, P@5%={p_at_5:.2%}, MedMFE={top_mfe:.2%}, MedMAE={top_mae:.2%}")

    # Combine rank-normalized LightGBM gain + XGBoost gain + OOS univariate stability
    s_lgb = pd.Series(lgb_imp, index=stage3_keep).rank(pct=True)
    s_xgb = pd.Series(xgb_imp, index=stage3_keep).rank(pct=True)
    s_oos = pd.Series({c: stage3_scores[c] for c in stage3_keep}).rank(pct=True)
    final_score = 0.40 * s_lgb + 0.40 * s_xgb + 0.20 * s_oos

    for col, sc in final_score.items():
        reg_df.loc[col, "ml_score"] = float(sc)

    # Family-diverse selection: guarantee top 3 per family first, then fill to target_features
    selected = []
    for fam_id in sorted(reg_df["family_id"].unique()):
        fam_cands = [c for c in stage3_keep if reg_df.loc[c, "family_id"] == fam_id]
        fam_cands = sorted(fam_cands, key=lambda c: final_score[c], reverse=True)
        selected.extend(fam_cands[:3])

    remaining = [c for c in sorted(stage3_keep, key=lambda c: final_score[c], reverse=True) if c not in selected]
    needed = max(0, args.target_features - len(selected))
    selected.extend(remaining[:needed])
    selected = sorted(selected, key=lambda c: final_score[c], reverse=True)[: args.target_features]

    for col in stage3_keep:
        reg_df.loc[col, "stage_status"] = "selected" if col in selected else "dropped_stage4_ml"

    # Export artifacts
    reg_out = reg_df.reset_index()
    reg_out.to_csv(ARTIFACTS_DIR / "feature_registry.csv", index=False)

    sel_payload = {
        "target_count": len(selected),
        "horizon_sessions": args.horizon,
        "target_pct": args.target_pct,
        "stop_pct": args.stop_pct,
        "holdout_locked_from": str(holdout_cutoff.date()),
        "base_hit_rate": round(base_rate, 5),
        "fold_metrics": fold_metrics,
        "selected_features": selected,
    }
    (ARTIFACTS_DIR / "selected_features.json").write_text(json.dumps(sel_payload, indent=2))

    # Concise Markdown report
    fam_counts = reg_out[reg_out["stage_status"] == "selected"].groupby(["family_id", "family_name"]).size()
    lines = [
        "# Step 2A Feature Selection Report",
        f"- **Initial candidates:** {len(reg_out)}",
        f"- **Stage 1 (Quality):** {len(stage1_keep)}",
        f"- **Stage 2 (Redundancy |r|<{args.corr_threshold}):** {len(stage2_keep)}",
        f"- **Stage 3 (Purged OOS):** {len(stage3_keep)}",
        f"- **Stage 4 (Final Selected):** {len(selected)}",
        f"- **Base +20% / -8% hit rate (22d):** {base_rate:.2%}",
        f"- **Untouched Holdout Start:** {holdout_cutoff.date()}",
        "",
        "## Purged Walk-Forward Ensemble Metrics",
        "| Fold | PR-AUC | Precision@5% | Median MFE (Top 5%) | Median MAE (Top 5%) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for m in fold_metrics:
        lines.append(
            f"| {m['fold']} | {m['pr_auc']:.4f} | {m['precision_at_5pct']:.2%} | "
            f"{m['median_mfe_top5']:.2%} | {m['median_mae_top5']:.2%} |"
        )
    lines.extend(["", "## Selected Features by Family", "| Family | Count |", "|---|---:|"])
    for (fid, fname), cnt in fam_counts.items():
        lines.append(f"| {fid}. {fname} | {cnt} |")

    (ARTIFACTS_DIR / "selection_report.md").write_text("\n".join(lines))
    print(f"Done! Saved registry and {len(selected)} selected features to {ARTIFACTS_DIR}/")


if __name__ == "__main__":
    main()
