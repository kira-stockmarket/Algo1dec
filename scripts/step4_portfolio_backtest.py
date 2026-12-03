import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    except ImportError as exc:
        raise ImportError(
            "Missing ML dependency: install either 'lightgbm' or 'scikit-learn' "
            "(e.g. `pip install lightgbm scikit-learn`) in your workflow."
        ) from exc

SIGNALS_PARQUET = Path("data/signals/daily_signals.parquet")
RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
STEP3_CONFIG = Path("artifacts/step3_config.json")
ARTIFACTS_DIR = Path("artifacts")

FEATURE_COLS = [
    "rsi2",
    "rsi14",
    "dd_20",
    "ext_50",
    "ext_200",
    "ret_5d",
    "ret_20d",
    "ret_63d",
    "ret_126d",
    "rel_20d",
    "rel_63d",
    "vol_20d",
    "atr_pct_14",
    "vol_ratio",
    "nifty_ret_20d",
    "nifty_ext_50",
    "nifty_vol_20d",
]


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    return df


def calc_buy_cost(notional: float, slippage: float) -> float:
    stt = 0.0010 * notional
    stamp = 0.00015 * notional
    exch_sebi = 0.000035 * notional
    gst = 0.18 * exch_sebi
    return stt + stamp + exch_sebi + gst + (slippage * notional)


def calc_sell_cost(notional: float, slippage: float, dp_charge: float = 15.93) -> float:
    stt = 0.0010 * notional
    exch_sebi = 0.000035 * notional
    gst = 0.18 * exch_sebi
    return stt + exch_sebi + gst + (slippage * notional) + dp_charge


def calc_rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    return 100.0 - (100.0 / (1.0 + rs))


def load_market_and_features(
    symbols: list[str],
    sector_map: dict[str, str],
    benchmark_df: pd.DataFrame,
    min_date: pd.Timestamp,
) -> tuple[
    dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]],
    dict[pd.Timestamp, pd.DataFrame],
    pd.DataFrame,
]:
    """
    Loads OHLCV for all symbols and builds:
      1. ohlc_map[sym][dt] = (open, high, low, close, sma50)
      2. mom_by_date[dt]   = Mom V4 Quality Leaders ranked by risk-adjusted momentum
      3. panel_df          = Feature + forward-label panel for walk-forward ML models
    """
    bench = benchmark_df[["date", "close"]].copy().sort_values("date").reset_index(drop=True)
    b_close = bench["close"].astype(float)
    bench["nifty_ret_20d"] = b_close.pct_change(20)
    bench["nifty_ret_63d"] = b_close.pct_change(63)
    bench["nifty_sma50"] = b_close.rolling(50, min_periods=50).mean()
    bench["nifty_ext_50"] = (b_close / bench["nifty_sma50"]) - 1.0
    bench["nifty_vol_20d"] = b_close.pct_change().rolling(20, min_periods=15).std() * np.sqrt(252.0)
    bench["nifty_fwd_20d"] = b_close.shift(-20) / b_close - 1.0
    bench_map = bench.set_index("date")[
        ["nifty_ret_20d", "nifty_ret_63d", "nifty_ext_50", "nifty_vol_20d", "nifty_fwd_20d"]
    ]

    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]] = {}
    mom_chunks: list[pd.DataFrame] = []
    panel_chunks: list[pd.DataFrame] = []

    for sym in symbols:
        p = RAW_STOCKS_DIR / f"{sym}.parquet"
        if not p.exists():
            continue

        df = pd.read_parquet(p)
        cols_lower = {c.lower(): c for c in df.columns}
        req = ["date", "open", "high", "low", "close"]
        if any(k not in cols_lower for k in req):
            continue

        rename_map = {cols_lower[k]: k for k in req}
        has_vol = "volume" in cols_lower
        if has_vol:
            rename_map[cols_lower["volume"]] = "volume"

        df = df[list(rename_map.keys())].rename(columns=rename_map)
        df = normalize_dates(df).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        if len(df) < 60:
            continue

        open_p = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)

        sma50 = close.rolling(50, min_periods=50).mean()
        sma200 = close.rolling(200, min_periods=200).mean()
        high20 = high.rolling(20, min_periods=15).max()
        high252 = high.rolling(252, min_periods=200).max()
        sessions = np.arange(1, len(df) + 1)

        ret_5d = close.pct_change(5)
        ret_20d = close.pct_change(20)
        ret_63d = close.pct_change(63)
        ret_126d = close.pct_change(126)
        vol_20d = close.pct_change().rolling(20, min_periods=15).std() * np.sqrt(252.0)
        vol_6m = close.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)
        mom_score = (0.5 * ret_126d + 0.5 * ret_63d) / (vol_6m + 0.05)

        prev_c = close.shift(1)
        tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
        atr_pct_14 = tr.rolling(14, min_periods=10).mean() / (close + 1e-8)

        if has_vol:
            vol = df["volume"].astype(float)
            med_to_20_cr = (close * vol).rolling(20, min_periods=10).median() / 1e7
            vol_ratio = vol / (vol.rolling(20, min_periods=10).mean() + 1.0)
        else:
            med_to_20_cr = pd.Series(10.0, index=df.index)
            vol_ratio = pd.Series(1.0, index=df.index)

        # Forward labels (strictly for historical training only; embargoed in walk-forward)
        next_open = open_p.shift(-1)
        fwd_ret_10d = (close.shift(-10) / next_open) - 1.0
        fwd_ret_20d = (close.shift(-20) / next_open) - 1.0

        df["sma50"] = sma50
        df["sma200"] = sma200
        df["sessions"] = sessions
        df["med_to_20_cr"] = med_to_20_cr
        df["mom_score"] = mom_score
        df["is_leader"] = (
            (sessions >= 250)
            & (close > sma50)
            & (close > sma200)
            & (close >= 0.80 * high252)
            & (ret_126d > 0.0)
        ).fillna(False)

        df["rsi2"] = calc_rsi(close, 2)
        df["rsi14"] = calc_rsi(close, 14)
        df["dd_20"] = (close / (high20 + 1e-8)) - 1.0
        df["ext_50"] = (close / (sma50 + 1e-8)) - 1.0
        df["ext_200"] = (close / (sma200 + 1e-8)) - 1.0
        df["ret_5d"] = ret_5d
        df["ret_20d"] = ret_20d
        df["ret_63d"] = ret_63d
        df["ret_126d"] = ret_126d
        df["vol_20d"] = vol_20d
        df["atr_pct_14"] = atr_pct_14
        df["vol_ratio"] = vol_ratio.clip(0.0, 10.0)
        df["fwd_ret_10d"] = fwd_ret_10d
        df["fwd_ret_20d"] = fwd_ret_20d
        df["is_pullback"] = (
            (sessions >= 250)
            & (close > sma200)
            & (med_to_20_cr >= 10.0)
            & ((df["rsi2"] < 15.0) | (df["dd_20"] <= -0.06))
        ).fillna(False)
        df["is_rank_univ"] = (
            (sessions >= 250)
            & (close > sma200)
            & (med_to_20_cr >= 10.0)
        ).fillna(False)

        sub = df.loc[df["date"] >= min_date].copy()
        if sub.empty:
            continue

        ohlc_map[sym] = {
            row.date: (
                float(row.open),
                float(row.high),
                float(row.low),
                float(row.close),
                float(row.sma50) if np.isfinite(row.sma50) else np.nan,
            )
            for row in sub.itertuples(index=False)
            if np.isfinite(row.open) and row.open > 0 and np.isfinite(row.close) and row.close > 0
        }

        lead_sub = sub.loc[
            sub["is_leader"] & np.isfinite(sub["mom_score"]),
            ["date", "close", "mom_score", "med_to_20_cr"],
        ].copy()
        if not lead_sub.empty:
            lead_sub["symbol"] = sym
            lead_sub["sector"] = sector_map.get(sym, "Unknown")
            mom_chunks.append(lead_sub)

        ml_sub = sub.loc[
            sub["is_rank_univ"],
            [
                "date", "close", "rsi2", "rsi14", "dd_20", "ext_50", "ext_200",
                "ret_5d", "ret_20d", "ret_63d", "ret_126d", "vol_20d", "atr_pct_14",
                "vol_ratio", "fwd_ret_10d", "fwd_ret_20d", "is_pullback",
            ],
        ].copy()
        if not ml_sub.empty:
            ml_sub["symbol"] = sym
            ml_sub["sector"] = sector_map.get(sym, "Unknown")
            panel_chunks.append(ml_sub)

    if mom_chunks:
        all_mom = pd.concat(mom_chunks, ignore_index=True)
        mom_by_date = {
            dt: grp.sort_values("mom_score", ascending=False)
            for dt, grp in all_mom.groupby("date")
        }
    else:
        mom_by_date = {}

    panel_df = pd.concat(panel_chunks, ignore_index=True) if panel_chunks else pd.DataFrame()
    if not panel_df.empty:
        panel_df = panel_df.join(bench_map, on="date")
        panel_df["rel_20d"] = panel_df["ret_20d"] - panel_df["nifty_ret_20d"]
        panel_df["rel_63d"] = panel_df["ret_63d"] - panel_df["nifty_ret_63d"]
        raw_excess = (panel_df["fwd_ret_20d"] - panel_df["nifty_fwd_20d"]) / (panel_df["vol_20d"] + 0.10)
        panel_df["target_rank"] = raw_excess.clip(-3.0, 3.0)
        panel_df["target_pb"] = (panel_df["fwd_ret_10d"] >= 0.02).astype(float)
        panel_df.loc[panel_df["fwd_ret_10d"].isna(), "target_pb"] = np.nan

    return ohlc_map, mom_by_date, panel_df


def build_walk_forward_signals(
    panel_df: pd.DataFrame,
    first_oos_date: pd.Timestamp = pd.Timestamp("2021-07-01"),
) -> tuple[dict[pd.Timestamp, pd.DataFrame], dict[pd.Timestamp, pd.DataFrame]]:
    """
    Expanding-window Walk-Forward ML engine refit every 6 months (Jan 1 & Jul 1)
    with a strict 35-calendar-day embargo between train end and test start.
    """
    if panel_df.empty:
        return {}, {}

    df = panel_df.sort_values("date").reset_index(drop=True)
    max_dt = df["date"].max()

    cut_dates = []
    cur = first_oos_date
    while cur <= max_dt:
        cut_dates.append(cur)
        cur = cur + pd.DateOffset(months=6)
    cut_dates.append(max_dt + pd.Timedelta(days=1))

    pb_preds: list[pd.DataFrame] = []
    rank_preds: list[pd.DataFrame] = []

    for i in range(len(cut_dates) - 1):
        test_start = cut_dates[i]
        test_end = cut_dates[i + 1]
        train_cutoff = test_start - pd.Timedelta(days=35)

        test_block = df.loc[(df["date"] >= test_start) & (df["date"] < test_end)].copy()
        if test_block.empty:
            continue

        # 1. Meta-Labeled Pullback Classifier (trained ONLY on historical pullback events)
        pb_train = df.loc[
            (df["date"] <= train_cutoff) & df["is_pullback"] & df["target_pb"].notna()
        ]
        pb_test = test_block.loc[test_block["is_pullback"]].copy()
        if len(pb_train) >= 200 and not pb_test.empty:
            X_tr = pb_train[FEATURE_COLS].astype(np.float32)
            y_tr = pb_train["target_pb"].astype(int).values
            X_te = pb_test[FEATURE_COLS].astype(np.float32)

            if HAS_LGB:
                clf = lgb.LGBMClassifier(
                    n_estimators=180,
                    learning_rate=0.03,
                    num_leaves=15,
                    min_child_samples=40,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1,
                )
            else:
                clf = HistGradientBoostingClassifier(
                    max_iter=150,
                    learning_rate=0.03,
                    max_leaf_nodes=15,
                    min_samples_leaf=40,
                    random_state=42,
                )
            clf.fit(X_tr, y_tr)
            pb_test["pb_prob"] = clf.predict_proba(X_te)[:, 1]
            pb_preds.append(pb_test[["date", "symbol", "sector", "close", "pb_prob"]])

        # 2. Cross-Sectional Ranker (weekly-sampled training to limit overlapping-label overfitting)
        rk_train = df.loc[
            (df["date"] <= train_cutoff)
            & df["target_rank"].notna()
            & (df["date"].dt.dayofweek == 0)
        ]
        if len(rk_train) >= 500:
            X_tr = rk_train[FEATURE_COLS].astype(np.float32)
            y_tr = rk_train["target_rank"].astype(np.float32).values
            X_te = test_block[FEATURE_COLS].astype(np.float32)

            if HAS_LGB:
                reg = lgb.LGBMRegressor(
                    n_estimators=200,
                    learning_rate=0.03,
                    num_leaves=15,
                    min_child_samples=80,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1,
                )
            else:
                reg = HistGradientBoostingRegressor(
                    max_iter=150,
                    learning_rate=0.03,
                    max_leaf_nodes=15,
                    min_samples_leaf=80,
                    random_state=42,
                )
            reg.fit(X_tr, y_tr)
            test_block["rank_score"] = reg.predict(X_te)
            rank_preds.append(test_block[["date", "symbol", "sector", "close", "rank_score"]])

    pb_by_date = (
        {dt: grp.sort_values("pb_prob", ascending=False) for dt, grp in pd.concat(pb_preds, ignore_index=True).groupby("date")}
        if pb_preds
        else {}
    )
    rank_by_date = (
        {dt: grp.sort_values("rank_score", ascending=False) for dt, grp in pd.concat(rank_preds, ignore_index=True).groupby("date")}
        if rank_preds
        else {}
    )
    return pb_by_date, rank_by_date


def run_sleeve_mtm(
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]],
    benchmark_df: pd.DataFrame,
    nifty_above_50: set[pd.Timestamp],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    mode: str,  # "ml22", "mom_v4", "ml_pullback", "ml_rank"
    signals_df: pd.DataFrame | None = None,
    mom_by_date: dict[pd.Timestamp, pd.DataFrame] | None = None,
    pb_by_date: dict[pd.Timestamp, pd.DataFrame] | None = None,
    rank_by_date: dict[pd.Timestamp, pd.DataFrame] | None = None,
    initial_capital: float = 250_000.0,
    prob_threshold: float = 0.22,
    max_mae_limit: float = -0.095,
    min_turnover_cr: float = 5.0,
    pb_prob_min: float = 0.52,
    rank_min_score: float = 0.0,
    require_nifty_above_50: bool = False,
    max_positions: int = 6,
    max_per_sector: int = 2,
    target_pct: float | None = 0.20,
    stop_pct: float = 0.08,
    horizon: int | None = 22,
    slippage_one_way: float = 0.0015,
    dp_charge: float = 15.93,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_dates = sorted(d for d in benchmark_df["date"].unique() if start_date <= d <= end_date)
    sig_by_date: dict[pd.Timestamp, pd.DataFrame] = {}
    if mode == "ml22" and signals_df is not None:
        sub_sig = signals_df.loc[(signals_df["date"] >= start_date) & (signals_df["date"] <= end_date)]
        sig_by_date = {
            dt: grp.sort_values("ev_score", ascending=False)
            for dt, grp in sub_sig.groupby("date")
        }

    cash = float(initial_capital)
    pending_orders: list[dict] = []
    open_positions: list[dict] = []
    closed_trades: list[dict] = []
    equity_rows: list[dict] = []

    for dt in all_dates:
        # 1. Execute pending BUY orders at today's Open
        if pending_orders:
            for order in pending_orders:
                sym = order["symbol"]
                bar = ohlc_map.get(sym, {}).get(dt)
                if bar is None:
                    continue
                open_px = bar[0]
                alloc_cash = min(order["alloc_cash"], cash * 0.995)
                if alloc_cash <= open_px * 1.01:
                    continue

                qty = int(alloc_cash // (open_px * (1.0 + 0.0012 + slippage_one_way)))
                if qty <= 0:
                    continue

                notional = qty * open_px
                buy_cost = calc_buy_cost(notional, slippage_one_way)
                total_debit = notional + buy_cost
                if total_debit > cash:
                    qty = int((cash * 0.995) // (open_px * (1.0 + 0.0012 + slippage_one_way)))
                    if qty <= 0:
                        continue
                    notional = qty * open_px
                    buy_cost = calc_buy_cost(notional, slippage_one_way)
                    total_debit = notional + buy_cost

                cash -= total_debit
                open_positions.append(
                    {
                        "symbol": sym,
                        "sector": order["sector"],
                        "entry_date": dt,
                        "entry_px": open_px,
                        "qty": qty,
                        "buy_cost": buy_cost,
                        "stop_px": open_px * (1.0 - stop_pct),
                        "target_px": open_px * (1.0 + target_pct) if target_pct is not None else None,
                        "days_held": 0,
                        "last_close": open_px,
                        "below_sma50_streak": 0,
                        "exit_next_open": False,
                    }
                )
            pending_orders = []

        # 2. Evaluate open positions against today's OHLC
        still_open: list[dict] = []
        for pos in open_positions:
            sym = pos["symbol"]
            bar = ohlc_map.get(sym, {}).get(dt)
            if bar is None:
                still_open.append(pos)
                continue

            o, h, l, c, sma50 = bar
            pos["days_held"] += 1
            pos["last_close"] = c
            exit_px = None
            exit_reason = None

            if pos["exit_next_open"]:
                exit_px, exit_reason = o, "sma50_v4_exit"
            elif pos["days_held"] == 1:
                if l <= pos["stop_px"]:
                    exit_px, exit_reason = pos["stop_px"], "stop"
                elif pos["target_px"] is not None and h >= pos["target_px"]:
                    exit_px, exit_reason = pos["target_px"], "target"
            else:
                if o <= pos["stop_px"]:
                    exit_px, exit_reason = o, "stop_gap"
                elif pos["target_px"] is not None and o >= pos["target_px"]:
                    exit_px, exit_reason = o, "target_gap"
                elif l <= pos["stop_px"]:
                    exit_px, exit_reason = pos["stop_px"], "stop"
                elif pos["target_px"] is not None and h >= pos["target_px"]:
                    exit_px, exit_reason = pos["target_px"], "target"

            if exit_px is None and horizon is not None and pos["days_held"] >= horizon:
                exit_px, exit_reason = c, "time"

            if exit_px is not None:
                sell_notional = pos["qty"] * exit_px
                sell_cost = calc_sell_cost(sell_notional, slippage_one_way, dp_charge)
                cash += sell_notional - sell_cost

                gross_buy = pos["qty"] * pos["entry_px"]
                net_pnl = (sell_notional - sell_cost) - (gross_buy + pos["buy_cost"])
                net_ret = net_pnl / (gross_buy + pos["buy_cost"])

                closed_trades.append(
                    {
                        "sleeve": mode,
                        "entry_date": pos["entry_date"],
                        "exit_date": dt,
                        "symbol": sym,
                        "sector": pos["sector"],
                        "qty": pos["qty"],
                        "entry_px": round(pos["entry_px"], 2),
                        "exit_px": round(exit_px, 2),
                        "days_held": pos["days_held"],
                        "exit_reason": exit_reason,
                        "net_pnl": round(net_pnl, 2),
                        "net_ret": round(net_ret, 5),
                    }
                )
            else:
                if mode == "mom_v4" and np.isfinite(sma50):
                    if c < sma50:
                        pos["below_sma50_streak"] += 1
                        if pos["below_sma50_streak"] >= 2 or c <= sma50 * 0.98:
                            pos["exit_next_open"] = True
                    else:
                        pos["below_sma50_streak"] = 0
                still_open.append(pos)

        open_positions = still_open

        # 3. Record end-of-day MTM NAV
        mtm_equity = sum(p["qty"] * p["last_close"] for p in open_positions)
        nav = cash + mtm_equity
        util = mtm_equity / nav if nav > 0 else 0.0
        equity_rows.append(
            {
                "date": dt,
                "nav": nav,
                "cash": cash,
                "invested": mtm_equity,
                "open_slots": len(open_positions),
                "utilization": util,
            }
        )

        # 4. Queue next-morning BUY orders
        slots_free = max_positions - len(open_positions)
        if slots_free <= 0:
            continue
        if require_nifty_above_50 and dt not in nifty_above_50:
            continue

        held_symbols = {p["symbol"] for p in open_positions}
        sector_counts: dict[str, int] = {}
        for p in open_positions:
            sector_counts[p["sector"]] = sector_counts.get(p["sector"], 0) + 1

        base_slot_cash = nav / max_positions
        avail_cash = cash
        candidates = None

        if mode == "ml22" and dt in sig_by_date:
            day_sig = sig_by_date[dt]
            candidates = day_sig[
                (day_sig["p_hit"] >= prob_threshold)
                & (day_sig["ev_score"] > 0.0)
                & (day_sig["pred_mae"] >= max_mae_limit)
                & (day_sig["med_to_20_cr"].fillna(0.0) >= min_turnover_cr)
            ]
        elif mode == "mom_v4" and mom_by_date is not None and dt in nifty_above_50 and dt in mom_by_date:
            day_mom = mom_by_date[dt]
            candidates = day_mom[day_mom["med_to_20_cr"].fillna(10.0) >= 10.0]
        elif mode == "ml_pullback" and pb_by_date is not None and dt in pb_by_date:
            day_pb = pb_by_date[dt]
            candidates = day_pb[day_pb["pb_prob"] >= pb_prob_min]
        elif mode == "ml_rank" and rank_by_date is not None and dt in rank_by_date:
            day_rk = rank_by_date[dt]
            candidates = day_rk[day_rk["rank_score"] > rank_min_score]

        if candidates is None or candidates.empty:
            continue

        for row in candidates.itertuples(index=False):
            if slots_free <= 0 or avail_cash < base_slot_cash * 0.25:
                break
            if row.symbol in held_symbols or sector_counts.get(row.sector, 0) >= max_per_sector:
                continue
            alloc = min(base_slot_cash, avail_cash)
            pending_orders.append({"symbol": row.symbol, "sector": row.sector, "alloc_cash": alloc})
            held_symbols.add(row.symbol)
            sector_counts[row.sector] = sector_counts.get(row.sector, 0) + 1
            avail_cash -= alloc
            slots_free -= 1

    return pd.DataFrame(equity_rows), pd.DataFrame(closed_trades)


def max_losing_streak(trades_df: pd.DataFrame) -> int:
    if trades_df.empty:
        return 0
    best = cur = 0
    for pnl in trades_df["net_pnl"]:
        if pnl <= 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def summarize(eq_df: pd.DataFrame, trades_df: pd.DataFrame, initial_capital: float) -> dict:
    eq = eq_df.copy()
    eq["daily_ret"] = eq["nav"].pct_change().fillna(0.0)
    peak = eq["nav"].cummax()
    eq["drawdown"] = (eq["nav"] / peak) - 1.0

    years = max(0.25, len(eq) / 252.0)
    cagr = float((eq["nav"].iloc[-1] / initial_capital) ** (1.0 / years) - 1.0)
    max_dd = float(eq["drawdown"].min())
    vol = float(eq["daily_ret"].std() * np.sqrt(252.0))
    sharpe = float((eq["daily_ret"].mean() * 252.0) / (vol + 1e-8))
    calmar = float(cagr / (abs(max_dd) + 1e-8))
    avg_util = float(eq["utilization"].mean())

    if not trades_df.empty:
        wins = trades_df.loc[trades_df["net_pnl"] > 0]
        losses = trades_df.loc[trades_df["net_pnl"] <= 0]
        win_cnt = int(len(wins))
        loss_cnt = int(len(losses))
        win_rate = win_cnt / len(trades_df)
        avg_ret = float(trades_df["net_ret"].mean())
        pf = float(wins["net_pnl"].sum() / (abs(losses["net_pnl"].sum()) + 1e-8))
        h2_26 = int((pd.to_datetime(trades_df["entry_date"]) >= pd.Timestamp("2026-07-01")).sum())
        max_ls = max_losing_streak(trades_df)
    else:
        win_cnt = loss_cnt = h2_26 = max_ls = 0
        win_rate = avg_ret = pf = 0.0

    return {
        "trades": int(len(trades_df)),
        "h2_26": h2_26,
        "losses": loss_cnt,
        "max_ls": max_ls,
        "win_rate": round(win_rate, 4),
        "avg_ret": round(avg_ret, 4),
        "pf": round(pf, 2),
        "cagr": round(cagr, 4),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "max_dd": round(max_dd, 4),
        "avg_util": round(avg_util, 4),
    }


def combine_sleeves(
    eq_a: pd.DataFrame, tr_a: pd.DataFrame, eq_b: pd.DataFrame, tr_b: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    m = pd.merge(eq_a, eq_b, on="date", suffixes=("_a", "_b"))
    ret_a = m["nav_a"].pct_change().fillna(0.0)
    ret_b = m["nav_b"].pct_change().fillna(0.0)
    corr = float(ret_a.corr(ret_b)) if ret_a.std() > 0 and ret_b.std() > 0 else 0.0
    m["nav"] = m["nav_a"] + m["nav_b"]
    m["cash"] = m["cash_a"] + m["cash_b"]
    m["invested"] = m["invested_a"] + m["invested_b"]
    m["utilization"] = np.where(m["nav"] > 0, m["invested"] / m["nav"], 0.0)
    return (
        m[["date", "nav", "cash", "invested", "utilization"]],
        pd.concat([tr_a, tr_b], ignore_index=True),
        round(corr, 2),
    )


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(
        description="Step 4A: Complete Walk-Forward ML Replacement Backtest (Pullback & Cross-Sectional Rank vs ML 22d + Mom V4)."
    )
    parser.add_argument("--capital", type=float, default=500_000.0)
    parser.add_argument("--slippage-bps", type=float, default=15.0)
    parser.add_argument("--liquid-yield", type=float, default=0.06)
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(STEP3_CONFIG.read_text())
    signals_df = normalize_dates(pd.read_parquet(SIGNALS_PARQUET))
    benchmark_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)

    benchmark_df["sma50"] = benchmark_df["close"].rolling(50, min_periods=50).mean()
    nifty_above_50 = set(benchmark_df.loc[benchmark_df["close"] > benchmark_df["sma50"], "date"])

    min_sig_date = signals_df["date"].min()
    max_sig_date = signals_df["date"].max()
    holdout_start = pd.Timestamp(cfg["holdout_locked_from"])
    ytd_start = pd.Timestamp("2026-01-01")
    wf_oos_start = pd.Timestamp("2021-07-01")

    prob_thresh = float(cfg["selected_threshold"])
    max_mae = float(cfg["max_mae_limit"])
    min_to_ml = float(cfg["min_turnover_cr"])
    slip = args.slippage_bps / 10_000.0
    half_cap = args.capital * 0.50

    sector_map = (
        signals_df.drop_duplicates("symbol", keep="last")
        .set_index("symbol")["sector"]
        .to_dict()
    )
    symbols = sorted(signals_df["symbol"].unique())

    print(f"1/3 Loading OHLCV & building ML features for {len(symbols)} stocks...", flush=True)
    ohlc_map, mom_by_date, panel_df = load_market_and_features(symbols, sector_map, benchmark_df, min_sig_date)

    engine_name = "LightGBM" if HAS_LGB else "HistGradientBoosting (sklearn)"
    print(f"2/3 Running 6-month expanding Walk-Forward ML ({engine_name}) from {wf_oos_start.date()}...", flush=True)
    pb_by_date, rank_by_date = build_walk_forward_signals(panel_df, first_oos_date=wf_oos_start)

    print("3/3 Backtesting Sleeve A candidates & 50/50 Dual-Sleeve combinations...", flush=True)

    sleeve_a_configs = [
        {
            "name": "1. ML 22d (Current Baseline)",
            "kwargs": dict(
                mode="ml22", signals_df=signals_df, prob_threshold=prob_thresh,
                max_mae_limit=max_mae, min_turnover_cr=min_to_ml,
                max_positions=6, target_pct=0.20, stop_pct=0.08, horizon=22,
                require_nifty_above_50=False,
            ),
        },
        {
            "name": "2. ML Pullback (Meta-Labeled 10d, p>=0.52)",
            "kwargs": dict(
                mode="ml_pullback", pb_by_date=pb_by_date, pb_prob_min=0.52,
                max_positions=6, target_pct=0.12, stop_pct=0.06, horizon=10,
                require_nifty_above_50=False,
            ),
        },
        {
            "name": "3. ML Pullback (Meta-Labeled 10d, p>=0.56)",
            "kwargs": dict(
                mode="ml_pullback", pb_by_date=pb_by_date, pb_prob_min=0.56,
                max_positions=6, target_pct=0.12, stop_pct=0.06, horizon=10,
                require_nifty_above_50=False,
            ),
        },
        {
            "name": "4. ML Rank 20d (Cross-Sectional Walk-Forward)",
            "kwargs": dict(
                mode="ml_rank", rank_by_date=rank_by_date, rank_min_score=0.0,
                max_positions=6, target_pct=0.20, stop_pct=0.08, horizon=20,
                require_nifty_above_50=False,
            ),
        },
        {
            "name": "5. ML Rank 20d + Nifty > 50 DMA Gate",
            "kwargs": dict(
                mode="ml_rank", rank_by_date=rank_by_date, rank_min_score=0.0,
                max_positions=6, target_pct=0.20, stop_pct=0.08, horizon=20,
                require_nifty_above_50=True,
            ),
        },
    ]

    windows = [
        ("Holdout", holdout_start, max_sig_date),
        ("2026 YTD", ytd_start, max_sig_date),
        ("5Y WF-OOS", wf_oos_start, max_sig_date),
    ]

    solo_results = {w[0]: [] for w in windows}
    dual_results = {w[0]: [] for w in windows}

    for w_label, w_start, w_end in windows:
        eq_mom, tr_mom = run_sleeve_mtm(
            ohlc_map=ohlc_map,
            benchmark_df=benchmark_df,
            nifty_above_50=nifty_above_50,
            start_date=w_start,
            end_date=w_end,
            mode="mom_v4",
            mom_by_date=mom_by_date,
            initial_capital=half_cap,
            max_positions=10,
            max_per_sector=2,
            target_pct=None,
            stop_pct=0.08,
            horizon=None,
            slippage_one_way=slip,
        )
        m_mom = summarize(eq_mom, tr_mom, half_cap)
        solo_results[w_label].append({"name": "Benchmark: Mom V4 Alone (₹2.5L)", **m_mom})

        for cfg_a in sleeve_a_configs:
            eq_a, tr_a = run_sleeve_mtm(
                ohlc_map=ohlc_map,
                benchmark_df=benchmark_df,
                nifty_above_50=nifty_above_50,
                start_date=w_start,
                end_date=w_end,
                initial_capital=half_cap,
                max_per_sector=2,
                slippage_one_way=slip,
                **cfg_a["kwargs"],
            )
            m_a = summarize(eq_a, tr_a, half_cap)
            solo_results[w_label].append({"name": cfg_a["name"], **m_a})

            eq_d, tr_d, corr = combine_sleeves(eq_a, tr_a, eq_mom, tr_mom)
            m_d = summarize(eq_d, tr_d, args.capital)
            dual_results[w_label].append({"name": f"50% {cfg_a['name'][3:]} + 50% Mom V4", "corr": corr, **m_d})

    def tbl_solo(rows: list[dict], show_h2: bool = True) -> list[str]:
        if show_h2:
            out = [
                "| Sleeve (₹2.5L Standalone) | Trades | H2 '26 | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in rows:
                out.append(
                    f"| {r['name']} | {r['trades']} | {r['h2_26']} | {r['max_ls']} | {r['win_rate']:.1%} | "
                    f"{r['avg_ret']:+.2%} | {r['pf']:.2f} | {r['cagr']:.1%} | {r['sharpe']:.2f} | "
                    f"{r['calmar']:.2f} | **{r['max_dd']:.1%}** | {r['avg_util']:.1%} |"
                )
        else:
            out = [
                "| Sleeve (₹2.5L Standalone) | Trades | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in rows:
                out.append(
                    f"| {r['name']} | {r['trades']} | {r['max_ls']} | {r['win_rate']:.1%} | "
                    f"{r['avg_ret']:+.2%} | {r['pf']:.2f} | {r['cagr']:.1%} | {r['sharpe']:.2f} | "
                    f"{r['calmar']:.2f} | **{r['max_dd']:.1%}** | {r['avg_util']:.1%} |"
                )
        return out

    def tbl_dual(rows: list[dict]) -> list[str]:
        out = [
            "| 50/50 Dual-Sleeve (₹5.0L Combined) | Corr | Trades | Win% | PF | CAGR | Sharpe | Calmar | Max DD | Util |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            out.append(
                f"| {r['name']} | {r['corr']:.2f} | {r['trades']} | {r['win_rate']:.1%} | {r['pf']:.2f} | "
                f"{r['cagr']:.1%} | {r['sharpe']:.2f} | {r['calmar']:.2f} | **{r['max_dd']:.1%}** | {r['avg_util']:.1%} |"
            )
        return out

    lines = [
        "# Step 4A: Complete Walk-Forward ML Replacement Backtest",
        f"- **Runtime:** {time.time() - t0:.1f}s | **Engine:** {engine_name} (6-Month Expanding Walk-Forward, 35-day embargo) | **Slippage:** {args.slippage_bps:.0f} bps/side",
        "- **Candidates Tested vs Current `ML 22d`:**",
        "  - **ML Pullback (Meta-Labeled 10d):** `>= 250d` listed, `TO >= ₹10 Cr`, `Close > 200 DMA`, `RSI(2) < 15` or `-6%` pullback from 20d high; ML filters bounce probability (`+12%` Tgt / `-6%` SL / `10d` exit).",
        "  - **ML Rank 20d (Cross-Sectional):** Predicts risk-adjusted 20d excess return over Nifty across liquid uptrending Nifty 500 stocks; buys top-ranked slots (`+20%` Tgt / `-8%` SL / `20d` exit).",
        "",
        f"## 1A. True OOS Holdout — Standalone Sleeves ({holdout_start.date()} to {max_sig_date.date()})",
        *tbl_solo(solo_results["Holdout"], show_h2=True),
        "",
        f"## 1B. True OOS Holdout — Combined 50/50 Dual-Sleeve ({holdout_start.date()} to {max_sig_date.date()})",
        *tbl_dual(dual_results["Holdout"]),
        "",
        f"## 2A. 2026 YTD Audit — Standalone Sleeves ({ytd_start.date()} to {max_sig_date.date()})",
        *tbl_solo(solo_results["2026 YTD"], show_h2=True),
        "",
        f"## 2B. 2026 YTD Audit — Combined 50/50 Dual-Sleeve ({ytd_start.date()} to {max_sig_date.date()})",
        *tbl_dual(dual_results["2026 YTD"]),
        "",
        f"## 3A. Full 5-Year Walk-Forward OOS — Standalone Sleeves ({wf_oos_start.date()} to {max_sig_date.date()})",
        "_100% Out-of-Sample for `Mom V4`, `ML Pullback`, and `ML Rank 20d` (note: `ML 22d` is in-sample prior to 2025-04-27)._",
        *tbl_solo(solo_results["5Y WF-OOS"], show_h2=False),
        "",
        f"## 3B. Full 5-Year Walk-Forward OOS — Combined 50/50 Dual-Sleeve ({wf_oos_start.date()} to {max_sig_date.date()})",
        *tbl_dual(dual_results["5Y WF-OOS"]),
    ]

    (ARTIFACTS_DIR / "step4_report.md").write_text("\n".join(lines))
    print(f"Done in {time.time() - t0:.1f}s! Saved artifacts/step4_report.md", flush=True)


if __name__ == "__main__":
    main()
