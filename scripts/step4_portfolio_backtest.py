import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

SIGNALS_PARQUET = Path("data/signals/daily_signals.parquet")
RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
STEP3_CONFIG = Path("artifacts/step3_config.json")
ARTIFACTS_DIR = Path("artifacts")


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


def load_market_and_short_term_signals(
    symbols: list[str],
    sector_map: dict[str, str],
    min_date: pd.Timestamp,
) -> tuple[
    dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float, float]]],
    dict[str, dict[pd.Timestamp, pd.DataFrame]],
]:
    """
    Loads raw OHLCV for all Nifty 500 symbols and precomputes:
      - ohlc_map[sym][dt] = (open, high, low, close, sma10, sma50)
      - signals_map[mode][dt] = ranked candidate DataFrames for each strategy:
          * mom_v4     : Benchmark Mom V4 Quality Leaders
          * vcp_bo     : 20d Tight Breakout + Volume Surge (1.5x)
          * pb_confirm : Confirmed Uptrend Pullback Bounce (reclaims prior high)
          * rs_burst   : Short-Term Relative Strength Burst (10d risk-adjusted momentum)
    """
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float, float]]] = {}
    chunks: dict[str, list[pd.DataFrame]] = {
        "mom_v4": [],
        "vcp_bo": [],
        "pb_confirm": [],
        "rs_burst": [],
    }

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

        sma10 = close.rolling(10, min_periods=10).mean()
        sma20 = close.rolling(20, min_periods=20).mean()
        sma50 = close.rolling(50, min_periods=50).mean()
        sma200 = close.rolling(200, min_periods=200).mean()

        prev_high20 = high.shift(1).rolling(20, min_periods=15).max()
        high252 = high.rolling(252, min_periods=200).max()
        sessions = np.arange(1, len(df) + 1)

        ret_10d = close.pct_change(10)
        ret_20d = close.pct_change(20)
        ret_63d = close.pct_change(63)
        ret_126d = close.pct_change(126)

        vol_20d = close.pct_change().rolling(20, min_periods=15).std() * np.sqrt(252.0)
        vol_6m = close.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)
        mom_score = (0.5 * ret_126d + 0.5 * ret_63d) / (vol_6m + 0.05)

        prev_c = close.shift(1)
        tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
        atr5 = tr.rolling(5, min_periods=5).mean()
        atr20 = tr.rolling(20, min_periods=15).mean()

        rsi5 = calc_rsi(close, 5)
        recent_dip = (rsi5.shift(1).rolling(3, min_periods=1).min() < 35.0)

        if has_vol:
            vol = df["volume"].astype(float)
            med_to_20_cr = (close * vol).rolling(20, min_periods=10).median() / 1e7
            vol_ratio = vol / (vol.shift(1).rolling(20, min_periods=10).mean() + 1.0)
        else:
            med_to_20_cr = pd.Series(10.0, index=df.index)
            vol_ratio = pd.Series(1.5, index=df.index)

        liq_ok = (sessions >= 250) & (med_to_20_cr >= 10.0)

        # 0. Benchmark: Mom V4
        is_mom = (
            liq_ok
            & (close > sma50)
            & (close > sma200)
            & (close >= 0.80 * high252)
            & (ret_126d > 0.0)
        ).fillna(False)

        # 1. VCP / Tight 20-Day Breakout + Volume Surge
        close_pos = (close - low) / (high - low + 1e-8)
        is_vcp_bo = (
            liq_ok
            & (close > sma50)
            & (sma50 > sma200)
            & (close >= 0.85 * high252)
            & (close > prev_high20)
            & (close > open_p)
            & (close_pos >= 0.65)
            & (vol_ratio >= 1.5)
            & (atr5.shift(1) <= 1.05 * atr20.shift(1))
        ).fillna(False)
        vcp_score = (vol_ratio.clip(1.0, 5.0) * (ret_63d.clip(0.0, 1.0) + 0.10)) / (vol_20d + 0.10)

        # 2. Confirmed Uptrend Pullback Bounce
        is_pb_confirm = (
            liq_ok
            & (close > sma50)
            & (close > sma200)
            & (ret_63d > 0.05)
            & recent_dip
            & (close > high.shift(1))
            & (close > open_p)
            & (close_pos >= 0.60)
        ).fillna(False)
        pb_score = mom_score

        # 3. Short-Term Relative Strength Burst (10d/20d acceleration)
        is_rs_burst = (
            liq_ok
            & (close > sma20)
            & (sma20 > sma50)
            & (sma50 > sma200)
            & (close >= 0.90 * high252)
            & (ret_10d >= 0.04)
            & (ret_10d <= 0.18)
            & (vol_ratio >= 1.2)
        ).fillna(False)
        rs_score = (0.6 * ret_10d + 0.4 * ret_20d) / (vol_20d + 0.08)

        df["sma10"] = sma10
        df["sma50"] = sma50
        df["mom_score"] = mom_score
        df["vcp_score"] = vcp_score
        df["pb_score"] = pb_score
        df["rs_score"] = rs_score
        df["is_mom"] = is_mom
        df["is_vcp_bo"] = is_vcp_bo
        df["is_pb_confirm"] = is_pb_confirm
        df["is_rs_burst"] = is_rs_burst

        sub = df.loc[df["date"] >= min_date]
        if sub.empty:
            continue

        ohlc_map[sym] = {
            row.date: (
                float(row.open),
                float(row.high),
                float(row.low),
                float(row.close),
                float(row.sma10) if np.isfinite(row.sma10) else np.nan,
                float(row.sma50) if np.isfinite(row.sma50) else np.nan,
            )
            for row in sub.itertuples(index=False)
            if np.isfinite(row.open) and row.open > 0 and np.isfinite(row.close) and row.close > 0
        }

        sec = sector_map.get(sym, "Unknown")
        for key, flag_col, sc_col in [
            ("mom_v4", "is_mom", "mom_score"),
            ("vcp_bo", "is_vcp_bo", "vcp_score"),
            ("pb_confirm", "is_pb_confirm", "pb_score"),
            ("rs_burst", "is_rs_burst", "rs_score"),
        ]:
            part = sub.loc[sub[flag_col] & np.isfinite(sub[sc_col]), ["date", "close", sc_col]].copy()
            if not part.empty:
                part = part.rename(columns={sc_col: "score"})
                part["symbol"] = sym
                part["sector"] = sec
                chunks[key].append(part)

    signals_map: dict[str, dict[pd.Timestamp, pd.DataFrame]] = {}
    for key, lst in chunks.items():
        if lst:
            cat = pd.concat(lst, ignore_index=True)
            signals_map[key] = {
                dt: grp.sort_values("score", ascending=False)
                for dt, grp in cat.groupby("date")
            }
        else:
            signals_map[key] = {}

    return ohlc_map, signals_map


def run_sleeve_mtm(
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float, float]]],
    benchmark_df: pd.DataFrame,
    nifty_above_50: set[pd.Timestamp],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    mode: str,
    cand_by_date: dict[pd.Timestamp, pd.DataFrame] | None = None,
    signals_df: pd.DataFrame | None = None,
    initial_capital: float = 250_000.0,
    prob_threshold: float = 0.22,
    max_mae_limit: float = -0.095,
    min_turnover_cr: float = 5.0,
    require_nifty_above_50: bool = True,
    max_positions: int = 6,
    max_per_sector: int = 2,
    target_pct: float | None = 0.12,
    stop_pct: float = 0.06,
    horizon: int | None = 10,
    trail_mode: str | None = None,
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
                        "exit_next_reason": None,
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

            o, h, l, c, sma10, sma50 = bar
            pos["days_held"] += 1
            pos["last_close"] = c
            exit_px = None
            exit_reason = None

            if pos["exit_next_open"]:
                exit_px, exit_reason = o, pos["exit_next_reason"] or "trail_exit"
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
                if trail_mode == "sma50_v4" and np.isfinite(sma50):
                    if c < sma50:
                        pos["below_sma50_streak"] += 1
                        if pos["below_sma50_streak"] >= 2 or c <= sma50 * 0.98:
                            pos["exit_next_open"] = True
                            pos["exit_next_reason"] = "sma50_v4_exit"
                    else:
                        pos["below_sma50_streak"] = 0
                elif trail_mode == "sma10" and pos["days_held"] >= 3 and np.isfinite(sma10):
                    if c < sma10:
                        pos["exit_next_open"] = True
                        pos["exit_next_reason"] = "sma10_exit"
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
        elif cand_by_date is not None and dt in cand_by_date:
            candidates = cand_by_date[dt]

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
        win_rate = len(wins) / len(trades_df)
        avg_ret = float(trades_df["net_ret"].mean())
        avg_days = float(trades_df["days_held"].mean())
        pf = float(wins["net_pnl"].sum() / (abs(losses["net_pnl"].sum()) + 1e-8))
        h2_26 = int((pd.to_datetime(trades_df["entry_date"]) >= pd.Timestamp("2026-07-01")).sum())
        max_ls = max_losing_streak(trades_df)
    else:
        win_rate = avg_ret = avg_days = pf = 0.0
        h2_26 = max_ls = 0

    return {
        "trades": int(len(trades_df)),
        "h2_26": h2_26,
        "avg_days": round(avg_days, 1),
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
    parser = argparse.ArgumentParser(description="Step 4A: Short-Term Swing (5-12 Days) Strategy Backtest.")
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

    print(f"1/2 Loading OHLCV & computing 5-12d swing signals for {len(symbols)} stocks...", flush=True)
    ohlc_map, sig_map = load_market_and_short_term_signals(symbols, sector_map, min_sig_date)

    print("2/2 Running exact MTM backtests across Holdout, 2026 YTD, and Full 7Y OOS...", flush=True)

    strategies = [
        {
            "name": "Baseline: ML 22d (Current)",
            "kwargs": dict(
                mode="ml22", signals_df=signals_df, prob_threshold=prob_thresh,
                max_mae_limit=max_mae, min_turnover_cr=min_to_ml,
                require_nifty_above_50=False, max_positions=6,
                target_pct=0.20, stop_pct=0.08, horizon=22, trail_mode=None,
            ),
        },
        {
            "name": "ST-1: VCP 20d Breakout (+12%/-6%, 10d Exit)",
            "kwargs": dict(
                mode="vcp_bo", cand_by_date=sig_map["vcp_bo"],
                require_nifty_above_50=True, max_positions=6,
                target_pct=0.12, stop_pct=0.06, horizon=10, trail_mode=None,
            ),
        },
        {
            "name": "ST-2: VCP 20d Breakout (10 DMA Trail, Max 12d)",
            "kwargs": dict(
                mode="vcp_bo", cand_by_date=sig_map["vcp_bo"],
                require_nifty_above_50=True, max_positions=6,
                target_pct=None, stop_pct=0.06, horizon=12, trail_mode="sma10",
            ),
        },
        {
            "name": "ST-3: Confirmed Pullback Bounce (+10%/-5%, 8d Exit)",
            "kwargs": dict(
                mode="pb_confirm", cand_by_date=sig_map["pb_confirm"],
                require_nifty_above_50=True, max_positions=6,
                target_pct=0.10, stop_pct=0.05, horizon=8, trail_mode=None,
            ),
        },
        {
            "name": "ST-4: Short-Term RS Burst (+15%/-6%, 10d Exit)",
            "kwargs": dict(
                mode="rs_burst", cand_by_date=sig_map["rs_burst"],
                require_nifty_above_50=True, max_positions=6,
                target_pct=0.15, stop_pct=0.06, horizon=10, trail_mode=None,
            ),
        },
        {
            "name": "ST-5: Short-Term RS Burst (10 DMA Trail, Max 12d)",
            "kwargs": dict(
                mode="rs_burst", cand_by_date=sig_map["rs_burst"],
                require_nifty_above_50=True, max_positions=6,
                target_pct=None, stop_pct=0.06, horizon=12, trail_mode="sma10",
            ),
        },
    ]

    windows = [
        ("Holdout", holdout_start, max_sig_date),
        ("2026 YTD", ytd_start, max_sig_date),
        ("Full 7Y OOS", min_sig_date, max_sig_date),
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
            cand_by_date=sig_map["mom_v4"],
            initial_capital=half_cap,
            require_nifty_above_50=True,
            max_positions=10,
            max_per_sector=2,
            target_pct=None,
            stop_pct=0.08,
            horizon=None,
            trail_mode="sma50_v4",
            slippage_one_way=slip,
        )
        m_mom = summarize(eq_mom, tr_mom, half_cap)
        solo_results[w_label].append({"name": "Benchmark: Mom V4 Alone (₹2.5L)", **m_mom})

        for st in strategies:
            eq_a, tr_a = run_sleeve_mtm(
                ohlc_map=ohlc_map,
                benchmark_df=benchmark_df,
                nifty_above_50=nifty_above_50,
                start_date=w_start,
                end_date=w_end,
                initial_capital=half_cap,
                max_per_sector=2,
                slippage_one_way=slip,
                **st["kwargs"],
            )
            m_a = summarize(eq_a, tr_a, half_cap)
            solo_results[w_label].append({"name": st["name"], **m_a})

            eq_d, tr_d, corr = combine_sleeves(eq_a, tr_a, eq_mom, tr_mom)
            m_d = summarize(eq_d, tr_d, args.capital)
            dual_results[w_label].append({"name": f"50% {st['name']} + 50% Mom V4", "corr": corr, **m_d})

    def tbl_solo(rows: list[dict], show_h2: bool = True) -> list[str]:
        if show_h2:
            out = [
                "| Strategy (₹2.5L Standalone) | Trades | H2 '26 | Avg Hold | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in rows:
                out.append(
                    f"| {r['name']} | {r['trades']} | {r['h2_26']} | {r['avg_days']}d | {r['max_ls']} | "
                    f"{r['win_rate']:.1%} | {r['avg_ret']:+.2%} | {r['pf']:.2f} | {r['cagr']:.1%} | "
                    f"{r['sharpe']:.2f} | {r['calmar']:.2f} | **{r['max_dd']:.1%}** | {r['avg_util']:.1%} |"
                )
        else:
            out = [
                "| Strategy (₹2.5L Standalone) | Trades | Avg Hold | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in rows:
                out.append(
                    f"| {r['name']} | {r['trades']} | {r['avg_days']}d | {r['max_ls']} | "
                    f"{r['win_rate']:.1%} | {r['avg_ret']:+.2%} | {r['pf']:.2f} | {r['cagr']:.1%} | "
                    f"{r['sharpe']:.2f} | {r['calmar']:.2f} | **{r['max_dd']:.1%}** | {r['avg_util']:.1%} |"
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
        "# Step 4A: Short-Term Swing (5–12 Days) Backtest",
        f"- **Runtime:** {time.time() - t0:.1f}s | **Universe:** Nifty 500 (`>= 250d` listed, `TO >= ₹10 Cr`, `Nifty > 50 DMA` gate) | **Slippage:** {args.slippage_bps:.0f} bps/side + full Indian delivery charges",
        "- **Short-Term Strategies Tested (Zero ML Overfitting — 100% Rule-Based OOS across 7 Years):**",
        "  - **ST-1 / ST-2 (`VCP 20d Breakout`):** Tight volatility contraction (`ATR5 <= 1.05x ATR20`) + breakout above 20d high on `>= 1.5x` volume; exits at `+12%/-6%/10d` or `10 DMA trail / max 12d`.",
        "  - **ST-3 (`Confirmed Pullback Bounce`):** Uptrend stock (`>50 & >200 DMA`) with `RSI(5) < 35` dip in last 3d that reclaims prior day's high; exits at `+10%/-5%/8d`.",
        "  - **ST-4 / ST-5 (`Short-Term RS Burst`):** Top-ranked 10d/20d risk-adjusted strength (`+4%` to `+18%` in 10d, `>= 1.2x` volume, near 52W high); exits at `+15%/-6%/10d` or `10 DMA trail / max 12d`.",
        "",
        f"## 1A. Holdout — Standalone Sleeves ({holdout_start.date()} to {max_sig_date.date()})",
        *tbl_solo(solo_results["Holdout"], show_h2=True),
        "",
        f"## 1B. Holdout — Combined 50/50 Dual-Sleeve ({holdout_start.date()} to {max_sig_date.date()})",
        *tbl_dual(dual_results["Holdout"]),
        "",
        f"## 2A. 2026 YTD — Standalone Sleeves ({ytd_start.date()} to {max_sig_date.date()})",
        *tbl_solo(solo_results["2026 YTD"], show_h2=True),
        "",
        f"## 2B. 2026 YTD — Combined 50/50 Dual-Sleeve ({ytd_start.date()} to {max_sig_date.date()})",
        *tbl_dual(dual_results["2026 YTD"]),
        "",
        f"## 3A. Full 7-Year OOS — Standalone Sleeves ({min_sig_date.date()} to {max_sig_date.date()})",
        "_100% Out-of-Sample for `Mom V4` and `ST-1` through `ST-5` (`ML 22d` is in-sample prior to 2025-04-27)._",
        *tbl_solo(solo_results["Full 7Y OOS"], show_h2=False),
        "",
        f"## 3B. Full 7-Year OOS — Combined 50/50 Dual-Sleeve ({min_sig_date.date()} to {max_sig_date.date()})",
        *tbl_dual(dual_results["Full 7Y OOS"]),
    ]

    (ARTIFACTS_DIR / "step4_report.md").write_text("\n".join(lines))
    print(f"Done in {time.time() - t0:.1f}s! Saved artifacts/step4_report.md", flush=True)


if __name__ == "__main__":
    main()
