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
    """Indian equity delivery buy charges (₹0 discount brokerage) + slippage."""
    stt = 0.0010 * notional
    stamp = 0.00015 * notional
    exch_sebi = 0.000035 * notional
    gst = 0.18 * exch_sebi
    return stt + stamp + exch_sebi + gst + (slippage * notional)


def calc_sell_cost(notional: float, slippage: float, dp_charge: float = 15.93) -> float:
    """Indian equity delivery sell charges (₹0 discount brokerage + DP charge) + slippage."""
    stt = 0.0010 * notional
    exch_sebi = 0.000035 * notional
    gst = 0.18 * exch_sebi
    return stt + exch_sebi + gst + (slippage * notional) + dp_charge


def load_market_data(
    symbols: list[str],
    sector_map: dict[str, str],
    min_date: pd.Timestamp,
) -> tuple[
    dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]],
    dict[str, set[pd.Timestamp]],
    dict[pd.Timestamp, pd.DataFrame],
]:
    """
    Loads raw OHLCV for all symbols and precomputes:
      1. ohlc_map[sym][dt] = (open, high, low, close, sma50)
      2. leader_map[sym] = set of dates passing Quality Leader criteria:
            >= 250 sessions listed (no fresh IPOs)
            Close > 50 DMA and Close > 200 DMA
            Close >= 80% of 252-day High (within 20% of 52W High)
            6M Return > 0
      3. mom_by_date[dt] = DataFrame of Quality Leaders ranked by risk-adjusted momentum:
            mom_score = (0.5 * 6M_ret + 0.5 * 3M_ret) / (6M_ann_vol + 0.05)
    """
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]] = {}
    leader_map: dict[str, set[pd.Timestamp]] = {}
    mom_chunks: list[pd.DataFrame] = []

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
        if df.empty:
            continue

        close = df["close"].astype(float)
        high = df["high"].astype(float)

        sma50 = close.rolling(50, min_periods=50).mean()
        sma200 = close.rolling(200, min_periods=200).mean()
        high252 = high.rolling(252, min_periods=200).max()
        sessions = np.arange(1, len(df) + 1)

        ret_3m = close.pct_change(63)
        ret_6m = close.pct_change(126)
        vol_6m = close.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)
        mom_score = (0.5 * ret_6m + 0.5 * ret_3m) / (vol_6m + 0.05)

        if has_vol:
            med_to_20_cr = (close * df["volume"].astype(float)).rolling(20, min_periods=10).median() / 1e7
        else:
            med_to_20_cr = pd.Series(np.nan, index=df.index)

        is_leader = (
            (sessions >= 250)
            & (close > sma50)
            & (close > sma200)
            & (close >= 0.80 * high252)
            & (ret_6m > 0.0)
        )

        df["sma50"] = sma50
        df["is_leader"] = is_leader.fillna(False)
        df["mom_score"] = mom_score
        df["med_to_20_cr"] = med_to_20_cr

        sub = df.loc[df["date"] >= min_date]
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
        leader_map[sym] = set(sub.loc[sub["is_leader"], "date"])

        lead_sub = sub.loc[
            sub["is_leader"] & np.isfinite(sub["mom_score"]),
            ["date", "close", "mom_score", "med_to_20_cr"],
        ].copy()
        if not lead_sub.empty:
            lead_sub["symbol"] = sym
            lead_sub["sector"] = sector_map.get(sym, "Unknown")
            mom_chunks.append(lead_sub)

    if mom_chunks:
        all_mom = pd.concat(mom_chunks, ignore_index=True)
        mom_by_date = {
            dt: grp.sort_values("mom_score", ascending=False)
            for dt, grp in all_mom.groupby("date")
        }
    else:
        mom_by_date = {}

    return ohlc_map, leader_map, mom_by_date


def run_mtm_backtest(
    signals_df: pd.DataFrame,
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]],
    mom_by_date: dict[pd.Timestamp, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    mode: str = "ml",  # "ml" or "momentum"
    initial_capital: float = 500_000.0,
    prob_threshold: float = 0.22,
    max_mae_limit: float = -0.095,
    min_turnover_cr: float = 5.0,
    max_positions: int = 6,
    max_per_sector: int = 2,
    target_pct: float | None = 0.20,
    stop_pct: float = 0.08,
    horizon: int | None = 22,
    use_sma50_exit: bool = False,
    slippage_one_way: float = 0.0015,
    dp_charge: float = 15.93,
    liquid_yield_pa: float = 0.0,
    leader_map: dict[str, set[pd.Timestamp]] | None = None,
    require_leader: bool = False,
    uptrend_dates: set[pd.Timestamp] | None = None,
    uptrend_prob_threshold: float | None = None,
    require_nifty_uptrend: bool = False,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, list[dict]]:
    all_dates = sorted(d for d in benchmark_df["date"].unique() if start_date <= d <= end_date)
    if len(all_dates) < 5:
        return {}, pd.DataFrame(), pd.DataFrame(), []

    sig_by_date: dict[pd.Timestamp, pd.DataFrame] = {}
    if mode == "ml":
        sub_sig = signals_df.loc[(signals_df["date"] >= start_date) & (signals_df["date"] <= end_date)]
        sig_by_date = {
            dt: grp.sort_values("ev_score", ascending=False)
            for dt, grp in sub_sig.groupby("date")
        }

    cash = float(initial_capital)
    daily_liquid_rate = (1.0 + liquid_yield_pa) ** (1.0 / 252.0) - 1.0 if liquid_yield_pa > 0 else 0.0

    pending_orders: list[dict] = []
    open_positions: list[dict] = []
    closed_trades: list[dict] = []
    equity_rows: list[dict] = []

    for dt in all_dates:
        if daily_liquid_rate > 0 and cash > 0:
            cash *= 1.0 + daily_liquid_rate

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
                        "signal_date": order["signal_date"],
                        "entry_date": dt,
                        "entry_px": open_px,
                        "qty": qty,
                        "buy_cost": buy_cost,
                        "stop_px": open_px * (1.0 - stop_pct),
                        "target_px": open_px * (1.0 + target_pct) if target_pct is not None else None,
                        "days_held": 0,
                        "last_close": open_px,
                        "score": order["score"],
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

            # Pending next-open exit triggered by prior close < 50 DMA
            if pos["exit_next_open"]:
                exit_px = o
                exit_reason = "sma50_exit"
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
                        "signal_date": pos["signal_date"],
                        "entry_date": pos["entry_date"],
                        "exit_date": dt,
                        "symbol": sym,
                        "sector": pos["sector"],
                        "qty": pos["qty"],
                        "entry_px": round(pos["entry_px"], 2),
                        "exit_px": round(exit_px, 2),
                        "days_held": pos["days_held"],
                        "exit_reason": exit_reason,
                        "score": round(pos["score"], 4),
                        "net_pnl": round(net_pnl, 2),
                        "net_ret": round(net_ret, 5),
                    }
                )
            else:
                # Realistic 50 DMA exit: if today's close falls below 50 DMA, queue exit at tomorrow's Open
                if use_sma50_exit and np.isfinite(sma50) and c < sma50:
                    pos["exit_next_open"] = True
                still_open.append(pos)

        open_positions = still_open

        # 3. Record end-of-day exact MTM NAV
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

        # 4. Generate pending BUY orders at today's close for tomorrow's Open
        slots_free = max_positions - len(open_positions)
        if slots_free <= 0:
            continue
        if require_nifty_uptrend and (uptrend_dates is None or dt not in uptrend_dates):
            continue

        held_symbols = {p["symbol"] for p in open_positions}
        sector_counts: dict[str, int] = {}
        for p in open_positions:
            sector_counts[p["sector"]] = sector_counts.get(p["sector"], 0) + 1

        base_slot_cash = nav / max_positions
        avail_cash = cash

        if mode == "ml":
            if dt not in sig_by_date:
                continue
            eff_prob = prob_threshold
            if uptrend_prob_threshold is not None and uptrend_dates is not None and dt in uptrend_dates:
                eff_prob = uptrend_prob_threshold

            day_sig = sig_by_date[dt]
            eligible = day_sig[
                (day_sig["p_hit"] >= eff_prob)
                & (day_sig["ev_score"] > 0.0)
                & (day_sig["pred_mae"] >= max_mae_limit)
                & (day_sig["med_to_20_cr"].fillna(0.0) >= min_turnover_cr)
            ]
            for row in eligible.itertuples(index=False):
                if slots_free <= 0 or avail_cash < base_slot_cash * 0.25:
                    break
                if row.symbol in held_symbols or sector_counts.get(row.sector, 0) >= max_per_sector:
                    continue
                if require_leader and leader_map is not None and dt not in leader_map.get(row.symbol, set()):
                    continue

                target_alloc = min(base_slot_cash, avail_cash)
                pending_orders.append(
                    {
                        "symbol": row.symbol,
                        "sector": row.sector,
                        "signal_date": dt,
                        "alloc_cash": target_alloc,
                        "score": float(row.p_hit),
                    }
                )
                held_symbols.add(row.symbol)
                sector_counts[row.sector] = sector_counts.get(row.sector, 0) + 1
                avail_cash -= target_alloc
                slots_free -= 1

        elif mode == "momentum":
            if dt not in mom_by_date:
                continue
            day_mom = mom_by_date[dt]
            eligible = day_mom[day_mom["med_to_20_cr"].fillna(min_turnover_cr) >= min_turnover_cr]
            for row in eligible.itertuples(index=False):
                if slots_free <= 0 or avail_cash < base_slot_cash * 0.25:
                    break
                if row.symbol in held_symbols or sector_counts.get(row.sector, 0) >= max_per_sector:
                    continue

                target_alloc = min(base_slot_cash, avail_cash)
                pending_orders.append(
                    {
                        "symbol": row.symbol,
                        "sector": row.sector,
                        "signal_date": dt,
                        "alloc_cash": target_alloc,
                        "score": float(row.mom_score),
                    }
                )
                held_symbols.add(row.symbol)
                sector_counts[row.sector] = sector_counts.get(row.sector, 0) + 1
                avail_cash -= target_alloc
                slots_free -= 1

    eq_df = pd.DataFrame(equity_rows)
    trades_df = pd.DataFrame(closed_trades)

    eq_df["daily_ret"] = eq_df["nav"].pct_change().fillna(0.0)
    peak = eq_df["nav"].cummax()
    eq_df["drawdown"] = (eq_df["nav"] / peak) - 1.0

    years = max(0.25, len(eq_df) / 252.0)
    cagr = float((eq_df["nav"].iloc[-1] / initial_capital) ** (1.0 / years) - 1.0)
    max_dd = float(eq_df["drawdown"].min())
    vol = float(eq_df["daily_ret"].std() * np.sqrt(252.0))
    sharpe = float((eq_df["daily_ret"].mean() * 252.0) / (vol + 1e-8))
    calmar = float(cagr / (abs(max_dd) + 1e-8))
    avg_util = float(eq_df["utilization"].mean())

    b_sub = benchmark_df.set_index("date").reindex(eq_df["date"])["close"].ffill().bfill()
    b_eq = (b_sub / b_sub.iloc[0]).to_numpy(dtype=np.float64)
    b_cagr = float((b_eq[-1] ** (1.0 / years)) - 1.0)

    if not trades_df.empty:
        wins = trades_df.loc[trades_df["net_pnl"] > 0, "net_pnl"].sum()
        losses = -trades_df.loc[trades_df["net_pnl"] < 0, "net_pnl"].sum()
        pf = float(wins / (losses + 1e-8))
        win_rate = float((trades_df["net_ret"] > 0).mean())
        avg_net_ret = float(trades_df["net_ret"].mean())
        gap_stops = int((trades_df["exit_reason"] == "stop_gap").sum())
        sep_nov_closed = int(
            trades_df["entry_date"].between(pd.Timestamp("2026-09-01"), pd.Timestamp("2026-11-30")).sum()
        )
    else:
        pf = win_rate = avg_net_ret = 0.0
        gap_stops = sep_nov_closed = 0

    sep_nov_open = sum(
        1 for p in open_positions if pd.Timestamp("2026-09-01") <= p["entry_date"] <= pd.Timestamp("2026-11-30")
    )

    metrics = {
        "final_nav": round(float(eq_df["nav"].iloc[-1]), 2),
        "trades": int(len(trades_df)),
        "open_now": int(len(open_positions)),
        "sep_nov_26": sep_nov_closed + sep_nov_open,
        "win_rate": round(win_rate, 4),
        "gap_stops": gap_stops,
        "avg_net_ret": round(avg_net_ret, 4),
        "pf": round(pf, 2),
        "cagr": round(cagr, 4),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "max_dd": round(max_dd, 4),
        "avg_util": round(avg_util, 4),
        "bench_cagr": round(b_cagr, 4),
    }
    return metrics, eq_df, trades_df, open_positions


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4A: All-in-One ML vs 55d Stretch vs Pure Momentum-Leader MTM Backtest.")
    parser.add_argument("--capital", type=float, default=500_000.0)
    parser.add_argument("--slippage-bps", type=float, default=15.0)
    parser.add_argument("--liquid-yield", type=float, default=0.06)
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(STEP3_CONFIG.read_text())
    signals_df = normalize_dates(pd.read_parquet(SIGNALS_PARQUET))
    benchmark_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)

    benchmark_df["sma50"] = benchmark_df["close"].rolling(50, min_periods=50).mean()
    nifty_uptrend_dates = set(benchmark_df.loc[benchmark_df["close"] > benchmark_df["sma50"], "date"])

    min_sig_date = signals_df["date"].min()
    max_sig_date = signals_df["date"].max()
    holdout_start = pd.Timestamp(cfg["holdout_locked_from"])

    prob_thresh = float(cfg["selected_threshold"])
    max_mae = float(cfg["max_mae_limit"])
    min_to = float(cfg["min_turnover_cr"])
    slip = args.slippage_bps / 10_000.0

    sector_map = (
        signals_df.drop_duplicates("symbol", keep="last")
        .set_index("symbol")["sector"]
        .to_dict()
    )
    symbols = sorted(signals_df["symbol"].unique())

    print(f"1/3 Loading OHLCV & computing Leader/Momentum factors for {len(symbols)} stocks...", flush=True)
    ohlc_map, leader_map, mom_by_date = load_market_data(symbols, sector_map, min_sig_date)

    variants = [
        {
            "name": "1. ML Baseline (22d, +20%/-8%, p>=0.22)",
            "mode": "ml",
            "prob": prob_thresh,
            "uptrend_prob": None,
            "target": 0.20,
            "stop": 0.08,
            "horizon": 22,
            "sma50_exit": False,
            "require_leader": False,
            "req_nifty": False,
            "min_to": min_to,
            "liquid": 0.0,
        },
        {
            "name": "2. ML 55d Stretch (55d, +20%/-10%, Leader, p>=0.18)",
            "mode": "ml",
            "prob": 0.18,
            "uptrend_prob": None,
            "target": 0.20,
            "stop": 0.10,
            "horizon": 55,
            "sma50_exit": False,
            "require_leader": True,
            "req_nifty": False,
            "min_to": 10.0,
            "liquid": 0.0,
        },
        {
            "name": "3. ML 55d Stretch + Nifty>50DMA (p>=0.16 in Uptrend)",
            "mode": "ml",
            "prob": prob_thresh,
            "uptrend_prob": 0.16,
            "target": 0.20,
            "stop": 0.10,
            "horizon": 55,
            "sma50_exit": False,
            "require_leader": True,
            "req_nifty": False,
            "min_to": 10.0,
            "liquid": 0.0,
        },
        {
            "name": "4. Momentum Leaders (55d, +20%/-10%, TO>=10Cr)",
            "mode": "momentum",
            "prob": 0.0,
            "uptrend_prob": None,
            "target": 0.20,
            "stop": 0.10,
            "horizon": 55,
            "sma50_exit": False,
            "require_leader": True,
            "req_nifty": False,
            "min_to": 10.0,
            "liquid": 0.0,
        },
        {
            "name": "5. Momentum Leaders (50 DMA Trail, -10% SL, Uncapped)",
            "mode": "momentum",
            "prob": 0.0,
            "uptrend_prob": None,
            "target": None,
            "stop": 0.10,
            "horizon": None,
            "sma50_exit": True,
            "require_leader": True,
            "req_nifty": False,
            "min_to": 10.0,
            "liquid": 0.0,
        },
        {
            "name": "6. Momentum Leaders + Nifty>50DMA (50 DMA Trail)",
            "mode": "momentum",
            "prob": 0.0,
            "uptrend_prob": None,
            "target": None,
            "stop": 0.10,
            "horizon": None,
            "sma50_exit": True,
            "require_leader": True,
            "req_nifty": True,
            "min_to": 10.0,
            "liquid": 0.0,
        },
        {
            "name": f"7. Momentum Leaders + Nifty>50DMA (50 DMA + {args.liquid_yield:.0%} Liquid)",
            "mode": "momentum",
            "prob": 0.0,
            "uptrend_prob": None,
            "target": None,
            "stop": 0.10,
            "horizon": None,
            "sma50_exit": True,
            "require_leader": True,
            "req_nifty": True,
            "min_to": 10.0,
            "liquid": args.liquid_yield,
        },
    ]

    print("2/3 Running exact daily OHLC MTM simulations across all 7 strategies...", flush=True)
    ho_rows, full_rows = [], []
    mom_trail_ho_trades = pd.DataFrame()
    mom_trail_open: list[dict] = []

    for idx_v, v in enumerate(variants):
        common = dict(
            signals_df=signals_df,
            ohlc_map=ohlc_map,
            mom_by_date=mom_by_date,
            benchmark_df=benchmark_df,
            mode=v["mode"],
            initial_capital=args.capital,
            prob_threshold=v["prob"],
            max_mae_limit=max_mae,
            min_turnover_cr=v["min_to"],
            max_positions=6,
            max_per_sector=2,
            target_pct=v["target"],
            stop_pct=v["stop"],
            horizon=v["horizon"],
            use_sma50_exit=v["sma50_exit"],
            slippage_one_way=slip,
            liquid_yield_pa=v["liquid"],
            leader_map=leader_map,
            require_leader=v["require_leader"],
            uptrend_dates=nifty_uptrend_dates,
            uptrend_prob_threshold=v["uptrend_prob"],
            require_nifty_uptrend=v["req_nifty"],
        )
        m_ho, _, tr_ho, open_ho = run_mtm_backtest(start_date=holdout_start, end_date=max_sig_date, **common)
        m_full, _, _, _ = run_mtm_backtest(start_date=min_sig_date, end_date=max_sig_date, **common)

        ho_rows.append({"name": v["name"], **m_ho})
        full_rows.append({"name": v["name"], **m_full})

        if idx_v == 5:  # Variant 6: Momentum Leaders + Nifty>50DMA (50 DMA Trail)
            mom_trail_ho_trades = tr_ho
            mom_trail_open = open_ho

        print(
            f"  [{idx_v+1}/{len(variants)}] {v['name']}: "
            f"HO Trades={m_ho['trades']} (Sep-Nov26={m_ho['sep_nov_26']}), "
            f"CAGR={m_ho['cagr']:.1%}, Sharpe={m_ho['sharpe']:.2f}, MaxDD={m_ho['max_dd']:.1%} | "
            f"2020-26 CAGR={m_full['cagr']:.1%}, MaxDD={m_full['max_dd']:.1%}",
            flush=True,
        )

    def build_table(rows: list[dict]) -> list[str]:
        out = [
            "| Variant | Closed | Open | Sep-Nov '26 | Win% | Avg Ret | PF | Gap SL | CAGR | Sharpe | Calmar | Max DD | Util | Nifty CAGR |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            out.append(
                f"| {r['name']} | {r['trades']} | {r['open_now']} | {r['sep_nov_26']} | "
                f"{r['win_rate']:.1%} | {r['avg_net_ret']:.2%} | {r['pf']:.2f} | {r['gap_stops']} | "
                f"{r['cagr']:.1%} | {r['sharpe']:.2f} | {r['calmar']:.2f} | {r['max_dd']:.1%} | "
                f"{r['avg_util']:.1%} | {r['bench_cagr']:.1%} |"
            )
        return out

    lines = [
        "# Step 4A Master Comparison: ML 22d vs 55d Stretch vs Pure Momentum Leaders",
        f"- **Runtime:** {time.time() - t0:.1f}s | **Capital:** ₹{args.capital:,.0f} | **Slippage:** {args.slippage_bps:.0f} bps/side (~0.54% RT)",
        "- **Quality Leader Filter:** `>= 250 trading days` (no fresh IPOs), `Close > 50 & 200 DMA`, `within 20% of 52W High`, `6M Return > 0`",
        "- **Momentum Ranking:** `(0.5 * 6M_Ret + 0.5 * 3M_Ret) / (6M_Ann_Vol + 0.05)` | **50 DMA Exit:** Triggered on `Close < 50 DMA`, executed realistically at next-day Open.",
        "",
        f"## 1. True Out-of-Sample Holdout ({holdout_start.date()} to {max_sig_date.date()})",
        *build_table(ho_rows),
        "",
        f"## 2. Full 7-Year Window ({min_sig_date.date()} to {max_sig_date.date()})",
        "_Note: Variants 1–3 (ML) are in-sample before 2025-04-27. **Variants 4–7 (Pure Momentum Leaders) are 100% Out-of-Sample across all 7 years.**_",
        *build_table(full_rows),
        "",
        "## 3. Sample Institutional Leader Trades (Variant 6: Jul–Dec 2026)",
    ]

    if not mom_trail_ho_trades.empty:
        recent = mom_trail_ho_trades.loc[mom_trail_ho_trades["entry_date"] >= pd.Timestamp("2026-07-01")].copy()
        if not recent.empty:
            lines.extend(
                [
                    "### Closed Trades (Entered Jul–Dec 2026)",
                    "| Entry Date | Exit Date | Symbol | Sector | Days | Entry (₹) | Exit (₹) | Reason | Net Ret | Net P&L (₹) |",
                    "|---|---|---|---|---:|---:|---:|---|---:|---:|",
                ]
            )
            for r in recent.itertuples(index=False):
                lines.append(
                    f"| {r.entry_date.date()} | {r.exit_date.date()} | **{r.symbol}** | {r.sector} | "
                    f"{r.days_held} | {r.entry_px:.2f} | {r.exit_px:.2f} | {r.exit_reason} | "
                    f"{r.net_ret:+.2%} | ₹{r.net_pnl:,.0f} |"
                )

    if mom_trail_open:
        lines.extend(
            [
                "",
                f"### Currently Open Positions (as of {max_sig_date.date()})",
                "| Entry Date | Symbol | Sector | Days | Entry (₹) | CMP (₹) | Stop (₹) | Unrealized |",
                "|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for p in mom_trail_open:
            unr = (p["last_close"] / p["entry_px"]) - 1.0
            lines.append(
                f"| {p['entry_date'].date()} | **{p['symbol']}** | {p['sector']} | "
                f"{p['days_held']} | {p['entry_px']:.2f} | {p['last_close']:.2f} | "
                f"{p['stop_px']:.2f} | {unr:+.2%} |"
            )

    (ARTIFACTS_DIR / "step4_report.md").write_text("\n".join(lines))
    print(f"Done in {time.time() - t0:.1f}s! Saved artifacts/step4_report.md", flush=True)


if __name__ == "__main__":
    main()
