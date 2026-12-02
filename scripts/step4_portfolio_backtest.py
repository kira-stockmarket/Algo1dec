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
    dict[pd.Timestamp, pd.DataFrame],
]:
    """
    Loads raw OHLCV for all symbols and precomputes:
      1. ohlc_map[sym][dt] = (open, high, low, close, sma50)
      2. mom_by_date[dt] = DataFrame of Quality Leaders ranked by risk-adjusted momentum:
            >= 250 sessions listed (no fresh IPOs)
            Close > 50 DMA and Close > 200 DMA
            Close >= 80% of 252-day High (within 20% of 52W High)
            6M Return > 0
            mom_score = (0.5 * 6M_ret + 0.5 * 3M_ret) / (6M_ann_vol + 0.05)
    """
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]] = {}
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

    return ohlc_map, mom_by_date


def run_sleeve_mtm(
    signals_df: pd.DataFrame,
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]],
    mom_by_date: dict[pd.Timestamp, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    nifty_above_50: set[pd.Timestamp],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    mode: str,  # "ml22" or "mom_v3"
    initial_capital: float = 250_000.0,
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
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    all_dates = sorted(d for d in benchmark_df["date"].unique() if start_date <= d <= end_date)
    sig_by_date: dict[pd.Timestamp, pd.DataFrame] = {}
    if mode == "ml22":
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
                if use_sma50_exit and np.isfinite(sma50) and c < sma50:
                    pos["exit_next_open"] = True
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

        held_symbols = {p["symbol"] for p in open_positions}
        sector_counts: dict[str, int] = {}
        for p in open_positions:
            sector_counts[p["sector"]] = sector_counts.get(p["sector"], 0) + 1

        base_slot_cash = nav / max_positions
        avail_cash = cash

        if mode == "ml22":
            if dt not in sig_by_date:
                continue
            day_sig = sig_by_date[dt]
            eligible = day_sig[
                (day_sig["p_hit"] >= prob_threshold)
                & (day_sig["ev_score"] > 0.0)
                & (day_sig["pred_mae"] >= max_mae_limit)
                & (day_sig["med_to_20_cr"].fillna(0.0) >= min_turnover_cr)
            ]
            for row in eligible.itertuples(index=False):
                if slots_free <= 0 or avail_cash < base_slot_cash * 0.25:
                    break
                if row.symbol in held_symbols or sector_counts.get(row.sector, 0) >= max_per_sector:
                    continue
                alloc = min(base_slot_cash, avail_cash)
                pending_orders.append(
                    {"symbol": row.symbol, "sector": row.sector, "signal_date": dt, "alloc_cash": alloc}
                )
                held_symbols.add(row.symbol)
                sector_counts[row.sector] = sector_counts.get(row.sector, 0) + 1
                avail_cash -= alloc
                slots_free -= 1

        elif mode == "mom_v3":
            if dt not in nifty_above_50 or dt not in mom_by_date:
                continue
            day_mom = mom_by_date[dt]
            eligible = day_mom[day_mom["med_to_20_cr"].fillna(min_turnover_cr) >= min_turnover_cr]
            for row in eligible.itertuples(index=False):
                if slots_free <= 0 or avail_cash < base_slot_cash * 0.25:
                    break
                if row.symbol in held_symbols or sector_counts.get(row.sector, 0) >= max_per_sector:
                    continue
                alloc = min(base_slot_cash, avail_cash)
                pending_orders.append(
                    {"symbol": row.symbol, "sector": row.sector, "signal_date": dt, "alloc_cash": alloc}
                )
                held_symbols.add(row.symbol)
                sector_counts[row.sector] = sector_counts.get(row.sector, 0) + 1
                avail_cash -= alloc
                slots_free -= 1

    return pd.DataFrame(equity_rows), pd.DataFrame(closed_trades), open_positions


def summarize_curve(
    eq_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    initial_capital: float,
) -> dict:
    eq = eq_df.copy()
    eq["daily_ret"] = eq["nav"].pct_change().fillna(0.0)
    peak = eq["nav"].cummax()
    eq["drawdown"] = (eq["nav"] / peak) - 1.0

    years = max(0.25, len(eq) / 252.0)
    cagr = float((eq["nav"].iloc[-1] / initial_capital) ** (1.0 / years) - 1.0)
    max_dd = float(eq["drawdown"].min())
    dd_date = str(eq.loc[eq["drawdown"].idxmin(), "date"].date())
    vol = float(eq["daily_ret"].std() * np.sqrt(252.0))
    sharpe = float((eq["daily_ret"].mean() * 252.0) / (vol + 1e-8))
    downside = eq.loc[eq["daily_ret"] < 0, "daily_ret"]
    down_vol = float(downside.std() * np.sqrt(252.0)) if len(downside) > 1 else 1e-8
    sortino = float((eq["daily_ret"].mean() * 252.0) / (down_vol + 1e-8))
    calmar = float(cagr / (abs(max_dd) + 1e-8))
    avg_util = float(eq["utilization"].mean())

    b_sub = benchmark_df.set_index("date").reindex(eq["date"])["close"].ffill().bfill()
    b_eq = (b_sub / b_sub.iloc[0]).to_numpy(dtype=np.float64)
    b_cagr = float((b_eq[-1] ** (1.0 / years)) - 1.0)
    b_max_dd = float(((b_eq / np.maximum.accumulate(b_eq)) - 1.0).min())

    if not trades_df.empty:
        wins = trades_df.loc[trades_df["net_pnl"] > 0, "net_pnl"].sum()
        losses = -trades_df.loc[trades_df["net_pnl"] < 0, "net_pnl"].sum()
        pf = float(wins / (losses + 1e-8))
        win_rate = float((trades_df["net_ret"] > 0).mean())
        avg_net_ret = float(trades_df["net_ret"].mean())
        gap_stops = int((trades_df["exit_reason"] == "stop_gap").sum())
    else:
        pf = win_rate = avg_net_ret = 0.0
        gap_stops = 0

    return {
        "final_nav": round(float(eq["nav"].iloc[-1]), 2),
        "trades": int(len(trades_df)),
        "win_rate": round(win_rate, 4),
        "avg_net_ret": round(avg_net_ret, 4),
        "pf": round(pf, 2),
        "gap_stops": gap_stops,
        "cagr": round(cagr, 4),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "max_dd": round(max_dd, 4),
        "dd_date": dd_date,
        "avg_util": round(avg_util, 4),
        "bench_cagr": round(b_cagr, 4),
        "bench_max_dd": round(b_max_dd, 4),
    }


def evaluate_dual_blend(
    signals_df: pd.DataFrame,
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]],
    mom_by_date: dict[pd.Timestamp, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    nifty_above_50: set[pd.Timestamp],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    total_capital: float,
    ml_weight: float,
    prob_threshold: float,
    max_mae_limit: float,
    min_to_ml: float,
    slip: float,
    liquid_yield: float,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, list[dict], list[dict]]:
    mom_weight = 1.0 - ml_weight
    ml_cap = total_capital * ml_weight
    mom_cap = total_capital * mom_weight

    eq_ml, tr_ml, open_ml = run_sleeve_mtm(
        signals_df=signals_df,
        ohlc_map=ohlc_map,
        mom_by_date=mom_by_date,
        benchmark_df=benchmark_df,
        nifty_above_50=nifty_above_50,
        start_date=start_date,
        end_date=end_date,
        mode="ml22",
        initial_capital=ml_cap,
        prob_threshold=prob_threshold,
        max_mae_limit=max_mae_limit,
        min_turnover_cr=min_to_ml,
        max_positions=6,
        max_per_sector=2,
        target_pct=0.20,
        stop_pct=0.08,
        horizon=22,
        use_sma50_exit=False,
        slippage_one_way=slip,
        liquid_yield_pa=liquid_yield,
    )
    eq_mom, tr_mom, open_mom = run_sleeve_mtm(
        signals_df=signals_df,
        ohlc_map=ohlc_map,
        mom_by_date=mom_by_date,
        benchmark_df=benchmark_df,
        nifty_above_50=nifty_above_50,
        start_date=start_date,
        end_date=end_date,
        mode="mom_v3",
        initial_capital=mom_cap,
        min_turnover_cr=10.0,
        max_positions=10,
        max_per_sector=2,
        target_pct=None,
        stop_pct=0.08,
        horizon=None,
        use_sma50_exit=True,
        slippage_one_way=slip,
        liquid_yield_pa=liquid_yield,
    )

    m = pd.merge(eq_ml, eq_mom, on="date", suffixes=("_ml", "_mom"))
    m["nav"] = m["nav_ml"] + m["nav_mom"]
    m["cash"] = m["cash_ml"] + m["cash_mom"]
    m["invested"] = m["invested_ml"] + m["invested_mom"]
    m["open_slots"] = m["open_slots_ml"] + m["open_slots_mom"]
    m["utilization"] = np.where(m["nav"] > 0, m["invested"] / m["nav"], 0.0)

    comb_eq = m[["date", "nav", "cash", "invested", "open_slots", "utilization"]]
    comb_tr = pd.concat([tr_ml, tr_mom], ignore_index=True)
    metrics = summarize_curve(comb_eq, comb_tr, benchmark_df, total_capital)
    return metrics, comb_eq, comb_tr, open_ml, open_mom


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4A: Dual-Sleeve (22d ML Baseline + V3 Momentum Leaders) MTM Backtest.")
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

    prob_thresh = float(cfg["selected_threshold"])
    max_mae = float(cfg["max_mae_limit"])
    min_to_ml = float(cfg["min_turnover_cr"])
    slip = args.slippage_bps / 10_000.0

    sector_map = (
        signals_df.drop_duplicates("symbol", keep="last")
        .set_index("symbol")["sector"]
        .to_dict()
    )
    symbols = sorted(signals_df["symbol"].unique())

    print(f"1/3 Loading OHLCV & momentum factors for {len(symbols)} stocks...", flush=True)
    ohlc_map, mom_by_date = load_market_data(symbols, sector_map, min_sig_date)

    allocations = [
        ("1. 100% ML Baseline (22d, 6 Slots, -8% SL)", 1.00, 0.0),
        ("2. 70% ML Baseline / 30% Momentum V3", 0.70, 0.0),
        ("3. 50% ML Baseline / 50% Momentum V3 (Dual-Sleeve)", 0.50, 0.0),
        ("4. 30% ML Baseline / 70% Momentum V3", 0.30, 0.0),
        ("5. 0% ML / 100% Momentum V3 (10 Slots, -8% SL, 50DMA)", 0.00, 0.0),
        (f"6. 50/50 Dual-Sleeve + {args.liquid_yield:.0%} Liquid ETF on Cash", 0.50, args.liquid_yield),
    ]

    print("2/3 Running 7-Year & Holdout MTM simulations across sleeve allocations...", flush=True)
    full_rows, ho_rows = [], []
    dual_full_eq = pd.DataFrame()
    dual_ho_open_ml: list[dict] = []
    dual_ho_open_mom: list[dict] = []

    for idx_a, (label, ml_w, liq_y) in enumerate(allocations):
        common = dict(
            signals_df=signals_df,
            ohlc_map=ohlc_map,
            mom_by_date=mom_by_date,
            benchmark_df=benchmark_df,
            nifty_above_50=nifty_above_50,
            total_capital=args.capital,
            ml_weight=ml_w,
            prob_threshold=prob_thresh,
            max_mae_limit=max_mae,
            min_to_ml=min_to_ml,
            slip=slip,
            liquid_yield=liq_y,
        )
        m_full, eq_full, _, _, _ = evaluate_dual_blend(start_date=min_sig_date, end_date=max_sig_date, **common)
        m_ho, _, _, open_ml, open_mom = evaluate_dual_blend(start_date=holdout_start, end_date=max_sig_date, **common)

        full_rows.append({"name": label, **m_full})
        ho_rows.append({"name": label, **m_ho})

        if idx_a == 2:
            dual_full_eq = eq_full
            dual_ho_open_ml = open_ml
            dual_ho_open_mom = open_mom

        print(
            f"  [{idx_a+1}/{len(allocations)}] {label}: "
            f"HO CAGR={m_ho['cagr']:.1%}, Sharpe={m_ho['sharpe']:.2f}, MaxDD={m_ho['max_dd']:.1%} | "
            f"7Y CAGR={m_full['cagr']:.1%}, MaxDD={m_full['max_dd']:.1%} ({m_full['dd_date']})",
            flush=True,
        )

    def build_table(rows: list[dict]) -> list[str]:
        out = [
            "| Allocation | Trades | Win% | Avg Ret | PF | Gap SL | CAGR | Sharpe | Sortino | Calmar | Max DD | DD Trough | Util | Nifty CAGR |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
        for r in rows:
            out.append(
                f"| {r['name']} | {r['trades']} | {r['win_rate']:.1%} | {r['avg_net_ret']:.2%} | "
                f"{r['pf']:.2f} | {r['gap_stops']} | {r['cagr']:.1%} | {r['sharpe']:.2f} | "
                f"{r['sortino']:.2f} | {r['calmar']:.2f} | **{r['max_dd']:.1%}** | {r['dd_date']} | "
                f"{r['avg_util']:.1%} | {r['bench_cagr']:.1%} |"
            )
        return out

    lines = [
        "# Step 4A Dual-Sleeve Backtest: 22d ML Baseline + V3 Momentum Leaders",
        f"- **Runtime:** {time.time() - t0:.1f}s | **Capital:** ₹{args.capital:,.0f} | **Slippage:** {args.slippage_bps:.0f} bps/side (~0.54% RT)",
        "- **Sleeve A (ML 22d):** 6 slots, `p_hit >= 0.22`, `EV > 0`, `pred_mae >= -9.5%`, `TO >= ₹5 Cr`, `+20%` target / `-8%` stop / `22d` exit",
        "- **Sleeve B (Momentum V3):** 10 slots, `Nifty > 50 DMA`, `>= 250d` listed, `Close > 50 & 200 DMA`, `within 20% of 52W High`, `TO >= ₹10 Cr`, `-8%` stop / `50 DMA` trail",
        "",
        f"## 1. True Out-of-Sample Holdout ({holdout_start.date()} to {max_sig_date.date()})",
        *build_table(ho_rows),
        "",
        f"## 2. Full 7-Year Window ({min_sig_date.date()} to {max_sig_date.date()})",
        "_Note: Sleeve A (ML 22d) is in-sample before 2025-04-27; Sleeve B (Momentum V3) is 100% out-of-sample across all 7 years._",
        *build_table(full_rows),
    ]

    if not dual_full_eq.empty:
        eq = dual_full_eq.copy()
        eq["year"] = pd.to_datetime(eq["date"]).dt.year
        lines.extend(
            [
                "",
                "## 3. Year-by-Year MTM Performance — 50/50 Dual-Sleeve",
                "| Year | Start NAV (₹) | End NAV (₹) | Yearly Return | Intra-Year Max DD | Avg Util |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for yr, grp in eq.groupby("year"):
            start_nav = grp["nav"].iloc[0]
            end_nav = grp["nav"].iloc[-1]
            yr_ret = (end_nav / start_nav) - 1.0
            yr_dd = ((grp["nav"] / grp["nav"].cummax()) - 1.0).min()
            lines.append(
                f"| {yr} | ₹{start_nav:,.0f} | ₹{end_nav:,.0f} | {yr_ret:+.1%} | {yr_dd:.1%} | {grp['utilization'].mean():.1%} |"
            )

    lines.extend(["", f"## 4. Open Positions in 50/50 Dual-Sleeve (as of {max_sig_date.date()})"])
    if not dual_ho_open_ml and not dual_ho_open_mom:
        lines.append("_No open positions._")
    else:
        lines.extend(
            [
                "| Sleeve | Entry Date | Symbol | Sector | Days | Entry (₹) | CMP (₹) | Stop (₹) | Unrealized |",
                "|---|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for p in dual_ho_open_ml:
            unr = (p["last_close"] / p["entry_px"]) - 1.0
            lines.append(
                f"| ML 22d | {p['entry_date'].date()} | **{p['symbol']}** | {p['sector']} | "
                f"{p['days_held']} | {p['entry_px']:.2f} | {p['last_close']:.2f} | {p['stop_px']:.2f} | {unr:+.2%} |"
            )
        for p in dual_ho_open_mom:
            unr = (p["last_close"] / p["entry_px"]) - 1.0
            lines.append(
                f"| Mom V3 | {p['entry_date'].date()} | **{p['symbol']}** | {p['sector']} | "
                f"{p['days_held']} | {p['entry_px']:.2f} | {p['last_close']:.2f} | {p['stop_px']:.2f} | {unr:+.2%} |"
            )

    (ARTIFACTS_DIR / "step4_report.md").write_text("\n".join(lines))
    print(f"Done in {time.time() - t0:.1f}s! Saved artifacts/step4_report.md", flush=True)


if __name__ == "__main__":
    main()
