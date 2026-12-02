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


def load_ohlc_lookup(symbols: list[str], min_date: pd.Timestamp) -> dict[str, dict[pd.Timestamp, tuple[float, float, float, float]]]:
    lookup: dict[str, dict[pd.Timestamp, tuple[float, float, float, float]]] = {}
    for sym in symbols:
        p = RAW_STOCKS_DIR / f"{sym}.parquet"
        if not p.exists():
            continue
        df = normalize_dates(pd.read_parquet(p, columns=["date", "open", "high", "low", "close"]))
        df = df.loc[df["date"] >= min_date].drop_duplicates("date", keep="last").sort_values("date")
        lookup[sym] = {
            row.date: (float(row.open), float(row.high), float(row.low), float(row.close))
            for row in df.itertuples(index=False)
            if np.isfinite(row.open) and row.open > 0 and np.isfinite(row.close) and row.close > 0
        }
    return lookup


def run_mtm_backtest(
    signals_df: pd.DataFrame,
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float]]],
    benchmark_df: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    initial_capital: float = 500_000.0,
    prob_threshold: float = 0.22,
    max_mae_limit: float = -0.095,
    min_turnover_cr: float = 5.0,
    max_positions: int = 6,
    max_per_sector: int = 2,
    target_pct: float = 0.20,
    stop_pct: float = 0.08,
    horizon: int = 22,
    slippage_one_way: float = 0.0015,
    dp_charge: float = 15.93,
    liquid_yield_pa: float = 0.0,
    trail_breakeven_at: float | None = None,
    inverse_mae_sizing: bool = False,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """
    Exact daily OHLC mark-to-market portfolio engine:
      - Signals at day t Close -> queued for day t+1 Open execution (integer shares)
      - Overnight gap-down fills at Open (if Open <= stop_px); gap-up at Open (if Open >= target_px)
      - Intraday stop-first tie-breaking if a single candle touches both stop and target
      - Optional breakeven stop-raise for subsequent sessions after intraday High >= +trail_breakeven_at
      - Optional daily liquid ETF yield on unallocated cash
    """
    sub_sig = signals_df.loc[(signals_df["date"] >= start_date) & (signals_df["date"] <= end_date)].copy()
    all_dates = sorted(
        d for d in benchmark_df["date"].unique() if start_date <= d <= end_date
    )
    if len(all_dates) < 5:
        return {}, pd.DataFrame(), pd.DataFrame()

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
        # 0. Accrue daily liquid yield on idle cash
        if daily_liquid_rate > 0 and cash > 0:
            cash *= 1.0 + daily_liquid_rate

        # 1. Execute pending BUY orders from previous close at today's Open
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

                # Reserve ~0.5% buffer for buy statutory charges + slippage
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
                        "target_px": open_px * (1.0 + target_pct),
                        "days_held": 0,
                        "last_close": open_px,
                        "p_hit": order["p_hit"],
                        "pred_mae": order["pred_mae"],
                        "ev_score": order["ev_score"],
                        "trailed_be": False,
                    }
                )
            pending_orders = []

        # 2. Evaluate all open positions against today's OHLC
        still_open: list[dict] = []
        for pos in open_positions:
            sym = pos["symbol"]
            bar = ohlc_map.get(sym, {}).get(dt)
            if bar is None:
                still_open.append(pos)
                continue

            o, h, l, c = bar
            pos["days_held"] += 1
            pos["last_close"] = c
            exit_px = None
            exit_reason = None

            if pos["days_held"] == 1:
                # Entered at today's Open -> check intraday stop first, then target
                if l <= pos["stop_px"]:
                    exit_px = pos["stop_px"]
                    exit_reason = "stop"
                elif h >= pos["target_px"]:
                    exit_px = pos["target_px"]
                    exit_reason = "target"
            else:
                # Overnight gap-down / gap-up check at Open first
                if o <= pos["stop_px"]:
                    exit_px = o
                    exit_reason = "stop_gap"
                elif o >= pos["target_px"]:
                    exit_px = o
                    exit_reason = "target_gap"
                elif l <= pos["stop_px"]:
                    exit_px = pos["stop_px"]
                    exit_reason = "stop_be" if pos["trailed_be"] else "stop"
                elif h >= pos["target_px"]:
                    exit_px = pos["target_px"]
                    exit_reason = "target"

            if exit_px is None and pos["days_held"] >= horizon:
                exit_px = c
                exit_reason = "time"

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
                        "p_hit": round(pos["p_hit"], 4),
                        "pred_mae": round(pos["pred_mae"], 4),
                        "net_pnl": round(net_pnl, 2),
                        "net_ret": round(net_ret, 5),
                    }
                )
            else:
                # Optional breakeven trail applies from the NEXT session onward
                if (
                    trail_breakeven_at is not None
                    and not pos["trailed_be"]
                    and h >= pos["entry_px"] * (1.0 + trail_breakeven_at)
                ):
                    pos["stop_px"] = max(pos["stop_px"], pos["entry_px"] * 1.005)
                    pos["trailed_be"] = True
                still_open.append(pos)

        open_positions = still_open

        # 3. Record end-of-day exact Mark-to-Market NAV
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
        if slots_free <= 0 or dt not in sig_by_date:
            continue

        day_sig = sig_by_date[dt]
        eligible = day_sig[
            (day_sig["p_hit"] >= prob_threshold)
            & (day_sig["ev_score"] > 0.0)
            & (day_sig["pred_mae"] >= max_mae_limit)
            & (day_sig["med_to_20_cr"].fillna(0.0) >= min_turnover_cr)
        ]
        if eligible.empty:
            continue

        held_symbols = {p["symbol"] for p in open_positions}
        sector_counts: dict[str, int] = {}
        for p in open_positions:
            sector_counts[p["sector"]] = sector_counts.get(p["sector"], 0) + 1

        base_slot_cash = nav / max_positions
        avail_cash = cash

        for row in eligible.itertuples(index=False):
            if slots_free <= 0 or avail_cash < base_slot_cash * 0.25:
                break
            if row.symbol in held_symbols:
                continue
            if sector_counts.get(row.sector, 0) >= max_per_sector:
                continue

            if inverse_mae_sizing:
                # Scale down slot size if expected MAE is deeper than -8%
                scale = float(np.clip(0.08 / max(abs(row.pred_mae), 0.06), 0.50, 1.00))
                target_alloc = min(base_slot_cash * scale, avail_cash)
            else:
                target_alloc = min(base_slot_cash, avail_cash)

            pending_orders.append(
                {
                    "symbol": row.symbol,
                    "sector": row.sector,
                    "signal_date": dt,
                    "alloc_cash": target_alloc,
                    "p_hit": float(row.p_hit),
                    "pred_mae": float(row.pred_mae),
                    "ev_score": float(row.ev_score),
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
    downside = eq_df.loc[eq_df["daily_ret"] < 0, "daily_ret"]
    down_vol = float(downside.std() * np.sqrt(252.0)) if len(downside) > 1 else 1e-8
    sortino = float((eq_df["daily_ret"].mean() * 252.0) / (down_vol + 1e-8))
    calmar = float(cagr / (abs(max_dd) + 1e-8))
    avg_util = float(eq_df["utilization"].mean())

    b_sub = benchmark_df.set_index("date").reindex(eq_df["date"])["close"].ffill().bfill()
    b_eq = (b_sub / b_sub.iloc[0]).to_numpy(dtype=np.float64)
    b_cagr = float((b_eq[-1] ** (1.0 / years)) - 1.0)
    b_max_dd = float(((b_eq / np.maximum.accumulate(b_eq)) - 1.0).min())

    if not trades_df.empty:
        wins = trades_df.loc[trades_df["net_pnl"] > 0, "net_pnl"].sum()
        losses = -trades_df.loc[trades_df["net_pnl"] < 0, "net_pnl"].sum()
        pf = float(wins / (losses + 1e-8))
        win_rate = float((trades_df["net_ret"] > 0).mean())
        avg_net_ret = float(trades_df["net_ret"].mean())
        tgt_rate = float(trades_df["exit_reason"].isin(["target", "target_gap"]).mean())
        stp_mask = trades_df["exit_reason"].isin(["stop", "stop_gap", "stop_be"])
        stp_rate = float(stp_mask.mean())
        gap_stops = int((trades_df["exit_reason"] == "stop_gap").sum())
        avg_stop_ret = float(trades_df.loc[stp_mask, "net_ret"].mean()) if stp_mask.any() else 0.0
    else:
        pf = win_rate = avg_net_ret = tgt_rate = stp_rate = avg_stop_ret = 0.0
        gap_stops = 0

    metrics = {
        "final_nav": round(float(eq_df["nav"].iloc[-1]), 2),
        "trades": int(len(trades_df)),
        "win_rate": round(win_rate, 4),
        "target_hit": round(tgt_rate, 4),
        "stop_hit": round(stp_rate, 4),
        "gap_stops": gap_stops,
        "avg_stop_ret": round(avg_stop_ret, 4),
        "avg_net_ret": round(avg_net_ret, 4),
        "pf": round(pf, 2),
        "cagr": round(cagr, 4),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "max_dd": round(max_dd, 4),
        "avg_util": round(avg_util, 4),
        "bench_cagr": round(b_cagr, 4),
        "bench_max_dd": round(b_max_dd, 4),
    }
    return metrics, eq_df, trades_df


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4A: Exact Daily OHLC MTM Portfolio Backtest & Stress Tests.")
    parser.add_argument("--capital", type=float, default=500_000.0)
    parser.add_argument("--slippage-bps", type=float, default=15.0, help="One-way opening slippage in bps (15 = 0.15%)")
    parser.add_argument("--liquid-yield", type=float, default=0.06, help="Annual yield for liquid ETF comparison")
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if not SIGNALS_PARQUET.exists() or not STEP3_CONFIG.exists():
        raise FileNotFoundError("Missing Step 3B signals or step3_config.json. Run Step 3A & 3B first.")

    cfg = json.loads(STEP3_CONFIG.read_text())
    signals_df = normalize_dates(pd.read_parquet(SIGNALS_PARQUET))
    benchmark_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date")

    min_sig_date = signals_df["date"].min()
    max_sig_date = signals_df["date"].max()
    holdout_start = pd.Timestamp(cfg["holdout_locked_from"])
    pre_ho_end = holdout_start - pd.Timedelta(days=1)

    prob_thresh = float(cfg["selected_threshold"])
    max_mae = float(cfg["max_mae_limit"])
    min_to = float(cfg["min_turnover_cr"])
    horizon = int(cfg["horizon_sessions"])
    target_pct = float(cfg["target_pct"])
    stop_pct = float(cfg["stop_pct"])
    slip = args.slippage_bps / 10_000.0

    print(f"1/3 Loading raw OHLC for {signals_df['symbol'].nunique()} symbols ({min_sig_date.date()} -> {max_sig_date.date()})...", flush=True)
    ohlc_map = load_ohlc_lookup(sorted(signals_df["symbol"].unique()), min_sig_date)

    variants = [
        {
            "name": "Baseline (6 Slots, MAE >= -9.5%)",
            "max_positions": 6,
            "max_mae_limit": max_mae,
            "slippage": slip,
            "liquid_yield": 0.0,
            "trail_be": None,
            "inv_mae": False,
        },
        {
            "name": "8 Slots (Equal Weight)",
            "max_positions": 8,
            "max_mae_limit": max_mae,
            "slippage": slip,
            "liquid_yield": 0.0,
            "trail_be": None,
            "inv_mae": False,
        },
        {
            "name": "6 Slots + Breakeven Trail (+10%)",
            "max_positions": 6,
            "max_mae_limit": max_mae,
            "slippage": slip,
            "liquid_yield": 0.0,
            "trail_be": 0.10,
            "inv_mae": False,
        },
        {
            "name": "6 Slots + Relaxed MAE (-11.5%) & Inv-MAE Size",
            "max_positions": 6,
            "max_mae_limit": -0.115,
            "slippage": slip,
            "liquid_yield": 0.0,
            "trail_be": None,
            "inv_mae": True,
        },
        {
            "name": f"6 Slots + Idle Cash Liquid ETF ({args.liquid_yield:.0%})",
            "max_positions": 6,
            "max_mae_limit": max_mae,
            "slippage": slip,
            "liquid_yield": args.liquid_yield,
            "trail_be": None,
            "inv_mae": False,
        },
        {
            "name": "Stress Test: 6 Slots @ High Slippage (25 bps/side)",
            "max_positions": 6,
            "max_mae_limit": max_mae,
            "slippage": 0.0025,
            "liquid_yield": 0.0,
            "trail_be": None,
            "inv_mae": False,
        },
    ]

    print("2/3 Running exact daily OHLC mark-to-market simulations across 6 portfolio variants...", flush=True)
    full_rows, pre_rows, ho_rows = [], [], []
    baseline_eq, baseline_trades = pd.DataFrame(), pd.DataFrame()

    for idx_v, v in enumerate(variants):
        common = dict(
            signals_df=signals_df,
            ohlc_map=ohlc_map,
            benchmark_df=benchmark_df,
            initial_capital=args.capital,
            prob_threshold=prob_thresh,
            max_mae_limit=v["max_mae_limit"],
            min_turnover_cr=min_to,
            max_positions=v["max_positions"],
            max_per_sector=2,
            target_pct=target_pct,
            stop_pct=stop_pct,
            horizon=horizon,
            slippage_one_way=v["slippage"],
            liquid_yield_pa=v["liquid_yield"],
            trail_breakeven_at=v["trail_be"],
            inverse_mae_sizing=v["inv_mae"],
        )
        m_full, eq_full, tr_full = run_mtm_backtest(start_date=min_sig_date, end_date=max_sig_date, **common)
        m_pre, _, _ = run_mtm_backtest(start_date=min_sig_date, end_date=pre_ho_end, **common)
        m_ho, _, _ = run_mtm_backtest(start_date=holdout_start, end_date=max_sig_date, **common)

        full_rows.append({"name": v["name"], **m_full})
        pre_rows.append({"name": v["name"], **m_pre})
        ho_rows.append({"name": v["name"], **m_ho})

        if idx_v == 0:
            baseline_eq = eq_full
            baseline_trades = tr_full

        print(
            f"  [{idx_v+1}/{len(variants)}] {v['name']}: "
            f"Full CAGR={m_full['cagr']:.1%} (Sharpe={m_full['sharpe']:.2f}, MaxDD={m_full['max_dd']:.1%}) | "
            f"Holdout CAGR={m_ho['cagr']:.1%} (MaxDD={m_ho['max_dd']:.1%})",
            flush=True,
        )

    print("3/3 Writing Step 4A audit logs & markdown report...", flush=True)
    baseline_eq.to_csv(ARTIFACTS_DIR / "step4_equity_curve.csv", index=False)
    baseline_trades.to_csv(ARTIFACTS_DIR / "step4_trades.csv", index=False)

    step4_cfg = {
        "initial_capital": args.capital,
        "max_positions": 6,
        "max_per_sector": 2,
        "prob_threshold": prob_thresh,
        "max_mae_limit": max_mae,
        "min_turnover_cr": min_to,
        "target_pct": target_pct,
        "stop_pct": stop_pct,
        "horizon_sessions": horizon,
        "slippage_one_way": slip,
        "dp_charge": 15.93,
        "trail_breakeven_at": None,
        "inverse_mae_sizing": False,
    }
    (ARTIFACTS_DIR / "step4_config.json").write_text(json.dumps(step4_cfg, indent=2))

    def build_table(rows: list[dict]) -> list[str]:
        out = [
            "| Variant | Trades | Win% | Avg Ret | PF | Gap Stops | Avg Stop | CAGR | Sharpe | Sortino | Calmar | Max DD | Util | Nifty CAGR | Nifty DD |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            if not r.get("trades") and r.get("trades") != 0:
                continue
            out.append(
                f"| {r['name']} | {r['trades']} | {r['win_rate']:.1%} | {r['avg_net_ret']:.2%} | "
                f"{r['pf']:.2f} | {r['gap_stops']} | {r['avg_stop_ret']:.2%} | {r['cagr']:.1%} | "
                f"{r['sharpe']:.2f} | {r['sortino']:.2f} | {r['calmar']:.2f} | {r['max_dd']:.1%} | "
                f"{r['avg_util']:.1%} | {r['bench_cagr']:.1%} | {r['bench_max_dd']:.1%} |"
            )
        return out

    lines = [
        "# Step 4A Exact Daily OHLC Mark-to-Market Portfolio Report",
        f"- **Runtime:** {time.time() - t0:.1f}s | **Starting Capital:** ₹{args.capital:,.0f} (Integer Shares)",
        f"- **Frozen Signal Gate:** `p_hit >= {prob_thresh:.2f}`, `EV > 0`, `pred_mae >= {max_mae:.1%}`, `20d Med Turnover >= ₹{min_to:.1f} Cr`",
        f"- **Execution & Indian Costs:** t+1 Open entry, overnight gap-down/gap-up fills, ₹0 brokerage, 0.1% STT each side, 0.015% stamp duty, exchange/SEBI/GST, ₹15.93 DP/sell, +{args.slippage_bps:.0f} bps/side opening slippage (~0.54% round-trip)",
        "",
        f"## 1. Full Signal Window MTM Comparison ({min_sig_date.date()} to {max_sig_date.date()})",
        *build_table(full_rows),
        "",
        f"## 2. Pre-Holdout Window ({min_sig_date.date()} to {pre_ho_end.date()})",
        *build_table(pre_rows),
        "",
        f"## 3. Holdout Window ({holdout_start.date()} to {max_sig_date.date()})",
        *build_table(ho_rows),
    ]

    if not baseline_trades.empty:
        bt = baseline_trades.copy()
        bt["year"] = pd.to_datetime(bt["entry_date"]).dt.year
        lines.extend(
            [
                "",
                "## 4. Baseline (6 Slots) Exact MTM Year-by-Year Breakdown",
                "| Year | Trades | Win Rate | Avg Net Ret | Gap Stops | Net P&L (₹) |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for yr, grp in bt.groupby("year"):
            lines.append(
                f"| {yr} | {len(grp)} | {(grp['net_ret'] > 0).mean():.1%} | "
                f"{grp['net_ret'].mean():.2%} | {(grp['exit_reason'] == 'stop_gap').sum()} | "
                f"₹{grp['net_pnl'].sum():,.0f} |"
            )

    (ARTIFACTS_DIR / "step4_report.md").write_text("\n".join(lines))
    print(f"Done in {time.time() - t0:.1f}s! Saved artifacts/step4_report.md", flush=True)


if __name__ == "__main__":
    main()
