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


def load_momentum_data(
    symbols: list[str],
    sector_map: dict[str, str],
    min_date: pd.Timestamp,
) -> tuple[
    dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float, float]]],
    dict[pd.Timestamp, pd.DataFrame],
]:
    """
    Loads raw OHLCV for all symbols and precomputes:
      1. ohlc_map[sym][dt] = (open, high, low, close, sma20, sma50)
      2. mom_by_date[dt] = DataFrame of Quality Leaders ranked by risk-adjusted momentum:
            >= 250 sessions listed (no fresh IPOs)
            Close > 50 DMA and Close > 200 DMA
            Close >= 80% of 252-day High (within 20% of 52W High)
            6M Return > 0
            mom_score = (0.5 * 6M_ret + 0.5 * 3M_ret) / (6M_ann_vol + 0.05)
    """
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float, float]]] = {}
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

        sma20 = close.rolling(20, min_periods=20).mean()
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

        df["sma20"] = sma20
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
                float(row.sma20) if np.isfinite(row.sma20) else np.nan,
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


def run_v6_stress_test(
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float, float]]],
    mom_by_date: dict[pd.Timestamp, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    nifty_above_50: set[pd.Timestamp],
    nifty_below_50: set[pd.Timestamp],
    nifty_below_200: set[pd.Timestamp],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    initial_capital: float = 500_000.0,
    max_positions: int = 6,
    max_per_sector: int = 2,
    stop_pct: float = 0.10,
    min_turnover_cr: float = 10.0,
    crash_mode: str = "none",  # "none" | "nifty200_sma20" | "nifty200_all" | "nifty50_sma20"
    slippage_one_way: float = 0.0015,
    dp_charge: float = 15.93,
    liquid_yield_pa: float = 0.0,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, list[dict]]:
    all_dates = sorted(d for d in benchmark_df["date"].unique() if start_date <= d <= end_date)
    if len(all_dates) < 5:
        return {}, pd.DataFrame(), pd.DataFrame(), []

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
                        "days_held": 0,
                        "last_close": open_px,
                        "score": order["score"],
                        "pending_exit_reason": None,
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

            o, h, l, c, sma20, sma50 = bar
            pos["days_held"] += 1
            pos["last_close"] = c
            exit_px = None
            exit_reason = None

            if pos["pending_exit_reason"] is not None:
                exit_px = o
                exit_reason = pos["pending_exit_reason"]
            elif pos["days_held"] == 1:
                if l <= pos["stop_px"]:
                    exit_px, exit_reason = pos["stop_px"], "stop"
            else:
                if o <= pos["stop_px"]:
                    exit_px, exit_reason = o, "stop_gap"
                elif l <= pos["stop_px"]:
                    exit_px, exit_reason = pos["stop_px"], "stop"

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
                        "net_pnl": round(net_pnl, 2),
                        "net_ret": round(net_ret, 5),
                    }
                )
            else:
                # End-of-day exit triggers -> executed realistically at tomorrow's Open
                if crash_mode == "nifty200_all" and dt in nifty_below_200:
                    pos["pending_exit_reason"] = "crash_nifty200"
                elif crash_mode == "nifty200_sma20" and dt in nifty_below_200 and np.isfinite(sma20) and c < sma20:
                    pos["pending_exit_reason"] = "crash_sma20"
                elif crash_mode == "nifty50_sma20" and dt in nifty_below_50 and np.isfinite(sma20) and c < sma20:
                    pos["pending_exit_reason"] = "def_sma20"
                elif np.isfinite(sma50) and c < sma50:
                    pos["pending_exit_reason"] = "sma50_exit"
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

        # 4. Queue next-morning BUY orders only when Nifty > 50 DMA (and not in crash liquidation)
        slots_free = max_positions - len(open_positions)
        if slots_free <= 0 or dt not in nifty_above_50:
            continue
        if crash_mode in ("nifty200_all", "nifty200_sma20") and dt in nifty_below_200:
            continue
        if dt not in mom_by_date:
            continue

        held_symbols = {p["symbol"] for p in open_positions}
        sector_counts: dict[str, int] = {}
        for p in open_positions:
            sector_counts[p["sector"]] = sector_counts.get(p["sector"], 0) + 1

        base_slot_cash = nav / max_positions
        avail_cash = cash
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
    dd_date = str(eq_df.loc[eq_df["drawdown"].idxmin(), "date"].date())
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
        gap_stops = int((trades_df["exit_reason"] == "stop_gap").sum())
    else:
        pf = win_rate = avg_net_ret = 0.0
        gap_stops = 0

    metrics = {
        "final_nav": round(float(eq_df["nav"].iloc[-1]), 2),
        "trades": int(len(trades_df)),
        "open_now": int(len(open_positions)),
        "win_rate": round(win_rate, 4),
        "gap_stops": gap_stops,
        "avg_net_ret": round(avg_net_ret, 4),
        "pf": round(pf, 2),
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
    return metrics, eq_df, trades_df, open_positions


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4A: Variant 6 Drawdown Stress Test (Slots, Stop & Crash Protection).")
    parser.add_argument("--capital", type=float, default=500_000.0)
    parser.add_argument("--slippage-bps", type=float, default=15.0)
    parser.add_argument("--liquid-yield", type=float, default=0.06)
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(STEP3_CONFIG.read_text())
    signals_df = normalize_dates(pd.read_parquet(SIGNALS_PARQUET))
    benchmark_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)

    benchmark_df["sma50"] = benchmark_df["close"].rolling(50, min_periods=50).mean()
    benchmark_df["sma200"] = benchmark_df["close"].rolling(200, min_periods=200).mean()

    nifty_above_50 = set(benchmark_df.loc[benchmark_df["close"] > benchmark_df["sma50"], "date"])
    nifty_below_50 = set(benchmark_df.loc[benchmark_df["close"] < benchmark_df["sma50"], "date"])
    nifty_below_200 = set(benchmark_df.loc[benchmark_df["close"] < benchmark_df["sma200"], "date"])

    min_sig_date = signals_df["date"].min()
    max_sig_date = signals_df["date"].max()
    holdout_start = pd.Timestamp(cfg["holdout_locked_from"])
    slip = args.slippage_bps / 10_000.0

    sector_map = (
        signals_df.drop_duplicates("symbol", keep="last")
        .set_index("symbol")["sector"]
        .to_dict()
    )
    symbols = sorted(signals_df["symbol"].unique())

    print(f"1/3 Loading OHLCV & momentum factors for {len(symbols)} stocks...", flush=True)
    ohlc_map, mom_by_date = load_momentum_data(symbols, sector_map, min_sig_date)

    variants = [
        {
            "name": "1. V6 Reference (6 Slots, -10% SL, No Crash Exit)",
            "slots": 6,
            "stop": 0.10,
            "crash": "none",
            "liquid": 0.0,
        },
        {
            "name": "2. 10 Slots (-10% SL, No Crash Exit)",
            "slots": 10,
            "stop": 0.10,
            "crash": "none",
            "liquid": 0.0,
        },
        {
            "name": "3. 10 Slots + -8% SL (No Crash Exit)",
            "slots": 10,
            "stop": 0.08,
            "crash": "none",
            "liquid": 0.0,
        },
        {
            "name": "4. 10 Slots + -8% SL + Nifty<200DMA -> Exit <20DMA",
            "slots": 10,
            "stop": 0.08,
            "crash": "nifty200_sma20",
            "liquid": 0.0,
        },
        {
            "name": "5. 10 Slots + -8% SL + Nifty<200DMA -> Exit ALL to Cash",
            "slots": 10,
            "stop": 0.08,
            "crash": "nifty200_all",
            "liquid": 0.0,
        },
        {
            "name": "6. 10 Slots + -8% SL + Nifty<50DMA -> Exit <20DMA",
            "slots": 10,
            "stop": 0.08,
            "crash": "nifty50_sma20",
            "liquid": 0.0,
        },
        {
            "name": "7. 6 Slots + -8% SL + Nifty<50DMA -> Exit <20DMA",
            "slots": 6,
            "stop": 0.08,
            "crash": "nifty50_sma20",
            "liquid": 0.0,
        },
        {
            "name": f"8. 10 Slots + -8% SL + Nifty<50DMA -> Exit <20DMA (+{args.liquid_yield:.0%} Liquid)",
            "slots": 10,
            "stop": 0.08,
            "crash": "nifty50_sma20",
            "liquid": args.liquid_yield,
        },
    ]

    print("2/3 Running 7-Year OOS & Holdout MTM stress tests across 8 drawdown-control variants...", flush=True)
    full_rows, ho_rows = [], []
    best_calmar = -1.0
    best_name = ""
    best_eq = pd.DataFrame()
    best_open: list[dict] = []

    for idx_v, v in enumerate(variants):
        common = dict(
            ohlc_map=ohlc_map,
            mom_by_date=mom_by_date,
            benchmark_df=benchmark_df,
            nifty_above_50=nifty_above_50,
            nifty_below_50=nifty_below_50,
            nifty_below_200=nifty_below_200,
            initial_capital=args.capital,
            max_positions=v["slots"],
            max_per_sector=2,
            stop_pct=v["stop"],
            min_turnover_cr=10.0,
            crash_mode=v["crash"],
            slippage_one_way=slip,
            liquid_yield_pa=v["liquid"],
        )
        m_full, eq_full, _, _ = run_v6_stress_test(start_date=min_sig_date, end_date=max_sig_date, **common)
        m_ho, _, _, open_ho = run_v6_stress_test(start_date=holdout_start, end_date=max_sig_date, **common)

        full_rows.append({"name": v["name"], **m_full})
        ho_rows.append({"name": v["name"], **m_ho})

        if v["liquid"] == 0.0 and m_full["calmar"] > best_calmar:
            best_calmar = m_full["calmar"]
            best_name = v["name"]
            best_eq = eq_full
            best_open = open_ho

        print(
            f"  [{idx_v+1}/{len(variants)}] {v['name']}: "
            f"7Y CAGR={m_full['cagr']:.1%}, MaxDD={m_full['max_dd']:.1%} ({m_full['dd_date']}), Calmar={m_full['calmar']:.2f} | "
            f"HO CAGR={m_ho['cagr']:.1%}, MaxDD={m_ho['max_dd']:.1%}",
            flush=True,
        )

    def build_table(rows: list[dict]) -> list[str]:
        out = [
            "| Variant | Closed | Win% | Avg Ret | PF | Gap SL | CAGR | Sharpe | Sortino | Calmar | Max DD | DD Trough | Util | Nifty CAGR |",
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
        "# Step 4A Variant 6 Drawdown Stress Test (100% Out-of-Sample Rules)",
        f"- **Runtime:** {time.time() - t0:.1f}s | **Capital:** ₹{args.capital:,.0f} | **Slippage:** {args.slippage_bps:.0f} bps/side (~0.54% RT)",
        "- **Entry Gate:** `Nifty > 50 DMA`, `>= 250d` listed, `Close > 50 & 200 DMA`, `within 20% of 52W High`, `6M Ret > 0`, `20d Med TO >= ₹10 Cr`, `Max 2/Sector`",
        "- **Normal Exit:** Initial hard stop (`-10%` or `-8%`) or `Close < 50 DMA` (executed next-day Open). Crash modes tighten or liquidate on Nifty breakdown.",
        "",
        f"## 1. Full 7-Year Out-of-Sample Stress Test ({min_sig_date.date()} to {max_sig_date.date()})",
        *build_table(full_rows),
        "",
        f"## 2. Recent Holdout Window ({holdout_start.date()} to {max_sig_date.date()})",
        *build_table(ho_rows),
    ]

    if not best_eq.empty:
        eq = best_eq.copy()
        eq["year"] = pd.to_datetime(eq["date"]).dt.year
        lines.extend(
            [
                "",
                f"## 3. Year-by-Year MTM Performance — Best 7Y Calmar ({best_name})",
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

    if best_open:
        lines.extend(
            [
                "",
                f"## 4. Currently Open Leaders in {best_name} (as of {max_sig_date.date()})",
                "| Entry Date | Symbol | Sector | Days | Entry (₹) | CMP (₹) | Stop (₹) | Unrealized |",
                "|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for p in best_open:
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
