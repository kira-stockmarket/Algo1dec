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


def load_ohlc_and_quality(
    symbols: list[str],
    min_date: pd.Timestamp,
) -> dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float, int]]]:
    """
    Loads raw OHLCV for all symbols and precomputes:
      ohlc_map[sym][dt] = (open, high, low, close, sma50, sessions_listed)
    """
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float, int]]] = {}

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
        df = df[list(rename_map.keys())].rename(columns=rename_map)
        df = normalize_dates(df).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        if df.empty:
            continue

        close = df["close"].astype(float)
        df["sma50"] = close.rolling(50, min_periods=50).mean()
        df["sessions"] = np.arange(1, len(df) + 1)

        sub = df.loc[df["date"] >= min_date]
        ohlc_map[sym] = {
            row.date: (
                float(row.open),
                float(row.high),
                float(row.low),
                float(row.close),
                float(row.sma50) if np.isfinite(row.sma50) else np.nan,
                int(row.sessions),
            )
            for row in sub.itertuples(index=False)
            if np.isfinite(row.open) and row.open > 0 and np.isfinite(row.close) and row.close > 0
        }

    return ohlc_map


def run_ml22_variant(
    signals_df: pd.DataFrame,
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float, int]]],
    benchmark_df: pd.DataFrame,
    nifty_above_50: set[pd.Timestamp],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    initial_capital: float = 250_000.0,
    prob_threshold: float = 0.22,
    max_mae_limit: float = -0.095,
    min_turnover_cr: float = 5.0,
    max_positions: int = 6,
    max_per_sector: int = 2,
    target_pct: float = 0.20,
    stop_pct: float = 0.08,
    horizon: int = 22,
    require_nifty_above_50: bool = False,
    max_entries_per_day: int | None = None,
    min_sessions_listed: int = 0,
    require_close_above_50: bool = False,
    slippage_one_way: float = 0.0015,
    dp_charge: float = 15.93,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_dates = sorted(d for d in benchmark_df["date"].unique() if start_date <= d <= end_date)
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
                        "target_px": open_px * (1.0 + target_pct),
                        "days_held": 0,
                        "last_close": open_px,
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

            o, h, l, c, _, _ = bar
            pos["days_held"] += 1
            pos["last_close"] = c
            exit_px = None
            exit_reason = None

            if pos["days_held"] == 1:
                if l <= pos["stop_px"]:
                    exit_px, exit_reason = pos["stop_px"], "stop"
                elif h >= pos["target_px"]:
                    exit_px, exit_reason = pos["target_px"], "target"
            else:
                if o <= pos["stop_px"]:
                    exit_px, exit_reason = o, "stop_gap"
                elif o >= pos["target_px"]:
                    exit_px, exit_reason = o, "target_gap"
                elif l <= pos["stop_px"]:
                    exit_px, exit_reason = pos["stop_px"], "stop"
                elif h >= pos["target_px"]:
                    exit_px, exit_reason = pos["target_px"], "target"

            if exit_px is None and pos["days_held"] >= horizon:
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
        if slots_free <= 0 or dt not in sig_by_date:
            continue
        if require_nifty_above_50 and dt not in nifty_above_50:
            continue

        day_sig = sig_by_date[dt]
        eligible = day_sig[
            (day_sig["p_hit"] >= prob_threshold)
            & (day_sig["ev_score"] > 0.0)
            & (day_sig["pred_mae"] >= max_mae_limit)
            & (day_sig["med_to_20_cr"].fillna(0.0) >= min_turnover_cr)
        ]

        held_symbols = {p["symbol"] for p in open_positions}
        sector_counts: dict[str, int] = {}
        for p in open_positions:
            sector_counts[p["sector"]] = sector_counts.get(p["sector"], 0) + 1

        base_slot_cash = nav / max_positions
        avail_cash = cash
        entries_today = 0

        for row in eligible.itertuples(index=False):
            if slots_free <= 0 or avail_cash < base_slot_cash * 0.25:
                break
            if max_entries_per_day is not None and entries_today >= max_entries_per_day:
                break
            if row.symbol in held_symbols or sector_counts.get(row.sector, 0) >= max_per_sector:
                continue

            if min_sessions_listed > 0 or require_close_above_50:
                bar = ohlc_map.get(row.symbol, {}).get(dt)
                if bar is None:
                    continue
                _, _, _, c_px, sma50, sess = bar
                if min_sessions_listed > 0 and sess < min_sessions_listed:
                    continue
                if require_close_above_50 and (not np.isfinite(sma50) or c_px <= sma50):
                    continue

            alloc = min(base_slot_cash, avail_cash)
            pending_orders.append({"symbol": row.symbol, "sector": row.sector, "alloc_cash": alloc})
            held_symbols.add(row.symbol)
            sector_counts[row.sector] = sector_counts.get(row.sector, 0) + 1
            avail_cash -= alloc
            slots_free -= 1
            entries_today += 1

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
        "losses": loss_cnt,
        "max_ls": max_ls,
        "h2_26": h2_26,
        "win_rate": round(win_rate, 4),
        "avg_ret": round(avg_ret, 4),
        "pf": round(pf, 2),
        "cagr": round(cagr, 4),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "max_dd": round(max_dd, 4),
        "avg_util": round(avg_util, 4),
    }


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4A: ML 22d Upgrade A/B Backtest.")
    parser.add_argument("--capital", type=float, default=250_000.0)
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

    max_mae = float(cfg["max_mae_limit"])
    slip = args.slippage_bps / 10_000.0
    symbols = sorted(signals_df["symbol"].unique())

    print(f"1/3 Loading OHLCV & listing age for {len(symbols)} stocks...", flush=True)
    ohlc_map = load_ohlc_and_quality(symbols, min_sig_date)

    variants = [
        {"name": "1. Current ML 22d Baseline (p>=0.22, TO>=5Cr)", "p": 0.22, "to": 5.0, "nifty": False, "cap": None, "age": 0, "c50": False},
        {"name": "2. + Nifty > 50 DMA Gate", "p": 0.22, "to": 5.0, "nifty": True, "cap": None, "age": 0, "c50": False},
        {"name": "3. + Max 2 Entries/Day Stagger", "p": 0.22, "to": 5.0, "nifty": False, "cap": 2, "age": 0, "c50": False},
        {"name": "4. + Quality Floor (>=250d, TO>=10Cr, C>50D)", "p": 0.22, "to": 10.0, "nifty": False, "cap": None, "age": 250, "c50": True},
        {"name": "5. Gate + Stagger + Quality (p>=0.22)", "p": 0.22, "to": 10.0, "nifty": True, "cap": 2, "age": 250, "c50": True},
        {"name": "6. Gate + Stagger + Quality (p>=0.20)", "p": 0.20, "to": 10.0, "nifty": True, "cap": 2, "age": 250, "c50": True},
        {"name": "7. Gate + Stagger + Quality (p>=0.18)", "p": 0.18, "to": 10.0, "nifty": True, "cap": 2, "age": 250, "c50": True},
        {"name": "8. Gate + Stagger + Age>=250d, TO>=10Cr (p>=0.20, no C>50D)", "p": 0.20, "to": 10.0, "nifty": True, "cap": 2, "age": 250, "c50": False},
        {"name": "9. Gate + Stagger + Age>=250d, TO>=10Cr (p>=0.18, no C>50D)", "p": 0.18, "to": 10.0, "nifty": True, "cap": 2, "age": 250, "c50": False},
    ]

    print("2/3 Running ML 22d A/B tests across Holdout, 2026 YTD, and Full 7Y...", flush=True)
    ho_rows, ytd_rows, full_rows = [], [], []

    for idx_v, v in enumerate(variants):
        common = dict(
            signals_df=signals_df,
            ohlc_map=ohlc_map,
            benchmark_df=benchmark_df,
            nifty_above_50=nifty_above_50,
            initial_capital=args.capital,
            prob_threshold=v["p"],
            max_mae_limit=max_mae,
            min_turnover_cr=v["to"],
            max_positions=6,
            max_per_sector=2,
            target_pct=0.20,
            stop_pct=0.08,
            horizon=22,
            require_nifty_above_50=v["nifty"],
            max_entries_per_day=v["cap"],
            min_sessions_listed=v["age"],
            require_close_above_50=v["c50"],
            slippage_one_way=slip,
        )
        eq_ho, tr_ho = run_ml22_variant(start_date=holdout_start, end_date=max_sig_date, **common)
        eq_ytd, tr_ytd = run_ml22_variant(start_date=ytd_start, end_date=max_sig_date, **common)
        eq_full, tr_full = run_ml22_variant(start_date=min_sig_date, end_date=max_sig_date, **common)

        m_ho = summarize(eq_ho, tr_ho, args.capital)
        m_ytd = summarize(eq_ytd, tr_ytd, args.capital)
        m_full = summarize(eq_full, tr_full, args.capital)

        ho_rows.append({"name": v["name"], **m_ho})
        ytd_rows.append({"name": v["name"], **m_ytd})
        full_rows.append({"name": v["name"], **m_full})

        print(
            f"  [{idx_v+1}/{len(variants)}] {v['name']}: "
            f"HO CAGR={m_ho['cagr']:.1%}, WR={m_ho['win_rate']:.1%}, PF={m_ho['pf']:.2f}, MaxDD={m_ho['max_dd']:.1%}, MaxLS={m_ho['max_ls']} | "
            f"YTD Trades={m_ytd['trades']} (H2={m_ytd['h2_26']}), MaxLS={m_ytd['max_ls']}, CAGR={m_ytd['cagr']:.1%}",
            flush=True,
        )

    def build_table(rows: list[dict], show_h2: bool = True) -> list[str]:
        if show_h2:
            out = [
                "| Variant | Trades | H2 '26 | Losses | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in rows:
                out.append(
                    f"| {r['name']} | {r['trades']} | {r['h2_26']} | {r['losses']} | {r['max_ls']} | "
                    f"{r['win_rate']:.1%} | {r['avg_ret']:+.2%} | {r['pf']:.2f} | {r['cagr']:.1%} | "
                    f"{r['sharpe']:.2f} | {r['calmar']:.2f} | **{r['max_dd']:.1%}** | {r['avg_util']:.1%} |"
                )
        else:
            out = [
                "| Variant | Trades | Losses | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in rows:
                out.append(
                    f"| {r['name']} | {r['trades']} | {r['losses']} | {r['max_ls']} | "
                    f"{r['win_rate']:.1%} | {r['avg_ret']:+.2%} | {r['pf']:.2f} | {r['cagr']:.1%} | "
                    f"{r['sharpe']:.2f} | {r['calmar']:.2f} | **{r['max_dd']:.1%}** | {r['avg_util']:.1%} |"
                )
        return out

    lines = [
        "# Step 4A: ML 22d Upgrade A/B Backtest",
        f"- **Runtime:** {time.time() - t0:.1f}s | **Sleeve Capital:** ₹{args.capital:,.0f} (6 Slots, +20% Tgt / -8% SL / 22d Exit) | **Slippage:** {args.slippage_bps:.0f} bps/side",
        "- **Upgrades Tested:** `Nifty > 50 DMA` gate, `Max 2 entries/day` stagger, `>= 250d` listed + `TO >= ₹10 Cr` (+ optional `Close > 50 DMA`) quality floor, and `p_hit` thresholds (`0.22 / 0.20 / 0.18`).",
        "- **Key Columns:** `H2 '26` = trades entered from July 1, 2026 onward (checks the 5-month dry spell); `Max Streak` = longest consecutive losing streak.",
        "",
        f"## 1. True Out-of-Sample Holdout ({holdout_start.date()} to {max_sig_date.date()})",
        *build_table(ho_rows, show_h2=True),
        "",
        f"## 2. 2026 YTD Audit ({ytd_start.date()} to {max_sig_date.date()})",
        *build_table(ytd_rows, show_h2=True),
        "",
        f"## 3. Full 7-Year Window ({min_sig_date.date()} to {max_sig_date.date()})",
        "_Note: ML 22d is in-sample before 2025-04-27; use Section 1 (Holdout) as the primary decision table._",
        *build_table(full_rows, show_h2=False),
    ]

    (ARTIFACTS_DIR / "step4_report.md").write_text("\n".join(lines))
    print(f"Done in {time.time() - t0:.1f}s! Saved artifacts/step4_report.md", flush=True)


if __name__ == "__main__":
    main()
