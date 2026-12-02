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
      2. mom_by_date[dt]   = Quality Leaders ranked by risk-adjusted momentum, including ext_50 (close / sma50)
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
        df["ext_50"] = close / sma50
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
            sub["is_leader"] & np.isfinite(sub["mom_score"]) & np.isfinite(sub["ext_50"]),
            ["date", "close", "ext_50", "mom_score", "med_to_20_cr"],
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
    cooldown_sessions: int = 0,
    ext_band: tuple[float, float] | None = None,
    two_day_sma50_exit: bool = False,
    sma50_buffer_pct: float = 0.02,
    slippage_one_way: float = 0.0015,
    dp_charge: float = 15.93,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_dates = sorted(d for d in benchmark_df["date"].unique() if start_date <= d <= end_date)
    sig_by_date: dict[pd.Timestamp, pd.DataFrame] = {}
    if mode == "ml22":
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
    cooldown_until: dict[str, int] = {}

    for idx_dt, dt in enumerate(all_dates):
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

                if cooldown_sessions > 0 and net_pnl < 0:
                    cooldown_until[sym] = idx_dt + cooldown_sessions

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
                if use_sma50_exit and np.isfinite(sma50):
                    if c < sma50:
                        pos["below_sma50_streak"] += 1
                        if two_day_sma50_exit:
                            if pos["below_sma50_streak"] >= 2 or c <= sma50 * (1.0 - sma50_buffer_pct):
                                pos["exit_next_open"] = True
                        else:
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
                pending_orders.append({"symbol": row.symbol, "sector": row.sector, "alloc_cash": alloc})
                held_symbols.add(row.symbol)
                sector_counts[row.sector] = sector_counts.get(row.sector, 0) + 1
                avail_cash -= alloc
                slots_free -= 1

        elif mode == "mom_v3":
            if dt not in nifty_above_50 or dt not in mom_by_date:
                continue
            day_mom = mom_by_date[dt]
            mask = day_mom["med_to_20_cr"].fillna(min_turnover_cr) >= min_turnover_cr
            if ext_band is not None:
                lo_ext, hi_ext = ext_band
                mask &= (day_mom["ext_50"] >= lo_ext) & (day_mom["ext_50"] <= hi_ext)
            eligible = day_mom.loc[mask]

            for row in eligible.itertuples(index=False):
                if slots_free <= 0 or avail_cash < base_slot_cash * 0.25:
                    break
                if row.symbol in held_symbols or sector_counts.get(row.sector, 0) >= max_per_sector:
                    continue
                if cooldown_sessions > 0 and idx_dt < cooldown_until.get(row.symbol, -1):
                    continue
                alloc = min(base_slot_cash, avail_cash)
                pending_orders.append({"symbol": row.symbol, "sector": row.sector, "alloc_cash": alloc})
                held_symbols.add(row.symbol)
                sector_counts[row.sector] = sector_counts.get(row.sector, 0) + 1
                avail_cash -= alloc
                slots_free -= 1

    return pd.DataFrame(equity_rows), pd.DataFrame(closed_trades)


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
        avg_win = float(wins["net_ret"].mean()) if win_cnt > 0 else 0.0
        avg_loss = float(losses["net_ret"].mean()) if loss_cnt > 0 else 0.0
        pf = float(wins["net_pnl"].sum() / (abs(losses["net_pnl"].sum()) + 1e-8))
        realized = float(trades_df["net_pnl"].sum())
    else:
        win_cnt = loss_cnt = 0
        win_rate = avg_win = avg_loss = pf = realized = 0.0

    return {
        "trades": int(len(trades_df)),
        "losses": loss_cnt,
        "win_rate": round(win_rate, 4),
        "avg_win": round(avg_win, 4),
        "avg_loss": round(avg_loss, 4),
        "pf": round(pf, 2),
        "cagr": round(cagr, 4),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "max_dd": round(max_dd, 4),
        "avg_util": round(avg_util, 4),
        "realized": round(realized, 0),
        "final_nav": round(float(eq["nav"].iloc[-1]), 0),
    }


def combine_sleeves(
    eq_ml: pd.DataFrame, tr_ml: pd.DataFrame, eq_mom: pd.DataFrame, tr_mom: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = pd.merge(eq_ml, eq_mom, on="date", suffixes=("_ml", "_mom"))
    m["nav"] = m["nav_ml"] + m["nav_mom"]
    m["cash"] = m["cash_ml"] + m["cash_mom"]
    m["invested"] = m["invested_ml"] + m["invested_mom"]
    m["utilization"] = np.where(m["nav"] > 0, m["invested"] / m["nav"], 0.0)
    return m[["date", "nav", "cash", "invested", "utilization"]], pd.concat([tr_ml, tr_mom], ignore_index=True)


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4A: Anti-Churn A/B Test on Dual-Sleeve (Mom V3 Filters).")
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

    sector_map = (
        signals_df.drop_duplicates("symbol", keep="last")
        .set_index("symbol")["sector"]
        .to_dict()
    )
    symbols = sorted(signals_df["symbol"].unique())

    print(f"1/3 Loading OHLCV & momentum factors for {len(symbols)} stocks...", flush=True)
    ohlc_map, mom_by_date = load_market_data(symbols, sector_map, min_sig_date)

    half_cap = args.capital * 0.50

    ml_common = dict(
        signals_df=signals_df,
        ohlc_map=ohlc_map,
        mom_by_date=mom_by_date,
        benchmark_df=benchmark_df,
        nifty_above_50=nifty_above_50,
        mode="ml22",
        initial_capital=half_cap,
        prob_threshold=prob_thresh,
        max_mae_limit=max_mae,
        min_turnover_cr=min_to_ml,
        max_positions=6,
        max_per_sector=2,
        target_pct=0.20,
        stop_pct=0.08,
        horizon=22,
        use_sma50_exit=False,
        slippage_one_way=slip,
    )
    eq_ml_ho, tr_ml_ho = run_sleeve_mtm(start_date=holdout_start, end_date=max_sig_date, **ml_common)

    variants = [
        {"name": "1. Current Baseline (No Filters)", "cd": 0, "band": None, "two_day": False},
        {"name": "2. + 15d Loss Cooldown", "cd": 15, "band": None, "two_day": False},
        {"name": "3. + 50DMA Band (1.03x–1.22x)", "cd": 0, "band": (1.03, 1.22), "two_day": False},
        {"name": "4. + 2-Day / -2% 50DMA Exit", "cd": 0, "band": None, "two_day": True},
        {"name": "5. Cooldown + 50DMA Band", "cd": 15, "band": (1.03, 1.22), "two_day": False},
        {"name": "6. Cooldown + 2-Day 50DMA Exit", "cd": 15, "band": None, "two_day": True},
        {"name": "7. 50DMA Band + 2-Day 50DMA Exit", "cd": 0, "band": (1.03, 1.22), "two_day": True},
        {"name": "8. All 3 Combined", "cd": 15, "band": (1.03, 1.22), "two_day": True},
    ]

    print("2/3 Running A/B tests across Holdout Dual-Sleeve, 7Y OOS Mom V3, and 2026 YTD...", flush=True)
    ho_dual_rows, oos7_mom_rows, ytd_mom_rows = [], [], []

    for idx_v, v in enumerate(variants):
        mom_common = dict(
            signals_df=signals_df,
            ohlc_map=ohlc_map,
            mom_by_date=mom_by_date,
            benchmark_df=benchmark_df,
            nifty_above_50=nifty_above_50,
            mode="mom_v3",
            initial_capital=half_cap,
            min_turnover_cr=10.0,
            max_positions=10,
            max_per_sector=2,
            target_pct=None,
            stop_pct=0.08,
            horizon=None,
            use_sma50_exit=True,
            cooldown_sessions=v["cd"],
            ext_band=v["band"],
            two_day_sma50_exit=v["two_day"],
            sma50_buffer_pct=0.02,
            slippage_one_way=slip,
        )
        eq_m_ho, tr_m_ho = run_sleeve_mtm(start_date=holdout_start, end_date=max_sig_date, **mom_common)
        eq_dual_ho, tr_dual_ho = combine_sleeves(eq_ml_ho, tr_ml_ho, eq_m_ho, tr_m_ho)
        m_ho = summarize(eq_dual_ho, tr_dual_ho, args.capital)

        eq_m_7y, tr_m_7y = run_sleeve_mtm(start_date=min_sig_date, end_date=max_sig_date, **mom_common)
        m_7y = summarize(eq_m_7y, tr_m_7y, half_cap)

        eq_m_ytd, tr_m_ytd = run_sleeve_mtm(start_date=ytd_start, end_date=max_sig_date, **mom_common)
        m_ytd = summarize(eq_m_ytd, tr_m_ytd, half_cap)

        ho_dual_rows.append({"name": v["name"], **m_ho})
        oos7_mom_rows.append({"name": v["name"], **m_7y})
        ytd_mom_rows.append({"name": v["name"], **m_ytd})

        print(
            f"  [{idx_v+1}/{len(variants)}] {v['name']}: "
            f"HO Dual CAGR={m_ho['cagr']:.1%}, WR={m_ho['win_rate']:.1%}, Losses={m_ho['losses']}, Sharpe={m_ho['sharpe']:.2f}, MaxDD={m_ho['max_dd']:.1%} | "
            f"7Y Mom CAGR={m_7y['cagr']:.1%}, WR={m_7y['win_rate']:.1%}, MaxDD={m_7y['max_dd']:.1%}",
            flush=True,
        )

    def build_table(rows: list[dict]) -> list[str]:
        out = [
            "| Variant | Trades | Losses | Win% | Avg Win | Avg Loss | PF | CAGR | Sharpe | Calmar | Max DD | Util |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            out.append(
                f"| {r['name']} | {r['trades']} | {r['losses']} | {r['win_rate']:.1%} | "
                f"{r['avg_win']:+.2%} | {r['avg_loss']:.2%} | {r['pf']:.2f} | {r['cagr']:.1%} | "
                f"{r['sharpe']:.2f} | {r['calmar']:.2f} | **{r['max_dd']:.1%}** | {r['avg_util']:.1%} |"
            )
        return out

    lines = [
        "# Step 4A Final Anti-Churn A/B Test (50/50 Dual-Sleeve)",
        f"- **Runtime:** {time.time() - t0:.1f}s | **Capital:** ₹{args.capital:,.0f} (₹2.5L ML 22d + ₹2.5L Mom V3) | **Slippage:** {args.slippage_bps:.0f} bps/side",
        "- **Filters Tested on Sleeve B (Mom V3):**",
        "  - **15d Loss Cooldown:** Skip re-entering any symbol for 15 trading sessions after a losing exit.",
        "  - **50 DMA Extension Band (`1.03x–1.22x`):** Avoid buying stocks hugging the 50 DMA (`<3%` above) or parabolic spikes (`>22%` above).",
        "  - **2-Day / -2% 50 DMA Exit:** Exit only after 2 consecutive closes `< 50 DMA` OR a single close `<= -2%` below 50 DMA (hard `-8%` stop unchanged).",
        "",
        f"## 1. True Out-of-Sample Holdout — Combined 50/50 Dual-Sleeve ({holdout_start.date()} to {max_sig_date.date()})",
        *build_table(ho_dual_rows),
        "",
        f"## 2. Full 7-Year 100% Out-of-Sample — Mom V3 Sleeve Alone ({min_sig_date.date()} to {max_sig_date.date()})",
        "_Primary anti-overfitting check: a filter should improve or hold 7-year OOS Calmar/Sharpe, not just 2026._",
        *build_table(oos7_mom_rows),
        "",
        f"## 3. 2026 YTD Audit — Mom V3 Sleeve Alone ({ytd_start.date()} to {max_sig_date.date()})",
        *build_table(ytd_mom_rows),
    ]

    (ARTIFACTS_DIR / "step4_report.md").write_text("\n".join(lines))
    print(f"Done in {time.time() - t0:.1f}s! Saved artifacts/step4_report.md", flush=True)


if __name__ == "__main__":
    main()
