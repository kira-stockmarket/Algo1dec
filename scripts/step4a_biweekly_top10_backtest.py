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
OUT_DIR = Path("artifacts")


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    return df


def calc_buy_cost(notional: float, slippage: float) -> float:
    """2026 NSE equity delivery buy costs (₹0 brokerage, 0.1% STT, 0.015% stamp, exch+SEBI+GST)."""
    stt = 0.0010 * notional
    stamp = 0.00015 * notional
    exch_sebi = 0.0000317 * notional
    gst = 0.18 * exch_sebi
    return stt + stamp + exch_sebi + gst + (slippage * notional)


def calc_sell_cost(notional: float, slippage: float, dp_charge: float = 15.34) -> float:
    """2026 NSE equity delivery sell costs (₹0 brokerage, 0.1% STT, exch+SEBI+GST, DP charge)."""
    stt = 0.0010 * notional
    exch_sebi = 0.0000317 * notional
    gst = 0.18 * exch_sebi
    return stt + exch_sebi + gst + (slippage * notional) + dp_charge


def load_market_and_scores(
    symbols: list[str],
    sector_map: dict[str, str],
    min_turnover_cr: float,
) -> tuple[
    dict[str, dict[pd.Timestamp, tuple[float, float, float, float]]],
    pd.DataFrame,
]:
    """
    Upgraded scoring method for Step 4A:
      1. Skip-5d intermediate momentum (avoids buying overextended 1-week spikes)
      2. Downside-vol (Sortino) risk adjustment (doesn't penalise upside breakouts)
      3. Trend smoothness (% of green days in last 63 sessions)
      4. Up/Down volume accumulation ratio (buying pressure vs selling pressure)
      5. Overextension cap (skips >18% 5-day parabolic blow-offs)
    """
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float]]] = {}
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
        if len(df) < 160:
            continue

        open_s = df["open"].astype(float)
        high_s = df["high"].astype(float)
        low_s = df["low"].astype(float)
        close_s = df["close"].astype(float)
        daily_ret = close_s.pct_change()

        sma20 = close_s.rolling(20, min_periods=20).mean()
        sma50 = close_s.rolling(50, min_periods=50).mean()
        sma200 = close_s.rolling(200, min_periods=150).mean()
        high252 = high_s.rolling(252, min_periods=150).max()

        # 1. Skip-5d momentum (avoids buying 1-week overbought spikes)
        close_5d_ago = close_s.shift(5)
        ret_5d = close_s.pct_change(5)
        ret_21d_ex5 = (close_5d_ago / close_s.shift(26)) - 1.0
        ret_63d_ex5 = (close_5d_ago / close_s.shift(68)) - 1.0
        ret_126d_ex5 = (close_5d_ago / close_s.shift(131)) - 1.0

        # 2. Downside semi-volatility (only penalises red days)
        neg_ret = daily_ret.clip(upper=0.0)
        down_vol_63d = np.sqrt((neg_ret ** 2).rolling(63, min_periods=40).mean()) * np.sqrt(252.0)

        # 3. Trend smoothness (% of up-days over last 63 sessions)
        up_day_frac = (daily_ret > 0.0).rolling(63, min_periods=40).mean()

        # 4. Volume accumulation (up-day volume vs down-day volume over 20 sessions)
        if has_vol:
            vol_s = df["volume"].astype(float)
            med_to_20_cr = (close_s * vol_s).rolling(20, min_periods=10).median() / 1e7
            up_vol = vol_s.where(daily_ret > 0.0, 0.0).rolling(20, min_periods=10).sum()
            dn_vol = vol_s.where(daily_ret < 0.0, 0.0).rolling(20, min_periods=10).sum()
            vol_accum = np.log1p((up_vol + 1.0) / (dn_vol + 1.0)).clip(0.0, 2.0)
        else:
            med_to_20_cr = pd.Series(min_turnover_cr, index=df.index)
            vol_accum = pd.Series(0.69, index=df.index)

        # 5. Composite Sortino-Momentum Score
        raw_mom = 0.25 * ret_21d_ex5 + 0.40 * ret_63d_ex5 + 0.35 * ret_126d_ex5
        sortino_mom = raw_mom / (down_vol_63d + 0.08)
        overext_penalty = np.where(ret_5d > 0.12, 0.75, 1.0)
        near_high = close_s / high252.replace(0, np.nan)

        mom2w_score = sortino_mom * (0.5 + up_day_frac) * (0.75 + 0.25 * vol_accum) * overext_penalty

        df["med_to_20_cr"] = med_to_20_cr
        df["mom2w_score"] = mom2w_score
        df["eligible_mom"] = (
            (med_to_20_cr >= min_turnover_cr)
            & (close_s > sma50)
            & (close_s > sma200)
            & (close_s >= sma20 * 0.97)  # Allows healthy 0-3% pullback to 20 DMA
            & (near_high >= 0.82)
            & (ret_63d_ex5 > 0.0)
            & (ret_126d_ex5 > 0.0)
            & (ret_5d < 0.18)  # Skip parabolic blow-off candles
        ).fillna(False)

        valid_mask = np.isfinite(open_s) & (open_s > 0) & np.isfinite(close_s) & (close_s > 0)
        sub_valid = df.loc[valid_mask, ["date", "open", "high", "low", "close"]]
        ohlc_map[sym] = {
            pd.Timestamp(r.date): (float(r.open), float(r.high), float(r.low), float(r.close))
            for r in sub_valid.itertuples(index=False)
        }

        elig = df.loc[
            df["eligible_mom"] & np.isfinite(df["mom2w_score"]),
            ["date", "close", "med_to_20_cr", "mom2w_score"],
        ].copy()
        if not elig.empty:
            elig["symbol"] = sym
            elig["sector"] = sector_map.get(sym, "Unknown")
            mom_chunks.append(elig)

    mom_df = pd.concat(mom_chunks, ignore_index=True) if mom_chunks else pd.DataFrame()
    return ohlc_map, mom_df


def build_daily_rankings(
    mode: str,
    mom_df: pd.DataFrame,
    signals_df: pd.DataFrame | None,
    min_turnover_cr: float,
    max_mae: float,
) -> dict[pd.Timestamp, pd.DataFrame]:
    """
    Returns dict[date -> DataFrame(symbol, sector, upside_score, close)] sorted descending.
    """
    if mode == "mom2w" or signals_df is None or signals_df.empty:
        if mom_df.empty:
            return {}
        ranked = mom_df.rename(columns={"mom2w_score": "upside_score"})
        return {
            pd.Timestamp(dt): grp.sort_values("upside_score", ascending=False)[
                ["symbol", "sector", "upside_score", "close"]
            ]
            for dt, grp in ranked.groupby("date")
        }

    ml = signals_df[
        (signals_df["ev_score"] > 0.0)
        & (signals_df["pred_mae"] >= max_mae)
        & (signals_df["med_to_20_cr"].fillna(0.0) >= min_turnover_cr)
    ].copy()

    if mode == "ml":
        if ml.empty:
            return {}
        if "close" not in ml.columns:
            ml["close"] = np.nan
        ml["upside_score"] = ml["ev_score"]
        return {
            pd.Timestamp(dt): grp.sort_values("upside_score", ascending=False)[
                ["symbol", "sector", "upside_score", "close"]
            ]
            for dt, grp in ml.groupby("date")
        }

    # Hybrid mode: blend ML ev_score percentile with Sortino-Momentum percentile
    merged = pd.merge(
        mom_df[["date", "symbol", "sector", "close", "mom2w_score"]],
        ml[["date", "symbol", "ev_score", "p_hit"]],
        on=["date", "symbol"],
        how="inner",
    )
    if merged.empty:
        return {}

    merged["ml_rank"] = merged.groupby("date")["ev_score"].rank(pct=True)
    merged["mom_rank"] = merged.groupby("date")["mom2w_score"].rank(pct=True)
    merged["upside_score"] = 0.50 * merged["ml_rank"] + 0.50 * merged["mom_rank"]

    return {
        pd.Timestamp(dt): grp.sort_values("upside_score", ascending=False)[
            ["symbol", "sector", "upside_score", "close"]
        ]
        for dt, grp in merged.groupby("date")
    }


def select_top_n(
    candidates: pd.DataFrame | None,
    top_n: int,
    max_per_sector: int,
    current_symbols: set[str] | None = None,
    hold_rank_buffer: int = 20,
) -> list[dict]:
    """
    Hysteresis selection: keeps currently held stocks if they remain inside Top `hold_rank_buffer`
    (cuts bi-weekly churn & STT), and fills open slots from the highest-scoring new candidates.
    """
    if candidates is None or candidates.empty:
        return []

    current_symbols = current_symbols or set()
    picked: list[dict] = []
    sector_counts: dict[str, int] = {}

    # 1. Retain existing holdings still within Top `hold_rank_buffer`
    for row in candidates.head(hold_rank_buffer).itertuples(index=False):
        if len(picked) >= top_n:
            break
        if row.symbol not in current_symbols:
            continue
        sec = getattr(row, "sector", "Unknown")
        if sector_counts.get(sec, 0) >= max_per_sector:
            continue
        picked.append({"symbol": row.symbol, "sector": sec, "upside_score": float(row.upside_score)})
        sector_counts[sec] = sector_counts.get(sec, 0) + 1

    # 2. Fill remaining slots with top-ranked new stocks
    picked_syms = {p["symbol"] for p in picked}
    for row in candidates.itertuples(index=False):
        if len(picked) >= top_n:
            break
        if row.symbol in picked_syms:
            continue
        sec = getattr(row, "sector", "Unknown")
        if sector_counts.get(sec, 0) >= max_per_sector:
            continue
        picked.append({"symbol": row.symbol, "sector": sec, "upside_score": float(row.upside_score)})
        picked_syms.add(row.symbol)
        sector_counts[sec] = sector_counts.get(sec, 0) + 1

    return picked


def run_biweekly_backtest(
    market_dates: list[pd.Timestamp],
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float]]],
    rankings_by_date: dict[pd.Timestamp, pd.DataFrame],
    nifty_above_50: set[pd.Timestamp],
    initial_capital: float,
    top_n: int,
    rebalance_days: int,
    max_per_sector: int,
    hold_rank_buffer: int,
    stop_loss_pct: float,
    use_regime_filter: bool,
    slippage_one_way: float,
    dp_charge: float,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    cash = float(initial_capital)
    positions: dict[str, dict] = {}
    pending_target: list[dict] | None = None
    trades: list[dict] = []
    equity_rows: list[dict] = []

    peak_nav = initial_capital
    total_costs = 0.0
    days_since_rebal = rebalance_days  # Trigger initial selection on Day 0 EOD

    for dt in market_dates:
        # 1. Execute scheduled rebalance at today's Open (from previous EOD ranking)
        if pending_target is not None:
            target_syms = {item["symbol"]: item for item in pending_target}

            # 1a. Sell only stocks that dropped out of the buffered Top N
            for sym in list(positions.keys()):
                if sym in target_syms:
                    continue
                bar = ohlc_map.get(sym, {}).get(dt)
                if bar is None:
                    continue
                open_px = bar[0]
                pos = positions.pop(sym)
                sell_notional = pos["qty"] * open_px
                sell_cost = calc_sell_cost(sell_notional, slippage_one_way, dp_charge)
                total_costs += sell_cost
                cash += sell_notional - sell_cost

                gross_buy = pos["qty"] * pos["entry_px"]
                net_pnl = (sell_notional - sell_cost) - (gross_buy + pos["buy_cost"])
                net_ret = net_pnl / (gross_buy + pos["buy_cost"]) if (gross_buy + pos["buy_cost"]) > 0 else 0.0

                trades.append(
                    {
                        "symbol": sym,
                        "sector": pos["sector"],
                        "entry_date": pos["entry_date"],
                        "exit_date": dt.strftime("%Y-%m-%d"),
                        "entry_px": round(pos["entry_px"], 2),
                        "exit_px": round(open_px, 2),
                        "qty": pos["qty"],
                        "days_held": pos["days_held"],
                        "exit_reason": "biweekly_rebalance",
                        "net_pnl": round(net_pnl, 2),
                        "net_ret": round(net_ret, 5),
                    }
                )

            # 1b. Buy newly entering Top N stocks equally with available cash
            new_entries = [item for item in pending_target if item["symbol"] not in positions]
            if new_entries and cash > 0:
                held_val = sum(
                    p["qty"] * ohlc_map.get(s, {}).get(dt, (p["last_close"],))[0]
                    for s, p in positions.items()
                )
                est_nav = cash + held_val
                target_slot = est_nav / max(top_n, 1)
                per_new_cash = min(target_slot, cash / len(new_entries))

                for item in new_entries:
                    sym = item["symbol"]
                    bar = ohlc_map.get(sym, {}).get(dt)
                    if bar is None:
                        continue
                    open_px = bar[0]
                    alloc = min(per_new_cash, cash * 0.995)
                    qty = int(alloc // (open_px * (1.0 + 0.0012 + slippage_one_way)))
                    if qty <= 0:
                        continue
                    notional = qty * open_px
                    buy_cost = calc_buy_cost(notional, slippage_one_way)
                    if notional + buy_cost > cash:
                        qty = int((cash * 0.995) // (open_px * (1.0 + 0.0012 + slippage_one_way)))
                        if qty <= 0:
                            continue
                        notional = qty * open_px
                        buy_cost = calc_buy_cost(notional, slippage_one_way)

                    cash -= notional + buy_cost
                    total_costs += buy_cost
                    positions[sym] = {
                        "symbol": sym,
                        "sector": item["sector"],
                        "qty": qty,
                        "entry_date": dt.strftime("%Y-%m-%d"),
                        "entry_px": open_px,
                        "buy_cost": buy_cost,
                        "stop_px": open_px * (1.0 - stop_loss_pct) if stop_loss_pct > 0 else 0.0,
                        "days_held": 0,
                        "last_close": open_px,
                    }

            pending_target = None
            days_since_rebal = 0

        # 2. Optional intraday stop-loss check & mark-to-market update
        for sym in list(positions.keys()):
            pos = positions[sym]
            bar = ohlc_map.get(sym, {}).get(dt)
            if bar is None:
                continue
            o, h, l, c = bar
            pos["days_held"] += 1
            pos["last_close"] = c

            if stop_loss_pct > 0 and pos["stop_px"] > 0:
                exit_px = None
                exit_reason = None
                if pos["days_held"] > 1 and o <= pos["stop_px"]:
                    exit_px, exit_reason = o, "stop_gap"
                elif l <= pos["stop_px"]:
                    exit_px, exit_reason = pos["stop_px"], "stop"

                if exit_px is not None:
                    positions.pop(sym)
                    sell_notional = pos["qty"] * exit_px
                    sell_cost = calc_sell_cost(sell_notional, slippage_one_way, dp_charge)
                    total_costs += sell_cost
                    cash += sell_notional - sell_cost

                    gross_buy = pos["qty"] * pos["entry_px"]
                    net_pnl = (sell_notional - sell_cost) - (gross_buy + pos["buy_cost"])
                    net_ret = net_pnl / (gross_buy + pos["buy_cost"]) if (gross_buy + pos["buy_cost"]) > 0 else 0.0
                    trades.append(
                        {
                            "symbol": sym,
                            "sector": pos["sector"],
                            "entry_date": pos["entry_date"],
                            "exit_date": dt.strftime("%Y-%m-%d"),
                            "entry_px": round(pos["entry_px"], 2),
                            "exit_px": round(exit_px, 2),
                            "qty": pos["qty"],
                            "days_held": pos["days_held"],
                            "exit_reason": exit_reason,
                            "net_pnl": round(net_pnl, 2),
                            "net_ret": round(net_ret, 5),
                        }
                    )

        # 3. Record end-of-day NAV
        invested = sum(p["qty"] * p["last_close"] for p in positions.values())
        nav = cash + invested
        peak_nav = max(peak_nav, nav)
        dd = (nav / peak_nav) - 1.0 if peak_nav > 0 else 0.0

        equity_rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "nav": round(nav, 2),
                "cash": round(cash, 2),
                "invested": round(invested, 2),
                "open_count": len(positions),
                "drawdown": round(dd, 5),
                "cum_costs": round(total_costs, 2),
            }
        )

        # 4. Schedule next bi-weekly rebalance after EOD close
        days_since_rebal += 1
        if days_since_rebal >= rebalance_days:
            if use_regime_filter and dt not in nifty_above_50:
                pending_target = []
            else:
                pending_target = select_top_n(
                    rankings_by_date.get(dt),
                    top_n=top_n,
                    max_per_sector=max_per_sector,
                    current_symbols=set(positions.keys()),
                    hold_rank_buffer=hold_rank_buffer,
                )

    last_dt = market_dates[-1]
    latest_top10 = select_top_n(
        rankings_by_date.get(last_dt),
        top_n=top_n,
        max_per_sector=max_per_sector,
        current_symbols=None,
        hold_rank_buffer=top_n,
    )

    return pd.DataFrame(equity_rows), pd.DataFrame(trades), latest_top10


def print_summary(
    eq_df: pd.DataFrame,
    tr_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    initial_capital: float,
    latest_top10: list[dict],
    last_dt: pd.Timestamp,
) -> None:
    eq_df = eq_df.copy()
    eq_df["date"] = pd.to_datetime(eq_df["date"])
    eq_df["ret"] = eq_df["nav"].pct_change().fillna(0.0)

    years = max((eq_df["date"].iloc[-1] - eq_df["date"].iloc[0]).days / 365.25, 1e-6)
    final_nav = float(eq_df["nav"].iloc[-1])
    total_ret = (final_nav / initial_capital) - 1.0
    cagr = (final_nav / initial_capital) ** (1.0 / years) - 1.0
    max_dd = float(eq_df["drawdown"].min())
    vol = float(eq_df["ret"].std() * np.sqrt(252.0))
    sharpe = (float(eq_df["ret"].mean()) * 252.0) / vol if vol > 0 else 0.0
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    b = bench_df[(bench_df["date"] >= eq_df["date"].iloc[0]) & (bench_df["date"] <= eq_df["date"].iloc[-1])]
    bench_cagr = ((float(b["close"].iloc[-1]) / float(b["close"].iloc[0])) ** (1.0 / years) - 1.0) if len(b) > 1 else 0.0

    print("\n================ STEP 4A: BI-WEEKLY TOP 10 BACKTEST ================")
    print(f"Period          : {eq_df['date'].iloc[0].date()} to {eq_df['date'].iloc[-1].date()} ({years:.2f} yrs)")
    print(f"Initial Capital : ₹{initial_capital:,.0f}")
    print(f"Final NAV       : ₹{final_nav:,.0f} ({total_ret:+.1%})")
    print(f"CAGR            : {cagr:.1%}   (Nifty 50: {bench_cagr:.1%})")
    print(f"Max Drawdown    : {max_dd:.1%}")
    print(f"Sharpe / Calmar : {sharpe:.2f} / {calmar:.2f}")
    print(f"Total Costs     : ₹{eq_df['cum_costs'].iloc[-1]:,.0f}")

    if not tr_df.empty:
        wins = tr_df[tr_df["net_pnl"] > 0]
        losses = tr_df[tr_df["net_pnl"] <= 0]
        win_rate = len(wins) / len(tr_df)
        gross_win = wins["net_pnl"].sum()
        gross_loss = abs(losses["net_pnl"].sum())
        pf = gross_win / gross_loss if gross_loss > 0 else np.inf
        print(f"Closed Trades   : {len(tr_df)} | Win Rate: {win_rate:.1%} | Profit Factor: {pf:.2f}")
        print(f"Avg Trade Ret   : {tr_df['net_ret'].mean():+.2%} | Avg Days Held: {tr_df['days_held'].mean():.1f}d")

    print(f"\n--- Latest Top {len(latest_top10)} Upside Picks ({last_dt.date()}) for Next 2 Weeks ---")
    for rank, item in enumerate(latest_top10, 1):
        print(f"  {rank:2d}. {item['symbol']:14s} | {item['sector']:28s} | Score: {item['upside_score']:.4f}")
    print("====================================================================\n")


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4A: Bi-Weekly Top-10 High-Upside Rebalance Backtest.")
    parser.add_argument("--mode", choices=["hybrid", "ml", "mom2w"], default="hybrid")
    parser.add_argument("--start-date", default="2021-07-01")
    parser.add_argument("--capital", type=float, default=500_000.0)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--rebalance-days", type=int, default=10, help="10 trading days = 2 weeks")
    parser.add_argument("--max-per-sector", type=int, default=3)
    parser.add_argument("--hold-rank-buffer", type=int, default=20, help="Keep held stocks if still in Top N")
    parser.add_argument("--stop-loss", type=float, default=0.08, help="Set 0 to disable intraday stop-loss")
    parser.add_argument("--regime-filter", action="store_true", help="Go to cash when Nifty < 50 DMA")
    parser.add_argument("--min-turnover-cr", type=float, default=10.0)
    parser.add_argument("--slippage-bps", type=float, default=15.0)
    parser.add_argument("--dp-charge", type=float, default=15.34)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    nifty_above_50 = {
        pd.Timestamp(d) for d in bench_df.loc[bench_df["close"] > bench_df["sma50"], "date"]
    }

    start_dt = pd.Timestamp(args.start_date)
    market_dates = [pd.Timestamp(d) for d in sorted(bench_df.loc[bench_df["date"] >= start_dt, "date"].unique())]
    if len(market_dates) < 20:
        raise ValueError(f"Not enough benchmark trading dates on/after {args.start_date}.")

    signals_df = None
    sector_map: dict[str, str] = {}
    max_mae = -0.095
    if STEP3_CONFIG.exists():
        cfg = json.loads(STEP3_CONFIG.read_text())
        max_mae = float(cfg.get("max_mae_limit", -0.095))

    if SIGNALS_PARQUET.exists():
        signals_df = normalize_dates(pd.read_parquet(SIGNALS_PARQUET))
        sector_map = (
            signals_df.drop_duplicates("symbol", keep="last")
            .set_index("symbol")["sector"]
            .to_dict()
        )
        symbols = sorted(signals_df["symbol"].unique())
    else:
        symbols = sorted(p.stem for p in RAW_STOCKS_DIR.glob("*.parquet"))

    print(f"Loading OHLCV for {len(symbols)} symbols (mode={args.mode})...", flush=True)
    ohlc_map, mom_df = load_market_and_scores(symbols, sector_map, args.min_turnover_cr)
    rankings_by_date = build_daily_rankings(
        mode=args.mode,
        mom_df=mom_df,
        signals_df=signals_df,
        min_turnover_cr=args.min_turnover_cr,
        max_mae=max_mae,
    )

    eq_df, tr_df, latest_top10 = run_biweekly_backtest(
        market_dates=market_dates,
        ohlc_map=ohlc_map,
        rankings_by_date=rankings_by_date,
        nifty_above_50=nifty_above_50,
        initial_capital=args.capital,
        top_n=args.top_n,
        rebalance_days=args.rebalance_days,
        max_per_sector=args.max_per_sector,
        hold_rank_buffer=args.hold_rank_buffer,
        stop_loss_pct=args.stop_loss,
        use_regime_filter=args.regime_filter,
        slippage_one_way=args.slippage_bps / 10_000.0,
        dp_charge=args.dp_charge,
    )

    eq_df.to_csv(OUT_DIR / "step4a_biweekly_equity.csv", index=False)
    tr_df.to_csv(OUT_DIR / "step4a_biweekly_trades.csv", index=False)
    pd.DataFrame(latest_top10).to_csv(OUT_DIR / "step4a_biweekly_latest_top10.csv", index=False)

    print_summary(eq_df, tr_df, bench_df, args.capital, latest_top10, market_dates[-1])
    print(f"Saved outputs to {OUT_DIR}/ in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
