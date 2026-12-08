import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SIGNALS_PARQUET = Path("data/signals/daily_signals.parquet")
RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
OUT_DIR = Path("artifacts")


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    return df


def calc_intraday_buy_cost(notional: float, slippage: float) -> float:
    """Zerodha NSE equity intraday (MIS) buy cost: min(₹20, 0.03%) + stamp 0.003% + exch/SEBI + GST + slippage."""
    brokerage = min(20.0, 0.0003 * notional)
    stamp = 0.00003 * notional
    exch_sebi = 0.0000317 * notional
    gst = 0.18 * (brokerage + exch_sebi)
    return brokerage + stamp + exch_sebi + gst + (slippage * notional)


def calc_intraday_sell_cost(notional: float, slippage: float) -> float:
    """Zerodha NSE equity intraday (MIS) sell cost: min(₹20, 0.03%) + STT 0.025% + exch/SEBI + GST + slippage (₹0 DP)."""
    brokerage = min(20.0, 0.0003 * notional)
    stt = 0.00025 * notional
    exch_sebi = 0.0000317 * notional
    gst = 0.18 * (brokerage + exch_sebi)
    return brokerage + stt + exch_sebi + gst + (slippage * notional)


def load_nifty500_and_1d_scores(
    symbols: list[str],
    min_turnover_cr: float,
) -> tuple[
    dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]],
    pd.DataFrame,
]:
    """
    Loads Nifty 500 OHLCV and computes EOD 1-day upside probability score (zero look-ahead):
      - Strong EOD close position in day's range: (close - low) / (high - low)
      - Volume expansion on an up-day (institutional follow-through)
      - Trend alignment: close > SMA20 > SMA50 and within 15% of 52W high
      - Avoids already-exhausted 1-day >9% or 5-day >15% spikes
    ohlc_map[sym][dt] = (open, high, low, close, prev_close)
    """
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]] = {}
    score_chunks: list[pd.DataFrame] = []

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
        if len(df) < 80:
            continue

        o = df["open"].astype(float)
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        c = df["close"].astype(float)
        prev_c = c.shift(1)

        ret_1d = c.pct_change(1)
        ret_5d = c.pct_change(5)
        ret_20d = c.pct_change(20)
        sma20 = c.rolling(20, min_periods=20).mean()
        sma50 = c.rolling(50, min_periods=50).mean()
        high252 = h.rolling(252, min_periods=120).max()
        atr_pct = ((h - l) / c.replace(0, np.nan)).rolling(14, min_periods=10).mean()

        # Close strength inside today's candle (1.0 = closed right at day's high)
        day_range = (h - l).replace(0, np.nan)
        ibs = ((c - l) / day_range).clip(0.0, 1.0)

        if has_vol:
            v = df["volume"].astype(float)
            med_to_20_cr = (c * v).rolling(20, min_periods=10).median() / 1e7
            vol_avg20 = v.rolling(20, min_periods=10).mean().replace(0, np.nan)
            rvol = (v / vol_avg20).clip(0.0, 6.0)
        else:
            med_to_20_cr = pd.Series(min_turnover_cr, index=df.index)
            rvol = pd.Series(1.0, index=df.index)

        near_high = (c / high252.replace(0, np.nan)).clip(0.0, 1.0)
        raw_score = (
            0.35 * np.log1p(rvol)
            + 0.30 * ibs
            + 0.20 * (ret_20d / (atr_pct + 0.01)).clip(-3.0, 5.0) / 5.0
            + 0.15 * near_high
        )

        eligible = (
            (med_to_20_cr >= min_turnover_cr)
            & (c > sma20)
            & (sma20 > sma50)
            & (near_high >= 0.85)
            & (ibs >= 0.65)
            & (ret_1d > 0.005)
            & (ret_1d < 0.09)
            & (ret_5d < 0.15)
            & (rvol >= 1.2)
            & np.isfinite(raw_score)
        ).fillna(False)

        valid_mask = np.isfinite(o) & (o > 0) & np.isfinite(c) & (c > 0) & np.isfinite(prev_c) & (prev_c > 0)
        df["prev_close"] = prev_c
        sub_valid = df.loc[valid_mask, ["date", "open", "high", "low", "close", "prev_close"]]
        ohlc_map[sym] = {
            pd.Timestamp(r.date): (float(r.open), float(r.high), float(r.low), float(r.close), float(r.prev_close))
            for r in sub_valid.itertuples(index=False)
        }

        elig = df.loc[eligible, ["date", "close"]].copy()
        if not elig.empty:
            elig["symbol"] = sym
            elig["ohlcv_score"] = raw_score.loc[eligible].values
            elig["rvol"] = rvol.loc[eligible].values
            elig["ibs"] = ibs.loc[eligible].values
            score_chunks.append(elig)

    score_df = pd.concat(score_chunks, ignore_index=True) if score_chunks else pd.DataFrame()
    return ohlc_map, score_df


def build_daily_rankings(
    mode: str,
    score_df: pd.DataFrame,
    signals_df: pd.DataFrame | None,
    min_turnover_cr: float,
) -> dict[pd.Timestamp, pd.DataFrame]:
    """Returns dict[date -> DataFrame(symbol, upside_score)] sorted descending."""
    if mode == "ohlcv" or signals_df is None or signals_df.empty:
        if score_df.empty:
            return {}
        ranked = score_df.rename(columns={"ohlcv_score": "upside_score"})
        return {
            pd.Timestamp(dt): grp.sort_values("upside_score", ascending=False)[["symbol", "upside_score"]]
            for dt, grp in ranked.groupby("date")
        }

    ml = signals_df[
        (signals_df["ev_score"] > 0.0)
        & (signals_df["med_to_20_cr"].fillna(0.0) >= min_turnover_cr)
    ].copy()

    if mode == "ml":
        if ml.empty:
            return {}
        ml["upside_score"] = ml["p_hit"]
        return {
            pd.Timestamp(dt): grp.sort_values("upside_score", ascending=False)[["symbol", "upside_score"]]
            for dt, grp in ml.groupby("date")
        }

    # Hybrid: blend ML upside probability (p_hit) rank with EOD volume-breakout rank
    merged = pd.merge(
        score_df[["date", "symbol", "ohlcv_score"]],
        ml[["date", "symbol", "p_hit", "ev_score"]],
        on=["date", "symbol"],
        how="inner",
    )
    if merged.empty:
        return {}

    merged["ml_rank"] = merged.groupby("date")["p_hit"].rank(pct=True)
    merged["ohlcv_rank"] = merged.groupby("date")["ohlcv_score"].rank(pct=True)
    merged["upside_score"] = 0.50 * merged["ml_rank"] + 0.50 * merged["ohlcv_rank"]
    return {
        pd.Timestamp(dt): grp.sort_values("upside_score", ascending=False)[["symbol", "upside_score"]]
        for dt, grp in merged.groupby("date")
    }


def run_1day_backtest(
    market_dates: list[pd.Timestamp],
    nifty_close_map: dict[pd.Timestamp, float],
    nifty_above_20: set[pd.Timestamp],
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]],
    rankings_by_date: dict[pd.Timestamp, pd.DataFrame],
    initial_capital: float,
    top_k: int,
    stop_loss_pct: float,
    max_gap_pct: float,
    use_regime_filter: bool,
    slippage_one_way: float,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """
    Day t-1 EOD: Pick highest-ranked stock(s).
    Day t Open : Buy at Open (skip if overnight gap exceeds +-max_gap_pct).
    Day t Close: Exit at Close (or intraday hard stop if low <= stop_px).
    """
    cash = float(initial_capital)
    peak_nav = cash
    cum_costs = 0.0
    nifty_start = nifty_close_map[market_dates[0]]

    trades: list[dict] = []
    eq_rows: list[dict] = []
    pending_picks: list[dict] = []

    for dt in market_dates:
        # 1. Execute today's 1-day Open -> Close trade(s) from yesterday's EOD ranking
        if pending_picks and cash > 0:
            per_slot_cash = cash / max(len(pending_picks), 1)
            for pick in pending_picks:
                sym = pick["symbol"]
                bar = ohlc_map.get(sym, {}).get(dt)
                if bar is None:
                    continue
                open_px, high_px, low_px, close_px, prev_close = bar

                gap_pct = (open_px / prev_close) - 1.0
                if max_gap_pct > 0 and (gap_pct > max_gap_pct or gap_pct < -max_gap_pct):
                    continue

                alloc = min(per_slot_cash, cash * 0.995)
                qty = int(alloc // (open_px * (1.0 + 0.0005 + slippage_one_way)))
                if qty <= 0:
                    continue

                buy_notional = qty * open_px
                buy_cost = calc_intraday_buy_cost(buy_notional, slippage_one_way)
                if buy_notional + buy_cost > cash:
                    qty = int((cash * 0.995) // (open_px * (1.0 + 0.0005 + slippage_one_way)))
                    if qty <= 0:
                        continue
                    buy_notional = qty * open_px
                    buy_cost = calc_intraday_buy_cost(buy_notional, slippage_one_way)

                stop_px = open_px * (1.0 - stop_loss_pct) if stop_loss_pct > 0 else 0.0
                if stop_loss_pct > 0 and low_px <= stop_px:
                    exit_px = stop_px
                    exit_reason = "intraday_stop"
                else:
                    exit_px = close_px
                    exit_reason = "eod_close"

                sell_notional = qty * exit_px
                sell_cost = calc_intraday_sell_cost(sell_notional, slippage_one_way)

                total_trade_cost = buy_cost + sell_cost
                net_pnl = (sell_notional - sell_cost) - (buy_notional + buy_cost)
                net_ret = net_pnl / (buy_notional + buy_cost)

                cash += net_pnl
                cum_costs += total_trade_cost

                trades.append(
                    {
                        "date": dt.strftime("%Y-%m-%d"),
                        "symbol": sym,
                        "score": round(pick["upside_score"], 4),
                        "gap_pct": round(gap_pct, 4),
                        "entry_open": round(open_px, 2),
                        "exit_px": round(exit_px, 2),
                        "qty": qty,
                        "exit_reason": exit_reason,
                        "costs": round(total_trade_cost, 2),
                        "net_pnl": round(net_pnl, 2),
                        "net_ret": round(net_ret, 5),
                    }
                )

        # 2. Record EOD NAV (100% cash at close every day)
        peak_nav = max(peak_nav, cash)
        dd = (cash / peak_nav) - 1.0 if peak_nav > 0 else 0.0
        nifty_nav = initial_capital * (nifty_close_map[dt] / nifty_start)
        eq_rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "nav": round(cash, 2),
                "nifty_nav": round(nifty_nav, 2),
                "drawdown": round(dd, 5),
                "cum_costs": round(cum_costs, 2),
            }
        )

        # 3. Pick tomorrow's highest-probability upside stock(s) after today's Close
        if use_regime_filter and dt not in nifty_above_20:
            pending_picks = []
        else:
            cands = rankings_by_date.get(dt)
            if cands is not None and not cands.empty:
                pending_picks = [
                    {"symbol": r.symbol, "upside_score": float(r.upside_score)}
                    for r in cands.head(top_k).itertuples(index=False)
                ]
            else:
                pending_picks = []

    last_cands = rankings_by_date.get(market_dates[-1])
    latest_top5 = (
        [
            {"symbol": r.symbol, "upside_score": float(r.upside_score)}
            for r in last_cands.head(5).itertuples(index=False)
        ]
        if last_cands is not None and not last_cands.empty
        else []
    )
    return pd.DataFrame(eq_rows), pd.DataFrame(trades), latest_top5


def compute_metrics(series: pd.Series, dates: pd.Series) -> dict[str, float]:
    s = series.astype(float).reset_index(drop=True)
    d = pd.to_datetime(dates).reset_index(drop=True)
    years = max((d.iloc[-1] - d.iloc[0]).days / 365.25, 1e-6)
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0
    rets = s.pct_change().fillna(0.0)
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 0 else 0.0
    max_dd = float(((s / s.cummax()) - 1.0).min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0
    return {"final": float(s.iloc[-1]), "cagr": float(cagr), "max_dd": max_dd, "sharpe": sharpe, "calmar": calmar}


def save_chart(eq_df: pd.DataFrame, initial_capital: float, mode: str, top_k: int, out_path: Path) -> None:
    df = eq_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    dd_strat = ((df["nav"] / df["nav"].cummax()) - 1.0) * 100.0
    dd_nifty = ((df["nifty_nav"] / df["nifty_nav"].cummax()) - 1.0) * 100.0

    m_s = compute_metrics(df["nav"], df["date"])
    m_n = compute_metrics(df["nifty_nav"], df["date"])

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.5), gridspec_kw={"height_ratios": [2.2, 1.0]})
    fig.patch.set_facecolor("#0d1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161b22")
        ax.grid(color="#30363d", linestyle="--", linewidth=0.6, alpha=0.7)

    ax1.plot(df["date"], df["nav"] / 1e5, color="#00e676", lw=2.0, label=f"1-Day Top-{top_k} ({mode}) | {m_s['cagr']:.1%} CAGR | MaxDD {m_s['max_dd']:.1%}")
    ax1.plot(df["date"], df["nifty_nav"] / 1e5, color="#9e9e9e", lw=1.4, ls="--", label=f"Nifty 50 | {m_n['cagr']:.1%} CAGR")
    ax1.set_title(
        f"Nifty 500 1-Day Open-to-Close Backtest (Top {top_k}, mode={mode}) | ₹{initial_capital/1e5:.1f}L -> ₹{m_s['final']/1e5:.2f}L | Sharpe {m_s['sharpe']:.2f}",
        fontsize=12,
        fontweight="bold",
        color="#f0f6fc",
    )
    ax1.set_ylabel("Portfolio Value (₹ Lakhs)")
    ax1.legend(loc="upper left", facecolor="#0d1117", edgecolor="#30363d")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    ax2.fill_between(df["date"], dd_strat, 0, color="#ff5252", alpha=0.35, label=f"Strategy DD (Max {m_s['max_dd']:.1%})")
    ax2.plot(df["date"], dd_nifty, color="#9e9e9e", lw=1.1, ls="--", label=f"Nifty 50 DD (Max {m_n['max_dd']:.1%})")
    ax2.set_ylabel("Drawdown (%)")
    ax2.legend(loc="lower left", facecolor="#0d1117", edgecolor="#30363d")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Nifty 500 1-Day Open-to-Close Top-1 Upside Backtest.")
    parser.add_argument("--mode", choices=["ohlcv", "ml", "hybrid"], default="ohlcv")
    parser.add_argument("--start-date", default="2021-07-01")
    parser.add_argument("--capital", type=float, default=500_000.0)
    parser.add_argument("--top-k", type=int, default=1, help="Number of highest-probability stocks to buy at Open")
    parser.add_argument("--stop-loss", type=float, default=0.03, help="Intraday stop-loss fraction (0 to hold strictly to Close)")
    parser.add_argument("--max-gap", type=float, default=0.03, help="Skip if overnight gap exceeds +-X (0 to disable)")
    parser.add_argument("--regime-filter", action="store_true", help="Trade only when Nifty 50 > 20 DMA")
    parser.add_argument("--min-turnover-cr", type=float, default=20.0)
    parser.add_argument("--slippage-bps", type=float, default=10.0)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma20"] = bench_df["close"].rolling(20, min_periods=20).mean()
    nifty_above_20 = {pd.Timestamp(d) for d in bench_df.loc[bench_df["close"] > bench_df["sma20"], "date"]}

    start_dt = pd.Timestamp(args.start_date)
    bench_sub = bench_df.loc[bench_df["date"] >= start_dt].reset_index(drop=True)
    market_dates = [pd.Timestamp(d) for d in bench_sub["date"]]
    nifty_close_map = dict(zip(market_dates, bench_sub["close"].astype(float)))

    signals_df = normalize_dates(pd.read_parquet(SIGNALS_PARQUET)) if SIGNALS_PARQUET.exists() else None
    symbols = sorted(p.stem for p in RAW_STOCKS_DIR.glob("*.parquet"))

    print(f"Loading Nifty 500 OHLCV ({len(symbols)} symbols, mode={args.mode}, top_k={args.top_k})...", flush=True)
    ohlc_map, score_df = load_nifty500_and_1d_scores(symbols, args.min_turnover_cr)
    rankings_by_date = build_daily_rankings(args.mode, score_df, signals_df, args.min_turnover_cr)

    eq_df, tr_df, latest_top5 = run_1day_backtest(
        market_dates=market_dates,
        nifty_close_map=nifty_close_map,
        nifty_above_20=nifty_above_20,
        ohlc_map=ohlc_map,
        rankings_by_date=rankings_by_date,
        initial_capital=args.capital,
        top_k=args.top_k,
        stop_loss_pct=args.stop_loss,
        max_gap_pct=args.max_gap,
        use_regime_filter=args.regime_filter,
        slippage_one_way=args.slippage_bps / 10_000.0,
    )

    eq_df.to_csv(OUT_DIR / "step4b_1day_equity.csv", index=False)
    tr_df.to_csv(OUT_DIR / "step4b_1day_trades.csv", index=False)
    chart_path = OUT_DIR / "step4b_1day_chart.png"
    save_chart(eq_df, args.capital, args.mode, args.top_k, chart_path)

    m_s = compute_metrics(eq_df["nav"], eq_df["date"])
    m_n = compute_metrics(eq_df["nifty_nav"], eq_df["date"])

    print("\n============= STEP 4B: 1-DAY OPEN-TO-CLOSE BACKTEST =============")
    print(f"Period          : {eq_df['date'].iloc[0]} to {eq_df['date'].iloc[-1]} | Mode: {args.mode} | Top-{args.top_k}")
    print(f"Initial Capital : ₹{args.capital:,.0f} -> Final NAV: ₹{m_s['final']:,.0f}")
    print(f"CAGR            : {m_s['cagr']:.1%}   (Nifty 50: {m_n['cagr']:.1%})")
    print(f"Max Drawdown    : {m_s['max_dd']:.1%}  (Nifty 50: {m_n['max_dd']:.1%})")
    print(f"Sharpe / Calmar : {m_s['sharpe']:.2f} / {m_s['calmar']:.2f}")
    print(f"Total MIS Costs : ₹{eq_df['cum_costs'].iloc[-1]:,.0f}")

    if not tr_df.empty:
        wins = tr_df[tr_df["net_pnl"] > 0]
        losses = tr_df[tr_df["net_pnl"] <= 0]
        wr = len(wins) / len(tr_df)
        pf = wins["net_pnl"].sum() / abs(losses["net_pnl"].sum()) if len(losses) and losses["net_pnl"].sum() < 0 else np.inf
        print(f"Trades Taken    : {len(tr_df)} | Win Rate: {wr:.1%} | Profit Factor: {pf:.2f}")
        print(f"Avg 1-Day Ret   : {tr_df['net_ret'].mean():+.3%} | Median: {tr_df['net_ret'].median():+.3%}")
        print(f"Exit Split      : {tr_df['exit_reason'].value_counts().to_dict()}")

    print(f"\n--- Top 5 Candidates for Next Session Open ({market_dates[-1].date()} EOD) ---")
    for idx, item in enumerate(latest_top5, 1):
        print(f"  {idx}. {item['symbol']:14s} | Score: {item['upside_score']:.4f}")
    print(f"\nSaved outputs & chart -> {chart_path} in {time.time() - t0:.1f}s.")
    print("=================================================================\n")


if __name__ == "__main__":
    main()
