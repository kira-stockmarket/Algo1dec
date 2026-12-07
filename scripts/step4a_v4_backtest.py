import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Headless backend for GitHub Actions / servers
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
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


def load_market_data(
    symbols: list[str],
    sector_map: dict[str, str],
    min_date: pd.Timestamp,
) -> tuple[
    dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]],
    dict[pd.Timestamp, pd.DataFrame],
]:
    """
    Loads OHLCV once for all symbols and builds:
      - ohlc_map[sym][dt] = (open, high, low, close, sma50)
      - mom_by_date[dt]   = Mom V4 Quality Leaders ranked by risk-adjusted momentum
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
        if len(df) < 60:
            continue

        high = df["high"].astype(float)
        close = df["close"].astype(float)

        sma50 = close.rolling(50, min_periods=50).mean()
        sma200 = close.rolling(200, min_periods=200).mean()
        high252 = high.rolling(252, min_periods=200).max()
        sessions = np.arange(1, len(df) + 1)

        ret_63d = close.pct_change(63)
        ret_126d = close.pct_change(126)
        vol_6m = close.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)
        mom_score = (0.5 * ret_126d + 0.5 * ret_63d) / (vol_6m + 0.05)

        if has_vol:
            vol = df["volume"].astype(float)
            med_to_20_cr = (close * vol).rolling(20, min_periods=10).median() / 1e7
        else:
            med_to_20_cr = pd.Series(10.0, index=df.index)

        df["sma50"] = sma50
        df["mom_score"] = mom_score
        df["is_leader"] = (
            (sessions >= 250)
            & (med_to_20_cr >= 10.0)
            & (close > sma50)
            & (close > sma200)
            & (close >= 0.80 * high252)
            & (ret_126d > 0.0)
        ).fillna(False)

        sub = df.loc[df["date"] >= min_date]
        if sub.empty:
            continue

        ohlc_map[sym] = {
            pd.Timestamp(r.date): (
                float(r.open),
                float(r.high),
                float(r.low),
                float(r.close),
                float(r.sma50) if np.isfinite(r.sma50) else np.nan,
            )
            for r in sub.itertuples(index=False)
            if np.isfinite(r.open) and r.open > 0 and np.isfinite(r.close) and r.close > 0
        }

        lead = sub.loc[
            sub["is_leader"] & np.isfinite(sub["mom_score"]),
            ["date", "mom_score"],
        ].copy()
        if not lead.empty:
            lead["symbol"] = sym
            lead["sector"] = sector_map.get(sym, "Unknown")
            mom_chunks.append(lead)

    if mom_chunks:
        all_mom = pd.concat(mom_chunks, ignore_index=True)
        mom_by_date = {
            pd.Timestamp(dt): grp.sort_values("mom_score", ascending=False)[["symbol", "sector"]]
            for dt, grp in all_mom.groupby("date")
        }
    else:
        mom_by_date = {}

    return ohlc_map, mom_by_date


def step_sleeve_one_day(
    dt: pd.Timestamp,
    sleeve_name: str,  # "ML 22d" or "Mom V4"
    cash: float,
    open_positions: list[dict],
    pending_orders: list[dict],
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]],
    nifty_above_50: set[pd.Timestamp],
    candidates_df: pd.DataFrame | None,
    max_positions: int,
    max_per_sector: int = 2,
    slippage_one_way: float = 0.0015,
    dp_charge: float = 15.34,
) -> tuple[float, list[dict], list[dict], list[dict], float, float]:
    """
    Advances one sleeve by a single trading day using locked V4 rules.
    Returns: (cash, open_positions, pending_orders, closed_today, sleeve_nav, costs_today)
    """
    is_ml = sleeve_name == "ML 22d"
    target_pct = 0.20 if is_ml else None
    stop_pct = 0.08
    horizon = 22 if is_ml else None

    closed_today: list[dict] = []
    costs_today = 0.0

    # 1. Execute pending BUY orders at today's Open
    for order in pending_orders:
        sym = order["symbol"]
        bar = ohlc_map.get(sym, {}).get(dt)
        if bar is None:
            continue

        open_px = bar[0]
        alloc_cash = min(float(order["alloc_cash"]), cash * 0.995)
        if alloc_cash <= open_px * 1.01:
            continue

        qty = int(alloc_cash // (open_px * (1.0 + 0.0012 + slippage_one_way)))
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
        costs_today += buy_cost
        open_positions.append(
            {
                "sleeve": sleeve_name,
                "symbol": sym,
                "sector": order.get("sector", "Unknown"),
                "qty": qty,
                "entry_date": dt.strftime("%Y-%m-%d"),
                "entry_px": open_px,
                "buy_cost": buy_cost,
                "stop_px": open_px * (1.0 - stop_pct),
                "target_px": open_px * (1.0 + target_pct) if target_pct is not None else None,
                "days_held": 0,
                "below_sma50_streak": 0,
                "exit_next_open": False,
                "last_close": open_px,
            }
        )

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
        stop_px = pos["stop_px"]
        target_px = pos["target_px"]

        exit_px = None
        exit_reason = None

        if pos["exit_next_open"]:
            exit_px, exit_reason = o, "sma50_v4_exit"
        elif pos["days_held"] == 1:
            if l <= stop_px:
                exit_px, exit_reason = stop_px, "stop"
            elif target_px is not None and h >= target_px:
                exit_px, exit_reason = target_px, "target"
        else:
            if o <= stop_px:
                exit_px, exit_reason = o, "stop_gap"
            elif target_px is not None and o >= target_px:
                exit_px, exit_reason = o, "target_gap"
            elif l <= stop_px:
                exit_px, exit_reason = stop_px, "stop"
            elif target_px is not None and h >= target_px:
                exit_px, exit_reason = target_px, "target"

        if exit_px is None and horizon is not None and pos["days_held"] >= horizon:
            exit_px, exit_reason = c, "time"

        if exit_px is not None:
            qty = pos["qty"]
            sell_notional = qty * exit_px
            sell_cost = calc_sell_cost(sell_notional, slippage_one_way, dp_charge)
            cash += sell_notional - sell_cost
            costs_today += sell_cost

            gross_buy = qty * pos["entry_px"]
            net_pnl = (sell_notional - sell_cost) - (gross_buy + pos["buy_cost"])
            net_ret = net_pnl / (gross_buy + pos["buy_cost"]) if (gross_buy + pos["buy_cost"]) > 0 else 0.0

            closed_today.append(
                {
                    "sleeve": sleeve_name,
                    "symbol": sym,
                    "sector": pos["sector"],
                    "qty": qty,
                    "entry_date": pos["entry_date"],
                    "exit_date": dt.strftime("%Y-%m-%d"),
                    "entry_px": round(pos["entry_px"], 2),
                    "exit_px": round(exit_px, 2),
                    "days_held": pos["days_held"],
                    "exit_reason": exit_reason,
                    "net_pnl": round(net_pnl, 2),
                    "net_ret": round(net_ret, 5),
                }
            )
        else:
            if not is_ml and np.isfinite(sma50):
                if c < sma50:
                    pos["below_sma50_streak"] += 1
                    if pos["below_sma50_streak"] >= 2 or c <= sma50 * 0.98:
                        pos["exit_next_open"] = True
                else:
                    pos["below_sma50_streak"] = 0
            still_open.append(pos)

    # 3. End-of-day sleeve NAV
    mtm_equity = sum(p["qty"] * p["last_close"] for p in still_open)
    sleeve_nav = cash + mtm_equity

    # 4. Queue next-morning BUY orders
    next_pending: list[dict] = []
    slots_free = max_positions - len(still_open)
    can_buy = slots_free > 0 and (is_ml or dt in nifty_above_50)

    if can_buy and candidates_df is not None and not candidates_df.empty:
        held_symbols = {p["symbol"] for p in still_open}
        sector_counts: dict[str, int] = {}
        for p in still_open:
            sec = p["sector"]
            sector_counts[sec] = sector_counts.get(sec, 0) + 1

        base_slot_cash = sleeve_nav / max_positions
        avail_cash = cash

        for row in candidates_df.itertuples(index=False):
            if slots_free <= 0 or avail_cash < base_slot_cash * 0.25:
                break
            if row.symbol in held_symbols or sector_counts.get(row.sector, 0) >= max_per_sector:
                continue
            alloc = min(base_slot_cash, avail_cash)
            next_pending.append(
                {
                    "sleeve": sleeve_name,
                    "symbol": row.symbol,
                    "sector": row.sector,
                    "alloc_cash": alloc,
                }
            )
            held_symbols.add(row.symbol)
            sector_counts[row.sector] = sector_counts.get(row.sector, 0) + 1
            avail_cash -= alloc
            slots_free -= 1

    return cash, still_open, next_pending, closed_today, sleeve_nav, costs_today


def compute_metrics(series: pd.Series, dates: pd.Series) -> dict[str, float]:
    s = series.astype(float).reset_index(drop=True)
    d = pd.to_datetime(dates).reset_index(drop=True)
    years = max((d.iloc[-1] - d.iloc[0]).days / 365.25, 1e-6)
    tot_ret = (s.iloc[-1] / s.iloc[0]) - 1.0
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0
    rets = s.pct_change().fillna(0.0)
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 0 else 0.0
    dd = (s / s.cummax()) - 1.0
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0
    return {
        "final": float(s.iloc[-1]),
        "total_ret": float(tot_ret),
        "cagr": float(cagr),
        "max_dd": max_dd,
        "sharpe": sharpe,
        "calmar": calmar,
    }


def save_backtest_chart(
    eq_df: pd.DataFrame,
    oos_date: pd.Timestamp | None,
    initial_capital: float,
    out_path: Path,
) -> None:
    df = eq_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    comb_norm = df["nav"]
    ml_norm = df["ml_nav"] * (initial_capital / df["ml_nav"].iloc[0])
    mom_norm = df["mom_nav"] * (initial_capital / df["mom_nav"].iloc[0])
    nifty_norm = df["nifty_nav"]

    comb_dd = ((df["nav"] / df["nav"].cummax()) - 1.0) * 100.0
    nifty_dd = ((nifty_norm / nifty_norm.cummax()) - 1.0) * 100.0

    df_idx = df.set_index("date")
    yr_v4 = df_idx["nav"].resample("YE").last().pct_change()
    yr_nf = df_idx["nifty_nav"].resample("YE").last().pct_change()
    first_yr = yr_v4.index[0]
    yr_v4.loc[first_yr] = (df_idx["nav"].resample("YE").last().iloc[0] / initial_capital) - 1.0
    yr_nf.loc[first_yr] = (df_idx["nifty_nav"].resample("YE").last().iloc[0] / initial_capital) - 1.0
    years_lbl = [str(d.year) for d in yr_v4.index]

    m_comb = compute_metrics(df["nav"], df["date"])
    m_ml = compute_metrics(df["ml_nav"], df["date"])
    m_mom = compute_metrics(df["mom_nav"], df["date"])
    m_nf = compute_metrics(df["nifty_nav"], df["date"])

    plt.style.use("dark_background")
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(14, 11),
        gridspec_kw={"height_ratios": [2.4, 1.1, 1.1]},
    )
    fig.patch.set_facecolor("#0d1117")
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.grid(color="#30363d", linestyle="--", linewidth=0.6, alpha=0.7)
        for spine in ax.spines.values():
            spine.set_color("#30363d")

    # Panel 1: Equity Curves (Log Scale)
    ax1 = axes[0]
    ax1.plot(df["date"], comb_norm / 1e5, color="#00e676", lw=2.4, label=f"V4 Combined ({m_comb['cagr']:.1%} CAGR | MaxDD {m_comb['max_dd']:.1%})")
    ax1.plot(df["date"], ml_norm / 1e5, color="#40c4ff", lw=1.4, alpha=0.85, label=f"ML 22d Sleeve ({m_ml['cagr']:.1%} CAGR)")
    ax1.plot(df["date"], mom_norm / 1e5, color="#ffab40", lw=1.4, alpha=0.85, label=f"Mom V4 Sleeve ({m_mom['cagr']:.1%} CAGR)")
    ax1.plot(df["date"], nifty_norm / 1e5, color="#9e9e9e", lw=1.5, ls="--", label=f"Nifty 50 ({m_nf['cagr']:.1%} CAGR)")

    if oos_date is not None and df["date"].iloc[0] < oos_date < df["date"].iloc[-1]:
        ax1.axvline(oos_date, color="#ff5252", ls=":", lw=1.5, alpha=0.9)
        ax1.axvspan(oos_date, df["date"].iloc[-1], color="#ff5252", alpha=0.07, label="OOS Holdout Window")

    ax1.set_yscale("log")
    ax1.set_title(
        f"V4 Dual-Sleeve Backtest (ML 22d + Mom V4) | ₹{initial_capital/1e5:.1f}L -> ₹{m_comb['final']/1e5:.2f}L | Sharpe {m_comb['sharpe']:.2f}",
        fontsize=13,
        fontweight="bold",
        color="#f0f6fc",
        pad=10,
    )
    ax1.set_ylabel("Portfolio Value (₹ Lakhs, Log)", color="#c9d1d9")
    ax1.legend(loc="upper left", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=9.5)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    # Panel 2: Underwater Drawdown
    ax2 = axes[1]
    ax2.fill_between(df["date"], comb_dd, 0, color="#ff5252", alpha=0.35, label=f"V4 Combined DD (Max {m_comb['max_dd']:.1%})")
    ax2.plot(df["date"], comb_dd, color="#ff5252", lw=1.2)
    ax2.plot(df["date"], nifty_dd, color="#9e9e9e", lw=1.1, ls="--", label=f"Nifty 50 DD (Max {m_nf['max_dd']:.1%})")
    if oos_date is not None and df["date"].iloc[0] < oos_date < df["date"].iloc[-1]:
        ax2.axvline(oos_date, color="#ff5252", ls=":", lw=1.3, alpha=0.9)
    ax2.set_ylabel("Drawdown (%)", color="#c9d1d9")
    ax2.legend(loc="lower left", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=9)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    # Panel 3: Calendar Year Returns
    ax3 = axes[2]
    x = np.arange(len(years_lbl))
    w = 0.36
    b1 = ax3.bar(x - w / 2, yr_v4.values * 100.0, width=w, color="#00e676", label="V4 Combined (%)")
    b2 = ax3.bar(x + w / 2, yr_nf.values * 100.0, width=w, color="#78909c", label="Nifty 50 (%)")
    ax3.axhline(0, color="#8b949e", lw=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(years_lbl, color="#c9d1d9")
    ax3.set_ylabel("Calendar Return (%)", color="#c9d1d9")
    ax3.legend(loc="upper right", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=9)

    for bar in b1:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, h + (1.5 if h >= 0 else -4.5), f"{h:+.1f}%", ha="center", va="bottom", fontsize=8.5, color="#00e676")
    for bar in b2:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, h + (1.5 if h >= 0 else -4.5), f"{h:+.1f}%", ha="center", va="bottom", fontsize=8.5, color="#b0bec5")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4A: V4 Dual-Sleeve (ML 22d + Mom V4) Backtest with Chart.")
    parser.add_argument("--start-date", default="2021-07-01")
    parser.add_argument("--oos-date", default="2025-04-27", help="Marks OOS holdout start on chart & prints OOS slice")
    parser.add_argument("--capital", type=float, default=500_000.0)
    parser.add_argument("--ml-slots", type=int, default=6)
    parser.add_argument("--mom-slots", type=int, default=10)
    parser.add_argument("--max-per-sector", type=int, default=2)
    parser.add_argument("--slippage-bps", type=float, default=15.0)
    parser.add_argument("--dp-charge", type=float, default=15.34)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(STEP3_CONFIG.read_text()) if STEP3_CONFIG.exists() else {}
    prob_thresh = float(cfg.get("selected_threshold", 0.22))
    max_mae = float(cfg.get("max_mae_limit", -0.095))
    min_to_ml = float(cfg.get("min_turnover_cr", 5.0))
    slip = args.slippage_bps / 10_000.0

    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    nifty_above_50 = {
        pd.Timestamp(d) for d in bench_df.loc[bench_df["close"] > bench_df["sma50"], "date"]
    }

    start_dt = pd.Timestamp(args.start_date)
    oos_dt = pd.Timestamp(args.oos_date) if args.oos_date else None
    bench_sub = bench_df.loc[bench_df["date"] >= start_dt].copy().reset_index(drop=True)
    market_dates = [pd.Timestamp(d) for d in bench_sub["date"]]
    nifty_close_map = dict(zip(market_dates, bench_sub["close"].astype(float)))

    signals_df = normalize_dates(pd.read_parquet(SIGNALS_PARQUET))
    ml_filtered = signals_df[
        (signals_df["p_hit"] >= prob_thresh)
        & (signals_df["ev_score"] > 0.0)
        & (signals_df["pred_mae"] >= max_mae)
        & (signals_df["med_to_20_cr"].fillna(0.0) >= min_to_ml)
    ]
    ml_by_date = {
        pd.Timestamp(dt): grp.sort_values("ev_score", ascending=False)[["symbol", "sector"]]
        for dt, grp in ml_filtered.groupby("date")
    }

    sector_map = (
        signals_df.drop_duplicates("symbol", keep="last")
        .set_index("symbol")["sector"]
        .to_dict()
    )
    symbols = sorted(signals_df["symbol"].unique())

    print(f"Loading OHLCV for {len(symbols)} symbols from {start_dt.date()}...", flush=True)
    ohlc_map, mom_by_date = load_market_data(symbols, sector_map, start_dt)

    cash_ml = args.capital * 0.50
    cash_mom = args.capital * 0.50
    ml_pos: list[dict] = []
    mom_pos: list[dict] = []
    ml_pend: list[dict] = []
    mom_pend: list[dict] = []

    all_trades: list[dict] = []
    eq_rows: list[dict] = []
    peak_nav = args.capital
    cum_costs = 0.0
    nifty_start_px = nifty_close_map[market_dates[0]]

    for dt in market_dates:
        cash_ml, ml_pos, ml_pend, ml_closed, ml_nav, ml_cost = step_sleeve_one_day(
            dt=dt,
            sleeve_name="ML 22d",
            cash=cash_ml,
            open_positions=ml_pos,
            pending_orders=ml_pend,
            ohlc_map=ohlc_map,
            nifty_above_50=nifty_above_50,
            candidates_df=ml_by_date.get(dt),
            max_positions=args.ml_slots,
            max_per_sector=args.max_per_sector,
            slippage_one_way=slip,
            dp_charge=args.dp_charge,
        )

        cash_mom, mom_pos, mom_pend, mom_closed, mom_nav, mom_cost = step_sleeve_one_day(
            dt=dt,
            sleeve_name="Mom V4",
            cash=cash_mom,
            open_positions=mom_pos,
            pending_orders=mom_pend,
            ohlc_map=ohlc_map,
            nifty_above_50=nifty_above_50,
            candidates_df=mom_by_date.get(dt),
            max_positions=args.mom_slots,
            max_per_sector=args.max_per_sector,
            slippage_one_way=slip,
            dp_charge=args.dp_charge,
        )

        all_trades.extend(ml_closed)
        all_trades.extend(mom_closed)
        cum_costs += ml_cost + mom_cost

        total_nav = ml_nav + mom_nav
        total_cash = cash_ml + cash_mom
        peak_nav = max(peak_nav, total_nav)
        dd = (total_nav / peak_nav) - 1.0 if peak_nav > 0 else 0.0
        nifty_nav = args.capital * (nifty_close_map[dt] / nifty_start_px)

        eq_rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "nav": round(total_nav, 2),
                "ml_nav": round(ml_nav, 2),
                "mom_nav": round(mom_nav, 2),
                "nifty_nav": round(nifty_nav, 2),
                "cash": round(total_cash, 2),
                "open_ml": len(ml_pos),
                "open_mom": len(mom_pos),
                "drawdown": round(dd, 5),
                "cum_costs": round(cum_costs, 2),
            }
        )

    eq_df = pd.DataFrame(eq_rows)
    tr_df = pd.DataFrame(all_trades)

    eq_path = OUT_DIR / "step4a_v4_equity.csv"
    tr_path = OUT_DIR / "step4a_v4_trades.csv"
    chart_path = OUT_DIR / "step4a_v4_backtest_chart.png"

    eq_df.to_csv(eq_path, index=False)
    tr_df.to_csv(tr_path, index=False)
    save_backtest_chart(eq_df, oos_dt, args.capital, chart_path)

    m_comb = compute_metrics(eq_df["nav"], eq_df["date"])
    m_ml = compute_metrics(eq_df["ml_nav"], eq_df["date"])
    m_mom = compute_metrics(eq_df["mom_nav"], eq_df["date"])
    m_nf = compute_metrics(eq_df["nifty_nav"], eq_df["date"])

    print("\n================ STEP 4A: V4 DUAL-SLEEVE BACKTEST ================")
    print(f"Period          : {eq_df['date'].iloc[0]} to {eq_df['date'].iloc[-1]}")
    print(f"Initial Capital : ₹{args.capital:,.0f} (50% ML 22d / 50% Mom V4)")
    print(f"V4 Combined     : ₹{m_comb['final']:,.0f} | CAGR {m_comb['cagr']:.1%} | MaxDD {m_comb['max_dd']:.1%} | Sharpe {m_comb['sharpe']:.2f} | Calmar {m_comb['calmar']:.2f}")
    print(f"  - ML 22d      : ₹{m_ml['final']:,.0f} | CAGR {m_ml['cagr']:.1%} | MaxDD {m_ml['max_dd']:.1%} | Sharpe {m_ml['sharpe']:.2f}")
    print(f"  - Mom V4      : ₹{m_mom['final']:,.0f} | CAGR {m_mom['cagr']:.1%} | MaxDD {m_mom['max_dd']:.1%} | Sharpe {m_mom['sharpe']:.2f}")
    print(f"Nifty 50 Bench  : ₹{m_nf['final']:,.0f} | CAGR {m_nf['cagr']:.1%} | MaxDD {m_nf['max_dd']:.1%} | Sharpe {m_nf['sharpe']:.2f}")
    print(f"Total Costs     : ₹{cum_costs:,.0f}")

    if not tr_df.empty:
        for lbl, grp in [("All Trades", tr_df), ("ML 22d", tr_df[tr_df["sleeve"] == "ML 22d"]), ("Mom V4", tr_df[tr_df["sleeve"] == "Mom V4"])]:
            if grp.empty:
                continue
            wins = grp[grp["net_pnl"] > 0]
            losses = grp[grp["net_pnl"] <= 0]
            wr = len(wins) / len(grp)
            pf = wins["net_pnl"].sum() / abs(losses["net_pnl"].sum()) if losses["net_pnl"].sum() < 0 else np.inf
            print(f"{lbl:15s} : {len(grp):4d} trades | WR {wr:.1%} | PF {pf:.2f} | Avg {grp['net_ret'].mean():+.2%} | Hold {grp['days_held'].mean():.1f}d")

    if oos_dt is not None:
        oos_eq = eq_df[pd.to_datetime(eq_df["date"]) >= oos_dt]
        if len(oos_eq) > 5:
            mo_c = compute_metrics(oos_eq["nav"], oos_eq["date"])
            mo_n = compute_metrics(oos_eq["nifty_nav"], oos_eq["date"])
            print(f"\n--- OOS Holdout ({oos_eq['date'].iloc[0]} to {oos_eq['date'].iloc[-1]}) ---")
            print(f"V4 Combined OOS : CAGR {mo_c['cagr']:.1%} | MaxDD {mo_c['max_dd']:.1%} | Sharpe {mo_c['sharpe']:.2f} (Nifty: {mo_n['cagr']:.1%})")

    print(f"\nSaved CSVs & Chart -> {chart_path} in {time.time() - t0:.1f}s.")
    print("==================================================================\n")


if __name__ == "__main__":
    main()
