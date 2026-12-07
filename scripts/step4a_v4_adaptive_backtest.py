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


def build_ml_candidates_adaptive(
    signals_df: pd.DataFrame,
    prob_thresh: float,
    min_turnover_cr: float,
    mae_drop_pct: float,
    mae_hard_floor: float,
) -> tuple[dict[pd.Timestamp, pd.DataFrame], pd.Series]:
    """
    Option 2 (Regime-Adaptive MAE Gate):
      1. Computes the daily MAE quantile across liquid positive-EV stocks (ev_score > 0)
         so high-upside candidates are benchmarked against their active peer pool.
      2. Drops the riskiest `mae_drop_pct` tail each day (e.g. worst 20%) while enforcing
         a hard catastrophic floor (`mae_hard_floor`, e.g. -0.130).
    """
    liquid_ev = signals_df[
        (signals_df["ev_score"] > 0.0)
        & (signals_df["med_to_20_cr"].fillna(0.0) >= min_turnover_cr)
        & np.isfinite(signals_df["pred_mae"])
    ].copy()

    daily_q = liquid_ev.groupby("date")["pred_mae"].quantile(mae_drop_pct)
    daily_limit = daily_q.clip(lower=mae_hard_floor)

    liquid_ev["daily_mae_limit"] = liquid_ev["date"].map(daily_limit)
    passed = liquid_ev[
        (liquid_ev["p_hit"] >= prob_thresh)
        & (liquid_ev["pred_mae"] >= liquid_ev["daily_mae_limit"])
    ]

    ml_by_date = {
        pd.Timestamp(dt): grp.sort_values("ev_score", ascending=False)[["symbol", "sector"]]
        for dt, grp in passed.groupby("date")
    }
    return ml_by_date, daily_limit


def build_ml_candidates_fixed(
    signals_df: pd.DataFrame,
    prob_thresh: float,
    min_turnover_cr: float,
    fixed_mae_limit: float,
) -> dict[pd.Timestamp, pd.DataFrame]:
    passed = signals_df[
        (signals_df["p_hit"] >= prob_thresh)
        & (signals_df["ev_score"] > 0.0)
        & (signals_df["pred_mae"] >= fixed_mae_limit)
        & (signals_df["med_to_20_cr"].fillna(0.0) >= min_turnover_cr)
    ]
    return {
        pd.Timestamp(dt): grp.sort_values("ev_score", ascending=False)[["symbol", "sector"]]
        for dt, grp in passed.groupby("date")
    }


def step_sleeve_one_day(
    dt: pd.Timestamp,
    sleeve_name: str,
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


def run_v4_simulation(
    market_dates: list[pd.Timestamp],
    nifty_close_map: dict[pd.Timestamp, float],
    nifty_above_50: set[pd.Timestamp],
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]],
    ml_by_date: dict[pd.Timestamp, pd.DataFrame],
    mom_by_date: dict[pd.Timestamp, pd.DataFrame],
    initial_capital: float,
    ml_slots: int,
    mom_slots: int,
    max_per_sector: int,
    slippage_one_way: float,
    dp_charge: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cash_ml = initial_capital * 0.50
    cash_mom = initial_capital * 0.50
    ml_pos: list[dict] = []
    mom_pos: list[dict] = []
    ml_pend: list[dict] = []
    mom_pend: list[dict] = []

    all_trades: list[dict] = []
    eq_rows: list[dict] = []
    peak_nav = initial_capital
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
            max_positions=ml_slots,
            max_per_sector=max_per_sector,
            slippage_one_way=slippage_one_way,
            dp_charge=dp_charge,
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
            max_positions=mom_slots,
            max_per_sector=max_per_sector,
            slippage_one_way=slippage_one_way,
            dp_charge=dp_charge,
        )

        all_trades.extend(ml_closed)
        all_trades.extend(mom_closed)
        cum_costs += ml_cost + mom_cost

        total_nav = ml_nav + mom_nav
        peak_nav = max(peak_nav, total_nav)
        dd = (total_nav / peak_nav) - 1.0 if peak_nav > 0 else 0.0
        nifty_nav = initial_capital * (nifty_close_map[dt] / nifty_start_px)

        eq_rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "nav": round(total_nav, 2),
                "ml_nav": round(ml_nav, 2),
                "mom_nav": round(mom_nav, 2),
                "nifty_nav": round(nifty_nav, 2),
                "cash": round(cash_ml + cash_mom, 2),
                "open_ml": len(ml_pos),
                "open_mom": len(mom_pos),
                "drawdown": round(dd, 5),
                "cum_costs": round(cum_costs, 2),
            }
        )

    return pd.DataFrame(eq_rows), pd.DataFrame(all_trades)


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


def save_adaptive_chart(
    eq_adapt: pd.DataFrame,
    eq_fixed: pd.DataFrame,
    oos_date: pd.Timestamp | None,
    initial_capital: float,
    mae_drop_pct: float,
    mae_hard_floor: float,
    out_path: Path,
) -> None:
    df = eq_adapt.copy()
    df["date"] = pd.to_datetime(df["date"])
    df_fix = eq_fixed.copy()
    df_fix["date"] = pd.to_datetime(df_fix["date"])

    comb_adapt = df["nav"]
    comb_fixed = df_fix["nav"]
    ml_adapt = df["ml_nav"] * (initial_capital / df["ml_nav"].iloc[0])
    mom_norm = df["mom_nav"] * (initial_capital / df["mom_nav"].iloc[0])
    nifty_norm = df["nifty_nav"]

    dd_adapt = ((comb_adapt / comb_adapt.cummax()) - 1.0) * 100.0
    dd_fixed = ((comb_fixed / comb_fixed.cummax()) - 1.0) * 100.0

    idx_a = df.set_index("date")
    idx_f = df_fix.set_index("date")
    yr_a = idx_a["nav"].resample("YE").last().pct_change()
    yr_f = idx_f["nav"].resample("YE").last().pct_change()
    yr_n = idx_a["nifty_nav"].resample("YE").last().pct_change()
    first_yr = yr_a.index[0]
    yr_a.loc[first_yr] = (idx_a["nav"].resample("YE").last().iloc[0] / initial_capital) - 1.0
    yr_f.loc[first_yr] = (idx_f["nav"].resample("YE").last().iloc[0] / initial_capital) - 1.0
    yr_n.loc[first_yr] = (idx_a["nifty_nav"].resample("YE").last().iloc[0] / initial_capital) - 1.0
    years_lbl = [str(d.year) for d in yr_a.index]

    m_a = compute_metrics(df["nav"], df["date"])
    m_f = compute_metrics(df_fix["nav"], df_fix["date"])
    m_ml = compute_metrics(df["ml_nav"], df["date"])
    m_mom = compute_metrics(df["mom_nav"], df["date"])
    m_nf = compute_metrics(df["nifty_nav"], df["date"])

    plt.style.use("dark_background")
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(14, 11.5),
        gridspec_kw={"height_ratios": [2.5, 1.1, 1.1]},
    )
    fig.patch.set_facecolor("#0d1117")
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.grid(color="#30363d", linestyle="--", linewidth=0.6, alpha=0.7)
        for spine in ax.spines.values():
            spine.set_color("#30363d")

    # Panel 1: Equity Curves
    ax1 = axes[0]
    ax1.plot(df["date"], comb_adapt / 1e5, color="#00e676", lw=2.5, label=f"V4 Adaptive MAE ({m_a['cagr']:.1%} CAGR | MaxDD {m_a['max_dd']:.1%})")
    ax1.plot(df_fix["date"], comb_fixed / 1e5, color="#e040fb", lw=1.6, ls="-.", alpha=0.85, label=f"V4 Fixed -9.5% MAE ({m_f['cagr']:.1%} CAGR | MaxDD {m_f['max_dd']:.1%})")
    ax1.plot(df["date"], ml_adapt / 1e5, color="#40c4ff", lw=1.3, alpha=0.85, label=f"ML 22d Adaptive ({m_ml['cagr']:.1%} CAGR)")
    ax1.plot(df["date"], mom_norm / 1e5, color="#ffab40", lw=1.3, alpha=0.85, label=f"Mom V4 ({m_mom['cagr']:.1%} CAGR)")
    ax1.plot(df["date"], nifty_norm / 1e5, color="#9e9e9e", lw=1.4, ls="--", label=f"Nifty 50 ({m_nf['cagr']:.1%} CAGR)")

    if oos_date is not None and df["date"].iloc[0] < oos_date < df["date"].iloc[-1]:
        ax1.axvline(oos_date, color="#ff5252", ls=":", lw=1.5, alpha=0.9)
        ax1.axvspan(oos_date, df["date"].iloc[-1], color="#ff5252", alpha=0.07, label="OOS Holdout Window")

    ax1.set_yscale("log")
    ax1.set_title(
        f"Option 2: Regime-Adaptive MAE (Drop worst {mae_drop_pct:.0%}, Floor {mae_hard_floor:.1%}) | ₹{initial_capital/1e5:.1f}L -> ₹{m_a['final']/1e5:.2f}L | Sharpe {m_a['sharpe']:.2f}",
        fontsize=12.5,
        fontweight="bold",
        color="#f0f6fc",
        pad=10,
    )
    ax1.set_ylabel("Portfolio Value (₹ Lakhs, Log)", color="#c9d1d9")
    ax1.legend(loc="upper left", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=9)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    # Panel 2: Drawdown Comparison
    ax2 = axes[1]
    ax2.fill_between(df["date"], dd_adapt, 0, color="#00e676", alpha=0.22, label=f"Adaptive DD (Max {m_a['max_dd']:.1%})")
    ax2.plot(df["date"], dd_adapt, color="#00e676", lw=1.2)
    ax2.plot(df_fix["date"], dd_fixed, color="#e040fb", lw=1.1, ls="-.", label=f"Fixed -9.5% DD (Max {m_f['max_dd']:.1%})")
    if oos_date is not None and df["date"].iloc[0] < oos_date < df["date"].iloc[-1]:
        ax2.axvline(oos_date, color="#ff5252", ls=":", lw=1.3, alpha=0.9)
    ax2.set_ylabel("Drawdown (%)", color="#c9d1d9")
    ax2.legend(loc="lower left", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=9)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    # Panel 3: Yearly Returns (Adaptive vs Fixed vs Nifty)
    ax3 = axes[2]
    x = np.arange(len(years_lbl))
    w = 0.27
    b1 = ax3.bar(x - w, yr_a.values * 100.0, width=w, color="#00e676", label="V4 Adaptive (%)")
    b2 = ax3.bar(x, yr_f.values * 100.0, width=w, color="#e040fb", label="V4 Fixed -9.5% (%)")
    b3 = ax3.bar(x + w, yr_n.values * 100.0, width=w, color="#78909c", label="Nifty 50 (%)")
    ax3.axhline(0, color="#8b949e", lw=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(years_lbl, color="#c9d1d9")
    ax3.set_ylabel("Calendar Return (%)", color="#c9d1d9")
    ax3.legend(loc="upper right", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=9)

    for bar in b1:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, h + (1.5 if h >= 0 else -5.0), f"{h:+.1f}%", ha="center", va="bottom", fontsize=8, color="#00e676")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4A Option 2: Regime-Adaptive MAE V4 Backtest & Chart.")
    parser.add_argument("--start-date", default="2021-07-01")
    parser.add_argument("--oos-date", default="2025-04-27")
    parser.add_argument("--capital", type=float, default=500_000.0)
    parser.add_argument("--mae-drop-pct", type=float, default=0.20, help="Drop worst X fraction of pred_mae among EV>0 stocks")
    parser.add_argument("--mae-hard-floor", type=float, default=-0.130, help="Absolute worst pred_mae allowed")
    parser.add_argument("--ml-slots", type=int, default=6)
    parser.add_argument("--mom-slots", type=int, default=10)
    parser.add_argument("--max-per-sector", type=int, default=2)
    parser.add_argument("--slippage-bps", type=float, default=15.0)
    parser.add_argument("--dp-charge", type=float, default=15.34)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(STEP3_CONFIG.read_text()) if STEP3_CONFIG.exists() else {}
    prob_thresh = float(cfg.get("selected_threshold", 0.22))
    fixed_mae = float(cfg.get("max_mae_limit", -0.095))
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
    ml_adapt_by_date, daily_limit = build_ml_candidates_adaptive(
        signals_df=signals_df,
        prob_thresh=prob_thresh,
        min_turnover_cr=min_to_ml,
        mae_drop_pct=args.mae_drop_pct,
        mae_hard_floor=args.mae_hard_floor,
    )
    ml_fixed_by_date = build_ml_candidates_fixed(
        signals_df=signals_df,
        prob_thresh=prob_thresh,
        min_turnover_cr=min_to_ml,
        fixed_mae_limit=fixed_mae,
    )

    sector_map = (
        signals_df.drop_duplicates("symbol", keep="last")
        .set_index("symbol")["sector"]
        .to_dict()
    )
    symbols = sorted(signals_df["symbol"].unique())

    print(f"Loading OHLCV for {len(symbols)} symbols from {start_dt.date()}...", flush=True)
    ohlc_map, mom_by_date = load_market_data(symbols, sector_map, start_dt)

    eq_adapt, tr_adapt = run_v4_simulation(
        market_dates, nifty_close_map, nifty_above_50, ohlc_map,
        ml_adapt_by_date, mom_by_date, args.capital,
        args.ml_slots, args.mom_slots, args.max_per_sector, slip, args.dp_charge,
    )
    eq_fixed, tr_fixed = run_v4_simulation(
        market_dates, nifty_close_map, nifty_above_50, ohlc_map,
        ml_fixed_by_date, mom_by_date, args.capital,
        args.ml_slots, args.mom_slots, args.max_per_sector, slip, args.dp_charge,
    )

    eq_adapt.to_csv(OUT_DIR / "step4a_v4_adaptive_equity.csv", index=False)
    tr_adapt.to_csv(OUT_DIR / "step4a_v4_adaptive_trades.csv", index=False)
    chart_path = OUT_DIR / "step4a_v4_adaptive_chart.png"
    save_adaptive_chart(
        eq_adapt, eq_fixed, oos_dt, args.capital,
        args.mae_drop_pct, args.mae_hard_floor, chart_path,
    )

    ma_c = compute_metrics(eq_adapt["nav"], eq_adapt["date"])
    mf_c = compute_metrics(eq_fixed["nav"], eq_fixed["date"])
    ma_ml = compute_metrics(eq_adapt["ml_nav"], eq_adapt["date"])
    mf_ml = compute_metrics(eq_fixed["ml_nav"], eq_fixed["date"])
    m_nf = compute_metrics(eq_adapt["nifty_nav"], eq_adapt["date"])

    print("\n=========== STEP 4A OPTION 2: REGIME-ADAPTIVE MAE BACKTEST ===========")
    print(f"Period           : {eq_adapt['date'].iloc[0]} to {eq_adapt['date'].iloc[-1]}")
    print(f"Adaptive Rule    : Drop worst {args.mae_drop_pct:.0%} pred_mae (EV>0 pool) | Floor {args.mae_hard_floor:.1%}")
    print(f"V4 Adaptive      : ₹{ma_c['final']:,.0f} | CAGR {ma_c['cagr']:.1%} | MaxDD {ma_c['max_dd']:.1%} | Sharpe {ma_c['sharpe']:.2f} | Calmar {ma_c['calmar']:.2f}")
    print(f"V4 Fixed (-9.5%) : ₹{mf_c['final']:,.0f} | CAGR {mf_c['cagr']:.1%} | MaxDD {mf_c['max_dd']:.1%} | Sharpe {mf_c['sharpe']:.2f} | Calmar {mf_c['calmar']:.2f}")
    print(f"  ML 22d Adapt   : ₹{ma_ml['final']:,.0f} | CAGR {ma_ml['cagr']:.1%} | MaxDD {ma_ml['max_dd']:.1%} | Sharpe {ma_ml['sharpe']:.2f}")
    print(f"  ML 22d Fixed   : ₹{mf_ml['final']:,.0f} | CAGR {mf_ml['cagr']:.1%} | MaxDD {mf_ml['max_dd']:.1%} | Sharpe {mf_ml['sharpe']:.2f}")
    print(f"Nifty 50         : ₹{m_nf['final']:,.0f} | CAGR {m_nf['cagr']:.1%} | MaxDD {m_nf['max_dd']:.1%}")

    if oos_dt is not None:
        oa = eq_adapt[pd.to_datetime(eq_adapt["date"]) >= oos_dt]
        of = eq_fixed[pd.to_datetime(eq_fixed["date"]) >= oos_dt]
        if len(oa) > 5:
            moa = compute_metrics(oa["nav"], oa["date"])
            mof = compute_metrics(of["nav"], of["date"])
            moa_ml = compute_metrics(oa["ml_nav"], oa["date"])
            mof_ml = compute_metrics(of["ml_nav"], of["date"])
            print(f"\n--- OOS Holdout ({oa['date'].iloc[0]} to {oa['date'].iloc[-1]}) ---")
            print(f"V4 Adaptive OOS  : CAGR {moa['cagr']:.1%} | MaxDD {moa['max_dd']:.1%} | Sharpe {moa['sharpe']:.2f} | ML 22d OOS CAGR {moa_ml['cagr']:.1%}")
            print(f"V4 Fixed OOS     : CAGR {mof['cagr']:.1%} | MaxDD {mof['max_dd']:.1%} | Sharpe {mof['sharpe']:.2f} | ML 22d OOS CAGR {mof_ml['cagr']:.1%}")

    # H2 2026 ML 22d Activity Check
    ml_a_h2 = tr_adapt[(tr_adapt["sleeve"] == "ML 22d") & (tr_adapt["entry_date"] >= "2026-07-01")]
    ml_f_h2 = tr_fixed[(tr_fixed["sleeve"] == "ML 22d") & (tr_fixed["entry_date"] >= "2026-07-01")]
    print("\n--- H2 2026 ML 22d Activity (>= 2026-07-01) ---")
    print(f"Fixed (-9.5%)    : {len(ml_f_h2)} trades")
    if not ml_a_h2.empty:
        wr_h2 = (ml_a_h2["net_pnl"] > 0).mean()
        print(f"Adaptive MAE     : {len(ml_a_h2)} trades | WR {wr_h2:.1%} | Avg Ret {ml_a_h2['net_ret'].mean():+.2%} | Net PnL ₹{ml_a_h2['net_pnl'].sum():,.0f}")
    else:
        print("Adaptive MAE     : 0 trades")

    last_dt = market_dates[-1]
    last_lim = daily_limit.get(last_dt, np.nan)
    latest_cands = ml_adapt_by_date.get(last_dt)
    print(f"\nLatest Adaptive MAE Cutoff ({last_dt.date()}): {last_lim:.4f}")
    if latest_cands is not None and not latest_cands.empty:
        print(f"Latest ML 22d Passing Signals ({len(latest_cands)}): {', '.join(latest_cands['symbol'].head(6).tolist())}")
    else:
        print("Latest ML 22d Passing Signals: 0")

    print(f"\nSaved CSVs & Chart -> {chart_path} in {time.time() - t0:.1f}s.")
    print("======================================================================\n")


if __name__ == "__main__":
    main()
