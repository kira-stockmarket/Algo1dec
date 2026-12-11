"""
Step 4D — ScoreFade 45% Counterfactual Audit (Proves or Disproves Exit Alpha)

Tests:
  1. GHOST COUNTERFACTUAL: For every SCORE_FADE_45 exit, holds that EXACT position
     until its natural -8% SL or 2d/-2% 50 DMA exit. Counts killed +30%/+50%/+100% winners.
  2. SWAP ALPHA: Compares the #1 replacement stock bought that same morning (net of
     round-trip Zerodha friction) vs. the exited stock over the exact Ghost window
     and over +20d / +40d / +60d forward horizons.
  3. CLEAN A/B TEST: Standalone Mom V4 with identical exact Zerodha delivery costs,
     toggling ONLY ScoreFade 45% ON vs OFF.

Outputs:
  - artifacts/step4d_sf45_counterfactual_trades.csv
  - artifacts/step4d_sf45_ab_summary.csv
  - artifacts/step4d_sf45_audit_summary.csv
  - artifacts/step4d_sf45_audit_chart.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
SIGNALS_PARQUET = Path("data/signals/daily_signals.parquet")
ARTIFACTS_DIR = Path("artifacts")


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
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


def load_sector_map() -> dict[str, str]:
    if not SIGNALS_PARQUET.exists():
        return {}
    sig = pd.read_parquet(SIGNALS_PARQUET)
    cols_lower = {c.lower(): c for c in sig.columns}
    if "symbol" in cols_lower and "sector" in cols_lower:
        return (
            sig[[cols_lower["symbol"], cols_lower["sector"]]]
            .drop_duplicates(cols_lower["symbol"], keep="last")
            .set_index(cols_lower["symbol"])[cols_lower["sector"]]
            .to_dict()
        )
    return {}


def load_market_data(start_date: str) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], dict[str, str]]:
    sector_map = load_sector_map()

    bench = pd.read_parquet(BENCHMARK_PARQUET)
    b_cols = {c.lower(): c for c in bench.columns}
    bench = bench[[b_cols["date"], b_cols["close"]]].rename(columns={b_cols["date"]: "date", b_cols["close"]: "close"})
    bench = normalize_dates(bench).sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    bench["sma50"] = bench["close"].rolling(50, min_periods=50).mean()
    bench = bench[bench["date"] >= pd.Timestamp(start_date)].reset_index(drop=True)

    date_index = pd.DatetimeIndex(bench["date"])
    n_days = len(date_index)

    stocks: dict[str, dict[str, np.ndarray]] = {}
    for p in sorted(RAW_STOCKS_DIR.glob("*.parquet")):
        sym = p.stem
        try:
            df = pd.read_parquet(p)
        except Exception:
            continue

        cols_lower = {c.lower(): c for c in df.columns}
        if any(k not in cols_lower for k in ("date", "open", "high", "low", "close")):
            continue

        rename_map = {cols_lower[k]: k for k in ("date", "open", "high", "low", "close")}
        has_vol = "volume" in cols_lower
        if has_vol:
            rename_map[cols_lower["volume"]] = "volume"

        df = df[list(rename_map.keys())].rename(columns=rename_map)
        df = normalize_dates(df).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        if len(df) < 260:
            continue

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        df["sma50"] = close.rolling(50, min_periods=50).mean()
        df["sma200"] = close.rolling(200, min_periods=200).mean()
        df["high252"] = high.rolling(252, min_periods=200).max()
        df["ret_63d"] = close.pct_change(63)
        df["ret_126d"] = close.pct_change(126)
        df["vol_6m"] = close.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)
        if has_vol:
            df["med_to_cr"] = (close * df["volume"].astype(float)).rolling(20, min_periods=10).median() / 1e7
        else:
            df["med_to_cr"] = 10.0

        df["mom_score"] = (0.50 * df["ret_126d"] + 0.50 * df["ret_63d"]) / (df["vol_6m"] + 0.05)
        df["qualified"] = (
            (df["med_to_cr"] >= 10.0)
            & (close > df["sma50"])
            & (close > df["sma200"])
            & (close >= 0.80 * df["high252"])
            & (df["ret_126d"] > 0.0)
            & np.isfinite(df["mom_score"])
        )

        df = df.set_index("date").reindex(date_index)
        if np.isfinite(df["close"].to_numpy(dtype=float)).sum() < 60:
            continue

        stocks[sym] = {
            "open": df["open"].to_numpy(dtype=float),
            "high": df["high"].to_numpy(dtype=float),
            "low": df["low"].to_numpy(dtype=float),
            "close": df["close"].to_numpy(dtype=float),
            "sma50": df["sma50"].to_numpy(dtype=float),
            "mom_score": df["mom_score"].to_numpy(dtype=float),
            "qualified": df["qualified"].fillna(False).to_numpy(dtype=bool),
        }

    print(f"Loaded {len(stocks)} stocks across {n_days} trading days ({date_index[0].date()} -> {date_index[-1].date()}).")
    return bench, stocks, sector_map


def precompute_daily_rankings(n_days: int, stocks: dict[str, dict[str, np.ndarray]]) -> list[list[tuple[float, str]]]:
    daily_ranked: list[list[tuple[float, str]]] = []
    syms = list(stocks.keys())
    for i in range(n_days):
        day_list = [(float(stocks[sym]["mom_score"][i]), sym) for sym in syms if stocks[sym]["qualified"][i]]
        day_list.sort(key=lambda x: x[0], reverse=True)
        daily_ranked.append(day_list)
    return daily_ranked


def simulate_ghost_natural_exit(
    s: dict[str, np.ndarray],
    start_idx: int,
    stop_px: float,
    n_days: int,
) -> tuple[int, float, str]:
    """Holds the exact same stock from `start_idx` until -8% SL or 2d/-2% 50 DMA exit."""
    pending_dma_exit = False
    for j in range(start_idx, n_days):
        o, l, c = s["open"][j], s["low"][j], s["close"][j]
        if not np.isfinite(c):
            continue

        if pending_dma_exit:
            fill_px = o if (np.isfinite(o) and o > 0) else c
            return j, float(fill_px), "50DMA_EXIT"

        if np.isfinite(l) and l <= stop_px:
            fill_px = min(o, stop_px) if np.isfinite(o) else stop_px
            rsn = "STOP_GAP" if (np.isfinite(o) and o <= stop_px) else "HARD_SL"
            return j, float(fill_px), rsn

        ma_now = s["sma50"][j]
        ma_prev = s["sma50"][j - 1] if j > 0 else np.nan
        c_prev = s["close"][j - 1] if j > 0 else np.nan
        if np.isfinite(ma_now):
            below_2d = np.isfinite(ma_prev) and np.isfinite(c_prev) and (c < ma_now) and (c_prev < ma_prev)
            deep_below = c < 0.98 * ma_now
            if below_2d or deep_below:
                pending_dma_exit = True

    for j in range(n_days - 1, start_idx - 1, -1):
        if np.isfinite(s["close"][j]):
            return j, float(s["close"][j]), "STILL_OPEN_MTM"
    return start_idx, float(s["open"][start_idx]), "STILL_OPEN_MTM"


def simulate_replacement_until(
    s: dict[str, np.ndarray],
    buy_idx: int,
    target_end_idx: int,
    hard_stop_pct: float,
    daily_cash_rate: float,
    n_days: int,
) -> tuple[float, int, str]:
    """Tracks ₹1 invested in the replacement stock up to `target_end_idx` (with its own SL/50DMA)."""
    buy_px = s["open"][buy_idx]
    if not np.isfinite(buy_px) or buy_px <= 0:
        return 0.0, buy_idx, "INVALID_PX"

    stop_px = buy_px * (1.0 - hard_stop_pct)
    pending_dma = False
    end_j = min(target_end_idx, n_days - 1)

    for j in range(buy_idx, end_j + 1):
        o, l, c = s["open"][j], s["low"][j], s["close"][j]
        if not np.isfinite(c):
            continue

        if pending_dma:
            fill_px = o if (np.isfinite(o) and o > 0) else c
            rem_days = max(0, end_j - j)
            gross_mult = (fill_px / buy_px) * ((1.0 + daily_cash_rate) ** rem_days)
            return gross_mult - 1.0, j, "REPL_50DMA"

        if np.isfinite(l) and l <= stop_px:
            fill_px = min(o, stop_px) if np.isfinite(o) else stop_px
            rem_days = max(0, end_j - j)
            gross_mult = (fill_px / buy_px) * ((1.0 + daily_cash_rate) ** rem_days)
            return gross_mult - 1.0, j, "REPL_SL"

        ma_now = s["sma50"][j]
        ma_prev = s["sma50"][j - 1] if j > 0 else np.nan
        c_prev = s["close"][j - 1] if j > 0 else np.nan
        if np.isfinite(ma_now):
            below_2d = np.isfinite(ma_prev) and np.isfinite(c_prev) and (c < ma_now) and (c_prev < ma_prev)
            deep_below = c < 0.98 * ma_now
            if below_2d or deep_below:
                pending_dma = True

    end_px = s["open"][end_j] if np.isfinite(s["open"][end_j]) and s["open"][end_j] > 0 else s["close"][end_j]
    if not np.isfinite(end_px) or end_px <= 0:
        end_px = buy_px
    return (end_px / buy_px) - 1.0, end_j, "REPL_HELD_WINDOW"


def forward_return_pct(s: dict[str, np.ndarray], start_idx: int, horizon: int, n_days: int) -> float:
    p0 = s["open"][start_idx]
    j = start_idx + horizon
    if j >= n_days or not np.isfinite(p0) or p0 <= 0:
        return np.nan
    p1 = s["close"][j]
    if not np.isfinite(p1) or p1 <= 0:
        return np.nan
    return (p1 / p0 - 1.0) * 100.0


def run_mom_v4_ab(
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sector_map: dict[str, str],
    daily_ranked: list[list[tuple[float, str]]],
    score_fade_ratio: float | None,
    initial_capital: float = 250_000.0,
    max_slots: int = 10,
    max_per_sector: int = 2,
    hard_stop_pct: float = 0.08,
    min_hold_days: int = 5,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
    cash_yield_pa: float = 0.06,
) -> dict:
    n_days = len(bench)
    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = pd.DatetimeIndex(bench["date"])
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0
    round_trip_swap_drag_pct = (0.0010 + 0.000035 * 1.18 + slippage + 0.0010 + 0.00015 + 0.000035 * 1.18 + slippage) * 100.0

    cash = initial_capital
    positions: dict[str, dict] = {}
    pending_buys: list[tuple[str, float]] = []
    trades: list[dict] = []
    cf_rows: list[dict] = []
    nav = np.zeros(n_days, dtype=float)

    for i in range(n_days):
        if i > 0 and cash > 0:
            cash *= 1.0 + daily_cash_rate

        # 1A. Execute pending next-open EXITS first
        exited_sf_today: list[dict] = []
        for sym in list(positions.keys()):
            pos = positions[sym]
            if not pos["pending_exit"]:
                continue
            o = stocks[sym]["open"][i]
            if not np.isfinite(o) or o <= 0:
                continue

            sell_notional = pos["qty"] * o
            sell_cost = calc_sell_cost(sell_notional, slippage, dp_charge)
            net_proceeds = sell_notional - sell_cost
            cash += net_proceeds

            cost_basis = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
            net_pnl = net_proceeds - cost_basis
            ret_net_pct = (net_pnl / cost_basis) * 100.0 if cost_basis > 0 else 0.0

            trades.append(
                {
                    "symbol": sym,
                    "sector": sector_map.get(sym, "Unknown"),
                    "entry_date": str(dates[pos["entry_idx"]].date()),
                    "exit_date": str(dates[i].date()),
                    "hold_days": i - pos["entry_idx"],
                    "entry_px": round(pos["entry_px"], 2),
                    "exit_px": round(o, 2),
                    "net_pnl": round(net_pnl, 2),
                    "ret_net_pct": round(ret_net_pct, 2),
                    "exit_reason": pos["exit_reason"],
                }
            )

            if pos["exit_reason"] == "SCORE_FADE_45":
                exited_sf_today.append(
                    {
                        "sym": sym,
                        "entry_idx": pos["entry_idx"],
                        "entry_px": pos["entry_px"],
                        "buy_cost": pos["buy_cost"],
                        "qty": pos["qty"],
                        "stop_px": pos["stop_px"],
                        "sf_exit_idx": i,
                        "sf_exit_px": o,
                        "sf_ret_net_pct": ret_net_pct,
                        "sf_hold_days": i - pos["entry_idx"],
                        "sf_score_at_exit": pos.get("sf_score_at_exit", np.nan),
                        "top_repl_score_at_exit": pos.get("top_repl_score_at_exit", np.nan),
                    }
                )
            del positions[sym]

        # 1B. Execute pending next-open BUYS
        bought_today: list[tuple[str, float]] = []
        if pending_buys:
            eq_open = cash + sum(
                p["qty"] * (stocks[s]["open"][i] if np.isfinite(stocks[s]["open"][i]) else p["entry_px"])
                for s, p in positions.items()
            )
            slot_budget = eq_open / max_slots
            for sym, sc_val in pending_buys:
                if len(positions) >= max_slots or sym in positions or sym not in stocks:
                    continue
                o = stocks[sym]["open"][i]
                if not np.isfinite(o) or o <= 0:
                    continue
                alloc = min(slot_budget, cash * 0.995)
                qty = int(alloc // (o * (1.0 + 0.0012 + slippage)))
                if qty <= 0:
                    continue
                notional = qty * o
                buy_cost = calc_buy_cost(notional, slippage)
                if notional + buy_cost > cash:
                    continue
                cash -= notional + buy_cost
                positions[sym] = {
                    "qty": qty,
                    "entry_px": o,
                    "entry_idx": i,
                    "buy_cost": buy_cost,
                    "stop_px": o * (1.0 - hard_stop_pct),
                    "pending_exit": False,
                    "exit_reason": "",
                }
                bought_today.append((sym, o))
            pending_buys = []

        # 1C. Counterfactual Audit Row for each SCORE_FADE_45 exit executed this morning
        for k, sf in enumerate(exited_sf_today):
            sym = sf["sym"]
            s_exited = stocks[sym]
            ghost_idx, ghost_px, ghost_rsn = simulate_ghost_natural_exit(s_exited, i, sf["stop_px"], n_days)

            g_sell_notional = sf["qty"] * ghost_px
            g_sell_cost = calc_sell_cost(g_sell_notional, slippage, dp_charge)
            g_cost_basis = sf["qty"] * sf["entry_px"] + sf["buy_cost"]
            ghost_full_ret_pct = ((g_sell_notional - g_sell_cost - g_cost_basis) / g_cost_basis) * 100.0

            exited_post_sf_pct = (ghost_px / sf["sf_exit_px"] - 1.0) * 100.0
            extra_hold_days = ghost_idx - i

            if k < len(bought_today):
                repl_sym, _ = bought_today[k]
                repl_gross_frac, _, repl_rsn = simulate_replacement_until(
                    stocks[repl_sym], i, ghost_idx, hard_stop_pct, daily_cash_rate, n_days
                )
                repl_window_net_pct = repl_gross_frac * 100.0 - round_trip_swap_drag_pct
                repl_20d = forward_return_pct(stocks[repl_sym], i, 20, n_days)
                repl_40d = forward_return_pct(stocks[repl_sym], i, 40, n_days)
                repl_60d = forward_return_pct(stocks[repl_sym], i, 60, n_days)
            else:
                repl_sym = "CASH_LIQUID"
                repl_rsn = "CASH_YIELD"
                repl_window_net_pct = ((1.0 + daily_cash_rate) ** max(0, extra_hold_days) - 1.0) * 100.0 - (round_trip_swap_drag_pct / 2.0)
                repl_20d = ((1.0 + daily_cash_rate) ** 20 - 1.0) * 100.0
                repl_40d = ((1.0 + daily_cash_rate) ** 40 - 1.0) * 100.0
                repl_60d = ((1.0 + daily_cash_rate) ** 60 - 1.0) * 100.0

            exited_20d = forward_return_pct(s_exited, i, 20, n_days)
            exited_40d = forward_return_pct(s_exited, i, 40, n_days)
            exited_60d = forward_return_pct(s_exited, i, 60, n_days)

            cf_rows.append(
                {
                    "symbol": sym,
                    "sector": sector_map.get(sym, "Unknown"),
                    "entry_date": str(dates[sf["entry_idx"]].date()),
                    "sf_exit_date": str(dates[i].date()),
                    "ghost_exit_date": str(dates[ghost_idx].date()),
                    "sf_hold_days": sf["sf_hold_days"],
                    "ghost_total_hold_days": ghost_idx - sf["entry_idx"],
                    "extra_hold_days": extra_hold_days,
                    "sf_ret_net_pct": round(sf["sf_ret_net_pct"], 2),
                    "ghost_full_ret_pct": round(ghost_full_ret_pct, 2),
                    "ghost_exit_reason": ghost_rsn,
                    "exit_only_edge_pct": round(sf["sf_ret_net_pct"] - ghost_full_ret_pct, 2),
                    "exited_post_sf_pct": round(exited_post_sf_pct, 2),
                    "repl_symbol": repl_sym,
                    "repl_window_net_pct": round(repl_window_net_pct, 2),
                    "repl_outcome": repl_rsn,
                    "swap_alpha_window_pct": round(repl_window_net_pct - exited_post_sf_pct, 2),
                    "exited_fwd_20d_pct": round(exited_20d, 2) if np.isfinite(exited_20d) else np.nan,
                    "repl_fwd_20d_pct": round(repl_20d, 2) if np.isfinite(repl_20d) else np.nan,
                    "exited_fwd_40d_pct": round(exited_40d, 2) if np.isfinite(exited_40d) else np.nan,
                    "repl_fwd_40d_pct": round(repl_40d, 2) if np.isfinite(repl_40d) else np.nan,
                    "exited_fwd_60d_pct": round(exited_60d, 2) if np.isfinite(exited_60d) else np.nan,
                    "repl_fwd_60d_pct": round(repl_60d, 2) if np.isfinite(repl_60d) else np.nan,
                }
            )

        # 2. Intraday SL & EOD 50 DMA Exit
        for sym in list(positions.keys()):
            pos = positions[sym]
            s = stocks[sym]
            o, l, c = s["open"][i], s["low"][i], s["close"][i]
            if not np.isfinite(c):
                continue

            if np.isfinite(l) and l <= pos["stop_px"]:
                fill_px = min(o, pos["stop_px"]) if np.isfinite(o) else pos["stop_px"]
                rsn = "STOP_GAP" if (np.isfinite(o) and o <= pos["stop_px"]) else "HARD_SL"
                sell_notional = pos["qty"] * fill_px
                sell_cost = calc_sell_cost(sell_notional, slippage, dp_charge)
                net_proceeds = sell_notional - sell_cost
                cash += net_proceeds
                cost_basis = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_pnl = net_proceeds - cost_basis
                trades.append(
                    {
                        "symbol": sym,
                        "sector": sector_map.get(sym, "Unknown"),
                        "entry_date": str(dates[pos["entry_idx"]].date()),
                        "exit_date": str(dates[i].date()),
                        "hold_days": i - pos["entry_idx"],
                        "entry_px": round(pos["entry_px"], 2),
                        "exit_px": round(fill_px, 2),
                        "net_pnl": round(net_pnl, 2),
                        "ret_net_pct": round((net_pnl / cost_basis) * 100.0, 2) if cost_basis > 0 else 0.0,
                        "exit_reason": rsn,
                    }
                )
                del positions[sym]
                continue

            ma_now = s["sma50"][i]
            ma_prev = s["sma50"][i - 1] if i > 0 else np.nan
            c_prev = s["close"][i - 1] if i > 0 else np.nan
            if np.isfinite(ma_now):
                below_2d = np.isfinite(ma_prev) and np.isfinite(c_prev) and (c < ma_now) and (c_prev < ma_prev)
                deep_below = c < 0.98 * ma_now
                if below_2d or deep_below:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "50DMA_EXIT"

        # 3. EOD ScoreFade Exit
        ranked_today = daily_ranked[i]
        if score_fade_ratio is not None:
            top_repl_score = 0.0
            for sc, cand_sym in ranked_today:
                if cand_sym not in positions:
                    top_repl_score = sc
                    break

            for sym, pos in positions.items():
                if pos["pending_exit"] or (i - pos["entry_idx"]) < min_hold_days:
                    continue
                cur_score = stocks[sym]["mom_score"][i]
                if (not np.isfinite(cur_score)) or (cur_score <= 0.0) or (
                    top_repl_score > 0.0 and cur_score < score_fade_ratio * top_repl_score
                ):
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "SCORE_FADE_45"
                    pos["sf_score_at_exit"] = cur_score
                    pos["top_repl_score_at_exit"] = top_repl_score

        # 4. EOD NAV
        nav[i] = cash + sum(
            p["qty"] * (stocks[s]["close"][i] if np.isfinite(stocks[s]["close"][i]) else p["entry_px"])
            for s, p in positions.items()
        )

        # 5. EOD Entry Scan (Nifty > 50 DMA)
        if i == n_days - 1 or not nifty_ok[i]:
            continue

        staying = {sym for sym, p in positions.items() if not p["pending_exit"]}
        open_slots = max_slots - len(staying)
        if open_slots > 0:
            sec_counts: dict[str, int] = {}
            for sym in staying:
                sec = sector_map.get(sym, "Unknown")
                if sec != "Unknown":
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
            chosen: list[tuple[str, float]] = []
            for sc_val, sym in ranked_today:
                if sym in positions:
                    continue
                sec = sector_map.get(sym, "Unknown")
                if sec != "Unknown" and sec_counts.get(sec, 0) >= max_per_sector:
                    continue
                chosen.append((sym, sc_val))
                if sec != "Unknown":
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
                if len(chosen) >= open_slots:
                    break
            pending_buys = chosen

    return {
        "nav": pd.Series(nav, index=dates),
        "trades_df": pd.DataFrame(trades),
        "cf_df": pd.DataFrame(cf_rows),
    }


def summarize_ab(name: str, res: dict) -> dict:
    nav = res["nav"]
    tr = res["trades_df"]
    yrs = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1.0 / yrs) - 1.0
    rets = nav.pct_change().fillna(0.0)
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1.0).min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    oos = nav[nav.index >= pd.Timestamp("2025-04-01")]
    oos_cagr = np.nan
    if len(oos) >= 20:
        oyrs = max((oos.index[-1] - oos.index[0]).days / 365.25, 1e-6)
        oos_cagr = round(((oos.iloc[-1] / oos.iloc[0]) ** (1.0 / oyrs) - 1.0) * 100.0, 2)

    return {
        "variant": name,
        "final_lakhs": round(float(nav.iloc[-1]) / 1e5, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "oos_cagr_25_26": oos_cagr,
        "trades": len(tr),
        "win_rate_pct": round(float((tr["net_pnl"] > 0).mean()) * 100.0, 1) if len(tr) else 0.0,
        "avg_hold_days": round(float(tr["hold_days"].mean()), 1) if len(tr) else 0.0,
        "winners_ge_30pct": int((tr["ret_net_pct"] >= 30.0).sum()) if len(tr) else 0,
        "winners_ge_50pct": int((tr["ret_net_pct"] >= 50.0).sum()) if len(tr) else 0,
        "winners_ge_100pct": int((tr["ret_net_pct"] >= 100.0).sum()) if len(tr) else 0,
    }


def plot_audit(ab_off: dict, ab_on: dict, cf: pd.DataFrame, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Step 4D: ScoreFade 45% Counterfactual Proof Audit", fontsize=14, fontweight="bold")

    ax1 = axes[0, 0]
    ax1.plot(ab_on["nav"].index, ab_on["nav"] / 1e5, label=f"Mom V4 + SF45 ON -> ₹{ab_on['nav'].iloc[-1]/1e5:.1f}L", color="#00e676", linewidth=2.2)
    ax1.plot(ab_off["nav"].index, ab_off["nav"] / 1e5, label=f"Mom V4 Old (SF45 OFF) -> ₹{ab_off['nav'].iloc[-1]/1e5:.1f}L", color="#ffd54f", linewidth=1.8)
    ax1.set_yscale("log")
    ax1.set_title("Clean A/B Test (Exact Zerodha Costs, Standalone Mom V4)")
    ax1.set_ylabel("Value (₹ Lakhs, Log)")
    ax1.grid(alpha=0.2)
    ax1.legend(loc="upper left", fontsize=8.5)

    if not cf.empty:
        ax2 = axes[0, 1]
        x = cf["sf_ret_net_pct"].clip(-20, 120)
        y = cf["ghost_full_ret_pct"].clip(-20, 150)
        saved = cf["exit_only_edge_pct"] >= 0
        ax2.scatter(x[saved], y[saved], color="#00e676", alpha=0.65, s=22, label=f"SF45 Beat Ghost ({saved.sum()})")
        ax2.scatter(x[~saved], y[~saved], color="#ff5252", alpha=0.65, s=22, label=f"Ghost Kept Rising ({(~saved).sum()})")
        lim_min, lim_max = min(x.min(), y.min()) - 5, max(x.max(), y.max()) + 5
        ax2.plot([lim_min, lim_max], [lim_min, lim_max], color="#ffffff", linestyle="--", linewidth=1.0, alpha=0.6)
        ax2.set_title("Same Position: ScoreFade Exit vs. Held to 50DMA/SL")
        ax2.set_xlabel("Actual ScoreFade Exit Return (%)")
        ax2.set_ylabel("Ghost Held-to-Natural-Exit Return (%)")
        ax2.grid(alpha=0.2)
        ax2.legend(loc="upper left", fontsize=8)

        ax3 = axes[1, 0]
        sa = cf["swap_alpha_window_pct"].clip(-60, 80)
        ax3.hist(sa, bins=30, color="#29b6f6", alpha=0.75)
        ax3.axvline(0, color="#ffffff", linestyle="--", linewidth=1.0)
        ax3.axvline(cf["swap_alpha_window_pct"].mean(), color="#00e676", linewidth=2.0, label=f"Mean Swap Alpha: {cf['swap_alpha_window_pct'].mean():+.2f}%")
        ax3.axvline(cf["swap_alpha_window_pct"].median(), color="#ffd54f", linewidth=1.8, linestyle=":", label=f"Median: {cf['swap_alpha_window_pct'].median():+.2f}%")
        ax3.set_title("Swap Alpha Distribution (Replacement - Exited, Net of Costs)")
        ax3.set_xlabel("Swap Alpha over Ghost Window (%)")
        ax3.set_ylabel("Count")
        ax3.grid(alpha=0.2)
        ax3.legend(fontsize=8.5)

        ax4 = axes[1, 1]
        horizons = ["+20d", "+40d", "+60d"]
        ex_means = [cf["exited_fwd_20d_pct"].mean(), cf["exited_fwd_40d_pct"].mean(), cf["exited_fwd_60d_pct"].mean()]
        rp_means = [cf["repl_fwd_20d_pct"].mean(), cf["repl_fwd_40d_pct"].mean(), cf["repl_fwd_60d_pct"].mean()]
        idx = np.arange(len(horizons))
        w = 0.34
        ax4.bar(idx - w / 2, ex_means, width=w, label="Exited Stock (After SF45)", color="#ff7043")
        ax4.bar(idx + w / 2, rp_means, width=w, label="Replacement Leader (#1)", color="#00e676")
        ax4.axhline(0, color="#ffffff", linewidth=0.8, alpha=0.5)
        ax4.set_xticks(idx)
        ax4.set_xticklabels(horizons)
        ax4.set_ylabel("Mean Forward Return (%)")
        ax4.set_title("Post-Exit Forward Returns: Exited Stock vs. #1 Replacement")
        ax4.grid(axis="y", alpha=0.2)
        ax4.legend(fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4D: Counterfactual Proof Audit for ScoreFade 45%.")
    parser.add_argument("--start-date", default="2020-01-01", help="Start date (YYYY-MM-DD, e.g., 2020-01-01 or 2014-01-01)")
    parser.add_argument("--capital", type=float, default=250_000.0, help="Standalone Mom V4 capital (default ₹2.5L)")
    parser.add_argument("--fade-ratio", type=float, default=0.45, help="ScoreFade threshold (default 0.45)")
    args = parser.parse_args()

    bench, stocks, sector_map = load_market_data(args.start_date)
    daily_ranked = precompute_daily_rankings(len(bench), stocks)

    ab_off = run_mom_v4_ab(bench, stocks, sector_map, daily_ranked, score_fade_ratio=None, initial_capital=args.capital)
    ab_on = run_mom_v4_ab(bench, stocks, sector_map, daily_ranked, score_fade_ratio=args.fade_ratio, initial_capital=args.capital)

    cf = ab_on["cf_df"]
    ab_df = pd.DataFrame(
        [
            summarize_ab("Mom_V4_SF45_ON", ab_on),
            summarize_ab("Mom_V4_Old_SF45_OFF", ab_off),
        ]
    )

    cf_metrics = {}
    if not cf.empty:
        killed_30 = int(((cf["ghost_full_ret_pct"] >= 30.0) & (cf["sf_ret_net_pct"] < 30.0)).sum())
        killed_50 = int(((cf["ghost_full_ret_pct"] >= 50.0) & (cf["sf_ret_net_pct"] < 50.0)).sum())
        killed_100 = int(((cf["ghost_full_ret_pct"] >= 100.0) & (cf["sf_ret_net_pct"] < 100.0)).sum())
        cf_metrics = {
            "sf45_exits_audited": len(cf),
            "avg_sf_ret_pct": round(float(cf["sf_ret_net_pct"].mean()), 2),
            "avg_ghost_full_ret_pct": round(float(cf["ghost_full_ret_pct"].mean()), 2),
            "median_sf_ret_pct": round(float(cf["sf_ret_net_pct"].median()), 2),
            "median_ghost_full_ret_pct": round(float(cf["ghost_full_ret_pct"].median()), 2),
            "exit_only_win_rate_pct": round(float((cf["exit_only_edge_pct"] >= 0).mean()) * 100.0, 1),
            "mean_exit_only_edge_pct": round(float(cf["exit_only_edge_pct"].mean()), 2),
            "mean_exited_post_sf_pct": round(float(cf["exited_post_sf_pct"].mean()), 2),
            "mean_repl_window_net_pct": round(float(cf["repl_window_net_pct"].mean()), 2),
            "mean_swap_alpha_pct": round(float(cf["swap_alpha_window_pct"].mean()), 2),
            "median_swap_alpha_pct": round(float(cf["swap_alpha_window_pct"].median()), 2),
            "swap_beat_rate_pct": round(float((cf["swap_alpha_window_pct"] > 0).mean()) * 100.0, 1),
            "killed_winners_ge_30pct": killed_30,
            "killed_winners_ge_50pct": killed_50,
            "killed_winners_ge_100pct": killed_100,
            "exited_fwd_20d_mean": round(float(cf["exited_fwd_20d_pct"].mean()), 2),
            "repl_fwd_20d_mean": round(float(cf["repl_fwd_20d_pct"].mean()), 2),
            "exited_fwd_40d_mean": round(float(cf["exited_fwd_40d_pct"].mean()), 2),
            "repl_fwd_40d_mean": round(float(cf["repl_fwd_40d_pct"].mean()), 2),
            "exited_fwd_60d_mean": round(float(cf["exited_fwd_60d_pct"].mean()), 2),
            "repl_fwd_60d_mean": round(float(cf["repl_fwd_60d_pct"].mean()), 2),
        }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_cf = ARTIFACTS_DIR / "step4d_sf45_counterfactual_trades.csv"
    out_ab = ARTIFACTS_DIR / "step4d_sf45_ab_summary.csv"
    out_sum = ARTIFACTS_DIR / "step4d_sf45_audit_summary.csv"
    out_png = ARTIFACTS_DIR / "step4d_sf45_audit_chart.png"

    cf.to_csv(out_cf, index=False)
    ab_df.to_csv(out_ab, index=False)
    pd.DataFrame([cf_metrics]).to_csv(out_sum, index=False)
    plot_audit(ab_off, ab_on, cf, out_png)

    print("\n=== TEST 1: CLEAN A/B PORTFOLIO TEST (EXACT ZERODHA COSTS, STANDALONE MOM V4) ===")
    print(ab_df.to_string(index=False))
    print("\n=== TEST 2 & 3: COUNTERFACTUAL GHOST & SWAP ALPHA AUDIT ===")
    for k, v in cf_metrics.items():
        print(f"  {k:28s}: {v}")
    if not cf.empty:
        print("\n=== TOP 10 BIGGEST 'MISSED' WINNERS (WHERE GHOST KEPT RISING MOST) ===")
        cols = ["symbol", "sf_exit_date", "ghost_exit_date", "sf_ret_net_pct", "ghost_full_ret_pct", "repl_symbol", "repl_window_net_pct", "swap_alpha_window_pct"]
        print(cf.nsmallest(10, "exit_only_edge_pct")[cols].to_string(index=False))
    print(f"\nSaved: {out_cf}, {out_ab}, {out_sum}, {out_png}")


if __name__ == "__main__":
    main()
