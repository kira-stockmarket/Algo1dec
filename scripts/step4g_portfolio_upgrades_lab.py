"""
Step 4G — Portfolio-Level Upgrades & ML 22d Drought Audit (Strict 5-Gate Validation)

Runs three non-exit structural tests on Dual-Sleeve V4 (exact Zerodha delivery costs,
zero-peeking 2020-23 train / 2024-26 holdout):

  1. TEST A — Staggered Entry Cap (Standalone Mom V4):
     Caps new Mom V4 entries to max K slots/day (K = 1, 2, 3, 4) vs Unlimited (10).
  2. TEST B — Zero-Trim Cash-Flow Rebalancing (Full Dual-Sleeve: ML 22d + Mom V4):
     Routes freed cash from natural exits to the underweight sleeve whenever drift
     exceeds 3%, 5%, 7%, or 10% (zero forced trims) vs. Baseline Annual Jan-1 Trim.
  3. TEST C — ML 22d Signal-Drought Diagnostic Audit (2020–2026):
     Yearly filter funnel & score drift check on data/signals/daily_signals.parquet.

Outputs:
  - artifacts/step4g_staggered_entry_grid.csv
  - artifacts/step4g_cashflow_rebal_grid.csv
  - artifacts/step4g_upgrades_scorecard.csv
  - artifacts/step4g_ml22_drought_audit.csv
  - artifacts/step4g_upgrades_chart.png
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

SLEEVE_ML = "ML 22d"
SLEEVE_MOM = "Mom V4"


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


def load_signals() -> tuple[pd.DataFrame, dict[str, str]]:
    if not SIGNALS_PARQUET.exists():
        raise FileNotFoundError(f"Missing {SIGNALS_PARQUET}")
    sig = pd.read_parquet(SIGNALS_PARQUET)
    cols_lower = {c.lower(): c for c in sig.columns}

    date_col = cols_lower["date"]
    sym_col = cols_lower["symbol"]
    p_col = next(cols_lower[k] for k in ("p_hit", "prob", "pred_prob", "probability") if k in cols_lower)
    mae_col = next((cols_lower[k] for k in ("pred_mae", "mae", "expected_mae") if k in cols_lower), None)
    ev_col = cols_lower.get("ev_score")
    to_col = cols_lower.get("med_to_20_cr")
    sec_col = cols_lower.get("sector")

    keep = [date_col, sym_col, p_col]
    rename = {date_col: "date", sym_col: "symbol", p_col: "p_hit"}
    for col_val, target in ((mae_col, "pred_mae"), (ev_col, "ev_score"), (to_col, "med_to_20_cr"), (sec_col, "sector")):
        if col_val:
            keep.append(col_val)
            rename[col_val] = target

    sig = sig[keep].rename(columns=rename)
    sig = normalize_dates(sig)
    if "pred_mae" not in sig.columns:
        sig["pred_mae"] = 0.0
    if "ev_score" not in sig.columns:
        sig["ev_score"] = sig["p_hit"]
    if "med_to_20_cr" not in sig.columns:
        sig["med_to_20_cr"] = 10.0
    if "sector" not in sig.columns:
        sig["sector"] = "Unknown"

    sector_map = sig.drop_duplicates("symbol", keep="last").set_index("symbol")["sector"].to_dict()
    sig = sig.sort_values(["date", "ev_score", "p_hit"], ascending=[True, False, False]).reset_index(drop=True)
    return sig, sector_map


def load_market_data(start_date: str = "2020-01-01") -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], pd.DataFrame, dict[str, str]]:
    sig, sector_map = load_signals()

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

    print(f"Loaded {len(stocks)} stocks across {n_days} days ({date_index[0].date()} -> {date_index[-1].date()}).")
    return bench, stocks, sig, sector_map


def precompute_daily_rankings(n_days: int, stocks: dict[str, dict[str, np.ndarray]]) -> list[list[tuple[float, str]]]:
    daily_ranked: list[list[tuple[float, str]]] = []
    syms = list(stocks.keys())
    for i in range(n_days):
        day_list = [(float(stocks[sym]["mom_score"][i]), sym) for sym in syms if stocks[sym]["qualified"][i]]
        day_list.sort(key=lambda x: x[0], reverse=True)
        daily_ranked.append(day_list)
    return daily_ranked


def sleeve_open_equity(cash: float, positions: dict[str, dict], stocks: dict[str, dict[str, np.ndarray]], i: int) -> float:
    eq = cash
    for sym, pos in positions.items():
        px = stocks[sym]["open"][i]
        if not np.isfinite(px) or px <= 0:
            px = stocks[sym]["close"][i - 1] if i > 0 else pos["entry_px"]
        if not np.isfinite(px) or px <= 0:
            px = pos["entry_px"]
        eq += pos["qty"] * px
    return eq


def calc_metrics(res: dict) -> dict:
    nav = res["nav"]
    tr = res["trades_df"]
    yrs = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    total_mult = float(nav.iloc[-1] / nav.iloc[0])
    cagr = (total_mult ** (1.0 / yrs) - 1.0) * 100.0
    rets = nav.pct_change().fillna(0.0)
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1.0).min()) * 100.0

    cagr_ex_top3 = cagr
    if not tr.empty and len(tr) > 3:
        top3 = tr.nlargest(3, "port_mult")
        top3_mult = float(np.prod(top3["port_mult"].clip(lower=1.0).to_numpy()))
        adj_mult = max(total_mult / top3_mult, 1e-6)
        cagr_ex_top3 = (adj_mult ** (1.0 / yrs) - 1.0) * 100.0

    return {
        "cagr_pct": round(cagr, 2),
        "max_dd_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "cagr_ex_top3_pct": round(cagr_ex_top3, 2),
        "trades": len(tr),
        "trims": int(res.get("stock_trims", 0)),
        "cash_moves": int(res.get("cash_moves", 0)),
        "avg_abs_drift_pct": round(float(res.get("avg_abs_drift_pct", 0.0)), 2),
    }


def run_mom_staggered(
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sector_map: dict[str, str],
    daily_ranked: list[list[tuple[float, str]]],
    start_idx: int,
    end_idx: int,
    max_entries_per_day: int = 10,
    hard_stop_pct: float = 0.08,
    initial_capital: float = 250_000.0,
    max_slots: int = 10,
    max_per_sector: int = 2,
    min_hold_days: int = 5,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
    cash_yield_pa: float = 0.06,
) -> dict:
    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = pd.DatetimeIndex(bench["date"])
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0

    cash = initial_capital
    positions: dict[str, dict] = {}
    pending_buys: list[tuple[str, float]] = []
    trades: list[dict] = []

    win_len = end_idx - start_idx + 1
    nav = np.zeros(win_len, dtype=float)
    win_dates = dates[start_idx : end_idx + 1]

    for step, i in enumerate(range(start_idx, end_idx + 1)):
        if step > 0 and cash > 0:
            cash *= 1.0 + daily_cash_rate

        open_eq_pre = sleeve_open_equity(cash, positions, stocks, i)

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
            base_eq = max(open_eq_pre - net_pnl, 1.0)
            trades.append(
                {
                    "symbol": sym,
                    "net_pnl": round(net_pnl, 2),
                    "port_mult": (base_eq + net_pnl) / base_eq,
                    "exit_reason": pos["exit_reason"],
                }
            )
            del positions[sym]

        if pending_buys:
            eq_open = sleeve_open_equity(cash, positions, stocks, i)
            slot_budget = eq_open / max_slots
            for sym, _ in pending_buys:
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
            pending_buys = []

        for sym in list(positions.keys()):
            pos = positions[sym]
            s = stocks[sym]
            o, l, c = s["open"][i], s["low"][i], s["close"][i]
            if not np.isfinite(c):
                continue

            if np.isfinite(l) and l <= pos["stop_px"]:
                fill_px = min(o, pos["stop_px"]) if np.isfinite(o) else pos["stop_px"]
                sell_notional = pos["qty"] * fill_px
                sell_cost = calc_sell_cost(sell_notional, slippage, dp_charge)
                net_proceeds = sell_notional - sell_cost
                cash += net_proceeds
                cost_basis = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_pnl = net_proceeds - cost_basis
                base_eq = max(open_eq_pre - net_pnl, 1.0)
                trades.append(
                    {
                        "symbol": sym,
                        "net_pnl": round(net_pnl, 2),
                        "port_mult": (base_eq + net_pnl) / base_eq,
                        "exit_reason": "HARD_SL",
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

        ranked_today = daily_ranked[i]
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
                top_repl_score > 0.0 and cur_score < 0.45 * top_repl_score
            ):
                pos["pending_exit"] = True
                pos["exit_reason"] = "SCORE_FADE_45"

        nav[step] = cash + sum(
            p["qty"] * (stocks[s]["close"][i] if np.isfinite(stocks[s]["close"][i]) else p["entry_px"])
            for s, p in positions.items()
        )

        if i == end_idx or not nifty_ok[i]:
            continue
        staying = {sym for sym, p in positions.items() if not p["pending_exit"]}
        open_slots = min(max_slots - len(staying), max_entries_per_day)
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

    return {"nav": pd.Series(nav, index=win_dates), "trades_df": pd.DataFrame(trades)}


def run_dual_rebal(
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sig_by_date: dict[pd.Timestamp, list[tuple[str, float]]],
    sector_map: dict[str, str],
    daily_ranked: list[list[tuple[float, str]]],
    start_idx: int,
    end_idx: int,
    rebal_mode: str = "annual_trim",
    drift_band: float = 0.05,
    initial_capital: float = 500_000.0,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
    cash_yield_pa: float = 0.06,
) -> dict:
    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = pd.DatetimeIndex(bench["date"])
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0

    ml_cash = initial_capital / 2.0
    mom_cash = initial_capital / 2.0
    ml_pos: dict[str, dict] = {}
    mom_pos: dict[str, dict] = {}
    ml_pending: list[tuple[str, float]] = []
    mom_pending: list[tuple[str, float]] = []

    trades: list[dict] = []
    stock_trims = 0
    cash_moves = 0

    win_len = end_idx - start_idx + 1
    nav = np.zeros(win_len, dtype=float)
    abs_drifts = np.zeros(win_len, dtype=float)
    win_dates = dates[start_idx : end_idx + 1]

    for step, i in enumerate(range(start_idx, end_idx + 1)):
        if step > 0:
            if ml_cash > 0:
                ml_cash *= 1.0 + daily_cash_rate
            if mom_cash > 0:
                mom_cash *= 1.0 + daily_cash_rate

        open_eq_pre = sleeve_open_equity(ml_cash, ml_pos, stocks, i) + sleeve_open_equity(mom_cash, mom_pos, stocks, i)

        for sleeve, pos_dict in ((SLEEVE_ML, ml_pos), (SLEEVE_MOM, mom_pos)):
            for sym in list(pos_dict.keys()):
                pos = pos_dict[sym]
                if not pos["pending_exit"]:
                    continue
                o = stocks[sym]["open"][i]
                if not np.isfinite(o) or o <= 0:
                    continue
                sell_notional = pos["qty"] * o
                sell_cost = calc_sell_cost(sell_notional, slippage, dp_charge)
                net_proceeds = sell_notional - sell_cost
                if sleeve == SLEEVE_ML:
                    ml_cash += net_proceeds
                else:
                    mom_cash += net_proceeds
                cost_basis = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_pnl = net_proceeds - cost_basis
                base_eq = max(open_eq_pre - net_pnl, 1.0)
                trades.append({"symbol": sym, "net_pnl": round(net_pnl, 2), "port_mult": (base_eq + net_pnl) / base_eq})
                del pos_dict[sym]

        if rebal_mode == "annual_trim" and step > 0 and dates[i].year != dates[i - 1].year:
            ml_eq_o = sleeve_open_equity(ml_cash, ml_pos, stocks, i)
            mom_eq_o = sleeve_open_equity(mom_cash, mom_pos, stocks, i)
            tot_o = ml_eq_o + mom_eq_o
            if tot_o > 0 and abs((ml_eq_o / tot_o) - 0.50) >= drift_band:
                target = tot_o / 2.0
                if ml_eq_o > target:
                    need = ml_eq_o - target
                    cm = min(ml_cash, need)
                    ml_cash -= cm
                    mom_cash += cm
                    rem = need - cm
                    if cm > 0:
                        cash_moves += 1
                    if rem > 1000.0 and ml_pos:
                        pvals = {s: (stocks[s]["open"][i], p["qty"] * stocks[s]["open"][i]) for s, p in ml_pos.items() if np.isfinite(stocks[s]["open"][i]) and stocks[s]["open"][i] > 0}
                        tot_pv = sum(v for _, v in pvals.values())
                        if tot_pv > 0:
                            tf = min(1.0, rem / tot_pv)
                            for s in list(pvals.keys()):
                                px, _ = pvals[s]
                                p = ml_pos[s]
                                sq = min(p["qty"], int(round(p["qty"] * tf)))
                                if sq <= 0:
                                    continue
                                sn = sq * px
                                sc = calc_sell_cost(sn, slippage, dp_charge)
                                mom_cash += max(0.0, sn - sc)
                                p["buy_cost"] *= (p["qty"] - sq) / p["qty"]
                                p["qty"] -= sq
                                stock_trims += 1
                                if p["qty"] <= 0:
                                    del ml_pos[s]
                else:
                    need = mom_eq_o - target
                    cm = min(mom_cash, need)
                    mom_cash -= cm
                    ml_cash += cm
                    rem = need - cm
                    if cm > 0:
                        cash_moves += 1
                    if rem > 1000.0 and mom_pos:
                        pvals = {s: (stocks[s]["open"][i], p["qty"] * stocks[s]["open"][i]) for s, p in mom_pos.items() if np.isfinite(stocks[s]["open"][i]) and stocks[s]["open"][i] > 0}
                        tot_pv = sum(v for _, v in pvals.values())
                        if tot_pv > 0:
                            tf = min(1.0, rem / tot_pv)
                            for s in list(pvals.keys()):
                                px, _ = pvals[s]
                                p = mom_pos[s]
                                sq = min(p["qty"], int(round(p["qty"] * tf)))
                                if sq <= 0:
                                    continue
                                sn = sq * px
                                sc = calc_sell_cost(sn, slippage, dp_charge)
                                ml_cash += max(0.0, sn - sc)
                                p["buy_cost"] *= (p["qty"] - sq) / p["qty"]
                                p["qty"] -= sq
                                stock_trims += 1
                                if p["qty"] <= 0:
                                    del mom_pos[s]

        elif rebal_mode == "cashflow_only":
            ml_eq_o = sleeve_open_equity(ml_cash, ml_pos, stocks, i)
            mom_eq_o = sleeve_open_equity(mom_cash, mom_pos, stocks, i)
            tot_o = ml_eq_o + mom_eq_o
            if tot_o > 0 and abs((ml_eq_o / tot_o) - 0.50) >= drift_band:
                target = tot_o / 2.0
                if ml_eq_o > target and ml_cash > 1000.0:
                    cm = min(ml_cash, ml_eq_o - target)
                    ml_cash -= cm
                    mom_cash += cm
                    cash_moves += 1
                elif mom_eq_o > target and mom_cash > 1000.0:
                    cm = min(mom_cash, mom_eq_o - target)
                    mom_cash -= cm
                    ml_cash += cm
                    cash_moves += 1

        if ml_pending:
            ml_eq = sleeve_open_equity(ml_cash, ml_pos, stocks, i)
            sb = ml_eq / 6.0
            for sym, _ in ml_pending:
                if len(ml_pos) >= 6 or sym in ml_pos or sym not in stocks:
                    continue
                o = stocks[sym]["open"][i]
                if not np.isfinite(o) or o <= 0:
                    continue
                alloc = min(sb, ml_cash * 0.995)
                qty = int(alloc // (o * (1.0 + 0.0012 + slippage)))
                if qty <= 0:
                    continue
                nt = qty * o
                bc = calc_buy_cost(nt, slippage)
                if nt + bc > ml_cash:
                    continue
                ml_cash -= nt + bc
                ml_pos[sym] = {
                    "qty": qty, "entry_px": o, "entry_idx": i, "buy_cost": bc,
                    "stop_px": o * 0.92, "target_px": o * 1.20, "pending_exit": False,
                }
            ml_pending = []

        if mom_pending:
            mom_eq = sleeve_open_equity(mom_cash, mom_pos, stocks, i)
            sb = mom_eq / 10.0
            for sym, _ in mom_pending:
                if len(mom_pos) >= 10 or sym in mom_pos or sym not in stocks:
                    continue
                o = stocks[sym]["open"][i]
                if not np.isfinite(o) or o <= 0:
                    continue
                alloc = min(sb, mom_cash * 0.995)
                qty = int(alloc // (o * (1.0 + 0.0012 + slippage)))
                if qty <= 0:
                    continue
                nt = qty * o
                bc = calc_buy_cost(nt, slippage)
                if nt + bc > mom_cash:
                    continue
                mom_cash -= nt + bc
                mom_pos[sym] = {
                    "qty": qty, "entry_px": o, "entry_idx": i, "buy_cost": bc,
                    "stop_px": o * 0.92, "pending_exit": False,
                }
            mom_pending = []

        for sym in list(ml_pos.keys()):
            pos = ml_pos[sym]
            s = stocks[sym]
            o, h, l, c = s["open"][i], s["high"][i], s["low"][i], s["close"][i]
            if not np.isfinite(c):
                continue
            if np.isfinite(l) and l <= pos["stop_px"]:
                fp = min(o, pos["stop_px"]) if np.isfinite(o) else pos["stop_px"]
                sn = pos["qty"] * fp
                sc = calc_sell_cost(sn, slippage, dp_charge)
                ml_cash += sn - sc
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                npnl = (sn - sc) - cb
                be = max(open_eq_pre - npnl, 1.0)
                trades.append({"symbol": sym, "net_pnl": round(npnl, 2), "port_mult": (be + npnl) / be})
                del ml_pos[sym]
                continue
            if np.isfinite(h) and h >= pos["target_px"]:
                fp = max(o, pos["target_px"]) if np.isfinite(o) else pos["target_px"]
                sn = pos["qty"] * fp
                sc = calc_sell_cost(sn, slippage, dp_charge)
                ml_cash += sn - sc
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                npnl = (sn - sc) - cb
                be = max(open_eq_pre - npnl, 1.0)
                trades.append({"symbol": sym, "net_pnl": round(npnl, 2), "port_mult": (be + npnl) / be})
                del ml_pos[sym]
                continue
            if (i - pos["entry_idx"]) >= 22:
                pos["pending_exit"] = True

        for sym in list(mom_pos.keys()):
            pos = mom_pos[sym]
            s = stocks[sym]
            o, l, c = s["open"][i], s["low"][i], s["close"][i]
            if not np.isfinite(c):
                continue
            if np.isfinite(l) and l <= pos["stop_px"]:
                fp = min(o, pos["stop_px"]) if np.isfinite(o) else pos["stop_px"]
                sn = pos["qty"] * fp
                sc = calc_sell_cost(sn, slippage, dp_charge)
                mom_cash += sn - sc
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                npnl = (sn - sc) - cb
                be = max(open_eq_pre - npnl, 1.0)
                trades.append({"symbol": sym, "net_pnl": round(npnl, 2), "port_mult": (be + npnl) / be})
                del mom_pos[sym]
                continue
            ma_now = s["sma50"][i]
            ma_prev = s["sma50"][i - 1] if i > 0 else np.nan
            c_prev = s["close"][i - 1] if i > 0 else np.nan
            if np.isfinite(ma_now):
                if (np.isfinite(ma_prev) and np.isfinite(c_prev) and c < ma_now and c_prev < ma_prev) or (c < 0.98 * ma_now):
                    pos["pending_exit"] = True

        ranked_today = daily_ranked[i]
        top_repl = 0.0
        for sc, csym in ranked_today:
            if csym not in mom_pos:
                top_repl = sc
                break
        for sym, pos in mom_pos.items():
            if pos["pending_exit"] or (i - pos["entry_idx"]) < 5:
                continue
            cur_sc = stocks[sym]["mom_score"][i]
            if (not np.isfinite(cur_sc)) or (cur_sc <= 0.0) or (top_repl > 0.0 and cur_sc < 0.45 * top_repl):
                pos["pending_exit"] = True

        ml_eod = ml_cash + sum(p["qty"] * (stocks[s]["close"][i] if np.isfinite(stocks[s]["close"][i]) else p["entry_px"]) for s, p in ml_pos.items())
        mom_eod = mom_cash + sum(p["qty"] * (stocks[s]["close"][i] if np.isfinite(stocks[s]["close"][i]) else p["entry_px"]) for s, p in mom_pos.items())
        nav[step] = ml_eod + mom_eod
        abs_drifts[step] = abs((ml_eod / nav[step]) - 0.50) * 100.0 if nav[step] > 0 else 0.0

        if i == end_idx or not nifty_ok[i]:
            continue

        ml_stay = {s for s, p in ml_pos.items() if not p["pending_exit"]}
        if len(ml_stay) < 6:
            scnt: dict[str, int] = {}
            for s in ml_stay:
                sec = sector_map.get(s, "Unknown")
                if sec != "Unknown":
                    scnt[sec] = scnt.get(sec, 0) + 1
            ch: list[tuple[str, float]] = []
            for sym, pv in sig_by_date.get(dates[i], []):
                if sym in ml_pos or sym not in stocks:
                    continue
                sec = sector_map.get(sym, "Unknown")
                if sec != "Unknown" and scnt.get(sec, 0) >= 2:
                    continue
                ch.append((sym, pv))
                if sec != "Unknown":
                    scnt[sec] = scnt.get(sec, 0) + 1
                if len(ch) >= 6 - len(ml_stay):
                    break
            ml_pending = ch

        mom_stay = {s for s, p in mom_pos.items() if not p["pending_exit"]}
        if len(mom_stay) < 10:
            scnt = {}
            for s in mom_stay:
                sec = sector_map.get(s, "Unknown")
                if sec != "Unknown":
                    scnt[sec] = scnt.get(sec, 0) + 1
            ch = []
            for sv, sym in ranked_today:
                if sym in mom_pos:
                    continue
                sec = sector_map.get(sym, "Unknown")
                if sec != "Unknown" and scnt.get(sec, 0) >= 2:
                    continue
                ch.append((sym, sv))
                if sec != "Unknown":
                    scnt[sec] = scnt.get(sec, 0) + 1
                if len(ch) >= 10 - len(mom_stay):
                    break
            mom_pending = ch

    return {
        "nav": pd.Series(nav, index=win_dates),
        "trades_df": pd.DataFrame(trades),
        "stock_trims": stock_trims,
        "cash_moves": cash_moves,
        "avg_abs_drift_pct": float(np.mean(abs_drifts)),
    }


def run_ml22_drought_audit(sig: pd.DataFrame, bench: pd.DataFrame) -> pd.DataFrame:
    b_map = bench.set_index("date")
    nifty_above = (b_map["close"] > b_map["sma50"]).to_dict()

    s = sig[sig["date"] >= pd.Timestamp("2020-01-01")].copy()
    s["year"] = s["date"].dt.year
    s["nifty_bull"] = s["date"].map(nifty_above).fillna(False)

    s["pass_phit"] = s["p_hit"] >= 0.22
    s["pass_ev"] = s["ev_score"] > 0.0
    s["pass_mae"] = s["pred_mae"] >= -0.095
    s["pass_to"] = s["med_to_20_cr"].fillna(0.0) >= 5.0
    s["pass_all_stock"] = s["pass_phit"] & s["pass_ev"] & s["pass_mae"] & s["pass_to"]
    s["pass_all_and_nifty"] = s["pass_all_stock"] & s["nifty_bull"]

    rows = []
    for yr, g in s.groupby("year"):
        n_days = g["date"].nunique()
        bull_days = g.loc[g["nifty_bull"], "date"].nunique()
        days_with_sig = g.loc[g["pass_all_and_nifty"], "date"].nunique()
        rows.append(
            {
                "year": int(yr),
                "sessions": n_days,
                "nifty_bull_pct": round(bull_days / max(n_days, 1) * 100.0, 1),
                "total_rows": len(g),
                "pass_phit_22": int(g["pass_phit"].sum()),
                "pass_ev_gt0": int(g["pass_ev"].sum()),
                "pass_mae_095": int(g["pass_mae"].sum()),
                "pass_to_5cr": int(g["pass_to"].sum()),
                "elig_all_stock": int(g["pass_all_stock"].sum()),
                "elig_bull_days": int(g["pass_all_and_nifty"].sum()),
                "bull_days_with_sig_pct": round(days_with_sig / max(bull_days, 1) * 100.0, 1),
                "phit_med": round(float(g["p_hit"].median()), 4),
                "phit_p95": round(float(g["p_hit"].quantile(0.95)), 4),
                "phit_max": round(float(g["p_hit"].max()), 4),
                "mae_med": round(float(g["pred_mae"].median()), 4),
                "ev_p95": round(float(g["ev_score"].quantile(0.95)), 4),
            }
        )
    return pd.DataFrame(rows)


def evaluate_5gates(
    idea_name: str,
    base_tr: dict,
    base_oo: dict,
    base_s_tr: dict,
    base_s_oo: dict,
    var_labels: list[str],
    var_tr: dict[str, dict],
    var_oo: dict[str, dict],
    ch_s_tr: dict,
    ch_s_oo: dict,
    chosen_lbl: str,
) -> dict:
    g1 = (var_tr[chosen_lbl]["cagr_pct"] > base_tr["cagr_pct"]) and (var_oo[chosen_lbl]["cagr_pct"] > base_oo["cagr_pct"])
    g2 = (var_tr[chosen_lbl]["max_dd_pct"] >= base_tr["max_dd_pct"] - 1.0) and (var_oo[chosen_lbl]["max_dd_pct"] >= base_oo["max_dd_pct"] - 1.0)

    idx_c = var_labels.index(chosen_lbl)
    neighbours = [var_labels[j] for j in (idx_c - 1, idx_c + 1) if 0 <= j < len(var_labels)]
    g3 = all(
        (var_tr[nb]["cagr_pct"] > base_tr["cagr_pct"])
        and (var_oo[nb]["cagr_pct"] > base_oo["cagr_pct"])
        and (var_tr[nb]["max_dd_pct"] >= base_tr["max_dd_pct"] - 1.0)
        and (var_oo[nb]["max_dd_pct"] >= base_oo["max_dd_pct"] - 1.0)
        for nb in neighbours
    )
    g4 = (ch_s_tr["cagr_pct"] > base_s_tr["cagr_pct"]) and (ch_s_oo["cagr_pct"] > base_s_oo["cagr_pct"])
    g5 = (var_tr[chosen_lbl]["cagr_ex_top3_pct"] > base_tr["cagr_ex_top3_pct"]) and (var_oo[chosen_lbl]["cagr_ex_top3_pct"] > base_oo["cagr_ex_top3_pct"])

    return {
        "test": idea_name,
        "selected_20_23": chosen_lbl,
        "base_cagr_tr_oo": f"{base_tr['cagr_pct']:.1f}% / {base_oo['cagr_pct']:.1f}%",
        "sel_cagr_tr_oo": f"{var_tr[chosen_lbl]['cagr_pct']:.1f}% / {var_oo[chosen_lbl]['cagr_pct']:.1f}%",
        "base_dd_tr_oo": f"{base_tr['max_dd_pct']:.1f}% / {base_oo['max_dd_pct']:.1f}%",
        "sel_dd_tr_oo": f"{var_tr[chosen_lbl]['max_dd_pct']:.1f}% / {var_oo[chosen_lbl]['max_dd_pct']:.1f}%",
        "g1_cagr": "PASS" if g1 else "FAIL",
        "g2_maxdd": "PASS" if g2 else "FAIL",
        "g3_neighbours": "PASS" if g3 else "FAIL",
        "g4_slip25": "PASS" if g4 else "FAIL",
        "g5_ex_top3": "PASS" if g5 else "FAIL",
        "verdict": "PROMOTE_3_6M_SHADOW" if (g1 and g2 and g3 and g4 and g5) else "REJECT",
    }


def plot_all_three(stag_df: pd.DataFrame, rebal_df: pd.DataFrame, ml_df: pd.DataFrame, sc_df: pd.DataFrame, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Step 4G: Portfolio-Level Upgrades & ML 22d Drought Audit", fontsize=13, fontweight="bold")

    ax1 = axes[0, 0]
    x = np.arange(len(stag_df))
    w = 0.35
    ax1.bar(x - w / 2, stag_df["train_20_23_cagr"], width=w, label="Train 2020–23", color="#29b6f6")
    ax1.bar(x + w / 2, stag_df["oos_24_26_cagr"], width=w, label="Holdout 2024–26", color="#00e676")
    ax1.set_xticks(x)
    ax1.set_xticklabels(stag_df["variant"], fontsize=8.5)
    ax1.set_ylabel("CAGR (%)")
    ax1.set_title(f"Test A: Mom V4 Staggered Entry Cap [{sc_df.iloc[0]['verdict']}]")
    ax1.grid(axis="y", alpha=0.2)
    ax1.legend(fontsize=8)

    ax2 = axes[0, 1]
    x2 = np.arange(len(rebal_df))
    ax2.bar(x2 - w / 2, rebal_df["train_20_23_cagr"], width=w, label="Train 2020–23", color="#29b6f6")
    ax2.bar(x2 + w / 2, rebal_df["oos_24_26_cagr"], width=w, label="Holdout 2024–26", color="#00e676")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(rebal_df["variant"], fontsize=8.5, rotation=10)
    ax2.set_ylabel("CAGR (%)")
    ax2.set_title(f"Test B: Dual-Sleeve Zero-Trim Rebal [{sc_df.iloc[1]['verdict']}]")
    ax2.grid(axis="y", alpha=0.2)
    ax2.legend(fontsize=8)

    ax3 = axes[1, 0]
    yrs = ml_df["year"].astype(str)
    ax3.bar(yrs, ml_df["elig_bull_days"], color="#ab47bc", alpha=0.85, label="Eligible Signals (All Filters + Bull)")
    ax3.set_ylabel("Eligible Signal Rows")
    ax3.set_title("Test C: ML 22d Eligible Signals by Year (Drought Audit)")
    ax3.grid(axis="y", alpha=0.2)
    ax3_t = ax3.twinx()
    ax3_t.plot(yrs, ml_df["nifty_bull_pct"], color="#ffd54f", marker="o", linewidth=2, label="Nifty > 50 DMA (%)")
    ax3_t.set_ylabel("Nifty Bull Days (%)", color="#ffd54f")
    ax3_t.set_ylim(0, 105)
    ax3_t.legend(loc="upper right", fontsize=8)

    ax4 = axes[1, 1]
    ax4.plot(yrs, ml_df["phit_p95"], marker="o", linewidth=2.2, color="#00e676", label="p_hit 95th Percentile")
    ax4.axhline(0.22, color="#ff5252", linestyle="--", linewidth=1.2, label="p_hit Threshold (0.22)")
    ax4.set_ylabel("p_hit (95th %ile)")
    ax4.set_title("Test C: ML 22d Probability Drift Check (2020–2026)")
    ax4.grid(alpha=0.2)
    ax4.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4G: Portfolio-Level Upgrades & ML 22d Drought Audit.")
    parser.add_argument("--slippage", type=float, default=0.0015)
    parser.add_argument("--stress-slippage", type=float, default=0.0025)
    args = parser.parse_args()

    bench, stocks, sig, sector_map = load_market_data("2020-01-01")
    daily_ranked = precompute_daily_rankings(len(bench), stocks)
    dates = pd.DatetimeIndex(bench["date"])

    train_mask = (dates >= pd.Timestamp("2020-01-01")) & (dates <= pd.Timestamp("2023-12-31"))
    oos_mask = dates >= pd.Timestamp("2024-01-01")
    ts, te = int(np.where(train_mask)[0][0]), int(np.where(train_mask)[0][-1])
    os_, oe = int(np.where(oos_mask)[0][0]), int(np.where(oos_mask)[0][-1])
    fs, fe = 0, len(dates) - 1

    sig_filt = sig[
        (sig["p_hit"] >= 0.22)
        & (sig["ev_score"] > 0.0)
        & (sig["pred_mae"] >= -0.095)
        & (sig["med_to_20_cr"].fillna(0.0) >= 5.0)
    ].copy()
    sig_by_date: dict[pd.Timestamp, list[tuple[str, float]]] = {}
    for dt, grp in sig_filt.groupby("date"):
        grp_s = grp.sort_values(["ev_score", "p_hit"], ascending=[False, False])
        sig_by_date[pd.Timestamp(dt)] = list(zip(grp_s["symbol"].tolist(), grp_s["p_hit"].astype(float).tolist()))

    # TEST A: Staggered Entry Cap (Mom V4 Standalone)
    stag_base_tr = calc_metrics(run_mom_staggered(bench, stocks, sector_map, daily_ranked, ts, te, 10, slippage=args.slippage))
    stag_base_oo = calc_metrics(run_mom_staggered(bench, stocks, sector_map, daily_ranked, os_, oe, 10, slippage=args.slippage))
    stag_base_fu = calc_metrics(run_mom_staggered(bench, stocks, sector_map, daily_ranked, fs, fe, 10, slippage=args.slippage))

    stag_rows = [
        {
            "variant": "Base_Unlim(10)",
            "train_20_23_cagr": stag_base_tr["cagr_pct"], "train_20_23_dd": stag_base_tr["max_dd_pct"], "train_ex_top3": stag_base_tr["cagr_ex_top3_pct"],
            "oos_24_26_cagr": stag_base_oo["cagr_pct"], "oos_24_26_dd": stag_base_oo["max_dd_pct"], "oos_ex_top3": stag_base_oo["cagr_ex_top3_pct"],
            "full_cagr": stag_base_fu["cagr_pct"], "full_dd": stag_base_fu["max_dd_pct"], "full_trades": stag_base_fu["trades"],
        }
    ]
    stag_caps = [("Cap_1/day", 1), ("Cap_2/day", 2), ("Cap_3/day", 3), ("Cap_4/day", 4)]
    stag_tr, stag_oo, stag_cap_map = {}, {}, {}
    for lbl, k in stag_caps:
        mt = calc_metrics(run_mom_staggered(bench, stocks, sector_map, daily_ranked, ts, te, k, slippage=args.slippage))
        mo = calc_metrics(run_mom_staggered(bench, stocks, sector_map, daily_ranked, os_, oe, k, slippage=args.slippage))
        mf = calc_metrics(run_mom_staggered(bench, stocks, sector_map, daily_ranked, fs, fe, k, slippage=args.slippage))
        stag_tr[lbl], stag_oo[lbl], stag_cap_map[lbl] = mt, mo, k
        stag_rows.append(
            {
                "variant": lbl,
                "train_20_23_cagr": mt["cagr_pct"], "train_20_23_dd": mt["max_dd_pct"], "train_ex_top3": mt["cagr_ex_top3_pct"],
                "oos_24_26_cagr": mo["cagr_pct"], "oos_24_26_dd": mo["max_dd_pct"], "oos_ex_top3": mo["cagr_ex_top3_pct"],
                "full_cagr": mf["cagr_pct"], "full_dd": mf["max_dd_pct"], "full_trades": mf["trades"],
            }
        )
    stag_labels = [lbl for lbl, _ in stag_caps]
    stag_elig = [l for l in stag_labels if stag_tr[l]["max_dd_pct"] >= stag_base_tr["max_dd_pct"] - 1.0]
    stag_chosen = max(stag_elig if stag_elig else stag_labels, key=lambda l: stag_tr[l]["cagr_pct"])

    stag_sc = evaluate_5gates(
        "A_Staggered_Entry_Cap",
        stag_base_tr, stag_base_oo,
        calc_metrics(run_mom_staggered(bench, stocks, sector_map, daily_ranked, ts, te, 10, slippage=args.stress_slippage)),
        calc_metrics(run_mom_staggered(bench, stocks, sector_map, daily_ranked, os_, oe, 10, slippage=args.stress_slippage)),
        stag_labels, stag_tr, stag_oo,
        calc_metrics(run_mom_staggered(bench, stocks, sector_map, daily_ranked, ts, te, stag_cap_map[stag_chosen], slippage=args.stress_slippage)),
        calc_metrics(run_mom_staggered(bench, stocks, sector_map, daily_ranked, os_, oe, stag_cap_map[stag_chosen], slippage=args.stress_slippage)),
        stag_chosen,
    )

    # TEST B: Zero-Trim Cash-Flow Rebalancing (Dual-Sleeve)
    rb_base_tr = calc_metrics(run_dual_rebal(bench, stocks, sig_by_date, sector_map, daily_ranked, ts, te, "annual_trim", 0.05, slippage=args.slippage))
    rb_base_oo = calc_metrics(run_dual_rebal(bench, stocks, sig_by_date, sector_map, daily_ranked, os_, oe, "annual_trim", 0.05, slippage=args.slippage))
    rb_base_fu = calc_metrics(run_dual_rebal(bench, stocks, sig_by_date, sector_map, daily_ranked, fs, fe, "annual_trim", 0.05, slippage=args.slippage))

    rebal_rows = [
        {
            "variant": "Base_AnnualTrim_5%",
            "train_20_23_cagr": rb_base_tr["cagr_pct"], "train_20_23_dd": rb_base_tr["max_dd_pct"], "train_ex_top3": rb_base_tr["cagr_ex_top3_pct"],
            "oos_24_26_cagr": rb_base_oo["cagr_pct"], "oos_24_26_dd": rb_base_oo["max_dd_pct"], "oos_ex_top3": rb_base_oo["cagr_ex_top3_pct"],
            "full_cagr": rb_base_fu["cagr_pct"], "full_dd": rb_base_fu["max_dd_pct"],
            "full_trims": rb_base_fu["trims"], "full_cash_moves": rb_base_fu["cash_moves"], "avg_drift_pct": rb_base_fu["avg_abs_drift_pct"],
        }
    ]
    rb_bands = [("CashFlow_3%", 0.03), ("CashFlow_5%", 0.05), ("CashFlow_7%", 0.07), ("CashFlow_10%", 0.10)]
    rb_tr, rb_oo, rb_band_map = {}, {}, {}
    for lbl, bd in rb_bands:
        mt = calc_metrics(run_dual_rebal(bench, stocks, sig_by_date, sector_map, daily_ranked, ts, te, "cashflow_only", bd, slippage=args.slippage))
        mo = calc_metrics(run_dual_rebal(bench, stocks, sig_by_date, sector_map, daily_ranked, os_, oe, "cashflow_only", bd, slippage=args.slippage))
        mf = calc_metrics(run_dual_rebal(bench, stocks, sig_by_date, sector_map, daily_ranked, fs, fe, "cashflow_only", bd, slippage=args.slippage))
        rb_tr[lbl], rb_oo[lbl], rb_band_map[lbl] = mt, mo, bd
        rebal_rows.append(
            {
                "variant": lbl,
                "train_20_23_cagr": mt["cagr_pct"], "train_20_23_dd": mt["max_dd_pct"], "train_ex_top3": mt["cagr_ex_top3_pct"],
                "oos_24_26_cagr": mo["cagr_pct"], "oos_24_26_dd": mo["max_dd_pct"], "oos_ex_top3": mo["cagr_ex_top3_pct"],
                "full_cagr": mf["cagr_pct"], "full_dd": mf["max_dd_pct"],
                "full_trims": mf["trims"], "full_cash_moves": mf["cash_moves"], "avg_drift_pct": mf["avg_abs_drift_pct"],
            }
        )
    rb_labels = [lbl for lbl, _ in rb_bands]
    rb_elig = [l for l in rb_labels if rb_tr[l]["max_dd_pct"] >= rb_base_tr["max_dd_pct"] - 1.0]
    rb_chosen = max(rb_elig if rb_elig else rb_labels, key=lambda l: rb_tr[l]["cagr_pct"])

    rb_sc = evaluate_5gates(
        "B_ZeroTrim_CashFlow_Rebal",
        rb_base_tr, rb_base_oo,
        calc_metrics(run_dual_rebal(bench, stocks, sig_by_date, sector_map, daily_ranked, ts, te, "annual_trim", 0.05, slippage=args.stress_slippage)),
        calc_metrics(run_dual_rebal(bench, stocks, sig_by_date, sector_map, daily_ranked, os_, oe, "annual_trim", 0.05, slippage=args.stress_slippage)),
        rb_labels, rb_tr, rb_oo,
        calc_metrics(run_dual_rebal(bench, stocks, sig_by_date, sector_map, daily_ranked, ts, te, "cashflow_only", rb_band_map[rb_chosen], slippage=args.stress_slippage)),
        calc_metrics(run_dual_rebal(bench, stocks, sig_by_date, sector_map, daily_ranked, os_, oe, "cashflow_only", rb_band_map[rb_chosen], slippage=args.stress_slippage)),
        rb_chosen,
    )

    # TEST C: ML 22d Signal-Drought Audit
    ml_audit_df = run_ml22_drought_audit(sig, bench)

    stag_df = pd.DataFrame(stag_rows)
    rebal_df = pd.DataFrame(rebal_rows)
    sc_df = pd.DataFrame([stag_sc, rb_sc])

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_stag = ARTIFACTS_DIR / "step4g_staggered_entry_grid.csv"
    out_rb = ARTIFACTS_DIR / "step4g_cashflow_rebal_grid.csv"
    out_sc = ARTIFACTS_DIR / "step4g_upgrades_scorecard.csv"
    out_ml = ARTIFACTS_DIR / "step4g_ml22_drought_audit.csv"
    out_png = ARTIFACTS_DIR / "step4g_upgrades_chart.png"

    stag_df.to_csv(out_stag, index=False)
    rebal_df.to_csv(out_rb, index=False)
    sc_df.to_csv(out_sc, index=False)
    ml_audit_df.to_csv(out_ml, index=False)
    plot_all_three(stag_df, rebal_df, ml_audit_df, sc_df, out_png)

    print("\n=== TEST A: STAGGERED ENTRY CAP (MOM V4) ===")
    print(stag_df.to_string(index=False))
    print("\n=== TEST B: ZERO-TRIM CASH-FLOW REBALANCING (DUAL-SLEEVE) ===")
    print(rebal_df.to_string(index=False))
    print("\n=== 5-GATE SCORECARD (TESTS A & B) ===")
    print(sc_df.to_string(index=False))
    print("\n=== TEST C: ML 22d SIGNAL-DROUGHT AUDIT (2020–2026) ===")
    print(ml_audit_df.to_string(index=False))
    print(f"\nSaved: {out_stag}, {out_rb}, {out_sc}, {out_ml}, {out_png}")


if __name__ == "__main__":
    main()
