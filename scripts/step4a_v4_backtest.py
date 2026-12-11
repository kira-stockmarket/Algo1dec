"""
Step 4A — Final Dual-Sleeve V4 Backtest (50% ML 22d + 50% Mom V4 ScoreFade 45%)
with Annual 50/50 Self-Rebalancing & Complete Trade-by-Trade Ledger Export.

Outputs:
  - artifacts/step4a_v4_summary.csv
  - artifacts/step4a_v4_yearly.csv
  - artifacts/step4a_v4_trades.csv
  - artifacts/step4a_v4_rebalances.csv
  - artifacts/step4a_v4_equity_curve.csv
  - artifacts/step4a_v4_chart.png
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


def load_market_data(start_date: str) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], pd.DataFrame, dict[str, str]]:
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

    print(f"Loaded {len(stocks)} stocks across {n_days} trading days ({date_index[0].date()} -> {date_index[-1].date()}).")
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


def transfer_from_overweight(
    over_sleeve: str,
    over_cash: float,
    over_pos: dict[str, dict],
    under_cash: float,
    amount_needed: float,
    stocks: dict[str, dict[str, np.ndarray]],
    sector_map: dict[str, str],
    dates: pd.DatetimeIndex,
    i: int,
    slippage: float,
    dp_charge: float,
    trades_out: list[dict],
) -> tuple[float, float, float, int]:
    trimmed_cnt = 0
    cash_move = min(over_cash, amount_needed)
    over_cash -= cash_move
    under_cash += cash_move
    rem = amount_needed - cash_move
    trimmed_proceeds = 0.0

    if rem > 1000.0 and over_pos:
        pos_vals: dict[str, tuple[float, float]] = {}
        total_pos_val = 0.0
        for sym, pos in over_pos.items():
            px = stocks[sym]["open"][i]
            if np.isfinite(px) and px > 0 and pos["qty"] > 0:
                val = pos["qty"] * px
                pos_vals[sym] = (px, val)
                total_pos_val += val

        if total_pos_val > 0:
            trim_frac = min(1.0, rem / total_pos_val)
            for sym in list(over_pos.keys()):
                if sym not in pos_vals:
                    continue
                px, _ = pos_vals[sym]
                pos = over_pos[sym]
                sell_qty = min(pos["qty"], int(round(pos["qty"] * trim_frac)))
                if sell_qty <= 0:
                    continue

                orig_qty = pos["qty"]
                sell_notional = sell_qty * px
                sell_cost = calc_sell_cost(sell_notional, slippage, dp_charge)
                net_proceeds = max(0.0, sell_notional - sell_cost)
                under_cash += net_proceeds
                trimmed_proceeds += net_proceeds

                alloc_buy_cost = pos["buy_cost"] * (sell_qty / orig_qty)
                pos["buy_cost"] -= alloc_buy_cost
                pos["qty"] -= sell_qty
                trimmed_cnt += 1

                entry_notional = sell_qty * pos["entry_px"]
                cost_basis = entry_notional + alloc_buy_cost
                gross_pnl = sell_notional - entry_notional
                net_pnl = net_proceeds - cost_basis
                trades_out.append(
                    {
                        "sleeve": over_sleeve,
                        "symbol": sym,
                        "sector": sector_map.get(sym, "Unknown"),
                        "entry_date": str(dates[pos["entry_idx"]].date()),
                        "exit_date": str(dates[i].date()),
                        "hold_days": i - pos["entry_idx"],
                        "qty": sell_qty,
                        "entry_px": round(pos["entry_px"], 2),
                        "exit_px": round(px, 2),
                        "entry_score": round(pos.get("entry_score", np.nan), 4) if np.isfinite(pos.get("entry_score", np.nan)) else "",
                        "gross_pnl": round(gross_pnl, 2),
                        "total_cost": round(alloc_buy_cost + sell_cost, 2),
                        "net_pnl": round(net_pnl, 2),
                        "ret_net_pct": round((net_pnl / cost_basis) * 100.0, 2) if cost_basis > 0 else 0.0,
                        "exit_reason": "ANNUAL_REBAL_TRIM",
                    }
                )
                if pos["qty"] <= 0:
                    del over_pos[sym]

    return over_cash, under_cash, cash_move + trimmed_proceeds, trimmed_cnt


def run_v4_backtest(
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sig: pd.DataFrame,
    sector_map: dict[str, str],
    daily_ranked: list[list[tuple[float, str]]],
    initial_capital: float = 500_000.0,
    ml_max_slots: int = 6,
    mom_max_slots: int = 10,
    max_per_sector: int = 2,
    p_hit_min: float = 0.22,
    pred_mae_min: float = -0.095,
    ml_min_turnover_cr: float = 5.0,
    hard_stop_pct: float = 0.08,
    ml_target_pct: float = 0.20,
    ml_max_hold_days: int = 22,
    mom_score_fade_ratio: float = 0.45,
    mom_min_hold_days: int = 5,
    rebal_drift_band: float = 0.05,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
    cash_yield_pa: float = 0.06,
) -> dict:
    n_days = len(bench)
    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = pd.DatetimeIndex(bench["date"])
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0

    sig_filt = sig[
        (sig["p_hit"] >= p_hit_min)
        & (sig["ev_score"] > 0.0)
        & (sig["pred_mae"] >= pred_mae_min)
        & (sig["med_to_20_cr"].fillna(0.0) >= ml_min_turnover_cr)
    ].copy()
    sig_by_date: dict[pd.Timestamp, list[tuple[str, float]]] = {}
    for dt, grp in sig_filt.groupby("date"):
        grp_s = grp.sort_values(["ev_score", "p_hit"], ascending=[False, False])
        sig_by_date[pd.Timestamp(dt)] = list(zip(grp_s["symbol"].tolist(), grp_s["p_hit"].astype(float).tolist()))

    ml_cash = initial_capital / 2.0
    mom_cash = initial_capital / 2.0
    ml_pos: dict[str, dict] = {}
    mom_pos: dict[str, dict] = {}
    ml_pending_buys: list[tuple[str, float]] = []
    mom_pending_buys: list[tuple[str, float]] = []

    trades: list[dict] = []
    rebal_log: list[dict] = []

    ml_nav = np.zeros(n_days, dtype=float)
    mom_nav = np.zeros(n_days, dtype=float)
    comb_nav = np.zeros(n_days, dtype=float)
    cash_curve = np.zeros(n_days, dtype=float)
    ml_wt_curve = np.zeros(n_days, dtype=float)

    def close_position(sleeve: str, sym: str, pos: dict, fill_px: float, exit_idx: int, reason: str) -> float:
        sell_notional = pos["qty"] * fill_px
        sell_cost = calc_sell_cost(sell_notional, slippage, dp_charge)
        net_proceeds = sell_notional - sell_cost

        entry_notional = pos["qty"] * pos["entry_px"]
        cost_basis = entry_notional + pos["buy_cost"]
        gross_pnl = sell_notional - entry_notional
        net_pnl = net_proceeds - cost_basis
        trades.append(
            {
                "sleeve": sleeve,
                "symbol": sym,
                "sector": sector_map.get(sym, "Unknown"),
                "entry_date": str(dates[pos["entry_idx"]].date()),
                "exit_date": str(dates[exit_idx].date()),
                "hold_days": exit_idx - pos["entry_idx"],
                "qty": pos["qty"],
                "entry_px": round(pos["entry_px"], 2),
                "exit_px": round(fill_px, 2),
                "entry_score": round(pos.get("entry_score", np.nan), 4) if np.isfinite(pos.get("entry_score", np.nan)) else "",
                "gross_pnl": round(gross_pnl, 2),
                "total_cost": round(pos["buy_cost"] + sell_cost, 2),
                "net_pnl": round(net_pnl, 2),
                "ret_net_pct": round((net_pnl / cost_basis) * 100.0, 2) if cost_basis > 0 else 0.0,
                "exit_reason": reason,
            }
        )
        return net_proceeds

    for i in range(n_days):
        if i > 0:
            if ml_cash > 0:
                ml_cash *= 1.0 + daily_cash_rate
            if mom_cash > 0:
                mom_cash *= 1.0 + daily_cash_rate

        # 1A. Execute pending next-open EXITS first
        for sleeve, pos_dict in ((SLEEVE_ML, ml_pos), (SLEEVE_MOM, mom_pos)):
            for sym in list(pos_dict.keys()):
                pos = pos_dict[sym]
                if not pos["pending_exit"]:
                    continue
                o = stocks[sym]["open"][i]
                if not np.isfinite(o) or o <= 0:
                    continue
                proceeds = close_position(sleeve, sym, pos, o, i, pos["exit_reason"])
                if sleeve == SLEEVE_ML:
                    ml_cash += proceeds
                else:
                    mom_cash += proceeds
                del pos_dict[sym]

        # 1B. Annual 50/50 Self-Rebalance (1st trading day of each calendar year, >= 5% drift band)
        if i > 0 and dates[i].year != dates[i - 1].year:
            ml_eq_o = sleeve_open_equity(ml_cash, ml_pos, stocks, i)
            mom_eq_o = sleeve_open_equity(mom_cash, mom_pos, stocks, i)
            tot_eq_o = ml_eq_o + mom_eq_o
            if tot_eq_o > 0:
                ml_w = ml_eq_o / tot_eq_o
                if abs(ml_w - 0.50) >= rebal_drift_band:
                    target_eq = tot_eq_o / 2.0
                    if ml_eq_o > target_eq:
                        direction = f"{SLEEVE_ML} -> {SLEEVE_MOM}"
                        ml_cash, mom_cash, moved, tr_c = transfer_from_overweight(
                            SLEEVE_ML, ml_cash, ml_pos, mom_cash, ml_eq_o - target_eq,
                            stocks, sector_map, dates, i, slippage, dp_charge, trades,
                        )
                    else:
                        direction = f"{SLEEVE_MOM} -> {SLEEVE_ML}"
                        mom_cash, ml_cash, moved, tr_c = transfer_from_overweight(
                            SLEEVE_MOM, mom_cash, mom_pos, ml_cash, mom_eq_o - target_eq,
                            stocks, sector_map, dates, i, slippage, dp_charge, trades,
                        )
                    rebal_log.append(
                        {
                            "date": str(dates[i].date()),
                            "total_equity": round(tot_eq_o, 2),
                            "ml_wt_before_pct": round(ml_w * 100.0, 2),
                            "direction": direction,
                            "amount_moved": round(moved, 2),
                            "stock_trims": tr_c,
                        }
                    )

        # 2A. Execute pending next-open BUYS — ML 22d
        if ml_pending_buys:
            ml_eq = sleeve_open_equity(ml_cash, ml_pos, stocks, i)
            slot_budget = ml_eq / ml_max_slots
            for sym, sc_val in ml_pending_buys:
                if len(ml_pos) >= ml_max_slots or sym in ml_pos or sym not in stocks:
                    continue
                o = stocks[sym]["open"][i]
                if not np.isfinite(o) or o <= 0:
                    continue
                alloc = min(slot_budget, ml_cash * 0.995)
                qty = int(alloc // (o * (1.0 + 0.0012 + slippage)))
                if qty <= 0:
                    continue
                notional = qty * o
                buy_cost = calc_buy_cost(notional, slippage)
                if notional + buy_cost > ml_cash:
                    continue
                ml_cash -= notional + buy_cost
                ml_pos[sym] = {
                    "qty": qty,
                    "entry_px": o,
                    "entry_idx": i,
                    "buy_cost": buy_cost,
                    "entry_score": sc_val,
                    "stop_px": o * (1.0 - hard_stop_pct),
                    "target_px": o * (1.0 + ml_target_pct),
                    "pending_exit": False,
                    "exit_reason": "",
                }
            ml_pending_buys = []

        # 2B. Execute pending next-open BUYS — Mom V4
        if mom_pending_buys:
            mom_eq = sleeve_open_equity(mom_cash, mom_pos, stocks, i)
            slot_budget = mom_eq / mom_max_slots
            for sym, sc_val in mom_pending_buys:
                if len(mom_pos) >= mom_max_slots or sym in mom_pos or sym not in stocks:
                    continue
                o = stocks[sym]["open"][i]
                if not np.isfinite(o) or o <= 0:
                    continue
                alloc = min(slot_budget, mom_cash * 0.995)
                qty = int(alloc // (o * (1.0 + 0.0012 + slippage)))
                if qty <= 0:
                    continue
                notional = qty * o
                buy_cost = calc_buy_cost(notional, slippage)
                if notional + buy_cost > mom_cash:
                    continue
                mom_cash -= notional + buy_cost
                mom_pos[sym] = {
                    "qty": qty,
                    "entry_px": o,
                    "entry_idx": i,
                    "buy_cost": buy_cost,
                    "entry_score": sc_val,
                    "stop_px": o * (1.0 - hard_stop_pct),
                    "pending_exit": False,
                    "exit_reason": "",
                }
            mom_pending_buys = []

        # 3A. Intraday SL/Target & EOD Day-22 Exit — ML 22d
        for sym in list(ml_pos.keys()):
            pos = ml_pos[sym]
            s = stocks[sym]
            o, h, l, c = s["open"][i], s["high"][i], s["low"][i], s["close"][i]
            if not np.isfinite(c):
                continue

            if np.isfinite(l) and l <= pos["stop_px"]:
                fill_px = min(o, pos["stop_px"]) if np.isfinite(o) else pos["stop_px"]
                rsn = "STOP_GAP" if (np.isfinite(o) and o <= pos["stop_px"]) else "HARD_SL"
                ml_cash += close_position(SLEEVE_ML, sym, pos, fill_px, i, rsn)
                del ml_pos[sym]
                continue

            if np.isfinite(h) and h >= pos["target_px"]:
                fill_px = max(o, pos["target_px"]) if np.isfinite(o) else pos["target_px"]
                rsn = "TARGET_GAP" if (np.isfinite(o) and o >= pos["target_px"]) else "TARGET_20"
                ml_cash += close_position(SLEEVE_ML, sym, pos, fill_px, i, rsn)
                del ml_pos[sym]
                continue

            if (i - pos["entry_idx"]) >= ml_max_hold_days:
                pos["pending_exit"] = True
                pos["exit_reason"] = "TIME_22D"

        # 3B. Intraday SL & EOD 50 DMA Exit — Mom V4
        for sym in list(mom_pos.keys()):
            pos = mom_pos[sym]
            s = stocks[sym]
            o, l, c = s["open"][i], s["low"][i], s["close"][i]
            if not np.isfinite(c):
                continue

            if np.isfinite(l) and l <= pos["stop_px"]:
                fill_px = min(o, pos["stop_px"]) if np.isfinite(o) else pos["stop_px"]
                rsn = "STOP_GAP" if (np.isfinite(o) and o <= pos["stop_px"]) else "HARD_SL"
                mom_cash += close_position(SLEEVE_MOM, sym, pos, fill_px, i, rsn)
                del mom_pos[sym]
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

        # 4. EOD Relative ScoreFade 45% Exit — Mom V4 (after >= 5 trading days held)
        ranked_today = daily_ranked[i]
        top_repl_score = 0.0
        for sc, cand_sym in ranked_today:
            if cand_sym not in mom_pos:
                top_repl_score = sc
                break

        for sym, pos in mom_pos.items():
            if pos["pending_exit"] or (i - pos["entry_idx"]) < mom_min_hold_days:
                continue
            cur_score = stocks[sym]["mom_score"][i]
            if (not np.isfinite(cur_score)) or (cur_score <= 0.0) or (
                top_repl_score > 0.0 and cur_score < mom_score_fade_ratio * top_repl_score
            ):
                pos["pending_exit"] = True
                pos["exit_reason"] = "SCORE_FADE_45"

        # 5. Mark-to-market EOD NAV
        ml_eod = ml_cash + sum(
            pos["qty"] * (stocks[sym]["close"][i] if np.isfinite(stocks[sym]["close"][i]) else pos["entry_px"])
            for sym, pos in ml_pos.items()
        )
        mom_eod = mom_cash + sum(
            pos["qty"] * (stocks[sym]["close"][i] if np.isfinite(stocks[sym]["close"][i]) else pos["entry_px"])
            for sym, pos in mom_pos.items()
        )
        ml_nav[i] = ml_eod
        mom_nav[i] = mom_eod
        comb_nav[i] = ml_eod + mom_eod
        cash_curve[i] = ml_cash + mom_cash
        ml_wt_curve[i] = (ml_eod / comb_nav[i]) if comb_nav[i] > 0 else 0.5

        # 6. EOD Entry / Swap Replacement Scans (only when Nifty > 50 DMA)
        if i == n_days - 1 or not nifty_ok[i]:
            continue

        ml_staying = {sym for sym, p in ml_pos.items() if not p["pending_exit"]}
        ml_open = ml_max_slots - len(ml_staying)
        if ml_open > 0:
            sec_counts: dict[str, int] = {}
            for sym in ml_staying:
                sec = sector_map.get(sym, "Unknown")
                if sec != "Unknown":
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
            chosen_ml: list[tuple[str, float]] = []
            for sym, p_val in sig_by_date.get(dates[i], []):
                if sym in ml_pos or sym not in stocks:
                    continue
                sec = sector_map.get(sym, "Unknown")
                if sec != "Unknown" and sec_counts.get(sec, 0) >= max_per_sector:
                    continue
                chosen_ml.append((sym, p_val))
                if sec != "Unknown":
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
                if len(chosen_ml) >= ml_open:
                    break
            ml_pending_buys = chosen_ml

        mom_staying = {sym for sym, p in mom_pos.items() if not p["pending_exit"]}
        mom_open = mom_max_slots - len(mom_staying)
        if mom_open > 0:
            sec_counts = {}
            for sym in mom_staying:
                sec = sector_map.get(sym, "Unknown")
                if sec != "Unknown":
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
            chosen_mom: list[tuple[str, float]] = []
            for sc_val, sym in ranked_today:
                if sym in mom_pos:
                    continue
                sec = sector_map.get(sym, "Unknown")
                if sec != "Unknown" and sec_counts.get(sec, 0) >= max_per_sector:
                    continue
                chosen_mom.append((sym, sc_val))
                if sec != "Unknown":
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
                if len(chosen_mom) >= mom_open:
                    break
            mom_pending_buys = chosen_mom

    eq_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "combined_nav": np.round(comb_nav, 2),
            "ml_nav": np.round(ml_nav, 2),
            "mom_nav": np.round(mom_nav, 2),
            "total_cash": np.round(cash_curve, 2),
            "ml_weight_pct": np.round(ml_wt_curve * 100.0, 2),
        }
    )

    return {
        "comb_nav": pd.Series(comb_nav, index=dates, name="V4_Dual_AnnualRebal"),
        "ml_nav": pd.Series(ml_nav, index=dates, name=SLEEVE_ML),
        "mom_nav": pd.Series(mom_nav, index=dates, name=SLEEVE_MOM),
        "ml_weight": pd.Series(ml_wt_curve, index=dates, name="ML_Weight"),
        "equity_df": eq_df,
        "trades_df": pd.DataFrame(trades),
        "rebal_df": pd.DataFrame(rebal_log),
    }


def subperiod_cagr(nav: pd.Series, start: str) -> float:
    sub = nav[nav.index >= pd.Timestamp(start)]
    if len(sub) < 20:
        return np.nan
    yrs = max((sub.index[-1] - sub.index[0]).days / 365.25, 1e-6)
    return round(((sub.iloc[-1] / sub.iloc[0]) ** (1.0 / yrs) - 1.0) * 100.0, 2)


def subperiod_maxdd(nav: pd.Series, start: str) -> float:
    sub = nav[nav.index >= pd.Timestamp(start)]
    if len(sub) < 20:
        return np.nan
    return round(float((sub / sub.cummax() - 1.0).min()) * 100.0, 2)


def summarize_nav(name: str, nav: pd.Series, trades_df: pd.DataFrame | None = None) -> dict:
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1.0 / years) - 1.0
    rets = nav.pct_change().fillna(0.0)
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 0 else 0.0
    dd = nav / nav.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    n_trades = 0
    win_rate = np.nan
    avg_win = np.nan
    avg_loss = np.nan
    avg_hold = np.nan
    if trades_df is not None and not trades_df.empty:
        tr = trades_df[trades_df["exit_reason"] != "ANNUAL_REBAL_TRIM"]
        n_trades = len(tr)
        if n_trades > 0:
            wins = tr[tr["net_pnl"] > 0]["ret_net_pct"]
            losses = tr[tr["net_pnl"] <= 0]["ret_net_pct"]
            win_rate = round(len(wins) / n_trades * 100.0, 1)
            avg_win = round(float(wins.mean()), 2) if len(wins) else 0.0
            avg_loss = round(float(losses.mean()), 2) if len(losses) else 0.0
            avg_hold = round(float(tr["hold_days"].mean()), 1)

    return {
        "portfolio": name,
        "start_lakhs": round(float(nav.iloc[0]) / 1e5, 2),
        "final_lakhs": round(float(nav.iloc[-1]) / 1e5, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "oos_cagr_25_26": subperiod_cagr(nav, "2025-04-01"),
        "oos_dd_25_26": subperiod_maxdd(nav, "2025-04-01"),
        "trades": n_trades if trades_df is not None else "",
        "win_rate_pct": win_rate if trades_df is not None else "",
        "avg_win_pct": avg_win if trades_df is not None else "",
        "avg_loss_pct": avg_loss if trades_df is not None else "",
        "avg_hold_days": avg_hold if trades_df is not None else "",
    }


def calendar_returns_table(series_map: dict[str, pd.Series]) -> pd.DataFrame:
    df = pd.DataFrame(series_map)
    rows = []
    for yr in sorted(df.index.year.unique()):
        sub = df[df.index.year == yr]
        prev = df[df.index.year < yr]
        row = {"year": yr}
        for col in df.columns:
            start_val = prev[col].iloc[-1] if len(prev) > 0 else sub[col].iloc[0]
            end_val = sub[col].iloc[-1]
            row[col] = round((end_val / start_val - 1.0) * 100.0, 1)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_v4_chart(res: dict, nifty_nav: pd.Series, yearly_df: pd.DataFrame, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(4, 1, figsize=(14, 14), gridspec_kw={"height_ratios": [2.2, 1.0, 0.9, 1.1]})

    comb = res["comb_nav"]
    dd_comb = (comb / comb.cummax() - 1.0) * 100.0
    dd_nif = (nifty_nav / nifty_nav.cummax() - 1.0) * 100.0

    ax1 = axes[0]
    ax1.plot(comb.index, comb / 1e5, label=f"V4 Dual (50/50 Annual Rebal) -> ₹{comb.iloc[-1]/1e5:.1f}L", color="#00e676", linewidth=2.4)
    ax1.plot(nifty_nav.index, nifty_nav / 1e5, label=f"Nifty 50 -> ₹{nifty_nav.iloc[-1]/1e5:.1f}L", color="#888888", linestyle="--", linewidth=1.3)
    if not res["rebal_df"].empty:
        for d_str in res["rebal_df"]["date"]:
            ax1.axvline(pd.Timestamp(d_str), color="#ffd54f", linestyle=":", linewidth=0.9, alpha=0.65)
    ax1.axvspan(pd.Timestamp("2025-04-01"), comb.index[-1], color="#ff5252", alpha=0.08, label="OOS Holdout (Apr 2025+)")
    ax1.set_yscale("log")
    ax1.set_ylabel("Portfolio Value (₹ Lakhs, Log)")
    ax1.set_title("Dual-Sleeve V4 Final (50% ML 22d + 50% Mom V4 ScoreFade 45% | Annual 50/50 Rebalance)")
    ax1.grid(alpha=0.2)
    ax1.legend(loc="upper left", fontsize=9)

    ax2 = axes[1]
    ax2.fill_between(dd_comb.index, dd_comb, 0, color="#00e676", alpha=0.22)
    ax2.plot(dd_comb.index, dd_comb, label=f"V4 Dual DD (Max {dd_comb.min():.1f}%)", color="#00e676", linewidth=1.6)
    ax2.plot(dd_nif.index, dd_nif, label=f"Nifty 50 DD (Max {dd_nif.min():.1f}%)", color="#888888", linestyle="--", linewidth=1.0)
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(alpha=0.2)
    ax2.legend(loc="lower left", fontsize=8.5)

    ax3 = axes[2]
    wt = res["ml_weight"] * 100.0
    ax3.plot(wt.index, wt, color="#29b6f6", linewidth=1.5, label="ML 22d Weight (%)")
    ax3.axhline(50.0, color="#ffffff", linestyle=":", linewidth=1.0, alpha=0.6)
    ax3.axhspan(45.0, 55.0, color="#ffd54f", alpha=0.08, label="45%–55% Drift Band")
    ax3.set_ylabel("ML Wt (%)")
    ax3.set_ylim(25, 75)
    ax3.grid(alpha=0.2)
    ax3.legend(loc="upper left", ncol=2, fontsize=8.5)

    ax4 = axes[3]
    x = np.arange(len(yearly_df))
    w = 0.35
    ax4.bar(x - w / 2, yearly_df["V4_Dual_AnnualRebal"], width=w, label="V4 Dual (Annual Rebal)", color="#00e676")
    ax4.bar(x + w / 2, yearly_df["Nifty_50"], width=w, label="Nifty 50", color="#757575")
    ax4.axhline(0, color="#ffffff", linewidth=0.8, alpha=0.5)
    ax4.set_xticks(x)
    ax4.set_xticklabels(yearly_df["year"].astype(str), fontsize=9)
    ax4.set_ylabel("Return (%)")
    ax4.grid(axis="y", alpha=0.2)
    ax4.legend(loc="upper left", ncol=2, fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4A: Final Dual-Sleeve V4 Backtest w/ Annual Rebalance & Trade Sheet.")
    parser.add_argument("--start-date", default="2020-01-01", help="Backtest start date (YYYY-MM-DD)")
    parser.add_argument("--capital", type=float, default=500_000.0, help="Initial capital in INR (split 50/50)")
    parser.add_argument("--cash-yield", type=float, default=0.06, help="Annual liquid ETF yield on idle cash")
    parser.add_argument("--slippage", type=float, default=0.0015, help="One-way slippage fraction (default 0.0015 = 15 bps)")
    args = parser.parse_args()

    bench, stocks, sig, sector_map = load_market_data(args.start_date)
    daily_ranked = precompute_daily_rankings(len(bench), stocks)
    nifty_nav = pd.Series(
        (bench["close"].to_numpy() / bench["close"].iloc[0]) * args.capital,
        index=pd.DatetimeIndex(bench["date"]),
        name="Nifty_50",
    )

    res = run_v4_backtest(
        bench=bench,
        stocks=stocks,
        sig=sig,
        sector_map=sector_map,
        daily_ranked=daily_ranked,
        initial_capital=args.capital,
        cash_yield_pa=args.cash_yield,
        slippage=args.slippage,
    )

    trades_df = res["trades_df"]
    ml_tr = trades_df[trades_df["sleeve"] == SLEEVE_ML] if not trades_df.empty else trades_df
    mom_tr = trades_df[trades_df["sleeve"] == SLEEVE_MOM] if not trades_df.empty else trades_df

    summary_df = pd.DataFrame(
        [
            summarize_nav("V4_Dual_AnnualRebal", res["comb_nav"], trades_df),
            summarize_nav("ML_22d (Sleeve A)", res["ml_nav"], ml_tr),
            summarize_nav("Mom_V4_SF45 (Sleeve B)", res["mom_nav"], mom_tr),
            summarize_nav("Nifty_50", nifty_nav, None),
        ]
    )
    yearly_df = calendar_returns_table({"V4_Dual_AnnualRebal": res["comb_nav"], "Nifty_50": nifty_nav})

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_summary = ARTIFACTS_DIR / "step4a_v4_summary.csv"
    out_yearly = ARTIFACTS_DIR / "step4a_v4_yearly.csv"
    out_trades = ARTIFACTS_DIR / "step4a_v4_trades.csv"
    out_rebal = ARTIFACTS_DIR / "step4a_v4_rebalances.csv"
    out_eq = ARTIFACTS_DIR / "step4a_v4_equity_curve.csv"
    out_png = ARTIFACTS_DIR / "step4a_v4_chart.png"

    summary_df.to_csv(out_summary, index=False)
    yearly_df.to_csv(out_yearly, index=False)
    trades_df.to_csv(out_trades, index=False)
    res["rebal_df"].to_csv(out_rebal, index=False)
    res["equity_df"].to_csv(out_eq, index=False)
    plot_v4_chart(res, nifty_nav, yearly_df, out_png)

    print("\n=== STEP 4A: FINAL DUAL-SLEEVE V4 (ANNUAL REBALANCE) SUMMARY ===")
    print(summary_df.to_string(index=False))
    print("\n=== CALENDAR YEAR RETURNS (%) ===")
    print(yearly_df.to_string(index=False))
    if not res["rebal_df"].empty:
        print("\n=== ANNUAL REBALANCE EVENTS ===")
        print(res["rebal_df"].to_string(index=False))
    print(f"\nExported {len(trades_df)} trade rows to {out_trades}")
    print(f"Saved: {out_summary}, {out_yearly}, {out_trades}, {out_rebal}, {out_eq}, {out_png}")


if __name__ == "__main__":
    main()
