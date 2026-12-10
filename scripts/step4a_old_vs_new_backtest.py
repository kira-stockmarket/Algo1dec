"""
Step 4a — Self-Rebalancing Dual-Sleeve Backtest (Old V4 vs. New V4 ScoreFade 45%)

Tests realistic 50/50 rebalancing between ML 22d and Mom V4 (ScoreFade 45%):
  - Old_V4_NoRebal             : Baseline 50/50 (no rebalancing)
  - New_V4_SF45_NoRebal        : ScoreFade 45% (no rebalancing)
  - New_V4_SF45_AnnualRebal    : ScoreFade 45% + Annual 50/50 rebalance (Jan)
  - New_V4_SF45_SemiAnnualRebal: ScoreFade 45% + Half-yearly 50/50 rebalance (Jan & Jul)
  - New_V4_SF45_QuarterlyRebal : ScoreFade 45% + Quarterly 50/50 rebalance (Jan, Apr, Jul, Oct)

Outputs:
  - artifacts/step4a_old_vs_new_summary.csv
  - artifacts/step4a_old_vs_new_yearly.csv
  - artifacts/step4a_old_vs_new_chart.png
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
SIGNALS_PARQUET = Path("data/signals/daily_signals.parquet")
ARTIFACTS_DIR = Path("artifacts")


@dataclass(frozen=True)
class DualConfig:
    name: str
    score_fade_ratio: float | None = 0.45
    rebal_freq: str = "none"  # "none", "annual", "semiannual", "quarterly"
    drift_band: float = 0.05  # Only rebalance if weight drifts >= 5% from 50/50


CONFIGS: list[DualConfig] = [
    DualConfig("Old_V4_NoRebal", score_fade_ratio=None, rebal_freq="none"),
    DualConfig("New_V4_SF45_NoRebal", score_fade_ratio=0.45, rebal_freq="none"),
    DualConfig("New_V4_SF45_AnnualRebal", score_fade_ratio=0.45, rebal_freq="annual"),
    DualConfig("New_V4_SF45_SemiAnnualRebal", score_fade_ratio=0.45, rebal_freq="semiannual"),
    DualConfig("New_V4_SF45_QuarterlyRebal", score_fade_ratio=0.45, rebal_freq="quarterly"),
]


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def load_signals() -> tuple[pd.DataFrame, dict[str, str]]:
    if not SIGNALS_PARQUET.exists():
        raise FileNotFoundError(f"Missing {SIGNALS_PARQUET}")
    sig = pd.read_parquet(SIGNALS_PARQUET)
    cols_lower = {c.lower(): c for c in sig.columns}

    date_col = cols_lower["date"]
    sym_col = cols_lower["symbol"]
    p_col = next(cols_lower[k] for k in ("p_hit", "prob", "pred_prob", "probability") if k in cols_lower)
    mae_col = next((cols_lower[k] for k in ("pred_mae", "mae", "expected_mae") if k in cols_lower), None)
    sec_col = cols_lower.get("sector")

    keep = [date_col, sym_col, p_col]
    rename = {date_col: "date", sym_col: "symbol", p_col: "p_hit"}
    if mae_col:
        keep.append(mae_col)
        rename[mae_col] = "pred_mae"
    if sec_col:
        keep.append(sec_col)
        rename[sec_col] = "sector"

    sig = sig[keep].rename(columns=rename)
    sig = normalize_dates(sig)
    if "pred_mae" not in sig.columns:
        sig["pred_mae"] = 0.0
    if "sector" not in sig.columns:
        sig["sector"] = "Unknown"

    sector_map = sig.drop_duplicates("symbol", keep="last").set_index("symbol")["sector"].to_dict()
    sig = sig.sort_values(["date", "p_hit"], ascending=[True, False]).reset_index(drop=True)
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


def is_rebalance_day(dates: pd.DatetimeIndex, i: int, freq: str) -> bool:
    if freq == "none" or i == 0:
        return False
    prev_d, cur_d = dates[i - 1], dates[i]
    if freq == "annual":
        return cur_d.year != prev_d.year
    if freq == "semiannual":
        return (cur_d.year != prev_d.year) or (prev_d.month < 7 <= cur_d.month)
    if freq == "quarterly":
        return ((cur_d.month - 1) // 3 != (prev_d.month - 1) // 3) or (cur_d.year != prev_d.year)
    return False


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
    over_cash: float,
    over_pos: dict[str, dict],
    under_cash: float,
    amount_needed: float,
    stocks: dict[str, dict[str, np.ndarray]],
    i: int,
    cost_mult_sell: float,
) -> tuple[float, float, int]:
    trimmed_cnt = 0
    cash_move = min(over_cash, amount_needed)
    over_cash -= cash_move
    under_cash += cash_move
    rem = amount_needed - cash_move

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
            trim_frac = min(1.0, rem / (total_pos_val * cost_mult_sell))
            for sym in list(over_pos.keys()):
                if sym not in pos_vals:
                    continue
                px, _ = pos_vals[sym]
                pos = over_pos[sym]
                sell_qty = min(pos["qty"], int(round(pos["qty"] * trim_frac)))
                if sell_qty <= 0:
                    continue
                under_cash += sell_qty * px * cost_mult_sell
                pos["qty"] -= sell_qty
                trimmed_cnt += 1
                if pos["qty"] <= 0:
                    del over_pos[sym]

    return over_cash, under_cash, trimmed_cnt


def run_dual_sleeve(
    cfg: DualConfig,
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
    hard_stop_pct: float = 0.08,
    ml_target_pct: float = 0.20,
    ml_max_hold_days: int = 22,
    mom_min_hold_days: int = 5,
    cost_bps_per_side: float = 15.0,
    cash_yield_pa: float = 0.06,
) -> dict:
    n_days = len(bench)
    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = pd.DatetimeIndex(bench["date"])

    cost_mult_buy = 1.0 + cost_bps_per_side / 10_000.0
    cost_mult_sell = 1.0 - cost_bps_per_side / 10_000.0
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0

    sig_filt = sig[(sig["p_hit"] >= p_hit_min) & (sig["pred_mae"] >= pred_mae_min)].copy()
    sig_by_date: dict[pd.Timestamp, list[str]] = {}
    for dt, grp in sig_filt.groupby("date"):
        sig_by_date[pd.Timestamp(dt)] = grp.sort_values("p_hit", ascending=False)["symbol"].tolist()

    ml_cash = initial_capital / 2.0
    mom_cash = initial_capital / 2.0
    ml_pos: dict[str, dict] = {}
    mom_pos: dict[str, dict] = {}
    ml_pending_buys: list[str] = []
    mom_pending_buys: list[str] = []

    ml_trades: list[dict] = []
    mom_trades: list[dict] = []
    rebal_events = 0
    rebal_stock_trims = 0

    ml_nav = np.zeros(n_days, dtype=float)
    mom_nav = np.zeros(n_days, dtype=float)
    comb_nav = np.zeros(n_days, dtype=float)
    ml_wt_curve = np.zeros(n_days, dtype=float)

    for i in range(n_days):
        # 0. Daily Liquid ETF yield on idle cash
        if i > 0:
            if ml_cash > 0:
                ml_cash *= 1.0 + daily_cash_rate
            if mom_cash > 0:
                mom_cash *= 1.0 + daily_cash_rate

        # 1. Execute pending next-day open EXITS for both sleeves
        for pos_dict, tr_list, is_ml in ((ml_pos, ml_trades, True), (mom_pos, mom_trades, False)):
            for sym in list(pos_dict.keys()):
                pos = pos_dict[sym]
                if not pos["pending_exit"]:
                    continue
                o = stocks[sym]["open"][i]
                if not np.isfinite(o) or o <= 0:
                    continue
                proceeds = pos["qty"] * o * cost_mult_sell
                if is_ml:
                    ml_cash += proceeds
                else:
                    mom_cash += proceeds
                ret_net = (o * cost_mult_sell) / (pos["entry_px"] * cost_mult_buy) - 1.0
                tr_list.append(
                    {
                        "symbol": sym,
                        "entry_date": dates[pos["entry_idx"]],
                        "exit_date": dates[i],
                        "hold_days": i - pos["entry_idx"],
                        "ret_net": ret_net,
                        "reason": pos["exit_reason"],
                    }
                )
                del pos_dict[sym]

        # 1b. Scheduled Self-Rebalance (50/50 with 5% drift band, cash-first then pro-rata trim)
        if is_rebalance_day(dates, i, cfg.rebal_freq):
            ml_eq_o = sleeve_open_equity(ml_cash, ml_pos, stocks, i)
            mom_eq_o = sleeve_open_equity(mom_cash, mom_pos, stocks, i)
            tot_eq_o = ml_eq_o + mom_eq_o
            if tot_eq_o > 0 and abs((ml_eq_o / tot_eq_o) - 0.50) >= cfg.drift_band:
                target_eq = tot_eq_o / 2.0
                rebal_events += 1
                if ml_eq_o > target_eq:
                    ml_cash, mom_cash, tr_c = transfer_from_overweight(
                        ml_cash, ml_pos, mom_cash, ml_eq_o - target_eq, stocks, i, cost_mult_sell
                    )
                    rebal_stock_trims += tr_c
                else:
                    mom_cash, ml_cash, tr_c = transfer_from_overweight(
                        mom_cash, mom_pos, ml_cash, mom_eq_o - target_eq, stocks, i, cost_mult_sell
                    )
                    rebal_stock_trims += tr_c

        # 2a. Execute pending next-day open BUYS — ML 22d
        if ml_pending_buys:
            ml_eq = sleeve_open_equity(ml_cash, ml_pos, stocks, i)
            slot_budget = ml_eq / ml_max_slots
            for sym in ml_pending_buys:
                if len(ml_pos) >= ml_max_slots or sym in ml_pos or sym not in stocks:
                    continue
                o = stocks[sym]["open"][i]
                if not np.isfinite(o) or o <= 0:
                    continue
                alloc = min(slot_budget, ml_cash)
                qty = int(alloc // (o * cost_mult_buy))
                if qty <= 0:
                    continue
                ml_cash -= qty * o * cost_mult_buy
                ml_pos[sym] = {
                    "qty": qty,
                    "entry_px": o,
                    "entry_idx": i,
                    "stop_px": o * (1.0 - hard_stop_pct),
                    "target_px": o * (1.0 + ml_target_pct),
                    "pending_exit": False,
                    "exit_reason": "",
                }
            ml_pending_buys = []

        # 2b. Execute pending next-day open BUYS — Mom V4
        if mom_pending_buys:
            mom_eq = sleeve_open_equity(mom_cash, mom_pos, stocks, i)
            slot_budget = mom_eq / mom_max_slots
            for sym in mom_pending_buys:
                if len(mom_pos) >= mom_max_slots or sym in mom_pos or sym not in stocks:
                    continue
                o = stocks[sym]["open"][i]
                if not np.isfinite(o) or o <= 0:
                    continue
                alloc = min(slot_budget, mom_cash)
                qty = int(alloc // (o * cost_mult_buy))
                if qty <= 0:
                    continue
                mom_cash -= qty * o * cost_mult_buy
                mom_pos[sym] = {
                    "qty": qty,
                    "entry_px": o,
                    "entry_idx": i,
                    "stop_px": o * (1.0 - hard_stop_pct),
                    "pending_exit": False,
                    "exit_reason": "",
                }
            mom_pending_buys = []

        # 3a. Intraday SL/Target & EOD Day-22 Exit — ML 22d
        for sym in list(ml_pos.keys()):
            pos = ml_pos[sym]
            s = stocks[sym]
            o, h, l, c = s["open"][i], s["high"][i], s["low"][i], s["close"][i]
            if not np.isfinite(c):
                continue

            if np.isfinite(l) and l <= pos["stop_px"]:
                fill_px = min(o, pos["stop_px"]) if np.isfinite(o) else pos["stop_px"]
                ml_cash += pos["qty"] * fill_px * cost_mult_sell
                ret_net = (fill_px * cost_mult_sell) / (pos["entry_px"] * cost_mult_buy) - 1.0
                ml_trades.append(
                    {
                        "symbol": sym,
                        "entry_date": dates[pos["entry_idx"]],
                        "exit_date": dates[i],
                        "hold_days": i - pos["entry_idx"],
                        "ret_net": ret_net,
                        "reason": "HARD_SL",
                    }
                )
                del ml_pos[sym]
                continue

            if np.isfinite(h) and h >= pos["target_px"]:
                fill_px = max(o, pos["target_px"]) if np.isfinite(o) else pos["target_px"]
                ml_cash += pos["qty"] * fill_px * cost_mult_sell
                ret_net = (fill_px * cost_mult_sell) / (pos["entry_px"] * cost_mult_buy) - 1.0
                ml_trades.append(
                    {
                        "symbol": sym,
                        "entry_date": dates[pos["entry_idx"]],
                        "exit_date": dates[i],
                        "hold_days": i - pos["entry_idx"],
                        "ret_net": ret_net,
                        "reason": "TARGET_20",
                    }
                )
                del ml_pos[sym]
                continue

            if (i - pos["entry_idx"]) >= ml_max_hold_days:
                pos["pending_exit"] = True
                pos["exit_reason"] = "TIME_22D"

        # 3b. Intraday SL & EOD 50 DMA Exit — Mom V4
        for sym in list(mom_pos.keys()):
            pos = mom_pos[sym]
            s = stocks[sym]
            o, l, c = s["open"][i], s["low"][i], s["close"][i]
            if not np.isfinite(c):
                continue

            if np.isfinite(l) and l <= pos["stop_px"]:
                fill_px = min(o, pos["stop_px"]) if np.isfinite(o) else pos["stop_px"]
                mom_cash += pos["qty"] * fill_px * cost_mult_sell
                ret_net = (fill_px * cost_mult_sell) / (pos["entry_px"] * cost_mult_buy) - 1.0
                mom_trades.append(
                    {
                        "symbol": sym,
                        "entry_date": dates[pos["entry_idx"]],
                        "exit_date": dates[i],
                        "hold_days": i - pos["entry_idx"],
                        "ret_net": ret_net,
                        "reason": "HARD_SL",
                    }
                )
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

        # 4. EOD ScoreFade Exit — Mom V4
        ranked_today = daily_ranked[i]
        if cfg.score_fade_ratio is not None:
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
                    top_repl_score > 0.0 and cur_score < cfg.score_fade_ratio * top_repl_score
                ):
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "SCORE_FADE_45"

        # 5. Mark-to-market NAV at EOD
        ml_eod = ml_cash
        for sym, pos in ml_pos.items():
            c = stocks[sym]["close"][i]
            ml_eod += pos["qty"] * (c if np.isfinite(c) else pos["entry_px"])

        mom_eod = mom_cash
        for sym, pos in mom_pos.items():
            c = stocks[sym]["close"][i]
            mom_eod += pos["qty"] * (c if np.isfinite(c) else pos["entry_px"])

        ml_nav[i] = ml_eod
        mom_nav[i] = mom_eod
        comb_nav[i] = ml_eod + mom_eod
        ml_wt_curve[i] = ml_eod / comb_nav[i] if comb_nav[i] > 0 else 0.5

        # 6. EOD Entry Scans (only when Nifty > 50 DMA)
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
            chosen: list[str] = []
            for sym in sig_by_date.get(dates[i], []):
                if sym in ml_pos or sym not in stocks:
                    continue
                sec = sector_map.get(sym, "Unknown")
                if sec != "Unknown" and sec_counts.get(sec, 0) >= max_per_sector:
                    continue
                chosen.append(sym)
                if sec != "Unknown":
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
                if len(chosen) >= ml_open:
                    break
            ml_pending_buys = chosen

        mom_staying = {sym for sym, p in mom_pos.items() if not p["pending_exit"]}
        mom_open = mom_max_slots - len(mom_staying)
        if mom_open > 0:
            sec_counts = {}
            for sym in mom_staying:
                sec = sector_map.get(sym, "Unknown")
                if sec != "Unknown":
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
            chosen = []
            for _, sym in ranked_today:
                if sym in mom_pos:
                    continue
                sec = sector_map.get(sym, "Unknown")
                if sec != "Unknown" and sec_counts.get(sec, 0) >= max_per_sector:
                    continue
                chosen.append(sym)
                if sec != "Unknown":
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
                if len(chosen) >= mom_open:
                    break
            mom_pending_buys = chosen

    return {
        "name": cfg.name,
        "comb_nav": pd.Series(comb_nav, index=dates, name=cfg.name),
        "ml_nav": pd.Series(ml_nav, index=dates, name=f"{cfg.name}_ML"),
        "mom_nav": pd.Series(mom_nav, index=dates, name=f"{cfg.name}_Mom"),
        "ml_weight": pd.Series(ml_wt_curve, index=dates, name=f"{cfg.name}_ML_Wt"),
        "trades": ml_trades + mom_trades,
        "rebal_events": rebal_events,
        "rebal_stock_trims": rebal_stock_trims,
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


def summarize(res: dict) -> dict:
    nav = res["comb_nav"]
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1.0 / years) - 1.0
    rets = nav.pct_change().fillna(0.0)
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 0 else 0.0
    dd = nav / nav.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    trades = res["trades"]
    n_trades = len(trades)
    win_rate = round(float((pd.DataFrame(trades)["ret_net"] > 0).mean()) * 100.0, 1) if n_trades else np.nan
    end_ml_wt = round(float(res["ml_weight"].iloc[-1]) * 100.0, 1)

    return {
        "portfolio": res["name"],
        "final_lakhs": round(float(nav.iloc[-1]) / 1e5, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "oos_cagr_25_26": subperiod_cagr(nav, "2025-04-01"),
        "oos_dd_25_26": subperiod_maxdd(nav, "2025-04-01"),
        "rebal_events": res["rebal_events"],
        "stock_trims": res["rebal_stock_trims"],
        "end_ml_wt_pct": end_ml_wt,
        "trades": n_trades,
        "win_rate_pct": win_rate,
    }


def calendar_returns_table(series_map: dict[str, pd.Series]) -> pd.DataFrame:
    df = pd.DataFrame(series_map)
    years = sorted(df.index.year.unique())
    rows = []
    for yr in years:
        sub = df[df.index.year == yr]
        prev = df[df.index.year < yr]
        row = {"year": yr}
        for col in df.columns:
            start_val = prev[col].iloc[-1] if len(prev) > 0 else sub[col].iloc[0]
            end_val = sub[col].iloc[-1]
            row[col] = round((end_val / start_val - 1.0) * 100.0, 1)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_comparison(results: dict[str, dict], nifty_nav: pd.Series, yearly_df: pd.DataFrame, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), gridspec_kw={"height_ratios": [2.2, 1.0, 1.1]})

    colors = {
        "Old_V4_NoRebal": "#ffd54f",
        "New_V4_SF45_NoRebal": "#29b6f6",
        "New_V4_SF45_AnnualRebal": "#00e676",
        "New_V4_SF45_SemiAnnualRebal": "#ab47bc",
        "New_V4_SF45_QuarterlyRebal": "#ff7043",
    }

    ax1 = axes[0]
    for name, res in results.items():
        nav = res["comb_nav"]
        lw = 2.4 if name in ("New_V4_SF45_AnnualRebal", "New_V4_SF45_NoRebal", "Old_V4_NoRebal") else 1.5
        ax1.plot(nav.index, nav / 1e5, label=f"{name} -> ₹{nav.iloc[-1]/1e5:.1f}L", color=colors[name], linewidth=lw)
    ax1.plot(nifty_nav.index, nifty_nav / 1e5, label="Nifty 50", color="#888888", linestyle="--", linewidth=1.2)
    ax1.axvspan(pd.Timestamp("2025-04-01"), nifty_nav.index[-1], color="#ff5252", alpha=0.08, label="OOS Holdout (Apr 2025+)")
    ax1.set_yscale("log")
    ax1.set_ylabel("Portfolio Value (₹ Lakhs, Log)")
    ax1.set_title("Step 4a: Self-Rebalancing 50/50 Dual-Sleeve (Old V4 vs. New V4 ScoreFade 45%) — ₹5.0L Start")
    ax1.grid(alpha=0.2)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.5)

    ax2 = axes[1]
    for name in ("New_V4_SF45_NoRebal", "New_V4_SF45_AnnualRebal", "New_V4_SF45_QuarterlyRebal"):
        if name in results:
            wt = results[name]["ml_weight"] * 100.0
            ax2.plot(wt.index, wt, label=f"{name} (ML %)", color=colors[name], linewidth=1.6)
    ax2.axhline(50.0, color="#ffffff", linestyle=":", linewidth=1.0, alpha=0.6)
    ax2.set_ylabel("ML 22d Weight (%)")
    ax2.set_ylim(20, 90)
    ax2.grid(alpha=0.2)
    ax2.legend(loc="upper left", ncol=3, fontsize=8.5)

    ax3 = axes[2]
    x = np.arange(len(yearly_df))
    w = 0.21
    ax3.bar(x - 1.5 * w, yearly_df["Old_V4_NoRebal"], width=w, label="Old V4 (NoRebal)", color="#ffd54f")
    ax3.bar(x - 0.5 * w, yearly_df["New_V4_SF45_NoRebal"], width=w, label="New V4 (NoRebal)", color="#29b6f6")
    ax3.bar(x + 0.5 * w, yearly_df["New_V4_SF45_AnnualRebal"], width=w, label="New V4 (Annual Rebal)", color="#00e676")
    ax3.bar(x + 1.5 * w, yearly_df["Nifty_50"], width=w, label="Nifty 50", color="#757575")
    ax3.axhline(0, color="#ffffff", linewidth=0.8, alpha=0.5)
    ax3.set_xticks(x)
    ax3.set_xticklabels(yearly_df["year"].astype(str), fontsize=9)
    ax3.set_ylabel("Calendar Return (%)")
    ax3.grid(axis="y", alpha=0.2)
    ax3.legend(loc="upper left", ncol=4, fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-date", default="2020-01-01", help="Start date (2020-01-01, 2021-01-01, or 2014-01-01)")
    parser.add_argument("--capital", type=float, default=500_000.0, help="Total initial capital in INR (split 50/50)")
    parser.add_argument("--cash-yield", type=float, default=0.06, help="Annual liquid ETF yield on idle cash")
    args = parser.parse_args()

    bench, stocks, sig, sector_map = load_market_data(args.start_date)
    daily_ranked = precompute_daily_rankings(len(bench), stocks)
    nifty_nav = pd.Series(
        (bench["close"].to_numpy() / bench["close"].iloc[0]) * args.capital,
        index=pd.DatetimeIndex(bench["date"]),
        name="Nifty_50",
    )

    results: dict[str, dict] = {}
    summary_rows: list[dict] = []
    yearly_series: dict[str, pd.Series] = {}

    for cfg in CONFIGS:
        res = run_dual_sleeve(
            cfg,
            bench=bench,
            stocks=stocks,
            sig=sig,
            sector_map=sector_map,
            daily_ranked=daily_ranked,
            initial_capital=args.capital,
            cash_yield_pa=args.cash_yield,
        )
        results[cfg.name] = res
        summary_rows.append(summarize(res))
        yearly_series[cfg.name] = res["comb_nav"]

    yrs = max((nifty_nav.index[-1] - nifty_nav.index[0]).days / 365.25, 1e-6)
    n_cagr = (nifty_nav.iloc[-1] / nifty_nav.iloc[0]) ** (1.0 / yrs) - 1.0
    n_rets = nifty_nav.pct_change().fillna(0.0)
    n_vol = float(n_rets.std() * np.sqrt(252.0))
    n_dd = float((nifty_nav / nifty_nav.cummax() - 1.0).min())
    summary_rows.append(
        {
            "portfolio": "Nifty_50",
            "final_lakhs": round(float(nifty_nav.iloc[-1]) / 1e5, 2),
            "cagr_pct": round(n_cagr * 100.0, 2),
            "max_dd_pct": round(n_dd * 100.0, 2),
            "sharpe": round((float(n_rets.mean()) * 252.0) / n_vol if n_vol > 0 else 0.0, 2),
            "calmar": round(n_cagr / abs(n_dd) if n_dd < 0 else 0.0, 2),
            "oos_cagr_25_26": subperiod_cagr(nifty_nav, "2025-04-01"),
            "oos_dd_25_26": subperiod_maxdd(nifty_nav, "2025-04-01"),
            "rebal_events": 0,
            "stock_trims": 0,
            "end_ml_wt_pct": np.nan,
            "trades": 0,
            "win_rate_pct": np.nan,
        }
    )
    yearly_series["Nifty_50"] = nifty_nav

    summary_df = pd.DataFrame(summary_rows)
    yearly_df = calendar_returns_table(yearly_series)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = ARTIFACTS_DIR / "step4a_old_vs_new_summary.csv"
    out_yr = ARTIFACTS_DIR / "step4a_old_vs_new_yearly.csv"
    out_png = ARTIFACTS_DIR / "step4a_old_vs_new_chart.png"

    summary_df.to_csv(out_csv, index=False)
    yearly_df.to_csv(out_yr, index=False)
    plot_comparison(results, nifty_nav, yearly_df, out_png)

    print("\n=== STEP 4A: SELF-REBALANCING 50/50 BACKTEST SUMMARY ===")
    print(summary_df.to_string(index=False))
    print("\n=== CALENDAR YEAR RETURNS (%) ===")
    print(yearly_df.to_string(index=False))
    print(f"\nSaved: {out_csv}, {out_yr}, and {out_png}")


if __name__ == "__main__":
    main()
