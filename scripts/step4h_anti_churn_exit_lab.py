"""
Step 4H — Anti-Churn & Long-Term Winner Retention Exit Lab (12 Structural Strategies)

Tests 12 genuinely new, structurally different strategies (none overlapping Step 4F)
ONE AT A TIME on standalone Mom V4 (exact Zerodha delivery costs, 2020-23 train /
2024-26 holdout, strict 5-gate validation) AND tracks anti-churn & winner-retention
metrics (60d same-stock re-entries, avg hold days, >=50% and >=100% winners).

Outputs (in artifacts/):
  - step4h_antichurn_grid.csv
  - step4h_antichurn_scorecard.csv
  - step4h_antichurn_chart.png
"""

from __future__ import annotations

import argparse
import time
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


def compute_supertrend_bull(high: np.ndarray, low: np.ndarray, close: np.ndarray, atr: np.ndarray, mult: float) -> np.ndarray:
    n = len(close)
    hl2 = 0.5 * (high + low)
    upper_basic = hl2 + mult * atr
    lower_basic = hl2 - mult * atr

    final_upper = np.full(n, np.nan, dtype=float)
    final_lower = np.full(n, np.nan, dtype=float)
    bull = np.ones(n, dtype=bool)

    for i in range(n):
        if not np.isfinite(atr[i]) or not np.isfinite(close[i]):
            if i > 0:
                final_upper[i] = final_upper[i - 1]
                final_lower[i] = final_lower[i - 1]
                bull[i] = bull[i - 1]
            continue

        if i == 0 or not np.isfinite(final_upper[i - 1]):
            final_upper[i] = upper_basic[i]
            final_lower[i] = lower_basic[i]
            bull[i] = True
            continue

        if upper_basic[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]:
            final_upper[i] = upper_basic[i]
        else:
            final_upper[i] = final_upper[i - 1]

        if lower_basic[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]:
            final_lower[i] = lower_basic[i]
        else:
            final_lower[i] = final_lower[i - 1]

        if bull[i - 1]:
            bull[i] = close[i] >= final_lower[i]
        else:
            bull[i] = close[i] > final_upper[i]

    return bull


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


def load_market_data(start_date: str = "2020-01-01") -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], dict[str, str], np.ndarray]:
    sector_map = load_sector_map()

    bench = pd.read_parquet(BENCHMARK_PARQUET)
    b_cols = {c.lower(): c for c in bench.columns}
    bench = bench[[b_cols["date"], b_cols["close"]]].rename(columns={b_cols["date"]: "date", b_cols["close"]: "close"})
    bench = normalize_dates(bench).sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    bench["sma50"] = bench["close"].rolling(50, min_periods=50).mean()
    bench = bench[bench["date"] >= pd.Timestamp(start_date)].reset_index(drop=True)

    date_index = pd.DatetimeIndex(bench["date"])
    n_days = len(date_index)

    iso = date_index.isocalendar()
    week_ids = iso.year.to_numpy() * 100 + iso.week.to_numpy()
    is_week_end = np.zeros(n_days, dtype=bool)
    for idx in range(n_days - 1):
        if week_ids[idx] != week_ids[idx + 1]:
            is_week_end[idx] = True
    is_week_end[-1] = True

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
        low = df["low"].astype(float)
        prev_close = close.shift(1)

        tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
        df["atr14"] = tr.rolling(14, min_periods=14).mean()

        for w in (40, 50, 60, 75, 100, 125, 150, 200):
            df[f"sma{w}"] = close.rolling(w, min_periods=w).mean()

        for d in (20, 30, 40, 50):
            df[f"low{d}"] = low.rolling(d, min_periods=d).min().shift(1)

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

        h_arr, l_arr, c_arr, a_arr = high.to_numpy(), low.to_numpy(), close.to_numpy(), df["atr14"].to_numpy()
        for m_val in (3.0, 3.5, 4.0, 4.5):
            df[f"st_{m_val:.1f}"] = compute_supertrend_bull(h_arr, l_arr, c_arr, a_arr, m_val)

        df = df.set_index("date").reindex(date_index)
        if np.isfinite(df["close"].to_numpy(dtype=float)).sum() < 60:
            continue

        rec = {
            "open": df["open"].to_numpy(dtype=float),
            "high": df["high"].to_numpy(dtype=float),
            "low": df["low"].to_numpy(dtype=float),
            "close": df["close"].to_numpy(dtype=float),
            "atr14": df["atr14"].to_numpy(dtype=float),
            "mom_score": df["mom_score"].to_numpy(dtype=float),
            "qualified": df["qualified"].fillna(False).to_numpy(dtype=bool),
        }
        for w in (40, 50, 60, 75, 100, 125, 150, 200):
            rec[f"sma{w}"] = df[f"sma{w}"].to_numpy(dtype=float)
        for d in (20, 30, 40, 50):
            rec[f"low{d}"] = df[f"low{d}"].to_numpy(dtype=float)
        for m_val in (3.0, 3.5, 4.0, 4.5):
            rec[f"st_{m_val:.1f}"] = df[f"st_{m_val:.1f}"].fillna(True).to_numpy(dtype=bool)
        stocks[sym] = rec

    print(f"Loaded {len(stocks)} stocks across {n_days} days ({date_index[0].date()} -> {date_index[-1].date()}).")
    return bench, stocks, sector_map, is_week_end


def precompute_daily_rankings(
    n_days: int,
    stocks: dict[str, dict[str, np.ndarray]],
) -> tuple[list[list[tuple[float, str]]], list[dict[str, int]]]:
    daily_ranked: list[list[tuple[float, str]]] = []
    daily_rank_map: list[dict[str, int]] = []
    syms = list(stocks.keys())
    for i in range(n_days):
        qual_list = []
        all_valid = []
        for sym in syms:
            sc = stocks[sym]["mom_score"][i]
            if np.isfinite(sc):
                sc_f = float(sc)
                all_valid.append((sc_f, sym))
                if stocks[sym]["qualified"][i]:
                    qual_list.append((sc_f, sym))
        qual_list.sort(key=lambda x: x[0], reverse=True)
        all_valid.sort(key=lambda x: x[0], reverse=True)
        daily_ranked.append(qual_list)
        daily_rank_map.append({sym: r + 1 for r, (_, sym) in enumerate(all_valid)})
    return daily_ranked, daily_rank_map


def run_mom_experiment(
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sector_map: dict[str, str],
    is_week_end: np.ndarray,
    daily_ranked: list[list[tuple[float, str]]],
    daily_rank_map: list[dict[str, int]],
    start_idx: int,
    end_idx: int,
    cfg: dict,
    initial_capital: float = 250_000.0,
    max_slots: int = 10,
    max_per_sector: int = 2,
    min_hold_days: int = 5,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
    cash_yield_pa: float = 0.06,
) -> dict:
    stop_cooldown_days = int(cfg.get("stop_cooldown_days", 0))         # 01
    atr_stop_k = cfg.get("atr_stop_k")                                 # 02
    close_stop_pct = cfg.get("close_stop_pct")                         # 03
    hard_stop_pct = float(cfg.get("hard_stop_pct", 0.08))
    weekly_sma_days = cfg.get("weekly_sma_days")                       # 04
    donchian_days = cfg.get("donchian_days")                           # 05
    trend_sma_days = int(cfg.get("trend_sma_days", 50))                # 06
    rank_exit_cutoff = cfg.get("rank_exit_cutoff")                     # 07
    sf_ratio = cfg.get("score_fade_ratio", 0.45)                       # 08 & baseline
    sf_anchor = cfg.get("sf_anchor", "top1")                           # "top1" or "med5"
    cushion_thresh = cfg.get("cushion_thresh")                         # 09
    split_slow_sma = cfg.get("split_slow_sma")                         # 10
    supertrend_mult = cfg.get("supertrend_mult")                       # 11
    weekly_sf_only = bool(cfg.get("weekly_sf_only", False))            # 12

    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = pd.DatetimeIndex(bench["date"])
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0

    cash = initial_capital
    positions: dict[str, dict] = {}
    pending_buys: list[tuple[str, float]] = []
    cooldown_until: dict[str, int] = {}
    trades: list[dict] = []

    win_len = end_idx - start_idx + 1
    nav = np.zeros(win_len, dtype=float)
    win_dates = dates[start_idx : end_idx + 1]

    def book_sale(sym: str, pos: dict, sell_qty: int, fill_px: float, cur_idx: int, reason: str, eq_pre: float) -> float:
        orig_qty = pos["qty"]
        sell_notional = sell_qty * fill_px
        sell_cost = calc_sell_cost(sell_notional, slippage, dp_charge)
        net_proceeds = sell_notional - sell_cost
        alloc_buy_cost = pos["buy_cost"] * (sell_qty / orig_qty)
        cost_basis = sell_qty * pos["entry_px"] + alloc_buy_cost
        net_pnl = net_proceeds - cost_basis
        ret_net_pct = (net_pnl / cost_basis) * 100.0 if cost_basis > 0 else 0.0
        base_eq = max(eq_pre - net_pnl, 1.0)
        trades.append(
            {
                "symbol": sym,
                "entry_date": dates[pos["entry_idx"]],
                "exit_date": dates[cur_idx],
                "hold_days": cur_idx - pos["entry_idx"],
                "net_pnl": round(net_pnl, 2),
                "ret_net_pct": round(ret_net_pct, 2),
                "port_mult": (base_eq + net_pnl) / base_eq,
                "exit_reason": reason,
            }
        )
        pos["buy_cost"] -= alloc_buy_cost
        pos["qty"] -= sell_qty
        return net_proceeds

    for step, i in enumerate(range(start_idx, end_idx + 1)):
        if step > 0 and cash > 0:
            cash *= 1.0 + daily_cash_rate

        open_eq_pre = cash + sum(
            p["qty"] * (stocks[s]["open"][i] if np.isfinite(stocks[s]["open"][i]) and stocks[s]["open"][i] > 0 else p["entry_px"])
            for s, p in positions.items()
        )

        # 1A. Execute pending next-open EXITS (full or half-fast split)
        for sym in list(positions.keys()):
            pos = positions[sym]
            if not pos["pending_exit"] and pos["pending_partial_qty"] <= 0:
                continue
            o = stocks[sym]["open"][i]
            if not np.isfinite(o) or o <= 0:
                continue

            if pos["pending_exit"]:
                cash += book_sale(sym, pos, pos["qty"], o, i, pos["exit_reason"], open_eq_pre)
                if stop_cooldown_days > 0 and "SL" in pos["exit_reason"]:
                    cooldown_until[sym] = i + stop_cooldown_days
                del positions[sym]
            else:
                sq = min(pos["qty"], pos["pending_partial_qty"])
                pos["pending_partial_qty"] = 0
                if sq > 0:
                    cash += book_sale(sym, pos, sq, o, i, pos["pending_partial_reason"], open_eq_pre)
                    if pos["qty"] <= 0:
                        del positions[sym]

        # 1B. Execute pending next-open BUYS
        if pending_buys:
            eq_open = cash + sum(
                p["qty"] * (stocks[s]["open"][i] if np.isfinite(stocks[s]["open"][i]) and stocks[s]["open"][i] > 0 else p["entry_px"])
                for s, p in positions.items()
            )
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

                if atr_stop_k is not None:
                    atr_prev = stocks[sym]["atr14"][i - 1] if i > 0 else stocks[sym]["atr14"][i]
                    if np.isfinite(atr_prev) and atr_prev > 0:
                        sl_pct = min(0.15, max(hard_stop_pct, (atr_stop_k * atr_prev) / o))
                    else:
                        sl_pct = hard_stop_pct
                elif close_stop_pct is not None:
                    sl_pct = float(close_stop_pct)
                else:
                    sl_pct = hard_stop_pct

                positions[sym] = {
                    "qty": qty,
                    "init_qty": qty,
                    "entry_px": o,
                    "entry_idx": i,
                    "buy_cost": buy_cost,
                    "stop_px": o * (1.0 - sl_pct),
                    "below_dma_streak": 0,
                    "below_slow_streak": 0,
                    "cushioned": False,
                    "fast_half_sold": False,
                    "pending_exit": False,
                    "exit_reason": "",
                    "pending_partial_qty": 0,
                    "pending_partial_reason": "",
                }
            pending_buys = []

        # 2. Evaluate Stops & Trend Exits
        week_end_today = bool(is_week_end[i])
        for sym in list(positions.keys()):
            pos = positions[sym]
            s = stocks[sym]
            o, l, c = s["open"][i], s["low"][i], s["close"][i]
            if not np.isfinite(c):
                continue

            if close_stop_pct is None:
                if (i == pos["entry_idx"] and np.isfinite(l) and l <= pos["stop_px"]) or (
                    i > pos["entry_idx"] and ((np.isfinite(o) and o <= pos["stop_px"]) or (np.isfinite(l) and l <= pos["stop_px"]))
                ):
                    if i > pos["entry_idx"] and np.isfinite(o) and o <= pos["stop_px"]:
                        fill_px, rsn = o, "STOP_GAP"
                    else:
                        fill_px, rsn = pos["stop_px"], "HARD_SL"
                    cash += book_sale(sym, pos, pos["qty"], fill_px, i, rsn, open_eq_pre)
                    if stop_cooldown_days > 0:
                        cooldown_until[sym] = i + stop_cooldown_days
                    del positions[sym]
                    continue
            else:
                if c <= pos["stop_px"]:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "CLOSE_SL"
                    continue

            if cushion_thresh is not None and not pos["cushioned"]:
                est_sn = pos["qty"] * c
                est_sc = calc_sell_cost(est_sn, slippage, dp_charge)
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                if cb > 0 and ((est_sn - est_sc - cb) / cb) >= cushion_thresh:
                    pos["cushioned"] = True

            if weekly_sma_days is not None:
                if week_end_today:
                    w_ma = s[f"sma{weekly_sma_days}"][i]
                    if np.isfinite(w_ma) and c < w_ma:
                        pos["pending_exit"] = True
                        pos["exit_reason"] = f"WEEKLY_SMA{weekly_sma_days}"
                        continue

            elif donchian_days is not None:
                d_low = s[f"low{donchian_days}"][i]
                if np.isfinite(d_low) and c < d_low:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = f"DONCHIAN_{donchian_days}D"
                    continue

            elif supertrend_mult is not None:
                if not s[f"st_{supertrend_mult:.1f}"][i]:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = f"SUPERTREND_{supertrend_mult:.1f}"
                    continue

            elif split_slow_sma is not None:
                s_ma = s[f"sma{split_slow_sma}"][i]
                if np.isfinite(s_ma):
                    if c < s_ma:
                        pos["below_slow_streak"] += 1
                        if pos["below_slow_streak"] >= 2 or c <= s_ma * 0.98:
                            pos["pending_exit"] = True
                            pos["exit_reason"] = f"SLOW_SMA{split_slow_sma}"
                            continue
                    else:
                        pos["below_slow_streak"] = 0

                if not pos["fast_half_sold"]:
                    f_ma = s["sma50"][i]
                    if np.isfinite(f_ma):
                        if c < f_ma:
                            pos["below_dma_streak"] += 1
                            if pos["below_dma_streak"] >= 2 or c <= f_ma * 0.98:
                                pos["fast_half_sold"] = True
                                pos["pending_partial_qty"] = max(1, pos["qty"] // 2)
                                pos["pending_partial_reason"] = "FAST_HALF_50DMA"
                        else:
                            pos["below_dma_streak"] = 0

            else:
                ma_key = "sma100" if pos["cushioned"] else f"sma{trend_sma_days}"
                ma_now = s[ma_key][i]
                if np.isfinite(ma_now):
                    if c < ma_now:
                        pos["below_dma_streak"] += 1
                        if pos["below_dma_streak"] >= 2 or c <= ma_now * 0.98:
                            pos["pending_exit"] = True
                            pos["exit_reason"] = f"{ma_key.upper()}_EXIT"
                            continue
                    else:
                        pos["below_dma_streak"] = 0

        # 3. Relative Momentum Exit
        ranked_today = daily_ranked[i]
        if rank_exit_cutoff is not None:
            rmap = daily_rank_map[i]
            for sym, pos in positions.items():
                if pos["pending_exit"] or (i - pos["entry_idx"]) < min_hold_days:
                    continue
                if rmap.get(sym, 9999) > rank_exit_cutoff:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = f"RANK_OUT_TOP{rank_exit_cutoff}"
        elif sf_ratio is not None and ((not weekly_sf_only) or week_end_today):
            unheld_scores = [sc for sc, cand in ranked_today if cand not in positions]
            if sf_anchor == "med5":
                anchor_score = float(np.median(unheld_scores[:5])) if unheld_scores else 0.0
            else:
                anchor_score = float(unheld_scores[0]) if unheld_scores else 0.0

            for sym, pos in positions.items():
                if pos["pending_exit"] or pos["cushioned"] or (i - pos["entry_idx"]) < min_hold_days:
                    continue
                cur_score = stocks[sym]["mom_score"][i]
                if (not np.isfinite(cur_score)) or (cur_score <= 0.0) or (
                    anchor_score > 0.0 and cur_score < sf_ratio * anchor_score
                ):
                    if split_slow_sma is not None:
                        if not pos["fast_half_sold"] and pos["pending_partial_qty"] == 0:
                            pos["fast_half_sold"] = True
                            pos["pending_partial_qty"] = max(1, pos["qty"] // 2)
                            pos["pending_partial_reason"] = "FAST_HALF_SF45"
                    else:
                        pos["pending_exit"] = True
                        pos["exit_reason"] = "SCORE_FADE"

        # 4. EOD NAV
        nav[step] = cash + sum(
            p["qty"] * (stocks[s]["close"][i] if np.isfinite(stocks[s]["close"][i]) else p["entry_px"])
            for s, p in positions.items()
        )

        # 5. EOD Entry Scan (Nifty > 50 DMA)
        if i == end_idx or not nifty_ok[i]:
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
                if stop_cooldown_days > 0 and i < cooldown_until.get(sym, -1):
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
        "nav": pd.Series(nav, index=win_dates),
        "trades_df": pd.DataFrame(trades),
    }


def count_reentries_60d(tr: pd.DataFrame) -> int:
    if tr.empty or len(tr) < 2:
        return 0
    cnt = 0
    for _, g in tr.sort_values(["symbol", "entry_date"]).groupby("symbol"):
        if len(g) < 2:
            continue
        ed = g["entry_date"].to_numpy()
        xd = g["exit_date"].to_numpy()
        for k in range(len(g) - 1):
            gap_days = int((ed[k + 1] - xd[k]) / np.timedelta64(1, "D"))
            if 0 <= gap_days <= 60:
                cnt += 1
    return cnt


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
        "avg_hold_d": round(float(tr["hold_days"].mean()), 1) if len(tr) else 0.0,
        "reentries_60d": count_reentries_60d(tr),
        "win_ge_50": int((tr["ret_net_pct"] >= 50.0).sum()) if len(tr) else 0,
        "win_ge_100": int((tr["ret_net_pct"] >= 100.0).sum()) if len(tr) else 0,
    }


def evaluate_idea(
    idea_name: str,
    variants: list[tuple[str, dict]],
    base_cfg: dict,
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sector_map: dict[str, str],
    is_week_end: np.ndarray,
    daily_ranked: list[list[tuple[float, str]]],
    daily_rank_map: list[dict[str, int]],
    bounds: tuple[int, int, int, int, int, int],
    args: argparse.Namespace,
    base_cache: dict[float, dict],
) -> tuple[list[dict], dict]:
    ts, te, os_, oe, fs, fe = bounds

    def run_all_3(cfg: dict, slip: float) -> dict:
        return {
            "train": calc_metrics(run_mom_experiment(bench, stocks, sector_map, is_week_end, daily_ranked, daily_rank_map, ts, te, cfg, slippage=slip)),
            "oos": calc_metrics(run_mom_experiment(bench, stocks, sector_map, is_week_end, daily_ranked, daily_rank_map, os_, oe, cfg, slippage=slip)),
            "full": calc_metrics(run_mom_experiment(bench, stocks, sector_map, is_week_end, daily_ranked, daily_rank_map, fs, fe, cfg, slippage=slip)),
        }

    if args.slippage not in base_cache:
        base_cache[args.slippage] = run_all_3(base_cfg, args.slippage)
    base_res = base_cache[args.slippage]

    grid_rows = [
        {
            "idea": idea_name,
            "variant": "Baseline_MomV4",
            "train_cagr": base_res["train"]["cagr_pct"],
            "train_dd": base_res["train"]["max_dd_pct"],
            "oos_cagr": base_res["oos"]["cagr_pct"],
            "oos_dd": base_res["oos"]["max_dd_pct"],
            "full_cagr": base_res["full"]["cagr_pct"],
            "full_dd": base_res["full"]["max_dd_pct"],
            "full_trades": base_res["full"]["trades"],
            "avg_hold_d": base_res["full"]["avg_hold_d"],
            "reentries_60d": base_res["full"]["reentries_60d"],
            "win_ge_50": base_res["full"]["win_ge_50"],
            "win_ge_100": base_res["full"]["win_ge_100"],
        }
    ]

    var_res: dict[str, dict] = {}
    var_cfgs: dict[str, dict] = {}
    var_labels = [lbl for lbl, _ in variants]

    for lbl, cfg in variants:
        r = run_all_3(cfg, args.slippage)
        var_res[lbl] = r
        var_cfgs[lbl] = cfg
        grid_rows.append(
            {
                "idea": idea_name,
                "variant": lbl,
                "train_cagr": r["train"]["cagr_pct"],
                "train_dd": r["train"]["max_dd_pct"],
                "oos_cagr": r["oos"]["cagr_pct"],
                "oos_dd": r["oos"]["max_dd_pct"],
                "full_cagr": r["full"]["cagr_pct"],
                "full_dd": r["full"]["max_dd_pct"],
                "full_trades": r["full"]["trades"],
                "avg_hold_d": r["full"]["avg_hold_d"],
                "reentries_60d": r["full"]["reentries_60d"],
                "win_ge_50": r["full"]["win_ge_50"],
                "win_ge_100": r["full"]["win_ge_100"],
            }
        )

    elig = [lbl for lbl in var_labels if var_res[lbl]["train"]["max_dd_pct"] >= base_res["train"]["max_dd_pct"] - 1.0]
    pool = elig if elig else var_labels
    chosen_lbl = max(pool, key=lambda lbl: var_res[lbl]["train"]["cagr_pct"])
    chosen = var_res[chosen_lbl]

    if args.stress_slippage not in base_cache:
        base_cache[args.stress_slippage] = run_all_3(base_cfg, args.stress_slippage)
    base_s = base_cache[args.stress_slippage]
    ch_s = run_all_3(var_cfgs[chosen_lbl], args.stress_slippage)

    g1 = (chosen["train"]["cagr_pct"] > base_res["train"]["cagr_pct"]) and (chosen["oos"]["cagr_pct"] > base_res["oos"]["cagr_pct"])
    g2 = (chosen["train"]["max_dd_pct"] >= base_res["train"]["max_dd_pct"] - 1.0) and (chosen["oos"]["max_dd_pct"] >= base_res["oos"]["max_dd_pct"] - 1.0)

    idx_c = var_labels.index(chosen_lbl)
    neighbours = [var_labels[j] for j in (idx_c - 1, idx_c + 1) if 0 <= j < len(var_labels)]
    g3 = all(
        (var_res[nb]["train"]["cagr_pct"] > base_res["train"]["cagr_pct"])
        and (var_res[nb]["oos"]["cagr_pct"] > base_res["oos"]["cagr_pct"])
        and (var_res[nb]["train"]["max_dd_pct"] >= base_res["train"]["max_dd_pct"] - 1.0)
        and (var_res[nb]["oos"]["max_dd_pct"] >= base_res["oos"]["max_dd_pct"] - 1.0)
        for nb in neighbours
    )
    g4 = (ch_s["train"]["cagr_pct"] > base_s["train"]["cagr_pct"]) and (ch_s["oos"]["cagr_pct"] > base_s["oos"]["cagr_pct"])
    g5 = (chosen["train"]["cagr_ex_top3_pct"] > base_res["train"]["cagr_ex_top3_pct"]) and (chosen["oos"]["cagr_ex_top3_pct"] > base_res["oos"]["cagr_ex_top3_pct"])

    all_pass = g1 and g2 and g3 and g4 and g5
    scorecard = {
        "idea": idea_name,
        "selected_20_23": chosen_lbl,
        "base_cagr_tr_oo": f"{base_res['train']['cagr_pct']:.1f}% / {base_res['oos']['cagr_pct']:.1f}%",
        "sel_cagr_tr_oo": f"{chosen['train']['cagr_pct']:.1f}% / {chosen['oos']['cagr_pct']:.1f}%",
        "base_dd_tr_oo": f"{base_res['train']['max_dd_pct']:.1f}% / {base_res['oos']['max_dd_pct']:.1f}%",
        "sel_dd_tr_oo": f"{chosen['train']['max_dd_pct']:.1f}% / {chosen['oos']['max_dd_pct']:.1f}%",
        "reentries_60d": f"{chosen['full']['reentries_60d']} (vs {base_res['full']['reentries_60d']})",
        "avg_hold_d": f"{chosen['full']['avg_hold_d']}d (vs {base_res['full']['avg_hold_d']}d)",
        "win_ge_50_100": f"{chosen['full']['win_ge_50']}/{chosen['full']['win_ge_100']} (vs {base_res['full']['win_ge_50']}/{base_res['full']['win_ge_100']})",
        "g1_cagr": "PASS" if g1 else "FAIL",
        "g2_maxdd": "PASS" if g2 else "FAIL",
        "g3_nb": "PASS" if g3 else "FAIL",
        "g4_slip25": "PASS" if g4 else "FAIL",
        "g5_top3": "PASS" if g5 else "FAIL",
        "verdict": "PROMOTE_3_6M_SHADOW" if all_pass else "REJECT",
    }
    return grid_rows, scorecard


def plot_results(sc_df: pd.DataFrame, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, max(6.5, 0.58 * len(sc_df) + 2.5)), sharey=True)

    y = np.arange(len(sc_df))
    d_tr, d_oo, re_chg = [], [], []
    for r in sc_df.itertuples(index=False):
        b_tr, b_oo = [float(x.strip().replace("%", "")) for x in r.base_cagr_tr_oo.split("/")]
        s_tr, s_oo = [float(x.strip().replace("%", "")) for x in r.sel_cagr_tr_oo.split("/")]
        d_tr.append(s_tr - b_tr)
        d_oo.append(s_oo - b_oo)
        parts = r.reentries_60d.replace(")", "").split("(vs ")
        re_chg.append(int(parts[0].strip()) - int(parts[1].strip()))

    h = 0.36
    ax1.barh(y - h / 2, d_tr, height=h, label="Train 2020–23 CAGR Delta (pp)", color="#29b6f6")
    ax1.barh(y + h / 2, d_oo, height=h, label="Holdout 2024–26 CAGR Delta (pp)", color="#00e676")
    ax1.axvline(0, color="#ffffff", linewidth=1.0, alpha=0.6)
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r.idea} ({r.selected_20_23}) [{r.verdict}]" for r in sc_df.itertuples(index=False)], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("CAGR Delta vs Live Mom V4 Baseline (pp)")
    ax1.set_title("Performance Delta (Train vs Holdout)")
    ax1.grid(axis="x", alpha=0.2)
    ax1.legend(loc="lower left", fontsize=8)

    colors2 = ["#00e676" if v < 0 else "#ff5252" for v in re_chg]
    ax2.barh(y, re_chg, height=0.55, color=colors2)
    ax2.axvline(0, color="#ffffff", linewidth=1.0, alpha=0.6)
    ax2.set_xlabel("Change in 60-Day Same-Stock Re-entries (Negative = Less Churn)")
    ax2.set_title("Anti-Churn Impact (vs Baseline)")
    ax2.grid(axis="x", alpha=0.2)

    fig.suptitle("Step 4H: Anti-Churn & Long-Term Winner Exit Lab (12 Structural Strategies)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4H: Anti-Churn & Winner-Retention Exit Lab (12 Strategies).")
    parser.add_argument("--slippage", type=float, default=0.0015)
    parser.add_argument("--stress-slippage", type=float, default=0.0025)
    args = parser.parse_args()

    bench, stocks, sector_map, is_week_end = load_market_data("2020-01-01")
    daily_ranked, daily_rank_map = precompute_daily_rankings(len(bench), stocks)
    dates = pd.DatetimeIndex(bench["date"])

    train_mask = (dates >= pd.Timestamp("2020-01-01")) & (dates <= pd.Timestamp("2023-12-31"))
    oos_mask = dates >= pd.Timestamp("2024-01-01")
    bounds = (
        int(np.where(train_mask)[0][0]),
        int(np.where(train_mask)[0][-1]),
        int(np.where(oos_mask)[0][0]),
        int(np.where(oos_mask)[0][-1]),
        0,
        len(dates) - 1,
    )

    base_cfg = {"hard_stop_pct": 0.08, "trend_sma_days": 50, "score_fade_ratio": 0.45}

    idea_defs: dict[str, list[tuple[str, dict]]] = {
        "01_stop_cooldown": [
            ("Cool_10d", {**base_cfg, "stop_cooldown_days": 10}),
            ("Cool_15d", {**base_cfg, "stop_cooldown_days": 15}),
            ("Cool_20d", {**base_cfg, "stop_cooldown_days": 20}),
            ("Cool_30d", {**base_cfg, "stop_cooldown_days": 30}),
        ],
        "02_atr_wide_stop": [
            ("ATR_2.5x", {**base_cfg, "atr_stop_k": 2.5}),
            ("ATR_3.0x", {**base_cfg, "atr_stop_k": 3.0}),
            ("ATR_3.5x", {**base_cfg, "atr_stop_k": 3.5}),
            ("ATR_4.0x", {**base_cfg, "atr_stop_k": 4.0}),
        ],
        "03_close_only_stop": [
            ("CloseSL_8%", {**base_cfg, "close_stop_pct": 0.08}),
            ("CloseSL_10%", {**base_cfg, "close_stop_pct": 0.10}),
            ("CloseSL_12%", {**base_cfg, "close_stop_pct": 0.12}),
            ("CloseSL_14%", {**base_cfg, "close_stop_pct": 0.14}),
        ],
        "04_weekly_sma": [
            ("Weekly_8W(40d)", {**base_cfg, "weekly_sma_days": 40}),
            ("Weekly_10W(50d)", {**base_cfg, "weekly_sma_days": 50}),
            ("Weekly_12W(60d)", {**base_cfg, "weekly_sma_days": 60}),
            ("Weekly_15W(75d)", {**base_cfg, "weekly_sma_days": 75}),
        ],
        "05_donchian_low": [
            ("Donchian_20d", {**base_cfg, "donchian_days": 20}),
            ("Donchian_30d", {**base_cfg, "donchian_days": 30}),
            ("Donchian_40d", {**base_cfg, "donchian_days": 40}),
            ("Donchian_50d", {**base_cfg, "donchian_days": 50}),
        ],
        "06_slower_dma": [
            ("SMA_75d", {**base_cfg, "trend_sma_days": 75}),
            ("SMA_100d", {**base_cfg, "trend_sma_days": 100}),
            ("SMA_125d", {**base_cfg, "trend_sma_days": 125}),
            ("SMA_150d", {**base_cfg, "trend_sma_days": 150}),
        ],
        "07_rank_buffer_exit": [
            ("Top25_Rank", {**base_cfg, "rank_exit_cutoff": 25}),
            ("Top35_Rank", {**base_cfg, "rank_exit_cutoff": 35}),
            ("Top50_Rank", {**base_cfg, "rank_exit_cutoff": 50}),
            ("Top75_Rank", {**base_cfg, "rank_exit_cutoff": 75}),
        ],
        "08_median_sf_anchor": [
            ("Med5_SF40%", {**base_cfg, "sf_anchor": "med5", "score_fade_ratio": 0.40}),
            ("Med5_SF45%", {**base_cfg, "sf_anchor": "med5", "score_fade_ratio": 0.45}),
            ("Med5_SF50%", {**base_cfg, "sf_anchor": "med5", "score_fade_ratio": 0.50}),
            ("Med5_SF55%", {**base_cfg, "sf_anchor": "med5", "score_fade_ratio": 0.55}),
        ],
        "09_cushion_slow_ma": [
            ("Cush_15%_100D", {**base_cfg, "cushion_thresh": 0.15}),
            ("Cush_20%_100D", {**base_cfg, "cushion_thresh": 0.20}),
            ("Cush_25%_100D", {**base_cfg, "cushion_thresh": 0.25}),
            ("Cush_30%_100D", {**base_cfg, "cushion_thresh": 0.30}),
        ],
        "10_half_fast_half_slow": [
            ("Half_100D", {**base_cfg, "split_slow_sma": 100}),
            ("Half_125D", {**base_cfg, "split_slow_sma": 125}),
            ("Half_150D", {**base_cfg, "split_slow_sma": 150}),
            ("Half_200D", {**base_cfg, "split_slow_sma": 200}),
        ],
        "11_supertrend_exit": [
            ("ST_14_3.0", {**base_cfg, "supertrend_mult": 3.0}),
            ("ST_14_3.5", {**base_cfg, "supertrend_mult": 3.5}),
            ("ST_14_4.0", {**base_cfg, "supertrend_mult": 4.0}),
            ("ST_14_4.5", {**base_cfg, "supertrend_mult": 4.5}),
        ],
        "12_weekly_scorefade": [
            ("Wk_SF35%_10W", {**base_cfg, "weekly_sma_days": 50, "weekly_sf_only": True, "score_fade_ratio": 0.35}),
            ("Wk_SF40%_10W", {**base_cfg, "weekly_sma_days": 50, "weekly_sf_only": True, "score_fade_ratio": 0.40}),
            ("Wk_SF45%_10W", {**base_cfg, "weekly_sma_days": 50, "weekly_sf_only": True, "score_fade_ratio": 0.45}),
            ("Wk_SF50%_10W", {**base_cfg, "weekly_sma_days": 50, "weekly_sf_only": True, "score_fade_ratio": 0.50}),
        ],
    }

    base_cache: dict[float, dict] = {}
    all_grid, all_sc = [], []
    for idea_key, variants in idea_defs.items():
        gr, sc = evaluate_idea(
            idea_key, variants, base_cfg, bench, stocks, sector_map, is_week_end, daily_ranked, daily_rank_map, bounds, args, base_cache
        )
        all_grid.extend(gr)
        all_sc.append(sc)

    grid_df = pd.DataFrame(all_grid)
    sc_df = pd.DataFrame(all_sc)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_grid = ARTIFACTS_DIR / "step4h_antichurn_grid.csv"
    out_sc = ARTIFACTS_DIR / "step4h_antichurn_scorecard.csv"
    out_png = ARTIFACTS_DIR / "step4h_antichurn_chart.png"

    grid_df.to_csv(out_grid, index=False)
    sc_df.to_csv(out_sc, index=False)
    plot_results(sc_df, out_png)

    print(f"\n=== STEP 4H: ANTI-CHURN & WINNER-RETENTION EXIT LAB (Done in {time.time() - t0:.1f}s) ===")
    print(sc_df.to_string(index=False))
    print(f"\nSaved: {out_grid}, {out_sc}, {out_png}")


if __name__ == "__main__":
    main()
