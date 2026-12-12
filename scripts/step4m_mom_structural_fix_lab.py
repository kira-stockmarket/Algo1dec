"""
Step 4M — Mom V4 Structural Fix Lab (Concentration, Early Stop-Outs & Red Quarters)

Tests 5 structural portfolio/entry levers (17 variants) on top of our Step 4J V2
cushion exit (`2Stg_20D25_50D50`: +20% -> 25d Low, +50% -> 50d Low) to fix:
  - 84.7% Top-5 symbol P&L concentration
  - 52.9% of trades dying in <= 20 sessions (65.2% stop-out rate in Q4 momentum)
  - Red quarters & wide drawdowns

Structural Levers Tested:
  1. Anti-Extension & Skip-Month Entry (4 variants):
       - ext_max1.15_sma50     : Block entry if Close > 1.15 * SMA50
       - ext_max1.20_sma50     : Block entry if Close > 1.20 * SMA50
       - rank_skip1m           : Rank by 6-1M & 3-1M momentum (skip last 21 sessions)
       - skip1m_plus_ext120    : Skip-month ranking + Close <= 1.20 * SMA50
  2. Inverse-ATR Sizing, Vol-Matched Stop & Pyramiding (3 variants):
       - inv_atr_sl2.5x        : Equal-risk sizing (1.0% sleeve risk) + 2.5x ATR14 stop (clamped 6%-12%)
       - inv_atr_sl3.0x        : Equal-risk sizing (1.0% sleeve risk) + 3.0x ATR14 stop (clamped 6%-12%)
       - pyramid_50_50_at5     : 50% starter slot, add remaining 50% once net return >= +5%
  3. Wider Basket + Tighter Single-Stock Cap (3 variants):
       - slots15_cap12         : 15 slots (max 3/sector) + 12% sleeve cap (~6% portfolio)
       - slots15_cap10         : 15 slots (max 3/sector) + 10% sleeve cap (~5% portfolio)
       - slots20_cap10         : 20 slots (max 4/sector) + 10% sleeve cap (~5% portfolio)
  4. Higher Liquidity Quality Floor (2 variants):
       - liq_min_25cr          : 20d median turnover >= ₹25 Cr (up from ₹10 Cr)
       - liq_min_50cr          : 20d median turnover >= ₹50 Cr
  5. Universe Breadth Regime Gate (3 variants):
       - breadth_ge_40pct      : Require >= 40% of universe above 50 DMA for new entries
       - breadth_ge_50pct      : Require >= 50% of universe above 50 DMA for new entries
       - breadth_scaled_slots  : >=50% breadth -> 10 slots, 35-50% -> 6 slots, <35% -> 0 new entries
  6. Clean Structural Combos (2 variants):
       - combo_15s_c12_ext120  : 15 slots + 12% cap + Close <= 1.20 * SMA50
       - combo_15s_c12_invatr  : 15 slots + 12% cap + Inverse-ATR sizing (2.5x ATR stop)

Benchmarked against BOTH:
  - 00_BASELINE_MOM_V4         (Live: 10 slots, 20% cap, -8% SL, 50 DMA, SF45)
  - 01_2STG_20D25_50D50_C20    (Current Cushion Champion: 10 slots, 20% cap)

Outputs (in artifacts/):
  - step4m_structural_fix_leaderboard.csv
  - step4m_structural_fix_chart.png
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


def load_market_data(
    start_date: str = "2020-01-01",
    exclude_syms: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], dict[str, str], np.ndarray]:
    excl = exclude_syms or set()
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
    above50_sum = np.zeros(n_days, dtype=float)
    valid_cnt = np.zeros(n_days, dtype=float)

    for p in sorted(RAW_STOCKS_DIR.glob("*.parquet")):
        sym = p.stem
        if sym in excl:
            continue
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
        prev_c = close.shift(1)

        tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
        atr14 = tr.rolling(14, min_periods=14).mean()
        df["atr14_pct"] = atr14 / close.replace(0.0, np.nan)

        df["sma50"] = close.rolling(50, min_periods=50).mean()
        df["sma200"] = close.rolling(200, min_periods=200).mean()
        df["low25"] = low.rolling(25, min_periods=25).min().shift(1)
        df["low50"] = low.rolling(50, min_periods=50).min().shift(1)
        df["high252"] = high.rolling(252, min_periods=200).max()
        df["dist_sma50"] = close / df["sma50"].replace(0.0, np.nan)

        ret_3m = close.pct_change(63)
        ret_6m = close.pct_change(126)
        c_lag21 = close.shift(21)
        ret_6_1m = (c_lag21 / close.shift(126).replace(0.0, np.nan)) - 1.0
        ret_3_1m = (c_lag21 / close.shift(63).replace(0.0, np.nan)) - 1.0
        vol_6m = close.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)

        if has_vol:
            med_to_cr = (close * df["volume"].astype(float)).rolling(20, min_periods=10).median() / 1e7
        else:
            med_to_cr = pd.Series(25.0, index=df.index)

        df["med_to_cr"] = med_to_cr
        df["mom_score"] = (0.50 * ret_6m + 0.50 * ret_3m) / (vol_6m + 0.05)
        df["mom_score_skip1m"] = (0.50 * ret_6_1m + 0.50 * ret_3_1m) / (vol_6m + 0.05)

        df["base_trend"] = (
            (close > df["sma50"])
            & (close > df["sma200"])
            & (close >= 0.80 * df["high252"])
            & (ret_6m > 0.0)
            & np.isfinite(df["mom_score"])
        )

        df = df.set_index("date").reindex(date_index)
        c_arr = df["close"].to_numpy(dtype=float)
        if np.isfinite(c_arr).sum() < 60:
            continue

        s50_arr = df["sma50"].to_numpy(dtype=float)
        ok_b = np.isfinite(c_arr) & np.isfinite(s50_arr)
        valid_cnt += ok_b.astype(float)
        above50_sum += (ok_b & (c_arr > s50_arr)).astype(float)

        fcols = (
            "open", "high", "low", "close", "atr14_pct", "med_to_cr",
            "mom_score", "mom_score_skip1m", "sma50", "dist_sma50", "low25", "low50",
        )
        rec = {c: df[c].to_numpy(dtype=float) for c in fcols}
        rec["base_trend"] = df["base_trend"].fillna(False).to_numpy(dtype=bool)
        stocks[sym] = rec

    breadth_pct = np.where(valid_cnt > 0, (above50_sum / valid_cnt) * 100.0, 50.0)
    print(f"Loaded {len(stocks)} stocks across {n_days} days ({date_index[0].date()} -> {date_index[-1].date()}). Median breadth >50DMA: {np.median(breadth_pct):.1f}%.")
    return bench, stocks, sector_map, breadth_pct


def precompute_rankings(
    n_days: int,
    stocks: dict[str, dict[str, np.ndarray]],
    score_key: str = "mom_score",
    min_liq_cr: float = 10.0,
    max_dist_sma50: float | None = None,
) -> list[list[tuple[float, str]]]:
    daily_ranked: list[list[tuple[float, str]]] = []
    syms = list(stocks.keys())
    for i in range(n_days):
        qual = []
        for sym in syms:
            s = stocks[sym]
            if not s["base_trend"][i]:
                continue
            liq = s["med_to_cr"][i]
            if not np.isfinite(liq) or liq < min_liq_cr:
                continue
            if max_dist_sma50 is not None:
                d50 = s["dist_sma50"][i]
                if not np.isfinite(d50) or d50 > max_dist_sma50:
                    continue
            sc = s[score_key][i]
            if np.isfinite(sc) and sc > 0.0:
                qual.append((float(sc), sym))
        qual.sort(key=lambda x: x[0], reverse=True)
        daily_ranked.append(qual)
    return daily_ranked


def run_structural_sim(
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sector_map: dict[str, str],
    breadth_pct: np.ndarray,
    daily_ranked: list[list[tuple[float, str]]],
    start_idx: int,
    end_idx: int,
    cfg: dict,
    initial_capital: float = 250_000.0,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
    cash_yield_pa: float = 0.06,
) -> dict:
    use_2stg = bool(cfg.get("use_2stg", True))
    max_slots = int(cfg.get("max_slots", 10))
    max_per_sector = int(cfg.get("max_per_sector", 2))
    max_pos_wt = float(cfg.get("max_pos_wt", 0.20))
    score_key = str(cfg.get("score_key", "mom_score"))

    # Sizing & stop mechanics
    inv_atr = bool(cfg.get("inv_atr", False))
    atr_sl_mult = float(cfg.get("atr_sl_mult", 2.5))
    risk_per_trade = float(cfg.get("risk_per_trade", 0.01))
    pyramid = bool(cfg.get("pyramid", False))
    pyramid_add_ret = float(cfg.get("pyramid_add_ret", 0.05))

    # Breadth regime controls
    min_breadth = cfg.get("min_breadth")
    breadth_scale = bool(cfg.get("breadth_scale", False))

    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = pd.DatetimeIndex(bench["date"])
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0

    cash = initial_capital
    positions: dict[str, dict] = {}
    pending_buys: list[tuple[str, float, float]] = []
    pending_adds: list[str] = []
    trades: list[dict] = []
    next_tid = 1

    win_len = end_idx - start_idx + 1
    nav = np.zeros(win_len, dtype=float)
    win_dates = dates[start_idx : end_idx + 1]

    def book_sale(sym: str, pos: dict, sell_qty: int, fill_px: float, cur_idx: int, reason: str, eq_pre: float, is_open_mtm: bool = False) -> float:
        orig_qty = pos["qty"]
        sn = sell_qty * fill_px
        sc = calc_sell_cost(sn, slippage, dp_charge)
        np_ = sn - sc
        alloc_bc = pos["buy_cost"] * (sell_qty / orig_qty)
        cb = sell_qty * pos["entry_px"] + alloc_bc
        pnl = np_ - cb
        ret = (pnl / cb) * 100.0 if cb > 0 else 0.0
        beq = max(eq_pre - pnl, 1.0)
        trades.append(
            {
                "trade_id": pos["trade_id"],
                "symbol": sym,
                "entry_date": dates[pos["entry_idx"]],
                "exit_date": dates[cur_idx],
                "hold_days": cur_idx - pos["entry_idx"],
                "is_open_mtm": is_open_mtm,
                "is_trim": reason == "POS_CAP_TRIM",
                "net_pnl": round(pnl, 2),
                "ret_net_pct": round(ret, 2),
                "port_mult": (beq + pnl) / beq,
                "exit_reason": reason,
            }
        )
        pos["buy_cost"] -= alloc_bc
        pos["qty"] -= sell_qty
        return np_

    for step, i in enumerate(range(start_idx, end_idx + 1)):
        if step > 0 and cash > 0:
            cash *= 1.0 + daily_cash_rate

        eq_pre = cash + sum(
            p["qty"] * (stocks[s]["open"][i] if np.isfinite(stocks[s]["open"][i]) and stocks[s]["open"][i] > 0 else p["entry_px"])
            for s, p in positions.items()
        )

        # 1A. Pending next-open EXITS & CAP-TRIMS
        for sym in list(positions.keys()):
            pos = positions[sym]
            if not pos["pending_exit"] and pos["pending_trim_qty"] <= 0:
                continue
            o = stocks[sym]["open"][i]
            if not np.isfinite(o) or o <= 0:
                continue
            if pos["pending_exit"]:
                cash += book_sale(sym, pos, pos["qty"], o, i, pos["exit_reason"], eq_pre)
                del positions[sym]
            else:
                sq = min(pos["qty"] - 1, pos["pending_trim_qty"])
                pos["pending_trim_qty"] = 0
                if sq > 0:
                    cash += book_sale(sym, pos, sq, o, i, "POS_CAP_TRIM", eq_pre)

        # 1B. Pending Pyramid ADDS (2nd 50% tranche)
        if pending_adds:
            eq_o = cash + sum(
                p["qty"] * (stocks[s]["open"][i] if np.isfinite(stocks[s]["open"][i]) and stocks[s]["open"][i] > 0 else p["entry_px"])
                for s, p in positions.items()
            )
            half_slot = (eq_o / max_slots) * 0.50
            for sym in pending_adds:
                if sym not in positions:
                    continue
                pos = positions[sym]
                if pos["pyramided"]:
                    continue
                o = stocks[sym]["open"][i]
                if not np.isfinite(o) or o <= 0:
                    continue
                alloc = min(half_slot, cash * 0.995)
                add_qty = int(alloc // (o * (1.0 + 0.0012 + slippage)))
                if add_qty <= 0:
                    continue
                nt = add_qty * o
                bc = calc_buy_cost(nt, slippage)
                if nt + bc > cash:
                    continue
                cash -= nt + bc
                tot_q = pos["qty"] + add_qty
                pos["entry_px"] = (pos["qty"] * pos["entry_px"] + add_qty * o) / tot_q
                pos["qty"] = tot_q
                pos["buy_cost"] += bc
                pos["pyramided"] = True
            pending_adds = []

        # 1C. Pending next-open BUYS
        if pending_buys:
            eq_o = cash + sum(
                p["qty"] * (stocks[s]["open"][i] if np.isfinite(stocks[s]["open"][i]) and stocks[s]["open"][i] > 0 else p["entry_px"])
                for s, p in positions.items()
            )
            for sym, _, wt_frac in pending_buys:
                if len(positions) >= max_slots or sym in positions or sym not in stocks:
                    continue
                o = stocks[sym]["open"][i]
                if not np.isfinite(o) or o <= 0:
                    continue
                atr_p = stocks[sym]["atr14_pct"][i - 1] if i > 0 else stocks[sym]["atr14_pct"][i]
                atr_p = float(atr_p) if np.isfinite(atr_p) and atr_p > 0.005 else 0.032

                if inv_atr:
                    stop_dist = float(np.clip(atr_sl_mult * atr_p, 0.06, 0.12))
                    max_init_wt = min(max_pos_wt, 1.20 / max_slots)
                    alloc_wt = min(max_init_wt, risk_per_trade / stop_dist)
                    alloc = min(eq_o * alloc_wt, cash * 0.995)
                else:
                    stop_dist = 0.08
                    alloc = min(eq_o * wt_frac, cash * 0.995)

                qty = int(alloc // (o * (1.0 + 0.0012 + slippage)))
                if qty <= 0:
                    continue
                nt = qty * o
                bc = calc_buy_cost(nt, slippage)
                if nt + bc > cash:
                    continue
                cash -= nt + bc
                positions[sym] = {
                    "trade_id": next_tid,
                    "qty": qty,
                    "entry_px": o,
                    "entry_idx": i,
                    "buy_cost": bc,
                    "stop_px": o * (1.0 - stop_dist),
                    "stage": 0,
                    "pyramided": not pyramid,
                    "below_ma_streak": 0,
                    "pending_exit": False,
                    "exit_reason": "",
                    "pending_trim_qty": 0,
                }
                next_tid += 1
            pending_buys = []

        # 2. Stops & Technical Exits
        for sym in list(positions.keys()):
            pos = positions[sym]
            s = stocks[sym]
            o, l, c = s["open"][i], s["low"][i], s["close"][i]
            if not np.isfinite(c):
                continue

            if (i == pos["entry_idx"] and np.isfinite(l) and l <= pos["stop_px"]) or (
                i > pos["entry_idx"] and ((np.isfinite(o) and o <= pos["stop_px"]) or (np.isfinite(l) and l <= pos["stop_px"]))
            ):
                fp = o if (i > pos["entry_idx"] and np.isfinite(o) and o <= pos["stop_px"]) else pos["stop_px"]
                rsn = "STOP_GAP" if (i > pos["entry_idx"] and np.isfinite(o) and o <= pos["stop_px"]) else "HARD_SL"
                cash += book_sale(sym, pos, pos["qty"], fp, i, rsn, eq_pre)
                del positions[sym]
                continue

            est_sn = pos["qty"] * c
            est_sc = calc_sell_cost(est_sn, slippage, dp_charge)
            cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
            net_r = (est_sn - est_sc - cb) / cb if cb > 0 else 0.0

            if pyramid and not pos["pyramided"] and net_r >= pyramid_add_ret:
                pending_adds.append(sym)

            if use_2stg:
                if pos["stage"] == 0 and net_r >= 0.20:
                    pos["stage"] = 1
                    pos["below_ma_streak"] = 0
                if pos["stage"] == 1 and net_r >= 0.50:
                    pos["stage"] = 2
                    pos["below_ma_streak"] = 0

            if pos["stage"] == 0:
                ma50 = s["sma50"][i]
                if np.isfinite(ma50):
                    if c < ma50:
                        pos["below_ma_streak"] += 1
                        if pos["below_ma_streak"] >= 2 or c <= ma50 * 0.98:
                            pos["pending_exit"] = True
                            pos["exit_reason"] = "50DMA_EXIT"
                            continue
                    else:
                        pos["below_ma_streak"] = 0
            else:
                d_low = s["low25"][i] if pos["stage"] == 1 else s["low50"][i]
                if np.isfinite(d_low) and c < d_low:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = f"CUSH{pos['stage']}_DONCH"
                    continue

        # 3. ScoreFade 45% (Stage 0 only)
        ranked_today = daily_ranked[i]
        top_repl = 0.0
        for sc, cand in ranked_today:
            if cand not in positions:
                top_repl = sc
                break

        for sym, pos in positions.items():
            if pos["pending_exit"] or pos["stage"] > 0 or (i - pos["entry_idx"]) < 5:
                continue
            cur_sc = stocks[sym][score_key][i]
            if (not np.isfinite(cur_sc)) or (cur_sc <= 0.0) or (top_repl > 0.0 and cur_sc < 0.45 * top_repl):
                pos["pending_exit"] = True
                pos["exit_reason"] = "SCORE_FADE"

        # 4. EOD NAV & Single-Position Cap Enforcement
        pos_vals = {}
        tot_inv = 0.0
        for s_k, p in positions.items():
            c_px = stocks[s_k]["close"][i] if np.isfinite(stocks[s_k]["close"][i]) else p["entry_px"]
            v = p["qty"] * c_px
            pos_vals[s_k] = (v, c_px)
            tot_inv += v
        eod_nav = cash + tot_inv
        nav[step] = eod_nav

        if max_pos_wt > 0.0 and i < end_idx and eod_nav > 0:
            cap_rupees = max_pos_wt * eod_nav
            for s_k, (v, c_px) in pos_vals.items():
                pos = positions[s_k]
                if pos["pending_exit"] or c_px <= 0:
                    continue
                if v > cap_rupees * 1.02:
                    trim_q = int((v - cap_rupees) // c_px)
                    if 0 < trim_q < pos["qty"]:
                        pos["pending_trim_qty"] = trim_q

        # 5. EOD Entry Scan (with optional Breadth Gate / Breadth-Scaled Slots)
        if i == end_idx or not nifty_ok[i]:
            continue
        cur_b = float(breadth_pct[i])
        if min_breadth is not None and cur_b < float(min_breadth):
            continue

        eff_max_slots = max_slots
        if breadth_scale:
            if cur_b < 35.0:
                eff_max_slots = 0
            elif cur_b < 50.0:
                eff_max_slots = max(1, int(round(max_slots * 0.60)))

        staying = {sym for sym, p in positions.items() if not p["pending_exit"]}
        open_slots = eff_max_slots - len(staying)
        if open_slots > 0:
            scnt: dict[str, int] = {}
            for sym in staying:
                sec = sector_map.get(sym, "Unknown")
                if sec != "Unknown":
                    scnt[sec] = scnt.get(sec, 0) + 1
            chosen: list[tuple[str, float, float]] = []
            base_wt = (0.50 / max_slots) if pyramid else (1.0 / max_slots)
            for sc_v, sym in ranked_today:
                if sym in positions:
                    continue
                sec = sector_map.get(sym, "Unknown")
                if sec != "Unknown" and scnt.get(sec, 0) >= max_per_sector:
                    continue
                chosen.append((sym, sc_v, base_wt))
                if sec != "Unknown":
                    scnt[sec] = scnt.get(sec, 0) + 1
                if len(chosen) >= open_slots:
                    break
            pending_buys = chosen

    # Mark-to-market open positions at end_idx
    final_eq = nav[-1]
    for sym, pos in list(positions.items()):
        c_end = stocks[sym]["close"][end_idx]
        if not np.isfinite(c_end) or c_end <= 0:
            c_end = pos["entry_px"]
        _ = book_sale(sym, pos, pos["qty"], c_end, end_idx, "OPEN_MTM", final_eq, is_open_mtm=True)

    return {"nav": pd.Series(nav, index=win_dates), "trades_df": pd.DataFrame(trades)}


def calc_structural_metrics(res: dict) -> dict:
    nav, tr = res["nav"], res["trades_df"]
    yrs = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    tot_m = float(nav.iloc[-1] / nav.iloc[0])
    cagr = (tot_m ** (1.0 / yrs) - 1.0) * 100.0
    rets = nav.pct_change().fillna(0.0)
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1.0).min()) * 100.0

    q_end = nav.groupby(nav.index.to_period("Q")).last().dropna()
    q_rets = q_end.pct_change().dropna() * 100.0
    neg_q_nav = int((q_rets < 0.0).sum())
    worst_q_nav = round(float(q_rets.min()), 2) if len(q_rets) else 0.0

    neg_q_real = 0
    cagr_ex3 = cagr
    top1_pnl_pct, top5_pnl_pct = 0.0, 0.0
    stop20d_rate, win_rate, re60 = 0.0, 0.0, 0

    if not tr.empty:
        real_tr = tr[~tr["is_open_mtm"]].copy()
        if not real_tr.empty:
            real_tr["qtr"] = pd.to_datetime(real_tr["exit_date"]).dt.to_period("Q")
            neg_q_real = int((real_tr.groupby("qtr")["net_pnl"].sum() < 0.0).sum())

        sym_pnl = tr.groupby("symbol")["net_pnl"].sum().sort_values(ascending=False)
        tot_pnl = float(sym_pnl.sum())
        if tot_pnl > 0 and len(sym_pnl) > 0:
            top1_pnl_pct = round(float(sym_pnl.iloc[0]) / tot_pnl * 100.0, 1)
            top5_pnl_pct = round(float(sym_pnl.iloc[:5].sum()) / tot_pnl * 100.0, 1)

        agg = tr.groupby("trade_id", as_index=False).agg(
            symbol=("symbol", "first"),
            entry_date=("entry_date", "min"),
            exit_date=("exit_date", "max"),
            hold_days=("hold_days", "max"),
            net_pnl=("net_pnl", "sum"),
            port_mult=("port_mult", lambda x: float(np.prod(x.to_numpy()))),
        )
        if len(agg) > 3:
            t3m = float(np.prod(agg.nlargest(3, "port_mult")["port_mult"].clip(lower=1.0).to_numpy()))
            cagr_ex3 = (max(tot_m / t3m, 1e-6) ** (1.0 / yrs) - 1.0) * 100.0

        win_rate = round(float((agg["net_pnl"] > 0).mean()) * 100.0, 1)
        stop20d_rate = round(float(((agg["hold_days"] <= 20) & (agg["net_pnl"] <= 0)).mean()) * 100.0, 1)

        for _, g in agg.sort_values(["symbol", "entry_date"]).groupby("symbol"):
            if len(g) < 2:
                continue
            ed, xd = g["entry_date"].to_numpy(), g["exit_date"].to_numpy()
            for k in range(len(g) - 1):
                if 0 <= int((ed[k + 1] - xd[k]) / np.timedelta64(1, "D")) <= 60:
                    re60 += 1

    return {
        "cagr": round(cagr, 2),
        "dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "ex3": round(cagr_ex3, 2),
        "top1_pct": top1_pnl_pct,
        "top5_pct": top5_pnl_pct,
        "stop20d_pct": stop20d_rate,
        "win_rate": win_rate,
        "re60": re60,
        "neg_q_nav": neg_q_nav,
        "worst_q_nav": worst_q_nav,
        "neg_q_real": neg_q_real,
    }


def get_structural_specs() -> list[tuple[str, str, dict]]:
    return [
        # Benchmarks
        ("0_Baseline", "00_BASELINE_MOM_V4", {"use_2stg": False, "max_slots": 10, "max_per_sector": 2, "max_pos_wt": 0.20}),
        ("0_Champion", "01_2STG_20D25_50D50_C20", {"use_2stg": True, "max_slots": 10, "max_per_sector": 2, "max_pos_wt": 0.20}),
        # 1. Anti-Extension & Skip-Month Entry
        ("1_AntiExtend", "ext_max1.15_sma50", {"use_2stg": True, "max_dist_sma50": 1.15}),
        ("1_AntiExtend", "ext_max1.20_sma50", {"use_2stg": True, "max_dist_sma50": 1.20}),
        ("1_AntiExtend", "rank_skip1m", {"use_2stg": True, "score_key": "mom_score_skip1m"}),
        ("1_AntiExtend", "skip1m_plus_ext120", {"use_2stg": True, "score_key": "mom_score_skip1m", "max_dist_sma50": 1.20}),
        # 2. Inverse-ATR Sizing, Vol-Matched Stop & Pyramiding
        ("2_InvATR_Size", "inv_atr_sl2.5x", {"use_2stg": True, "inv_atr": True, "atr_sl_mult": 2.5, "risk_per_trade": 0.01}),
        ("2_InvATR_Size", "inv_atr_sl3.0x", {"use_2stg": True, "inv_atr": True, "atr_sl_mult": 3.0, "risk_per_trade": 0.01}),
        ("2_InvATR_Size", "pyramid_50_50_at5", {"use_2stg": True, "pyramid": True, "pyramid_add_ret": 0.05}),
        # 3. Wider Basket + Tighter Single-Stock Cap
        ("3_WiderBasket", "slots15_cap12", {"use_2stg": True, "max_slots": 15, "max_per_sector": 3, "max_pos_wt": 0.12}),
        ("3_WiderBasket", "slots15_cap10", {"use_2stg": True, "max_slots": 15, "max_per_sector": 3, "max_pos_wt": 0.10}),
        ("3_WiderBasket", "slots20_cap10", {"use_2stg": True, "max_slots": 20, "max_per_sector": 4, "max_pos_wt": 0.10}),
        # 4. Higher Liquidity Quality Floor
        ("4_Liquidity", "liq_min_25cr", {"use_2stg": True, "min_liq_cr": 25.0}),
        ("4_Liquidity", "liq_min_50cr", {"use_2stg": True, "min_liq_cr": 50.0}),
        # 5. Universe Breadth Regime Gate
        ("5_BreadthGate", "breadth_ge_40pct", {"use_2stg": True, "min_breadth": 40.0}),
        ("5_BreadthGate", "breadth_ge_50pct", {"use_2stg": True, "min_breadth": 50.0}),
        ("5_BreadthGate", "breadth_scaled_slots", {"use_2stg": True, "breadth_scale": True}),
        # 6. Clean Structural Combos
        ("6_CleanCombo", "combo_15s_c12_ext120", {"use_2stg": True, "max_slots": 15, "max_per_sector": 3, "max_pos_wt": 0.12, "max_dist_sma50": 1.20}),
        ("6_CleanCombo", "combo_15s_c12_invatr", {"use_2stg": True, "max_slots": 15, "max_per_sector": 3, "max_pos_wt": 0.12, "inv_atr": True, "atr_sl_mult": 2.5, "risk_per_trade": 0.008}),
    ]


def plot_structural_chart(lb: pd.DataFrame, title_tag: str, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(18, 8.5), sharey=True)
    fig.suptitle(f"Step 4M: Mom V4 Structural Fix Lab ({title_tag})", fontsize=13, fontweight="bold")

    y = np.arange(len(lb))
    cols = [
        "#ff5252" if f == "0_Baseline" else ("#ffd54f" if f == "0_Champion" else ("#00e676" if g == 5 else "#29b6f6"))
        for f, g in zip(lb["family"], lb["gates_vs_base"])
    ]
    lbls = [f"{r.variant} [{r.gates_vs_base}/5]" if not r.family.startswith("0_") else r.variant for r in lb.itertuples(index=False)]

    ax1 = axes[0]
    ax1.barh(y, lb["oos_cagr"], color=cols, height=0.65)
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Holdout 2024–26 CAGR (%)")
    ax1.set_title("1. Holdout CAGR (Green = 5/5 Gates)")
    ax1.grid(axis="x", alpha=0.2)

    ax2 = axes[1]
    ax2.barh(y, lb["top5_pnl_pct"], color="#ab47bc", height=0.65, alpha=0.85, label="Top-5 Symbols % PnL")
    ax2.barh(y, lb["top1_pnl_pct"], color="#ff7043", height=0.40, alpha=0.95, label="Top-1 Symbol % PnL")
    ax2.axvline(50.0, color="#ffffff", linestyle="--", linewidth=1.0, alpha=0.5)
    ax2.set_xlabel("Share of Full-Period Net P&L (%)")
    ax2.set_title("2. Concentration (Lower = Better Breadth)")
    ax2.grid(axis="x", alpha=0.2)
    ax2.legend(fontsize=8, loc="lower right")

    ax3 = axes[2]
    ax3.barh(y, lb["stop20d_pct"], color="#26c6da", height=0.65, alpha=0.85)
    ax3.set_xlabel("Trades Dying in <=20d (%)")
    ax3.set_title("3. Early Stop-Out Rate (Lower = Cleaner)")
    ax3.grid(axis="x", alpha=0.2)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4M: Mom V4 Structural Fix Lab.")
    parser.add_argument("--exclude-symbols", default="", help="Optional comma-separated symbols to exclude (e.g. CUPID)")
    parser.add_argument("--slippage", type=float, default=0.0015)
    parser.add_argument("--stress-slippage", type=float, default=0.0025)
    args = parser.parse_args()

    excl_set = {s.strip().upper() for s in args.exclude_symbols.split(",") if s.strip()}
    bench, stocks, sector_map, breadth_pct = load_market_data("2020-01-01", exclude_syms=excl_set)
    dates = pd.DatetimeIndex(bench["date"])

    train_mask = (dates >= pd.Timestamp("2020-01-01")) & (dates <= pd.Timestamp("2023-12-31"))
    oos_mask = dates >= pd.Timestamp("2024-01-01")
    ts, te = int(np.where(train_mask)[0][0]), int(np.where(train_mask)[0][-1])
    os_, oe = int(np.where(oos_mask)[0][0]), int(np.where(oos_mask)[0][-1])
    fs, fe = 0, len(dates) - 1

    rank_cache: dict[tuple, list[list[tuple[float, str]]]] = {}

    def get_ranked(cfg: dict) -> list[list[tuple[float, str]]]:
        key = (
            str(cfg.get("score_key", "mom_score")),
            float(cfg.get("min_liq_cr", 10.0)),
            cfg.get("max_dist_sma50"),
        )
        if key not in rank_cache:
            rank_cache[key] = precompute_rankings(len(bench), stocks, score_key=key[0], min_liq_cr=key[1], max_dist_sma50=key[2])
        return rank_cache[key]

    def eval_spec(cfg: dict, slip: float) -> tuple[dict, dict, dict]:
        dr = get_ranked(cfg)
        m_tr = calc_structural_metrics(run_structural_sim(bench, stocks, sector_map, breadth_pct, dr, ts, te, cfg, slippage=slip))
        m_oo = calc_structural_metrics(run_structural_sim(bench, stocks, sector_map, breadth_pct, dr, os_, oe, cfg, slippage=slip))
        m_fu = calc_structural_metrics(run_structural_sim(bench, stocks, sector_map, breadth_pct, dr, fs, fe, cfg, slippage=slip))
        return m_tr, m_oo, m_fu

    specs = get_structural_specs()
    base_cfg = specs[0][2]
    b_tr, b_oo, b_fu = eval_spec(base_cfg, args.slippage)
    dr_base = get_ranked(base_cfg)
    bs_tr = calc_structural_metrics(run_structural_sim(bench, stocks, sector_map, breadth_pct, dr_base, ts, te, base_cfg, slippage=args.stress_slippage))
    bs_oo = calc_structural_metrics(run_structural_sim(bench, stocks, sector_map, breadth_pct, dr_base, os_, oe, base_cfg, slippage=args.stress_slippage))

    rows = []
    for fam, name, cfg in specs:
        if fam == "0_Baseline":
            m_tr, m_oo, m_fu = b_tr, b_oo, b_fu
            gp, g_str = 0, "BASE"
        else:
            m_tr, m_oo, m_fu = eval_spec(cfg, args.slippage)
            dr = get_ranked(cfg)
            ms_tr = calc_structural_metrics(run_structural_sim(bench, stocks, sector_map, breadth_pct, dr, ts, te, cfg, slippage=args.stress_slippage))
            ms_oo = calc_structural_metrics(run_structural_sim(bench, stocks, sector_map, breadth_pct, dr, os_, oe, cfg, slippage=args.stress_slippage))

            g1 = (m_tr["cagr"] > b_tr["cagr"]) and (m_oo["cagr"] > b_oo["cagr"])
            g2 = (m_tr["dd"] >= b_tr["dd"] - 1.0) and (m_oo["dd"] >= b_oo["dd"] - 1.0)
            g3 = (ms_tr["cagr"] > bs_tr["cagr"]) and (ms_oo["cagr"] > bs_oo["cagr"])
            g4 = (m_tr["ex3"] > b_tr["ex3"]) and (m_oo["ex3"] > b_oo["ex3"])
            g5 = m_fu["re60"] < b_fu["re60"]
            gp = int(g1) + int(g2) + int(g3) + int(g4) + int(g5)
            g_str = f"{'P' if g1 else 'F'}{'P' if g2 else 'F'}{'P' if g3 else 'F'}{'P' if g4 else 'F'}{'P' if g5 else 'F'}"

        rows.append(
            {
                "family": fam,
                "variant": name,
                "train_cagr": m_tr["cagr"], "train_dd": m_tr["dd"],
                "oos_cagr": m_oo["cagr"], "oos_dd": m_oo["dd"], "oos_ex3": m_oo["ex3"],
                "full_cagr": m_fu["cagr"], "full_dd": m_fu["dd"], "full_sharpe": m_fu["sharpe"],
                "top1_pnl_pct": m_fu["top1_pct"], "top5_pnl_pct": m_fu["top5_pct"],
                "stop20d_pct": m_fu["stop20d_pct"], "win_rate": m_fu["win_rate"],
                "reentries_60d": m_fu["re60"],
                "neg_q_nav": m_fu["neg_q_nav"], "worst_q_nav": m_fu["worst_q_nav"], "neg_q_real": m_fu["neg_q_real"],
                "gates_flags": g_str,
                "gates_vs_base": gp,
            }
        )

    lb = pd.DataFrame(rows)
    title_tag = f"Ex-{','.join(sorted(excl_set))}" if excl_set else "Full Universe"

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = ARTIFACTS_DIR / "step4m_structural_fix_leaderboard.csv"
    out_png = ARTIFACTS_DIR / "step4m_structural_fix_chart.png"
    lb.to_csv(out_csv, index=False)
    plot_structural_chart(lb, title_tag, out_png)

    print(f"\n=== STEP 4M: MOM V4 STRUCTURAL FIX LAB [{title_tag}] ({time.time() - t0:.1f}s) ===")
    print(lb.to_string(index=False))
    print(f"\nSaved: {out_csv}, {out_png}")


if __name__ == "__main__":
    main()
