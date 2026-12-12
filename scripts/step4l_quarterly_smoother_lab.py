"""
Step 4L — Quarterly Smoother & New Exit Mechanics Lab (4 New Families, 16 Variants)

Tests 4 genuinely new exit mechanics layered on top of our Step 4J V2 champion
(`2Stg_20D25_50D50` + 20% sleeve cap) to see if we can reduce negative quarters
(like Q1 2026) WITHOUT giving up CAGR, Sharpe, or Ex-Top-3 resilience:

  1. Partial Profit Booking (Scale-Out):
       Sell 33% or 50% of shares once close net return hits +30% or +50%,
       letting the remaining shares ride on the 25d/50d Donchian trail.
  2. Regime-Adaptive Cushion Tightening:
       Keep wide 25d/50d Donchian trail while Nifty > 50 DMA, but automatically
       tighten cushioned positions to 10d/15d/20d/25d lows when Nifty < 50 DMA.
  3. Stagnation / Dead-Money Exit:
       If a cushioned stock fails to print a new 20-day high for 30/40/50 straight
       sessions, exit and rotate capital into fresh leaders.
  4. Volatility-Spike / Blow-Off Tightening:
       When a winner is up >= +50% (or +75%) and its ATR14% spikes >= 1.8x–2.2x
       above entry ATR14%, tighten the trail from 50d Low to 10d/15d Low.

Benchmarked against BOTH:
  - 00_BASELINE_MOM_V4     (Live: -8% SL, 50 DMA, ScoreFade 45%)
  - 01_2STG_20D25_50D50    (Current Cushion Champion)

Outputs (in artifacts/):
  - step4l_new_mechanics_leaderboard.csv
  - step4l_new_mechanics_chart.png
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


def load_market_data(start_date: str = "2020-01-01") -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], dict[str, str]]:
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
        low = df["low"].astype(float)
        prev_c = close.shift(1)

        tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
        atr14 = tr.rolling(14, min_periods=14).mean()
        df["atr14_pct"] = atr14 / close.replace(0.0, np.nan)

        df["sma50"] = close.rolling(50, min_periods=50).mean()
        df["sma200"] = close.rolling(200, min_periods=200).mean()
        for d in (10, 15, 20, 25, 50):
            df[f"low{d}"] = low.rolling(d, min_periods=d).min().shift(1)
        df["high20_prev"] = high.rolling(20, min_periods=20).max().shift(1)
        df["high252"] = high.rolling(252, min_periods=200).max()

        ret_3m = close.pct_change(63)
        ret_6m = close.pct_change(126)
        vol_6m = close.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)
        if has_vol:
            med_to_cr = (close * df["volume"].astype(float)).rolling(20, min_periods=10).median() / 1e7
        else:
            med_to_cr = pd.Series(10.0, index=df.index)

        mom_score = (0.50 * ret_6m + 0.50 * ret_3m) / (vol_6m + 0.05)
        df["mom_score"] = mom_score
        df["qualified"] = (
            (med_to_cr >= 10.0)
            & (close > df["sma50"])
            & (close > df["sma200"])
            & (close >= 0.80 * df["high252"])
            & (ret_6m > 0.0)
            & np.isfinite(mom_score)
        )

        df = df.set_index("date").reindex(date_index)
        if np.isfinite(df["close"].to_numpy(dtype=float)).sum() < 60:
            continue

        fcols = (
            "open", "high", "low", "close", "atr14_pct", "mom_score",
            "sma50", "low10", "low15", "low20", "low25", "low50", "high20_prev",
        )
        rec = {c: df[c].to_numpy(dtype=float) for c in fcols}
        rec["qualified"] = df["qualified"].fillna(False).to_numpy(dtype=bool)
        stocks[sym] = rec

    print(f"Loaded {len(stocks)} stocks across {n_days} days ({date_index[0].date()} -> {date_index[-1].date()}).")
    return bench, stocks, sector_map


def precompute_rankings(
    n_days: int,
    stocks: dict[str, dict[str, np.ndarray]],
    exclude_syms: set[str] | None = None,
) -> list[list[tuple[float, str]]]:
    excl = exclude_syms or set()
    daily_ranked: list[list[tuple[float, str]]] = []
    syms = [s for s in stocks.keys() if s not in excl]
    for i in range(n_days):
        qual = [(float(stocks[sym]["mom_score"][i]), sym) for sym in syms if stocks[sym]["qualified"][i]]
        qual.sort(key=lambda x: x[0], reverse=True)
        daily_ranked.append(qual)
    return daily_ranked


def run_mechanic_sim(
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sector_map: dict[str, str],
    daily_ranked: list[list[tuple[float, str]]],
    start_idx: int,
    end_idx: int,
    cfg: dict,
    max_pos_wt: float | None = 0.20,
    initial_capital: float = 250_000.0,
    max_slots: int = 10,
    max_per_sector: int = 2,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
    cash_yield_pa: float = 0.06,
) -> dict:
    use_2stg = bool(cfg.get("use_2stg", False))
    # 1. Partial Profit Booking (Scale-Out)
    scale_at = cfg.get("scale_at")
    scale_frac = float(cfg.get("scale_frac", 0.0))
    # 2. Regime-Adaptive Tightening (when Nifty < 50 DMA)
    bear_s1_key = cfg.get("bear_s1_key")
    bear_s2_key = cfg.get("bear_s2_key")
    # 3. Stagnation / Dead-Money Exit
    stag_days = cfg.get("stag_days")
    stag_s1_only = bool(cfg.get("stag_s1_only", False))
    # 4. Volatility-Spike / Blow-Off Tightening
    vol_ret_min = cfg.get("vol_ret_min")
    vol_mult = cfg.get("vol_mult")
    vol_tight_key = cfg.get("vol_tight_key", "low10")

    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = pd.DatetimeIndex(bench["date"])
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0

    cash = initial_capital
    positions: dict[str, dict] = {}
    pending_buys: list[tuple[str, float]] = []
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

        # 1A. Pending next-open EXITS, SCALE-OUTS & CAP-TRIMS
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
                rsn = pos["pending_trim_reason"]
                pos["pending_trim_qty"] = 0
                pos["pending_trim_reason"] = ""
                if sq > 0:
                    cash += book_sale(sym, pos, sq, o, i, rsn, eq_pre)

        # 1B. Pending next-open BUYS
        if pending_buys:
            eq_o = cash + sum(
                p["qty"] * (stocks[s]["open"][i] if np.isfinite(stocks[s]["open"][i]) and stocks[s]["open"][i] > 0 else p["entry_px"])
                for s, p in positions.items()
            )
            sb = eq_o / max_slots
            for sym, _ in pending_buys:
                if len(positions) >= max_slots or sym in positions or sym not in stocks:
                    continue
                o = stocks[sym]["open"][i]
                if not np.isfinite(o) or o <= 0:
                    continue
                alloc = min(sb, cash * 0.995)
                qty = int(alloc // (o * (1.0 + 0.0012 + slippage)))
                if qty <= 0:
                    continue
                nt = qty * o
                bc = calc_buy_cost(nt, slippage)
                if nt + bc > cash:
                    continue
                cash -= nt + bc
                atr_p = stocks[sym]["atr14_pct"][i - 1] if i > 0 else stocks[sym]["atr14_pct"][i]
                positions[sym] = {
                    "trade_id": next_tid,
                    "qty": qty,
                    "entry_px": o,
                    "entry_idx": i,
                    "buy_cost": bc,
                    "stop_px": o * 0.92,
                    "entry_atr_pct": float(atr_p) if np.isfinite(atr_p) and atr_p > 0 else 0.03,
                    "stage": 0,
                    "scaled_out": False,
                    "vol_tightened": False,
                    "days_no_high20": 0,
                    "below_ma_streak": 0,
                    "pending_exit": False,
                    "exit_reason": "",
                    "pending_trim_qty": 0,
                    "pending_trim_reason": "",
                }
                next_tid += 1
            pending_buys = []

        # 2. Stops & Technical Exits
        mkt_bull = bool(nifty_ok[i])
        for sym in list(positions.keys()):
            pos = positions[sym]
            s = stocks[sym]
            o, h, l, c = s["open"][i], s["high"][i], s["low"][i], s["close"][i]
            if not np.isfinite(c):
                continue

            # Hard Stop (-8% GTT)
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

            # Two-Stage Cushion Graduation (+20% -> S1, +50% -> S2)
            if use_2stg:
                if pos["stage"] == 0 and net_r >= 0.20:
                    pos["stage"] = 1
                    pos["below_ma_streak"] = 0
                if pos["stage"] == 1 and net_r >= 0.50:
                    pos["stage"] = 2
                    pos["below_ma_streak"] = 0

            # Mechanic 1: Partial Profit Booking (Scale-Out once at +30% or +50%)
            if scale_at is not None and not pos["scaled_out"] and net_r >= scale_at and pos["qty"] >= 2:
                sq = max(1, int(round(pos["qty"] * scale_frac)))
                if sq < pos["qty"]:
                    pos["scaled_out"] = True
                    pos["pending_trim_qty"] = sq
                    pos["pending_trim_reason"] = f"SCALE_{int(scale_frac*100)}_AT{int(scale_at*100)}"

            # Mechanic 3: Stagnation / Dead-Money Exit (no new 20d high for K sessions)
            if stag_days is not None and pos["stage"] > 0:
                h20p = s["high20_prev"][i]
                if np.isfinite(h20p) and np.isfinite(h) and h > h20p:
                    pos["days_no_high20"] = 0
                else:
                    pos["days_no_high20"] += 1
                elig_stag = (pos["stage"] == 1) if stag_s1_only else True
                if elig_stag and pos["days_no_high20"] >= stag_days:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = f"STAG_{stag_days}D"
                    continue

            # Mechanic 4: Volatility-Spike / Blow-Off Tightening
            if vol_ret_min is not None and pos["stage"] > 0 and not pos["vol_tightened"]:
                cur_atr_p = s["atr14_pct"][i]
                if net_r >= vol_ret_min and np.isfinite(cur_atr_p) and cur_atr_p >= vol_mult * pos["entry_atr_pct"]:
                    pos["vol_tightened"] = True

            # Active Trend Exit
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
                if pos["vol_tightened"]:
                    low_key = vol_tight_key
                    rsn_lbl = f"VOL_TIGHT_{low_key.upper()}"
                elif (not mkt_bull) and (bear_s1_key is not None):
                    low_key = bear_s1_key if pos["stage"] == 1 else (bear_s2_key or bear_s1_key)
                    rsn_lbl = f"BEAR_TIGHT_{low_key.upper()}"
                else:
                    low_key = "low25" if pos["stage"] == 1 else "low50"
                    rsn_lbl = f"CUSH{pos['stage']}_{low_key.upper()}"
                d_low = s[low_key][i]
                if np.isfinite(d_low) and c < d_low:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = rsn_lbl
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
            cur_sc = stocks[sym]["mom_score"][i]
            if (not np.isfinite(cur_sc)) or (cur_sc <= 0.0) or (top_repl > 0.0 and cur_sc < 0.45 * top_repl):
                pos["pending_exit"] = True
                pos["exit_reason"] = "SCORE_FADE"

        # 4. EOD NAV & 20% Sleeve Position Cap
        pos_vals = {}
        tot_inv = 0.0
        for s_k, p in positions.items():
            c_px = stocks[s_k]["close"][i] if np.isfinite(stocks[s_k]["close"][i]) else p["entry_px"]
            v = p["qty"] * c_px
            pos_vals[s_k] = (v, c_px)
            tot_inv += v
        eod_nav = cash + tot_inv
        nav[step] = eod_nav

        if max_pos_wt is not None and max_pos_wt > 0.0 and i < end_idx and eod_nav > 0:
            cap_rupees = max_pos_wt * eod_nav
            for s_k, (v, c_px) in pos_vals.items():
                pos = positions[s_k]
                if pos["pending_exit"] or pos["pending_trim_qty"] > 0 or c_px <= 0:
                    continue
                if v > cap_rupees * 1.02:
                    trim_q = int((v - cap_rupees) // c_px)
                    if 0 < trim_q < pos["qty"]:
                        pos["pending_trim_qty"] = trim_q
                        pos["pending_trim_reason"] = "POS_CAP_TRIM"

        # 5. EOD Entry Scan
        if i == end_idx or not mkt_bull:
            continue
        staying = {sym for sym, p in positions.items() if not p["pending_exit"]}
        open_slots = max_slots - len(staying)
        if open_slots > 0:
            scnt: dict[str, int] = {}
            for sym in staying:
                sec = sector_map.get(sym, "Unknown")
                if sec != "Unknown":
                    scnt[sec] = scnt.get(sec, 0) + 1
            chosen: list[tuple[str, float]] = []
            for sc_v, sym in ranked_today:
                if sym in positions:
                    continue
                sec = sector_map.get(sym, "Unknown")
                if sec != "Unknown" and scnt.get(sec, 0) >= max_per_sector:
                    continue
                chosen.append((sym, sc_v))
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


def calc_metrics(res: dict) -> dict:
    nav, tr = res["nav"], res["trades_df"]
    yrs = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    tot_m = float(nav.iloc[-1] / nav.iloc[0])
    cagr = (tot_m ** (1.0 / yrs) - 1.0) * 100.0
    rets = nav.pct_change().fillna(0.0)
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1.0).min()) * 100.0

    # Negative NAV quarters & worst quarter (pandas 1.x/2.x/3.x safe)
    q_end = nav.groupby(nav.index.to_period("Q")).last().dropna()
    q_rets = q_end.pct_change().dropna() * 100.0
    neg_q_nav = int((q_rets < 0.0).sum())
    worst_q_nav = round(float(q_rets.min()), 2) if len(q_rets) else 0.0

    # Negative realised quarters (closed + trims, excluding OPEN_MTM)
    neg_q_real = 0
    if not tr.empty:
        real_tr = tr[~tr["is_open_mtm"]].copy()
        if not real_tr.empty:
            real_tr["qtr"] = pd.to_datetime(real_tr["exit_date"]).dt.to_period("Q")
            q_pnl = real_tr.groupby("qtr")["net_pnl"].sum()
            neg_q_real = int((q_pnl < 0.0).sum())

    cagr_ex3 = cagr
    re60 = 0
    if not tr.empty:
        agg = tr.groupby("trade_id", as_index=False).agg(
            symbol=("symbol", "first"),
            entry_date=("entry_date", "min"),
            exit_date=("exit_date", "max"),
            port_mult=("port_mult", lambda x: float(np.prod(x.to_numpy()))),
        )
        if len(agg) > 3:
            t3m = float(np.prod(agg.nlargest(3, "port_mult")["port_mult"].clip(lower=1.0).to_numpy()))
            cagr_ex3 = (max(tot_m / t3m, 1e-6) ** (1.0 / yrs) - 1.0) * 100.0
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
        "re60": re60,
        "neg_q_nav": neg_q_nav,
        "worst_q_nav": worst_q_nav,
        "neg_q_real": neg_q_real,
    }


def get_16_new_variants() -> list[tuple[str, str, dict]]:
    base_2stg = {"use_2stg": True}
    return [
        # 1. Partial Profit Booking (Scale-Out)
        ("1_ScaleOut", "scale33_at30", {**base_2stg, "scale_at": 0.30, "scale_frac": 0.33}),
        ("1_ScaleOut", "scale50_at30", {**base_2stg, "scale_at": 0.30, "scale_frac": 0.50}),
        ("1_ScaleOut", "scale33_at50", {**base_2stg, "scale_at": 0.50, "scale_frac": 0.33}),
        ("1_ScaleOut", "scale50_at50", {**base_2stg, "scale_at": 0.50, "scale_frac": 0.50}),
        # 2. Regime-Adaptive Tightening (Nifty < 50 DMA)
        ("2_RegimeTight", "bear_tight_15d", {**base_2stg, "bear_s1_key": "low15", "bear_s2_key": "low15"}),
        ("2_RegimeTight", "bear_tight_20d", {**base_2stg, "bear_s1_key": "low20", "bear_s2_key": "low20"}),
        ("2_RegimeTight", "bear_s1_10d_s2_20d", {**base_2stg, "bear_s1_key": "low10", "bear_s2_key": "low20"}),
        ("2_RegimeTight", "bear_s1_15d_s2_25d", {**base_2stg, "bear_s1_key": "low15", "bear_s2_key": "low25"}),
        # 3. Stagnation / Dead-Money Exit
        ("3_Stagnation", "stag_30d_all", {**base_2stg, "stag_days": 30, "stag_s1_only": False}),
        ("3_Stagnation", "stag_40d_all", {**base_2stg, "stag_days": 40, "stag_s1_only": False}),
        ("3_Stagnation", "stag_50d_all", {**base_2stg, "stag_days": 50, "stag_s1_only": False}),
        ("3_Stagnation", "stag_30d_s1_only", {**base_2stg, "stag_days": 30, "stag_s1_only": True}),
        # 4. Volatility-Spike / Blow-Off Tightening
        ("4_VolBlowOff", "vol_1.8x_at50_d10", {**base_2stg, "vol_ret_min": 0.50, "vol_mult": 1.8, "vol_tight_key": "low10"}),
        ("4_VolBlowOff", "vol_2.0x_at50_d10", {**base_2stg, "vol_ret_min": 0.50, "vol_mult": 2.0, "vol_tight_key": "low10"}),
        ("4_VolBlowOff", "vol_2.0x_at50_d15", {**base_2stg, "vol_ret_min": 0.50, "vol_mult": 2.0, "vol_tight_key": "low15"}),
        ("4_VolBlowOff", "vol_2.2x_at75_d10", {**base_2stg, "vol_ret_min": 0.75, "vol_mult": 2.2, "vol_tight_key": "low10"}),
    ]


def plot_results(lb: pd.DataFrame, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7.5), sharey=True)
    fig.suptitle("Step 4L: 4 New Exit Mechanics vs Baseline & 2Stg_20D25_50D50 (20% Sleeve Cap)", fontsize=13, fontweight="bold")

    y = np.arange(len(lb))
    cols1 = [
        "#ff5252" if f == "0_Baseline" else ("#ffd54f" if f == "0_Champion" else ("#00e676" if g == 5 else "#29b6f6"))
        for f, g in zip(lb["family"], lb["gates_vs_base"])
    ]

    ax1.barh(y, lb["oos_cagr"], color=cols1, height=0.65)
    ax1.set_yticks(y)
    ax1.set_yticklabels(
        [f"{r.variant} [{r.gates_vs_base}/5]" if not r.family.startswith("0_") else r.variant for r in lb.itertuples(index=False)],
        fontsize=8.5,
    )
    ax1.invert_yaxis()
    ax1.set_xlabel("Holdout 2024–26 CAGR (%)")
    ax1.set_title("Holdout CAGR (Green = 5/5 Honest Gates vs Baseline)")
    ax1.grid(axis="x", alpha=0.2)

    h = 0.35
    ax2.barh(y - h / 2, lb["neg_q_nav"], height=h, label="Negative NAV Quarters (Full)", color="#ab47bc")
    ax2.barh(y + h / 2, lb["neg_q_real"], height=h, label="Negative Realised Quarters (Full)", color="#ff7043")
    ax2.set_xlabel("Count of Negative Quarters (Lower = Smoother)")
    ax2.set_title("Quarterly Smoothness (NAV & Realised)")
    ax2.grid(axis="x", alpha=0.2)
    ax2.legend(fontsize=8.5, loc="lower right")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4L: 4 New Exit Mechanics Lab.")
    parser.add_argument("--pos-cap", type=float, default=0.20)
    parser.add_argument("--exclude-symbols", default="")
    parser.add_argument("--slippage", type=float, default=0.0015)
    parser.add_argument("--stress-slippage", type=float, default=0.0025)
    args = parser.parse_args()

    cap_wt = args.pos_cap if args.pos_cap > 0.0 else None
    excl_set = {s.strip().upper() for s in args.exclude_symbols.split(",") if s.strip()}

    bench, stocks, sector_map = load_market_data("2020-01-01")
    daily_ranked = precompute_rankings(len(bench), stocks, exclude_syms=excl_set)
    dates = pd.DatetimeIndex(bench["date"])

    train_mask = (dates >= pd.Timestamp("2020-01-01")) & (dates <= pd.Timestamp("2023-12-31"))
    oos_mask = dates >= pd.Timestamp("2024-01-01")
    ts, te = int(np.where(train_mask)[0][0]), int(np.where(train_mask)[0][-1])
    os_, oe = int(np.where(oos_mask)[0][0]), int(np.where(oos_mask)[0][-1])
    fs, fe = 0, len(dates) - 1

    def eval_cfg(cfg: dict, slip: float) -> tuple[dict, dict, dict]:
        m_tr = calc_metrics(run_mechanic_sim(bench, stocks, sector_map, daily_ranked, ts, te, cfg, max_pos_wt=cap_wt, slippage=slip))
        m_oo = calc_metrics(run_mechanic_sim(bench, stocks, sector_map, daily_ranked, os_, oe, cfg, max_pos_wt=cap_wt, slippage=slip))
        m_fu = calc_metrics(run_mechanic_sim(bench, stocks, sector_map, daily_ranked, fs, fe, cfg, max_pos_wt=cap_wt, slippage=slip))
        return m_tr, m_oo, m_fu

    b_tr, b_oo, b_fu = eval_cfg({}, args.slippage)
    bs_tr = calc_metrics(run_mechanic_sim(bench, stocks, sector_map, daily_ranked, ts, te, {}, max_pos_wt=cap_wt, slippage=args.stress_slippage))
    bs_oo = calc_metrics(run_mechanic_sim(bench, stocks, sector_map, daily_ranked, os_, oe, {}, max_pos_wt=cap_wt, slippage=args.stress_slippage))

    all_specs = [
        ("0_Baseline", "00_BASELINE_MOM_V4", {}),
        ("0_Champion", "01_2STG_20D25_50D50", {"use_2stg": True}),
    ] + get_16_new_variants()

    rows = []
    for fam, name, cfg in all_specs:
        if fam == "0_Baseline":
            m_tr, m_oo, m_fu = b_tr, b_oo, b_fu
            gp = 0
            g_str = "BASE"
        else:
            m_tr, m_oo, m_fu = eval_cfg(cfg, args.slippage)
            ms_tr = calc_metrics(run_mechanic_sim(bench, stocks, sector_map, daily_ranked, ts, te, cfg, max_pos_wt=cap_wt, slippage=args.stress_slippage))
            ms_oo = calc_metrics(run_mechanic_sim(bench, stocks, sector_map, daily_ranked, os_, oe, cfg, max_pos_wt=cap_wt, slippage=args.stress_slippage))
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
                "reentries_60d": m_fu["re60"],
                "neg_q_nav": m_fu["neg_q_nav"], "worst_q_nav": m_fu["worst_q_nav"], "neg_q_real": m_fu["neg_q_real"],
                "gates_flags": g_str,
                "gates_vs_base": gp,
            }
        )

    lb = pd.DataFrame(rows)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = ARTIFACTS_DIR / "step4l_new_mechanics_leaderboard.csv"
    out_png = ARTIFACTS_DIR / "step4l_new_mechanics_chart.png"
    lb.to_csv(out_csv, index=False)
    plot_results(lb, out_png)

    print(f"\n=== STEP 4L: 4 NEW EXIT MECHANICS LAB (Cap {int(args.pos_cap*100)}%, Excl={args.exclude_symbols or 'NONE'}) — {time.time() - t0:.1f}s ===")
    print(lb.to_string(index=False))
    print(f"\nSaved: {out_csv}, {out_png}")


if __name__ == "__main__":
    main()
