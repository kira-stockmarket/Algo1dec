"""
Step 4J (Upgraded V2) — Honest 72-Variation Cushion Robustness Lab

Upgrades the original 66-variation Cushion lab with:
  1. Honest Single-Position Cap (--pos-cap 0.20 default = 20% sleeve / ~10% dual-sleeve
     portfolio; set 0.0 for uncapped). Excess shares trimmed at next open with exact
     Zerodha delivery sell costs + ₹15.93 DP.
  2. Honest Open-Position Attribution in Gate 4 (Ex-Top-1 & Ex-Top-3): Marks all open
     positions at window end to market and merges partial cap-trims + final exit/open
     under one trade_id so open monsters (e.g., CUPID) never slip past Gate 4.
  3. Optional Symbol Exclusion (--exclude-symbols CUPID) for Ex-CUPID stress runs.
  4. 72 Systematic Cushion Variations Across 6 Grids (including new Donchian, Chandelier
     ATR, Two-Stage Progressive, High-Water Trail, and Keltner/Weekly cushions):
       - Grid 1 (20): Donchian Lowest-Low 5x4 — [15, 20, 25, 30, 35%] x Low [20, 30, 40, 50d]
       - Grid 2 (16): Core Slow SMA 4x4       — [20, 25, 30, 35%] x SMA [100, 125, 150, 200d]
       - Grid 3 (12): Chandelier ATR Trail    — [20, 25, 30%] x (High22 - [3.0, 3.5, 4.0, 4.5]*ATR14)
       - Grid 4 ( 8): Two-Stage Progressive   — Stage 1 (+20/+25%) -> fast cushion; Stage 2 (+50/+75%) -> slow cushion
       - Grid 5 ( 8): HW Trail & BE-Stop Lock — High-Water close trails (-15/-18/-22%) & BE-lock hybrids
       - Grid 6 ( 8): Keltner, EMA & Weekly   — Keltner lower bands, Slow EMA, & Friday-close Weekly SMAs

5 Honest Adoption Gates (vs Capped Live Mom V4 Baseline):
  - G1_CAGR      : Higher CAGR in BOTH 2020-23 (Train) AND 2024-26 (Holdout)
  - G2_MaxDD     : MaxDD <= 1.0pp worse in BOTH periods
  - G3_Slip25    : Higher CAGR at 25 bps stress slippage in BOTH periods
  - G4_Top3_Incl : Higher CAGR after removing Top 3 trades (CLOSED + OPEN MTM) in BOTH periods
  - G5_Churn     : Fewer 60-day same-stock re-entries than Baseline (Full period)

Outputs (in artifacts/):
  - step4j_cushion_72_leaderboard.csv
  - step4j_cushion_72_plateau_summary.csv
  - step4j_cushion_72_chart.png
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
        prev_c = close.shift(1)

        tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
        atr14 = tr.rolling(14, min_periods=14).mean()
        df["atr14"] = atr14

        for w in (50, 75, 100, 125, 150, 200):
            df[f"sma{w}"] = close.rolling(w, min_periods=w).mean()
        for w in (50, 100, 125):
            df[f"ema{w}"] = close.ewm(span=w, adjust=False, min_periods=w).mean()
        for d in (20, 25, 30, 40, 50):
            df[f"low{d}"] = low.rolling(d, min_periods=d).min().shift(1)

        df["high22"] = high.rolling(22, min_periods=22).max()
        df["high252"] = high.rolling(252, min_periods=200).max()
        df["kelt50_15"] = df["ema50"] - 1.5 * atr14
        df["kelt50_20"] = df["ema50"] - 2.0 * atr14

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
            "open", "high", "low", "close", "atr14", "mom_score",
            "sma50", "sma75", "sma100", "sma125", "sma150", "sma200",
            "ema50", "ema100", "ema125",
            "low20", "low25", "low30", "low40", "low50",
            "high22", "kelt50_15", "kelt50_20",
        )
        rec = {c: df[c].to_numpy(dtype=float) for c in fcols}
        rec["qualified"] = df["qualified"].fillna(False).to_numpy(dtype=bool)
        stocks[sym] = rec

    print(f"Loaded {len(stocks)} stocks across {n_days} days ({date_index[0].date()} -> {date_index[-1].date()}).")
    return bench, stocks, sector_map, is_week_end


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


def run_honest_cushion(
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sector_map: dict[str, str],
    is_week_end: np.ndarray,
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
    """
    Honest Mom V4 engine supporting:
      - Stage 1 Cushion (`cush_thresh`, `cush_type`, `cush_key`, `cush_param`)
      - Optional Stage 2 Progressive Cushion (`stage2_thresh`, `stage2_type`, `stage2_key`)
      - Optional Break-Even Stop Lock (`be_lock`: bool)
      - Optional Single-Position Cap (`max_pos_wt`, trims > cap*1.02 at next open)
      - Full trade_id aggregation INCLUDING open MTM positions at window end
    """
    cush_thresh = cfg.get("cush_thresh")
    cush_type = cfg.get("cush_type", "ma")
    cush_key = cfg.get("cush_key", "sma50")
    cush_param = float(cfg.get("cush_param", 0.0))

    s2_thresh = cfg.get("stage2_thresh")
    s2_type = cfg.get("stage2_type")
    s2_key = cfg.get("stage2_key")

    be_lock = bool(cfg.get("be_lock", False))

    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = pd.DatetimeIndex(bench["date"])
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0
    sell_var_rate = 0.0010 + 0.000035 * 1.18 + slippage

    cash = initial_capital
    positions: dict[str, dict] = {}
    pending_buys: list[tuple[str, float]] = []
    trades: list[dict] = []
    next_tid = 1
    cap_trims_count = 0

    win_len = end_idx - start_idx + 1
    nav = np.zeros(win_len, dtype=float)
    max_wt_seen = np.zeros(win_len, dtype=float)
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

    def check_cushion_exit(pos: dict, s: dict, i: int, c: float, wk_end: bool, mode: str, key: str, param: float) -> bool:
        if mode == "ma":
            ma_now = s[key][i]
            if np.isfinite(ma_now):
                if c < ma_now:
                    pos["below_ma_streak"] += 1
                    if pos["below_ma_streak"] >= 2 or c <= ma_now * 0.98:
                        return True
                else:
                    pos["below_ma_streak"] = 0
        elif mode == "donch":
            d_low = s[key][i]
            if np.isfinite(d_low) and c < d_low:
                return True
        elif mode == "chand":
            h22, atr = s["high22"][i], s["atr14"][i]
            if np.isfinite(h22) and np.isfinite(atr) and c < (h22 - param * atr):
                return True
        elif mode == "hw_trail":
            if c <= pos["highest_close"] * (1.0 - param):
                return True
        elif mode == "kelt":
            band = s[key][i]
            if np.isfinite(band) and c < band:
                return True
        elif mode == "wk_ma":
            if wk_end:
                w_ma = s[key][i]
                if np.isfinite(w_ma) and c < w_ma:
                    return True
        return False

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
                    cap_trims_count += 1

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
                be_px = (nt + bc + dp_charge) / (qty * (1.0 - sell_var_rate))
                positions[sym] = {
                    "trade_id": next_tid,
                    "qty": qty,
                    "entry_px": o,
                    "entry_idx": i,
                    "buy_cost": bc,
                    "stop_px": o * 0.92,
                    "be_px": be_px,
                    "highest_close": o,
                    "stage": 0,  # 0=base, 1=cushioned, 2=stage2 cushioned
                    "below_ma_streak": 0,
                    "pending_exit": False,
                    "exit_reason": "",
                    "pending_trim_qty": 0,
                }
                next_tid += 1
            pending_buys = []

        # 2. Stops & Trend Exits
        wk_end = bool(is_week_end[i])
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

            if c > pos["highest_close"]:
                pos["highest_close"] = c

            # Check Stage 1 & Stage 2 Cushion Graduation on EOD close net return
            if cush_thresh is not None and (pos["stage"] == 0 or (s2_thresh is not None and pos["stage"] < 2)):
                est_sn = pos["qty"] * c
                est_sc = calc_sell_cost(est_sn, slippage, dp_charge)
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_r = (est_sn - est_sc - cb) / cb if cb > 0 else 0.0
                if pos["stage"] == 0 and net_r >= cush_thresh:
                    pos["stage"] = 1
                    pos["below_ma_streak"] = 0
                    if be_lock:
                        pos["stop_px"] = max(pos["stop_px"], pos["be_px"])
                if s2_thresh is not None and pos["stage"] == 1 and net_r >= s2_thresh:
                    pos["stage"] = 2
                    pos["below_ma_streak"] = 0

            # Active Trend Exit
            if pos["stage"] == 0:
                if check_cushion_exit(pos, s, i, c, wk_end, "ma", "sma50", 0.0):
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "50DMA_EXIT"
            elif pos["stage"] == 1:
                if check_cushion_exit(pos, s, i, c, wk_end, cush_type, cush_key, cush_param):
                    pos["pending_exit"] = True
                    pos["exit_reason"] = f"CUSH1_{cush_type.upper()}"
            else:
                if check_cushion_exit(pos, s, i, c, wk_end, s2_type, s2_key, 0.0):
                    pos["pending_exit"] = True
                    pos["exit_reason"] = f"CUSH2_{s2_type.upper()}"

        # 3. ScoreFade 45% (only for stage 0 / non-cushioned positions)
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
        if eod_nav > 0 and pos_vals:
            max_wt_seen[step] = max(v for v, _ in pos_vals.values()) / eod_nav * 100.0

        if max_pos_wt is not None and max_pos_wt > 0.0 and i < end_idx and eod_nav > 0:
            cap_rupees = max_pos_wt * eod_nav
            for s_k, (v, c_px) in pos_vals.items():
                pos = positions[s_k]
                if pos["pending_exit"] or c_px <= 0:
                    continue
                if v > cap_rupees * 1.02:
                    trim_q = int((v - cap_rupees) // c_px)
                    if 0 < trim_q < pos["qty"]:
                        pos["pending_trim_qty"] = trim_q

        # 5. EOD Entry Scan
        if i == end_idx or not nifty_ok[i]:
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

    # Mark-to-market ALL remaining open positions at end_idx so Gate 4 NEVER misses open winners
    final_eq = nav[-1]
    for sym, pos in list(positions.items()):
        c_end = stocks[sym]["close"][end_idx]
        if not np.isfinite(c_end) or c_end <= 0:
            c_end = pos["entry_px"]
        _ = book_sale(sym, pos, pos["qty"], c_end, end_idx, "OPEN_MTM", final_eq, is_open_mtm=True)

    return {
        "nav": pd.Series(nav, index=win_dates),
        "trades_df": pd.DataFrame(trades),
        "max_pos_wt_pct": float(np.max(max_wt_seen)) if len(max_wt_seen) else 0.0,
        "cap_trims": cap_trims_count,
    }


def count_reentries_60d(tr: pd.DataFrame) -> int:
    if tr.empty:
        return 0
    agg = tr.groupby("trade_id", as_index=False).agg(
        symbol=("symbol", "first"),
        entry_date=("entry_date", "min"),
        exit_date=("exit_date", "max"),
    )
    if len(agg) < 2:
        return 0
    cnt = 0
    for _, g in agg.sort_values(["symbol", "entry_date"]).groupby("symbol"):
        if len(g) < 2:
            continue
        ed, xd = g["entry_date"].to_numpy(), g["exit_date"].to_numpy()
        for k in range(len(g) - 1):
            if 0 <= int((ed[k + 1] - xd[k]) / np.timedelta64(1, "D")) <= 60:
                cnt += 1
    return cnt


def calc_honest_metrics(res: dict) -> dict:
    nav, tr = res["nav"], res["trades_df"]
    yrs = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    tot_m = float(nav.iloc[-1] / nav.iloc[0])
    cagr = (tot_m ** (1.0 / yrs) - 1.0) * 100.0
    rets = nav.pct_change().fillna(0.0)
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1.0).min()) * 100.0

    cagr_ex1, cagr_ex3 = cagr, cagr
    n_unique, avg_hold, w50, w100 = 0, 0.0, 0, 0
    if not tr.empty:
        agg = tr.groupby("trade_id", as_index=False).agg(
            hold_days=("hold_days", "max"),
            max_ret=("ret_net_pct", "max"),
            port_mult=("port_mult", lambda x: float(np.prod(x.to_numpy()))),
        )
        n_unique = len(agg)
        avg_hold = float(agg["hold_days"].mean())
        w50 = int((agg["max_ret"] >= 50.0).sum())
        w100 = int((agg["max_ret"] >= 100.0).sum())
        if len(agg) > 1:
            t1m = float(agg.nlargest(1, "port_mult")["port_mult"].clip(lower=1.0).iloc[0])
            cagr_ex1 = (max(tot_m / t1m, 1e-6) ** (1.0 / yrs) - 1.0) * 100.0
        if len(agg) > 3:
            t3m = float(np.prod(agg.nlargest(3, "port_mult")["port_mult"].clip(lower=1.0).to_numpy()))
            cagr_ex3 = (max(tot_m / t3m, 1e-6) ** (1.0 / yrs) - 1.0) * 100.0

    return {
        "cagr": round(cagr, 2),
        "dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "ex1": round(cagr_ex1, 2),
        "ex3": round(cagr_ex3, 2),
        "trades": n_unique,
        "hold_d": round(avg_hold, 1),
        "re60": count_reentries_60d(tr),
        "w50": w50,
        "w100": w100,
        "max_wt": round(res["max_pos_wt_pct"], 1),
    }


def build_72_cushion_variants() -> list[tuple[str, str, dict]]:
    variants: list[tuple[str, str, dict]] = []

    # Grid 1 (20): Donchian Lowest-Low 5x4 — [15,20,25,30,35%] x Low [20,30,40,50d]
    for th in (15, 20, 25, 30, 35):
        for d in (20, 30, 40, 50):
            variants.append((
                "1_Donchian_5x4",
                f"cush{th}_donch{d}",
                {"cush_thresh": th / 100.0, "cush_type": "donch", "cush_key": f"low{d}"},
            ))

    # Grid 2 (16): Core Slow SMA 4x4 — [20,25,30,35%] x SMA [100,125,150,200d]
    for th in (20, 25, 30, 35):
        for ma in (100, 125, 150, 200):
            variants.append((
                "2_Slow_SMA_4x4",
                f"cush{th}_sma{ma}",
                {"cush_thresh": th / 100.0, "cush_type": "ma", "cush_key": f"sma{ma}"},
            ))

    # Grid 3 (12): NEW Chandelier ATR Trail — [20,25,30%] x High22 - [3.0,3.5,4.0,4.5]*ATR14
    for th in (20, 25, 30):
        for k in (3.0, 3.5, 4.0, 4.5):
            variants.append((
                "3_Chandelier_ATR",
                f"cush{th}_chand{k:.1f}",
                {"cush_thresh": th / 100.0, "cush_type": "chand", "cush_param": k},
            ))

    # Grid 4 (8): NEW Two-Stage Progressive Cushions
    variants.extend([
        ("4_TwoStage_Prog", "2stg_20d25_50d50", {"cush_thresh": 0.20, "cush_type": "donch", "cush_key": "low25", "stage2_thresh": 0.50, "stage2_type": "donch", "stage2_key": "low50"}),
        ("4_TwoStage_Prog", "2stg_20d30_60d50", {"cush_thresh": 0.20, "cush_type": "donch", "cush_key": "low30", "stage2_thresh": 0.60, "stage2_type": "donch", "stage2_key": "low50"}),
        ("4_TwoStage_Prog", "2stg_25d30_75d50", {"cush_thresh": 0.25, "cush_type": "donch", "cush_key": "low30", "stage2_thresh": 0.75, "stage2_type": "donch", "stage2_key": "low50"}),
        ("4_TwoStage_Prog", "2stg_20d30_50s150", {"cush_thresh": 0.20, "cush_type": "donch", "cush_key": "low30", "stage2_thresh": 0.50, "stage2_type": "ma", "stage2_key": "sma150"}),
        ("4_TwoStage_Prog", "2stg_20d30_60s200", {"cush_thresh": 0.20, "cush_type": "donch", "cush_key": "low30", "stage2_thresh": 0.60, "stage2_type": "ma", "stage2_key": "sma200"}),
        ("4_TwoStage_Prog", "2stg_20s100_50s200", {"cush_thresh": 0.20, "cush_type": "ma", "cush_key": "sma100", "stage2_thresh": 0.50, "stage2_type": "ma", "stage2_key": "sma200"}),
        ("4_TwoStage_Prog", "2stg_25s100_60s200", {"cush_thresh": 0.25, "cush_type": "ma", "cush_key": "sma100", "stage2_thresh": 0.60, "stage2_type": "ma", "stage2_key": "sma200"}),
        ("4_TwoStage_Prog", "2stg_25s125_75s200", {"cush_thresh": 0.25, "cush_type": "ma", "cush_key": "sma125", "stage2_thresh": 0.75, "stage2_type": "ma", "stage2_key": "sma200"}),
    ])

    # Grid 5 (8): NEW High-Water Close Trails & Break-Even Stop-Lock Hybrids
    variants.extend([
        ("5_HWTrail_BELock", "cush20_hw15", {"cush_thresh": 0.20, "cush_type": "hw_trail", "cush_param": 0.15}),
        ("5_HWTrail_BELock", "cush20_hw18", {"cush_thresh": 0.20, "cush_type": "hw_trail", "cush_param": 0.18}),
        ("5_HWTrail_BELock", "cush25_hw18", {"cush_thresh": 0.25, "cush_type": "hw_trail", "cush_param": 0.18}),
        ("5_HWTrail_BELock", "cush25_hw22", {"cush_thresh": 0.25, "cush_type": "hw_trail", "cush_param": 0.22}),
        ("5_HWTrail_BELock", "cush30_hw22", {"cush_thresh": 0.30, "cush_type": "hw_trail", "cush_param": 0.22}),
        ("5_HWTrail_BELock", "cush20_donch30_be", {"cush_thresh": 0.20, "cush_type": "donch", "cush_key": "low30", "be_lock": True}),
        ("5_HWTrail_BELock", "cush30_sma125_be", {"cush_thresh": 0.30, "cush_type": "ma", "cush_key": "sma125", "be_lock": True}),
        ("5_HWTrail_BELock", "cush30_sma200_be", {"cush_thresh": 0.30, "cush_type": "ma", "cush_key": "sma200", "be_lock": True}),
    ])

    # Grid 6 (8): NEW Keltner Channel, Slow EMA & Weekly Friday-Close Cushions
    variants.extend([
        ("6_Kelt_EMA_Wk", "cush20_kelt50_15", {"cush_thresh": 0.20, "cush_type": "kelt", "cush_key": "kelt50_15"}),
        ("6_Kelt_EMA_Wk", "cush25_kelt50_15", {"cush_thresh": 0.25, "cush_type": "kelt", "cush_key": "kelt50_15"}),
        ("6_Kelt_EMA_Wk", "cush25_kelt50_20", {"cush_thresh": 0.25, "cush_type": "kelt", "cush_key": "kelt50_20"}),
        ("6_Kelt_EMA_Wk", "cush30_kelt50_20", {"cush_thresh": 0.30, "cush_type": "kelt", "cush_key": "kelt50_20"}),
        ("6_Kelt_EMA_Wk", "cush25_ema125", {"cush_thresh": 0.25, "cush_type": "ma", "cush_key": "ema125"}),
        ("6_Kelt_EMA_Wk", "cush30_ema125", {"cush_thresh": 0.30, "cush_type": "ma", "cush_key": "ema125"}),
        ("6_Kelt_EMA_Wk", "cush25_wk20w", {"cush_thresh": 0.25, "cush_type": "wk_ma", "cush_key": "sma100"}),
        ("6_Kelt_EMA_Wk", "cush30_wk20w", {"cush_thresh": 0.30, "cush_type": "wk_ma", "cush_key": "sma100"}),
    ])

    return variants


def plot_honest_72_chart(lb: pd.DataFrame, base_row: dict, title_tag: str, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f"Step 4J V2: Honest 72-Variation Cushion Lab ({title_tag})", fontsize=14, fontweight="bold")

    df = lb[lb["variant"] != "00_BASELINE_MOM_V4"].copy()
    lookup = df.set_index("variant")

    # Panel 1: 5x4 Donchian Heatmap (Holdout OOS CAGR Delta + Honest Gates)
    ax1 = axes[0, 0]
    d_ths = [15, 20, 25, 30, 35]
    d_ls = [20, 30, 40, 50]
    mat_d = np.zeros((5, 4))
    gt_d = np.zeros((5, 4), dtype=int)
    for r_i, th in enumerate(d_ths):
        for c_i, d in enumerate(d_ls):
            k = f"cush{th}_donch{d}"
            if k in lookup.index:
                mat_d[r_i, c_i] = lookup.loc[k, "oos_cagr"] - base_row["oos_cagr"]
                gt_d[r_i, c_i] = int(lookup.loc[k, "gates_passed"])
    im1 = ax1.imshow(mat_d, cmap="RdYlGn", vmin=-5, vmax=18, aspect="auto")
    ax1.set_xticks(range(4))
    ax1.set_xticklabels([f"Low{d}d" for d in d_ls])
    ax1.set_yticks(range(5))
    ax1.set_yticklabels([f"+{t}%" for t in d_ths])
    ax1.set_title(f"Donchian 5x4: Holdout CAGR Delta vs Base ({base_row['oos_cagr']:.1f}%)")
    for r_i in range(5):
        for c_i in range(4):
            ax1.text(c_i, r_i, f"{mat_d[r_i, c_i]:+.1f}pp\n({gt_d[r_i, c_i]}/5)", ha="center", va="center", color="black", fontsize=8.5, fontweight="bold")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # Panel 2: 4x4 Slow SMA Heatmap (Holdout OOS CAGR Delta + Honest Gates)
    ax2 = axes[0, 1]
    s_ths = [20, 25, 30, 35]
    s_mas = [100, 125, 150, 200]
    mat_s = np.zeros((4, 4))
    gt_s = np.zeros((4, 4), dtype=int)
    for r_i, th in enumerate(s_ths):
        for c_i, ma in enumerate(s_mas):
            k = f"cush{th}_sma{ma}"
            if k in lookup.index:
                mat_s[r_i, c_i] = lookup.loc[k, "oos_cagr"] - base_row["oos_cagr"]
                gt_s[r_i, c_i] = int(lookup.loc[k, "gates_passed"])
    im2 = ax2.imshow(mat_s, cmap="RdYlGn", vmin=-5, vmax=18, aspect="auto")
    ax2.set_xticks(range(4))
    ax2.set_xticklabels([f"{m}D" for m in s_mas])
    ax2.set_yticks(range(4))
    ax2.set_yticklabels([f"+{t}%" for t in s_ths])
    ax2.set_title(f"Slow SMA 4x4: Holdout CAGR Delta vs Base ({base_row['oos_cagr']:.1f}%)")
    for r_i in range(4):
        for c_i in range(4):
            ax2.text(c_i, r_i, f"{mat_s[r_i, c_i]:+.1f}pp\n({gt_s[r_i, c_i]}/5)", ha="center", va="center", color="black", fontsize=8.5, fontweight="bold")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    # Panel 3: Top 15 Variants by Honest Ex-Top-3 OOS CAGR (Closed + Open)
    ax3 = axes[1, 0]
    top15 = df.nlargest(15, "oos_ex3").iloc[::-1]
    cols3 = ["#00e676" if g == 5 else ("#ffd54f" if g == 4 else "#29b6f6") for g in top15["gates_passed"]]
    ax3.barh(top15["variant"], top15["oos_ex3"], color=cols3)
    ax3.axvline(base_row["oos_ex3"], color="#ff5252", linestyle="--", linewidth=1.6, label=f"Baseline Ex-Top-3 ({base_row['oos_ex3']:.1f}%)")
    ax3.set_title("Top 15 by Honest Holdout Ex-Top-3 CAGR (Closed + Open)")
    ax3.set_xlabel("2024–26 Ex-Top-3 CAGR (%)")
    ax3.grid(axis="x", alpha=0.2)
    ax3.legend(fontsize=8.5)

    # Panel 4: All 72 Variants — Train vs Holdout CAGR Scatter
    ax4 = axes[1, 1]
    cols4 = ["#00e676" if g == 5 else ("#ffd54f" if g == 4 else "#78909c") for g in df["gates_passed"]]
    ax4.scatter(df["train_cagr"], df["oos_cagr"], c=cols4, s=42, alpha=0.85)
    ax4.axvline(base_row["train_cagr"], color="#ff5252", linestyle="--", linewidth=1.2)
    ax4.axhline(base_row["oos_cagr"], color="#ff5252", linestyle="--", linewidth=1.2)
    ax4.scatter([base_row["train_cagr"]], [base_row["oos_cagr"]], color="#ff5252", marker="*", s=200, label="Baseline Mom V4", zorder=5)
    for r in df[df["gates_passed"] == 5].head(8).itertuples(index=False):
        ax4.annotate(r.variant, (r.train_cagr, r.oos_cagr), fontsize=7, xytext=(4, 3), textcoords="offset points", color="#e0e0e0")
    ax4.set_title("All 72 Variants: Train vs Holdout CAGR (Green=5/5, Gold=4/5)")
    ax4.set_xlabel("Train 2020–23 CAGR (%)")
    ax4.set_ylabel("Holdout 2024–26 CAGR (%)")
    ax4.grid(alpha=0.2)
    ax4.legend(fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4J V2: Honest 72-Variation Cushion Robustness Lab.")
    parser.add_argument("--slippage", type=float, default=0.0015)
    parser.add_argument("--stress-slippage", type=float, default=0.0025)
    parser.add_argument("--pos-cap", type=float, default=0.20, help="Max single-position sleeve weight (0.20 = 20% sleeve / ~10% portfolio; 0.0 = uncapped)")
    parser.add_argument("--exclude-symbols", default="", help="Optional comma-separated symbols to exclude (e.g. CUPID)")
    args = parser.parse_args()

    cap_wt = args.pos_cap if args.pos_cap > 0.0 else None
    excl_set = {s.strip().upper() for s in args.exclude_symbols.split(",") if s.strip()}

    bench, stocks, sector_map, is_week_end = load_market_data("2020-01-01")
    daily_ranked = precompute_rankings(len(bench), stocks, exclude_syms=excl_set)
    dates = pd.DatetimeIndex(bench["date"])

    train_mask = (dates >= pd.Timestamp("2020-01-01")) & (dates <= pd.Timestamp("2023-12-31"))
    oos_mask = dates >= pd.Timestamp("2024-01-01")
    ts, te = int(np.where(train_mask)[0][0]), int(np.where(train_mask)[0][-1])
    os_, oe = int(np.where(oos_mask)[0][0]), int(np.where(oos_mask)[0][-1])
    fs, fe = 0, len(dates) - 1

    def eval_cfg(cfg: dict, slip: float) -> tuple[dict, dict, dict]:
        m_tr = calc_honest_metrics(run_honest_cushion(bench, stocks, sector_map, is_week_end, daily_ranked, ts, te, cfg, max_pos_wt=cap_wt, slippage=slip))
        m_oo = calc_honest_metrics(run_honest_cushion(bench, stocks, sector_map, is_week_end, daily_ranked, os_, oe, cfg, max_pos_wt=cap_wt, slippage=slip))
        m_fu = calc_honest_metrics(run_honest_cushion(bench, stocks, sector_map, is_week_end, daily_ranked, fs, fe, cfg, max_pos_wt=cap_wt, slippage=slip))
        return m_tr, m_oo, m_fu

    b_tr, b_oo, b_fu = eval_cfg({}, args.slippage)
    bs_tr = calc_honest_metrics(run_honest_cushion(bench, stocks, sector_map, is_week_end, daily_ranked, ts, te, {}, max_pos_wt=cap_wt, slippage=args.stress_slippage))
    bs_oo = calc_honest_metrics(run_honest_cushion(bench, stocks, sector_map, is_week_end, daily_ranked, os_, oe, {}, max_pos_wt=cap_wt, slippage=args.stress_slippage))

    base_row = {
        "grid": "0_Baseline",
        "variant": "00_BASELINE_MOM_V4",
        "train_cagr": b_tr["cagr"], "train_dd": b_tr["dd"], "train_ex3": b_tr["ex3"],
        "oos_cagr": b_oo["cagr"], "oos_dd": b_oo["dd"], "oos_ex1": b_oo["ex1"], "oos_ex3": b_oo["ex3"],
        "full_cagr": b_fu["cagr"], "full_dd": b_fu["dd"], "full_sharpe": b_fu["sharpe"],
        "max_wt_pct": b_fu["max_wt"], "full_trades": b_fu["trades"], "avg_hold_d": b_fu["hold_d"],
        "reentries_60d": b_fu["re60"], "win_ge_50": b_fu["w50"], "win_ge_100": b_fu["w100"],
        "g1_cagr": "BASE", "g2_maxdd": "BASE", "g3_slip25": "BASE", "g4_top3_incl_open": "BASE", "g5_churn": "BASE",
        "gates_passed": 0,
    }
    rows = [base_row]

    for grid_name, v_name, cfg in build_72_cushion_variants():
        m_tr, m_oo, m_fu = eval_cfg(cfg, args.slippage)
        g1 = (m_tr["cagr"] > b_tr["cagr"]) and (m_oo["cagr"] > b_oo["cagr"])
        g2 = (m_tr["dd"] >= b_tr["dd"] - 1.0) and (m_oo["dd"] >= b_oo["dd"] - 1.0)
        g4 = (m_tr["ex3"] > b_tr["ex3"]) and (m_oo["ex3"] > b_oo["ex3"])
        g5 = m_fu["re60"] < b_fu["re60"]

        ms_tr = calc_honest_metrics(run_honest_cushion(bench, stocks, sector_map, is_week_end, daily_ranked, ts, te, cfg, max_pos_wt=cap_wt, slippage=args.stress_slippage))
        ms_oo = calc_honest_metrics(run_honest_cushion(bench, stocks, sector_map, is_week_end, daily_ranked, os_, oe, cfg, max_pos_wt=cap_wt, slippage=args.stress_slippage))
        g3 = (ms_tr["cagr"] > bs_tr["cagr"]) and (ms_oo["cagr"] > bs_oo["cagr"])

        gp = int(g1) + int(g2) + int(g3) + int(g4) + int(g5)
        rows.append(
            {
                "grid": grid_name,
                "variant": v_name,
                "train_cagr": m_tr["cagr"], "train_dd": m_tr["dd"], "train_ex3": m_tr["ex3"],
                "oos_cagr": m_oo["cagr"], "oos_dd": m_oo["dd"], "oos_ex1": m_oo["ex1"], "oos_ex3": m_oo["ex3"],
                "full_cagr": m_fu["cagr"], "full_dd": m_fu["dd"], "full_sharpe": m_fu["sharpe"],
                "max_wt_pct": m_fu["max_wt"], "full_trades": m_fu["trades"], "avg_hold_d": m_fu["hold_d"],
                "reentries_60d": m_fu["re60"], "win_ge_50": m_fu["w50"], "win_ge_100": m_fu["w100"],
                "g1_cagr": "PASS" if g1 else "FAIL",
                "g2_maxdd": "PASS" if g2 else "FAIL",
                "g3_slip25": "PASS" if g3 else "FAIL",
                "g4_top3_incl_open": "PASS" if g4 else "FAIL",
                "g5_churn": "PASS" if g5 else "FAIL",
                "gates_passed": gp,
            }
        )

    lb = pd.DataFrame(rows)
    lb_sorted = pd.concat(
        [lb.iloc[[0]], lb.iloc[1:].sort_values(["gates_passed", "oos_ex3", "oos_cagr", "full_sharpe"], ascending=[False, False, False, False])],
        ignore_index=True,
    )

    df_c = lb_sorted.iloc[1:].copy()
    plateau_summary = pd.DataFrame(
        [
            {
                "pos_cap_pct": int(round(args.pos_cap * 100)) if cap_wt else 0,
                "excluded_syms": ",".join(sorted(excl_set)) if excl_set else "NONE",
                "total_variants": len(df_c),
                "beat_oos_cagr_pct": round((df_c["oos_cagr"] > b_oo["cagr"]).mean() * 100.0, 1),
                "beat_both_cagr_pct": round((df_c["g1_cagr"] == "PASS").mean() * 100.0, 1),
                "beat_honest_ex3_pct": round((df_c["g4_top3_incl_open"] == "PASS").mean() * 100.0, 1),
                "beat_oos_dd_pct": round((df_c["oos_dd"] >= b_oo["dd"]).mean() * 100.0, 1),
                "less_churn_pct": round((df_c["g5_churn"] == "PASS").mean() * 100.0, 1),
                "pass_5of5_count": int((df_c["gates_passed"] == 5).sum()),
                "pass_4plus_count": int((df_c["gates_passed"] >= 4).sum()),
                "median_oos_cagr": round(float(df_c["oos_cagr"].median()), 2),
                "median_oos_ex3": round(float(df_c["oos_ex3"].median()), 2),
                "median_full_sharpe": round(float(df_c["full_sharpe"].median()), 2),
                "median_reentries_60d": int(df_c["reentries_60d"].median()),
            }
        ]
    )

    cap_lbl = f"Cap {int(round(args.pos_cap*100))}%" if cap_wt else "Uncapped"
    ex_lbl = f" | Ex-{','.join(sorted(excl_set))}" if excl_set else ""
    title_tag = f"{cap_lbl}{ex_lbl} | Open Positions Included in Ex-Top-3"

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_lb = ARTIFACTS_DIR / "step4j_cushion_72_leaderboard.csv"
    out_ps = ARTIFACTS_DIR / "step4j_cushion_72_plateau_summary.csv"
    out_png = ARTIFACTS_DIR / "step4j_cushion_72_chart.png"

    lb_sorted.to_csv(out_lb, index=False)
    plateau_summary.to_csv(out_ps, index=False)
    plot_honest_72_chart(lb_sorted, base_row, title_tag, out_png)

    print(f"\n=== STEP 4J V2: HONEST 72-VARIATION CUSHION LAB [{title_tag}] (Done in {time.time() - t0:.1f}s) ===")
    print("\n--- PLATEAU SUMMARY ---")
    print(plateau_summary.to_string(index=False))
    print("\n--- TOP 20 VARIATIONS (SORTED BY HONEST GATES & OOS EX-TOP-3) ---")
    print(lb_sorted.head(21).to_string(index=False))
    print(f"\nSaved: {out_lb}, {out_ps}, {out_png}")


if __name__ == "__main__":
    main()
