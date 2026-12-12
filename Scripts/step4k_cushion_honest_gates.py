"""
Step 4K — Honest Cushion Validation (Open Positions Included + Position Cap + Ex-CUPID Check)

Fixes the two blind spots caught in Step 4I/4J:
  1. Open-Position Blind Spot: Previous Ex-Top-3 checks only looked at CLOSED trades,
     so a massive open winner at window end (like CUPID up ~19x from Jul 2025 -> Dec 2026)
     slipped right past Gate 4. This script marks all open positions to market at window
     end and includes them in BOTH Ex-Top-1 and Ex-Top-3 calculations.
  2. Single-Stock Concentration Risk: Enforces an optional max single-position weight cap
     (e.g., 15%, 20%, 25% of sleeve NAV). Whenever any open position exceeds the cap at
     EOD close, excess shares are trimmed at the next session open (exact Zerodha sell
     costs + ₹15.93 DP) back down to the cap.
  3. Ex-CUPID Control Check: Runs every candidate on the full universe AND with CUPID
     excluded, to verify whether Cushion Graduation still beats Baseline without CUPID.

Candidates Tested (Standalone Mom V4, exact Zerodha costs, 2020-23 Train / 2024-26 Holdout):
  - Baseline_MomV4   (Live: -8% SL, 2d/-2% 50 DMA, ScoreFade 45%)
  - cush25_sma100    (At +25%, ignore SF45 -> 100 DMA)
  - cush25_sma125    (At +25%, ignore SF45 -> 125 DMA)
  - cush30_sma125    (At +30%, ignore SF45 -> 125 DMA)
  - cush30_sma200    (At +30%, ignore SF45 -> 200 DMA)
  - cush20_donch30   (At +20%, ignore SF45 -> 30d Lowest Low)

5 Honest Adoption Gates (ALL must PASS):
  - G1_CAGR      : Higher CAGR than Baseline in BOTH 2020-23 AND 2024-26.
  - G2_MaxDD     : MaxDD <= 1.0pp worse than Baseline in BOTH periods.
  - G3_Slip25    : Higher CAGR at 25 bps one-way slippage in BOTH periods.
  - G4_Top3_Incl : Higher CAGR after removing Top 3 trades (CLOSED + OPEN) in BOTH periods.
  - G5_LessChurn : Fewer 60-day same-stock re-entries than Baseline (Full period).

Outputs (in artifacts/):
  - step4k_honest_gates_summary.csv      (All regimes: Uncapped, Cap25%, Cap20%, Cap15%, Ex-CUPID)
  - step4k_top_contributors_24_26.csv    (Top 5 closed+open contributors per variant in 2024-26)
  - step4k_honest_gates_chart.png        (4-panel honest validation chart)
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

        for w in (50, 100, 125, 200):
            df[f"sma{w}"] = close.rolling(w, min_periods=w).mean()
        df["low30"] = low.rolling(30, min_periods=30).min().shift(1)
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

        fcols = ("open", "high", "low", "close", "mom_score", "sma50", "sma100", "sma125", "sma200", "low30")
        rec = {c: df[c].to_numpy(dtype=float) for c in fcols}
        rec["qualified"] = df["qualified"].fillna(False).to_numpy(dtype=bool)
        stocks[sym] = rec

    print(f"Loaded {len(stocks)} stocks across {n_days} days ({date_index[0].date()} -> {date_index[-1].date()}).")
    return bench, stocks, sector_map


def precompute_rankings(n_days: int, stocks: dict[str, dict[str, np.ndarray]], exclude_syms: set[str] | None = None) -> list[list[tuple[float, str]]]:
    excl = exclude_syms or set()
    daily_ranked: list[list[tuple[float, str]]] = []
    syms = [s for s in stocks.keys() if s not in excl]
    for i in range(n_days):
        qual = [(float(stocks[sym]["mom_score"][i]), sym) for sym in syms if stocks[sym]["qualified"][i]]
        qual.sort(key=lambda x: x[0], reverse=True)
        daily_ranked.append(qual)
    return daily_ranked


def run_honest_sim(
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sector_map: dict[str, str],
    daily_ranked: list[list[tuple[float, str]]],
    start_idx: int,
    end_idx: int,
    cfg: dict,
    max_pos_wt: float | None = None,
    initial_capital: float = 250_000.0,
    max_slots: int = 10,
    max_per_sector: int = 2,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
    cash_yield_pa: float = 0.06,
) -> dict:
    """
    Runs Mom V4 with:
      - Optional Cushion Graduation (`cush_thresh`, `cush_type`, `cush_key`)
      - Optional single-position cap (`max_pos_wt`, e.g. 0.20 = 20% of sleeve NAV;
        trims excess shares at next open with exact Zerodha sell costs)
      - Full trade-level attribution INCLUDING mark-to-market open positions at end_idx
        (and aggregating partial cap-trims + final exit/open under one trade_id so
        Ex-Top-3 removes a stock's ENTIRE run cleanly).
    """
    cush_thresh = cfg.get("cush_thresh")
    cush_type = cfg.get("cush_type", "ma")
    cush_key = cfg.get("cush_key", "sma50")

    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = pd.DatetimeIndex(bench["date"])
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0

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
                positions[sym] = {
                    "trade_id": next_tid,
                    "qty": qty,
                    "entry_px": o,
                    "entry_idx": i,
                    "buy_cost": bc,
                    "stop_px": o * 0.92,
                    "cushioned": False,
                    "below_ma_streak": 0,
                    "pending_exit": False,
                    "exit_reason": "",
                    "pending_trim_qty": 0,
                }
                next_tid += 1
            pending_buys = []

        # 2. Stops & Trend Exits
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

            if cush_thresh is not None and not pos["cushioned"]:
                est_sn = pos["qty"] * c
                est_sc = calc_sell_cost(est_sn, slippage, dp_charge)
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                if cb > 0 and ((est_sn - est_sc - cb) / cb) >= cush_thresh:
                    pos["cushioned"] = True
                    pos["below_ma_streak"] = 0

            if not pos["cushioned"]:
                ma_now = s["sma50"][i]
                if np.isfinite(ma_now):
                    if c < ma_now:
                        pos["below_ma_streak"] += 1
                        if pos["below_ma_streak"] >= 2 or c <= ma_now * 0.98:
                            pos["pending_exit"] = True
                            pos["exit_reason"] = "50DMA_EXIT"
                            continue
                    else:
                        pos["below_ma_streak"] = 0
            else:
                if cush_type == "ma":
                    ma_now = s[cush_key][i]
                    if np.isfinite(ma_now):
                        if c < ma_now:
                            pos["below_ma_streak"] += 1
                            if pos["below_ma_streak"] >= 2 or c <= ma_now * 0.98:
                                pos["pending_exit"] = True
                                pos["exit_reason"] = f"CUSH_{cush_key.upper()}"
                                continue
                        else:
                            pos["below_ma_streak"] = 0
                elif cush_type == "donch":
                    d_low = s[cush_key][i]
                    if np.isfinite(d_low) and c < d_low:
                        pos["pending_exit"] = True
                        pos["exit_reason"] = f"CUSH_{cush_key.upper()}"
                        continue

        # 3. ScoreFade 45% (only for non-cushioned)
        ranked_today = daily_ranked[i]
        top_repl = 0.0
        for sc, cand in ranked_today:
            if cand not in positions:
                top_repl = sc
                break

        for sym, pos in positions.items():
            if pos["pending_exit"] or pos["cushioned"] or (i - pos["entry_idx"]) < 5:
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

        # Queue next-open cap trim if any non-exiting position exceeds max_pos_wt
        if max_pos_wt is not None and i < end_idx and eod_nav > 0:
            cap_rupees = max_pos_wt * eod_nav
            for s_k, (v, c_px) in pos_vals.items():
                pos = positions[s_k]
                if pos["pending_exit"] or c_px <= 0:
                    continue
                if v > cap_rupees * 1.02:  # 2% deadband above cap to avoid tiny 1-share daily trims
                    excess_val = v - cap_rupees
                    trim_q = int(excess_val // c_px)
                    if trim_q > 0 and trim_q < pos["qty"]:
                        pos["pending_trim_qty"] = trim_q

        # 5. EOD Entry Scan (Nifty > 50 DMA)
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

    # Mark-to-market ALL remaining open positions at end_idx so Gate 4 NEVER misses an open monster!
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
    # Collapse partial cap-trims by trade_id first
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


def calc_honest_metrics(res: dict) -> tuple[dict, pd.DataFrame]:
    """
    Aggregates every trade_id (combining partial cap-trims + final exit OR open MTM)
    so removing Top-1 / Top-3 removes the ENTIRE impact of a winner — closed OR open!
    """
    nav = res["nav"]
    tr = res["trades_df"]
    yrs = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    tot_m = float(nav.iloc[-1] / nav.iloc[0])
    cagr = (tot_m ** (1.0 / yrs) - 1.0) * 100.0
    rets = nav.pct_change().fillna(0.0)
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1.0).min()) * 100.0

    cagr_ex1 = cagr
    cagr_ex3 = cagr
    top_df = pd.DataFrame()
    n_unique_trades = 0
    avg_hold = 0.0

    if not tr.empty:
        agg = tr.groupby("trade_id", as_index=False).agg(
            symbol=("symbol", "first"),
            entry_date=("entry_date", "min"),
            exit_date=("exit_date", "max"),
            hold_days=("hold_days", "max"),
            has_open_mtm=("is_open_mtm", "any"),
            net_pnl=("net_pnl", "sum"),
            port_mult=("port_mult", lambda x: float(np.prod(x.to_numpy()))),
        )
        n_unique_trades = len(agg)
        avg_hold = float(agg["hold_days"].mean())
        top_df = agg.nlargest(5, "port_mult").copy()
        top_df["port_impact_pct"] = ((top_df["port_mult"] - 1.0) * 100.0).round(2)

        if len(agg) > 1:
            t1m = float(agg.nlargest(1, "port_mult")["port_mult"].clip(lower=1.0).iloc[0])
            cagr_ex1 = (max(tot_m / t1m, 1e-6) ** (1.0 / yrs) - 1.0) * 100.0
        if len(agg) > 3:
            t3m = float(np.prod(agg.nlargest(3, "port_mult")["port_mult"].clip(lower=1.0).to_numpy()))
            cagr_ex3 = (max(tot_m / t3m, 1e-6) ** (1.0 / yrs) - 1.0) * 100.0

    metrics = {
        "cagr": round(cagr, 2),
        "dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "ex1": round(cagr_ex1, 2),
        "ex3": round(cagr_ex3, 2),
        "trades": n_unique_trades,
        "hold_d": round(avg_hold, 1),
        "re60": count_reentries_60d(tr),
        "max_pos_wt": round(res["max_pos_wt_pct"], 1),
        "cap_trims": res["cap_trims"],
    }
    return metrics, top_df


def plot_honest_chart(sum_df: pd.DataFrame, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Step 4K: Honest Cushion Validation (Open Positions in Ex-Top-3 + Position Caps + Ex-CUPID)", fontsize=13, fontweight="bold")

    regimes = ["Uncapped_Full", "Cap_20pct_Sleeve", "Cap_15pct_Sleeve", "Ex_CUPID_Uncapped"]
    titles = [
        "1. Uncapped (Open Positions Included in Ex-Top-3)",
        "2. 20% Sleeve Cap (10% Portfolio Cap)",
        "3. 15% Sleeve Cap (7.5% Portfolio Cap)",
        "4. Ex-CUPID Universe (CUPID Completely Removed)",
    ]

    for ax, reg, title in zip(axes.flat, regimes, titles):
        sub = sum_df[sum_df["regime"] == reg]
        if sub.empty:
            continue
        x = np.arange(len(sub))
        w = 0.28
        ax.bar(x - w, sub["oos_cagr"], width=w, label="2024–26 CAGR", color="#29b6f6")
        ax.bar(x, sub["oos_ex1"], width=w, label="2024–26 Ex-Top-1 (Incl Open)", color="#ffd54f")
        ax.bar(x + w, sub["oos_ex3"], width=w, label="2024–26 Ex-Top-3 (Incl Open)", color="#00e676")
        ax.set_xticks(x)
        lbls = [f"{r.variant}\n[{r.gates_passed}/5]" if r.variant != "Baseline_MomV4" else "Baseline\n[BASE]" for r in sub.itertuples(index=False)]
        ax.set_xticklabels(lbls, fontsize=8)
        ax.set_ylabel("Holdout 2024–26 CAGR (%)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axhline(0, color="#ffffff", linewidth=0.8, alpha=0.5)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=7.5, loc="upper right")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4K: Honest Cushion Validation (Open-Included + Position Caps + Ex-CUPID).")
    parser.add_argument("--slippage", type=float, default=0.0015)
    parser.add_argument("--stress-slippage", type=float, default=0.0025)
    args = parser.parse_args()

    bench, stocks, sector_map = load_market_data("2020-01-01")
    dates = pd.DatetimeIndex(bench["date"])

    train_mask = (dates >= pd.Timestamp("2020-01-01")) & (dates <= pd.Timestamp("2023-12-31"))
    oos_mask = dates >= pd.Timestamp("2024-01-01")
    ts, te = int(np.where(train_mask)[0][0]), int(np.where(train_mask)[0][-1])
    os_, oe = int(np.where(oos_mask)[0][0]), int(np.where(oos_mask)[0][-1])
    fs, fe = 0, len(dates) - 1

    ranked_full = precompute_rankings(len(bench), stocks)
    ranked_no_cupid = precompute_rankings(len(bench), stocks, exclude_syms={"CUPID"})

    candidates = [
        ("Baseline_MomV4", {}),
        ("cush25_sma100", {"cush_thresh": 0.25, "cush_type": "ma", "cush_key": "sma100"}),
        ("cush25_sma125", {"cush_thresh": 0.25, "cush_type": "ma", "cush_key": "sma125"}),
        ("cush30_sma125", {"cush_thresh": 0.30, "cush_type": "ma", "cush_key": "sma125"}),
        ("cush30_sma200", {"cush_thresh": 0.30, "cush_type": "ma", "cush_key": "sma200"}),
        ("cush20_donch30", {"cush_thresh": 0.20, "cush_type": "donch", "cush_key": "low30"}),
    ]

    regimes = [
        ("Uncapped_Full", None, ranked_full),
        ("Cap_25pct_Sleeve", 0.25, ranked_full),
        ("Cap_20pct_Sleeve", 0.20, ranked_full),
        ("Cap_15pct_Sleeve", 0.15, ranked_full),
        ("Ex_CUPID_Uncapped", None, ranked_no_cupid),
        ("Ex_CUPID_Cap20pct", 0.20, ranked_no_cupid),
    ]

    summary_rows = []
    top_contrib_rows = []

    for reg_name, cap_wt, dr in regimes:
        def eval_one(cfg: dict, slip: float) -> tuple[dict, dict, dict, pd.DataFrame]:
            m_tr, _ = calc_honest_metrics(run_honest_sim(bench, stocks, sector_map, dr, ts, te, cfg, max_pos_wt=cap_wt, slippage=slip))
            m_oo, top_oo = calc_honest_metrics(run_honest_sim(bench, stocks, sector_map, dr, os_, oe, cfg, max_pos_wt=cap_wt, slippage=slip))
            m_fu, _ = calc_honest_metrics(run_honest_sim(bench, stocks, sector_map, dr, fs, fe, cfg, max_pos_wt=cap_wt, slippage=slip))
            return m_tr, m_oo, m_fu, top_oo

        b_tr, b_oo, b_fu, b_top = eval_one({}, args.slippage)
        bs_tr, _ = calc_honest_metrics(run_honest_sim(bench, stocks, sector_map, dr, ts, te, {}, max_pos_wt=cap_wt, slippage=args.stress_slippage))
        bs_oo, _ = calc_honest_metrics(run_honest_sim(bench, stocks, sector_map, dr, os_, oe, {}, max_pos_wt=cap_wt, slippage=args.stress_slippage))

        for v_name, cfg in candidates:
            if v_name == "Baseline_MomV4":
                m_tr, m_oo, m_fu, top_oo = b_tr, b_oo, b_fu, b_top
                g1 = g2 = g3 = g4 = g5 = None
                gp = 0
            else:
                m_tr, m_oo, m_fu, top_oo = eval_one(cfg, args.slippage)
                ms_tr, _ = calc_honest_metrics(run_honest_sim(bench, stocks, sector_map, dr, ts, te, cfg, max_pos_wt=cap_wt, slippage=args.stress_slippage))
                ms_oo, _ = calc_honest_metrics(run_honest_sim(bench, stocks, sector_map, dr, os_, oe, cfg, max_pos_wt=cap_wt, slippage=args.stress_slippage))

                g1 = (m_tr["cagr"] > b_tr["cagr"]) and (m_oo["cagr"] > b_oo["cagr"])
                g2 = (m_tr["dd"] >= b_tr["dd"] - 1.0) and (m_oo["dd"] >= b_oo["dd"] - 1.0)
                g3 = (ms_tr["cagr"] > bs_tr["cagr"]) and (ms_oo["cagr"] > bs_oo["cagr"])
                g4 = (m_tr["ex3"] > b_tr["ex3"]) and (m_oo["ex3"] > b_oo["ex3"])
                g5 = m_fu["re60"] < b_fu["re60"]
                gp = int(g1) + int(g2) + int(g3) + int(g4) + int(g5)

            summary_rows.append(
                {
                    "regime": reg_name,
                    "variant": v_name,
                    "train_cagr": m_tr["cagr"], "train_dd": m_tr["dd"], "train_ex3": m_tr["ex3"],
                    "oos_cagr": m_oo["cagr"], "oos_dd": m_oo["dd"], "oos_ex1": m_oo["ex1"], "oos_ex3": m_oo["ex3"],
                    "full_cagr": m_fu["cagr"], "full_dd": m_fu["dd"], "full_sharpe": m_fu["sharpe"],
                    "max_pos_wt_pct": m_fu["max_pos_wt"], "cap_trims": m_fu["cap_trims"],
                    "reentries_60d": m_fu["re60"],
                    "g1_cagr": "BASE" if g1 is None else ("PASS" if g1 else "FAIL"),
                    "g2_maxdd": "BASE" if g2 is None else ("PASS" if g2 else "FAIL"),
                    "g3_slip25": "BASE" if g3 is None else ("PASS" if g3 else "FAIL"),
                    "g4_top3_incl_open": "BASE" if g4 is None else ("PASS" if g4 else "FAIL"),
                    "g5_churn": "BASE" if g5 is None else ("PASS" if g5 else "FAIL"),
                    "gates_passed": gp,
                }
            )

            if reg_name in ("Uncapped_Full", "Cap_20pct_Sleeve") and not top_oo.empty:
                t_copy = top_oo.copy()
                t_copy.insert(0, "variant", v_name)
                t_copy.insert(0, "regime", reg_name)
                top_contrib_rows.append(t_copy)

    sum_df = pd.DataFrame(summary_rows)
    top_df = pd.concat(top_contrib_rows, ignore_index=True) if top_contrib_rows else pd.DataFrame()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_sum = ARTIFACTS_DIR / "step4k_honest_gates_summary.csv"
    out_top = ARTIFACTS_DIR / "step4k_top_contributors_24_26.csv"
    out_png = ARTIFACTS_DIR / "step4k_honest_gates_chart.png"

    sum_df.to_csv(out_sum, index=False)
    top_df.to_csv(out_top, index=False)
    plot_honest_chart(sum_df, out_png)

    print(f"\n=== STEP 4K: HONEST CUSHION VALIDATION (Done in {time.time() - t0:.1f}s) ===")
    for reg_name in sum_df["regime"].unique():
        print(f"\n--- REGIME: {reg_name} ---")
        cols = ["variant", "train_cagr", "train_dd", "oos_cagr", "oos_dd", "oos_ex1", "oos_ex3", "max_pos_wt_pct", "g1_cagr", "g2_maxdd", "g3_slip25", "g4_top3_incl_open", "g5_churn", "gates_passed"]
        print(sum_df[sum_df["regime"] == reg_name][cols].to_string(index=False))
    print(f"\nSaved: {out_sum}, {out_top}, {out_png}")


if __name__ == "__main__":
    main()
