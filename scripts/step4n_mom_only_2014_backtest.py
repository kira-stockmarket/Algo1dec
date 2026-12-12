"""
Step 4N — Momentum-Only (Mom V4) Multi-Cycle Backtest (2014–Present)

Standalone Momentum-only backtest driven directly from `data/raw/nifty_benchmark.parquet`
and `data/raw/stocks/*.parquet` (no dependency on ML `daily_signals.parquet` dates),
covering multiple Indian market cycles:
  - 2014–2019: Pre-COVID bull, 2015–16 chop, 2018–19 mid/small-cap bear market
  - 2020–2023: COVID crash & post-COVID bull
  - 2024–2026: Recent choppy holdout

Supports:
  - Exact Zerodha delivery costs (0.10% STT, 0.015% stamp, 0.0035% exch/SEBI, 18% GST,
    15 bps one-way slippage, ₹15.93 DP) + optional idle cash yield (default 6% Liquid Bees).
  - Baseline Live Mom V4 (-8% SL, 2d/-2% 50 DMA, ScoreFade 45%) OR Two-Stage Donchian
    Cushion (+20% -> 25d Low, +50% -> 50d Low).
  - Structural controls from Step 4M: configurable slots (10/15/20), single-position cap
    (e.g. 0.10 = 10% cap, 0.20 = 20% cap), breadth-scaled slots (>=50% -> 100%, 35-50% -> 60%,
    <35% -> 0 new entries), and optional skip-month (6-1M / 3-1M) momentum ranking.
  - Honest attribution: Open positions marked-to-market in Ex-Top-1 / Ex-Top-3, Top-1 &
    Top-5 symbol P&L share, <=20d stop-out rate, negative NAV & realised quarters, and
    exact accounting reconciliation.

Outputs (in artifacts/):
  - mom_only_2014_summary.csv
  - mom_only_2014_yearly.csv
  - mom_only_2014_regimes.csv
  - mom_only_2014_trades.csv
  - mom_only_2014_open_positions.csv
  - mom_only_2014_equity_curve.csv
  - mom_only_2014_chart.png
  - (with --compare) mom_only_2014_comparison.csv & mom_only_2014_comparison.png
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
    try:
        sig = pd.read_parquet(SIGNALS_PARQUET)
        cols_lower = {c.lower(): c for c in sig.columns}
        if "symbol" in cols_lower and "sector" in cols_lower:
            return (
                sig[[cols_lower["symbol"], cols_lower["sector"]]]
                .drop_duplicates(cols_lower["symbol"], keep="last")
                .set_index(cols_lower["symbol"])[cols_lower["sector"]]
                .to_dict()
            )
    except Exception:
        pass
    return {}


def load_market_data(
    start_date: str = "2014-01-01",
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
    if bench.empty:
        raise ValueError(f"No benchmark rows found on or after {start_date}.")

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

        sma50 = close.rolling(50, min_periods=50).mean()
        sma200 = close.rolling(200, min_periods=200).mean()
        low25 = low.rolling(25, min_periods=25).min().shift(1)
        low50 = low.rolling(50, min_periods=50).min().shift(1)
        high252 = high.rolling(252, min_periods=200).max()
        sessions = np.arange(1, len(df) + 1)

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

        df["sma50"] = sma50
        df["low25"] = low25
        df["low50"] = low50
        df["med_to_cr"] = med_to_cr
        df["mom_score"] = (0.50 * ret_6m + 0.50 * ret_3m) / (vol_6m + 0.05)
        df["mom_score_skip1m"] = (0.50 * ret_6_1m + 0.50 * ret_3_1m) / (vol_6m + 0.05)

        df["base_trend"] = (
            (sessions >= 250)
            & (close > sma50)
            & (close > sma200)
            & (close >= 0.80 * high252)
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

        fcols = ("open", "high", "low", "close", "med_to_cr", "mom_score", "mom_score_skip1m", "sma50", "low25", "low50")
        rec = {c: df[c].to_numpy(dtype=float) for c in fcols}
        rec["base_trend"] = df["base_trend"].fillna(False).to_numpy(dtype=bool)
        stocks[sym] = rec

    breadth_pct = np.where(valid_cnt > 0, (above50_sum / valid_cnt) * 100.0, 50.0)
    print(
        f"Loaded {len(stocks)} stocks across {n_days} sessions ({date_index[0].date()} -> {date_index[-1].date()}). "
        f"Active stocks on Day 1: {int(valid_cnt[0])} | Final Day: {int(valid_cnt[-1])} | Median Breadth >50DMA: {np.median(breadth_pct):.1f}%."
    )
    return bench, stocks, sector_map, breadth_pct


def precompute_rankings(
    n_days: int,
    stocks: dict[str, dict[str, np.ndarray]],
    score_key: str = "mom_score",
    min_liq_cr: float = 10.0,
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
            sc = s[score_key][i]
            if np.isfinite(sc) and sc > 0.0:
                qual.append((float(sc), sym))
        qual.sort(key=lambda x: x[0], reverse=True)
        daily_ranked.append(qual)
    return daily_ranked


def run_mom_only_backtest(
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sector_map: dict[str, str],
    breadth_pct: np.ndarray,
    daily_ranked: list[list[tuple[float, str]]],
    cfg: dict,
    initial_capital: float = 500_000.0,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
    cash_yield_pa: float = 0.06,
) -> dict:
    use_2stg = bool(cfg.get("use_2stg", True))
    max_slots = int(cfg.get("max_slots", 15))
    max_per_sector = int(cfg.get("max_per_sector", 3))
    max_pos_wt = float(cfg.get("max_pos_wt", 0.10))
    score_key = str(cfg.get("score_key", "mom_score"))
    breadth_scale = bool(cfg.get("breadth_scale", True))

    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = pd.DatetimeIndex(bench["date"])
    n_days = len(dates)
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0 if cash_yield_pa > 0 else 0.0

    cash = initial_capital
    positions: dict[str, dict] = {}
    pending_buys: list[tuple[str, float]] = []
    closed_trades: list[dict] = []
    equity_rows: list[dict] = []
    total_cash_yield = 0.0
    max_pos_wt_seen = 0.0
    cap_trims_count = 0
    next_tid = 1

    def book_sale(sym: str, pos: dict, sell_qty: int, fill_px: float, cur_idx: int, reason: str, eq_pre: float) -> float:
        orig_qty = pos["qty"]
        sn = sell_qty * fill_px
        sc = calc_sell_cost(sn, slippage, dp_charge)
        np_ = sn - sc
        alloc_bc = pos["buy_cost"] * (sell_qty / orig_qty)
        cb = sell_qty * pos["entry_px"] + alloc_bc
        gross_pnl = sn - (sell_qty * pos["entry_px"])
        net_pnl = np_ - cb
        ret = (net_pnl / cb) if cb > 0 else 0.0
        beq = max(eq_pre - net_pnl, 1.0)
        closed_trades.append(
            {
                "trade_id": pos["trade_id"],
                "symbol": sym,
                "sector": sector_map.get(sym, "Unknown"),
                "entry_date": str(dates[pos["entry_idx"]].date()),
                "exit_date": str(dates[cur_idx].date()),
                "qty": sell_qty,
                "entry_px": round(pos["entry_px"], 2),
                "exit_px": round(fill_px, 2),
                "days_held": cur_idx - pos["entry_idx"],
                "cushion_stage": int(pos["stage"]),
                "exit_reason": reason,
                "gross_pnl": round(gross_pnl, 2),
                "total_cost": round(alloc_bc + sc, 2),
                "net_pnl": round(net_pnl, 2),
                "net_ret": round(ret, 5),
                "port_mult": (beq + net_pnl) / beq,
            }
        )
        pos["buy_cost"] -= alloc_bc
        pos["qty"] -= sell_qty
        return np_

    for i in range(n_days):
        dt_str = str(dates[i].date())
        if i > 0 and daily_cash_rate > 0 and cash > 0:
            inc = cash * daily_cash_rate
            cash += inc
            total_cash_yield += inc

        eq_pre = cash + sum(
            p["qty"] * (stocks[s]["open"][i] if np.isfinite(stocks[s]["open"][i]) and stocks[s]["open"][i] > 0 else p["last_close"])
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
                    cash += book_sale(sym, pos, sq, o, i, "pos_cap_trim", eq_pre)
                    cap_trims_count += 1

        # 1B. Pending next-open BUYS
        if pending_buys:
            eq_o = cash + sum(
                p["qty"] * (stocks[s]["open"][i] if np.isfinite(stocks[s]["open"][i]) and stocks[s]["open"][i] > 0 else p["last_close"])
                for s, p in positions.items()
            )
            slot_budget = eq_o / max_slots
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
                nt = qty * o
                bc = calc_buy_cost(nt, slippage)
                if nt + bc > cash:
                    continue
                cash -= nt + bc
                positions[sym] = {
                    "trade_id": next_tid,
                    "symbol": sym,
                    "sector": sector_map.get(sym, "Unknown"),
                    "qty": qty,
                    "entry_px": o,
                    "entry_idx": i,
                    "entry_date": dt_str,
                    "buy_cost": bc,
                    "stop_px": o * 0.92,
                    "last_close": o,
                    "stage": 0,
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
            pos["last_close"] = c

            if (i == pos["entry_idx"] and np.isfinite(l) and l <= pos["stop_px"]) or (
                i > pos["entry_idx"] and ((np.isfinite(o) and o <= pos["stop_px"]) or (np.isfinite(l) and l <= pos["stop_px"]))
            ):
                fp = o if (i > pos["entry_idx"] and np.isfinite(o) and o <= pos["stop_px"]) else pos["stop_px"]
                rsn = "stop_gap" if (i > pos["entry_idx"] and np.isfinite(o) and o <= pos["stop_px"]) else "stop"
                cash += book_sale(sym, pos, pos["qty"], fp, i, rsn, eq_pre)
                del positions[sym]
                continue

            if use_2stg and pos["stage"] < 2:
                est_sn = pos["qty"] * c
                est_sc = calc_sell_cost(est_sn, slippage, dp_charge)
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_r = (est_sn - est_sc - cb) / cb if cb > 0 else 0.0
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
                            pos["exit_reason"] = "sma50_v4_exit"
                            continue
                    else:
                        pos["below_ma_streak"] = 0
            else:
                d_low = s["low25"][i] if pos["stage"] == 1 else s["low50"][i]
                if np.isfinite(d_low) and c < d_low:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = f"cush{pos['stage']}_donch{'25' if pos['stage']==1 else '50'}_exit"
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
                pos["exit_reason"] = "score_fade_45"

        # 4. EOD NAV & Single-Position Cap Enforcement
        pos_vals = {}
        tot_inv = 0.0
        for s_k, p in positions.items():
            v = p["qty"] * p["last_close"]
            pos_vals[s_k] = (v, p["last_close"])
            tot_inv += v
        eod_nav = cash + tot_inv
        if eod_nav > 0 and pos_vals:
            mw = max(v for v, _ in pos_vals.values()) / eod_nav * 100.0
            if mw > max_pos_wt_seen:
                max_pos_wt_seen = mw

        if max_pos_wt > 0.0 and i < n_days - 1 and eod_nav > 0:
            cap_rupees = max_pos_wt * eod_nav
            for s_k, (v, c_px) in pos_vals.items():
                pos = positions[s_k]
                if pos["pending_exit"] or c_px <= 0:
                    continue
                if v > cap_rupees * 1.02:
                    trim_q = int((v - cap_rupees) // c_px)
                    if 0 < trim_q < pos["qty"]:
                        pos["pending_trim_qty"] = trim_q

        equity_rows.append(
            {
                "date": dt_str,
                "nav": round(eod_nav, 2),
                "cash": round(cash, 2),
                "invested": round(tot_inv, 2),
                "open_slots": len(positions),
                "utilization": round(tot_inv / eod_nav, 4) if eod_nav > 0 else 0.0,
                "breadth_pct": round(float(breadth_pct[i]), 1),
            }
        )

        # 5. EOD Entry Scan
        if i == n_days - 1 or not nifty_ok[i]:
            continue
        cur_b = float(breadth_pct[i])
        eff_slots = max_slots
        if breadth_scale:
            if cur_b < 35.0:
                eff_slots = 0
            elif cur_b < 50.0:
                eff_slots = max(1, int(round(max_slots * 0.60)))

        staying = {sym for sym, p in positions.items() if not p["pending_exit"]}
        open_slots = eff_slots - len(staying)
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

    open_rows = []
    for sym, pos in positions.items():
        mkt_v = pos["qty"] * pos["last_close"]
        unreal = (pos["last_close"] - pos["entry_px"]) * pos["qty"] - pos["buy_cost"]
        open_rows.append(
            {
                "trade_id": pos["trade_id"],
                "symbol": sym,
                "sector": pos["sector"],
                "entry_date": pos["entry_date"],
                "entry_px": round(pos["entry_px"], 2),
                "last_close": round(pos["last_close"], 2),
                "qty": pos["qty"],
                "buy_cost": round(pos["buy_cost"], 2),
                "days_held": (n_days - 1) - pos["entry_idx"],
                "cushion_stage": int(pos["stage"]),
                "mkt_val": round(mkt_v, 2),
                "unreal_net": round(unreal, 2),
            }
        )

    return {
        "equity_df": pd.DataFrame(equity_rows),
        "trades_df": pd.DataFrame(closed_trades),
        "open_df": pd.DataFrame(open_rows),
        "cash_yield_earned": round(total_cash_yield, 2),
        "max_pos_wt_pct": round(max_pos_wt_seen, 1),
        "cap_trims": cap_trims_count,
    }


def summarize_run(name: str, res: dict, slippage: float, dp_charge: float) -> dict:
    eq, tr, op = res["equity_df"], res["trades_df"], res["open_df"]
    nav = pd.Series(eq["nav"].to_numpy(), index=pd.to_datetime(eq["date"]))
    yrs = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    tot_m = float(nav.iloc[-1] / nav.iloc[0])
    cagr = (tot_m ** (1.0 / yrs) - 1.0) * 100.0
    rets = nav.pct_change().fillna(0.0)
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1.0).min()) * 100.0
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    # Quarterly smoothness (pandas 1.x/2.x/3.x safe)
    q_end = nav.groupby(nav.index.to_period("Q")).last().dropna()
    q_rets = q_end.pct_change().dropna() * 100.0
    neg_q_nav = int((q_rets < 0.0).sum())
    worst_q_nav = round(float(q_rets.min()), 2) if len(q_rets) else 0.0
    neg_q_real = 0
    if not tr.empty:
        t_tmp = tr.copy()
        t_tmp["qtr"] = pd.to_datetime(t_tmp["exit_date"]).dt.to_period("Q")
        neg_q_real = int((t_tmp.groupby("qtr")["net_pnl"].sum() < 0.0).sum())

    # Honest Ex-Top-1 / Ex-Top-3 & Symbol Concentration (Closed + Open)
    mult_by_tid: dict[int, float] = {}
    sym_pnl: dict[str, float] = {}
    if not tr.empty:
        for tid, grp in tr.groupby("trade_id"):
            mult_by_tid[int(tid)] = float(np.prod(grp["port_mult"].to_numpy()))
        for sym, val in tr.groupby("symbol")["net_pnl"].sum().items():
            sym_pnl[sym] = sym_pnl.get(sym, 0.0) + float(val)

    final_eq = float(nav.iloc[-1])
    if not op.empty:
        for r in op.itertuples(index=False):
            sn = r.qty * r.last_close
            sc = calc_sell_cost(sn, slippage, dp_charge)
            cb = r.qty * r.entry_px + r.buy_cost
            pnl = (sn - sc) - cb
            beq = max(final_eq - pnl, 1.0)
            mult_by_tid[int(r.trade_id)] = mult_by_tid.get(int(r.trade_id), 1.0) * ((beq + pnl) / beq)
            sym_pnl[r.symbol] = sym_pnl.get(r.symbol, 0.0) + pnl

    ex1, ex3 = cagr, cagr
    if len(mult_by_tid) > 3:
        sm = sorted(mult_by_tid.values(), reverse=True)
        ex1 = (max(tot_m / max(sm[0], 1.0), 1e-6) ** (1.0 / yrs) - 1.0) * 100.0
        ex3 = (max(tot_m / float(np.prod([max(x, 1.0) for x in sm[:3]])), 1e-6) ** (1.0 / yrs) - 1.0) * 100.0

    top1_pct, top5_pct = 0.0, 0.0
    if sym_pnl:
        sv = sorted(sym_pnl.values(), reverse=True)
        tot_p = sum(sv)
        if tot_p > 0:
            top1_pct = round(sv[0] / tot_p * 100.0, 1)
            top5_pct = round(sum(sv[:5]) / tot_p * 100.0, 1)

    n_trades, wr, stop20, re60, tot_cost_L = 0, 0.0, 0.0, 0, 0.0
    if not tr.empty:
        tot_cost_L = round(float(tr["total_cost"].sum()) / 1e5, 2)
        non_trim = tr[tr["exit_reason"] != "pos_cap_trim"].copy()
        n_trades = len(non_trim)
        if n_trades > 0:
            wr = round(float((non_trim["net_pnl"] > 0).mean()) * 100.0, 1)
            stop20 = round(float(((non_trim["days_held"] <= 20) & (non_trim["net_pnl"] <= 0)).mean()) * 100.0, 1)
            non_trim["ed"] = pd.to_datetime(non_trim["entry_date"])
            non_trim["xd"] = pd.to_datetime(non_trim["exit_date"])
            for _, g in non_trim.sort_values(["symbol", "ed"]).groupby("symbol"):
                if len(g) < 2:
                    continue
                ed, xd = g["ed"].to_numpy(), g["xd"].to_numpy()
                for k in range(len(g) - 1):
                    if 0 <= int((ed[k + 1] - xd[k]) / np.timedelta64(1, "D")) <= 60:
                        re60 += 1

    return {
        "strategy": name,
        "start_L": round(float(nav.iloc[0]) / 1e5, 2),
        "final_L": round(float(nav.iloc[-1]) / 1e5, 2),
        "cagr_pct": round(cagr, 2),
        "max_dd_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "ex_top1_cagr": round(ex1, 2),
        "ex_top3_cagr": round(ex3, 2),
        "top1_pnl_pct": top1_pct,
        "top5_pnl_pct": top5_pct,
        "max_pos_wt": res["max_pos_wt_pct"],
        "trades": n_trades,
        "win_rate": wr,
        "stop20d_pct": stop20,
        "reentries_60d": re60,
        "neg_q_nav": neg_q_nav,
        "worst_q_nav": worst_q_nav,
        "neg_q_real": neg_q_real,
        "cost_L": tot_cost_L,
    }


def calendar_returns(series_map: dict[str, pd.Series]) -> pd.DataFrame:
    df = pd.DataFrame(series_map)
    rows = []
    for yr in sorted(df.index.year.unique()):
        sub = df[df.index.year == yr]
        prev = df[df.index.year < yr]
        row = {"year": int(yr)}
        for col in df.columns:
            sv = prev[col].iloc[-1] if len(prev) > 0 else sub[col].iloc[0]
            row[col] = round((sub[col].iloc[-1] / sv - 1.0) * 100.0, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def regime_breakdown(nav_map: dict[str, pd.Series]) -> pd.DataFrame:
    windows = [
        ("2014–2019 (Pre-COVID & 18-19 Bear)", "2014-01-01", "2019-12-31"),
        ("2020–2023 (COVID & Bull Cycle)", "2020-01-01", "2023-12-31"),
        ("2024–2026 (Recent Holdout)", "2024-01-01", "2026-12-31"),
    ]
    rows = []
    for lbl, s_dt, e_dt in windows:
        row = {"regime": lbl}
        for name, ser in nav_map.items():
            sub = ser[(ser.index >= pd.Timestamp(s_dt)) & (ser.index <= pd.Timestamp(e_dt))]
            if len(sub) < 20:
                row[f"{name}_cagr"] = np.nan
                row[f"{name}_dd"] = np.nan
            else:
                yrs = max((sub.index[-1] - sub.index[0]).days / 365.25, 1e-6)
                row[f"{name}_cagr"] = round(((sub.iloc[-1] / sub.iloc[0]) ** (1.0 / yrs) - 1.0) * 100.0, 2)
                row[f"{name}_dd"] = round(float((sub / sub.cummax() - 1.0).min()) * 100.0, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_primary_chart(nav: pd.Series, nifty_nav: pd.Series, eq_df: pd.DataFrame, yr_df: pd.DataFrame, title: str, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(4, 1, figsize=(15, 14), gridspec_kw={"height_ratios": [2.2, 1.0, 0.9, 1.2]})
    dd = (nav / nav.cummax() - 1.0) * 100.0
    dd_n = (nifty_nav / nifty_nav.cummax() - 1.0) * 100.0

    axes[0].plot(nav.index, nav / 1e5, color="#00e676", linewidth=2.2, label=f"{title} -> ₹{nav.iloc[-1]/1e5:.2f}L")
    axes[0].plot(nifty_nav.index, nifty_nav / 1e5, color="#888888", linestyle="--", linewidth=1.3, label=f"Nifty 50 -> ₹{nifty_nav.iloc[-1]/1e5:.2f}L")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("NAV (₹ Lakhs, Log)")
    axes[0].set_title(f"Momentum-Only Multi-Cycle Backtest (2014–Present): {title}")
    axes[0].grid(alpha=0.2)
    axes[0].legend(loc="upper left", fontsize=9)

    axes[1].fill_between(dd.index, dd, 0, color="#00e676", alpha=0.22)
    axes[1].plot(dd.index, dd, color="#00e676", linewidth=1.5, label=f"Mom MaxDD {dd.min():.1f}%")
    axes[1].plot(dd_n.index, dd_n, color="#888888", linestyle="--", linewidth=1.0, label=f"Nifty MaxDD {dd_n.min():.1f}%")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(alpha=0.2)
    axes[1].legend(loc="lower left", fontsize=8.5)

    axes[2].plot(nav.index, eq_df["utilization"].to_numpy() * 100.0, color="#29b6f6", linewidth=1.2, label="Capital Deployed (%)")
    axes[2].plot(nav.index, eq_df["breadth_pct"].to_numpy(), color="#ffd54f", linewidth=1.0, alpha=0.75, label="Universe Breadth >50DMA (%)")
    axes[2].axhline(50.0, color="#ffffff", linestyle=":", linewidth=0.8, alpha=0.4)
    axes[2].set_ylabel("Pct (%)")
    axes[2].set_ylim(0, 105)
    axes[2].grid(alpha=0.2)
    axes[2].legend(loc="lower left", ncol=2, fontsize=8.5)

    x = np.arange(len(yr_df))
    w = 0.38
    axes[3].bar(x - w / 2, yr_df["Mom_Only"], width=w, color="#00e676", label="Momentum Only")
    axes[3].bar(x + w / 2, yr_df["Nifty_50"], width=w, color="#757575", label="Nifty 50")
    axes[3].axhline(0, color="#ffffff", linewidth=0.8, alpha=0.5)
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(yr_df["year"].astype(str), fontsize=8.5)
    axes[3].set_ylabel("Annual Return (%)")
    axes[3].grid(axis="y", alpha=0.2)
    axes[3].legend(loc="upper right", ncol=2, fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_comparison_chart(nav_map: dict[str, pd.Series], nifty_nav: pd.Series, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 1, figsize=(15, 12), gridspec_kw={"height_ratios": [2.2, 1.1, 1.1]})
    palette = ["#ff7043", "#ffd54f", "#00e676", "#29b6f6"]
    labels = list(nav_map.keys())
    colors = {lbl: palette[i % len(palette)] for i, lbl in enumerate(labels)}

    for lbl, s in nav_map.items():
        axes[0].plot(s.index, s / 1e5, color=colors[lbl], linewidth=2.0, label=f"{lbl} -> ₹{s.iloc[-1]/1e5:.2f}L")
        dd = (s / s.cummax() - 1.0) * 100.0
        axes[1].plot(dd.index, dd, color=colors[lbl], linewidth=1.4, label=f"{lbl} (Max {dd.min():.1f}%)")
    axes[0].plot(nifty_nav.index, nifty_nav / 1e5, color="#888888", linestyle="--", linewidth=1.2, label=f"Nifty 50 -> ₹{nifty_nav.iloc[-1]/1e5:.2f}L")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("NAV (₹ Lakhs, Log)")
    axes[0].set_title("Momentum-Only 2014–Present: Baseline vs Capped & Structural Upgrades")
    axes[0].grid(alpha=0.2)
    axes[0].legend(loc="upper left", fontsize=8.5)

    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(alpha=0.2)
    axes[1].legend(loc="lower left", fontsize=8.5)

    yr_df = calendar_returns({**nav_map, "Nifty_50": nifty_nav})
    x = np.arange(len(yr_df))
    w = 0.8 / max(len(labels), 1)
    for idx_k, lbl in enumerate(labels):
        axes[2].bar(x + (idx_k - (len(labels) - 1) / 2.0) * w, yr_df[lbl], width=w, color=colors[lbl], label=lbl)
    axes[2].axhline(0, color="#ffffff", linewidth=0.8, alpha=0.5)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(yr_df["year"].astype(str), fontsize=8.5)
    axes[2].set_ylabel("Annual Return (%)")
    axes[2].grid(axis="y", alpha=0.2)
    axes[2].legend(loc="upper right", ncol=2, fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4N: Momentum-Only Backtest from 2014.")
    parser.add_argument("--start-date", default="2014-01-01")
    parser.add_argument("--capital", type=float, default=500_000.0)
    parser.add_argument("--slippage", type=float, default=0.0015)
    parser.add_argument("--dp-charge", type=float, default=15.93)
    parser.add_argument("--cash-yield", type=float, default=0.06)
    parser.add_argument("--slots", type=int, default=15)
    parser.add_argument("--max-per-sector", type=int, default=3)
    parser.add_argument("--pos-cap", type=float, default=0.10, help="Max single-position weight (0.10 = 10%, 0.0 = uncapped)")
    parser.add_argument("--use-2stg", action="store_true", default=True, help="Use 2-stage Donchian cushion (+20%->25d, +50%->50d)")
    parser.add_argument("--baseline-exit", action="store_true", help="Force live baseline exit (50 DMA + ScoreFade 45%)")
    parser.add_argument("--breadth-scale", action="store_true", default=True, help="Scale slots by universe breadth >50DMA")
    parser.add_argument("--no-breadth-scale", action="store_true", help="Disable breadth slot scaling")
    parser.add_argument("--skip-1m", action="store_true", help="Use 6-1M / 3-1M skip-month momentum score")
    parser.add_argument("--min-liq-cr", type=float, default=10.0)
    parser.add_argument("--exclude-symbols", default="")
    parser.add_argument("--compare", action="store_true", help="Run 4-way 2014 comparison")
    args = parser.parse_args()

    excl_set = {s.strip().upper() for s in args.exclude_symbols.split(",") if s.strip()}
    bench, stocks, sector_map, breadth_pct = load_market_data(args.start_date, exclude_syms=excl_set)
    n_days = len(bench)
    dt_idx = pd.DatetimeIndex(bench["date"])
    nifty_nav = pd.Series((bench["close"].to_numpy() / bench["close"].iloc[0]) * args.capital, index=dt_idx, name="Nifty_50")

    ranked_std = precompute_rankings(n_days, stocks, score_key="mom_score", min_liq_cr=args.min_liq_cr)
    ranked_skip = precompute_rankings(n_days, stocks, score_key="mom_score_skip1m", min_liq_cr=args.min_liq_cr) if (args.skip_1m or args.compare) else ranked_std

    primary_cfg = {
        "use_2stg": not args.baseline_exit,
        "max_slots": args.slots,
        "max_per_sector": args.max_per_sector,
        "max_pos_wt": args.pos_cap,
        "score_key": "mom_score_skip1m" if args.skip_1m else "mom_score",
        "breadth_scale": not args.no_breadth_scale,
    }
    mode_lbl = (
        ("Baseline" if args.baseline_exit else "2Stg")
        + f"_{args.slots}s_Cap{int(round(args.pos_cap*100))}"
        + ("_Breadth" if not args.no_breadth_scale else "")
        + ("_Skip1M" if args.skip_1m else "")
        + (f"_Ex{''.join(sorted(excl_set))}" if excl_set else "")
    )

    res = run_mom_only_backtest(
        bench, stocks, sector_map, breadth_pct,
        ranked_skip if args.skip_1m else ranked_std,
        primary_cfg, initial_capital=args.capital, slippage=args.slippage,
        dp_charge=args.dp_charge, cash_yield_pa=args.cash_yield,
    )

    eq_df, tr_df, op_df = res["equity_df"], res["trades_df"], res["open_df"]
    mom_nav = pd.Series(eq_df["nav"].to_numpy(), index=pd.to_datetime(eq_df["date"]), name="Mom_Only")

    sum_primary = summarize_run(mode_lbl, res, args.slippage, args.dp_charge)
    nif_yrs = max((nifty_nav.index[-1] - nifty_nav.index[0]).days / 365.25, 1e-6)
    nif_cagr = ((nifty_nav.iloc[-1] / nifty_nav.iloc[0]) ** (1.0 / nif_yrs) - 1.0) * 100.0
    nif_dd = float((nifty_nav / nifty_nav.cummax() - 1.0).min()) * 100.0
    nif_rets = nifty_nav.pct_change().fillna(0.0)
    nif_sh = (float(nif_rets.mean()) * 252.0) / (float(nif_rets.std()) * np.sqrt(252.0))
    sum_df = pd.DataFrame([
        sum_primary,
        {"strategy": "Nifty_50", "start_L": round(args.capital / 1e5, 2), "final_L": round(float(nifty_nav.iloc[-1]) / 1e5, 2),
         "cagr_pct": round(nif_cagr, 2), "max_dd_pct": round(nif_dd, 2), "sharpe": round(nif_sh, 2),
         "calmar": round(nif_cagr / abs(nif_dd), 2) if nif_dd < 0 else 0.0},
    ])
    yr_df = calendar_returns({"Mom_Only": mom_nav, "Nifty_50": nifty_nav})
    reg_df = regime_breakdown({"Mom_Only": mom_nav, "Nifty_50": nifty_nav})

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    sum_df.to_csv(ARTIFACTS_DIR / "mom_only_2014_summary.csv", index=False)
    yr_df.to_csv(ARTIFACTS_DIR / "mom_only_2014_yearly.csv", index=False)
    reg_df.to_csv(ARTIFACTS_DIR / "mom_only_2014_regimes.csv", index=False)
    tr_df.to_csv(ARTIFACTS_DIR / "mom_only_2014_trades.csv", index=False)
    op_df.to_csv(ARTIFACTS_DIR / "mom_only_2014_open_positions.csv", index=False)
    eq_df.to_csv(ARTIFACTS_DIR / "mom_only_2014_equity_curve.csv", index=False)
    plot_primary_chart(mom_nav, nifty_nav, eq_df, yr_df, mode_lbl, ARTIFACTS_DIR / "mom_only_2014_chart.png")

    realised = float(tr_df["net_pnl"].sum()) if not tr_df.empty else 0.0
    unrealised = float(op_df["unreal_net"].sum()) if not op_df.empty else 0.0
    rec_nav = args.capital + realised + unrealised + res["cash_yield_earned"]
    print(f"\n=== MOMENTUM-ONLY BACKTEST [{mode_lbl}] ({dt_idx[0].date()} -> {dt_idx[-1].date()}) ===")
    print(sum_df.to_string(index=False))
    print(
        f"Accounting Check: Init ₹{args.capital:,.2f} + Realised ₹{realised:,.2f} + Unrealised ₹{unrealised:,.2f} "
        f"+ CashYield ₹{res['cash_yield_earned']:,.2f} = ₹{rec_nav:,.2f} (Final NAV: ₹{mom_nav.iloc[-1]:,.2f})"
    )
    print("\n=== REGIME BREAKDOWN ===")
    print(reg_df.to_string(index=False))
    print("\n=== CALENDAR YEAR RETURNS (%) ===")
    print(yr_df.to_string(index=False))

    if args.compare:
        comp_specs = [
            ("Baseline_Live_10s", {"use_2stg": False, "max_slots": 10, "max_per_sector": 2, "max_pos_wt": 0.0, "score_key": "mom_score", "breadth_scale": False}, ranked_std),
            ("2Stg_10s_Cap20", {"use_2stg": True, "max_slots": 10, "max_per_sector": 2, "max_pos_wt": 0.20, "score_key": "mom_score", "breadth_scale": False}, ranked_std),
            ("2Stg_15s_Cap10_Breadth", {"use_2stg": True, "max_slots": 15, "max_per_sector": 3, "max_pos_wt": 0.10, "score_key": "mom_score", "breadth_scale": True}, ranked_std),
            ("2Stg_15s_Cap10_Breadth_Skip1M", {"use_2stg": True, "max_slots": 15, "max_per_sector": 3, "max_pos_wt": 0.10, "score_key": "mom_score_skip1m", "breadth_scale": True}, ranked_skip),
        ]
        comp_rows = []
        nav_map: dict[str, pd.Series] = {}
        for lbl, c_cfg, dr in comp_specs:
            r_c = run_mom_only_backtest(
                bench, stocks, sector_map, breadth_pct, dr, c_cfg,
                initial_capital=args.capital, slippage=args.slippage,
                dp_charge=args.dp_charge, cash_yield_pa=args.cash_yield,
            )
            s_c = pd.Series(r_c["equity_df"]["nav"].to_numpy(), index=pd.to_datetime(r_c["equity_df"]["date"]), name=lbl)
            nav_map[lbl] = s_c
            comp_rows.append(summarize_run(lbl, r_c, args.slippage, args.dp_charge))

        comp_df = pd.DataFrame(comp_rows)
        comp_reg = regime_breakdown({**nav_map, "Nifty_50": nifty_nav})
        comp_df.to_csv(ARTIFACTS_DIR / "mom_only_2014_comparison.csv", index=False)
        comp_reg.to_csv(ARTIFACTS_DIR / "mom_only_2014_regimes.csv", index=False)
        plot_comparison_chart(nav_map, nifty_nav, ARTIFACTS_DIR / "mom_only_2014_comparison.png")
        print("\n=== 4-WAY MOMENTUM-ONLY COMPARISON (2014–PRESENT) ===")
        print(comp_df.to_string(index=False))
        print("\n=== 4-WAY REGIME BREAKDOWN ===")
        print(comp_reg.to_string(index=False))

    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
