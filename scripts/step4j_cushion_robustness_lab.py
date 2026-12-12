"""
Step 4J — Cushion Strategy Robustness & Luck-vs-Edge Lab (66 Cushion Variations)

Tests 66 systematic variations of the Winner-Cushion Graduation strategy ONE AT A TIME
on standalone Mom V4 (exact Zerodha delivery costs, 2020-23 Train vs 2024-26 Holdout)
to determine whether Cushion Graduation is a genuine structural edge (broad plateau)
or a single lucky parameter spike.

66 Cushion Variations Across 5 Systematic Grids:
  - Grid 1 (25): 5x5 Core Plateau — Threshold [10, 15, 20, 25, 30%] x Slow SMA [75, 100, 125, 150, 200d]
  - Grid 2 ( 9): Slow EMA Plateau — Threshold [20, 25, 30%] x Slow EMA [80, 100, 125d]
  - Grid 3 (12): Donchian Low     — Threshold [20, 25, 30%] x Lowest-Low [30, 40, 50, 60d]
  - Grid 4 ( 9): Weekly Slow SMA  — Threshold [20, 25, 30%] x Friday-Close [12W, 15W, 20W]
  - Grid 5 (11): Confirmation, Stop-Lock & Partial-SF Variants around the 25% / 100-125 DMA core

5 Automated Gates per Variation (vs Live Mom V4 Baseline):
  - G1_CAGR  : Higher CAGR in BOTH 2020-23 AND 2024-26
  - G2_MaxDD : MaxDD <= 1.0pp worse in BOTH periods
  - G3_Slip25: Higher CAGR at 25 bps one-way stress slippage in BOTH periods
  - G4_Top3  : Higher CAGR after removing Top 3 trades in BOTH periods
  - G5_Churn : Fewer 60-day same-stock re-entries than Baseline (Full period)

Outputs (in artifacts/):
  - step4j_cushion_66_leaderboard.csv
  - step4j_cushion_plateau_summary.csv
  - step4j_cushion_66_chart.png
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

        for w in (50, 60, 75, 100, 125, 150, 200):
            df[f"sma{w}"] = close.rolling(w, min_periods=w).mean()
        for w in (80, 100, 125):
            df[f"ema{w}"] = close.ewm(span=w, adjust=False, min_periods=w).mean()
        for d in (30, 40, 50, 60):
            df[f"low{d}"] = low.rolling(d, min_periods=d).min().shift(1)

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
            "open", "high", "low", "close", "mom_score",
            "sma50", "sma60", "sma75", "sma100", "sma125", "sma150", "sma200",
            "ema80", "ema100", "ema125",
            "low30", "low40", "low50", "low60",
        )
        rec = {c: df[c].to_numpy(dtype=float) for c in fcols}
        rec["qualified"] = df["qualified"].fillna(False).to_numpy(dtype=bool)
        stocks[sym] = rec

    print(f"Loaded {len(stocks)} stocks across {n_days} days ({date_index[0].date()} -> {date_index[-1].date()}).")
    return bench, stocks, sector_map, is_week_end


def precompute_rankings(n_days: int, stocks: dict[str, dict[str, np.ndarray]]) -> list[list[tuple[float, str]]]:
    daily_ranked: list[list[tuple[float, str]]] = []
    syms = list(stocks.keys())
    for i in range(n_days):
        qual = [(float(stocks[sym]["mom_score"][i]), sym) for sym in syms if stocks[sym]["qualified"][i]]
        qual.sort(key=lambda x: x[0], reverse=True)
        daily_ranked.append(qual)
    return daily_ranked


def run_cushion_variant(
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sector_map: dict[str, str],
    is_week_end: np.ndarray,
    daily_ranked: list[list[tuple[float, str]]],
    start_idx: int,
    end_idx: int,
    cfg: dict,
    initial_capital: float = 250_000.0,
    max_slots: int = 10,
    max_per_sector: int = 2,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
    cash_yield_pa: float = 0.06,
) -> dict:
    cush_thresh = cfg.get("cush_thresh")
    cush_type = cfg.get("cush_type", "ma")
    cush_key = cfg.get("cush_key", "sma50")
    cush_days = int(cfg.get("cush_days", 2))
    cush_buf = float(cfg.get("cush_buf", 0.02))
    cush_sl_lock = cfg.get("cush_sl_lock")
    cush_sf_ratio = cfg.get("cush_sf_ratio")

    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = pd.DatetimeIndex(bench["date"])
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0
    sell_var_rate = 0.0010 + 0.000035 * 1.18 + slippage

    cash = initial_capital
    positions: dict[str, dict] = {}
    pending_buys: list[tuple[str, float]] = []
    trades: list[dict] = []

    win_len = end_idx - start_idx + 1
    nav = np.zeros(win_len, dtype=float)
    win_dates = dates[start_idx : end_idx + 1]

    def close_pos(sym: str, pos: dict, fill_px: float, cur_idx: int, reason: str, eq_pre: float) -> float:
        sn = pos["qty"] * fill_px
        sc = calc_sell_cost(sn, slippage, dp_charge)
        np_ = sn - sc
        cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
        pnl = np_ - cb
        ret = (pnl / cb) * 100.0 if cb > 0 else 0.0
        beq = max(eq_pre - pnl, 1.0)
        trades.append(
            {
                "symbol": sym,
                "entry_date": dates[pos["entry_idx"]],
                "exit_date": dates[cur_idx],
                "hold_days": cur_idx - pos["entry_idx"],
                "net_pnl": round(pnl, 2),
                "ret_net_pct": round(ret, 2),
                "port_mult": (beq + pnl) / beq,
                "exit_reason": reason,
            }
        )
        return np_

    for step, i in enumerate(range(start_idx, end_idx + 1)):
        if step > 0 and cash > 0:
            cash *= 1.0 + daily_cash_rate

        eq_pre = cash + sum(
            p["qty"] * (stocks[s]["open"][i] if np.isfinite(stocks[s]["open"][i]) and stocks[s]["open"][i] > 0 else p["entry_px"])
            for s, p in positions.items()
        )

        # 1A. Pending next-open exits
        for sym in list(positions.keys()):
            pos = positions[sym]
            if not pos["pending_exit"]:
                continue
            o = stocks[sym]["open"][i]
            if not np.isfinite(o) or o <= 0:
                continue
            cash += close_pos(sym, pos, o, i, pos["exit_reason"], eq_pre)
            del positions[sym]

        # 1B. Pending next-open buys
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
                    "qty": qty,
                    "entry_px": o,
                    "entry_idx": i,
                    "buy_cost": bc,
                    "stop_px": o * 0.92,
                    "be_px": be_px,
                    "cushioned": False,
                    "below_ma_streak": 0,
                    "pending_exit": False,
                    "exit_reason": "",
                }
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
                cash += close_pos(sym, pos, fp, i, rsn, eq_pre)
                del positions[sym]
                continue

            # Cushion graduation check on EOD close net return
            if cush_thresh is not None and not pos["cushioned"]:
                est_sn = pos["qty"] * c
                est_sc = calc_sell_cost(est_sn, slippage, dp_charge)
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                if cb > 0 and ((est_sn - est_sc - cb) / cb) >= cush_thresh:
                    pos["cushioned"] = True
                    pos["below_ma_streak"] = 0
                    if cush_sl_lock is not None:
                        if cush_sl_lock == 0.0:
                            pos["stop_px"] = max(pos["stop_px"], pos["be_px"])
                        else:
                            pos["stop_px"] = max(pos["stop_px"], pos["entry_px"] * (1.0 + cush_sl_lock))

            # Trend exit: Base 50 DMA vs Graduated Cushion exit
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
                            deep = (cush_buf > 0.0) and (c <= ma_now * (1.0 - cush_buf))
                            if pos["below_ma_streak"] >= cush_days or deep:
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
                elif cush_type == "wk_ma":
                    if wk_end:
                        w_ma = s[cush_key][i]
                        if np.isfinite(w_ma) and c < w_ma:
                            pos["pending_exit"] = True
                            pos["exit_reason"] = f"CUSH_WK_{cush_key.upper()}"
                            continue

        # 3. ScoreFade Exit
        ranked_today = daily_ranked[i]
        top_repl = 0.0
        for sc, cand in ranked_today:
            if cand not in positions:
                top_repl = sc
                break

        for sym, pos in positions.items():
            if pos["pending_exit"] or (i - pos["entry_idx"]) < 5:
                continue
            eff_sf = cush_sf_ratio if pos["cushioned"] else 0.45
            if eff_sf is None:
                continue
            cur_sc = stocks[sym]["mom_score"][i]
            if (not np.isfinite(cur_sc)) or (cur_sc <= 0.0) or (top_repl > 0.0 and cur_sc < eff_sf * top_repl):
                pos["pending_exit"] = True
                pos["exit_reason"] = "SCORE_FADE"

        # 4. EOD NAV
        nav[step] = cash + sum(
            p["qty"] * (stocks[s]["close"][i] if np.isfinite(stocks[s]["close"][i]) else p["entry_px"])
            for s, p in positions.items()
        )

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

    return {"nav": pd.Series(nav, index=win_dates), "trades_df": pd.DataFrame(trades)}


def count_reentries_60d(tr: pd.DataFrame) -> int:
    if tr.empty or len(tr) < 2:
        return 0
    cnt = 0
    for _, g in tr.sort_values(["symbol", "entry_date"]).groupby("symbol"):
        if len(g) < 2:
            continue
        ed, xd = g["entry_date"].to_numpy(), g["exit_date"].to_numpy()
        for k in range(len(g) - 1):
            if 0 <= int((ed[k + 1] - xd[k]) / np.timedelta64(1, "D")) <= 60:
                cnt += 1
    return cnt


def calc_metrics(res: dict) -> dict:
    nav, tr = res["nav"], res["trades_df"]
    yrs = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    tot_m = float(nav.iloc[-1] / nav.iloc[0])
    cagr = (tot_m ** (1.0 / yrs) - 1.0) * 100.0
    rets = nav.pct_change().fillna(0.0)
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1.0).min()) * 100.0

    cagr_ex3 = cagr
    if not tr.empty and len(tr) > 3:
        t3m = float(np.prod(tr.nlargest(3, "port_mult")["port_mult"].clip(lower=1.0).to_numpy()))
        cagr_ex3 = (max(tot_m / t3m, 1e-6) ** (1.0 / yrs) - 1.0) * 100.0

    return {
        "cagr": round(cagr, 2),
        "dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "ex3": round(cagr_ex3, 2),
        "trades": len(tr),
        "hold_d": round(float(tr["hold_days"].mean()), 1) if len(tr) else 0.0,
        "re60": count_reentries_60d(tr),
        "w50": int((tr["ret_net_pct"] >= 50.0).sum()) if len(tr) else 0,
        "w100": int((tr["ret_net_pct"] >= 100.0).sum()) if len(tr) else 0,
    }


def build_66_cushion_variants() -> list[tuple[str, str, dict]]:
    variants: list[tuple[str, str, dict]] = []

    # Grid 1 (25): 5x5 Core Plateau — Threshold [10,15,20,25,30%] x Slow SMA [75,100,125,150,200]
    for th in (10, 15, 20, 25, 30):
        for ma in (75, 100, 125, 150, 200):
            variants.append((
                "1_Core_SMA_5x5",
                f"cush{th}_sma{ma}",
                {"cush_thresh": th / 100.0, "cush_type": "ma", "cush_key": f"sma{ma}", "cush_days": 2, "cush_buf": 0.02},
            ))

    # Grid 2 (9): Slow EMA Plateau — Threshold [20,25,30%] x EMA [80,100,125]
    for th in (20, 25, 30):
        for ma in (80, 100, 125):
            variants.append((
                "2_Slow_EMA",
                f"cush{th}_ema{ma}",
                {"cush_thresh": th / 100.0, "cush_type": "ma", "cush_key": f"ema{ma}", "cush_days": 2, "cush_buf": 0.02},
            ))

    # Grid 3 (12): Donchian Lowest-Low — Threshold [20,25,30%] x Low [30,40,50,60d]
    for th in (20, 25, 30):
        for d in (30, 40, 50, 60):
            variants.append((
                "3_Donchian_Low",
                f"cush{th}_donch{d}",
                {"cush_thresh": th / 100.0, "cush_type": "donch", "cush_key": f"low{d}"},
            ))

    # Grid 4 (9): Weekly Friday-Close SMA — Threshold [20,25,30%] x [12W(60d), 15W(75d), 20W(100d)]
    for th in (20, 25, 30):
        for wk, d in ((12, 60), (15, 75), (20, 100)):
            variants.append((
                "4_Weekly_SMA",
                f"cush{th}_wk{wk}w",
                {"cush_thresh": th / 100.0, "cush_type": "wk_ma", "cush_key": f"sma{d}"},
            ))

    # Grid 5 (11): Confirmation, Stop-Lock & Partial-SF Mechanics around 25% / 100-125 DMA
    variants.extend([
        ("5_Mechanics", "cush25_sma100_1draw", {"cush_thresh": 0.25, "cush_type": "ma", "cush_key": "sma100", "cush_days": 1, "cush_buf": 0.0}),
        ("5_Mechanics", "cush25_sma100_3d3p", {"cush_thresh": 0.25, "cush_type": "ma", "cush_key": "sma100", "cush_days": 3, "cush_buf": 0.03}),
        ("5_Mechanics", "cush25_sma125_1draw", {"cush_thresh": 0.25, "cush_type": "ma", "cush_key": "sma125", "cush_days": 1, "cush_buf": 0.0}),
        ("5_Mechanics", "cush25_sma125_3d3p", {"cush_thresh": 0.25, "cush_type": "ma", "cush_key": "sma125", "cush_days": 3, "cush_buf": 0.03}),
        ("5_Mechanics", "cush20_sma125_beSL", {"cush_thresh": 0.20, "cush_type": "ma", "cush_key": "sma125", "cush_sl_lock": 0.0}),
        ("5_Mechanics", "cush25_sma125_beSL", {"cush_thresh": 0.25, "cush_type": "ma", "cush_key": "sma125", "cush_sl_lock": 0.0}),
        ("5_Mechanics", "cush30_sma125_beSL", {"cush_thresh": 0.30, "cush_type": "ma", "cush_key": "sma125", "cush_sl_lock": 0.0}),
        ("5_Mechanics", "cush25_sma100_lock10", {"cush_thresh": 0.25, "cush_type": "ma", "cush_key": "sma100", "cush_sl_lock": 0.10}),
        ("5_Mechanics", "cush25_sma125_lock10", {"cush_thresh": 0.25, "cush_type": "ma", "cush_key": "sma125", "cush_sl_lock": 0.10}),
        ("5_Mechanics", "cush25_sma100_sf25", {"cush_thresh": 0.25, "cush_type": "ma", "cush_key": "sma100", "cush_sf_ratio": 0.25}),
        ("5_Mechanics", "cush25_sma125_sf25", {"cush_thresh": 0.25, "cush_type": "ma", "cush_key": "sma125", "cush_sf_ratio": 0.25}),
    ])
    return variants


def plot_plateau_report(lb: pd.DataFrame, base_row: dict, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Step 4J: Cushion Robustness Lab (66 Variations — Luck vs. Real Plateau Proof)", fontsize=14, fontweight="bold")

    df = lb[lb["variant"] != "00_BASELINE_MOM_V4"].copy()
    ths = [10, 15, 20, 25, 30]
    mas = [75, 100, 125, 150, 200]

    mat_tr = np.zeros((5, 5))
    mat_oo = np.zeros((5, 5))
    mat_gt = np.zeros((5, 5), dtype=int)
    lookup = df.set_index("variant")
    for r_i, th in enumerate(ths):
        for c_i, ma in enumerate(mas):
            k = f"cush{th}_sma{ma}"
            if k in lookup.index:
                row = lookup.loc[k]
                mat_tr[r_i, c_i] = row["train_cagr"] - base_row["train_cagr"]
                mat_oo[r_i, c_i] = row["oos_cagr"] - base_row["oos_cagr"]
                mat_gt[r_i, c_i] = int(row["gates_passed"])

    ax1 = axes[0, 0]
    im1 = ax1.imshow(mat_tr, cmap="RdYlGn", vmin=-10, vmax=15, aspect="auto")
    ax1.set_xticks(range(5))
    ax1.set_xticklabels([f"{m}D" for m in mas])
    ax1.set_yticks(range(5))
    ax1.set_yticklabels([f"+{t}%" for t in ths])
    ax1.set_xlabel("Graduated Slow SMA")
    ax1.set_ylabel("Cushion Activation Threshold")
    ax1.set_title(f"5x5 Plateau: Train 2020–23 CAGR Delta vs Base ({base_row['train_cagr']:.1f}%)")
    for r_i in range(5):
        for c_i in range(5):
            ax1.text(c_i, r_i, f"{mat_tr[r_i, c_i]:+.1f}pp\n({mat_gt[r_i, c_i]}/5)", ha="center", va="center", color="black", fontsize=8.5, fontweight="bold")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    ax2 = axes[0, 1]
    im2 = ax2.imshow(mat_oo, cmap="RdYlGn", vmin=-5, vmax=25, aspect="auto")
    ax2.set_xticks(range(5))
    ax2.set_xticklabels([f"{m}D" for m in mas])
    ax2.set_yticks(range(5))
    ax2.set_yticklabels([f"+{t}%" for t in ths])
    ax2.set_xlabel("Graduated Slow SMA")
    ax2.set_ylabel("Cushion Activation Threshold")
    ax2.set_title(f"5x5 Plateau: Holdout 2024–26 CAGR Delta vs Base ({base_row['oos_cagr']:.1f}%)")
    for r_i in range(5):
        for c_i in range(5):
            ax2.text(c_i, r_i, f"{mat_oo[r_i, c_i]:+.1f}pp\n({mat_gt[r_i, c_i]}/5)", ha="center", va="center", color="black", fontsize=8.5, fontweight="bold")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    ax3 = axes[1, 0]
    beat_pct = (df["oos_cagr"] > base_row["oos_cagr"]).mean() * 100.0
    ax3.hist(df["oos_cagr"], bins=22, color="#29b6f6", alpha=0.8)
    ax3.axvline(base_row["oos_cagr"], color="#ff5252", linestyle="--", linewidth=2.0, label=f"Baseline ({base_row['oos_cagr']:.1f}%)")
    ax3.axvline(df["oos_cagr"].median(), color="#00e676", linewidth=2.0, label=f"Median of 66 Variants ({df['oos_cagr'].median():.1f}%)")
    ax3.set_title(f"Distribution of All 66 Cushion Variants ({beat_pct:.1f}% Beat Baseline in Holdout)")
    ax3.set_xlabel("Holdout 2024–26 CAGR (%)")
    ax3.set_ylabel("Number of Cushion Variants")
    ax3.grid(alpha=0.2)
    ax3.legend(fontsize=8.5)

    ax4 = axes[1, 1]
    cols = ["#00e676" if g == 5 else ("#ffd54f" if g == 4 else "#78909c") for g in df["gates_passed"]]
    ax4.scatter(df["train_cagr"], df["oos_cagr"], c=cols, s=42, alpha=0.85)
    ax4.axvline(base_row["train_cagr"], color="#ff5252", linestyle="--", linewidth=1.2)
    ax4.axhline(base_row["oos_cagr"], color="#ff5252", linestyle="--", linewidth=1.2)
    ax4.scatter([base_row["train_cagr"]], [base_row["oos_cagr"]], color="#ff5252", marker="*", s=200, label="Baseline Mom V4", zorder=5)
    ax4.set_title("All 66 Variants: Train vs Holdout CAGR (Green=5/5, Gold=4/5)")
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
    parser = argparse.ArgumentParser(description="Step 4J: Cushion Robustness & Luck-vs-Edge Lab (66 Variations).")
    parser.add_argument("--slippage", type=float, default=0.0015)
    parser.add_argument("--stress-slippage", type=float, default=0.0025)
    args = parser.parse_args()

    bench, stocks, sector_map, is_week_end = load_market_data("2020-01-01")
    daily_ranked = precompute_rankings(len(bench), stocks)
    dates = pd.DatetimeIndex(bench["date"])

    train_mask = (dates >= pd.Timestamp("2020-01-01")) & (dates <= pd.Timestamp("2023-12-31"))
    oos_mask = dates >= pd.Timestamp("2024-01-01")
    ts, te = int(np.where(train_mask)[0][0]), int(np.where(train_mask)[0][-1])
    os_, oe = int(np.where(oos_mask)[0][0]), int(np.where(oos_mask)[0][-1])
    fs, fe = 0, len(dates) - 1

    def eval_cfg(cfg: dict, slip: float) -> tuple[dict, dict, dict]:
        m_tr = calc_metrics(run_cushion_variant(bench, stocks, sector_map, is_week_end, daily_ranked, ts, te, cfg, slippage=slip))
        m_oo = calc_metrics(run_cushion_variant(bench, stocks, sector_map, is_week_end, daily_ranked, os_, oe, cfg, slippage=slip))
        m_fu = calc_metrics(run_cushion_variant(bench, stocks, sector_map, is_week_end, daily_ranked, fs, fe, cfg, slippage=slip))
        return m_tr, m_oo, m_fu

    b_tr, b_oo, b_fu = eval_cfg({}, args.slippage)
    bs_tr = calc_metrics(run_cushion_variant(bench, stocks, sector_map, is_week_end, daily_ranked, ts, te, {}, slippage=args.stress_slippage))
    bs_oo = calc_metrics(run_cushion_variant(bench, stocks, sector_map, is_week_end, daily_ranked, os_, oe, {}, slippage=args.stress_slippage))

    base_row = {
        "grid": "0_Baseline",
        "variant": "00_BASELINE_MOM_V4",
        "train_cagr": b_tr["cagr"], "train_dd": b_tr["dd"],
        "oos_cagr": b_oo["cagr"], "oos_dd": b_oo["dd"],
        "full_cagr": b_fu["cagr"], "full_dd": b_fu["dd"], "full_sharpe": b_fu["sharpe"],
        "full_trades": b_fu["trades"], "avg_hold_d": b_fu["hold_d"],
        "reentries_60d": b_fu["re60"], "win_ge_50": b_fu["w50"], "win_ge_100": b_fu["w100"],
        "g1_cagr": "BASE", "g2_maxdd": "BASE", "g3_slip25": "BASE", "g4_top3": "BASE", "g5_churn": "BASE",
        "gates_passed": 0,
    }
    rows = [base_row]

    for grid_name, v_name, cfg in build_66_cushion_variants():
        m_tr, m_oo, m_fu = eval_cfg(cfg, args.slippage)
        g1 = (m_tr["cagr"] > b_tr["cagr"]) and (m_oo["cagr"] > b_oo["cagr"])
        g2 = (m_tr["dd"] >= b_tr["dd"] - 1.0) and (m_oo["dd"] >= b_oo["dd"] - 1.0)
        g4 = (m_tr["ex3"] > b_tr["ex3"]) and (m_oo["ex3"] > b_oo["ex3"])
        g5 = m_fu["re60"] < b_fu["re60"]

        ms_tr = calc_metrics(run_cushion_variant(bench, stocks, sector_map, is_week_end, daily_ranked, ts, te, cfg, slippage=args.stress_slippage))
        ms_oo = calc_metrics(run_cushion_variant(bench, stocks, sector_map, is_week_end, daily_ranked, os_, oe, cfg, slippage=args.stress_slippage))
        g3 = (ms_tr["cagr"] > bs_tr["cagr"]) and (ms_oo["cagr"] > bs_oo["cagr"])

        gp = int(g1) + int(g2) + int(g3) + int(g4) + int(g5)
        rows.append(
            {
                "grid": grid_name,
                "variant": v_name,
                "train_cagr": m_tr["cagr"], "train_dd": m_tr["dd"],
                "oos_cagr": m_oo["cagr"], "oos_dd": m_oo["dd"],
                "full_cagr": m_fu["cagr"], "full_dd": m_fu["dd"], "full_sharpe": m_fu["sharpe"],
                "full_trades": m_fu["trades"], "avg_hold_d": m_fu["hold_d"],
                "reentries_60d": m_fu["re60"], "win_ge_50": m_fu["w50"], "win_ge_100": m_fu["w100"],
                "g1_cagr": "PASS" if g1 else "FAIL",
                "g2_maxdd": "PASS" if g2 else "FAIL",
                "g3_slip25": "PASS" if g3 else "FAIL",
                "g4_top3": "PASS" if g4 else "FAIL",
                "g5_churn": "PASS" if g5 else "FAIL",
                "gates_passed": gp,
            }
        )

    lb = pd.DataFrame(rows)
    lb_sorted = pd.concat(
        [lb.iloc[[0]], lb.iloc[1:].sort_values(["gates_passed", "oos_cagr", "full_cagr"], ascending=[False, False, False])],
        ignore_index=True,
    )

    df_c = lb_sorted.iloc[1:].copy()
    plateau_summary = pd.DataFrame(
        [
            {
                "total_cushion_variants": len(df_c),
                "beat_oos_cagr_pct": round((df_c["oos_cagr"] > b_oo["cagr"]).mean() * 100.0, 1),
                "beat_both_cagr_pct": round((df_c["g1_cagr"] == "PASS").mean() * 100.0, 1),
                "beat_oos_dd_pct": round((df_c["oos_dd"] >= b_oo["dd"]).mean() * 100.0, 1),
                "less_churn_pct": round((df_c["g5_churn"] == "PASS").mean() * 100.0, 1),
                "pass_5of5_count": int((df_c["gates_passed"] == 5).sum()),
                "pass_4plus_count": int((df_c["gates_passed"] >= 4).sum()),
                "median_train_cagr": round(float(df_c["train_cagr"].median()), 2),
                "median_oos_cagr": round(float(df_c["oos_cagr"].median()), 2),
                "median_full_cagr": round(float(df_c["full_cagr"].median()), 2),
                "median_reentries_60d": int(df_c["reentries_60d"].median()),
                "verdict": "GENUINE_STRUCTURAL_EDGE" if ((df_c["g1_cagr"] == "PASS").mean() >= 0.70 and (df_c["oos_cagr"].median() > b_oo["cagr"] + 5.0)) else "MIXED_OR_FRAGILE",
            }
        ]
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_lb = ARTIFACTS_DIR / "step4j_cushion_66_leaderboard.csv"
    out_ps = ARTIFACTS_DIR / "step4j_cushion_plateau_summary.csv"
    out_png = ARTIFACTS_DIR / "step4j_cushion_66_chart.png"

    lb_sorted.to_csv(out_lb, index=False)
    plateau_summary.to_csv(out_ps, index=False)
    plot_plateau_report(lb_sorted, base_row, out_png)

    print(f"\n=== STEP 4J: CUSHION ROBUSTNESS LAB (66 VARIATIONS) — Done in {time.time() - t0:.1f}s ===")
    print("\n--- LUCK VS. REAL EDGE PLATEAU SUMMARY ---")
    print(plateau_summary.to_string(index=False))
    print("\n--- TOP 20 CUSHION VARIATIONS ---")
    print(lb_sorted.head(21).to_string(index=False))
    print(f"\nSaved: {out_lb}, {out_ps}, {out_png}")


if __name__ == "__main__":
    main()
