"""
Step 4I — Mega Exit Strategy Lab (42 Structural Exit Strategies Across 7 Families)

Tests 42 distinct exit strategies ONE AT A TIME on standalone Mom V4 (ML 22d unchanged)
using exact Zerodha delivery costs and strict 2020-23 (Train) vs 2024-26 (Holdout) splits.

Evaluation Gates (all computed automatically):
  - G1_CAGR      : Higher CAGR than Baseline in BOTH 2020-23 AND 2024-26.
  - G2_MaxDD     : MaxDD <= 1.0pp worse than Baseline in BOTH periods.
  - G3_Slip25    : Higher CAGR than Baseline at 25 bps one-way stress slippage in BOTH periods.
  - G4_Top3      : Higher CAGR than Baseline after removing Top 3 trades in BOTH periods.
  - G5_LessChurn : Fewer 60-day same-stock re-entries than Baseline over Full period.

Outputs (in artifacts/):
  - step4i_mega_exit_leaderboard.csv
  - step4i_mega_exit_chart.png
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


def compute_kama(close: np.ndarray, er_n: int = 10, fast_n: int = 2, slow_n: int = 50) -> np.ndarray:
    n = len(close)
    kama = np.full(n, np.nan, dtype=float)
    fast_sc = 2.0 / (fast_n + 1.0)
    slow_sc = 2.0 / (slow_n + 1.0)
    if n <= er_n:
        return kama
    kama[er_n] = close[er_n]
    for i in range(er_n + 1, n):
        if not np.isfinite(close[i]) or not np.isfinite(kama[i - 1]):
            kama[i] = close[i]
            continue
        change = abs(close[i] - close[i - er_n])
        vol = np.nansum(np.abs(np.diff(close[i - er_n : i + 1])))
        er = change / vol if vol > 0 else 0.0
        sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        kama[i] = kama[i - 1] + sc * (close[i] - kama[i - 1])
    return kama


def compute_psar_bull(high: np.ndarray, low: np.ndarray, af_step: float = 0.02, af_max: float = 0.20) -> np.ndarray:
    n = len(high)
    bull = np.ones(n, dtype=bool)
    if n < 3:
        return bull
    is_bull = True
    sar = low[0]
    ep = high[0]
    af = af_step
    for i in range(1, n):
        if not np.isfinite(high[i]) or not np.isfinite(low[i]):
            bull[i] = is_bull
            continue
        sar = sar + af * (ep - sar)
        if is_bull:
            sar = min(sar, low[i - 1], low[max(0, i - 2)])
            if low[i] < sar:
                is_bull = False
                sar = ep
                ep = low[i]
                af = af_step
            else:
                if high[i] > ep:
                    ep = high[i]
                    af = min(af + af_step, af_max)
        else:
            sar = max(sar, high[i - 1], high[max(0, i - 2)])
            if high[i] > sar:
                is_bull = True
                sar = ep
                ep = high[i]
                af = af_step
            else:
                if low[i] < ep:
                    ep = low[i]
                    af = min(af + af_step, af_max)
        bull[i] = is_bull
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
        prev_c = close.shift(1)

        tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
        atr14 = tr.rolling(14, min_periods=14).mean()
        df["atr14"] = atr14

        for w in (20, 50, 75, 100, 125, 200):
            df[f"sma{w}"] = close.rolling(w, min_periods=w).mean()
        for w in (20, 34, 50, 65):
            df[f"ema{w}"] = close.ewm(span=w, adjust=False, min_periods=w).mean()

        df["sma50_slope5"] = df["sma50"] - df["sma50"].shift(5)
        df["kama50"] = compute_kama(close.to_numpy(dtype=float), 10, 2, 50)
        df["psar_bull"] = compute_psar_bull(high.to_numpy(dtype=float), low.to_numpy(dtype=float))

        df["high22"] = high.rolling(22, min_periods=22).max()
        df["high252"] = high.rolling(252, min_periods=200).max()
        df["low40"] = low.rolling(40, min_periods=40).min().shift(1)
        df["bb_low20"] = df["sma20"] - 2.0 * close.rolling(20, min_periods=20).std()
        df["kelt_low20"] = df["ema20"] - 2.0 * atr14
        df["kelt_low50"] = df["ema50"] - 1.5 * atr14

        delta = close.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        rs = gain / loss.replace(0.0, np.nan)
        df["rsi14"] = 100.0 - (100.0 / (1.0 + rs))

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        df["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()
        df["roc20"] = close.pct_change(20)

        up_move = high.diff()
        dn_move = -low.diff()
        plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
        atr_ewm = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().replace(0.0, np.nan)
        plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean() / atr_ewm
        minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean() / atr_ewm
        dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
        df["adx14"] = dx.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        df["di_bear"] = minus_di > plus_di

        ret_3m = close.pct_change(63)
        ret_6m = close.pct_change(126)
        vol_6m = close.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)
        if has_vol:
            med_to_cr = (close * df["volume"].astype(float)).rolling(20, min_periods=10).median() / 1e7
        else:
            med_to_cr = pd.Series(10.0, index=df.index)

        mom_score = (0.50 * ret_6m + 0.50 * ret_3m) / (vol_6m + 0.05)
        df["mom_score"] = mom_score
        df["mom_score_s5"] = mom_score.rolling(5, min_periods=3).mean()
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

        float_cols = (
            "open", "high", "low", "close", "atr14", "sma20", "sma50", "sma75", "sma100", "sma125",
            "ema20", "ema34", "ema50", "ema65", "sma50_slope5", "kama50", "high22", "high252", "low40",
            "bb_low20", "kelt_low20", "kelt_low50", "rsi14", "macd_hist", "roc20", "adx14",
            "mom_score", "mom_score_s5",
        )
        rec = {c: df[c].to_numpy(dtype=float) for c in float_cols}
        rec["qualified"] = df["qualified"].fillna(False).to_numpy(dtype=bool)
        rec["psar_bull"] = df["psar_bull"].fillna(True).to_numpy(dtype=bool)
        rec["di_bear"] = df["di_bear"].fillna(False).to_numpy(dtype=bool)
        stocks[sym] = rec

    print(f"Loaded {len(stocks)} stocks across {n_days} days ({date_index[0].date()} -> {date_index[-1].date()}).")
    return bench, stocks, sector_map, is_week_end


def precompute_rankings(
    n_days: int,
    stocks: dict[str, dict[str, np.ndarray]],
) -> tuple[list[list[tuple[float, str]]], list[dict[str, int]]]:
    daily_ranked: list[list[tuple[float, str]]] = []
    daily_rank_map: list[dict[str, int]] = []
    syms = list(stocks.keys())
    for i in range(n_days):
        qual, valid = [], []
        for sym in syms:
            sc = stocks[sym]["mom_score"][i]
            if np.isfinite(sc):
                sf = float(sc)
                valid.append((sf, sym))
                if stocks[sym]["qualified"][i]:
                    qual.append((sf, sym))
        qual.sort(key=lambda x: x[0], reverse=True)
        valid.sort(key=lambda x: x[0], reverse=True)
        daily_ranked.append(qual)
        daily_rank_map.append({sym: r + 1 for r, (_, sym) in enumerate(valid)})
    return daily_ranked, daily_rank_map


def run_strategy(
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
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
    cash_yield_pa: float = 0.06,
) -> dict:
    trend_mode = cfg.get("trend_mode", "sma50")
    close_sl_pct = cfg.get("close_sl_pct")
    hard_sl_pct = float(cfg.get("hard_sl_pct", 0.08))
    sf_ratio = cfg.get("sf_ratio", 0.45)
    sf_min_hold = int(cfg.get("sf_min_hold", 5))
    sf_only_below_ret = cfg.get("sf_only_below_ret")
    sf_use_s5 = bool(cfg.get("sf_use_s5", False))
    rank_drop_exit = cfg.get("rank_drop_exit")
    cush_thresh = cfg.get("cush_thresh")
    cush_mode = cfg.get("cush_mode", "sma100")
    giveback_act = cfg.get("giveback_act")
    giveback_frac = cfg.get("giveback_frac")
    hw_trail_pct = cfg.get("hw_trail_pct")
    climax_exit = bool(cfg.get("climax_exit", False))
    rsi_exit = cfg.get("rsi_exit")
    macd_3d_exit = bool(cfg.get("macd_3d_exit", False))
    roc20_exit = cfg.get("roc20_exit")
    adx_collapse = bool(cfg.get("adx_collapse", False))
    bear_tight_20 = bool(cfg.get("bear_tight_20", False))
    quick_cut_loser = bool(cfg.get("quick_cut_loser", False))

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
            rmap_now = daily_rank_map[i]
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
                sl_p = float(close_sl_pct) if close_sl_pct is not None else hard_sl_pct
                positions[sym] = {
                    "qty": qty,
                    "entry_px": o,
                    "entry_idx": i,
                    "buy_cost": bc,
                    "stop_px": o * (1.0 - sl_p),
                    "entry_rank": rmap_now.get(sym, 10),
                    "highest_close": o,
                    "max_net_ret": 0.0,
                    "cushioned": False,
                    "below_ma_streak": 0,
                    "below_20_streak": 0,
                    "macd_neg_streak": 0,
                    "pending_exit": False,
                    "exit_reason": "",
                }
            pending_buys = []

        # 2. Stops & Technical Exits
        wk_end = bool(is_week_end[i])
        mkt_bull = bool(nifty_ok[i])
        rmap = daily_rank_map[i]

        for sym in list(positions.keys()):
            pos = positions[sym]
            s = stocks[sym]
            o, h, l, c = s["open"][i], s["high"][i], s["low"][i], s["close"][i]
            if not np.isfinite(c):
                continue

            if close_sl_pct is None:
                if (i == pos["entry_idx"] and np.isfinite(l) and l <= pos["stop_px"]) or (
                    i > pos["entry_idx"] and ((np.isfinite(o) and o <= pos["stop_px"]) or (np.isfinite(l) and l <= pos["stop_px"]))
                ):
                    fp = o if (i > pos["entry_idx"] and np.isfinite(o) and o <= pos["stop_px"]) else pos["stop_px"]
                    rsn = "STOP_GAP" if (i > pos["entry_idx"] and np.isfinite(o) and o <= pos["stop_px"]) else "HARD_SL"
                    cash += close_pos(sym, pos, fp, i, rsn, eq_pre)
                    del positions[sym]
                    continue
            else:
                if c <= pos["stop_px"]:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "CLOSE_SL"
                    continue

            est_sn = pos["qty"] * c
            est_sc = calc_sell_cost(est_sn, slippage, dp_charge)
            cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
            net_ret = (est_sn - est_sc - cb) / cb if cb > 0 else 0.0
            if c > pos["highest_close"]:
                pos["highest_close"] = c
            if net_ret > pos["max_net_ret"]:
                pos["max_net_ret"] = net_ret
            hold_d = i - pos["entry_idx"]

            if cush_thresh is not None and not pos["cushioned"] and net_ret >= cush_thresh:
                pos["cushioned"] = True

            if giveback_act is not None and pos["max_net_ret"] >= giveback_act:
                if net_ret <= pos["max_net_ret"] * (1.0 - float(giveback_frac)):
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "PROFIT_GIVEBACK"
                    continue

            if climax_exit and net_ret >= 0.40:
                rsi = s["rsi14"][i]
                if np.isfinite(rsi) and rsi > 85.0 and np.isfinite(o) and c < o and ((h - l) / c) > 0.04:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "CLIMAX_TOP"
                    continue

            if rsi_exit is not None:
                rsi = s["rsi14"][i]
                if np.isfinite(rsi) and rsi < rsi_exit:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = f"RSI_{rsi_exit}"
                    continue

            if macd_3d_exit:
                mh = s["macd_hist"][i]
                pos["macd_neg_streak"] = pos["macd_neg_streak"] + 1 if (np.isfinite(mh) and mh < 0.0) else 0
                if pos["macd_neg_streak"] >= 3 and np.isfinite(s["sma20"][i]) and c < s["sma20"][i]:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "MACD_3D_20DMA"
                    continue

            if roc20_exit is not None:
                r20 = s["roc20"][i]
                if np.isfinite(r20) and r20 <= roc20_exit:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "ROC20_DROP"
                    continue

            if adx_collapse:
                adx = s["adx14"][i]
                if np.isfinite(adx) and adx < 18.0 and s["di_bear"][i]:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "ADX_COLLAPSE"
                    continue

            if rank_drop_exit is not None and hold_d >= sf_min_hold:
                if rmap.get(sym, 999) - pos["entry_rank"] >= rank_drop_exit:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "RANK_DROP"
                    continue

            if quick_cut_loser:
                pos["below_20_streak"] = pos["below_20_streak"] + 1 if (np.isfinite(s["sma20"][i]) and c < s["sma20"][i]) else 0
                if net_ret <= -0.04 and pos["below_20_streak"] >= 2:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "QUICK_CUT_LOSER"
                    continue

            active_mode = cush_mode if pos["cushioned"] else ("sma20_bear" if (bear_tight_20 and not mkt_bull) else trend_mode)

            if active_mode in ("sma50", "ema50", "ema34", "ema65", "kama50", "sma75", "sma100", "sma125"):
                ma_val = s[active_mode][i]
                if np.isfinite(ma_val):
                    if c < ma_val:
                        pos["below_ma_streak"] += 1
                        if pos["below_ma_streak"] >= 2 or c <= ma_val * 0.98:
                            pos["pending_exit"] = True
                            pos["exit_reason"] = active_mode.upper()
                            continue
                    else:
                        pos["below_ma_streak"] = 0
            elif active_mode == "sma20_bear":
                ma_val = s["sma20"][i]
                if np.isfinite(ma_val) and c < ma_val:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "BEAR_SMA20"
                    continue
            elif active_mode == "sma20_50_cross":
                if np.isfinite(s["sma20"][i]) and np.isfinite(s["sma50"][i]) and s["sma20"][i] < s["sma50"][i]:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "DEATH_CROSS_20_50"
                    continue
            elif active_mode == "sma50_slope":
                ma_val, slp = s["sma50"][i], s["sma50_slope5"][i]
                if np.isfinite(ma_val) and np.isfinite(slp) and c < ma_val and slp < 0.0:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "SMA50_SLOPE_NEG"
                    continue
            elif active_mode in ("chand_3", "chand_4"):
                k_ch = 3.0 if active_mode == "chand_3" else 4.0
                h22, atr = s["high22"][i], s["atr14"][i]
                if np.isfinite(h22) and np.isfinite(atr) and c < (h22 - k_ch * atr):
                    pos["pending_exit"] = True
                    pos["exit_reason"] = active_mode.upper()
                    continue
            elif active_mode in ("kelt_low20", "kelt_low50", "bb_low20"):
                band = s[active_mode][i]
                if np.isfinite(band) and c < band:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = active_mode.upper()
                    continue
            elif active_mode == "psar":
                if not s["psar_bull"][i]:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "PSAR_FLIP"
                    continue
            elif active_mode == "wk_sma50":
                if wk_end and np.isfinite(s["sma50"][i]) and c < s["sma50"][i]:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "WK_SMA50"
                    continue
            elif active_mode == "wk_sma75":
                if wk_end and np.isfinite(s["sma75"][i]) and c < s["sma75"][i]:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "WK_SMA75"
                    continue
            elif active_mode == "donch40":
                if np.isfinite(s["low40"][i]) and c < s["low40"][i]:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "DONCH40"
                    continue
            elif active_mode == "hw_trail":
                if c <= pos["highest_close"] * (1.0 - float(hw_trail_pct)):
                    pos["pending_exit"] = True
                    pos["exit_reason"] = f"HW_TRAIL_{int(hw_trail_pct*100)}"
                    continue
            elif active_mode == "drop_52w_20":
                if np.isfinite(s["high252"][i]) and c < 0.80 * s["high252"][i]:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "DROP_20_52WH"
                    continue

        # 3. ScoreFade Exit
        ranked_today = daily_ranked[i]
        if sf_ratio is not None:
            top_repl = 0.0
            for sc, cand in ranked_today:
                if cand not in positions:
                    top_repl = sc
                    break

            for sym, pos in positions.items():
                if pos["pending_exit"] or pos["cushioned"] or (i - pos["entry_idx"]) < sf_min_hold:
                    continue
                if sf_only_below_ret is not None:
                    c_now = stocks[sym]["close"][i]
                    cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                    cur_net = ((pos["qty"] * c_now - calc_sell_cost(pos["qty"] * c_now, slippage, dp_charge)) - cb) / cb if cb > 0 else 0.0
                    if cur_net >= sf_only_below_ret:
                        continue
                sc_key = "mom_score_s5" if sf_use_s5 else "mom_score"
                cur_sc = stocks[sym][sc_key][i]
                if (not np.isfinite(cur_sc)) or (cur_sc <= 0.0) or (top_repl > 0.0 and cur_sc < sf_ratio * top_repl):
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "SCORE_FADE"

        # 4. EOD NAV
        nav[step] = cash + sum(
            p["qty"] * (stocks[s]["close"][i] if np.isfinite(stocks[s]["close"][i]) else p["entry_px"])
            for s, p in positions.items()
        )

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


def get_42_strategies() -> list[tuple[str, str, dict]]:
    return [
        # Family 1: Moving Average & Adaptive Trend (6)
        ("1_MA_Adaptive", "01_ema50_exit", {"trend_mode": "ema50"}),
        ("1_MA_Adaptive", "02_ema34_exit", {"trend_mode": "ema34"}),
        ("1_MA_Adaptive", "03_ema65_exit", {"trend_mode": "ema65"}),
        ("1_MA_Adaptive", "04_kama50_exit", {"trend_mode": "kama50"}),
        ("1_MA_Adaptive", "05_sma20_50_cross", {"trend_mode": "sma20_50_cross"}),
        ("1_MA_Adaptive", "06_sma50_slope_neg", {"trend_mode": "sma50_slope"}),
        # Family 2: Volatility & Channel Trails (6)
        ("2_Vol_Channel", "07_chandelier_3atr", {"trend_mode": "chand_3"}),
        ("2_Vol_Channel", "08_chandelier_4atr", {"trend_mode": "chand_4"}),
        ("2_Vol_Channel", "09_keltner_low20", {"trend_mode": "kelt_low20"}),
        ("2_Vol_Channel", "10_keltner_low50", {"trend_mode": "kelt_low50"}),
        ("2_Vol_Channel", "11_bollinger_low20", {"trend_mode": "bb_low20"}),
        ("2_Vol_Channel", "12_psar_exit", {"trend_mode": "psar"}),
        # Family 3: Winner-Cushion Graduation (6)
        ("3_Cushion_Grad", "13_cush25_100dma", {"cush_thresh": 0.25, "cush_mode": "sma100"}),
        ("3_Cushion_Grad", "14_cush25_75dma", {"cush_thresh": 0.25, "cush_mode": "sma75"}),
        ("3_Cushion_Grad", "15_cush25_125dma", {"cush_thresh": 0.25, "cush_mode": "sma125"}),
        ("3_Cushion_Grad", "16_cush25_wk10w", {"cush_thresh": 0.25, "cush_mode": "wk_sma50"}),
        ("3_Cushion_Grad", "17_cush25_wk15w", {"cush_thresh": 0.25, "cush_mode": "wk_sma75"}),
        ("3_Cushion_Grad", "18_cush25_donch40", {"cush_thresh": 0.25, "cush_mode": "donch40"}),
        # Family 4: Profit-Drawdown & Peak Protection (6)
        ("4_Peak_Protect", "19_giveback_35_at30", {"giveback_act": 0.30, "giveback_frac": 0.35}),
        ("4_Peak_Protect", "20_giveback_50_at40", {"giveback_act": 0.40, "giveback_frac": 0.50}),
        ("4_Peak_Protect", "21_hw_trail_12pct", {"trend_mode": "hw_trail", "hw_trail_pct": 0.12}),
        ("4_Peak_Protect", "22_hw_trail_18pct", {"trend_mode": "hw_trail", "hw_trail_pct": 0.18}),
        ("4_Peak_Protect", "23_hw_trail_22pct", {"trend_mode": "hw_trail", "hw_trail_pct": 0.22}),
        ("4_Peak_Protect", "24_climax_top_exit", {"climax_exit": True}),
        # Family 5: Momentum / Oscillator Exhaustion (6)
        ("5_Oscillator", "25_rsi14_below40", {"rsi_exit": 40.0}),
        ("5_Oscillator", "26_rsi14_below35", {"rsi_exit": 35.0}),
        ("5_Oscillator", "27_macd_neg3d_20d", {"macd_3d_exit": True}),
        ("5_Oscillator", "28_roc20_neg10pct", {"roc20_exit": -0.10}),
        ("5_Oscillator", "29_adx_collapse", {"adx_collapse": True}),
        ("5_Oscillator", "30_drop_20pct_52wh", {"trend_mode": "drop_52w_20"}),
        # Family 6: Cross-Sectional & ScoreFade Mechanics (6)
        ("6_ScoreFade_Mod", "31_sf_minhold_10d", {"sf_min_hold": 10}),
        ("6_ScoreFade_Mod", "32_sf_minhold_15d", {"sf_min_hold": 15}),
        ("6_ScoreFade_Mod", "33_sf_minhold_20d", {"sf_min_hold": 20}),
        ("6_ScoreFade_Mod", "34_sf_only_lt5pct", {"sf_only_below_ret": 0.05}),
        ("6_ScoreFade_Mod", "35_sf_smooth5_45", {"sf_use_s5": True}),
        ("6_ScoreFade_Mod", "36_rank_drop_30", {"sf_ratio": None, "rank_drop_exit": 30}),
        # Family 7: Stop-Loss, Pure Trend & Regime Hybrids (6)
        ("7_Hybrid_Regime", "37_closeSL10_cush25", {"close_sl_pct": 0.10, "cush_thresh": 0.25, "cush_mode": "sma100"}),
        ("7_Hybrid_Regime", "38_closeSL12_cush25", {"close_sl_pct": 0.12, "cush_thresh": 0.25, "cush_mode": "sma100"}),
        ("7_Hybrid_Regime", "39_nosf_ema50", {"trend_mode": "ema50", "sf_ratio": None}),
        ("7_Hybrid_Regime", "40_nosf_donch40", {"trend_mode": "donch40", "sf_ratio": None}),
        ("7_Hybrid_Regime", "41_bear_tight_20dma", {"bear_tight_20": True}),
        ("7_Hybrid_Regime", "42_quick_cut_loser", {"quick_cut_loser": True}),
    ]


def plot_mega_chart(lb: pd.DataFrame, base_row: dict, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Step 4I: Mega Exit Lab (42 Strategies vs Live Mom V4 Baseline)", fontsize=14, fontweight="bold")

    df = lb[lb["strategy"] != "00_BASELINE_MOM_V4"].copy()

    ax1 = axes[0, 0]
    top15 = df.nlargest(15, "oos_cagr").iloc[::-1]
    cols = ["#00e676" if g == 5 else ("#ffd54f" if g == 4 else "#29b6f6") for g in top15["gates_passed"]]
    ax1.barh(top15["strategy"], top15["oos_cagr"], color=cols)
    ax1.axvline(base_row["oos_cagr"], color="#ff5252", linestyle="--", linewidth=1.5, label=f"Baseline ({base_row['oos_cagr']:.1f}%)")
    ax1.set_title("Top 15 by Holdout 2024–26 CAGR (Green=5/5, Gold=4/5)")
    ax1.set_xlabel("2024–26 Holdout CAGR (%)")
    ax1.grid(axis="x", alpha=0.2)
    ax1.legend(fontsize=8.5)

    ax2 = axes[0, 1]
    sc_cols = ["#00e676" if g == 5 else ("#ffd54f" if g == 4 else "#607d8b") for g in df["gates_passed"]]
    ax2.scatter(df["train_cagr"], df["oos_cagr"], c=sc_cols, s=45, alpha=0.85)
    ax2.axvline(base_row["train_cagr"], color="#ff5252", linestyle="--", linewidth=1.2)
    ax2.axhline(base_row["oos_cagr"], color="#ff5252", linestyle="--", linewidth=1.2)
    ax2.scatter([base_row["train_cagr"]], [base_row["oos_cagr"]], color="#ff5252", marker="*", s=180, label="Baseline Mom V4", zorder=5)
    for r in df[df["gates_passed"] >= 4].itertuples(index=False):
        ax2.annotate(r.strategy[:16], (r.train_cagr, r.oos_cagr), fontsize=7, xytext=(4, 3), textcoords="offset points", color="#e0e0e0")
    ax2.set_title("Train (2020–23) vs Holdout (2024–26) CAGR")
    ax2.set_xlabel("Train CAGR (%)")
    ax2.set_ylabel("Holdout CAGR (%)")
    ax2.grid(alpha=0.2)
    ax2.legend(fontsize=8.5)

    ax3 = axes[1, 0]
    ax3.scatter(df["reentries_60d"], df["full_cagr"], c=sc_cols, s=45, alpha=0.85)
    ax3.scatter([base_row["reentries_60d"]], [base_row["full_cagr"]], color="#ff5252", marker="*", s=180, label="Baseline Mom V4", zorder=5)
    ax3.axvline(base_row["reentries_60d"], color="#ff5252", linestyle=":", alpha=0.7)
    ax3.axhline(base_row["full_cagr"], color="#ff5252", linestyle=":", alpha=0.7)
    ax3.set_title("Full CAGR vs 60-Day Re-entry Churn (Top-Left = Best)")
    ax3.set_xlabel("60-Day Same-Stock Re-entries (Lower = Less Churn)")
    ax3.set_ylabel("Full-Period CAGR (%)")
    ax3.grid(alpha=0.2)
    ax3.legend(fontsize=8.5)

    ax4 = axes[1, 1]
    fam = df.groupby("family")["oos_cagr"].mean().sort_values()
    ax4.barh(fam.index, fam.values, color="#ab47bc", alpha=0.85)
    ax4.axvline(base_row["oos_cagr"], color="#ff5252", linestyle="--", linewidth=1.5, label=f"Baseline ({base_row['oos_cagr']:.1f}%)")
    ax4.set_title("Average Holdout 2024–26 CAGR by Exit Family")
    ax4.set_xlabel("Mean Holdout CAGR (%)")
    ax4.grid(axis="x", alpha=0.2)
    ax4.legend(fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4I: Mega Exit Strategy Lab (42 Strategies).")
    parser.add_argument("--slippage", type=float, default=0.0015)
    parser.add_argument("--stress-slippage", type=float, default=0.0025)
    args = parser.parse_args()

    bench, stocks, sector_map, is_week_end = load_market_data("2020-01-01")
    daily_ranked, daily_rank_map = precompute_rankings(len(bench), stocks)
    dates = pd.DatetimeIndex(bench["date"])

    train_mask = (dates >= pd.Timestamp("2020-01-01")) & (dates <= pd.Timestamp("2023-12-31"))
    oos_mask = dates >= pd.Timestamp("2024-01-01")
    ts, te = int(np.where(train_mask)[0][0]), int(np.where(train_mask)[0][-1])
    os_, oe = int(np.where(oos_mask)[0][0]), int(np.where(oos_mask)[0][-1])
    fs, fe = 0, len(dates) - 1

    def eval_cfg(cfg: dict, slip: float) -> tuple[dict, dict, dict]:
        m_tr = calc_metrics(run_strategy(bench, stocks, sector_map, is_week_end, daily_ranked, daily_rank_map, ts, te, cfg, slippage=slip))
        m_oo = calc_metrics(run_strategy(bench, stocks, sector_map, is_week_end, daily_ranked, daily_rank_map, os_, oe, cfg, slippage=slip))
        m_fu = calc_metrics(run_strategy(bench, stocks, sector_map, is_week_end, daily_ranked, daily_rank_map, fs, fe, cfg, slippage=slip))
        return m_tr, m_oo, m_fu

    b_tr, b_oo, b_fu = eval_cfg({}, args.slippage)
    bs_tr = calc_metrics(run_strategy(bench, stocks, sector_map, is_week_end, daily_ranked, daily_rank_map, ts, te, {}, slippage=args.stress_slippage))
    bs_oo = calc_metrics(run_strategy(bench, stocks, sector_map, is_week_end, daily_ranked, daily_rank_map, os_, oe, {}, slippage=args.stress_slippage))

    base_row = {
        "family": "0_Baseline",
        "strategy": "00_BASELINE_MOM_V4",
        "train_cagr": b_tr["cagr"], "train_dd": b_tr["dd"],
        "oos_cagr": b_oo["cagr"], "oos_dd": b_oo["dd"],
        "full_cagr": b_fu["cagr"], "full_dd": b_fu["dd"], "full_sharpe": b_fu["sharpe"],
        "full_trades": b_fu["trades"], "avg_hold_d": b_fu["hold_d"],
        "reentries_60d": b_fu["re60"], "win_ge_50": b_fu["w50"], "win_ge_100": b_fu["w100"],
        "g1_cagr": "BASE", "g2_maxdd": "BASE", "g3_slip25": "BASE", "g4_top3": "BASE", "g5_churn": "BASE",
        "gates_passed": 0,
    }
    rows = [base_row]

    for fam, name, cfg in get_42_strategies():
        m_tr, m_oo, m_fu = eval_cfg(cfg, args.slippage)
        g1 = (m_tr["cagr"] > b_tr["cagr"]) and (m_oo["cagr"] > b_oo["cagr"])
        g2 = (m_tr["dd"] >= b_tr["dd"] - 1.0) and (m_oo["dd"] >= b_oo["dd"] - 1.0)
        g4 = (m_tr["ex3"] > b_tr["ex3"]) and (m_oo["ex3"] > b_oo["ex3"])
        g5 = m_fu["re60"] < b_fu["re60"]

        ms_tr = calc_metrics(run_strategy(bench, stocks, sector_map, is_week_end, daily_ranked, daily_rank_map, ts, te, cfg, slippage=args.stress_slippage))
        ms_oo = calc_metrics(run_strategy(bench, stocks, sector_map, is_week_end, daily_ranked, daily_rank_map, os_, oe, cfg, slippage=args.stress_slippage))
        g3 = (ms_tr["cagr"] > bs_tr["cagr"]) and (ms_oo["cagr"] > bs_oo["cagr"])

        gp = int(g1) + int(g2) + int(g3) + int(g4) + int(g5)
        rows.append(
            {
                "family": fam,
                "strategy": name,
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

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = ARTIFACTS_DIR / "step4i_mega_exit_leaderboard.csv"
    out_png = ARTIFACTS_DIR / "step4i_mega_exit_chart.png"

    lb_sorted.to_csv(out_csv, index=False)
    plot_mega_chart(lb_sorted, base_row, out_png)

    print(f"\n=== STEP 4I: MEGA EXIT LAB (42 STRATEGIES) — Done in {time.time() - t0:.1f}s ===")
    print(lb_sorted.head(20).to_string(index=False))
    print(f"\nTotal 5/5 Gate Winners: {int((lb_sorted['gates_passed'] == 5).sum())} | 4/5 Contenders: {int((lb_sorted['gates_passed'] == 4).sum())}")
    print(f"Saved: {out_csv}, {out_png}")


if __name__ == "__main__":
    main()
