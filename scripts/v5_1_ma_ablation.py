"""
V5.1 Adaptive MA Ablation — KAMA, HMA & ZLEMA for Mom V4 Entry & Stop-Loss/Exit
Inside Exact Locked Step 4B-V5 (V51_MOM_ANTISPIKE15 + CD_MOM_ALL_5D).

Tests 16 variants (15 MA tests vs locked baseline):
  0. BASE_V51_CD5        : Locked V5.1 (AntiSpike15 + CD_MOM_ALL_5D, SMA50 entry & Stage-0 exit)
  --- ENTRY-ONLY (Mom V4 entry requires close > MA & MA rising; native exits) ---
  1. ENT_KAMA20_RISING   : Entry filter KAMA(20, 2, 30) rising
  2. ENT_HMA50_RISING    : Entry filter HMA(50) rising
  3. ENT_ZLEMA50_RISING  : Entry filter ZLEMA(50) rising
  --- STOP-LOSS / STAGE-0 EXIT (replaces SMA50 exit; keeps -8% hard stop & Stage-1/2 Donchian) ---
  4. EXIT_KAMA10_STG0    : Stage-0 exit on KAMA(10, 2, 30)
  5. EXIT_KAMA20_STG0    : Stage-0 exit on KAMA(20, 2, 30)
  6. EXIT_HMA25_STG0     : Stage-0 exit on HMA(25)
  7. EXIT_HMA50_STG0     : Stage-0 exit on HMA(50)
  8. EXIT_ZLEMA25_STG0   : Stage-0 exit on ZLEMA(25)
  9. EXIT_ZLEMA50_STG0   : Stage-0 exit on ZLEMA(50)
  --- DYNAMIC TRAIL (replaces Stage-0 SMA50 & Stage-1 Donchian25; keeps Stage-2 Donchian50) ---
 10. TRAIL_KAMA20_STG01  : KAMA(20, 2, 30) trail for Stage 0 & 1
 11. TRAIL_HMA50_STG01   : HMA(50) trail for Stage 0 & 1
 12. TRAIL_ZLEMA50_STG01 : ZLEMA(50) trail for Stage 0 & 1
  --- COMBINED ENTRY + STAGE-0 EXIT ---
 13. BOTH_KAMA20         : KAMA(20, 2, 30) rising entry + Stage-0 exit
 14. BOTH_HMA50          : HMA(50) rising entry + Stage-0 exit
 15. BOTH_ZLEMA50        : ZLEMA(50) rising entry + Stage-0 exit

Also reports `ex_cupid_pf` and `ex_cupid_pnl_L` so you can verify broad edge beyond CUPID.

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/raw/`, `data/signals_v5/`, `data/portfolio_v5/`, `artifacts/v5/`.
  - Writes ONLY to `artifacts/v5_1_ma_ablation/`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

V5_SIGNALS = Path("data/signals_v5/daily_signals_v5.parquet")
V5_CONFIG = Path("artifacts/v5/step3_config_v5.json")
RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")

OUT_DIR = Path("artifacts/v5_1_ma_ablation")
OUT_SUMMARY = OUT_DIR / "v5_1_ma_ablation_summary.csv"
OUT_YEARLY = OUT_DIR / "v5_1_ma_ablation_best_yearly.csv"

SLEEVE_ML = "ML 30d"
SLEEVE_MOM = "Mom V4"
HOLDOUT_START = "2025-04-27"


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    return df


def calc_wma(s: pd.Series, period: int) -> pd.Series:
    p = max(int(period), 1)
    weights = np.arange(1, p + 1, dtype=float)
    w_sum = weights.sum()
    return s.rolling(p, min_periods=p).apply(lambda x: float(np.dot(x, weights) / w_sum), raw=True)


def calc_hma(close: pd.Series, period: int) -> pd.Series:
    half = max(int(period // 2), 1)
    sqrt_p = max(int(round(np.sqrt(period))), 1)
    raw = 2.0 * calc_wma(close, half) - calc_wma(close, period)
    return calc_wma(raw, sqrt_p)


def calc_zlema(close: pd.Series, period: int) -> pd.Series:
    lag = max(int((period - 1) // 2), 1)
    ema_data = close + (close - close.shift(lag))
    return ema_data.ewm(span=period, adjust=False, min_periods=period).mean()


def calc_kama(close: pd.Series, er_period: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    arr = close.to_numpy(dtype=float)
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    if n <= er_period:
        return pd.Series(out, index=close.index)

    fast_sc = 2.0 / (fast + 1.0)
    slow_sc = 2.0 / (slow + 1.0)

    change = np.abs(arr[er_period:] - arr[:-er_period])
    diffs = np.abs(np.diff(arr))
    csum = np.concatenate(([0.0], np.cumsum(diffs)))
    vol = csum[er_period:] - csum[:-er_period]
    er = np.where(vol > 0.0, change / vol, 0.0)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2

    out[er_period] = arr[er_period]
    for i in range(er_period + 1, n):
        prev = out[i - 1]
        if not np.isfinite(prev):
            out[i] = arr[i]
        elif np.isfinite(arr[i]):
            out[i] = prev + sc[i - er_period] * (arr[i] - prev)
        else:
            out[i] = prev
    return pd.Series(out, index=close.index)


def calc_eq_buy_cost(notional: float, slippage: float = 0.0015) -> float:
    exch = 0.000035 * notional
    return (0.0010 + 0.00015 + slippage) * notional + exch * 1.18


def calc_eq_sell_cost(notional: float, slippage: float = 0.0015, dp_charge: float = 15.93) -> float:
    exch = 0.000035 * notional
    return (0.0010 + slippage) * notional + exch * 1.18 + dp_charge


def calc_etf_buy_cost(notional: float, slippage: float = 0.0002) -> float:
    exch = 0.000035 * notional
    return (0.00015 + slippage) * notional + exch * 1.18


def calc_etf_sell_cost(notional: float, slippage: float = 0.0002, dp_charge: float = 15.93) -> float:
    exch = 0.000035 * notional
    return slippage * notional + exch * 1.18 + dp_charge


def load_market_data(symbols: list[str], sector_map: dict[str, str], dates_needed: set[pd.Timestamp]):
    ohlc_map: dict[str, dict[pd.Timestamp, dict]] = {}
    lead_chunks: list[pd.DataFrame] = []
    breadth_above: dict[pd.Timestamp, int] = {}
    breadth_total: dict[pd.Timestamp, int] = {}
    min_dt = min(dates_needed)

    for sym in symbols:
        p = RAW_STOCKS_DIR / f"{sym}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        cols = {c.lower(): c for c in df.columns}
        if any(k not in cols for k in ("date", "open", "high", "low", "close")):
            continue
        rmap = {cols[k]: k for k in ("date", "open", "high", "low", "close")}
        has_vol = "volume" in cols
        if has_vol:
            rmap[cols["volume"]] = "volume"
        df = normalize_dates(df[list(rmap.keys())].rename(columns=rmap))
        df = df.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        if df.empty:
            continue

        h = df["high"].astype(float)
        l = df["low"].astype(float)
        c = df["close"].astype(float)
        df["sma50"] = c.rolling(50, min_periods=50).mean()
        df["sma200"] = c.rolling(200, min_periods=200).mean()
        df["low25"] = l.rolling(25, min_periods=25).min().shift(1)
        df["low50"] = l.rolling(50, min_periods=50).min().shift(1)
        high252 = h.rolling(252, min_periods=200).max()
        sessions = np.arange(1, len(df) + 1)

        df["kama10"] = calc_kama(c, er_period=10, fast=2, slow=30)
        df["kama20"] = calc_kama(c, er_period=20, fast=2, slow=30)
        df["hma25"] = calc_hma(c, 25)
        df["hma50"] = calc_hma(c, 50)
        df["zlema25"] = calc_zlema(c, 25)
        df["zlema50"] = calc_zlema(c, 50)

        df["kama20_up"] = (c > df["kama20"]) & (df["kama20"] > df["kama20"].shift(1))
        df["hma50_up"] = (c > df["hma50"]) & (df["hma50"] > df["hma50"].shift(1))
        df["zlema50_up"] = (c > df["zlema50"]) & (df["zlema50"] > df["zlema50"].shift(1))

        ret_1d = c.pct_change()
        ret_3m, ret_6m = c.pct_change(63), c.pct_change(126)
        vol_6m = ret_1d.rolling(126, min_periods=100).std() * np.sqrt(252.0)
        df["mom_score"] = (0.5 * ret_6m + 0.5 * ret_3m) / (vol_6m + 0.05)
        df["max_jump_90"] = ret_1d.abs().rolling(90, min_periods=20).max()
        df["med_to_20_cr"] = ((c * df["volume"].astype(float)).rolling(20, min_periods=10).median() / 1e7) if has_vol else np.nan
        df["is_leader"] = (
            (sessions >= 250) & (c > df["sma50"]) & (c > df["sma200"]) & (c >= 0.80 * high252) & (ret_6m > 0.0)
        ).fillna(False)

        sub = df.loc[df["date"] >= min_dt]
        if sub.empty:
            continue

        sym_bars = {}
        for r in sub.itertuples(index=False):
            if not (np.isfinite(r.open) and r.open > 0 and np.isfinite(r.close) and r.close > 0):
                continue
            s50 = float(r.sma50) if np.isfinite(r.sma50) else np.nan
            sym_bars[r.date] = {
                "open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close),
                "sma50": s50,
                "kama10": float(r.kama10) if np.isfinite(r.kama10) else np.nan,
                "kama20": float(r.kama20) if np.isfinite(r.kama20) else np.nan,
                "hma25": float(r.hma25) if np.isfinite(r.hma25) else np.nan,
                "hma50": float(r.hma50) if np.isfinite(r.hma50) else np.nan,
                "zlema25": float(r.zlema25) if np.isfinite(r.zlema25) else np.nan,
                "zlema50": float(r.zlema50) if np.isfinite(r.zlema50) else np.nan,
                "mom_score": float(r.mom_score) if np.isfinite(r.mom_score) else np.nan,
                "low25": float(r.low25) if np.isfinite(r.low25) else np.nan,
                "low50": float(r.low50) if np.isfinite(r.low50) else np.nan,
            }
            if r.date in dates_needed and np.isfinite(s50):
                breadth_total[r.date] = breadth_total.get(r.date, 0) + 1
                if float(r.close) > s50:
                    breadth_above[r.date] = breadth_above.get(r.date, 0) + 1
        ohlc_map[sym] = sym_bars

        lead = sub.loc[
            sub["date"].isin(dates_needed) & sub["is_leader"] & np.isfinite(sub["mom_score"]),
            ["date", "close", "sma50", "mom_score", "max_jump_90", "med_to_20_cr", "kama20_up", "hma50_up", "zlema50_up"],
        ].copy()
        if not lead.empty:
            lead["symbol"] = sym
            lead["sector"] = sector_map.get(sym, "Unknown")
            lead_chunks.append(lead)

    leaders_by_date: dict[pd.Timestamp, pd.DataFrame] = {}
    if lead_chunks:
        all_lead = pd.concat(lead_chunks, ignore_index=True)
        for dt, g in all_lead.groupby("date"):
            leaders_by_date[dt] = g.sort_values("mom_score", ascending=False).copy()

    breadth_map = {
        dt: (breadth_above.get(dt, 0) / breadth_total[dt]) if breadth_total.get(dt, 0) > 0 else 0.50
        for dt in dates_needed
    }
    return ohlc_map, leaders_by_date, breadth_map


def liq_val(state: dict, slv: str) -> float:
    return float(state["liq_units"][slv]) * float(state["liq_nav"])


def raise_liquid_cash(state: dict, slv: str, needed: float) -> float:
    if needed <= 0.0 or state["liq_units"][slv] <= 0.0:
        return 0.0
    nav = float(state["liq_nav"])
    gross_avail = float(state["liq_units"][slv]) * nav
    u = min(float(state["liq_units"][slv]), min(gross_avail, needed * 1.002 + 20.0) / nav)
    if u <= 0.0:
        return 0.0
    notional = u * nav
    cost = calc_etf_sell_cost(notional)
    state["liq_units"][slv] = float(state["liq_units"][slv]) - u
    return max(0.0, notional - cost)


def sweep_liquid_cash(state: dict, slv: str, sleeve_nav: float, max_slots: int) -> None:
    buffer_rs = min(sleeve_nav / max(max_slots, 1), max(50_000.0, 0.10 * (state["cash"][slv] + liq_val(state, slv))))
    deadband = max(50_000.0, 0.03 * sleeve_nav)
    excess = float(state["cash"][slv]) - buffer_rs
    if excess >= deadband:
        notional = excess / 1.0005
        cost = calc_etf_buy_cost(notional)
        if notional + cost <= state["cash"][slv]:
            state["cash"][slv] = float(state["cash"][slv]) - (notional + cost)
            state["liq_units"][slv] = float(state["liq_units"][slv]) + (notional / float(state["liq_nav"]))


def execute_guardrail(state: dict, closed_trades: list[dict], ohlc_map: dict, dt: pd.Timestamp, dt_str: str, slip: float, dp_charge: float) -> None:
    def sleeve_eq(slv: str) -> float:
        inv = sum(p["qty"] * (ohlc_map.get(p["symbol"], {}).get(dt, {}).get("open", p["last_close"])) for p in state["open_positions"] if p["sleeve"] == slv)
        return float(state["cash"][slv]) + liq_val(state, slv) + inv

    ml_eq, mom_eq = sleeve_eq(SLEEVE_ML), sleeve_eq(SLEEVE_MOM)
    tot_eq = ml_eq + mom_eq
    if tot_eq <= 0 or (max(ml_eq, mom_eq) / tot_eq) < 0.65:
        return

    over_slv = SLEEVE_ML if ml_eq >= mom_eq else SLEEVE_MOM
    under_slv = SLEEVE_MOM if over_slv == SLEEVE_ML else SLEEVE_ML
    need = max(ml_eq, mom_eq) - (tot_eq * 0.60)
    if need < 1000.0:
        return

    cm = min(float(state["cash"][over_slv]), need)
    state["cash"][over_slv] -= cm
    state["cash"][under_slv] += cm
    rem = need - cm

    if rem > 1000.0:
        raised = raise_liquid_cash(state, over_slv, rem)
        m2 = min(raised, rem)
        state["cash"][under_slv] += m2
        state["cash"][over_slv] += max(0.0, raised - m2)
        rem -= m2

    if rem > 1000.0:
        vals, tot_v = [], 0.0
        for p in state["open_positions"]:
            if p["sleeve"] != over_slv or p["qty"] <= 0:
                continue
            b = ohlc_map.get(p["symbol"], {}).get(dt)
            if b is None:
                continue
            v = p["qty"] * b["open"]
            vals.append((p, b["open"], v))
            tot_v += v
        if tot_v > 0:
            frac = min(1.0, rem / tot_v)
            for p, px, _ in vals:
                sq = min(p["qty"], int(round(p["qty"] * frac)))
                if sq <= 0:
                    continue
                oq = p["qty"]
                sn = sq * px
                sc = calc_eq_sell_cost(sn, slip, dp_charge)
                net_p = max(0.0, sn - sc)
                state["cash"][under_slv] += net_p
                abc = p["buy_cost"] * (sq / oq)
                p["buy_cost"] -= abc
                p["qty"] = oq - sq
                cb = sq * p["entry_px"] + abc
                net_pnl = net_p - cb
                closed_trades.append({
                    "sleeve": over_slv, "symbol": p["symbol"], "exit_reason": "rebal_guardrail_65_to_60",
                    "net_pnl": round(net_pnl, 2),
                })
            state["open_positions"] = [p for p in state["open_positions"] if p["qty"] > 0]


def subperiod_stats(series: pd.Series, start_dt: str) -> tuple[float, float, float]:
    s = series.loc[series.index >= pd.Timestamp(start_dt)]
    if len(s) < 15 or float(s.iloc[0]) <= 0:
        return np.nan, np.nan, np.nan
    yrs = max((s.index[-1] - s.index[0]).days / 365.25, 0.01)
    cagr = ((float(s.iloc[-1]) / float(s.iloc[0])) ** (1.0 / yrs) - 1.0) * 100.0
    dd = float((s / s.cummax() - 1.0).min() * 100.0)
    calmar = (cagr / abs(dd)) if dd < 0 else 0.0
    return round(cagr, 2), round(dd, 2), round(calmar, 2)


def build_yearly_and_quarters(eq_df: pd.DataFrame) -> tuple[pd.DataFrame, str, str]:
    s = eq_df.set_index("date")["nav"]
    rows = []
    for yr, grp in s.groupby(s.index.year):
        if len(grp) < 5:
            continue
        prev_idx = s.index.get_loc(grp.index[0])
        start_v = float(s.iloc[prev_idx - 1]) if prev_idx > 0 else float(grp.iloc[0])
        end_v = float(grp.iloc[-1])
        ret_pct = ((end_v / start_v) - 1.0) * 100.0 if start_v > 0 else 0.0
        dd_pct = float((grp / grp.cummax() - 1.0).min() * 100.0)
        rows.append({
            "year": int(yr), "start_L": round(start_v / 1e5, 2), "end_L": round(end_v / 1e5, 2),
            "ret_pct": round(ret_pct, 2), "max_dd_pct": round(dd_pct, 2),
        })
    q = s.groupby(s.index.to_period("Q")).last().pct_change().dropna()
    pos_q = f"{int((q > 0).sum())}/{len(q)}" if len(q) > 0 else "0/0"
    neg_list = [f"{p}({val*100:.1f}%)" for p, val in q.items() if val <= 0]
    neg_str = ", ".join(neg_list) if neg_list else "None"
    return pd.DataFrame(rows), pos_q, neg_str


VARIANTS = [
    {"name": "BASE_V51_CD5",        "entry_col": None,         "exit_ma": "sma50",   "trail_stg1": False},
    {"name": "ENT_KAMA20_RISING",   "entry_col": "kama20_up",  "exit_ma": "sma50",   "trail_stg1": False},
    {"name": "ENT_HMA50_RISING",    "entry_col": "hma50_up",   "exit_ma": "sma50",   "trail_stg1": False},
    {"name": "ENT_ZLEMA50_RISING",  "entry_col": "zlema50_up", "exit_ma": "sma50",   "trail_stg1": False},
    {"name": "EXIT_KAMA10_STG0",    "entry_col": None,         "exit_ma": "kama10",  "trail_stg1": False},
    {"name": "EXIT_KAMA20_STG0",    "entry_col": None,         "exit_ma": "kama20",  "trail_stg1": False},
    {"name": "EXIT_HMA25_STG0",     "entry_col": None,         "exit_ma": "hma25",   "trail_stg1": False},
    {"name": "EXIT_HMA50_STG0",     "entry_col": None,         "exit_ma": "hma50",   "trail_stg1": False},
    {"name": "EXIT_ZLEMA25_STG0",   "entry_col": None,         "exit_ma": "zlema25", "trail_stg1": False},
    {"name": "EXIT_ZLEMA50_STG0",   "entry_col": None,         "exit_ma": "zlema50", "trail_stg1": False},
    {"name": "TRAIL_KAMA20_STG01",  "entry_col": None,         "exit_ma": "kama20",  "trail_stg1": True},
    {"name": "TRAIL_HMA50_STG01",   "entry_col": None,         "exit_ma": "hma50",   "trail_stg1": True},
    {"name": "TRAIL_ZLEMA50_STG01", "entry_col": None,         "exit_ma": "zlema50", "trail_stg1": True},
    {"name": "BOTH_KAMA20",         "entry_col": "kama20_up",  "exit_ma": "kama20",  "trail_stg1": False},
    {"name": "BOTH_HMA50",          "entry_col": "hma50_up",   "exit_ma": "hma50",   "trail_stg1": False},
    {"name": "BOTH_ZLEMA50",        "entry_col": "zlema50_up", "exit_ma": "zlema50", "trail_stg1": False},
]


def run_variant(
    v: dict,
    base_cfg: dict,
    all_dates: list[pd.Timestamp],
    nifty_above_50: set[pd.Timestamp],
    ohlc_map: dict,
    leaders_by_date: dict[pd.Timestamp, pd.DataFrame],
    breadth_map: dict[pd.Timestamp, float],
    sig_by_date: dict[pd.Timestamp, pd.DataFrame],
    initial_capital: float,
) -> tuple[dict, pd.DataFrame]:
    cfg = dict(base_cfg)
    entry_col = v["entry_col"]
    exit_ma = v["exit_ma"]
    trail_stg1 = bool(v["trail_stg1"])

    half = initial_capital * 0.5
    state = {
        "last_processed_date": None,
        "peak_nav": initial_capital,
        "dd_brake_active": False,
        "liq_nav": 100.0,
        "cash": {SLEEVE_ML: half, SLEEVE_MOM: half},
        "liq_units": {SLEEVE_ML: 0.0, SLEEVE_MOM: 0.0},
        "open_positions": [],
        "pending_buys": [],
        "mom_cooldown": {},
    }

    slip, dp_charge = cfg["slippage_one_way"], cfg["dp_charge"]
    daily_liq_r = (1.0 + cfg["liquid_pa"]) ** (1.0 / 252.0) - 1.0
    eq_rows, closed_trades = [], []
    ml_util_sum, mom_util_sum = 0.0, 0.0

    for dt in all_dates:
        dt_str = str(dt.date())
        is_bull = dt in nifty_above_50
        breadth = breadth_map.get(dt, 0.50)

        state["mom_cooldown"] = {
            sym: int(rem) - 1 for sym, rem in state["mom_cooldown"].items() if int(rem) - 1 > 0
        }

        if state["last_processed_date"] is not None:
            state["liq_nav"] = float(state["liq_nav"]) * (1.0 + daily_liq_r)

        # 1A. Pending SELLs & 20% Cap Trims at Open
        rem_open = []
        for pos in state["open_positions"]:
            if not pos.get("exit_next_open") and pos.get("pending_trim_qty", 0) <= 0:
                rem_open.append(pos)
                continue
            slv = pos["sleeve"]
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            if bar is None:
                rem_open.append(pos)
                continue
            open_px = bar["open"]
            if pos.get("exit_next_open"):
                if slv == SLEEVE_MOM and cfg["mom_cooldown_sessions"] > 0:
                    state["mom_cooldown"][pos["symbol"]] = cfg["mom_cooldown_sessions"]
                pos["days_held"] += 1
                reason = pos.get("exit_reason") or f"{exit_ma}_exit"
                sq = pos["qty"]
                sn = sq * open_px
                sc = calc_eq_sell_cost(sn, slip, dp_charge)
                state["cash"][slv] += sn - sc
                cb = sq * pos["entry_px"] + pos["buy_cost"]
                net_pnl = (sn - sc) - cb
                closed_trades.append({
                    "sleeve": slv, "symbol": pos["symbol"], "exit_reason": reason,
                    "net_pnl": round(net_pnl, 2),
                })
            else:
                sq = min(pos["qty"] - 1, pos["pending_trim_qty"])
                pos["pending_trim_qty"] = 0
                if sq > 0:
                    oq = pos["qty"]
                    sn = sq * open_px
                    sc = calc_eq_sell_cost(sn, slip, dp_charge)
                    state["cash"][slv] += sn - sc
                    abc = pos["buy_cost"] * (sq / oq)
                    pos["buy_cost"] -= abc
                    pos["qty"] = oq - sq
                    cb = sq * pos["entry_px"] + abc
                    net_pnl = (sn - sc) - cb
                    closed_trades.append({
                        "sleeve": slv, "symbol": pos["symbol"], "exit_reason": "pos_cap_trim",
                        "net_pnl": round(net_pnl, 2),
                    })
                rem_open.append(pos)
        state["open_positions"] = rem_open

        # 1A-bis. Guardrail 65 -> 60
        if state["last_processed_date"] is not None:
            execute_guardrail(state, closed_trades, ohlc_map, dt, dt_str, slip, dp_charge)

        # 1B. Execute pending BUYs at Open
        for order in state["pending_buys"]:
            slv = order["sleeve"]
            bar = ohlc_map.get(order["symbol"], {}).get(dt)
            if bar is None:
                continue
            open_px = bar["open"]
            avail_tot = float(state["cash"][slv]) + liq_val(state, slv)
            alloc = min(float(order["alloc_cash"]), avail_tot * 0.995)
            qty = int(alloc // (open_px * (1.0 + 0.0012 + slip)))
            if qty <= 0:
                continue
            notional = qty * open_px
            bc = calc_eq_buy_cost(notional, slip)
            total_req = notional + bc
            if total_req > state["cash"][slv]:
                state["cash"][slv] += raise_liquid_cash(state, slv, total_req - state["cash"][slv])
            if total_req > state["cash"][slv]:
                continue
            state["cash"][slv] -= total_req
            stop_pct = cfg["stop_pct_ml"] if slv == SLEEVE_ML else cfg["stop_pct_mom"]
            tgt_px = round(open_px * (1.0 + cfg["target_pct"]), 4) if slv == SLEEVE_ML else None
            state["open_positions"].append({
                "sleeve": slv, "symbol": order["symbol"], "sector": order["sector"],
                "entry_date": dt_str, "entry_px": round(open_px, 4), "qty": qty, "buy_cost": round(bc, 4),
                "stop_px": round(open_px * (1.0 - stop_pct), 4), "target_px": tgt_px,
                "days_held": 0, "last_close": round(open_px, 4), "cushion_stage": 0,
                "below_ma_streak": 0, "exit_next_open": False, "exit_reason": None, "pending_trim_qty": 0,
            })
        state["pending_buys"] = []

        # 1C. Sweep excess idle cash into LIQUIDCASE
        if state["last_processed_date"] is not None:
            for slv, mslots in ((SLEEVE_ML, cfg["ml_max_positions"]), (SLEEVE_MOM, cfg["mom_max_positions"])):
                inv_o = sum(p["qty"] * (ohlc_map.get(p["symbol"], {}).get(dt, {}).get("open", p["last_close"])) for p in state["open_positions"] if p["sleeve"] == slv)
                sweep_liquid_cash(state, slv, state["cash"][slv] + liq_val(state, slv) + inv_o, mslots)

        # 2. Intraday Stops, ML Targets/Horizon & Mom V4 EOD Exits
        still_open = []
        for pos in state["open_positions"]:
            slv = pos["sleeve"]
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            if bar is None:
                still_open.append(pos)
                continue
            o, h, l, c = bar["open"], bar["high"], bar["low"], bar["close"]
            pos["days_held"] += 1
            pos["last_close"] = round(c, 4)

            exit_px, reason = None, None
            if pos["days_held"] == 1:
                if l <= pos["stop_px"]:
                    exit_px, reason = pos["stop_px"], "stop"
                elif pos["target_px"] is not None and h >= pos["target_px"]:
                    exit_px, reason = pos["target_px"], "target"
            else:
                if o <= pos["stop_px"]:
                    exit_px, reason = o, "stop_gap"
                elif pos["target_px"] is not None and o >= pos["target_px"]:
                    exit_px, reason = o, "target_gap"
                elif l <= pos["stop_px"]:
                    exit_px, reason = pos["stop_px"], "stop"
                elif pos["target_px"] is not None and h >= pos["target_px"]:
                    exit_px, reason = pos["target_px"], "target"

            if exit_px is None and slv == SLEEVE_ML and pos["days_held"] >= cfg["horizon_sessions"]:
                exit_px, reason = c, "time"

            if exit_px is not None:
                if slv == SLEEVE_MOM and cfg["mom_cooldown_sessions"] > 0:
                    state["mom_cooldown"][pos["symbol"]] = cfg["mom_cooldown_sessions"]
                sn = pos["qty"] * exit_px
                sc = calc_eq_sell_cost(sn, slip, dp_charge)
                state["cash"][slv] += sn - sc
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_pnl = (sn - sc) - cb
                closed_trades.append({
                    "sleeve": slv, "symbol": pos["symbol"], "exit_reason": reason,
                    "net_pnl": round(net_pnl, 2),
                })
                continue

            if slv == SLEEVE_MOM:
                est_sn = pos["qty"] * c
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_r = (est_sn - calc_eq_sell_cost(est_sn, slip, dp_charge) - cb) / cb if cb > 0 else 0.0
                if pos["cushion_stage"] == 0 and net_r >= cfg["mom_cushion_pct"]:
                    pos["cushion_stage"], pos["below_ma_streak"] = 1, 0
                if pos["cushion_stage"] == 1 and net_r >= cfg["mom_stage2_pct"]:
                    pos["cushion_stage"], pos["below_ma_streak"] = 2, 0

                stg = pos["cushion_stage"]
                ma_val = bar.get(exit_ma, np.nan)
                if (stg == 0 or (trail_stg1 and stg == 1)) and np.isfinite(ma_val):
                    if c < ma_val:
                        pos["below_ma_streak"] += 1
                        if pos["below_ma_streak"] >= cfg["sma50_exit_days"] or c <= ma_val * (1.0 - cfg["sma50_exit_buffer_pct"]):
                            pos["exit_next_open"], pos["exit_reason"] = True, f"{exit_ma}_stg{stg}_exit"
                    else:
                        pos["below_ma_streak"] = 0
                elif (not trail_stg1) and stg == 1 and np.isfinite(bar["low25"]) and c < bar["low25"]:
                    pos["exit_next_open"], pos["exit_reason"] = True, "cush1_donch25_exit"
                elif stg == 2 and np.isfinite(bar["low50"]) and c < bar["low50"]:
                    pos["exit_next_open"], pos["exit_reason"] = True, "cush2_donch50_exit"
            still_open.append(pos)
        state["open_positions"] = still_open

        mom_cooled = set(state["mom_cooldown"].keys())

        # 2B. ScoreFade 45% (AntiSpike15 + optional MA entry filter)
        mom_open = [p for p in state["open_positions"] if p["sleeve"] == SLEEVE_MOM]
        held_mom = {p["symbol"] for p in mom_open} | mom_cooled
        top_repl = 0.0
        elig_mom_df = None
        if dt in leaders_by_date:
            dm = leaders_by_date[dt]
            m_mask = (dm["med_to_20_cr"].fillna(cfg["min_turnover_cr_mom"]) >= cfg["min_turnover_cr_mom"]) & (
                dm["max_jump_90"].fillna(0.0) < cfg["mom_max_jump_90"]
            )
            if entry_col is not None:
                m_mask &= dm[entry_col].fillna(False)
            elig_mom_df = dm.loc[m_mask]
            for r in elig_mom_df.itertuples(index=False):
                if r.symbol not in held_mom:
                    top_repl = float(r.mom_score)
                    break

        for pos in mom_open:
            if pos["exit_next_open"] or pos["days_held"] < cfg["mom_min_hold_days"] or pos["cushion_stage"] > 0:
                continue
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            cur_sc = bar["mom_score"] if bar is not None else np.nan
            if (not np.isfinite(cur_sc)) or cur_sc <= 0.0 or (top_repl > 0.0 and cur_sc < cfg["mom_score_fade_ratio"] * top_repl):
                pos["exit_next_open"], pos["exit_reason"] = True, "score_fade_45"

        # 3. EOD NAV, DD Brake & 20% Single-Stock Cap
        ml_open = [p for p in state["open_positions"] if p["sleeve"] == SLEEVE_ML]
        inv_ml = sum(p["qty"] * p["last_close"] for p in ml_open)
        inv_mom = sum(p["qty"] * p["last_close"] for p in mom_open)
        liq_ml, liq_mom = liq_val(state, SLEEVE_ML), liq_val(state, SLEEVE_MOM)
        nav_ml = float(state["cash"][SLEEVE_ML]) + liq_ml + inv_ml
        nav_mom = float(state["cash"][SLEEVE_MOM]) + liq_mom + inv_mom
        nav = nav_ml + nav_mom

        state["peak_nav"] = max(float(state["peak_nav"]), nav)
        cur_dd = (nav / float(state["peak_nav"])) - 1.0 if state["peak_nav"] > 0 else 0.0
        state["dd_brake_active"] = bool(cur_dd <= cfg["dd_brake_thresh"])

        if nav_mom > 0:
            cap_rs = cfg["mom_pos_cap"] * nav_mom
            for pos in mom_open:
                if not pos["exit_next_open"] and pos["last_close"] > 0 and (pos["qty"] * pos["last_close"]) > cap_rs * cfg["mom_pos_cap_deadband"]:
                    tq = int((pos["qty"] * pos["last_close"] - cap_rs) // pos["last_close"])
                    if 0 < tq < pos["qty"]:
                        pos["pending_trim_qty"] = tq

        # 4A. Queue ML 30d BUYs (unchanged)
        ml_free = cfg["ml_max_positions"] - len(ml_open)
        if ml_free > 0 and dt in sig_by_date:
            mae_lim = cfg["dd_brake_mae"] if state["dd_brake_active"] else cfg["max_mae_limit"]
            ds = sig_by_date[dt]
            elig = ds[(ds["p_hit"] >= cfg["prob_threshold"]) & (ds["ev_score"] > 0.0) & (ds["pred_mae"] >= mae_lim) & (ds["med_to_20_cr"].fillna(0.0) >= cfg["min_turnover_cr_ml"])]
            held_ml = {p["symbol"] for p in ml_open}
            sec_ml: dict[str, int] = {}
            for p in ml_open:
                sec_ml[p["sector"]] = sec_ml.get(p["sector"], 0) + 1
            base_slot = nav_ml / cfg["ml_max_positions"]
            avail = float(state["cash"][SLEEVE_ML]) + liq_ml
            for r in elig.itertuples(index=False):
                if ml_free <= 0 or avail < base_slot * 0.25:
                    break
                if r.symbol in held_ml or sec_ml.get(r.sector, 0) >= cfg["ml_max_per_sector"]:
                    continue
                alloc = min(base_slot, avail)
                est_qty = int(alloc // (float(r.ref_close) * (1.0 + 0.0012 + slip)))
                if est_qty <= 0:
                    continue
                state["pending_buys"].append({"sleeve": SLEEVE_ML, "symbol": r.symbol, "sector": r.sector, "alloc_cash": round(alloc, 2)})
                held_ml.add(r.symbol)
                sec_ml[r.sector] = sec_ml.get(r.sector, 0) + 1
                avail -= alloc
                ml_free -= 1

        # 4B. Queue Mom V4 BUYs
        mom_stay = [p for p in mom_open if not p["exit_next_open"]]
        mom_exit = [p for p in mom_open if p["exit_next_open"]]
        mom_free = cfg["mom_max_positions"] - len(mom_stay)
        if mom_free > 0 and is_bull and breadth >= cfg["mom_breadth_min"] and elig_mom_df is not None:
            blocked = {p["symbol"] for p in mom_open} | mom_cooled
            sec_m: dict[str, int] = {}
            for p in mom_stay:
                sec_m[p["sector"]] = sec_m.get(p["sector"], 0) + 1
            est_proc = sum(max(0.0, p["qty"] * p["last_close"] - calc_eq_sell_cost(p["qty"] * p["last_close"], slip, dp_charge)) for p in mom_exit) + \
                       sum(max(0.0, p["pending_trim_qty"] * p["last_close"] - calc_eq_sell_cost(p["pending_trim_qty"] * p["last_close"], slip, dp_charge)) for p in mom_stay if p.get("pending_trim_qty", 0) > 0)
            base_slot = nav_mom / cfg["mom_max_positions"]
            avail = float(state["cash"][SLEEVE_MOM]) + liq_mom + est_proc
            for r in elig_mom_df.itertuples(index=False):
                if mom_free <= 0 or avail < base_slot * 0.25:
                    break
                if r.symbol in blocked or sec_m.get(r.sector, 0) >= cfg["mom_max_per_sector"]:
                    continue
                if float(r.mom_score) <= 0.0:
                    continue
                alloc = min(base_slot, avail)
                est_qty = int(alloc // (float(r.close) * (1.0 + 0.0012 + slip)))
                if est_qty <= 0:
                    continue
                state["pending_buys"].append({"sleeve": SLEEVE_MOM, "symbol": r.symbol, "sector": r.sector, "alloc_cash": round(alloc, 2)})
                blocked.add(r.symbol)
                sec_m[r.sector] = sec_m.get(r.sector, 0) + 1
                avail -= alloc
                mom_free -= 1

        ml_util_sum += len(ml_open) / cfg["ml_max_positions"]
        mom_util_sum += len(mom_open) / cfg["mom_max_positions"]
        eq_rows.append({"date": dt, "nav": round(nav, 2), "nav_ml": round(nav_ml, 2), "nav_mom": round(nav_mom, 2)})
        state["last_processed_date"] = dt_str

    eq_df = pd.DataFrame(eq_rows)
    eq = eq_df.set_index("date")["nav"]
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.01)
    final_nav = float(eq.iloc[-1])
    cagr = ((final_nav / initial_capital) ** (1.0 / years) - 1.0) * 100.0
    max_dd = float((eq / eq.cummax() - 1.0).min() * 100.0)
    rets = eq.pct_change().dropna()
    sharpe = float((rets.mean() / rets.std()) * np.sqrt(252.0)) if rets.std() > 0 else 0.0
    calmar = (cagr / abs(max_dd)) if max_dd < 0 else 0.0
    ho_cagr, ho_dd, ho_calmar = subperiod_stats(eq, HOLDOUT_START)
    _, pos_q, neg_q_str = build_yearly_and_quarters(eq_df)

    tr_df = pd.DataFrame(closed_trades)
    if not tr_df.empty:
        n_trades = int(len(tr_df))
        mom_tr = int((tr_df["sleeve"] == SLEEVE_MOM).sum())
        wins = tr_df[tr_df["net_pnl"] > 0]
        losses = tr_df[tr_df["net_pnl"] <= 0]
        win_pct = round(float(len(wins) / n_trades * 100.0), 1)
        pf = round(float(wins["net_pnl"].sum()) / abs(float(losses["net_pnl"].sum())), 2) if len(losses) else 0.0
        mom_sub = tr_df[tr_df["sleeve"] == SLEEVE_MOM]
        mom_pf = round(float(mom_sub.loc[mom_sub["net_pnl"] > 0, "net_pnl"].sum()) / abs(float(mom_sub.loc[mom_sub["net_pnl"] <= 0, "net_pnl"].sum())), 2) if (mom_sub["net_pnl"] <= 0).any() else 0.0
        ex_c = tr_df[tr_df["symbol"] != "CUPID"]
        ex_c_pnl_L = round(float(ex_c["net_pnl"].sum()) / 1e5, 2)
        ex_c_gl = abs(float(ex_c.loc[ex_c["net_pnl"] <= 0, "net_pnl"].sum()))
        ex_c_pf = round(float(ex_c.loc[ex_c["net_pnl"] > 0, "net_pnl"].sum()) / ex_c_gl, 2) if ex_c_gl > 0 else 0.0
    else:
        n_trades, mom_tr, win_pct, pf, mom_pf, ex_c_pnl_L, ex_c_pf = 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0

    n_days = max(len(all_dates), 1)
    summary = {
        "variant": v["name"],
        "final_L": round(final_nav / 1e5, 2), "cagr": round(cagr, 2), "max_dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2), "calmar": round(calmar, 2),
        "ho_cagr": ho_cagr, "ho_dd": ho_dd, "ho_calmar": ho_calmar,
        "pos_q": pos_q, "trades": n_trades, "mom_tr": mom_tr,
        "win_pct": win_pct, "pf": pf, "mom_pf": mom_pf,
        "ex_cupid_pnl_L": ex_c_pnl_L, "ex_cupid_pf": ex_c_pf,
        "mom_util": round(mom_util_sum / n_days * 100.0, 1),
        "neg_quarters": neg_q_str,
    }
    return summary, eq_df


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="V5.1 Adaptive MA Ablation (KAMA, HMA, ZLEMA).")
    parser.add_argument("--start-date", type=str, default="2021-01-01")
    parser.add_argument("--initial-capital", type=float, default=500_000.0)
    args = parser.parse_args()

    if not V5_SIGNALS.exists():
        raise FileNotFoundError(f"Missing {V5_SIGNALS}")

    v5_cfg = json.loads(V5_CONFIG.read_text()) if V5_CONFIG.exists() else {}
    base_cfg = {
        "ml_max_positions": 6, "ml_max_per_sector": 2,
        "prob_threshold": float(v5_cfg.get("selected_threshold", 0.20)),
        "max_mae_limit": float(v5_cfg.get("max_mae_limit", -0.095)),
        "dd_brake_thresh": float(v5_cfg.get("dd_brake_thresh", -0.07)),
        "dd_brake_mae": float(v5_cfg.get("dd_brake_mae_limit", -0.085)),
        "min_turnover_cr_ml": float(v5_cfg.get("min_turnover_cr", 5.0)),
        "horizon_sessions": int(v5_cfg.get("horizon_sessions", 30)),
        "target_pct": float(v5_cfg.get("target_pct", 0.25)),
        "stop_pct_ml": float(v5_cfg.get("stop_pct", 0.08)),
        "mom_max_positions": 10, "mom_max_per_sector": 2,
        "mom_breadth_min": float(v5_cfg.get("mom_breadth_min", 0.35)),
        "mom_max_jump_90": 0.15,
        "mom_cooldown_sessions": 5,
        "stop_pct_mom": 0.08, "min_turnover_cr_mom": 10.0,
        "sma50_exit_days": 2, "sma50_exit_buffer_pct": 0.02,
        "mom_score_fade_ratio": 0.45, "mom_min_hold_days": 5,
        "mom_cushion_pct": 0.20, "mom_stage2_pct": 0.50,
        "mom_pos_cap": 0.20, "mom_pos_cap_deadband": 1.05,
        "slippage_one_way": 0.0015, "dp_charge": 15.93, "liquid_pa": 0.062,
    }

    v5_sig = normalize_dates(pd.read_parquet(V5_SIGNALS))
    v5_sig = v5_sig.loc[v5_sig["date"] >= pd.Timestamp(args.start_date)].copy()
    all_dates = sorted(v5_sig["date"].unique())

    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    nifty_above_50 = set(bench_df.loc[bench_df["close"] > bench_df["sma50"], "date"])

    sector_map = v5_sig.drop_duplicates("symbol", keep="last").set_index("symbol")["sector"].to_dict()
    print(f"Loading Nifty 500 OHLCV + KAMA/HMA/ZLEMA ({len(v5_sig['symbol'].unique())} symbols, {len(all_dates)} sessions)...", flush=True)
    ohlc_map, leaders_by_date, breadth_map = load_market_data(sorted(v5_sig["symbol"].unique()), sector_map, set(all_dates))
    sig_by_date = {dt: g.sort_values("ev_score", ascending=False) for dt, g in v5_sig.groupby("date")}

    rows = []
    best_calmar, best_eq, best_name = -999.0, pd.DataFrame(), ""
    for v in VARIANTS:
        print(f"  Running {v['name']}...", flush=True)
        res, eq_df = run_variant(
            v, base_cfg, all_dates, nifty_above_50, ohlc_map, leaders_by_date, breadth_map, sig_by_date,
            initial_capital=float(args.initial_capital),
        )
        rows.append(res)
        if res["calmar"] > best_calmar:
            best_calmar, best_eq, best_name = res["calmar"], eq_df, v["name"]

    out_df = pd.DataFrame(rows)
    base_row = out_df.loc[out_df["variant"] == "BASE_V51_CD5"].iloc[0]
    out_df["cagr_vs_base"] = (out_df["cagr"] - base_row["cagr"]).round(2)
    out_df["dd_vs_base"] = (out_df["max_dd"] - base_row["max_dd"]).round(2)
    out_df["ho_vs_base"] = (out_df["ho_cagr"] - base_row["ho_cagr"]).round(2)
    out_df = out_df.sort_values(["calmar", "cagr"], ascending=[False, False]).reset_index(drop=True)

    yearly_df, _, _ = build_yearly_and_quarters(best_eq)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_SUMMARY, index=False)
    if not yearly_df.empty:
        yearly_df.to_csv(OUT_YEARLY, index=False)

    print(f"\n=== V5.1 KAMA / HMA / ZLEMA Ablation vs BASE_V51_CD5 ({time.time() - t0:.1f}s) ===")
    print(out_df.drop(columns=["neg_quarters"]).to_string(index=False))
    print(f"\n=== Best-Calmar Variant ({best_name}) Yearly Breakdown ===")
    print(yearly_df.to_string(index=False))
    print(f"\nSaved -> {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
