"""
Step 5R-6 — Momentum V5 Ablation on Top of Native V5 + LIQUIDCASE Treasury

Holds fixed:
  - Sleeve A (ML 30d): Native V5 (`data/signals_v5/daily_signals_v5.parquet`, 30d / +25% / -8%,
    p_hit >= step3_config_v5 threshold, pred_mae >= -0.095, DD <= -7% -> -0.085)
  - Sleeve C (Treasury): T1_LiquidOnly (`LIQUIDCASE`, ~6.2% p.a., dynamic deadband max(₹50k, 3% sleeve NAV))
  - Guardrail: 65% -> 60% drift rebalance (cash -> LIQUIDCASE -> pro-rata equity)

Tests 5 isolated Momentum V5 upgrade levers (9 variants vs MOM_V4_BASE):
  1. Volatility Sizing   : Inverse 63d-vol sizing clamped [0.6x, 1.4x]
  2. Momentum Score      : Skip-10d return (anti-climax) & 63d log-price R^2 smoothness weighting
  3. Stress-Aware Exit   : Tighten Stage-0 exit when Nifty < 50 DMA or Breadth < 35% (1d < 50DMA / 1d < 20DMA)
  4. Initial Stop-Loss   : Fixed -10% vs ATR-adaptive (-2.5 * ATR20, clamped [-10%, -6%])
  5. Slot Concentration  : 8 slots vs 12 slots (vs 10 baseline)

Anti-Overfit Gate (`pass_gate = PASS`):
  Must beat `MOM_V4_BASE` in BOTH 2021-2023 and 2024-2026 CAGR, hold/improve Holdout (Apr'25+) Calmar,
  and keep Max DD within 0.5% of baseline.

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/`.
  - Writes ONLY `artifacts/v5/step5r_v5_mom_ablation.csv`.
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
OUT_CSV = Path("artifacts/v5/step5r_v5_mom_ablation.csv")

SLEEVE_ML = "ML 30d"
SLEEVE_MOM = "Mom V4"
HOLDOUT_START = "2025-04-27"


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    return df


def calc_eq_buy_cost(notional: float, slippage: float = 0.0015) -> float:
    stt = 0.0010 * notional
    stamp = 0.00015 * notional
    exch_sebi = 0.000035 * notional
    gst = 0.18 * exch_sebi
    return stt + stamp + exch_sebi + gst + (slippage * notional)


def calc_eq_sell_cost(notional: float, slippage: float = 0.0015, dp_charge: float = 15.93) -> float:
    stt = 0.0010 * notional
    exch_sebi = 0.000035 * notional
    gst = 0.18 * exch_sebi
    return stt + exch_sebi + gst + (slippage * notional) + dp_charge


def calc_etf_buy_cost(notional: float, slippage: float = 0.0002) -> float:
    stamp = 0.00015 * notional
    exch_sebi = 0.000035 * notional
    gst = 0.18 * exch_sebi
    return stamp + exch_sebi + gst + (slippage * notional)


def calc_etf_sell_cost(notional: float, slippage: float = 0.0002, dp_charge: float = 15.93) -> float:
    exch_sebi = 0.000035 * notional
    gst = 0.18 * exch_sebi
    return exch_sebi + gst + (slippage * notional) + dp_charge


def rolling_log_r2(close: pd.Series, window: int = 63) -> pd.Series:
    """Fast vectorized rolling R^2 of log(close) vs linear time index."""
    y = np.log(np.clip(close.to_numpy(dtype=np.float64), 1e-8, None))
    n = len(y)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < window:
        return pd.Series(out, index=close.index)

    x = np.arange(window, dtype=np.float64)
    x_c = x - x.mean()
    ss_x = float(np.dot(x_c, x_c))

    wins = np.lib.stride_tricks.sliding_window_view(y, window)
    y_mean = wins.mean(axis=1, keepdims=True)
    y_c = wins - y_mean
    ss_y = np.einsum("ij,ij->i", y_c, y_c)
    cov_xy = wins @ x_c
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = (cov_xy ** 2) / (ss_x * ss_y)
    r2 = np.where((ss_y > 1e-12) & np.isfinite(r2), np.clip(r2, 0.0, 1.0), 0.0)
    out[window - 1 :] = r2
    return pd.Series(out, index=close.index)


def load_market_data(symbols: list[str], sector_map: dict[str, str], dates_needed: set[pd.Timestamp]):
    ohlc_map: dict[str, dict[pd.Timestamp, dict]] = {}
    mom_chunks: list[pd.DataFrame] = []
    breadth_above: dict[pd.Timestamp, int] = {}
    breadth_total: dict[pd.Timestamp, int] = {}
    min_dt = min(dates_needed)

    for sym in symbols:
        p = RAW_STOCKS_DIR / f"{sym}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        cols_lower = {c.lower(): c for c in df.columns}
        req = ["date", "open", "high", "low", "close"]
        if any(k not in cols_lower for k in req):
            continue

        rename_map = {cols_lower[k]: k for k in req}
        has_vol = "volume" in cols_lower
        if has_vol:
            rename_map[cols_lower["volume"]] = "volume"

        df = df[list(rename_map.keys())].rename(columns=rename_map)
        df = normalize_dates(df).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        if df.empty:
            continue

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        prev_c = close.shift(1)

        df["sma20"] = close.rolling(20, min_periods=20).mean()
        df["sma50"] = close.rolling(50, min_periods=50).mean()
        df["sma200"] = close.rolling(200, min_periods=200).mean()
        df["low25"] = low.rolling(25, min_periods=25).min().shift(1)
        df["low50"] = low.rolling(50, min_periods=50).min().shift(1)

        tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
        df["atr20_pct"] = (tr.rolling(20, min_periods=14).mean() / close).replace([np.inf, -np.inf], np.nan)

        high252 = high.rolling(252, min_periods=200).max()
        sessions = np.arange(1, len(df) + 1)

        ret_3m = close.pct_change(63)
        ret_6m = close.pct_change(126)
        vol_6m = close.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)
        vol_63 = close.pct_change().rolling(63, min_periods=45).std() * np.sqrt(252.0)

        c_ex10 = close.shift(10)
        ret_3m_ex10 = (c_ex10 / close.shift(63)) - 1.0
        ret_6m_ex10 = (c_ex10 / close.shift(126)) - 1.0

        r2_63 = rolling_log_r2(close, window=63)

        df["mom_score"] = (0.5 * ret_6m + 0.5 * ret_3m) / (vol_6m + 0.05)
        df["mom_score_skip10"] = (0.5 * ret_6m_ex10 + 0.5 * ret_3m_ex10) / (vol_6m + 0.05)
        df["mom_score_r2"] = df["mom_score"] * (0.25 + 0.75 * r2_63.fillna(0.5))
        df["vol_63"] = vol_63

        if has_vol:
            df["med_to_20_cr"] = (close * df["volume"].astype(float)).rolling(20, min_periods=10).median() / 1e7
        else:
            df["med_to_20_cr"] = np.nan

        df["is_leader"] = (
            (sessions >= 250)
            & (close > df["sma50"])
            & (close > df["sma200"])
            & (close >= 0.80 * high252)
            & (ret_6m > 0.0)
        ).fillna(False)

        sub = df.loc[df["date"] >= min_dt]
        if sub.empty:
            continue

        sym_bars = {}
        for row in sub.itertuples(index=False):
            if not (np.isfinite(row.open) and row.open > 0 and np.isfinite(row.close) and row.close > 0):
                continue
            s50 = float(row.sma50) if np.isfinite(row.sma50) else np.nan
            sym_bars[row.date] = {
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
                "sma20": float(row.sma20) if np.isfinite(row.sma20) else np.nan,
                "sma50": s50,
                "mom_score": float(row.mom_score) if np.isfinite(row.mom_score) else np.nan,
                "mom_score_skip10": float(row.mom_score_skip10) if np.isfinite(row.mom_score_skip10) else np.nan,
                "mom_score_r2": float(row.mom_score_r2) if np.isfinite(row.mom_score_r2) else np.nan,
                "low25": float(row.low25) if np.isfinite(row.low25) else np.nan,
                "low50": float(row.low50) if np.isfinite(row.low50) else np.nan,
                "atr20_pct": float(row.atr20_pct) if np.isfinite(row.atr20_pct) else np.nan,
                "vol_63": float(row.vol_63) if np.isfinite(row.vol_63) else np.nan,
            }
            if row.date in dates_needed and np.isfinite(s50):
                breadth_total[row.date] = breadth_total.get(row.date, 0) + 1
                if float(row.close) > s50:
                    breadth_above[row.date] = breadth_above.get(row.date, 0) + 1
        ohlc_map[sym] = sym_bars

        lead_sub = sub.loc[
            sub["date"].isin(dates_needed) & sub["is_leader"] & np.isfinite(sub["mom_score"]),
            ["date", "close", "sma50", "mom_score", "mom_score_skip10", "mom_score_r2", "med_to_20_cr", "vol_63", "atr20_pct"],
        ].copy()
        if not lead_sub.empty:
            lead_sub["symbol"] = sym
            lead_sub["sector"] = sector_map.get(sym, "Unknown")
            mom_chunks.append(lead_sub)

    mom_by_date = (
        {dt: grp.copy() for dt, grp in pd.concat(mom_chunks, ignore_index=True).groupby("date")}
        if mom_chunks
        else {}
    )
    breadth_map = {
        dt: (breadth_above.get(dt, 0) / breadth_total[dt]) if breadth_total.get(dt, 0) > 0 else 0.50
        for dt in dates_needed
    }
    return ohlc_map, mom_by_date, breadth_map


class LiquidTreasury:
    """T1_LiquidOnly (LIQUIDCASE ~6.2% p.a.) with dynamic deadband max(₹50k, 3% sleeve NAV)."""

    def __init__(self, liquid_pa: float = 0.062, min_deadband_rs: float = 50_000.0, deadband_pct: float = 0.03):
        self.daily_r = (1.0 + liquid_pa) ** (1.0 / 252.0) - 1.0
        self.min_deadband_rs = min_deadband_rs
        self.deadband_pct = deadband_pct
        self.liq_nav = 100.0
        self.units = {SLEEVE_ML: 0.0, SLEEVE_MOM: 0.0}

    def step(self) -> None:
        self.liq_nav *= (1.0 + self.daily_r)

    def value(self, slv: str) -> float:
        return self.units[slv] * self.liq_nav

    def raise_cash(self, slv: str, needed: float) -> float:
        if needed <= 0.0 or self.units[slv] <= 0.0:
            return 0.0
        gross_avail = self.units[slv] * self.liq_nav
        sell_gross = min(gross_avail, needed * 1.002 + 20.0)
        u = min(self.units[slv], sell_gross / self.liq_nav)
        if u <= 0.0:
            return 0.0
        notional = u * self.liq_nav
        cost = calc_etf_sell_cost(notional)
        self.units[slv] -= u
        return max(0.0, notional - cost)

    def sweep(self, slv: str, cash: dict[str, float], sleeve_nav: float, max_slots: int) -> None:
        buffer_rs = min(
            sleeve_nav / max(max_slots, 1),
            max(50_000.0, 0.10 * (cash[slv] + self.value(slv))),
        )
        deadband = max(self.min_deadband_rs, self.deadband_pct * sleeve_nav)
        excess = cash[slv] - buffer_rs
        if excess >= deadband:
            notional = excess / 1.0005
            cost = calc_etf_buy_cost(notional)
            if notional + cost <= cash[slv]:
                cash[slv] -= (notional + cost)
                self.units[slv] += notional / self.liq_nav


def execute_guardrail(
    cash: dict[str, float],
    treasury: LiquidTreasury,
    open_positions: list[dict],
    closed_trades: list[dict],
    ohlc_map: dict,
    dt: pd.Timestamp,
    dt_str: str,
    slip: float,
    dp_charge: float,
    trigger_over_wt: float,
    target_over_wt: float,
) -> None:
    def sleeve_eq(slv: str) -> float:
        inv = 0.0
        for p in open_positions:
            if p["sleeve"] != slv:
                continue
            b = ohlc_map.get(p["symbol"], {}).get(dt)
            px = b["open"] if b is not None else p["last_close"]
            inv += p["qty"] * px
        return cash[slv] + treasury.value(slv) + inv

    ml_eq = sleeve_eq(SLEEVE_ML)
    mom_eq = sleeve_eq(SLEEVE_MOM)
    tot_eq = ml_eq + mom_eq
    if tot_eq <= 0 or (max(ml_eq, mom_eq) / tot_eq) < trigger_over_wt:
        return

    over_slv = SLEEVE_ML if ml_eq >= mom_eq else SLEEVE_MOM
    under_slv = SLEEVE_MOM if over_slv == SLEEVE_ML else SLEEVE_ML
    need = max(ml_eq, mom_eq) - (tot_eq * target_over_wt)
    if need < 1000.0:
        return

    cash_move = min(cash[over_slv], need)
    cash[over_slv] -= cash_move
    cash[under_slv] += cash_move
    rem = need - cash_move

    if rem > 1000.0:
        raised = treasury.raise_cash(over_slv, rem)
        move2 = min(raised, rem)
        cash[under_slv] += move2
        cash[over_slv] += max(0.0, raised - move2)
        rem -= move2

    if rem > 1000.0:
        over_pos = [p for p in open_positions if p["sleeve"] == over_slv and p["qty"] > 0]
        vals = []
        tot_v = 0.0
        for p in over_pos:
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
                cash[under_slv] += net_p
                abc = p["buy_cost"] * (sq / oq)
                p["buy_cost"] -= abc
                p["qty"] = oq - sq
                cb = sq * p["entry_px"] + abc
                net_pnl = net_p - cb
                closed_trades.append(
                    {
                        "sleeve": over_slv,
                        "symbol": p["symbol"],
                        "exit_date": dt_str,
                        "exit_reason": "rebal_guardrail_65_to_60",
                        "net_pnl": net_pnl,
                        "net_ret": (net_pnl / cb) if cb > 0 else 0.0,
                    }
                )
            open_positions[:] = [p for p in open_positions if p["qty"] > 0]


def subperiod_stats(series: pd.Series, start_dt: str, end_dt: str | None = None) -> tuple[float, float, float]:
    s = series.loc[series.index >= pd.Timestamp(start_dt)]
    if end_dt is not None:
        s = s.loc[s.index <= pd.Timestamp(end_dt)]
    if len(s) < 15 or float(s.iloc[0]) <= 0:
        return np.nan, np.nan, np.nan
    yrs = max((s.index[-1] - s.index[0]).days / 365.25, 0.01)
    cagr = ((float(s.iloc[-1]) / float(s.iloc[0])) ** (1.0 / yrs) - 1.0) * 100.0
    dd = float((s / s.cummax() - 1.0).min() * 100.0)
    calmar = (cagr / abs(dd)) if dd < 0 else 0.0
    return round(cagr, 2), round(dd, 2), round(calmar, 2)


BASE_V5_CFG = {
    "initial_capital": 500_000.0,
    # Fixed Native V5 ML Sleeve
    "ml_max_positions": 6,
    "ml_max_per_sector": 2,
    "prob_threshold": 0.20,
    "max_mae_limit": -0.095,
    "dd_brake_thresh": -0.07,
    "dd_brake_mae": -0.085,
    "min_turnover_cr_ml": 5.0,
    "horizon_sessions": 30,
    "target_pct": 0.25,
    "stop_pct_ml": 0.08,
    # Guardrail
    "rebal_trigger_over_wt": 0.65,
    "rebal_target_over_wt": 0.60,
    "slippage_one_way": 0.0015,
    "dp_charge": 15.93,
    # Momentum V4 baseline (levers tested below)
    "mom_max_positions": 10,
    "mom_max_per_sector": 2,
    "mom_breadth_min": 0.35,
    "stop_pct_mom": 0.08,
    "mom_atr_stop_mult": None,       # e.g. 2.5 -> clamp [-10%, -6%]
    "mom_score_col": "mom_score",    # mom_score | mom_score_skip10 | mom_score_r2
    "mom_inv_vol_sizing": False,     # True -> inverse 63d vol clamped [0.6, 1.4]
    "mom_stress_exit_mode": None,    # None | "1d_sma50" | "1d_sma20"
    "min_turnover_cr_mom": 10.0,
    "sma50_exit_days": 2,
    "sma50_exit_buffer_pct": 0.02,
    "mom_score_fade_ratio": 0.45,
    "mom_min_hold_days": 5,
    "mom_cushion_pct": 0.20,
    "mom_stage2_pct": 0.50,
    "mom_pos_cap": 0.20,
    "mom_pos_cap_deadband": 1.02,
}

EXPERIMENTS = [
    ("0_Base",       "MOM_V4_BASE",         {}),
    ("1_VolSize",    "MOM_InvVol_06_14",    {"mom_inv_vol_sizing": True}),
    ("2_Score",      "MOM_Skip10d",         {"mom_score_col": "mom_score_skip10"}),
    ("2_Score",      "MOM_Smooth_R2",       {"mom_score_col": "mom_score_r2"}),
    ("3_StressExit", "MOM_Stress_1d50DMA",  {"mom_stress_exit_mode": "1d_sma50"}),
    ("3_StressExit", "MOM_Stress_1d20DMA",  {"mom_stress_exit_mode": "1d_sma20"}),
    ("4_Stop",       "MOM_Stop_10pct",      {"stop_pct_mom": 0.10}),
    ("4_Stop",       "MOM_Stop_ATR25",      {"mom_atr_stop_mult": 2.5}),
    ("5_Slots",      "MOM_Slots_8",         {"mom_max_positions": 8}),
    ("5_Slots",      "MOM_Slots_12",        {"mom_max_positions": 12}),
]


def run_experiment(
    group: str,
    label: str,
    overrides: dict,
    all_dates: list[pd.Timestamp],
    nifty_above_50: set[pd.Timestamp],
    breadth_map: dict[pd.Timestamp, float],
    sig_by_date: dict[pd.Timestamp, pd.DataFrame],
    ohlc_map: dict,
    mom_by_date: dict[pd.Timestamp, pd.DataFrame],
) -> dict:
    cfg = {**BASE_V5_CFG, **overrides}
    slip = float(cfg["slippage_one_way"])
    dp_charge = float(cfg["dp_charge"])
    horizon = int(cfg["horizon_sessions"])
    target_pct = float(cfg["target_pct"])
    stop_pct_ml = float(cfg["stop_pct_ml"])
    score_col = str(cfg["mom_score_col"])
    init_cap = float(cfg["initial_capital"])

    cash = {SLEEVE_ML: init_cap * 0.5, SLEEVE_MOM: init_cap * 0.5}
    treasury = LiquidTreasury()
    open_positions: list[dict] = []
    pending_buys: list[dict] = []
    closed_trades: list[dict] = []
    eq_rows: list[dict] = []
    prev_dt: pd.Timestamp | None = None
    peak_nav = init_cap

    for dt in all_dates:
        dt_str = str(dt.date())
        is_bull = dt in nifty_above_50
        breadth = breadth_map.get(dt, 0.50)
        is_stress = (not is_bull) or (breadth < float(cfg["mom_breadth_min"]))

        if prev_dt is not None:
            treasury.step()

        # 1A. Pending SELLs & 20% Cap Trims
        rem_open = []
        for pos in open_positions:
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
                pos["days_held"] += 1
                sq = pos["qty"]
                sn = sq * open_px
                sc = calc_eq_sell_cost(sn, slip, dp_charge)
                cash[slv] += sn - sc
                cb = sq * pos["entry_px"] + pos["buy_cost"]
                net_pnl = (sn - sc) - cb
                closed_trades.append(
                    {
                        "sleeve": slv,
                        "symbol": pos["symbol"],
                        "exit_date": dt_str,
                        "exit_reason": pos.get("exit_reason") or "sma50_v4_exit",
                        "net_pnl": net_pnl,
                        "net_ret": (net_pnl / cb) if cb > 0 else 0.0,
                    }
                )
            else:
                sq = min(pos["qty"] - 1, pos["pending_trim_qty"])
                pos["pending_trim_qty"] = 0
                if sq > 0:
                    oq = pos["qty"]
                    sn = sq * open_px
                    sc = calc_eq_sell_cost(sn, slip, dp_charge)
                    cash[slv] += sn - sc
                    abc = pos["buy_cost"] * (sq / oq)
                    pos["buy_cost"] -= abc
                    pos["qty"] = oq - sq
                    cb = sq * pos["entry_px"] + abc
                    net_pnl = (sn - sc) - cb
                    closed_trades.append(
                        {
                            "sleeve": slv,
                            "symbol": pos["symbol"],
                            "exit_date": dt_str,
                            "exit_reason": "pos_cap_trim",
                            "net_pnl": net_pnl,
                            "net_ret": (net_pnl / cb) if cb > 0 else 0.0,
                        }
                    )
                rem_open.append(pos)
        open_positions = rem_open

        # 1A-bis. Guardrail_65_to_60
        if prev_dt is not None:
            execute_guardrail(
                cash, treasury, open_positions, closed_trades, ohlc_map, dt, dt_str, slip, dp_charge,
                trigger_over_wt=float(cfg["rebal_trigger_over_wt"]),
                target_over_wt=float(cfg["rebal_target_over_wt"]),
            )

        # 1B. Execute pending BUYs
        for order in pending_buys:
            slv = order["sleeve"]
            bar = ohlc_map.get(order["symbol"], {}).get(dt)
            if bar is None:
                continue
            open_px = bar["open"]
            avail_tot = cash[slv] + treasury.value(slv)
            alloc = min(order["alloc_cash"], avail_tot * 0.995)
            qty = int(alloc // (open_px * (1.0 + 0.0012 + slip)))
            if qty <= 0:
                continue
            notional = qty * open_px
            bc = calc_eq_buy_cost(notional, slip)
            total_req = notional + bc
            if total_req > cash[slv]:
                cash[slv] += treasury.raise_cash(slv, total_req - cash[slv])
            if total_req > cash[slv]:
                continue
            cash[slv] -= total_req

            if slv == SLEEVE_ML:
                stop_pct = stop_pct_ml
                tgt_px = open_px * (1.0 + target_pct)
            else:
                if cfg["mom_atr_stop_mult"] is not None and np.isfinite(order.get("atr20_pct", np.nan)):
                    stop_pct = float(np.clip(float(cfg["mom_atr_stop_mult"]) * float(order["atr20_pct"]), 0.06, 0.10))
                else:
                    stop_pct = float(cfg["stop_pct_mom"])
                tgt_px = None

            open_positions.append(
                {
                    "sleeve": slv,
                    "symbol": order["symbol"],
                    "sector": order["sector"],
                    "entry_px": open_px,
                    "qty": qty,
                    "buy_cost": bc,
                    "stop_px": open_px * (1.0 - stop_pct),
                    "target_px": tgt_px,
                    "days_held": 0,
                    "last_close": open_px,
                    "cushion_stage": 0,
                    "below_sma50_streak": 0,
                    "exit_next_open": False,
                    "exit_reason": None,
                    "pending_trim_qty": 0,
                }
            )
        pending_buys = []

        # 1C. Sweep idle cash into LIQUIDCASE
        if prev_dt is not None:
            inv_ml_o = sum(
                p["qty"] * (ohlc_map.get(p["symbol"], {}).get(dt, {}).get("open", p["last_close"]))
                for p in open_positions if p["sleeve"] == SLEEVE_ML
            )
            inv_mom_o = sum(
                p["qty"] * (ohlc_map.get(p["symbol"], {}).get(dt, {}).get("open", p["last_close"]))
                for p in open_positions if p["sleeve"] == SLEEVE_MOM
            )
            treasury.sweep(SLEEVE_ML, cash, cash[SLEEVE_ML] + treasury.value(SLEEVE_ML) + inv_ml_o, int(cfg["ml_max_positions"]))
            treasury.sweep(SLEEVE_MOM, cash, cash[SLEEVE_MOM] + treasury.value(SLEEVE_MOM) + inv_mom_o, int(cfg["mom_max_positions"]))

        # 2. Intraday Stops, ML Targets/Horizon, and Mom EOD Exits
        still_open = []
        for pos in open_positions:
            slv = pos["sleeve"]
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            if bar is None:
                still_open.append(pos)
                continue
            o, h, l, c = bar["open"], bar["high"], bar["low"], bar["close"]
            pos["days_held"] += 1
            pos["last_close"] = c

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

            if exit_px is None and slv == SLEEVE_ML and pos["days_held"] >= horizon:
                exit_px, reason = c, "time"

            if exit_px is not None:
                sn = pos["qty"] * exit_px
                sc = calc_eq_sell_cost(sn, slip, dp_charge)
                cash[slv] += sn - sc
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_pnl = (sn - sc) - cb
                closed_trades.append(
                    {
                        "sleeve": slv,
                        "symbol": pos["symbol"],
                        "exit_date": dt_str,
                        "exit_reason": reason,
                        "net_pnl": net_pnl,
                        "net_ret": (net_pnl / cb) if cb > 0 else 0.0,
                    }
                )
                continue

            if slv == SLEEVE_MOM:
                est_sn = pos["qty"] * c
                est_sc = calc_eq_sell_cost(est_sn, slip, dp_charge)
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_r = (est_sn - est_sc - cb) / cb if cb > 0 else 0.0
                if pos["cushion_stage"] == 0 and net_r >= cfg["mom_cushion_pct"]:
                    pos["cushion_stage"] = 1
                    pos["below_sma50_streak"] = 0
                if pos["cushion_stage"] == 1 and net_r >= cfg["mom_stage2_pct"]:
                    pos["cushion_stage"] = 2
                    pos["below_sma50_streak"] = 0

                stg = pos["cushion_stage"]
                if stg == 0:
                    sma50 = bar["sma50"]
                    sma20 = bar["sma20"]
                    stress_mode = cfg["mom_stress_exit_mode"]
                    if is_stress and stress_mode == "1d_sma20" and np.isfinite(sma20) and c < sma20:
                        pos["exit_next_open"] = True
                        pos["exit_reason"] = "stress_1d_sma20"
                    elif is_stress and stress_mode == "1d_sma50" and np.isfinite(sma50) and c < sma50:
                        pos["exit_next_open"] = True
                        pos["exit_reason"] = "stress_1d_sma50"
                    elif np.isfinite(sma50):
                        if c < sma50:
                            pos["below_sma50_streak"] += 1
                            if pos["below_sma50_streak"] >= cfg["sma50_exit_days"] or c <= sma50 * (1.0 - cfg["sma50_exit_buffer_pct"]):
                                pos["exit_next_open"] = True
                                pos["exit_reason"] = "sma50_v4_exit"
                        else:
                            pos["below_sma50_streak"] = 0
                elif stg == 1:
                    if np.isfinite(bar["low25"]) and c < bar["low25"]:
                        pos["exit_next_open"] = True
                        pos["exit_reason"] = "cush1_donch25_exit"
                else:
                    if np.isfinite(bar["low50"]) and c < bar["low50"]:
                        pos["exit_next_open"] = True
                        pos["exit_reason"] = "cush2_donch50_exit"
            still_open.append(pos)
        open_positions = still_open

        # 2B. ScoreFade 45% (uses the active momentum score column)
        mom_open = [p for p in open_positions if p["sleeve"] == SLEEVE_MOM]
        held_mom = {p["symbol"] for p in mom_open}
        top_repl = 0.0
        if dt in mom_by_date:
            dm = mom_by_date[dt]
            dm = dm[dm["med_to_20_cr"].fillna(cfg["min_turnover_cr_mom"]) >= cfg["min_turnover_cr_mom"]]
            dm = dm[np.isfinite(dm[score_col])].sort_values(score_col, ascending=False)
            for row in dm.itertuples(index=False):
                if row.symbol not in held_mom:
                    top_repl = float(getattr(row, score_col))
                    break

        for pos in mom_open:
            if pos["exit_next_open"] or pos["days_held"] < cfg["mom_min_hold_days"] or pos["cushion_stage"] > 0:
                continue
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            cur_sc = bar[score_col] if bar is not None else np.nan
            if (not np.isfinite(cur_sc)) or (cur_sc <= 0.0) or (top_repl > 0.0 and cur_sc < cfg["mom_score_fade_ratio"] * top_repl):
                pos["exit_next_open"] = True
                pos["exit_reason"] = "score_fade_45"

        # 3. EOD NAV, DD tracking & 20% Sleeve Cap
        inv_ml = sum(p["qty"] * p["last_close"] for p in open_positions if p["sleeve"] == SLEEVE_ML)
        inv_mom = sum(p["qty"] * p["last_close"] for p in mom_open)
        nav_ml = cash[SLEEVE_ML] + treasury.value(SLEEVE_ML) + inv_ml
        nav_mom = cash[SLEEVE_MOM] + treasury.value(SLEEVE_MOM) + inv_mom
        nav = nav_ml + nav_mom
        peak_nav = max(peak_nav, nav)
        cur_dd = (nav / peak_nav) - 1.0 if peak_nav > 0 else 0.0

        if nav_mom > 0:
            cap_rs = cfg["mom_pos_cap"] * nav_mom
            for pos in mom_open:
                if pos["exit_next_open"] or pos["last_close"] <= 0:
                    continue
                pv = pos["qty"] * pos["last_close"]
                if pv > cap_rs * cfg["mom_pos_cap_deadband"]:
                    tq = int((pv - cap_rs) // pos["last_close"])
                    if 0 < tq < pos["qty"]:
                        pos["pending_trim_qty"] = tq

        eq_rows.append({"date": dt, "nav": nav})

        # 4A. Queue ML BUYs (Fixed Native V5 + DD7 brake)
        ml_open = [p for p in open_positions if p["sleeve"] == SLEEVE_ML]
        ml_free = int(cfg["ml_max_positions"]) - len(ml_open)
        if ml_free > 0 and dt in sig_by_date:
            mae_lim = float(cfg["max_mae_limit"])
            if cur_dd <= float(cfg["dd_brake_thresh"]):
                mae_lim = max(mae_lim, float(cfg["dd_brake_mae"]))
            ds = sig_by_date[dt]
            elig = ds[
                (ds["p_hit"] >= float(cfg["prob_threshold"]))
                & (ds["ev_score"] > 0.0)
                & (ds["pred_mae"] >= mae_lim)
                & (ds["med_to_20_cr"].fillna(0.0) >= float(cfg["min_turnover_cr_ml"]))
            ]
            held_ml = {p["symbol"] for p in ml_open}
            sec_ml: dict[str, int] = {}
            for p in ml_open:
                sec_ml[p["sector"]] = sec_ml.get(p["sector"], 0) + 1
            base_slot = nav_ml / int(cfg["ml_max_positions"])
            avail = cash[SLEEVE_ML] + treasury.value(SLEEVE_ML)
            for row in elig.itertuples(index=False):
                if ml_free <= 0 or avail < base_slot * 0.25:
                    break
                if row.symbol in held_ml or sec_ml.get(row.sector, 0) >= int(cfg["ml_max_per_sector"]):
                    continue
                alloc = min(base_slot, avail)
                if int(alloc // (float(row.ref_close) * (1.0 + 0.0012 + slip))) <= 0:
                    continue
                pending_buys.append({"sleeve": SLEEVE_ML, "symbol": row.symbol, "sector": row.sector, "alloc_cash": alloc})
                held_ml.add(row.symbol)
                sec_ml[row.sector] = sec_ml.get(row.sector, 0) + 1
                avail -= alloc
                ml_free -= 1

        # 4B. Queue Mom BUYs
        mom_stay = [p for p in mom_open if not p["exit_next_open"]]
        mom_exit = [p for p in mom_open if p["exit_next_open"]]
        mom_free = int(cfg["mom_max_positions"]) - len(mom_stay)
        mom_ok = is_bull and (breadth >= float(cfg["mom_breadth_min"]))
        if mom_free > 0 and mom_ok and dt in mom_by_date:
            dm = mom_by_date[dt]
            elig = dm[
                (dm["med_to_20_cr"].fillna(cfg["min_turnover_cr_mom"]) >= cfg["min_turnover_cr_mom"])
                & np.isfinite(dm[score_col])
            ].sort_values(score_col, ascending=False)
            med_vol = float(np.nanmedian(elig["vol_63"].to_numpy())) if (cfg["mom_inv_vol_sizing"] and not elig.empty) else np.nan

            blocked = {p["symbol"] for p in mom_open}
            sec_m: dict[str, int] = {}
            for p in mom_stay:
                sec_m[p["sector"]] = sec_m.get(p["sector"], 0) + 1
            est_proc = sum(
                max(0.0, p["qty"] * p["last_close"] - calc_eq_sell_cost(p["qty"] * p["last_close"], slip, dp_charge))
                for p in mom_exit
            ) + sum(
                max(0.0, p["pending_trim_qty"] * p["last_close"] - calc_eq_sell_cost(p["pending_trim_qty"] * p["last_close"], slip, dp_charge))
                for p in mom_stay
                if p.get("pending_trim_qty", 0) > 0
            )
            base_slot = nav_mom / int(cfg["mom_max_positions"])
            avail = cash[SLEEVE_MOM] + treasury.value(SLEEVE_MOM) + est_proc
            for row in elig.itertuples(index=False):
                if mom_free <= 0 or avail < base_slot * 0.25:
                    break
                if row.symbol in blocked or sec_m.get(row.sector, 0) >= int(cfg["mom_max_per_sector"]):
                    continue
                slot_target = base_slot
                if cfg["mom_inv_vol_sizing"] and np.isfinite(med_vol) and med_vol > 0 and np.isfinite(row.vol_63) and row.vol_63 > 0:
                    mult = float(np.clip(med_vol / float(row.vol_63), 0.60, 1.40))
                    slot_target = min(base_slot * mult, cfg["mom_pos_cap"] * nav_mom * 0.95)
                alloc = min(slot_target, avail)
                if int(alloc // (float(row.close) * (1.0 + 0.0012 + slip))) <= 0:
                    continue
                pending_buys.append(
                    {
                        "sleeve": SLEEVE_MOM,
                        "symbol": row.symbol,
                        "sector": row.sector,
                        "alloc_cash": alloc,
                        "atr20_pct": float(row.atr20_pct) if np.isfinite(row.atr20_pct) else np.nan,
                    }
                )
                blocked.add(row.symbol)
                sec_m[row.sector] = sec_m.get(row.sector, 0) + 1
                avail -= alloc
                mom_free -= 1

        prev_dt = dt

    eq = pd.DataFrame(eq_rows).set_index("date")
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.01)
    final_nav = float(eq["nav"].iloc[-1])
    cagr = ((final_nav / init_cap) ** (1.0 / years) - 1.0) * 100.0
    max_dd = float((eq["nav"] / eq["nav"].cummax() - 1.0).min() * 100.0)
    rets = eq["nav"].pct_change().dropna()
    sharpe = float((rets.mean() / rets.std()) * np.sqrt(252.0)) if rets.std() > 0 else 0.0
    calmar = (cagr / abs(max_dd)) if max_dd < 0 else 0.0

    cagr_21_23, _, _ = subperiod_stats(eq["nav"], "2021-01-01", "2023-12-31")
    cagr_24_26, dd_24_26, _ = subperiod_stats(eq["nav"], "2024-01-01", None)
    ho_cagr, ho_dd, ho_calmar = subperiod_stats(eq["nav"], HOLDOUT_START, None)

    tr_df = pd.DataFrame(closed_trades)
    q1_26_L, mom_n, mom_win, mom_pf = 0.0, 0, 0.0, 0.0
    if not tr_df.empty:
        tr_df["exit_dt"] = pd.to_datetime(tr_df["exit_date"])
        q_real = tr_df.groupby(tr_df["exit_dt"].dt.to_period("Q"))["net_pnl"].sum()
        q1_26_L = float(q_real.get(pd.Period("2026Q1", freq="Q"), 0.0) / 1e5)

        mom_tr = tr_df[(tr_df["sleeve"] == SLEEVE_MOM) & (~tr_df["exit_reason"].isin(["rebal_guardrail_65_to_60", "pos_cap_trim"]))]
        mom_n = int(len(mom_tr))
        if mom_n > 0:
            mom_win = float((mom_tr["net_pnl"] > 0).mean() * 100.0)
            gp = float(mom_tr.loc[mom_tr["net_pnl"] > 0, "net_pnl"].sum())
            gl = abs(float(mom_tr.loc[mom_tr["net_pnl"] < 0, "net_pnl"].sum()))
            mom_pf = (gp / gl) if gl > 0 else 0.0

    return {
        "group": group,
        "variant": label,
        "final_L": round(final_nav / 1e5, 2),
        "cagr": round(cagr, 2),
        "max_dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "cagr_21_23": cagr_21_23,
        "cagr_24_26": cagr_24_26,
        "dd_24_26": dd_24_26,
        "ho_cagr": ho_cagr,
        "ho_dd": ho_dd,
        "ho_calmar": ho_calmar,
        "q1_26_L": round(q1_26_L, 2),
        "mom_n": mom_n,
        "mom_win": round(mom_win, 1),
        "mom_pf": round(mom_pf, 2),
    }


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 5R-6: Momentum V5 Ablation on Native V5 + LIQUIDCASE.")
    parser.add_argument("--start-date", type=str, default="2021-01-01")
    args = parser.parse_args()

    if not V5_SIGNALS.exists():
        raise FileNotFoundError(f"Missing {V5_SIGNALS}")
    v5_sig = normalize_dates(pd.read_parquet(V5_SIGNALS))
    if V5_CONFIG.exists():
        v5_cfg_file = json.loads(V5_CONFIG.read_text())
        BASE_V5_CFG["prob_threshold"] = float(v5_cfg_file.get("selected_threshold", 0.20))

    start_ts = pd.Timestamp(args.start_date)
    v5_sig = v5_sig.loc[v5_sig["date"] >= start_ts].copy()
    all_dates = sorted(v5_sig["date"].unique())

    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    nifty_above_50 = set(bench_df.loc[bench_df["close"] > bench_df["sma50"], "date"])

    sector_map = v5_sig.drop_duplicates("symbol", keep="last").set_index("symbol")["sector"].to_dict()
    symbols = sorted(v5_sig["symbol"].unique())

    print(f"Loading market data ({len(symbols)} stocks, {len(all_dates)} sessions from {args.start_date})...", flush=True)
    ohlc_map, mom_by_date, breadth_map = load_market_data(symbols, sector_map, set(all_dates))
    sig_by_date = {dt: grp.sort_values("ev_score", ascending=False) for dt, grp in v5_sig.groupby("date")}

    rows = []
    for grp, lbl, ov in EXPERIMENTS:
        rows.append(run_experiment(grp, lbl, ov, all_dates, nifty_above_50, breadth_map, sig_by_date, ohlc_map, mom_by_date))

    out_df = pd.DataFrame(rows)
    base = out_df.loc[out_df["variant"] == "MOM_V4_BASE"].iloc[0]

    passes = []
    for r in out_df.itertuples(index=False):
        if r.variant == "MOM_V4_BASE":
            passes.append("BASE")
            continue
        b1 = (r.cagr_21_23 > base["cagr_21_23"]) if (pd.notna(r.cagr_21_23) and pd.notna(base["cagr_21_23"])) else True
        b2 = (r.cagr_24_26 > base["cagr_24_26"]) if (pd.notna(r.cagr_24_26) and pd.notna(base["cagr_24_26"])) else True
        ho_ok = (r.ho_calmar >= base["ho_calmar"] - 0.1) if (pd.notna(r.ho_calmar) and pd.notna(base["ho_calmar"])) else True
        dd_ok = r.max_dd >= base["max_dd"] - 0.5
        passes.append("PASS" if (b1 and b2 and ho_ok and dd_ok) else "-")

    out_df["pass_gate"] = passes
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)

    print(f"\n=== Step 5R-6 Momentum V5 Ablation ({time.time() - t0:.1f}s) ===")
    print(out_df.to_string(index=False))
    print(f"\nSaved to {OUT_CSV}")


if __name__ == "__main__":
    main()
