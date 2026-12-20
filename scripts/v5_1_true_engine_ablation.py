"""
V5.1 True Engine Ablation — Exact Step 4B-V5 Architecture vs. V5.1 Upgrades

Uses your EXACT Step 4B-V5 engine mechanics line-for-line:
  - Sleeve A (ML 30d, 50%): 30d / +25% / -8%, 6 slots, max 2/sector, TO >= Rs 5 Cr,
    p_hit >= threshold (0.20 base), EV > 0, pred_mae >= -0.095 (-0.085 under DD <= -7%).
  - Sleeve B (Mom V4, 50%): 10 slots, max 2/sector, TO >= Rs 10 Cr, -8% stop,
    Nifty > 50 DMA & Breadth >= 35%, is_leader (sessions>=250, C>SMA50, C>SMA200,
    C>=0.80*High252, ret_6m>0), 2-stage cushion (SMA50 2d/2% -> +20% Low25 -> +50% Low50),
    ScoreFade 45% vs top unheld replacement (stage 0 only), 20% single-stock cap.
  - Sleeve C (LIQUIDCASE ~6.2% p.a., 0% STT) + 65%->60% Drift Guardrail (Cash->Liquid->Pro-rata Eq).
  - Independent sleeves (exact Step 4B-V5 behavior), EOD signal -> T+1 Open fills.

Tests 10 clean variants directly inside this exact engine:
  1. TRUE_BASE_V5          : Exact locked Step 4B-V5 baseline
  2. V51_MOM_ANTISPIKE15   : Exact Mom V4 + <15% max 1d jump (90d) anti-spike filter only
  3. V51_CLENOW_90D_AS15   : Replace Mom V4 score with Clenow 90d Slope*R^2 + <15% anti-spike
  4. V51_CLENOW_90D_NO_AS  : Replace Mom V4 score with Clenow 90d Slope*R^2 (no anti-spike)
  5. V51_CLENOW_BLEND_AS15 : 50/50 cross-sectional rank blend (Mom V4 + Clenow 90d) + <15% anti-spike
  6. V51_ML_P22            : Exact Mom V4 + ML prob_threshold 0.20 -> 0.22
  7. V51_ML_P25            : Exact Mom V4 + ML prob_threshold 0.20 -> 0.25
  8. V51_CL90_ML_P22       : Clenow 90d + <15% anti-spike + ML p_hit >= 0.22
  9. V51_CL90_ML_P25       : Clenow 90d + <15% anti-spike + ML p_hit >= 0.25
 10. V51_CL90_CONC8_P22    : Clenow 90d + <15% anti-spike + 8 Mom slots + ML p_hit >= 0.22

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/raw/`, `data/signals_v5/`, `data/portfolio_v5/`, `artifacts/v5/`.
  - Writes ONLY to `artifacts/v5_1_true/`.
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

OUT_DIR = Path("artifacts/v5_1_true")
OUT_SUMMARY = OUT_DIR / "v5_1_true_summary.csv"
OUT_YEARLY = OUT_DIR / "v5_1_true_best_yearly.csv"
OUT_TRADES = OUT_DIR / "v5_1_true_best_trades.csv"
OUT_EQUITY = OUT_DIR / "v5_1_true_best_equity.csv"

SLEEVE_ML = "ML 30d"
SLEEVE_MOM = "Mom V4"
HOLDOUT_START = "2025-04-27"


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    return df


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


def compute_clenow_score(close: pd.Series, window: int = 90) -> pd.Series:
    """Fast vectorized Andreas Clenow Momentum: Annualized Exp Regression Slope * R^2."""
    log_c = np.log(close.replace(0.0, np.nan).to_numpy(dtype=float))
    n = len(log_c)
    out = np.full(n, np.nan, dtype=float)
    if n < window:
        return pd.Series(out, index=close.index)

    x = np.arange(window, dtype=float)
    xc = x - x.mean()
    sxx = float(np.dot(xc, xc))

    windows = np.lib.stride_tricks.sliding_window_view(log_c, window)
    valid = np.all(np.isfinite(windows), axis=1)
    if not np.any(valid):
        return pd.Series(out, index=close.index)

    w_ok = windows[valid]
    yc = w_ok - w_ok.mean(axis=1, keepdims=True)
    sxy = yc @ xc
    syy = np.sum(yc * yc, axis=1)

    slope = sxy / sxx
    r2 = np.where(syy > 1e-12, np.clip((sxy * sxy) / (sxx * syy), 0.0, 1.0), 0.0)
    ann_ret = np.exp(np.clip(slope * 252.0, -5.0, 5.0)) - 1.0
    scores = ann_ret * r2

    res = np.full(len(valid), np.nan, dtype=float)
    res[valid] = scores
    out[window - 1 :] = res
    return pd.Series(out, index=close.index)


def load_market_data(symbols: list[str], sector_map: dict[str, str], dates_needed: set[pd.Timestamp]):
    """Exact Step 4B-V5 market loader + Clenow 90d Slope*R^2 + 90d max 1-day jump."""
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

        c = df["close"].astype(float)
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        df["sma50"] = c.rolling(50, min_periods=50).mean()
        df["sma200"] = c.rolling(200, min_periods=200).mean()
        df["low25"] = l.rolling(25, min_periods=25).min().shift(1)
        df["low50"] = l.rolling(50, min_periods=50).min().shift(1)
        high252 = h.rolling(252, min_periods=200).max()
        sessions = np.arange(1, len(df) + 1)

        ret_3m, ret_6m = c.pct_change(63), c.pct_change(126)
        vol_6m = c.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)
        df["mom_score"] = (0.5 * ret_6m + 0.5 * ret_3m) / (vol_6m + 0.05)
        df["clenow_90"] = compute_clenow_score(c, 90)
        df["max_jump_90"] = c.pct_change().abs().rolling(90, min_periods=20).max()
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
                "mom_score": float(r.mom_score) if np.isfinite(r.mom_score) else np.nan,
                "clenow_90": float(r.clenow_90) if np.isfinite(r.clenow_90) else np.nan,
                "max_jump_90": float(r.max_jump_90) if np.isfinite(r.max_jump_90) else 0.0,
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
            ["date", "close", "sma50", "mom_score", "clenow_90", "max_jump_90", "med_to_20_cr"],
        ].copy()
        if not lead.empty:
            lead["symbol"] = sym
            lead["sector"] = sector_map.get(sym, "Unknown")
            lead_chunks.append(lead)

    leaders_by_date: dict[pd.Timestamp, pd.DataFrame] = {}
    if lead_chunks:
        all_lead = pd.concat(lead_chunks, ignore_index=True)
        for dt, g in all_lead.groupby("date"):
            g = g.copy()
            g["v4_pct"] = g["mom_score"].rank(pct=True)
            g["cl_pct"] = g["clenow_90"].rank(pct=True).fillna(0.0)
            g["blend_score"] = 0.5 * g["v4_pct"] + 0.5 * g["cl_pct"]
            leaders_by_date[dt] = g

    for dt, g in leaders_by_date.items():
        for r in g.itertuples(index=False):
            if r.symbol in ohlc_map and dt in ohlc_map[r.symbol]:
                ohlc_map[r.symbol][dt]["blend_score"] = float(r.blend_score)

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
                    "sleeve": over_slv, "symbol": p["symbol"], "sector": p["sector"],
                    "entry_date": p["entry_date"], "entry_px": round(p["entry_px"], 2),
                    "exit_date": dt_str, "exit_px": round(px, 2), "qty": sq, "days_held": p["days_held"],
                    "exit_reason": "rebal_guardrail_65_to_60", "total_cost": round(abc + sc, 2),
                    "net_pnl": round(net_pnl, 2), "net_ret_pct": round((net_pnl / cb) * 100.0, 2) if cb > 0 else 0.0,
                })
            state["open_positions"] = [p for p in state["open_positions"] if p["qty"] > 0]


def compute_robust_metrics(eq_series: pd.Series) -> tuple[float, float, float]:
    if len(eq_series) < 30 or float(eq_series.iloc[0]) <= 0:
        return np.nan, np.nan, np.nan
    t_yrs = ((eq_series.index - eq_series.index[0]).days / 365.25).to_numpy(dtype=float)
    y_log = np.log(eq_series.to_numpy(dtype=float))
    slope = float(np.polyfit(t_yrs, y_log, 1)[0])
    rar_pct = (np.exp(slope) - 1.0) * 100.0

    vals = eq_series.to_numpy(dtype=float)
    dts = eq_series.index
    peak_val, peak_dt = vals[0], dts[0]
    in_dd, cur_min_dd = False, 0.0
    dd_depths, dd_lengths = [], []
    for i in range(1, len(vals)):
        if vals[i] >= peak_val:
            if in_dd and cur_min_dd < 0:
                dd_depths.append(abs(cur_min_dd) * 100.0)
                dd_lengths.append(max(1, (dts[i] - peak_dt).days))
            peak_val, peak_dt, in_dd, cur_min_dd = vals[i], dts[i], False, 0.0
        else:
            in_dd = True
            cur_min_dd = min(cur_min_dd, (vals[i] / peak_val) - 1.0)
    if in_dd and cur_min_dd < 0:
        dd_depths.append(abs(cur_min_dd) * 100.0)
        dd_lengths.append(max(1, (dts[-1] - peak_dt).days))

    if dd_depths:
        avg_dd = float(np.mean(sorted(dd_depths, reverse=True)[:5]))
        avg_len_yr = float(np.mean(sorted(dd_lengths, reverse=True)[:5])) / 365.25
        denom = avg_dd * max(avg_len_yr, 0.05)
        r_cubed = rar_pct / denom if denom > 0 else 0.0
    else:
        r_cubed = 0.0

    monthly = eq_series.groupby(eq_series.index.to_period("M")).last().pct_change().dropna()
    m_std_ann = float(monthly.std() * np.sqrt(12.0) * 100.0) if len(monthly) >= 3 else 0.0
    r_sharpe = (rar_pct / m_std_ann) if m_std_ann > 0 else 0.0
    return round(rar_pct, 2), round(r_cubed, 2), round(r_sharpe, 2)


def subperiod_stats(series: pd.Series, start_dt: str) -> tuple[float, float, float]:
    s = series.loc[series.index >= pd.Timestamp(start_dt)]
    if len(s) < 15 or float(s.iloc[0]) <= 0:
        return np.nan, np.nan, np.nan
    yrs = max((s.index[-1] - s.index[0]).days / 365.25, 0.01)
    cagr = ((float(s.iloc[-1]) / float(s.iloc[0])) ** (1.0 / yrs) - 1.0) * 100.0
    dd = float((s / s.cummax() - 1.0).min() * 100.0)
    calmar = (cagr / abs(dd)) if dd < 0 else 0.0
    return round(cagr, 2), round(dd, 2), round(calmar, 2)


def build_yearly_breakdown(eq_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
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
    return pd.DataFrame(rows), pos_q


VARIANTS = [
    {"name": "TRUE_BASE_V5",          "score_col": "mom_score",   "anti_spike": 0.00, "mom_slots": 10, "ml_p_override": None},
    {"name": "V51_MOM_ANTISPIKE15",   "score_col": "mom_score",   "anti_spike": 0.15, "mom_slots": 10, "ml_p_override": None},
    {"name": "V51_CLENOW_90D_AS15",   "score_col": "clenow_90",   "anti_spike": 0.15, "mom_slots": 10, "ml_p_override": None},
    {"name": "V51_CLENOW_90D_NO_AS",  "score_col": "clenow_90",   "anti_spike": 0.00, "mom_slots": 10, "ml_p_override": None},
    {"name": "V51_CLENOW_BLEND_AS15", "score_col": "blend_score", "anti_spike": 0.15, "mom_slots": 10, "ml_p_override": None},
    {"name": "V51_ML_P22",            "score_col": "mom_score",   "anti_spike": 0.00, "mom_slots": 10, "ml_p_override": 0.22},
    {"name": "V51_ML_P25",            "score_col": "mom_score",   "anti_spike": 0.00, "mom_slots": 10, "ml_p_override": 0.25},
    {"name": "V51_CL90_ML_P22",       "score_col": "clenow_90",   "anti_spike": 0.15, "mom_slots": 10, "ml_p_override": 0.22},
    {"name": "V51_CL90_ML_P25",       "score_col": "clenow_90",   "anti_spike": 0.15, "mom_slots": 10, "ml_p_override": 0.25},
    {"name": "V51_CL90_CONC8_P22",    "score_col": "clenow_90",   "anti_spike": 0.15, "mom_slots": 8,  "ml_p_override": 0.22},
]


def run_exact_v5_variant(
    v: dict,
    base_cfg: dict,
    all_dates: list[pd.Timestamp],
    nifty_above_50: set[pd.Timestamp],
    ohlc_map: dict,
    leaders_by_date: dict[pd.Timestamp, pd.DataFrame],
    breadth_map: dict[pd.Timestamp, float],
    sig_by_date: dict[pd.Timestamp, pd.DataFrame],
    initial_capital: float,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    cfg = dict(base_cfg)
    cfg["mom_max_positions"] = int(v["mom_slots"])
    if v["ml_p_override"] is not None:
        cfg["prob_threshold"] = float(v["ml_p_override"])
    score_col = v["score_col"]
    anti_spike = float(v["anti_spike"])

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
    }

    slip, dp_charge = cfg["slippage_one_way"], cfg["dp_charge"]
    daily_liq_r = (1.0 + cfg["liquid_pa"]) ** (1.0 / 252.0) - 1.0
    eq_rows, closed_trades = [], []
    ml_util_sum, mom_util_sum = 0.0, 0.0

    for dt in all_dates:
        dt_str = str(dt.date())
        is_bull = dt in nifty_above_50
        breadth = breadth_map.get(dt, 0.50)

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
                pos["days_held"] += 1
                sq = pos["qty"]
                sn = sq * open_px
                sc = calc_eq_sell_cost(sn, slip, dp_charge)
                state["cash"][slv] += sn - sc
                cb = sq * pos["entry_px"] + pos["buy_cost"]
                net_pnl = (sn - sc) - cb
                closed_trades.append({
                    "variant": v["name"], "sleeve": slv, "symbol": pos["symbol"], "sector": pos["sector"],
                    "entry_date": pos["entry_date"], "entry_px": round(pos["entry_px"], 2),
                    "exit_date": dt_str, "exit_px": round(open_px, 2), "qty": sq, "days_held": pos["days_held"],
                    "exit_reason": pos.get("exit_reason") or "sma50_v4_exit",
                    "total_cost": round(pos["buy_cost"] + sc, 2),
                    "net_pnl": round(net_pnl, 2), "net_ret_pct": round((net_pnl / cb) * 100.0, 2) if cb > 0 else 0.0,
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
                        "variant": v["name"], "sleeve": slv, "symbol": pos["symbol"], "sector": pos["sector"],
                        "entry_date": pos["entry_date"], "entry_px": round(pos["entry_px"], 2),
                        "exit_date": dt_str, "exit_px": round(open_px, 2), "qty": sq, "days_held": pos["days_held"],
                        "exit_reason": "pos_cap_trim", "total_cost": round(abc + sc, 2),
                        "net_pnl": round(net_pnl, 2), "net_ret_pct": round((net_pnl / cb) * 100.0, 2) if cb > 0 else 0.0,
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
                "below_sma50_streak": 0, "exit_next_open": False, "exit_reason": None, "pending_trim_qty": 0,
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
                sn = pos["qty"] * exit_px
                sc = calc_eq_sell_cost(sn, slip, dp_charge)
                state["cash"][slv] += sn - sc
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_pnl = (sn - sc) - cb
                closed_trades.append({
                    "variant": v["name"], "sleeve": slv, "symbol": pos["symbol"], "sector": pos["sector"],
                    "entry_date": pos["entry_date"], "entry_px": round(pos["entry_px"], 2),
                    "exit_date": dt_str, "exit_px": round(exit_px, 2), "qty": pos["qty"], "days_held": pos["days_held"],
                    "exit_reason": reason, "total_cost": round(pos["buy_cost"] + sc, 2),
                    "net_pnl": round(net_pnl, 2), "net_ret_pct": round((net_pnl / cb) * 100.0, 2) if cb > 0 else 0.0,
                })
                continue

            if slv == SLEEVE_MOM:
                est_sn = pos["qty"] * c
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_r = (est_sn - calc_eq_sell_cost(est_sn, slip, dp_charge) - cb) / cb if cb > 0 else 0.0
                if pos["cushion_stage"] == 0 and net_r >= cfg["mom_cushion_pct"]:
                    pos["cushion_stage"], pos["below_sma50_streak"] = 1, 0
                if pos["cushion_stage"] == 1 and net_r >= cfg["mom_stage2_pct"]:
                    pos["cushion_stage"], pos["below_sma50_streak"] = 2, 0

                stg = pos["cushion_stage"]
                if stg == 0 and np.isfinite(bar["sma50"]):
                    if c < bar["sma50"]:
                        pos["below_sma50_streak"] += 1
                        if pos["below_sma50_streak"] >= cfg["sma50_exit_days"] or c <= bar["sma50"] * (1.0 - cfg["sma50_exit_buffer_pct"]):
                            pos["exit_next_open"], pos["exit_reason"] = True, "sma50_v4_exit"
                    else:
                        pos["below_sma50_streak"] = 0
                elif stg == 1 and np.isfinite(bar["low25"]) and c < bar["low25"]:
                    pos["exit_next_open"], pos["exit_reason"] = True, "cush1_donch25_exit"
                elif stg == 2 and np.isfinite(bar["low50"]) and c < bar["low50"]:
                    pos["exit_next_open"], pos["exit_reason"] = True, "cush2_donch50_exit"
            still_open.append(pos)
        state["open_positions"] = still_open

        # 2B. ScoreFade 45% (uses the variant's active score_col)
        mom_open = [p for p in state["open_positions"] if p["sleeve"] == SLEEVE_MOM]
        held_mom = {p["symbol"] for p in mom_open}
        top_repl = 0.0
        elig_mom_df = None
        if dt in leaders_by_date:
            dm = leaders_by_date[dt]
            m_mask = (dm["med_to_20_cr"].fillna(cfg["min_turnover_cr_mom"]) >= cfg["min_turnover_cr_mom"]) & np.isfinite(dm[score_col])
            if anti_spike > 0.0:
                m_mask &= (dm["max_jump_90"] < anti_spike)
            elig_mom_df = dm.loc[m_mask].sort_values(score_col, ascending=False)
            for r in elig_mom_df.itertuples(index=False):
                if r.symbol not in held_mom:
                    top_repl = float(getattr(r, score_col))
                    break

        for pos in mom_open:
            if pos["exit_next_open"] or pos["days_held"] < cfg["mom_min_hold_days"] or pos["cushion_stage"] > 0:
                continue
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            cur_sc = bar.get(score_col, np.nan) if bar is not None else np.nan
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

        # 4A. Queue ML 30d BUYs for next session Open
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
                state["pending_buys"].append({
                    "sleeve": SLEEVE_ML, "symbol": r.symbol, "sector": r.sector,
                    "alloc_cash": round(alloc, 2),
                })
                held_ml.add(r.symbol)
                sec_ml[r.sector] = sec_ml.get(r.sector, 0) + 1
                avail -= alloc
                ml_free -= 1

        # 4B. Queue Mom V4 BUYs for next session Open
        mom_stay = [p for p in mom_open if not p["exit_next_open"]]
        mom_exit = [p for p in mom_open if p["exit_next_open"]]
        mom_free = cfg["mom_max_positions"] - len(mom_stay)
        if mom_free > 0 and is_bull and breadth >= cfg["mom_breadth_min"] and elig_mom_df is not None:
            blocked = {p["symbol"] for p in mom_open}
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
                if float(getattr(r, score_col)) <= 0.0:
                    continue
                alloc = min(base_slot, avail)
                est_qty = int(alloc // (float(r.close) * (1.0 + 0.0012 + slip)))
                if est_qty <= 0:
                    continue
                state["pending_buys"].append({
                    "sleeve": SLEEVE_MOM, "symbol": r.symbol, "sector": r.sector,
                    "alloc_cash": round(alloc, 2),
                })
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
    rar_pct, r_cubed, r_sharpe = compute_robust_metrics(eq)
    _, pos_q = build_yearly_breakdown(eq_df)

    tr_df = pd.DataFrame(closed_trades)
    if not tr_df.empty:
        n_trades = int(len(tr_df))
        mom_tr = int((tr_df["sleeve"] == SLEEVE_MOM).sum())
        ml_tr = int((tr_df["sleeve"] == SLEEVE_ML).sum())
        wins = tr_df[tr_df["net_pnl"] > 0]
        losses = tr_df[tr_df["net_pnl"] <= 0]
        win_pct = round(float(len(wins) / n_trades * 100.0), 1)
        gw = float(wins["net_pnl"].sum())
        gl = abs(float(losses["net_pnl"].sum()))
        pf = round(gw / gl, 2) if gl > 0 else 0.0
        mom_sub = tr_df[tr_df["sleeve"] == SLEEVE_MOM]
        mgw = float(mom_sub.loc[mom_sub["net_pnl"] > 0, "net_pnl"].sum())
        mgl = abs(float(mom_sub.loc[mom_sub["net_pnl"] <= 0, "net_pnl"].sum()))
        mom_pf = round(mgw / mgl, 2) if mgl > 0 else 0.0
        ml_sub = tr_df[tr_df["sleeve"] == SLEEVE_ML]
        lgw = float(ml_sub.loc[ml_sub["net_pnl"] > 0, "net_pnl"].sum())
        lgl = abs(float(ml_sub.loc[ml_sub["net_pnl"] <= 0, "net_pnl"].sum()))
        ml_pf = round(lgw / lgl, 2) if lgl > 0 else 0.0
    else:
        n_trades, mom_tr, ml_tr, win_pct, pf, mom_pf, ml_pf = 0, 0, 0, 0.0, 0.0, 0.0, 0.0

    n_days = max(len(all_dates), 1)
    summary = {
        "variant": v["name"],
        "final_L": round(final_nav / 1e5, 2), "cagr": round(cagr, 2), "max_dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2), "calmar": round(calmar, 2),
        "rar_pct": rar_pct, "r_cubed": r_cubed, "r_sharpe": r_sharpe,
        "ho_cagr": ho_cagr, "ho_dd": ho_dd, "ho_calmar": ho_calmar,
        "pos_q": pos_q, "trades": n_trades, "mom_tr": mom_tr, "ml_tr": ml_tr,
        "win_pct": win_pct, "pf": pf, "mom_pf": mom_pf, "ml_pf": ml_pf,
        "mom_util": round(mom_util_sum / n_days * 100.0, 1),
        "ml_util": round(ml_util_sum / n_days * 100.0, 1),
    }
    return summary, tr_df, eq_df


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="V5.1 True Engine Ablation (Exact Step 4B-V5 vs V5.1).")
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
    print(f"Loading exact V5 market data ({len(v5_sig['symbol'].unique())} symbols, {len(all_dates)} sessions)...", flush=True)
    ohlc_map, leaders_by_date, breadth_map = load_market_data(sorted(v5_sig["symbol"].unique()), sector_map, set(all_dates))
    sig_by_date = {dt: g.sort_values("ev_score", ascending=False) for dt, g in v5_sig.groupby("date")}

    rows = []
    best_calmar = -999.0
    best_trades, best_eq, best_name = pd.DataFrame(), pd.DataFrame(), ""

    for v in VARIANTS:
        print(f"  Running {v['name']}...", flush=True)
        res, tr_df, eq_df = run_exact_v5_variant(
            v, base_cfg, all_dates, nifty_above_50, ohlc_map, leaders_by_date, breadth_map, sig_by_date,
            initial_capital=float(args.initial_capital),
        )
        rows.append(res)
        if res["calmar"] > best_calmar:
            best_calmar = res["calmar"]
            best_trades, best_eq, best_name = tr_df, eq_df, v["name"]

    out_df = pd.DataFrame(rows)
    base_row = out_df.loc[out_df["variant"] == "TRUE_BASE_V5"].iloc[0]
    out_df["cagr_vs_v5"] = (out_df["cagr"] - base_row["cagr"]).round(2)
    out_df["dd_vs_v5"] = (out_df["max_dd"] - base_row["max_dd"]).round(2)
    out_df["ho_vs_v5"] = (out_df["ho_cagr"] - base_row["ho_cagr"]).round(2)
    out_df = out_df.sort_values(["calmar", "cagr"], ascending=[False, False]).reset_index(drop=True)

    yearly_df, _ = build_yearly_breakdown(best_eq)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_SUMMARY, index=False)
    if not yearly_df.empty:
        yearly_df.to_csv(OUT_YEARLY, index=False)
    if not best_trades.empty:
        best_trades.to_csv(OUT_TRADES, index=False)
    if not best_eq.empty:
        best_eq.to_csv(OUT_EQUITY, index=False)

    print(f"\n=== V5.1 True Engine Ablation vs TRUE_BASE_V5 ({time.time() - t0:.1f}s) ===")
    print(out_df.to_string(index=False))
    print(f"\n=== Yearly Breakdown for Best-Calmar Variant: {best_name} ===")
    print(yearly_df.to_string(index=False))
    print(f"\nSaved -> {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
