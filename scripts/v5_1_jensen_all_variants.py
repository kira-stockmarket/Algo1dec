"""
V5.1 All-in-One Final Mega-Ablation (Jensen Blueprints + India VIX + Auto Stage-2 Combos + ML 2026 Audit)
Built directly on your exact locked Step 4B-V5 engine (V51_MOM_ANTISPIKE15 + CD_MOM_ALL_5D).

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/raw/`, `data/signals_v5/`, `data/portfolio_v5/`, `artifacts/v5/`.
  - Writes ONLY to `artifacts/v5_1_jensen/`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

V5_SIGNALS = Path("data/signals_v5/daily_signals_v5.parquet")
V5_CONFIG = Path("artifacts/v5/step3_config_v5.json")
RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")

OUT_DIR = Path("artifacts/v5_1_jensen")
OUT_SUMMARY = OUT_DIR / "v5_1_jensen_summary.csv"
OUT_YEARLY = OUT_DIR / "v5_1_jensen_best_yearly.csv"
OUT_ML_AUDIT = OUT_DIR / "ml_2026_signal_audit.csv"
OUT_ERRORS = OUT_DIR / "v5_1_jensen_errors.log"

SLEEVE_ML = "ML 30d"
SLEEVE_MOM = "Mom V4"
HOLDOUT_START = "2025-04-27"


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cols = {c.lower(): c for c in df.columns}
    if "date" in cols and cols["date"] != "date":
        df = df.rename(columns={cols["date"]: "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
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


def fetch_india_vix_map(bench_df: pd.DataFrame, start_date: str) -> dict[pd.Timestamp, dict]:
    """Optional India VIX loader. Returns empty dict cleanly if yfinance/network is unavailable."""
    try:
        import yfinance as yf
    except Exception:
        print("  [VIX] yfinance not installed; skipping Block V cleanly.", flush=True)
        return {}

    try:
        vix = yf.download("^INDIAVIX", start="2020-06-01", progress=False, auto_adjust=False, timeout=20)
        if vix is None or vix.empty:
            print("  [VIX] Empty download for ^INDIAVIX; skipping Block V cleanly.", flush=True)
            return {}
        if isinstance(vix.columns, pd.MultiIndex):
            vix.columns = vix.columns.get_level_values(0)
        vix = vix.reset_index()
        vix = normalize_dates(vix)
        close_col = next((c for c in vix.columns if c.lower() == "close"), None)
        if close_col is None:
            return {}
        vix = vix[["date", close_col]].rename(columns={close_col: "vix"}).dropna()
        vix = vix.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        vix["vix"] = vix["vix"].astype(float)
        vix["vix_sma20"] = vix["vix"].rolling(20, min_periods=10).mean()
        vix["vix_falling"] = vix["vix"] < vix["vix"].shift(1)
        vix["vix_spike_rollover"] = (vix["vix"] > 1.20 * vix["vix_sma20"]) & vix["vix_falling"]

        b = bench_df[["date", "close"]].drop_duplicates("date", keep="last").sort_values("date").copy()
        b["rv20"] = b["close"].astype(float).pct_change().rolling(20, min_periods=15).std() * np.sqrt(252.0) * 100.0
        merged = b[["date", "rv20"]].merge(vix, on="date", how="left")
        merged["vix"] = merged["vix"].ffill()
        merged["vix_spike_rollover"] = merged["vix_spike_rollover"].fillna(False)
        merged["vrp"] = merged["vix"] - merged["rv20"]
        merged = merged.loc[merged["date"] >= pd.Timestamp(start_date)]

        vix_map = {
            r.date: {
                "vix": float(r.vix) if np.isfinite(r.vix) else np.nan,
                "vix_spike_rollover": bool(r.vix_spike_rollover),
                "vrp": float(r.vrp) if np.isfinite(r.vrp) else 0.0,
            }
            for r in merged.itertuples(index=False)
            if np.isfinite(r.vix)
        }
        print(f"  [VIX] Loaded ^INDIAVIX for {len(vix_map)} sessions.", flush=True)
        return vix_map
    except Exception as exc:
        print(f"  [VIX] Download failed ({exc}); skipping Block V cleanly.", flush=True)
        return {}


def load_market_data(
    symbols: list[str],
    sector_map: dict[str, str],
    dates_needed: set[pd.Timestamp],
    bench_df: pd.DataFrame,
):
    """Loads OHLCV once and converts per-date candidates to fast Python tuples."""
    ohlc_map: dict[str, dict[pd.Timestamp, tuple]] = {}
    lead_chunks: list[pd.DataFrame] = []
    sec_chunks: list[pd.DataFrame] = []

    b_clean = bench_df[["date", "close"]].drop_duplicates("date", keep="last").sort_values("date").copy()
    bench_s = b_clean.set_index("date")["close"].astype(float)
    bench_ret3m = bench_s.pct_change(63)

    breadth_above: dict[pd.Timestamp, int] = {}
    breadth_total: dict[pd.Timestamp, int] = {}
    adv_cnt: dict[pd.Timestamp, int] = {}
    dec_cnt: dict[pd.Timestamp, int] = {}
    nh_cnt: dict[pd.Timestamp, int] = {}
    nl_cnt: dict[pd.Timestamp, int] = {}

    min_dt = min(dates_needed)
    skipped = 0

    for sym in symbols:
        p = RAW_STOCKS_DIR / f"{sym}.parquet"
        if not p.exists():
            continue
        try:
            df = pd.read_parquet(p)
        except Exception:
            skipped += 1
            continue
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

        df["sma20"] = c.rolling(20, min_periods=20).mean()
        df["sma50"] = c.rolling(50, min_periods=50).mean()
        df["sma200"] = c.rolling(200, min_periods=200).mean()
        df["low10"] = l.rolling(10, min_periods=10).min().shift(1)
        df["low25"] = l.rolling(25, min_periods=25).min().shift(1)
        df["low50"] = l.rolling(50, min_periods=50).min().shift(1)
        high252 = h.rolling(252, min_periods=200).max()
        low252 = l.rolling(252, min_periods=200).min()
        sessions = np.arange(1, len(df) + 1)

        ret_1d = c.pct_change()
        ret_3m, ret_6m = c.pct_change(63), c.pct_change(126)
        vol_6m = ret_1d.rolling(126, min_periods=100).std() * np.sqrt(252.0)

        df["ret_1d"] = ret_1d
        df["ret_3m"] = ret_3m
        df["ret_6m"] = ret_6m
        df["mom_score"] = (0.5 * ret_6m + 0.5 * ret_3m) / (vol_6m + 0.05)
        df["max_jump_90"] = ret_1d.abs().rolling(90, min_periods=20).max()
        df["ext_sma20"] = c / df["sma20"]
        df["pct_52w"] = np.where(high252 > 0, c / high252, 0.0)

        b_aligned = df["date"].map(bench_s)
        b_r3_aligned = df["date"].map(bench_ret3m)
        rs_line = c / b_aligned
        df["rs_ma20_up"] = (rs_line > rs_line.rolling(20, min_periods=15).mean()).fillna(False)
        df["rs_ma50_up"] = (rs_line > rs_line.rolling(50, min_periods=30).mean()).fillna(False)
        df["stock_rs_3m"] = (ret_3m - b_r3_aligned).fillna(0.0)

        if has_vol:
            vol = df["volume"].astype(float)
            vol_ma20 = vol.rolling(20, min_periods=10).mean()
            df["vol_ratio"] = np.where(vol_ma20 > 0, vol / vol_ma20, 1.0)
            df["max_vol_ratio_5"] = pd.Series(df["vol_ratio"]).rolling(5, min_periods=1).max()
            df["med_to_20_cr"] = (c * vol).rolling(20, min_periods=10).median() / 1e7
        else:
            df["vol_ratio"] = 1.0
            df["max_vol_ratio_5"] = 1.0
            df["med_to_20_cr"] = np.nan

        df["is_leader"] = (
            (sessions >= 250) & (c > df["sma50"]) & (c > df["sma200"]) & (c >= 0.80 * high252) & (ret_6m > 0.0)
        ).fillna(False)
        df["is_catchup70"] = (
            (sessions >= 250) & (c > df["sma50"]) & (c > df["sma200"]) & (c >= 0.70 * high252) & (ret_6m > 0.0)
        ).fillna(False)
        df["is_nh"] = (sessions >= 200) & (c >= 0.99 * high252)
        df["is_nl"] = (sessions >= 200) & (c <= 1.01 * low252)
        df["above_50"] = (c > df["sma50"]).fillna(False)

        sub = df.loc[df["date"] >= min_dt]
        if sub.empty:
            continue

        sec_name = sector_map.get(sym, "Unknown")
        sym_bars = {}
        for r in sub.itertuples(index=False):
            if not (np.isfinite(r.open) and r.open > 0 and np.isfinite(r.close) and r.close > 0):
                continue
            s50 = float(r.sma50) if np.isfinite(r.sma50) else np.nan
            sym_bars[r.date] = (
                float(r.open),
                float(r.high),
                float(r.low),
                float(r.close),
                s50,
                float(r.mom_score) if np.isfinite(r.mom_score) else np.nan,
                float(r.low10) if np.isfinite(r.low10) else np.nan,
                float(r.low25) if np.isfinite(r.low25) else np.nan,
                float(r.low50) if np.isfinite(r.low50) else np.nan,
                float(r.vol_ratio) if np.isfinite(r.vol_ratio) else 1.0,
                float(r.ret_1d) if np.isfinite(r.ret_1d) else 0.0,
            )
            if r.date in dates_needed:
                if np.isfinite(s50):
                    breadth_total[r.date] = breadth_total.get(r.date, 0) + 1
                    if float(r.close) > s50:
                        breadth_above[r.date] = breadth_above.get(r.date, 0) + 1
                if np.isfinite(r.ret_1d):
                    if r.ret_1d > 0:
                        adv_cnt[r.date] = adv_cnt.get(r.date, 0) + 1
                    elif r.ret_1d < 0:
                        dec_cnt[r.date] = dec_cnt.get(r.date, 0) + 1
                if r.is_nh:
                    nh_cnt[r.date] = nh_cnt.get(r.date, 0) + 1
                if r.is_nl:
                    nl_cnt[r.date] = nl_cnt.get(r.date, 0) + 1
        ohlc_map[sym] = sym_bars

        sec_sub = sub.loc[sub["date"].isin(dates_needed), ["date", "ret_3m", "ret_6m", "above_50"]].copy()
        if not sec_sub.empty:
            sec_sub["sector"] = sec_name
            sec_chunks.append(sec_sub)

        lead = sub.loc[
            sub["date"].isin(dates_needed) & sub["is_catchup70"] & np.isfinite(sub["mom_score"]),
            [
                "date", "close", "mom_score", "max_jump_90", "med_to_20_cr", "pct_52w",
                "is_leader", "rs_ma20_up", "rs_ma50_up", "stock_rs_3m", "vol_ratio", "max_vol_ratio_5", "ext_sma20",
            ],
        ].copy()
        if not lead.empty:
            lead["symbol"] = sym
            lead["sector"] = sec_name
            lead_chunks.append(lead)

    if skipped:
        print(f"  [Loader] Skipped {skipped} unreadable stock parquet files.", flush=True)

    sec_stats_by_date: dict[pd.Timestamp, dict[str, tuple[float, bool, float]]] = {}
    if sec_chunks:
        all_sec = pd.concat(sec_chunks, ignore_index=True)
        all_sec["sec_mom_raw"] = 0.5 * all_sec["ret_6m"] + 0.5 * all_sec["ret_3m"]
        sec_daily = all_sec.groupby(["date", "sector"], as_index=False).agg(
            sec_mom=("sec_mom_raw", "mean"),
            sec_ret3m=("ret_3m", "mean"),
            sec_breadth=("above_50", "mean"),
        )
        sec_daily["nifty_ret3m"] = sec_daily["date"].map(bench_ret3m)
        sec_daily["sec_rs_pos"] = (sec_daily["sec_ret3m"] > sec_daily["nifty_ret3m"]).fillna(False)
        sec_daily["sec_rank_pct"] = sec_daily.groupby("date")["sec_mom"].rank(pct=True).fillna(0.5)
        for dt, g in sec_daily.groupby("date"):
            sec_stats_by_date[dt] = {
                r.sector: (
                    float(r.sec_rank_pct),
                    bool(r.sec_rs_pos),
                    float(r.sec_breadth) if np.isfinite(r.sec_breadth) else 0.5,
                )
                for r in g.itertuples(index=False)
            }

    leaders_by_date: dict[pd.Timestamp, list[tuple]] = {}
    if lead_chunks:
        all_lead = pd.concat(lead_chunks, ignore_index=True)
        all_lead = all_lead[
            (all_lead["med_to_20_cr"].fillna(10.0) >= 10.0)
            & (all_lead["max_jump_90"].fillna(0.0) < 0.15)
        ]
        for dt, g in all_lead.groupby("date"):
            smap = sec_stats_by_date.get(dt, {})
            g = g.copy()
            g["sec_rank"] = g["sector"].map(lambda s: smap.get(s, (0.5, True, 0.5))[0])
            g["sec_rs_pos"] = g["sector"].map(lambda s: smap.get(s, (0.5, True, 0.5))[1])
            g["sec_breadth"] = g["sector"].map(lambda s: smap.get(s, (0.5, True, 0.5))[2])
            ms = g["mom_score"]
            rs = g["stock_rs_3m"].fillna(0.0)
            z_ms = (ms - ms.mean()) / (ms.std() + 1e-6)
            z_rs = (rs - rs.mean()) / (rs.std() + 1e-6)
            g["blend_rs"] = 0.5 * z_ms + 0.5 * z_rs
            g["boost_mild"] = ms * (0.80 + 0.40 * g["sec_rank"])
            g["boost_strong"] = ms * (0.60 + 0.80 * g["sec_rank"])
            g = g.sort_values("mom_score", ascending=False)
            leaders_by_date[dt] = [
                (
                    r.symbol,
                    r.sector,
                    float(r.close),
                    float(r.mom_score),
                    bool(r.is_leader),
                    float(r.pct_52w),
                    float(r.sec_rank),
                    bool(r.sec_rs_pos),
                    float(r.sec_breadth),
                    bool(r.rs_ma20_up),
                    bool(r.rs_ma50_up),
                    float(r.vol_ratio),
                    float(r.max_vol_ratio_5),
                    float(r.ext_sma20) if np.isfinite(r.ext_sma20) else 1.0,
                    float(r.boost_mild),
                    float(r.boost_strong),
                    float(r.blend_rs),
                )
                for r in g.itertuples(index=False)
            ]

    sorted_dts = sorted(dates_needed)
    mkt_df = pd.DataFrame({"date": sorted_dts})
    mkt_df["breadth"] = [
        (breadth_above.get(dt, 0) / breadth_total[dt]) if breadth_total.get(dt, 0) > 0 else 0.50
        for dt in sorted_dts
    ]
    mkt_df["adv"] = [adv_cnt.get(dt, 0) for dt in sorted_dts]
    mkt_df["dec"] = [dec_cnt.get(dt, 0) for dt in sorted_dts]
    mkt_df["nh"] = [nh_cnt.get(dt, 0) for dt in sorted_dts]
    mkt_df["nl"] = [nl_cnt.get(dt, 0) for dt in sorted_dts]

    ad_diff_10 = (mkt_df["adv"] - mkt_df["dec"]).rolling(10, min_periods=5).sum()
    ad_tot_10 = (mkt_df["adv"] + mkt_df["dec"]).rolling(10, min_periods=5).sum()
    mkt_df["ad_10d"] = np.where(ad_tot_10 > 0, ad_diff_10 / ad_tot_10, 0.0)
    mkt_df["ad_10d_rising"] = mkt_df["ad_10d"] > mkt_df["ad_10d"].shift(1)

    mkt_df["ad_thrust_strict"] = (
        (mkt_df["ad_10d"].rolling(15, min_periods=5).min() < -0.25)
        & (mkt_df["ad_10d"] > 0.0)
        & mkt_df["ad_10d_rising"]
    )
    mkt_df["ad_thrust_mild"] = (
        (mkt_df["ad_10d"].rolling(15, min_periods=5).min() < -0.20)
        & (mkt_df["ad_10d"] > -0.05)
        & mkt_df["ad_10d_rising"]
    )
    mkt_df["ad_washout_20"] = mkt_df["ad_10d"].rolling(10, min_periods=5).min() < -0.20
    mkt_df["ad_washout_25"] = mkt_df["ad_10d"].rolling(10, min_periods=5).min() < -0.25
    mkt_df["nh_gt_nl"] = mkt_df["nh"].rolling(5, min_periods=1).mean() > mkt_df["nl"].rolling(5, min_periods=1).mean()

    mkt_map = {
        r.date: {
            "breadth": float(r.breadth),
            "ad_10d": float(r.ad_10d),
            "ad_thrust_strict": bool(r.ad_thrust_strict),
            "ad_thrust_mild": bool(r.ad_thrust_mild),
            "ad_washout_20": bool(r.ad_washout_20),
            "ad_washout_25": bool(r.ad_washout_25),
            "nh_gt_nl": bool(r.nh_gt_nl),
        }
        for r in mkt_df.itertuples(index=False)
    }
    return ohlc_map, leaders_by_date, sec_stats_by_date, mkt_map


def prebuild_ml_signals(v5_sig: pd.DataFrame, min_to_ml: float) -> dict[pd.Timestamp, list[tuple]]:
    sub = v5_sig[
        (v5_sig["ev_score"] > 0.0)
        & (v5_sig["med_to_20_cr"].fillna(0.0) >= min_to_ml)
        & (v5_sig["p_hit"] >= 0.15)
    ].copy()
    sig_by_date: dict[pd.Timestamp, list[tuple]] = {}
    for dt, g in sub.groupby("date"):
        g = g.sort_values("ev_score", ascending=False)
        sig_by_date[dt] = [
            (r.symbol, r.sector, float(r.ref_close), float(r.p_hit), float(r.pred_mae))
            for r in g.itertuples(index=False)
        ]
    return sig_by_date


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


def execute_guardrail(state: dict, closed_trades: list[tuple], ohlc_map: dict, dt: pd.Timestamp, dt_str: str, slip: float, dp_charge: float) -> None:
    def sleeve_eq(slv: str) -> float:
        inv = 0.0
        for p in state["open_positions"]:
            if p["sleeve"] == slv:
                b = ohlc_map.get(p["symbol"], {}).get(dt)
                inv += p["qty"] * (b[0] if b is not None else p["last_close"])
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
            v = p["qty"] * b[0]
            vals.append((p, b[0], v))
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
                closed_trades.append((over_slv, p["symbol"], dt_str, round(net_pnl, 2)))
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


DEFAULT_PARAMS = {
    "sec_min_pct": 0.0,
    "sec_rs_pos": False,
    "sec_min_breadth": 0.0,
    "sec_weak_exit": 0.0,
    "mom_rank_mode": "mom",
    "mom_max_per_sector": 2,
    "stock_rs_mode": None,
    "catchup_mode": None,
    "ml_sec_min_pct": 0.0,
    "ml_sec_rs_pos": False,
    "ad10_thrust_mode": None,
    "nh_gt_nl_gate": False,
    "nh_nl_or_bull": False,
    "ad10_ob_pause": 9.9,
    "ml_washout_mode": None,
    "dormant_days": 0,
    "dormant_min_ret": 0.05,
    "vol3x_climax_ret": 0.0,
    "vol_breakout_min": 0.0,
    "cush1_pct": 0.20,
    "cush2_pct": 0.50,
    "no_chase_sma20": 0.0,
    "vix_mom_pause": 0.0,
    "vix_mom_half": 0.0,
    "vix_spike_ml18": False,
    "vrp_neg_pause": False,
}


def make_variant(name: str, block: str, **overrides) -> dict:
    v = dict(DEFAULT_PARAMS)
    v["name"] = name
    v["block"] = block
    v["_overrides"] = dict(overrides)
    v.update(overrides)
    return v


def build_stage1_variants(has_vix: bool) -> list[dict]:
    variants = [
        make_variant("00_BASE_V51_CD5", "BASE"),
        # Block A: Sector / Group Relative Strength (13)
        make_variant("A01_SEC_TOP60",        "A", sec_min_pct=0.40),
        make_variant("A02_SEC_TOP50",        "A", sec_min_pct=0.50),
        make_variant("A03_SEC_TOP40",        "A", sec_min_pct=0.60),
        make_variant("A04_SEC_TOP30",        "A", sec_min_pct=0.70),
        make_variant("A05_SEC_TOP20",        "A", sec_min_pct=0.80),
        make_variant("A06_SEC_RS_POS",       "A", sec_rs_pos=True),
        make_variant("A07_SEC_BREADTH50",    "A", sec_min_breadth=0.50),
        make_variant("A08_SEC_BREADTH60",    "A", sec_min_breadth=0.60),
        make_variant("A09_SEC_BOOST_MILD",   "A", mom_rank_mode="boost_mild"),
        make_variant("A10_SEC_BOOST_STRONG", "A", mom_rank_mode="boost_strong"),
        make_variant("A11_SEC_TOP40_CAP3",   "A", sec_min_pct=0.60, mom_max_per_sector=3),
        make_variant("A12_SEC_WEAK_EXIT30",  "A", sec_weak_exit=0.30),
        make_variant("A13_SEC_WEAK_EXIT20",  "A", sec_weak_exit=0.20),
        # Block B: Individual RS, Catch-Up & ML Sector (8)
        make_variant("B01_STOCK_RS_MA20",    "B", stock_rs_mode="ma20"),
        make_variant("B02_STOCK_RS_MA50",    "B", stock_rs_mode="ma50"),
        make_variant("B03_RS_RANK_BLEND",    "B", mom_rank_mode="rs_blend"),
        make_variant("B04_CATCHUP75_TOP40",  "B", catchup_mode="c75_t40"),
        make_variant("B05_CATCHUP70_TOP30",  "B", catchup_mode="c70_t30"),
        make_variant("B06_ML_SEC_TOP70",     "B", ml_sec_min_pct=0.30),
        make_variant("B07_ML_SEC_TOP50",     "B", ml_sec_min_pct=0.50),
        make_variant("B08_ML_SEC_RS_POS",    "B", ml_sec_rs_pos=True),
        # Block C: 10d A/D & NH/NL Breadth (8)
        make_variant("C01_AD10_THRUST_STR",  "C", ad10_thrust_mode="strict"),
        make_variant("C02_AD10_THRUST_MILD", "C", ad10_thrust_mode="mild"),
        make_variant("C03_NH_GT_NL_GATE",    "C", nh_gt_nl_gate=True),
        make_variant("C04_NH_NL_OR_BULL",    "C", nh_nl_or_bull=True),
        make_variant("C05_AD10_OB35_PAUSE",  "C", ad10_ob_pause=0.35),
        make_variant("C06_AD10_OB45_PAUSE",  "C", ad10_ob_pause=0.45),
        make_variant("C07_ML_WASHOUT_P18",   "C", ml_washout_mode="w20_p18"),
        make_variant("C08_ML_WASHOUT_P17",   "C", ml_washout_mode="w25_p17"),
        # Block D: Dormant, Volume Climax, Vol Entry, Cushions & No-Chase (12)
        make_variant("D01_DORMANT_45D_5P",   "D", dormant_days=45, dormant_min_ret=0.05),
        make_variant("D02_DORMANT_60D_5P",   "D", dormant_days=60, dormant_min_ret=0.05),
        make_variant("D03_DORMANT_90D_5P",   "D", dormant_days=90, dormant_min_ret=0.05),
        make_variant("D04_DORMANT_60D_0P",   "D", dormant_days=60, dormant_min_ret=0.00),
        make_variant("D05_VOL3X_CLIMAX_30P", "D", vol3x_climax_ret=0.30),
        make_variant("D06_VOL3X_CLIMAX_50P", "D", vol3x_climax_ret=0.50),
        make_variant("D07_VOL_ENT_12X",      "D", vol_breakout_min=1.2),
        make_variant("D08_VOL_ENT_15X",      "D", vol_breakout_min=1.5),
        make_variant("D09_CUSHION_25_50",    "D", cush1_pct=0.25, cush2_pct=0.50),
        make_variant("D10_CUSHION_15_40",    "D", cush1_pct=0.15, cush2_pct=0.40),
        make_variant("D11_NO_CHASE_15P",     "D", no_chase_sma20=1.15),
        make_variant("D12_NO_CHASE_20P",     "D", no_chase_sma20=1.20),
    ]
    if has_vix:
        variants.extend([
            make_variant("V01_VIX_MOM_PAUSE22", "V", vix_mom_pause=22.0),
            make_variant("V02_VIX_MOM_PAUSE25", "V", vix_mom_pause=25.0),
            make_variant("V03_VIX_MOM_HALF22",  "V", vix_mom_half=22.0),
            make_variant("V04_VIX_SPIKE_ML18",  "V", vix_spike_ml18=True),
            make_variant("V05_VRP_NEG_PAUSE",   "V", vrp_neg_pause=True),
        ])
    return variants


def run_variant(
    v: dict,
    base_cfg: dict,
    all_dates: list[pd.Timestamp],
    nifty_above_50: set[pd.Timestamp],
    ohlc_map: dict,
    leaders_by_date: dict[pd.Timestamp, list[tuple]],
    sec_stats_by_date: dict[pd.Timestamp, dict[str, tuple[float, bool, float]]],
    mkt_map: dict[pd.Timestamp, dict],
    vix_map: dict[pd.Timestamp, dict],
    sig_by_date: dict[pd.Timestamp, list[tuple]],
    initial_capital: float,
) -> tuple[dict, pd.DataFrame]:
    cfg = dict(base_cfg)
    mom_max_per_sec = int(v["mom_max_per_sector"])
    cush1_pct = float(v["cush1_pct"])
    cush2_pct = float(v["cush2_pct"])

    sec_min_pct = float(v["sec_min_pct"])
    sec_rs_pos = bool(v["sec_rs_pos"])
    sec_min_breadth = float(v["sec_min_breadth"])
    sec_weak_exit = float(v["sec_weak_exit"])
    rank_mode = v["mom_rank_mode"]
    stock_rs_mode = v["stock_rs_mode"]
    catchup_mode = v["catchup_mode"]
    ml_sec_min_pct = float(v["ml_sec_min_pct"])
    ml_sec_rs_pos = bool(v["ml_sec_rs_pos"])
    ad10_thrust_mode = v["ad10_thrust_mode"]
    nh_gt_nl_gate = bool(v["nh_gt_nl_gate"])
    nh_nl_or_bull = bool(v["nh_nl_or_bull"])
    ad10_ob_pause = float(v["ad10_ob_pause"])
    ml_washout_mode = v["ml_washout_mode"]
    dormant_days = int(v["dormant_days"])
    dormant_min_ret = float(v["dormant_min_ret"])
    vol3x_climax_ret = float(v["vol3x_climax_ret"])
    vol_breakout_min = float(v["vol_breakout_min"])
    no_chase_sma20 = float(v["no_chase_sma20"])
    vix_mom_pause = float(v["vix_mom_pause"])
    vix_mom_half = float(v["vix_mom_half"])
    vix_spike_ml18 = bool(v["vix_spike_ml18"])
    vrp_neg_pause = bool(v["vrp_neg_pause"])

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
    ml_max_pos = cfg["ml_max_positions"]
    ml_max_sec = cfg["ml_max_per_sector"]
    mom_max_pos = cfg["mom_max_positions"]
    mom_cd_sess = cfg["mom_cooldown_sessions"]
    mom_min_hold = cfg["mom_min_hold_days"]
    mom_sf_ratio = cfg["mom_score_fade_ratio"]
    mom_breadth_min = cfg["mom_breadth_min"]
    sma50_exit_days = cfg["sma50_exit_days"]
    sma50_buf = 1.0 - cfg["sma50_exit_buffer_pct"]
    horizon_sess = cfg["horizon_sessions"]
    prob_thr_base = cfg["prob_threshold"]
    max_mae_base = cfg["max_mae_limit"]
    dd_brake_mae = cfg["dd_brake_mae"]
    dd_brake_thr = cfg["dd_brake_thresh"]
    stop_ml = cfg["stop_pct_ml"]
    stop_mom = cfg["stop_pct_mom"]
    tgt_ml = cfg["target_pct"]
    mom_cap_ratio = cfg["mom_pos_cap"]
    mom_cap_db = cfg["mom_pos_cap_deadband"]
    buy_mult = 1.0 + 0.0012 + slip

    eq_rows: list[tuple[pd.Timestamp, float]] = []
    closed_trades: list[tuple[str, str, str, float]] = []
    ml_util_sum, mom_util_sum = 0.0, 0.0

    for dt in all_dates:
        dt_str = str(dt.date())
        is_bull = dt in nifty_above_50
        mkt = mkt_map[dt]
        breadth = mkt["breadth"]
        smap = sec_stats_by_date.get(dt, {})
        vx = vix_map.get(dt)

        if state["mom_cooldown"]:
            state["mom_cooldown"] = {s: r - 1 for s, r in state["mom_cooldown"].items() if r > 1}

        if state["last_processed_date"] is not None:
            state["liq_nav"] *= (1.0 + daily_liq_r)

        # 1A. Pending SELLs & 20% Cap Trims at Open
        rem_open = []
        for pos in state["open_positions"]:
            if not pos["exit_next_open"] and pos["pending_trim_qty"] <= 0:
                rem_open.append(pos)
                continue
            slv = pos["sleeve"]
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            if bar is None:
                rem_open.append(pos)
                continue
            open_px = bar[0]
            if pos["exit_next_open"]:
                if slv == SLEEVE_MOM and mom_cd_sess > 0:
                    state["mom_cooldown"][pos["symbol"]] = mom_cd_sess
                pos["days_held"] += 1
                sq = pos["qty"]
                sn = sq * open_px
                sc = calc_eq_sell_cost(sn, slip, dp_charge)
                state["cash"][slv] += sn - sc
                cb = sq * pos["entry_px"] + pos["buy_cost"]
                closed_trades.append((slv, pos["symbol"], dt_str, round((sn - sc) - cb, 2)))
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
                    closed_trades.append((slv, pos["symbol"], dt_str, round((sn - sc) - cb, 2)))
                rem_open.append(pos)
        state["open_positions"] = rem_open

        # 1A-bis. Guardrail 65 -> 60
        if state["last_processed_date"] is not None:
            execute_guardrail(state, closed_trades, ohlc_map, dt, dt_str, slip, dp_charge)

        # 1B. Execute pending BUYs at Open
        for order in state["pending_buys"]:
            slv = order[0]
            sym = order[1]
            bar = ohlc_map.get(sym, {}).get(dt)
            if bar is None:
                continue
            open_px = bar[0]
            avail_tot = state["cash"][slv] + liq_val(state, slv)
            alloc = min(order[3], avail_tot * 0.995)
            qty = int(alloc // (open_px * buy_mult))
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
            stop_p = stop_ml if slv == SLEEVE_ML else stop_mom
            tgt_px = round(open_px * (1.0 + tgt_ml), 4) if slv == SLEEVE_ML else None
            state["open_positions"].append({
                "sleeve": slv, "symbol": sym, "sector": order[2],
                "entry_date": dt_str, "entry_px": round(open_px, 4), "qty": qty, "buy_cost": round(bc, 4),
                "stop_px": round(open_px * (1.0 - stop_p), 4), "target_px": tgt_px,
                "days_held": 0, "last_close": round(open_px, 4), "cushion_stage": 0,
                "below_sma50_streak": 0, "climax_armed": False,
                "exit_next_open": False, "pending_trim_qty": 0,
            })
        state["pending_buys"] = []

        # 1C. Sweep excess idle cash into LIQUIDCASE
        if state["last_processed_date"] is not None:
            for slv, mslots in ((SLEEVE_ML, ml_max_pos), (SLEEVE_MOM, mom_max_pos)):
                inv_o = 0.0
                for p in state["open_positions"]:
                    if p["sleeve"] == slv:
                        b = ohlc_map.get(p["symbol"], {}).get(dt)
                        inv_o += p["qty"] * (b[0] if b is not None else p["last_close"])
                sweep_liquid_cash(state, slv, state["cash"][slv] + liq_val(state, slv) + inv_o, mslots)

        # 2. Intraday Stops, ML Targets/Horizon & Mom V4 EOD Exits
        still_open = []
        for pos in state["open_positions"]:
            slv = pos["sleeve"]
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            if bar is None:
                still_open.append(pos)
                continue
            o, h, l, c, s50, _, low10, low25, low50, vol_r, ret1d = bar
            pos["days_held"] += 1
            pos["last_close"] = round(c, 4)

            exit_px = None
            tpx = pos["target_px"]
            spx = pos["stop_px"]
            if pos["days_held"] == 1:
                if l <= spx:
                    exit_px = spx
                elif tpx is not None and h >= tpx:
                    exit_px = tpx
            else:
                if o <= spx:
                    exit_px = o
                elif tpx is not None and o >= tpx:
                    exit_px = o
                elif l <= spx:
                    exit_px = spx
                elif tpx is not None and h >= tpx:
                    exit_px = tpx

            if exit_px is None and slv == SLEEVE_ML and pos["days_held"] >= horizon_sess:
                exit_px = c

            if exit_px is not None:
                if slv == SLEEVE_MOM and mom_cd_sess > 0:
                    state["mom_cooldown"][pos["symbol"]] = mom_cd_sess
                sn = pos["qty"] * exit_px
                sc = calc_eq_sell_cost(sn, slip, dp_charge)
                state["cash"][slv] += sn - sc
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                closed_trades.append((slv, pos["symbol"], dt_str, round((sn - sc) - cb, 2)))
                continue

            if slv == SLEEVE_MOM:
                est_sn = pos["qty"] * c
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_r = (est_sn - calc_eq_sell_cost(est_sn, slip, dp_charge) - cb) / cb if cb > 0 else 0.0
                if pos["cushion_stage"] == 0 and net_r >= cush1_pct:
                    pos["cushion_stage"], pos["below_sma50_streak"] = 1, 0
                if pos["cushion_stage"] == 1 and net_r >= cush2_pct:
                    pos["cushion_stage"], pos["below_sma50_streak"] = 2, 0

                if vol3x_climax_ret > 0.0 and net_r >= vol3x_climax_ret and vol_r >= 3.0 and (c < o or ret1d < 0.0):
                    pos["climax_armed"] = True

                stg = pos["cushion_stage"]
                if vol3x_climax_ret > 0.0 and pos["climax_armed"] and np.isfinite(low10) and c < low10:
                    pos["exit_next_open"] = True
                elif stg == 0 and dormant_days > 0 and pos["days_held"] >= dormant_days and net_r < dormant_min_ret:
                    pos["exit_next_open"] = True
                elif stg == 0 and sec_weak_exit > 0.0 and smap.get(pos["sector"], (0.5, True, 0.5))[0] < sec_weak_exit:
                    pos["exit_next_open"] = True
                elif stg == 0 and np.isfinite(s50):
                    if c < s50:
                        pos["below_sma50_streak"] += 1
                        if pos["below_sma50_streak"] >= sma50_exit_days or c <= s50 * sma50_buf:
                            pos["exit_next_open"] = True
                    else:
                        pos["below_sma50_streak"] = 0
                elif stg == 1 and np.isfinite(low25) and c < low25:
                    pos["exit_next_open"] = True
                elif stg == 2 and np.isfinite(low50) and c < low50:
                    pos["exit_next_open"] = True
            still_open.append(pos)
        state["open_positions"] = still_open

        mom_cooled = set(state["mom_cooldown"].keys())

        # 2B. ScoreFade 45% + Filter Eligible Mom Leaders
        mom_open = [p for p in state["open_positions"] if p["sleeve"] == SLEEVE_MOM]
        held_mom = {p["symbol"] for p in mom_open} | mom_cooled
        top_repl = 0.0
        elig_mom: list[tuple] = []
        raw_cands = leaders_by_date.get(dt)
        if raw_cands:
            for r in raw_cands:
                if top_repl == 0.0 and r[4] and (r[0] not in held_mom):
                    top_repl = r[3]
                if catchup_mode is None:
                    if not r[4]:
                        continue
                elif catchup_mode == "c75_t40":
                    if not (r[4] or (r[5] >= 0.75 and r[6] >= 0.60 and r[11] >= 1.5)):
                        continue
                else:
                    if not (r[4] or (r[5] >= 0.70 and r[6] >= 0.70 and r[11] >= 2.0)):
                        continue
                if sec_min_pct > 0.0 and r[6] < sec_min_pct:
                    continue
                if sec_rs_pos and not r[7]:
                    continue
                if sec_min_breadth > 0.0 and r[8] < sec_min_breadth:
                    continue
                if stock_rs_mode == "ma20" and not r[9]:
                    continue
                if stock_rs_mode == "ma50" and not r[10]:
                    continue
                if vol_breakout_min > 0.0 and r[12] < vol_breakout_min:
                    continue
                if no_chase_sma20 > 0.0 and r[13] > no_chase_sma20:
                    continue
                elig_mom.append(r)

            if rank_mode == "boost_mild" and elig_mom:
                elig_mom.sort(key=lambda x: x[14], reverse=True)
            elif rank_mode == "boost_strong" and elig_mom:
                elig_mom.sort(key=lambda x: x[15], reverse=True)
            elif rank_mode == "rs_blend" and elig_mom:
                elig_mom.sort(key=lambda x: x[16], reverse=True)

        for pos in mom_open:
            if pos["exit_next_open"] or pos["days_held"] < mom_min_hold or pos["cushion_stage"] > 0:
                continue
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            cur_sc = bar[5] if bar is not None else np.nan
            if (not np.isfinite(cur_sc)) or cur_sc <= 0.0 or (top_repl > 0.0 and cur_sc < mom_sf_ratio * top_repl):
                pos["exit_next_open"] = True

        # 3. EOD NAV, DD Brake & 20% Single-Stock Cap
        ml_open = [p for p in state["open_positions"] if p["sleeve"] == SLEEVE_ML]
        inv_ml = sum(p["qty"] * p["last_close"] for p in ml_open)
        inv_mom = sum(p["qty"] * p["last_close"] for p in mom_open)
        liq_ml, liq_mom = liq_val(state, SLEEVE_ML), liq_val(state, SLEEVE_MOM)
        nav_ml = state["cash"][SLEEVE_ML] + liq_ml + inv_ml
        nav_mom = state["cash"][SLEEVE_MOM] + liq_mom + inv_mom
        nav = nav_ml + nav_mom

        if nav > state["peak_nav"]:
            state["peak_nav"] = nav
        cur_dd = (nav / state["peak_nav"]) - 1.0 if state["peak_nav"] > 0 else 0.0
        state["dd_brake_active"] = (cur_dd <= dd_brake_thr)

        if nav_mom > 0:
            cap_rs = mom_cap_ratio * nav_mom
            cap_trig = cap_rs * mom_cap_db
            for pos in mom_open:
                if not pos["exit_next_open"] and pos["last_close"] > 0 and (pos["qty"] * pos["last_close"]) > cap_trig:
                    tq = int((pos["qty"] * pos["last_close"] - cap_rs) // pos["last_close"])
                    if 0 < tq < pos["qty"]:
                        pos["pending_trim_qty"] = tq

        # 4A. Queue ML 30d BUYs
        ml_free = ml_max_pos - len(ml_open)
        if ml_free > 0:
            sigs = sig_by_date.get(dt)
            if sigs:
                mae_lim = dd_brake_mae if state["dd_brake_active"] else max_mae_base
                p_thr = prob_thr_base
                if ml_washout_mode == "w20_p18" and mkt["ad_washout_20"]:
                    p_thr = 0.18
                elif ml_washout_mode == "w25_p17" and mkt["ad_washout_25"]:
                    p_thr = 0.17
                if vix_spike_ml18 and vx is not None and vx["vix_spike_rollover"]:
                    p_thr = min(p_thr, 0.18)

                held_ml = {p["symbol"] for p in ml_open}
                sec_ml: dict[str, int] = {}
                for p in ml_open:
                    sec_ml[p["sector"]] = sec_ml.get(p["sector"], 0) + 1
                base_slot = nav_ml / ml_max_pos
                min_avail = base_slot * 0.25
                avail = state["cash"][SLEEVE_ML] + liq_ml

                for r in sigs:
                    if ml_free <= 0 or avail < min_avail:
                        break
                    if r[3] < p_thr or r[4] < mae_lim:
                        continue
                    if r[0] in held_ml or sec_ml.get(r[1], 0) >= ml_max_sec:
                        continue
                    if ml_sec_min_pct > 0.0 and smap.get(r[1], (0.5, True, 0.5))[0] < ml_sec_min_pct:
                        continue
                    if ml_sec_rs_pos and not smap.get(r[1], (0.5, True, 0.5))[1]:
                        continue
                    alloc = base_slot if base_slot < avail else avail
                    if int(alloc // (r[2] * buy_mult)) <= 0:
                        continue
                    state["pending_buys"].append((SLEEVE_ML, r[0], r[1], round(alloc, 2)))
                    held_ml.add(r[0])
                    sec_ml[r[1]] = sec_ml.get(r[1], 0) + 1
                    avail -= alloc
                    ml_free -= 1

        # 4B. Queue Mom V4 BUYs
        mom_stay = [p for p in mom_open if not p["exit_next_open"]]
        mom_exit = [p for p in mom_open if p["exit_next_open"]]
        mom_free = mom_max_pos - len(mom_stay)

        regime_ok = is_bull and (breadth >= mom_breadth_min)
        if ad10_thrust_mode == "strict" and mkt["ad_thrust_strict"] and (breadth >= mom_breadth_min):
            regime_ok = True
        elif ad10_thrust_mode == "mild" and mkt["ad_thrust_mild"] and (breadth >= mom_breadth_min):
            regime_ok = True
        if nh_nl_or_bull and mkt["nh_gt_nl"] and (breadth >= 0.40):
            regime_ok = True
        if nh_gt_nl_gate and not mkt["nh_gt_nl"]:
            regime_ok = False
        if mkt["ad_10d"] > ad10_ob_pause:
            regime_ok = False
        if vix_mom_pause > 0.0 and vx is not None and vx["vix"] > vix_mom_pause:
            regime_ok = False
        if vrp_neg_pause and vx is not None and vx["vrp"] < 0.0:
            regime_ok = False

        if mom_free > 0 and regime_ok and elig_mom:
            blocked = {p["symbol"] for p in mom_open} | mom_cooled
            sec_m: dict[str, int] = {}
            for p in mom_stay:
                sec_m[p["sector"]] = sec_m.get(p["sector"], 0) + 1
            est_proc = 0.0
            for p in mom_exit:
                g_v = p["qty"] * p["last_close"]
                est_proc += max(0.0, g_v - calc_eq_sell_cost(g_v, slip, dp_charge))
            for p in mom_stay:
                if p["pending_trim_qty"] > 0:
                    g_v = p["pending_trim_qty"] * p["last_close"]
                    est_proc += max(0.0, g_v - calc_eq_sell_cost(g_v, slip, dp_charge))

            slot_scale = 0.5 if (vix_mom_half > 0.0 and vx is not None and vx["vix"] > vix_mom_half) else 1.0
            base_slot = (nav_mom / mom_max_pos) * slot_scale
            min_avail = (nav_mom / mom_max_pos) * 0.25
            avail = state["cash"][SLEEVE_MOM] + liq_mom + est_proc

            for r in elig_mom:
                if mom_free <= 0 or avail < min_avail:
                    break
                if r[0] in blocked or sec_m.get(r[1], 0) >= mom_max_per_sec:
                    continue
                if r[3] <= 0.0:
                    continue
                alloc = base_slot if base_slot < avail else avail
                if int(alloc // (r[2] * buy_mult)) <= 0:
                    continue
                state["pending_buys"].append((SLEEVE_MOM, r[0], r[1], round(alloc, 2)))
                blocked.add(r[0])
                sec_m[r[1]] = sec_m.get(r[1], 0) + 1
                avail -= alloc
                mom_free -= 1

        ml_util_sum += len(ml_open) / ml_max_pos
        mom_util_sum += len(mom_open) / mom_max_pos
        eq_rows.append((dt, round(nav, 2)))
        state["last_processed_date"] = dt_str

    eq_df = pd.DataFrame(eq_rows, columns=["date", "nav"])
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

    def pf_calc(sub_df: pd.DataFrame) -> float:
        if sub_df.empty:
            return 0.0
        gl = abs(float(sub_df.loc[sub_df["net_pnl"] <= 0, "net_pnl"].sum()))
        return round(float(sub_df.loc[sub_df["net_pnl"] > 0, "net_pnl"].sum()) / gl, 2) if gl > 0 else 0.0

    tr_df = pd.DataFrame(closed_trades, columns=["sleeve", "symbol", "exit_date", "net_pnl"])
    if not tr_df.empty:
        n_trades = int(len(tr_df))
        mom_tr = int((tr_df["sleeve"] == SLEEVE_MOM).sum())
        ml_tr = int((tr_df["sleeve"] == SLEEVE_ML).sum())
        win_pct = round(float((tr_df["net_pnl"] > 0).mean() * 100.0), 1)
        pf = pf_calc(tr_df)
        mom_pf = pf_calc(tr_df[tr_df["sleeve"] == SLEEVE_MOM])
        ml_pf = pf_calc(tr_df[tr_df["sleeve"] == SLEEVE_ML])
        ex_c = tr_df[tr_df["symbol"] != "CUPID"]
        ex_c_pnl_L = round(float(ex_c["net_pnl"].sum()) / 1e5, 2)
        ex_c_pf = pf_calc(ex_c)
        ho_ex_c = ex_c[ex_c["exit_date"] >= HOLDOUT_START]
        ho_ex_c_pnl_L = round(float(ho_ex_c["net_pnl"].sum()) / 1e5, 2)
        ho_ex_c_pf = pf_calc(ho_ex_c)
    else:
        n_trades, mom_tr, ml_tr, win_pct, pf, mom_pf, ml_pf = 0, 0, 0, 0.0, 0.0, 0.0, 0.0
        ex_c_pnl_L, ex_c_pf, ho_ex_c_pnl_L, ho_ex_c_pf = 0.0, 0.0, 0.0, 0.0

    n_days = max(len(all_dates), 1)
    summary = {
        "stage": v.get("stage", "S1"),
        "block": v["block"],
        "variant": v["name"],
        "final_L": round(final_nav / 1e5, 2), "cagr": round(cagr, 2), "max_dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2), "calmar": round(calmar, 2),
        "ho_cagr": ho_cagr, "ho_dd": ho_dd, "ho_calmar": ho_calmar,
        "pos_q": pos_q, "trades": n_trades, "mom_tr": mom_tr, "ml_tr": ml_tr,
        "win_pct": win_pct, "pf": pf, "mom_pf": mom_pf, "ml_pf": ml_pf,
        "ex_cupid_L": ex_c_pnl_L, "ex_cupid_pf": ex_c_pf,
        "ho_ex_cupid_L": ho_ex_c_pnl_L, "ho_ex_cupid_pf": ho_ex_c_pf,
        "mom_util": round(mom_util_sum / n_days * 100.0, 1),
        "ml_util": round(ml_util_sum / n_days * 100.0, 1),
        "neg_quarters": neg_q_str,
        "params": "; ".join(f"{k}={val}" for k, val in sorted(v.get("_overrides", {}).items())) or "baseline",
    }
    return summary, eq_df


def build_stage2_auto_combos(s1_rows: list[dict], s1_vmap: dict[str, dict]) -> list[dict]:
    """Automatically builds orthogonal Stage-2 combos from the top Stage-1 winner of each block."""
    df = pd.DataFrame(s1_rows)
    base = df.loc[df["variant"] == "00_BASE_V51_CD5"].iloc[0]

    block_winners: dict[str, dict] = {}
    for blk in ("A", "B", "C", "D", "V"):
        sub = df[df["block"] == blk].copy()
        if sub.empty:
            continue
        sub = sub.sort_values(["calmar", "ex_cupid_pf", "cagr"], ascending=[False, False, False])
        top = sub.iloc[0]
        if (top["calmar"] > base["calmar"]) or (top["cagr"] > base["cagr"] and top["ex_cupid_pf"] >= base["ex_cupid_pf"]):
            block_winners[blk] = s1_vmap[top["variant"]]

    ex_winners: dict[str, dict] = {}
    for blk in ("A", "B", "C", "D", "V"):
        sub = df[(df["block"] == blk) & (df["cagr"] >= base["cagr"] - 2.0)].copy()
        if sub.empty:
            continue
        sub = sub.sort_values(["ex_cupid_pf", "ho_ex_cupid_pf", "calmar"], ascending=[False, False, False])
        top = sub.iloc[0]
        if top["ex_cupid_pf"] > base["ex_cupid_pf"]:
            ex_winners[blk] = s1_vmap[top["variant"]]

    combos: list[dict] = []
    seen_sigs: set[str] = set()

    def add_combo(label: str, items: list[dict]) -> None:
        merged: dict = {}
        for it in items:
            merged.update(it["_overrides"])
        sig = json.dumps(merged, sort_keys=True)
        if not merged or sig in seen_sigs:
            return
        seen_sigs.add(sig)
        c = make_variant(label, "S2_COMBO", **merged)
        c["stage"] = "S2"
        combos.append(c)

    blks = list(block_winners.keys())
    for b1, b2 in itertools.combinations(blks, 2):
        w1, w2 = block_winners[b1], block_winners[b2]
        n1 = w1["name"].split("_", 1)[0]
        n2 = w2["name"].split("_", 1)[0]
        add_combo(f"S2_{n1}_PLUS_{n2}", [w1, w2])

    if len(blks) >= 3:
        top3 = sorted(blks, key=lambda b: df.loc[df["variant"] == block_winners[b]["name"], "calmar"].iloc[0], reverse=True)[:3]
        add_combo("S2_TOP3_CALMAR_STACK", [block_winners[b] for b in top3])
    if len(blks) >= 2:
        add_combo("S2_ALL_BLOCK_WINNERS", [block_winners[b] for b in blks])
    if len(ex_winners) >= 2:
        add_combo("S2_EX_CUPID_BEST_STACK", list(ex_winners.values()))

    return combos


def build_ml_2026_audit(v5_sig: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    s26 = v5_sig[v5_sig["date"] >= pd.Timestamp("2026-01-01")].copy()
    if s26.empty:
        return pd.DataFrame()
    s26["month"] = s26["date"].dt.to_period("M").astype(str)
    s26["pass_p"] = s26["p_hit"] >= cfg["prob_threshold"]
    s26["pass_ev"] = s26["ev_score"] > 0.0
    s26["pass_mae"] = s26["pred_mae"] >= cfg["max_mae_limit"]
    s26["pass_to"] = s26["med_to_20_cr"].fillna(0.0) >= cfg["min_turnover_cr_ml"]
    s26["pass_all"] = s26["pass_p"] & s26["pass_ev"] & s26["pass_mae"] & s26["pass_to"]
    audit = s26.groupby("month", as_index=False).agg(
        sessions=("date", "nunique"),
        rows=("symbol", "count"),
        max_p_hit=("p_hit", "max"),
        med_p_hit=("p_hit", "median"),
        max_ev=("ev_score", "max"),
        min_mae=("pred_mae", "min"),
        pass_p=("pass_p", "sum"),
        pass_ev=("pass_ev", "sum"),
        pass_mae=("pass_mae", "sum"),
        pass_all=("pass_all", "sum"),
    )
    for col in ("max_p_hit", "med_p_hit", "max_ev", "min_mae"):
        audit[col] = audit[col].round(4)
    return audit


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="V5.1 All-in-One Final Mega-Ablation (Jensen + VIX + Auto Stage-2 + ML Audit).")
    parser.add_argument("--start-date", type=str, default="2021-01-01")
    parser.add_argument("--initial-capital", type=float, default=500_000.0)
    parser.add_argument("--skip-vix", action="store_true", help="Skip online ^INDIAVIX download")
    args = parser.parse_args()

    if not V5_SIGNALS.exists():
        raise FileNotFoundError(f"Missing {V5_SIGNALS}")
    if not BENCHMARK_PARQUET.exists():
        raise FileNotFoundError(f"Missing {BENCHMARK_PARQUET}")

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
    if "sector" not in v5_sig.columns:
        v5_sig["sector"] = "Unknown"
    v5_sig["sector"] = v5_sig["sector"].fillna("Unknown").astype(str)
    if "med_to_20_cr" not in v5_sig.columns:
        v5_sig["med_to_20_cr"] = 10.0
    ml_audit_df = build_ml_2026_audit(v5_sig, base_cfg)

    v5_sig = v5_sig.loc[v5_sig["date"] >= pd.Timestamp(args.start_date)].copy()
    all_dates = sorted(v5_sig["date"].unique())

    bench_raw = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET))
    b_cols = {c.lower(): c for c in bench_raw.columns}
    if "close" in b_cols and b_cols["close"] != "close":
        bench_raw = bench_raw.rename(columns={b_cols["close"]: "close"})
    bench_df = bench_raw.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].astype(float).rolling(50, min_periods=50).mean()
    nifty_above_50 = set(bench_df.loc[bench_df["close"].astype(float) > bench_df["sma50"], "date"])

    vix_map = {} if args.skip_vix else fetch_india_vix_map(bench_df, args.start_date)

    sector_map = v5_sig.drop_duplicates("symbol", keep="last").set_index("symbol")["sector"].to_dict()
    print(f"Loading Nifty 500 OHLCV + Sector RS + 10d A/D ({len(v5_sig['symbol'].unique())} symbols, {len(all_dates)} sessions)...", flush=True)
    ohlc_map, leaders_by_date, sec_stats_by_date, mkt_map = load_market_data(
        sorted(v5_sig["symbol"].unique()), sector_map, set(all_dates), bench_df
    )
    sig_by_date = prebuild_ml_signals(v5_sig, base_cfg["min_turnover_cr_ml"])
    print(f"Data prebuilt in {time.time() - t0:.1f}s. Starting Stage 1...", flush=True)

    s1_variants = build_stage1_variants(has_vix=len(vix_map) > 50)
    s1_vmap = {v["name"]: v for v in s1_variants}

    rows: list[dict] = []
    errors: list[str] = []
    best_calmar, best_eq, best_name = -999.0, pd.DataFrame(), ""

    def exec_list(v_list: list[dict], tag: str) -> list[dict]:
        nonlocal best_calmar, best_eq, best_name
        local_rows = []
        for idx, v in enumerate(v_list, 1):
            try:
                res, eq_df = run_variant(
                    v, base_cfg, all_dates, nifty_above_50,
                    ohlc_map, leaders_by_date, sec_stats_by_date, mkt_map, vix_map, sig_by_date,
                    initial_capital=float(args.initial_capital),
                )
                local_rows.append(res)
                rows.append(res)
                if res["calmar"] > best_calmar:
                    best_calmar, best_eq, best_name = res["calmar"], eq_df, v["name"]
                print(
                    f"  [{tag} {idx:02d}/{len(v_list)}] {v['name']:24s} | CAGR {res['cagr']:5.2f}% | DD {res['max_dd']:6.2f}% | "
                    f"Cal {res['calmar']:4.2f} | HO {res['ho_cagr']:5.2f}% | ExC_PF {res['ex_cupid_pf']:4.2f}",
                    flush=True,
                )
            except Exception:
                err_msg = f"Variant {v['name']} failed:\n{traceback.format_exc()}"
                errors.append(err_msg)
                print(f"  [ERROR] {v['name']} failed — logged & continuing.", flush=True)
        return local_rows

    s1_rows = exec_list(s1_variants, "S1")

    s2_combos = build_stage2_auto_combos(s1_rows, s1_vmap)
    if s2_combos:
        print(f"\nStarting Stage 2 ({len(s2_combos)} auto-selected orthogonal combos)...", flush=True)
        exec_list(s2_combos, "S2")
    else:
        print("\nStage 2: No single-factor variant beat BASE_V51_CD5 — skipping combos.", flush=True)

    out_df = pd.DataFrame(rows)
    base_row = out_df.loc[out_df["variant"] == "00_BASE_V51_CD5"].iloc[0]
    out_df["cagr_vs_base"] = (out_df["cagr"] - base_row["cagr"]).round(2)
    out_df["dd_vs_base"] = (out_df["max_dd"] - base_row["max_dd"]).round(2)
    out_df["ho_vs_base"] = (out_df["ho_cagr"] - base_row["ho_cagr"]).round(2)
    out_df = out_df.sort_values(["calmar", "cagr"], ascending=[False, False]).reset_index(drop=True)

    yearly_df, _, _ = build_yearly_and_quarters(best_eq)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_SUMMARY, index=False)
    if not yearly_df.empty:
        yearly_df.to_csv(OUT_YEARLY, index=False)
    if not ml_audit_df.empty:
        ml_audit_df.to_csv(OUT_ML_AUDIT, index=False)
    if errors:
        OUT_ERRORS.write_text("\n\n".join(errors))

    print(f"\n=== V5.1 All-in-One Final Mega-Ablation ({len(out_df)} variants in {time.time() - t0:.1f}s) ===")
    print(out_df.drop(columns=["neg_quarters", "params"]).head(25).to_string(index=False))
    print(f"\n=== Best-Calmar Variant ({best_name}) Yearly Breakdown ===")
    print(yearly_df.to_string(index=False))
    if not ml_audit_df.empty:
        print("\n=== Bonus: 2026 ML 30d Signal Audit ===")
        print(ml_audit_df.to_string(index=False))
    print(f"\nSaved -> {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
