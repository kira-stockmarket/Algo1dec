"""
Step 4B-V5 — Final Production Daily Paper/Live Tracker for V5.1 Architecture
Locked Spec (78.20% CAGR | -12.10% MaxDD | 6.47 Calmar | ₹89.30L Ex-CUPID PnL):
  - Sleeve A (ML 30d, 50%): 30d / +25% / -8%, 6 slots, max 2/sector, TO >= ₹5 Cr,
    p_hit >= step3_config_v5["selected_threshold"] (0.20), EV > 0,
    pred_mae >= -0.095 (auto-tightens to -0.085 when portfolio DD <= -7%).
  - Sleeve B (Mom V4, 50%): 10 slots, max 2/sector, TO >= ₹10 Cr, -8% stop,
    Nifty > 50 DMA AND Nifty-500 breadth >= 35%, 2-stage cushion (20D25 / 50D50),
    ScoreFade 45%, 20% single-stock cap, AntiSpike15 (max |1d return| in 90d < 15%),
    5-session re-entry cooldown after any full Mom V4 exit (CD_MOM_ALL_5D),
    Mild Sector RS Tilt (A09_SEC_BOOST_MILD): rank by mom_score * (0.80 + 0.40 * sec_rank_pct).
  - Sleeve C (Treasury — T1_LiquidOnly): Excess cash > 1-slot buffer swept into
    LIQUIDCASE (~6.2% p.a., 0% STT) with dynamic deadband max(₹50k, 3% sleeve NAV).
  - Drift Guardrail: 65% -> 60% rebalance (Cash -> LIQUIDCASE -> Pro-rata Equity).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

V5_SIGNALS = Path("data/signals_v5/daily_signals_v5.parquet")
V5_CONFIG = Path("artifacts/v5/step3_config_v5.json")
RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")

PORTFOLIO_V5_DIR = Path("data/portfolio_v5")
STATE_PATH = PORTFOLIO_V5_DIR / "state_v5.json"
EQ_CURVE_PATH = PORTFOLIO_V5_DIR / "equity_curve_v5.csv"
TRADES_PATH = PORTFOLIO_V5_DIR / "trades_v5.csv"
TREASURY_LOG_PATH = PORTFOLIO_V5_DIR / "treasury_log_v5.csv"

ARTIFACTS_V5_DIR = Path("artifacts/v5")
ORDERS_JSON_PATH = ARTIFACTS_V5_DIR / "v5_daily_orders.json"
SUMMARY_MD_PATH = ARTIFACTS_V5_DIR / "v5_daily_summary.md"

SLEEVE_ML = "ML 30d"
SLEEVE_MOM = "Mom V4"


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


def load_market_data(symbols: list[str], sector_map: dict[str, str], dates_needed: set[pd.Timestamp]):
    ohlc_map: dict[str, dict[pd.Timestamp, dict]] = {}
    mom_chunks: list[pd.DataFrame] = []
    sec_chunks: list[pd.DataFrame] = []
    breadth_above: dict[pd.Timestamp, int] = {}
    breadth_total: dict[pd.Timestamp, int] = {}
    min_dt = min(dates_needed)

    for sym in symbols:
        p = RAW_STOCKS_DIR / f"{sym}.parquet"
        if not p.exists():
            continue
        try:
            df = pd.read_parquet(p)
        except Exception:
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

        c = df["close"].astype(float)
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        df["sma50"] = c.rolling(50, min_periods=50).mean()
        df["sma200"] = c.rolling(200, min_periods=200).mean()
        df["low25"] = l.rolling(25, min_periods=25).min().shift(1)
        df["low50"] = l.rolling(50, min_periods=50).min().shift(1)
        high252 = h.rolling(252, min_periods=200).max()
        sessions = np.arange(1, len(df) + 1)

        ret_1d = c.pct_change()
        ret_3m, ret_6m = c.pct_change(63), c.pct_change(126)
        vol_6m = ret_1d.rolling(126, min_periods=100).std() * np.sqrt(252.0)
        df["ret_3m"] = ret_3m
        df["ret_6m"] = ret_6m
        df["mom_score"] = (0.5 * ret_6m + 0.5 * ret_3m) / (vol_6m + 0.05)
        df["max_jump_90"] = ret_1d.abs().rolling(90, min_periods=20).max()
        df["med_to_20_cr"] = ((c * df["volume"].astype(float)).rolling(20, min_periods=10).median() / 1e7) if has_vol else np.nan
        df["is_leader"] = (
            (sessions >= 250) & (c > df["sma50"]) & (c > df["sma200"]) & (c >= 0.80 * high252) & (ret_6m > 0.0)
        ).fillna(False)

        sub = df.loc[df["date"] >= min_dt]
        if sub.empty:
            continue

        sec_name = sector_map.get(sym, "Unknown")
        sym_bars = {}
        for r in sub.itertuples(index=False):
            if not (np.isfinite(r.open) and r.open > 0 and np.isfinite(r.close) and r.close > 0):
                continue
            s50 = float(r.sma50) if np.isfinite(r.sma50) else np.nan
            sym_bars[r.date] = {
                "open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close),
                "sma50": s50,
                "mom_score": float(r.mom_score) if np.isfinite(r.mom_score) else np.nan,
                "low25": float(r.low25) if np.isfinite(r.low25) else np.nan,
                "low50": float(r.low50) if np.isfinite(r.low50) else np.nan,
            }
            if r.date in dates_needed and np.isfinite(s50):
                breadth_total[r.date] = breadth_total.get(r.date, 0) + 1
                if float(r.close) > s50:
                    breadth_above[r.date] = breadth_above.get(r.date, 0) + 1
        ohlc_map[sym] = sym_bars

        sec_sub = sub.loc[sub["date"].isin(dates_needed), ["date", "ret_3m", "ret_6m"]].copy()
        if not sec_sub.empty:
            sec_sub["sector"] = sec_name
            sec_chunks.append(sec_sub)

        lead = sub.loc[
            sub["date"].isin(dates_needed) & sub["is_leader"] & np.isfinite(sub["mom_score"]),
            ["date", "close", "sma50", "mom_score", "max_jump_90", "med_to_20_cr"],
        ].copy()
        if not lead.empty:
            lead["symbol"] = sym
            lead["sector"] = sec_name
            mom_chunks.append(lead)

    # Daily cross-sectional Sector Relative Strength percentile rank (A09_SEC_BOOST_MILD)
    sec_rank_by_date: dict[pd.Timestamp, dict[str, float]] = {}
    if sec_chunks:
        all_sec = pd.concat(sec_chunks, ignore_index=True)
        all_sec["sec_mom_raw"] = 0.5 * all_sec["ret_6m"] + 0.5 * all_sec["ret_3m"]
        sec_daily = all_sec.groupby(["date", "sector"], as_index=False)["sec_mom_raw"].mean()
        sec_daily["sec_rank_pct"] = sec_daily.groupby("date")["sec_mom_raw"].rank(pct=True).fillna(0.5)
        for dt, g in sec_daily.groupby("date"):
            sec_rank_by_date[dt] = dict(zip(g["sector"], g["sec_rank_pct"].astype(float)))

    mom_by_date: dict[pd.Timestamp, pd.DataFrame] = {}
    if mom_chunks:
        all_lead = pd.concat(mom_chunks, ignore_index=True)
        for dt, g in all_lead.groupby("date"):
            smap = sec_rank_by_date.get(dt, {})
            g = g.copy()
            g["sec_rank_pct"] = g["sector"].map(lambda s: smap.get(s, 0.5))
            g["mom_boost_score"] = g["mom_score"] * (0.80 + 0.40 * g["sec_rank_pct"])
            mom_by_date[dt] = g.sort_values("mom_score", ascending=False)

    breadth_map = {
        dt: (breadth_above.get(dt, 0) / breadth_total[dt]) if breadth_total.get(dt, 0) > 0 else 0.50
        for dt in dates_needed
    }
    return ohlc_map, mom_by_date, breadth_map


def default_state(initial_capital: float, start_date: str) -> dict:
    half = initial_capital * 0.5
    return {
        "version": "v5_1_a09_sec_boost_cd5",
        "initial_capital": initial_capital,
        "start_date": start_date,
        "last_processed_date": None,
        "peak_nav": initial_capital,
        "cur_dd_pct": 0.0,
        "dd_brake_active": False,
        "liq_nav": 100.0,
        "cash": {SLEEVE_ML: half, SLEEVE_MOM: half},
        "liq_units": {SLEEVE_ML: 0.0, SLEEVE_MOM: 0.0},
        "open_positions": [],
        "pending_buys": [],
        "mom_cooldown": {},
    }


def liq_val(state: dict, slv: str) -> float:
    return float(state["liq_units"][slv]) * float(state["liq_nav"])


def raise_liquid_cash(state: dict, slv: str, needed: float, dt_str: str, t_logs: list[dict]) -> float:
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
    net_cash = max(0.0, notional - cost)
    t_logs.append({"date": dt_str, "sleeve": slv, "action": "REDEEM_LIQUIDCASE", "amount_rs": round(net_cash, 2), "cost_rs": round(cost, 2), "liq_nav": round(nav, 4)})
    return net_cash


def sweep_liquid_cash(state: dict, slv: str, sleeve_nav: float, max_slots: int, dt_str: str, t_logs: list[dict]) -> None:
    buffer_rs = min(sleeve_nav / max(max_slots, 1), max(50_000.0, 0.10 * (state["cash"][slv] + liq_val(state, slv))))
    deadband = max(50_000.0, 0.03 * sleeve_nav)
    excess = float(state["cash"][slv]) - buffer_rs
    if excess >= deadband:
        notional = excess / 1.0005
        cost = calc_etf_buy_cost(notional)
        if notional + cost <= state["cash"][slv]:
            state["cash"][slv] = float(state["cash"][slv]) - (notional + cost)
            nav = float(state["liq_nav"])
            state["liq_units"][slv] = float(state["liq_units"][slv]) + (notional / nav)
            t_logs.append({"date": dt_str, "sleeve": slv, "action": "SWEEP_LIQUIDCASE", "amount_rs": round(notional, 2), "cost_rs": round(cost, 2), "liq_nav": round(nav, 4)})


def execute_guardrail(state: dict, closed_trades: list[dict], t_logs: list[dict], ohlc_map: dict, dt: pd.Timestamp, dt_str: str, slip: float, dp_charge: float) -> None:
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
        raised = raise_liquid_cash(state, over_slv, rem, dt_str, t_logs)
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


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4B-V5: Final V5.1 Production Daily Paper/Live Tracker.")
    parser.add_argument("--start-date", type=str, default="2025-04-27", help="Paper/live inception date")
    parser.add_argument("--initial-capital", type=float, default=500_000.0)
    parser.add_argument("--reset", action="store_true", help="Reset V5 state and replay from --start-date")
    args = parser.parse_args()

    if not V5_SIGNALS.exists():
        raise FileNotFoundError(f"Missing {V5_SIGNALS}. Run step3b_v5_daily_signals.py first.")
    if not BENCHMARK_PARQUET.exists():
        raise FileNotFoundError(f"Missing {BENCHMARK_PARQUET}.")

    PORTFOLIO_V5_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_V5_DIR.mkdir(parents=True, exist_ok=True)

    v5_cfg = json.loads(V5_CONFIG.read_text()) if V5_CONFIG.exists() else {}
    cfg = {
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

    if args.reset or not STATE_PATH.exists():
        state = default_state(float(args.initial_capital), args.start_date)
        eq_df_old, tr_df_old, tl_df_old = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    else:
        state = json.loads(STATE_PATH.read_text())
        state.setdefault("mom_cooldown", {})
        eq_df_old = pd.read_csv(EQ_CURVE_PATH) if EQ_CURVE_PATH.exists() else pd.DataFrame()
        tr_df_old = pd.read_csv(TRADES_PATH) if TRADES_PATH.exists() else pd.DataFrame()
        tl_df_old = pd.read_csv(TREASURY_LOG_PATH) if TREASURY_LOG_PATH.exists() else pd.DataFrame()

    v5_sig = normalize_dates(pd.read_parquet(V5_SIGNALS))
    if "sector" not in v5_sig.columns:
        v5_sig["sector"] = "Unknown"
    v5_sig["sector"] = v5_sig["sector"].fillna("Unknown").astype(str)
    if "med_to_20_cr" not in v5_sig.columns:
        v5_sig["med_to_20_cr"] = 10.0
    v5_sig = v5_sig.loc[v5_sig["date"] >= pd.Timestamp(state["start_date"])].copy()
    all_dates = sorted(v5_sig["date"].unique())
    if not all_dates:
        raise ValueError(f"No signals found on or after {state['start_date']} in {V5_SIGNALS}.")

    last_proc = pd.Timestamp(state["last_processed_date"]) if state["last_processed_date"] else None
    new_dates = [d for d in all_dates if (last_proc is None or d > last_proc)]

    bench_raw = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET))
    b_cols = {c.lower(): c for c in bench_raw.columns}
    if "close" in b_cols and b_cols["close"] != "close":
        bench_raw = bench_raw.rename(columns={b_cols["close"]: "close"})
    bench_df = bench_raw.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].astype(float).rolling(50, min_periods=50).mean()
    nifty_above_50 = set(bench_df.loc[bench_df["close"].astype(float) > bench_df["sma50"], "date"])
    bench_close_map = dict(zip(bench_df["date"], bench_df["close"].astype(float)))

    sector_map = v5_sig.drop_duplicates("symbol", keep="last").set_index("symbol")["sector"].to_dict()
    dates_to_load = set(new_dates) if new_dates else set(all_dates[-1:])
    ohlc_map, mom_by_date, breadth_map = load_market_data(sorted(v5_sig["symbol"].unique()), sector_map, dates_to_load)
    sig_by_date = {dt: g.sort_values("ev_score", ascending=False) for dt, g in v5_sig.loc[v5_sig["date"].isin(dates_to_load)].groupby("date")}

    slip, dp_charge = cfg["slippage_one_way"], cfg["dp_charge"]
    daily_liq_r = (1.0 + cfg["liquid_pa"]) ** (1.0 / 252.0) - 1.0
    new_eq_rows, new_trades, new_t_logs = [], [], []

    for dt in new_dates:
        dt_str = str(dt.date())
        is_bull = dt in nifty_above_50
        breadth = breadth_map.get(dt, 0.50)

        # Decrement active Mom V4 re-entry cooldowns at start of each new session
        state["mom_cooldown"] = {
            sym: int(rem) - 1
            for sym, rem in state.get("mom_cooldown", {}).items()
            if int(rem) - 1 > 0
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
                sq = pos["qty"]
                sn = sq * open_px
                sc = calc_eq_sell_cost(sn, slip, dp_charge)
                state["cash"][slv] += sn - sc
                cb = sq * pos["entry_px"] + pos["buy_cost"]
                net_pnl = (sn - sc) - cb
                new_trades.append({
                    "sleeve": slv, "symbol": pos["symbol"], "sector": pos["sector"],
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
                    new_trades.append({
                        "sleeve": slv, "symbol": pos["symbol"], "sector": pos["sector"],
                        "entry_date": pos["entry_date"], "entry_px": round(pos["entry_px"], 2),
                        "exit_date": dt_str, "exit_px": round(open_px, 2), "qty": sq, "days_held": pos["days_held"],
                        "exit_reason": "pos_cap_trim", "total_cost": round(abc + sc, 2),
                        "net_pnl": round(net_pnl, 2), "net_ret_pct": round((net_pnl / cb) * 100.0, 2) if cb > 0 else 0.0,
                    })
                rem_open.append(pos)
        state["open_positions"] = rem_open

        # 1A-bis. Guardrail 65 -> 60
        if state["last_processed_date"] is not None:
            execute_guardrail(state, new_trades, new_t_logs, ohlc_map, dt, dt_str, slip, dp_charge)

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
                state["cash"][slv] += raise_liquid_cash(state, slv, total_req - state["cash"][slv], dt_str, new_t_logs)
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
                sweep_liquid_cash(state, slv, state["cash"][slv] + liq_val(state, slv) + inv_o, mslots, dt_str, new_t_logs)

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
                new_trades.append({
                    "sleeve": slv, "symbol": pos["symbol"], "sector": pos["sector"],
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

        mom_cooled = set(state["mom_cooldown"].keys())

        # 2B. ScoreFade 45% (pure mom_score top replacement) + Build A09 Sector-Boosted Entry Pool
        mom_open = [p for p in state["open_positions"] if p["sleeve"] == SLEEVE_MOM]
        held_mom = {p["symbol"] for p in mom_open} | mom_cooled
        top_repl = 0.0
        elig_mom_df = None
        if dt in mom_by_date:
            dm = mom_by_date[dt]
            elig_base = dm[
                (dm["med_to_20_cr"].fillna(cfg["min_turnover_cr_mom"]) >= cfg["min_turnover_cr_mom"])
                & (dm["max_jump_90"].fillna(0.0) < cfg["mom_max_jump_90"])
            ]
            for r in elig_base.itertuples(index=False):
                if r.symbol not in held_mom:
                    top_repl = float(r.mom_score)
                    break
            # Rank Mom V4 entries by Mild Sector RS Boost (A09_SEC_BOOST_MILD)
            elig_mom_df = elig_base.sort_values("mom_boost_score", ascending=False)

        for pos in mom_open:
            if pos["exit_next_open"] or pos["days_held"] < cfg["mom_min_hold_days"] or pos["cushion_stage"] > 0:
                continue
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            cur_sc = bar["mom_score"] if bar is not None else np.nan
            if (not np.isfinite(cur_sc)) or cur_sc <= 0.0 or (top_repl > 0.0 and cur_sc < cfg["mom_score_fade_ratio"] * top_repl):
                pos["exit_next_open"], pos["exit_reason"] = True, "score_fade_45"

        # 3. EOD NAV, DD Brake & 20% Single-Stock Cap
        inv_ml = sum(p["qty"] * p["last_close"] for p in state["open_positions"] if p["sleeve"] == SLEEVE_ML)
        inv_mom = sum(p["qty"] * p["last_close"] for p in mom_open)
        liq_ml, liq_mom = liq_val(state, SLEEVE_ML), liq_val(state, SLEEVE_MOM)
        nav_ml = float(state["cash"][SLEEVE_ML]) + liq_ml + inv_ml
        nav_mom = float(state["cash"][SLEEVE_MOM]) + liq_mom + inv_mom
        nav = nav_ml + nav_mom

        state["peak_nav"] = max(float(state["peak_nav"]), nav)
        cur_dd = (nav / float(state["peak_nav"])) - 1.0 if state["peak_nav"] > 0 else 0.0
        state["cur_dd_pct"] = round(cur_dd * 100.0, 2)
        state["dd_brake_active"] = bool(cur_dd <= cfg["dd_brake_thresh"])

        if nav_mom > 0:
            cap_rs = cfg["mom_pos_cap"] * nav_mom
            for pos in mom_open:
                if not pos["exit_next_open"] and pos["last_close"] > 0 and (pos["qty"] * pos["last_close"]) > cap_rs * cfg["mom_pos_cap_deadband"]:
                    tq = int((pos["qty"] * pos["last_close"] - cap_rs) // pos["last_close"])
                    if 0 < tq < pos["qty"]:
                        pos["pending_trim_qty"] = tq

        # 4A. Queue ML 30d BUYs for next session Open
        ml_open = [p for p in state["open_positions"] if p["sleeve"] == SLEEVE_ML]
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
                    "ref_close": round(float(r.ref_close), 2), "est_qty": est_qty, "alloc_cash": round(alloc, 2),
                    "p_hit": round(float(r.p_hit), 4), "pred_mae": round(float(r.pred_mae), 4), "ev_score": round(float(r.ev_score), 4),
                })
                held_ml.add(r.symbol)
                sec_ml[r.sector] = sec_ml.get(r.sector, 0) + 1
                avail -= alloc
                ml_free -= 1

        # 4B. Queue Mom V4 BUYs for next session Open (Nifty > 50 DMA & Breadth >= 35% & A09 Sector Tilt)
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
                state["pending_buys"].append({
                    "sleeve": SLEEVE_MOM, "symbol": r.symbol, "sector": r.sector,
                    "ref_close": round(float(r.close), 2), "est_qty": est_qty, "alloc_cash": round(alloc, 2),
                    "mom_score": round(float(r.mom_score), 3),
                    "sec_rank_pct": round(float(r.sec_rank_pct), 3),
                    "mom_boost_score": round(float(r.mom_boost_score), 3),
                })
                blocked.add(r.symbol)
                sec_m[r.sector] = sec_m.get(r.sector, 0) + 1
                avail -= alloc
                mom_free -= 1

        eq_inv, liq_inv = inv_ml + inv_mom, liq_ml + liq_mom
        new_eq_rows.append({
            "date": dt_str, "nav": round(nav, 2), "nav_ml": round(nav_ml, 2), "nav_mom": round(nav_mom, 2),
            "eq_invested": round(eq_inv, 2), "liq_invested": round(liq_inv, 2),
            "broker_cash": round(float(state["cash"][SLEEVE_ML]) + float(state["cash"][SLEEVE_MOM]), 2),
            "eq_util_pct": round((eq_inv / nav) * 100.0, 1) if nav > 0 else 0.0,
            "tot_util_pct": round(((eq_inv + liq_inv) / nav) * 100.0, 1) if nav > 0 else 0.0,
            "dd_pct": round(cur_dd * 100.0, 2), "dd_brake": int(state["dd_brake_active"]),
            "nifty_close": round(float(bench_close_map.get(dt, np.nan)), 2) if dt in bench_close_map else np.nan,
            "nifty_bull": int(is_bull), "breadth_pct": round(breadth * 100.0, 1),
        })
        state["last_processed_date"] = dt_str

    eq_all = pd.concat([eq_df_old, pd.DataFrame(new_eq_rows)], ignore_index=True) if new_eq_rows else eq_df_old
    if not eq_all.empty:
        eq_all = eq_all.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        eq_all.to_csv(EQ_CURVE_PATH, index=False)
    tr_all = pd.concat([tr_df_old, pd.DataFrame(new_trades)], ignore_index=True) if new_trades else tr_df_old
    if not tr_all.empty:
        tr_all.to_csv(TRADES_PATH, index=False)
    tl_all = pd.concat([tl_df_old, pd.DataFrame(new_t_logs)], ignore_index=True) if new_t_logs else tl_df_old
    if not tl_all.empty:
        tl_all.to_csv(TREASURY_LOG_PATH, index=False)
    STATE_PATH.write_text(json.dumps(state, indent=2))

    pending_sells = [
        {"sleeve": p["sleeve"], "symbol": p["symbol"], "action": "SELL_ALL_OPEN", "qty": p["qty"], "ref_close": p["last_close"], "reason": p.get("exit_reason") or "exit"}
        for p in state["open_positions"] if p.get("exit_next_open")
    ] + [
        {"sleeve": p["sleeve"], "symbol": p["symbol"], "action": "TRIM_CAP_OPEN", "qty": p["pending_trim_qty"], "ref_close": p["last_close"], "reason": "pos_cap_trim_20pct"}
        for p in state["open_positions"] if (not p.get("exit_next_open") and p.get("pending_trim_qty", 0) > 0)
    ]

    ist_now = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d %H:%M IST")
    latest_row = eq_all.iloc[-1].to_dict() if not eq_all.empty else {}
    ORDERS_JSON_PATH.write_text(json.dumps({
        "generated_at": ist_now, "as_of_date": state["last_processed_date"],
        "dd_brake_active": state["dd_brake_active"],
        "active_mae_limit": cfg["dd_brake_mae"] if state["dd_brake_active"] else cfg["max_mae_limit"],
        "mom_cooldown": state.get("mom_cooldown", {}),
        "latest_snapshot": latest_row, "pending_sells": pending_sells, "pending_buys": state["pending_buys"],
    }, indent=2))

    lines = [
        f"# V5.1 Paper/Live Daily Run — {state['last_processed_date']}",
        f"- **Updated:** {ist_now} | **New sessions:** {len(new_dates)} ({time.time() - t0:.1f}s)",
    ]
    if latest_row:
        lines.extend([
            f"- **Total NAV:** `₹{latest_row['nav']:,.2f}` (ML 30d: `₹{latest_row['nav_ml']:,.2f}` | Mom V4: `₹{latest_row['nav_mom']:,.2f}`)",
            f"- **Capital Split:** Equity `{latest_row['eq_util_pct']}%` (`₹{latest_row['eq_invested']:,.0f}`) | `LIQUIDCASE` `{round(latest_row['tot_util_pct'] - latest_row['eq_util_pct'], 1)}%` (`₹{latest_row['liq_invested']:,.0f}`) | Broker Cash `₹{latest_row['broker_cash']:,.0f}`",
            f"- **Regime & Risk:** Nifty > 50DMA: `{'YES' if latest_row['nifty_bull'] else 'NO'}` | Breadth: `{latest_row['breadth_pct']}%` | DD: `{latest_row['dd_pct']}%` | Brake: `{'ACTIVE (-8.5%)' if state['dd_brake_active'] else 'OFF (-9.5%)'}`",
        ])
    cd_str = ", ".join(f"{k}({v}d)" for k, v in sorted(state.get("mom_cooldown", {}).items())) or "None"
    lines.append(f"- **Active Mom Cooldowns (5d):** {cd_str}")
    lines.append(f"- **Next-Session Orders:** **{len(pending_sells)} SELL/TRIM** | **{len(state['pending_buys'])} BUY**")
    SUMMARY_MD_PATH.write_text("\n".join(lines))
    print(f"V5.1 Tracker complete ({len(new_dates)} session(s) processed) -> {STATE_PATH}", flush=True)


if __name__ == "__main__":
    main()
