import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

SIGNALS_PARQUET = Path("data/signals/daily_signals.parquet")
RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
STEP4_CONFIG = Path("artifacts/step4_config.json")
STEP3_CONFIG = Path("artifacts/step3_config.json")

PORTFOLIO_DIR = Path("data/portfolio")
STATE_JSON = PORTFOLIO_DIR / "portfolio_state.json"
LEDGER_CSV = PORTFOLIO_DIR / "trade_ledger.csv"
EQUITY_CSV = PORTFOLIO_DIR / "equity_curve.csv"
ARTIFACTS_DIR = Path("artifacts")

SLEEVE_ML = "ML 22d"
SLEEVE_MOM = "Mom V4"


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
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


def apply_guardrail_rebalance(
    state: dict,
    ohlc_map: dict,
    dt: pd.Timestamp,
    dt_str: str,
    trigger_over_wt: float,
    target_over_wt: float,
    reason_label: str,
    slip: float,
    dp_charge: float,
) -> list[dict]:
    """
    Guardrail_70_to_60:
      - Runs at session Open after pending sells (1A) and before pending buys (1B).
      - If max(ml_eq, mom_eq) / total_eq >= trigger_over_wt (0.70), brings the overweight
        sleeve back to target_over_wt (0.60).
      - Transfers idle cash first (zero cost/tax), and only trims open positions pro-rata
        at today's Open if free cash alone is insufficient.
      - Returns closed trim trade dicts matching trade_ledger.csv schema.
    """
    open_positions = state.get("open_positions", [])

    def px_open(p: dict) -> float:
        bar = ohlc_map.get(p["symbol"], {}).get(dt)
        if bar is not None and bar[0] > 0:
            return float(bar[0])
        return float(p.get("last_close", p["entry_px"]))

    inv_ml = sum(int(p["qty"]) * px_open(p) for p in open_positions if p.get("sleeve") == SLEEVE_ML)
    inv_mom = sum(int(p["qty"]) * px_open(p) for p in open_positions if p.get("sleeve") != SLEEVE_ML)

    ml_eq = float(state["cash_ml"]) + inv_ml
    mom_eq = float(state["cash_mom"]) + inv_mom
    tot_eq = ml_eq + mom_eq
    if tot_eq <= 0.0:
        return []

    if (max(ml_eq, mom_eq) / tot_eq) < trigger_over_wt:
        return []

    over_slv = SLEEVE_ML if ml_eq >= mom_eq else SLEEVE_MOM
    over_cash_key = "cash_ml" if over_slv == SLEEVE_ML else "cash_mom"
    under_cash_key = "cash_mom" if over_slv == SLEEVE_ML else "cash_ml"

    need = max(ml_eq, mom_eq) - (tot_eq * target_over_wt)
    if need < 1000.0:
        return []

    # 1) Move idle cash first (₹0 cost, ₹0 tax)
    cash_move = min(float(state[over_cash_key]), need)
    state[over_cash_key] = float(state[over_cash_key]) - cash_move
    state[under_cash_key] = float(state[under_cash_key]) + cash_move
    rem = need - cash_move

    trim_trades: list[dict] = []
    # 2) Pro-rata stock trims at Open only if cash wasn't enough
    if rem > 1000.0:
        over_pos = [
            p for p in open_positions
            if (p.get("sleeve") == SLEEVE_ML) == (over_slv == SLEEVE_ML) and int(p["qty"]) > 0
        ]
        vals = []
        tot_v = 0.0
        for p in over_pos:
            bar = ohlc_map.get(p["symbol"], {}).get(dt)
            if bar is None or bar[0] <= 0:
                continue
            opx = float(bar[0])
            v = int(p["qty"]) * opx
            vals.append((p, opx, v))
            tot_v += v

        if tot_v > 0.0:
            frac = min(1.0, rem / tot_v)
            for p, opx, _ in vals:
                oq = int(p["qty"])
                sq = min(oq, int(round(oq * frac)))
                if sq <= 0:
                    continue
                sell_notional = sq * opx
                sell_cost = calc_sell_cost(sell_notional, slip, dp_charge)
                net_proceeds = max(0.0, sell_notional - sell_cost)
                state[under_cash_key] = float(state[under_cash_key]) + net_proceeds

                orig_bc = float(p.get("buy_cost", 0.0))
                alloc_bc = orig_bc * (sq / oq)
                p["buy_cost"] = round(orig_bc - alloc_bc, 2)
                p["qty"] = oq - sq

                epx = float(p["entry_px"])
                cost_basis = (sq * epx) + alloc_bc
                net_pnl = net_proceeds - cost_basis
                net_ret = (net_pnl / cost_basis) if cost_basis > 0 else 0.0

                trim_trades.append(
                    {
                        "sleeve": over_slv,
                        "entry_date": p["entry_date"],
                        "exit_date": dt_str,
                        "symbol": p["symbol"],
                        "sector": p["sector"],
                        "qty": sq,
                        "entry_px": p["entry_px"],
                        "exit_px": round(opx, 2),
                        "days_held": int(p.get("days_held", 0)),
                        "exit_reason": reason_label,
                        "net_pnl": round(net_pnl, 2),
                        "net_ret": round(net_ret, 5),
                    }
                )
            state["open_positions"] = [p for p in open_positions if int(p["qty"]) > 0]

    return trim_trades


def load_config(capital_override: float | None = None) -> dict:
    s3 = json.loads(STEP3_CONFIG.read_text()) if STEP3_CONFIG.exists() else {}
    s4 = json.loads(STEP4_CONFIG.read_text()) if STEP4_CONFIG.exists() else {}

    cfg = {
        "strategy": "dual_sleeve_50_50_v4",
        "initial_capital": float(s4.get("initial_capital", 500_000.0)),
        "ml_weight": 0.50,
        "mom_weight": 0.50,
        # Sleeve drift guardrail (Guardrail_70_to_60: cap single sleeve at 70%, trim back to 60/40)
        "rebal_trigger_over_wt": 0.70,
        "rebal_target_over_wt": 0.60,
        "rebal_reason": "rebal_guardrail_70_to_60",
        # Sleeve A: ML 22d
        "ml_max_positions": 6,
        "ml_max_per_sector": 2,
        "prob_threshold": float(s4.get("prob_threshold", s3.get("selected_threshold", 0.22))),
        "max_mae_limit": float(s4.get("max_mae_limit", s3.get("max_mae_limit", -0.095))),
        "min_turnover_cr_ml": float(
            s4.get("min_turnover_cr_ml", s4.get("min_turnover_cr", s3.get("min_turnover_cr", 5.0)))
        ),
        "target_pct": float(s4.get("target_pct", s3.get("target_pct", 0.20))),
        "stop_pct_ml": float(s4.get("stop_pct_ml", s4.get("stop_pct", s3.get("stop_pct", 0.08)))),
        "horizon_sessions": int(s4.get("horizon_sessions", s3.get("horizon_sessions", 22))),
        # Sleeve B: Mom V4 (10 Slots, Nifty > 50 DMA, 2d/-2% 50 DMA + ScoreFade 45% Exit)
        "mom_max_positions": 10,
        "mom_max_per_sector": 2,
        "stop_pct_mom": 0.08,
        "min_turnover_cr_mom": 10.0,
        "sma50_exit_days": 2,
        "sma50_exit_buffer_pct": 0.02,
        "mom_score_fade_ratio": 0.45,
        "mom_min_hold_days": 5,
        # Execution costs
        "slippage_one_way": float(s4.get("slippage_one_way", 0.0015)),
        "dp_charge": float(s4.get("dp_charge", 15.93)),
    }
    if capital_override is not None:
        cfg["initial_capital"] = float(capital_override)
    return cfg


def load_market_data(
    symbols: list[str],
    sector_map: dict[str, str],
    dates_needed: set[pd.Timestamp],
) -> tuple[
    dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float, float]]],
    dict[pd.Timestamp, pd.DataFrame],
]:
    """
    Loads raw OHLCV for all symbols and precomputes:
      - ohlc_map[sym][dt] = (open, high, low, close, sma50, mom_score)
      - mom_by_date[dt]   = Quality Leaders ranked by risk-adjusted 3M/6M momentum
    """
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float, float]]] = {}
    mom_chunks: list[pd.DataFrame] = []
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

        sma50 = close.rolling(50, min_periods=50).mean()
        sma200 = close.rolling(200, min_periods=200).mean()
        high252 = high.rolling(252, min_periods=200).max()
        sessions = np.arange(1, len(df) + 1)

        ret_3m = close.pct_change(63)
        ret_6m = close.pct_change(126)
        vol_6m = close.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)
        mom_score = (0.5 * ret_6m + 0.5 * ret_3m) / (vol_6m + 0.05)

        if has_vol:
            med_to_20_cr = (close * df["volume"].astype(float)).rolling(20, min_periods=10).median() / 1e7
        else:
            med_to_20_cr = pd.Series(np.nan, index=df.index)

        is_leader = (
            (sessions >= 250)
            & (close > sma50)
            & (close > sma200)
            & (close >= 0.80 * high252)
            & (ret_6m > 0.0)
        )

        df["sma50"] = sma50
        df["is_leader"] = is_leader.fillna(False)
        df["mom_score"] = mom_score
        df["med_to_20_cr"] = med_to_20_cr

        sub = df.loc[df["date"] >= min_dt]
        if sub.empty:
            continue

        ohlc_map[sym] = {
            row.date: (
                float(row.open),
                float(row.high),
                float(row.low),
                float(row.close),
                float(row.sma50) if np.isfinite(row.sma50) else np.nan,
                float(row.mom_score) if np.isfinite(row.mom_score) else np.nan,
            )
            for row in sub.itertuples(index=False)
            if np.isfinite(row.open) and row.open > 0 and np.isfinite(row.close) and row.close > 0
        }

        lead_sub = sub.loc[
            sub["date"].isin(dates_needed) & sub["is_leader"] & np.isfinite(sub["mom_score"]),
            ["date", "close", "sma50", "mom_score", "med_to_20_cr"],
        ].copy()
        if not lead_sub.empty:
            lead_sub["symbol"] = sym
            lead_sub["sector"] = sector_map.get(sym, "Unknown")
            mom_chunks.append(lead_sub)

    if mom_chunks:
        all_mom = pd.concat(mom_chunks, ignore_index=True)
        mom_by_date = {
            dt: grp.sort_values("mom_score", ascending=False)
            for dt, grp in all_mom.groupby("date")
        }
    else:
        mom_by_date = {}

    return ohlc_map, mom_by_date


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(
        description="Step 4B: Final Dual-Sleeve V4 (50% ML 22d + 50% Mom V4 w/ 2d/-2% 50DMA + ScoreFade 45% + Guardrail 70->60)."
    )
    parser.add_argument("--reset", action="store_true", help="Reset paper-trading ledger to fresh starting capital.")
    parser.add_argument("--capital", type=float, default=None)
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Optional replay start date (YYYY-MM-DD, used with --reset, e.g. 2026-01-01).",
    )
    args = parser.parse_args()

    PORTFOLIO_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.capital)
    STEP4_CONFIG.write_text(json.dumps(cfg, indent=2))

    signals_df = normalize_dates(pd.read_parquet(SIGNALS_PARQUET))
    benchmark_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    benchmark_df["sma50"] = benchmark_df["close"].rolling(50, min_periods=50).mean()
    nifty_above_50 = set(benchmark_df.loc[benchmark_df["close"] > benchmark_df["sma50"], "date"])

    all_sig_dates = sorted(signals_df["date"].unique())
    latest_date = all_sig_dates[-1]

    need_init = args.reset or not STATE_JSON.exists()
    if not need_init:
        existing = json.loads(STATE_JSON.read_text())
        if "cash_ml" not in existing or "cash_mom" not in existing:
            print("Legacy single-sleeve portfolio_state.json detected — initializing Dual-Sleeve V4 state.", flush=True)
            need_init = True

    if need_init:
        init_cap = float(cfg["initial_capital"])
        ml_cap = round(init_cap * float(cfg["ml_weight"]), 2)
        mom_cap = round(init_cap - ml_cap, 2)
        state = {
            "strategy": cfg["strategy"],
            "initial_capital": init_cap,
            "initial_capital_ml": ml_cap,
            "initial_capital_mom": mom_cap,
            "cash": init_cap,
            "cash_ml": ml_cap,
            "cash_mom": mom_cap,
            "last_processed_date": None,
            "nifty_above_50": False,
            "open_positions": [],
            "pending_buys": [],
        }
        if args.start_date:
            start_ts = pd.Timestamp(args.start_date).normalize()
            dates_to_process = [d for d in all_sig_dates if d >= start_ts]
            if not dates_to_process:
                dates_to_process = [latest_date]
            print(
                f"Replaying Dual-Sleeve V4 across {len(dates_to_process)} session(s) "
                f"from {dates_to_process[0].date()} to {dates_to_process[-1].date()}...",
                flush=True,
            )
        else:
            dates_to_process = [latest_date]

        for f in (LEDGER_CSV, EQUITY_CSV):
            if f.exists():
                f.unlink()
    else:
        state = json.loads(STATE_JSON.read_text())
        state["strategy"] = cfg["strategy"]
        for p in state.get("open_positions", []):
            if p.get("sleeve") == "Mom V3":
                p["sleeve"] = SLEEVE_MOM
        for o in state.get("pending_buys", []):
            if o.get("sleeve") == "Mom V3":
                o["sleeve"] = SLEEVE_MOM
        last_dt = pd.Timestamp(state["last_processed_date"]) if state["last_processed_date"] else None
        dates_to_process = [d for d in all_sig_dates if last_dt is None or d > last_dt]

    if not dates_to_process:
        STATE_JSON.write_text(json.dumps(state, indent=2))
        print(f"Already up to date as of {state['last_processed_date']}.", flush=True)
        return

    sector_map = (
        signals_df.drop_duplicates("symbol", keep="last")
        .set_index("symbol")["sector"]
        .to_dict()
    )
    open_syms = {p["symbol"] for p in state.get("open_positions", [])}
    symbols = sorted(set(signals_df["symbol"].unique()) | open_syms)
    ohlc_map, mom_by_date = load_market_data(symbols, sector_map, set(dates_to_process))

    sig_by_date = {
        dt: grp.sort_values("ev_score", ascending=False)
        for dt, grp in signals_df.loc[signals_df["date"].isin(dates_to_process)].groupby("date")
    }

    slip = float(cfg["slippage_one_way"])
    dp_charge = float(cfg["dp_charge"])
    target_pct = float(cfg["target_pct"])
    stop_pct_ml = float(cfg["stop_pct_ml"])
    stop_pct_mom = float(cfg["stop_pct_mom"])
    horizon = int(cfg["horizon_sessions"])
    sma50_exit_days = int(cfg["sma50_exit_days"])
    sma50_exit_buffer = float(cfg["sma50_exit_buffer_pct"])
    mom_score_fade_ratio = float(cfg["mom_score_fade_ratio"])
    mom_min_hold_days = int(cfg["mom_min_hold_days"])
    rebal_trigger = float(cfg["rebal_trigger_over_wt"])
    rebal_target = float(cfg["rebal_target_over_wt"])
    rebal_reason = str(cfg["rebal_reason"])

    new_closed: list[dict] = []
    new_equity: list[dict] = []

    for dt in dates_to_process:
        dt_str = str(dt.date())

        # 1A. Execute pending next-open SELL orders FIRST (frees cash for same-morning swaps)
        remaining_open = []
        for pos in state["open_positions"]:
            if not pos.get("exit_next_open"):
                remaining_open.append(pos)
                continue
            sleeve = SLEEVE_ML if pos["sleeve"] == SLEEVE_ML else SLEEVE_MOM
            cash_key = "cash_ml" if sleeve == SLEEVE_ML else "cash_mom"
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            if bar is None:
                remaining_open.append(pos)
                continue

            open_px = bar[0]
            pos["days_held"] += 1
            sell_notional = pos["qty"] * open_px
            sell_cost = calc_sell_cost(sell_notional, slip, dp_charge)
            state[cash_key] += sell_notional - sell_cost

            cost_basis = (pos["qty"] * pos["entry_px"]) + pos["buy_cost"]
            net_pnl = (sell_notional - sell_cost) - cost_basis
            reason = pos.get("exit_reason") or "sma50_v4_exit"
            new_closed.append(
                {
                    "sleeve": sleeve,
                    "entry_date": pos["entry_date"],
                    "exit_date": dt_str,
                    "symbol": pos["symbol"],
                    "sector": pos["sector"],
                    "qty": pos["qty"],
                    "entry_px": pos["entry_px"],
                    "exit_px": round(open_px, 2),
                    "days_held": pos["days_held"],
                    "exit_reason": reason,
                    "net_pnl": round(net_pnl, 2),
                    "net_ret": round(net_pnl / cost_basis, 5),
                }
            )
        state["open_positions"] = remaining_open

        # 1A-bis. Sleeve Drift Guardrail (70% -> 60/40: cash first, pro-rata trims only if needed)
        rebal_trims = apply_guardrail_rebalance(
            state=state,
            ohlc_map=ohlc_map,
            dt=dt,
            dt_str=dt_str,
            trigger_over_wt=rebal_trigger,
            target_over_wt=rebal_target,
            reason_label=rebal_reason,
            slip=slip,
            dp_charge=dp_charge,
        )
        if rebal_trims:
            new_closed.extend(rebal_trims)

        # 1B. Execute pending BUY orders from prior close at today's Open
        for order in state["pending_buys"]:
            sleeve = SLEEVE_ML if order["sleeve"] == SLEEVE_ML else SLEEVE_MOM
            cash_key = "cash_ml" if sleeve == SLEEVE_ML else "cash_mom"
            bar = ohlc_map.get(order["symbol"], {}).get(dt)
            if bar is None:
                continue

            open_px, _, _, _, sma50, mom_sc = bar
            alloc = min(float(order["alloc_cash"]), state[cash_key] * 0.995)
            qty = int(alloc // (open_px * (1.0 + 0.0012 + slip)))
            if qty <= 0:
                continue

            notional = qty * open_px
            buy_cost = calc_buy_cost(notional, slip)
            if notional + buy_cost > state[cash_key]:
                continue

            state[cash_key] -= notional + buy_cost
            stop_pct = stop_pct_ml if sleeve == SLEEVE_ML else stop_pct_mom
            target_px = round(open_px * (1.0 + target_pct), 2) if sleeve == SLEEVE_ML else None

            state["open_positions"].append(
                {
                    "sleeve": sleeve,
                    "symbol": order["symbol"],
                    "sector": order["sector"],
                    "signal_date": order["signal_date"],
                    "entry_date": dt_str,
                    "entry_px": round(open_px, 2),
                    "qty": qty,
                    "buy_cost": round(buy_cost, 2),
                    "stop_px": round(open_px * (1.0 - stop_pct), 2),
                    "target_px": target_px,
                    "days_held": 0,
                    "last_close": round(open_px, 2),
                    "last_sma50": round(sma50, 2) if np.isfinite(sma50) else None,
                    "last_mom_score": round(mom_sc, 2) if np.isfinite(mom_sc) else None,
                    "score": order.get("score"),
                    "below_sma50_streak": 0,
                    "exit_next_open": False,
                    "exit_reason": None,
                }
            )
        state["pending_buys"] = []

        # 2. Mark open positions against today's OHLC and process intraday / EOD exits
        still_open = []
        for pos in state["open_positions"]:
            sleeve = SLEEVE_ML if pos["sleeve"] == SLEEVE_ML else SLEEVE_MOM
            pos["sleeve"] = sleeve
            cash_key = "cash_ml" if sleeve == SLEEVE_ML else "cash_mom"
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            if bar is None:
                still_open.append(pos)
                continue

            o, h, l, c, sma50, mom_sc = bar
            pos["days_held"] += 1
            pos["last_close"] = round(c, 2)
            pos["last_sma50"] = round(sma50, 2) if np.isfinite(sma50) else None
            pos["last_mom_score"] = round(mom_sc, 2) if np.isfinite(mom_sc) else None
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

            if exit_px is None and sleeve == SLEEVE_ML and pos["days_held"] >= horizon:
                exit_px, reason = c, "time"

            if exit_px is not None:
                sell_notional = pos["qty"] * exit_px
                sell_cost = calc_sell_cost(sell_notional, slip, dp_charge)
                state[cash_key] += sell_notional - sell_cost

                cost_basis = (pos["qty"] * pos["entry_px"]) + pos["buy_cost"]
                net_pnl = (sell_notional - sell_cost) - cost_basis
                new_closed.append(
                    {
                        "sleeve": sleeve,
                        "entry_date": pos["entry_date"],
                        "exit_date": dt_str,
                        "symbol": pos["symbol"],
                        "sector": pos["sector"],
                        "qty": pos["qty"],
                        "entry_px": pos["entry_px"],
                        "exit_px": round(exit_px, 2),
                        "days_held": pos["days_held"],
                        "exit_reason": reason,
                        "net_pnl": round(net_pnl, 2),
                        "net_ret": round(net_pnl / cost_basis, 5),
                    }
                )
            else:
                # V4 Exit Rule 1 for Mom V4: 2 consecutive closes < 50 DMA OR <= -2% below 50 DMA
                if sleeve == SLEEVE_MOM and np.isfinite(sma50):
                    if c < sma50:
                        pos["below_sma50_streak"] = int(pos.get("below_sma50_streak", 0)) + 1
                        if pos["below_sma50_streak"] >= sma50_exit_days or c <= sma50 * (1.0 - sma50_exit_buffer):
                            pos["exit_next_open"] = True
                            pos["exit_reason"] = "sma50_v4_exit"
                    else:
                        pos["below_sma50_streak"] = 0
                still_open.append(pos)

        state["open_positions"] = still_open

        # 2B. V4 Exit Rule 2 for Mom V4: Relative ScoreFade 45% (after >= 5 trading days held)
        mom_open_all = [p for p in state["open_positions"] if p["sleeve"] == SLEEVE_MOM]
        held_mom_syms = {p["symbol"] for p in mom_open_all}

        top_repl_score = 0.0
        if dt in mom_by_date:
            day_mom_elig = mom_by_date[dt]
            day_mom_elig = day_mom_elig[
                day_mom_elig["med_to_20_cr"].fillna(float(cfg["min_turnover_cr_mom"])) >= float(cfg["min_turnover_cr_mom"])
            ]
            for row in day_mom_elig.itertuples(index=False):
                if row.symbol not in held_mom_syms:
                    top_repl_score = float(row.mom_score)
                    break

        for pos in mom_open_all:
            if pos.get("exit_next_open") or int(pos.get("days_held", 0)) < mom_min_hold_days:
                continue
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            cur_score = bar[5] if bar is not None else np.nan
            if (not np.isfinite(cur_score)) or (cur_score <= 0.0) or (
                top_repl_score > 0.0 and cur_score < mom_score_fade_ratio * top_repl_score
            ):
                pos["exit_next_open"] = True
                pos["exit_reason"] = "score_fade_45"

        # 3. Record end-of-day NAV per sleeve and combined
        inv_ml = sum(p["qty"] * p["last_close"] for p in state["open_positions"] if p["sleeve"] == SLEEVE_ML)
        inv_mom = sum(p["qty"] * p["last_close"] for p in state["open_positions"] if p["sleeve"] == SLEEVE_MOM)
        nav_ml = state["cash_ml"] + inv_ml
        nav_mom = state["cash_mom"] + inv_mom
        nav = nav_ml + nav_mom
        invested = inv_ml + inv_mom
        cash_tot = state["cash_ml"] + state["cash_mom"]

        new_equity.append(
            {
                "date": dt_str,
                "nav": round(nav, 2),
                "nav_ml": round(nav_ml, 2),
                "nav_mom": round(nav_mom, 2),
                "cash": round(cash_tot, 2),
                "invested": round(invested, 2),
                "open_slots": len(state["open_positions"]),
                "utilization": round(invested / nav, 4) if nav > 0 else 0.0,
            }
        )

        # 4A. Queue next-morning BUY orders for Sleeve A (ML 22d)
        ml_open = [p for p in state["open_positions"] if p["sleeve"] == SLEEVE_ML]
        ml_slots_free = int(cfg["ml_max_positions"]) - len(ml_open)
        if ml_slots_free > 0 and dt in sig_by_date:
            day_sig = sig_by_date[dt]
            eligible = day_sig[
                (day_sig["p_hit"] >= float(cfg["prob_threshold"]))
                & (day_sig["ev_score"] > 0.0)
                & (day_sig["pred_mae"] >= float(cfg["max_mae_limit"]))
                & (day_sig["med_to_20_cr"].fillna(0.0) >= float(cfg["min_turnover_cr_ml"]))
            ]
            held_ml = {p["symbol"] for p in ml_open}
            sec_ml: dict[str, int] = {}
            for p in ml_open:
                sec_ml[p["sector"]] = sec_ml.get(p["sector"], 0) + 1

            base_slot = nav_ml / int(cfg["ml_max_positions"])
            avail_cash = state["cash_ml"]
            for row in eligible.itertuples(index=False):
                if ml_slots_free <= 0 or avail_cash < base_slot * 0.25:
                    break
                if row.symbol in held_ml or sec_ml.get(row.sector, 0) >= int(cfg["ml_max_per_sector"]):
                    continue
                alloc = min(base_slot, avail_cash)
                ref_c = float(row.ref_close)
                est_qty = int(alloc // (ref_c * (1.0 + 0.0012 + slip)))
                if est_qty <= 0:
                    continue

                state["pending_buys"].append(
                    {
                        "sleeve": SLEEVE_ML,
                        "symbol": row.symbol,
                        "sector": row.sector,
                        "signal_date": dt_str,
                        "ref_close": round(ref_c, 2),
                        "est_qty": est_qty,
                        "alloc_cash": round(alloc, 2),
                        "score": round(float(row.p_hit), 4),
                        "score_label": f"p_hit {float(row.p_hit) * 100:.1f}%",
                        "target_ref": round(ref_c * (1.0 + target_pct), 2),
                        "stop_ref": round(ref_c * (1.0 - stop_pct_ml), 2),
                    }
                )
                held_ml.add(row.symbol)
                sec_ml[row.sector] = sec_ml.get(row.sector, 0) + 1
                avail_cash -= alloc
                ml_slots_free -= 1

        # 4B. Queue next-morning BUY orders for Sleeve B (Mom V4 — includes immediate swap replacements)
        mom_staying = [p for p in mom_open_all if not p.get("exit_next_open")]
        mom_exiting = [p for p in mom_open_all if p.get("exit_next_open")]
        mom_slots_free = int(cfg["mom_max_positions"]) - len(mom_staying)

        if mom_slots_free > 0 and dt in nifty_above_50 and dt in mom_by_date:
            day_mom = mom_by_date[dt]
            eligible = day_mom[
                day_mom["med_to_20_cr"].fillna(float(cfg["min_turnover_cr_mom"])) >= float(cfg["min_turnover_cr_mom"])
            ]
            # Exclude both staying and exiting Mom V4 symbols so we don't re-buy an exiting stock
            blocked_mom = {p["symbol"] for p in mom_open_all}
            sec_mom: dict[str, int] = {}
            for p in mom_staying:
                sec_mom[p["sector"]] = sec_mom.get(p["sector"], 0) + 1

            est_exit_proceeds = sum(
                max(0.0, (p["qty"] * p["last_close"]) - calc_sell_cost(p["qty"] * p["last_close"], slip, dp_charge))
                for p in mom_exiting
            )
            base_slot = nav_mom / int(cfg["mom_max_positions"])
            avail_cash = state["cash_mom"] + est_exit_proceeds
            for row in eligible.itertuples(index=False):
                if mom_slots_free <= 0 or avail_cash < base_slot * 0.25:
                    break
                if row.symbol in blocked_mom or sec_mom.get(row.sector, 0) >= int(cfg["mom_max_per_sector"]):
                    continue
                alloc = min(base_slot, avail_cash)
                ref_c = float(row.close)
                est_qty = int(alloc // (ref_c * (1.0 + 0.0012 + slip)))
                if est_qty <= 0:
                    continue

                state["pending_buys"].append(
                    {
                        "sleeve": SLEEVE_MOM,
                        "symbol": row.symbol,
                        "sector": row.sector,
                        "signal_date": dt_str,
                        "ref_close": round(ref_c, 2),
                        "est_qty": est_qty,
                        "alloc_cash": round(alloc, 2),
                        "score": round(float(row.mom_score), 2),
                        "score_label": f"Mom {float(row.mom_score):.2f}",
                        "target_ref": None,
                        "stop_ref": round(ref_c * (1.0 - stop_pct_mom), 2),
                    }
                )
                blocked_mom.add(row.symbol)
                sec_mom[row.sector] = sec_mom.get(row.sector, 0) + 1
                avail_cash -= alloc
                mom_slots_free -= 1

        state["last_processed_date"] = dt_str
        state["nifty_above_50"] = bool(dt in nifty_above_50)

    state["cash_ml"] = round(state["cash_ml"], 2)
    state["cash_mom"] = round(state["cash_mom"], 2)
    state["cash"] = round(state["cash_ml"] + state["cash_mom"], 2)
    STATE_JSON.write_text(json.dumps(state, indent=2))

    if new_closed:
        c_df = pd.DataFrame(new_closed)
        if LEDGER_CSV.exists():
            c_df = pd.concat([pd.read_csv(LEDGER_CSV), c_df], ignore_index=True)
        c_df.to_csv(LEDGER_CSV, index=False)

    if new_equity:
        e_df = pd.DataFrame(new_equity)
        if EQUITY_CSV.exists():
            e_df = pd.concat([pd.read_csv(EQUITY_CSV), e_df], ignore_index=True).drop_duplicates("date", keep="last")
        e_df.to_csv(EQUITY_CSV, index=False)

    # Render artifacts/daily_orders.md
    inv_ml = sum(p["qty"] * p["last_close"] for p in state["open_positions"] if p["sleeve"] == SLEEVE_ML)
    inv_mom = sum(p["qty"] * p["last_close"] for p in state["open_positions"] if p["sleeve"] == SLEEVE_MOM)
    nav_ml = state["cash_ml"] + inv_ml
    nav_mom = state["cash_mom"] + inv_mom
    nav = nav_ml + nav_mom
    total_ret = (nav / state["initial_capital"]) - 1.0
    ml_ret = (nav_ml / state["initial_capital_ml"]) - 1.0
    mom_ret = (nav_mom / state["initial_capital_mom"]) - 1.0
    ml_wt_pct = (nav_ml / nav * 100.0) if nav > 0 else 50.0
    mom_wt_pct = (nav_mom / nav * 100.0) if nav > 0 else 50.0
    regime = "BULLISH (Nifty > 50 DMA)" if state["nifty_above_50"] else "DEFENSIVE (Nifty < 50 DMA)"

    pending_sells = [p for p in state["open_positions"] if p.get("exit_next_open")]

    lines = [
        f"# Daily Dual-Sleeve V4 Order Sheet — {state['last_processed_date']}",
        f"- **Combined NAV:** ₹{nav:,.2f} (**{total_ret:+.2%}** vs ₹{state['initial_capital']:,.0f}) | **Regime:** {regime} | **Split:** ML {ml_wt_pct:.1f}% / Mom {mom_wt_pct:.1f}% (Guardrail {int(rebal_trigger*100)}%→{int(rebal_target*100)}%)",
        f"- **Sleeve A ({SLEEVE_ML}):** ₹{nav_ml:,.2f} ({ml_ret:+.2%}) | Cash: ₹{state['cash_ml']:,.0f} | Slots: {sum(1 for p in state['open_positions'] if p['sleeve'] == SLEEVE_ML)}/{cfg['ml_max_positions']}",
        f"- **Sleeve B ({SLEEVE_MOM} — 50DMA + ScoreFade 45%):** ₹{nav_mom:,.2f} ({mom_ret:+.2%}) | Cash: ₹{state['cash_mom']:,.0f} | Slots: {sum(1 for p in state['open_positions'] if p['sleeve'] == SLEEVE_MOM)}/{cfg['mom_max_positions']}",
        "",
        "## 1. Pending BUY Orders (Execute Next Session Open)",
    ]
    if not state["pending_buys"]:
        lines.append("_No new BUY orders queued for next morning's open._")
    else:
        lines.extend(
            [
                "| Sleeve | Symbol | Sector | CMP (₹) | Est Qty | Alloc (₹) | Signal | Target / Trail | Stop (-8%) |",
                "|---|---|---|---:|---:|---:|---|---:|---:|",
            ]
        )
        for o in state["pending_buys"]:
            tgt_str = f"₹{o['target_ref']:.2f}" if o.get("target_ref") is not None else "50DMA / SF45%"
            lines.append(
                f"| {o['sleeve']} | **{o['symbol']}** | {o['sector']} | {o['ref_close']:.2f} | {o['est_qty']} | "
                f"₹{o['alloc_cash']:,.0f} | {o.get('score_label', '')} | {tgt_str} | {o['stop_ref']:.2f} |"
            )

    lines.extend(["", "## 2. Pending SELL Orders (Next Session Open — 50 DMA / ScoreFade 45% Exit)"])
    if not pending_sells:
        lines.append("_No pending next-open SELL orders._")
    else:
        lines.extend(
            [
                "| Sleeve | Symbol | Reason | Qty | Entry (₹) | CMP (₹) | 50 DMA (₹) | Mom Score | Unrealized |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for p in pending_sells:
            unr = (p["last_close"] / p["entry_px"]) - 1.0
            dma_s = f"{p['last_sma50']:.2f}" if p.get("last_sma50") is not None else "—"
            sc_s = f"{p['last_mom_score']:.2f}" if p.get("last_mom_score") is not None else "—"
            rsn = p.get("exit_reason") or "sma50_v4_exit"
            lines.append(
                f"| {p['sleeve']} | **{p['symbol']}** | `{rsn}` | {p['qty']} | {p['entry_px']:.2f} | "
                f"{p['last_close']:.2f} | {dma_s} | {sc_s} | {unr:+.2%} |"
            )

    lines.extend(["", "## 3. Active Open Positions"])
    if not state["open_positions"]:
        lines.append("_No open positions._")
    else:
        lines.extend(
            [
                "| Sleeve | Symbol | Entry Date | Days | Qty | Entry (₹) | CMP (₹) | Unrealized | Stop (₹) | Target / Status |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for p in state["open_positions"]:
            unr = (p["last_close"] / p["entry_px"]) - 1.0
            days_str = f"{p['days_held']}/{horizon}" if p["sleeve"] == SLEEVE_ML else f"{p['days_held']}d"
            if p.get("target_px") is not None:
                tgt_col = f"Tgt ₹{p['target_px']:.2f}"
            elif p.get("exit_next_open"):
                rsn = p.get("exit_reason") or "sma50_v4_exit"
                tgt_col = "EXIT (ScoreFade 45%)" if rsn == "score_fade_45" else f"EXIT < 50D (₹{p.get('last_sma50', 0):.2f})"
            elif p.get("last_sma50") is not None:
                streak = int(p.get("below_sma50_streak", 0))
                if streak == 1:
                    tgt_col = f"50D ₹{p['last_sma50']:.2f} (Day 1 < 50D)"
                else:
                    tgt_col = f"50D ₹{p['last_sma50']:.2f}"
            else:
                tgt_col = "50 DMA"
            lines.append(
                f"| {p['sleeve']} | **{p['symbol']}** | {p['entry_date']} | {days_str} | {p['qty']} | "
                f"{p['entry_px']:.2f} | {p['last_close']:.2f} | {unr:+.2%} | {p['stop_px']:.2f} | {tgt_col} |"
            )

    (ARTIFACTS_DIR / "daily_orders.md").write_text("\n".join(lines))
    print(f"Done in {time.time() - t0:.1f}s! Updated Dual-Sleeve V4 ledger & artifacts/daily_orders.md", flush=True)


if __name__ == "__main__":
    main()
