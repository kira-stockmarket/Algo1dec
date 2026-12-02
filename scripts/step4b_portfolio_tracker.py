import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

SIGNALS_PARQUET = Path("data/signals/daily_signals.parquet")
RAW_STOCKS_DIR = Path("data/raw/stocks")
STEP4_CONFIG = Path("artifacts/step4_config.json")
STEP3_CONFIG = Path("artifacts/step3_config.json")

PORTFOLIO_DIR = Path("data/portfolio")
STATE_JSON = PORTFOLIO_DIR / "portfolio_state.json"
LEDGER_CSV = PORTFOLIO_DIR / "trade_ledger.csv"
EQUITY_CSV = PORTFOLIO_DIR / "equity_curve.csv"
ARTIFACTS_DIR = Path("artifacts")

_OHLC_CACHE: dict[str, dict[pd.Timestamp, tuple[float, float, float, float]]] = {}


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


def get_bar(symbol: str, dt: pd.Timestamp) -> tuple[float, float, float, float] | None:
    if symbol not in _OHLC_CACHE:
        p = RAW_STOCKS_DIR / f"{symbol}.parquet"
        if not p.exists():
            _OHLC_CACHE[symbol] = {}
        else:
            df = normalize_dates(pd.read_parquet(p, columns=["date", "open", "high", "low", "close"]))
            df = df.drop_duplicates("date", keep="last")
            _OHLC_CACHE[symbol] = {
                row.date: (float(row.open), float(row.high), float(row.low), float(row.close))
                for row in df.itertuples(index=False)
                if np.isfinite(row.open) and row.open > 0 and np.isfinite(row.close) and row.close > 0
            }
    return _OHLC_CACHE[symbol].get(dt)


def load_config(capital_override: float | None = None) -> dict:
    if STEP4_CONFIG.exists():
        cfg = json.loads(STEP4_CONFIG.read_text())
    elif STEP3_CONFIG.exists():
        s3 = json.loads(STEP3_CONFIG.read_text())
        cfg = {
            "initial_capital": 500_000.0,
            "max_positions": int(s3.get("max_positions", 6)),
            "max_per_sector": int(s3.get("max_per_sector", 2)),
            "prob_threshold": float(s3["selected_threshold"]),
            "max_mae_limit": float(s3["max_mae_limit"]),
            "min_turnover_cr": float(s3["min_turnover_cr"]),
            "target_pct": float(s3["target_pct"]),
            "stop_pct": float(s3["stop_pct"]),
            "horizon_sessions": int(s3["horizon_sessions"]),
            "slippage_one_way": 0.0015,
            "dp_charge": 15.93,
            "trail_breakeven_at": None,
            "inverse_mae_sizing": False,
        }
    else:
        raise FileNotFoundError("Missing step4_config.json and step3_config.json.")

    if capital_override is not None:
        cfg["initial_capital"] = float(capital_override)
    return cfg


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4B: Daily Paper-Trading Portfolio Tracker & Order Sheet.")
    parser.add_argument("--reset", action="store_true", help="Reset paper-trading ledger to fresh starting capital.")
    parser.add_argument("--capital", type=float, default=None)
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Optional replay start date (YYYY-MM-DD, used with --reset, e.g. 2026-10-01).",
    )
    args = parser.parse_args()

    PORTFOLIO_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.capital)
    signals_df = normalize_dates(pd.read_parquet(SIGNALS_PARQUET))
    all_sig_dates = sorted(signals_df["date"].unique())
    latest_date = all_sig_dates[-1]

    if args.reset or not STATE_JSON.exists():
        state = {
            "initial_capital": cfg["initial_capital"],
            "cash": cfg["initial_capital"],
            "last_processed_date": None,
            "open_positions": [],
            "pending_buys": [],
        }
        if args.start_date:
            start_ts = pd.Timestamp(args.start_date).normalize()
            dates_to_process = [d for d in all_sig_dates if d >= start_ts]
            if not dates_to_process:
                dates_to_process = [latest_date]
            print(
                f"Replaying {len(dates_to_process)} session(s) from {dates_to_process[0].date()} to {dates_to_process[-1].date()}...",
                flush=True,
            )
        else:
            dates_to_process = [latest_date]

        if args.reset:
            for f in (LEDGER_CSV, EQUITY_CSV):
                if f.exists():
                    f.unlink()
    else:
        state = json.loads(STATE_JSON.read_text())
        last_dt = pd.Timestamp(state["last_processed_date"]) if state["last_processed_date"] else None
        dates_to_process = [d for d in all_sig_dates if last_dt is None or d > last_dt]

    new_closed: list[dict] = []
    new_equity: list[dict] = []

    slip = float(cfg["slippage_one_way"])
    dp_charge = float(cfg["dp_charge"])
    target_pct = float(cfg["target_pct"])
    stop_pct = float(cfg["stop_pct"])
    horizon = int(cfg["horizon_sessions"])
    trail_be = cfg.get("trail_breakeven_at")

    sig_by_date = {
        dt: grp.sort_values("ev_score", ascending=False)
        for dt, grp in signals_df.loc[signals_df["date"].isin(dates_to_process)].groupby("date")
    }

    for dt in dates_to_process:
        dt_str = str(dt.date())

        # 1. Execute pending BUY orders from prior close at today's Open
        for order in state["pending_buys"]:
            bar = get_bar(order["symbol"], dt)
            if bar is None:
                continue
            open_px = bar[0]
            alloc = min(float(order["alloc_cash"]), state["cash"] * 0.995)
            qty = int(alloc // (open_px * (1.0 + 0.0012 + slip)))
            if qty <= 0:
                continue
            notional = qty * open_px
            buy_cost = calc_buy_cost(notional, slip)
            if notional + buy_cost > state["cash"]:
                continue

            state["cash"] -= notional + buy_cost
            state["open_positions"].append(
                {
                    "symbol": order["symbol"],
                    "sector": order["sector"],
                    "signal_date": order["signal_date"],
                    "entry_date": dt_str,
                    "entry_px": round(open_px, 2),
                    "qty": qty,
                    "buy_cost": round(buy_cost, 2),
                    "stop_px": round(open_px * (1.0 - stop_pct), 2),
                    "target_px": round(open_px * (1.0 + target_pct), 2),
                    "days_held": 0,
                    "last_close": round(open_px, 2),
                    "p_hit": order["p_hit"],
                    "pred_mae": order["pred_mae"],
                    "trailed_be": False,
                }
            )
        state["pending_buys"] = []

        # 2. Mark open positions against today's OHLC and check stops/targets/time exits
        still_open = []
        for pos in state["open_positions"]:
            bar = get_bar(pos["symbol"], dt)
            if bar is None:
                still_open.append(pos)
                continue

            o, h, l, c = bar
            pos["days_held"] += 1
            pos["last_close"] = round(c, 2)
            exit_px, reason = None, None

            if pos["days_held"] == 1:
                if l <= pos["stop_px"]:
                    exit_px, reason = pos["stop_px"], "stop"
                elif h >= pos["target_px"]:
                    exit_px, reason = pos["target_px"], "target"
            else:
                if o <= pos["stop_px"]:
                    exit_px, reason = o, "stop_gap"
                elif o >= pos["target_px"]:
                    exit_px, reason = o, "target_gap"
                elif l <= pos["stop_px"]:
                    exit_px, reason = pos["stop_px"], ("stop_be" if pos["trailed_be"] else "stop")
                elif h >= pos["target_px"]:
                    exit_px, reason = pos["target_px"], "target"

            if exit_px is None and pos["days_held"] >= horizon:
                exit_px, reason = c, "time"

            if exit_px is not None:
                sell_notional = pos["qty"] * exit_px
                sell_cost = calc_sell_cost(sell_notional, slip, dp_charge)
                state["cash"] += sell_notional - sell_cost

                cost_basis = (pos["qty"] * pos["entry_px"]) + pos["buy_cost"]
                net_pnl = (sell_notional - sell_cost) - cost_basis
                new_closed.append(
                    {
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
                if trail_be is not None and not pos["trailed_be"] and h >= pos["entry_px"] * (1.0 + trail_be):
                    pos["stop_px"] = round(max(pos["stop_px"], pos["entry_px"] * 1.005), 2)
                    pos["trailed_be"] = True
                still_open.append(pos)

        state["open_positions"] = still_open

        # 3. Record end-of-day NAV
        invested = sum(p["qty"] * p["last_close"] for p in state["open_positions"])
        nav = state["cash"] + invested
        new_equity.append(
            {
                "date": dt_str,
                "nav": round(nav, 2),
                "cash": round(state["cash"], 2),
                "invested": round(invested, 2),
                "open_slots": len(state["open_positions"]),
                "utilization": round(invested / nav, 4) if nav > 0 else 0.0,
            }
        )

        # 4. Queue next-morning BUY orders from today's signals
        slots_free = int(cfg["max_positions"]) - len(state["open_positions"])
        if slots_free > 0 and dt in sig_by_date:
            day_sig = sig_by_date[dt]
            eligible = day_sig[
                (day_sig["p_hit"] >= float(cfg["prob_threshold"]))
                & (day_sig["ev_score"] > 0.0)
                & (day_sig["pred_mae"] >= float(cfg["max_mae_limit"]))
                & (day_sig["med_to_20_cr"].fillna(0.0) >= float(cfg["min_turnover_cr"]))
            ]
            held_syms = {p["symbol"] for p in state["open_positions"]}
            sec_counts: dict[str, int] = {}
            for p in state["open_positions"]:
                sec_counts[p["sector"]] = sec_counts.get(p["sector"], 0) + 1

            base_slot = nav / int(cfg["max_positions"])
            avail_cash = state["cash"]
            for row in eligible.itertuples(index=False):
                if slots_free <= 0 or avail_cash < base_slot * 0.25:
                    break
                if row.symbol in held_syms or sec_counts.get(row.sector, 0) >= int(cfg["max_per_sector"]):
                    continue

                if cfg.get("inverse_mae_sizing"):
                    scale = float(np.clip(0.08 / max(abs(row.pred_mae), 0.06), 0.50, 1.00))
                    alloc = min(base_slot * scale, avail_cash)
                else:
                    alloc = min(base_slot, avail_cash)

                est_qty = int(alloc // (float(row.ref_close) * (1.0 + 0.0012 + slip)))
                if est_qty <= 0:
                    continue

                state["pending_buys"].append(
                    {
                        "symbol": row.symbol,
                        "sector": row.sector,
                        "signal_date": dt_str,
                        "ref_close": round(float(row.ref_close), 2),
                        "est_qty": est_qty,
                        "alloc_cash": round(alloc, 2),
                        "p_hit": round(float(row.p_hit), 4),
                        "pred_mae": round(float(row.pred_mae), 4),
                        "ev_score": round(float(row.ev_score), 4),
                        "target_ref": round(float(row.ref_close) * (1.0 + target_pct), 2),
                        "stop_ref": round(float(row.ref_close) * (1.0 - stop_pct), 2),
                    }
                )
                held_syms.add(row.symbol)
                sec_counts[row.sector] = sec_counts.get(row.sector, 0) + 1
                avail_cash -= alloc
                slots_free -= 1

        state["last_processed_date"] = dt_str

    state["cash"] = round(state["cash"], 2)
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

    invested = sum(p["qty"] * p["last_close"] for p in state["open_positions"])
    nav = state["cash"] + invested
    total_ret = (nav / state["initial_capital"]) - 1.0

    lines = [
        f"# Daily Paper-Trading Order Sheet — {state['last_processed_date']}",
        f"- **Portfolio NAV:** ₹{nav:,.2f} (**{total_ret:+.2%}** vs ₹{state['initial_capital']:,.0f} start)",
        f"- **Invested:** ₹{invested:,.2f} ({invested / nav:.1%}) | **Free Cash:** ₹{state['cash']:,.2f} | **Open Slots:** {len(state['open_positions'])} / {cfg['max_positions']}",
        "",
        "## 1. Pending BUY Orders (Execute Next Session Open)",
    ]
    if not state["pending_buys"]:
        lines.append("_No new BUY orders queued for next morning's open._")
    else:
        lines.extend(
            [
                "| Symbol | Sector | Ref Close (₹) | Est Qty | Alloc (₹) | `p_hit` | Pred MAE | Target Ref | Stop Ref |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for o in state["pending_buys"]:
            lines.append(
                f"| **{o['symbol']}** | {o['sector']} | {o['ref_close']:.2f} | {o['est_qty']} | "
                f"₹{o['alloc_cash']:,.0f} | {o['p_hit']:.1%} | {o['pred_mae']:.1%} | "
                f"{o['target_ref']:.2f} | {o['stop_ref']:.2f} |"
            )

    lines.extend(["", "## 2. Active Open Positions (GTT Stops & Targets)"])
    if not state["open_positions"]:
        lines.append("_No open positions._")
    else:
        lines.extend(
            [
                "| Symbol | Entry Date | Days | Qty | Entry (₹) | Last (₹) | Unrealized | Stop (₹) | Target (₹) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for p in state["open_positions"]:
            unr = (p["last_close"] / p["entry_px"]) - 1.0
            lines.append(
                f"| **{p['symbol']}** | {p['entry_date']} | {p['days_held']}/{horizon} | {p['qty']} | "
                f"{p['entry_px']:.2f} | {p['last_close']:.2f} | {unr:+.2%} | {p['stop_px']:.2f} | {p['target_px']:.2f} |"
            )

    if LEDGER_CSV.exists():
        hist = pd.read_csv(LEDGER_CSV).tail(10)
        if not hist.empty:
            lines.extend(
                [
                    "",
                    "## 3. Recent Closed Trades (Last 10)",
                    "| Exit Date | Symbol | Days | Entry (₹) | Exit (₹) | Reason | Net Ret | Net P&L (₹) |",
                    "|---|---|---:|---:|---:|---|---:|---:|",
                ]
            )
            for r in hist.itertuples(index=False):
                lines.append(
                    f"| {r.exit_date} | {r.symbol} | {r.days_held} | {r.entry_px:.2f} | "
                    f"{r.exit_px:.2f} | {r.exit_reason} | {r.net_ret:+.2%} | ₹{r.net_pnl:,.0f} |"
                )

    (ARTIFACTS_DIR / "daily_orders.md").write_text("\n".join(lines))
    print(f"Done in {time.time() - t0:.1f}s! Updated artifacts/daily_orders.md", flush=True)


if __name__ == "__main__":
    main()
