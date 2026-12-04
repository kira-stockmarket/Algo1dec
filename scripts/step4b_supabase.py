import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

SIGNALS_PARQUET = Path("data/signals/daily_signals.parquet")
RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
STEP3_CONFIG = Path("artifacts/step3_config.json")


class SupabaseRest:
    """Lightweight PostgREST client using the service_role key."""

    def __init__(self, url: str, service_key: str) -> None:
        self.base_url = url.rstrip("/") + "/rest/v1"
        self.headers = {
            "apikey": service_key,
            "Authorization": f"Bearer {service_key}",
            "Content-Type": "application/json",
            "Prefer": "return=minimal",
        }

    def _check(self, resp: requests.Response, ctx: str) -> None:
        if not resp.ok:
            raise RuntimeError(f"Supabase error ({ctx}) [{resp.status_code}]: {resp.text}")

    def select(self, table: str, params: dict[str, str] | None = None) -> list[dict]:
        resp = requests.get(
            f"{self.base_url}/{table}",
            headers=self.headers,
            params=params or {},
            timeout=30,
        )
        self._check(resp, f"SELECT {table}")
        return resp.json()

    def insert(self, table: str, rows: list[dict], upsert: bool = False) -> None:
        if not rows:
            return
        headers = dict(self.headers)
        if upsert:
            headers["Prefer"] = "resolution=merge-duplicates,return=minimal"
        resp = requests.post(
            f"{self.base_url}/{table}",
            headers=headers,
            json=rows,
            timeout=30,
        )
        self._check(resp, f"INSERT {table}")

    def patch(self, table: str, params: dict[str, str], payload: dict) -> None:
        resp = requests.patch(
            f"{self.base_url}/{table}",
            headers=self.headers,
            params=params,
            json=payload,
            timeout=30,
        )
        self._check(resp, f"PATCH {table}")

    def delete(self, table: str, params: dict[str, str]) -> None:
        resp = requests.delete(
            f"{self.base_url}/{table}",
            headers=self.headers,
            params=params,
            timeout=30,
        )
        self._check(resp, f"DELETE {table}")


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


def load_market_data(
    symbols: list[str],
    sector_map: dict[str, str],
    min_date: pd.Timestamp,
) -> tuple[
    dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]],
    dict[pd.Timestamp, pd.DataFrame],
]:
    """
    Loads OHLCV once for all symbols and builds:
      - ohlc_map[sym][dt] = (open, high, low, close, sma50)
      - mom_by_date[dt]   = Mom V4 Quality Leaders ranked by risk-adjusted momentum
    """
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]] = {}
    mom_chunks: list[pd.DataFrame] = []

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
        if len(df) < 60:
            continue

        high = df["high"].astype(float)
        close = df["close"].astype(float)

        sma50 = close.rolling(50, min_periods=50).mean()
        sma200 = close.rolling(200, min_periods=200).mean()
        high252 = high.rolling(252, min_periods=200).max()
        sessions = np.arange(1, len(df) + 1)

        ret_63d = close.pct_change(63)
        ret_126d = close.pct_change(126)
        vol_6m = close.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)
        mom_score = (0.5 * ret_126d + 0.5 * ret_63d) / (vol_6m + 0.05)

        if has_vol:
            vol = df["volume"].astype(float)
            med_to_20_cr = (close * vol).rolling(20, min_periods=10).median() / 1e7
        else:
            med_to_20_cr = pd.Series(10.0, index=df.index)

        df["sma50"] = sma50
        df["mom_score"] = mom_score
        df["med_to_20_cr"] = med_to_20_cr
        df["is_leader"] = (
            (sessions >= 250)
            & (med_to_20_cr >= 10.0)
            & (close > sma50)
            & (close > sma200)
            & (close >= 0.80 * high252)
            & (ret_126d > 0.0)
        ).fillna(False)

        sub = df.loc[df["date"] >= min_date]
        if sub.empty:
            continue

        ohlc_map[sym] = {
            pd.Timestamp(row.date): (
                float(row.open),
                float(row.high),
                float(row.low),
                float(row.close),
                float(row.sma50) if np.isfinite(row.sma50) else np.nan,
            )
            for row in sub.itertuples(index=False)
            if np.isfinite(row.open) and row.open > 0 and np.isfinite(row.close) and row.close > 0
        }

        lead = sub.loc[
            sub["is_leader"] & np.isfinite(sub["mom_score"]),
            ["date", "close", "mom_score", "med_to_20_cr"],
        ].copy()
        if not lead.empty:
            lead["symbol"] = sym
            lead["sector"] = sector_map.get(sym, "Unknown")
            mom_chunks.append(lead)

    if mom_chunks:
        all_mom = pd.concat(mom_chunks, ignore_index=True)
        mom_by_date = {
            pd.Timestamp(dt): grp.sort_values("mom_score", ascending=False)
            for dt, grp in all_mom.groupby("date")
        }
    else:
        mom_by_date = {}

    return ohlc_map, mom_by_date


def step_sleeve_one_day(
    dt: pd.Timestamp,
    sleeve_name: str,  # "ML 22d" or "Mom V4"
    cash: float,
    open_positions: list[dict],
    pending_orders: list[dict],
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]],
    nifty_above_50: set[pd.Timestamp],
    candidates_df: pd.DataFrame | None,
    max_positions: int,
    max_per_sector: int = 2,
    slippage_one_way: float = 0.0015,
    dp_charge: float = 15.93,
) -> tuple[float, list[dict], list[dict], list[dict], float]:
    """
    Advances one sleeve by a single trading session `dt` using frozen V4 rules.
    Returns: (new_cash, new_open_positions, new_pending_orders, closed_today, sleeve_nav)
    """
    is_ml = sleeve_name == "ML 22d"
    target_pct = 0.20 if is_ml else None
    stop_pct = 0.08
    horizon = 22 if is_ml else None

    closed_today: list[dict] = []

    # 1. Execute pending BUY orders at today's Open
    for order in pending_orders:
        sym = order["symbol"]
        bar = ohlc_map.get(sym, {}).get(dt)
        if bar is None:
            continue

        open_px = bar[0]
        alloc_cash = min(float(order["alloc_cash"]), cash * 0.995)
        if alloc_cash <= open_px * 1.01:
            continue

        qty = int(alloc_cash // (open_px * (1.0 + 0.0012 + slippage_one_way)))
        if qty <= 0:
            continue

        notional = qty * open_px
        buy_cost = calc_buy_cost(notional, slippage_one_way)
        total_debit = notional + buy_cost
        if total_debit > cash:
            qty = int((cash * 0.995) // (open_px * (1.0 + 0.0012 + slippage_one_way)))
            if qty <= 0:
                continue
            notional = qty * open_px
            buy_cost = calc_buy_cost(notional, slippage_one_way)
            total_debit = notional + buy_cost

        cash -= total_debit
        open_positions.append(
            {
                "sleeve": sleeve_name,
                "symbol": sym,
                "sector": order.get("sector", "Unknown"),
                "qty": qty,
                "entry_date": dt.strftime("%Y-%m-%d"),
                "entry_px": round(open_px, 2),
                "buy_cost": round(buy_cost, 2),
                "stop_px": round(open_px * (1.0 - stop_pct), 2),
                "target_px": round(open_px * (1.0 + target_pct), 2) if target_pct is not None else None,
                "days_held": 0,
                "below_sma50_streak": 0,
                "exit_next_open": False,
                "last_close": round(open_px, 2),
            }
        )

    # 2. Evaluate open positions against today's OHLC
    still_open: list[dict] = []
    for pos in open_positions:
        sym = pos["symbol"]
        bar = ohlc_map.get(sym, {}).get(dt)
        if bar is None:
            still_open.append(pos)
            continue

        o, h, l, c, sma50 = bar
        pos["days_held"] = int(pos["days_held"]) + 1
        pos["last_close"] = round(c, 2)
        stop_px = float(pos["stop_px"])
        target_px = float(pos["target_px"]) if pos["target_px"] is not None else None

        exit_px = None
        exit_reason = None

        if pos.get("exit_next_open"):
            exit_px, exit_reason = o, "sma50_v4_exit"
        elif pos["days_held"] == 1:
            if l <= stop_px:
                exit_px, exit_reason = stop_px, "stop"
            elif target_px is not None and h >= target_px:
                exit_px, exit_reason = target_px, "target"
        else:
            if o <= stop_px:
                exit_px, exit_reason = o, "stop_gap"
            elif target_px is not None and o >= target_px:
                exit_px, exit_reason = o, "target_gap"
            elif l <= stop_px:
                exit_px, exit_reason = stop_px, "stop"
            elif target_px is not None and h >= target_px:
                exit_px, exit_reason = target_px, "target"

        if exit_px is None and horizon is not None and pos["days_held"] >= horizon:
            exit_px, exit_reason = c, "time"

        if exit_px is not None:
            qty = int(pos["qty"])
            entry_px = float(pos["entry_px"])
            buy_cost = float(pos.get("buy_cost", 0.0))

            sell_notional = qty * exit_px
            sell_cost = calc_sell_cost(sell_notional, slippage_one_way, dp_charge)
            cash += sell_notional - sell_cost

            gross_buy = qty * entry_px
            net_pnl = (sell_notional - sell_cost) - (gross_buy + buy_cost)
            net_ret = net_pnl / (gross_buy + buy_cost) if (gross_buy + buy_cost) > 0 else 0.0

            closed_today.append(
                {
                    "sleeve": sleeve_name,
                    "symbol": sym,
                    "sector": pos.get("sector", "Unknown"),
                    "qty": qty,
                    "entry_date": pos["entry_date"],
                    "exit_date": dt.strftime("%Y-%m-%d"),
                    "entry_px": round(entry_px, 2),
                    "exit_px": round(exit_px, 2),
                    "days_held": pos["days_held"],
                    "exit_reason": exit_reason,
                    "net_pnl": round(net_pnl, 2),
                    "net_ret": round(net_ret, 5),
                }
            )
        else:
            if not is_ml and np.isfinite(sma50):
                if c < sma50:
                    pos["below_sma50_streak"] = int(pos.get("below_sma50_streak", 0)) + 1
                    if pos["below_sma50_streak"] >= 2 or c <= sma50 * 0.98:
                        pos["exit_next_open"] = True
                else:
                    pos["below_sma50_streak"] = 0
            still_open.append(pos)

    # 3. Compute end-of-day sleeve NAV
    mtm_equity = sum(int(p["qty"]) * float(p["last_close"]) for p in still_open)
    sleeve_nav = cash + mtm_equity

    # 4. Queue next-morning BUY orders
    next_pending: list[dict] = []
    slots_free = max_positions - len(still_open)
    can_buy = slots_free > 0 and (is_ml or dt in nifty_above_50)

    if can_buy and candidates_df is not None and not candidates_df.empty:
        held_symbols = {p["symbol"] for p in still_open}
        sector_counts: dict[str, int] = {}
        for p in still_open:
            sec = p.get("sector", "Unknown")
            sector_counts[sec] = sector_counts.get(sec, 0) + 1

        base_slot_cash = sleeve_nav / max_positions
        avail_cash = cash

        for row in candidates_df.itertuples(index=False):
            if slots_free <= 0 or avail_cash < base_slot_cash * 0.25:
                break
            if row.symbol in held_symbols or sector_counts.get(row.sector, 0) >= max_per_sector:
                continue
            alloc = min(base_slot_cash, avail_cash)
            next_pending.append(
                {
                    "sleeve": sleeve_name,
                    "symbol": row.symbol,
                    "sector": row.sector,
                    "alloc_cash": round(alloc, 2),
                    "signal_date": dt.strftime("%Y-%m-%d"),
                }
            )
            held_symbols.add(row.symbol)
            sector_counts[row.sector] = sector_counts.get(row.sector, 0) + 1
            avail_cash -= alloc
            slots_free -= 1

    return cash, still_open, next_pending, closed_today, sleeve_nav


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4B (Supabase): Daily Multi-Member V4 Portfolio Tracker.")
    parser.add_argument("--slippage-bps", type=float, default=15.0)
    args = parser.parse_args()

    supabase_url = os.environ.get("SUPABASE_URL", "").strip()
    supabase_key = os.environ.get("SUPABASE_SERVICE_KEY", "").strip()
    if not supabase_url or not supabase_key:
        raise EnvironmentError("Missing SUPABASE_URL or SUPABASE_SERVICE_KEY environment variables.")

    sb = SupabaseRest(supabase_url, supabase_key)
    portfolios = sb.select("portfolios", {"is_active": "eq.true", "order": "created_at.asc"})
    if not portfolios:
        print("No active portfolios found in Supabase. Nothing to update.", flush=True)
        return

    print(f"Found {len(portfolios)} active portfolio(s) in Supabase.", flush=True)

    # Load shared market data & signals once for all members
    cfg = json.loads(STEP3_CONFIG.read_text())
    prob_thresh = float(cfg.get("selected_threshold", 0.22))
    max_mae = float(cfg.get("max_mae_limit", -0.095))
    min_to_ml = float(cfg.get("min_turnover_cr", 5.0))
    slip = args.slippage_bps / 10_000.0

    benchmark_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    benchmark_df["sma50"] = benchmark_df["close"].rolling(50, min_periods=50).mean()
    nifty_above_50 = {
        pd.Timestamp(d) for d in benchmark_df.loc[benchmark_df["close"] > benchmark_df["sma50"], "date"]
    }
    all_market_dates = [pd.Timestamp(d) for d in sorted(benchmark_df["date"].unique())]

    signals_df = normalize_dates(pd.read_parquet(SIGNALS_PARQUET))
    ml_filtered = signals_df[
        (signals_df["p_hit"] >= prob_thresh)
        & (signals_df["ev_score"] > 0.0)
        & (signals_df["pred_mae"] >= max_mae)
        & (signals_df["med_to_20_cr"].fillna(0.0) >= min_to_ml)
    ]
    ml_by_date = {
        pd.Timestamp(dt): grp.sort_values("ev_score", ascending=False)[["symbol", "sector"]]
        for dt, grp in ml_filtered.groupby("date")
    }

    sector_map = (
        signals_df.drop_duplicates("symbol", keep="last")
        .set_index("symbol")["sector"]
        .to_dict()
    )

    earliest_needed = min(pd.Timestamp(p["start_date"]) for p in portfolios)
    all_open_pos = sb.select("positions")
    held_extra = {p["symbol"] for p in all_open_pos}
    symbols = sorted(set(signals_df["symbol"].unique()) | held_extra)

    print(f"Loading OHLCV & Mom V4 rankings for {len(symbols)} symbols from {earliest_needed.date()}...", flush=True)
    ohlc_map, mom_by_date = load_market_data(symbols, sector_map, earliest_needed)

    updated_count = 0
    for pf in portfolios:
        pf_id = pf["id"]
        user_id = pf["user_id"]
        pf_name = pf.get("name", pf_id[:8])
        start_dt = pd.Timestamp(pf["start_date"])
        ml_slots = int(pf.get("ml_slots", 6))
        mom_slots = int(pf.get("mom_slots", 10))

        # Check existing equity curve to keep daily runs 100% idempotent
        eq_hist = sb.select(
            "equity_curve",
            {"portfolio_id": f"eq.{pf_id}", "select": "date,nav", "order": "date.asc"},
        )
        if eq_hist:
            last_eq_dt = pd.Timestamp(eq_hist[-1]["date"])
            peak_nav = max(float(r["nav"]) for r in eq_hist)
            dates_to_run = [d for d in all_market_dates if d > last_eq_dt]
        else:
            peak_nav = float(pf["initial_capital"])
            dates_to_run = [d for d in all_market_dates if d >= start_dt]

        if not dates_to_run:
            print(f"  [{pf_name}] Already up to date.", flush=True)
            continue

        # Load current portfolio state
        cash_ml = float(pf["cash_ml"])
        cash_mom = float(pf["cash_mom"])

        pos_rows = sb.select("positions", {"portfolio_id": f"eq.{pf_id}"})
        ml_pos = [p for p in pos_rows if p["sleeve"] == "ML 22d"]
        mom_pos = [p for p in pos_rows if p["sleeve"] == "Mom V4"]

        pend_rows = sb.select("pending_orders", {"portfolio_id": f"eq.{pf_id}"})
        ml_pend = [o for o in pend_rows if o["sleeve"] == "ML 22d"]
        mom_pend = [o for o in pend_rows if o["sleeve"] == "Mom V4"]

        new_trades: list[dict] = []
        new_equity: list[dict] = []

        for dt in dates_to_run:
            cash_ml, ml_pos, ml_pend, ml_closed, ml_nav = step_sleeve_one_day(
                dt=dt,
                sleeve_name="ML 22d",
                cash=cash_ml,
                open_positions=ml_pos,
                pending_orders=ml_pend,
                ohlc_map=ohlc_map,
                nifty_above_50=nifty_above_50,
                candidates_df=ml_by_date.get(dt),
                max_positions=ml_slots,
                slippage_one_way=slip,
            )

            cash_mom, mom_pos, mom_pend, mom_closed, mom_nav = step_sleeve_one_day(
                dt=dt,
                sleeve_name="Mom V4",
                cash=cash_mom,
                open_positions=mom_pos,
                pending_orders=mom_pend,
                ohlc_map=ohlc_map,
                nifty_above_50=nifty_above_50,
                candidates_df=mom_by_date.get(dt),
                max_positions=mom_slots,
                slippage_one_way=slip,
            )

            for tr in ml_closed + mom_closed:
                tr["portfolio_id"] = pf_id
                tr["user_id"] = user_id
                new_trades.append(tr)

            total_cash = cash_ml + cash_mom
            total_nav = ml_nav + mom_nav
            total_invested = max(0.0, total_nav - total_cash)
            peak_nav = max(peak_nav, total_nav)
            dd = (total_nav / peak_nav) - 1.0 if peak_nav > 0 else 0.0

            new_equity.append(
                {
                    "portfolio_id": pf_id,
                    "user_id": user_id,
                    "date": dt.strftime("%Y-%m-%d"),
                    "nav": round(total_nav, 2),
                    "cash": round(total_cash, 2),
                    "invested": round(total_invested, 2),
                    "ml_nav": round(ml_nav, 2),
                    "mom_nav": round(mom_nav, 2),
                    "drawdown": round(dd, 5),
                }
            )

        # Persist updated state to Supabase
        sb.patch(
            "portfolios",
            {"id": f"eq.{pf_id}"},
            {"cash_ml": round(cash_ml, 2), "cash_mom": round(cash_mom, 2)},
        )

        # Sync open positions
        sb.delete("positions", {"portfolio_id": f"eq.{pf_id}"})
        clean_positions = [
            {
                "portfolio_id": pf_id,
                "user_id": user_id,
                "sleeve": p["sleeve"],
                "symbol": p["symbol"],
                "sector": p.get("sector", "Unknown"),
                "qty": int(p["qty"]),
                "entry_date": p["entry_date"],
                "entry_px": float(p["entry_px"]),
                "buy_cost": float(p.get("buy_cost", 0.0)),
                "stop_px": float(p["stop_px"]),
                "target_px": float(p["target_px"]) if p.get("target_px") is not None else None,
                "days_held": int(p["days_held"]),
                "below_sma50_streak": int(p.get("below_sma50_streak", 0)),
                "exit_next_open": bool(p.get("exit_next_open", False)),
                "last_close": float(p["last_close"]),
            }
            for p in ml_pos + mom_pos
        ]
        sb.insert("positions", clean_positions)

        # Sync next-morning pending orders
        sb.delete("pending_orders", {"portfolio_id": f"eq.{pf_id}"})
        clean_pending = [
            {
                "portfolio_id": pf_id,
                "user_id": user_id,
                "sleeve": o["sleeve"],
                "symbol": o["symbol"],
                "sector": o.get("sector", "Unknown"),
                "alloc_cash": float(o["alloc_cash"]),
                "signal_date": o["signal_date"],
            }
            for o in ml_pend + mom_pend
        ]
        sb.insert("pending_orders", clean_pending)

        # Append closed trades & upsert daily NAV rows
        sb.insert("trade_ledger", new_trades)
        sb.insert("equity_curve", new_equity, upsert=True)

        updated_count += 1
        print(
            f"  [{pf_name}] Processed {len(dates_to_run)} day(s) -> "
            f"NAV ₹{new_equity[-1]['nav']:,.0f} | Open: {len(clean_positions)} | "
            f"Pending Buys: {len(clean_pending)} | Closed: {len(new_trades)}",
            flush=True,
        )

    print(f"Done in {time.time() - t0:.1f}s! Updated {updated_count}/{len(portfolios)} portfolio(s).", flush=True)


if __name__ == "__main__":
    main()
