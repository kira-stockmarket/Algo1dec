"""
Step 4F — Complete Exit Ideas Lab (Ideas 1–16 & 18) with Strict 5-Gate Validation

Tests every testable exit idea ONE AT A TIME on standalone Mom V4 (ML 22d unchanged)
using the exact zero-peeking protocol:
  - Baseline: Hard stop -8.5%, 2d/-2% 50 DMA exit, ScoreFade 45% (after >= 5d),
    exact Zerodha delivery costs, close -> next-open execution.
  - Select winning parameter STRICTLY on 2020-2023 (highest CAGR with MaxDD <= 1.0pp worse).
  - Run 2024-2026 holdout ONCE on a fresh capital base.
  - Evaluate all 5 adoption gates (ALL must PASS):
      1. CAGR rises in BOTH 2020-23 and 2024-26 vs. Baseline.
      2. MaxDD is no more than 1.0pp worse in BOTH periods.
      3. Neighbouring parameter settings also beat Baseline (plateau check).
      4. Survives 0.25% (25 bps) one-way slippage stress test in both periods.
      5. Survives removing the top 3 trades (by portfolio return impact) in both periods.

Outputs:
  - artifacts/step4f_exit_ideas_grid.csv
  - artifacts/step4f_exit_ideas_scorecard.csv
  - artifacts/step4f_gap_review_flags.csv
  - artifacts/step4f_exit_ideas_chart.png
"""

from __future__ import annotations

import argparse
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


def load_market_data(
    start_date: str = "2020-01-01",
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], dict[str, str], dict[int, dict[str, np.ndarray]]]:
    sector_map = load_sector_map()

    bench = pd.read_parquet(BENCHMARK_PARQUET)
    b_cols = {c.lower(): c for c in bench.columns}
    bench = bench[[b_cols["date"], b_cols["close"]]].rename(columns={b_cols["date"]: "date", b_cols["close"]: "close"})
    bench = normalize_dates(bench).sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    bench["sma50"] = bench["close"].rolling(50, min_periods=50).mean()
    bench["sma200"] = bench["close"].rolling(200, min_periods=200).mean()
    for n in (15, 20, 25, 30):
        bench[f"ret_{n}d"] = bench["close"].pct_change(n)
    bench = bench[bench["date"] >= pd.Timestamp(start_date)].reset_index(drop=True)

    date_index = pd.DatetimeIndex(bench["date"])
    n_days = len(date_index)

    stocks: dict[str, dict[str, np.ndarray]] = {}
    sector_rets_acc: dict[str, list[pd.Series]] = {}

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

        df["sma15"] = close.rolling(15, min_periods=15).mean()
        df["sma20"] = close.rolling(20, min_periods=20).mean()
        df["sma25"] = close.rolling(25, min_periods=25).mean()
        df["sma30"] = close.rolling(30, min_periods=30).mean()
        df["sma40"] = close.rolling(40, min_periods=40).mean()
        df["sma50"] = close.rolling(50, min_periods=50).mean()
        df["sma200"] = close.rolling(200, min_periods=200).mean()
        df["high252"] = high.rolling(252, min_periods=200).max()
        df["adr14"] = (high - low).rolling(14, min_periods=14).mean()
        df["ret_1d"] = close.pct_change(1)
        for n in (15, 20, 25, 30, 63, 126):
            df[f"ret_{n}d"] = close.pct_change(n)
        df["vol_6m"] = close.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)

        if has_vol:
            vol_s = df["volume"].astype(float)
            df["med_to_cr"] = (close * vol_s).rolling(20, min_periods=10).median() / 1e7
            df["vol_ratio20"] = vol_s / vol_s.rolling(20, min_periods=20).mean()
        else:
            df["med_to_cr"] = 10.0
            df["vol_ratio20"] = np.nan

        df["mom_score"] = (0.50 * df["ret_126d"] + 0.50 * df["ret_63d"]) / (df["vol_6m"] + 0.05)
        df["qualified"] = (
            (df["med_to_cr"] >= 10.0)
            & (close > df["sma50"])
            & (close > df["sma200"])
            & (close >= 0.80 * df["high252"])
            & (df["ret_126d"] > 0.0)
            & np.isfinite(df["mom_score"])
        )

        # Accumulate daily returns for synthetic equal-weight sector indices (Idea 15)
        sec = sector_map.get(sym, "Unknown")
        if sec != "Unknown":
            sector_rets_acc.setdefault(sec, []).append(df.set_index("date")["ret_1d"])

        df = df.set_index("date").reindex(date_index)
        if np.isfinite(df["close"].to_numpy(dtype=float)).sum() < 60:
            continue

        stocks[sym] = {
            "open": df["open"].to_numpy(dtype=float),
            "high": df["high"].to_numpy(dtype=float),
            "low": df["low"].to_numpy(dtype=float),
            "close": df["close"].to_numpy(dtype=float),
            "sma15": df["sma15"].to_numpy(dtype=float),
            "sma20": df["sma20"].to_numpy(dtype=float),
            "sma25": df["sma25"].to_numpy(dtype=float),
            "sma30": df["sma30"].to_numpy(dtype=float),
            "sma40": df["sma40"].to_numpy(dtype=float),
            "sma50": df["sma50"].to_numpy(dtype=float),
            "adr14": df["adr14"].to_numpy(dtype=float),
            "ret_1d": df["ret_1d"].to_numpy(dtype=float),
            "ret_15d": df["ret_15d"].to_numpy(dtype=float),
            "ret_20d": df["ret_20d"].to_numpy(dtype=float),
            "ret_25d": df["ret_25d"].to_numpy(dtype=float),
            "ret_30d": df["ret_30d"].to_numpy(dtype=float),
            "vol_ratio20": df["vol_ratio20"].to_numpy(dtype=float),
            "mom_score": df["mom_score"].to_numpy(dtype=float),
            "qualified": df["qualified"].fillna(False).to_numpy(dtype=bool),
        }

    # Build equal-weight sector index > N-day SMA flags (Idea 15)
    sector_above_ma: dict[int, dict[str, np.ndarray]] = {w: {} for w in (30, 40, 50, 60)}
    for sec, ser_list in sector_rets_acc.items():
        if not ser_list:
            continue
        sec_df = pd.concat(ser_list, axis=1).sort_index()
        ew_ret = sec_df.mean(axis=1).fillna(0.0).clip(-0.20, 0.20)
        ew_idx = (1.0 + ew_ret).cumprod()
        for w in (30, 40, 50, 60):
            ma = ew_idx.rolling(w, min_periods=w).mean()
            flag = (ew_idx >= ma).reindex(date_index).fillna(True).to_numpy(dtype=bool)
            sector_above_ma[w][sec] = flag

    print(f"Loaded {len(stocks)} stocks, {len(sector_rets_acc)} sectors across {n_days} days ({date_index[0].date()} -> {date_index[-1].date()}).")
    return bench, stocks, sector_map, sector_above_ma


def precompute_daily_rankings(n_days: int, stocks: dict[str, dict[str, np.ndarray]]) -> list[list[tuple[float, str]]]:
    daily_ranked: list[list[tuple[float, str]]] = []
    syms = list(stocks.keys())
    for i in range(n_days):
        day_list = [(float(stocks[sym]["mom_score"][i]), sym) for sym in syms if stocks[sym]["qualified"][i]]
        day_list.sort(key=lambda x: x[0], reverse=True)
        daily_ranked.append(day_list)
    return daily_ranked


def run_mom_v4_window(
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sector_map: dict[str, str],
    sector_above_ma: dict[int, dict[str, np.ndarray]],
    daily_ranked: list[list[tuple[float, str]]],
    start_idx: int,
    end_idx: int,
    cfg: dict,
    hard_stop_pct: float = 0.085,
    stop_mode: str = "close_next_open",
    initial_capital: float = 250_000.0,
    max_slots: int = 10,
    max_per_sector: int = 2,
    min_hold_days: int = 5,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
    cash_yield_pa: float = 0.06,
    record_gap_flags: bool = False,
) -> dict:
    be_trigger = cfg.get("be_trigger_ret")                 # Idea 1
    stage1_sl = cfg.get("stage1_sl")                       # Idea 2
    stage2_sl = cfg.get("stage2_sl")                       # Idea 2
    vol_stop_k = cfg.get("vol_stop_k")                     # Idea 3
    atr_act = cfg.get("atr_trail_act")                     # Idea 4
    atr_mult = cfg.get("atr_trail_mult")                   # Idea 4
    pct_trail_act = cfg.get("pct_trail_act")               # Idea 5
    pct_trail_dd = cfg.get("pct_trail_dd")                 # Idea 5
    fast_ma_win = cfg.get("fast_ma_winners_win")           # Idea 6
    dma50_days = int(cfg.get("dma50_days", 2))             # Idea 7
    dma50_buf = float(cfg.get("dma50_buf", 0.02))          # Idea 7
    part_t1 = cfg.get("partial_t1")                        # Idea 8
    part_t2 = cfg.get("partial_t2")                        # Idea 8
    dm_days = cfg.get("dead_money_days")                   # Idea 9
    dm_band = float(cfg.get("dead_money_band", 0.03))      # Idea 9
    time_cap_d = cfg.get("time_cap_days")                  # Idea 10
    sf_ratio = cfg.get("score_fade_ratio", 0.45)           # Idea 11a
    sf_confirm_days = int(cfg.get("sf_confirm_days", 1))   # Idea 11b
    rs_win = cfg.get("rs_exit_win")                        # Idea 12
    mkt_200_tight = cfg.get("mkt_200_tighten")             # Idea 13
    sec_ma_win = cfg.get("sector_ma_win")                  # Idea 15
    replace_only = bool(cfg.get("sf_replace_only", False)) # Idea 16
    vol_drop_pct = cfg.get("vol_drop_pct")                 # Idea 18

    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    bench_below_200 = (bench["close"] < bench["sma200"]).fillna(False).to_numpy(dtype=bool)
    bench_rets = {n: bench[f"ret_{n}d"].to_numpy(dtype=float) for n in (15, 20, 25, 30)}
    dates = pd.DatetimeIndex(bench["date"])
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0
    sell_var_rate = 0.0010 + 0.000035 * 1.18 + slippage

    cash = initial_capital
    positions: dict[str, dict] = {}
    pending_buys: list[tuple[str, float]] = []
    trades: list[dict] = []
    gap_flags: list[dict] = []

    win_len = end_idx - start_idx + 1
    nav = np.zeros(win_len, dtype=float)
    win_dates = dates[start_idx : end_idx + 1]

    for step, i in enumerate(range(start_idx, end_idx + 1)):
        if step > 0 and cash > 0:
            cash *= 1.0 + daily_cash_rate

        open_eq_pre = cash + sum(
            p["qty"] * (stocks[s]["open"][i] if np.isfinite(stocks[s]["open"][i]) and stocks[s]["open"][i] > 0 else p["entry_px"])
            for s, p in positions.items()
        )

        # 1A. Execute pending next-open EXITS (full or partial) first
        for sym in list(positions.keys()):
            pos = positions[sym]
            if not pos["pending_exit"] and pos["pending_partial_qty"] <= 0:
                continue
            o = stocks[sym]["open"][i]
            if not np.isfinite(o) or o <= 0:
                continue

            if pos["pending_exit"]:
                sell_qty = pos["qty"]
                rsn = pos["exit_reason"]
            else:
                sell_qty = min(pos["qty"], pos["pending_partial_qty"])
                rsn = pos["pending_partial_reason"]
                pos["pending_partial_qty"] = 0
                pos["pending_partial_reason"] = ""

            if sell_qty <= 0:
                continue

            orig_qty = pos["qty"]
            sell_notional = sell_qty * o
            sell_cost = calc_sell_cost(sell_notional, slippage, dp_charge)
            net_proceeds = sell_notional - sell_cost
            cash += net_proceeds

            alloc_buy_cost = pos["buy_cost"] * (sell_qty / orig_qty)
            cost_basis = sell_qty * pos["entry_px"] + alloc_buy_cost
            net_pnl = net_proceeds - cost_basis
            ret_net_pct = (net_pnl / cost_basis) * 100.0 if cost_basis > 0 else 0.0
            base_eq = max(open_eq_pre - net_pnl, 1.0)

            if record_gap_flags and o < pos["stop_px"] and ret_net_pct <= -10.0:
                gap_flags.append(
                    {
                        "symbol": sym,
                        "entry_date": str(dates[pos["entry_idx"]].date()),
                        "exit_date": str(dates[i].date()),
                        "entry_px": round(pos["entry_px"], 2),
                        "stop_px": round(pos["stop_px"], 2),
                        "open_px": round(o, 2),
                        "gap_loss_net_pct": round(ret_net_pct, 2),
                        "exit_reason": rsn,
                    }
                )

            trades.append(
                {
                    "symbol": sym,
                    "entry_date": str(dates[pos["entry_idx"]].date()),
                    "exit_date": str(dates[i].date()),
                    "hold_days": i - pos["entry_idx"],
                    "net_pnl": round(net_pnl, 2),
                    "ret_net_pct": round(ret_net_pct, 2),
                    "port_mult": (base_eq + net_pnl) / base_eq,
                    "exit_reason": rsn,
                }
            )
            pos["buy_cost"] -= alloc_buy_cost
            pos["qty"] -= sell_qty
            if pos["qty"] <= 0 or pos["pending_exit"]:
                del positions[sym]

        # 1B. Execute pending next-open BUYS
        if pending_buys:
            eq_open = cash + sum(
                p["qty"] * (stocks[s]["open"][i] if np.isfinite(stocks[s]["open"][i]) and stocks[s]["open"][i] > 0 else p["entry_px"])
                for s, p in positions.items()
            )
            slot_budget = eq_open / max_slots
            for sym, _ in pending_buys:
                if len(positions) >= max_slots or sym in positions or sym not in stocks:
                    continue
                o = stocks[sym]["open"][i]
                if not np.isfinite(o) or o <= 0:
                    continue

                # Idea 3: Volatility stop (K * ADR14) with equal ₹ risk per trade
                if vol_stop_k is not None:
                    adr_prev = stocks[sym]["adr14"][i - 1] if i > 0 else stocks[sym]["adr14"][i]
                    if np.isfinite(adr_prev) and adr_prev > 0:
                        stop_dist = vol_stop_k * adr_prev
                        risk_rupees = slot_budget * hard_stop_pct
                        target_qty = int(risk_rupees // stop_dist)
                        max_notional = min(slot_budget * 1.5, cash * 0.995)
                        max_qty = int(max_notional // (o * (1.0 + 0.0012 + slippage)))
                        qty = min(target_qty, max_qty)
                        init_stop_px = max(0.01, o - stop_dist)
                    else:
                        alloc = min(slot_budget, cash * 0.995)
                        qty = int(alloc // (o * (1.0 + 0.0012 + slippage)))
                        init_stop_px = o * (1.0 - hard_stop_pct)
                else:
                    alloc = min(slot_budget, cash * 0.995)
                    qty = int(alloc // (o * (1.0 + 0.0012 + slippage)))
                    init_stop_px = o * (1.0 - hard_stop_pct)

                if qty <= 0:
                    continue
                notional = qty * o
                buy_cost = calc_buy_cost(notional, slippage)
                if notional + buy_cost > cash:
                    continue
                cash -= notional + buy_cost
                be_px = (notional + buy_cost + dp_charge) / (qty * (1.0 - sell_var_rate))
                positions[sym] = {
                    "qty": qty,
                    "init_qty": qty,
                    "entry_px": o,
                    "entry_idx": i,
                    "buy_cost": buy_cost,
                    "stop_px": init_stop_px,
                    "be_px": be_px,
                    "be_active": False,
                    "atr_trail_active": False,
                    "pct_trail_active": False,
                    "fast_ma_active": False,
                    "part1_done": False,
                    "part2_done": False,
                    "highest_close": o,
                    "below_dma_streak": 0,
                    "below_fast_ma_streak": 0,
                    "sf_streak": 0,
                    "pending_exit": False,
                    "exit_reason": "",
                    "pending_partial_qty": 0,
                    "pending_partial_reason": "",
                }
            pending_buys = []

        # 2. Evaluate Stops & Exit Rules on Open Positions
        for sym in list(positions.keys()):
            pos = positions[sym]
            s = stocks[sym]
            o, l, c = s["open"][i], s["low"][i], s["close"][i]
            if not np.isfinite(c):
                continue

            eff_stop_px = pos["stop_px"]
            if mkt_200_tight is not None and bench_below_200[i]:
                eff_stop_px = max(eff_stop_px, pos["entry_px"] * (1.0 - max(0.01, hard_stop_pct - mkt_200_tight)))

            if record_gap_flags and np.isfinite(o) and o < eff_stop_px and stop_mode == "intraday_gtt":
                est_ret = (o / pos["entry_px"] - 1.0) * 100.0
                if est_ret <= -10.0:
                    gap_flags.append(
                        {
                            "symbol": sym,
                            "entry_date": str(dates[pos["entry_idx"]].date()),
                            "exit_date": str(dates[i].date()),
                            "entry_px": round(pos["entry_px"], 2),
                            "stop_px": round(eff_stop_px, 2),
                            "open_px": round(o, 2),
                            "gap_loss_net_pct": round(est_ret, 2),
                            "exit_reason": "STOP_GAP",
                        }
                    )

            if stop_mode == "intraday_gtt" and np.isfinite(l) and l <= eff_stop_px:
                fill_px = min(o, eff_stop_px) if np.isfinite(o) else eff_stop_px
                rsn = "STOP_GAP" if (np.isfinite(o) and o <= eff_stop_px) else "HARD_SL"
                sell_notional = pos["qty"] * fill_px
                sell_cost = calc_sell_cost(sell_notional, slippage, dp_charge)
                net_proceeds = sell_notional - sell_cost
                cash += net_proceeds
                cost_basis = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_pnl = net_proceeds - cost_basis
                ret_net_pct = (net_pnl / cost_basis) * 100.0 if cost_basis > 0 else 0.0
                base_eq = max(open_eq_pre - net_pnl, 1.0)
                trades.append(
                    {
                        "symbol": sym,
                        "entry_date": str(dates[pos["entry_idx"]].date()),
                        "exit_date": str(dates[i].date()),
                        "hold_days": i - pos["entry_idx"],
                        "net_pnl": round(net_pnl, 2),
                        "ret_net_pct": round(ret_net_pct, 2),
                        "port_mult": (base_eq + net_pnl) / base_eq,
                        "exit_reason": rsn,
                    }
                )
                del positions[sym]
                continue

            est_sell_notional = pos["qty"] * c
            est_sell_cost = calc_sell_cost(est_sell_notional, slippage, dp_charge)
            cost_basis = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
            close_net_ret = (est_sell_notional - est_sell_cost - cost_basis) / cost_basis if cost_basis > 0 else 0.0
            hold_days = i - pos["entry_idx"]

            if c > pos["highest_close"]:
                pos["highest_close"] = c

            if stop_mode == "close_next_open" and c <= eff_stop_px:
                pos["pending_exit"] = True
                pos["exit_reason"] = "BE_STOP_EOD" if pos["be_active"] else "HARD_SL_EOD"
                continue

            # Idea 1: Break-even stop
            if be_trigger is not None and (not pos["be_active"]) and close_net_ret >= be_trigger:
                pos["be_active"] = True
                pos["stop_px"] = max(pos["stop_px"], pos["be_px"])

            # Idea 2: Staged stop
            if stage1_sl is not None and close_net_ret >= 0.05:
                pos["stop_px"] = max(pos["stop_px"], pos["entry_px"] * (1.0 + stage1_sl))
            if stage2_sl is not None and close_net_ret >= 0.15:
                pos["stop_px"] = max(pos["stop_px"], pos["entry_px"] * (1.0 + stage2_sl))

            # Idea 4: Trailing ADR14 exit for big winners (>= +25%)
            if atr_act is not None and atr_mult is not None:
                if (not pos["atr_trail_active"]) and close_net_ret >= atr_act:
                    pos["atr_trail_active"] = True
                if pos["atr_trail_active"]:
                    adr14 = s["adr14"][i]
                    if np.isfinite(adr14) and c < (pos["highest_close"] - atr_mult * adr14):
                        pos["pending_exit"] = True
                        pos["exit_reason"] = "ADR14_TRAIL_EXIT"
                        continue

            # Idea 5: Percentage trail for winners (>= +20%)
            if pct_trail_act is not None and pct_trail_dd is not None:
                if (not pos["pct_trail_active"]) and close_net_ret >= pct_trail_act:
                    pos["pct_trail_active"] = True
                if pos["pct_trail_active"] and c <= pos["highest_close"] * (1.0 - pct_trail_dd):
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "PCT_TRAIL_EXIT"
                    continue

            # Idea 6: Faster MA exit (15/20/30/40d) for winners > +20%
            if fast_ma_win is not None:
                if (not pos["fast_ma_active"]) and close_net_ret >= 0.20:
                    pos["fast_ma_active"] = True
                if pos["fast_ma_active"]:
                    fma = s[f"sma{fast_ma_win}"][i]
                    if np.isfinite(fma):
                        if c < fma:
                            pos["below_fast_ma_streak"] += 1
                            if pos["below_fast_ma_streak"] >= dma50_days or c < (1.0 - dma50_buf) * fma:
                                pos["pending_exit"] = True
                                pos["exit_reason"] = f"SMA{fast_ma_win}_WIN_EXIT"
                                continue
                        else:
                            pos["below_fast_ma_streak"] = 0

            # Idea 7 (and baseline): 50 DMA exit
            ma_now = s["sma50"][i]
            if np.isfinite(ma_now):
                if c < ma_now:
                    pos["below_dma_streak"] += 1
                    deep_below = (dma50_buf > 0.0) and (c < (1.0 - dma50_buf) * ma_now)
                    if pos["below_dma_streak"] >= dma50_days or deep_below:
                        pos["pending_exit"] = True
                        pos["exit_reason"] = "50DMA_EXIT"
                        continue
                else:
                    pos["below_dma_streak"] = 0

            # Idea 8: Partial profit booking (1/3 at +T1, 1/3 at +T2)
            if part_t1 is not None and (not pos["part1_done"]) and close_net_ret >= part_t1 and pos["qty"] >= 3:
                pos["part1_done"] = True
                pos["pending_partial_qty"] = max(1, pos["init_qty"] // 3)
                pos["pending_partial_reason"] = f"PARTIAL_1_{int(part_t1*100)}"
            elif part_t2 is not None and (not pos["part2_done"]) and close_net_ret >= part_t2 and pos["qty"] >= 2:
                pos["part2_done"] = True
                pos["pending_partial_qty"] = max(1, min(pos["qty"] - 1, pos["init_qty"] // 3))
                pos["pending_partial_reason"] = f"PARTIAL_2_{int(part_t2*100)}"

            # Idea 9: Dead-money exit
            if dm_days is not None and hold_days >= dm_days and (-dm_band <= close_net_ret <= dm_band):
                pos["pending_exit"] = True
                pos["exit_reason"] = "DEAD_MONEY_EXIT"
                continue

            # Idea 10: Time cap
            if time_cap_d is not None and hold_days >= time_cap_d and close_net_ret <= 0.10:
                pos["pending_exit"] = True
                pos["exit_reason"] = "TIME_CAP_EXIT"
                continue

            # Idea 12: Relative-strength exit (stock < bench over N days AND close < N-day SMA)
            if rs_win is not None and hold_days >= min_hold_days:
                s_ret = s[f"ret_{rs_win}d"][i]
                b_ret = bench_rets[rs_win][i]
                s_ma = s[f"sma{rs_win}"][i]
                if np.isfinite(s_ret) and np.isfinite(b_ret) and np.isfinite(s_ma):
                    if (s_ret < b_ret) and (c < s_ma):
                        pos["pending_exit"] = True
                        pos["exit_reason"] = f"RS_{rs_win}D_EXIT"
                        continue

            # Idea 15: Sector index below its N-day SMA
            if sec_ma_win is not None:
                sec = sector_map.get(sym, "Unknown")
                if sec in sector_above_ma[sec_ma_win] and (not sector_above_ma[sec_ma_win][sec][i]):
                    pos["pending_exit"] = True
                    pos["exit_reason"] = f"SECTOR_SMA{sec_ma_win}_EXIT"
                    continue

            # Idea 18: Volume-based drop exit (>X% drop on >2x 20-day avg volume)
            if vol_drop_pct is not None:
                r1 = s["ret_1d"][i]
                vr = s["vol_ratio20"][i]
                if np.isfinite(r1) and np.isfinite(vr) and (r1 <= -vol_drop_pct) and (vr >= 2.0):
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "VOL_DROP_EXIT"
                    continue

        # 3. EOD ScoreFade Exit (Ideas 11a, 11b, 16)
        ranked_today = daily_ranked[i]
        if sf_ratio is not None:
            top_repl_score = 0.0
            repl_ready = False
            for sc, cand_sym in ranked_today:
                if cand_sym not in positions:
                    top_repl_score = sc
                    repl_ready = bool(nifty_ok[i]) and (sc > 0.0)
                    break

            for sym, pos in positions.items():
                if pos["pending_exit"] or (i - pos["entry_idx"]) < min_hold_days:
                    continue
                cur_score = stocks[sym]["mom_score"][i]
                faded = (
                    (not np.isfinite(cur_score))
                    or (cur_score <= 0.0)
                    or (top_repl_score > 0.0 and cur_score < sf_ratio * top_repl_score)
                )
                if faded:
                    pos["sf_streak"] += 1
                else:
                    pos["sf_streak"] = 0

                if pos["sf_streak"] >= sf_confirm_days:
                    if replace_only:
                        if repl_ready and (not np.isfinite(cur_score) or top_repl_score > cur_score):
                            pos["pending_exit"] = True
                            pos["exit_reason"] = "SCORE_FADE_REPL"
                    else:
                        pos["pending_exit"] = True
                        pos["exit_reason"] = "SCORE_FADE_45"

        # 4. EOD NAV
        nav[step] = cash + sum(
            p["qty"] * (stocks[s]["close"][i] if np.isfinite(stocks[s]["close"][i]) else p["entry_px"])
            for s, p in positions.items()
        )

        # 5. EOD Entry Scan (Nifty > 50 DMA)
        if i == end_idx or not nifty_ok[i]:
            continue

        staying = {sym for sym, p in positions.items() if not p["pending_exit"]}
        open_slots = max_slots - len(staying)
        if open_slots > 0:
            sec_counts: dict[str, int] = {}
            for sym in staying:
                sec = sector_map.get(sym, "Unknown")
                if sec != "Unknown":
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
            chosen: list[tuple[str, float]] = []
            for sc_val, sym in ranked_today:
                if sym in positions:
                    continue
                sec = sector_map.get(sym, "Unknown")
                if sec != "Unknown" and sec_counts.get(sec, 0) >= max_per_sector:
                    continue
                chosen.append((sym, sc_val))
                if sec != "Unknown":
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
                if len(chosen) >= open_slots:
                    break
            pending_buys = chosen

    return {
        "nav": pd.Series(nav, index=win_dates),
        "trades_df": pd.DataFrame(trades),
        "gap_flags_df": pd.DataFrame(gap_flags),
    }


def calc_metrics(res: dict) -> dict:
    nav = res["nav"]
    tr = res["trades_df"]
    yrs = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    total_mult = float(nav.iloc[-1] / nav.iloc[0])
    cagr = (total_mult ** (1.0 / yrs) - 1.0) * 100.0
    rets = nav.pct_change().fillna(0.0)
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1.0).min()) * 100.0

    cagr_ex_top3 = cagr
    if not tr.empty and len(tr) > 3:
        top3 = tr.nlargest(3, "port_mult")
        top3_mult = float(np.prod(top3["port_mult"].clip(lower=1.0).to_numpy()))
        adj_mult = max(total_mult / top3_mult, 1e-6)
        cagr_ex_top3 = (adj_mult ** (1.0 / yrs) - 1.0) * 100.0

    return {
        "cagr_pct": round(cagr, 2),
        "max_dd_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "cagr_ex_top3_pct": round(cagr_ex_top3, 2),
        "trades": len(tr),
        "win_rate_pct": round(float((tr["net_pnl"] > 0).mean()) * 100.0, 1) if len(tr) else 0.0,
    }


def evaluate_idea(
    idea_name: str,
    variants: list[tuple[str, dict]],
    base_cfg: dict,
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sector_map: dict[str, str],
    sector_above_ma: dict[int, dict[str, np.ndarray]],
    daily_ranked: list[list[tuple[float, str]]],
    bounds: tuple[int, int, int, int, int, int],
    args: argparse.Namespace,
    base_cache: dict[tuple[str, float], dict],
) -> tuple[list[dict], dict]:
    train_s, train_e, oos_s, oos_e, full_s, full_e = bounds

    def run_all_3(cfg: dict, slip: float) -> dict:
        m_tr = calc_metrics(
            run_mom_v4_window(
                bench, stocks, sector_map, sector_above_ma, daily_ranked, train_s, train_e, cfg,
                hard_stop_pct=args.hard_stop, stop_mode=args.stop_mode, initial_capital=args.capital, slippage=slip,
            )
        )
        m_oo = calc_metrics(
            run_mom_v4_window(
                bench, stocks, sector_map, sector_above_ma, daily_ranked, oos_s, oos_e, cfg,
                hard_stop_pct=args.hard_stop, stop_mode=args.stop_mode, initial_capital=args.capital, slippage=slip,
            )
        )
        m_fu = calc_metrics(
            run_mom_v4_window(
                bench, stocks, sector_map, sector_above_ma, daily_ranked, full_s, full_e, cfg,
                hard_stop_pct=args.hard_stop, stop_mode=args.stop_mode, initial_capital=args.capital, slippage=slip,
            )
        )
        return {"train": m_tr, "oos": m_oo, "full": m_fu}

    b_key = (str(sorted(base_cfg.items())), args.slippage)
    if b_key not in base_cache:
        base_cache[b_key] = run_all_3(base_cfg, args.slippage)
    base_res = base_cache[b_key]

    grid_rows: list[dict] = [
        {
            "idea": idea_name,
            "variant": "Baseline",
            "train_20_23_cagr": base_res["train"]["cagr_pct"],
            "train_20_23_dd": base_res["train"]["max_dd_pct"],
            "train_ex_top3": base_res["train"]["cagr_ex_top3_pct"],
            "oos_24_26_cagr": base_res["oos"]["cagr_pct"],
            "oos_24_26_dd": base_res["oos"]["max_dd_pct"],
            "oos_ex_top3": base_res["oos"]["cagr_ex_top3_pct"],
            "full_cagr": base_res["full"]["cagr_pct"],
            "full_dd": base_res["full"]["max_dd_pct"],
            "full_trades": base_res["full"]["trades"],
        }
    ]

    var_results: dict[str, dict] = {}
    var_cfgs: dict[str, dict] = {}
    var_labels = [lbl for lbl, _ in variants]

    for lbl, cfg in variants:
        res = run_all_3(cfg, args.slippage)
        var_results[lbl] = res
        var_cfgs[lbl] = cfg
        grid_rows.append(
            {
                "idea": idea_name,
                "variant": lbl,
                "train_20_23_cagr": res["train"]["cagr_pct"],
                "train_20_23_dd": res["train"]["max_dd_pct"],
                "train_ex_top3": res["train"]["cagr_ex_top3_pct"],
                "oos_24_26_cagr": res["oos"]["cagr_pct"],
                "oos_24_26_dd": res["oos"]["max_dd_pct"],
                "oos_ex_top3": res["oos"]["cagr_ex_top3_pct"],
                "full_cagr": res["full"]["cagr_pct"],
                "full_dd": res["full"]["max_dd_pct"],
                "full_trades": res["full"]["trades"],
            }
        )

    elig = [lbl for lbl in var_labels if var_results[lbl]["train"]["max_dd_pct"] >= base_res["train"]["max_dd_pct"] - 1.0]
    pool = elig if elig else var_labels
    chosen_lbl = max(pool, key=lambda lbl: var_results[lbl]["train"]["cagr_pct"])
    chosen = var_results[chosen_lbl]

    bs_key = (str(sorted(base_cfg.items())), args.stress_slippage)
    if bs_key not in base_cache:
        base_cache[bs_key] = run_all_3(base_cfg, args.stress_slippage)
    base_s = base_cache[bs_key]
    ch_s = run_all_3(var_cfgs[chosen_lbl], args.stress_slippage)

    g1 = (chosen["train"]["cagr_pct"] > base_res["train"]["cagr_pct"]) and (chosen["oos"]["cagr_pct"] > base_res["oos"]["cagr_pct"])
    g2 = (chosen["train"]["max_dd_pct"] >= base_res["train"]["max_dd_pct"] - 1.0) and (chosen["oos"]["max_dd_pct"] >= base_res["oos"]["max_dd_pct"] - 1.0)

    idx_c = var_labels.index(chosen_lbl)
    neighbours = [var_labels[j] for j in (idx_c - 1, idx_c + 1) if 0 <= j < len(var_labels)]
    g3 = all(
        (var_results[nb]["train"]["cagr_pct"] > base_res["train"]["cagr_pct"])
        and (var_results[nb]["oos"]["cagr_pct"] > base_res["oos"]["cagr_pct"])
        and (var_results[nb]["train"]["max_dd_pct"] >= base_res["train"]["max_dd_pct"] - 1.0)
        and (var_results[nb]["oos"]["max_dd_pct"] >= base_res["oos"]["max_dd_pct"] - 1.0)
        for nb in neighbours
    )
    g4 = (ch_s["train"]["cagr_pct"] > base_s["train"]["cagr_pct"]) and (ch_s["oos"]["cagr_pct"] > base_s["oos"]["cagr_pct"])
    g5 = (chosen["train"]["cagr_ex_top3_pct"] > base_res["train"]["cagr_ex_top3_pct"]) and (chosen["oos"]["cagr_ex_top3_pct"] > base_res["oos"]["cagr_ex_top3_pct"])

    all_pass = g1 and g2 and g3 and g4 and g5
    scorecard = {
        "idea": idea_name,
        "selected_20_23": chosen_lbl,
        "base_cagr_tr_oo": f"{base_res['train']['cagr_pct']:.1f}% / {base_res['oos']['cagr_pct']:.1f}%",
        "sel_cagr_tr_oo": f"{chosen['train']['cagr_pct']:.1f}% / {chosen['oos']['cagr_pct']:.1f}%",
        "base_dd_tr_oo": f"{base_res['train']['max_dd_pct']:.1f}% / {base_res['oos']['max_dd_pct']:.1f}%",
        "sel_dd_tr_oo": f"{chosen['train']['max_dd_pct']:.1f}% / {chosen['oos']['max_dd_pct']:.1f}%",
        "g1_cagr": "PASS" if g1 else "FAIL",
        "g2_maxdd": "PASS" if g2 else "FAIL",
        "g3_neighbours": "PASS" if g3 else "FAIL",
        "g4_slip25": "PASS" if g4 else "FAIL",
        "g5_ex_top3": "PASS" if g5 else "FAIL",
        "verdict": "PROMOTE_3_6M_SHADOW" if all_pass else "REJECT",
    }
    return grid_rows, scorecard


def plot_master_scorecard(sc_df: pd.DataFrame, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(14, max(5.5, 0.55 * len(sc_df) + 2.5)))

    y = np.arange(len(sc_df))
    deltas_tr, deltas_oo = [], []
    for r in sc_df.itertuples(index=False):
        b_tr, b_oo = [float(x.strip().replace("%", "")) for x in r.base_cagr_tr_oo.split("/")]
        s_tr, s_oo = [float(x.strip().replace("%", "")) for x in r.sel_cagr_tr_oo.split("/")]
        deltas_tr.append(s_tr - b_tr)
        deltas_oo.append(s_oo - b_oo)

    h = 0.36
    ax.barh(y - h / 2, deltas_tr, height=h, label="Train 2020–23 CAGR Delta vs Baseline (pp)", color="#29b6f6")
    ax.barh(y + h / 2, deltas_oo, height=h, label="Holdout 2024–26 CAGR Delta vs Baseline (pp)", color="#00e676")
    ax.axvline(0, color="#ffffff", linewidth=1.0, alpha=0.6)

    labels = [f"{r.idea} ({r.selected_20_23})  [{r.verdict}]" for r in sc_df.itertuples(index=False)]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("CAGR Improvement vs Baseline (percentage points)")
    ax.set_title("Step 4F: Complete Exit Ideas Lab — 5-Gate Validation Delta (Train vs Holdout)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4F: Complete Exit Ideas Lab (5-Gate Validation).")
    parser.add_argument(
        "--suite",
        choices=["all_remaining", "all_ideas", "batch1_only"],
        default="all_remaining",
        help="all_remaining = Ideas 2,3,5,6,8,10,11a,11b,12,13,15,16,18 (+14 gap audit); all_ideas = includes 1,4,7,9 too.",
    )
    parser.add_argument("--capital", type=float, default=250_000.0)
    parser.add_argument("--hard-stop", type=float, default=0.085)
    parser.add_argument("--stop-mode", choices=["close_next_open", "intraday_gtt"], default="close_next_open")
    parser.add_argument("--slippage", type=float, default=0.0015)
    parser.add_argument("--stress-slippage", type=float, default=0.0025)
    args = parser.parse_args()

    bench, stocks, sector_map, sector_above_ma = load_market_data("2020-01-01")
    daily_ranked = precompute_daily_rankings(len(bench), stocks)
    dates = pd.DatetimeIndex(bench["date"])

    train_mask = (dates >= pd.Timestamp("2020-01-01")) & (dates <= pd.Timestamp("2023-12-31"))
    oos_mask = dates >= pd.Timestamp("2024-01-01")
    bounds = (
        int(np.where(train_mask)[0][0]),
        int(np.where(train_mask)[0][-1]),
        int(np.where(oos_mask)[0][0]),
        int(np.where(oos_mask)[0][-1]),
        0,
        len(dates) - 1,
    )

    std_base = {"dma50_days": 2, "dma50_buf": 0.02, "score_fade_ratio": 0.45}

    batch1_defs: dict[str, tuple[dict, list[tuple[str, dict]]]] = {
        "01_breakeven": (
            std_base,
            [
                ("BE_+6%", {**std_base, "be_trigger_ret": 0.06}),
                ("BE_+8%", {**std_base, "be_trigger_ret": 0.08}),
                ("BE_+10%", {**std_base, "be_trigger_ret": 0.10}),
                ("BE_+12%", {**std_base, "be_trigger_ret": 0.12}),
            ],
        ),
        "04_adr14_trail": (
            std_base,
            [
                ("ADR14_2.5x", {**std_base, "atr_trail_act": 0.25, "atr_trail_mult": 2.5}),
                ("ADR14_3.0x", {**std_base, "atr_trail_act": 0.25, "atr_trail_mult": 3.0}),
                ("ADR14_3.5x", {**std_base, "atr_trail_act": 0.25, "atr_trail_mult": 3.5}),
                ("ADR14_4.0x", {**std_base, "atr_trail_act": 0.25, "atr_trail_mult": 4.0}),
            ],
        ),
        "07_dma50_conf": (
            {"dma50_days": 1, "dma50_buf": 0.0, "score_fade_ratio": 0.45},
            [
                ("2d_or_-1%", {"dma50_days": 2, "dma50_buf": 0.01, "score_fade_ratio": 0.45}),
                ("2d_or_-2%_LIVE", {"dma50_days": 2, "dma50_buf": 0.02, "score_fade_ratio": 0.45}),
                ("2d_or_-3%", {"dma50_days": 2, "dma50_buf": 0.03, "score_fade_ratio": 0.45}),
                ("3d_or_-3%", {"dma50_days": 3, "dma50_buf": 0.03, "score_fade_ratio": 0.45}),
            ],
        ),
        "09_dead_money": (
            std_base,
            [
                ("DM_25d_+-3%", {**std_base, "dead_money_days": 25, "dead_money_band": 0.03}),
                ("DM_30d_+-3%", {**std_base, "dead_money_days": 30, "dead_money_band": 0.03}),
                ("DM_35d_+-3%", {**std_base, "dead_money_days": 35, "dead_money_band": 0.03}),
                ("DM_40d_+-3%", {**std_base, "dead_money_days": 40, "dead_money_band": 0.03}),
            ],
        ),
    }

    remaining_defs: dict[str, tuple[dict, list[tuple[str, dict]]]] = {
        "02_staged_stop": (
            std_base,
            [
                ("Stg_-6%/+1%", {**std_base, "stage1_sl": -0.06, "stage2_sl": 0.01}),
                ("Stg_-5%/+3%", {**std_base, "stage1_sl": -0.05, "stage2_sl": 0.03}),
                ("Stg_-4%/+5%", {**std_base, "stage1_sl": -0.04, "stage2_sl": 0.05}),
                ("Stg_-3%/+7%", {**std_base, "stage1_sl": -0.03, "stage2_sl": 0.07}),
            ],
        ),
        "03_vol_stop_eq_risk": (
            std_base,
            [
                ("VolSL_2.0xADR", {**std_base, "vol_stop_k": 2.0}),
                ("VolSL_2.5xADR", {**std_base, "vol_stop_k": 2.5}),
                ("VolSL_3.0xADR", {**std_base, "vol_stop_k": 3.0}),
                ("VolSL_3.5xADR", {**std_base, "vol_stop_k": 3.5}),
            ],
        ),
        "05_pct_peak_trail": (
            std_base,
            [
                ("Trail_12%_@20%", {**std_base, "pct_trail_act": 0.20, "pct_trail_dd": 0.12}),
                ("Trail_15%_@20%", {**std_base, "pct_trail_act": 0.20, "pct_trail_dd": 0.15}),
                ("Trail_18%_@20%", {**std_base, "pct_trail_act": 0.20, "pct_trail_dd": 0.18}),
                ("Trail_20%_@20%", {**std_base, "pct_trail_act": 0.20, "pct_trail_dd": 0.20}),
            ],
        ),
        "06_fast_ma_winners": (
            std_base,
            [
                ("SMA15_@20%", {**std_base, "fast_ma_winners_win": 15}),
                ("SMA20_@20%", {**std_base, "fast_ma_winners_win": 20}),
                ("SMA30_@20%", {**std_base, "fast_ma_winners_win": 30}),
                ("SMA40_@20%", {**std_base, "fast_ma_winners_win": 40}),
            ],
        ),
        "08_partial_profit": (
            std_base,
            [
                ("Part_20/40%", {**std_base, "partial_t1": 0.20, "partial_t2": 0.40}),
                ("Part_25/50%", {**std_base, "partial_t1": 0.25, "partial_t2": 0.50}),
                ("Part_30/60%", {**std_base, "partial_t1": 0.30, "partial_t2": 0.60}),
                ("Part_35/70%", {**std_base, "partial_t1": 0.35, "partial_t2": 0.70}),
            ],
        ),
        "10_time_cap": (
            std_base,
            [
                ("TimeCap_90d", {**std_base, "time_cap_days": 90}),
                ("TimeCap_120d", {**std_base, "time_cap_days": 120}),
                ("TimeCap_150d", {**std_base, "time_cap_days": 150}),
                ("TimeCap_180d", {**std_base, "time_cap_days": 180}),
            ],
        ),
        "11a_sf_thresh": (
            std_base,
            [
                ("SF_35%", {**std_base, "score_fade_ratio": 0.35}),
                ("SF_40%", {**std_base, "score_fade_ratio": 0.40}),
                ("SF_50%", {**std_base, "score_fade_ratio": 0.50}),
                ("SF_55%", {**std_base, "score_fade_ratio": 0.55}),
            ],
        ),
        "11b_sf_2day_conf": (
            std_base,
            [
                ("SF_40%_2d", {**std_base, "score_fade_ratio": 0.40, "sf_confirm_days": 2}),
                ("SF_45%_2d", {**std_base, "score_fade_ratio": 0.45, "sf_confirm_days": 2}),
                ("SF_50%_2d", {**std_base, "score_fade_ratio": 0.50, "sf_confirm_days": 2}),
                ("SF_55%_2d", {**std_base, "score_fade_ratio": 0.55, "sf_confirm_days": 2}),
            ],
        ),
        "12_rel_strength": (
            std_base,
            [
                ("RS_15d+SMA15", {**std_base, "rs_exit_win": 15}),
                ("RS_20d+SMA20", {**std_base, "rs_exit_win": 20}),
                ("RS_25d+SMA25", {**std_base, "rs_exit_win": 25}),
                ("RS_30d+SMA30", {**std_base, "rs_exit_win": 30}),
            ],
        ),
        "13_mkt_200dma_sl": (
            std_base,
            [
                ("Tight_1.5pp", {**std_base, "mkt_200_tighten": 0.015}),
                ("Tight_2.0pp", {**std_base, "mkt_200_tighten": 0.020}),
                ("Tight_2.5pp", {**std_base, "mkt_200_tighten": 0.025}),
                ("Tight_3.0pp", {**std_base, "mkt_200_tighten": 0.030}),
            ],
        ),
        "15_sector_ma_exit": (
            std_base,
            [
                ("Sec_SMA30", {**std_base, "sector_ma_win": 30}),
                ("Sec_SMA40", {**std_base, "sector_ma_win": 40}),
                ("Sec_SMA50", {**std_base, "sector_ma_win": 50}),
                ("Sec_SMA60", {**std_base, "sector_ma_win": 60}),
            ],
        ),
        "16_replace_only_sf": (
            std_base,
            [
                ("ReplOnly_SF35", {**std_base, "score_fade_ratio": 0.35, "sf_replace_only": True}),
                ("ReplOnly_SF40", {**std_base, "score_fade_ratio": 0.40, "sf_replace_only": True}),
                ("ReplOnly_SF45", {**std_base, "score_fade_ratio": 0.45, "sf_replace_only": True}),
                ("ReplOnly_SF50", {**std_base, "score_fade_ratio": 0.50, "sf_replace_only": True}),
            ],
        ),
        "18_vol_drop_exit": (
            std_base,
            [
                ("VolDrop_4%", {**std_base, "vol_drop_pct": 0.04}),
                ("VolDrop_5%", {**std_base, "vol_drop_pct": 0.05}),
                ("VolDrop_6%", {**std_base, "vol_drop_pct": 0.06}),
                ("VolDrop_7%", {**std_base, "vol_drop_pct": 0.07}),
            ],
        ),
    }

    if args.suite == "batch1_only":
        idea_defs = batch1_defs
    elif args.suite == "all_ideas":
        idea_defs = {**batch1_defs, **remaining_defs}
    else:
        idea_defs = remaining_defs

    base_cache: dict[tuple[str, float], dict] = {}
    all_grid: list[dict] = []
    all_scorecards: list[dict] = []

    for idea_key, (b_cfg, variants) in idea_defs.items():
        g_rows, sc = evaluate_idea(
            idea_key, variants, b_cfg, bench, stocks, sector_map, sector_above_ma, daily_ranked, bounds, args, base_cache
        )
        all_grid.extend(g_rows)
        all_scorecards.append(sc)

    # Idea 14 Operational Audit: Flag all baseline gaps > 10% below entry
    gap_res = run_mom_v4_window(
        bench, stocks, sector_map, sector_above_ma, daily_ranked, bounds[4], bounds[5], std_base,
        hard_stop_pct=args.hard_stop, stop_mode=args.stop_mode, initial_capital=args.capital,
        slippage=args.slippage, record_gap_flags=True,
    )
    gap_df = gap_res["gap_flags_df"]

    grid_df = pd.DataFrame(all_grid)
    sc_df = pd.DataFrame(all_scorecards)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_grid = ARTIFACTS_DIR / "step4f_exit_ideas_grid.csv"
    out_sc = ARTIFACTS_DIR / "step4f_exit_ideas_scorecard.csv"
    out_gap = ARTIFACTS_DIR / "step4f_gap_review_flags.csv"
    out_png = ARTIFACTS_DIR / "step4f_exit_ideas_chart.png"

    grid_df.to_csv(out_grid, index=False)
    sc_df.to_csv(out_sc, index=False)
    gap_df.to_csv(out_gap, index=False)
    plot_master_scorecard(sc_df, out_png)

    print(f"\n=== STEP 4F: COMPLETE EXIT IDEAS LAB (Suite: {args.suite} | Hard SL -{args.hard_stop*100:.1f}% | Mode: {args.stop_mode}) ===")
    print("\n--- 5-GATE ADOPTION SCORECARD ---")
    print(sc_df.to_string(index=False))
    print(f"\n--- IDEA 14 GAP-LOSS (>10%) AUDIT ---")
    print(f"Flagged {len(gap_df)} trades with overnight gap loss > 10% (saved to {out_gap}).")
    print("--- IDEA 17 (EARNINGS / EVENT RULE) ---")
    print("SKIPPED: No earnings/results calendar file exists in data/raw/.")
    print(f"\nSaved: {out_grid}, {out_sc}, {out_gap}, {out_png}")


if __name__ == "__main__":
    main()
