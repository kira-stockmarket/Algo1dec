"""
Step 4F — Exit Ideas Lab (Batch 1: Ideas 1, 4, 7, 9) with Strict 5-Gate Validation

Tests one exit idea at a time on standalone Mom V4 (ML 22d unchanged) using the
exact same zero-peeking protocol:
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

Priority Batch 1 Ideas:
  - idea1_breakeven   : After close net return >= +X% (6/8/10/12%), move stop to entry + costs.
  - idea4_atr_trail   : At >= +25% net return, exit on close < highest_close - K * ADR14 (2.5/3.0/3.5/4.0).
  - idea7_dma50_conf  : 50 DMA confirmation variants (1d_raw vs 2d/-1%, 2d/-2% [LIVE], 2d/-3%, 3d/-3%).
  - idea9_dead_money  : Exit if after D days (25/30/35/40d), net return is within [-3%, +3%].

Outputs:
  - artifacts/step4f_exit_ideas_grid.csv
  - artifacts/step4f_exit_ideas_scorecard.csv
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


def load_market_data(start_date: str = "2020-01-01") -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], dict[str, str]]:
    sector_map = load_sector_map()

    bench = pd.read_parquet(BENCHMARK_PARQUET)
    b_cols = {c.lower(): c for c in bench.columns}
    bench = bench[[b_cols["date"], b_cols["close"]]].rename(columns={b_cols["date"]: "date", b_cols["close"]: "close"})
    bench = normalize_dates(bench).sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    bench["sma50"] = bench["close"].rolling(50, min_periods=50).mean()
    bench = bench[bench["date"] >= pd.Timestamp(start_date)].reset_index(drop=True)

    date_index = pd.DatetimeIndex(bench["date"])
    n_days = len(date_index)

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

        df["sma50"] = close.rolling(50, min_periods=50).mean()
        df["sma200"] = close.rolling(200, min_periods=200).mean()
        df["high252"] = high.rolling(252, min_periods=200).max()
        df["adr14"] = (high - low).rolling(14, min_periods=14).mean()
        df["ret_63d"] = close.pct_change(63)
        df["ret_126d"] = close.pct_change(126)
        df["vol_6m"] = close.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)
        if has_vol:
            df["med_to_cr"] = (close * df["volume"].astype(float)).rolling(20, min_periods=10).median() / 1e7
        else:
            df["med_to_cr"] = 10.0

        df["mom_score"] = (0.50 * df["ret_126d"] + 0.50 * df["ret_63d"]) / (df["vol_6m"] + 0.05)
        df["qualified"] = (
            (df["med_to_cr"] >= 10.0)
            & (close > df["sma50"])
            & (close > df["sma200"])
            & (close >= 0.80 * df["high252"])
            & (df["ret_126d"] > 0.0)
            & np.isfinite(df["mom_score"])
        )

        df = df.set_index("date").reindex(date_index)
        if np.isfinite(df["close"].to_numpy(dtype=float)).sum() < 60:
            continue

        stocks[sym] = {
            "open": df["open"].to_numpy(dtype=float),
            "high": df["high"].to_numpy(dtype=float),
            "low": df["low"].to_numpy(dtype=float),
            "close": df["close"].to_numpy(dtype=float),
            "sma50": df["sma50"].to_numpy(dtype=float),
            "adr14": df["adr14"].to_numpy(dtype=float),
            "mom_score": df["mom_score"].to_numpy(dtype=float),
            "qualified": df["qualified"].fillna(False).to_numpy(dtype=bool),
        }

    print(f"Loaded {len(stocks)} stocks across {n_days} trading days ({date_index[0].date()} -> {date_index[-1].date()}).")
    return bench, stocks, sector_map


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
) -> dict:
    be_trigger = cfg.get("be_trigger_ret")
    atr_act = cfg.get("atr_trail_act")
    atr_mult = cfg.get("atr_trail_mult")
    dma50_days = int(cfg.get("dma50_days", 2))
    dma50_buf = float(cfg.get("dma50_buf", 0.02))
    dm_days = cfg.get("dead_money_days")
    dm_band = float(cfg.get("dead_money_band", 0.03))
    sf_ratio = cfg.get("score_fade_ratio", 0.45)

    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = pd.DatetimeIndex(bench["date"])
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0
    sell_var_rate = 0.0010 + 0.000035 * 1.18 + slippage

    cash = initial_capital
    positions: dict[str, dict] = {}
    pending_buys: list[tuple[str, float]] = []
    trades: list[dict] = []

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

        # 1A. Execute pending next-open EXITS first
        for sym in list(positions.keys()):
            pos = positions[sym]
            if not pos["pending_exit"]:
                continue
            o = stocks[sym]["open"][i]
            if not np.isfinite(o) or o <= 0:
                continue

            sell_notional = pos["qty"] * o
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
                    "exit_reason": pos["exit_reason"],
                }
            )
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
                alloc = min(slot_budget, cash * 0.995)
                qty = int(alloc // (o * (1.0 + 0.0012 + slippage)))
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
                    "entry_px": o,
                    "entry_idx": i,
                    "buy_cost": buy_cost,
                    "stop_px": o * (1.0 - hard_stop_pct),
                    "be_px": be_px,
                    "be_active": False,
                    "atr_trail_active": False,
                    "highest_close": o,
                    "below_dma_streak": 0,
                    "pending_exit": False,
                    "exit_reason": "",
                }
            pending_buys = []

        # 2. Evaluate Stops & Exit Rules on Open Positions
        for sym in list(positions.keys()):
            pos = positions[sym]
            s = stocks[sym]
            o, l, c = s["open"][i], s["low"][i], s["close"][i]
            if not np.isfinite(c):
                continue

            if stop_mode == "intraday_gtt" and np.isfinite(l) and l <= pos["stop_px"]:
                fill_px = min(o, pos["stop_px"]) if np.isfinite(o) else pos["stop_px"]
                rsn = "BE_STOP" if pos["be_active"] else ("STOP_GAP" if (np.isfinite(o) and o <= pos["stop_px"]) else "HARD_SL")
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

            # Close-based stop check (evaluated before today's BE update)
            if stop_mode == "close_next_open" and c <= pos["stop_px"]:
                pos["pending_exit"] = True
                pos["exit_reason"] = "BE_STOP_EOD" if pos["be_active"] else "HARD_SL_EOD"
                continue

            # IDEA 1: Break-even stop activation on EOD close >= +X%
            if be_trigger is not None and (not pos["be_active"]) and close_net_ret >= be_trigger:
                pos["be_active"] = True
                pos["stop_px"] = max(pos["stop_px"], pos["be_px"])

            # IDEA 4: Trailing ADR14 exit for big winners (>= +25%)
            if atr_act is not None and atr_mult is not None:
                if (not pos["atr_trail_active"]) and close_net_ret >= atr_act:
                    pos["atr_trail_active"] = True
                if pos["atr_trail_active"]:
                    adr14 = s["adr14"][i]
                    if np.isfinite(adr14) and c < (pos["highest_close"] - atr_mult * adr14):
                        pos["pending_exit"] = True
                        pos["exit_reason"] = "ADR14_TRAIL_EXIT"
                        continue

            # IDEA 7: 50 DMA exit with configurable confirmation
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

            # IDEA 9: Dead-money exit after D trading days if net return in [-3%, +3%]
            if dm_days is not None and hold_days >= dm_days and (-dm_band <= close_net_ret <= dm_band):
                pos["pending_exit"] = True
                pos["exit_reason"] = "DEAD_MONEY_EXIT"
                continue

        # 3. EOD ScoreFade 45% Exit
        ranked_today = daily_ranked[i]
        if sf_ratio is not None:
            top_repl_score = 0.0
            for sc, cand_sym in ranked_today:
                if cand_sym not in positions:
                    top_repl_score = sc
                    break

            for sym, pos in positions.items():
                if pos["pending_exit"] or (i - pos["entry_idx"]) < min_hold_days:
                    continue
                cur_score = stocks[sym]["mom_score"][i]
                if (not np.isfinite(cur_score)) or (cur_score <= 0.0) or (
                    top_repl_score > 0.0 and cur_score < sf_ratio * top_repl_score
                ):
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
    daily_ranked: list[list[tuple[float, str]]],
    bounds: tuple[int, int, int, int, int, int],
    args: argparse.Namespace,
) -> tuple[list[dict], dict]:
    train_s, train_e, oos_s, oos_e, full_s, full_e = bounds

    def run_all_3(cfg: dict, slip: float) -> dict:
        m_tr = calc_metrics(
            run_mom_v4_window(
                bench, stocks, sector_map, daily_ranked, train_s, train_e, cfg,
                hard_stop_pct=args.hard_stop, stop_mode=args.stop_mode, initial_capital=args.capital, slippage=slip,
            )
        )
        m_oo = calc_metrics(
            run_mom_v4_window(
                bench, stocks, sector_map, daily_ranked, oos_s, oos_e, cfg,
                hard_stop_pct=args.hard_stop, stop_mode=args.stop_mode, initial_capital=args.capital, slippage=slip,
            )
        )
        m_fu = calc_metrics(
            run_mom_v4_window(
                bench, stocks, sector_map, daily_ranked, full_s, full_e, cfg,
                hard_stop_pct=args.hard_stop, stop_mode=args.stop_mode, initial_capital=args.capital, slippage=slip,
            )
        )
        return {"train": m_tr, "oos": m_oo, "full": m_fu}

    base_res = run_all_3(base_cfg, args.slippage)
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

    # Select winning setting STRICTLY on 2020-2023 (highest CAGR with MaxDD <= 1.0pp worse)
    elig = [lbl for lbl in var_labels if var_results[lbl]["train"]["max_dd_pct"] >= base_res["train"]["max_dd_pct"] - 1.0]
    pool = elig if elig else var_labels
    chosen_lbl = max(pool, key=lambda lbl: var_results[lbl]["train"]["cagr_pct"])
    chosen = var_results[chosen_lbl]

    # Stress slippage (25 bps one-way)
    base_s_tr = calc_metrics(
        run_mom_v4_window(
            bench, stocks, sector_map, daily_ranked, train_s, train_e, base_cfg,
            hard_stop_pct=args.hard_stop, stop_mode=args.stop_mode, initial_capital=args.capital, slippage=args.stress_slippage,
        )
    )
    base_s_oo = calc_metrics(
        run_mom_v4_window(
            bench, stocks, sector_map, daily_ranked, oos_s, oos_e, base_cfg,
            hard_stop_pct=args.hard_stop, stop_mode=args.stop_mode, initial_capital=args.capital, slippage=args.stress_slippage,
        )
    )
    ch_s_tr = calc_metrics(
        run_mom_v4_window(
            bench, stocks, sector_map, daily_ranked, train_s, train_e, var_cfgs[chosen_lbl],
            hard_stop_pct=args.hard_stop, stop_mode=args.stop_mode, initial_capital=args.capital, slippage=args.stress_slippage,
        )
    )
    ch_s_oo = calc_metrics(
        run_mom_v4_window(
            bench, stocks, sector_map, daily_ranked, oos_s, oos_e, var_cfgs[chosen_lbl],
            hard_stop_pct=args.hard_stop, stop_mode=args.stop_mode, initial_capital=args.capital, slippage=args.stress_slippage,
        )
    )

    # 5 Strict Adoption Gates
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
    g4 = (ch_s_tr["cagr_pct"] > base_s_tr["cagr_pct"]) and (ch_s_oo["cagr_pct"] > base_s_oo["cagr_pct"])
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


def plot_summary(grid_df: pd.DataFrame, sc_df: pd.DataFrame, out_path: Path) -> None:
    ideas = list(sc_df["idea"])
    n = len(ideas)
    plt.style.use("dark_background")
    fig, axes = plt.subplots(n, 1, figsize=(13, max(4.2 * n, 5.5)))
    if n == 1:
        axes = [axes]
    fig.suptitle("Step 4F: Exit Ideas Lab — Train (2020–23) vs Holdout (2024–26) CAGR", fontsize=13, fontweight="bold")

    for ax, idea in zip(axes, ideas):
        sub = grid_df[grid_df["idea"] == idea]
        sc = sc_df[sc_df["idea"] == idea].iloc[0]
        x = np.arange(len(sub))
        w = 0.35
        ax.bar(x - w / 2, sub["train_20_23_cagr"], width=w, label="Train 2020–23 CAGR (%)", color="#29b6f6")
        ax.bar(x + w / 2, sub["oos_24_26_cagr"], width=w, label="Holdout 2024–26 CAGR (%)", color="#00e676")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["variant"], fontsize=9)
        ax.set_ylabel("CAGR (%)")
        badge_col = "#00e676" if sc["verdict"] != "REJECT" else "#ff5252"
        ax.set_title(
            f"{idea} | Selected: {sc['selected_20_23']} | Gates: "
            f"G1:{sc['g1_cagr']} G2:{sc['g2_maxdd']} G3:{sc['g3_neighbours']} G4:{sc['g4_slip25']} G5:{sc['g5_ex_top3']} -> {sc['verdict']}",
            color=badge_col,
            fontsize=10,
            fontweight="bold",
        )
        ax.grid(axis="y", alpha=0.2)
        ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4F: Exit Ideas Lab (Batch 1: Ideas 1, 4, 7, 9).")
    parser.add_argument(
        "--idea",
        choices=["all_batch1", "idea1_breakeven", "idea4_atr_trail", "idea7_dma50_conf", "idea9_dead_money"],
        default="all_batch1",
        help="Run all 4 priority ideas one-by-one, or a single idea.",
    )
    parser.add_argument("--capital", type=float, default=250_000.0)
    parser.add_argument("--hard-stop", type=float, default=0.085)
    parser.add_argument("--stop-mode", choices=["close_next_open", "intraday_gtt"], default="close_next_open")
    parser.add_argument("--slippage", type=float, default=0.0015)
    parser.add_argument("--stress-slippage", type=float, default=0.0025)
    args = parser.parse_args()

    bench, stocks, sector_map = load_market_data("2020-01-01")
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

    idea_defs: dict[str, tuple[dict, list[tuple[str, dict]]]] = {
        "idea1_breakeven": (
            std_base,
            [
                ("BE_at_+6%", {**std_base, "be_trigger_ret": 0.06}),
                ("BE_at_+8%", {**std_base, "be_trigger_ret": 0.08}),
                ("BE_at_+10%", {**std_base, "be_trigger_ret": 0.10}),
                ("BE_at_+12%", {**std_base, "be_trigger_ret": 0.12}),
            ],
        ),
        "idea4_atr_trail": (
            std_base,
            [
                ("ADR14_2.5x_at_25%", {**std_base, "atr_trail_act": 0.25, "atr_trail_mult": 2.5}),
                ("ADR14_3.0x_at_25%", {**std_base, "atr_trail_act": 0.25, "atr_trail_mult": 3.0}),
                ("ADR14_3.5x_at_25%", {**std_base, "atr_trail_act": 0.25, "atr_trail_mult": 3.5}),
                ("ADR14_4.0x_at_25%", {**std_base, "atr_trail_act": 0.25, "atr_trail_mult": 4.0}),
            ],
        ),
        "idea7_dma50_conf": (
            {"dma50_days": 1, "dma50_buf": 0.0, "score_fade_ratio": 0.45},
            [
                ("DMA50_2d_or_-1%", {"dma50_days": 2, "dma50_buf": 0.01, "score_fade_ratio": 0.45}),
                ("DMA50_2d_or_-2%_LIVE", {"dma50_days": 2, "dma50_buf": 0.02, "score_fade_ratio": 0.45}),
                ("DMA50_2d_or_-3%", {"dma50_days": 2, "dma50_buf": 0.03, "score_fade_ratio": 0.45}),
                ("DMA50_3d_or_-3%", {"dma50_days": 3, "dma50_buf": 0.03, "score_fade_ratio": 0.45}),
            ],
        ),
        "idea9_dead_money": (
            std_base,
            [
                ("DeadMoney_25d_+-3%", {**std_base, "dead_money_days": 25, "dead_money_band": 0.03}),
                ("DeadMoney_30d_+-3%", {**std_base, "dead_money_days": 30, "dead_money_band": 0.03}),
                ("DeadMoney_35d_+-3%", {**std_base, "dead_money_days": 35, "dead_money_band": 0.03}),
                ("DeadMoney_40d_+-3%", {**std_base, "dead_money_days": 40, "dead_money_band": 0.03}),
            ],
        ),
    }

    to_run = list(idea_defs.keys()) if args.idea == "all_batch1" else [args.idea]
    all_grid: list[dict] = []
    all_scorecards: list[dict] = []

    for idea_key in to_run:
        b_cfg, variants = idea_defs[idea_key]
        g_rows, sc = evaluate_idea(idea_key, variants, b_cfg, bench, stocks, sector_map, daily_ranked, bounds, args)
        all_grid.extend(g_rows)
        all_scorecards.append(sc)

    grid_df = pd.DataFrame(all_grid)
    sc_df = pd.DataFrame(all_scorecards)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_grid = ARTIFACTS_DIR / "step4f_exit_ideas_grid.csv"
    out_sc = ARTIFACTS_DIR / "step4f_exit_ideas_scorecard.csv"
    out_png = ARTIFACTS_DIR / "step4f_exit_ideas_chart.png"

    grid_df.to_csv(out_grid, index=False)
    sc_df.to_csv(out_sc, index=False)
    plot_summary(grid_df, sc_df, out_png)

    print(f"\n=== STEP 4F: EXIT IDEAS LAB (Hard SL -{args.hard_stop*100:.1f}%, Stop Mode: {args.stop_mode}) ===")
    print("\n--- FULL PARAMETER GRID ---")
    print(grid_df.to_string(index=False))
    print("\n--- 5-GATE ADOPTION SCORECARD ---")
    print(sc_df.to_string(index=False))
    print(f"\nSaved: {out_grid}, {out_sc}, {out_png}")


if __name__ == "__main__":
    main()
