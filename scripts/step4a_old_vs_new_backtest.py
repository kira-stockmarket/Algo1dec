"""
Step 4a Comparison — Old V4 (50/50) vs. New V4 (50/50 with Mom ScoreFade 45%)

Outputs:
  - artifacts/step4a_old_vs_new_summary.csv
  - artifacts/step4a_old_vs_new_yearly.csv
  - artifacts/step4a_old_vs_new_chart.png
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


def load_signals() -> tuple[pd.DataFrame, dict[str, str]]:
    if not SIGNALS_PARQUET.exists():
        raise FileNotFoundError(f"Missing {SIGNALS_PARQUET}")
    sig = pd.read_parquet(SIGNALS_PARQUET)
    cols_lower = {c.lower(): c for c in sig.columns}

    date_col = cols_lower["date"]
    sym_col = cols_lower["symbol"]
    p_col = next(cols_lower[k] for k in ("p_hit", "prob", "pred_prob", "probability") if k in cols_lower)
    mae_col = next((cols_lower[k] for k in ("pred_mae", "mae", "expected_mae") if k in cols_lower), None)
    sec_col = cols_lower.get("sector")

    keep = [date_col, sym_col, p_col]
    rename = {date_col: "date", sym_col: "symbol", p_col: "p_hit"}
    if mae_col:
        keep.append(mae_col)
        rename[mae_col] = "pred_mae"
    if sec_col:
        keep.append(sec_col)
        rename[sec_col] = "sector"

    sig = sig[keep].rename(columns=rename)
    sig = normalize_dates(sig)
    if "pred_mae" not in sig.columns:
        sig["pred_mae"] = 0.0
    if "sector" not in sig.columns:
        sig["sector"] = "Unknown"

    sector_map = sig.drop_duplicates("symbol", keep="last").set_index("symbol")["sector"].to_dict()
    sig = sig.sort_values(["date", "p_hit"], ascending=[True, False]).reset_index(drop=True)
    return sig, sector_map


def load_market_data(start_date: str) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], pd.DataFrame, dict[str, str]]:
    sig, sector_map = load_signals()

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
        df["sma50"] = close.rolling(50, min_periods=50).mean()
        df["sma200"] = close.rolling(200, min_periods=200).mean()
        df["high252"] = high.rolling(252, min_periods=200).max()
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
            "mom_score": df["mom_score"].to_numpy(dtype=float),
            "qualified": df["qualified"].fillna(False).to_numpy(dtype=bool),
        }

    print(f"Loaded {len(stocks)} stocks across {n_days} trading days ({date_index[0].date()} -> {date_index[-1].date()}).")
    return bench, stocks, sig, sector_map


def precompute_daily_rankings(n_days: int, stocks: dict[str, dict[str, np.ndarray]]) -> list[list[tuple[float, str]]]:
    daily_ranked: list[list[tuple[float, str]]] = []
    syms = list(stocks.keys())
    for i in range(n_days):
        day_list = [(float(stocks[sym]["mom_score"][i]), sym) for sym in syms if stocks[sym]["qualified"][i]]
        day_list.sort(key=lambda x: x[0], reverse=True)
        daily_ranked.append(day_list)
    return daily_ranked


def run_ml_22d_sleeve(
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sig: pd.DataFrame,
    sector_map: dict[str, str],
    initial_capital: float = 250_000.0,
    max_slots: int = 6,
    max_per_sector: int = 2,
    p_hit_min: float = 0.22,
    pred_mae_min: float = -0.095,
    hard_stop_pct: float = 0.08,
    target_pct: float = 0.20,
    max_hold_days: int = 22,
    cost_bps_per_side: float = 15.0,
    cash_yield_pa: float = 0.06,
) -> tuple[pd.Series, list[dict]]:
    n_days = len(bench)
    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = pd.DatetimeIndex(bench["date"])

    cost_mult_buy = 1.0 + cost_bps_per_side / 10_000.0
    cost_mult_sell = 1.0 - cost_bps_per_side / 10_000.0
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0

    sig_filt = sig[(sig["p_hit"] >= p_hit_min) & (sig["pred_mae"] >= pred_mae_min)].copy()
    sig_by_date: dict[pd.Timestamp, list[str]] = {}
    for dt, grp in sig_filt.groupby("date"):
        sig_by_date[pd.Timestamp(dt)] = grp.sort_values("p_hit", ascending=False)["symbol"].tolist()

    cash = initial_capital
    positions: dict[str, dict] = {}
    pending_buys: list[str] = []
    trades: list[dict] = []
    nav_curve = np.zeros(n_days, dtype=float)

    for i in range(n_days):
        if i > 0 and cash > 0:
            cash *= 1.0 + daily_cash_rate

        # 1. Execute pending Day-22 exits at next-day open
        for sym in list(positions.keys()):
            pos = positions[sym]
            if not pos["pending_exit"]:
                continue
            o = stocks[sym]["open"][i]
            if not np.isfinite(o) or o <= 0:
                continue
            cash += pos["qty"] * o * cost_mult_sell
            ret_net = (o * cost_mult_sell) / (pos["entry_px"] * cost_mult_buy) - 1.0
            trades.append(
                {
                    "symbol": sym,
                    "entry_date": dates[pos["entry_idx"]],
                    "exit_date": dates[i],
                    "hold_days": i - pos["entry_idx"],
                    "ret_net": ret_net,
                    "reason": pos["exit_reason"],
                }
            )
            del positions[sym]

        # 2. Execute pending next-day open buys
        if pending_buys:
            mtm_eq = cash
            for sym, pos in positions.items():
                px = stocks[sym]["open"][i]
                if not np.isfinite(px):
                    px = stocks[sym]["close"][i - 1] if i > 0 else pos["entry_px"]
                mtm_eq += pos["qty"] * px

            slot_budget = mtm_eq / max_slots
            for sym in pending_buys:
                if len(positions) >= max_slots or sym in positions or sym not in stocks:
                    continue
                o = stocks[sym]["open"][i]
                if not np.isfinite(o) or o <= 0:
                    continue
                alloc = min(slot_budget, cash)
                qty = int(alloc // (o * cost_mult_buy))
                if qty <= 0:
                    continue
                cash -= qty * o * cost_mult_buy
                positions[sym] = {
                    "qty": qty,
                    "entry_px": o,
                    "entry_idx": i,
                    "stop_px": o * (1.0 - hard_stop_pct),
                    "target_px": o * (1.0 + target_pct),
                    "pending_exit": False,
                    "exit_reason": "",
                }
            pending_buys = []

        # 3. Intraday SL (-8%) & Target (+20%) Check
        for sym in list(positions.keys()):
            pos = positions[sym]
            s = stocks[sym]
            o, h, l, c = s["open"][i], s["high"][i], s["low"][i], s["close"][i]
            if not np.isfinite(c):
                continue

            if np.isfinite(l) and l <= pos["stop_px"]:
                fill_px = min(o, pos["stop_px"]) if np.isfinite(o) else pos["stop_px"]
                cash += pos["qty"] * fill_px * cost_mult_sell
                ret_net = (fill_px * cost_mult_sell) / (pos["entry_px"] * cost_mult_buy) - 1.0
                trades.append(
                    {
                        "symbol": sym,
                        "entry_date": dates[pos["entry_idx"]],
                        "exit_date": dates[i],
                        "hold_days": i - pos["entry_idx"],
                        "ret_net": ret_net,
                        "reason": "HARD_SL",
                    }
                )
                del positions[sym]
                continue

            if np.isfinite(h) and h >= pos["target_px"]:
                fill_px = max(o, pos["target_px"]) if np.isfinite(o) else pos["target_px"]
                cash += pos["qty"] * fill_px * cost_mult_sell
                ret_net = (fill_px * cost_mult_sell) / (pos["entry_px"] * cost_mult_buy) - 1.0
                trades.append(
                    {
                        "symbol": sym,
                        "entry_date": dates[pos["entry_idx"]],
                        "exit_date": dates[i],
                        "hold_days": i - pos["entry_idx"],
                        "ret_net": ret_net,
                        "reason": "TARGET_20",
                    }
                )
                del positions[sym]
                continue

            if (i - pos["entry_idx"]) >= max_hold_days:
                pos["pending_exit"] = True
                pos["exit_reason"] = "TIME_22D"

        # 4. Mark-to-market NAV
        nav = cash
        for sym, pos in positions.items():
            c = stocks[sym]["close"][i]
            nav += pos["qty"] * (c if np.isfinite(c) else pos["entry_px"])
        nav_curve[i] = nav

        # 5. EOD Entry Scan
        if i == n_days - 1 or not nifty_ok[i]:
            continue

        staying_syms = {sym for sym, p in positions.items() if not p["pending_exit"]}
        open_slots = max_slots - len(staying_syms)
        if open_slots <= 0:
            continue

        sec_counts: dict[str, int] = {}
        for sym in staying_syms:
            sec = sector_map.get(sym, "Unknown")
            if sec != "Unknown":
                sec_counts[sec] = sec_counts.get(sec, 0) + 1

        chosen: list[str] = []
        for sym in sig_by_date.get(dates[i], []):
            if sym in positions or sym not in stocks:
                continue
            sec = sector_map.get(sym, "Unknown")
            if sec != "Unknown" and sec_counts.get(sec, 0) >= max_per_sector:
                continue
            chosen.append(sym)
            if sec != "Unknown":
                sec_counts[sec] = sec_counts.get(sec, 0) + 1
            if len(chosen) >= open_slots:
                break
        pending_buys = chosen

    return pd.Series(nav_curve, index=dates, name="ML_22d"), trades


def run_mom_sleeve(
    name: str,
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sector_map: dict[str, str],
    daily_ranked: list[list[tuple[float, str]]],
    initial_capital: float = 250_000.0,
    score_fade_ratio: float | None = None,
    min_hold_days: int = 5,
    max_slots: int = 10,
    max_per_sector: int = 2,
    hard_stop_pct: float = 0.08,
    cost_bps_per_side: float = 15.0,
    cash_yield_pa: float = 0.06,
) -> tuple[pd.Series, list[dict]]:
    n_days = len(bench)
    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = pd.DatetimeIndex(bench["date"])

    cost_mult_buy = 1.0 + cost_bps_per_side / 10_000.0
    cost_mult_sell = 1.0 - cost_bps_per_side / 10_000.0
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0

    cash = initial_capital
    positions: dict[str, dict] = {}
    pending_buys: list[str] = []
    trades: list[dict] = []
    nav_curve = np.zeros(n_days, dtype=float)

    for i in range(n_days):
        if i > 0 and cash > 0:
            cash *= 1.0 + daily_cash_rate

        # 1. Execute pending next-day open exits
        for sym in list(positions.keys()):
            pos = positions[sym]
            if not pos["pending_exit"]:
                continue
            o = stocks[sym]["open"][i]
            if not np.isfinite(o) or o <= 0:
                continue
            cash += pos["qty"] * o * cost_mult_sell
            ret_net = (o * cost_mult_sell) / (pos["entry_px"] * cost_mult_buy) - 1.0
            trades.append(
                {
                    "symbol": sym,
                    "entry_date": dates[pos["entry_idx"]],
                    "exit_date": dates[i],
                    "hold_days": i - pos["entry_idx"],
                    "ret_net": ret_net,
                    "reason": pos["exit_reason"],
                }
            )
            del positions[sym]

        # 2. Execute pending next-day open buys
        if pending_buys:
            mtm_eq = cash
            for sym, pos in positions.items():
                px = stocks[sym]["open"][i]
                if not np.isfinite(px):
                    px = stocks[sym]["close"][i - 1] if i > 0 else pos["entry_px"]
                mtm_eq += pos["qty"] * px

            slot_budget = mtm_eq / max_slots
            for sym in pending_buys:
                if len(positions) >= max_slots or sym in positions:
                    break
                o = stocks[sym]["open"][i]
                if not np.isfinite(o) or o <= 0:
                    continue
                alloc = min(slot_budget, cash)
                qty = int(alloc // (o * cost_mult_buy))
                if qty <= 0:
                    continue
                cash -= qty * o * cost_mult_buy
                positions[sym] = {
                    "qty": qty,
                    "entry_px": o,
                    "entry_idx": i,
                    "stop_px": o * (1.0 - hard_stop_pct),
                    "pending_exit": False,
                    "exit_reason": "",
                }
            pending_buys = []

        # 3. Intraday Hard SL (-8%) & EOD 50 DMA Exit
        for sym in list(positions.keys()):
            pos = positions[sym]
            s = stocks[sym]
            o, l, c = s["open"][i], s["low"][i], s["close"][i]
            if not np.isfinite(c):
                continue

            if np.isfinite(l) and l <= pos["stop_px"]:
                fill_px = min(o, pos["stop_px"]) if np.isfinite(o) else pos["stop_px"]
                cash += pos["qty"] * fill_px * cost_mult_sell
                ret_net = (fill_px * cost_mult_sell) / (pos["entry_px"] * cost_mult_buy) - 1.0
                trades.append(
                    {
                        "symbol": sym,
                        "entry_date": dates[pos["entry_idx"]],
                        "exit_date": dates[i],
                        "hold_days": i - pos["entry_idx"],
                        "ret_net": ret_net,
                        "reason": "HARD_SL",
                    }
                )
                del positions[sym]
                continue

            ma_now = s["sma50"][i]
            ma_prev = s["sma50"][i - 1] if i > 0 else np.nan
            c_prev = s["close"][i - 1] if i > 0 else np.nan
            if np.isfinite(ma_now):
                below_2d = np.isfinite(ma_prev) and np.isfinite(c_prev) and (c < ma_now) and (c_prev < ma_prev)
                deep_below = c < 0.98 * ma_now
                if below_2d or deep_below:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "50DMA_EXIT"

        # 4. Optional Relative ScoreFade Exit (45%)
        ranked_today = daily_ranked[i]
        if score_fade_ratio is not None:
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
                    top_repl_score > 0.0 and cur_score < score_fade_ratio * top_repl_score
                ):
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "SCORE_FADE_45"

        # 5. Mark-to-market NAV
        nav = cash
        for sym, pos in positions.items():
            c = stocks[sym]["close"][i]
            nav += pos["qty"] * (c if np.isfinite(c) else pos["entry_px"])
        nav_curve[i] = nav

        # 6. EOD Entry / Replacement Scan
        if i == n_days - 1 or not nifty_ok[i]:
            continue

        staying_syms = {sym for sym, p in positions.items() if not p["pending_exit"]}
        open_slots = max_slots - len(staying_syms)
        if open_slots <= 0:
            continue

        sec_counts: dict[str, int] = {}
        for sym in staying_syms:
            sec = sector_map.get(sym, "Unknown")
            if sec != "Unknown":
                sec_counts[sec] = sec_counts.get(sec, 0) + 1

        chosen: list[str] = []
        for _, sym in ranked_today:
            if sym in positions:
                continue
            sec = sector_map.get(sym, "Unknown")
            if sec != "Unknown" and sec_counts.get(sec, 0) >= max_per_sector:
                continue
            chosen.append(sym)
            if sec != "Unknown":
                sec_counts[sec] = sec_counts.get(sec, 0) + 1
            if len(chosen) >= open_slots:
                break
        pending_buys = chosen

    return pd.Series(nav_curve, index=dates, name=name), trades


def subperiod_cagr(nav: pd.Series, start: str) -> float:
    sub = nav[nav.index >= pd.Timestamp(start)]
    if len(sub) < 20:
        return np.nan
    yrs = max((sub.index[-1] - sub.index[0]).days / 365.25, 1e-6)
    return round(((sub.iloc[-1] / sub.iloc[0]) ** (1.0 / yrs) - 1.0) * 100.0, 2)


def subperiod_maxdd(nav: pd.Series, start: str) -> float:
    sub = nav[nav.index >= pd.Timestamp(start)]
    if len(sub) < 20:
        return np.nan
    return round(float((sub / sub.cummax() - 1.0).min()) * 100.0, 2)


def summarize(name: str, nav: pd.Series, trades: list[dict] | None = None) -> dict:
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1.0 / years) - 1.0
    rets = nav.pct_change().fillna(0.0)
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 0 else 0.0
    dd = nav / nav.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    n_trades = len(trades) if trades is not None else 0
    win_rate = round(float((pd.DataFrame(trades)["ret_net"] > 0).mean()) * 100.0, 1) if n_trades else np.nan

    return {
        "portfolio": name,
        "start_lakhs": round(float(nav.iloc[0]) / 1e5, 2),
        "final_lakhs": round(float(nav.iloc[-1]) / 1e5, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "oos_cagr_25_26": subperiod_cagr(nav, "2025-04-01"),
        "oos_dd_25_26": subperiod_maxdd(nav, "2025-04-01"),
        "trades": n_trades if trades is not None else "",
        "win_rate_pct": win_rate if trades is not None else "",
    }


def calendar_returns_table(series_map: dict[str, pd.Series]) -> pd.DataFrame:
    df = pd.DataFrame(series_map)
    years = sorted(df.index.year.unique())
    rows = []
    for yr in years:
        sub = df[df.index.year == yr]
        prev = df[df.index.year < yr]
        row = {"year": yr}
        for col in df.columns:
            start_val = prev[col].iloc[-1] if len(prev) > 0 else sub[col].iloc[0]
            end_val = sub[col].iloc[-1]
            row[col] = round((end_val / start_val - 1.0) * 100.0, 1)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_comparison(
    old_comb: pd.Series,
    new_comb: pd.Series,
    ml_nav: pd.Series,
    mom_old: pd.Series,
    mom_new: pd.Series,
    nifty_nav: pd.Series,
    yearly_df: pd.DataFrame,
    out_path: Path,
) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), gridspec_kw={"height_ratios": [2.2, 1.0, 1.2]})

    ax1 = axes[0]
    ax1.plot(new_comb.index, new_comb / 1e5, label=f"NEW V4 50/50 (ScoreFade 45%) -> ₹{new_comb.iloc[-1]/1e5:.1f}L", color="#00e676", linewidth=2.5)
    ax1.plot(old_comb.index, old_comb / 1e5, label=f"OLD V4 50/50 (Baseline) -> ₹{old_comb.iloc[-1]/1e5:.1f}L", color="#ffd54f", linewidth=2.0)
    ax1.plot(ml_nav.index, (ml_nav * 2.0) / 1e5, label="ML 22d Sleeve (scaled to ₹5L)", color="#29b6f6", linewidth=1.2, alpha=0.8)
    ax1.plot(mom_new.index, (mom_new * 2.0) / 1e5, label="Mom NEW (ScoreFade 45%, scaled ₹5L)", color="#ab47bc", linewidth=1.2, alpha=0.85)
    ax1.plot(mom_old.index, (mom_old * 2.0) / 1e5, label="Mom OLD (Baseline, scaled ₹5L)", color="#ff8a65", linewidth=1.0, alpha=0.7)
    ax1.plot(nifty_nav.index, nifty_nav / 1e5, label="Nifty 50", color="#888888", linestyle="--", linewidth=1.2)
    ax1.axvspan(pd.Timestamp("2025-04-01"), new_comb.index[-1], color="#ff5252", alpha=0.08, label="OOS Holdout (Apr 2025+)")
    ax1.set_yscale("log")
    ax1.set_ylabel("Portfolio Value (₹ Lakhs, Log)")
    ax1.set_title("Step 4a: OLD V4 (50/50) vs. NEW V4 (50/50 with Mom ScoreFade 45%) — ₹5.0L Start")
    ax1.grid(alpha=0.2)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.5)

    ax2 = axes[1]
    dd_old = (old_comb / old_comb.cummax() - 1.0) * 100.0
    dd_new = (new_comb / new_comb.cummax() - 1.0) * 100.0
    dd_nif = (nifty_nav / nifty_nav.cummax() - 1.0) * 100.0
    ax2.fill_between(dd_new.index, dd_new, 0, color="#00e676", alpha=0.22)
    ax2.plot(dd_new.index, dd_new, label=f"NEW V4 DD (Max {dd_new.min():.1f}%)", color="#00e676", linewidth=1.6)
    ax2.plot(dd_old.index, dd_old, label=f"OLD V4 DD (Max {dd_old.min():.1f}%)", color="#ffd54f", linewidth=1.4)
    ax2.plot(dd_nif.index, dd_nif, label=f"Nifty 50 DD (Max {dd_nif.min():.1f}%)", color="#888888", linestyle="--", linewidth=1.0)
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(alpha=0.2)
    ax2.legend(loc="lower left", ncol=3, fontsize=8.5)

    ax3 = axes[2]
    x = np.arange(len(yearly_df))
    w = 0.27
    ax3.bar(x - w, yearly_df["Old_V4_50_50"], width=w, label="OLD V4 50/50", color="#ffd54f")
    ax3.bar(x, yearly_df["New_V4_50_50_SF45"], width=w, label="NEW V4 50/50 (SF45)", color="#00e676")
    ax3.bar(x + w, yearly_df["Nifty_50"], width=w, label="Nifty 50", color="#757575")
    ax3.axhline(0, color="#ffffff", linewidth=0.8, alpha=0.5)
    ax3.set_xticks(x)
    ax3.set_xticklabels(yearly_df["year"].astype(str), fontsize=9)
    ax3.set_ylabel("Calendar Return (%)")
    ax3.grid(axis="y", alpha=0.2)
    ax3.legend(loc="upper left", ncol=3, fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-date", default="2020-01-01", help="Backtest start date (2020-01-01, 2021-01-01, or 2014-01-01)")
    parser.add_argument("--capital", type=float, default=500_000.0, help="Total initial capital in INR (split 50/50)")
    parser.add_argument("--cash-yield", type=float, default=0.06, help="Annual liquid ETF yield on idle cash")
    args = parser.parse_args()

    bench, stocks, sig, sector_map = load_market_data(args.start_date)
    daily_ranked = precompute_daily_rankings(len(bench), stocks)
    half_cap = args.capital / 2.0

    ml_nav, ml_trades = run_ml_22d_sleeve(bench, stocks, sig, sector_map, initial_capital=half_cap, cash_yield_pa=args.cash_yield)
    mom_old_nav, mom_old_trades = run_mom_sleeve("Mom_V4_Old", bench, stocks, sector_map, daily_ranked, initial_capital=half_cap, score_fade_ratio=None, cash_yield_pa=args.cash_yield)
    mom_new_nav, mom_new_trades = run_mom_sleeve("Mom_V4_New_SF45", bench, stocks, sector_map, daily_ranked, initial_capital=half_cap, score_fade_ratio=0.45, cash_yield_pa=args.cash_yield)

    old_comb = (ml_nav + mom_old_nav).rename("Old_V4_50_50")
    new_comb = (ml_nav + mom_new_nav).rename("New_V4_50_50_SF45")
    nifty_nav = pd.Series((bench["close"].to_numpy() / bench["close"].iloc[0]) * args.capital, index=pd.DatetimeIndex(bench["date"]), name="Nifty_50")

    summary_rows = [
        summarize("New_V4_50_50_SF45", new_comb, ml_trades + mom_new_trades),
        summarize("Old_V4_50_50", old_comb, ml_trades + mom_old_trades),
        summarize("Mom_V4_New_SF45 (50% sleeve)", mom_new_nav, mom_new_trades),
        summarize("Mom_V4_Old (50% sleeve)", mom_old_nav, mom_old_trades),
        summarize("ML_22d (50% sleeve)", ml_nav, ml_trades),
        summarize("Nifty_50", nifty_nav, None),
    ]
    summary_df = pd.DataFrame(summary_rows)

    yearly_df = calendar_returns_table(
        {
            "Old_V4_50_50": old_comb,
            "New_V4_50_50_SF45": new_comb,
            "Nifty_50": nifty_nav,
        }
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = ARTIFACTS_DIR / "step4a_old_vs_new_summary.csv"
    out_yr = ARTIFACTS_DIR / "step4a_old_vs_new_yearly.csv"
    out_png = ARTIFACTS_DIR / "step4a_old_vs_new_chart.png"

    summary_df.to_csv(out_csv, index=False)
    yearly_df.to_csv(out_yr, index=False)
    plot_comparison(old_comb, new_comb, ml_nav, mom_old_nav, mom_new_nav, nifty_nav, yearly_df, out_png)

    print("\n=== STEP 4A: OLD V4 (50/50) vs NEW V4 (50/50 + SCOREFADE 45%) ===")
    print(summary_df.to_string(index=False))
    print("\n=== CALENDAR YEAR RETURNS (%) ===")
    print(yearly_df.to_string(index=False))
    print(f"\nSaved: {out_csv}, {out_yr}, and {out_png}")


if __name__ == "__main__":
    main()
