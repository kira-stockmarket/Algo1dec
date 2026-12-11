"""
Step 4E — Mom V4 Runner Flag Hypothesis & Strict Out-of-Sample Validation

Rules:
  - Hard stop: -8.5% from entry; 50 DMA exit: 2d / -2% below 50 DMA.
  - Sticky Runner Flag: triggers on the first EOD close where net return (after
    exact Zerodha delivery costs) >= +X%, and stays ON for that trade.
  - ScoreFade 45% applies ONLY to non-runners; runners ignore ScoreFade.
  - All signals use EOD close and execute at the next open (default stop_mode:
    `close_next_open`; optional `intraday_gtt` also supported).

Protocol (Zero Peeking):
  1. Test runner levels: 8%, 10%, 12%, 15% vs. Baseline (SF45 ON, No Runner).
  2. Pick winning level STRICTLY on 2020-2023 (highest CAGR with MaxDD <= 1.0pp worse).
  3. Run 2024-2026 holdout ONCE on a fresh capital base.
  4. Evaluate 5 automated adoption gates (ALL must PASS):
     - Gate 1: CAGR rises in BOTH 2020-23 and 2024-26 vs. Baseline.
     - Gate 2: MaxDD is no more than 1.0pp worse in BOTH periods.
     - Gate 3: Neighbouring runner levels hold (plateau check in both periods).
     - Gate 4: Survives 0.25% (25 bps) one-way slippage stress test.
     - Gate 5: Survives removing the top 3 trades (by portfolio return impact).

Outputs:
  - artifacts/step4e_runner_grid.csv
  - artifacts/step4e_stress_and_gates.csv
  - artifacts/step4e_runner_chart.png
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
    score_fade_ratio: float | None = 0.45,
    runner_thresh: float | None = None,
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
    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = pd.DatetimeIndex(bench["date"])
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0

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
            port_mult = (base_eq + net_pnl) / base_eq

            trades.append(
                {
                    "symbol": sym,
                    "entry_date": str(dates[pos["entry_idx"]].date()),
                    "exit_date": str(dates[i].date()),
                    "hold_days": i - pos["entry_idx"],
                    "is_runner": pos["is_runner"],
                    "entry_px": round(pos["entry_px"], 2),
                    "exit_px": round(o, 2),
                    "net_pnl": round(net_pnl, 2),
                    "ret_net_pct": round(ret_net_pct, 2),
                    "port_mult": port_mult,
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
                positions[sym] = {
                    "qty": qty,
                    "entry_px": o,
                    "entry_idx": i,
                    "buy_cost": buy_cost,
                    "stop_px": o * (1.0 - hard_stop_pct),
                    "is_runner": False,
                    "pending_exit": False,
                    "exit_reason": "",
                }
            pending_buys = []

        # 2. Check Hard Stop, Sticky Runner Flag, and 50 DMA Exit
        for sym in list(positions.keys()):
            pos = positions[sym]
            s = stocks[sym]
            o, l, c = s["open"][i], s["low"][i], s["close"][i]
            if not np.isfinite(c):
                continue

            if stop_mode == "intraday_gtt" and np.isfinite(l) and l <= pos["stop_px"]:
                fill_px = min(o, pos["stop_px"]) if np.isfinite(o) else pos["stop_px"]
                rsn = "STOP_GAP" if (np.isfinite(o) and o <= pos["stop_px"]) else "HARD_SL"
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
                        "is_runner": pos["is_runner"],
                        "entry_px": round(pos["entry_px"], 2),
                        "exit_px": round(fill_px, 2),
                        "net_pnl": round(net_pnl, 2),
                        "ret_net_pct": round(ret_net_pct, 2),
                        "port_mult": (base_eq + net_pnl) / base_eq,
                        "exit_reason": rsn,
                    }
                )
                del positions[sym]
                continue

            # Sticky Runner Flag: first EOD close where net return >= runner_thresh
            if runner_thresh is not None and not pos["is_runner"]:
                est_sell_notional = pos["qty"] * c
                est_sell_cost = calc_sell_cost(est_sell_notional, slippage, dp_charge)
                cost_basis = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                close_net_ret = (est_sell_notional - est_sell_cost - cost_basis) / cost_basis if cost_basis > 0 else 0.0
                if close_net_ret >= runner_thresh:
                    pos["is_runner"] = True

            # Close-based Hard Stop (-8.5% from entry -> next open)
            if stop_mode == "close_next_open" and c <= pos["stop_px"]:
                pos["pending_exit"] = True
                pos["exit_reason"] = "HARD_SL_EOD"
                continue

            # 50 DMA Exit (2 consecutive closes < 50 DMA OR single close < -2% below 50 DMA)
            ma_now = s["sma50"][i]
            ma_prev = s["sma50"][i - 1] if i > 0 else np.nan
            c_prev = s["close"][i - 1] if i > 0 else np.nan
            if np.isfinite(ma_now):
                below_2d = np.isfinite(ma_prev) and np.isfinite(c_prev) and (c < ma_now) and (c_prev < ma_prev)
                deep_below = c < 0.98 * ma_now
                if below_2d or deep_below:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "50DMA_EXIT"

        # 3. EOD ScoreFade 45% Exit — APPLIES ONLY TO NON-RUNNERS
        ranked_today = daily_ranked[i]
        if score_fade_ratio is not None:
            top_repl_score = 0.0
            for sc, cand_sym in ranked_today:
                if cand_sym not in positions:
                    top_repl_score = sc
                    break

            for sym, pos in positions.items():
                if pos["pending_exit"] or pos["is_runner"] or (i - pos["entry_idx"]) < min_hold_days:
                    continue
                cur_score = stocks[sym]["mom_score"][i]
                if (not np.isfinite(cur_score)) or (cur_score <= 0.0) or (
                    top_repl_score > 0.0 and cur_score < score_fade_ratio * top_repl_score
                ):
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "SCORE_FADE_45"

        # 4. EOD NAV
        nav[step] = cash + sum(
            p["qty"] * (stocks[s]["close"][i] if np.isfinite(stocks[s]["close"][i]) else p["entry_px"])
            for s, p in positions.items()
        )

        # 5. EOD Entry Scan (only when Nifty > 50 DMA)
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
    calmar = (cagr / 100.0) / abs(max_dd / 100.0) if max_dd < 0 else 0.0

    # Ex-Top-3 trades CAGR (removes exact portfolio multiplier of the 3 biggest winners)
    cagr_ex_top3 = cagr
    if not tr.empty and len(tr) > 3:
        top3 = tr.nlargest(3, "port_mult")
        top3_mult = float(np.prod(top3["port_mult"].clip(lower=1.0).to_numpy()))
        adj_mult = max(total_mult / top3_mult, 1e-6)
        cagr_ex_top3 = (adj_mult ** (1.0 / yrs) - 1.0) * 100.0

    n_runners = int(tr["is_runner"].sum()) if (not tr.empty and "is_runner" in tr.columns) else 0
    sf_exits = int((tr["exit_reason"] == "SCORE_FADE_45").sum()) if not tr.empty else 0

    return {
        "final_lakhs": round(float(nav.iloc[-1]) / 1e5, 2),
        "cagr_pct": round(cagr, 2),
        "max_dd_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "cagr_ex_top3_pct": round(cagr_ex_top3, 2),
        "trades": len(tr),
        "win_rate_pct": round(float((tr["net_pnl"] > 0).mean()) * 100.0, 1) if len(tr) else 0.0,
        "runners_tagged": n_runners,
        "sf45_exits": sf_exits,
        "winners_ge_50pct": int((tr["ret_net_pct"] >= 50.0).sum()) if len(tr) else 0,
    }


def plot_validation(
    grid_df: pd.DataFrame,
    chosen_label: str,
    full_navs: dict[str, pd.Series],
    gates_df: pd.DataFrame,
    out_path: Path,
) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Step 4E: Runner Flag Validation — Selected on 2020-23: {chosen_label}", fontsize=13, fontweight="bold")

    ax1 = axes[0, 0]
    sub = grid_df[grid_df["variant"].isin(["Baseline_SF45", "Runner_8%", "Runner_10%", "Runner_12%", "Runner_15%"])]
    x = np.arange(len(sub))
    w = 0.35
    ax1.bar(x - w / 2, sub["train_20_23_cagr"], width=w, label="Train 2020–23 CAGR (%)", color="#29b6f6")
    ax1.bar(x + w / 2, sub["oos_24_26_cagr"], width=w, label="Holdout 2024–26 CAGR (%)", color="#00e676")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sub["variant"], fontsize=8.5, rotation=12)
    ax1.set_ylabel("CAGR (%)")
    ax1.set_title("Parameter Plateau: Train (2020–23) vs Holdout (2024–26)")
    ax1.grid(axis="y", alpha=0.2)
    ax1.legend(fontsize=8.5)

    ax2 = axes[0, 1]
    ax2.bar(x - w / 2, sub["train_20_23_dd"], width=w, label="Train 2020–23 MaxDD (%)", color="#ff8a65")
    ax2.bar(x + w / 2, sub["oos_24_26_dd"], width=w, label="Holdout 2024–26 MaxDD (%)", color="#ff5252")
    ax2.set_xticks(x)
    ax2.set_xticklabels(sub["variant"], fontsize=8.5, rotation=12)
    ax2.set_ylabel("Max Drawdown (%)")
    ax2.set_title("Drawdown Check (Gate: <= 1.0pp Worse than Baseline)")
    ax2.grid(axis="y", alpha=0.2)
    ax2.legend(fontsize=8.5)

    ax3 = axes[1, 0]
    for lbl, color, ls in [
        ("Baseline_SF45", "#ffd54f", "-"),
        (chosen_label, "#00e676", "-"),
        ("SF45_OFF", "#888888", "--"),
    ]:
        if lbl in full_navs:
            s = full_navs[lbl]
            ax3.plot(s.index, s / 1e5, label=f"{lbl} -> ₹{s.iloc[-1]/1e5:.1f}L", color=color, linestyle=ls, linewidth=2.0)
    ax3.axvline(pd.Timestamp("2024-01-01"), color="#ff5252", linestyle=":", linewidth=1.2, label="Holdout Split (2024-01-01)")
    ax3.set_yscale("log")
    ax3.set_ylabel("Value (₹ Lakhs, Log)")
    ax3.set_title("Full-Period Equity Curve (Exact Zerodha Costs)")
    ax3.grid(alpha=0.2)
    ax3.legend(loc="upper left", fontsize=8)

    ax4 = axes[1, 1]
    ax4.axis("off")
    ax4.set_title("Strict 5-Gate Adoption Scorecard", pad=10)
    y_pos = 0.88
    for r in gates_df.itertuples(index=False):
        badge = "PASS" if r.status == "PASS" else "FAIL"
        col = "#00e676" if r.status == "PASS" else "#ff5252"
        ax4.text(0.02, y_pos, f"[{badge}] {r.gate}", color=col, fontsize=10, fontweight="bold", transform=ax4.transAxes)
        ax4.text(0.05, y_pos - 0.06, f"{r.detail}", color="#e0e0e0", fontsize=8.5, transform=ax4.transAxes)
        y_pos -= 0.17

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4E: Mom V4 Runner Flag Strict Validation.")
    parser.add_argument("--capital", type=float, default=250_000.0, help="Fresh capital per test window (INR)")
    parser.add_argument("--hard-stop", type=float, default=0.085, help="Hard stop from entry (default 0.085 = -8.5%)")
    parser.add_argument(
        "--stop-mode",
        choices=["close_next_open", "intraday_gtt"],
        default="close_next_open",
        help="Hard stop execution mode (default: close_next_open)",
    )
    parser.add_argument("--slippage", type=float, default=0.0015, help="Base one-way slippage (default 0.0015)")
    parser.add_argument("--stress-slippage", type=float, default=0.0025, help="Stress one-way slippage (default 0.0025)")
    args = parser.parse_args()

    bench, stocks, sector_map = load_market_data("2020-01-01")
    daily_ranked = precompute_daily_rankings(len(bench), stocks)
    dates = pd.DatetimeIndex(bench["date"])

    train_mask = (dates >= pd.Timestamp("2020-01-01")) & (dates <= pd.Timestamp("2023-12-31"))
    oos_mask = dates >= pd.Timestamp("2024-01-01")
    train_start, train_end = int(np.where(train_mask)[0][0]), int(np.where(train_mask)[0][-1])
    oos_start, oos_end = int(np.where(oos_mask)[0][0]), int(np.where(oos_mask)[0][-1])
    full_start, full_end = 0, len(dates) - 1

    variants: list[tuple[str, float | None, float | None]] = [
        ("Baseline_SF45", 0.45, None),
        ("Runner_8%", 0.45, 0.08),
        ("Runner_10%", 0.45, 0.10),
        ("Runner_12%", 0.45, 0.12),
        ("Runner_15%", 0.45, 0.15),
        ("SF45_OFF", None, None),
    ]

    grid_rows: list[dict] = []
    full_navs: dict[str, pd.Series] = {}
    metrics_by_var: dict[str, dict] = {}

    for label, sf_ratio, r_thresh in variants:
        r_train = run_mom_v4_window(
            bench, stocks, sector_map, daily_ranked, train_start, train_end,
            score_fade_ratio=sf_ratio, runner_thresh=r_thresh, hard_stop_pct=args.hard_stop,
            stop_mode=args.stop_mode, initial_capital=args.capital, slippage=args.slippage,
        )
        r_oos = run_mom_v4_window(
            bench, stocks, sector_map, daily_ranked, oos_start, oos_end,
            score_fade_ratio=sf_ratio, runner_thresh=r_thresh, hard_stop_pct=args.hard_stop,
            stop_mode=args.stop_mode, initial_capital=args.capital, slippage=args.slippage,
        )
        r_full = run_mom_v4_window(
            bench, stocks, sector_map, daily_ranked, full_start, full_end,
            score_fade_ratio=sf_ratio, runner_thresh=r_thresh, hard_stop_pct=args.hard_stop,
            stop_mode=args.stop_mode, initial_capital=args.capital, slippage=args.slippage,
        )
        m_tr, m_oo, m_fu = calc_metrics(r_train), calc_metrics(r_oos), calc_metrics(r_full)
        full_navs[label] = r_full["nav"]
        metrics_by_var[label] = {"train": m_tr, "oos": m_oo, "full": m_fu, "thresh": r_thresh}

        grid_rows.append(
            {
                "variant": label,
                "train_20_23_cagr": m_tr["cagr_pct"],
                "train_20_23_dd": m_tr["max_dd_pct"],
                "train_ex_top3_cagr": m_tr["cagr_ex_top3_pct"],
                "oos_24_26_cagr": m_oo["cagr_pct"],
                "oos_24_26_dd": m_oo["max_dd_pct"],
                "oos_ex_top3_cagr": m_oo["cagr_ex_top3_pct"],
                "full_cagr": m_fu["cagr_pct"],
                "full_dd": m_fu["max_dd_pct"],
                "full_sharpe": m_fu["sharpe"],
                "full_trades": m_fu["trades"],
                "runners_tagged": m_fu["runners_tagged"],
                "sf45_exits": m_fu["sf45_exits"],
                "winners_ge_50pct": m_fu["winners_ge_50pct"],
            }
        )

    grid_df = pd.DataFrame(grid_rows)
    base = metrics_by_var["Baseline_SF45"]

    # STEP 1: Select winning runner level STRICTLY on 2020-2023 (zero peeking at 2024-26)
    runner_labels = ["Runner_8%", "Runner_10%", "Runner_12%", "Runner_15%"]
    eligible_train = [
        lbl for lbl in runner_labels
        if metrics_by_var[lbl]["train"]["max_dd_pct"] >= base["train"]["max_dd_pct"] - 1.0
    ]
    pool = eligible_train if eligible_train else runner_labels
    chosen_label = max(pool, key=lambda lbl: metrics_by_var[lbl]["train"]["cagr_pct"])
    chosen = metrics_by_var[chosen_label]
    chosen_thresh = chosen["thresh"]

    # STEP 2: Stress test at 25 bps one-way slippage (Baseline vs Chosen)
    base_s_tr = calc_metrics(
        run_mom_v4_window(
            bench, stocks, sector_map, daily_ranked, train_start, train_end,
            score_fade_ratio=0.45, runner_thresh=None, hard_stop_pct=args.hard_stop,
            stop_mode=args.stop_mode, initial_capital=args.capital, slippage=args.stress_slippage,
        )
    )
    base_s_oo = calc_metrics(
        run_mom_v4_window(
            bench, stocks, sector_map, daily_ranked, oos_start, oos_end,
            score_fade_ratio=0.45, runner_thresh=None, hard_stop_pct=args.hard_stop,
            stop_mode=args.stop_mode, initial_capital=args.capital, slippage=args.stress_slippage,
        )
    )
    ch_s_tr = calc_metrics(
        run_mom_v4_window(
            bench, stocks, sector_map, daily_ranked, train_start, train_end,
            score_fade_ratio=0.45, runner_thresh=chosen_thresh, hard_stop_pct=args.hard_stop,
            stop_mode=args.stop_mode, initial_capital=args.capital, slippage=args.stress_slippage,
        )
    )
    ch_s_oo = calc_metrics(
        run_mom_v4_window(
            bench, stocks, sector_map, daily_ranked, oos_start, oos_end,
            score_fade_ratio=0.45, runner_thresh=chosen_thresh, hard_stop_pct=args.hard_stop,
            stop_mode=args.stop_mode, initial_capital=args.capital, slippage=args.stress_slippage,
        )
    )

    # STEP 3: Evaluate 5 Strict Adoption Gates
    g1_pass = (chosen["train"]["cagr_pct"] > base["train"]["cagr_pct"]) and (chosen["oos"]["cagr_pct"] > base["oos"]["cagr_pct"])
    g2_pass = (chosen["train"]["max_dd_pct"] >= base["train"]["max_dd_pct"] - 1.0) and (chosen["oos"]["max_dd_pct"] >= base["oos"]["max_dd_pct"] - 1.0)

    idx_c = runner_labels.index(chosen_label)
    neighbours = [runner_labels[j] for j in (idx_c - 1, idx_c + 1) if 0 <= j < len(runner_labels)]
    g3_pass = all(
        (metrics_by_var[nb]["train"]["cagr_pct"] > base["train"]["cagr_pct"])
        and (metrics_by_var[nb]["oos"]["cagr_pct"] > base["oos"]["cagr_pct"])
        and (metrics_by_var[nb]["train"]["max_dd_pct"] >= base["train"]["max_dd_pct"] - 1.0)
        and (metrics_by_var[nb]["oos"]["max_dd_pct"] >= base["oos"]["max_dd_pct"] - 1.0)
        for nb in neighbours
    )

    g4_pass = (ch_s_tr["cagr_pct"] > base_s_tr["cagr_pct"]) and (ch_s_oo["cagr_pct"] > base_s_oo["cagr_pct"])
    g5_pass = (chosen["train"]["cagr_ex_top3_pct"] > base["train"]["cagr_ex_top3_pct"]) and (chosen["oos"]["cagr_ex_top3_pct"] > base["oos"]["cagr_ex_top3_pct"])

    gates_df = pd.DataFrame(
        [
            {
                "gate": "1. CAGR Rises in Both Periods",
                "status": "PASS" if g1_pass else "FAIL",
                "detail": f"20-23: {chosen['train']['cagr_pct']:.2f}% vs {base['train']['cagr_pct']:.2f}% | 24-26: {chosen['oos']['cagr_pct']:.2f}% vs {base['oos']['cagr_pct']:.2f}%",
            },
            {
                "gate": "2. MaxDD <= 1.0pp Worse",
                "status": "PASS" if g2_pass else "FAIL",
                "detail": f"20-23: {chosen['train']['max_dd_pct']:.2f}% vs {base['train']['max_dd_pct']:.2f}% | 24-26: {chosen['oos']['max_dd_pct']:.2f}% vs {base['oos']['max_dd_pct']:.2f}%",
            },
            {
                "gate": f"3. Neighbours Hold ({', '.join(neighbours)})",
                "status": "PASS" if g3_pass else "FAIL",
                "detail": " | ".join(
                    f"{nb}: {metrics_by_var[nb]['train']['cagr_pct']:.1f}%/{metrics_by_var[nb]['oos']['cagr_pct']:.1f}%"
                    for nb in neighbours
                ),
            },
            {
                "gate": f"4. Survives {args.stress_slippage*100:.2f}% Slippage/Side",
                "status": "PASS" if g4_pass else "FAIL",
                "detail": f"20-23: {ch_s_tr['cagr_pct']:.2f}% vs {base_s_tr['cagr_pct']:.2f}% | 24-26: {ch_s_oo['cagr_pct']:.2f}% vs {base_s_oo['cagr_pct']:.2f}%",
            },
            {
                "gate": "5. Survives Removing Top 3 Trades",
                "status": "PASS" if g5_pass else "FAIL",
                "detail": f"20-23: {chosen['train']['cagr_ex_top3_pct']:.2f}% vs {base['train']['cagr_ex_top3_pct']:.2f}% | 24-26: {chosen['oos']['cagr_ex_top3_pct']:.2f}% vs {base['oos']['cagr_ex_top3_pct']:.2f}%",
            },
        ]
    )

    overall = "PROMOTE TO 3-6M SHADOW PAPER-TRADING" if all(gates_df["status"] == "PASS") else "REJECT — KEEP CURRENT SF45"

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_grid = ARTIFACTS_DIR / "step4e_runner_grid.csv"
    out_gates = ARTIFACTS_DIR / "step4e_stress_and_gates.csv"
    out_png = ARTIFACTS_DIR / "step4e_runner_chart.png"

    grid_df.to_csv(out_grid, index=False)
    gates_df.to_csv(out_gates, index=False)
    plot_validation(grid_df, chosen_label, full_navs, gates_df, out_png)

    print(f"\n=== STEP 4E: MOM V4 RUNNER FLAG VALIDATION (Hard SL -{args.hard_stop*100:.1f}%, Stop Mode: {args.stop_mode}) ===")
    print(grid_df.to_string(index=False))
    print(f"\nSelected on 2020-2023 ONLY: {chosen_label}")
    print("\n=== 5-GATE ADOPTION CHECKLIST ===")
    print(gates_df.to_string(index=False))
    print(f"\nFINAL VERDICT: {overall}")
    print(f"Saved: {out_grid}, {out_gates}, {out_png}")


if __name__ == "__main__":
    main()
