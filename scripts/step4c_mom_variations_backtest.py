"""
Step 4c — Mom V4 Daily Rank-Fade & Rotation Backtest
Tests exiting held stocks when their momentum fades (rank drops out of Top N
or relative score collapses) and immediately replacing them with the highest
momentum-score stock available.

Outputs:
  - artifacts/step4c_mom_variations_summary.csv
  - artifacts/step4c_mom_variations_chart.png
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
SIGNALS_PARQUET = Path("data/signals/daily_signals.parquet")
ARTIFACTS_DIR = Path("artifacts")


@dataclass(frozen=True)
class VariantConfig:
    name: str
    group: str
    rank_exit_cutoff: int | None = None      # Exit if stock falls outside Top N rank (None = disabled)
    score_fade_ratio: float | None = None    # Exit if held score < ratio * top_replacement_score
    use_50dma_exit: bool = True              # Keep Mom V4's 50 DMA trend-break exit
    weekly_rank_check: bool = False          # If True, only run rank-fade check on Fridays
    min_hold_days: int = 5                   # Prevent same-week whipsaw right after entry


VARIANTS: list[VariantConfig] = [
    VariantConfig("V0_Base_MomV4", "Baseline", rank_exit_cutoff=None, use_50dma_exit=True),
    VariantConfig("R1_DailyRank_Top15", "DailyRank", rank_exit_cutoff=15, use_50dma_exit=True),
    VariantConfig("R2_DailyRank_Top20", "DailyRank", rank_exit_cutoff=20, use_50dma_exit=True),
    VariantConfig("R3_DailyRank_Top25", "DailyRank", rank_exit_cutoff=25, use_50dma_exit=True),
    VariantConfig("R4_DailyRank_Top30", "DailyRank", rank_exit_cutoff=30, use_50dma_exit=True),
    VariantConfig("R5_PureRank_Top20_NoMA", "PureRank", rank_exit_cutoff=20, use_50dma_exit=False),
    VariantConfig("R6_WeeklyRank_Top20", "WeeklyRank", rank_exit_cutoff=20, use_50dma_exit=True, weekly_rank_check=True),
    VariantConfig("R7_ScoreFade_50pctTop1", "ScoreFade", score_fade_ratio=0.50, use_50dma_exit=True),
]


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def load_sector_map() -> dict[str, str]:
    if not SIGNALS_PARQUET.exists():
        return {}
    sig = pd.read_parquet(SIGNALS_PARQUET, columns=["symbol", "sector"])
    return sig.drop_duplicates("symbol", keep="last").set_index("symbol")["sector"].to_dict()


def load_market_data(start_date: str) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], dict[str, str]]:
    bench = pd.read_parquet(BENCHMARK_PARQUET)
    b_cols = {c.lower(): c for c in bench.columns}
    bench = bench[[b_cols["date"], b_cols["close"]]].rename(columns={b_cols["date"]: "date", b_cols["close"]: "close"})
    bench = normalize_dates(bench).sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    bench["sma50"] = bench["close"].rolling(50, min_periods=50).mean()
    bench = bench[bench["date"] >= pd.Timestamp(start_date)].reset_index(drop=True)

    date_index = pd.DatetimeIndex(bench["date"])
    n_days = len(date_index)

    sector_map = load_sector_map()
    stocks: dict[str, dict[str, np.ndarray]] = {}

    for p in sorted(RAW_STOCKS_DIR.glob("*.parquet")):
        sym = p.stem
        try:
            df = pd.read_parquet(p)
        except Exception:
            continue

        cols_lower = {c.lower(): c for c in df.columns}
        if any(k not in cols_lower for k in ["date", "open", "high", "low", "close"]):
            continue

        rename_map = {cols_lower[k]: k for k in ["date", "open", "high", "low", "close"]}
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
        valid = np.isfinite(df["close"].to_numpy(dtype=float))
        if valid.sum() < 60:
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


def precompute_daily_rankings(
    n_days: int,
    stocks: dict[str, dict[str, np.ndarray]],
) -> tuple[list[list[tuple[float, str]]], list[dict[str, int]]]:
    daily_ranked: list[list[tuple[float, str]]] = []
    daily_rank_map: list[dict[str, int]] = []

    syms = list(stocks.keys())
    for i in range(n_days):
        day_list: list[tuple[float, str]] = []
        for sym in syms:
            s = stocks[sym]
            if s["qualified"][i]:
                day_list.append((float(s["mom_score"][i]), sym))
        day_list.sort(key=lambda x: x[0], reverse=True)
        daily_ranked.append(day_list)
        daily_rank_map.append({sym: rank for rank, (_, sym) in enumerate(day_list, start=1)})

    return daily_ranked, daily_rank_map


def run_variant(
    cfg: VariantConfig,
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sector_map: dict[str, str],
    daily_ranked: list[list[tuple[float, str]]],
    daily_rank_map: list[dict[str, int]],
    initial_capital: float = 500_000.0,
    max_slots: int = 10,
    max_per_sector: int = 2,
    hard_stop_pct: float = 0.08,
    cost_bps_per_side: float = 15.0,
    cash_yield_pa: float = 0.06,
) -> tuple[pd.Series, list[dict]]:
    n_days = len(bench)
    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = pd.DatetimeIndex(bench["date"])
    weekdays = dates.weekday.to_numpy()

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

        # 2. Execute pending next-day open buys (replacements + open slots)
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

        # 3. Intraday Hard Stop-Loss Check (-8%)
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

            # 4a. Optional 50 DMA Trend-Break Exit
            if cfg.use_50dma_exit:
                ma_now = s["sma50"][i]
                ma_prev = s["sma50"][i - 1] if i > 0 else np.nan
                c_prev = s["close"][i - 1] if i > 0 else np.nan
                if np.isfinite(ma_now):
                    below_2d = np.isfinite(ma_prev) and np.isfinite(c_prev) and (c < ma_now) and (c_prev < ma_prev)
                    deep_below = c < 0.98 * ma_now
                    if below_2d or deep_below:
                        pos["pending_exit"] = True
                        pos["exit_reason"] = "50DMA_EXIT"

        # 4b. EOD Momentum-Fade Exit Check (Rank Cutoff or Relative Score Fade)
        run_fade_today = (not cfg.weekly_rank_check) or (weekdays[i] == 4)
        ranked_today = daily_ranked[i]
        rank_map_today = daily_rank_map[i]

        if run_fade_today and (cfg.rank_exit_cutoff is not None or cfg.score_fade_ratio is not None):
            top_repl_score = 0.0
            for sc, cand_sym in ranked_today:
                if cand_sym not in positions:
                    top_repl_score = sc
                    break

            for sym, pos in positions.items():
                if pos["pending_exit"]:
                    continue
                if (i - pos["entry_idx"]) < cfg.min_hold_days:
                    continue

                if cfg.rank_exit_cutoff is not None:
                    cur_rank = rank_map_today.get(sym, 999999)
                    if cur_rank > cfg.rank_exit_cutoff:
                        pos["pending_exit"] = True
                        pos["exit_reason"] = f"RANK_FADE_>{cfg.rank_exit_cutoff}"
                elif cfg.score_fade_ratio is not None:
                    cur_score = stocks[sym]["mom_score"][i]
                    if (not np.isfinite(cur_score)) or (cur_score <= 0.0) or (
                        top_repl_score > 0.0 and cur_score < cfg.score_fade_ratio * top_repl_score
                    ):
                        pos["pending_exit"] = True
                        pos["exit_reason"] = "SCORE_FADE"

        # 5. Mark-to-market NAV at EOD
        nav = cash
        for sym, pos in positions.items():
            c = stocks[sym]["close"][i]
            nav += pos["qty"] * (c if np.isfinite(c) else pos["entry_px"])
        nav_curve[i] = nav

        # 6. EOD Replacement Scan — fill all open / exiting slots with highest Mom Score stocks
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

    return pd.Series(nav_curve, index=dates, name=cfg.name), trades


def summarize(name: str, group: str, nav: pd.Series, trades: list[dict]) -> dict:
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1.0 / years) - 1.0
    rets = nav.pct_change().fillna(0.0)
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 0 else 0.0
    dd = nav / nav.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    tr_df = pd.DataFrame(trades)
    n_trades = len(tr_df)
    win_rate = float((tr_df["ret_net"] > 0).mean()) if n_trades else 0.0
    avg_win = float(tr_df.loc[tr_df["ret_net"] > 0, "ret_net"].mean()) if (n_trades and (tr_df["ret_net"] > 0).any()) else 0.0
    avg_loss = float(tr_df.loc[tr_df["ret_net"] <= 0, "ret_net"].mean()) if (n_trades and (tr_df["ret_net"] <= 0).any()) else 0.0
    avg_hold = float(tr_df["hold_days"].mean()) if n_trades else 0.0
    fade_exits = int(tr_df["reason"].str.contains("FADE", na=False).sum()) if n_trades else 0

    return {
        "variant": name,
        "group": group,
        "final_lakhs": round(float(nav.iloc[-1]) / 1e5, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "trades": n_trades,
        "fade_exits": fade_exits,
        "win_rate_pct": round(win_rate * 100.0, 1),
        "avg_win_pct": round(avg_win * 100.0, 1),
        "avg_loss_pct": round(avg_loss * 100.0, 1),
        "avg_hold_days": round(avg_hold, 1),
    }


def plot_comparison(navs: dict[str, pd.Series], bench: pd.DataFrame, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex=True)

    ax1 = axes[0]
    nifty_nav = (bench["close"] / bench["close"].iloc[0]) * 5.0
    ax1.plot(bench["date"], nifty_nav, label="Nifty 50", color="#888888", linestyle="--", linewidth=1.2)

    palette = [
        "#00e676", "#ff5252", "#29b6f6", "#ffd54f",
        "#ab47bc", "#ff7043", "#26c6da", "#ffffff",
    ]
    for idx, (name, s) in enumerate(navs.items()):
        lw = 2.4 if name in ("V0_Base_MomV4", "R2_DailyRank_Top20", "R6_WeeklyRank_Top20", "R7_ScoreFade_50pctTop1") else 1.3
        ax1.plot(s.index, s / 1e5, label=name, color=palette[idx % len(palette)], linewidth=lw)

    ax1.set_yscale("log")
    ax1.set_ylabel("Portfolio Value (₹ Lakhs, Log)")
    ax1.set_title("Mom V4: Baseline vs. Daily Momentum-Fade Rotation (₹5.0L Start)")
    ax1.grid(alpha=0.2)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.5)

    ax2 = axes[1]
    focus = ["V0_Base_MomV4", "R1_DailyRank_Top15", "R2_DailyRank_Top20", "R6_WeeklyRank_Top20", "R7_ScoreFade_50pctTop1"]
    focus_colors = {
        "V0_Base_MomV4": "#00e676",
        "R1_DailyRank_Top15": "#ff5252",
        "R2_DailyRank_Top20": "#29b6f6",
        "R6_WeeklyRank_Top20": "#26c6da",
        "R7_ScoreFade_50pctTop1": "#ffffff",
    }
    for name in focus:
        if name in navs:
            s = navs[name]
            dd = (s / s.cummax() - 1.0) * 100.0
            ax2.plot(dd.index, dd, label=name, color=focus_colors[name], linewidth=1.4)

    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(alpha=0.2)
    ax2.legend(loc="lower left", ncol=3, fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-date", default="2014-01-01", help="Backtest start date (YYYY-MM-DD)")
    parser.add_argument("--capital", type=float, default=500_000.0, help="Initial capital in INR")
    parser.add_argument("--cash-yield", type=float, default=0.06, help="Annual liquid ETF yield on idle cash")
    args = parser.parse_args()

    bench, stocks, sector_map = load_market_data(args.start_date)
    daily_ranked, daily_rank_map = precompute_daily_rankings(len(bench), stocks)

    navs: dict[str, pd.Series] = {}
    summary_rows: list[dict] = []

    for v in VARIANTS:
        nav, trades = run_variant(
            v,
            bench=bench,
            stocks=stocks,
            sector_map=sector_map,
            daily_ranked=daily_ranked,
            daily_rank_map=daily_rank_map,
            initial_capital=args.capital,
            cash_yield_pa=args.cash_yield,
        )
        navs[v.name] = nav
        summary_rows.append(summarize(v.name, v.group, nav, trades))

    summary_df = pd.DataFrame(summary_rows).sort_values("cagr_pct", ascending=False).reset_index(drop=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = ARTIFACTS_DIR / "step4c_mom_variations_summary.csv"
    out_png = ARTIFACTS_DIR / "step4c_mom_variations_chart.png"
    summary_df.to_csv(out_csv, index=False)
    plot_comparison(navs, bench, out_png)

    print("\n=== MOM V4 DAILY RANK-FADE ROTATION SUMMARY ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved: {out_csv} and {out_png}")


if __name__ == "__main__":
    main()
