"""
Mom V4 Standalone Variations Backtest
Tests:
  Part 1 (Score Variations): Adding 1M (21d) & 1W (5d) weights (0.25 / 0.25)
  Part 2 (Exit / Trailing SL Variations): Protecting profits & cutting drawdowns
  Combo: 0.25/0.25/0.25/0.25 score + Tiered Profit-Locking Trailing SL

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
    group: str  # "Baseline", "Score", "Exit", "Combo"
    w_6m: float = 0.50
    w_3m: float = 0.50
    w_1m: float = 0.00
    w_1w: float = 0.00
    exit_mode: str = "base_50dma"
    # exit_mode options:
    #   "base_50dma"     : -8% hard SL + 50 DMA (2d below or >2% below)
    #   "trail_peak_12"  : -8% hard SL + 12% trail from peak high + 50 DMA
    #   "trail_steplock" : -8% hard SL; +15%->BE; +30%->12% trail; +50%->10% trail + 50 DMA
    #   "trail_atr3"     : -8% hard SL + 3x ATR(14) Chandelier trail + 50 DMA
    #   "fast_20dma_25"  : -8% hard SL + 50 DMA; switches to 20 DMA exit once peak gain >= +25%


VARIANTS: list[VariantConfig] = [
    # Baseline
    VariantConfig("V0_Base_MomV4", "Baseline", w_6m=0.50, w_3m=0.50, w_1m=0.00, w_1w=0.00, exit_mode="base_50dma"),
    # Part 1: Score Weight Variations (1M & 1W)
    VariantConfig("V1_Score_25_25_25_25", "Score", w_6m=0.25, w_3m=0.25, w_1m=0.25, w_1w=0.25, exit_mode="base_50dma"),
    VariantConfig("V2_Score_0_50_25_25", "Score", w_6m=0.00, w_3m=0.50, w_1m=0.25, w_1w=0.25, exit_mode="base_50dma"),
    VariantConfig("V3_Score_50_0_25_25", "Score", w_6m=0.50, w_3m=0.00, w_1m=0.25, w_1w=0.25, exit_mode="base_50dma"),
    # Part 2: Trailing SL & Profit-Protection Exits (on Baseline score)
    VariantConfig("E1_Trail_Peak12", "Exit", w_6m=0.50, w_3m=0.50, exit_mode="trail_peak_12"),
    VariantConfig("E2_Trail_StepLock", "Exit", w_6m=0.50, w_3m=0.50, exit_mode="trail_steplock"),
    VariantConfig("E3_Trail_ATR3", "Exit", w_6m=0.50, w_3m=0.50, exit_mode="trail_atr3"),
    VariantConfig("E4_Fast20DMA_at25pct", "Exit", w_6m=0.50, w_3m=0.50, exit_mode="fast_20dma_25"),
    # Combo: 0.25/0.25/0.25/0.25 Score + Step-Lock Trailing SL
    VariantConfig("C1_Combo_V1_StepLock", "Combo", w_6m=0.25, w_3m=0.25, w_1m=0.25, w_1w=0.25, exit_mode="trail_steplock"),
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
    bench = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").drop_duplicates("date", keep="last")
    bench["sma50"] = bench["close"].rolling(50, min_periods=50).mean()
    bench = bench[bench["date"] >= pd.Timestamp(start_date)].reset_index(drop=True)
    dates = bench["date"]
    date_index = pd.DatetimeIndex(dates)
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
        low = df["low"].astype(float)
        prev_close = close.shift(1)

        tr = pd.concat(
            [
                (high - low).abs(),
                (high - prev_close).abs(),
                (low - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)

        df["sma20"] = close.rolling(20, min_periods=20).mean()
        df["sma50"] = close.rolling(50, min_periods=50).mean()
        df["sma200"] = close.rolling(200, min_periods=200).mean()
        df["high252"] = high.rolling(252, min_periods=200).max()
        df["ret_5d"] = close.pct_change(5)
        df["ret_21d"] = close.pct_change(21)
        df["ret_63d"] = close.pct_change(63)
        df["ret_126d"] = close.pct_change(126)
        df["vol_6m"] = close.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)
        df["atr14"] = tr.rolling(14, min_periods=14).mean()
        if has_vol:
            df["med_to_cr"] = (close * df["volume"].astype(float)).rolling(20, min_periods=10).median() / 1e7
        else:
            df["med_to_cr"] = 10.0

        df = df.set_index("date").reindex(date_index)
        valid = np.isfinite(df["close"].to_numpy(dtype=float))
        if valid.sum() < 60:
            continue

        stocks[sym] = {
            "open": df["open"].to_numpy(dtype=float),
            "high": df["high"].to_numpy(dtype=float),
            "low": df["low"].to_numpy(dtype=float),
            "close": df["close"].to_numpy(dtype=float),
            "sma20": df["sma20"].to_numpy(dtype=float),
            "sma50": df["sma50"].to_numpy(dtype=float),
            "sma200": df["sma200"].to_numpy(dtype=float),
            "high252": df["high252"].to_numpy(dtype=float),
            "ret_5d": df["ret_5d"].to_numpy(dtype=float),
            "ret_21d": df["ret_21d"].to_numpy(dtype=float),
            "ret_63d": df["ret_63d"].to_numpy(dtype=float),
            "ret_126d": df["ret_126d"].to_numpy(dtype=float),
            "vol_6m": df["vol_6m"].to_numpy(dtype=float),
            "atr14": df["atr14"].to_numpy(dtype=float),
            "med_to_cr": df["med_to_cr"].to_numpy(dtype=float),
        }

    print(f"Loaded {len(stocks)} stocks across {n_days} trading days ({date_index[0].date()} -> {date_index[-1].date()}).")
    return bench, stocks, sector_map


def run_variant(
    cfg: VariantConfig,
    bench: pd.DataFrame,
    stocks: dict[str, dict[str, np.ndarray]],
    sector_map: dict[str, str],
    initial_capital: float = 500_000.0,
    max_slots: int = 10,
    max_per_sector: int = 2,
    hard_stop_pct: float = 0.08,
    cost_bps_per_side: float = 15.0,
    cash_yield_pa: float = 0.06,
) -> tuple[pd.Series, list[dict]]:
    n_days = len(bench)
    nifty_ok = (bench["close"] > bench["sma50"]).fillna(False).to_numpy(dtype=bool)
    dates = bench["date"].to_numpy()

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
                    "peak_high": o,
                    "stop_px": o * (1.0 - hard_stop_pct),
                    "pending_exit": False,
                    "exit_reason": "",
                }
            pending_buys = []

        # 3. Intraday Stop-Loss & Trailing SL Check (uses stop_px from prior close -> zero lookahead)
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
                reason = "HARD_SL" if pos["stop_px"] <= pos["entry_px"] * (1.0 - hard_stop_pct + 1e-6) else "TRAIL_SL"
                trades.append(
                    {
                        "symbol": sym,
                        "entry_date": dates[pos["entry_idx"]],
                        "exit_date": dates[i],
                        "hold_days": i - pos["entry_idx"],
                        "ret_net": ret_net,
                        "reason": reason,
                    }
                )
                del positions[sym]
                continue

            # Update peak high & trailing stop for TOMORROW's session
            if np.isfinite(h) and h > pos["peak_high"]:
                pos["peak_high"] = h

            entry_px = pos["entry_px"]
            peak_gain = pos["peak_high"] / entry_px - 1.0
            new_stop = pos["stop_px"]

            if cfg.exit_mode == "trail_peak_12":
                new_stop = max(new_stop, pos["peak_high"] * 0.88)
            elif cfg.exit_mode == "trail_steplock":
                if peak_gain >= 0.50:
                    new_stop = max(new_stop, pos["peak_high"] * 0.90)
                elif peak_gain >= 0.30:
                    new_stop = max(new_stop, pos["peak_high"] * 0.88)
                elif peak_gain >= 0.15:
                    new_stop = max(new_stop, entry_px * 1.00)
            elif cfg.exit_mode == "trail_atr3":
                atr = s["atr14"][i]
                if np.isfinite(atr) and atr > 0:
                    new_stop = max(new_stop, pos["peak_high"] - 3.0 * atr)

            pos["stop_px"] = new_stop

            # 4. EOD Trend-Break Exit Check (scheduled for next-day open)
            use_20dma = (cfg.exit_mode == "fast_20dma_25") and (peak_gain >= 0.25)
            ma_arr = s["sma20"] if use_20dma else s["sma50"]
            ma_now = ma_arr[i]
            ma_prev = ma_arr[i - 1] if i > 0 else np.nan
            c_prev = s["close"][i - 1] if i > 0 else np.nan

            if np.isfinite(ma_now):
                below_2d = np.isfinite(ma_prev) and np.isfinite(c_prev) and (c < ma_now) and (c_prev < ma_prev)
                deep_below = c < 0.98 * ma_now
                if below_2d or deep_below:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = "20DMA_EXIT" if use_20dma else "50DMA_EXIT"

        # 5. Mark-to-market NAV at EOD
        nav = cash
        for sym, pos in positions.items():
            c = stocks[sym]["close"][i]
            nav += pos["qty"] * (c if np.isfinite(c) else pos["entry_px"])
        nav_curve[i] = nav

        # 6. EOD Entry Scan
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

        candidates: list[tuple[float, str]] = []
        for sym, s in stocks.items():
            if sym in positions:
                continue
            c = s["close"][i]
            if not np.isfinite(c):
                continue
            sma50, sma200, h252 = s["sma50"][i], s["sma200"][i], s["high252"][i]
            r126, r63, r21, r5 = s["ret_126d"][i], s["ret_63d"][i], s["ret_21d"][i], s["ret_5d"][i]
            vol, to_cr = s["vol_6m"][i], s["med_to_cr"][i]

            if not (
                np.isfinite(sma50)
                and np.isfinite(sma200)
                and np.isfinite(h252)
                and np.isfinite(r126)
                and np.isfinite(r63)
                and np.isfinite(r21)
                and np.isfinite(r5)
                and np.isfinite(vol)
                and np.isfinite(to_cr)
            ):
                continue

            if to_cr >= 10.0 and c > sma50 and c > sma200 and c >= 0.80 * h252 and r126 > 0.0:
                score = (cfg.w_6m * r126 + cfg.w_3m * r63 + cfg.w_1m * r21 + cfg.w_1w * r5) / (vol + 0.05)
                candidates.append((score, sym))

        candidates.sort(key=lambda x: x[0], reverse=True)
        chosen: list[str] = []
        for _, sym in candidates:
            sec = sector_map.get(sym, "Unknown")
            if sec != "Unknown" and sec_counts.get(sec, 0) >= max_per_sector:
                continue
            chosen.append(sym)
            if sec != "Unknown":
                sec_counts[sec] = sec_counts.get(sec, 0) + 1
            if len(chosen) >= open_slots:
                break
        pending_buys = chosen

    return pd.Series(nav_curve, index=bench["date"], name=cfg.name), trades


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

    return {
        "variant": name,
        "group": group,
        "final_lakhs": round(float(nav.iloc[-1]) / 1e5, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "trades": n_trades,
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
        "#00e676", "#29b6f6", "#ab47bc", "#ffa726",
        "#ff5252", "#ffd54f", "#26c6da", "#ec407a", "#ffffff",
    ]
    for idx, (name, s) in enumerate(navs.items()):
        lw = 2.4 if name in ("V0_Base_MomV4", "V1_Score_25_25_25_25", "E2_Trail_StepLock", "C1_Combo_V1_StepLock") else 1.3
        ax1.plot(s.index, s / 1e5, label=name, color=palette[idx % len(palette)], linewidth=lw)

    ax1.set_yscale("log")
    ax1.set_ylabel("Portfolio Value (₹ Lakhs, Log)")
    ax1.set_title("Mom V4 Variations: 1M/1W Score Weights vs. Trailing Stop-Loss Exits (₹5.0L Start)")
    ax1.grid(alpha=0.2)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.5)

    ax2 = axes[1]
    focus = ["V0_Base_MomV4", "V1_Score_25_25_25_25", "E1_Trail_Peak12", "E2_Trail_StepLock", "C1_Combo_V1_StepLock"]
    focus_colors = {
        "V0_Base_MomV4": "#00e676",
        "V1_Score_25_25_25_25": "#29b6f6",
        "E1_Trail_Peak12": "#ff5252",
        "E2_Trail_StepLock": "#ffd54f",
        "C1_Combo_V1_StepLock": "#ffffff",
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
    navs: dict[str, pd.Series] = {}
    summary_rows: list[dict] = []

    for v in VARIANTS:
        nav, trades = run_variant(
            v,
            bench=bench,
            stocks=stocks,
            sector_map=sector_map,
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

    print("\n=== MOM V4 VARIATIONS SUMMARY ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved: {out_csv} and {out_png}")


if __name__ == "__main__":
    main()
