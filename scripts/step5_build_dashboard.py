"""
Step 5 — Professional Broker-Console Dashboard for Current Live Portfolio (`docs/index.html`)

Combines ALL data sources from the original live dashboard (`data/portfolio/`,
`artifacts/step4_config.json`, `artifacts/latest_signals.csv`) with the clean
broker-terminal P&L calendar UI (Light/Dark toggle, FY/CY picker, interactive
Equity Curve + Rebalance Trigger markers, daily green/red heatmap, monthly/quarterly
matrix, click-through closed trades, live stop/target/50DMA status, sell/exit alerts,
and Top 15 ML watchlist).

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/portfolio/`, `artifacts/step4_config.json`,
    `artifacts/latest_signals.csv`, and optional `artifacts/shadow_v4/shadow_equity_curve.csv`.
  - Writes ONLY `docs/index.html`.
  - Never modifies live trades, `portfolio_state.json`, or shadow files.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PORTFOLIO_DIR = Path("data/portfolio")
STATE_JSON = PORTFOLIO_DIR / "portfolio_state.json"
LEDGER_CSV = PORTFOLIO_DIR / "trade_ledger.csv"
EQUITY_CSV = PORTFOLIO_DIR / "equity_curve.csv"

ARTIFACTS_DIR = Path("artifacts")
LATEST_SIGNALS_CSV = ARTIFACTS_DIR / "latest_signals.csv"
STEP4_CONFIG = ARTIFACTS_DIR / "step4_config.json"
SHADOW_V4_EQUITY = ARTIFACTS_DIR / "shadow_v4" / "shadow_equity_curve.csv"

DOCS_DIR = Path("docs")
OUT_HTML = DOCS_DIR / "index.html"

SLEEVE_ML = "ML 22d"
SLEEVE_MOM = "Mom V4"


def norm_sleeve(val: str | None) -> str:
    if not val or str(val).strip() == SLEEVE_ML:
        return SLEEVE_ML
    return SLEEVE_MOM


def safe_read_df(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def safe_read_records(path: Path) -> list[dict]:
    df = safe_read_df(path)
    if df.empty:
        return []
    return json.loads(df.to_json(orient="records"))


def safe_float(val, default=None):
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
        return round(float(val), 2)
    except Exception:
        return default


def build_equity_and_rebalance_payload(
    eq_df: pd.DataFrame, ledger_df: pd.DataFrame
) -> tuple[list[dict], list[dict]]:
    """
    Builds:
      - eq_series: [{d, nav, ml, mom, ml_wt}, ...] for the Chart.js equity curve
      - rebal_events: [{d, nav, type, reason, before, after, trims, net_pnl}, ...]
        Detects BOTH stock-trim rebalances (from trade_ledger.csv) and
        cash-only guardrail transfers (from single-day sleeve weight snaps in equity_curve.csv).
    """
    if eq_df is None or eq_df.empty or "date" not in eq_df.columns or "nav" not in eq_df.columns:
        return [], []

    df = eq_df.copy().sort_values("date").reset_index(drop=True)
    df["nav"] = pd.to_numeric(df["nav"], errors="coerce").fillna(0.0)
    df["nav_ml"] = pd.to_numeric(df["nav_ml"], errors="coerce").fillna(0.0) if "nav_ml" in df.columns else 0.0
    df["nav_mom"] = pd.to_numeric(df["nav_mom"], errors="coerce").fillna(0.0) if "nav_mom" in df.columns else 0.0
    df["ml_wt"] = np.where(df["nav"] > 0, (df["nav_ml"] / df["nav"]) * 100.0, 50.0)

    # 1) Stock-trim rebalances from trade_ledger.csv
    trim_by_date: dict[str, dict] = {}
    if ledger_df is not None and not ledger_df.empty and "exit_reason" in ledger_df.columns:
        mask = ledger_df["exit_reason"].astype(str).str.contains("rebal", case=False, na=False)
        for dt_str, grp in ledger_df.loc[mask].groupby("exit_date"):
            trim_by_date[str(dt_str)] = {
                "trims": int(len(grp)),
                "net_pnl": round(float(pd.to_numeric(grp["net_pnl"], errors="coerce").fillna(0.0).sum()), 2),
                "reason": str(grp["exit_reason"].iloc[0]),
            }

    # 2) Detect all rebalance dates (trim dates + cash-only guardrail jumps)
    rebal_events: list[dict] = []
    for i in range(1, len(df)):
        dt_str = str(df.loc[i, "date"])
        prev_wt = float(df.loc[i - 1, "ml_wt"])
        cur_wt = float(df.loc[i, "ml_wt"])
        prev_max = max(prev_wt, 100.0 - prev_wt)
        cur_max = max(cur_wt, 100.0 - cur_wt)
        wt_shift = abs(cur_wt - prev_wt)

        is_trim = dt_str in trim_by_date
        # Cash-only guardrail: prior day >= 64% in one sleeve and weight snapped back by >= 4.5% in 1 session
        is_cash_rebal = (not is_trim) and (prev_max >= 64.0) and (wt_shift >= 4.5) and (cur_max < prev_max)

        if is_trim or is_cash_rebal:
            info = trim_by_date.get(dt_str, {})
            rebal_events.append(
                {
                    "d": dt_str,
                    "nav": round(float(df.loc[i, "nav"]), 2),
                    "type": "Stock trim" if is_trim else "Cash-only",
                    "reason": info.get("reason", "guardrail_cash_transfer"),
                    "before": f"ML {prev_wt:.1f}% / Mom {100.0 - prev_wt:.1f}%",
                    "after": f"ML {cur_wt:.1f}% / Mom {100.0 - cur_wt:.1f}%",
                    "trims": int(info.get("trims", 0)),
                    "net_pnl": float(info.get("net_pnl", 0.0)),
                }
            )

    eq_series = [
        {
            "d": str(r.date),
            "nav": round(float(r.nav), 2),
            "ml": round(float(r.nav_ml), 2),
            "mom": round(float(r.nav_mom), 2),
            "ml_wt": round(float(r.ml_wt), 1),
        }
        for r in df.itertuples(index=False)
    ]
    return eq_series, rebal_events


def build_payload(portfolio_dir: Path = PORTFOLIO_DIR) -> dict:
    state_path = portfolio_dir / "portfolio_state.json"
    if not state_path.exists():
        raise FileNotFoundError(f"Missing {state_path}. Run Step 4B first.")

    state = json.loads(state_path.read_text(encoding="utf-8"))
    cfg = json.loads(STEP4_CONFIG.read_text(encoding="utf-8")) if STEP4_CONFIG.exists() else {}

    horizon = int(cfg.get("horizon_sessions", 22))
    ml_max_pos = int(cfg.get("ml_max_positions", 6))
    mom_max_pos = int(cfg.get("mom_max_positions", 10))
    prob_thresh = float(cfg.get("prob_threshold", 0.22))
    max_mae = float(cfg.get("max_mae_limit", -0.095))
    min_to_ml = float(cfg.get("min_turnover_cr_ml", 5.0))
    min_to_mom = float(cfg.get("min_turnover_cr_mom", 10.0))
    sma50_exit_days = int(cfg.get("sma50_exit_days", 2))
    sma50_exit_buffer = float(cfg.get("sma50_exit_buffer_pct", 0.02))
    rebal_trigger = safe_float(cfg.get("rebal_trigger_over_wt"), None)
    rebal_target = safe_float(cfg.get("rebal_target_over_wt"), None)

    ledger_df = safe_read_df(portfolio_dir / "trade_ledger.csv")
    eq_df = safe_read_df(portfolio_dir / "equity_curve.csv")
    signals = safe_read_records(LATEST_SIGNALS_CSV)

    eq_series, rebal_events = build_equity_and_rebalance_payload(eq_df, ledger_df)

    init_cap = float(state.get("initial_capital", 500_000.0))
    init_ml = float(state.get("initial_capital_ml", init_cap * 0.5))
    init_mom = float(state.get("initial_capital_mom", init_cap - init_ml))
    cash_ml = float(state.get("cash_ml", 0.0))
    cash_mom = float(state.get("cash_mom", 0.0))

    last_dt = str(
        state.get("last_processed_date")
        or (str(eq_df["date"].iloc[-1]) if not eq_df.empty and "date" in eq_df.columns else date.today().isoformat())
    )
    start_dt = str(eq_df["date"].iloc[0]) if not eq_df.empty and "date" in eq_df.columns else last_dt
    nifty_above_50 = bool(state.get("nifty_above_50", False))

    open_raw = state.get("open_positions", [])
    inv_ml = 0.0
    inv_mom = 0.0
    for p in open_raw:
        slv = norm_sleeve(p.get("sleeve"))
        mv = int(p.get("qty", 0)) * float(p.get("last_close", p.get("entry_px", 0.0)))
        if slv == SLEEVE_ML:
            inv_ml += mv
        else:
            inv_mom += mv

    nav_ml = cash_ml + inv_ml
    nav_mom = cash_mom + inv_mom
    nav = nav_ml + nav_mom
    invested = inv_ml + inv_mom
    util_pct = round((invested / nav) * 100.0, 1) if nav > 0 else 0.0

    max_dd = 0.0
    if not eq_df.empty and "nav" in eq_df.columns and len(eq_df) > 1:
        nav_s = eq_df["nav"].astype(float)
        max_dd = round(float((nav_s / nav_s.cummax() - 1.0).min() * 100.0), 2)

    # Optional read-only Shadow V4 reference
    shadow_ref = None
    sh_df = safe_read_df(SHADOW_V4_EQUITY)
    if not sh_df.empty and "nav" in sh_df.columns:
        shadow_ref = {
            "nav": round(float(sh_df["nav"].iloc[-1]), 2),
            "date": str(sh_df["date"].iloc[-1]) if "date" in sh_df.columns else "N/A",
        }

    # Closed trades array:
    # [sleeve, symbol, qty, entry_date, exit_date, entry_px, exit_px, net_pnl, reason, days_held]
    trades_list = []
    today_exits = []
    if not ledger_df.empty:
        for r in ledger_df.itertuples(index=False):
            slv = norm_sleeve(getattr(r, "sleeve", None))
            epx = safe_float(getattr(r, "entry_px", 0.0), 0.0)
            xpx = safe_float(getattr(r, "exit_px", 0.0), 0.0)
            pnl = safe_float(getattr(r, "net_pnl", 0.0), 0.0)
            xdate = str(getattr(r, "exit_date", ""))
            rsn = str(getattr(r, "exit_reason", ""))
            qty = int(getattr(r, "qty", 0) or 0)
            days = int(getattr(r, "days_held", 0) or 0)
            trades_list.append(
                [slv, str(r.symbol), qty, str(r.entry_date), xdate, epx, xpx, pnl, rsn, days]
            )
            if xdate == last_dt:
                nret = float(getattr(r, "net_ret", 0.0) or 0.0) * 100.0
                today_exits.append(
                    {
                        "sleeve": slv,
                        "symbol": str(r.symbol),
                        "type": f"CLOSED ({rsn.upper()})",
                        "qty": qty,
                        "cmp": xpx,
                        "note": f"Closed on {last_dt} | Net P&L: ₹{pnl:,.0f} ({nret:+.2f}%)",
                    }
                )

    # Open positions + sell/risk alerts
    open_list = []
    sell_alerts = []
    for p in open_raw:
        slv = norm_sleeve(p.get("sleeve"))
        epx = safe_float(p.get("entry_px"), 0.0)
        lpx = safe_float(p.get("last_close"), epx)
        qty = int(p.get("qty", 0))
        bc = safe_float(p.get("buy_cost"), 0.0)
        stop_px = safe_float(p.get("stop_px"), round(epx * 0.92, 2))
        target_px = safe_float(p.get("target_px"), None)
        if slv == SLEEVE_ML and target_px is None:
            target_px = round(epx * 1.20, 2)
        sma50_px = safe_float(p.get("last_sma50"), None)
        mom_sc = safe_float(p.get("last_mom_score"), None)
        days = int(p.get("days_held", 0) or 0)
        below_streak = int(p.get("below_sma50_streak", 0) or 0)
        exit_open = bool(p.get("exit_next_open", False))
        exit_rsn = str(p.get("exit_reason") or "")

        slv_nav = nav_ml if slv == SLEEVE_ML else nav_mom
        wt_pct = round((qty * lpx / slv_nav) * 100.0, 1) if slv_nav > 0 else 0.0
        u_ret = (lpx / epx - 1.0) if epx > 0 else 0.0
        to_stop = (lpx / stop_px - 1.0) if (stop_px and stop_px > 0) else 9.0
        to_target = (target_px / lpx - 1.0) if (target_px and lpx > 0) else None
        to_sma50 = (lpx / sma50_px - 1.0) if (sma50_px and sma50_px > 0) else None

        open_list.append(
            {
                "sleeve": slv,
                "symbol": str(p.get("symbol", "")),
                "sector": str(p.get("sector", "") or ""),
                "entry_date": str(p.get("entry_date", "")),
                "days_held": days,
                "horizon": horizon if slv == SLEEVE_ML else None,
                "qty": qty,
                "entry_px": epx,
                "last_px": lpx,
                "buy_cost": bc,
                "stop_px": stop_px,
                "target_px": target_px,
                "sma50": sma50_px,
                "mom_score": mom_sc,
                "below_sma50_streak": below_streak,
                "sleeve_wt": wt_pct,
                "exit_next_open": exit_open,
                "exit_reason": exit_rsn,
            }
        )

        if exit_open:
            rsn_lbl = "SCOREFADE 45%" if exit_rsn == "score_fade_45" else "V4 50 DMA"
            dma_txt = f"50 DMA ₹{sma50_px:.2f}" if sma50_px is not None else "50 DMA"
            note_txt = (
                f"Triggered ScoreFade 45% exit — sell at next session Open ({u_ret * 100:+.2f}%)"
                if exit_rsn == "score_fade_45"
                else f"Triggered 50-DMA exit ({dma_txt}) — sell at next session Open ({u_ret * 100:+.2f}%)"
            )
            sell_alerts.append(
                {
                    "sleeve": slv,
                    "symbol": str(p.get("symbol", "")),
                    "type": f"SELL NEXT OPEN ({rsn_lbl})",
                    "qty": qty,
                    "cmp": lpx,
                    "note": note_txt,
                }
            )
        elif slv == SLEEVE_MOM and below_streak >= 1:
            dma_txt = f"₹{sma50_px:.2f}" if sma50_px is not None else "50 DMA"
            sell_alerts.append(
                {
                    "sleeve": slv,
                    "symbol": str(p.get("symbol", "")),
                    "type": "DAY 1 < 50 DMA",
                    "qty": qty,
                    "cmp": lpx,
                    "note": f"Day {below_streak} close below 50 DMA ({dma_txt}) — exits next open if < 50 DMA again",
                }
            )
        elif slv == SLEEVE_ML and days >= horizon - 1:
            sell_alerts.append(
                {
                    "sleeve": slv,
                    "symbol": str(p.get("symbol", "")),
                    "type": "TIME_EXIT_DUE",
                    "qty": qty,
                    "cmp": lpx,
                    "note": f"Day {days}/{horizon} — exit at next session close if target/stop not hit",
                }
            )
        elif to_stop <= 0.02:
            sell_alerts.append(
                {
                    "sleeve": slv,
                    "symbol": str(p.get("symbol", "")),
                    "type": "NEAR_STOP",
                    "qty": qty,
                    "cmp": lpx,
                    "note": f"Within {to_stop * 100:.1f}% of -8% stop — verify GTT at ₹{stop_px:.2f}",
                }
            )
        elif to_target is not None and to_target <= 0.03:
            sell_alerts.append(
                {
                    "sleeve": slv,
                    "symbol": str(p.get("symbol", "")),
                    "type": "NEAR_TARGET",
                    "qty": qty,
                    "cmp": lpx,
                    "note": f"Within {to_target * 100:.1f}% of +20% target — verify GTT at ₹{target_px:.2f}",
                }
            )
        elif slv == SLEEVE_MOM and to_sma50 is not None and to_sma50 <= 0.025:
            sell_alerts.append(
                {
                    "sleeve": slv,
                    "symbol": str(p.get("symbol", "")),
                    "type": "NEAR_50DMA",
                    "qty": qty,
                    "cmp": lpx,
                    "note": f"Within {to_sma50 * 100:.1f}% of 50 DMA (₹{sma50_px:.2f}) — watch close",
                }
            )

    sell_alerts.extend(today_exits)

    pending_buys = []
    for o in state.get("pending_buys", []):
        pending_buys.append(
            {
                "sleeve": norm_sleeve(o.get("sleeve")),
                "symbol": str(o.get("symbol", "")),
                "sector": str(o.get("sector", "") or ""),
                "ref_close": safe_float(o.get("ref_close"), 0.0),
                "est_qty": int(o.get("est_qty", 0) or 0),
                "alloc_cash": safe_float(o.get("alloc_cash"), 0.0),
                "score_label": str(o.get("score_label") or o.get("score") or ""),
                "stop_ref": safe_float(o.get("stop_ref"), None),
                "target_ref": safe_float(o.get("target_ref"), None),
            }
        )

    top_watchlist = sorted(signals, key=lambda r: float(r.get("cs_rank") if r.get("cs_rank") is not None else 999))[:15]
    ist_now = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d %H:%M IST")

    return {
        "meta": {
            "as_of": last_dt,
            "start_date": start_dt,
            "generated_at": ist_now,
            "initial_capital": round(init_cap, 2),
            "initial_ml": round(init_ml, 2),
            "initial_mom": round(init_mom, 2),
            "nav": round(nav, 2),
            "nav_ml": round(nav_ml, 2),
            "nav_mom": round(nav_mom, 2),
            "cash_ml": round(cash_ml, 2),
            "cash_mom": round(cash_mom, 2),
            "utilization_pct": util_pct,
            "max_dd_pct": max_dd,
            "nifty_above_50": nifty_above_50,
            "ml_max_positions": ml_max_pos,
            "mom_max_positions": mom_max_pos,
            "horizon": horizon,
            "rebal_trigger": rebal_trigger,
            "rebal_target": rebal_target,
            "gate": {
                "p_hit": prob_thresh,
                "pred_mae": max_mae,
                "min_to_ml": min_to_ml,
                "min_to_mom": min_to_mom,
                "sma50_exit_days": sma50_exit_days,
                "sma50_exit_buffer": sma50_exit_buffer,
            },
            "shadow_ref": shadow_ref,
        },
        "eq": eq_series,
        "rebals": rebal_events,
        "pending_buys": pending_buys,
        "sell_alerts": sell_alerts,
        "trades": trades_list,
        "open": open_list,
        "watchlist": top_watchlist,
    }


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Dual-Sleeve V4 — Live Portfolio Console</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<style>
:root{
  --bg:#ffffff;--surf:#ffffff;--fg:#2f3440;--mut:#737987;--line:#e6e8ec;--empty:#f0f1f3;
  --acc:#1d5fd0;--up:#16803c;--dn:#d6402b;--warn:#b45309;--pink:#db2777;
  --g1:#bdebbd;--g2:#7fd87f;--g3:#2fbf3f;--r1:#ffc1bc;--r2:#ff7d78;--r3:#e91d12;
  --pill-bg:#f3f4f6;--f:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;
  color-scheme:light;
}
@media(prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    --bg:#15171c;--surf:#1a1d24;--fg:#e4e6eb;--mut:#969cab;--line:#2c3039;--empty:#252932;
    --acc:#6c9cff;--up:#4cc774;--dn:#ff7664;--warn:#fbbf24;--pink:#f472b6;
    --g1:#1f4a2c;--g2:#2c8044;--g3:#4cd46a;--r1:#58282a;--r2:#a63b37;--r3:#ff544a;
    --pill-bg:#232732;color-scheme:dark;
  }
}
:root[data-theme="dark"]{
  --bg:#15171c;--surf:#1a1d24;--fg:#e4e6eb;--mut:#969cab;--line:#2c3039;--empty:#252932;
  --acc:#6c9cff;--up:#4cc774;--dn:#ff7664;--warn:#fbbf24;--pink:#f472b6;
  --g1:#1f4a2c;--g2:#2c8044;--g3:#4cd46a;--r1:#58282a;--r2:#a63b37;--r3:#ff544a;
  --pill-bg:#232732;color-scheme:dark;
}
*{box-sizing:border-box}
body{
  margin:0;background:var(--bg);color:var(--fg);font:13.5px/1.45 var(--f);
  font-variant-numeric:tabular-nums;
  padding-top:max(24px,env(safe-area-inset-top,0px));
  padding-bottom:max(36px,env(safe-area-inset-bottom,0px));
  padding-left:max(16px,env(safe-area-inset-left,0px));
  padding-right:max(16px,env(safe-area-inset-right,0px));
}
main{max-width:1160px;margin:auto;display:flex;flex-direction:column;gap:22px}
header{display:flex;justify-content:space-between;align-items:flex-start;gap:14px;flex-wrap:wrap}
h1{font-size:21px;font-weight:600;margin:0 0 4px;letter-spacing:-.01em}
h2{font-size:14.5px;font-weight:600;margin:0 0 10px}
.mut{color:var(--mut)}.up{color:var(--up);font-weight:500}.dn{color:var(--dn);font-weight:500}.warn{color:var(--warn);font-weight:500}
.notice{
  font-size:12px;color:var(--mut);border:1px solid var(--line);border-left:3px solid var(--up);
  border-radius:4px;padding:8px 12px;background:var(--surf);
}
.bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.controls{display:flex;flex-direction:column;gap:8px}
button{
  font:inherit;font-size:12.5px;color:var(--fg);background:none;
  border:1px solid var(--line);border-radius:4px;padding:5px 11px;cursor:pointer;
}
button:hover{border-color:var(--mut)}
button[aria-pressed="true"]{border-color:var(--acc);color:var(--acc);font-weight:600}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px}
.cards div{border:1px solid var(--line);border-radius:4px;padding:11px 13px;background:var(--surf)}
.cards .lbl{font-size:11.5px;color:var(--mut);display:block}
.cards b{display:block;font-size:18px;font-weight:600;margin-top:5px}
.cards .sub{font-size:11px;color:var(--mut);display:block;margin-top:3px}
.chart-box{border:1px solid var(--line);border-radius:4px;padding:14px;background:var(--surf)}
.chart-wrap{height:260px;position:relative;margin-top:10px}
.rebal-strip{display:flex;flex-wrap:wrap;gap:7px;margin-top:12px;font-size:11.5px}
.rebal-chip{
  padding:4px 8px;border-radius:4px;border:1px solid rgba(236,72,153,.4);
  background:rgba(236,72,153,.09);color:var(--fg);
}
.rebal-chip b{color:var(--pink)}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:900px){.two{grid-template-columns:1fr}}
.scroll{overflow-x:auto}
#cal{display:flex;gap:9px;padding-bottom:4px;width:max-content}
.m{display:grid;grid-template-rows:repeat(7,13px);grid-auto-flow:column;grid-auto-columns:13px;gap:3px}
.c{width:13px;height:13px;background:var(--empty);border:0;padding:0;border-radius:1px}
button.c{cursor:pointer}.c.x{visibility:hidden}.c.sel{outline:2px solid var(--acc)}
.ml{font-size:11px;color:var(--mut);margin-top:6px;text-transform:uppercase}
#info{min-height:1.4em;margin-top:8px;font-size:12.5px}
table{border-collapse:collapse;width:100%;font-size:12px;white-space:nowrap}
th,td{padding:7px 6px;text-align:right;border-bottom:1px solid var(--line)}
th{color:var(--mut);font-weight:500;font-size:11.5px}
th:first-child,td:first-child,th.l,td.l{text-align:left}
.pill{
  display:inline-block;padding:1px 6px;border-radius:3px;font-size:11px;
  font-weight:600;background:var(--pill-bg);border:1px solid var(--line);
}
.pill.mom{color:var(--up)}.pill.ml{color:var(--acc)}.pill.warn{color:var(--warn)}.pill.exit{color:var(--dn);margin-left:4px}
.subline{display:block;font-size:10.5px;color:var(--mut);font-weight:400}
.headrow{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px}
.search{
  font:inherit;font-size:12px;color:var(--fg);background:var(--surf);
  border:1px solid var(--line);border-radius:4px;padding:4px 9px;width:210px;
}
</style>
</head>
<body>
<main>
  <header>
    <div>
      <h1>Nifty 500 Dual-Sleeve Desk — Live Console</h1>
      <div class="mut" id="subtitle"></div>
    </div>
    <button id="themeBtn" type="button">Dark mode</button>
  </header>

  <div class="notice" id="regimeBanner"></div>

  <div class="controls">
    <div class="bar" id="mode"></div>
    <div class="bar" id="years"></div>
    <div class="bar" id="sl"></div>
  </div>

  <div class="cards" id="cards"></div>

  <section class="chart-box">
    <div class="headrow" style="margin-bottom:2px">
      <div>
        <h2 style="margin:0">Portfolio Equity Curve &amp; Rebalance Triggers</h2>
        <div class="mut" id="rebalSub" style="font-size:12px;margin-top:2px"></div>
      </div>
      <div class="bar" id="eqRangeBar"></div>
    </div>
    <div class="chart-wrap"><canvas id="navChart"></canvas></div>
    <div class="rebal-strip" id="rebalStrip"></div>
  </section>

  <div class="two">
    <section>
      <h2 id="bh">What to BUY (Next session open)</h2>
      <div class="scroll"><table id="buys"></table></div>
    </section>
    <section>
      <h2 id="sh">What to SELL / Exit alerts</h2>
      <div class="scroll"><table id="sells"></table></div>
    </section>
  </div>

  <section>
    <h2 id="oh"></h2>
    <div class="scroll"><table id="op"></table></div>
  </section>

  <section>
    <h2 id="ct"></h2>
    <div class="scroll"><div id="cal"></div></div>
    <div id="info" class="mut" aria-live="polite"></div>
  </section>

  <section>
    <h2>Month wise, quarter wise and year wise</h2>
    <div class="bar" id="qv" style="margin-bottom:10px"></div>
    <div class="scroll"><table id="mat"></table></div>
  </section>

  <section>
    <div class="headrow">
      <h2 id="tt" style="margin:0"></h2>
      <input class="search" id="trSearch" type="text" placeholder="Filter symbol or reason..." />
    </div>
    <div class="scroll"><table id="tr"></table></div>
  </section>

  <section>
    <h2>Top 15 ML Watchlist (Latest close)</h2>
    <div class="scroll"><table id="wl"></table></div>
  </section>
</main>

<script>
const DATA = __PAYLOAD_JSON__;
const T = DATA.trades;
const O = DATA.open;
const M = DATA.meta;
const EQ = DATA.eq || [];
const REBALS = DATA.rebals || [];
const BUYS = DATA.pending_buys || [];
const SELLS = DATA.sell_alerts || [];
const WL = DATA.watchlist || [];
const MN = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");

let fy = true, yr = null, sl = "All", day = null, mon = null, qm = false, qSearch = "";
let eqRange = "ALL", navChartInst = null;
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
const inr = v => (v < 0 ? "-" : "") + "₹" + Math.abs(v).toLocaleString("en-IN", {maximumFractionDigits: 0});
const px = v => v === null || v === undefined ? "–" : "₹" + Number(v).toLocaleString("en-IN", {minimumFractionDigits: 2, maximumFractionDigits: 2});
const col = v => `<span class="${v < 0 ? 'dn' : 'up'}">${inr(v)}</span>`;
const colPct = v => `<span class="${v < 0 ? 'dn' : 'up'}">${v >= 0 ? '+' : ''}${v.toFixed(2)}%</span>`;
const yOf = d => { const y = +d.slice(0,4), m = +d.slice(5,7); return fy && m < 4 ? y - 1 : y; };
const yl = y => fy ? `FY ${y}-${String(y+1).slice(2)}` : String(y);
const sumPnl = a => a.reduce((s, t) => s + t[7], 0);
const nice = d => d && d.length >= 10 ? `${+d.slice(8,10)} ${MN[+d.slice(5,7)-1]} ${d.slice(0,4)}` : (d || "–");

function isDarkMode(){
  const dt = document.documentElement.getAttribute("data-theme");
  if(dt) return dt === "dark";
  return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
}

function initTheme(){
  const btn = $("themeBtn");
  const sync = () => { btn.textContent = isDarkMode() ? "Light mode" : "Dark mode"; };
  btn.onclick = () => {
    document.documentElement.setAttribute("data-theme", isDarkMode() ? "light" : "dark");
    sync();
    renderNavChart();
  };
  sync();
}

function btns(id, items, cur, fn){
  $(id).innerHTML = "";
  for(const [v, l] of items){
    const b = document.createElement("button");
    b.textContent = l;
    b.setAttribute("aria-pressed", v === cur);
    b.onclick = () => { fn(v); render(); };
    $(id).append(b);
  }
}

function renderNavChart(){
  btns("eqRangeBar", [["ALL","All"],["1Y","1Y"],["YTD","YTD"]], eqRange, v => { eqRange = v; });
  const sub = $("rebalSub");
  const strip = $("rebalStrip");

  if(!EQ.length || typeof Chart === "undefined"){
    if(sub) sub.textContent = "Equity curve data unavailable.";
    if(strip) strip.innerHTML = "";
    return;
  }

  const lastDate = EQ[EQ.length - 1].d;
  const lastYr = lastDate.slice(0, 4);
  let rows = EQ;
  if(eqRange === "YTD") rows = EQ.filter(x => x.d.startsWith(lastYr));
  else if(eqRange === "1Y") rows = EQ.slice(-252);

  const rebalMap = new Map(REBALS.map(r => [r.d, r]));
  const labels = rows.map(x => x.d);
  const navVals = rows.map(x => x.nav);
  const mlVals = rows.map(x => x.ml);
  const momVals = rows.map(x => x.mom);
  const rebalPts = rows.map(x => (rebalMap.has(x.d) ? x.nav : null));

  const dark = isDarkMode();
  const gridCol = dark ? "rgba(255,255,255,0.08)" : "rgba(0,0,0,0.08)";
  const txtCol = dark ? "#969cab" : "#737987";

  const ctx = $("navChart").getContext("2d");
  if(navChartInst) navChartInst.destroy();

  navChartInst = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        { label: "Combined NAV", data: navVals, borderColor: dark ? "#4cc774" : "#16803c", borderWidth: 2, pointRadius: 0, tension: 0.15 },
        { label: "ML 22d", data: mlVals, borderColor: dark ? "#6c9cff" : "#1d5fd0", borderWidth: 1.4, borderDash: [4, 3], pointRadius: 0, tension: 0.15 },
        { label: "Mom V4", data: momVals, borderColor: dark ? "#fbbf24" : "#d97706", borderWidth: 1.4, borderDash: [4, 3], pointRadius: 0, tension: 0.15 },
        {
          label: "Rebalance Triggered",
          data: rebalPts,
          showLine: false,
          pointStyle: "rectRot",
          pointRadius: 7,
          pointHoverRadius: 9,
          pointBackgroundColor: "#ec4899",
          pointBorderColor: "#ffffff",
          pointBorderWidth: 1.5
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { labels: { color: txtCol, boxWidth: 12, font: { size: 11 } } },
        tooltip: {
          callbacks: {
            label: c => {
              if(c.dataset.label === "Rebalance Triggered"){
                const ev = rebalMap.get(labels[c.dataIndex]);
                return ev ? `◆ Rebalance (${ev.type}): ${ev.before} → ${ev.after}` : null;
              }
              return `${c.dataset.label}: ${inr(Number(c.raw))}`;
            }
          }
        }
      },
      scales: {
        x: { ticks: { color: txtCol, maxTicksLimit: 8, font: { size: 11 } }, grid: { display: false } },
        y: {
          ticks: {
            color: txtCol,
            font: { size: 11 },
            callback: v => "₹" + (v / 1e5).toFixed(1) + "L"
          },
          grid: { color: gridCol }
        }
      }
    }
  });

  const guardTxt = (M.rebal_trigger && M.rebal_target)
    ? `Guardrail ${(M.rebal_trigger*100).toFixed(0)}%→${(M.rebal_target*100).toFixed(0)}% active`
    : "Rebalance monitor";
  if(sub) sub.textContent = `${guardTxt} · ${REBALS.length} rebalance event${REBALS.length === 1 ? "" : "s"} detected across history`;
  if(strip){
    if(!REBALS.length){
      strip.innerHTML = `<span class="mut">No rebalance event triggered yet.</span>`;
    } else {
      strip.innerHTML = REBALS.map(ev =>
        `<span class="rebal-chip">
          <b>◆ ${nice(ev.d)}</b> · ${esc(ev.type)} · ${esc(ev.before)} → <b>${esc(ev.after)}</b>${ev.trims ? ` (${ev.trims} trim${ev.trims > 1 ? "s" : ""})` : ""}
        </span>`
      ).join("");
    }
  }
}

function statusPill(o){
  if(o.sleeve === "ML 22d"){
    return `<span class="pill ml">ML Day ${o.days_held}/${o.horizon || 22}</span>`;
  }
  if(o.below_sma50_streak >= 1 && !o.exit_next_open){
    return `<span class="pill warn">Day ${o.below_sma50_streak} &lt; 50 DMA</span>`;
  }
  return `<span class="pill mom">50 DMA + SF45</span>`;
}

function stopCell(o){
  if(o.sleeve === "ML 22d"){
    return `${px(o.stop_px)}<span class="subline">-8% Hard SL</span>`;
  }
  const s50 = o.sma50 !== null ? `50D ${px(o.sma50)}` : "50 DMA";
  return `${px(o.stop_px)}<span class="subline">-8% SL · ${s50}</span>`;
}

function targetCell(o){
  if(o.sleeve === "ML 22d"){
    return `${px(o.target_px)}<span class="subline">+20% Target</span>`;
  }
  const sc = o.mom_score !== null ? `Mom ${o.mom_score.toFixed(2)}` : "ScoreFade 45%";
  return `ScoreFade 45%<span class="subline">${sc} · Uncapped</span>`;
}

function renderOrdersAndAlerts(){
  const bRows = BUYS.filter(b => sl === "All" || b.sleeve === sl).map(b => {
    const slStr = b.stop_ref ? px(b.stop_ref) : (b.ref_close ? px(b.ref_close * 0.92) : "–");
    const tgtStr = b.target_ref ? px(b.target_ref) : "50 DMA / SF45";
    return `<tr>
      <td class="l"><b>${esc(b.symbol)}</b><span class="subline">${esc(b.sleeve)}</span></td>
      <td>~${b.est_qty}</td>
      <td>${px(b.ref_close)}</td>
      <td class="dn">${slStr}</td>
      <td class="up">${tgtStr}</td>
      <td>${inr(b.alloc_cash)}</td>
    </tr>`;
  });
  $("bh").textContent = `What to BUY — Next session open (${bRows.length})`;
  $("buys").innerHTML = "<tr><th class='l'>Symbol</th><th>Qty</th><th>CMP</th><th>Stop</th><th>Target / Trail</th><th>Alloc</th></tr>"
    + (bRows.length ? bRows.join("") : `<tr><td colspan="6" class="l mut">No BUY orders queued for next morning.</td></tr>`);

  const sRows = SELLS.filter(a => sl === "All" || a.sleeve === sl).map(a => {
    const t = String(a.type || "");
    const cCls = t.includes("TARGET") ? "up" : ((t.includes("SELL") || t.includes("STOP")) ? "dn" : "warn");
    return `<tr>
      <td class="l"><b>${esc(a.symbol)}</b><span class="subline">${esc(a.sleeve)}</span></td>
      <td class="l"><span class="${cCls}">${esc(t)}</span></td>
      <td>${a.qty}</td>
      <td>${px(a.cmp)}</td>
      <td class="l">${esc(a.note)}</td>
    </tr>`;
  });
  $("sh").textContent = `What to SELL / Exit alerts (${sRows.length})`;
  $("sells").innerHTML = "<tr><th class='l'>Symbol</th><th class='l'>Status</th><th>Qty</th><th>CMP</th><th class='l'>Action note</th></tr>"
    + (sRows.length ? sRows.join("") : `<tr><td colspan="5" class="l mut">No immediate sell alerts. Maintain -8% GTT stops.</td></tr>`);
}

function renderWatchlist(){
  if(!WL.length){
    $("wl").innerHTML = `<tr><td class="l mut">No latest_signals.csv found.</td></tr>`;
    return;
  }
  const maeLim = M.gate ? M.gate.pred_mae : -0.095;
  $("wl").innerHTML = "<tr><th>Rank</th><th class='l'>Symbol</th><th class='l'>Action</th><th>CMP</th><th>p_hit</th><th>Pred MAE</th><th>Net EV</th><th>20d TO (₹ Cr)</th></tr>"
    + WL.map(w => {
      const act = String(w.action || "");
      const aCls = act === "BUY_NEXT_OPEN" ? "up" : "mut";
      const ph = w.p_hit != null ? (Number(w.p_hit) * 100).toFixed(1) + "%" : "–";
      const mae = w.pred_mae != null ? (Number(w.pred_mae) * 100).toFixed(1) + "%" : "–";
      const maeCls = w.pred_mae != null && Number(w.pred_mae) < maeLim ? "dn" : "";
      const ev = w.ev_score != null ? (Number(w.ev_score) * 100).toFixed(2) + "%" : "–";
      const evCls = w.ev_score != null ? (Number(w.ev_score) > 0 ? "up" : "dn") : "";
      const to = w.med_to_20_cr != null && !isNaN(w.med_to_20_cr) ? Number(w.med_to_20_cr).toFixed(1) : "–";
      return `<tr>
        <td>${w.cs_rank ?? "–"}</td>
        <td class="l"><b>${esc(w.symbol)}</b></td>
        <td class="l"><span class="${aCls}">${esc(act)}</span></td>
        <td>${px(w.ref_close)}</td>
        <td>${ph}</td>
        <td class="${maeCls}">${mae}</td>
        <td class="${evCls}">${ev}</td>
        <td>${to}</td>
      </tr>`;
    }).join("");
}

function render(){
  const mlPct = M.nav > 0 ? (M.nav_ml / M.nav * 100).toFixed(1) : "50.0";
  const momPct = M.nav > 0 ? (M.nav_mom / M.nav * 100).toFixed(1) : "50.0";
  $("subtitle").textContent = `50% ML 22d (${M.ml_max_positions} slots) + 50% Mom V4 (${M.mom_max_positions} slots, 50-DMA & ScoreFade 45%) • Split ${mlPct}%/${momPct}% • As of ${nice(M.as_of)} • Updated ${M.generated_at}`;
  const regHtml = M.nifty_above_50
    ? `<span class="up">BULLISH (Nifty &gt; 50 DMA)</span>`
    : `<span class="dn">DEFENSIVE (Nifty &lt; 50 DMA)</span>`;
  const gateTxt = `ML gate: p&ge;${(M.gate.p_hit*100).toFixed(0)}%, MAE&ge;${(M.gate.pred_mae*100).toFixed(1)}%`;
  const shTxt = M.shadow_ref
    ? ` &nbsp;|&nbsp; Parallel Shadow V4 (2Stg_Cap20): <b>${inr(M.shadow_ref.nav)}</b> (${nice(M.shadow_ref.date)})`
    : "";
  $("regimeBanner").innerHTML = `<b>Regime:</b> ${regHtml} &nbsp;|&nbsp; ${gateTxt}${shTxt}`;

  const all = T.filter(t => sl === "All" || t[0] === sl);
  const ysSet = new Set(T.map(t => yOf(t[4])));
  ysSet.add(yOf(M.as_of));
  const ys = [...ysSet].sort((a,b) => a - b);
  if(!ys.includes(yr)) yr = ys.at(-1);

  btns("mode", [[true,"Financial year (Apr–Mar)"],[false,"Calendar year"]], fy, v => { fy = v; yr = day = mon = null; });
  btns("years", ys.map(y => [y, yl(y)]), yr, v => { yr = v; day = mon = null; });
  btns("sl", [["All","All strategies"],["ML 22d","ML 22d"],["Mom V4","Mom V4"]], sl, v => { sl = v; day = mon = null; });
  btns("qv", [[false,"Monthly"],[true,"Quarterly"]], qm, v => { qm = v; mon = null; });

  const oo = O.filter(o => sl === "All" || o.sleeve === sl);
  const unrealOf = o => (o.last_px - o.entry_px) * o.qty - o.buy_cost;
  const U = oo.reduce((s, o) => s + unrealOf(o), 0);

  const cur = all.filter(t => yOf(t[4]) === yr);
  const D = {};
  cur.forEach(t => D[t[4]] = (D[t[4]] || 0) + t[7]);
  const dv = Object.values(D), wDays = dv.filter(v => v > 0).length;
  const cost = cur.reduce((s, t) => s + ((t[6] - t[5]) * t[2] - t[7]), 0);
  const totRetPct = M.initial_capital > 0 ? ((M.nav / M.initial_capital) - 1) * 100 : 0;

  const card = (l, v, sub="") => `<div><span class="lbl">${l}</span><b>${v}</b>${sub ? `<span class="sub">${sub}</span>` : ""}</div>`;
  $("cards").innerHTML =
    card("Portfolio NAV", col(M.nav), `${totRetPct >= 0 ? "+" : ""}${totRetPct.toFixed(2)}% · DD ${M.max_dd_pct.toFixed(2)}%`)
    + card("Net realised, " + yl(yr), col(sumPnl(cur)), `Costs: ${inr(cost)}`)
    + card("All years realised", col(sumPnl(all)), `Cash: ${inr(M.cash_ml + M.cash_mom)}`)
    + card("Unrealised, open", col(U), `${oo.length} open · Util ${M.utilization_pct.toFixed(1)}%`)
    + card("Total incl. unrealised", col(sumPnl(all) + U), `ML ${inr(M.nav_ml)} · Mom ${inr(M.nav_mom)}`)
    + card("Trades won", `${cur.filter(t => t[7] > 0).length} of ${cur.length}`, `Green/red days: ${wDays} / ${dv.length - wDays}`)
    + card("Best / worst exit day", dv.length ? `${col(Math.max(...dv))}` : "–", dv.length ? `Worst: ${inr(Math.min(...dv))}` : "No exits in period");

  renderNavChart();
  renderOrdersAndAlerts();

  // Open Positions Table
  $("oh").textContent = `Open positions, unrealised as of ${nice(M.as_of)} (${oo.length})`;
  const openRows = oo.slice().sort((a,b) => unrealOf(b) - unrealOf(a)).map(o => {
    const upnl = unrealOf(o);
    const rpct = o.entry_px > 0 ? ((o.last_px / o.entry_px) - 1) * 100 : 0;
    const flag = o.exit_next_open ? `<span class="pill exit">EXIT OPEN</span>` : "";
    return `<tr>
      <td class="l"><b>${esc(o.symbol)}</b>${flag}</td>
      <td class="l">${esc(o.sleeve)}</td>
      <td class="l">${statusPill(o)}</td>
      <td class="l">${nice(o.entry_date)}</td>
      <td>${o.qty}</td>
      <td>${px(o.entry_px)}</td>
      <td>${px(o.last_px)}</td>
      <td>${stopCell(o)}</td>
      <td>${targetCell(o)}</td>
      <td>${o.sleeve_wt.toFixed(1)}%</td>
      <td>${colPct(rpct)}</td>
      <td>${col(upnl)}</td>
    </tr>`;
  });
  $("op").innerHTML =
    "<tr><th class='l'>Symbol</th><th class='l'>Strategy</th><th class='l'>Status</th><th class='l'>Entry date</th><th>Qty</th><th>Entry</th><th>Last close</th><th>Stop loss / 50 DMA</th><th>Target / Exit rule</th><th>Sleeve wt</th><th>Return</th><th>Unrealised P&L</th></tr>"
    + (openRows.length ? openRows.join("") + `<tr><td class="l"><b>Total</b></td><td colspan="10"></td><td><b>${col(U)}</b></td></tr>`
                       : `<tr><td colspan="12" class="l mut">No open positions.</td></tr>`);

  // Daily Realised P&L Heatmap Calendar
  const abs = Object.values(D).map(Math.abs).sort((a,b) => a - b);
  const q = p => abs.length ? abs[Math.floor(p * (abs.length - 1))] : 0;
  const lo = q(0.5), hi = q(0.85);
  $("ct").textContent = "Day wise realised P&L, " + yl(yr);
  $("cal").innerHTML = "";
  for(let i = 0; i < 12; i++){
    const m = (fy ? i + 3 : i) % 12;
    const y = fy && i > 8 ? yr + 1 : yr;
    const wrap = document.createElement("div");
    const g = document.createElement("div");
    g.className = "m";
    const off = (new Date(y, m, 1).getDay() + 6) % 7;
    const n = new Date(y, m + 1, 0).getDate();
    for(let k = 0; k < off; k++) g.insertAdjacentHTML("beforeend", '<span class="c x"></span>');
    for(let d = 1; d <= n; d++){
      const key = `${y}-${String(m+1).padStart(2,"0")}-${String(d).padStart(2,"0")}`;
      const v = D[key];
      const c = document.createElement(v === undefined ? "span" : "button");
      c.className = "c" + (day === key ? " sel" : "");
      if(v !== undefined){
        const a = Math.abs(v);
        c.style.background = `var(--${v < 0 ? 'r' : 'g'}${a > hi ? 3 : a > lo ? 2 : 1})`;
        const txt = `${nice(key)}: ${inr(v)}`;
        c.title = txt;
        c.setAttribute("aria-label", txt);
        c.onclick = () => { day = key; mon = null; render(); };
      }
      g.append(c);
    }
    const l = document.createElement("div");
    l.className = "ml";
    l.textContent = `${MN[m]} ${String(y).slice(2)}`;
    wrap.append(g, l);
    $("cal").append(wrap);
  }
  $("info").innerHTML = day && D[day] !== undefined
    ? `${nice(day)}: ${col(D[day])}`
    : "Tap a coloured day to see its closed trades. Darker means a larger amount. Grey days had no exits.";

  // Month-wise / Quarter-wise / Year-wise Matrix
  const order = [...Array(12).keys()].map(i => fy ? (i + 3) % 12 : i);
  const groups = qm ? [0,1,2,3].map(i => order.slice(i*3, i*3+3)) : order.map(m => [m]);
  $("mat").innerHTML =
    "<tr><th class='l'>Year</th>"
    + groups.map((g,i) => `<th>${qm ? `Q${i+1} ${MN[g[0]]}–${MN[g[2]]}` : MN[g[0]]}</th>`).join("")
    + "<th>Closed total</th><th>Open (unrealised)</th><th>Total incl. open</th></tr>"
    + ys.map(y => {
      const a = all.filter(t => yOf(t[4]) === y);
      return `<tr><td class="l">${yl(y)}</td>`
        + groups.map(g => {
          const b = a.filter(t => g.includes(+t[4].slice(5,7) - 1));
          return `<td>${b.length ? `<button data-y="${y}" data-g="${g.join(",")}" style="border:0;padding:0">${col(sumPnl(b))}</button>` : '<span class="mut">–</span>'}</td>`;
        }).join("")
        + `<td><b>${col(sumPnl(a))}</b></td>`
        + `<td>${y === ys.at(-1) && oo.length ? col(U) : '<span class="mut">–</span>'}</td>`
        + `<td><b>${col(sumPnl(a) + (y === ys.at(-1) ? U : 0))}</b></td></tr>`;
    }).join("");
  $("mat").querySelectorAll("button").forEach(b => {
    b.onclick = () => {
      yr = +b.dataset.y;
      mon = b.dataset.g.split(",").map(Number);
      day = null;
      render();
      $("tt").scrollIntoView({behavior: "smooth"});
    };
  });

  // Closed Trades Table (with search filter)
  const qLow = qSearch.trim().toLowerCase();
  const list = cur
    .filter(t => day ? t[4] === day : mon !== null ? mon.includes(+t[4].slice(5,7) - 1) : true)
    .filter(t => !qLow || String(t[1]).toLowerCase().includes(qLow) || String(t[8]).toLowerCase().includes(qLow) || String(t[0]).toLowerCase().includes(qLow))
    .slice().reverse();
  $("tt").textContent = `Trades closed ${day ? "on " + nice(day) : mon !== null ? "in " + (mon.length === 1 ? MN[mon[0]] : MN[mon[0]] + "–" + MN[mon.at(-1)]) + ", " + yl(yr) : "in " + yl(yr)} (${list.length})`;
  $("tr").innerHTML =
    "<tr><th class='l'>Symbol</th><th class='l'>Strategy</th><th>Qty</th><th class='l'>Entry date</th><th>Entry</th><th class='l'>Exit date</th><th>Exit</th><th>Hold</th><th class='l'>Reason</th><th>Net P&L</th></tr>"
    + (list.length ? list.map(t => `<tr>
        <td class="l"><b>${esc(t[1])}</b></td>
        <td class="l">${esc(t[0])}</td>
        <td>${t[2]}</td>
        <td class="l">${nice(t[3])}</td>
        <td>${px(t[5])}</td>
        <td class="l">${nice(t[4])}</td>
        <td>${px(t[6])}</td>
        <td>${t[9] ?? 0}d</td>
        <td class="l">${esc(t[8])}</td>
        <td>${col(t[7])}</td>
      </tr>`).join("")
      : `<tr><td colspan="10" class="l mut">No closed trades in this selection.</td></tr>`);

  renderWatchlist();
}

$("trSearch").addEventListener("input", e => { qSearch = e.target.value; render(); });
initTheme();
render();
</script>
</body>
</html>
"""


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Build Broker-Console Live Portfolio Dashboard (docs/index.html).")
    parser.add_argument("--portfolio-dir", default=str(PORTFOLIO_DIR))
    parser.add_argument("--out", default=str(OUT_HTML), help="Output HTML path (default docs/index.html)")
    args = parser.parse_args()

    payload = build_payload(Path(args.portfolio_dir))
    payload_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html_doc = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    print(
        f"Done in {time.time() - t0:.2f}s! Generated {out_path} "
        f"(as of {payload['meta']['as_of']}, {len(html_doc):,} bytes, {len(payload['rebals'])} rebalance events)",
        flush=True,
    )


if __name__ == "__main__":
    main()
