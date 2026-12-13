"""
Step 5 (Shadow) — Professional Broker-Console Shadow V4 Paper-Trading Dashboard

Matches the clean broker-console P&L calendar layout (daily green/red heatmap,
FY/CY toggle, month-by-year & quarter-by-year matrix, click-through closed trades,
next-morning 9:15 AM action queue, and open positions with exact Stop Loss,
Target / Next-Stage level, and Mom V4 Stage).

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `artifacts/shadow_v4/` and optional live baseline equity CSV.
  - Writes ONLY `artifacts/shadow_v4/shadow_dashboard.html`.
  - Never modifies current live trades, `artifacts/portfolio_state.json`, or live dashboard.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd

SHADOW_DIR = Path("artifacts/shadow_v4")
LIVE_EQUITY_CANDIDATES = [
    Path("artifacts/equity_curve.csv"),
    Path("artifacts/live_equity_curve.csv"),
    Path("artifacts/portfolio_equity_curve.csv"),
]


def safe_read_csv(p: Path) -> pd.DataFrame:
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except Exception:
        return pd.DataFrame()


def safe_float(val, default=None):
    if val is None or pd.isna(val):
        return default
    try:
        return round(float(val), 2)
    except Exception:
        return default


def build_payload(shadow_dir: Path) -> dict:
    state_path = shadow_dir / "shadow_state.json"
    if not state_path.exists():
        raise FileNotFoundError(
            f"Missing {state_path}. Run scripts/step4b_shadow_v4_tracker.py first."
        )

    state = json.loads(state_path.read_text(encoding="utf-8"))
    actions_path = shadow_dir / "shadow_daily_actions.json"
    actions = (
        json.loads(actions_path.read_text(encoding="utf-8"))
        if actions_path.exists()
        else {}
    )

    eq_df = safe_read_csv(shadow_dir / "shadow_equity_curve.csv")
    open_df = safe_read_csv(shadow_dir / "shadow_open_positions.csv")
    trades_df = safe_read_csv(shadow_dir / "shadow_trades.csv")

    init_cap = float(state.get("initial_capital", 500_000.0))
    latest_nav = float(eq_df["nav"].iloc[-1]) if not eq_df.empty else init_cap
    latest_ml = float(eq_df["nav_ml"].iloc[-1]) if not eq_df.empty else init_cap / 2.0
    latest_mom = float(eq_df["nav_mom"].iloc[-1]) if not eq_df.empty else init_cap / 2.0
    latest_util = float(eq_df["utilization_pct"].iloc[-1]) if not eq_df.empty else 0.0
    as_of = str(state.get("last_processed_date") or date.today().isoformat())
    start_date = str(state.get("start_date") or as_of)

    max_dd = 0.0
    if not eq_df.empty and len(eq_df) > 1:
        nav_s = eq_df["nav"].astype(float)
        max_dd = round(float((nav_s / nav_s.cummax() - 1.0).min() * 100.0), 2)

    live_ref = None
    for lp in LIVE_EQUITY_CANDIDATES:
        ldf = safe_read_csv(lp)
        if not ldf.empty and "nav" in ldf.columns:
            live_ref = {
                "nav": round(float(ldf["nav"].iloc[-1]), 2),
                "date": str(ldf["date"].iloc[-1]) if "date" in ldf.columns else "N/A",
                "file": lp.name,
            }
            break

    # Closed trades array:
    # [sleeve, symbol, qty, entry_date, exit_date, entry_px, exit_px, net_pnl, reason, stage, total_cost, days_held]
    trades_list = []
    if not trades_df.empty:
        for r in trades_df.itertuples(index=False):
            trades_list.append(
                [
                    str(r.sleeve),
                    str(r.symbol),
                    int(r.qty),
                    str(r.entry_date),
                    str(r.exit_date),
                    safe_float(r.entry_px, 0.0),
                    safe_float(r.exit_px, 0.0),
                    safe_float(r.net_pnl, 0.0),
                    str(r.exit_reason),
                    int(getattr(r, "cushion_stage", 0) or 0),
                    safe_float(getattr(r, "total_cost", 0.0), 0.0),
                    int(getattr(r, "days_held", 0) or 0),
                ]
            )

    # Open positions list with full Stop Loss, Target, Trail levels, and Momentum Stage
    open_list = []
    if not open_df.empty:
        for r in open_df.itertuples(index=False):
            slv = str(r.sleeve)
            epx = safe_float(r.entry_px, 0.0)
            lpx = safe_float(r.last_close, epx)
            qty = int(r.qty)
            bc = safe_float(r.buy_cost, 0.0)
            stg = int(getattr(r, "cushion_stage", 0) or 0)
            stop_px = safe_float(getattr(r, "stop_px", None), round(epx * 0.92, 2))
            target_px = safe_float(getattr(r, "target_px", None), None)
            if slv == "ML 22d" and target_px is None:
                target_px = round(epx * 1.20, 2)

            slv_nav = latest_ml if slv == "ML 22d" else latest_mom
            wt_pct = round((qty * lpx / slv_nav) * 100.0, 1) if slv_nav > 0 else 0.0

            open_list.append(
                {
                    "sleeve": slv,
                    "symbol": str(r.symbol),
                    "sector": str(getattr(r, "sector", "") or ""),
                    "entry_date": str(r.entry_date),
                    "days_held": int(getattr(r, "days_held", 0) or 0),
                    "qty": qty,
                    "entry_px": epx,
                    "last_px": lpx,
                    "buy_cost": bc,
                    "stage": stg,
                    "stop_px": stop_px,
                    "target_px": target_px,
                    "sma50": safe_float(getattr(r, "last_sma50", None), None),
                    "low25": safe_float(getattr(r, "last_low25", None), None),
                    "low50": safe_float(getattr(r, "last_low50", None), None),
                    "sleeve_wt": wt_pct,
                    "exit_next_open": bool(getattr(r, "exit_next_open", False)),
                    "exit_reason": str(getattr(r, "exit_reason", "") or ""),
                    "pending_trim_qty": int(getattr(r, "pending_trim_qty", 0) or 0),
                }
            )

    return {
        "meta": {
            "as_of": as_of,
            "start_date": start_date,
            "initial_capital": round(init_cap, 2),
            "nav": round(latest_nav, 2),
            "nav_ml": round(latest_ml, 2),
            "nav_mom": round(latest_mom, 2),
            "cash_ml": round(float(state.get("cash_ml", 0.0)), 2),
            "cash_mom": round(float(state.get("cash_mom", 0.0)), 2),
            "cash_yield_earned": round(float(state.get("cash_yield_earned", 0.0)), 2),
            "utilization_pct": round(latest_util, 1),
            "max_dd_pct": max_dd,
            "live_ref": live_ref,
        },
        "actions": {
            "sells": actions.get("pending_sells_next_open", []),
            "trims": actions.get("pending_cap_trims_next_open", []),
            "buys": actions.get("pending_buys_next_open", []),
        },
        "trades": trades_list,
        "open": open_list,
    }


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Shadow V4 — Paper Portfolio Console</title>
<style>
:root{
  --bg:#ffffff;--surf:#ffffff;--fg:#2f3440;--mut:#737987;--line:#e6e8ec;--empty:#f0f1f3;
  --acc:#1d5fd0;--up:#16803c;--dn:#d6402b;--warn:#b45309;--purp:#6d28d9;
  --g1:#bdebbd;--g2:#7fd87f;--g3:#2fbf3f;--r1:#ffc1bc;--r2:#ff7d78;--r3:#e91d12;
  --pill-bg:#f3f4f6;--f:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;
  color-scheme:light;
}
@media(prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    --bg:#15171c;--surf:#1a1d24;--fg:#e4e6eb;--mut:#969cab;--line:#2c3039;--empty:#252932;
    --acc:#6c9cff;--up:#4cc774;--dn:#ff7664;--warn:#fbbf24;--purp:#c084fc;
    --g1:#1f4a2c;--g2:#2c8044;--g3:#4cd46a;--r1:#58282a;--r2:#a63b37;--r3:#ff544a;
    --pill-bg:#232732;color-scheme:dark;
  }
}
:root[data-theme="dark"]{
  --bg:#15171c;--surf:#1a1d24;--fg:#e4e6eb;--mut:#969cab;--line:#2c3039;--empty:#252932;
  --acc:#6c9cff;--up:#4cc774;--dn:#ff7664;--warn:#fbbf24;--purp:#c084fc;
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
.mut{color:var(--mut)}.up{color:var(--up);font-weight:500}.dn{color:var(--dn);font-weight:500}
.warn{color:var(--warn);font-weight:500}.purp{color:var(--purp);font-weight:500}
.notice{
  font-size:12px;color:var(--mut);border:1px solid var(--line);border-left:3px solid var(--acc);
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
.pill.s0{color:var(--warn)}.pill.s1{color:var(--acc)}.pill.s2{color:var(--up)}
.pill.ml{color:var(--acc)}.pill.exit{color:var(--dn);margin-left:4px}.pill.trim{color:var(--purp);margin-left:4px}
.subline{display:block;font-size:10.5px;color:var(--mut);font-weight:400}
</style>
</head>
<body>
<main>
  <header>
    <div>
      <h1>Shadow V4 Paper Portfolio Console</h1>
      <div class="mut" id="subtitle"></div>
    </div>
    <button id="themeBtn" type="button">Dark mode</button>
  </header>

  <div class="notice" id="isoBanner"></div>

  <div class="controls">
    <div class="bar" id="mode"></div>
    <div class="bar" id="years"></div>
    <div class="bar" id="sl"></div>
  </div>

  <div class="cards" id="cards"></div>

  <section id="actSec">
    <h2 id="ah">Next-morning 9:15 AM shadow action queue</h2>
    <div class="scroll"><table id="act"></table></div>
  </section>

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
    <h2 id="tt"></h2>
    <div class="scroll"><table id="tr"></table></div>
  </section>
</main>

<script>
const DATA = __PAYLOAD_JSON__;
const T = DATA.trades;
const O = DATA.open;
const M = DATA.meta;
const A = DATA.actions;
const MN = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");

let fy = true, yr = null, sl = "All", day = null, mon = null, qm = false;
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

function initTheme(){
  const btn = $("themeBtn");
  const curDark = () => {
    const dt = document.documentElement.getAttribute("data-theme");
    if(dt) return dt === "dark";
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  };
  const sync = () => { btn.textContent = curDark() ? "Light mode" : "Dark mode"; };
  btn.onclick = () => {
    document.documentElement.setAttribute("data-theme", curDark() ? "light" : "dark");
    sync();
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

function stageBadge(o){
  if(o.sleeve === "ML 22d"){
    return `<span class="pill ml">ML Day ${o.days_held}/22</span>`;
  }
  if(o.stage === 2) return `<span class="pill s2">Stage 2 · 50d Trail</span>`;
  if(o.stage === 1) return `<span class="pill s1">Stage 1 · 25d Trail</span>`;
  return `<span class="pill s0">Stage 0 · &lt;+20%</span>`;
}

function stopCell(o){
  if(o.sleeve === "ML 22d"){
    return `${px(o.stop_px)}<span class="subline">-8% Hard SL</span>`;
  }
  if(o.stage === 2){
    const trail = o.low50 !== null ? `${px(o.low50)}<span class="subline">50d Low (SL ${px(o.stop_px)})</span>`
                                   : `${px(o.stop_px)}<span class="subline">-8% Hard SL</span>`;
    return trail;
  }
  if(o.stage === 1){
    const trail = o.low25 !== null ? `${px(o.low25)}<span class="subline">25d Low (SL ${px(o.stop_px)})</span>`
                                   : `${px(o.stop_px)}<span class="subline">-8% Hard SL</span>`;
    return trail;
  }
  const s50 = o.sma50 !== null ? `50D ${px(o.sma50)} · SF45` : "50 DMA · SF45";
  return `${px(o.stop_px)}<span class="subline">-8% SL · ${s50}</span>`;
}

function targetCell(o){
  if(o.sleeve === "ML 22d"){
    return `${px(o.target_px)}<span class="subline">+20% Target</span>`;
  }
  if(o.stage === 0){
    const stg1 = o.entry_px * 1.20;
    return `${px(stg1)}<span class="subline">Stage 1 (+20% net)</span>`;
  }
  if(o.stage === 1){
    const stg2 = o.entry_px * 1.50;
    return `${px(stg2)}<span class="subline">Stage 2 (+50% net)</span>`;
  }
  return `<span class="up">Trailing open</span><span class="subline">20% sleeve cap trim</span>`;
}

function renderActions(){
  const rows = [];
  for(const s of (A.sells || [])){
    if(sl !== "All" && s.sleeve !== sl) continue;
    rows.push(`<tr><td class="l"><span class="dn">SELL OPEN</span></td><td class="l"><b>${esc(s.symbol)}</b></td><td class="l">${esc(s.sleeve)}</td><td>${s.qty}</td><td>${px(s.last_close)}</td><td class="l">Stage ${s.cushion_stage ?? 0}</td><td class="l">${esc(s.reason)}</td></tr>`);
  }
  for(const t of (A.trims || [])){
    if(sl !== "All" && t.sleeve !== sl) continue;
    rows.push(`<tr><td class="l"><span class="purp">CAP TRIM</span></td><td class="l"><b>${esc(t.symbol)}</b></td><td class="l">${esc(t.sleeve)}</td><td>${t.trim_qty} (keep ${t.keep_qty})</td><td>${px(t.last_close)}</td><td class="l">20% Cap</td><td class="l">${esc(t.reason)}</td></tr>`);
  }
  for(const b of (A.buys || [])){
    if(sl !== "All" && b.sleeve !== sl) continue;
    const estSl = b.ref_close ? px(b.ref_close * 0.92) : "–";
    const estTgt = b.sleeve === "ML 22d" && b.ref_close ? `Tgt ${px(b.ref_close * 1.20)}` : "Stage 0 → 25d/50d";
    rows.push(`<tr><td class="l"><span class="up">BUY OPEN</span></td><td class="l"><b>${esc(b.symbol)}</b></td><td class="l">${esc(b.sleeve)}</td><td>~${b.est_qty}</td><td>${px(b.ref_close)}</td><td class="l">SL ${estSl}</td><td class="l">${estTgt} · Alloc ${inr(b.alloc_cash)}</td></tr>`);
  }
  $("ah").textContent = `Next-morning 9:15 AM shadow action queue (${rows.length})`;
  $("act").innerHTML = "<tr><th class='l'>Action</th><th class='l'>Symbol</th><th class='l'>Strategy</th><th>Qty</th><th>Ref Close</th><th class='l'>Risk / Stage</th><th class='l'>Details</th></tr>"
    + (rows.length ? rows.join("") : `<tr><td colspan="7" class="l mut">No pending shadow orders queued for next Open.</td></tr>`);
}

function render(){
  $("subtitle").textContent = `Finalized 2Stg_20D25_50D50_Cap20 (50% ML 22d / 50% Mom V4), ${nice(M.start_date)} to ${nice(M.as_of)}. Paper-trading shadow log — not broker records, not SEBI-registered advisory.`;
  const liveTxt = M.live_ref
    ? `Current live baseline untouched: ${inr(M.live_ref.nav)} as of ${nice(M.live_ref.date)} (${esc(M.live_ref.file)}).`
    : `Current live tracker & live trades untouched (isolated in artifacts/shadow_v4/).`;
  $("isoBanner").innerHTML = `<b>Isolated Shadow Paper Mode:</b> ${liveTxt} Closed trades booked on exit date; open positions marked at last close before exit costs.`;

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
  const cost = cur.reduce((s, t) => s + (t[10] || 0), 0);
  const totRetPct = M.initial_capital > 0 ? ((M.nav / M.initial_capital) - 1) * 100 : 0;

  const card = (l, v, sub="") => `<div><span class="lbl">${l}</span><b>${v}</b>${sub ? `<span class="sub">${sub}</span>` : ""}</div>`;
  $("cards").innerHTML =
    card("Shadow NAV", col(M.nav), `${totRetPct >= 0 ? "+" : ""}${totRetPct.toFixed(2)}% · DD ${M.max_dd_pct.toFixed(2)}%`)
    + card("Net realised, " + yl(yr), col(sumPnl(cur)), `Costs: ${inr(cost)}`)
    + card("All years realised", col(sumPnl(all)), `Cash yield: ${inr(M.cash_yield_earned)}`)
    + card("Unrealised, open", col(U), `${oo.length} open · Util ${M.utilization_pct.toFixed(1)}%`)
    + card("Total incl. unrealised", col(sumPnl(all) + U), `ML ${inr(M.nav_ml)} · Mom ${inr(M.nav_mom)}`)
    + card("Trades won", `${cur.filter(t => t[7] > 0).length} of ${cur.length}`, `Green/red days: ${wDays} / ${dv.length - wDays}`)
    + card("Best / worst exit day", dv.length ? `${col(Math.max(...dv))}` : "–", dv.length ? `Worst: ${inr(Math.min(...dv))}` : "No exits in period");

  renderActions();

  // Open Positions Table with Stage, Stop Loss / Active Trail, and Target / Next Stage
  $("oh").textContent = `Open shadow positions, unrealised as of ${nice(M.as_of)} (${oo.length})`;
  const openRows = oo.slice().sort((a,b) => unrealOf(b) - unrealOf(a)).map(o => {
    const upnl = unrealOf(o);
    const rpct = o.entry_px > 0 ? ((o.last_px / o.entry_px) - 1) * 100 : 0;
    const flags = (o.exit_next_open ? `<span class="pill exit">EXIT OPEN</span>` : "")
                + (!o.exit_next_open && o.pending_trim_qty > 0 ? `<span class="pill trim">TRIM ${o.pending_trim_qty}</span>` : "");
    return `<tr>
      <td class="l"><b>${esc(o.symbol)}</b>${flags}</td>
      <td class="l">${esc(o.sleeve)}</td>
      <td class="l">${stageBadge(o)}</td>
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
    "<tr><th class='l'>Symbol</th><th class='l'>Strategy</th><th class='l'>Stage</th><th class='l'>Entry date</th><th>Qty</th><th>Entry</th><th>Last close</th><th>Stop loss / Active trail</th><th>Target / Next stage</th><th>Sleeve wt</th><th>Return</th><th>Unrealised P&L</th></tr>"
    + (openRows.length ? openRows.join("") + `<tr><td class="l"><b>Total</b></td><td colspan="10"></td><td><b>${col(U)}</b></td></tr>`
                       : `<tr><td colspan="12" class="l mut">No open shadow positions yet.</td></tr>`);

  // Daily P&L Heatmap Calendar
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

  // Closed Trades Table
  const list = cur.filter(t => day ? t[4] === day : mon !== null ? mon.includes(+t[4].slice(5,7) - 1) : true).slice().reverse();
  $("tt").textContent = `Trades closed ${day ? "on " + nice(day) : mon !== null ? "in " + (mon.length === 1 ? MN[mon[0]] : MN[mon[0]] + "–" + MN[mon.at(-1)]) + ", " + yl(yr) : "in " + yl(yr)} (${list.length})`;
  $("tr").innerHTML =
    "<tr><th class='l'>Symbol</th><th class='l'>Strategy</th><th class='l'>Stage</th><th>Qty</th><th class='l'>Entry date</th><th>Entry</th><th class='l'>Exit date</th><th>Exit</th><th class='l'>Reason</th><th>Net P&L</th></tr>"
    + (list.length ? list.map(t => `<tr>
        <td class="l"><b>${esc(t[1])}</b></td>
        <td class="l">${esc(t[0])}</td>
        <td class="l">${t[0] === "ML 22d" ? "ML" : "Stage " + (t[9] ?? 0)}</td>
        <td>${t[2]}</td>
        <td class="l">${nice(t[3])}</td>
        <td>${px(t[5])}</td>
        <td class="l">${nice(t[4])}</td>
        <td>${px(t[6])}</td>
        <td class="l">${esc(t[8])}</td>
        <td>${col(t[7])}</td>
      </tr>`).join("")
      : `<tr><td colspan="10" class="l mut">No closed trades in this selection.</td></tr>`);
}

initTheme();
render();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Professional Console-Style Shadow V4 Dashboard.")
    parser.add_argument("--shadow-dir", default=str(SHADOW_DIR))
    parser.add_argument("--out", default=None, help="Output HTML path (default <shadow-dir>/shadow_dashboard.html)")
    args = parser.parse_args()

    shadow_dir = Path(args.shadow_dir)
    out_path = Path(args.out) if args.out else (shadow_dir / "shadow_dashboard.html")

    payload = build_payload(shadow_dir)
    payload_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html_doc = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"Professional Shadow V4 dashboard written to {out_path} ({len(html_doc):,} bytes)")


if __name__ == "__main__":
    main()
