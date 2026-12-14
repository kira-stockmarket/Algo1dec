"""
Step 5-V5 — Interactive V5 Paper-Trading Console (`docs/v5.html`)
Reads ONLY `data/portfolio_v5/*` and `artifacts/v5/v5_daily_orders.json`.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PORTFOLIO_V5_DIR = Path("data/portfolio_v5")
STATE_PATH = PORTFOLIO_V5_DIR / "state_v5.json"
EQ_CURVE_PATH = PORTFOLIO_V5_DIR / "equity_curve_v5.csv"
TRADES_PATH = PORTFOLIO_V5_DIR / "trades_v5.csv"
ORDERS_JSON_PATH = Path("artifacts/v5/v5_daily_orders.json")
OUT_HTML = Path("docs/v5.html")

HTML_TMPL = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>V5 Paper Trading Console — ML 30d + Mom V4 + LIQUIDCASE</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<style>
:root{--bg:#fff;--surf:#fff;--fg:#2f3440;--mut:#737987;--line:#e6e8ec;--acc:#1d5fd0;--up:#16803c;--dn:#d6402b;--f:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
:root[data-theme="dark"]{--bg:#15171c;--surf:#1a1d24;--fg:#e4e6eb;--mut:#969cab;--line:#2c3039;--acc:#6c9cff;--up:#4cc774;--dn:#ff7664}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13.5px/1.45 var(--f);font-variant-numeric:tabular-nums;padding:24px 16px 40px}
main{max-width:1160px;margin:auto;display:flex;flex-direction:column;gap:18px}
header{display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px}
h1{font-size:21px;font-weight:600;margin:0 0 4px}
h2{font-size:15px;font-weight:600;margin:0 0 8px}
.mut{color:var(--mut)}.up{color:var(--up);font-weight:600}.dn{color:var(--dn);font-weight:600}
button,a.btn{font:inherit;font-size:12px;color:var(--fg);background:none;border:1px solid var(--line);border-radius:4px;padding:5px 11px;cursor:pointer;text-decoration:none}
button[aria-pressed="true"]{border-color:var(--acc);color:var(--acc);font-weight:600}
.bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(205px,1fr));gap:10px}
.card{border:1px solid var(--line);border-radius:4px;padding:12px 14px;background:var(--surf)}
.card .lbl{font-size:11.5px;color:var(--mut);display:block}
.card b{display:block;font-size:18px;font-weight:600;margin-top:4px}
.card .sub{font-size:11.5px;color:var(--mut);display:block;margin-top:3px}
.box{border:1px solid var(--line);border-radius:4px;padding:14px;background:var(--surf)}
.chart-wrap{height:270px;position:relative;margin-top:10px}
.chart-wrap.sm{height:200px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:900px){.grid2{grid-template-columns:1fr}}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:12.5px;white-space:nowrap}
th,td{padding:7px 8px;text-align:right;border-bottom:1px solid var(--line)}
th{color:var(--mut);font-weight:500;font-size:11.5px}
th:first-child,td:first-child,th.l,td.l{text-align:left}
</style>
</head>
<body>
<main>
  <header>
    <div>
      <h1>V5 Paper Trading Console — ML 30d + Mom V4 + LIQUIDCASE</h1>
      <div class="mut" id="sub"></div>
    </div>
    <div class="bar">
      <a class="btn" href="index.html">Live V4</a>
      <a class="btn" href="v5_comparison.html">V4 vs V5 Backtest</a>
      <button id="themeBtn" type="button">Light mode</button>
    </div>
  </header>

  <div class="cards" id="kpis"></div>

  <section class="box">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
      <div>
        <h2 style="margin:0">Portfolio Equity Curve vs Nifty 50 (Rebased 100)</h2>
        <div class="mut" style="font-size:12px">50% ML (30d/+25%/-8%) · 50% Mom V4 (Breadth ≥ 35%) · Idle Cash in LIQUIDCASE</div>
      </div>
      <div class="bar" id="rangeBar"></div>
    </div>
    <div class="chart-wrap"><canvas id="navChart"></canvas></div>
  </section>

  <div class="grid2">
    <section class="box">
      <h2>Underwater Drawdown &amp; -7% Brake Threshold</h2>
      <div class="chart-wrap sm"><canvas id="ddChart"></canvas></div>
    </section>
    <section class="box">
      <h2>Daily Capital Deployment (Equity vs LIQUIDCASE)</h2>
      <div class="chart-wrap sm"><canvas id="allocChart"></canvas></div>
    </section>
  </div>

  <section class="box">
    <h2>Next-Session Open Action Sheet</h2>
    <div id="ordersBox" class="scroll"></div>
  </section>

  <section class="box">
    <h2 id="openHdr">Open Positions</h2>
    <div id="openBox" class="scroll"></div>
  </section>

  <section class="box">
    <h2 id="closedHdr">Recent Closed Trades</h2>
    <div id="closedBox" class="scroll"></div>
  </section>
</main>

<script>
const P = __PAYLOAD_JSON__;
const EQ = P.eq, M = P.metrics;
let range = "ALL", cNav = null, cDd = null, cAlloc = null;
const $ = id => document.getElementById(id);
const inr = v => "₹" + Number(v).toLocaleString("en-IN", {maximumFractionDigits: 0});
const isDark = () => document.documentElement.getAttribute("data-theme") === "dark";

document.documentElement.setAttribute("data-theme", "dark");
$("themeBtn").onclick = () => {
  document.documentElement.setAttribute("data-theme", isDark() ? "light" : "dark");
  $("themeBtn").textContent = isDark() ? "Light mode" : "Dark mode";
  renderCharts();
};

$("sub").textContent = `As of ${P.as_of_date} • Updated ${P.generated_at} • Inception ${P.start_date} (₹${(P.initial_capital/1e5).toFixed(2)}L)`;

const brakeTxt = P.dd_brake_active ? "ACTIVE (MAE ≥ -8.5%)" : "OFF (MAE ≥ -9.5%)";
const momGateTxt = (M.nifty_bull && M.breadth_pct >= 35) ? "OPEN" : "GATED";
$("kpis").innerHTML = [
  ["Total NAV", inr(M.nav), `Return ${M.tot_ret_pct >= 0 ? "+" : ""}${M.tot_ret_pct}% · CAGR ${M.cagr_pct}%`],
  ["Max DD / Current DD", `${M.max_dd_pct}% / ${M.dd_pct}%`, `Calmar ${M.calmar} · DD Brake: ${brakeTxt}`],
  ["Capital Deployment", `${M.tot_util_pct}% Working`, `Equity ${M.eq_util_pct}% · LIQUIDCASE ${M.liq_util_pct}%`],
  ["Sleeve Split & Gates", `ML ${M.ml_wt_pct}% / Mom ${M.mom_wt_pct}%`, `Mom Gate: ${momGateTxt} (Breadth ${M.breadth_pct}%)`],
  ["Closed Trade Edge", `${M.win_rate_pct}% Win · PF ${M.pf}`, `${M.total_trades} closed · Realized ${inr(M.realized_pnl)}`],
].map(([l,v,s]) => `<div class="card"><span class="lbl">${l}</span><b>${v}</b><span class="sub">${s}</span></div>`).join("");

function renderRangeBtns(){
  $("rangeBar").innerHTML = "";
  [["ALL","All"],["6M","6M"],["3M","3M"],["1M","1M"]].forEach(([k,lbl]) => {
    const b = document.createElement("button");
    b.textContent = lbl; b.setAttribute("aria-pressed", range === k);
    b.onclick = () => { range = k; renderRangeBtns(); renderCharts(); };
    $("rangeBar").appendChild(b);
  });
}

function renderCharts(){
  const dark = isDark(), txt = dark ? "#969cab" : "#737987", grid = dark ? "rgba(255,255,255,0.08)" : "rgba(0,0,0,0.08)";
  const cut = {"1M":22,"3M":63,"6M":126,"ALL":EQ.length}[range] || EQ.length;
  const slice = EQ.slice(-Math.min(EQ.length, cut));
  if(!slice.length) return;
  const labels = slice.map(r => r.date), b0 = slice[0].nav || 1, n0 = slice[0].nifty_close || 1;

  if(cNav) cNav.destroy();
  cNav = new Chart($("navChart").getContext("2d"), {
    type: "line",
    data: { labels, datasets: [
      { label: "V5 Portfolio", data: slice.map(r => +(r.nav / b0 * 100).toFixed(2)), borderColor: "#22c55e", borderWidth: 2.2, pointRadius: 0, tension: 0.12 },
      { label: "Nifty 50", data: slice.map(r => r.nifty_close ? +(r.nifty_close / n0 * 100).toFixed(2) : null), borderColor: "#9ca3af", borderWidth: 1.5, borderDash: [5,3], pointRadius: 0, tension: 0.12 }
    ]},
    options: { responsive: true, maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
      plugins: { legend: { labels: { color: txt, boxWidth: 12, font: { size: 11 } } } },
      scales: { x: { ticks: { color: txt, maxTicksLimit: 8 }, grid: { display: false } }, y: { ticks: { color: txt }, grid: { color: grid } } } }
  });

  if(cDd) cDd.destroy();
  cDd = new Chart($("ddChart").getContext("2d"), {
    type: "line",
    data: { labels, datasets: [
      { label: "Drawdown %", data: slice.map(r => r.dd_pct), borderColor: "#ef4444", backgroundColor: "rgba(239,68,68,0.12)", fill: true, borderWidth: 1.8, pointRadius: 0 },
      { label: "-7% Brake", data: slice.map(() => -7.0), borderColor: "#f59e0b", borderDash: [4,4], borderWidth: 1.2, pointRadius: 0 }
    ]},
    options: { responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: txt, boxWidth: 12, font: { size: 11 } } } },
      scales: { x: { ticks: { color: txt, maxTicksLimit: 6 }, grid: { display: false } }, y: { ticks: { color: txt, callback: v => v + "%" }, grid: { color: grid } } } }
  });

  if(cAlloc) cAlloc.destroy();
  cAlloc = new Chart($("allocChart").getContext("2d"), {
    type: "line",
    data: { labels, datasets: [
      { label: "Equity %", data: slice.map(r => r.eq_util_pct), borderColor: "#3b82f6", backgroundColor: "rgba(59,130,246,0.22)", fill: true, borderWidth: 1.6, pointRadius: 0 },
      { label: "Equity + LIQUIDCASE %", data: slice.map(r => r.tot_util_pct), borderColor: "#22c55e", backgroundColor: "rgba(34,197,94,0.14)", fill: true, borderWidth: 1.6, pointRadius: 0 }
    ]},
    options: { responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: txt, boxWidth: 12, font: { size: 11 } } } },
      scales: { x: { ticks: { color: txt, maxTicksLimit: 6 }, grid: { display: false } }, y: { max: 100, min: 0, ticks: { color: txt, callback: v => v + "%" }, grid: { color: grid } } } }
  });
}

const sells = P.pending_sells || [], buys = P.pending_buys || [];
if(!sells.length && !buys.length){
  $("ordersBox").innerHTML = `<div class="mut">No pending equity orders queued for next session Open.</div>`;
} else {
  let html = `<table><tr><th class="l">Side</th><th class="l">Sleeve</th><th class="l">Symbol</th><th class="l">Sector</th><th>Est Qty</th><th>Ref Close</th><th>Est Value / Details</th></tr>`;
  sells.forEach(s => { html += `<tr><td class="l dn">${s.action}</td><td class="l">${s.sleeve}</td><td class="l"><b>${s.symbol}</b></td><td class="l">–</td><td>${s.qty}</td><td>₹${Number(s.ref_close).toFixed(2)}</td><td>${s.reason}</td></tr>`; });
  buys.forEach(b => {
    const det = b.p_hit != null ? `p_hit ${(b.p_hit*100).toFixed(1)}% · MAE ${(b.pred_mae*100).toFixed(1)}%` : `MomScore ${b.mom_score}`;
    html += `<tr><td class="l up">BUY_OPEN</td><td class="l">${b.sleeve}</td><td class="l"><b>${b.symbol}</b></td><td class="l">${b.sector}</td><td>${b.est_qty}</td><td>₹${Number(b.ref_close).toFixed(2)}</td><td>${inr(b.alloc_cash)} (${det})</td></tr>`;
  });
  $("ordersBox").innerHTML = html + `</table>`;
}

const openPos = P.open_positions || [];
$("openHdr").textContent = `Open Positions (${openPos.length} / 16 Max Slots)`;
$("openBox").innerHTML = !openPos.length ? `<div class="mut">No open equity positions — capital parked in LIQUIDCASE &amp; cash.</div>` :
  `<table><tr><th class="l">Sleeve</th><th class="l">Symbol</th><th class="l">Sector</th><th class="l">Entry Date</th><th>Days</th><th>Qty</th><th>Entry</th><th>LTP</th><th>Stop / Target</th><th>Unrealized P&amp;L</th></tr>` +
  openPos.map(p => {
    const cost = p.qty * p.entry_px + (p.buy_cost || 0), pnl = (p.qty * p.last_close) - cost, pct = cost > 0 ? (pnl / cost * 100) : 0;
    const tgt = p.target_px ? ` / ₹${Number(p.target_px).toFixed(1)}` : (p.sleeve === "Mom V4" ? ` · Stg ${p.cushion_stage}` : "");
    return `<tr><td class="l">${p.sleeve}</td><td class="l"><b>${p.symbol}</b></td><td class="l">${p.sector}</td><td class="l">${p.entry_date}</td><td>${p.days_held}</td><td>${p.qty}</td><td>₹${Number(p.entry_px).toFixed(2)}</td><td>₹${Number(p.last_close).toFixed(2)}</td><td>₹${Number(p.stop_px).toFixed(1)}${tgt}</td><td class="${pnl>=0?'up':'dn'}">${inr(pnl)} (${pct>=0?'+':''}${pct.toFixed(1)}%)</td></tr>`;
  }).join("") + `</table>`;

const closed = P.recent_trades || [];
$("closedHdr").textContent = `Recent Closed Trades (Last ${closed.length})`;
$("closedBox").innerHTML = !closed.length ? `<div class="mut">No closed trades recorded yet.</div>` :
  `<table><tr><th class="l">Exit Date</th><th class="l">Sleeve</th><th class="l">Symbol</th><th class="l">Reason</th><th>Days</th><th>Entry</th><th>Exit</th><th>Net P&amp;L</th><th>Net %</th></tr>` +
  closed.map(t => `<tr><td class="l">${t.exit_date}</td><td class="l">${t.sleeve}</td><td class="l"><b>${t.symbol}</b></td><td class="l">${t.exit_reason}</td><td>${t.days_held}</td><td>₹${Number(t.entry_px).toFixed(2)}</td><td>₹${Number(t.exit_px).toFixed(2)}</td><td class="${t.net_pnl>=0?'up':'dn'}">${inr(t.net_pnl)}</td><td class="${t.net_ret_pct>=0?'up':'dn'}">${t.net_ret_pct>=0?'+':''}${Number(t.net_ret_pct).toFixed(2)}%</td></tr>`).join("") + `</table>`;

renderRangeBtns();
renderCharts();
</script>
</body>
</html>
"""


def main() -> None:
    if not STATE_PATH.exists() or not EQ_CURVE_PATH.exists():
        raise FileNotFoundError("Missing V5 portfolio state. Run step4b_v5_tracker.py first.")

    state = json.loads(STATE_PATH.read_text())
    orders = json.loads(ORDERS_JSON_PATH.read_text()) if ORDERS_JSON_PATH.exists() else {}
    eq_df = pd.read_csv(EQ_CURVE_PATH)
    tr_df = pd.read_csv(TRADES_PATH) if TRADES_PATH.exists() else pd.DataFrame()

    init_cap = float(state.get("initial_capital", 500_000.0))
    latest = eq_df.iloc[-1].to_dict()
    nav, nav_ml, nav_mom = float(latest["nav"]), float(latest["nav_ml"]), float(latest["nav_mom"])
    tot_ret_pct = ((nav / init_cap) - 1.0) * 100.0

    yrs = max((pd.Timestamp(eq_df["date"].iloc[-1]) - pd.Timestamp(eq_df["date"].iloc[0])).days / 365.25, 1.0 / 252.0)
    cagr_pct = (((nav / init_cap) ** (1.0 / yrs)) - 1.0) * 100.0 if len(eq_df) >= 5 else tot_ret_pct
    max_dd_pct = float(eq_df["dd_pct"].min())
    calmar = round(cagr_pct / abs(max_dd_pct), 2) if max_dd_pct < 0 else 0.0

    realized_pnl = float(tr_df["net_pnl"].sum()) if not tr_df.empty else 0.0
    win_rate_pct = float((tr_df["net_pnl"] > 0).mean() * 100.0) if not tr_df.empty else 0.0
    gp = float(tr_df.loc[tr_df["net_pnl"] > 0, "net_pnl"].sum()) if not tr_df.empty else 0.0
    gl = abs(float(tr_df.loc[tr_df["net_pnl"] < 0, "net_pnl"].sum())) if not tr_df.empty else 0.0
    eq_util, tot_util = float(latest.get("eq_util_pct", 0.0)), float(latest.get("tot_util_pct", 0.0))

    payload = {
        "generated_at": datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d %H:%M IST"),
        "as_of_date": state.get("last_processed_date"),
        "start_date": state.get("start_date"),
        "initial_capital": init_cap,
        "dd_brake_active": bool(state.get("dd_brake_active", False)),
        "metrics": {
            "nav": round(nav, 2), "tot_ret_pct": round(tot_ret_pct, 2), "cagr_pct": round(cagr_pct, 2),
            "max_dd_pct": round(max_dd_pct, 2), "dd_pct": round(float(latest.get("dd_pct", 0.0)), 2), "calmar": calmar,
            "eq_util_pct": round(eq_util, 1), "liq_util_pct": round(max(0.0, tot_util - eq_util), 1), "tot_util_pct": round(tot_util, 1),
            "ml_wt_pct": round((nav_ml / nav) * 100.0, 1) if nav > 0 else 50.0,
            "mom_wt_pct": round((nav_mom / nav) * 100.0, 1) if nav > 0 else 50.0,
            "nifty_bull": int(latest.get("nifty_bull", 0)), "breadth_pct": round(float(latest.get("breadth_pct", 0.0)), 1),
            "total_trades": int(len(tr_df)), "win_rate_pct": round(win_rate_pct, 1),
            "pf": round(gp / gl, 2) if gl > 0 else 0.0, "realized_pnl": round(realized_pnl, 2),
        },
        "eq": eq_df.replace({np.nan: None}).to_dict(orient="records"),
        "open_positions": state.get("open_positions", []),
        "pending_sells": orders.get("pending_sells", []),
        "pending_buys": orders.get("pending_buys", []),
        "recent_trades": tr_df.iloc[::-1].head(30).replace({np.nan: None}).to_dict(orient="records") if not tr_df.empty else [],
    }

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    html_out = HTML_TMPL.replace("__PAYLOAD_JSON__", json.dumps(payload, separators=(",", ":")).replace("</", "<\\/"))
    OUT_HTML.write_text(html_out, encoding="utf-8")
    print(f"Generated V5 Console -> {OUT_HTML} ({len(html_out):,} bytes)", flush=True)


if __name__ == "__main__":
    main()
