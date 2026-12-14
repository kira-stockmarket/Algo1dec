"""
Step 5-V5 — Broker-Terminal Style V5 Paper-Trading Console (`docs/v5/index.html`)

Features:
  - Isolated output: writes ONLY to `docs/v5/index.html` (Live V4 untouched).
  - Full tradebook & full treasury logs (no 100-trade truncation).
  - Tradebook: Stock name search/filter with instant single-stock Total Earnings summary strip,
    Sleeve / Year / Outcome / Exit-Reason filters, clickable multi-column sorting, and CSV Export
    (Export Filtered CSV & Export All CSV).
  - Analysis Tab:
      * Top 3 Stock Earnings cards (+ Ex-Top-1 concentration check & Stock-wise P&L Leaderboard)
      * Interactive P&L Calendar Heatmap (Zerodha Console style) with Year selector,
        Daily MTM P&L vs Realized Exit P&L toggle, hover tooltips, and Monthly P&L Matrix.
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
TREASURY_LOG_PATH = PORTFOLIO_V5_DIR / "treasury_log_v5.csv"
ORDERS_JSON_PATH = Path("artifacts/v5/v5_daily_orders.json")

OUT_HTML = Path("docs/v5/index.html")

HTML_TMPL = r"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>V5 Terminal — ML 30d + Mom V4 + LIQUIDCASE</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<style>
:root{
  --bg:#f4f5f7;--surf:#ffffff;--surf2:#f8f9fb;--fg:#1f2329;--mut:#6b7280;--line:#e5e7eb;
  --acc:#387ed1;--up:#16a34a;--up-bg:rgba(22,163,74,.10);--dn:#dc2626;--dn-bg:rgba(220,38,38,.10);
  --warn:#d97706;--warn-bg:rgba(217,119,6,.12);--f:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  --cal-empty:#eceff3;
}
:root[data-theme="dark"]{
  --bg:#121418;--surf:#181b21;--surf2:#1e222a;--fg:#e6e8ec;--mut:#8b92a1;--line:#2a2f3a;
  --acc:#4c9aff;--up:#26a65b;--up-bg:rgba(38,166,91,.14);--dn:#eb5757;--dn-bg:rgba(235,87,87,.14);
  --warn:#f2994a;--warn-bg:rgba(242,153,74,.14);
  --cal-empty:#232732;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.45 var(--f);font-variant-numeric:tabular-nums}
.topbar{position:sticky;top:0;z-index:20;background:var(--surf);border-bottom:1px solid var(--line);padding:0 18px;height:52px;display:flex;align-items:center;justify-content:space-between;gap:14px}
.brand{display:flex;align-items:center;gap:10px;font-weight:600;font-size:14px;white-space:nowrap}
.brand .tag{font-size:10.5px;padding:2px 6px;border-radius:3px;background:var(--acc);color:#fff;letter-spacing:.4px}
.ticker{display:flex;align-items:center;gap:16px;font-size:12px;overflow-x:auto;scrollbar-width:none}
.ticker-item{display:flex;align-items:center;gap:6px;white-space:nowrap}
.pill{display:inline-flex;align-items:center;gap:4px;padding:2px 7px;border-radius:3px;font-size:11px;font-weight:600;border:1px solid transparent}
.pill.up{color:var(--up);background:var(--up-bg)}
.pill.dn{color:var(--dn);background:var(--dn-bg)}
.pill.warn{color:var(--warn);background:var(--warn-bg)}
.pill.neu{color:var(--mut);border-color:var(--line)}
.nav-tabs{background:var(--surf);border-bottom:1px solid var(--line);padding:0 18px;display:flex;align-items:center;justify-content:space-between;gap:12px;overflow-x:auto}
.tabs{display:flex;gap:4px}
.tab{background:none;border:none;border-bottom:2px solid transparent;color:var(--mut);padding:11px 14px;font:inherit;font-weight:500;cursor:pointer;white-space:nowrap;display:inline-flex;align-items:center;gap:6px}
.tab:hover{color:var(--fg)}
.tab.active{color:var(--acc);border-bottom-color:var(--acc);font-weight:600}
.tab .cnt{font-size:10.5px;padding:1px 5px;border-radius:10px;background:var(--surf2);color:var(--fg);border:1px solid var(--line)}
.actions{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
button.btn,a.btn,select.inp,input.inp{font:inherit;font-size:12px;color:var(--fg);background:var(--surf2);border:1px solid var(--line);border-radius:3px;padding:5px 10px;text-decoration:none}
button.btn,a.btn{cursor:pointer;white-space:nowrap}
button.btn:hover,a.btn:hover{border-color:var(--acc);color:var(--acc)}
button.btn[aria-pressed="true"]{border-color:var(--acc);color:var(--acc);background:transparent;font-weight:600}
button.btn.primary{background:var(--acc);color:#fff;border-color:var(--acc);font-weight:600}
button.btn.primary:hover{opacity:.9;color:#fff}
input.inp{min-width:170px}
input.inp:focus,select.inp:focus{outline:none;border-color:var(--acc)}

main{max-width:1340px;margin:0 auto;padding:16px 18px 44px;display:flex;flex-direction:column;gap:14px}
.summary-strip{display:grid;grid-template-columns:repeat(5,minmax(175px,1fr));gap:10px}
@media(max-width:1024px){.summary-strip{grid-template-columns:repeat(2,1fr)}}
@media(max-width:560px){.summary-strip{grid-template-columns:1fr}}
.kpi{background:var(--surf);border:1px solid var(--line);border-radius:4px;padding:12px 14px}
.kpi .lbl{font-size:11px;color:var(--mut);text-transform:uppercase;letter-spacing:.35px}
.kpi .val{font-size:20px;font-weight:600;margin-top:4px;display:flex;align-items:baseline;gap:8px;flex-wrap:wrap}
.kpi .sub{font-size:11.5px;color:var(--mut);margin-top:4px;display:flex;justify-content:space-between;gap:6px;flex-wrap:wrap}
.meter{height:5px;border-radius:3px;background:var(--surf2);overflow:hidden;display:flex;margin-top:7px}
.meter .seg-eq{background:var(--acc)}.meter .seg-liq{background:var(--up)}

.panel{background:var(--surf);border:1px solid var(--line);border-radius:4px;padding:14px 16px}
.panel-hdr{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px}
.panel-hdr h2{margin:0;font-size:14px;font-weight:600}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
@media(max-width:900px){.grid2,.grid3{grid-template-columns:1fr}}
.chart-wrap{height:280px;position:relative}
.chart-wrap.sm{height:210px}

.view{display:none;flex-direction:column;gap:14px}
.view.active{display:flex}
.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:12.5px;white-space:nowrap}
th,td{padding:8px 10px;text-align:right;border-bottom:1px solid var(--line)}
th{color:var(--mut);font-weight:500;font-size:11px;text-transform:uppercase;letter-spacing:.3px;background:var(--surf2)}
th.l,td.l{text-align:left}
th.sort{cursor:pointer;user-select:none}
th.sort:hover{color:var(--fg)}
th.sort.active{color:var(--acc);font-weight:600}
tbody tr:hover{background:var(--surf2)}
tfoot td{font-weight:600;background:var(--surf2);border-top:1px solid var(--line)}
.sym{font-weight:600;color:var(--fg)}
.sec{font-size:11px;color:var(--mut);display:block}
.up{color:var(--up);font-weight:600}.dn{color:var(--dn);font-weight:600}.mut{color:var(--mut)}
.side-buy{color:var(--acc);background:rgba(56,126,209,.12);padding:2px 7px;border-radius:3px;font-size:11px;font-weight:600}
.side-sell{color:var(--dn);background:var(--dn-bg);padding:2px 7px;border-radius:3px;font-size:11px;font-weight:600}
.banner{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;background:var(--surf2);border:1px solid var(--line);border-left:3px solid var(--acc);border-radius:4px;padding:10px 14px;font-size:12.5px}
.filter-summary{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:8px;margin-bottom:12px;padding:10px 12px;background:var(--surf2);border:1px solid var(--line);border-radius:4px}
.fs-item .fs-lbl{font-size:10.5px;color:var(--mut);text-transform:uppercase;letter-spacing:.3px}
.fs-item .fs-val{font-size:15px;font-weight:600;margin-top:2px}
.top-card{background:var(--surf2);border:1px solid var(--line);border-radius:4px;padding:12px 14px;cursor:pointer;transition:border-color .15s}
.top-card:hover{border-color:var(--acc)}
.top-card .rank{font-size:11px;color:var(--acc);font-weight:600;text-transform:uppercase;letter-spacing:.4px}
.top-card .t-sym{font-size:16px;font-weight:700;margin:2px 0}
.top-card .t-pnl{font-size:18px;font-weight:700}
.top-card .t-meta{font-size:11.5px;color:var(--mut);margin-top:4px;display:flex;justify-content:space-between;gap:6px}

/* P&L Calendar Heatmap */
.cal-months{display:grid;grid-template-columns:repeat(4,minmax(210px,1fr));gap:14px}
@media(max-width:1100px){.cal-months{grid-template-columns:repeat(3,1fr)}}
@media(max-width:780px){.cal-months{grid-template-columns:repeat(2,1fr)}}
@media(max-width:480px){.cal-months{grid-template-columns:1fr}}
.cal-m{background:var(--surf2);border:1px solid var(--line);border-radius:4px;padding:10px}
.cal-m-hdr{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;font-size:12px;font-weight:600}
.cal-dow{display:grid;grid-template-columns:repeat(7,1fr);gap:3px;font-size:10px;color:var(--mut);text-align:center;margin-bottom:3px}
.cal-grid{display:grid;grid-template-columns:repeat(7,1fr);gap:3px}
.cal-cell{aspect-ratio:1/1;border-radius:2px;font-size:9.5px;display:flex;align-items:center;justify-content:center;color:var(--mut);background:var(--cal-empty);position:relative;cursor:default}
.cal-cell.blank{background:transparent}
.cal-cell.has-val{color:#fff;font-weight:600;cursor:pointer}
.cal-legend{display:flex;align-items:center;gap:6px;font-size:11px;color:var(--mut)}
.cal-sw{width:12px;height:12px;border-radius:2px;display:inline-block}
.cal-tip{position:fixed;z-index:50;pointer-events:none;background:var(--surf);color:var(--fg);border:1px solid var(--line);border-radius:4px;padding:7px 10px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.35);display:none}
</style>
</head>
<body>

<header class="topbar">
  <div class="brand">
    <span>ALGO1DEC</span>
    <span class="tag">V5 TERMINAL</span>
  </div>
  <div class="ticker" id="tickerBar"></div>
  <div class="actions">
    <a class="btn" href="../index.html">Live V4</a>
    <a class="btn" href="../v5_comparison.html">Backtest</a>
    <button class="btn" id="themeBtn" type="button">Light</button>
  </div>
</header>

<nav class="nav-tabs">
  <div class="tabs" id="tabBar">
    <button class="tab active" data-tab="overview">Overview</button>
    <button class="tab" data-tab="holdings">Holdings <span class="cnt" id="cntHoldings">0</span></button>
    <button class="tab" data-tab="orders">Orders <span class="cnt" id="cntOrders">0</span></button>
    <button class="tab" data-tab="analysis">Analysis</button>
    <button class="tab" data-tab="treasury">Treasury</button>
    <button class="tab" data-tab="tradebook">Tradebook <span class="cnt" id="cntTrades">0</span></button>
  </div>
  <div class="mut" style="font-size:11.5px;white-space:nowrap" id="syncStamp"></div>
</nav>

<main>
  <section class="summary-strip" id="summaryStrip"></section>

  <!-- OVERVIEW -->
  <div class="view active" id="view-overview">
    <div id="orderBanner"></div>
    <section class="panel">
      <div class="panel-hdr">
        <div>
          <h2>Equity Curve vs Nifty 50 (Rebased 100)</h2>
          <div class="mut" style="font-size:11.5px">50% ML 30d (+25%/-8%) · 50% Mom V4 (Breadth ≥ 35%) · Idle Cash in LIQUIDCASE</div>
        </div>
        <div class="actions" id="rangeBar"></div>
      </div>
      <div class="chart-wrap"><canvas id="navChart"></canvas></div>
    </section>

    <div class="grid2">
      <section class="panel">
        <div class="panel-hdr"><h2>Underwater Drawdown &amp; -7% Risk Brake</h2></div>
        <div class="chart-wrap sm"><canvas id="ddChart"></canvas></div>
      </section>
      <section class="panel">
        <div class="panel-hdr"><h2>Capital Deployment (Equity vs LIQUIDCASE)</h2></div>
        <div class="chart-wrap sm"><canvas id="allocChart"></canvas></div>
      </section>
    </div>
  </div>

  <!-- HOLDINGS -->
  <div class="view" id="view-holdings">
    <section class="panel">
      <div class="panel-hdr">
        <h2 id="holdTitle">Open Positions</h2>
        <div class="actions" id="holdFilterBar"></div>
      </div>
      <div class="scroll" id="holdTable"></div>
    </section>
  </div>

  <!-- ORDERS -->
  <div class="view" id="view-orders">
    <section class="panel">
      <div class="panel-hdr">
        <h2>Next-Session Open Order Book (T+1 Market Open)</h2>
        <div class="mut" style="font-size:11.5px" id="orderMeta"></div>
      </div>
      <div class="scroll" id="orderTable"></div>
    </section>
  </div>

  <!-- ANALYSIS (TOP 3 EARNERS + P&L CALENDAR + MONTHLY MATRIX + STOCK LEADERBOARD) -->
  <div class="view" id="view-analysis">
    <section class="panel">
      <div class="panel-hdr">
        <div>
          <h2>Top 3 Stock Earnings</h2>
          <div class="mut" style="font-size:11.5px" id="concSubtitle">Click any stock card to inspect all its trades in Tradebook</div>
        </div>
      </div>
      <div class="grid3" id="top3Cards"></div>
    </section>

    <section class="panel">
      <div class="panel-hdr">
        <div>
          <h2>P&amp;L Calendar Heatmap</h2>
          <div class="mut" style="font-size:11.5px" id="calSubtitle">Daily portfolio P&amp;L calendar</div>
        </div>
        <div class="actions">
          <div class="actions" id="calModeBar"></div>
          <select class="inp" id="calYearSel"></select>
        </div>
      </div>
      <div class="cal-legend" style="margin-bottom:10px">
        <span>Loss</span>
        <span class="cal-sw" style="background:#b91c1c"></span>
        <span class="cal-sw" style="background:#ef4444"></span>
        <span class="cal-sw" style="background:var(--cal-empty)"></span>
        <span class="cal-sw" style="background:#22c55e"></span>
        <span class="cal-sw" style="background:#15803d"></span>
        <span>Profit</span>
      </div>
      <div class="cal-months" id="calGrid"></div>
    </section>

    <section class="panel">
      <div class="panel-hdr">
        <h2>Monthly P&amp;L Matrix (Realized + MTM Return %)</h2>
        <div class="mut" style="font-size:11.5px">Calendar month NAV return (%) and Year-to-Date compound return</div>
      </div>
      <div class="scroll" id="monthlyMatrix"></div>
    </section>

    <section class="panel">
      <div class="panel-hdr">
        <h2>Stock-Wise Total Earnings Breakdown</h2>
        <div class="actions">
          <input class="inp" id="anaStockSearch" type="search" placeholder="Filter stock symbol...">
          <select class="inp" id="anaSortSel">
            <option value="pnl_desc">Sort: Highest Earnings</option>
            <option value="pnl_asc">Sort: Lowest Earnings</option>
            <option value="trades_desc">Sort: Most Trades</option>
            <option value="win_desc">Sort: Highest Win %</option>
          </select>
        </div>
      </div>
      <div class="scroll" id="stockLeaderboard"></div>
    </section>
  </div>

  <!-- TREASURY -->
  <div class="view" id="view-treasury">
    <section class="panel">
      <div class="panel-hdr">
        <h2>Sleeve C — Idle Cash Treasury (LIQUIDCASE)</h2>
        <div class="mut" style="font-size:11.5px">Priority Liquidity: Broker Cash → LIQUIDCASE → Equity | Deadband: max(₹50k, 3% sleeve NAV)</div>
      </div>
      <div class="scroll" id="treasuryTable"></div>
    </section>
  </div>

  <!-- TRADEBOOK -->
  <div class="view" id="view-tradebook">
    <section class="panel">
      <div class="panel-hdr">
        <h2 id="tradeTitle">Closed Tradebook</h2>
        <div class="actions">
          <button class="btn primary" id="exportFilteredBtn" type="button">Export Filtered CSV</button>
          <button class="btn" id="exportAllBtn" type="button">Export All CSV</button>
        </div>
      </div>

      <div class="actions" style="margin-bottom:10px">
        <input class="inp" id="tbStockInp" list="symbolList" type="search" placeholder="Search stock (e.g. CUPID, BEL)...">
        <datalist id="symbolList"></datalist>
        <select class="inp" id="tbSleeveSel">
          <option value="ALL">All Sleeves</option>
          <option value="ML 30d">ML 30d</option>
          <option value="Mom V4">Mom V4</option>
        </select>
        <select class="inp" id="tbYearSel"></select>
        <select class="inp" id="tbOutcomeSel">
          <option value="ALL">All Outcomes</option>
          <option value="WIN">Winners Only</option>
          <option value="LOSS">Losers Only</option>
        </select>
        <select class="inp" id="tbReasonSel"></select>
        <button class="btn" id="tbClearBtn" type="button">Reset Filters</button>
      </div>

      <div class="filter-summary" id="tbFilterSummary"></div>
      <div class="scroll" id="tradeTable"></div>
    </section>
  </div>
</main>

<div class="cal-tip" id="calTip"></div>

<script>
const P = __PAYLOAD_JSON__;
const EQ = P.eq || [], M = P.metrics || {};
const openPos = P.open_positions || [];
const sells = P.pending_sells || [], buys = P.pending_buys || [];
const ALL_TRADES = P.all_trades || [];
const T_LOGS = P.treasury_logs || [];

let range = "ALL", holdFilter = "ALL";
let holdSort = { key: "pnl", dir: "desc" };
let tbSort = { key: "exit_date", dir: "desc" };
let calMode = "mtm"; // "mtm" | "realized"
let cNav = null, cDd = null, cAlloc = null;

const $ = id => document.getElementById(id);
const inr = v => "₹" + Number(v || 0).toLocaleString("en-IN", {maximumFractionDigits: 0});
const inr2 = v => "₹" + Number(v || 0).toLocaleString("en-IN", {minimumFractionDigits: 2, maximumFractionDigits: 2});
const sgn = v => (Number(v) >= 0 ? "+" : "") + Number(v).toFixed(2) + "%";
const isDark = () => document.documentElement.getAttribute("data-theme") === "dark";

$("themeBtn").onclick = () => {
  document.documentElement.setAttribute("data-theme", isDark() ? "light" : "dark");
  $("themeBtn").textContent = isDark() ? "Light" : "Dark";
  renderCharts();
};

const niftyPx = M.nifty_close ? Number(M.nifty_close).toLocaleString("en-IN", {maximumFractionDigits: 1}) : "–";
const momOpen = M.nifty_bull && M.breadth_pct >= 35;
$("tickerBar").innerHTML = `
  <div class="ticker-item"><span class="mut">NIFTY 50</span><b>${niftyPx}</b><span class="pill ${M.nifty_bull ? 'up' : 'dn'}">${M.nifty_bull ? 'ABOVE 50DMA' : 'BELOW 50DMA'}</span></div>
  <div class="ticker-item"><span class="mut">BREADTH</span><b>${M.breadth_pct}%</b><span class="pill ${momOpen ? 'up' : 'warn'}">${momOpen ? 'MOM GATE OPEN' : 'MOM GATED'}</span></div>
  <div class="ticker-item"><span class="mut">DD BRAKE</span><span class="pill ${P.dd_brake_active ? 'dn' : 'neu'}">${P.dd_brake_active ? 'ACTIVE (MAE -8.5%)' : 'OFF (MAE -9.5%)'}</span></div>
`;
$("syncStamp").textContent = `As of ${P.as_of_date} · Synced ${P.generated_at}`;

$("cntHoldings").textContent = openPos.length;
$("cntOrders").textContent = sells.length + buys.length;
$("cntTrades").textContent = ALL_TRADES.length;

function switchTab(tabName){
  document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + tabName));
  if(tabName === "overview") renderCharts();
}
document.querySelectorAll(".tab").forEach(btn => { btn.onclick = () => switchTab(btn.dataset.tab); });

function inspectStockInTradebook(sym){
  $("tbStockInp").value = sym;
  $("tbSleeveSel").value = "ALL";
  $("tbYearSel").value = "ALL";
  $("tbOutcomeSel").value = "ALL";
  $("tbReasonSel").value = "ALL";
  switchTab("tradebook");
  renderTrades();
}

const dayCls = M.day_pnl >= 0 ? "up" : "dn";
const unrCls = M.unrealized_pnl >= 0 ? "up" : "dn";
const totCls = M.tot_ret_pct >= 0 ? "up" : "dn";
$("summaryStrip").innerHTML = `
  <div class="kpi">
    <div class="lbl">Total Portfolio Value</div>
    <div class="val"><span>${inr(M.nav)}</span><span class="${totCls}" style="font-size:12.5px">${sgn(M.tot_ret_pct)}</span></div>
    <div class="sub"><span>Inception ${P.start_date}</span><span>CAGR <b>${M.cagr_pct}%</b></span></div>
  </div>
  <div class="kpi">
    <div class="lbl">Day's P&amp;L / Unrealized</div>
    <div class="val"><span class="${dayCls}">${M.day_pnl >= 0 ? '+' : ''}${inr(M.day_pnl)}</span><span class="${dayCls}" style="font-size:12px">${sgn(M.day_pnl_pct)}</span></div>
    <div class="sub"><span>Open Unrealized</span><span class="${unrCls}">${M.unrealized_pnl >= 0 ? '+' : ''}${inr(M.unrealized_pnl)}</span></div>
  </div>
  <div class="kpi">
    <div class="lbl">Margin &amp; Treasury Utilisation</div>
    <div class="val"><span>${M.tot_util_pct}%</span><span class="mut" style="font-size:12px">Working</span></div>
    <div class="meter"><div class="seg-eq" style="width:${M.eq_util_pct}%"></div><div class="seg-liq" style="width:${M.liq_util_pct}%"></div></div>
    <div class="sub"><span>Eq ${M.eq_util_pct}% · Liq ${M.liq_util_pct}%</span><span>Cash ${inr(M.broker_cash)}</span></div>
  </div>
  <div class="kpi">
    <div class="lbl">Sleeve Allocation (65% Guard)</div>
    <div class="val"><span>${M.ml_wt_pct}% / ${M.mom_wt_pct}%</span></div>
    <div class="sub"><span>ML 30d ${inr(M.nav_ml)}</span><span>Mom V4 ${inr(M.nav_mom)}</span></div>
  </div>
  <div class="kpi">
    <div class="lbl">Risk &amp; Realized Edge</div>
    <div class="val"><span class="dn">${M.max_dd_pct}%</span><span class="mut" style="font-size:12px">Max DD</span></div>
    <div class="sub"><span>Calmar <b>${M.calmar}</b> · PF <b>${M.pf}</b></span><span>Win ${M.win_rate_pct}%</span></div>
  </div>
`;

if(sells.length || buys.length){
  $("orderBanner").innerHTML = `<div class="banner"><div><b>Action Required at Next Market Open:</b> <span class="dn">${sells.length} SELL/TRIM</span> &nbsp;·&nbsp; <span class="up">${buys.length} BUY</span> queued for execution.</div><button class="btn" onclick="switchTab('orders')">Open Order Book →</button></div>`;
}

function renderRangeBtns(){
  $("rangeBar").innerHTML = "";
  [["1M","1M"],["3M","3M"],["6M","6M"],["1Y","1Y"],["ALL","ALL"]].forEach(([k,lbl]) => {
    const b = document.createElement("button");
    b.className = "btn"; b.textContent = lbl; b.setAttribute("aria-pressed", range === k);
    b.onclick = () => { range = k; renderRangeBtns(); renderCharts(); };
    $("rangeBar").appendChild(b);
  });
}

function renderCharts(){
  const dark = isDark(), txt = dark ? "#8b92a1" : "#6b7280", grid = dark ? "rgba(255,255,255,0.06)" : "rgba(0,0,0,0.06)";
  const cut = {"1M":22,"3M":63,"6M":126,"1Y":252,"ALL":EQ.length}[range] || EQ.length;
  const slice = EQ.slice(-Math.min(EQ.length, cut));
  if(!slice.length) return;
  const labels = slice.map(r => r.date), b0 = slice[0].nav || 1, n0 = slice[0].nifty_close || 1;

  if(cNav) cNav.destroy();
  cNav = new Chart($("navChart").getContext("2d"), {
    type: "line",
    data: { labels, datasets: [
      { label: "V5 Portfolio", data: slice.map(r => +(r.nav / b0 * 100).toFixed(2)), borderColor: "#26a65b", backgroundColor: "rgba(38,166,91,0.08)", fill: true, borderWidth: 2, pointRadius: 0, tension: 0.1 },
      { label: "Nifty 50", data: slice.map(r => r.nifty_close ? +(r.nifty_close / n0 * 100).toFixed(2) : null), borderColor: "#8b92a1", borderWidth: 1.5, borderDash: [4,3], pointRadius: 0, tension: 0.1 }
    ]},
    options: { responsive: true, maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
      plugins: { legend: { labels: { color: txt, boxWidth: 12, font: { size: 11 } } } },
      scales: { x: { ticks: { color: txt, maxTicksLimit: 8 }, grid: { display: false } }, y: { ticks: { color: txt }, grid: { color: grid } } } }
  });

  if(cDd) cDd.destroy();
  cDd = new Chart($("ddChart").getContext("2d"), {
    type: "line",
    data: { labels, datasets: [
      { label: "Drawdown %", data: slice.map(r => r.dd_pct), borderColor: "#eb5757", backgroundColor: "rgba(235,87,87,0.12)", fill: true, borderWidth: 1.8, pointRadius: 0 },
      { label: "-7% Brake", data: slice.map(() => -7.0), borderColor: "#f2994a", borderDash: [4,4], borderWidth: 1.2, pointRadius: 0 }
    ]},
    options: { responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: txt, boxWidth: 12, font: { size: 11 } } } },
      scales: { x: { ticks: { color: txt, maxTicksLimit: 6 }, grid: { display: false } }, y: { ticks: { color: txt, callback: v => v + "%" }, grid: { color: grid } } } }
  });

  if(cAlloc) cAlloc.destroy();
  cAlloc = new Chart($("allocChart").getContext("2d"), {
    type: "line",
    data: { labels, datasets: [
      { label: "Equity %", data: slice.map(r => r.eq_util_pct), borderColor: "#4c9aff", backgroundColor: "rgba(76,154,255,0.22)", fill: true, borderWidth: 1.6, pointRadius: 0 },
      { label: "Equity + LIQUIDCASE %", data: slice.map(r => r.tot_util_pct), borderColor: "#26a65b", backgroundColor: "rgba(38,166,91,0.12)", fill: true, borderWidth: 1.6, pointRadius: 0 }
    ]},
    options: { responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: txt, boxWidth: 12, font: { size: 11 } } } },
      scales: { x: { ticks: { color: txt, maxTicksLimit: 6 }, grid: { display: false } }, y: { max: 100, min: 0, ticks: { color: txt, callback: v => v + "%" }, grid: { color: grid } } } }
  });
}

// Holdings Tab (with sleeve filter + sortable columns)
function renderHoldings(){
  $("holdFilterBar").innerHTML = "";
  ["ALL","ML 30d","Mom V4"].forEach(k => {
    const b = document.createElement("button");
    b.className = "btn"; b.textContent = k; b.setAttribute("aria-pressed", holdFilter === k);
    b.onclick = () => { holdFilter = k; renderHoldings(); };
    $("holdFilterBar").appendChild(b);
  });
  const enriched = openPos.filter(p => holdFilter === "ALL" || p.sleeve === holdFilter).map(p => {
    const cost = p.qty * p.entry_px + (p.buy_cost || 0), val = p.qty * p.last_close, pnl = val - cost, pct = cost > 0 ? (pnl / cost * 100) : 0;
    return { ...p, _cost: cost, _val: val, _pnl: pnl, _pct: pct };
  });
  enriched.sort((a, b) => {
    const m = holdSort.dir === "asc" ? 1 : -1;
    const k = holdSort.key;
    if(k === "symbol" || k === "sleeve") return m * String(a[k]).localeCompare(String(b[k]));
    const map = { qty: "qty", entry_px: "entry_px", last_close: "last_close", val: "_val", pnl: "_pnl", pct: "_pct", days_held: "days_held" };
    return m * ((a[map[k]] || 0) - (b[map[k]] || 0));
  });
  $("holdTitle").textContent = `Open Positions (${enriched.length} / 16 Max Slots)`;
  if(!enriched.length){
    $("holdTable").innerHTML = `<div class="mut" style="padding:12px 0">No open equity positions in this view.</div>`;
    return;
  }
  const arrow = k => holdSort.key === k ? (holdSort.dir === "asc" ? " ▲" : " ▼") : "";
  const th = (k, lbl, cls="") => `<th class="sort ${cls} ${holdSort.key===k?'active':''}" onclick="toggleHoldSort('${k}')">${lbl}${arrow(k)}</th>`;
  let totCost = 0, totVal = 0;
  const body = enriched.map(p => {
    totCost += p._cost; totVal += p._val;
    const risk = p.target_px ? `SL ₹${Number(p.stop_px).toFixed(1)} · Tgt ₹${Number(p.target_px).toFixed(1)}` : `SL ₹${Number(p.stop_px).toFixed(1)} · Stg ${p.cushion_stage}`;
    return `<tr>
      <td class="l"><span class="sym" style="cursor:pointer;text-decoration:underline" onclick="inspectStockInTradebook('${p.symbol}')">${p.symbol}</span><span class="sec">${p.sector}</span></td>
      <td class="l"><span class="pill neu">${p.sleeve}</span></td>
      <td>${p.qty}</td><td>${inr2(p.entry_px)}</td><td>${inr2(p.last_close)}</td><td>${inr(p._val)}</td>
      <td class="${p._pnl>=0?'up':'dn'}">${p._pnl>=0?'+':''}${inr(p._pnl)}</td>
      <td class="${p._pnl>=0?'up':'dn'}">${sgn(p._pct)}</td>
      <td class="l mut">${risk}</td><td>${p.days_held}d</td>
    </tr>`;
  }).join("");
  const totPnl = totVal - totCost, totPct = totCost > 0 ? (totPnl / totCost * 100) : 0;
  $("holdTable").innerHTML = `<table><thead><tr>${th("symbol","Instrument","l")}${th("sleeve","Sleeve","l")}${th("qty","Qty")}${th("entry_px","Avg. Cost")}${th("last_close","LTP")}${th("val","Cur. Val")}${th("pnl","P&L")}${th("pct","Net Chg")}<th class="l">Risk / Stage</th>${th("days_held","Held")}</tr></thead><tbody>${body}</tbody><tfoot><tr><td class="l" colspan="5">Total (${enriched.length} positions)</td><td>${inr(totVal)}</td><td class="${totPnl>=0?'up':'dn'}">${totPnl>=0?'+':''}${inr(totPnl)}</td><td class="${totPnl>=0?'up':'dn'}">${sgn(totPct)}</td><td colspan="2"></td></tr></tfoot></table>`;
}
window.toggleHoldSort = k => { holdSort = { key: k, dir: (holdSort.key === k && holdSort.dir === "desc") ? "asc" : "desc" }; renderHoldings(); };

// Orders Tab
$("orderMeta").textContent = `Active ML MAE Gate: ${(P.active_mae_limit * 100).toFixed(1)}%`;
if(!sells.length && !buys.length){
  $("orderTable").innerHTML = `<div class="mut" style="padding:12px 0">No pending equity orders queued for next session Open.</div>`;
} else {
  let html = `<table><thead><tr><th class="l">Type</th><th class="l">Instrument</th><th class="l">Sleeve</th><th>Est. Qty</th><th>Ref Close</th><th>Est. Value</th><th class="l">Signal / Exit Reason</th></tr></thead><tbody>`;
  sells.forEach(s => {
    html += `<tr><td class="l"><span class="side-sell">${s.action}</span></td><td class="l"><span class="sym">${s.symbol}</span></td><td class="l">${s.sleeve}</td><td>${s.qty}</td><td>${inr2(s.ref_close)}</td><td>${inr(s.qty * s.ref_close)}</td><td class="l mut">${s.reason}</td></tr>`;
  });
  buys.forEach(b => {
    const det = b.p_hit != null ? `p_hit ${(b.p_hit*100).toFixed(1)}% · MAE ${(b.pred_mae*100).toFixed(1)}% · EV ${(b.ev_score*100).toFixed(2)}%` : `MomScore ${b.mom_score}`;
    html += `<tr><td class="l"><span class="side-buy">BUY OPEN</span></td><td class="l"><span class="sym">${b.symbol}</span><span class="sec">${b.sector}</span></td><td class="l">${b.sleeve}</td><td>${b.est_qty}</td><td>${inr2(b.ref_close)}</td><td>${inr(b.alloc_cash)}</td><td class="l mut">${det}</td></tr>`;
  });
  $("orderTable").innerHTML = html + `</tbody></table>`;
}

// Treasury Tab (full log)
$("treasuryTable").innerHTML = `
  <div class="banner" style="margin-bottom:12px">
    <div><b>LIQUIDCASE Parked:</b> ${inr(M.liq_invested)} (${M.liq_util_pct}% of NAV) &nbsp;·&nbsp; <b>Synthetic NAV:</b> ₹${Number(P.liq_nav || 100).toFixed(4)}</div>
    <div><b>Free Broker Cash:</b> ${inr(M.broker_cash)} &nbsp;·&nbsp; <b>Total Ops:</b> ${T_LOGS.length}</div>
  </div>` + (!T_LOGS.length ? `<div class="mut">No Treasury sweep or redemption transactions logged yet.</div>` :
  `<table><thead><tr><th class="l">Date</th><th class="l">Action</th><th class="l">Sleeve</th><th>Amount</th><th>ETF Cost</th><th>LIQUIDCASE NAV</th></tr></thead><tbody>` +
  T_LOGS.map(t => `<tr><td class="l">${t.date}</td><td class="l"><span class="${t.action.includes('SWEEP')?'side-buy':'side-sell'}">${t.action}</span></td><td class="l">${t.sleeve}</td><td>${inr(t.amount_rs)}</td><td class="mut">${inr2(t.cost_rs)}</td><td>₹${Number(t.liq_nav).toFixed(4)}</td></tr>`).join("") + `</tbody></table>`);

// ==================== ANALYSIS TAB ====================
const STOCK_STATS = (() => {
  const mp = {};
  ALL_TRADES.forEach(t => {
    if(!mp[t.symbol]) mp[t.symbol] = { symbol: t.symbol, sector: t.sector || "", trades: 0, wins: 0, pnl: 0, gp: 0, gl: 0, sumRet: 0 };
    const s = mp[t.symbol];
    s.trades += 1;
    s.pnl += Number(t.net_pnl || 0);
    s.sumRet += Number(t.net_ret_pct || 0);
    if(t.net_pnl > 0){ s.wins += 1; s.gp += Number(t.net_pnl); }
    else { s.gl += Math.abs(Number(t.net_pnl)); }
  });
  return Object.values(mp).map(s => ({
    ...s,
    win_pct: s.trades ? (s.wins / s.trades * 100) : 0,
    avg_ret: s.trades ? (s.sumRet / s.trades) : 0,
    pf: s.gl > 0 ? (s.gp / s.gl) : (s.gp > 0 ? 99.9 : 0)
  }));
})();

function renderTop3(){
  const sorted = STOCK_STATS.slice().sort((a,b) => b.pnl - a.pnl);
  const top3 = sorted.slice(0, 3);
  const totReal = M.realized_pnl || 0;
  if(!top3.length){
    $("top3Cards").innerHTML = `<div class="mut">No closed trades yet.</div>`;
    return;
  }
  const top1Share = totReal > 0 ? (top3[0].pnl / totReal * 100).toFixed(1) : "0.0";
  const exTop1 = totReal - top3[0].pnl;
  $("concSubtitle").textContent = `Top stock (${top3[0].symbol}) = ${top1Share}% of total realized P&L · Ex-${top3[0].symbol} Realized P&L = ${inr(exTop1)} · Click any card to inspect trades`;

  $("top3Cards").innerHTML = top3.map((s, idx) => {
    const share = totReal > 0 ? (s.pnl / totReal * 100).toFixed(1) + "% share" : "";
    return `<div class="top-card" onclick="inspectStockInTradebook('${s.symbol}')">
      <div class="rank">#${idx+1} Top Earner · ${s.sector || 'NSE'}</div>
      <div class="t-sym">${s.symbol}</div>
      <div class="t-pnl ${s.pnl>=0?'up':'dn'}">${s.pnl>=0?'+':''}${inr(s.pnl)}</div>
      <div class="t-meta"><span>${s.trades} trades · ${s.win_pct.toFixed(0)}% win</span><span>${share}</span></div>
    </div>`;
  }).join("");
}

function renderStockLeaderboard(){
  const q = ($("anaStockSearch").value || "").trim().toUpperCase();
  const mode = $("anaSortSel").value;
  let rows = STOCK_STATS.filter(s => !q || s.symbol.toUpperCase().includes(q) || s.sector.toUpperCase().includes(q));
  rows.sort((a,b) => {
    if(mode === "pnl_asc") return a.pnl - b.pnl;
    if(mode === "trades_desc") return b.trades - a.trades || b.pnl - a.pnl;
    if(mode === "win_desc") return b.win_pct - a.win_pct || b.pnl - a.pnl;
    return b.pnl - a.pnl;
  });
  const totReal = M.realized_pnl || 0;
  if(!rows.length){
    $("stockLeaderboard").innerHTML = `<div class="mut" style="padding:10px 0">No matching stocks.</div>`;
    return;
  }
  $("stockLeaderboard").innerHTML = `<table><thead><tr><th class="l">Stock</th><th>Trades</th><th>Win %</th><th>Avg Ret %</th><th>PF</th><th>Total Net P&amp;L</th><th>% of Realized</th></tr></thead><tbody>` +
    rows.map(s => {
      const sh = totReal > 0 ? (s.pnl / totReal * 100).toFixed(1) + "%" : "–";
      return `<tr style="cursor:pointer" onclick="inspectStockInTradebook('${s.symbol}')">
        <td class="l"><span class="sym">${s.symbol}</span><span class="sec">${s.sector}</span></td>
        <td>${s.trades}</td><td>${s.win_pct.toFixed(1)}%</td>
        <td class="${s.avg_ret>=0?'up':'dn'}">${sgn(s.avg_ret)}</td>
        <td>${s.pf >= 99 ? '∞' : s.pf.toFixed(2)}</td>
        <td class="${s.pnl>=0?'up':'dn'}">${s.pnl>=0?'+':''}${inr(s.pnl)}</td>
        <td class="mut">${sh}</td>
      </tr>`;
    }).join("") + `</tbody></table>`;
}
$("anaStockSearch").oninput = renderStockLeaderboard;
$("anaSortSel").onchange = renderStockLeaderboard;

// P&L Calendar Heatmap (Daily MTM P&L vs Realized Exit P&L)
const DAILY_MTM = {};
for(let i = 0; i < EQ.length; i++){
  const prev = i > 0 ? EQ[i-1].nav : P.initial_capital;
  const diff = EQ[i].nav - prev;
  const pct = prev > 0 ? (diff / prev * 100) : 0;
  DAILY_MTM[EQ[i].date] = { pnl: diff, pct, nav: EQ[i].nav };
}
const DAILY_REAL = {};
ALL_TRADES.forEach(t => {
  if(!DAILY_REAL[t.exit_date]) DAILY_REAL[t.exit_date] = { pnl: 0, count: 0 };
  DAILY_REAL[t.exit_date].pnl += Number(t.net_pnl || 0);
  DAILY_REAL[t.exit_date].count += 1;
});

const CAL_YEARS = [...new Set(EQ.map(r => r.date.slice(0,4)))].sort().reverse();
$("calYearSel").innerHTML = CAL_YEARS.map(y => `<option value="${y}">${y}</option>`).join("");
$("calYearSel").onchange = renderCalendar;

function renderCalModeBtns(){
  $("calModeBar").innerHTML = "";
  [["mtm","Daily MTM P&L"],["realized","Realized Exit P&L"]].forEach(([k,lbl]) => {
    const b = document.createElement("button");
    b.className = "btn"; b.textContent = lbl; b.setAttribute("aria-pressed", calMode === k);
    b.onclick = () => { calMode = k; renderCalModeBtns(); renderCalendar(); };
    $("calModeBar").appendChild(b);
  });
}

function colorForVal(v, scale){
  if(v === 0) return "var(--cal-empty)";
  const r = Math.min(1, Math.abs(v) / Math.max(scale, 1));
  if(v > 0) return r > 0.65 ? "#15803d" : (r > 0.30 ? "#16a34a" : "#4ade80");
  return r > 0.65 ? "#991b1b" : (r > 0.30 ? "#dc2626" : "#f87171");
}

function renderCalendar(){
  const yr = Number($("calYearSel").value || CAL_YEARS[0] || 2026);
  const src = calMode === "mtm" ? DAILY_MTM : DAILY_REAL;
  const yrVals = Object.entries(src).filter(([d]) => d.startsWith(yr + "-")).map(([,o]) => Math.abs(o.pnl)).sort((a,b) => a-b);
  const scale = yrVals.length ? (yrVals[Math.floor(yrVals.length * 0.85)] || yrVals[yrVals.length - 1] || 1) : 1;
  const yrTotal = Object.entries(src).filter(([d]) => d.startsWith(yr + "-")).reduce((acc,[,o]) => acc + o.pnl, 0);
  $("calSubtitle").textContent = `${yr} ${calMode === 'mtm' ? 'Daily Portfolio MTM P&L' : 'Daily Realized Closed-Trade P&L'} · Year Total: ${yrTotal >= 0 ? '+' : ''}${inr(yrTotal)}`;

  const mNames = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
  let html = "";
  for(let m = 0; m < 12; m++){
    const firstDow = new Date(yr, m, 1).getDay();
    const daysInM = new Date(yr, m + 1, 0).getDate();
    let mTot = 0, cells = "";
    for(let b = 0; b < firstDow; b++) cells += `<div class="cal-cell blank"></div>`;
    for(let d = 1; d <= daysInM; d++){
      const ds = `${yr}-${String(m+1).padStart(2,"0")}-${String(d).padStart(2,"0")}`;
      const rec = src[ds];
      if(rec){
        mTot += rec.pnl;
        const bg = colorForVal(rec.pnl, scale);
        const extra = calMode === "mtm" ? `${sgn(rec.pct)} · NAV ${inr(rec.nav)}` : `${rec.count} trade(s) closed`;
        cells += `<div class="cal-cell has-val" style="background:${bg}" data-ds="${ds}" data-pnl="${rec.pnl}" data-extra="${extra}">${d}</div>`;
      } else {
        cells += `<div class="cal-cell">${d}</div>`;
      }
    }
    html += `<div class="cal-m">
      <div class="cal-m-hdr"><span>${mNames[m]} ${yr}</span><span class="${mTot>=0?'up':'dn'}">${mTot!==0?(mTot>0?'+':'')+inr(mTot):'–'}</span></div>
      <div class="cal-dow"><span>S</span><span>M</span><span>T</span><span>W</span><span>T</span><span>F</span><span>S</span></div>
      <div class="cal-grid">${cells}</div>
    </div>`;
  }
  $("calGrid").innerHTML = html;
  const tip = $("calTip");
  $("calGrid").querySelectorAll(".has-val").forEach(el => {
    el.onmouseenter = e => {
      const p = Number(el.dataset.pnl);
      tip.innerHTML = `<b>${el.dataset.ds}</b><div class="${p>=0?'up':'dn'}">${p>=0?'+':''}${inr(p)}</div><div class="mut">${el.dataset.extra}</div>`;
      tip.style.display = "block";
    };
    el.onmousemove = e => { tip.style.left = (e.clientX + 12) + "px"; tip.style.top = (e.clientY + 12) + "px"; };
    el.onmouseleave = () => { tip.style.display = "none"; };
  });
}

function renderMonthlyMatrix(){
  if(!EQ.length){ $("monthlyMatrix").innerHTML = `<div class="mut">No equity history.</div>`; return; }
  const byYM = {};
  EQ.forEach(r => { byYM[r.date.slice(0,7)] = r.nav; });
  const years = [...new Set(EQ.map(r => r.date.slice(0,4)))].sort();
  const mNames = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
  let prevNav = P.initial_capital;
  let rows = "";
  years.forEach(y => {
    const yrStartNav = prevNav;
    let tds = `<td class="l"><b>${y}</b></td>`;
    for(let m = 1; m <= 12; m++){
      const ym = `${y}-${String(m).padStart(2,"0")}`;
      if(byYM[ym] != null){
        const rPct = prevNav > 0 ? ((byYM[ym] / prevNav - 1) * 100) : 0;
        prevNav = byYM[ym];
        tds += `<td class="${rPct>=0?'up':'dn'}">${rPct>=0?'+':''}${rPct.toFixed(1)}%</td>`;
      } else {
        tds += `<td class="mut">–</td>`;
      }
    }
    const ytd = yrStartNav > 0 ? ((prevNav / yrStartNav - 1) * 100) : 0;
    tds += `<td class="${ytd>=0?'up':'dn'}"><b>${ytd>=0?'+':''}${ytd.toFixed(1)}%</b></td>`;
    rows += `<tr>${tds}</tr>`;
  });
  $("monthlyMatrix").innerHTML = `<table><thead><tr><th class="l">Year</th>${mNames.map(m => `<th>${m}</th>`).join("")}<th>YTD</th></tr></thead><tbody>${rows}</tbody></table>`;
}

// ==================== TRADEBOOK (FULL TRADES + FILTER + SORT + CSV EXPORT) ====================
(function initTradebookFilters(){
  const syms = [...new Set(ALL_TRADES.map(t => t.symbol))].sort();
  $("symbolList").innerHTML = syms.map(s => `<option value="${s}">`).join("");
  const yrs = [...new Set(ALL_TRADES.map(t => String(t.exit_date || "").slice(0,4)).filter(Boolean))].sort().reverse();
  $("tbYearSel").innerHTML = `<option value="ALL">All Years</option>` + yrs.map(y => `<option value="${y}">${y}</option>`).join("");
  const reasons = [...new Set(ALL_TRADES.map(t => t.exit_reason).filter(Boolean))].sort();
  $("tbReasonSel").innerHTML = `<option value="ALL">All Exit Reasons</option>` + reasons.map(r => `<option value="${r}">${r}</option>`).join("");
})();

function getFilteredSortedTrades(){
  const q = ($("tbStockInp").value || "").trim().toUpperCase();
  const slv = $("tbSleeveSel").value;
  const yr = $("tbYearSel").value;
  const out = $("tbOutcomeSel").value;
  const rsn = $("tbReasonSel").value;

  const filtered = ALL_TRADES.filter(t => {
    if(q && !String(t.symbol || "").toUpperCase().includes(q) && !String(t.sector || "").toUpperCase().includes(q)) return false;
    if(slv !== "ALL" && t.sleeve !== slv) return false;
    if(yr !== "ALL" && !String(t.exit_date || "").startsWith(yr)) return false;
    if(out === "WIN" && !(t.net_pnl > 0)) return false;
    if(out === "LOSS" && !(t.net_pnl <= 0)) return false;
    if(rsn !== "ALL" && t.exit_reason !== rsn) return false;
    return true;
  });

  const m = tbSort.dir === "asc" ? 1 : -1;
  const k = tbSort.key;
  filtered.sort((a, b) => {
    if(["exit_date","entry_date","symbol","sleeve","exit_reason"].includes(k)){
      return m * String(a[k] || "").localeCompare(String(b[k] || ""));
    }
    return m * ((Number(a[k]) || 0) - (Number(b[k]) || 0));
  });
  return filtered;
}

function renderTrades(){
  const rows = getFilteredSortedTrades();
  const q = ($("tbStockInp").value || "").trim().toUpperCase();
  $("tradeTitle").textContent = `Closed Tradebook (Showing ${rows.length} of ${ALL_TRADES.length} Trades)`;

  const totPnl = rows.reduce((s, t) => s + Number(t.net_pnl || 0), 0);
  const wins = rows.filter(t => t.net_pnl > 0).length;
  const winRate = rows.length ? (wins / rows.length * 100) : 0;
  const gp = rows.filter(t => t.net_pnl > 0).reduce((s, t) => s + Number(t.net_pnl), 0);
  const gl = Math.abs(rows.filter(t => t.net_pnl < 0).reduce((s, t) => s + Number(t.net_pnl), 0));
  const pf = gl > 0 ? (gp / gl).toFixed(2) : (gp > 0 ? "∞" : "0.00");
  const avgRet = rows.length ? (rows.reduce((s, t) => s + Number(t.net_ret_pct || 0), 0) / rows.length) : 0;
  const avgDays = rows.length ? (rows.reduce((s, t) => s + Number(t.days_held || 0), 0) / rows.length) : 0;
  const labelPrefix = q ? `Stock "${q}" ` : "Filtered ";

  $("tbFilterSummary").innerHTML = `
    <div class="fs-item"><div class="fs-lbl">${labelPrefix}Net Earnings</div><div class="fs-val ${totPnl>=0?'up':'dn'}">${totPnl>=0?'+':''}${inr(totPnl)}</div></div>
    <div class="fs-item"><div class="fs-lbl">Matched Trades</div><div class="fs-val">${rows.length} <span class="mut" style="font-size:11.5px">(${wins}W / ${rows.length-wins}L)</span></div></div>
    <div class="fs-item"><div class="fs-lbl">Win Rate / PF</div><div class="fs-val">${winRate.toFixed(1)}% · PF ${pf}</div></div>
    <div class="fs-item"><div class="fs-lbl">Avg Trade Return</div><div class="fs-val ${avgRet>=0?'up':'dn'}">${sgn(avgRet)}</div></div>
    <div class="fs-item"><div class="fs-lbl">Gross Profit / Loss</div><div class="fs-val"><span class="up">${inr(gp)}</span> / <span class="dn">-${inr(gl)}</span></div></div>
    <div class="fs-item"><div class="fs-lbl">Avg Hold</div><div class="fs-val">${avgDays.toFixed(1)}d</div></div>
  `;

  if(!rows.length){
    $("tradeTable").innerHTML = `<div class="mut" style="padding:12px 0">No matching closed trades.</div>`;
    return;
  }
  const arrow = k => tbSort.key === k ? (tbSort.dir === "asc" ? " ▲" : " ▼") : "";
  const th = (k, lbl, cls="") => `<th class="sort ${cls} ${tbSort.key===k?'active':''}" onclick="toggleTbSort('${k}')">${lbl}${arrow(k)}</th>`;
  $("tradeTable").innerHTML = `<table><thead><tr>
    ${th("entry_date","Entry Date","l")}${th("exit_date","Exit Date","l")}${th("symbol","Instrument","l")}${th("sleeve","Sleeve","l")}${th("exit_reason","Exit Reason","l")}
    ${th("qty","Qty")}${th("entry_px","Entry")}${th("exit_px","Exit")}${th("days_held","Days")}${th("net_pnl","Net P&L")}${th("net_ret_pct","Net %")}
  </tr></thead><tbody>` +
    rows.map(t => `<tr>
      <td class="l mut">${t.entry_date || ''}</td>
      <td class="l">${t.exit_date}</td>
      <td class="l"><span class="sym" style="cursor:pointer" onclick="inspectStockInTradebook('${t.symbol}')">${t.symbol}</span><span class="sec">${t.sector || ''}</span></td>
      <td class="l">${t.sleeve}</td>
      <td class="l mut">${t.exit_reason}</td>
      <td>${t.qty}</td><td>${inr2(t.entry_px)}</td><td>${inr2(t.exit_px)}</td><td>${t.days_held}d</td>
      <td class="${t.net_pnl>=0?'up':'dn'}">${t.net_pnl>=0?'+':''}${inr(t.net_pnl)}</td>
      <td class="${t.net_ret_pct>=0?'up':'dn'}">${sgn(t.net_ret_pct)}</td>
    </tr>`).join("") + `</tbody></table>`;
}
window.toggleTbSort = k => { tbSort = { key: k, dir: (tbSort.key === k && tbSort.dir === "desc") ? "asc" : "desc" }; renderTrades(); };

["tbStockInp","tbSleeveSel","tbYearSel","tbOutcomeSel","tbReasonSel"].forEach(id => {
  $(id).addEventListener(id === "tbStockInp" ? "input" : "change", renderTrades);
});
$("tbClearBtn").onclick = () => {
  $("tbStockInp").value = "";
  $("tbSleeveSel").value = "ALL";
  $("tbYearSel").value = "ALL";
  $("tbOutcomeSel").value = "ALL";
  $("tbReasonSel").value = "ALL";
  renderTrades();
};

function exportTradesCSV(rows, filename){
  const cols = ["entry_date","exit_date","sleeve","symbol","sector","qty","entry_px","exit_px","days_held","exit_reason","total_cost","net_pnl","net_ret_pct"];
  const esc = v => {
    const s = v == null ? "" : String(v);
    return (s.includes(",") || s.includes('"') || s.includes("\n")) ? '"' + s.replace(/"/g, '""') + '"' : s;
  };
  const csv = [cols.join(",")].concat(rows.map(r => cols.map(c => esc(r[c])).join(","))).join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename;
  document.body.appendChild(a); a.click(); document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
$("exportFilteredBtn").onclick = () => {
  const q = ($("tbStockInp").value || "").trim().toUpperCase().replace(/[^A-Z0-9_-]/g,"");
  const tag = q ? `_${q}` : "_filtered";
  exportTradesCSV(getFilteredSortedTrades(), `v5_trades${tag}_${P.as_of_date || 'export'}.csv`);
};
$("exportAllBtn").onclick = () => exportTradesCSV(ALL_TRADES, `v5_trades_all_${P.as_of_date || 'export'}.csv`);

// Initial render
renderRangeBtns();
renderCharts();
renderHoldings();
renderTop3();
renderStockLeaderboard();
renderCalModeBtns();
renderCalendar();
renderMonthlyMatrix();
renderTrades();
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
    tl_df = pd.read_csv(TREASURY_LOG_PATH) if TREASURY_LOG_PATH.exists() else pd.DataFrame()

    init_cap = float(state.get("initial_capital", 500_000.0))
    latest = eq_df.iloc[-1].to_dict()
    prev_nav = float(eq_df.iloc[-2]["nav"]) if len(eq_df) >= 2 else init_cap

    nav = float(latest["nav"])
    nav_ml = float(latest["nav_ml"])
    nav_mom = float(latest["nav_mom"])
    day_pnl = nav - prev_nav
    day_pnl_pct = (day_pnl / prev_nav * 100.0) if prev_nav > 0 else 0.0
    tot_ret_pct = ((nav / init_cap) - 1.0) * 100.0

    yrs = max((pd.Timestamp(eq_df["date"].iloc[-1]) - pd.Timestamp(eq_df["date"].iloc[0])).days / 365.25, 1.0 / 252.0)
    cagr_pct = (((nav / init_cap) ** (1.0 / yrs)) - 1.0) * 100.0 if len(eq_df) >= 5 else tot_ret_pct
    max_dd_pct = float(eq_df["dd_pct"].min())
    calmar = round(cagr_pct / abs(max_dd_pct), 2) if max_dd_pct < 0 else 0.0

    open_pos = state.get("open_positions", [])
    unrealized_pnl = sum((p["qty"] * p["last_close"]) - (p["qty"] * p["entry_px"] + p.get("buy_cost", 0.0)) for p in open_pos)

    realized_pnl = float(tr_df["net_pnl"].sum()) if not tr_df.empty else 0.0
    win_rate_pct = float((tr_df["net_pnl"] > 0).mean() * 100.0) if not tr_df.empty else 0.0
    gp = float(tr_df.loc[tr_df["net_pnl"] > 0, "net_pnl"].sum()) if not tr_df.empty else 0.0
    gl = abs(float(tr_df.loc[tr_df["net_pnl"] < 0, "net_pnl"].sum())) if not tr_df.empty else 0.0
    eq_util = float(latest.get("eq_util_pct", 0.0))
    tot_util = float(latest.get("tot_util_pct", 0.0))

    payload = {
        "generated_at": datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d %H:%M IST"),
        "as_of_date": state.get("last_processed_date"),
        "start_date": state.get("start_date"),
        "initial_capital": init_cap,
        "dd_brake_active": bool(state.get("dd_brake_active", False)),
        "active_mae_limit": float(orders.get("active_mae_limit", -0.095)),
        "liq_nav": float(state.get("liq_nav", 100.0)),
        "metrics": {
            "nav": round(nav, 2),
            "nav_ml": round(nav_ml, 2),
            "nav_mom": round(nav_mom, 2),
            "day_pnl": round(day_pnl, 2),
            "day_pnl_pct": round(day_pnl_pct, 2),
            "unrealized_pnl": round(unrealized_pnl, 2),
            "tot_ret_pct": round(tot_ret_pct, 2),
            "cagr_pct": round(cagr_pct, 2),
            "max_dd_pct": round(max_dd_pct, 2),
            "dd_pct": round(float(latest.get("dd_pct", 0.0)), 2),
            "calmar": calmar,
            "eq_util_pct": round(eq_util, 1),
            "liq_util_pct": round(max(0.0, tot_util - eq_util), 1),
            "tot_util_pct": round(tot_util, 1),
            "liq_invested": round(float(latest.get("liq_invested", 0.0)), 2),
            "broker_cash": round(float(latest.get("broker_cash", 0.0)), 2),
            "ml_wt_pct": round((nav_ml / nav) * 100.0, 1) if nav > 0 else 50.0,
            "mom_wt_pct": round((nav_mom / nav) * 100.0, 1) if nav > 0 else 50.0,
            "nifty_close": float(latest["nifty_close"]) if pd.notna(latest.get("nifty_close")) else None,
            "nifty_bull": int(latest.get("nifty_bull", 0)),
            "breadth_pct": round(float(latest.get("breadth_pct", 0.0)), 1),
            "total_trades": int(len(tr_df)),
            "win_rate_pct": round(win_rate_pct, 1),
            "pf": round(gp / gl, 2) if gl > 0 else 0.0,
            "realized_pnl": round(realized_pnl, 2),
        },
        "eq": eq_df.replace({np.nan: None}).to_dict(orient="records"),
        "open_positions": open_pos,
        "pending_sells": orders.get("pending_sells", []),
        "pending_buys": orders.get("pending_buys", []),
        # Full tradebook & full treasury logs (no truncation)
        "all_trades": tr_df.iloc[::-1].replace({np.nan: None}).to_dict(orient="records") if not tr_df.empty else [],
        "treasury_logs": tl_df.iloc[::-1].replace({np.nan: None}).to_dict(orient="records") if not tl_df.empty else [],
    }

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    html_out = HTML_TMPL.replace("__PAYLOAD_JSON__", json.dumps(payload, separators=(",", ":")).replace("</", "<\\/"))
    OUT_HTML.write_text(html_out, encoding="utf-8")
    print(f"Generated V5 Broker Terminal -> {OUT_HTML} ({len(html_out):,} bytes | {len(tr_df)} trades)", flush=True)


if __name__ == "__main__":
    main()
