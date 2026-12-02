import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

PORTFOLIO_DIR = Path("data/portfolio")
STATE_JSON = PORTFOLIO_DIR / "portfolio_state.json"
LEDGER_CSV = PORTFOLIO_DIR / "trade_ledger.csv"
EQUITY_CSV = PORTFOLIO_DIR / "equity_curve.csv"

ARTIFACTS_DIR = Path("artifacts")
LATEST_SIGNALS_CSV = ARTIFACTS_DIR / "latest_signals.csv"
STEP4_CONFIG = ARTIFACTS_DIR / "step4_config.json"

DOCS_DIR = Path("docs")
OUT_HTML = DOCS_DIR / "index.html"

SLEEVE_ML = "ML 22d"
SLEEVE_MOM = "Mom V4"


def norm_sleeve(val: str | None) -> str:
    if not val or val == SLEEVE_ML:
        return SLEEVE_ML
    return SLEEVE_MOM


def safe_read_csv(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    df = pd.read_csv(path)
    return json.loads(df.to_json(orient="records"))


def build_payload() -> dict:
    if not STATE_JSON.exists():
        raise FileNotFoundError(f"Missing {STATE_JSON}. Run Step 4B first.")

    state = json.loads(STATE_JSON.read_text())
    cfg = json.loads(STEP4_CONFIG.read_text()) if STEP4_CONFIG.exists() else {}

    horizon = int(cfg.get("horizon_sessions", 22))
    ml_max_pos = int(cfg.get("ml_max_positions", 6))
    mom_max_pos = int(cfg.get("mom_max_positions", 10))
    prob_thresh = float(cfg.get("prob_threshold", 0.22))
    max_mae = float(cfg.get("max_mae_limit", -0.095))
    min_to_ml = float(cfg.get("min_turnover_cr_ml", 5.0))
    min_to_mom = float(cfg.get("min_turnover_cr_mom", 10.0))
    sma50_exit_days = int(cfg.get("sma50_exit_days", 2))
    sma50_exit_buffer = float(cfg.get("sma50_exit_buffer_pct", 0.02))

    ledger = safe_read_csv(LEDGER_CSV)
    for t in ledger:
        t["sleeve"] = norm_sleeve(t.get("sleeve"))

    equity = safe_read_csv(EQUITY_CSV)
    signals = safe_read_csv(LATEST_SIGNALS_CSV)

    last_dt = state.get("last_processed_date") or (equity[-1]["date"] if equity else "N/A")
    nifty_above_50 = bool(state.get("nifty_above_50", False))
    open_positions = state.get("open_positions", [])
    pending_buys = [{**b, "sleeve": norm_sleeve(b.get("sleeve"))} for b in state.get("pending_buys", [])]

    live_rows = []
    sell_alerts = []
    unrealized_pnl = 0.0
    inv_ml = 0.0
    inv_mom = 0.0
    open_ml = 0
    open_mom = 0

    for p in open_positions:
        sleeve = norm_sleeve(p.get("sleeve"))
        cmp_px = float(p["last_close"])
        entry_px = float(p["entry_px"])
        stop_px = float(p["stop_px"])
        target_px = float(p["target_px"]) if p.get("target_px") is not None else None
        sma50_px = float(p["last_sma50"]) if p.get("last_sma50") is not None else None
        qty = int(p["qty"])
        days = int(p["days_held"])
        below_streak = int(p.get("below_sma50_streak", 0))
        exit_next_open = bool(p.get("exit_next_open", False))

        mv = qty * cmp_px
        cost_basis = qty * entry_px + float(p.get("buy_cost", 0.0))
        u_pnl = mv - cost_basis
        u_ret = (cmp_px / entry_px) - 1.0 if entry_px > 0 else 0.0
        to_stop = (cmp_px / stop_px) - 1.0 if stop_px > 0 else 0.0
        to_target = (target_px / cmp_px) - 1.0 if (target_px is not None and cmp_px > 0) else None
        to_sma50 = (cmp_px / sma50_px) - 1.0 if (sma50_px is not None and sma50_px > 0) else None

        if sleeve == SLEEVE_ML:
            inv_ml += mv
            open_ml += 1
        else:
            inv_mom += mv
            open_mom += 1
        unrealized_pnl += u_pnl

        live_rows.append(
            {
                **p,
                "sleeve": sleeve,
                "cmp": round(cmp_px, 2),
                "market_value": round(mv, 2),
                "unrealized_pnl": round(u_pnl, 2),
                "unrealized_ret": round(u_ret, 4),
                "to_stop_pct": round(to_stop, 4),
                "to_target_pct": round(to_target, 4) if to_target is not None else None,
                "to_sma50_pct": round(to_sma50, 4) if to_sma50 is not None else None,
                "horizon": horizon if sleeve == SLEEVE_ML else None,
                "below_sma50_streak": below_streak,
                "exit_next_open": exit_next_open,
            }
        )

        if exit_next_open:
            dma_txt = f"50 DMA ₹{sma50_px:.2f}" if sma50_px is not None else "50 DMA"
            trigger_txt = (
                f"{below_streak}d < 50 DMA"
                if below_streak >= sma50_exit_days
                else f">= {sma50_exit_buffer * 100:.0f}% below 50 DMA"
            )
            sell_alerts.append(
                {
                    "sleeve": sleeve,
                    "symbol": p["symbol"],
                    "type": "SELL NEXT OPEN (V4 50 DMA)",
                    "qty": qty,
                    "cmp": round(cmp_px, 2),
                    "note": f"Triggered V4 exit ({trigger_txt}; {dma_txt}) — sell at next session Open ({u_ret * 100:+.2f}%)",
                }
            )
        elif sleeve == SLEEVE_MOM and below_streak >= 1:
            dma_txt = f"₹{sma50_px:.2f}" if sma50_px is not None else "50 DMA"
            sell_alerts.append(
                {
                    "sleeve": sleeve,
                    "symbol": p["symbol"],
                    "type": "DAY 1 < 50 DMA",
                    "qty": qty,
                    "cmp": round(cmp_px, 2),
                    "note": f"Day 1 close below 50 DMA ({dma_txt}) — exits next open if it closes < 50 DMA again tomorrow",
                }
            )
        elif sleeve == SLEEVE_ML and days >= horizon - 1:
            sell_alerts.append(
                {
                    "sleeve": sleeve,
                    "symbol": p["symbol"],
                    "type": "TIME_EXIT_DUE",
                    "qty": qty,
                    "cmp": round(cmp_px, 2),
                    "note": f"Day {days}/{horizon} — exit at next session close if target/stop not hit",
                }
            )
        elif to_stop <= 0.02:
            sell_alerts.append(
                {
                    "sleeve": sleeve,
                    "symbol": p["symbol"],
                    "type": "NEAR_STOP",
                    "qty": qty,
                    "cmp": round(cmp_px, 2),
                    "note": f"Within {to_stop * 100:.1f}% of -8% stop — verify GTT at ₹{stop_px:.2f}",
                }
            )
        elif to_target is not None and to_target <= 0.03:
            sell_alerts.append(
                {
                    "sleeve": sleeve,
                    "symbol": p["symbol"],
                    "type": "NEAR_TARGET",
                    "qty": qty,
                    "cmp": round(cmp_px, 2),
                    "note": f"Within {to_target * 100:.1f}% of +20% target — verify GTT at ₹{target_px:.2f}",
                }
            )
        elif sleeve == SLEEVE_MOM and to_sma50 is not None and to_sma50 <= 0.025:
            sell_alerts.append(
                {
                    "sleeve": sleeve,
                    "symbol": p["symbol"],
                    "type": "NEAR_50DMA",
                    "qty": qty,
                    "cmp": round(cmp_px, 2),
                    "note": f"Within {to_sma50 * 100:.1f}% of 50 DMA (₹{sma50_px:.2f}) — watch close",
                }
            )

    today_exits = [t for t in ledger if str(t.get("exit_date")) == str(last_dt)]
    for t in today_exits:
        sell_alerts.append(
            {
                "sleeve": norm_sleeve(t.get("sleeve")),
                "symbol": t["symbol"],
                "type": f"CLOSED ({str(t.get('exit_reason', '')).upper()})",
                "qty": int(t["qty"]),
                "cmp": round(float(t["exit_px"]), 2),
                "note": f"Closed on {last_dt} | Net P&L: ₹{float(t['net_pnl']):,.0f} ({float(t['net_ret']) * 100:+.2f}%)",
            }
        )

    init_cap = float(state.get("initial_capital", 500_000.0))
    init_ml = float(state.get("initial_capital_ml", init_cap * 0.5))
    init_mom = float(state.get("initial_capital_mom", init_cap - init_ml))
    cash_ml = float(state.get("cash_ml", 0.0))
    cash_mom = float(state.get("cash_mom", 0.0))
    cash = cash_ml + cash_mom

    nav_ml = cash_ml + inv_ml
    nav_mom = cash_mom + inv_mom
    invested = inv_ml + inv_mom
    nav = nav_ml + nav_mom

    total_ret = (nav / init_cap) - 1.0 if init_cap > 0 else 0.0
    ml_ret = (nav_ml / init_ml) - 1.0 if init_ml > 0 else 0.0
    mom_ret = (nav_mom / init_mom) - 1.0 if init_mom > 0 else 0.0
    util = invested / nav if nav > 0 else 0.0

    realized_pnl = sum(float(t.get("net_pnl", 0.0)) for t in ledger)
    wins = [t for t in ledger if float(t.get("net_pnl", 0.0)) > 0]
    losses = [t for t in ledger if float(t.get("net_pnl", 0.0)) < 0]
    win_rate = len(wins) / len(ledger) if ledger else 0.0
    gross_win = sum(float(t["net_pnl"]) for t in wins)
    gross_loss = -sum(float(t["net_pnl"]) for t in losses)
    pf = gross_win / gross_loss if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)

    top_watchlist = sorted(signals, key=lambda r: float(r.get("cs_rank", 999)))[:15]
    ist_now = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d %H:%M IST")

    return {
        "meta": {
            "as_of_date": last_dt,
            "generated_at": ist_now,
            "nifty_above_50": nifty_above_50,
            "ml_max_positions": ml_max_pos,
            "mom_max_positions": mom_max_pos,
            "horizon": horizon,
            "gate": {
                "p_hit": prob_thresh,
                "pred_mae": max_mae,
                "min_to_ml": min_to_ml,
                "min_to_mom": min_to_mom,
                "sma50_exit_days": sma50_exit_days,
                "sma50_exit_buffer": sma50_exit_buffer,
            },
        },
        "summary": {
            "initial_capital": round(init_cap, 2),
            "nav": round(nav, 2),
            "total_ret": round(total_ret, 4),
            "nav_ml": round(nav_ml, 2),
            "ml_ret": round(ml_ret, 4),
            "open_ml": open_ml,
            "ml_max_positions": ml_max_pos,
            "nav_mom": round(nav_mom, 2),
            "mom_ret": round(mom_ret, 4),
            "open_mom": open_mom,
            "mom_max_positions": mom_max_pos,
            "cash": round(cash, 2),
            "cash_ml": round(cash_ml, 2),
            "cash_mom": round(cash_mom, 2),
            "invested": round(invested, 2),
            "utilization": round(util, 4),
            "open_slots": len(live_rows),
            "max_positions": ml_max_pos + mom_max_pos,
            "unrealized_pnl": round(unrealized_pnl, 2),
            "realized_pnl": round(realized_pnl, 2),
            "closed_trades": len(ledger),
            "win_rate": round(win_rate, 4),
            "profit_factor": round(pf, 2),
        },
        "pending_buys": pending_buys,
        "sell_alerts": sell_alerts,
        "live_positions": live_rows,
        "closed_trades": list(reversed(ledger)),
        "equity_curve": equity,
        "watchlist": top_watchlist,
    }


def render_html(payload: dict) -> str:
    data_json = json.dumps(payload).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Nifty 500 Dual-Sleeve Desk (V4 Final)</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.6.2/dist/chart.umd.min.js"></script>
  <style>
    :root {{
      --bg: #0b0f17;
      --card: #131a26;
      --border: #222d40;
      --text: #e6edf7;
      --muted: #8b9bb4;
      --green: #10b981;
      --red: #ef4444;
      --amber: #f59e0b;
      --blue: #3b82f6;
      --purple: #a855f7;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 20px;
      line-height: 1.45;
    }}
    .wrap {{ max-width: 1360px; margin: 0 auto; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 20px; padding-bottom: 14px; border-bottom: 1px solid var(--border);
    }}
    h1 {{ font-size: 1.45rem; font-weight: 700; letter-spacing: -0.02em; }}
    .sub {{ color: var(--muted); font-size: 0.82rem; margin-top: 3px; }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
    .pill {{
      background: #1a2436; border: 1px solid var(--border); padding: 6px 12px;
      border-radius: 999px; font-size: 0.78rem; color: var(--muted);
    }}
    .pill-bull {{ background: rgba(16,185,129,0.14); border-color: rgba(16,185,129,0.35); color: var(--green); font-weight: 600; }}
    .pill-bear {{ background: rgba(239,68,68,0.14); border-color: rgba(239,68,68,0.35); color: var(--red); font-weight: 600; }}
    .grid-kpi {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 12px; margin-bottom: 20px;
    }}
    .kpi {{
      background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
    }}
    .kpi .label {{ color: var(--muted); font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .val {{ font-size: 1.3rem; font-weight: 700; margin-top: 4px; }}
    .kpi .meta {{ font-size: 0.78rem; color: var(--muted); margin-top: 2px; }}
    .pos {{ color: var(--green); }}
    .neg {{ color: var(--red); }}
    .warn {{ color: var(--amber); }}
    .card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 16px; margin-bottom: 18px;
    }}
    .card-head {{
      display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;
      gap: 10px; margin-bottom: 12px;
    }}
    .card h2 {{ font-size: 1.04rem; font-weight: 600; }}
    .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
    @media (max-width: 960px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
    .tbl-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
    th, td {{ padding: 9px 10px; text-align: right; border-bottom: 1px solid var(--border); white-space: nowrap; }}
    th:first-child, td:first-child, th.l, td.l {{ text-align: left; }}
    th {{ color: var(--muted); font-weight: 600; font-size: 0.74rem; text-transform: uppercase; }}
    tbody tr:hover {{ background: rgba(255,255,255,0.025); }}
    .badge {{
      display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 600;
    }}
    .b-buy {{ background: rgba(16,185,129,0.16); color: var(--green); }}
    .b-sell {{ background: rgba(239,68,68,0.16); color: var(--red); }}
    .b-warn {{ background: rgba(245,158,11,0.16); color: var(--amber); }}
    .b-ml {{ background: rgba(59,130,246,0.18); color: #60a5fa; }}
    .b-mom {{ background: rgba(168,85,247,0.18); color: #c084fc; }}
    .b-muted {{ background: rgba(139,155,180,0.16); color: var(--muted); }}
    .empty {{ color: var(--muted); font-size: 0.88rem; padding: 14px 4px; }}
    .tabs {{ display: flex; gap: 6px; }}
    .tab {{
      background: var(--bg); color: var(--muted); border: 1px solid var(--border);
      border-radius: 7px; padding: 5px 10px; font-size: 0.78rem; cursor: pointer;
    }}
    .tab.active {{ background: #1e293b; color: var(--text); border-color: var(--blue); }}
    .search {{
      background: var(--bg); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 6px 10px; font-size: 0.84rem; width: 230px;
    }}
    .chart-box {{ position: relative; height: 280px; }}
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Nifty 500 Dual-Sleeve Desk (50% ML 22d + 50% Mom V4)</h1>
      <div class="sub" id="subline">Loading...</div>
    </div>
    <div class="pills">
      <div class="pill" id="regime-pill">Regime</div>
      <div class="pill" id="gate-pill">Gate</div>
    </div>
  </header>

  <section class="grid-kpi" id="kpi-grid"></section>

  <div class="two-col">
    <section class="card">
      <div class="card-head">
        <h2>What to BUY (Next Session Open)</h2>
        <span class="badge b-buy" id="buy-count">0</span>
      </div>
      <div class="tbl-wrap" id="buy-container"></div>
    </section>

    <section class="card">
      <div class="card-head">
        <h2>What to SELL / Exit Alerts</h2>
        <span class="badge b-sell" id="sell-count">0</span>
      </div>
      <div class="tbl-wrap" id="sell-container"></div>
    </section>
  </div>

  <section class="card">
    <div class="card-head">
      <h2>Live Open Positions (CMP, Hard Stop &amp; Target / V4 50 DMA Trail)</h2>
      <div class="tabs" id="live-tabs">
        <button class="tab active" data-filter="ALL">All</button>
        <button class="tab" data-filter="ML 22d">ML 22d</button>
        <button class="tab" data-filter="Mom V4">Mom V4</button>
      </div>
    </div>
    <div class="tbl-wrap" id="live-container"></div>
  </section>

  <section class="card">
    <div class="card-head">
      <h2>Portfolio Equity Curve (Combined &amp; Sleeves MTM NAV)</h2>
    </div>
    <div class="chart-box"><canvas id="eqChart"></canvas></div>
  </section>

  <section class="card">
    <div class="card-head">
      <h2>Previous Closed Trades</h2>
      <input class="search" id="trade-search" type="text" placeholder="Filter symbol, sleeve, or reason..." />
    </div>
    <div class="tbl-wrap" id="closed-container"></div>
  </section>

  <section class="card">
    <div class="card-head">
      <h2>Top 15 ML Watchlist (Latest Close)</h2>
    </div>
    <div class="tbl-wrap" id="watch-container"></div>
  </section>
</div>

<script>
const DATA = {data_json};
const inr = new Intl.NumberFormat('en-IN', {{ style: 'currency', currency: 'INR', maximumFractionDigits: 0 }});
const num2 = v => Number(v ?? 0).toFixed(2);
const pct = (v, sign=false) => {{
  const n = Number(v ?? 0) * 100;
  return (sign && n > 0 ? '+' : '') + n.toFixed(2) + '%';
}};
const cls = v => Number(v) > 0 ? 'pos' : (Number(v) < 0 ? 'neg' : '');
const slvBadge = s => `<span class="badge ${{s === 'ML 22d' ? 'b-ml' : 'b-mom'}}">${{s}}</span>`;

const S = DATA.summary;
const M = DATA.meta;

document.getElementById('subline').textContent =
  `Data as of ${{M.as_of_date}} • Updated ${{M.generated_at}}`;

const rPill = document.getElementById('regime-pill');
rPill.textContent = M.nifty_above_50 ? 'Nifty > 50 DMA: BULLISH' : 'Nifty < 50 DMA: DEFENSIVE';
rPill.className = `pill ${{M.nifty_above_50 ? 'pill-bull' : 'pill-bear'}}`;

document.getElementById('gate-pill').textContent =
  `ML 22d: p>=${{(M.gate.p_hit*100).toFixed(0)}}%, MAE>=${{(M.gate.pred_mae*100).toFixed(1)}}% | Mom V4: 10 Slots, ${{M.gate.sma50_exit_days}}d/-${{(M.gate.sma50_exit_buffer*100).toFixed(0)}}% 50DMA`;

const kpis = [
  {{ label: 'Combined NAV', val: inr.format(S.nav), meta: `Total: ${{pct(S.total_ret, true)}} (Start ${{inr.format(S.initial_capital)}})`, c: cls(S.total_ret) }},
  {{ label: 'Sleeve A: ML 22d', val: inr.format(S.nav_ml), meta: `${{pct(S.ml_ret, true)}} • ${{S.open_ml}}/${{S.ml_max_positions}} slots`, c: cls(S.ml_ret) }},
  {{ label: 'Sleeve B: Mom V4', val: inr.format(S.nav_mom), meta: `${{pct(S.mom_ret, true)}} • ${{S.open_mom}}/${{S.mom_max_positions}} slots`, c: cls(S.mom_ret) }},
  {{ label: 'Unrealized P&L', val: inr.format(S.unrealized_pnl), meta: `${{S.open_slots}}/${{S.max_positions}} total open`, c: cls(S.unrealized_pnl) }},
  {{ label: 'Realized P&L', val: inr.format(S.realized_pnl), meta: `${{S.closed_trades}} closed • WR ${{(S.win_rate*100).toFixed(1)}}% • PF ${{S.profit_factor.toFixed(2)}}`, c: cls(S.realized_pnl) }},
  {{ label: 'Invested / Cash', val: inr.format(S.invested), meta: `Util ${{(S.utilization*100).toFixed(1)}}% • Cash ${{inr.format(S.cash)}}`, c: '' }},
];
document.getElementById('kpi-grid').innerHTML = kpis.map(k => `
  <div class="kpi">
    <div class="label">${{k.label}}</div>
    <div class="val ${{k.c}}">${{k.val}}</div>
    <div class="meta">${{k.meta}}</div>
  </div>
`).join('');

document.getElementById('buy-count').textContent = `${{DATA.pending_buys.length}} BUY`;
if (!DATA.pending_buys.length) {{
  document.getElementById('buy-container').innerHTML =
    '<div class="empty">No BUY orders queued for next morning. Park free cash in liquid ETF.</div>';
}} else {{
  document.getElementById('buy-container').innerHTML = `
    <table>
      <thead><tr><th class="l">Sleeve</th><th class="l">Symbol</th><th>Qty</th><th>CMP (₹)</th><th>Target / Trail</th><th>Stop (-8%)</th><th>Alloc</th><th class="l">Signal</th></tr></thead>
      <tbody>
        ${{DATA.pending_buys.map(b => `
          <tr>
            <td class="l">${{slvBadge(b.sleeve || 'ML 22d')}}</td>
            <td class="l"><strong>${{b.symbol}}</strong><br><span class="sub">${{b.sector}}</span></td>
            <td>${{b.est_qty}}</td>
            <td>${{num2(b.ref_close)}}</td>
            <td class="pos">${{b.target_ref != null ? num2(b.target_ref) : '2d/-2% 50 DMA'}}</td>
            <td class="neg">${{num2(b.stop_ref)}}</td>
            <td>${{inr.format(b.alloc_cash)}}</td>
            <td class="l">${{b.score_label || ''}}</td>
          </tr>`).join('')}}
      </tbody>
    </table>`;
}}

document.getElementById('sell-count').textContent = `${{DATA.sell_alerts.length}} ALERTS`;
if (!DATA.sell_alerts.length) {{
  document.getElementById('sell-container').innerHTML =
    '<div class="empty">No immediate sell alerts. Maintain active -8% GTT Stops &amp; +20% Targets below.</div>';
}} else {{
  document.getElementById('sell-container').innerHTML = `
    <table>
      <thead><tr><th class="l">Sleeve</th><th class="l">Symbol</th><th class="l">Status</th><th>Qty</th><th>CMP (₹)</th><th class="l">Action Note</th></tr></thead>
      <tbody>
        ${{DATA.sell_alerts.map(a => {{
          const t = String(a.type || '');
          const bCls = t.includes('TARGET') ? 'b-buy' : ((t.includes('SELL') || t.includes('STOP')) ? 'b-sell' : 'b-warn');
          return `
            <tr>
              <td class="l">${{slvBadge(a.sleeve || 'ML 22d')}}</td>
              <td class="l"><strong>${{a.symbol}}</strong></td>
              <td class="l"><span class="badge ${{bCls}}">${{t}}</span></td>
              <td>${{a.qty}}</td>
              <td>${{num2(a.cmp)}}</td>
              <td class="l">${{a.note}}</td>
            </tr>`;
        }}).join('')}}
      </tbody>
    </table>`;
}}

let activeSleeve = 'ALL';
function renderLive() {{
  const rows = DATA.live_positions.filter(p => activeSleeve === 'ALL' || p.sleeve === activeSleeve);
  if (!rows.length) {{
    document.getElementById('live-container').innerHTML = '<div class="empty">No open positions in this view.</div>';
    return;
  }}
  document.getElementById('live-container').innerHTML = `
    <table>
      <thead>
        <tr>
          <th class="l">Sleeve</th><th class="l">Symbol</th><th>Entry Date</th><th>Days</th><th>Qty</th>
          <th>Entry (₹)</th><th>CMP (₹)</th><th>P&amp;L (₹)</th><th>P&amp;L %</th><th>Hard Stop (₹)</th><th>Target / V4 50 DMA</th>
        </tr>
      </thead>
      <tbody>
        ${{rows.map(p => {{
          const daysTxt = p.horizon ? `${{p.days_held}}/${{p.horizon}}` : `${{p.days_held}}d`;
          let trailCell = '—';
          if (p.target_px != null) {{
            trailCell = `<span class="pos">Tgt ${{num2(p.target_px)}}</span> <span class="sub">(+${{(p.to_target_pct*100).toFixed(1)}}%)</span>`;
          }} else if (p.last_sma50 != null) {{
            const dist = (p.to_sma50_pct * 100).toFixed(1);
            if (p.exit_next_open) {{
              trailCell = `<span class="badge b-sell">EXIT &lt; 50D (${{num2(p.last_sma50)}})</span>`;
            }} else if ((p.below_sma50_streak || 0) >= 1) {{
              trailCell = `<span class="badge b-warn">DAY 1 &lt; 50D (${{num2(p.last_sma50)}})</span>`;
            }} else {{
              trailCell = `50D ${{num2(p.last_sma50)}} <span class="sub">(${{dist >= 0 ? '+' : ''}}${{dist}}%)</span>`;
            }}
          }}
          return `
            <tr>
              <td class="l">${{slvBadge(p.sleeve)}}</td>
              <td class="l"><strong>${{p.symbol}}</strong><br><span class="sub">${{p.sector}}</span></td>
              <td>${{p.entry_date}}</td>
              <td>${{daysTxt}}</td>
              <td>${{p.qty}}</td>
              <td>${{num2(p.entry_px)}}</td>
              <td><strong>${{num2(p.cmp)}}</strong></td>
              <td class="${{cls(p.unrealized_pnl)}}">${{inr.format(p.unrealized_pnl)}}</td>
              <td class="${{cls(p.unrealized_ret)}}">${{pct(p.unrealized_ret, true)}}</td>
              <td class="neg">${{num2(p.stop_px)}} <span class="sub">(-${{(p.to_stop_pct*100).toFixed(1)}}%)</span></td>
              <td>${{trailCell}}</td>
            </tr>`;
        }}).join('')}}
      </tbody>
    </table>`;
}}
renderLive();
document.querySelectorAll('#live-tabs .tab').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('#live-tabs .tab').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    activeSleeve = btn.dataset.filter;
    renderLive();
  }});
}});

const datasets = [
  {{
    label: 'Combined NAV (₹)',
    data: DATA.equity_curve.map(r => r.nav),
    borderColor: '#10b981',
    backgroundColor: 'rgba(16,185,129,0.10)',
    borderWidth: 2.2,
    pointRadius: DATA.equity_curve.length < 20 ? 3 : 0,
    fill: true,
    tension: 0.15
  }}
];
if (DATA.equity_curve.length && DATA.equity_curve[0].nav_ml != null) {{
  datasets.push({{
    label: 'Sleeve A: ML 22d (₹)',
    data: DATA.equity_curve.map(r => r.nav_ml),
    borderColor: '#3b82f6',
    borderDash: [5, 4],
    borderWidth: 1.6,
    pointRadius: 0,
    fill: false,
    tension: 0.15
  }});
  datasets.push({{
    label: 'Sleeve B: Mom V4 (₹)',
    data: DATA.equity_curve.map(r => r.nav_mom),
    borderColor: '#a855f7',
    borderDash: [5, 4],
    borderWidth: 1.6,
    pointRadius: 0,
    fill: false,
    tension: 0.15
  }});
}}
new Chart(document.getElementById('eqChart'), {{
  type: 'line',
  data: {{
    labels: DATA.equity_curve.map(r => r.date),
    datasets
  }},
  options: {{
    responsive: true,
    maintainAspectRatio: false,
    plugins: {{
      legend: {{ labels: {{ color: '#cbd5e1', boxWidth: 14 }} }}
    }},
    scales: {{
      x: {{ ticks: {{ color: '#8b9bb4', maxTicksLimit: 10 }}, grid: {{ color: 'rgba(255,255,255,0.04)' }} }},
      y: {{ ticks: {{ color: '#8b9bb4', callback: v => inr.format(v) }}, grid: {{ color: 'rgba(255,255,255,0.06)' }} }}
    }}
  }}
}});

function renderClosed(filter='') {{
  const q = filter.trim().toLowerCase();
  const rows = DATA.closed_trades.filter(t =>
    !q ||
    String(t.symbol).toLowerCase().includes(q) ||
    String(t.sleeve || '').toLowerCase().includes(q) ||
    String(t.exit_reason || '').toLowerCase().includes(q)
  );
  if (!rows.length) {{
    document.getElementById('closed-container').innerHTML = '<div class="empty">No closed trades recorded yet.</div>';
    return;
  }}
  document.getElementById('closed-container').innerHTML = `
    <table>
      <thead>
        <tr>
          <th class="l">Sleeve</th><th class="l">Symbol</th><th>Entry Date</th><th>Exit Date</th><th>Days</th>
          <th>Qty</th><th>Entry (₹)</th><th>Exit (₹)</th><th class="l">Reason</th><th>Net Ret</th><th>Net P&amp;L (₹)</th>
        </tr>
      </thead>
      <tbody>
        ${{rows.map(t => {{
          const rsn = String(t.exit_reason || '').toUpperCase();
          const bCls = rsn.includes('TARGET') ? 'b-buy' : (rsn.includes('STOP') ? 'b-sell' : (rsn.includes('SMA50') ? 'b-mom' : 'b-muted'));
          return `
            <tr>
              <td class="l">${{slvBadge(t.sleeve || 'ML 22d')}}</td>
              <td class="l"><strong>${{t.symbol}}</strong></td>
              <td>${{t.entry_date}}</td>
              <td>${{t.exit_date}}</td>
              <td>${{t.days_held}}</td>
              <td>${{t.qty}}</td>
              <td>${{num2(t.entry_px)}}</td>
              <td>${{num2(t.exit_px)}}</td>
              <td class="l"><span class="badge ${{bCls}}">${{rsn}}</span></td>
              <td class="${{cls(t.net_ret)}}">${{pct(t.net_ret, true)}}</td>
              <td class="${{cls(t.net_pnl)}}">${{inr.format(t.net_pnl)}}</td>
            </tr>`;
        }}).join('')}}
      </tbody>
    </table>`;
}}
renderClosed();
document.getElementById('trade-search').addEventListener('input', e => renderClosed(e.target.value));

if (!DATA.watchlist.length) {{
  document.getElementById('watch-container').innerHTML = '<div class="empty">No latest_signals.csv found.</div>';
}} else {{
  document.getElementById('watch-container').innerHTML = `
    <table>
      <thead>
        <tr><th>Rank</th><th class="l">Symbol</th><th class="l">Action</th><th>CMP (₹)</th><th>p_hit</th><th>Pred MAE</th><th>Net EV</th><th>20d TO (₹ Cr)</th></tr>
      </thead>
      <tbody>
        ${{DATA.watchlist.map(w => `
          <tr>
            <td>${{w.cs_rank}}</td>
            <td class="l"><strong>${{w.symbol}}</strong></td>
            <td class="l"><span class="badge ${{w.action === 'BUY_NEXT_OPEN' ? 'b-buy' : 'b-muted'}}">${{w.action}}</span></td>
            <td>${{num2(w.ref_close)}}</td>
            <td>${{pct(w.p_hit)}}</td>
            <td class="${{Number(w.pred_mae) < M.gate.pred_mae ? 'neg' : ''}}">${{pct(w.pred_mae)}}</td>
            <td class="${{cls(w.ev_score)}}">${{pct(w.ev_score, true)}}</td>
            <td>${{w.med_to_20_cr != null && !isNaN(w.med_to_20_cr) ? Number(w.med_to_20_cr).toFixed(1) : '—'}}</td>
          </tr>`).join('')}}
      </tbody>
    </table>`;
}}
</script>
</body>
</html>
"""


def main() -> None:
    t0 = time.time()
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    OUT_HTML.write_text(render_html(payload), encoding="utf-8")
    print(f"Done in {time.time() - t0:.2f}s! Generated {OUT_HTML} (as of {payload['meta']['as_of_date']})", flush=True)


if __name__ == "__main__":
    main()
