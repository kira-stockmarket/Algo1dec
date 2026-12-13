"""
Step 5 (Shadow) — Build Shadow V4 Paper-Trading Dashboard (Side-by-Side With Live Baseline)

ISOLATION GUARANTEE:
  - Reads `artifacts/shadow_v4/` and (optionally, READ-ONLY) existing live baseline
    artifacts if present.
  - Writes ONLY `artifacts/shadow_v4/shadow_dashboard.html`.
  - Never modifies live tracker state, live trades, or the existing live dashboard.
"""

from __future__ import annotations

import argparse
import html
import json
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


def format_inr(val: float) -> str:
    return f"₹{val:,.2f}"


def build_stage_badge(sleeve: str, stage: int) -> str:
    if sleeve == "ML 22d":
        return '<span class="pill ml">ML 22d (-8% / +20% / 22d)</span>'
    if stage == 2:
        return '<span class="pill s2">Stage 2 • 50d Low Trail</span>'
    if stage == 1:
        return '<span class="pill s1">Stage 1 • 25d Low Trail</span>'
    return '<span class="pill s0">Stage 0 • 50 DMA + SF45</span>'


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Shadow V4 Paper-Trading HTML Dashboard.")
    parser.add_argument("--shadow-dir", default=str(SHADOW_DIR))
    parser.add_argument("--out", default=None, help="Output HTML path (default <shadow-dir>/shadow_dashboard.html)")
    args = parser.parse_args()

    shadow_dir = Path(args.shadow_dir)
    out_path = Path(args.out) if args.out else (shadow_dir / "shadow_dashboard.html")

    state_path = shadow_dir / "shadow_state.json"
    if not state_path.exists():
        raise FileNotFoundError(f"Missing {state_path}. Run scripts/step4b_shadow_v4_tracker.py first.")

    state = json.loads(state_path.read_text(encoding="utf-8"))
    actions_path = shadow_dir / "shadow_daily_actions.json"
    actions = json.loads(actions_path.read_text(encoding="utf-8")) if actions_path.exists() else {}

    eq_df = safe_read_csv(shadow_dir / "shadow_equity_curve.csv")
    open_df = safe_read_csv(shadow_dir / "shadow_open_positions.csv")
    trades_df = safe_read_csv(shadow_dir / "shadow_trades.csv")

    init_cap = float(state.get("initial_capital", 500_000.0))
    latest_nav = float(eq_df["nav"].iloc[-1]) if not eq_df.empty else init_cap
    latest_ml = float(eq_df["nav_ml"].iloc[-1]) if not eq_df.empty else init_cap / 2.0
    latest_mom = float(eq_df["nav_mom"].iloc[-1]) if not eq_df.empty else init_cap / 2.0
    latest_util = float(eq_df["utilization_pct"].iloc[-1]) if not eq_df.empty else 0.0
    as_of = str(state.get("last_processed_date") or "N/A")
    tot_ret_pct = ((latest_nav / init_cap) - 1.0) * 100.0 if init_cap > 0 else 0.0

    max_dd = 0.0
    if not eq_df.empty and len(eq_df) > 1:
        nav_s = eq_df["nav"].astype(float)
        max_dd = float((nav_s / nav_s.cummax() - 1.0).min() * 100.0)

    # Optional Read-Only Live Baseline Reference
    live_note = "Live baseline untouched (no live equity CSV auto-detected)."
    for lp in LIVE_EQUITY_CANDIDATES:
        ldf = safe_read_csv(lp)
        if not ldf.empty and "nav" in ldf.columns:
            l_nav = float(ldf["nav"].iloc[-1])
            l_dt = str(ldf["date"].iloc[-1]) if "date" in ldf.columns else "N/A"
            live_note = f"Live Baseline (Read-Only, Untouched): {format_inr(l_nav)} as of {html.escape(l_dt)} ({lp.name})"
            break

    open_rows_html = []
    if not open_df.empty:
        for r in open_df.itertuples(index=False):
            qty = int(r.qty)
            epx = float(r.entry_px)
            lpx = float(r.last_close)
            bc = float(r.buy_cost)
            mkt_val = qty * lpx
            unreal = (lpx - epx) * qty - bc
            ret_p = (unreal / (qty * epx + bc)) * 100.0 if (qty * epx + bc) > 0 else 0.0
            stg = int(getattr(r, "cushion_stage", 0))
            slv = str(r.sleeve)
            slv_nav = latest_ml if slv == "ML 22d" else latest_mom
            wt_pct = (mkt_val / slv_nav * 100.0) if slv_nav > 0 else 0.0

            if slv == "ML 22d":
                active_lvl = f"SL ₹{float(r.stop_px):,.2f} / Tgt ₹{float(r.target_px):,.2f}"
            elif stg == 2 and pd.notna(getattr(r, "last_low50", None)):
                active_lvl = f"Low50 ₹{float(r.last_low50):,.2f}"
            elif stg == 1 and pd.notna(getattr(r, "last_low25", None)):
                active_lvl = f"Low25 ₹{float(r.last_low25):,.2f}"
            else:
                s50 = getattr(r, "last_sma50", None)
                active_lvl = f"SL ₹{float(r.stop_px):,.2f} | 50D ₹{float(s50):,.2f}" if pd.notna(s50) else f"SL ₹{float(r.stop_px):,.2f}"

            cls_pnl = "pos" if unreal >= 0 else "neg"
            cap_flag = ' <span class="pill cap">TRIM</span>' if int(getattr(r, "pending_trim_qty", 0)) > 0 else ""
            exit_flag = ' <span class="pill exit">EXIT OPEN</span>' if bool(getattr(r, "exit_next_open", False)) else ""
            open_rows_html.append(
                f"<tr>"
                f"<td><strong>{html.escape(str(r.symbol))}</strong>{exit_flag}{cap_flag}</td>"
                f"<td>{build_stage_badge(slv, stg)}</td>"
                f"<td>{html.escape(str(r.entry_date))}</td>"
                f"<td>{int(r.days_held)}</td>"
                f"<td>{qty}</td>"
                f"<td>₹{epx:,.2f}</td>"
                f"<td>₹{lpx:,.2f}</td>"
                f"<td>{active_lvl}</td>"
                f"<td>{wt_pct:.1f}%</td>"
                f"<td class='{cls_pnl}'>{ret_p:+.2f}% ({format_inr(unreal)})</td>"
                f"</tr>"
            )
    else:
        open_rows_html.append('<tr><td colspan="10" style="text-align:center;color:#94a3b8;">No open shadow positions yet.</td></tr>')

    sells = actions.get("pending_sells_next_open", [])
    trims = actions.get("pending_cap_trims_next_open", [])
    buys = actions.get("pending_buys_next_open", [])

    action_items = []
    for s in sells:
        action_items.append(f"<li class='neg'><strong>SELL OPEN:</strong> {html.escape(s['symbol'])} ({html.escape(s['sleeve'])}) — {s['qty']} sh | Reason: <code>{html.escape(str(s['reason']))}</code></li>")
    for t in trims:
        action_items.append(f"<li class='warn'><strong>CAP TRIM OPEN:</strong> {html.escape(t['symbol'])} ({html.escape(t['sleeve'])}) — Trim {t['trim_qty']} sh (keep {t['keep_qty']}) | 20% sleeve cap</li>")
    for b in buys:
        action_items.append(f"<li class='pos'><strong>BUY OPEN:</strong> {html.escape(b['symbol'])} ({html.escape(b['sleeve'])}) — Est {b['est_qty']} sh (~{format_inr(float(b['alloc_cash']))}) | Score: {b.get('score')}</li>")
    if not action_items:
        action_items.append("<li style='color:#94a3b8;'>No pending orders queued for next Open.</li>")

    closed_rows_html = []
    if not trades_df.empty:
        for r in trades_df.tail(25).iloc[::-1].itertuples(index=False):
            pnl = float(r.net_pnl)
            cls_pnl = "pos" if pnl >= 0 else "neg"
            closed_rows_html.append(
                f"<tr>"
                f"<td>{html.escape(str(r.exit_date))}</td>"
                f"<td><strong>{html.escape(str(r.symbol))}</strong></td>"
                f"<td>{html.escape(str(r.sleeve))}</td>"
                f"<td>Stage {int(getattr(r, 'cushion_stage', 0))}</td>"
                f"<td><code>{html.escape(str(r.exit_reason))}</code></td>"
                f"<td>{int(r.days_held)}d</td>"
                f"<td class='{cls_pnl}'>{float(r.net_ret_pct):+.2f}% ({format_inr(pnl)})</td>"
                f"</tr>"
            )
    else:
        closed_rows_html.append('<tr><td colspan="7" style="text-align:center;color:#94a3b8;">No closed shadow trades yet.</td></tr>')

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Shadow V4 Paper Dashboard — 2Stg_20D25_50D50_Cap20</title>
  <style>
    :root {{ --bg:#080c14; --card:#101826; --border:#1f2a3d; --text:#f1f5f9; --muted:#94a3b8; --green:#00e676; --red:#f87171; --blue:#38bdf8; --amber:#fbbf24; --purple:#c084fc; }}
    * {{ box-sizing:border-box; margin:0; padding:0; }}
    body {{ background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; padding:24px 18px 48px; line-height:1.5; }}
    .wrap {{ max-width:1220px; margin:0 auto; }}
    .banner {{ background:rgba(56,189,248,0.10); border:1px solid rgba(56,189,248,0.35); border-radius:10px; padding:12px 16px; margin-bottom:18px; font-size:0.88rem; color:#bae6fd; }}
    .head {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-end; gap:12px; margin-bottom:20px; }}
    h1 {{ font-size:1.6rem; }}
    .sub {{ color:var(--muted); font-size:0.9rem; }}
    .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin-bottom:22px; }}
    .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:15px; }}
    .kpi .lbl {{ font-size:0.75rem; text-transform:uppercase; letter-spacing:0.05em; color:var(--muted); margin-bottom:4px; }}
    .kpi .val {{ font-size:1.35rem; font-weight:700; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; margin-bottom:20px; overflow-x:auto; }}
    .card h2 {{ font-size:1.05rem; margin-bottom:12px; color:#e2e8f0; }}
    ul.actions {{ list-style:none; display:flex; flex-direction:column; gap:8px; font-size:0.9rem; }}
    table {{ width:100%; border-collapse:collapse; font-size:0.86rem; }}
    th, td {{ padding:9px 10px; border-bottom:1px solid rgba(148,163,184,0.12); text-align:left; white-space:nowrap; }}
    th {{ color:var(--muted); font-size:0.76rem; text-transform:uppercase; }}
    .pos {{ color:var(--green); font-weight:600; }}
    .neg {{ color:var(--red); font-weight:600; }}
    .warn {{ color:var(--amber); font-weight:600; }}
    .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:0.74rem; font-weight:600; }}
    .pill.ml {{ background:rgba(56,189,248,0.16); color:var(--blue); }}
    .pill.s0 {{ background:rgba(251,191,36,0.16); color:var(--amber); }}
    .pill.s1 {{ background:rgba(56,189,248,0.16); color:var(--blue); }}
    .pill.s2 {{ background:rgba(0,230,118,0.16); color:var(--green); }}
    .pill.cap {{ background:rgba(192,132,252,0.18); color:var(--purple); margin-left:4px; }}
    .pill.exit {{ background:rgba(248,113,113,0.18); color:var(--red); margin-left:4px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="banner">
      <strong>SHADOW PAPER-TRADING MODE (ISOLATED):</strong> Running finalized <code>2Stg_20D25_50D50_Cap20</code> in <code>artifacts/shadow_v4/</code>. {live_note}
    </div>

    <div class="head">
      <div>
        <h1>Shadow V4 Paper Portfolio Dashboard</h1>
        <div class="sub">As of {html.escape(as_of)} &bull; 50% ML 22d (6 slots) + 50% Mom V4 (10 slots, 20% sleeve cap) &bull; Not SEBI-registered / Personal Research Log</div>
      </div>
    </div>

    <div class="kpis">
      <div class="kpi"><div class="lbl">Shadow NAV</div><div class="val pos">{format_inr(latest_nav)}</div><div class="sub">{tot_ret_pct:+.2f}% since start</div></div>
      <div class="kpi"><div class="lbl">ML 22d Sleeve</div><div class="val" style="color:var(--blue)">{format_inr(latest_ml)}</div><div class="sub">Cash: {format_inr(float(state.get('cash_ml', 0)))}</div></div>
      <div class="kpi"><div class="lbl">Mom V4 Sleeve</div><div class="val pos">{format_inr(latest_mom)}</div><div class="sub">Cash: {format_inr(float(state.get('cash_mom', 0)))}</div></div>
      <div class="kpi"><div class="lbl">Daily Max Drawdown</div><div class="val neg">{max_dd:.2f}%</div><div class="sub">Utilization: {latest_util:.1f}%</div></div>
      <div class="kpi"><div class="lbl">Open / Closed</div><div class="val">{len(open_df)} / {len(trades_df)}</div><div class="sub">Cash Yield: {format_inr(float(state.get('cash_yield_earned', 0)))}</div></div>
    </div>

    <div class="card">
      <h2>Next-Morning 9:15 AM Shadow Action Queue</h2>
      <ul class="actions">{''.join(action_items)}</ul>
    </div>

    <div class="card">
      <h2>Open Shadow Positions ({len(open_df)})</h2>
      <table>
        <thead>
          <tr><th>Symbol</th><th>Sleeve &amp; Stage</th><th>Entry</th><th>Days</th><th>Qty</th><th>Entry Px</th><th>Last Close</th><th>Active Stop / Trail</th><th>Sleeve Wt</th><th>Unrealised P&amp;L</th></tr>
        </thead>
        <tbody>{''.join(open_rows_html)}</tbody>
      </table>
    </div>

    <div class="card">
      <h2>Recent Closed Shadow Trades &amp; Cap Trims (Last 25)</h2>
      <table>
        <thead>
          <tr><th>Exit Date</th><th>Symbol</th><th>Sleeve</th><th>Stage</th><th>Reason</th><th>Hold</th><th>Net P&amp;L</th></tr>
        </thead>
        <tbody>{''.join(closed_rows_html)}</tbody>
      </table>
    </div>
  </div>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"Shadow dashboard written to {out_path} ({len(html_doc)} bytes)")


if __name__ == "__main__":
    main()
