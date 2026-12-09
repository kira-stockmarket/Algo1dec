import html
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

POSITIONS_FILE = Path("positions.json")
STEP3_CONFIG = Path("artifacts/step3_config.json")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
SIGNALS_PARQUET = Path("data/signals/daily_signals.parquet")
RAW_STOCKS_DIR = Path("data/raw/stocks")


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def send_telegram(text: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set. Printing message:\n")
        print(text)
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps(
        {
            "chat_id": chat_id,
            "text": text[:4096],
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        if not res.get("ok"):
            raise RuntimeError(f"Telegram API error: {res}")
    print("Telegram alert sent successfully.")


def load_config() -> dict:
    if STEP3_CONFIG.exists():
        return json.loads(STEP3_CONFIG.read_text())
    return {
        "selected_threshold": 0.22,
        "max_mae_limit": -0.095,
        "min_turnover_cr": 5.0,
        "max_positions": 6,
        "max_per_sector": 2,
        "horizon_sessions": 22,
        "target_pct": 0.20,
        "stop_pct": 0.08,
    }


def load_positions() -> dict:
    if POSITIONS_FILE.exists():
        return json.loads(POSITIONS_FILE.read_text())
    return {"total_capital": 500000, "ml_22d": [], "mom_v4": []}


def load_stock_df(sym: str) -> pd.DataFrame | None:
    p = RAW_STOCKS_DIR / f"{sym}.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    cols_lower = {c.lower(): c for c in df.columns}
    if any(k not in cols_lower for k in ["date", "high", "close"]):
        return None
    rename_map = {cols_lower[k]: k for k in ["date", "high", "close"]}
    if "low" in cols_lower:
        rename_map[cols_lower["low"]] = "low"
    if "volume" in cols_lower:
        rename_map[cols_lower["volume"]] = "volume"
    df = df[list(rename_map.keys())].rename(columns=rename_map)
    return normalize_dates(df).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


def check_exits(
    positions: dict,
    market_dates: list[pd.Timestamp],
    stop_pct: float,
    target_pct: float,
    horizon_sessions: int,
) -> tuple[list[str], list[str]]:
    exits: list[str] = []
    warnings: list[str] = []

    # 1. ML 22d Holdings
    for pos in positions.get("ml_22d", []):
        sym = pos["symbol"]
        entry_dt = pd.Timestamp(pos["entry_date"]).normalize()
        entry_px = float(pos["entry_price"])
        df = load_stock_df(sym)
        if df is None or df.empty:
            warnings.append(f"• <b>{html.escape(sym)}</b> (ML 22d): OHLCV file missing")
            continue

        last_close = float(df["close"].iloc[-1])
        ret_pct = (last_close / entry_px - 1.0) * 100.0
        sessions_held = sum(1 for d in market_dates if d > entry_dt)

        if last_close <= entry_px * (1.0 - stop_pct):
            exits.append(f"🔴 <b>{html.escape(sym)}</b> (ML 22d) — <b>STOP HIT</b> ({ret_pct:+.1f}%, Close ₹{last_close:,.2f})")
        elif last_close >= entry_px * (1.0 + target_pct):
            exits.append(f"🟢 <b>{html.escape(sym)}</b> (ML 22d) — <b>TARGET HIT</b> ({ret_pct:+.1f}%, Close ₹{last_close:,.2f})")
        elif sessions_held >= horizon_sessions:
            exits.append(f"🟠 <b>{html.escape(sym)}</b> (ML 22d) — <b>DAY {sessions_held} TIME EXIT</b> ({ret_pct:+.1f}%, Close ₹{last_close:,.2f})")
        elif sessions_held >= horizon_sessions - 2:
            warnings.append(f"⏳ <b>{html.escape(sym)}</b> (ML 22d) — Day {sessions_held}/{horizon_sessions} ({ret_pct:+.1f}%)")

    # 2. Mom V4 Holdings
    for pos in positions.get("mom_v4", []):
        sym = pos["symbol"]
        entry_px = float(pos["entry_price"])
        df = load_stock_df(sym)
        if df is None or len(df) < 51:
            warnings.append(f"• <b>{html.escape(sym)}</b> (Mom V4): Insufficient OHLCV data")
            continue

        close = df["close"].astype(float)
        sma50 = close.rolling(50, min_periods=50).mean()
        c_now, c_prev = float(close.iloc[-1]), float(close.iloc[-2])
        s_now, s_prev = float(sma50.iloc[-1]), float(sma50.iloc[-2])
        ret_pct = (c_now / entry_px - 1.0) * 100.0

        below_2d = (c_now < s_now) and (c_prev < s_prev)
        deep_below = c_now < (0.98 * s_now)

        if c_now <= entry_px * (1.0 - stop_pct):
            exits.append(f"🔴 <b>{html.escape(sym)}</b> (Mom V4) — <b>STOP HIT</b> ({ret_pct:+.1f}%, Close ₹{c_now:,.2f})")
        elif below_2d or deep_below:
            reason = "2d below 50 DMA" if below_2d else "&gt;2% below 50 DMA"
            exits.append(f"🟠 <b>{html.escape(sym)}</b> (Mom V4) — <b>50 DMA EXIT</b> ({reason}, {ret_pct:+.1f}%, Close ₹{c_now:,.2f} vs 50DMA ₹{s_now:,.2f})")
        elif c_now < s_now:
            warnings.append(f"⚠️ <b>{html.escape(sym)}</b> (Mom V4) — 1st close below 50 DMA (₹{c_now:,.2f} vs ₹{s_now:,.2f})")

    return exits, warnings


def scan_mom_v4(
    sector_map: dict[str, str],
    held_syms: set[str],
    sector_counts: dict[str, int],
    max_per_sector: int,
    limit: int,
) -> list[dict]:
    if limit <= 0 or not RAW_STOCKS_DIR.exists():
        return []
    rows = []
    for p in sorted(RAW_STOCKS_DIR.glob("*.parquet")):
        sym = p.stem
        if sym in held_syms:
            continue
        df = load_stock_df(sym)
        if df is None or len(df) < 252:
            continue

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        sma50 = close.rolling(50, min_periods=50).mean().iloc[-1]
        sma200 = close.rolling(200, min_periods=200).mean().iloc[-1]
        high252 = high.rolling(252, min_periods=200).max().iloc[-1]
        ret_63d = close.pct_change(63).iloc[-1]
        ret_126d = close.pct_change(126).iloc[-1]
        vol_6m = close.pct_change().rolling(126, min_periods=100).std().iloc[-1] * np.sqrt(252.0)

        if "volume" in df.columns:
            med_to_cr = (close * df["volume"].astype(float)).rolling(20, min_periods=10).median().iloc[-1] / 1e7
        else:
            med_to_cr = 10.0

        c_last = float(close.iloc[-1])
        if not np.isfinite(vol_6m) or not np.isfinite(ret_126d) or not np.isfinite(sma50) or not np.isfinite(sma200):
            continue

        if med_to_cr >= 10.0 and c_last > sma50 and c_last > sma200 and c_last >= 0.80 * high252 and ret_126d > 0.0:
            score = (0.5 * ret_126d + 0.5 * ret_63d) / (vol_6m + 0.05)
            rows.append(
                {
                    "symbol": sym,
                    "sector": sector_map.get(sym, "Unknown"),
                    "close": c_last,
                    "score": float(score),
                }
            )

    rows.sort(key=lambda x: x["score"], reverse=True)
    picks = []
    local_sec = dict(sector_counts)
    for r in rows:
        sec = r["sector"]
        if local_sec.get(sec, 0) >= max_per_sector:
            continue
        picks.append(r)
        local_sec[sec] = local_sec.get(sec, 0) + 1
        if len(picks) >= limit:
            break
    return picks


def main() -> None:
    cfg = load_config()
    positions = load_positions()

    total_cap = float(positions.get("total_capital", 500000))
    ml_max_slots = int(cfg.get("max_positions", 6))
    mom_max_slots = 10
    max_per_sector = int(cfg.get("max_per_sector", 2))
    stop_pct = float(cfg.get("stop_pct", 0.08))
    target_pct = float(cfg.get("target_pct", 0.20))
    horizon = int(cfg.get("horizon_sessions", 22))

    bench = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench["sma50"] = bench["close"].rolling(50, min_periods=50).mean()
    market_dates = [pd.Timestamp(d) for d in bench["date"]]
    last_b = bench.iloc[-1]
    latest_dt = pd.Timestamp(last_b["date"])
    nifty_ok = bool(last_b["close"] > last_b["sma50"])

    # 1. Check Mandatory Exits
    exits, warnings = check_exits(positions, market_dates, stop_pct, target_pct, horizon)

    # 2. Load ML Signals & Sector Map
    signals = normalize_dates(pd.read_parquet(SIGNALS_PARQUET)) if SIGNALS_PARQUET.exists() else pd.DataFrame()
    sector_map = (
        signals.drop_duplicates("symbol", keep="last").set_index("symbol")["sector"].to_dict()
        if not signals.empty and "sector" in signals.columns
        else {}
    )

    ml_held = positions.get("ml_22d", [])
    mom_held = positions.get("mom_v4", [])
    ml_held_syms = {p["symbol"] for p in ml_held}
    mom_held_syms = {p["symbol"] for p in mom_held}

    ml_sec_counts: dict[str, int] = {}
    for s in ml_held_syms:
        sec = sector_map.get(s, "Unknown")
        ml_sec_counts[sec] = ml_sec_counts.get(sec, 0) + 1

    mom_sec_counts: dict[str, int] = {}
    for s in mom_held_syms:
        sec = sector_map.get(s, "Unknown")
        mom_sec_counts[sec] = mom_sec_counts.get(sec, 0) + 1

    ml_open_slots = max(0, ml_max_slots - len(ml_held))
    mom_open_slots = max(0, mom_max_slots - len(mom_held))

    # 3. Scan ML 22d Buys
    ml_buys = []
    if ml_open_slots > 0 and not signals.empty:
        last_sig_dt = signals["date"].max()
        day_sig = signals[signals["date"] == last_sig_dt]
        passed = day_sig[
            (day_sig["p_hit"] >= float(cfg.get("selected_threshold", 0.22)))
            & (day_sig["ev_score"] > 0.0)
            & (day_sig["pred_mae"] >= float(cfg.get("max_mae_limit", -0.095)))
            & (day_sig["med_to_20_cr"].fillna(0.0) >= float(cfg.get("min_turnover_cr", 5.0)))
        ].sort_values("ev_score", ascending=False)

        local_sec = dict(ml_sec_counts)
        for r in passed.itertuples(index=False):
            if r.symbol in ml_held_syms:
                continue
            sec = sector_map.get(r.symbol, "Unknown")
            if local_sec.get(sec, 0) >= max_per_sector:
                continue
            df_s = load_stock_df(r.symbol)
            px = float(df_s["close"].iloc[-1]) if df_s is not None and not df_s.empty else 0.0
            ml_buys.append({"symbol": r.symbol, "close": px, "ev": float(r.ev_score), "p_hit": float(r.p_hit)})
            local_sec[sec] = local_sec.get(sec, 0) + 1
            if len(ml_buys) >= ml_open_slots:
                break

    # 4. Scan Mom V4 Buys
    mom_buys = (
        scan_mom_v4(sector_map, mom_held_syms, mom_sec_counts, max_per_sector, mom_open_slots)
        if (nifty_ok and mom_open_slots > 0)
        else []
    )

    # 5. Build Concise Telegram Message
    ml_slot_cash = (total_cap * 0.50) / ml_max_slots
    mom_slot_cash = (total_cap * 0.50) / mom_max_slots

    lines = [
        f"<b>📈 V4 Dual-Sleeve EOD Brief — {latest_dt.strftime('%d %b %Y')}</b>",
        f"Nifty 50: <code>{last_b['close']:,.1f}</code> (50 DMA: <code>{last_b['sma50']:,.1f}</code>) | Regime: <b>{'🟢 RISK-ON' if nifty_ok else '🔴 RISK-OFF'}</b>",
        f"Slots Used: ML <code>{len(ml_held)}/{ml_max_slots}</code> | Mom <code>{len(mom_held)}/{mom_max_slots}</code>",
        "",
    ]

    lines.append("<b>🚪 MANDATORY EXITS (Tomorrow Open)</b>")
    if exits:
        lines.extend(exits)
    else:
        lines.append("✅ None — hold all open positions.")
    if warnings:
        lines.append("")
        lines.append("<b>👀 Watchlist / Heads-Up</b>")
        lines.extend(warnings)

    lines.append("")
    lines.append(f"<b>⚡ ML 22d NEW BUYS</b> (Slot: ₹{ml_slot_cash:,.0f})")
    if ml_buys:
        for b in ml_buys:
            qty = int(ml_slot_cash // b["close"]) if b["close"] > 0 else 0
            sl = b["close"] * (1.0 - stop_pct)
            tgt = b["close"] * (1.0 + target_pct)
            lines.append(
                f"• <b>{html.escape(b['symbol'])}</b> | Qty: <code>{qty}</code> @ ~₹{b['close']:,.1f} | SL: ₹{sl:,.1f} | Tgt: ₹{tgt:,.1f}"
            )
    elif ml_open_slots == 0:
        lines.append("• All 6 ML slots full.")
    else:
        lines.append(f"• 0 passing signals ({ml_open_slots} slots idle ≈ ₹{ml_open_slots * ml_slot_cash:,.0f} → Liquid ETF).")

    lines.append("")
    lines.append(f"<b>🚀 Mom V4 NEW BUYS</b> (Slot: ₹{mom_slot_cash:,.0f})")
    if not nifty_ok:
        lines.append("• Paused (Nifty 50 below 50 DMA).")
    elif mom_buys:
        for b in mom_buys:
            qty = int(mom_slot_cash // b["close"]) if b["close"] > 0 else 0
            sl = b["close"] * (1.0 - stop_pct)
            lines.append(
                f"• <b>{html.escape(b['symbol'])}</b> | Qty: <code>{qty}</code> @ ~₹{b['close']:,.1f} | SL: ₹{sl:,.1f}"
            )
    elif mom_open_slots == 0:
        lines.append("• All 10 Mom slots full.")
    else:
        lines.append("• No eligible new leaders today.")

    send_telegram("\n".join(lines))


if __name__ == "__main__":
    main()
