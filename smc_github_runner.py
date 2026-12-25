import argparse
import os
from typing import Dict, List, Optional, Tuple

import pandas as pd

try:
    import requests
except ImportError:
    requests = None

# ============================================================
# CONFIGURATION — Edit directly on GitHub from your phone!
# ============================================================
EXCHANGE_ID = "binance"
SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT"]
TIMEFRAME = "15m"           # Recommended for GitHub Actions: "15m", "1h", "4h"
LOOKBACK_BARS = 120

SWING_LEN = 8
SWEEP_WINDOW = 6
DISP_BODY_MIN = 0.60

ACCOUNT_CAPITAL = 10000.0
RISK_PCT = 1.0
MIN_RR = 2.0

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")


def send_telegram_alert(message: str) -> None:
    print("\n" + message + "\n")
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID or requests is None:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True,
    }
    r = requests.post(url, json=payload, timeout=15)
    if r.status_code != 200:
        print(f"[Telegram Warning] HTTP {r.status_code}: {r.text}")


def detect_smc_signal(df: pd.DataFrame, symbol: str, timeframe: str) -> Optional[Dict]:
    if len(df) < SWING_LEN * 2 + SWEEP_WINDOW + 5:
        return None
    d = df.reset_index(drop=True).copy()

    hist = d.iloc[:-SWEEP_WINDOW - 1]
    ssl_level = float(hist["low"].iloc[-SWING_LEN * 2:].min())
    bsl_level = float(hist["high"].iloc[-SWING_LEN * 2:].max())

    recent = d.iloc[-SWEEP_WINDOW - 1:-1]
    bull_sweep = ((recent["low"] < ssl_level) & (recent["close"] > ssl_level)).any()
    bear_sweep = ((recent["high"] > bsl_level) & (recent["close"] < bsl_level)).any()

    c1, c2, c3 = d.iloc[-3], d.iloc[-2], d.iloc[-1]
    c2_range = max(float(c2["high"] - c2["low"]), 1e-9)
    body_ratio = abs(float(c2["close"] - c2["open"])) / c2_range
    is_disp = body_ratio >= DISP_BODY_MIN

    bull_fvg = (float(c3["low"]) > float(c1["high"])) and (float(c2["close"]) > float(c2["open"])) and is_disp
    bear_fvg = (float(c3["high"]) < float(c1["low"])) and (float(c2["close"]) < float(c2["open"])) and is_disp

    risk_amount = ACCOUNT_CAPITAL * (RISK_PCT / 100.0)
    ts = str(c3["timestamp"])

    if bull_sweep and bull_fvg:
        entry = (float(c3["low"]) + float(c1["high"])) / 2.0
        sl = min(float(c1["low"]), float(c2["low"]), ssl_level)
        risk_dist = entry - sl
        if risk_dist <= 0:
            return None
        tp1 = entry + risk_dist * MIN_RR
        tp2 = bsl_level if bsl_level > tp1 else entry + risk_dist * (MIN_RR + 1.0)
        return {
            "symbol": symbol, "timeframe": timeframe, "timestamp": ts, "direction": "BUY",
            "reason": f"SSL Sweep ({ssl_level:.4f}) + Displacement ({body_ratio*100:.0f}%) + Bullish FVG",
            "entry": entry, "fvg_low": float(c1["high"]), "fvg_high": float(c3["low"]),
            "sl": sl, "tp1": tp1, "tp2": tp2, "max_rr": (tp2 - entry) / risk_dist,
            "risk_amount": risk_amount, "qty": risk_amount / risk_dist,
        }

    if bear_sweep and bear_fvg:
        entry = (float(c3["high"]) + float(c1["low"])) / 2.0
        sl = max(float(c1["high"]), float(c2["high"]), bsl_level)
        risk_dist = sl - entry
        if risk_dist <= 0:
            return None
        tp1 = entry - risk_dist * MIN_RR
        tp2 = ssl_level if ssl_level < tp1 else entry - risk_dist * (MIN_RR + 1.0)
        return {
            "symbol": symbol, "timeframe": timeframe, "timestamp": ts, "direction": "SELL",
            "reason": f"BSL Sweep ({bsl_level:.4f}) + Displacement ({body_ratio*100:.0f}%) + Bearish FVG",
            "entry": entry, "fvg_low": float(c3["high"]), "fvg_high": float(c1["low"]),
            "sl": sl, "tp1": tp1, "tp2": tp2, "max_rr": (entry - tp2) / risk_dist,
            "risk_amount": risk_amount, "qty": risk_amount / risk_dist,
        }
    return None


def format_alert(sig: Dict) -> str:
    icon = "🟢" if sig["direction"] == "BUY" else "🔴"
    return (
        f"{icon} *TW Academy SMC Alert — {sig['direction']}*\n"
        f"• *Pair:* `{sig['symbol']}` ({sig['timeframe']})\n"
        f"• *Candle:* `{sig['timestamp']}`\n"
        f"• *Trigger:* {sig['reason']}\n\n"
        f"• *Entry (CE 50%):* `{sig['entry']:.4f}`\n"
        f"• *FVG Zone:* `{sig['fvg_low']:.4f}` – `{sig['fvg_high']:.4f}`\n"
        f"• *Stop Loss:* `{sig['sl']:.4f}`\n"
        f"• *TP1 (1:{MIN_RR:.1f}):* `{sig['tp1']:.4f}`\n"
        f"• *TP2 (Liquidity):* `{sig['tp2']:.4f}` (`1:{sig['max_rr']:.1f}`)\n"
        f"• *Position Size ({RISK_PCT}% = ${sig['risk_amount']:.2f}):* `{sig['qty']:.4f}` units\n\n"
        f"_Educational signal only — confirm HTF bias & manage your risk._"
    )


def run_once() -> None:
    import ccxt

    exchange = getattr(ccxt, EXCHANGE_ID)({"enableRateLimit": True})
    alerts = 0
    for sym in SYMBOLS:
        try:
            ohlcv = exchange.fetch_ohlcv(sym, timeframe=TIMEFRAME, limit=LOOKBACK_BARS)
            closed = ohlcv[:-1]
            df = pd.DataFrame(closed, columns=["ts_ms", "open", "high", "low", "close", "volume"])
            df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d %H:%M UTC")
            sig = detect_smc_signal(df, sym, TIMEFRAME)
            if sig:
                send_telegram_alert(format_alert(sig))
                alerts += 1
        except Exception as exc:
            print(f"[Scan Error] {sym}: {exc}")
    print(f"Scan finished ({len(SYMBOLS)} pairs, {alerts} alert(s) sent).")


def run_offline_test() -> None:
    rows: List[Tuple] = []
    for i in range(40):
        o = 100.0 + (i % 4)
        h = 107.5 if i % 7 == 0 else o + 1.5
        l = 96.0 if i % 8 == 0 else o - 1.5
        c = o + 0.5
        rows.append((f"2026-12-25T{i // 4:02d}:{(i % 4) * 15:02d}:00Z", o, h, l, c, 1000))
    rows.append(("2026-12-25T10:00:00Z", 97.2, 97.5, 94.8, 96.8, 2800))
    rows.append(("2026-12-25T10:15:00Z", 96.8, 98.2, 96.5, 97.9, 1500))
    rows.append(("2026-12-25T10:30:00Z", 97.9, 104.2, 97.6, 103.8, 4200))
    rows.append(("2026-12-25T10:45:00Z", 103.8, 105.0, 101.0, 104.4, 2100))

    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    sig = detect_smc_signal(df, "BTC/USDT (DEMO)", "15m")
    assert sig is not None and sig["direction"] == "BUY"
    print("[GITHUB RUNNER SELF-TEST PASSED]")
    send_telegram_alert(format_alert(sig))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        run_offline_test()
    else:
        run_once()
