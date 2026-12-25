import argparse
import os
from typing import Dict, List, Optional, Tuple

import pandas as pd

try:
    import requests
except ImportError:
    requests = None

# ============================================================
# WATCHLIST — Edit directly on GitHub from your phone!
# ============================================================
TIMEFRAME = "15m"           # "15m", "1h", "4h" (1h & 15m recommended)
LOOKBACK_BARS = 120

# 1. Crypto (Binance public spot via ccxt)
CRYPTO_SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT"]

# 2. Forex, Gold & Indian Markets (Yahoo Finance via yfinance)
# Format: ("Ticker", "Friendly Label", "Currency Symbol")
YF_SYMBOLS = [
    ("GC=F", "GOLD (XAU/USD)", "$"),
    ("EURUSD=X", "EUR/USD", "$"),
    ("GBPUSD=X", "GBP/USD", "$"),
    ("USDJPY=X", "USD/JPY", "¥"),
    ("^NSEI", "NIFTY 50", "₹"),
    ("^NSEBANK", "BANKNIFTY", "₹"),
    ("RELIANCE.NS", "RELIANCE (NSE)", "₹"),
    ("HDFCBANK.NS", "HDFCBANK (NSE)", "₹"),
]

# SMC Rules
SWING_LEN = 8
SWEEP_WINDOW = 6
DISP_BODY_MIN = 0.60

# Risk Management
ACCOUNT_CAPITAL_USD = 1000.0     # Used for Crypto / Forex / Gold
ACCOUNT_CAPITAL_INR = 100000.0   # Used for Indian Stocks / Indices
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


def detect_smc_signal(df: pd.DataFrame, label: str, timeframe: str, currency: str = "$") -> Optional[Dict]:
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

    capital = ACCOUNT_CAPITAL_INR if currency == "₹" else ACCOUNT_CAPITAL_USD
    risk_amount = capital * (RISK_PCT / 100.0)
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
            "label": label, "currency": currency, "timeframe": timeframe, "timestamp": ts,
            "direction": "BUY",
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
            "label": label, "currency": currency, "timeframe": timeframe, "timestamp": ts,
            "direction": "SELL",
            "reason": f"BSL Sweep ({bsl_level:.4f}) + Displacement ({body_ratio*100:.0f}%) + Bearish FVG",
            "entry": entry, "fvg_low": float(c3["high"]), "fvg_high": float(c1["low"]),
            "sl": sl, "tp1": tp1, "tp2": tp2, "max_rr": (entry - tp2) / risk_dist,
            "risk_amount": risk_amount, "qty": risk_amount / risk_dist,
        }
    return None


def fmt_price(p: float) -> str:
    return f"{p:.5f}" if p < 10 else f"{p:.2f}"


def format_alert(sig: Dict) -> str:
    icon = "🟢" if sig["direction"] == "BUY" else "🔴"
    cur = sig["currency"]
    return (
        f"{icon} *TW Academy SMC Alert — {sig['direction']}*\n"
        f"• *Market:* `{sig['label']}` ({sig['timeframe']})\n"
        f"• *Candle:* `{sig['timestamp']}`\n"
        f"• *Trigger:* {sig['reason']}\n\n"
        f"• *Entry (CE 50%):* `{fmt_price(sig['entry'])}`\n"
        f"• *FVG Zone:* `{fmt_price(sig['fvg_low'])}` – `{fmt_price(sig['fvg_high'])}`\n"
        f"• *Stop Loss:* `{fmt_price(sig['sl'])}`\n"
        f"• *TP1 (1:{MIN_RR:.1f}):* `{fmt_price(sig['tp1'])}`\n"
        f"• *TP2 (Liquidity):* `{fmt_price(sig['tp2'])}` (`1:{sig['max_rr']:.1f}`)\n"
        f"• *Size ({RISK_PCT}% = {cur}{sig['risk_amount']:.2f}):* `{sig['qty']:.4f}` units\n\n"
        f"_Educational signal only — confirm HTF bias & manage your risk._"
    )


def fetch_yf_df(ticker: str, timeframe: str) -> Optional[pd.DataFrame]:
    import yfinance as yf

    interval = timeframe if timeframe in ("5m", "15m", "30m", "1h", "1d") else "1h"
    period = "10d" if interval in ("5m", "15m", "30m") else "30d"
    raw = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
    if raw is None or len(raw) < 30:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    raw = raw.dropna(subset=["open", "high", "low", "close"]).iloc[:-1]
    raw["timestamp"] = pd.to_datetime(raw.index, utc=True).strftime("%Y-%m-%d %H:%M UTC")
    return raw[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def run_once() -> None:
    import ccxt

    alerts = 0
    exchange = ccxt.binance({"enableRateLimit": True})
    for sym in CRYPTO_SYMBOLS:
        try:
            ohlcv = exchange.fetch_ohlcv(sym, timeframe=TIMEFRAME, limit=LOOKBACK_BARS)
            closed = ohlcv[:-1]
            df = pd.DataFrame(closed, columns=["ts_ms", "open", "high", "low", "close", "volume"])
            df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d %H:%M UTC")
            sig = detect_smc_signal(df, sym, TIMEFRAME, currency="$")
            if sig:
                send_telegram_alert(format_alert(sig))
                alerts += 1
        except Exception as exc:
            print(f"[Crypto Error] {sym}: {exc}")

    for ticker, label, cur in YF_SYMBOLS:
        try:
            df = fetch_yf_df(ticker, TIMEFRAME)
            if df is None:
                continue
            sig = detect_smc_signal(df, label, TIMEFRAME, currency=cur)
            if sig:
                send_telegram_alert(format_alert(sig))
                alerts += 1
        except Exception as exc:
            print(f"[YF Error] {label} ({ticker}): {exc}")

    print(f"All-Market scan finished ({len(CRYPTO_SYMBOLS)} crypto + {len(YF_SYMBOLS)} forex/gold/NSE, {alerts} alert(s) sent).")


def run_offline_test() -> None:
    rows: List[Tuple] = []
    for i in range(40):
        o = 24000.0 + (i % 4) * 20
        h = 24250.0 if i % 7 == 0 else o + 40
        l = 23900.0 if i % 8 == 0 else o - 40
        c = o + 15
        rows.append((f"2026-12-25T{i // 4:02d}:{(i % 4) * 15:02d}:00Z", o, h, l, c, 1000))
    rows.append(("2026-12-25T10:00:00Z", 23950.0, 23980.0, 23860.0, 23930.0, 2800))
    rows.append(("2026-12-25T10:15:00Z", 23930.0, 23990.0, 23920.0, 23980.0, 1500))
    rows.append(("2026-12-25T10:30:00Z", 23980.0, 24180.0, 23975.0, 24165.0, 4200))
    rows.append(("2026-12-25T10:45:00Z", 24165.0, 24210.0, 24080.0, 24195.0, 2100))

    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    sig = detect_smc_signal(df, "NIFTY 50 (DEMO)", "15m", currency="₹")
    assert sig is not None and sig["direction"] == "BUY"
    print("[MULTI-MARKET SELF-TEST PASSED]")
    send_telegram_alert(format_alert(sig))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        run_offline_test()
    else:
        run_once()
