```python
import argparse
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import pandas as pd

try:
    import requests
except ImportError:
    requests = None

# ============================================================
# WATCHLIST — Edit directly on GitHub from your phone!
# ============================================================
TIMEFRAME = "15m"           # "15m", "1h", "4h" (15m recommended)
LOOKBACK_BARS = 250         # Enough bars for accurate 200 EMA
EMA_LEN = 200               # 15m 200 EMA (~50 hrs intraday trend tag)
MAX_CANDLE_AGE_MIN = 25     # Skips closed/stale markets (prevents weekend spam)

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
SWING_LEN = 8               # Lookback window for SSL / BSL liquidity pools
SWEEP_WINDOW = 6            # Bars to keep a sweep valid while waiting for MSS + FVG
DISP_BODY_MIN = 0.60        # Min body % of displacement candle (c2)
SWEEP_WICK_MIN = 0.35       # Min rejection wick % for Advance Sweep Watch
INTERNAL_MSS_LOOKBACK = 6   # Bars before displacement to find internal MSS high/low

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


def fmt_price(p: float) -> str:
    return f"{p:.5f}" if p < 10 else f"{p:.2f}"


def is_candle_fresh(ts_str: str, max_age_min: int = MAX_CANDLE_AGE_MIN) -> bool:
    """Prevent duplicate alerts when NSE/Forex/Gold markets are closed."""
    try:
        clean = ts_str.replace(" UTC", "").replace("Z", "+00:00")
        dt = datetime.fromisoformat(clean)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age_min = (datetime.now(timezone.utc) - dt).total_seconds() / 60.0
        return age_min <= (max_age_min + 15)
    except Exception:
        return True


def get_ema_trend_tag(d: pd.DataFrame, direction: str) -> str:
    """
    Tags every alert as WITH-TREND or COUNTER-TREND using 200 EMA.
    NEVER blocks any alert — purely informational for risk sizing.
    """
    if len(d) < EMA_LEN:
        return "ℹ️ *200 EMA:* Calculating (need 200+ bars)"
    ema200 = float(d["close"].ewm(span=EMA_LEN, adjust=False).mean().iloc[-1])
    last_close = float(d["close"].iloc[-1])
    if direction == "BUY":
        if last_close >= ema200:
            return f"✅ *WITH-TREND* (Above 200 EMA `{fmt_price(ema200)}`)"
        return f"⚠️ *COUNTER-TREND* (Below 200 EMA `{fmt_price(ema200)}`)"
    else:
        if last_close <= ema200:
            return f"✅ *WITH-TREND* (Below 200 EMA `{fmt_price(ema200)}`)"
        return f"⚠️ *COUNTER-TREND* (Above 200 EMA `{fmt_price(ema200)}`)"


def find_order_block(d: pd.DataFrame, direction: str) -> Optional[Tuple[float, float]]:
    """Find the last opposite-color candle right before displacement (c2 at index -2)."""
    search = d.iloc[-8:-2]
    for i in range(len(search) - 1, -1, -1):
        row = search.iloc[i]
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        if direction == "BUY" and c < o:
            return (l, h)
        if direction == "SELL" and c > o:
            return (l, h)
    return None


def detect_advance_sweep(df: pd.DataFrame, label: str, timeframe: str) -> Optional[Dict]:
    """
    STAGE 1 — ADVANCE RADAR:
    Fires right on the closed candle that hunts SSL/BSL liquidity and rejects
    with a strong wick — BEFORE displacement / MSS / FVG finishes.
    """
    if len(df) < SWING_LEN * 2 + 5:
        return None
    d = df.reset_index(drop=True).copy()
    last = d.iloc[-1]
    hist = d.iloc[:-1]

    ssl_level = float(hist["low"].iloc[-SWING_LEN * 2:].min())
    bsl_level = float(hist["high"].iloc[-SWING_LEN * 2:].max())

    internal_high = float(hist["high"].iloc[-INTERNAL_MSS_LOOKBACK:].max())
    internal_low = float(hist["low"].iloc[-INTERNAL_MSS_LOOKBACK:].min())

    o, h, l, c = float(last["open"]), float(last["high"]), float(last["low"]), float(last["close"])
    candle_range = max(h - l, 1e-9)
    lower_wick_ratio = (min(o, c) - l) / candle_range
    upper_wick_ratio = (h - max(o, c)) / candle_range
    ts = str(last["timestamp"])

    if l < ssl_level and c > ssl_level and lower_wick_ratio >= SWEEP_WICK_MIN:
        return {
            "stage": "WATCH",
            "direction": "BUY",
            "label": label,
            "timeframe": timeframe,
            "timestamp": ts,
            "trend_tag": get_ema_trend_tag(d, "BUY"),
            "sweep_level": ssl_level,
            "extreme": l,
            "wick_pct": lower_wick_ratio * 100.0,
            "mss_level": internal_high,
            "target_pool": bsl_level,
        }

    if h > bsl_level and c < bsl_level and upper_wick_ratio >= SWEEP_WICK_MIN:
        return {
            "stage": "WATCH",
            "direction": "SELL",
            "label": label,
            "timeframe": timeframe,
            "timestamp": ts,
            "trend_tag": get_ema_trend_tag(d, "SELL"),
            "sweep_level": bsl_level,
            "extreme": h,
            "wick_pct": upper_wick_ratio * 100.0,
            "mss_level": internal_low,
            "target_pool": ssl_level,
        }

    return None


def detect_confirmed_smc(df: pd.DataFrame, label: str, timeframe: str, currency: str = "$") -> Optional[Dict]:
    """
    STAGE 2 — CONFIRMED SETUP:
    Liquidity Sweep + Displacement (>=60% body) + True MSS Close + Order Block + FVG.
    """
    if len(df) < SWING_LEN * 2 + SWEEP_WINDOW + 5:
        return None
    d = df.reset_index(drop=True).copy()

    hist = d.iloc[:-SWEEP_WINDOW - 1]
    ssl_level = float(hist["low"].iloc[-SWING_LEN * 2:].min())
    bsl_level = float(hist["high"].iloc[-SWING_LEN * 2:].max())

    recent = d.iloc[-SWEEP_WINDOW - 1:-1]
    bull_sweeps = recent[(recent["low"] < ssl_level) & (recent["close"] > ssl_level)]
    bear_sweeps = recent[(recent["high"] > bsl_level) & (recent["close"] < bsl_level)]
    bull_sweep = len(bull_sweeps) > 0
    bear_sweep = len(bear_sweeps) > 0

    c1, c2, c3 = d.iloc[-3], d.iloc[-2], d.iloc[-1]
    c2_range = max(float(c2["high"] - c2["low"]), 1e-9)
    body_ratio = abs(float(c2["close"] - c2["open"])) / c2_range
    is_disp = body_ratio >= DISP_BODY_MIN

    bull_fvg = (float(c3["low"]) > float(c1["high"])) and (float(c2["close"]) > float(c2["open"])) and is_disp
    bear_fvg = (float(c3["high"]) < float(c1["low"])) and (float(c2["close"]) < float(c2["open"])) and is_disp

    pre_disp = d.iloc[-SWEEP_WINDOW - 2:-2]
    internal_high = float(pre_disp["high"].iloc[-INTERNAL_MSS_LOOKBACK:].max())
    internal_low = float(pre_disp["low"].iloc[-INTERNAL_MSS_LOOKBACK:].min())

    bull_mss = max(float(c2["close"]), float(c3["close"])) > internal_high
    bear_mss = min(float(c2["close"]), float(c3["close"])) < internal_low

    capital = ACCOUNT_CAPITAL_INR if currency == "₹" else ACCOUNT_CAPITAL_USD
    risk_amount = capital * (RISK_PCT / 100.0)
    ts = str(c3["timestamp"])

    if bull_sweep and bull_fvg and bull_mss:
        entry = (float(c3["low"]) + float(c1["high"])) / 2.0
        sweep_low = float(bull_sweeps["low"].min())
        sl = min(float(c1["low"]), float(c2["low"]), sweep_low)
        risk_dist = entry - sl
        if risk_dist <= 0:
            return None
        tp1 = entry + risk_dist * MIN_RR
        tp2 = bsl_level if bsl_level > tp1 else entry + risk_dist * (MIN_RR + 1.0)
        ob = find_order_block(d, "BUY")
        return {
            "stage": "CONFIRMED",
            "label": label, "currency": currency, "timeframe": timeframe, "timestamp": ts,
            "direction": "BUY",
            "trend_tag": get_ema_trend_tag(d, "BUY"),
            "reason": (
                f"SSL Sweep ({fmt_price(ssl_level)}) + Bullish MSS (>{fmt_price(internal_high)}) "
                f"+ Displacement ({body_ratio*100:.0f}%) + FVG"
            ),
            "entry": entry, "fvg_low": float(c1["high"]), "fvg_high": float(c3["low"]),
            "ob": ob,
            "sl": sl, "tp1": tp1, "tp2": tp2, "max_rr": (tp2 - entry) / risk_dist,
            "risk_amount": risk_amount, "qty": risk_amount / risk_dist,
        }

    if bear_sweep and bear_fvg and bear_mss:
        entry = (float(c3["high"]) + float(c1["low"])) / 2.0
        sweep_high = float(bear_sweeps["high"].max())
        sl = max(float(c1["high"]), float(c2["high"]), sweep_high)
        risk_dist = sl - entry
        if risk_dist <= 0:
            return None
        tp1 = entry - risk_dist * MIN_RR
        tp2 = ssl_level if ssl_level < tp1 else entry - risk_dist * (MIN_RR + 1.0)
        ob = find_order_block(d, "SELL")
        return {
            "stage": "CONFIRMED",
            "label": label, "currency": currency, "timeframe": timeframe, "timestamp": ts,
            "direction": "SELL",
            "trend_tag": get_ema_trend_tag(d, "SELL"),
            "reason": (
                f"BSL Sweep ({fmt_price(bsl_level)}) + Bearish MSS (<{fmt_price(internal_low)}) "
                f"+ Displacement ({body_ratio*100:.0f}%) + FVG"
            ),
            "entry": entry, "fvg_low": float(c3["high"]), "fvg_high": float(c1["low"]),
            "ob": ob,
            "sl": sl, "tp1": tp1, "tp2": tp2, "max_rr": (entry - tp2) / risk_dist,
            "risk_amount": risk_amount, "qty": risk_amount / risk_dist,
        }

    return None


def format_watch_alert(sig: Dict) -> str:
    bias_icon = "📈" if sig["direction"] == "BUY" else "📉"
    pool = "SSL (Downside)" if sig["direction"] == "BUY" else "BSL (Upside)"
    mss_dir = "Above" if sig["direction"] == "BUY" else "Below"
    return (
        f"⚡ *EARLY SWEEP WATCH — {sig['direction']} RADAR* {bias_icon}\n"
        f"• *Market:* `{sig['label']}` ({sig['timeframe']})\n"
        f"• *Trend:* {sig['trend_tag']}\n"
        f"• *Candle:* `{sig['timestamp']}`\n"
        f"• *Swept Pool:* {pool} @ `{fmt_price(sig['sweep_level'])}`\n"
        f"• *Rejection Wick:* `{sig['wick_pct']:.0f}%` (Extreme: `{fmt_price(sig['extreme'])}`)\n"
        f"• *Watch for MSS Close {mss_dir}:* `{fmt_price(sig['mss_level'])}`\n"
        f"• *Opposing Liquidity Target:* `{fmt_price(sig['target_pool'])}`\n\n"
        f"_Advance radar only — wait for MSS + Displacement + FVG before entry!_"
    )


def format_confirmed_alert(sig: Dict) -> str:
    icon = "🟢" if sig["direction"] == "BUY" else "🔴"
    cur = sig["currency"]
    ob_line = (
        f"• *Order Block (OB):* `{fmt_price(sig['ob'][0])}` – `{fmt_price(sig['ob'][1])}`\n"
        if sig.get("ob") else ""
    )
    return (
        f"{icon} *TW Academy SMC Alert — {sig['direction']} (CONFIRMED)*\n"
        f"• *Market:* `{sig['label']}` ({sig['timeframe']})\n"
        f"• *Trend:* {sig['trend_tag']}\n"
        f"• *Candle:* `{sig['timestamp']}`\n"
        f"• *Trigger:* {sig['reason']}\n\n"
        f"• *Entry (CE 50%):* `{fmt_price(sig['entry'])}`\n"
        f"• *FVG Zone:* `{fmt_price(sig['fvg_low'])}` – `{fmt_price(sig['fvg_high'])}`\n"
        f"{ob_line}"
        f"• *Stop Loss:* `{fmt_price(sig['sl'])}`\n"
        f"• *TP1 (1:{MIN_RR:.1f}):* `{fmt_price(sig['tp1'])}`\n"
        f"• *TP2 (Liquidity):* `{fmt_price(sig['tp2'])}` (`1:{sig['max_rr']:.1f}`)\n"
        f"• *Size ({RISK_PCT}% = {cur}{sig['risk_amount']:.2f}):* `{sig['qty']:.4f}` units\n\n"
        f"_Educational signal only — manage your risk (lighter size on counter-trend)._"
    )


def fetch_yf_df(ticker: str, timeframe: str) -> Optional[pd.DataFrame]:
    import yfinance as yf

    interval = timeframe if timeframe in ("5m", "15m", "30m", "1h", "1d") else "1h"
    period = "14d" if interval in ("5m", "15m", "30m") else "45d"
    raw = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
    if raw is None or len(raw) < 30:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    raw = raw.dropna(subset=["open", "high", "low", "close"]).iloc[:-1]  # Closed candles only
    raw["timestamp"] = pd.to_datetime(raw.index, utc=True).strftime("%Y-%m-%d %H:%M UTC")
    return raw[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def evaluate_market(df: pd.DataFrame, label: str, timeframe: str, currency: str) -> int:
    if df is None or len(df) < 25:
        return 0
    latest_ts = str(df.iloc[-1]["timestamp"])
    if not is_candle_fresh(latest_ts):
        print(f"[Skipped Stale] {label} last closed {latest_ts}")
        return 0

    # Priority 1: Stage 2 Confirmed Setup (MSS + OB + FVG)
    confirmed = detect_confirmed_smc(df, label, timeframe, currency=currency)
    if confirmed:
        send_telegram_alert(format_confirmed_alert(confirmed))
        return 1

    # Priority 2: Stage 1 Advance Sweep Watch (early radar before MSS/FVG)
    watch = detect_advance_sweep(df, label, timeframe)
    if watch:
        send_telegram_alert(format_watch_alert(watch))
        return 1

    return 0


def run_once() -> None:
    import ccxt

    alerts = 0
    # 1. Scan Crypto (Binance)
    exchange = ccxt.binance({"enableRateLimit": True})
    for sym in CRYPTO_SYMBOLS:
        try:
            ohlcv = exchange.fetch_ohlcv(sym, timeframe=TIMEFRAME, limit=LOOKBACK_BARS)
            closed = ohlcv[:-1]
            df = pd.DataFrame(closed, columns=["ts_ms", "open", "high", "low", "close", "volume"])
            df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d %H:%M UTC")
            alerts += evaluate_market(df, sym, TIMEFRAME, currency="$")
        except Exception as exc:
            print(f"[Crypto Error] {sym}: {exc}")

    # 2. Scan Forex, Gold & Indian NSE Stocks (Yahoo Finance)
    for ticker, label, cur in YF_SYMBOLS:
        try:
            df = fetch_yf_df(ticker, TIMEFRAME)
            alerts += evaluate_market(df, label, TIMEFRAME, currency=cur)
        except Exception as exc:
            print(f"[YF Error] {label} ({ticker}): {exc}")

    print(f"All-Market 2-Stage + 200 EMA scan finished ({len(CRYPTO_SYMBOLS)} crypto + {len(YF_SYMBOLS)} forex/gold/NSE, {alerts} alert(s) sent).")


def run_offline_test() -> None:
    # Build 220 bars so 200 EMA is fully active
    base: List[Tuple] = []
    for i in range(220):
        # First 180 bars trend up from 23500 to 24000, last 40 range around 24000
        drift = min(i * 3.0, 500.0)
        o = 23500.0 + drift + (i % 4) * 20
        h = (23750.0 + drift) if i % 7 == 0 else o + 40
        l = (23400.0 + drift) if i % 8 == 0 else o - 40
        c = o + 15
        base.append((f"2026-12-25T{(i // 4) % 24:02d}:{(i % 4) * 15:02d}:00Z", o, h, l, c, 1000))

    # Stage 1 test: fresh SSL sweep with strong lower wick rejection
    watch_rows = base + [("2026-12-25T10:00:00Z", 23950.0, 23980.0, 23840.0, 23945.0, 3100)]
    df_watch = pd.DataFrame(watch_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    w = detect_advance_sweep(df_watch, "NIFTY 50 (DEMO)", "15m")
    assert w is not None and w["direction"] == "BUY", "Stage 1 watch failed"
    print("[STAGE 1 ADVANCE SWEEP + 200 EMA TEST PASSED]")
    send_telegram_alert(format_watch_alert(w))

    # Stage 2 test: sweep -> bearish OB -> bullish displacement breaking internal high -> FVG
    conf_rows = base + [
        ("2026-12-25T10:00:00Z", 23950.0, 23980.0, 23860.0, 23930.0, 2800),
        ("2026-12-25T10:15:00Z", 23960.0, 23975.0, 23910.0, 23920.0, 1500),
        ("2026-12-25T10:30:00Z", 23920.0, 24180.0, 23918.0, 24165.0, 4200),
        ("2026-12-25T10:45:00Z", 24165.0, 24285.0, 24080.0, 24275.0, 2100),
    ]
    df_conf = pd.DataFrame(conf_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    c = detect_confirmed_smc(df_conf, "NIFTY 50 (DEMO)", "15m", currency="₹")
    assert c is not None and c["direction"] == "BUY", "Stage 2 confirmed failed"
    print("[STAGE 2 CONFIRMED MSS+OB+FVG + 200 EMA TEST PASSED]")
    send_telegram_alert(format_confirmed_alert(c))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        run_offline_test()
    else:
        run_once()
```
