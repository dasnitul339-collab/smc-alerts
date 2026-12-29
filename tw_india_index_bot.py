#!/usr/bin/env python3
"""
Tradingwizard Academy (@tradingwizards1)
India Index Telegram Signal Bot — 2-Mode Regime Strategy
Markets: Nifty 50 (^NSEI), Bank Nifty (^NSEBANK), Sensex (^BSESN)
Zero Gold / Zero Forex | Strictly NSE/BSE IST market hours (09:15–15:30 IST)

Modes:
  - Mode A: ORB-15 Breakout + 20/50 EMA Trend + RSI(14) + ATR(14) sanity
  - Mode B: PDH/PDL or ORB-15 Sweep & Reclaim (confirmed body close + break)

Usage:
  export TELEGRAM_BOT_TOKEN="your_bot_token"
  export TELEGRAM_CHAT_ID="your_chat_id"
  python3 tw_india_index_bot.py            # Continuous loop (checks every 60s)
  python3 tw_india_index_bot.py --once     # Single scan (for cron / GitHub Actions)
  python3 tw_india_index_bot.py --dry-run  # Print signals to console only
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time as pytime
from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
STATE_FILE = Path(__file__).with_name("tw_bot_state.json")

INDICES: Dict[str, str] = {
    "NIFTY 50": "^NSEI",
    "BANK NIFTY": "^NSEBANK",
    "SENSEX": "^BSESN",
}
VIX_SYMBOL = "^INDIAVIX"

# Active IST trading windows (avoid 09:15-09:30 noise, 11:30-13:15 lunch chop, >14:45 expiry spikes)
MORNING_START, MORNING_END = time(9, 35), time(11, 30)
AFTERNOON_START, AFTERNOON_END = time(13, 15), time(14, 45)
MARKET_OPEN, MARKET_CLOSE = time(9, 15), time(15, 30)
ORB_START, ORB_END = time(9, 15), time(9, 30)

# Risk & filter constants
EMA_FAST = 20
EMA_SLOW = 50
RSI_PERIOD = 14
ATR_PERIOD = 14
MAX_ORB_PCT = 0.008          # Skip ORB-15 breakouts if opening range > 0.8% of spot
MAX_CANDLE_ATR = 2.0         # Anti-chase: skip candles > 2x ATR(14)
MAX_SL_ATR = 1.5             # Cap SL distance at 1.5x ATR(14)
MIN_REJECTION_WICK = 0.40    # 40% minimum rejection wick for Mode B reclaim candle
MAX_ALERTS_PER_INDEX_MODE = 1  # Max 1 Mode A + 1 Mode B per index per day

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("tw_india_bot")


@dataclass
class Signal:
    index_name: str
    symbol: str
    mode: str          # "MODE_A" or "MODE_B"
    mode_label: str
    side: str          # "BUY" or "SELL"
    candle_time: str
    entry: float
    sl: float
    tp1: float
    tp2: float
    risk: float
    rsi: float
    ema20: float
    ema50: float
    atr: float
    orb_high: float
    orb_low: float
    pdh: float
    pdl: float
    vix: Optional[float]
    notes: str


# ---------------- State Persistence ----------------
def load_state(today_str: str) -> dict:
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if data.get("date") == today_str:
                return data
        except Exception as exc:
            log.warning("Could not read state file: %s", exc)
    return {"date": today_str, "sent_keys": [], "counts": {}}


def save_state(state: dict) -> None:
    try:
        STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except Exception as exc:
        log.warning("Could not write state file: %s", exc)


# ---------------- Indicators (No Volume Needed for Spot Indices) ----------------
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)

    out["ema20"] = close.ewm(span=EMA_FAST, adjust=False).mean()
    out["ema50"] = close.ewm(span=EMA_SLOW, adjust=False).mean()

    # Wilder's RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / RSI_PERIOD, min_periods=RSI_PERIOD, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / RSI_PERIOD, min_periods=RSI_PERIOD, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = np.where((avg_loss == 0.0) & (avg_gain > 0.0), 100.0, rsi)
    rsi = np.where((avg_loss == 0.0) & (avg_gain == 0.0), 50.0, rsi)
    out["rsi"] = pd.Series(rsi, index=out.index).fillna(50.0)

    # Wilder's ATR(14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / ATR_PERIOD, min_periods=ATR_PERIOD, adjust=False).mean()
    return out


# ---------------- Data Fetching ----------------
def normalize_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df[["Open", "High", "Low", "Close"]].dropna().copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(IST)
    else:
        df.index = df.index.tz_convert(IST)
    return df.sort_index()


def fetch_index_data(symbol: str) -> Tuple[pd.DataFrame, Optional[float], Optional[float]]:
    """Returns (5m dataframe in IST with indicators, PDH, PDL)."""
    intraday = normalize_yf_df(
        yf.download(symbol, period="7d", interval="5m", progress=False, auto_adjust=False)
    )
    if intraday.empty or len(intraday) < 60:
        return pd.DataFrame(), None, None

    intraday = compute_indicators(intraday)

    # Extract previous trading day's High/Low cleanly from 5m bars
    today = datetime.now(IST).date()
    prev_dates = sorted({d for d in intraday.index.date if d < today})
    pdh, pdl = None, None
    if prev_dates:
        prev_day = prev_dates[-1]
        prev_df = intraday[intraday.index.date == prev_day]
        if not prev_df.empty:
            pdh = float(prev_df["High"].max())
            pdl = float(prev_df["Low"].min())

    return intraday, pdh, pdl


def fetch_india_vix() -> Optional[float]:
    try:
        df = normalize_yf_df(
            yf.download(VIX_SYMBOL, period="2d", interval="5m", progress=False, auto_adjust=False)
        )
        if not df.empty:
            return round(float(df["Close"].iloc[-1]), 2)
    except Exception as exc:
        log.warning("VIX fetch failed: %s", exc)
    return None


def vix_regime(vix: Optional[float]) -> str:
    if vix is None:
        return "UNKNOWN"
    if vix < 14.0:
        return f"{vix:.2f} (LOW — Watch Fake Breakouts)"
    if vix <= 20.0:
        return f"{vix:.2f} (NORMAL — Balanced)"
    return f"{vix:.2f} (HIGH — Wide Stops / Smaller Size)"


def in_active_window(ts: datetime) -> Tuple[bool, str]:
    t = ts.time()
    if MORNING_START <= t <= MORNING_END:
        return True, "Morning Momentum"
    if AFTERNOON_START <= t <= AFTERNOON_END:
        return True, "Afternoon (Post-Europe Open)"
    return False, "Outside Active Window"


def drop_forming_candle(df: pd.DataFrame, now_ist: datetime) -> pd.DataFrame:
    """Keep only CLOSED 5m candles (never trigger on live forming wicks)."""
    if df.empty:
        return df
    last_open = df.index[-1]
    if (now_ist - last_open).total_seconds() < 300:
        return df.iloc[:-1]
    return df


# ---------------- Signal Engine ----------------
def evaluate_index(
    index_name: str,
    symbol: str,
    df_closed: pd.DataFrame,
    pdh: Optional[float],
    pdl: Optional[float],
    vix: Optional[float],
    now_ist: datetime,
) -> List[Signal]:
    signals: List[Signal] = []
    if df_closed.empty or pdh is None or pdl is None:
        return signals

    today = now_ist.date()
    today_df = df_closed[df_closed.index.date == today]
    if len(today_df) < 5:
        return signals

    orb_df = today_df[(today_df.index.time >= ORB_START) & (today_df.index.time < ORB_END)]
    if len(orb_df) < 3:
        return signals

    orb_high = float(orb_df["High"].max())
    orb_low = float(orb_df["Low"].min())
    last = today_df.iloc[-1]
    prev = today_df.iloc[-2]
    prev2 = today_df.iloc[-3]

    candle_ts = today_df.index[-1]
    ok_win, session_label = in_active_window(candle_ts)
    if not ok_win:
        return signals

    o, h, l, c = float(last["Open"]), float(last["High"]), float(last["Low"]), float(last["Close"])
    ema20, ema50 = float(last["ema20"]), float(last["ema50"])
    rsi, atr = float(last["rsi"]), float(last["atr"])
    if atr <= 0 or np.isnan(atr):
        return signals

    candle_range = h - l
    if candle_range > MAX_CANDLE_ATR * atr:
        return signals  # Anti-chase: huge spike candle

    orb_pct = (orb_high - orb_low) / c

    # -------- MODE A: ORB-15 Breakout + EMA Trend --------
    if orb_pct <= MAX_ORB_PCT:
        # BUY
        if (
            c > orb_high
            and float(prev["Close"]) <= orb_high
            and c > ema20
            and ema20 > ema50
            and 55.0 <= rsi <= 72.0
        ):
            raw_sl = min(l, ema20)
            risk = min(max(c - raw_sl, 0.5 * atr), MAX_SL_ATR * atr)
            sl = c - risk
            tp1 = c + 2.0 * risk
            tp2 = c + 3.0 * risk
            # Skip if PDH blocks 1:2 R:R on a breakout from below PDH
            blocked_by_pdh = (c < pdh) and (pdh - c < 1.5 * risk)
            if not blocked_by_pdh:
                signals.append(
                    Signal(
                        index_name=index_name,
                        symbol=symbol,
                        mode="MODE_A",
                        mode_label="ORB-15 Breakout + EMA Trend",
                        side="BUY",
                        candle_time=candle_ts.strftime("%Y-%m-%d %H:%M IST"),
                        entry=c, sl=sl, tp1=tp1, tp2=tp2, risk=risk,
                        rsi=rsi, ema20=ema20, ema50=ema50, atr=atr,
                        orb_high=orb_high, orb_low=orb_low, pdh=pdh, pdl=pdl,
                        vix=vix, notes=f"{session_label} | Fresh close above ORB High",
                    )
                )

        # SELL
        elif (
            c < orb_low
            and float(prev["Close"]) >= orb_low
            and c < ema20
            and ema20 < ema50
            and 28.0 <= rsi <= 45.0
        ):
            raw_sl = max(h, ema20)
            risk = min(max(raw_sl - c, 0.5 * atr), MAX_SL_ATR * atr)
            sl = c + risk
            tp1 = c - 2.0 * risk
            tp2 = c - 3.0 * risk
            blocked_by_pdl = (c > pdl) and (c - pdl < 1.5 * risk)
            if not blocked_by_pdl:
                signals.append(
                    Signal(
                        index_name=index_name,
                        symbol=symbol,
                        mode="MODE_A",
                        mode_label="ORB-15 Breakdown + EMA Trend",
                        side="SELL",
                        candle_time=candle_ts.strftime("%Y-%m-%d %H:%M IST"),
                        entry=c, sl=sl, tp1=tp1, tp2=tp2, risk=risk,
                        rsi=rsi, ema20=ema20, ema50=ema50, atr=atr,
                        orb_high=orb_high, orb_low=orb_low, pdh=pdh, pdl=pdl,
                        vix=vix, notes=f"{session_label} | Fresh close below ORB Low",
                    )
                )

    # -------- MODE B: PDH/PDL or ORB-15 Sweep & Reclaim (Confirmed!) --------
    # Previous candle (prev) swept key level & reclaimed inside with rejection wick,
    # AND current closed candle (last) breaks prev's high (BUY) / low (SELL).
    p_o, p_h, p_l, p_c = (
        float(prev["Open"]), float(prev["High"]), float(prev["Low"]), float(prev["Close"])
    )
    p_rng = max(p_h - p_l, 1e-6)
    p_lower_wick = (min(p_o, p_c) - p_l) / p_rng
    p_upper_wick = (p_h - max(p_o, p_c)) / p_rng

    # Bullish sweep & reclaim below PDL or ORB Low
    for lvl_name, lvl in (("PDL", pdl), ("ORB Low", orb_low)):
        swept_and_reclaimed = (
            p_l < lvl
            and p_c > lvl
            and p_lower_wick >= MIN_REJECTION_WICK
            and c > p_h
            and float(prev2["Low"]) >= lvl
        )
        if swept_and_reclaimed:
            raw_sl = p_l - 0.1 * atr
            risk = min(max(c - raw_sl, 0.5 * atr), MAX_SL_ATR * atr)
            signals.append(
                Signal(
                    index_name=index_name,
                    symbol=symbol,
                    mode="MODE_B",
                    mode_label=f"Sweep & Reclaim ({lvl_name})",
                    side="BUY",
                    candle_time=candle_ts.strftime("%Y-%m-%d %H:%M IST"),
                    entry=c, sl=c - risk, tp1=c + 2.0 * risk, tp2=c + 3.0 * risk, risk=risk,
                    rsi=rsi, ema20=ema20, ema50=ema50, atr=atr,
                    orb_high=orb_high, orb_low=orb_low, pdh=pdh, pdl=pdl,
                    vix=vix, notes=f"{session_label} | {lvl_name} swept + {p_lower_wick*100:.0f}% wick + confirmation break",
                )
            )
            break

    # Bearish sweep & reclaim above PDH or ORB High
    for lvl_name, lvl in (("PDH", pdh), ("ORB High", orb_high)):
        swept_and_reclaimed = (
            p_h > lvl
            and p_c < lvl
            and p_upper_wick >= MIN_REJECTION_WICK
            and c < p_l
            and float(prev2["High"]) <= lvl
        )
        if swept_and_reclaimed:
            raw_sl = p_h + 0.1 * atr
            risk = min(max(raw_sl - c, 0.5 * atr), MAX_SL_ATR * atr)
            signals.append(
                Signal(
                    index_name=index_name,
                    symbol=symbol,
                    mode="MODE_B",
                    mode_label=f"Sweep & Reclaim ({lvl_name})",
                    side="SELL",
                    candle_time=candle_ts.strftime("%Y-%m-%d %H:%M IST"),
                    entry=c, sl=c + risk, tp1=c - 2.0 * risk, tp2=c - 3.0 * risk, risk=risk,
                    rsi=rsi, ema20=ema20, ema50=ema50, atr=atr,
                    orb_high=orb_high, orb_low=orb_low, pdh=pdh, pdl=pdl,
                    vix=vix, notes=f"{session_label} | {lvl_name} swept + {p_upper_wick*100:.0f}% wick + confirmation break",
                )
            )
            break

    return signals


# ---------------- Telegram Formatting & Delivery ----------------
def format_message(sig: Signal) -> str:
    icon = "🟢" if sig.side == "BUY" else "🔴"
    mode_tag = "TREND BREAKOUT" if sig.mode == "MODE_A" else "TRAP REVERSAL"
    return (
        f"{icon} *{sig.side} SIGNAL — {sig.index_name} (5m)*\n"
        f"• *Mode:* {mode_tag} ({sig.mode_label})\n"
        f"• *Candle:* `{sig.candle_time}`\n"
        f"• *Entry (Close):* `{sig.entry:,.2f}`\n"
        f"• *Stop Loss:* `{sig.sl:,.2f}` (Risk: `{sig.risk:,.1f}` pts)\n"
        f"• *TP1 (1:2):* `{sig.tp1:,.2f}` _(move SL to cost)_\n"
        f"• *TP2 (1:3):* `{sig.tp2:,.2f}`\n"
        f"• *Trend:* 20 EMA `{sig.ema20:,.2f}` | 50 EMA `{sig.ema50:,.2f}` | RSI `{sig.rsi:.1f}`\n"
        f"• *Levels:* ORB `{sig.orb_low:,.2f}–{sig.orb_high:,.2f}` | PD `{sig.pdl:,.2f}–{sig.pdh:,.2f}`\n"
        f"• *India VIX:* {vix_regime(sig.vix)}\n"
        f"• *Note:* {sig.notes}\n\n"
        f"_@tradingwizards1 • Educational alert only — max 1–2% risk, exit intraday by 03:15 PM IST._"
    )


def send_telegram(token: str, chat_id: str, text: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown"},
            timeout=15,
        )
        if resp.ok:
            return True
        log.error("Telegram API error %s: %s", resp.status_code, resp.text)
    except Exception as exc:
        log.error("Telegram send failed: %s", exc)
    return False


# ---------------- Main Scan Loop ----------------
def run_scan(token: str, chat_id: str, dry_run: bool = False) -> int:
    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    state = load_state(today_str)

    if now_ist.weekday() >= 5:
        log.info("Weekend (%s) — NSE/BSE closed.", now_ist.strftime("%A"))
        return 0
    if not (MARKET_OPEN <= now_ist.time() <= MARKET_CLOSE):
        log.info("Outside market hours (%s IST).", now_ist.strftime("%H:%M"))
        return 0

    vix = fetch_india_vix()
    sent_count = 0

    for name, sym in INDICES.items():
        try:
            df, pdh, pdl = fetch_index_data(sym)
            df_closed = drop_forming_candle(df, now_ist)
            sigs = evaluate_index(name, sym, df_closed, pdh, pdl, vix, now_ist)
            for sig in sigs:
                dedup_key = f"{today_str}|{name}|{sig.mode}|{sig.side}|{sig.candle_time}"
                cap_key = f"{name}|{sig.mode}"
                if dedup_key in state["sent_keys"]:
                    continue
                if state["counts"].get(cap_key, 0) >= MAX_ALERTS_PER_INDEX_MODE:
                    continue

                msg = format_message(sig)
                if dry_run:
                    print("\n" + msg + "\n")
                    ok = True
                else:
                    ok = send_telegram(token, chat_id, msg)

                if ok:
                    state["sent_keys"].append(dedup_key)
                    state["counts"][cap_key] = state["counts"].get(cap_key, 0) + 1
                    save_state(state)
                    sent_count += 1
                    log.info("Alert sent: %s %s %s", name, sig.mode, sig.side)
        except Exception as exc:
            log.exception("Error scanning %s (%s): %s", name, sym, exc)

    log.info("Scan finished (%s IST). Signals sent: %d", now_ist.strftime("%H:%M"), sent_count)
    return sent_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Tradingwizard India Index Telegram Bot")
    parser.add_argument("--once", action="store_true", help="Run a single scan and exit")
    parser.add_argument("--dry-run", action="store_true", help="Print signals instead of sending Telegram")
    parser.add_argument("--interval", type=int, default=60, help="Seconds between scans in loop mode")
    args = parser.parse_args()

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not args.dry_run and (not token or not chat_id):
        log.error("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID environment variables.")
        sys.exit(1)

    if args.once:
        run_scan(token, chat_id, dry_run=args.dry_run)
        return

    log.info("Tradingwizard India Index Bot started (interval=%ss, dry_run=%s)", args.interval, args.dry_run)
    while True:
        run_scan(token, chat_id, dry_run=args.dry_run)
        pytime.sleep(args.interval)


if __name__ == "__main__":
    main()
