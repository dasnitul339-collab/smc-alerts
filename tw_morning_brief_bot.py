#!/usr/bin/env python3
"""
Tradingwizard Academy (@tradingwizards1)
Morning Pre-Market Briefing Bot — Telegram (09:00 AM IST, Mon–Fri)

Covers:
  1. Nifty 50 (^NSEI), Bank Nifty (^NSEBANK), Sensex (^BSESN):
     - Previous close, % change, OHLC
     - Support & Resistance: R2, R1, Pivot, S1, S2
     - Liquidity Zones: BSL (above PDH / 5-day high) & SSL (below PDL / 5-day low)
     - Previous day candle psychology + RSI(14) + 20/50 EMA bias
  2. India VIX + Global Cues (S&P 500, Nasdaq, Nikkei, USD/INR, Brent Crude)
  3. Latest FII / DII Cash Flow (NSE API with safe fallback if cloud IP blocked)
  4. Top India Market News Headlines (Google News RSS — zero API key needed)
  5. Today's Overall Sentiment & Educational Game Plan

Usage:
  export TELEGRAM_BOT_TOKEN="your_bot_token"
  export TELEGRAM_CHAT_ID="your_chat_id"
  python3 tw_morning_brief_bot.py            # Send briefing to Telegram
  python3 tw_morning_brief_bot.py --dry-run  # Print to console only
"""

from __future__ import annotations

import argparse
import html
import logging
import os
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")

INDICES: Dict[str, str] = {
    "NIFTY 50": "^NSEI",
    "BANK NIFTY": "^NSEBANK",
    "SENSEX": "^BSESN",
}

GLOBAL_CUES: Dict[str, str] = {
    "S&P 500": "^GSPC",
    "Nasdaq": "^IXIC",
    "Nikkei 225": "^N225",
    "USD/INR": "INR=X",
    "Brent Crude": "BZ=F",
}

VIX_SYMBOL = "^INDIAVIX"
NEWS_RSS_URL = (
    "https://news.google.com/rss/search"
    "?q=(Nifty+50+OR+Bank+Nifty+OR+Sensex+OR+NSE+OR+BSE)+stock+market+India"
    "&hl=en-IN&gl=IN&ceid=IN:en"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("tw_morning_brief")


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    cols = [c for c in ("Open", "High", "Low", "Close") if c in df.columns]
    if len(cols) < 4:
        return pd.DataFrame()
    return df[cols].dropna().copy().sort_index()


def compute_rsi(series: pd.Series, period: int = 14) -> float:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    ag = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    al = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    last_ag, last_al = float(ag.iloc[-1]), float(al.iloc[-1])
    if last_al == 0.0:
        return 100.0 if last_ag > 0.0 else 50.0
    return 100.0 - (100.0 / (1.0 + last_ag / last_al))


def candle_psychology(o: float, h: float, l: float, c: float) -> str:
    rng = max(h - l, 1e-6)
    body = abs(c - o)
    body_pct = body / rng
    upper_wick = (h - max(o, c)) / rng
    lower_wick = (min(o, c) - l) / rng

    if body_pct < 0.20:
        return "Indecision / Doji (range-bound tug-of-war)"
    if lower_wick >= 0.45 and c >= o:
        return "Bullish Absorption (dip bought strongly off lows)"
    if upper_wick >= 0.45 and c <= o:
        return "Bearish Rejection (sellers defended highs)"
    if c > o and body_pct >= 0.55:
        return "Strong Bullish Control (buyers held into close)"
    if c < o and body_pct >= 0.55:
        return "Strong Bearish Control (sellers pressed into close)"
    return "Mixed Bullish Close" if c >= o else "Mixed Bearish Close"


def analyze_index(name: str, symbol: str) -> Optional[dict]:
    df = _clean_df(yf.download(symbol, period="3mo", interval="1d", progress=False, auto_adjust=False))
    if df.empty or len(df) < 25:
        return None

    last = df.iloc[-1]
    prev = df.iloc[-2]
    o, h, l, c = float(last["Open"]), float(last["High"]), float(last["Low"]), float(last["Close"])
    pc = float(prev["Close"])
    chg = c - pc
    chg_pct = (chg / pc) * 100.0 if pc else 0.0

    # Classic Floor Pivot Points from last completed session
    p = (h + l + c) / 3.0
    r1 = 2 * p - l
    s1 = 2 * p - h
    r2 = p + (h - l)
    s2 = p - (h - l)

    # Liquidity pools from last 5 completed sessions
    recent5 = df.tail(5)
    high5 = float(recent5["High"].max())
    low5 = float(recent5["Low"].min())
    bsl_top = max(h, high5)
    ssl_bot = min(l, low5)

    close_s = df["Close"].astype(float)
    ema20 = float(close_s.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close_s.ewm(span=50, adjust=False).mean().iloc[-1])
    rsi = compute_rsi(close_s, 14)

    bias = "BULLISH" if (c > ema20 and ema20 > ema50) else (
        "BEARISH" if (c < ema20 and ema20 < ema50) else "SIDEWAYS / MIXED"
    )

    session_date = str(df.index[-1].date())
    return {
        "name": name,
        "date": session_date,
        "o": o, "h": h, "l": l, "c": c,
        "chg": chg, "chg_pct": chg_pct,
        "p": p, "r1": r1, "r2": r2, "s1": s1, "s2": s2,
        "bsl": bsl_top, "ssl": ssl_bot,
        "ema20": ema20, "ema50": ema50, "rsi": rsi,
        "bias": bias,
        "psych": candle_psychology(o, h, l, c),
    }


def fetch_global_and_vix() -> Tuple[Optional[dict], List[dict]]:
    vix_info = None
    try:
        vdf = _clean_df(yf.download(VIX_SYMBOL, period="10d", interval="1d", progress=False, auto_adjust=False))
        if len(vdf) >= 2:
            vc, vpc = float(vdf["Close"].iloc[-1]), float(vdf["Close"].iloc[-2])
            vix_info = {"val": vc, "chg_pct": ((vc - vpc) / vpc) * 100.0 if vpc else 0.0}
    except Exception as exc:
        log.warning("VIX fetch failed: %s", exc)

    cues: List[dict] = []
    for label, sym in GLOBAL_CUES.items():
        try:
            gdf = _clean_df(yf.download(sym, period="10d", interval="1d", progress=False, auto_adjust=False))
            if len(gdf) >= 2:
                gc, gpc = float(gdf["Close"].iloc[-1]), float(gdf["Close"].iloc[-2])
                cues.append({
                    "label": label,
                    "val": gc,
                    "chg_pct": ((gc - gpc) / gpc) * 100.0 if gpc else 0.0,
                })
        except Exception as exc:
            log.warning("Global cue %s failed: %s", label, exc)
    return vix_info, cues


def fetch_fii_dii() -> Optional[dict]:
    """Fetch latest provisional FII/DII cash flow from NSE API (best-effort)."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/reports/fii-dii",
    }
    try:
        sess = requests.Session()
        sess.get("https://www.nseindia.com", headers=headers, timeout=10)
        resp = sess.get("https://www.nseindia.com/api/fiidiiTradeReact", headers=headers, timeout=10)
        if not resp.ok:
            return None
        rows = resp.json()
        out = {}
        for row in rows:
            cat = str(row.get("category", "")).upper()
            net = float(str(row.get("netValue", "0")).replace(",", ""))
            dt = str(row.get("date", ""))
            if "FII" in cat or "FPI" in cat:
                out["fii_net"] = net
                out["date"] = dt
            elif "DII" in cat:
                out["dii_net"] = net
                out.setdefault("date", dt)
        return out if ("fii_net" in out or "dii_net" in out) else None
    except Exception as exc:
        log.warning("FII/DII fetch unavailable (common on cloud IPs): %s", exc)
        return None


def fetch_news(limit: int = 5) -> List[str]:
    try:
        resp = requests.get(NEWS_RSS_URL, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
        if not resp.ok:
            return []
        root = ET.fromstring(resp.content)
        titles: List[str] = []
        seen = set()
        for item in root.findall("./channel/item"):
            t = item.findtext("title") or ""
            t = html.unescape(t).strip()
            # Drop trailing " - Source Name" noise only if too long
            if t and t.lower() not in seen:
                seen.add(t.lower())
                titles.append(t if len(t) <= 145 else t[:142].rsplit(' ', 1)[0] + '...')
            if len(titles) >= limit:
                break
        return titles
    except Exception as exc:
        log.warning("News RSS fetch failed: %s", exc)
        return []


def compute_overall_sentiment(
    idx_data: List[dict], vix_info: Optional[dict], cues: List[dict], fii_dii: Optional[dict]
) -> Tuple[str, List[str]]:
    score = 0
    bull_drivers, bear_drivers = [], []

    for d in idx_data:
        if d["chg_pct"] > 0.25:
            score += 1
        elif d["chg_pct"] < -0.25:
            score -= 1
        if d["bias"] == "BULLISH":
            score += 1
            bull_drivers.append(f"{d['name']} EMA bullish")
        elif d["bias"] == "BEARISH":
            score -= 1
            bear_drivers.append(f"{d['name']} EMA bearish")

    for c in cues:
        if c["label"] in ("S&P 500", "Nasdaq", "Nikkei 225"):
            if c["chg_pct"] > 0.35:
                score += 1
                bull_drivers.append(f"{c['label']} +{c['chg_pct']:.2f}%")
            elif c["chg_pct"] < -0.35:
                score -= 1
                bear_drivers.append(f"{c['label']} {c['chg_pct']:.2f}%")
        elif c["label"] == "Brent Crude":
            if c["chg_pct"] > 1.5:
                score -= 1
                bear_drivers.append(f"Crude up +{c['chg_pct']:.1f}%")
            elif c["chg_pct"] < -1.5:
                score += 1
                bull_drivers.append(f"Crude down {c['chg_pct']:.1f}%")

    if fii_dii:
        combined = fii_dii.get("fii_net", 0.0) + fii_dii.get("dii_net", 0.0)
        if combined > 500:
            score += 1
            bull_drivers.append("net FII+DII inflow")
        elif combined < -500:
            score -= 1
            bear_drivers.append("net FII+DII outflow")

    if score >= 3:
        label = "🟢 BULLISH BIAS"
        tone_note = "Buyers have the edge—best results come from *SSL dips that reclaim support* or clean ORB-15 breakouts above Pivot."
    elif score <= -3:
        label = "🔴 BEARISH BIAS"
        tone_note = "Sellers have the edge—best results come from *BSL sweeps above resistance that fail back down* or breakdowns below Pivot."
    else:
        label = "🟡 NEUTRAL / RANGE-BOUND"
        tone_note = "Mixed cues = *liquidity-hunt day*. Let price sweep PDH/PDL first, trap breakout traders, then trade the confirmed reclaim back to Pivot."

    lines: List[str] = [f"• *Bias & Why:* {tone_note}"]
    if bull_drivers or bear_drivers:
        parts = []
        if bull_drivers:
            parts.append("Bull: " + ", ".join(bull_drivers[:3]))
        if bear_drivers:
            parts.append("Bear: " + ", ".join(bear_drivers[:3]))
        lines.append("• *Drivers:* " + " | ".join(parts))

    # Exact A+ Sweep -> Trigger -> Target roadmap for EVERY index
    for d in idx_data:
        nm = d["name"]
        lines.extend([
            "",
            f"🧭 *{nm} — EXACT ROADMAP*",
            f"• *Best BUY (Sweep → Reclaim):* Wait for drop to sweep SSL `{d['ssl']:,.0f}` / PDL `{d['l']:,.0f}`, reclaim above `{d['l']:,.0f}` with ≥40% lower wick + next `5m` break high → *Target:* `{d['p']:,.0f}` (Pivot) → `{d['r1']:,.0f}` (R1) → `{d['bsl']:,.0f}` (BSL).",
            f"• *Trend BUY (Breakout):* Clean `5m` close above PDH `{d['h']:,.0f}` (20 EMA > 50 EMA) → *Path:* `{d['r1']:,.0f}` → `{d['r2']:,.0f}`.",
            f"• *Best SELL (Sweep → Reject):* Wait for spike to sweep BSL `{d['bsl']:,.0f}` / PDH `{d['h']:,.0f}`, close back below `{d['h']:,.0f}` with ≥40% upper wick + next `5m` break low → *Target:* `{d['p']:,.0f}` (Pivot) → `{d['s1']:,.0f}` (S1) → `{d['ssl']:,.0f}` (SSL).",
            f"• *Trend SELL (Breakdown):* Clean `5m` close below PDL `{d['l']:,.0f}` (20 EMA < 50 EMA) → *Path:* `{d['s1']:,.0f}` → `{d['s2']:,.0f}`.",
        ])

    lines.append("")
    if vix_info:
        if vix_info["val"] < 14.0:
            lines.append(f"• *VIX Rule ({vix_info['val']:.2f} LOW):* Breakouts fake out often—*Sweep & Reclaim setups usually give the best R:R.*")
        elif vix_info["val"] > 20.0:
            lines.append(f"• *VIX Rule ({vix_info['val']:.2f} HIGH):* Expect sharp moves—cut lot size in half and skip spikes >2× ATR.")
        else:
            lines.append(f"• *VIX Rule ({vix_info['val']:.2f} NORMAL):* Both Trend Breakout and Sweep & Reclaim work cleanly.")

    lines.extend([
        "• *Best Timing:* `09:35–11:30` & `13:15–14:45 IST` (skip `09:15–09:30` gap chaos & `11:30–13:15` lunch chop).",
        "• *Risk Rule:* SL beyond sweep wick extreme | Max *1–2% risk* | Min *1:2 R:R* | Book/trail at TP1, exit by `15:15 IST`.",
    ])
    return label, lines


def fmt_crore(val: float) -> str:
    sign = "+" if val >= 0 else "-"
    return f"{sign}₹{abs(val):,.0f} Cr"


def build_messages(
    now_ist: datetime,
    idx_data: List[dict],
    vix_info: Optional[dict],
    cues: List[dict],
    fii_dii: Optional[dict],
    news: List[str],
) -> List[str]:
    sentiment, plan = compute_overall_sentiment(idx_data, vix_info, cues, fii_dii)

    header_lines = [
        f"🌅 *TW PRE-MARKET BRIEFING — {now_ist.strftime('%a, %d %b %Y')}*",
        f"⏰ `{now_ist.strftime('%H:%M IST')}` | *Sentiment:* {sentiment}",
    ]
    if vix_info:
        vtag = "LOW" if vix_info["val"] < 14 else ("NORMAL" if vix_info["val"] <= 20 else "HIGH")
        header_lines.append(
            f"• *India VIX:* `{vix_info['val']:.2f}` ({vix_info['chg_pct']:+.2f}%) — *{vtag}*"
        )

    # Global cues
    if cues:
        cue_str = " | ".join(
            f"{c['label']}: `{c['chg_pct']:+.2f}%`" for c in cues
        )
        header_lines.append(f"• *Global Cues:* {cue_str}")

    # FII / DII
    if fii_dii:
        f_net = fii_dii.get("fii_net")
        d_net = fii_dii.get("dii_net")
        parts = []
        if f_net is not None:
            parts.append(f"FII `{fmt_crore(f_net)}`")
        if d_net is not None:
            parts.append(f"DII `{fmt_crore(d_net)}`")
        dt_lbl = fii_dii.get("date", "latest")
        header_lines.append(f"• *FII/DII ({dt_lbl}):* " + " | ".join(parts))
    else:
        header_lines.append("• *FII/DII Cash:* _NSE feed temporarily blocked — verify on NSE India_")

    # Index cards (S/R + Liquidity + Psychology)
    body_lines: List[str] = ["", "📊 *LEVELS, LIQUIDITY & PSYCHOLOGY*"]
    for d in idx_data:
        arrow = "🟢" if d["chg_pct"] >= 0 else "🔴"
        body_lines.extend([
            "",
            f"{arrow} *{d['name']}* ({d['date']}) — Close `{d['c']:,.2f}` (`{d['chg']:+,.1f}` / `{d['chg_pct']:+.2f}%`)",
            f"• *Bias:* {d['bias']} | RSI `{d['rsi']:.1f}` | 20 EMA `{d['ema20']:,.0f}` / 50 EMA `{d['ema50']:,.0f}`",
            f"• *Resistance:* R1 `{d['r1']:,.0f}` | R2 `{d['r2']:,.0f}`",
            f"• *Pivot:* `{d['p']:,.0f}` | *Support:* S1 `{d['s1']:,.0f}` | S2 `{d['s2']:,.0f}`",
            f"• *Liquidity:* BSL above `{d['bsl']:,.0f}` | SSL below `{d['ssl']:,.0f}`",
            f"• *Prev-Day Psych:* _{d['psych']}_",
        ])

    # Top news
    news_lines: List[str] = ["", "📰 *TOP MARKET NEWS*"]
    if news:
        for i, hline in enumerate(news, 1):
            # Escape Markdown special chars lightly
            safe = hline.replace("*", "").replace("_", " ").replace("`", "'")
            news_lines.append(f"{i}. {safe}")
    else:
        news_lines.append("_No RSS headlines fetched this morning._")

    footer_lines = [
        "",
        "🎯 *TODAY'S GAME PLAN (STEP-BY-STEP)*",
        *plan,
        "",
        "_@tradingwizards1 • Educational pre-market briefing — Not financial advice._",
    ]

    full_msg = "\n".join(header_lines + body_lines + news_lines + footer_lines)
    # Telegram limit is 4096 chars; split cleanly into 2 parts when detailed
    if len(full_msg) <= 3400:
        return [full_msg]
    part1 = "\n".join(header_lines + body_lines + news_lines)
    part2 = "\n".join(footer_lines).lstrip()
    return [part1, part2]


def send_telegram(token: str, chat_id: str, text: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={
                "chat_id": chat_id,
                "text": text,
                "parse_mode": "Markdown",
                "disable_web_page_preview": True,
            },
            timeout=15,
        )
        if resp.ok:
            return True
        log.error("Telegram API error %s: %s", resp.status_code, resp.text)
    except Exception as exc:
        log.error("Telegram send failed: %s", exc)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Tradingwizard Morning Pre-Market Briefing Bot")
    parser.add_argument("--dry-run", action="store_true", help="Print briefing to console only")
    args = parser.parse_args()

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not args.dry_run and (not token or not chat_id):
        log.error("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID.")
        sys.exit(1)

    now_ist = datetime.now(IST)
    if now_ist.weekday() >= 5 and not args.dry_run:
        log.info("Weekend (%s) — skipping morning briefing.", now_ist.strftime("%A"))
        return

    idx_data: List[dict] = []
    for name, sym in INDICES.items():
        try:
            d = analyze_index(name, sym)
            if d:
                idx_data.append(d)
        except Exception as exc:
            log.exception("Failed analyzing %s: %s", name, exc)

    vix_info, cues = fetch_global_and_vix()
    fii_dii = fetch_fii_dii()
    news = fetch_news(limit=5)

    messages = build_messages(now_ist, idx_data, vix_info, cues, fii_dii, news)
    for m in messages:
        if args.dry_run:
            print("\n" + m + "\n")
        else:
            ok = send_telegram(token, chat_id, m)
            if not ok:
                sys.exit(1)
    log.info("Morning briefing completed (%d message(s)).", len(messages))


if __name__ == "__main__":
    main()
