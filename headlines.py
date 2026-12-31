"""Recent headlines and their tone. Shown for research and recorded daily, but NOT scored.

Free news archives don't go back far enough to test fairly, so the app writes down each
day's tone in news_log/. After a year or so there will be real history to test.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

GOOD = set("""beat beats tops topped surge surges surged jump jumps jumped soar soars soared rally rallies gain gains
rise rises rose climbs climbed record strong stronger upgrade upgrades upgraded raises raised boosts boosted growth
profit wins won approval approved outperform bullish expands expansion breakthrough buyback""".split())
BAD = set("""miss misses missed falls fell drop drops dropped plunge plunges plunged slump slumps slumped tumble tumbles
tumbled sinks sank slides slid loss losses weak weaker downgrade downgrades downgraded cuts cut lowers lowered lawsuit
sues sued probe investigation recall recalls layoffs fraud warns warning bearish underperform bankruptcy delay delays
delayed halts halted fine fined breach decline declines declined""".split())
NOT = {"not", "no", "never", "avoids", "avoid", "without", "despite"}
SUFFIX = {"inc", "corp", "corporation", "company", "co", "the", "group", "holdings", "plc", "ltd", "class", "a", "b", "c",
          "international", "american", "united", "general", "national", "first", "and", "of", "new"}


# Articles that aren't news about the company: "which stock" comparisons, income examples, ads.
FILLER = re.compile(r"\bportfolio in\b|\byear-old with\b|\bvs\.?\s|\bversus\b|\bbetter (dividend |growth |value |ai |tech )*(stock|buy|bet)\b"
                    r"|\bonly one gets\b|\bcan only pick one\b|\bone dividend stock\b|\bpassive income\b|\bper month in\b"
                    r"|\bif you('d)? invest|\btsx\b|\bstocks (from|to buy|that)\b|\btrending stock\b", re.I)
# Banks are often named for their opinion of someone else: "Morgan Stanley sees...".
BROKERS = {"MS", "GS", "JPM", "WFC", "C", "BAC", "RJF", "KEY", "TFC", "PNC", "USB", "CFG", "SCHW", "JEF"}
OPINION = re.compile(r"\b(sees|says|expects|warns|downgrade[sd]?|upgrade[sd]?|initiates|reiterates|maintains|raises|lowers|cuts|"
                     r"forecasts|predicts|analysts?|strategists?|economists?|fed|fomc|price target|names|picks)\b", re.I)


def judge(title: str, ticker: str) -> int | None:
    """Tone of a headline for this company, or None if it isn't really news about it."""
    if FILLER.search(title) or (ticker in BROKERS and OPINION.search(title)):
        return None
    return tone(title)


def tone(title: str) -> int:
    """+1 good, -1 bad, 0 neutral or mixed. A simple word count: it misses sarcasm and context."""
    words = re.findall(r"[a-z]+", title.lower())
    total = 0
    for i, w in enumerate(words):
        v = (w in GOOD) - (w in BAD)
        total += -v if v and NOT & set(words[max(0, i - 2):i]) else v
    return (total > 0) - (total < 0)


def about(title: str, ticker: str, name: str) -> bool:
    """Yahoo mixes in loosely related stories, so keep ones that name the company."""
    words = [w for w in re.findall(r"[a-z0-9]+", name.lower()) if w not in SUFFIX and len(w) > 2]
    has = lambda w, text: re.search(rf"\b{re.escape(w)}\b", text)
    return bool((words and has(words[0], title.lower())) or (len(ticker) > 2 and has(ticker, title)))


def parse(items: list, ticker: str, name: str, now: pd.Timestamp, days: int = 14) -> list[dict]:
    out, seen = [], set()
    for item in items or []:
        c = item.get("content") or item
        title = (c.get("title") or "").strip()
        link = ((c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") or c.get("link") or "")
        when = c.get("pubDate") or item.get("providerPublishTime")
        when = pd.to_datetime(when, unit="s" if isinstance(when, (int, float)) else None, utc=True, errors="coerce")
        source = (c.get("provider") or {}).get("displayName") or item.get("publisher") or ""
        if not title or title.lower() in seen or pd.isna(when) or not link.startswith("https://"):
            continue
        if not 0 <= (now - when).total_seconds() <= days * 86400 or not about(title, ticker, name):
            continue
        seen.add(title.lower())
        mark = judge(title, ticker)
        if mark is None:
            continue
        out.append({"title": title[:160], "link": link, "source": source[:40], "day": f"{when:%Y-%m-%d}", "tone": mark})
    return sorted(out, key=lambda x: x["day"], reverse=True)


def load(names: pd.Series, progress=None, workers: int = 4) -> dict[str, list[dict]]:
    import yfinance as yf
    now = pd.Timestamp.now(tz="UTC")

    def one(t):
        for attempt in range(2):
            try:
                return t, parse(yf.Ticker(t).news, t, names[t], now)
            except Exception:
                time.sleep(2)
        return t, None

    out = {}
    with ThreadPoolExecutor(workers) as pool:
        for i, (t, rows) in enumerate(pool.map(one, names.index), 1):
            if rows is not None:
                out[t] = rows
            if progress:
                progress(i / len(names), f"Reading headlines ({i} of {len(names)})")
    return out
