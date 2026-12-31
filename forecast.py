"""Analysts' forecasts next to what the options market is pricing in. Shown, NOT scored.

Option prices reveal how big a move traders are paying to insure against. From that we get
a range for the next year and the market's rough odds of a price being reached. These are
pricing odds: they lean cautious, because people pay extra for protection.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from statistics import NormalDist

import numpy as np
import pandas as pd

N = NormalDist()


def _price(row, now) -> float:
    """Middle of the live quotes, or a recent trade when the market is closed."""
    bid, ask = float(row["bid"] or 0), float(row["ask"] or 0)
    if bid > 0 and ask > bid and (ask - bid) / (ask + bid) < 0.25:
        return (bid + ask) / 2
    last, when = float(row["lastPrice"] or 0), row["lastTradeDate"]
    return last if last > 0 and pd.notna(when) and (now - when).days <= 4 else np.nan


def implied_vol(calls, puts, spot: float, days: int, now) -> float:
    """Yearly volatility from the call plus put nearest today's price."""
    if not (spot > 0 and days > 0):
        return np.nan
    c, p = calls.drop_duplicates("strike").set_index("strike"), puts.drop_duplicates("strike").set_index("strike")
    strikes = sorted((k for k in c.index.intersection(p.index) if abs(k / spot - 1) <= 0.06), key=lambda k: abs(k - spot))
    years, got = days / 365, []
    for k in strikes[:4]:
        both = _price(c.loc[k], now) + _price(p.loc[k], now)
        if not np.isfinite(both):
            continue
        # Find the volatility whose call-plus-put value matches the price paid.
        lo, hi = 0.01, 4.0
        for _ in range(50):
            v = (lo + hi) / 2
            s = v * years ** 0.5
            d1 = np.log(spot / k) / s + s / 2
            value = spot * (2 * N.cdf(d1) - 1) - k * (2 * N.cdf(d1 - s) - 1)
            lo, hi = (v, hi) if value < both else (lo, v)
        got.append(v)
        if len(got) == 2:
            break
    v = float(np.mean(got)) if got else np.nan
    return v if 0.05 < v < 2.0 else np.nan


def market_view(vol: float, rate: float) -> dict:
    """Next year's 9-in-10 range and middle, as a change from today's price."""
    mid = rate - vol ** 2 / 2
    return {q: float(np.exp(mid + z * vol) - 1) for q, z in (("lo", -1.645), ("mid", 0.0), ("hi", 1.645))}


def odds_above(change: float, vol: float, rate: float) -> float:
    """Market-implied chance of being up at least `change` a year from now."""
    return float(N.cdf((rate - vol ** 2 / 2 - np.log(1 + change)) / vol)) if change > -1 else np.nan


def pick_expiry(dates, today, want: int, least: int, most: int) -> tuple[str, int] | None:
    days = {d: (pd.Timestamp(d) - today).days for d in dates}
    ok = {d: n for d, n in days.items() if least <= n <= most}
    return min(ok.items(), key=lambda x: abs(x[1] - want)) if ok else None


def load(names, year_long=("SPY",), progress=None, workers: int = 3) -> dict[str, float]:
    import yfinance as yf
    now = pd.Timestamp.now(tz="UTC")
    today = now.tz_convert("America/New_York").tz_localize(None).normalize()

    def one(t):
        for _ in range(2):
            try:
                k = yf.Ticker(t)
                pick = pick_expiry(k.options, today, *((365, 200, 550) if t in year_long else (120, 45, 300)))
                if not pick:
                    return t, np.nan
                chain = k.option_chain(pick[0], tz=None)
                spot = float(chain.underlying.get("regularMarketPrice") or 0)
                return t, implied_vol(chain.calls, chain.puts, spot, pick[1], now)
            except Exception:
                time.sleep(2)
        return t, np.nan

    out, names = {}, list(dict.fromkeys(names))
    with ThreadPoolExecutor(workers) as pool:
        for i, (t, v) in enumerate(pool.map(one, names), 1):
            if np.isfinite(v):
                out[t] = v
            if progress:
                progress(i / len(names), f"Reading option prices ({i} of {len(names)})")
    return out


def short_rate() -> float:
    """Yield on 3-month Treasury bills, or 4% if it can't be read."""
    import yfinance as yf
    try:
        r = float(yf.Ticker("^IRX").history(period="5d")["Close"].dropna().iloc[-1]) / 100
        return r if 0 <= r < 0.15 else 0.04
    except Exception:
        return 0.04
