"""Changes in analysts' profit forecasts. Shown and recorded daily, but NOT scored.

Free history only goes back 90 days, so the app keeps its own record in estimates_log/.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd


def _cell(table, row, col):
    try:
        x = float(table.loc[row, col])
        return x if np.isfinite(x) else np.nan
    except (KeyError, TypeError, ValueError, AttributeError):
        return np.nan


def read(trend, revisions, row: str = "+1y") -> dict | None:
    """Next year's profit-per-share forecast, and how it moved in 30 and 90 days."""
    now, m1, m3 = (_cell(trend, row, c) for c in ("current", "30daysAgo", "90daysAgo"))
    if np.isnan(now):
        return None
    # A percentage change means little when the starting forecast is a loss or near zero.
    change = lambda old: now / old - 1 if old > 0.05 else np.nan
    this_year = _cell(trend, "0y", "current")
    return {"eps": now, "growth": now / this_year - 1 if this_year > 0.05 else np.nan, "d30": change(m1), "d90": change(m3),
            "up": _cell(revisions, row, "upLast30days"), "down": _cell(revisions, row, "downLast30days")}


def load(names, progress=None, workers: int = 4) -> dict[str, dict]:
    import yfinance as yf

    def one(t):
        for attempt in range(2):
            try:
                k = yf.Ticker(t)
                return t, read(k.eps_trend, k.eps_revisions)
            except Exception:
                time.sleep(2)
        return t, None

    out, names = {}, list(names)
    with ThreadPoolExecutor(workers) as pool:
        for i, (t, row) in enumerate(pool.map(one, names), 1):
            if row:
                out[t] = row
            if progress:
                progress(i / len(names), f"Reading analyst forecasts ({i} of {len(names)})")
    return out
