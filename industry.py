"""Industry trends: what companies' own numbers show, and what outside forecasters expect."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STARTER = HERE / "lists" / "outlook.csv"
MINE = HERE / "my_outlook.csv"
COLUMNS = ["applies_to", "growth_pct", "basis", "source", "published", "years", "link", "note"]

# What "average" growth looks like, so forecasts from different sources can be compared.
# Real (inflation removed): BLS's own forecast for all industries, 2025-35.
# Nominal (inflation included): that plus an ASSUMED 2.5% inflation.
TYPICAL = {"real": 2.0, "nominal": 4.5}
POINTS_PER_PCT = 10      # growing 1 point a year faster than typical adds 10 points


# ------------------------------------------------------------------ trends from data
def industry_table(factors: pd.DataFrame, group: pd.Series) -> pd.DataFrame:
    """Middle company in each group: sales growth, whether it is speeding up, price trend."""
    group = group.reindex(factors.index)
    out = pd.DataFrame({"companies": factors.groupby(group).size()})
    for col, how in (("revenue_growth", "median"), ("growth_change", "median"),
                     ("earnings_up", "mean"), ("mom_12_1", "median")):
        if col in factors:
            g = factors[col].astype(float).groupby(group)
            out[col] = g.agg(how).where(g.count() >= 3)
    cols = [c for c in out if c != "companies"]
    out["trend"] = out[cols].rank(pct=True).mean(axis=1) * 100
    return out


def industry_scores(factors: pd.DataFrame, sector: pd.Series, industry: pd.Series) -> pd.Series:
    """0-100 per company: is its industry strengthening compared with other industries?

    Uses the narrow industry when at least 3 companies are in it, otherwise the sector.
    """
    has = factors["mom_12_1"].notna() if "mom_12_1" in factors else pd.Series(True, factors.index)
    f = factors[has]
    ind = industry.reindex(f.index)
    size = ind.map(ind.value_counts())
    group = ind.where(size >= 3, sector.reindex(f.index))
    return group.map(industry_table(f, group)["trend"]).reindex(factors.index)


# ------------------------------------------------------------------ outside forecasts
def load_outlook() -> pd.DataFrame:
    path = MINE if MINE.exists() else STARTER
    return clean_outlook(pd.read_csv(path))[0]


def save_outlook(table: pd.DataFrame) -> None:
    table.to_csv(MINE, index=False)


def clean_outlook(table: pd.DataFrame, valid: set[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Tidy a forecast table and list anything that will be ignored."""
    t = table.rename(columns=lambda c: str(c).strip().lower()).copy()
    missing = [c for c in ("applies_to", "growth_pct") if c not in t]
    if missing:
        raise ValueError(f"The file needs these columns: {', '.join(missing)}")
    t = t.reindex(columns=COLUMNS)
    t["applies_to"] = t["applies_to"].astype("string").str.strip()
    t["growth_pct"] = pd.to_numeric(t["growth_pct"].astype("string").str.replace("%", ""), errors="coerce").astype(float)
    t["basis"] = t["basis"].astype("string").str.strip().str.lower()
    t["source"] = t["source"].astype("string").str.strip().fillna("Unnamed")
    for c in ("published", "years", "link", "note"):
        t[c] = t[c].astype("string").fillna("")
    problems = []
    blank = t["applies_to"].isna() | (t["applies_to"] == "") | t["growth_pct"].isna()
    if blank.any():
        problems.append(f"{int(blank.sum())} row(s) have no industry name or growth number.")
    odd = ~blank & ~t["basis"].isin(TYPICAL)
    if odd.any():
        problems.append(f"{int(odd.sum())} row(s) need a basis of real or nominal.")
    t = t[~blank & ~odd]
    if valid is not None:
        names = {v.lower() for v in valid}
        unknown = sorted(set(t["applies_to"][~t["applies_to"].str.lower().isin(names)]))
        if unknown:
            problems.append("These don't match any industry or sector in the app: " + ", ".join(unknown) + ".")
    return t.reset_index(drop=True), problems


def outlook_scores(table: pd.DataFrame, sector: pd.Series, industry: pd.Series) -> pd.Series:
    """0-100 per company; 50 = expected to grow at a typical pace, blank = no forecast.

    An industry forecast beats a sector one. Several sources are averaged.
    """
    if table is None or table.empty:
        return pd.Series(np.nan, index=sector.index)
    edge = table["growth_pct"] - table["basis"].map(TYPICAL).astype(float)
    # Average within a source first, so one source with many rows doesn't dominate.
    key = table["applies_to"].str.lower()
    avg = edge.groupby([key, table["source"]]).mean().groupby(level=0).mean()
    got = industry.str.lower().map(avg).fillna(sector.str.lower().map(avg))
    return (50 + POINTS_PER_PCT * got.astype(float)).clip(0, 100)
