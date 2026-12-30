"""Extra signals: accounting quality, SEC event reports ("news"), insider trades, price patterns.

Every function uses only information public before the day it is asked about.
Higher always means "expected to do better" according to published research.
"""
from __future__ import annotations

import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import edgar as G
import engine as E

SUBMISSIONS = "https://data.sec.gov/submissions/{}"
INSIDERS = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{}q{}_form345.zip"
# 8-K items that signal trouble: delisting notice, restructuring, write-down,
# auditor change, and "don't rely on our past financial statements".
TROUBLE = {"3.01": "Notice about its stock listing", "2.05": "Restructuring or layoffs",
           "2.06": "Wrote down the value of assets", "4.01": "Changed its auditor",
           "4.02": "Past financial statements can't be relied on"}


# ------------------------------------------------------------------ SEC event reports
def _events_from(block: dict) -> list:
    out = []
    for form, day, items in zip(block["form"], block["filingDate"], block["items"]):
        if form.startswith("8-K"):
            got = [i.strip() for i in (items or "").split(",")]
            if "2.02" in got:
                out.append([day, "earnings", "Reported results"])
            for i in got:
                if i in TROUBLE:
                    out.append([day, "trouble", TROUBLE[i]])
            if "5.02" in got:
                out.append([day, "people", "Change in executives or directors"])
        elif form.startswith("NT 10"):
            out.append([day, "trouble", "Said a financial report would be late"])
    return out


def load_events(ciks: pd.Series, email: str, progress=None, since: str = "2009-06-01") -> pd.DataFrame:
    """Dates of earnings releases, trouble reports and leadership changes for each ticker."""
    folder = E.CACHE / f"events_{since[:4]}"
    folder.mkdir(parents=True, exist_ok=True)
    sec = G.Sec(email)

    def one(cik):
        path = folder / f"{cik}.json"
        if path.exists() and time.time() - path.stat().st_mtime < 20 * 3600:
            return cik, json.loads(path.read_text())
        doc = sec.get(SUBMISSIONS.format(f"CIK{cik:010d}.json"))
        rows = []
        if doc:
            rows = _events_from(doc["filings"]["recent"])
            for extra in doc["filings"].get("files", []):
                if extra["filingTo"] < since:
                    continue
                keep = folder / extra["name"]            # old pages never change
                if keep.exists():
                    rows += json.loads(keep.read_text())
                else:
                    page = sec.get(SUBMISSIONS.format(extra["name"]))
                    got = _events_from(page) if page else []
                    keep.write_text(json.dumps(got))
                    rows += got
        path.write_text(json.dumps(rows))
        return cik, rows

    todo, got = sorted(set(ciks)), {}
    with ThreadPoolExecutor(4) as pool:
        for i, (cik, rows) in enumerate(pool.map(one, todo), 1):
            got[cik] = rows
            if progress:
                progress(i / len(todo), f"Reading SEC event reports ({i} of {len(todo)})")
    out = pd.DataFrame([(t, d, k, x) for t, c in ciks.items() for d, k, x in got[c]],
                       columns=["ticker", "day", "kind", "what"])
    out["day"] = pd.to_datetime(out["day"])
    return out[out["day"] >= since].sort_values("day").reset_index(drop=True)


def reaction_table(events: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """How far each stock moved, versus the market, over the 2 trading days around earnings.

    `known` is the day that move was complete, so it can't be used any earlier.
    """
    e = events[(events["kind"] == "earnings") & events["ticker"].isin(prices.columns)]
    idx, spy = prices.index, prices[E.BENCHMARK].to_numpy()
    pos = idx.searchsorted(e["day"])                     # first trading day on or after the report
    ok = (pos >= 1) & (pos + 1 < len(idx))
    e, pos = e[ok], pos[ok]
    p = prices.to_numpy()
    col = prices.columns.get_indexer(e["ticker"])
    move = p[pos + 1, col] / p[pos - 1, col] - spy[pos + 1] / spy[pos - 1]
    return pd.DataFrame({"ticker": e["ticker"].to_numpy(), "known": idx[pos + 1], "move": move}).dropna()


# ------------------------------------------------------------------ insider trades
def load_insiders(ciks: pd.Series, email: str, first: int, last: pd.Timestamp, progress=None) -> pd.DataFrame:
    """Open-market buys and sells by directors and executives, from the SEC's quarterly files."""
    folder = E.CACHE / "insiders"
    folder.mkdir(parents=True, exist_ok=True)
    sec = G.Sec(email)
    quarters = [(y, q) for y in range(first, last.year + 1) for q in range(1, 5)
                if pd.Timestamp(y, 3 * q - 2, 1) <= last]
    parts = []
    for i, (y, q) in enumerate(quarters, 1):
        path = folder / f"{y}q{q}.parquet"
        if not path.exists():
            try:
                raw = sec.get_bytes(INSIDERS.format(y, q))
            except RuntimeError:
                if (last - pd.Timestamp(y, 3 * q - 2, 1)).days > 270:
                    raise                                 # an old file should be there
                raw = None
            if raw is None:
                continue                                  # not published yet
            read_insiders(raw).to_parquet(path)
        parts.append(pd.read_parquet(path))
        if progress:
            progress(i / len(quarters), f"Reading insider trades ({i} of {len(quarters)})")
    if not parts:
        return pd.DataFrame(columns=["ticker", "filed", "buy", "sell"])
    allp = pd.concat(parts)
    book = pd.DataFrame({"cik": ciks.astype(int).to_numpy(), "ticker": ciks.index})
    return allp.merge(book, on="cik")[["ticker", "filed", "buy", "sell"]].sort_values("filed").reset_index(drop=True)


def read_insiders(raw: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        find = lambda name: next(n for n in z.namelist() if n.upper().endswith(name))
        sub = pd.read_csv(z.open(find("SUBMISSION.TSV")), sep="\t", dtype=str,
                          usecols=["ACCESSION_NUMBER", "FILING_DATE", "ISSUERCIK"])
        tr = pd.read_csv(z.open(find("NONDERIV_TRANS.TSV")), sep="\t", dtype=str,
                         usecols=["ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"])
    tr = tr[tr["TRANS_CODE"].isin(["P", "S"])]
    value = pd.to_numeric(tr["TRANS_SHARES"], errors="coerce") * pd.to_numeric(tr["TRANS_PRICEPERSHARE"], errors="coerce")
    tr = tr.assign(buy=value.where(tr["TRANS_CODE"] == "P", 0.0), sell=value.where(tr["TRANS_CODE"] == "S", 0.0))
    t = tr.groupby("ACCESSION_NUMBER")[["buy", "sell"]].sum().reset_index().merge(sub, on="ACCESSION_NUMBER")
    return pd.DataFrame({"cik": pd.to_numeric(t["ISSUERCIK"]).astype(int),
                         "filed": pd.to_datetime(t["FILING_DATE"], format="%d-%b-%Y"),
                         "buy": t["buy"], "sell": t["sell"]})


# ------------------------------------------------------------------ signals on one day
def year_ago(filings: pd.DataFrame) -> pd.DataFrame:
    """Add last year's assets and share count, and the previous report's profit, to every row."""
    f = filings.sort_values(["ticker", "period_end", "filed"]).drop_duplicates(["ticker", "period_end"], keep="first")
    old = f[["ticker", "period_end", "assets", "shares", "filed"]].rename(
        columns={"assets": "assets_1y", "shares": "shares_1y", "filed": "filed_1y"})
    old["target"] = old["period_end"] + pd.Timedelta(days=365)
    m = pd.merge_asof(filings.sort_values("period_end"), old.drop(columns="period_end").sort_values("target"),
                      left_on="period_end", right_on="target", by="ticker",
                      direction="nearest", tolerance=pd.Timedelta(days=20))
    last = f[["ticker", "period_end", "income"]].rename(columns={"income": "income_prev"})
    last["target2"] = last["period_end"]
    m = pd.merge_asof(m.sort_values("period_end"), last.drop(columns="period_end").sort_values("target2"),
                      left_on="period_end", right_on="target2", by="ticker",
                      allow_exact_matches=False, tolerance=pd.Timedelta(days=110))
    return m.drop(columns=["target", "target2"]).sort_values("filed").reset_index(drop=True)


def accounting(filings_plus: pd.DataFrame, day, cap: pd.Series, splits: pd.DataFrame) -> pd.DataFrame:
    f = filings_plus[filings_plus["filed"] < day].drop_duplicates("ticker", keep="last").set_index("ticker")
    f = f[(day - f["period_end"]).dt.days <= G.STALE_AFTER]
    assets = f["assets"].where(f["assets"] > 0)
    split = pd.Series(1.0, index=f.index)
    for t in f.index.intersection(splits.columns):
        s = splits[t]
        s = s[(s > 0) & (s.index > f.at[t, "filed_1y"]) & (s.index <= f.at[t, "filed"])]
        split[t] = s.prod()
    issued = f["shares"] / (f["shares_1y"] * split) - 1
    out = pd.DataFrame(index=f.index)
    out["cash_backed_profit"] = (f["cash_flow"] - f["income"]) / assets       # low accruals
    out["slow_asset_growth"] = -(assets / f["assets_1y"].where(f["assets_1y"] > 0) - 1)
    out["buybacks"] = -issued.where(issued.abs() < 0.5)                        # bigger = bad data
    out["gross_profitability"] = f["gross"] / assets
    out["profit_surprise"] = (f["income"] - f["income_prev"]) / cap.reindex(f.index)
    return out


def news(reactions, events, insiders, day, cap: pd.Series, names) -> pd.DataFrame:
    out = pd.DataFrame(index=names)
    r = reactions[(reactions["known"] <= day) & (reactions["known"] > day - pd.Timedelta(days=100))]
    out["earnings_reaction"] = r.drop_duplicates("ticker", keep="last").set_index("ticker")["move"].reindex(names)
    e = events[(events["day"] < day) & (events["day"] > day - pd.Timedelta(days=365))]
    for kind, col in (("trouble", "no_trouble_reports"), ("people", "stable_leadership")):
        out[col] = -e.loc[e["kind"] == kind, "ticker"].value_counts().reindex(names).fillna(0).astype(float)
    i = insiders[(insiders["filed"] < day) & (insiders["filed"] > day - pd.Timedelta(days=182))]
    g = i.groupby("ticker")[["buy", "sell"]].sum().reindex(names).fillna(0)
    out["insider_net_buying"] = (g["buy"] - g["sell"]) / cap.reindex(names)
    out["insider_buyers"] = i[i["buy"] > 20_000].groupby("ticker").size().reindex(names).fillna(0).astype(float)
    return out


def patterns(prices: pd.DataFrame, e: int) -> pd.DataFrame:
    """Price patterns using rows up to and including position e."""
    p = prices.iloc[max(0, e - E.YEAR):e + 1]
    out = pd.DataFrame(index=prices.columns)
    out["one_month_reversal"] = -(p.iloc[-1] / p.iloc[-1 - E.MONTH] - 1)
    out["near_52w_high"] = p.iloc[-1] / p.max()
    out["no_price_spikes"] = -p.iloc[-E.MONTH:].pct_change(fill_method=None).max()
    # Same calendar month in earlier years: month that starts now, minus k years.
    past = [prices.iloc[s + E.MONTH] / prices.iloc[s] - 1
            for k in range(1, 6) if (s := e - k * E.YEAR) >= 0]
    out["same_month_history"] = pd.concat(past, axis=1).mean(axis=1, skipna=False) if len(past) >= 3 else np.nan
    return out
