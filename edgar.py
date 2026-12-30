"""Company financials from the SEC's EDGAR system, as they were known on each date.

Every number a company files carries the date it was filed. By using only numbers
filed before a given day, the backtest can score companies on what investors could
actually see then, including the original figures when they were later restated.
"""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

import numpy as np
import pandas as pd

import engine as E

FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{:010d}.json"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
VERSION = 2            # raise this when the parsing changes, so old cache files are ignored
MAX_AGE_DAYS = 7
STALE_AFTER = 270      # days since the period ended; older than this is not "current"

# Companies label the same thing differently. Tags are tried together or in order.
REVENUE = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
           "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
           "SalesRevenueGoodsNet", "RevenuesNetOfInterestExpense"]
INCOME = ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]
CASH_FLOW = ["NetCashProvidedByUsedInOperatingActivities",
             "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]
CAPEX = ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"]
EQUITY = ["StockholdersEquity",
          "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]
ASSETS = ["Assets"]
DEBT_TOTAL = ["LongTermDebt", "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities"]
DEBT_LONG = ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"]
DEBT_SHORT = ["LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent", "DebtCurrent"]
SHARES = ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]
GROSS = ["GrossProfit"]
COSTS = ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"]
FLOWS = REVENUE + INCOME + CASH_FLOW + CAPEX + GROSS + COSTS
SHARE_COUNTS = ["CommonStockSharesOutstanding", "EntityCommonStockSharesOutstanding"]
INSTANTS = EQUITY + ASSETS + DEBT_TOTAL + DEBT_LONG + DEBT_SHORT


# --------------------------------------------------------------------------
# Turning filings into numbers
# --------------------------------------------------------------------------
def _day(s: str) -> int:
    return date.fromisoformat(s).toordinal()


def trailing_year(periods: dict, end: int, slack: int = 10) -> float:
    """Total for the 12 months ending on day `end`, from {(start, end): value}.

    Companies report a full year in the 10-K but only year-to-date in 10-Qs, so:
    last full year + this year so far - the same stretch of last year.
    """
    at_end = [(e - s, s, v) for (s, e), v in periods.items() if abs(e - end) <= slack]
    for length, _, v in at_end:
        if 350 <= length <= 380:
            return v
    partial = [x for x in at_end if 60 <= x[0] < 350]
    if not partial:
        return np.nan
    length, start, ytd = max(partial)
    year = next((v for (s, e), v in periods.items()
                 if 350 <= e - s <= 380 and abs(e - start) <= slack), None)
    before = next((v for (s, e), v in periods.items()
                   if abs(e - (end - 365)) <= slack and abs((e - s) - length) <= slack), None)
    if year is not None and before is not None:
        return year + ytd - before
    # Otherwise add up four separate quarters.
    total = 0.0
    for k in range(4):
        q = next((v for (s, e), v in periods.items()
                  if 80 <= e - s <= 100 and abs(e - (end - round(91.25 * k))) <= slack), None)
        if q is None:
            return np.nan
        total += q
    return total


def _flow(known: dict, tags: list[str], end: int, largest: bool = False):
    """12-month total from the first tag that has one (or the largest, for revenue,
    where a narrower tag can cover only part of sales). Returns (value, tag)."""
    best, used = np.nan, None
    for tag in tags:
        if tag in known:
            v = trailing_year(known[tag], end)
            if np.isfinite(v) and (used is None or (largest and v > best)):
                best, used = v, tag
                if not largest:
                    break
    return best, used


def _instant(known: dict, tags: list[str], end: int) -> float:
    for tag in tags:
        near = [(e, v) for (_, e), v in known.get(tag, {}).items() if abs(e - end) <= 10]
        if near:
            return max(near)[1]
    return np.nan


def _latest_shares(known: dict, end: int) -> float:
    for tag in SHARES:
        near = [(e, -(e - s), v) for (s, e), v in known.get(tag, {}).items() if abs(e - end) <= 10 and v > 0]
        if near:
            return max(near)[2]       # shortest period ending latest = most current count
    for tag in SHARE_COUNTS:
        near = [(e, v) for (_, e), v in known.get(tag, {}).items() if -10 <= e - end <= 120 and v > 0]
        if near:
            return max(near)[1]
    return np.nan


def parse_facts(doc: dict) -> list[dict]:
    """One row per 10-K/10-Q: the company's figures as known on that filing date."""
    facts = doc.get("facts") or {}
    gaap, dei = facts.get("us-gaap", {}), facts.get("dei", {})
    events: dict[str, list] = {}
    report_days = set()

    def add(source, tag, unit):
        for x in source.get(tag, {}).get("units", {}).get(unit, []):
            if x.get("val") is None or not x.get("form", "").startswith(("10-K", "10-Q", "8-K")):
                continue
            end = _day(x["end"])
            start = _day(x["start"]) if x.get("start") else end
            events.setdefault(x["filed"], []).append((tag, start, end, float(x["val"])))
            if x["form"].startswith(("10-K", "10-Q")):
                report_days.add(x["filed"])

    for tag in FLOWS + INSTANTS:
        add(gaap, tag, "USD")
    for tag in SHARES + SHARE_COUNTS[:1]:
        add(gaap, tag, "shares")
    add(dei, "EntityCommonStockSharesOutstanding", "shares")

    known: dict[str, dict] = {}
    rows, newest = [], 0
    for filed in sorted(events):
        for tag, s, e, v in events[filed]:
            known.setdefault(tag, {})[(s, e)] = v       # later filings replace earlier ones
        if filed not in report_days:
            continue
        end = max((e for tag in INCOME + ASSETS for (_, e) in known.get(tag, {}) if e <= _day(filed)), default=0)
        if end == 0 or end < newest:
            continue
        newest = end
        rev, tag = _flow(known, REVENUE, end, largest=True)
        same = [tag] if tag else []
        rev1 = _flow(known, same, end - 365)[0]
        if np.isnan(rev1):                                # the company changed labels that year
            rev1 = _flow(known, REVENUE, end - 365, largest=True)[0]
        rev2 = _flow(known, same, end - 730)[0]
        if np.isnan(rev2):
            rev2 = _flow(known, REVENUE, end - 730, largest=True)[0]
        ni, ni_tag = _flow(known, INCOME, end)
        ni1 = _flow(known, [ni_tag] if ni_tag else [], end - 365)[0]
        gross = _flow(known, GROSS, end)[0]
        if np.isnan(gross):
            gross = rev - _flow(known, COSTS, end)[0]
        debt = _instant(known, DEBT_TOTAL, end)
        if np.isnan(debt):
            debt = _instant(known, DEBT_LONG, end)
            short = _instant(known, DEBT_SHORT, end)
            debt = debt + (0 if np.isnan(short) else short)
        rows.append({
            "filed": filed, "period_end": date.fromordinal(end).isoformat(),
            "revenue": rev, "revenue_1y": rev1, "revenue_2y": rev2, "income": ni, "income_1y": ni1,
            "cash_flow": _flow(known, CASH_FLOW, end)[0], "capex": _flow(known, CAPEX, end)[0],
            "equity": _instant(known, EQUITY, end), "assets": _instant(known, ASSETS, end),
            "debt": debt, "gross": gross, "shares": _latest_shares(known, end)})
    return rows


# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------
class Sec:
    """Polite SEC client: identifies itself and stays under their 10-a-second limit."""

    def __init__(self, email: str):
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email or ""):
            raise ValueError("The SEC asks apps to identify themselves. Enter a valid email address.")
        self.headers = {"User-Agent": f"Personal stock screener {email}", "Accept-Encoding": "gzip, deflate"}
        self.lock, self.next_at = threading.Lock(), 0.0

    def get(self, url: str):
        """Parsed JSON, or None if the SEC has no such file."""
        return self._fetch(url, lambda r: r.json())

    def get_bytes(self, url: str):
        return self._fetch(url, lambda r: r.content)

    def _fetch(self, url: str, read):
        import requests
        for attempt in range(4):
            with self.lock:
                wait = self.next_at - time.monotonic()
                self.next_at = max(self.next_at, time.monotonic()) + 0.14
            if wait > 0:
                time.sleep(wait)
            try:
                r = requests.get(url, headers=self.headers, timeout=60)
                if r.status_code == 404:
                    return None
                if r.ok:
                    return read(r)
            except (requests.RequestException, ValueError):
                pass
            time.sleep(2 ** (attempt + 1))
        raise RuntimeError("The SEC website is refusing or dropping requests.")


def load_ciks(universe: pd.DataFrame, sec: Sec) -> pd.Series:
    """SEC company number for each ticker."""
    cik = universe["cik"].copy()
    if cik.isna().any():
        path = E.CACHE / "sec_tickers.json"
        if not path.exists() or time.time() - path.stat().st_mtime > 30 * 86400:
            doc = sec.get(TICKERS_URL)
            if doc:
                path.write_text(json.dumps(doc))
        if path.exists():
            book = {r["ticker"].replace(".", "-"): r["cik_str"] for r in json.loads(path.read_text()).values()}
            cik = cik.fillna(pd.Series({t: book.get(t) for t in cik.index}, dtype="float64"))
    return cik.dropna().astype(int)


def load_filings(universe: pd.DataFrame, email: str, progress=None, workers: int = 4) -> pd.DataFrame:
    """Every company's filing history, one row per report. Cached for a week."""
    E.CACHE.mkdir(exist_ok=True)
    folder = E.CACHE / "edgar"
    folder.mkdir(exist_ok=True)
    sec = Sec(email)
    ciks = load_ciks(universe, sec)
    stop = threading.Event()

    def one(cik):
        path = folder / f"{cik}.json"
        old = json.loads(path.read_text()) if path.exists() else None
        if old and old["version"] == VERSION and time.time() - path.stat().st_mtime < MAX_AGE_DAYS * 86400:
            return old["rows"]
        if stop.is_set():
            return old["rows"] if old else None
        doc = sec.get(FACTS_URL.format(cik))
        rows = parse_facts(doc) if doc else []
        path.write_text(json.dumps({"version": VERSION, "rows": rows}))
        return rows

    todo, got, failures = sorted(set(ciks)), {}, 0
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(one, c): c for c in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                got[futures[fut]] = fut.result()
            except Exception:
                failures += 1
                if failures >= 8 and failures > 0.5 * i:
                    stop.set()               # blocked: stop knocking
            if progress:
                progress(i / len(todo), f"Reading SEC filings ({i} of {len(todo)})")
    if stop.is_set() and not any(got.values()):
        raise RuntimeError("The SEC website is refusing requests. Wait 15 minutes and try again.")
    return to_table({t: got.get(c) for t, c in ciks.items()})


def to_table(rows_by_ticker: dict) -> pd.DataFrame:
    parts = [pd.DataFrame(r).assign(ticker=t) for t, r in rows_by_ticker.items() if r]
    if not parts:
        return pd.DataFrame(columns=["ticker", "filed", "period_end"])
    out = pd.concat(parts, ignore_index=True)
    out["filed"], out["period_end"] = pd.to_datetime(out["filed"]), pd.to_datetime(out["period_end"])
    nums = out.columns.difference(["ticker", "filed", "period_end"])
    out[nums] = out[nums].astype(float)
    return out.sort_values("filed", kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------
# Ratios on a given date
# --------------------------------------------------------------------------
def ratios_on(filings: pd.DataFrame, day: pd.Timestamp, close: pd.Series, splits: pd.DataFrame) -> pd.DataFrame:
    """Same columns the scorer uses, from filings made BEFORE `day`.

    `close` is that day's price adjusted for every later split, so the reported share
    count is adjusted by the same splits. The two cancel out and give the true market value.
    """
    f = filings[filings["filed"] < day].drop_duplicates("ticker", keep="last").set_index("ticker")
    f = f[(day - f["period_end"]).dt.days <= STALE_AFTER]
    out = pd.DataFrame(index=f.index)
    if f.empty:
        return out
    factor = pd.Series(1.0, index=f.index)
    for t in f.index.intersection(splits.columns):
        later = splits.loc[splits.index > f.at[t, "filed"], t]
        factor[t] = later[later > 0].prod()
    cap = f["shares"] * factor * close.reindex(f.index)
    cap = cap.where(cap > 5e7)
    pos = lambda x: x.where(x > 0)
    growth = lambda now, then: (now / pos(then) - 1)
    out["market_cap"] = cap
    out["roe"] = f["income"] / pos(f["equity"])
    out["roa"] = f["income"] / pos(f["assets"])
    out["profit_margin"] = f["income"] / pos(f["revenue"])
    out["debt_to_equity"] = f["debt"] / pos(f["equity"]) * 100
    out["earnings_yield"] = f["income"] / cap
    out["fcf_yield"] = (f["cash_flow"] - f["capex"]) / cap
    # A yield beyond +/-100% means the share count or units are wrong, not a bargain.
    for c in ("earnings_yield", "fcf_yield"):
        out[c] = out[c].where(out[c].abs() < 1)
    out["revenue_growth"] = growth(f["revenue"], f["revenue_1y"])
    out["earnings_growth"] = growth(f["income"], f["income_1y"])
    out["growth_change"] = out["revenue_growth"] - growth(f["revenue_1y"], f["revenue_2y"])
    out["earnings_up"] = (f["income"] > f["income_1y"]).astype(float).where(f["income"].notna() & f["income_1y"].notna())
    out["last_filed"] = f["filed"].dt.strftime("%Y-%m-%d")
    return out


def blend(yahoo: pd.DataFrame, sec: pd.DataFrame) -> pd.DataFrame:
    """SEC figures where they exist, Yahoo's only to fill gaps.

    EV/EBITDA is dropped so the live score uses the same recipe the backtest tests.
    """
    if not len(sec):
        return yahoo
    out = sec.combine_first(yahoo.drop(columns=["ev_ebitda"], errors="ignore"))
    out["source"] = np.where(out.index.isin(sec.index), "SEC", "Yahoo")
    return out
