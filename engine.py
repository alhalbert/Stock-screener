"""Stock screener engine: data, scoring, portfolio construction, backtest.

Nothing here predicts prices. It ranks companies on traits that have been
associated with higher average returns, then tests that ranking on history.
"""
from __future__ import annotations

import io
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import industry as I

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
PICKS = HERE / "saved_picks"
BENCHMARK = "SPY"
CONSTITUENTS_URL = (
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/"
    "main/data/constituents.csv"
)
NASDAQ100_URL = ("https://raw.githubusercontent.com/Gary-Strauss/NASDAQ100_Constituents/"
                 "master/data/nasdaq100_constituents.csv")
DOW_URL = "https://raw.githubusercontent.com/yfiua/index-constituents/main/docs/constituents-dowjones.csv"
NASDAQ_ALL_URL = ("https://raw.githubusercontent.com/rreichel3/US-Stock-Symbols/"
                  "main/nasdaq/nasdaq_full_tickers.json")
SP, NDX, DOW, NASDAQ = "S&P 500", "Nasdaq-100", "Dow 30", "Other Nasdaq over $2B"
MARKETS = [SP, NDX, DOW, NASDAQ]
FUNDS = {SP: "SPY", NDX: "QQQ", DOW: "DIA", NASDAQ: "QQQ"}
MIN_CAP, MIN_PRICE = 2e9, 5.0

# Nasdaq's and Yahoo's sector names, translated to the S&P (GICS) names.
SECTORS = {
    "Technology": "Information Technology", "Finance": "Financials",
    "Financial Services": "Financials", "Healthcare": "Health Care",
    "Consumer Cyclical": "Consumer Discretionary", "Consumer Defensive": "Consumer Staples",
    "Basic Materials": "Materials", "Telecommunications": "Communication Services",
}
GICS = {"Information Technology", "Financials", "Health Care", "Consumer Discretionary",
        "Consumer Staples", "Materials", "Communication Services", "Industrials", "Energy",
        "Utilities", "Real Estate"}
MONTH = 21   # trading days
YEAR = 252

# Default weight of each group of traits in the overall score.
# These are round numbers chosen up front, NOT tuned to make the backtest look good.
AVERAGE = "Average stock on your list"
FUND_NAMES = {"SPY": "S&P 500 fund (SPY)", "QQQ": "Nasdaq-100 fund (QQQ)", "DIA": "Dow fund (DIA)"}
DEFAULT_WEIGHTS = {"Momentum": 30, "Quality": 25, "Value": 20, "Growth": 15, "Stability": 10,
                   "Industry trend": 15, "Outside forecasts": 5}
PRICE_GROUPS = ("Momentum", "Stability", "Industry trend")
INDUSTRY_GROUPS = ("Industry trend", "Outside forecasts")

# (column, group, +1 if higher is better / -1 if lower is better)
METRICS = [
    ("mom_12_1", "Momentum", 1),
    ("mom_6_1", "Momentum", 1),
    ("vs_200d", "Momentum", 1),
    ("vol_1y", "Stability", -1),
    ("max_dd_1y", "Stability", 1),        # drawdowns are negative, so higher = milder
    ("roe", "Quality", 1),
    ("roa", "Quality", 1),
    ("profit_margin", "Quality", 1),
    ("debt_to_equity", "Quality", -1),
    ("earnings_yield", "Value", 1),
    ("fcf_yield", "Value", 1),
    ("ev_ebitda", "Value", -1),
    ("revenue_growth", "Growth", 1),
    ("earnings_growth", "Growth", 1),
]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def _now_ny() -> datetime:
    return datetime.now(ZoneInfo("America/New_York"))


def _today() -> str:
    return _now_ny().strftime("%Y-%m-%d")


def _fetch_list(name: str, url: str, must_contain: str, days: int = 7) -> str:
    """Download a membership list; fall back to the last copy, then the bundled one."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / name
    if not (path.exists() and time.time() - path.stat().st_mtime < days * 86400):
        try:
            import requests
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            if must_contain not in r.text[:1000]:
                raise ValueError(f"unexpected format in {name}")
            path.write_text(r.text, encoding="utf-8")
        except Exception:
            if not path.exists():
                bundled = HERE / "lists" / name
                if not bundled.exists():
                    raise
                return bundled.read_text(encoding="utf-8")
    return path.read_text(encoding="utf-8")


def load_universe(include_nasdaq: bool = False) -> pd.DataFrame:
    """Index = Yahoo ticker; name, sector, industry, added, and a True/False column per market.

    The S&P 500, Nasdaq-100 and Dow are always loaded together, so each company is
    ranked against a full sector even when you only want picks from the Dow.
    """
    return combine_universe(
        _fetch_list("sp500.csv", CONSTITUENTS_URL, "GICS Sector"),
        _fetch_list("nasdaq100.csv", NASDAQ100_URL, "Ticker"),
        _fetch_list("dow30.csv", DOW_URL, "Symbol"),
        _fetch_list("nasdaq_all.json", NASDAQ_ALL_URL, "marketCap") if include_nasdaq else None)


def combine_universe(sp500: str, ndx: str, dow: str, nasdaq: str | None = None) -> pd.DataFrame:
    fix = lambda x: x.astype(str).str.strip().str.replace(r"[./]", "-", regex=True)
    u = parse_universe(sp500)
    sp_names = set(u.index)

    n = pd.read_csv(io.StringIO(ndx), keep_default_na=False)
    n = pd.DataFrame({"ticker": fix(n["Ticker"]), "name": n["Company"],
                      "sector": n["GICS_Sector"].replace(SECTORS),
                      "industry": n["GICS_Sub_Industry"], "added": pd.NaT, "cik": np.nan}).set_index("ticker")
    ndx_names = set(n.index)
    parts = [u, n[~n.index.isin(u.index)]]

    if nasdaq:
        x = pd.DataFrame(json.loads(nasdaq))
        cap = pd.to_numeric(x["marketCap"], errors="coerce")
        price = pd.to_numeric(x["lastsale"].str.replace(r"[$,]", "", regex=True), errors="coerce")
        # Keep ordinary companies: no bonds, preferreds, warrants, funds or blank-check shells.
        junk = x["name"].str.contains(
            r"warrant|\bunits?\b|\brights?\b|preferred|preference|notes|\bETF\b|acquisition|%", case=False)
        x = x[(cap >= MIN_CAP) & (price >= MIN_PRICE) & ~junk]
        x = pd.DataFrame({
            "ticker": fix(x["symbol"]),
            "name": x["name"].str.replace(
                r"\s+(Class [A-Z]\b|Common S|Ordinary S|American Dep|Subordinate|Capital Stock|ADS\b).*$",
                "", regex=True),
            "sector": x["sector"].replace(SECTORS), "industry": x["industry"],
            "added": pd.NaT, "cik": np.nan}).set_index("ticker")
        parts.append(x[~x.index.isin(sp_names | ndx_names)])

    out = pd.concat(parts)
    out = out[~out.index.duplicated()]
    out["cik"] = out["cik"].astype(float)
    out["added"] = pd.to_datetime(out["added"])
    dow_names = set(fix(pd.read_csv(io.StringIO(dow))["Symbol"]))
    out[SP] = out.index.isin(sp_names)
    out[NDX] = out.index.isin(ndx_names)
    out[DOW] = out.index.isin(dow_names)
    out[NASDAQ] = ~(out[SP] | out[NDX] | out[DOW])
    return out


def refine_sectors(universe: pd.DataFrame, fundamentals: pd.DataFrame) -> pd.DataFrame:
    """Outside the S&P 500, prefer Yahoo's sector: Nasdaq's own labels are rough."""
    u = universe.copy()
    if "yahoo_sector" in fundamentals:
        y = fundamentals["yahoo_sector"].replace(SECTORS).reindex(u.index)
        use = ~u[SP] & y.isin(GICS)
        u.loc[use, "sector"] = y[use]
    u.loc[~u["sector"].isin(GICS), "sector"] = "Other"
    return u


def in_markets(universe: pd.DataFrame, markets: list[str]) -> pd.Index:
    return universe.index[universe[list(markets)].any(axis=1)]


def benchmark_for(markets: list[str]) -> str:
    """Judge Nasdaq picks against a Nasdaq fund and Dow picks against a Dow fund."""
    funds = {FUNDS[m] for m in markets}
    return funds.pop() if len(funds) == 1 else BENCHMARK


def parse_universe(text: str) -> pd.DataFrame:
    raw = pd.read_csv(io.StringIO(text))
    u = pd.DataFrame({
        "ticker": raw["Symbol"].str.replace(".", "-", regex=False),
        "name": raw["Security"],
        "sector": raw["GICS Sector"],
        "industry": raw["GICS Sub-Industry"],
        "added": pd.to_datetime(raw["Date added"], errors="coerce"),
        "cik": pd.to_numeric(raw["CIK"], errors="coerce") if "CIK" in raw else np.nan,
    })
    return u.drop_duplicates("ticker").set_index("ticker")


def drop_unfinished_day(prices: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """Yahoo includes a live, partial bar while the market is open. Ignore it."""
    now = now or _now_ny()
    if len(prices) and prices.index[-1].date() == now.date() and (now.hour, now.minute) < (16, 15):
        return prices.iloc[:-1]
    return prices


def load_prices(tickers: list[str], years: int = 10, progress=None) -> dict:
    """Daily prices, cached for the day.

    prices: adjusted for splits and dividends (what you'd actually have earned)
    close:  adjusted for splits only (needed for market value)
    splits: share splits by date
    """
    import yfinance as yf
    CACHE.mkdir(exist_ok=True)
    wanted = sorted(set(tickers))
    tag = f"{years}y_{'big' if len(wanted) > 700 else 'std'}"
    paths = {k: CACHE / f"{k}_{tag}.parquet" for k in ("prices", "close", "splits")}
    stamp = CACHE / f"prices_{tag}.json"
    after_close = (_now_ny().hour, _now_ny().minute) >= (16, 15)
    key = {"day": _today(), "after_close": after_close, "tickers": wanted}
    if stamp.exists() and all(p.exists() for p in paths.values()) and json.loads(stamp.read_text()) == key:
        return {k: pd.read_parquet(p) for k, p in paths.items()}

    def fetch(chunk):
        for attempt in range(3):
            try:
                df = yf.download(chunk, period=f"{years}y", auto_adjust=False, actions=True,
                                 progress=False, group_by="column", threads=True)
                if df is not None and len(df):
                    none = pd.DataFrame(index=df.index)
                    return (df["Adj Close"], df["Close"],
                            df["Stock Splits"] if "Stock Splits" in df.columns.get_level_values(0) else none)
            except Exception:
                pass
            time.sleep(3 * (attempt + 1))
        return None

    parts, size = [], 60
    for i in range(0, len(wanted), size):
        parts.append(fetch(wanted[i:i + size]))
        if progress:
            progress(min(1.0, (i + size) / len(wanted)), "Downloading price history")
    good = lambda: {t for p in parts if p for t in p[0].columns if p[0][t].notna().any()}
    missing = sorted(set(wanted) - good())
    if missing and len(missing) < len(wanted):
        for i in range(0, len(missing), size):
            parts.append(fetch(missing[i:i + size]))
    parts = [p for p in parts if p]
    if not parts:
        raise RuntimeError(
            "Yahoo Finance returned no prices. It sometimes blocks heavy use: "
            "wait 15 minutes, check your connection, or run: pip install -U yfinance")
    adj, close, splits = (pd.concat([p[k].loc[:, p[k].notna().any()] for p in parts], axis=1) for k in range(3))
    prices = clean_prices(adj)
    close = _tidy(close).reindex(index=prices.index).ffill(limit=5)
    splits = _tidy(splits).fillna(0)
    splits = splits.loc[(splits > 0).any(axis=1), (splits > 0).any()]
    out = {"prices": prices, "close": close.reindex(columns=prices.columns), "splits": splits}
    for k, p in paths.items():
        out[k].to_parquet(p)
    # Only treat the download as complete if nearly everything arrived.
    if prices.shape[1] >= 0.95 * len(wanted):
        stamp.write_text(json.dumps(key))
    return out


def _tidy(x: pd.DataFrame) -> pd.DataFrame:
    x = x.copy()
    x.index = pd.DatetimeIndex(x.index).tz_localize(None).normalize()
    x = x[~x.index.duplicated(keep="last")].sort_index()
    x = x.loc[:, ~x.columns.duplicated()]
    x.columns.name = None
    return x


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    prices = drop_unfinished_day(_tidy(prices))
    prices = prices.where(prices > 0)
    prices = prices[prices.notna().mean(axis=1) > 0.3]   # drop holiday/glitch rows
    prices = prices.dropna(axis=1, how="all")
    return prices.ffill(limit=5)


def _num(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def parse_info(info: dict) -> dict:
    """Turn Yahoo's company snapshot into the ratios we score."""
    g = lambda k: _num(info.get(k))
    price = g("currentPrice")
    if np.isnan(price):
        price = g("regularMarketPrice")
    cap = g("marketCap")
    eps = g("forwardEps")
    if np.isnan(eps):
        eps = g("trailingEps")
    ev_ebitda = g("enterpriseToEbitda")
    fcf = g("freeCashflow")
    # Foreign companies report in euros, yuan etc. while the share price is in dollars.
    # Dividing one by the other gives nonsense, so leave those ratios blank.
    own, quote = info.get("financialCurrency"), info.get("currency")
    if own and quote and own != quote:
        eps = ev_ebitda = fcf = np.nan
    ts = _num(info.get("earningsTimestampStart") or info.get("earningsTimestamp"))
    return {
        "yahoo_sector": info.get("sector"),
        "market_cap": cap,
        "roe": g("returnOnEquity"),
        "roa": g("returnOnAssets"),
        "profit_margin": g("profitMargins"),
        "debt_to_equity": g("debtToEquity"),
        "earnings_yield": eps / price if price > 0 else np.nan,
        "fcf_yield": fcf / cap if cap > 0 else np.nan,
        # A negative multiple means negative EBITDA, which is not "cheap".
        "ev_ebitda": ev_ebitda if ev_ebitda > 0 else np.nan,
        "revenue_growth": g("revenueGrowth"),
        "earnings_growth": g("earningsGrowth"),
        "analyst_target": g("targetMeanPrice"),
        "analysts": g("numberOfAnalystOpinions"),
        "next_earnings": (datetime.fromtimestamp(ts, ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
                          if np.isfinite(ts) else None),
    }


def load_fundamentals(tickers: list[str], progress=None, workers: int = 4) -> pd.DataFrame:
    """One Yahoo request per company, cached for the day and resumable."""
    import yfinance as yf
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"fundamentals_v2_{_today()}.json"
    have = json.loads(path.read_text()) if path.exists() else {}
    todo = [t for t in tickers if t not in have]

    def one(t):
        for attempt in range(3):
            try:
                info = yf.Ticker(t).info
                if info and info.get("marketCap"):
                    return t, parse_info(info)
            except Exception:
                pass
            time.sleep(2 * (attempt + 1))
        return t, None

    with ThreadPoolExecutor(workers) as pool:
        for i, fut in enumerate(as_completed([pool.submit(one, t) for t in todo]), 1):
            t, row = fut.result()
            if row:
                have[t] = row
            if i % 25 == 0 or i == len(todo):
                path.write_text(json.dumps(have))
            if progress:
                progress(i / len(todo), f"Reading company financials ({i} of {len(todo)})")
    return pd.DataFrame.from_dict({t: have[t] for t in tickers if t in have}, orient="index")


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def price_factors(prices: pd.DataFrame) -> pd.DataFrame:
    """Price-based traits, using only the rows supplied (so no peeking ahead)."""
    p = prices.iloc[-(YEAR + 1):]
    out = pd.DataFrame(index=prices.columns)
    if len(p) < YEAR + 1:
        return out.reindex(columns=["mom_12_1", "mom_6_1", "vs_200d", "vol_1y", "max_dd_1y"])
    # Skip the latest month: very recent winners tend to give some back.
    out["mom_12_1"] = p.iloc[-1 - MONTH] / p.iloc[0] - 1
    out["mom_6_1"] = p.iloc[-1 - MONTH] / p.iloc[-1 - 6 * MONTH] - 1
    out["vs_200d"] = p.iloc[-1] / p.iloc[-200:].mean() - 1
    out["vol_1y"] = p.pct_change(fill_method=None).std() * np.sqrt(YEAR)
    out["max_dd_1y"] = (p / p.cummax() - 1).min()
    enough = p.notna().sum() >= 0.95 * len(p)
    return out.where(enough & p.iloc[-1].notna() & p.iloc[0].notna())


def score(factors: pd.DataFrame, sector: pd.Series, weights: dict,
          extra: pd.DataFrame | None = None) -> pd.DataFrame:
    """0-100 score per group and overall. 50 = typical for that sector.

    Each trait is ranked only against companies in the same sector, so a bank is
    compared with banks. Ranks also stop one freak number from dominating.
    `extra` holds ready-made industry scores, which compare industries with each other.
    """
    sector = sector.reindex(factors.index)
    f = factors.copy()
    # These ratios don't mean anything useful for banks and insurers.
    for col in ("debt_to_equity", "fcf_yield", "ev_ebitda"):
        if col in f:
            f.loc[sector == "Financials", col] = np.nan

    groups: dict[str, list] = {}
    for col, group, sign in METRICS:
        if col not in f or f[col].notna().sum() == 0:
            continue
        x = f[col].astype(float) * sign
        by = x.groupby(sector)
        n = by.transform("count")
        ranked = (by.rank() - 0.5) / n * 100
        groups.setdefault(group, []).append(ranked.where(n >= 3))

    out = pd.DataFrame(index=f.index)
    for g in weights:
        if g in groups:
            out[g] = pd.concat(groups[g], axis=1).mean(axis=1)
    own = [g for g in weights if g in out and weights[g] > 0]
    for g in INDUSTRY_GROUPS:
        if extra is not None and g in extra and weights.get(g, 0) > 0 and extra[g].notna().any():
            out[g] = extra[g].reindex(out.index)
    used = [g for g in weights if g in out and weights[g] > 0]
    if not own:
        out["score"] = np.nan
        return out
    w = pd.Series({g: weights[g] for g in used}, dtype=float)
    w /= w.sum()
    # Coverage counts the company's own data only: an industry score alone isn't enough.
    out["coverage"] = (out[own].notna() * w[own]).sum(axis=1) / w[own].sum()
    out["score"] = (out[used].fillna(50) * w).sum(axis=1)
    out.loc[out["coverage"] < 0.6, "score"] = np.nan   # too little data to judge
    return out


def warnings_for(row: pd.Series, today: pd.Timestamp | None = None) -> list[str]:
    today = today or pd.Timestamp(_today())
    w = []
    if row.get("vs_200d", 0) < 0:
        w.append("Downtrend")
    if row.get("vol_1y", 0) > 0.50:
        w.append("Very volatile")
    if row.get("max_dd_1y", 0) < -0.40:
        w.append("Fell 40%+ this past year")
    if row.get("earnings_yield", 1) < 0:
        w.append("Expected to lose money")
    if row.get("debt_to_equity", 0) > 250 and row.get("sector") != "Financials":
        w.append("Heavy debt")
    if row.get("revenue_growth", 0) < -0.05:
        w.append("Shrinking sales")
    e = pd.to_datetime(row.get("next_earnings"), errors="coerce")
    if pd.notna(e) and 0 <= (e - today).days <= 14:
        w.append("Earnings within 2 weeks")
    return w


def industry_extra(factors, universe, outlook=None) -> pd.DataFrame:
    sec, ind = universe["sector"].reindex(factors.index), universe["industry"].reindex(factors.index)
    out = pd.DataFrame({"Industry trend": I.industry_scores(factors, sec, ind)})
    if outlook is not None:
        out["Outside forecasts"] = I.outlook_scores(outlook, sec, ind)
    return out


def build_table(universe, prices, fundamentals, weights, pick_from=None, outlook=None) -> pd.DataFrame:
    """Every company scored against its whole sector, then narrowed to pick_from."""
    names = [t for t in universe.index if t in prices]
    f = price_factors(prices[names])
    if fundamentals is not None and len(fundamentals):
        f = f.join(fundamentals)
    s = score(f, universe["sector"], weights, industry_extra(f, universe, outlook))
    t = universe.loc[names, ["name", "sector", "industry"]].join(s).join(f)
    t["price"] = prices[names].iloc[-1]
    if "analyst_target" in t:
        t["analyst_upside"] = t["analyst_target"] / t["price"] - 1
    t = t[t["score"].notna()].copy()
    t["warnings"] = [", ".join(warnings_for(r)) for _, r in t.iterrows()]
    n_warn = t["warnings"].str.count(",") + (t["warnings"] != "")
    pct = t.groupby("sector")["score"].rank(pct=True)
    up = t["vs_200d"] > 0
    t["flag"] = np.select(
        [(pct >= 0.90) & up & (n_warn <= 1), (pct >= 0.75) & up],
        ["Flagged", "Watch"], default="")
    if pick_from is not None:
        t = t[t.index.isin(pick_from)]
    return t.sort_values("score", ascending=False)


# --------------------------------------------------------------------------
# Portfolio
# --------------------------------------------------------------------------
@dataclass
class Rules:
    n_stocks: int = 22
    max_stock: float = 0.08
    max_sector: float = 0.20
    max_correlation: float = 0.80


def cap_weights(raw: pd.Series, sector: pd.Series, max_stock: float, max_sector: float) -> pd.Series:
    """Scale to 100% while respecting both caps. Anything that can't fit stays in cash."""
    raw = raw / raw.sum()
    sector = sector.reindex(raw.index)
    w = pd.Series(0.0, index=raw.index)
    for _ in range(500):
        left = 1 - w.sum()
        sec_room = max_sector - w.groupby(sector).sum()
        room = np.minimum(max_stock - w, sector.map(sec_room))
        open_ = room > 1e-9
        if left < 1e-9 or not open_.any():
            break
        want = raw.where(open_, 0.0)
        want = want / want.sum() * left
        want = np.minimum(want, (max_stock - w).clip(lower=0))
        sec_want = want.groupby(sector).sum()
        shrink = (sec_room.clip(lower=0) / sec_want.where(sec_want > 0)).clip(upper=1).fillna(1)
        w += want * sector.map(shrink)
    return w


def choose(scores: pd.Series, sector: pd.Series, returns_1y: pd.DataFrame,
           vol: pd.Series, rules: Rules) -> pd.Series:
    """Best company from every sector first, then the best of the rest.

    Skips a company that moves almost in lockstep with one already chosen, and
    gives steadier stocks somewhat larger positions (inverse volatility).
    """
    ranked = scores.dropna().sort_values(ascending=False)
    ranked = ranked[ranked.index.isin(vol.dropna().index)]
    if ranked.empty:
        return pd.Series(dtype=float)
    sec = sector.reindex(ranked.index)
    per_sector = max(1, int(np.ceil(rules.max_sector * rules.n_stocks)))
    corr = returns_1y[ranked.index].corr()
    picked: list[str] = []
    count: dict[str, int] = {}

    def ok(t):
        if count.get(sec[t], 0) >= per_sector:
            return False
        return not picked or corr.loc[t, picked].max() <= rules.max_correlation

    def take(t):
        picked.append(t)
        count[sec[t]] = count.get(sec[t], 0) + 1

    leaders = sorted(sec.unique(), key=lambda s: -ranked[sec == s].iloc[0])
    for s in leaders:
        if len(picked) >= rules.n_stocks:
            break
        t = next((t for t in ranked.index[sec == s] if ok(t)), None)
        if t:
            take(t)
    for t in ranked.index:
        if len(picked) >= rules.n_stocks:
            break
        if t not in picked and ok(t):
            take(t)
    inv = 1 / vol[picked].clip(lower=0.05)
    return cap_weights(inv, sec[picked], rules.max_stock, rules.max_sector)


def fit_rules(rules: Rules, available: int) -> Rules:
    """Picking 22 of the Dow's 30 isn't picking. Never hold more than half the list."""
    return replace(rules, n_stocks=max(1, min(rules.n_stocks, available // 2)))


def build_portfolio(table: pd.DataFrame, prices: pd.DataFrame, rules: Rules) -> pd.DataFrame:
    # Live picks skip stocks in a downtrend, unless that leaves too few to diversify.
    pool = table[table["vs_200d"] > 0]
    if len(pool) < rules.n_stocks or pool["sector"].nunique() < 0.7 * table["sector"].nunique():
        pool = table
    r = prices[pool.index].iloc[-YEAR - 1:].pct_change(fill_method=None)
    w = choose(pool["score"], pool["sector"], r, pool["vol_1y"], rules)
    p = table.loc[w.index].copy()
    p.insert(0, "weight", w)
    return p.sort_values("weight", ascending=False)


# --------------------------------------------------------------------------
# Backtest
# --------------------------------------------------------------------------
def _perf(value: pd.Series) -> dict:
    r = value.pct_change().dropna()
    yrs = (value.index[-1] - value.index[0]).days / 365.25
    vol = r.std() * np.sqrt(YEAR)
    cagr = (value.iloc[-1] / value.iloc[0]) ** (1 / yrs) - 1
    return {"Yearly return": cagr, "Volatility": vol,
            "Return / risk": r.mean() * YEAR / vol if vol > 0 else np.nan,
            "Worst drop": (value / value.cummax() - 1).min(),
            "$10,000 became": 10000 * value.iloc[-1] / value.iloc[0]}


def _versus(value: pd.Series, bench: pd.Series) -> dict:
    """Monthly comparison. |t| below 2 means luck is a reasonable explanation."""
    m = pd.concat([value, bench], axis=1).resample("ME").last().pct_change().dropna()
    a, b = m.iloc[:, 0], m.iloc[:, 1]
    d = a - b
    half = len(d) // 2
    beta = np.cov(a, b)[0, 1] / b.var()
    return {"extra_per_year": d.mean() * 12, "t_stat": d.mean() / (d.std() / np.sqrt(len(d))),
            "beta": beta, "months_won": (d > 0).mean(), "months": len(d),
            "first_half": d.iloc[:half].mean() * 12, "second_half": d.iloc[half:].mean() * 12}


def backtest(prices: pd.DataFrame, universe: pd.DataFrame, weights: dict, rules: Rules,
             cost_bps: float = 10, n_random: int = 500, seed: int = 0, progress=None,
             pick_from=None, benchmark: str = BENCHMARK, filings=None, close=None, splits=None) -> dict:
    """Walk forward month by month, deciding only with data available at the time.

    With SEC filings it tests every group except outside forecasts, using only
    reports filed before each date. Without them it tests price-based groups only.
    Outside forecasts are never tested: today's forecasts didn't exist back then.
    Decide at month-end close, trade at the NEXT day's close, pay costs on turnover.
    """
    use_sec = filings is not None and len(filings) > 0
    tested = [g for g in weights if g != "Outside forecasts"] if use_sec else list(PRICE_GROUPS)
    w_test = {g: weights.get(g, 0) for g in tested}
    if sum(v for g, v in w_test.items() if g not in INDUSTRY_GROUPS) == 0:
        w_test = {g: DEFAULT_WEIGHTS[g] for g in tested}
    names = [t for t in universe.index if t in prices and t not in FUNDS.values()]
    allowed = set(names if pick_from is None else pick_from)
    px = prices[names]
    filled = px.ffill()          # a stock that stops trading sits at its last price
    sector, added = universe["sector"], universe["added"]
    idx = px.index
    ends = pd.Series(np.arange(len(idx)), index=idx).groupby(idx.to_period("M")).last().to_numpy()
    ends = [e for e in ends if e >= YEAR and e + 1 < len(idx) - 1]
    if use_sec:
        import edgar as G
        # Digital filings only became common around 2010-11: start once most companies have them.
        def covered(e):
            seen = set(filings.loc[filings["filed"] < idx[e], "ticker"])
            priced = px.columns[px.iloc[e].notna()]
            return len(seen.intersection(priced)) >= 0.6 * len(priced)
        while ends and not covered(ends[0]):
            ends.pop(0)
    if len(ends) < 12:
        raise ValueError("There isn't enough history to run the backtest. Choose more years and run the analysis again.")

    rng = np.random.default_rng(seed)
    value, gross, ew = 1.0, 1.0, 1.0
    rand = np.ones(n_random)
    out_v, out_e, dates = [1.0], [1.0], [idx[ends[0] + 1]]
    held = pd.Series(dtype=float)
    turnover, ics, buckets, history = [], [], [], []

    for k, e in enumerate(ends):
        asof = idx[e]
        start = e + 1
        stop = ends[k + 1] + 1 if k + 1 < len(ends) else len(idx) - 1
        # Only companies already in the index then: later additions got in BECAUSE they rose.
        member = [t for t in names if not (pd.notna(added[t]) and added[t] > asof)]
        window = px[member].iloc[e - YEAR:e + 1]
        f = price_factors(window)
        if use_sec:
            f = f.join(G.ratios_on(filings, asof, close.loc[asof], splits))
        s = score(f, sector, w_test, industry_extra(f, universe))["score"]
        s = s[s.index.isin(allowed)]
        elig = s.dropna().index
        if len(elig) < rules.n_stocks:
            raise ValueError(f"Only {len(elig)} usable companies on {asof.date()}.")
        w = choose(s, sector, window.pct_change(fill_method=None), f["vol_1y"], rules)
        cash = 1 - w.sum()

        both = w.index.union(held.index)
        traded = (w.reindex(both).fillna(0) - held.reindex(both).fillna(0)).abs().sum()
        turnover.append(traded / 2)
        value *= 1 - traded * cost_bps / 1e4

        seg = filled[elig].iloc[start:stop + 1]
        rel = seg / seg.iloc[0]
        path = rel[w.index].mul(w).sum(axis=1) + cash
        ew_path = rel.mean(axis=1)
        out_v += (value * path.iloc[1:]).tolist()
        out_e += (ew * ew_path.iloc[1:]).tolist()
        dates += list(seg.index[1:])
        value *= path.iloc[-1]
        gross *= path.iloc[-1]
        ew *= ew_path.iloc[-1]
        held = w * rel[w.index].iloc[-1] / path.iloc[-1]

        # Random portfolios with identical sector weights: is the stock picking adding anything?
        fwd = rel.iloc[-1]
        sec_w = w.groupby(sector.reindex(w.index)).sum()
        sec_n = sector.reindex(w.index).value_counts()
        growth = np.full(n_random, cash)
        for sname, sw in sec_w.items():
            pool = fwd[sector.reindex(elig) == sname].to_numpy()
            cols = rng.random((n_random, len(pool))).argsort(axis=1)[:, :sec_n[sname]]
            growth += sw * pool[cols].mean(axis=1)
        rand *= growth

        if stop - start >= 10:   # skip a stub final month
            ics.append(s[elig].rank().corr(fwd.rank()))   # rank correlation
            q = pd.qcut(s[elig].rank(method="first"), 5, labels=False)
            buckets.append(((fwd - fwd.mean()) * 100).groupby(q).mean())
        history.append({"date": asof, "holdings": ", ".join(w.index)})
        if progress:
            progress((k + 1) / len(ends), f"Replaying {asof:%B %Y}")

    curves = pd.DataFrame({"This strategy": out_v, AVERAGE: out_e},
                          index=pd.DatetimeIndex(dates))
    if benchmark in prices:
        b = prices[benchmark].reindex(curves.index).ffill()
        if b.notna().all():
            curves[FUND_NAMES[benchmark]] = b / b.iloc[0]
    ic = pd.Series(ics)
    pool = [t for t in names if t in allowed]
    return {
        "curves": curves,
        "stats": pd.DataFrame({c: _perf(curves[c]) for c in curves}).T,
        "versus": {c: _versus(curves["This strategy"], curves[c]) for c in curves.columns[1:]},
        "tested": [g for g in tested if w_test[g] > 0], "used_filings": use_sec,
        "fund": FUND_NAMES[benchmark],
        "no_join_date": float(added.reindex(pool).isna().mean()),
        "random_percentile": float((rand < gross).mean() * 100),
        "turnover_per_year": float(np.mean(turnover[1:]) * 12),
        "ic_mean": float(ic.mean()), "ic_t": float(ic.mean() / (ic.std() / np.sqrt(len(ic)))),
        "quintiles": pd.concat(buckets, axis=1).mean(axis=1),
        "history": pd.DataFrame(history),
    }


def verdict(bt: dict) -> tuple[str, str]:
    """Plain-English reading of the backtest: (level, sentence)."""
    fair = bt["versus"][AVERAGE]
    worst_t = min(v["t_stat"] for v in bt["versus"].values())
    # Judge against whichever yardstick was harder to beat.
    who, hardest = min(bt["versus"].items(), key=lambda kv: kv[1]["extra_per_year"])
    extra = hardest["extra_per_year"]
    who = "the " + who[0].lower() + who[1:] if who.startswith("Average") else "the " + who
    side = "ahead of" if extra >= 0 else "behind"
    base = f"The strategy ran {abs(extra):.1%} a year {side} {who}"
    if extra > 0 and bt["no_join_date"] > 0.2:
        return "mixed", base + (", but this result is inflated: many of these companies are on the list "
                                "today because they already did well. Don't count it as an edge.")
    if worst_t >= 2 and bt["random_percentile"] >= 95 and min(fair["first_half"], fair["second_half"]) > 0:
        return "good", base + (", and held up on every check here. That is encouraging, not proof: "
                               "the list of companies still leaves out ones that failed or were dropped.")
    if extra > 0:
        return "mixed", base + (", but it did not pass every check, so luck is a reasonable "
                                "explanation. Treat an edge as unproven.")
    return "poor", base + ". On this evidence, simply owning everything was the better choice."


# --------------------------------------------------------------------------
# Saved picks (the only truly fair test: record now, check later)
# --------------------------------------------------------------------------
def save_picks(portfolio: pd.DataFrame, asof: pd.Timestamp, label: str = "") -> Path:
    PICKS.mkdir(exist_ok=True)
    path = PICKS / f"{asof:%Y-%m-%d}{'_' + label if label else ''}.csv"
    portfolio[["weight", "name", "sector", "score", "price"]].to_csv(path, index_label="ticker")
    return path


def daily_path(p: pd.DataFrame, w: pd.Series, have: list) -> list:
    """(day, picks so far, fund so far) for up to the last 250 trading days."""
    mine = ((p[have] / p[have].iloc[0] - 1).fillna(0) * w).sum(axis=1)
    spy = p[BENCHMARK] / p[BENCHMARK].iloc[0] - 1 if BENCHMARK in p else mine * np.nan
    return list(zip(p.index, mine, spy))[-250:]


def track_picks(prices: pd.DataFrame) -> pd.DataFrame:
    """Return of each saved portfolio since its date, held untouched, versus SPY."""
    rows = []
    for path in sorted(PICKS.glob("*.csv")) if PICKS.exists() else []:
        saved = pd.read_csv(path, keep_default_na=False).set_index("ticker")
        w = saved["weight"].astype(float)
        have = [t for t in w.index if t in prices]
        day, _, label = path.stem.partition("_")
        p = prices.loc[prices.index >= pd.Timestamp(day)].ffill()
        if len(p) < 1 or not have:
            continue
        growth = p[have].iloc[-1] / p[have].iloc[0] - 1
        mine = float((growth.fillna(0) * w[have]).sum())
        spy = float(p[BENCHMARK].iloc[-1] / p[BENCHMARK].iloc[0] - 1) if BENCHMARK in p else np.nan
        rows.append({"Saved on": day, "Picked from": label.replace("-", " ") or "S&P 500", "Days": (p.index[-1] - p.index[0]).days,
                     "daily": [[f"{d:%Y-%m-%d}", a, b] for d, a, b in daily_path(p, w[have], have)],
                     "Your picks": mine, "S&P 500 fund": spy, "Difference": mine - spy,
                     "Missing prices": ", ".join(sorted(set(w.index) - set(have)))})
    return pd.DataFrame(rows)
