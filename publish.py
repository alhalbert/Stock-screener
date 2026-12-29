"""Builds the phone app: runs the full analysis and writes a small website to site/.

GitHub runs this every weekday (see .github/workflows/update.yml).
To run it yourself: python publish.py
"""
import json
import math
import os
import shutil
import sys
from datetime import datetime, timezone

import pandas as pd

import edgar as G
import engine as E
import industry as I

SITE = E.HERE / "site"
VIEWS = {"all": ("All", [E.SP, E.NDX, E.DOW]), "sp": ("S&P 500", [E.SP]),
         "ndx": ("Nasdaq-100", [E.NDX]), "dow": ("Dow 30", [E.DOW])}
METRICS = ["roe", "profit_margin", "debt_to_equity", "earnings_yield", "fcf_yield", "revenue_growth",
           "earnings_growth", "vol_1y", "max_dd_1y", "mom_12_1", "vs_200d"]


def tidy(x):
    """JSON has no NaN, and four significant digits is plenty on a phone."""
    if isinstance(x, dict):
        return {str(k): tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tidy(v) for v in x]
    if x is None or isinstance(x, (str, bool)):
        return x
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float):
        return float(f"{x:.5g}") if math.isfinite(x) else None
    if isinstance(x, int):
        return x
    return None if pd.isna(x) else str(x)


def settings() -> tuple[dict, E.Rules, int, float]:
    s = json.loads((E.HERE / "settings.json").read_text(encoding="utf-8"))
    weights = {g: float(s["weights"].get(g, 0)) for g in E.DEFAULT_WEIGHTS}
    unknown = set(s["weights"]) - set(E.DEFAULT_WEIGHTS)
    if unknown or min(weights.values()) < 0 or sum(weights.values()) == 0:
        sys.exit(f"Check the weights in settings.json. Allowed names: {', '.join(E.DEFAULT_WEIGHTS)}")
    rules = E.Rules(int(s["number_of_stocks"]), s["most_in_one_stock_percent"] / 100,
                    s["most_in_one_sector_percent"] / 100)
    return weights, rules, int(s["years_of_history"]), float(s["trading_cost_basis_points"])


def log(fraction, text):
    step = int(fraction * 10)
    if (text.split("(")[0], step) != log.last:
        log.last = (text.split("(")[0], step)
        print(f"{text} {fraction:.0%}", flush=True)


log.last = None


def main():
    weights, rules, years, cost = settings()
    notes = []
    uni = E.load_universe()
    market = E.load_prices(list(uni.index) + list(E.FUND_NAMES), years, log)
    px = market["prices"]
    have = sum(t in px for t in uni.index)
    if have < 0.8 * len(uni) or E.BENCHMARK not in px:
        # Stop here so the phone keeps showing the last good update.
        sys.exit(f"Yahoo returned prices for only {have} of {len(uni)} companies. Try again later.")
    fund = E.load_fundamentals([t for t in uni.index if t in px], log)
    uni = E.refine_sectors(uni, fund)

    filings, email = None, os.environ.get("SEC_EMAIL", "").strip()
    if email:
        try:
            filings = G.load_filings(uni[uni.index.isin(px.columns)], email, log)
        except Exception as exc:
            notes.append(f"SEC filings weren't available today, so scores use Yahoo's figures. {exc}")
    else:
        notes.append("SEC filings are off. Add your email as a secret named SEC_EMAIL to turn them on.")
    use_sec = filings is not None and len(filings) > 0

    asof = px.index[-1]
    facts = fund
    if use_sec:
        facts = G.blend(fund, G.ratios_on(filings, asof + pd.Timedelta(days=1),
                                          market["close"].loc[asof], market["splits"]))
    if len(facts) < 0.8 * len(uni):
        notes.append(f"Financials arrived for only {len(facts)} of {len(uni)} companies, so some scores "
                     "lean on price alone or are missing.")
    outlook = I.load_outlook()

    full = E.build_table(uni, px, facts, weights, None, outlook)
    if len(full) < 2 * rules.n_stocks:
        sys.exit("Too few companies had enough data to score. Try again later.")
    groups = [g for g in weights if g in full]
    metrics = [m for m in METRICS if m in full]
    weekly = px.iloc[-504:].iloc[::-5].iloc[::-1]
    companies = [{
        "t": t, "n": r["name"], "s": r["sector"], "i": r["industry"], "score": r["score"], "flag": r["flag"],
        "warn": r["warnings"], "price": market["close"].at[asof, t], "g": [r[g] for g in groups],
        "m": [r[m] for m in metrics], "filed": r.get("last_filed"),
        "in": [k for k, (_, ms) in VIEWS.items() if uni.loc[t, ms].any()],
        "spark": [float(f"{v:.4g}") if v == v else None for v in weekly[t]],
    } for t, r in full.iterrows()]

    views = {}
    for key, (label, markets) in VIEWS.items():
        chosen = E.in_markets(uni, markets)
        table = E.build_table(uni, px, facts, weights, chosen, outlook)
        fit = E.fit_rules(rules, len(table))
        port = E.build_portfolio(table, px, fit)
        if key == "all" and use_sec:      # only record picks made with the full recipe
            keep_picks(port, asof)
        view = {"label": label, "choices": len(table), "holdings": [[t, w] for t, w in port["weight"].items()],
                "cash": max(0.0, 1 - port["weight"].sum())}
        try:
            view["backtest"] = shrink(E.backtest(
                px, uni, weights, fit, cost, progress=log, pick_from=chosen,
                benchmark=E.benchmark_for(markets), filings=filings if use_sec else None,
                close=market["close"], splits=market["splits"]))
        except ValueError as exc:
            view["backtest_error"] = str(exc)
        views[key] = view

    f = E.price_factors(px[[t for t in uni.index if t in px]]).join(facts)
    f = f[f["mom_12_1"].notna()]
    industries = {}
    for by in ("industry", "sector"):
        it = I.industry_table(f, uni[by])
        it = it[it["companies"] >= 3].sort_values("trend", ascending=False)
        cols = [c for c in ("trend", "companies", "revenue_growth", "growth_change", "earnings_up", "mom_12_1") if c in it]
        industries[by] = [{"name": n, **{c: r[c] for c in cols}} for n, r in it.iterrows()]

    track = E.track_picks(px)
    data = {
        "asof": f"{asof:%Y-%m-%d}", "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sec": use_sec, "notes": notes, "weights": weights, "groups": groups, "metrics": metrics,
        "medians": {s: [d[m].median() for m in metrics] for s, d in full.groupby("sector")},
        "companies": companies, "views": views, "industries": industries,
        "forecasts": outlook.astype(object).where(outlook.notna(), None).to_dict("records"),
        "typical": I.TYPICAL,
        "track": track.rename(columns={"Saved on": "date", "Days": "days", "Your picks": "mine",
                                       "S&P 500 fund": "spy"})[["date", "days", "mine", "spy"]].to_dict("records")
        if len(track) else [],
    }
    if SITE.exists():
        shutil.rmtree(SITE)
    shutil.copytree(E.HERE / "web", SITE)
    text = json.dumps(tidy(data), separators=(",", ":"), allow_nan=False)
    (SITE / "data.json").write_text(text, encoding="utf-8")
    print(f"Done: {len(companies)} companies, prices to {asof:%Y-%m-%d}, {len(text) / 1e6:.1f} MB")
    for n in notes:
        print("Note:", n)
    for v in views.values():
        b = v.get("backtest")
        print(f"\n[{v['label']}] {b['text'] if b else v['backtest_error']}")
        if b:
            print(f"  {b['dates'][0]} to {b['dates'][-1]}, tested {', '.join(b['tested'])}, beat {b['random']:.0f}% of random")
            for name, s in b["stats"].items():
                print(f"  {name}: {s['Yearly return']:.1%} a year, worst drop {s['Worst drop']:.0%}")
            for name, d in b["versus"].items():
                print(f"  vs {name}: {d['extra_per_year']:+.1%}, t {d['t_stat']:.1f}, "
                      f"halves {d['first_half']:+.1%} / {d['second_half']:+.1%}")
        print("  Holds:", ", ".join(f"{t} {w:.1%}" for t, w in v["holdings"]))


def keep_picks(port, asof):
    """Save the first portfolio of each month. These are never changed afterwards."""
    E.PICKS.mkdir(exist_ok=True)
    if not list(E.PICKS.glob(f"{asof:%Y-%m}-*_auto.csv")):
        E.save_picks(port, asof, "auto")


def shrink(bt: dict) -> dict:
    level, text = E.verdict(bt)
    c = bt["curves"]
    c = c.iloc[::-5].iloc[::-1]
    c = pd.concat([bt["curves"].iloc[:1], c]) if c.index[0] != bt["curves"].index[0] else c
    return {
        "level": level, "text": text, "tested": bt["tested"], "random": bt["random_percentile"],
        "turnover": bt["turnover_per_year"], "quintiles": bt["quintiles"].tolist(),
        "dates": [f"{d:%Y-%m-%d}" for d in c.index],
        "curves": [{"name": n, "v": (c[n] * 10000).round().tolist()} for n in c],
        "stats": {n: {k: r[k] for k in r.index} for n, r in bt["stats"].iterrows()},
        "versus": bt["versus"],
    }


if __name__ == "__main__":
    main()
