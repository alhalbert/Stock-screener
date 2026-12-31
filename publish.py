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
import estimates as A
import forecast as F
import headlines as H
import industry as I
import montecarlo as M
import signals as S
import trader as T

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


def practice_limits() -> T.Limits:
    s = json.loads((E.HERE / "settings.json").read_text(encoding="utf-8")).get("practice_rules", {})
    try:
        lim = T.Limits(**s)
    except TypeError as exc:
        sys.exit(f"Check practice_rules in settings.json. {exc}")
    if not (0 <= lim.sell_rank < lim.buy_rank <= 100 and lim.shock_ratio > 1 and lim.shock_fall < 0
            and lim.news_count >= 1 and lim.news_tone < 0 and lim.news_fall <= 0):
        sys.exit("Check practice_rules in settings.json: sell_rank must be below buy_rank, and the falls negative.")
    return lim


PLAIN = {"Momentum": "price trend", "Quality": "quality", "Value": "value", "Growth": "growth", "Stability": "stability",
         "Industry trend": "industry trend", "Outside forecasts": "forecasts"}


def why_buy(r) -> str:
    best = sorted(((r[g], n) for g, n in PLAIN.items() if g in r and pd.notna(r[g])), reverse=True)[:2]
    return (f"Its score is in the top 10% of {r['sector']}, strongest on {' and '.join(n for _, n in best)}. "
            "Its price is rising and it has no warning signs.")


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

    events, moves, severe, news = {}, {}, {}, {}
    if use_sec:
        try:
            since = f"{asof - pd.Timedelta(days=365):%Y-%m-%d}"
            ciks = G.load_ciks(uni[uni.index.isin(full.index)], G.Sec(email))
            ev = S.load_events(ciks, email, log, since)
            moves = S.reaction_table(ev, px).drop_duplicates("ticker", keep="last").set_index("ticker")
            for t, d in ev[ev["day"] > asof - pd.Timedelta(days=180)].iloc[::-1].groupby("ticker"):
                events[t] = [[f"{x.day:%Y-%m-%d}", x.kind, x.what] for x in d.head(6).itertuples()]
            late = ev[ev["what"].isin(T.SEVERE) & (ev["day"] > asof - pd.Timedelta(days=30))]
            severe = dict(zip(late["ticker"], late["what"]))
            for x in late.itertuples():
                done = filings.loc[(filings["ticker"] == x.ticker) & (filings["filed"] >= x.day), "filed"]
                if "late" in x.what and len(done):
                    severe[x.ticker] = f"{x.what}. It arrived {done.min():%b} {done.min().day}, but the rules wait 30 days after a notice"
            for c in companies:
                c["ev"] = events.get(c["t"], [])
                c["cik"] = int(ciks[c["t"]]) if c["t"] in ciks else None
                c["move"] = [f"{moves.at[c['t'], 'known']:%Y-%m-%d}", moves.at[c["t"], "move"]] if c["t"] in moves.index else None
        except Exception as exc:
            notes.append(f"Company events couldn't be loaded today. {exc}")
    try:
        news = H.load(full["name"], log)
        for c in companies:
            c["news"] = [{k: x[k] for k in ("title", "link", "source", "day", "tone")} for x in news.get(c["t"], [])[:3]]
        record_news(news)
    except Exception as exc:
        notes.append(f"Headlines couldn't be loaded today. {exc}")
    try:
        est = A.load(full.index, log)
        for c in companies:
            c["est"] = est.get(c["t"])
    except Exception as exc:
        est = {}
        notes.append(f"Analyst forecasts couldn't be loaded today. {exc}")

    limits = practice_limits()
    state = T.update(px, full, severe, news, limits, why_buy, T.load_state())
    T.save_state(state)
    says = T.signals(px, full, severe, news, limits, state)
    for c in companies:
        c["sig"] = says[c["t"]]
    outlook_vs = compare_forecasts(uni, full, market["close"].loc[asof], companies, est, state, px, notes)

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
        view["fund"] = E.benchmark_for(markets)
        view["outlook"] = {str(s): M.simulate(port["weight"] / port["weight"].sum(), px, view["fund"], s / 100)
                           for s in (100, 75, 50, 25)}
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
        "changes": what_changed(full, views["all"]["holdings"], f"{asof:%Y-%m-%d}", state, rules),
        "versus": outlook_vs, "fund_close": {f: market["close"].at[asof, f] for f in E.FUND_NAMES if f in market["close"]},
        "practice": {"started": state["started"], "decided": state["decided"], "cash": state["cash"],
                     "positions": [[t, x["value"], x["cost"], x["since"]] for t, x in state["positions"].items()],
                     "orders": state["orders"], "trades": state["trades"][-60:], "count": len(state["trades"]),
                     "history": state["history"], "bench": state["bench"], "limits": T.describe(limits)},
        "typical": I.TYPICAL, "average_return": M.AVERAGE_RETURN,
        "research": json.loads((E.HERE / "research" / "results.json").read_text(encoding="utf-8")),
        "track": track.rename(columns={"Saved on": "date", "Days": "days", "Your picks": "mine",
                                       "S&P 500 fund": "spy"})[["date", "days", "mine", "spy", "daily"]].to_dict("records")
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
    print("Practice portfolio:", round(state["history"][-1][1], 2), "SPY", round(state["history"][-1][2], 2),
          "| holding", len(state["positions"]), "| signals", pd.Series([x["s"] for x in says.values()]).value_counts().to_dict())
    for o in state["orders"]:
        print("  next close:", o["side"], o["t"], "-", o["why"])
    for t in [t for t, x in says.items() if x["s"] == "avoid"][:15]:
        print("  avoid:", t, "-", says[t]["why"])
    since = f"{pd.Timestamp(E._today()) - pd.Timedelta(days=7):%Y-%m-%d}"
    week = {t: [x for x in v if x["day"] >= since] for t, v in news.items()}
    tone = pd.Series({t: sum(x["tone"] for x in v) for t, v in week.items() if v}, dtype=float).sort_values()
    held = set(state["positions"]) | {o["t"] for o in state["orders"]}
    print(f"News, past 7 days: {len(tone)} companies, {int((tone > 0).sum())} leaning good, {int((tone < 0).sum())} leaning bad")
    for t in dict.fromkeys([*tone.index[:8], *tone.index[::-1][:8], *[t for t in tone.index if t in held]]):
        print(f"  {'*' if t in held else ' '}{t} {tone[t]:+.0f} of {len(week[t])}:", " | ".join(f"[{x['tone']:+d} {x['day'][5:]}] {x['title'][:90]}" for x in week[t][:3]))
    if len(track):
        print(track.drop(columns="daily").to_string(index=False))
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


def compare_forecasts(uni, full, close, companies, est, state, px, notes) -> dict:
    """Analysts' targets beside the range and odds that option prices imply."""
    in_sp = full.index.isin(uni.index[uni[E.SP]])
    target = full["analyst_target"] if "analyst_target" in full else pd.Series(float("nan"), full.index)
    up = target / close.reindex(full.index) - 1
    up = up.where(up.between(-0.9, 3))
    practice = [*state["positions"], *(o["t"] for o in state["orders"] if o["side"] == "buy")]
    names = ["SPY", *practice, *full.index[full["flag"] == "Flagged"],
             *full["market_cap"].sort_values(ascending=False).index[:60]]
    try:
        vols, rate = F.load(names, progress=log), F.short_rate()
    except Exception as exc:
        vols, rate = {}, 0.04
        notes.append(f"Option prices couldn't be loaded today. {exc}")

    # Price paid per dollar of next year's forecast profit. S&P members only: others may report in other currencies.
    eps = pd.Series({t: x["eps"] for t, x in est.items()}, dtype=float).reindex(full.index)
    pe = (close.reindex(full.index) / eps).where((eps > 0) & in_sp)
    pe = pe.where(pe.between(2, 300))
    growth = pd.Series({t: x["growth"] for t, x in est.items()}, dtype=float).reindex(full.index)
    growth = growth.where(growth.between(-0.9, 3) & in_sp)
    pe_mid, gr_mid = pe.groupby(full["sector"]).transform("median"), growth.groupby(full["sector"]).transform("median")
    for c in companies:
        t = c["t"]
        v = vols.get(t)
        c["fc"] = {"target": target[t], "up": up[t], "n": full.at[t, "analysts"] if "analysts" in full else None, "iv": v,
                   "pe": pe[t], "pe_mid": pe_mid[t], "gr": growth[t], "gr_mid": gr_mid[t]}
        if v:
            c["fc"].update(F.market_view(v, rate))
            if pd.notna(up[t]):
                c["fc"]["odds"] = F.odds_above(up[t], v, rate)
    record("forecast_log", pd.DataFrame([
        {"day": E._today(), "ticker": c["t"], "price": close[c["t"]], "target": c["fc"]["target"], "vol": c["fc"]["iv"],
         **{k: (est.get(c["t"]) or {}).get(k) for k in ("eps", "growth", "d30", "d90", "up", "down")}} for c in companies]))

    has = in_sp & up.notna() & full["market_cap"].notna()
    w = full.loc[has, "market_cap"]
    r = px[E.BENCHMARK].dropna()
    years = r.pct_change(E.YEAR).dropna()
    out = {"analysts": float((up[has] * w).sum() / w.sum()) if has.any() else None, "covered": int(has.sum()), "rate": rate,
           "options": F.market_view(vols["SPY"], rate) if "SPY" in vols else None, "count": len(vols) - ("SPY" in vols),
           "past": {"lo": years.quantile(0.05), "mid": years.median(), "hi": years.quantile(0.95), "years": round(len(r) / E.YEAR)}}
    print(f"Forecasts: analysts {out['analysts']}, options {out['options']}, past {out['past']}, options for {out['count']}, rate {rate:.3f}")
    show = sorted((c for c in companies if c["fc"].get("odds") is not None), key=lambda c: c["fc"]["odds"])
    for c in [*show[:6], *show[-4:]]:
        print(f"  {c['t']}: target {c['fc']['up']:+.0%}, market odds {c['fc']['odds']:.0%}, volatility {c['fc']['iv']:.0%}")
    return out


def what_changed(full, holdings, day, state, rules) -> dict | None:
    """Compare today's All picks with the last trading day's, and say why each one moved."""
    path = E.HERE / "history" / "runs.json"
    path.parent.mkdir(exist_ok=True)
    runs = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    now = {t: round(w, 4) for t, w in holdings}
    before = max((d for d in runs if d < day), default=None)
    out = None
    if before:
        old, was = runs[before]["holdings"], runs[before].get("scores", {})
        ranks = full.groupby("sector")["score"].rank(pct=True) * 100
        score = lambda t: f"{full.at[t, 'score']:.0f}"
        moved = lambda t: t in was and t in full.index and round(was[t]) != round(full.at[t, "score"])

        def came_in(t):
            if moved(t) and full.at[t, "score"] > was[t]:
                return f"Its score rose from {was[t]:.0f} to {score(t)}."
            return f"Its score of {score(t)} is now high enough to make the list."

        def went_out(t):
            if t not in full.index:
                return "It no longer has enough data for a score."
            if not full.at[t, "vs_200d"] > 0:
                return "Its price fell below its 200-day average."
            if moved(t) and full.at[t, "score"] < was[t]:
                return f"Its score slipped from {was[t]:.0f} to {score(t)}."
            return f"Others scored higher. It's still in the top {max(1, round(100 - ranks[t] + 0.5))}% of its sector, with a score of {score(t)}."

        out = {"since": before, "kept": len(set(now) & set(old)),
               "in": [[t, came_in(t)] for t in now if t not in old],
               "out": [[t, went_out(t), t in state["positions"]] for t in old if t not in now]}
        print(f"Changed since {before}: in {[x[0] for x in out['in']]}, out {[x[0] for x in out['out']]}")
    runs[day] = {"holdings": now, "scores": {t: round(float(x), 1) for t, x in full["score"].items()}}
    for d in sorted(runs)[:-5]:
        runs[d].pop("scores", None)            # full scores are only needed for recent days
    path.write_text(json.dumps({d: runs[d] for d in sorted(runs)[-500:]}, separators=(",", ":")), encoding="utf-8")
    return out


def record_news(news):
    """One line per company per day, so headline tone can be tested once there's enough history."""
    day = E._today()
    rows = pd.DataFrame([(day, t, len(x), sum(i["tone"] for i in x)) for t, x in news.items() if x],
                        columns=["day", "ticker", "headlines", "tone"])
    record("news_log", rows)


def record(folder, rows):
    """Add today's rows to this month's file, replacing any from an earlier run today."""
    if rows.empty:
        return
    day = E._today()
    path = E.HERE / folder / f"{day[:7]}.csv"
    path.parent.mkdir(exist_ok=True)
    today = len(rows)
    if path.exists():
        old = pd.read_csv(path, keep_default_na=False)     # "NA" could be a ticker
        nums = old.columns.difference(["day", "ticker"])
        old[nums] = old[nums].apply(pd.to_numeric, errors="coerce")
        rows = pd.concat([old[old["day"] != day], rows])
    rows.to_csv(path, index=False, float_format="%.5g")
    print(f"{folder}: recorded {today} companies")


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
