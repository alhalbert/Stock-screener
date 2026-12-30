"""Does anything beat the market? One experiment with the rules fixed in advance.

RULES, written before seeing any results
1. Universe: S&P 500 companies, each counted only from the date it joined the index.
2. Every score at month t uses only data public by then. Learned methods train only on
   months whose outcome was already known.
3. Choose ONE of the combinations (scores x portfolio styles) on 2014-2019 alone. The
   winner has the best worst-case t-stat against (a) SPY and (b) holding the same
   universe with no stock picking.
4. Run that winner once on 2020 onward. Adopt it only if it beats both there after costs
   AND both t-stats there are 2 or more AND no more than 5% of shuffled versions do as
   well. (Tightened after tests on pure noise, before any real result was seen: a looser
   rule adopted noise in 2 of 3 trials. The shuffle test ignores trading costs, because
   shuffled versions trade far more and would lose for that reason alone.)
5. Report everything, including failures.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import edgar as G      # noqa: E402
import engine as E     # noqa: E402
import signals as S    # noqa: E402

CHOOSE = ("2014-01-01", "2019-12-31")
CHECK = ("2020-01-01", "2100-01-01")
COST = 10 / 1e4
NEW = ["cash_backed_profit", "slow_asset_growth", "buybacks", "gross_profitability", "profit_surprise",
       "earnings_reaction", "no_trouble_reports", "stable_leadership", "insider_net_buying", "insider_buyers",
       "one_month_reversal", "near_52w_high", "no_price_spikes", "same_month_history"]
OLD = [(c, s) for c, _, s in E.METRICS if c != "ev_ebitda"]
SIGNALS = [c for c, _ in OLD] + NEW


# ------------------------------------------------------------------ data
def rank_in_sector(x: pd.Series, sector: pd.Series) -> pd.Series:
    by = x.groupby(sector)
    n = by.transform("count")
    return ((by.rank() - 0.5) / n).where(n >= 3)


def build_panel(px, close, splits, uni, filings, events, insiders):
    names = [t for t in uni.index if t in px and uni.at[t, E.SP]]
    p, sector, added = px[names], uni["sector"], uni["added"]
    filled, idx = p.ffill(), p.index
    ends = pd.Series(np.arange(len(idx)), index=idx).groupby(idx.to_period("M")).last().to_numpy()
    ends = [e for e in ends if e >= E.YEAR and idx[e] >= pd.Timestamp("2010-12-01") and e + 1 < len(idx) - 1]
    plus, react = S.year_ago(filings), S.reaction_table(events, px)
    months = []
    for k, e in enumerate(ends):
        day, start = idx[e], e + 1
        stop = ends[k + 1] + 1 if k + 1 < len(ends) else len(idx) - 1
        member = [t for t in names if not (pd.notna(added[t]) and added[t] > day)]
        window = p[member].iloc[e - E.YEAR:e + 1]
        f = E.price_factors(window)
        f = f[f["vol_1y"].notna()]
        ratios = G.ratios_on(filings, day, close.loc[day], splits).reindex(f.index)
        cap = ratios["market_cap"]
        f = f.join(ratios)
        f = f.join(S.accounting(plus, day, cap, splits)).join(S.news(react, events, insiders, day, cap, f.index))
        f = f.join(S.patterns(p[list(f.index)], e))
        sec = sector.reindex(f.index)
        for c in ("debt_to_equity", "fcf_yield", "gross_profitability", "cash_backed_profit"):
            f.loc[sec == "Financials", c] = np.nan
        ranks = pd.DataFrame({c: rank_in_sector(f[c].astype(float) * s, sec) for c, s in OLD}
                             | {c: rank_in_sector(f[c].astype(float), sec) for c in NEW})
        base = E.score(f, sector, {g: w for g, w in E.DEFAULT_WEIGHTS.items() if g != "Outside forecasts"},
                       E.industry_extra(f, uni))["score"]
        seg = filled[list(f.index)].iloc[start:stop + 1]
        months.append({"day": day, "names": f.index, "ranks": ranks.astype(np.float32), "sector": sec, "cap": cap,
                       "vol": f["vol_1y"], "base": base, "corr": window[list(f.index)].pct_change(fill_method=None).corr().astype(np.float32),
                       "path": seg / seg.iloc[0], "full": stop - start >= 10,
                       "spy": px[E.BENCHMARK].iloc[start:stop + 1] / px[E.BENCHMARK].iloc[start]})
        if k % 12 == 0:
            print(f"  built {day:%Y-%m}: {len(f)} companies, financials for {cap.notna().mean():.0%}", flush=True)
    return months


# ------------------------------------------------------------------ scores, all walk-forward
def ic_table(months):
    rows = {}
    for m in months:
        if m["full"]:
            fwd = m["path"].iloc[-1].rank()
            rows[m["day"]] = m["ranks"].corrwith(fwd)
    return pd.DataFrame(rows).T


def tstat(x):
    x = x.dropna()
    return x.mean() / (x.std() / np.sqrt(len(x))) if len(x) > 5 and x.std() > 0 else np.nan


def make_scores(months, learn=True):
    ic = ic_table(months)
    out = {k: [] for k in ("current", "all signals", "proven so far", "ridge", "trees")}
    X = [m["ranks"].fillna(0.5).to_numpy(np.float32) - 0.5 for m in months]
    Y = [rank_in_sector(m["path"].iloc[-1], m["sector"]).fillna(0.5).to_numpy(np.float32) - 0.5 for m in months]
    trees = None
    for j, m in enumerate(months):
        out["current"].append(m["base"])
        enough = m["ranks"].notna().mean(axis=1) >= 0.5
        score = lambda v: pd.Series(v, index=m["names"]).where(enough)
        out["all signals"].append(score(X[j].mean(axis=1)))
        # Outcomes for month j-1 finish the day AFTER today's decision, so stop at j-2.
        past = ic[ic.index < months[j - 1]["day"]] if j >= 1 else ic.iloc[:0]
        if len(past) < 34 or not learn:
            for k in ("proven so far", "ridge", "trees"):
                out[k].append(score(np.nan))
            continue
        h = len(past) // 2
        good = [c for c in SIGNALS if tstat(past[c]) >= 1 and past[c].iloc[:h].mean() > 0 and past[c].iloc[h:].mean() > 0]
        cols = [SIGNALS.index(c) for c in good]
        out["proven so far"].append(score(X[j][:, cols].mean(axis=1) if cols else np.nan))
        m["good"] = good
        xs, ys = np.concatenate(X[:j - 1]), np.concatenate(Y[:j - 1])
        lam = 0.5 * len(xs) * xs.var()                    # strong shrinkage, fixed in advance
        beta = np.linalg.solve(xs.T @ xs + lam * np.eye(xs.shape[1]), xs.T @ ys)
        out["ridge"].append(score(X[j] @ beta))
        if trees is None or m["day"].month == 12:         # retrain yearly
            from sklearn.ensemble import HistGradientBoostingRegressor
            trees = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.03, max_leaf_nodes=8,
                                                  min_samples_leaf=300, l2_regularization=10, random_state=0).fit(xs, ys)
        out["trees"].append(score(trees.predict(X[j])))
    return out, ic


# ------------------------------------------------------------------ portfolio styles
def focused(m, s, n):
    rules = E.Rules(n_stocks=n, max_stock=0.08)
    ranked = s.dropna()
    if len(ranked) < 100:
        return None
    return choose_fast(ranked, m["sector"], m["corr"], m["vol"], rules)


def choose_fast(scores, sector, corr, vol, rules):
    """Same as engine.choose, but with the correlations already worked out."""
    class Ready:                                          # quacks like the returns table
        def __getitem__(self, names): return self
        def corr(self): return corr
    return E.choose(scores, sector, Ready(), vol, rules)


def tilt(m, s):
    """Own the index, leaning toward high scores: 0x the worst fifth up to 2x the best.
    Each sector keeps its index weight, so this never bets on sectors."""
    cap = m["cap"].where(m["cap"] > 0).dropna()
    ranked = s.reindex(cap.index)
    if ranked.notna().sum() < 100:
        return None
    sec = m["sector"].reindex(cap.index)
    pct = ranked.groupby(sec).rank(pct=True)
    mult = np.ceil(pct * 5).sub(1).div(2).fillna(1.0)
    w = cap * mult
    sector_cap, sector_w = cap.groupby(sec).transform("sum"), w.groupby(sec).transform("sum")
    w = (w * sector_cap / sector_w).where(sector_w > 0, cap)
    return w / w.sum()


STYLES = {"22 stocks": lambda m, s: focused(m, s, 22), "50 stocks": lambda m, s: focused(m, s, 50), "index tilt": tilt}


def simulate(months, scores, style, cost=COST):
    """Monthly returns after costs for the strategy, with the no-picking peer and SPY."""
    held, rows, turn = pd.Series(dtype=float), {}, []
    for m, s in zip(months, scores):
        w = STYLES[style](m, s)
        if w is None or not len(w):
            continue
        both = w.index.union(held.index)
        traded = (w.reindex(both).fillna(0) - held.reindex(both).fillna(0)).abs().sum()
        turn.append(traded / 2)
        end = m["path"].iloc[-1]
        grown = (w * end.reindex(w.index)).sum() + 1 - w.sum()
        held = w * end.reindex(w.index) / grown
        if style == "index tilt":
            c = m["cap"].dropna()
            peer = (c * end.reindex(c.index)).sum() / c.sum()
        else:
            peer = end.mean()
        rows[m["day"]] = (grown * (1 - traded * cost) - 1, peer - 1, m["spy"].iloc[-1] - 1)
    out = pd.DataFrame(rows, index=["mine", "peer", "spy"]).T
    out.attrs["turnover"] = float(np.mean(turn[1:]) * 12) if len(turn) > 1 else np.nan
    return out


def judge(r, window):
    r = r.loc[window[0]:window[1]]
    yearly = lambda x: (1 + x).prod() ** (12 / len(x)) - 1
    curve = (1 + r["mine"]).cumprod()
    return {"months": len(r), "mine": yearly(r["mine"]), "peer": yearly(r["peer"]), "spy": yearly(r["spy"]),
            "t_peer": tstat(r["mine"] - r["peer"]), "t_spy": tstat(r["mine"] - r["spy"]),
            "worst_drop": (curve / curve.cummax() - 1).min()}


def luck(months, scores, style, window, actual, tries=200):
    """Monte Carlo: shuffle which company in each sector gets which score, and repeat."""
    rng = np.random.default_rng(0)
    use = [(m, s) for m, s in zip(months, scores) if window[0] <= str(m["day"].date()) <= window[1]]
    wins = 0
    for _ in range(tries):
        fake = [s.groupby(m["sector"]).transform(lambda x: rng.permutation(x.to_numpy())) for m, s in use]
        r = simulate([m for m, _ in use], fake, style, cost=0)
        wins += (1 + r["mine"]).prod() - 1 >= actual
    return wins / tries


def run(px, close, splits, uni, filings, events, insiders, tries=200):
    months = build_panel(px, close, splits, uni, filings, events, insiders)
    scores, ic = make_scores(months)
    print("\nEACH SIGNAL: monthly rank correlation with next-month return (t-stat)")
    a, b = ic.loc[CHOOSE[0]:CHOOSE[1]], ic.loc[CHECK[0]:]
    early = ic.loc[:CHOOSE[1]]
    table = pd.DataFrame({"to_2019": early.mean(), "t_to_2019": early.apply(tstat), "t_from_2020": b.apply(tstat),
                          "from_2020": b.mean(), "have_data": pd.concat([m["ranks"].notna().mean() for m in months], axis=1).mean(axis=1)})
    print(table.sort_values("t_to_2019", ascending=False).round(3).to_string())

    results, sims = {}, {}
    for sname, s in scores.items():
        for style in STYLES:
            sims[sname, style] = simulate(months, s, style)
            results[sname, style] = judge(sims[sname, style], CHOOSE)
    first = pd.DataFrame(results).T
    first["worst_t"] = first[["t_peer", "t_spy"]].min(axis=1)
    print("\nCHOOSING PERIOD 2014-2019\n" + first.sort_values("worst_t", ascending=False).round(3).to_string())
    best = first["worst_t"].idxmax()
    print(f"\nCHOSEN on 2014-2019 alone: {best[0]} + {best[1]}")
    win = judge(sims[best], CHECK)
    now = judge(sims["current", "22 stocks"], CHECK)
    rb = simulate(months, scores[best[0]], best[1], cost=0).loc[CHECK[0]:]
    p = luck(months, scores[best[0]], best[1], CHECK, (1 + rb["mine"]).prod() - 1, tries)
    adopt = win["mine"] > win["spy"] and win["mine"] > win["peer"] and p <= 0.05 and min(win["t_peer"], win["t_spy"]) >= 2
    print("FINAL CHECK 2020 onward, winner:", {k: round(float(v), 3) for k, v in win.items()},
          "turnover", round(sims[best].attrs["turnover"], 2))
    print("FINAL CHECK 2020 onward, current app:", {k: round(float(v), 3) for k, v in now.items()})
    print(f"Monte Carlo: {p:.0%} of {tries} shuffled versions did as well or better")
    print("ADOPT" if adopt else "DO NOT ADOPT", "under rule 4")
    rest = pd.DataFrame({k: judge(v, CHECK) for k, v in sims.items()}).T
    print("\nFOR THE RECORD, all combinations from 2020 (not used to choose)\n" + rest.round(3).to_string())
    print("\nSignals the 'proven so far' method was using at the end:", next((m["good"] for m in reversed(months) if "good" in m), []))
    clean = lambda d: {k: round(float(v), 5) for k, v in d.items()}
    return {"chosen": best, "adopt": bool(adopt), "winner": clean(win), "current": clean(now), "luck": p,
            "signals": {k: clean(r) for k, r in table.iterrows()},
            "choosing": {" + ".join(k): clean(v) for k, v in results.items()},
            "checking": {" + ".join(k): clean(v) for k, v in rest.T.to_dict().items()}}


def main():
    log = __import__("publish").log
    email = os.environ["SEC_EMAIL"].strip()
    uni = E.load_universe()
    uni = uni[uni[E.SP]]
    mk = E.load_prices(list(uni.index) + list(E.FUND_NAMES), 20, log)
    px = mk["prices"]
    have = uni[uni.index.isin(px.columns)]
    print("Companies with prices:", len(have))
    filings = G.load_filings(have, email, log)
    ciks = G.load_ciks(have, G.Sec(email))
    events = S.load_events(ciks, email, log)
    print("Events:", events["kind"].value_counts().to_dict(), events["day"].min().date(), events["day"].max().date())
    insiders = S.load_insiders(ciks, email, 2010, px.index[-1], log)
    print("Insider filings:", len(insiders), insiders["filed"].min().date(), insiders["filed"].max().date(),
          "with buys", int((insiders["buy"] > 0).sum()))
    res = run(px, mk["close"], mk["splits"], uni, filings, events, insiders)
    Path("research_results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
