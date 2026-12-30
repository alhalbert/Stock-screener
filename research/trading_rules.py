"""Do slower trading and automatic risk sales help? Rules fixed before seeing results.

1. Same S&P 500 universe, scores and next-day fills as research/experiment.py.
2. Compare sell thresholds of 80, 65, 50 and 35 (sector rank). Choose the one with the
   best after-cost yearly return on 2011-2019 only.
3. The risk rule (swings 2x normal and 10 points behind the market in a month) and the
   SEC-report rule are fixed in advance, not tuned. Show each with and without.
4. Report 2020 onward too, but it was already examined once, so it is NOT proof.
5. Headline sales can't be tested: there is no free headline history.
"""
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import edgar as G         # noqa: E402
import engine as E        # noqa: E402
import experiment as X    # noqa: E402
import signals as S       # noqa: E402
import trader as T        # noqa: E402

OLD, NEW = ("2011-01-01", "2019-12-31"), ("2020-01-01", "2100-01-01")


def replay(months, px, risk, events, lim, use_risk=True, use_reports=True):
    """Day by day: scores refresh monthly, warning signs are checked daily."""
    if not use_risk:
        lim = replace(lim, shock_ratio=1e9)
    idx, filled, above200 = px.index, px.ffill(), px > px.rolling(200).mean()
    bad = events[events["what"].isin(T.SEVERE)] if use_reports else events.iloc[:0]
    book, orders, blocked, curve, sales = T.Book(lim), [], {}, {}, {}
    turn = {}
    starts = [idx.get_loc(m["day"]) for m in months] + [len(idx) - 1]
    for m, a, b in zip(months, starts, starts[1:]):
        scores = m["base"].dropna()
        sector = m["sector"]
        ranks = scores.groupby(sector.reindex(scores.index)).rank(pct=True) * 100
        for i in range(a, b):
            day = idx[i]
            if i > starts[0]:
                book.grow(filled.iloc[i - 1], filled.iloc[i])
                for side, t, kind in [o for o in orders if o[0] == "sell"]:
                    if t in book.positions:
                        book.sell(t)
                        sales[kind] = sales.get(kind, 0) + 1
                        if kind in ("risk", "report"):
                            blocked[t] = day + pd.Timedelta(days=lim.cooldown_days)
                book.buy([o[1] for o in orders if o[0] == "buy"], day)
            curve[day], turn[day] = book.value, book.traded
            recent = bad[(bad["day"] < day) & (bad["day"] >= day - pd.Timedelta(days=30))]
            severe = dict(zip(recent["ticker"], recent["what"]))
            orders = []
            for t in book.positions:
                got = T.sell_reason(t, day, ranks.get(t, np.nan), risk, severe, {}, lim)
                if got and (got[0] != "score" or i == a):
                    orders.append(("sell", t, got[0]))
            leaving = {o[1] for o in orders}
            held = [t for t in book.positions if t not in leaving]
            if len(held) < lim.slots:
                stop = leaving | {t for t, u in blocked.items() if u > day}
                orders += [("buy", t, "") for t in T.buy_list(scores, ranks, above200.loc[day], sector, m["corr"], held,
                                                             stop, day, risk, severe, {}, lim)]
    return pd.Series(curve), pd.Series(turn), sales


def judge(curve, turn, px, window):
    c = curve.loc[window[0]:window[1]]
    spy = px[E.BENCHMARK].reindex(c.index)
    yrs = (c.index[-1] - c.index[0]).days / 365.25
    grow = lambda x: (x.iloc[-1] / x.iloc[0]) ** (1 / yrs) - 1
    mon = pd.concat([c, spy], axis=1).resample("ME").last().pct_change().dropna()
    t = turn.loc[window[0]:window[1]]
    return {"yearly": grow(c), "spy": grow(spy), "t_vs_spy": X.tstat(mon.iloc[:, 0] - mon.iloc[:, 1]),
            "worst_drop": (c / c.cummax() - 1).min(), "spy_drop": (spy / spy.cummax() - 1).min(),
            "volatility": c.pct_change().std() * np.sqrt(252),
            "turnover": (t.iloc[-1] - t.iloc[0]) / 2 / c.mean() / yrs}


def run(px, close, splits, uni, filings, events, insiders):
    months = X.build_panel(px, close, splits, uni, filings, events, insiders)
    risk = T.risk_tables(px)
    base = T.Limits()
    old, new = {}, {}

    def record(name, *result):
        curve, turn, sales = result
        old[name], new[name] = judge(curve, turn, px, OLD), judge(curve, turn, px, NEW)
        print("  done:", name, "| sales by reason:", sales, flush=True)

    for cut in (80, 65, 50, 35):
        record(f"sell below {cut}", *replay(months, px, risk, events, replace(base, sell_rank=cut), False, False))
    best = max((80, 65, 50, 35), key=lambda c: old[f"sell below {c}"]["yearly"])
    lim = replace(base, sell_rank=best)
    record(f"{best} + risk rule", *replay(months, px, risk, events, lim, True, False))
    record(f"{best} + SEC reports", *replay(months, px, risk, events, lim, False, True))
    record(f"{best} + both", *replay(months, px, risk, events, lim, True, True))
    monthly = X.simulate(months, [m["base"] for m in months], "22 stocks")
    for w, name in ((OLD, "2011-2019"), (NEW, "2020 on")):
        r = X.judge(monthly, w)
        print(f"Rebuilt from scratch monthly, {name}: {r['mine']:.1%} a year, turnover {monthly.attrs['turnover']:.1f}x")
    print("\nCHOOSING PERIOD 2011-2019\n" + pd.DataFrame(old).T.round(3).to_string())
    print(f"\nCHOSEN sell threshold: {best}")
    print("\n2020 ONWARD (already examined once, not proof)\n" + pd.DataFrame(new).T.round(3).to_string())
    return best, old, new


def main():
    log = __import__("publish").log
    email = os.environ["SEC_EMAIL"].strip()
    uni = E.load_universe()
    uni = uni[uni[E.SP]]
    mk = E.load_prices(list(uni.index) + list(E.FUND_NAMES), 20, log)
    px = mk["prices"]
    have = uni[uni.index.isin(px.columns)]
    filings = G.load_filings(have, email, log)
    events = S.load_events(G.load_ciks(have, G.Sec(email)), email, log)
    none = pd.DataFrame({"ticker": pd.Series(dtype=str), "filed": pd.Series(dtype="datetime64[ns]"),
                         "buy": pd.Series(dtype=float), "sell": pd.Series(dtype=float)})
    run(px, mk["close"], mk["splits"], uni, filings, events, none)


if __name__ == "__main__":
    main()
