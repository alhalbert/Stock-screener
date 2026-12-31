"""Buy and sell rules, and the practice portfolio that follows them with pretend money.

No real trades: nothing here connects to a brokerage. Orders are decided after one day's
close and filled at the NEXT day's close, with costs, so results aren't flattered.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

import engine as E

FOLDER = E.HERE / "practice"
SEVERE = {"Past financial statements can't be relied on", "Said a financial report would be late"}


@dataclass(frozen=True)
class Limits:
    slots: int = 22
    buy_rank: float = 90        # buy: score in the top 10% of its sector
    sell_rank: float = 65       # sell: score out of the top 35% of its sector (tested on 2011-2019)
    shock_ratio: float = 2.0    # sell: downward swings at least double the stock's normal...
    shock_fall: float = -0.10   # ...and 10+ points behind the market over a month
    news_count: int = 4         # sell: at least 4 headlines in a week,
    news_tone: int = -3         # with bad ones outnumbering good by 3 or more,
    news_fall: float = -0.03    # and 3+ points behind the market over 5 days
    cooldown_days: int = 30     # wait before buying back after a risk or news sale
    max_stock: float = 0.08
    per_sector: int = 5
    max_correlation: float = 0.80
    cost: float = 0.001
    start: float = 10_000.0


def risk_tables(px: pd.DataFrame, benchmark: str = E.BENCHMARK) -> dict:
    """For every stock and day: is it falling, and swinging downward more than usual?"""
    r = px.pct_change(fill_method=None)
    rel = r.sub(r[benchmark], axis=0)
    down = rel.clip(upper=0) ** 2
    now = np.sqrt(down.rolling(21, min_periods=18).mean())
    usual = np.sqrt(down.shift(21).rolling(252, min_periods=200).mean())
    move = lambda n: (px / px.shift(n)).sub(px[benchmark] / px[benchmark].shift(n), axis=0)
    return {"ratio": now / usual, "month": move(21), "week": move(5)}


def shocked(risk: dict, day, t: str, lim: Limits) -> bool:
    a, b = risk["ratio"].at[day, t], risk["month"].at[day, t]
    return bool(a >= lim.shock_ratio and b <= lim.shock_fall)


def bad_news(items: list, day, week_move: float, lim: Limits) -> bool:
    since = f"{pd.Timestamp(day) - pd.Timedelta(days=7):%Y-%m-%d}"
    tones = [x["tone"] for x in items or [] if x["day"] >= since]
    return len(tones) >= lim.news_count and sum(tones) <= lim.news_tone and week_move <= lim.news_fall


def sell_reason(t, day, rank, risk, severe: dict, news: dict, lim: Limits) -> tuple[str, str] | None:
    """(kind, plain-English reason), or None to keep holding."""
    if t not in risk["ratio"] or pd.isna(risk["month"].at[day, t]):
        return "gone", "It stopped trading or its price data disappeared."
    if severe.get(t):
        return "report", f"SEC filing: {severe[t][0].lower() + severe[t][1:]}."
    if shocked(risk, day, t, lim):
        return "risk", (f"Its downward swings are {risk['ratio'].at[day, t]:.1f} times normal, and it trailed the "
                        f"market by {abs(risk['month'].at[day, t]) * 100:.0f} points in a month.")
    if bad_news(news.get(t), day, risk["week"].at[day, t], lim):
        return "news", (f"Most recent headlines are negative, and it trailed the market by "
                        f"{abs(risk['week'].at[day, t]) * 100:.0f} points this week.")
    if pd.isna(rank):
        return "score", "It no longer has enough data for a score, or left the list."
    if rank < lim.sell_rank:
        return "score", f"Its score fell out of the top {100 - lim.sell_rank:.0f}% of its sector."
    return None


def buy_list(scores, ranks, above, sector, corr, held, blocked, day, risk, severe, news, lim: Limits) -> list[str]:
    """Companies to buy now, best score first, enough to fill the open places."""
    picked, room = list(held), lim.slots - len(held)
    count = pd.Series([sector.get(t) for t in held]).value_counts().to_dict() if held else {}
    out = []
    order = scores[(ranks >= lim.buy_rank) & above.reindex(scores.index, fill_value=False)].sort_values(ascending=False).index
    # Give sectors with no holding the first chance, so the portfolio stays spread out.
    for need_new in (True, False):
        for t in order:
            if len(out) >= room:
                return out
            s = sector[t]
            if t in picked or t in blocked or count.get(s, 0) >= (1 if need_new else lim.per_sector):
                continue
            if sell_reason(t, day, ranks[t], risk, severe, news, lim):
                continue
            near = [x for x in picked if x in corr.columns]
            if t in corr.index and near and corr.loc[t, near].max() > lim.max_correlation:
                continue
            out.append(t); picked.append(t); count[s] = count.get(s, 0) + 1
    return out


class Book:
    """Cash plus positions. Values grow with dividend-adjusted prices."""

    def __init__(self, lim: Limits, cash=None, positions=None):
        self.lim, self.cash = lim, lim.start if cash is None else cash
        self.positions = positions or {}
        self.traded = 0.0

    @property
    def value(self):
        return self.cash + sum(p["value"] for p in self.positions.values())

    def grow(self, before: pd.Series, after: pd.Series):
        for t, p in self.positions.items():
            g = after.get(t, np.nan) / before.get(t, np.nan)
            if np.isfinite(g):
                p["value"] *= g

    def sell(self, t):
        p = self.positions.pop(t)
        self.traded += p["value"]
        got = p["value"] * (1 - self.lim.cost)
        self.cash += got
        return got, got / p["cost"] - 1

    def buy(self, names, day):
        """Split spare cash evenly over the open places, within the per-stock limit."""
        done = []
        for t in names:
            open_ = self.lim.slots - len(self.positions)
            if open_ <= 0 or t in self.positions:
                continue
            spend = min(self.cash / open_, self.lim.max_stock * self.value)
            if spend < 1:
                continue
            self.cash -= spend
            self.traded += spend
            self.positions[t] = {"value": spend * (1 - self.lim.cost), "cost": spend, "since": str(pd.Timestamp(day).date())}
            done.append((t, spend))
        return done


# ------------------------------------------------------------------ live practice portfolio
def load_state() -> dict | None:
    path = FOLDER / "state.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def update(px, table, severe, news, lim: Limits, why_buy, state=None) -> dict:
    """Bring the practice portfolio up to the latest close, then decide orders for the next one.

    Safe to run twice in a day: fills and decisions happen once per trading day.
    """
    day = px.index[-1]
    if state is None:
        state = {"started": str(day.date()), "last": str(day.date()), "decided": None, "cash": lim.start,
                 "positions": {}, "orders": [], "blocked": {}, "trades": [], "history": [[str(day.date()), lim.start, lim.start]]}
    book = Book(lim, state["cash"], state["positions"])
    last = pd.Timestamp(state["last"])
    filled = px.ffill()
    for d in px.index[px.index > last]:
        prev = filled.loc[:last].iloc[-1]
        book.grow(prev, filled.loc[d])
        for o in [o for o in state["orders"] if o["side"] == "sell"]:
            if o["t"] in book.positions:
                got, gain = book.sell(o["t"])
                state["trades"].append({"day": str(d.date()), "side": "sell", "t": o["t"], "amount": got,
                                        "gain": gain, "why": o["why"], "kind": o["kind"]})
                if o["kind"] in ("risk", "news", "report"):
                    state["blocked"][o["t"]] = str((d + pd.Timedelta(days=lim.cooldown_days)).date())
        why = {o["t"]: o["why"] for o in state["orders"] if o["side"] == "buy"}
        tradable = [t for t in why if pd.notna(px.loc[d].get(t, np.nan))]
        bought = book.buy(tradable, d)
        if bought and not state.get("bench"):
            state["bench"] = str(d.date())
        for t, spend in bought:
            state["trades"].append({"day": str(d.date()), "side": "buy", "t": t, "amount": spend, "gain": None,
                                    "why": why[t], "kind": "score"})
        state["orders"] = []
        state["history"].append([str(d.date()), book.value, lim.start])
        last = d
    # Compare from the day it first bought: before that it held only cash, so a falling market
    # would look like skill. Redone each time because dividends rewrite old prices slightly.
    if not state.get("bench"):
        state["bench"] = next((x["day"] for x in state["trades"] if x["side"] == "buy"), None)
    if state["bench"]:
        first = pd.Timestamp(state["bench"])
        base = filled.loc[first:, E.BENCHMARK]
        state["history"] = [[d, v, lim.start * (base.asof(pd.Timestamp(d)) / base.iloc[0] if pd.Timestamp(d) > first else 1.0)]
                            for d, v, _ in state["history"]]
    state["last"], state["cash"], state["positions"] = str(last.date()), book.cash, book.positions

    if state["decided"] != str(day.date()):
        risk = risk_tables(px.iloc[-300:])
        ranks = table.groupby("sector")["score"].rank(pct=True) * 100
        state["blocked"] = {t: u for t, u in state["blocked"].items() if u > str(day.date())}
        orders = []
        for t in book.positions:
            got = sell_reason(t, day, ranks.get(t, np.nan), risk, severe, news, lim)
            if got:
                orders.append({"side": "sell", "t": t, "kind": got[0], "why": got[1]})
        leaving = {o["t"] for o in orders}
        held = [t for t in book.positions if t not in leaving]
        corr = px[list(table.index)].iloc[-E.YEAR - 1:].pct_change(fill_method=None).corr()
        buys = buy_list(table["score"], ranks, table["vs_200d"] > 0, table["sector"], corr, held,
                        set(state["blocked"]) | leaving, day, risk, severe, news, lim)
        orders += [{"side": "buy", "t": t, "kind": "score", "why": why_buy(table.loc[t])} for t in buys]
        state["orders"], state["decided"] = orders, str(day.date())
    elif not just_closed(day):
        recheck(state, px, table, severe, news, lim)
    return state


def just_closed(day) -> bool:
    """Between the closing bell and the final prices, today's orders have in effect been filled."""
    now = E._now_ny()
    return now.date() > day.date() and now.weekday() < 5 and (16, 0) <= (now.hour, now.minute) < (16, 15)


def recheck(state, px, table, severe, news, lim: Limits) -> None:
    """Run again before orders fill: fresh bad news can cancel a buy or add a sale. It never adds buys."""
    day = px.index[-1]
    risk = risk_tables(px.iloc[-300:])
    ranks = table.groupby("sector")["score"].rank(pct=True) * 100
    flagged = lambda t: (g := sell_reason(t, day, ranks.get(t, np.nan), risk, severe, news, lim)) and g[0] in ("news", "report") and g
    state["orders"] = [o for o in state["orders"] if o["side"] == "sell" or not flagged(o["t"])]
    selling = {o["t"] for o in state["orders"] if o["side"] == "sell"}
    for t in state["positions"]:
        if t not in selling and (g := flagged(t)):
            state["orders"].append({"side": "sell", "t": t, "kind": g[0], "why": g[1]})


def signals(px, table, severe, news, lim: Limits, state: dict) -> dict:
    """What the rules say about every company today, and why."""
    day = px.index[-1]
    risk = risk_tables(px.iloc[-300:])
    ranks = table.groupby("sector")["score"].rank(pct=True) * 100
    ordered = {o["t"]: o for o in state["orders"]}
    out = {}
    for t in table.index:
        held, bad = t in state["positions"], sell_reason(t, day, ranks[t], risk, severe, news, lim)
        if t in ordered:
            s, why = ordered[t]["side"], ordered[t]["why"]
        elif held:
            s, why = ("sell", bad[1]) if bad else ("hold", f"Its score is still in the top {100 - lim.sell_rank:.0f}% of its sector, with no warning signs.")
        elif t in state["blocked"]:
            s, why = "wait", f"Sold recently on a warning sign. The rules won't buy it back before {state['blocked'][t]}."
        elif bad and bad[0] != "score":
            s, why = "avoid", bad[1]
        elif ranks[t] < lim.buy_rank:
            s, why = "wait", f"Its score isn't in the top {100 - lim.buy_rank:.0f}% of its sector."
        elif not table.at[t, "vs_200d"] > 0:
            s, why = "wait", "It scores well, but its price is below its 200-day average."
        else:
            s, why = "ready", "It meets the buying rules, but the practice portfolio is full, already has similar stocks, or is at its sector limit."
        r, m = risk["ratio"].at[day, t], risk["month"].at[day, t]
        out[t] = {"s": s, "why": why, "rank": float(ranks[t]), "swing": float(r) if pd.notna(r) else None,
                  "month": float(m) if pd.notna(m) else None}
    return out


def save_state(state: dict) -> None:
    FOLDER.mkdir(exist_ok=True)
    (FOLDER / "state.json").write_text(json.dumps(state, indent=1), encoding="utf-8")


def describe(lim: Limits) -> dict:
    return asdict(lim)
