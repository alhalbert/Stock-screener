"""Monte Carlo: the range of years a portfolio could have, not a forecast of which one happens.

It replays random 21-day stretches of real history for the portfolio and the index fund
together, so crashes and quiet spells keep their true shape. Our research found no edge, so
picks and fund are ASSUMED to average the same yearly return. What differs is risk.
"""
import numpy as np
import pandas as pd

AVERAGE_RETURN = 0.08      # a round-number assumption for a typical year, not a forecast
PATHS, BLOCK, DAYS = 5000, 21, 252


def simulate(weights: pd.Series, prices: pd.DataFrame, fund: str, share: float, seed: int = 0) -> dict:
    """`share` goes into the picks and the rest into the index fund."""
    r = prices[list(weights.index) + [fund]].pct_change(fill_method=None).iloc[1:]
    f = r[fund].fillna(0)
    # A stock too young for part of the history moves with the fund on those days.
    picks = r[list(weights.index)].apply(lambda c: c.fillna(f)).mul(weights).sum(axis=1)
    target = AVERAGE_RETURN / 252
    f, picks = (f - f.mean() + target).to_numpy(), (picks - picks.mean() + target).to_numpy()
    mine = share * picks + (1 - share) * f
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(f) - BLOCK, (PATHS, DAYS // BLOCK))
    days = (starts[:, :, None] + np.arange(BLOCK)).reshape(PATHS, -1)
    a, b = np.cumprod(1 + mine[days], axis=1), np.cumprod(1 + f[days], axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((PATHS, 1)), a], axis=1), axis=1)[:, 1:]
    monthly = np.concatenate([np.ones((PATHS, 1)), a[:, BLOCK - 1::BLOCK]], axis=1)
    return {"bands": {str(q): np.percentile(monthly, q, axis=0).tolist() for q in (5, 25, 50, 75, 95)},
            "loss": float((a[:, -1] < 1).mean()), "drop20": float(((a / peak).min(axis=1) < 0.80).mean()),
            "behind5": float((a[:, -1] < b[:, -1] - 0.05).mean()), "ahead5": float((a[:, -1] > b[:, -1] + 0.05).mean())}
