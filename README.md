# Stock Screener

Scores companies from the S&P 500, Nasdaq and Dow, flags the strongest in each sector, builds a
diversified portfolio, and tests the approach on past prices.
It is a research tool, not financial advice, and it never places trades.

There are two ways to use it:

- **Phone app**: GitHub updates it every weekday after the market closes, free.
- **Computer app**: more controls, such as sliders and typing in forecasts.

## Set up the phone app

You need a free GitHub account. You do this once.

1. On github.com, make a new **public** repository. (Free accounts need it to be public
   for the app's web page to work, so anyone with the link can see the picks.)
2. Put everything in this folder into the repository, including the hidden `.github`
   folder. On a Mac, press Cmd+Shift+. in Finder to see it. On GitHub, use
   **Add file > Upload files** and drag everything in.
3. **Settings > Pages**: set Source to **GitHub Actions**.
4. **Settings > Secrets and variables > Actions > New repository secret**: name it
   `SEC_EMAIL` and enter your email. It stays hidden and is sent only to the SEC, which
   asks apps to say who is using them.
5. **Actions > Update stock app > Run workflow**. The first run can take a while.
6. Open the address shown under **Settings > Pages** on your phone.
   - iPhone: in Safari, Share > Add to Home Screen.
   - Android: in Chrome, menu > Add to Home screen.

To change the weights or limits, edit `settings.json` in the repository. The next update
uses them. Nasdaq companies outside the Nasdaq-100 are only in the computer app.

Once SEC filings are on, the first portfolio of each month is saved in `saved_picks/` and followed under **Results > Live test**.
If an update fails, the phone keeps showing the last good one. Yahoo sometimes blocks
shared servers like GitHub's; if a run fails for that reason, run it again later.

## What changed between runs

`history/runs.json` keeps each trading day's picks, so the app can show which companies
came in or dropped out and why. **Results > Live test** shows the saved picks day by day.

## Live prices

Tap the dot at the top of the phone app and paste a free key from finnhub.io. The key is
saved only on your phone and sent only to Finnhub; never put it in this repository. Live
prices are for display: scores and practice trades use closing prices. News and option
prices refresh a few times on trading days, though GitHub's timer often runs late.

## The practice portfolio

The Practice tab trades $10,000 of pretend money by fixed rules, with a reason for each
trade. It never places real trades. Orders are decided after one close and filled at the
next, with costs. Change the thresholds under `practice_rules` in `settings.json`.
Its records are in `practice/`. Delete that folder to start over.

`research/trading_rules.py` tested the rules. The sell threshold was chosen on 2011-2019
only. Trading less helped then (14.2% a year, SPY 13.1%) but not from 2020 (7.9%, SPY
14.0%), so it is not a proven edge.

## What was tried to beat the market

`research/experiment.py` tested 27 signals and 15 strategies, including SEC news events,
insider trades, price patterns and two pattern-learning models. The rules were fixed
before seeing results: choose on 2014-2019, then check the winner once from 2020.
**Nothing passed.** The winner made 10.7% a year against 14.2% for SPY, so the scoring
was left alone. To repeat it: **Actions > Research experiment > Run workflow**. The years
from 2020 have now been looked at, so a new idea needs fresh data to be a fair test.

`news_log/` and `forecast_log/` record headline tone, analyst forecasts and option-implied
volatility daily (`estimates_log/` holds the first days of forecasts),
so they can be tested when there's enough history.

## Run it on a computer

1. Install Python 3.11 or newer from python.org. On Windows, tick "Add Python to PATH".
2. Unzip this folder and open a terminal inside it.
3. Run:

       python -m pip install -r requirements.txt
       python -m streamlit run app.py

   On a Mac, type `python3` instead of `python`.
4. The app opens in your browser. Type your email under **SEC filings** in the sidebar,
   then press **Run analysis**. The SEC asks every app that downloads filings to say
   who is using it. Your email goes only to the SEC and stays on your computer.

The first run downloads prices, financials and years of SEC filings for more than 500
companies, so allow plenty of time. Filings are refreshed weekly, the rest daily. In between, it uses the saved copy in `cache/`.

## Where it picks from

Tick any mix in the sidebar:

- **S&P 500**: about 500 large US companies
- **Nasdaq-100**: the 100 largest non-financial companies on the Nasdaq exchange
- **Dow 30**: 30 household names, all of them already in the S&P 500
- **Other Nasdaq over $2B**: about 550 more, mostly smaller and riskier. Off by
  default because it roughly doubles the download.

Companies are always ranked against their whole sector across everything loaded, so
a Dow stock's score is its standing among all large companies, not just the Dow.
A company needs one full year of trading before it can be scored.
Results are compared with a matching fund: SPY, QQQ or DIA (SPY for a mix).

## How a company is scored

Company traits are ranked against others in the same sector (0-100, 50 = typical).
The last two groups compare whole industries with each other.

| Group | Default weight | What it looks at |
|---|---|---|
| Momentum | 30 | 12- and 6-month return (skipping the latest month), price vs 200-day average |
| Quality | 25 | Return on equity and assets, profit margin, debt |
| Value | 20 | Earnings yield, free-cash-flow yield (plus EV/EBITDA when filings are off) |
| Growth | 15 | Sales growth, earnings growth |
| Stability | 10 | Volatility, worst drop in the past year |
| Industry trend | 15 | The industry's typical sales growth, whether growth is speeding up, share of companies with rising profit, 12-month price trend |
| Outside forecasts | 5 | Published growth forecasts for the industry |

The weights don't need to add up to 100; the app scales them.

With SEC filings on, financials come from each company's latest 10-K or 10-Q, and
Yahoo fills gaps. Foreign companies that don't file those forms use Yahoo.

## Industry forecasts (BLS, PwC, IBISWorld)

The **Industries** tab lists the forecasts used. It starts with public figures from the
US Bureau of Labor Statistics and PwC, each with a link. Matching their categories to
stock-market industries was a judgment call, so check any that matter to you.
These figures don't update themselves.

IBISWorld needs a subscription, so none of its figures are included. If you have access,
perhaps through a school or public library, type in its yearly growth forecast or upload
a CSV with these columns:

    applies_to,growth_pct,basis,source,published,years,link,note

- `applies_to` must match an industry or sector name shown in the app.
- `basis` is `real` if inflation has been removed, `nominal` if not. Check the report.
- Keep to your subscription's terms, and don't pass its figures on with the app.

A forecast is compared with a typical pace: 2.0% a year for real figures (the BLS forecast
for all industries) and 4.5% for nominal ones (that plus an assumed 2.5% inflation).
Each point above or below moves the score 10 points from 50.

Fast industry growth does not reliably mean good stock returns, because prices often
already reflect it. That is why this group has a small weight.

**Flagged** = top 10% of its sector, in an uptrend, at most one warning.
**Watch** = top 25% of its sector and in an uptrend.

The portfolio takes the best company from each sector first, then the best of
the rest, with limits on stock size, sector size, and near-duplicate stocks.

## What the backtest can and cannot tell you

- It decides with only the data available at the time, trades a day later, and charges costs.
- With SEC filings on, it tests every group except Outside forecasts, using only reports
  filed before each date and the figures as first reported.
- With filings off, it tests only Momentum, Stability and industry price trends.
- Outside forecasts are never tested. Today's forecasts didn't exist in the past.
- Companies label figures differently in filings, so some values will be missing.
- Companies that were dropped from the index or failed are missing from the free
  list. That makes every result look better than real life ("survivorship bias").
  Comparing with the average stock on your list cancels much of this; comparing with a fund does not.
- There are no free past membership lists for the Nasdaq or Dow, so the app uses today's.
  Those companies are there partly because they already rose, which inflates the
  backtest. S&P 500 companies count only from the date they joined that index.
- When Yahoo supplies the figures for foreign companies that report in another currency, Value is left blank.
- Changing settings until the backtest looks great will fool you.
- Taxes are not included, and this strategy trades often.

The fair test is **Save these picks**, then checking the Track record tab months later.

## Files

- `engine.py`: prices, scoring, portfolio, backtest
- `edgar.py`: SEC filings
- `industry.py`: industry trends and forecasts
- `app.py`: the screens
- `publish.py`, `web/`, `settings.json`, `.github/`: the phone app and its daily update
- `lists/`: backup membership lists and the starting forecasts
- `my_outlook.csv`: your own forecasts, created when you save them

## If something breaks

Prices come from Yahoo Finance through the unofficial `yfinance` library, which
breaks when Yahoo changes things. Try `python -m pip install -U yfinance`, wait
15 minutes, and run again.
