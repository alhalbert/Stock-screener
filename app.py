"""Stock screener app. Start it with: python -m streamlit run app.py"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import edgar as G
import engine as E
import industry as I

st.set_page_config(page_title="Stock Screener", page_icon="📈", layout="wide")

DARK = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
BLUE, ORANGE, AQUA = ("#338ced", "#e76624", "#00a888") if DARK else ("#257de0", "#f47230", "#00b894")
INK, GRID = ("#9c9c9c", "rgba(255,255,255,.10)") if DARK else ("#666666", "rgba(0,0,0,.08)")
COLORS = {"This strategy": BLUE, E.AVERAGE: ORANGE, **{f: AQUA for f in E.FUND_NAMES.values()}}


def style(fig, height=360, **kw):
    fig.update_layout(height=height, margin=dict(l=0, r=10, t=10, b=0), font=dict(color=INK),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), **kw)
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def bars(series, suffix):
    s = series[::-1]
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=BLUE, width=0.55,
                           text=[f"{v:.0f}{suffix}" for v in s.values], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}: %{x:.1f}" + suffix + "<extra></extra>"))
    fig.update_layout(barcornerradius=4)
    return style(fig, height=60 + 32 * len(s), showlegend=False)


PCT = st.column_config.NumberColumn(format="percent")


def score_col(label):
    return st.column_config.ProgressColumn(label, format="%.0f", min_value=0, max_value=100)


# ---------------------------------------------------------------- settings
with st.sidebar:
    st.header("Settings")
    st.subheader("Where to pick from")
    markets = [m for m in E.MARKETS if st.checkbox(m, value=m != E.NASDAQ, key=f"m_{m}", help={
        E.NASDAQ: "About 550 more companies on the Nasdaq exchange, worth over $2 billion each. "
                  "Riskier, and roughly doubles the download. Press Run analysis after ticking it.",
        }.get(m))]
    st.subheader("What matters most")
    raw = {g: st.slider(g, 0, 50, d, 5, key=f"w_{g}") for g, d in E.DEFAULT_WEIGHTS.items()}
    st.caption("Industry trend and Outside forecasts compare industries with each other. The rest "
               "compare a company with others in its sector.")
    st.subheader("SEC filings")
    mail_file = E.CACHE / "email.txt"
    email = st.text_input("Your email", mail_file.read_text() if mail_file.exists() else "",
                          help="The SEC asks every app that downloads filings to say who is using it. Your email "
                               "is sent only to the SEC and kept on this computer. Leave it blank to skip filings.").strip()
    st.subheader("Portfolio rules")
    n = st.slider("Number of stocks", 12, 40, 22)
    max_stock = st.slider("Most in one stock", 4, 15, 8, format="%d%%") / 100
    max_sector = st.slider("Most in one sector", 10, 40, 20, format="%d%%") / 100
    amount = st.number_input("Example amount to invest ($)", 100, 10_000_000, 10_000, 500)
    st.subheader("Backtest")
    years = st.select_slider("Years of history", [5, 10, 15, 20], 10,
                             help="Press Run analysis again after changing this")
    cost = st.slider("Trading cost per trade (0.01% units)", 0, 50, 10)

rules = E.Rules(n_stocks=n, max_stock=max_stock, max_sector=max_sector)

st.title("Stock Screener")
st.caption("Ranks S&P 500, Nasdaq and Dow companies on traits linked to higher returns, then builds a diversified "
           "portfolio. A research tool, not financial advice. High scores can and do lose money.")

if not markets:
    st.error("Tick at least one market in the sidebar.")
    st.stop()
if sum(raw.values()) == 0:
    st.error("Give at least one group in the sidebar a weight above zero.")
    st.stop()

run = st.button("Run analysis", type="primary")
slot, notice = st.empty(), st.empty()   # fixed spots, so messages don't reset the open tab
if run:
    bar = slot.progress(0.0, "Loading the company lists")
    try:
        uni = E.load_universe(E.NASDAQ in markets)
        market = E.load_prices(list(uni.index) + list(E.FUND_NAMES), years, bar.progress)
        px = market["prices"]
        fund = E.load_fundamentals([t for t in uni.index if t in px], bar.progress)
        uni = E.refine_sectors(uni, fund)
        filings, sec_error = None, ""
        if email:
            try:
                filings = G.load_filings(uni[uni.index.isin(px.columns)], email, bar.progress)
                mail_file.write_text(email)
            except Exception as exc:
                sec_error = str(exc)
        st.session_state.data = (uni, market, fund, filings, sec_error)
        st.session_state.pop("bt", None)
        slot.empty()
    except Exception as exc:
        slot.error(f"Couldn't load the data. {exc}")

if "data" not in st.session_state:
    st.info("Press **Run analysis** to begin. The first run each day takes several minutes while it "
            "downloads data for more than 500 companies.")
    st.stop()

uni, market, fund, filings, sec_error = st.session_state.data
px = market["prices"]
if E.NASDAQ in markets and not uni[E.NASDAQ].any():
    slot.info("Press **Run analysis** to download the extra Nasdaq companies.")
    markets = [m for m in markets if m != E.NASDAQ]
    if not markets:
        st.stop()
chosen = E.in_markets(uni, markets)
fund_ticker = E.benchmark_for(markets)
asof = px.index[-1]
facts_now = fund
if filings is not None and len(filings):
    # Filings up to and including the latest price date count for today's scores.
    ratios = G.ratios_on(filings, asof + pd.Timedelta(days=1), market["close"].loc[asof], market["splits"])
    facts_now = G.blend(fund, ratios)
if "outlook" not in st.session_state:
    st.session_state.outlook = I.load_outlook()
outlook = st.session_state.outlook
table = E.build_table(uni, px, facts_now, raw, chosen, outlook)
if table.empty:
    st.error("No company had enough data to score. Yahoo may be limiting requests: wait 15 minutes "
             "and run it again, or give Momentum and Stability more weight.")
    st.stop()
asked, rules = rules.n_stocks, E.fit_rules(rules, len(table))
port = E.build_portfolio(table, px, rules)

if sec_error:
    notice.warning(f"SEC filings weren't loaded, so scores use Yahoo's figures. {sec_error}")
elif filings is None:
    notice.info("Add your email under **SEC filings** in the sidebar and run the analysis again to use official "
                "filings. Without them, the backtest can't check Quality, Value or Growth.")
elif len(facts_now) < 0.8 * len(uni):
    notice.warning(f"Financials arrived for only {len(facts_now)} of {len(uni)} companies, so many scores "
                   "lean on price alone or are missing. Run the analysis again later to fill the gaps.")

tabs = st.tabs(["Portfolio", "All companies", "One company", "Industries", "Backtest", "Track record"])

# ---------------------------------------------------------------- portfolio
with tabs[0]:
    cash = max(0.0, 1 - port["weight"].sum())
    c = st.columns(4)
    c[0].metric("Stocks", len(port))
    c[1].metric("Sectors", port["sector"].nunique())
    c[2].metric("Average score", f"{port['score'].mean():.0f}")
    c[3].metric("Prices as of", f"{asof:%b %d, %Y}")
    if rules.n_stocks < asked:
        st.info(f"Holding {rules.n_stocks} stocks instead of {asked}, because there are only {len(table)} to choose from.")
    if cash > 0.005:
        st.info(f"Your limits leave {cash:.0%} in cash. Raise a limit or add stocks to invest it all.")
    v = port.assign(dollars=port["weight"] * amount).reset_index(names="ticker")
    st.dataframe(v[["ticker", "name", "sector", "weight", "dollars", "score", "flag", "warnings"]],
                 hide_index=True, width="stretch", height=35 * min(len(v) + 1, 24) + 3, column_config={
                     "ticker": "Ticker", "name": "Company", "sector": "Sector",
                     "weight": st.column_config.NumberColumn("Weight", format="percent"),
                     "dollars": st.column_config.NumberColumn("Example amount", format="$%.0f"),
                     "score": score_col("Score"), "flag": "Flag", "warnings": "Warnings"})
    a, b = st.columns(2)
    if a.button("Save these picks", help="Records today's portfolio so you can check it later"):
        E.save_picks(port, asof, "+".join(markets).replace(" ", "-").replace("$", ""))
        st.success("Saved. Check the Track record tab in a few months.")
    b.download_button("Download as CSV", v.to_csv(index=False), f"portfolio-{asof:%Y-%m-%d}.csv", "text/csv")
    st.subheader("Share in each sector")
    show(bars(port.groupby("sector")["weight"].sum().sort_values(ascending=False) * 100, "%"))

# ---------------------------------------------------------------- all companies
with tabs[1]:
    f1, f2 = st.columns([2, 1])
    pick = f1.multiselect("Sectors", sorted(table["sector"].unique()), placeholder="All sectors")
    only = f2.selectbox("Show", ["Everything", "Flagged", "Flagged and Watch"])
    v = table
    if pick:
        v = v[v["sector"].isin(pick)]
    if only != "Everything":
        v = v[v["flag"].isin(["Flagged"] if only == "Flagged" else ["Flagged", "Watch"])]
    groups = [g for g in E.DEFAULT_WEIGHTS if g in v]
    st.caption(f"{len(v)} companies. Scores compare a company with others in its sector; 50 is typical. "
               "Flagged means top 10% of its sector, rising, and at most one warning.")
    st.dataframe(v.reset_index(names="ticker")[["ticker", "name", "sector", "flag", "score", *groups, "warnings"]],
                 hide_index=True, width="stretch", height=560,
                 column_config={"ticker": "Ticker", "name": "Company", "sector": "Sector", "flag": "Flag",
                                "score": score_col("Score"), "warnings": "Warnings",
                                **{g: st.column_config.NumberColumn(format="%.0f") for g in groups}})

# ---------------------------------------------------------------- one company
with tabs[2]:
    t = st.selectbox("Company", table.index, format_func=lambda x: f"{x} · {table.loc[x, 'name']}")
    r = table.loc[t]
    c = st.columns(4)
    c[0].metric("Score", f"{r['score']:.0f} / 100")
    c[1].metric("Price", f"${r['price']:,.2f}")
    c[2].metric("12-month trend", f"{r['mom_12_1']:+.0%}", help="Return over the past year, leaving out the latest month")
    c[3].metric("Sector", r["sector"])
    if r["warnings"]:
        st.warning("Watch out: " + r["warnings"])
    groups = [g for g in E.DEFAULT_WEIGHTS if g in table and pd.notna(r[g])]
    left, right = st.columns(2)
    with left:
        st.subheader("Score by group")
        fig = bars(r[groups].astype(float), "")
        fig.update_xaxes(range=[0, 108])
        show(fig)
    with right:
        st.subheader("Price, past 2 years")
        s = px[t].dropna()
        fig = go.Figure()
        fig.add_scatter(x=s.index[-504:], y=s.iloc[-504:], name="Price", line=dict(color=BLUE, width=2))
        fig.add_scatter(x=s.index[-504:], y=s.rolling(200).mean().iloc[-504:], name="200-day average",
                        line=dict(color=ORANGE, width=2))
        show(style(fig, 300, hovermode="x unified").update_yaxes(tickprefix="$"))
    facts = {"Return on equity": ("roe", "{:.0%}"), "Profit margin": ("profit_margin", "{:.0%}"),
             "Debt to equity": ("debt_to_equity", "{:.0f}%"), "Earnings yield": ("earnings_yield", "{:.1%}"),
             "Free-cash-flow yield": ("fcf_yield", "{:.1%}"), "EV / EBITDA": ("ev_ebitda", "{:.1f}"),
             "Sales growth": ("revenue_growth", "{:+.0%}"), "Earnings growth": ("earnings_growth", "{:+.0%}"),
             "Volatility": ("vol_1y", "{:.0%}"), "Worst drop, past year": ("max_dd_1y", "{:.0%}"),
             "Analyst target vs price (not scored)": ("analyst_upside", "{:+.0%}")}
    mid = table[table["sector"] == r["sector"]]
    rows = [(k, fmt.format(r[c_]) if pd.notna(r[c_]) else "n/a", fmt.format(mid[c_].median())
             if mid[c_].notna().any() else "n/a") for k, (c_, fmt) in facts.items() if c_ in table]
    if pd.notna(r.get("last_filed")):
        st.caption(f"Financials from the company's SEC report filed {r['last_filed']}, covering the latest 12 months.")
    st.dataframe(pd.DataFrame(rows, columns=["Measure", t, "Sector middle"]), hide_index=True,
                 width="stretch", height=35 * (len(rows) + 1) + 3)

# ---------------------------------------------------------------- industries
with tabs[3]:
    st.subheader("What the numbers show now")
    st.caption("The middle company in each industry with at least 3 scored companies. Trend averages the "
               "columns to its right, ranked against other industries. It describes the recent past: strong "
               "trends often fade.")
    f = E.price_factors(px[[t for t in uni.index if t in px]]).join(facts_now)
    f = f[f["mom_12_1"].notna()]
    by = st.radio("Group by", ["Industry", "Sector"], horizontal=True)
    it = I.industry_table(f, uni["industry" if by == "Industry" else "sector"])
    it = it[it["companies"] >= 3].sort_values("trend", ascending=False).reset_index(names="group")
    show_cols = [c for c in ["group", "trend", "companies", "revenue_growth", "growth_change", "earnings_up", "mom_12_1"] if c in it]
    st.dataframe(it[show_cols], hide_index=True, width="stretch", height=420, column_config={
        "group": by, "trend": score_col("Trend"), "companies": "Companies",
        "revenue_growth": st.column_config.NumberColumn("Sales growth", format="percent"),
        "growth_change": st.column_config.NumberColumn("Growth vs a year ago", format="percent",
                                                       help="Above zero means sales growth is speeding up"),
        "earnings_up": st.column_config.NumberColumn("Share with rising profit", format="percent"),
        "mom_12_1": st.column_config.NumberColumn("12-month price trend", format="percent")})
    if filings is None:
        st.caption("Speed-up and profit columns need SEC filings.")

    st.subheader("What forecasters expect")
    st.caption("Starts with public forecasts from the US Bureau of Labor Statistics (BLS) and PwC. Add IBISWorld or "
               "other figures you have access to. Expected yearly growth is compared with a typical pace: "
               f"{I.TYPICAL['real']}% when inflation is removed (real), {I.TYPICAL['nominal']}% when it is included (nominal). "
               "Forecasts are never part of the backtest, because today's didn't exist in the past.")
    names = sorted(set(uni["sector"])) + sorted(set(uni["industry"].dropna()) - {""} - set(uni["sector"]))
    up = st.file_uploader("Add forecasts from a CSV file", type="csv", help="Use the same columns as the table below")
    if up is not None and st.session_state.get("last_upload") != up.file_id:
        try:
            new, problems = I.clean_outlook(pd.read_csv(up), set(names))
            st.session_state.outlook = I.clean_outlook(pd.concat([outlook, new]).drop_duplicates(
                ["applies_to", "source", "published"], keep="last"))[0]
            st.session_state.last_upload = up.file_id
            st.session_state.outlook_msg = (f"Added {len(new)} forecasts.", problems)
            I.save_outlook(st.session_state.outlook)
            st.session_state.edit_no = st.session_state.get("edit_no", 0) + 1
            st.rerun()
        except Exception as exc:
            st.error(f"Couldn't read that file. {exc}")
    edited = st.data_editor(outlook, num_rows="dynamic", hide_index=True, width="stretch", height=380,
                            key=f"editor_{st.session_state.get('edit_no', 0)}", column_config={
        "applies_to": st.column_config.SelectboxColumn("Industry or sector", options=names, required=True),
        "growth_pct": st.column_config.NumberColumn("Growth % a year", format="%.1f", required=True),
        "basis": st.column_config.SelectboxColumn("Basis", options=["real", "nominal"], required=True),
        "source": "Source", "published": "Published", "years": "Years",
        "link": st.column_config.LinkColumn("Link"), "note": "What it covers"})
    if st.button("Save and rescore"):
        st.session_state.outlook, problems = I.clean_outlook(edited, set(names))
        I.save_outlook(st.session_state.outlook)
        st.session_state.outlook_msg = ("Saved. Scores now use these forecasts.", problems)
        st.session_state.edit_no = st.session_state.get("edit_no", 0) + 1
        st.rerun()
    if "outlook_msg" in st.session_state:
        text, problems = st.session_state.pop("outlook_msg")
        st.success(text)
        for p in problems:
            st.warning(p)

# ---------------------------------------------------------------- backtest
with tabs[4]:
    if filings is not None and len(filings):
        st.write("Replays history month by month, choosing stocks with only what was known then, including only "
                 "SEC reports already filed by each date. It tests everything except Outside forecasts.")
    else:
        st.write("Replays history month by month, choosing stocks with only what was known then. Without SEC "
                 "filings it tests **Momentum, Stability and industry price trends only**.")
    if st.button("Run backtest"):
        bar = st.progress(0.0, "Starting")
        try:
            st.session_state.bt = E.backtest(px, uni, raw, rules, cost, progress=bar.progress,
                                                pick_from=chosen, benchmark=fund_ticker, filings=filings,
                                                close=market["close"], splits=market["splits"])
        except ValueError as exc:
            st.error(str(exc))
        bar.empty()
    bt = st.session_state.get("bt")
    if bt:
        level, text = E.verdict(bt)
        {"good": st.success, "mixed": st.warning, "poor": st.error}[level](text)
        st.caption(f"Tested: {', '.join(bt['tested'])}. Covers {bt['curves'].index[0]:%b %Y} to {bt['curves'].index[-1]:%b %Y}. "
                   "Results are for the settings in use when you last pressed Run backtest. Adjusting "
                   "settings until this looks great makes it meaningless.")
        cv = bt["curves"] * 10000
        fig = go.Figure()
        for name in cv:
            fig.add_scatter(x=cv.index, y=cv[name], name=name, line=dict(color=COLORS[name], width=2),
                            hovertemplate="$%{y:,.0f}")
        st.subheader("Growth of $10,000")
        show(style(fig, 400, hovermode="x unified").update_yaxes(tickprefix="$", tickformat=",.0f"))
        s = bt["stats"].copy()
        for col in ("Yearly return", "Volatility", "Worst drop"):
            s[col] = s[col].map("{:.1%}".format)
        s["Return / risk"] = s["Return / risk"].map("{:.2f}".format)
        s["$10,000 became"] = s["$10,000 became"].map("${:,.0f}".format)
        st.dataframe(s, width="stretch")
        st.subheader("Skill or luck?")
        checks = []
        for name, d in bt["versus"].items():
            checks.append((f"Yearly edge over the {name[0].lower() + name[1:] if name == E.AVERAGE else name}", f"{d['extra_per_year']:+.1%}", "Above 0%", d["extra_per_year"] > 0))
            checks.append((f"Strength of that edge (t-stat, {d['months']} months)", f"{d['t_stat']:.1f}", "2 or more", d["t_stat"] >= 2))
        fair = bt["versus"][E.AVERAGE]
        checks += [
            ("Edge over the average stock, first half / second half",
             f"{fair['first_half']:+.1%} / {fair['second_half']:+.1%}", "Both above 0%",
             min(fair["first_half"], fair["second_half"]) > 0),
            ("Beat this share of 500 random portfolios with the same sector mix",
             f"{bt['random_percentile']:.0f}%", "95% or more", bt["random_percentile"] >= 95),
        ]
        st.dataframe(pd.DataFrame([(a, b, c_, "✅ Pass" if ok else "❌ Fail") for a, b, c_, ok in checks],
                                  columns=["Check", "Result", "Want", ""]), hide_index=True, width="stretch")
        st.subheader("Do higher scores lead to higher returns?")
        st.caption("Next-month return versus the average stock, by score group. A real signal climbs from left to right.")
        q = bt["quintiles"]
        fig = go.Figure(go.Bar(x=["Lowest 20%", "Low", "Middle", "High", "Highest 20%"], y=q.values, width=0.5,
                               marker_color=BLUE, text=[f"{x:+.2f}%" for x in q], textposition="outside",
                               cliponaxis=False, hovertemplate="%{x}: %{y:+.2f}%<extra></extra>"))
        fig.update_layout(barcornerradius=4)
        show(style(fig, 300, showlegend=False).update_yaxes(ticksuffix="%", zeroline=True, zerolinecolor=INK))
        st.caption(f"The strategy replaced about {bt['turnover_per_year']:.0%} of the portfolio per year. In a taxable "
                   "account, that means frequent short-term gains, which aren't deducted here. Companies that failed or left the index "
                   "are missing from the data, which flatters every line except the fund.")
        with st.expander("What it held each month"):
            st.dataframe(bt["history"], hide_index=True, width="stretch",
                         column_config={"date": st.column_config.DateColumn("Decided on"), "holdings": "Holdings"})

# ---------------------------------------------------------------- track record
with tabs[5]:
    st.write("The fairest test: portfolios you saved, followed from that day without changes. "
             "Give it a year or more before reading much into it.")
    tr = E.track_picks(px)
    if tr.empty:
        st.info("Nothing saved yet. Use **Save these picks** on the Portfolio tab.")
    else:
        st.dataframe(tr, hide_index=True, width="stretch",
                     column_config={k: PCT for k in ("Your picks", "S&P 500 fund", "Difference")})
