import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import engine as E

st.set_page_config("Market Stress Lab", layout="wide")
st.title("Market Stress Lab")


def set_scenario(name):
    st.session_state.scenario = name


with st.sidebar:
    st.button("💥 Trigger market crash", type="primary",
              on_click=set_scenario, args=("Market crash",))
    st.button("Restore calm", on_click=set_scenario, args=("Calm market",))
    scenario = st.selectbox("Scenario", list(E.SCENARIOS), key="scenario")
    names = st.multiselect("Assets (5 to 8)", E.ASSETS,
                           ["NVIDIA", "Apple", "Microsoft", "Alphabet", "SpaceX",
                            "Anthropic", "Sovereign Bonds", "Gold"], max_selections=8)
    rf = st.slider("Risk-free rate %", 0.0, 8.0, 5.0, .25) / 100
    cap = st.slider("Max weight per asset %", 20, 100, 60, 5) / 100
    aversion = st.slider("Risk aversion (Markowitz)", 1.0, 15.0, 4.0, .5)
    fat = st.toggle("Fat-tailed returns (Student-t)", True)
    df = st.slider("Tail degrees of freedom (lower is fatter)", 3, 15, 5) if fat else None
    use_jumps = st.toggle("Black swan jumps (Merton)", True)
    lam = st.slider("Expected jumps per year", 0.0, 4.0, 0.5, .25)
    size = st.slider("Average equity jump %", -30, -2, -10) / 100
    source = st.radio("Optimiser inputs", ["Your assumptions", "Estimated from history"])
    seed = int(st.number_input("Random seed", 0, 9999, 42))

if len(names) < 5:
    st.info("Choose at least 5 assets in the sidebar.")
    st.stop()
idx = [E.ASSETS.index(n) for n in names]
key = "-".join(map(str, idx))  ##Fresh editors when the asset set changes

with st.expander("Edit returns, volatilities and correlations"):
    params = st.data_editor(pd.DataFrame(
        {"Return %": [E.MU[i] * 100 for i in idx],
         "Volatility %": [E.VOL[i] * 100 for i in idx]}, index=names), key="p" + key)
    st.caption("NVIDIA, Apple, Microsoft and Alphabet volatilities are estimated from 52-week "
               "ranges. Tesla, SpaceX and Anthropic volatilities, all expected returns "
               "and all correlations are assumptions.")
    st.caption("Edit correlations above the diagonal. Values are mirrored below it.")
    edited = st.data_editor(pd.DataFrame(E.CORR[np.ix_(idx, idx)], names, names),
                            key="c" + key)

mu = params["Return %"].to_numpy(float) / 100
vol = params["Volatility %"].to_numpy(float) / 100
upper = np.triu(np.nan_to_num(edited.to_numpy(float)).clip(-.99, .99), 1)
corr, fixed = E.repair_corr(upper + upper.T + np.eye(len(names)))
if not (np.isfinite(mu).all() and np.isfinite(vol).all() and (vol > 0).all()):
    st.error("Every asset needs a return and a volatility above zero.")
    st.stop()
if fixed:
    st.warning("Those correlations are mutually inconsistent, so the nearest valid matrix is used.")
s_mu, s_vol, s_corr, jump = E.stress(scenario, idx, mu, vol, corr)
sens = np.array(E.SENSITIVITY)[idx]
merton = (lam, size, sens) if use_jumps and lam > 0 else None
if scenario != "Calm market":
    st.error(f"Stress active: {scenario}")

##Three years of history; the scenario takes over for the final six months
calm = E.simulate(mu, vol, corr, 756, df=df, seed=seed, merton=merton)[0]
hist = calm.copy()
if scenario != "Calm market":
    hist[630:] = E.simulate(s_mu, s_vol, s_corr, 756, df=df, seed=seed, merton=merton)[0, 630:]
    hist[630] += np.log1p(jump)

opt_mu, opt_cov = mu, np.outer(vol, vol) * corr
if merton:  ##Jumps add risk that the diffusion covariance leaves out
    opt_cov = opt_cov + lam * size**2 * (1 + 1 / 9) * np.outer(sens, sens)
if source == "Estimated from history":  ##Pre-crisis data only
    simple = np.expm1(calm[:630])
    opt_mu, opt_cov = simple.mean(0) * 252, np.cov(simple.T) * 252
cap = max(cap, 1 / len(names))
books = E.optimise(opt_mu, opt_cov, rf, cap, aversion)

t_mkt, t_opt, t_mc, t_stress = st.tabs(["Market", "Optimiser", "Monte Carlo", "Stress test"])

with t_mkt:
    prices = pd.DataFrame(100 * np.exp(hist.cumsum(0)), columns=names,
                          index=pd.bdate_range(end="2026-12-28", periods=756))
    fig = px.line(prices, log_y=True, labels={"value": "Price (start = 100)", "index": ""})
    if scenario != "Calm market":
        fig.add_vline(x=prices.index[630], line_dash="dash", line_color="red")
    st.plotly_chart(fig)
    a, b = st.columns(2)
    for col, data, title in [(a, hist[:630], "Realised correlation before"),
                             (b, hist[630:], "Realised correlation, last 6 months")]:
        col.plotly_chart(px.imshow(np.corrcoef(data.T), x=names, y=names, zmin=-1,
                                   zmax=1, color_continuous_scale="RdBu_r",
                                   text_auto=".2f", title=title))

with t_opt:
    st.caption("Click a point on the frontier to use that portfolio. Double-click to clear. "
               "Weights are set on pre-crisis assumptions.")
    front = E.frontier(opt_mu, opt_cov, cap)
    pts = np.array([E.stats(w, opt_mu, opt_cov, rf) for w in front])
    fig = go.Figure(go.Scatter(x=pts[:, 1], y=pts[:, 0], mode="lines+markers",
                               name="Efficient frontier", marker_size=10))
    for label, w in books.items():
        r, v, _ = E.stats(w, opt_mu, opt_cov, rf)
        fig.add_scatter(x=[v], y=[r], mode="markers", name=label,
                        marker=dict(size=15, symbol="diamond"))
    fig.update_layout(xaxis=dict(title="Volatility", tickformat=".0%"),
                      yaxis=dict(title="Expected return", tickformat=".0%"))
    event = st.plotly_chart(fig, on_select="rerun", selection_mode="points", key="ef" + key)
    clicked = [p["point_index"] for p in event.selection.points if p["curve_number"] == 0]

    choice = st.radio("Portfolio to test", list(books), index=4, horizontal=True)
    if clicked:
        choice, weights = "Frontier point", front[clicked[0]]
        st.success("Testing the frontier point you clicked.")
    else:
        weights = books[choice]
    table = {**books, **({choice: weights} if clicked else {})}
    st.dataframe(pd.DataFrame(table, index=names).T.style.format("{:.1%}"))
    share = weights * (opt_cov @ weights) / (weights @ opt_cov @ weights)
    st.plotly_chart(px.bar(pd.DataFrame({"Capital": weights, "Risk": share}, index=names),
                           barmode="group", title=f"{choice}: capital vs risk contribution"))
    st.caption("Risk parity balances the risk bars and ignores the max weight setting.")

with t_mc:
    a, b = st.columns(2)
    days = a.slider("Horizon (trading days)", 21, 252, 252, 21)
    n_paths = b.slider("Paths", 1000, 10000, 5000, 1000)
    level = st.radio("Confidence", [.95, .99], horizontal=True, format_func="{:.0%}".format)
    values = E.monte_carlo(weights, s_mu, s_vol, s_corr, jump, days, n_paths, df, merton)
    cols = st.columns(4) + st.columns(4)
    for col, (label, v) in zip(cols, E.risk_metrics(values, level, rf).items()):
        col.metric(label, f"{v:.2f}" if "ratio" in label else f"{v:.1%}")
    fig = go.Figure()
    bands = np.percentile(values, [5, 25, 50, 75, 95], axis=0)
    for p, line in zip([5, 25, 50, 75, 95], bands):
        fig.add_scatter(y=line, name=f"{p}th percentile")
    fig.update_layout(title=f"{choice}: value of 1 invested", xaxis_title="Trading day")
    st.plotly_chart(fig)
    st.plotly_chart(px.histogram(x=values[:, -1] - 1, nbins=80,
                                 title="Distribution of horizon returns"))

with t_stress:
    st.caption("Every portfolio under every scenario: 1 year, 3,000 paths, same random draws.")
    rows = []
    for sc in E.SCENARIOS:
        args = E.stress(sc, idx, mu, vol, corr)
        for label, w in table.items():
            m = E.risk_metrics(E.monte_carlo(w, *args, 252, 3000, df, merton), rf=rf)
            rows.append({"Scenario": sc, "Portfolio": label, **m})
    res = pd.DataFrame(rows)
    fig = px.bar(res, x="Scenario", y="CVaR", color="Portfolio", barmode="group",
                 title="95% CVaR (average loss in the worst 5% of paths)")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig)
    st.dataframe(res.style.format({c: "{:.2f}" if "ratio" in c else "{:.1%}" for c in res.columns[2:]}), hide_index=True)