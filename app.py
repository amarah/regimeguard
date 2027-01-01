"""RegimeGuard Dashboard — run with: streamlit run app.py"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from regimeguard.data import get_prices
from regimeguard.regimes import detect_regime
from regimeguard.sizing import size_positions
from regimeguard.risk import monte_carlo_cvar
from regimeguard.stress import run_stress_tests
from regimeguard.clusters import correlation_clusters
from regimeguard.dashboard import run_with_error_boundary
from regimeguard.symbols import normalize_tickers

st.set_page_config(page_title="RegimeGuard", page_icon="🧭", layout="wide")
st.title("🧭 RegimeGuard — Market Regime & Risk Engine")

with st.sidebar:
    ticker_input = st.text_input("Tickers", value="AAPL MSFT NVDA TLT GLD")
    capital = st.number_input("Capital ($)", value=50_000, step=1_000)
    sims = st.slider("MC simulations", 5_000, 50_000, 20_000, step=5_000)
    run_btn = st.button("▶ Run Analysis", type="primary", use_container_width=True)

if not run_btn:
    st.info("Configure your portfolio in the sidebar and hit ▶ Run Analysis.")
    st.stop()

if capital <= 0:
    st.error("Capital must be greater than zero.")
    st.stop()

try:
    tickers = normalize_tickers(ticker_input.split())
except ValueError as error:
    st.error(str(error))
    st.stop()


def run_or_stop(operation, *args, **kwargs):
    return run_with_error_boundary(
        operation, *args, on_error=st.error, on_stop=st.stop, **kwargs
    )


@st.cache_data(show_spinner="Detecting regime...", ttl=12 * 3600)
def cached_regime():
    _, r = detect_regime()
    return r


@st.cache_data(show_spinner="Sizing positions...", ttl=12 * 3600)
def cached_sizes(tickers, capital, mult):
    return size_positions(list(tickers), capital, mult)


regime = run_or_stop(cached_regime)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Current Regime", regime.label, f"{regime.probability:.0%} conf.")
c2.metric("Regime Trend", f"{regime.ann_trend:+.1%}", "/year")
c3.metric("Regime Volatility", f"{regime.ann_vol:.1%}", "annualized")
c4.metric("Exposure Guide", f"{regime.position_multiplier:.0%}", "of normal")

prices = run_or_stop(get_prices, tickers + ["SPY"], "5y")
hist = pd.DataFrame({
    "SPY": prices["SPY"],
    "regime": regime.history.reindex(prices.index),
})
fig = go.Figure()
regime_colors = {
    "RISK-ON": "rgba(22, 163, 74, 0.18)",
    "CHOPPY": "rgba(245, 158, 11, 0.18)",
    "RISK-OFF": "rgba(220, 38, 38, 0.18)",
}
for label, fillcolor in regime_colors.items():
    fig.add_trace(go.Scatter(
        x=hist.index,
        y=hist["SPY"].where(hist["regime"].eq(label)),
        fill="tozeroy",
        fillcolor=fillcolor,
        mode="none",
        name=label,
        connectgaps=False,
        hoverinfo="skip",
    ))
fig.add_trace(go.Scatter(
    x=hist.index, y=hist["SPY"], name="SPY",
    line=dict(color="black", width=1),
))
fig.update_layout(title="SPY with Regime Shading", height=380)
st.plotly_chart(fig, use_container_width=True)

sizes = run_or_stop(
    cached_sizes, tuple(tickers), capital, regime.position_multiplier
)
total = sizes["dollars"].sum() if not sizes.empty else 0
lc, rc = st.columns([1.2, 1])

with lc:
    st.subheader("📊 Position Sizing")
    if sizes.empty:
        st.warning("No valid data for these tickers.")
    else:
        st.dataframe(sizes, use_container_width=True, hide_index=True)
        if total > 0:
            fig_pie = go.Figure(go.Pie(labels=sizes["ticker"], values=sizes["dollars"], hole=0.55))
            fig_pie.update_layout(title="Allocation", height=350)
            st.plotly_chart(fig_pie, use_container_width=True)

with rc:
    st.subheader("🎲 Risk Metrics")
    if total > 0:
        weights = dict(zip(sizes["ticker"], sizes["dollars"] / total))
        risk = run_or_stop(monte_carlo_cvar, weights, sims=sims)
        st.metric("10-day CVaR (95%)", f"{risk['CVaR_95']:.2%}", delta=f"-${total*risk['CVaR_95']:,.0f}", delta_color="inverse")
        st.metric("Max Drawdown at Risk", f"{risk['DaR_95']:.2%}")
        st.metric("P(loss in 10 days)", f"{risk['prob_loss']:.0%}")
        st.caption(f"Fat-tailed Student-t simulation · {sims:,} paths")

        st.subheader("💥 Crisis Replay")
        stress = run_or_stop(run_stress_tests, weights)
        if stress.empty:
            st.info("Crisis replay is not available: no event has usable aligned price history.")
        else:
            st.dataframe(stress, use_container_width=True, hide_index=True)
    else:
        st.info("Risk and crisis replay are not estimated because no positions were allocated.")

st.subheader("🔗 Correlation Clusters (|ρ| ≥ 0.75)")
st.caption(
    "Groups link strong positive or negative return correlations. "
    "Links can be indirect, so not every pair in a group meets the threshold. "
    "A shared group does not necessarily mean same-direction exposure. "
    "A singleton means no linked peer, not proven independence; "
    "constant returns have undefined correlations."
)
for g in run_or_stop(correlation_clusters, tickers):
    badge = "⚠️" if len(g) > 1 else "•"
    suffix = " (no linked peer)" if len(g) == 1 else ""
    st.markdown(f"{badge} `{'` + `'.join(g)}`{suffix}")

st.divider()
st.caption("⚠️ Educational tool — not investment advice. Backtest before trading.")
