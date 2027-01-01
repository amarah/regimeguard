# 🧭 RegimeGuard

**A regime-aware portfolio risk engine for equity traders.**

RegimeGuard is designed to answer six practical questions: what market regime are we in, how much should each position be sized, how bad can the portfolio get, which holdings are secretly the same trade, how would the portfolio have behaved through major crashes, and what options hedges can address modeled tail risk.

> ⚠️ Educational risk analysis only — not investment advice.

## Features

| Module | What it does |
|---|---|
| Regime detection | 3-state HMM on SPY returns, realized volatility, and momentum; GMM fallback |
| Position sizing | Fractional Kelly × regime multiplier × volatility targeting |
| Tail risk | Fat-tailed Student-t Monte Carlo, VaR, CVaR / expected shortfall, Drawdown-at-Risk |
| Crisis replay | Historical portfolio stress tests for GFC, COVID, 2022 bear market, and Volmageddon |
| Correlation clusters | Union-find grouping of holdings with absolute return correlation ≥ 0.75 |
| Protective puts | CVaR-linked put candidate ranking |
| Collars | Zero-cost / low-cost protective collar finder |
| Put spreads | Bear put-spread builder with capped protection |
| IV skew | Downside-versus-upside implied-volatility analysis |
| Backtester | Monthly-rebalanced regime-aware strategy versus equal-weight buy-and-hold and SPY |
| Dashboard | Streamlit interface for regime, sizing, risk, stress, and clusters |
| Alerts | Discord and Telegram notifications via GitHub Actions |

## Repository structure

```text
regimeguard/
├── regimeguard/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── regimes.py
│   ├── sizing.py
│   ├── risk.py
│   ├── stress.py
│   ├── clusters.py
│   ├── dashboard.py
│   ├── options.py
│   ├── skew.py
│   ├── symbols.py
│   ├── backtest.py
│   └── alerts.py
├── app.py
├── cli.py
├── .github/workflows/
│   ├── daily-regime.yml
│   └── ci.yml
├── tests/
│   └── test_*.py
├── requirements.txt
├── Dockerfile
├── .gitignore
├── .env.example
└── README.md
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run the CLI:

```bash
python cli.py --tickers AAPL MSFT NVDA --capital 50000
```

Run the extended analysis:

```bash
python cli.py --tickers AAPL MSFT NVDA --capital 50000 --hedge --skew --backtest
```

JSON output is available with `--json`.

Invalid command-line arguments exit with status 2. Expected analysis failures,
such as unavailable prices or insufficient history, print a short error to
stderr and exit with status 1. JSON mode emits no result when its analysis
fails. Unexpected programming errors retain their tracebacks for debugging.

## Dashboard

```bash
streamlit run app.py
```

Configure tickers, capital, and Monte Carlo simulations in the sidebar, then run the analysis. The dashboard displays the current regime, regime statistics, SPY regime history, position sizing, tail-risk metrics, crisis replay, and correlation clusters.

When sizing allocates no dollars, the dashboard explicitly marks risk and
crisis replay as not estimated and omits the allocation pie. This is different
from an allocated portfolio whose simulation estimates zero loss. Available
regime, sizing, and correlation results remain visible.

Correlation clusters use absolute return correlations. A strongly inverse pair
can share a group, and groups can include indirect links through another holding.
Membership does not mean every pair exceeds the threshold or has same-direction
exposure. Inspect the individual holdings before interpreting a group as a
concentration warning.
Singletons are labeled **no linked peer**, not independent or low-risk.
They can reflect correlations below the threshold or undefined correlations
from constant returns. A flat price history is not evidence of diversification.

When no crisis window has usable aligned history, the dashboard and text CLI
mark crisis replay as unavailable instead of showing an empty table or omitting
the section. This is not a zero-loss estimate. The text skew report also lists
each ticker with unavailable data; it requires a usable spot and paired put/call
IV quotes at a qualifying 20 to 45 day expiry. Other available results remain
visible. These notices do not change analysis or CLI exit codes.

## Docker

```bash
docker build -t regimeguard .
docker run --rm -p 8501:8501 regimeguard
```

Then open the Streamlit application on port 8501.

## Alerts and GitHub Actions

The scheduled workflow runs after the U.S. market close on weekdays and can send a compact regime/CVaR report through Discord and/or Telegram.

Analysis errors and failures of every configured alert channel fail the workflow
instead of appearing as a successful daily check. Inspect the failed run's logs
before rerunning it; the workflow does not retry notification delivery.

Add these GitHub Actions secrets:

| Secret | Purpose |
|---|---|
| `RG_DISCORD_WEBHOOK` | Discord incoming webhook |
| `RG_TELEGRAM_TOKEN` | Telegram bot token |
| `RG_TELEGRAM_CHAT_ID` | Telegram destination chat ID |

No secrets are stored in source code. `.env` is ignored locally and `.env.example` documents the expected environment variables.

Alert delivery checks the HTTP response before reporting success. Rejected
requests and network failures raise an error instead of appearing as sent.
Transport failures raise `AlertDeliveryError` with the channel name, without
including the credential-bearing request URL or the original exception chain
in standard tracebacks. Avoid logging exception locals or request objects.
Each configured channel is attempted independently, so a Discord failure does
not block Telegram or vice versa. If every configured delivery fails, the run
raises `AlertDeliveryError`. Requests are not retried.

Telegram messages are sent as plain text. Underscores, brackets, asterisks,
and backticks remain literal rather than being parsed as Markdown, so report
text such as `CVaR_95` does not need escaping. The CLI alert uses plain text
for both channels.

Discord alerts disable user, role, and everyone mentions through
[`allowed_mentions`](https://docs.discord.com/developers/resources/message#allowed-mentions-object).
Report text is preserved, but mention-like text cannot ping recipients. This
does not disable ordinary channel notifications or change Telegram delivery.

## How the engine works

### 1. Market regime

SPY daily returns are combined with 21-day annualized realized volatility and 63-day momentum. A three-state Gaussian HMM is preferred; when `hmmlearn` is unavailable, the implementation falls back to a Gaussian Mixture Model. States are ranked by mean return and labeled **RISK-ON**, **CHOPPY**, and **RISK-OFF**.

The current state maps to exposure guidance of 100%, 60%, or 25% of normal respectively.

### 2. Position sizing

For each holding, recent daily returns estimate win rate and average win/loss payoff. Half-Kelly sizing is then multiplied by the regime exposure multiplier and reduced when annualized volatility exceeds the portfolio volatility target. Individual weights are capped by configuration.

### 3. Tail risk

Portfolio return paths are simulated with a correlated covariance structure. The default tail model uses Student-t scaling with five degrees of freedom. The engine reports 95% VaR, 95% CVaR, worst simulated loss, probability of loss, and Drawdown-at-Risk.

For Python callers, `monte_carlo_cvar(weights, student_t=False)` selects Gaussian
shocks instead. The switch requires a boolean; strings such as `"false"`, numbers,
and `None` are rejected before prices are fetched to avoid selecting the wrong
model from configuration values.

See [Reading Monte Carlo risk results](docs/risk-output.md) for a Python API
example, confidence-dependent keys, percentage and dollar units, weight
normalization, and the current drawdown and extreme-path limitations.

### 4. Historical stress

Actual portfolio weights are replayed through the configured historical crisis windows and compared with SPY. The report includes total portfolio return, maximum drawdown, SPY return, relative performance, and a simple recovery-time estimate.

The replay applies the same supplied weights to each daily return, then
compounds those portfolio returns. It therefore models constant weights, not a
buy-and-hold portfolio whose weights drift. For example, if two assets both
finish at their starting prices after moving in opposite directions, a
rebalanced portfolio can still have a nonzero return.

Python callers' weights are used as supplied, not rescaled to sum to one. A
long-only weight total of 0.5 leaves the other half in zero-return cash. The CLI
and dashboard instead pass weights normalized to allocated dollars, so their
replay describes the invested portion, not the entire account including idle
cash. The replay omits rebalancing costs, cash interest, and financing costs.
Missing adjacent prices are excluded rather than filled; a reported window
can therefore cover only part of the event's returns.

### 5. Linked exposures

Absolute daily-return correlations at or above 0.75 are joined with a union-find structure. A cluster can contain assets that move together or assets that move in opposite directions. Treat it as a prompt to review a shared risk factor, not an automatic claim that every member is redundant. An inverse asset may be an intentional hedge.

### 6. Options hedging

The options module uses live Yahoo Finance option chains to rank protective puts, find low-cost collars, and build bear put spreads. The put optimizer links candidate protection to modeled CVaR.

The skew report compares put and call IV from the same expiry, chosen nearest
30 days within a 20-to-45-day window. It uses the closest available put strike
at or below 93% of spot and call strike at or above 107%. Positive skew means
put IV exceeds call IV; the printed difference is in percentage points.
This snapshot does not compare historical IV, measure fair value, or identify
a good time to hedge. The legacy Python keys `put_iv_25d_proxy` and
`call_iv_25d_proxy` remain for compatibility, but selection is by moneyness,
not measured 25-delta quotes.

### 7. Backtesting

The backtester rebalances monthly using Kelly and volatility-targeting inputs and applies the regime multiplier. It compares the resulting equity curve with equal-weight buy-and-hold and SPY. The current implementation is explicitly a fast full-history regime fit; strict walk-forward refitting remains a roadmap item.

## Example CLI output

A typical run contains sections for:

```text
REGIMEGUARD v1.0

🧭 REGIME: RISK-ON (... confidence)
📊 POSITION SIZING (Kelly × regime × vol-target)
🎲 RISK (10-day horizon, fat-tailed MC)
💥 HISTORICAL CRISIS REPLAY
🔗 EXPOSURE CLUSTERS
🛡️ PROTECTIVE PUT OPTIMIZER
📐 IV SKEW ANALYSIS
⏪ STRATEGY BACKTEST
```

Exact values depend on the live market data returned by Yahoo Finance.

## Development and testing

Install the development dependencies from `requirements.txt`, then run:

```bash
python -m pytest tests/ -v
```

The tests cover risk calculations, regime availability, correlation and stress
data gaps, option and skew boundaries, alert delivery, CLI normalization, and
price caching. HTTP requests and market-data downloads are replaced with test
doubles, so tests do not send notifications or contact Yahoo Finance. Cache
tests use temporary Parquet files.

## Data and operational notes

- Market data is fetched through `yfinance`.
- Risk simulation and crisis replay ignore zero-weight holdings when requesting
  and aligning prices. Crisis replay still requests SPY as its benchmark.
- Local price data is cached as Parquet for 12 hours by the package data layer.
- Cache refreshes write to a temporary file before an atomic replacement, so
  a failed write leaves the previous cache intact. Errors still propagate;
  stale prices are not silently substituted for a failed refresh.
- Empty downloads raise a clear error and are not cached. Existing empty cache
  entries are retried, so a temporary data outage does not block the next run.
- Fresh and cached prices both exclude rows where every symbol is missing;
  partially populated rows remain. Cache expiry uses elapsed seconds, independent
  of the machine's timezone. Future-dated cache files are refreshed.
- Price results include only the requested symbols, in request order. Extra
  provider or cached columns cannot add holdings to correlation clusters or
  keep rows where all requested prices are missing.
- Option chains are live external data and can occasionally fail when Yahoo changes its API.
- Weekend runs can contain stale market quotes.
- A first long-period backtest can take materially longer because regime fitting is computationally heavier.
- The default scheduled workflow uses a fixed example portfolio; edit `.github/workflows/daily-regime.yml` for a different portfolio.

## Implemented vs roadmap

### Implemented

- [x] 3-state HMM / GMM regime engine
- [x] Fractional Kelly sizing
- [x] Volatility targeting
- [x] Student-t Monte Carlo CVaR
- [x] Drawdown-at-Risk
- [x] Historical crisis replay
- [x] Correlation clustering
- [x] Protective put optimizer
- [x] Collar optimizer
- [x] Bear put-spread builder
- [x] IV skew analyzer
- [x] Strategy backtester
- [x] Streamlit dashboard
- [x] Discord / Telegram alerts
- [x] GitHub Actions CI and scheduled analysis
- [x] Docker support

### Roadmap

- [ ] Strict walk-forward regime refitting in the backtester
- [ ] More sophisticated option-chain liquidity and spread-cost filters
- [ ] Additional historical stress regimes and custom user-defined scenarios
- [ ] Portfolio-level optimization across hedge instruments
- [ ] Persistent dashboard deployment and richer regime visualizations

## Disclaimer

RegimeGuard is an educational quantitative-risk analysis project. Its outputs are estimates based on historical market data, model assumptions, and simulated scenarios. They are not guarantees of future performance and are not investment, trading, legal, or financial advice.
