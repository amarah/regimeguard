# Reading Monte Carlo risk results

Run this from the repository root after installing `requirements.txt`. The
function fetches three years of adjusted daily closes, or uses its fresh local
cache. It needs at least two aligned daily returns for the positive-weight
holdings. This is a model example, not a suggested portfolio.

```python
from regimeguard.risk import monte_carlo_cvar

report = monte_carlo_cvar(
    {"SPY": 0.6, "TLT": 0.4},
    horizon_days=5,
    sims=10_000,
    alpha=0.975,
    student_t=True,
)
print(f"5-day VaR (97.5%): {report['VaR_97_5']:.2%}")
print(f"5-day CVaR (97.5%): {report['CVaR_97_5']:.2%}")
print(f"Probability of loss over 5 days: {report['prob_loss']:.2%}")
```

`horizon_days` counts simulated daily-return steps, not calendar days.
`alpha` is the tail confidence level, not the probability that the model is
correct. At 0.975, VaR uses the lower 2.5th percentile of terminal returns;
CVaR averages simulated returns at or below that cutoff, then reverses the
sign to express loss. `sims` controls the number of paths. Larger values cost
more memory and time and do not correct model assumptions.

## Units and signs

| Field | Meaning |
| --- | --- |
| `VaR_97_5` | Terminal loss at the selected percentile |
| `CVaR_97_5` | Average terminal loss in the selected lower tail |
| `worst_sim` | Largest terminal loss among the paths actually simulated, not a worst-case bound |
| `median_return` | Median terminal return; positive means a gain |
| `prob_loss` | Fraction of paths with a negative terminal return |
| `DaR_97_5` | Percentile of within-path maximum drawdowns, not terminal loss |

All values are fractions, rounded to four decimal places. For example, a
returned CVaR of `0.08` means 8%, not 0.08%. Applied to a $25,000 modeled
portfolio it corresponds to $2,000. This is a conditional unit-conversion
example, not an expected result from the code above. Negative VaR or CVaR can
occur when the relevant simulated tail still has gains; the function does not
clamp them to zero.

The confidence level also controls the key names: `alpha=0.95` returns
`VaR_95`, `CVaR_95`, and `DaR_95`; `alpha=0.975` uses the `97_5` suffix.
The other keys do not change with confidence.

## Portfolio and model limitations

- Weights must be nonnegative and have a nonzero total. They are normalized to
  sum to one. Passing `{"SPY": 0.3, "TLT": 0.2}` therefore models 60/40 invested
  exposure, not a portfolio with 50% cash. Short positions are not supported.
- Zero-weight holdings are excluded from the data request. Dollar conversion
  should use the value of the invested portfolio represented by the weights.
- The simulation uses fixed daily weights and historical mean/covariance. It
  does not model changing exposures, transaction costs, or liquidity.
- Student-t shocks use five degrees of freedom and variance scaling.
  `student_t=False` selects Gaussian shocks. The fixed random seed makes the
  same data and settings reproducible; fresh prices can still change results.
- The current implementation does not floor simulated equity at bankruptcy.
  Extreme simple-return shocks can produce nonphysical paths. Drawdown peaks
  also start at the first simulated day rather than initial capital, so an
  initial loss may be omitted. Do not interpret DaR or `worst_sim` as a loss cap.
- These are historical-model estimates, not guarantees or forecast accuracy
  statements. A small simulated tail can be especially unstable.
