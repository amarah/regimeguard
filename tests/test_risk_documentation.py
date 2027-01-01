"""Keep the copyable risk example working without live market data."""
from pathlib import Path
import re
from unittest.mock import Mock

import numpy as np
import pandas as pd

from regimeguard import risk


def test_documented_risk_example_runs_offline(monkeypatch, capsys):
    returns = pd.DataFrame({
        'SPY': np.tile([.01, -.02, .005, .015], 20),
        'TLT': np.tile([-.005, .01, .004, -.002], 20),
    })
    prices = 100 * (1 + returns).cumprod()
    download = Mock(return_value=prices)
    monkeypatch.setattr(risk, 'get_prices', download)
    guide = (Path(__file__).parents[1] / 'docs' / 'risk-output.md').read_text()
    snippets = re.findall(r'```python\n(.*?)```', guide, re.DOTALL)
    assert len(snippets) == 1
    namespace = {}

    exec(compile(snippets[0], 'docs/risk-output.md', 'exec'), namespace)

    download.assert_called_once_with(['SPY', 'TLT'], period='3y')
    report = namespace['report']
    assert set(report) == {'VaR_97_5', 'CVaR_97_5', 'DaR_97_5',
                           'worst_sim', 'median_return', 'prob_loss'}
    assert all(np.isfinite(value) for value in report.values())
    output = capsys.readouterr().out
    assert f"5-day CVaR (97.5%): {report['CVaR_97_5']:.2%}" in output
    assert f"Probability of loss over 5 days: {report['prob_loss']:.2%}" in output
