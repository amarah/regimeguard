from unittest.mock import Mock

import pytest

from regimeguard.dashboard import run_with_error_boundary


def test_error_boundary_returns_successful_analysis():
    report = Mock()
    stop = Mock()

    result = run_with_error_boundary(
        lambda value: value * 2,
        4,
        on_error=report,
        on_stop=stop,
    )

    assert result == 8
    report.assert_not_called()
    stop.assert_not_called()


def test_error_boundary_reports_expected_analysis_failure():
    report = Mock()
    stop = Mock(side_effect=RuntimeError("stopped"))

    with pytest.raises(RuntimeError, match="stopped"):
        run_with_error_boundary(
            lambda: (_ for _ in ()).throw(ValueError("Price download failed.")),
            on_error=report,
            on_stop=stop,
        )

    report.assert_called_once_with("Price download failed.")
    stop.assert_called_once_with()


def test_error_boundary_does_not_hide_programming_errors():
    with pytest.raises(RuntimeError, match="bug"):
        run_with_error_boundary(
            lambda: (_ for _ in ()).throw(RuntimeError("bug")),
            on_error=Mock(),
            on_stop=Mock(),
        )
