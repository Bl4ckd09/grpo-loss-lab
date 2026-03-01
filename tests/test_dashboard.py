"""Tests for the dashboard module.

Since the full Streamlit dashboard requires a running Streamlit server,
these tests focus on the entry-point logic and streamlit detection.
"""

import sys
from unittest import mock

import pytest

from grpo_loss_lab.dashboard import _check_streamlit, main


class TestCheckStreamlit:
    def test_returns_bool(self):
        result = _check_streamlit()
        assert isinstance(result, bool)

    def test_false_when_import_fails(self):
        """Simulate streamlit not installed."""
        with mock.patch.dict(sys.modules, {"streamlit": None}):
            # Patching sys.modules with None causes ImportError on import
            assert _check_streamlit() is False

    def test_true_when_import_succeeds(self):
        """Simulate streamlit installed."""
        fake_streamlit = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"streamlit": fake_streamlit}):
            assert _check_streamlit() is True


class TestMainEntryPoint:
    def test_exits_without_streamlit(self):
        """main() should exit with code 1 when streamlit is missing."""
        with mock.patch(
            "grpo_loss_lab.dashboard._check_streamlit", return_value=False
        ):
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 1

    def test_calls_run_dashboard_with_streamlit(self):
        """main() should call _run_dashboard when streamlit is available."""
        with mock.patch(
            "grpo_loss_lab.dashboard._check_streamlit", return_value=True
        ):
            with mock.patch(
                "grpo_loss_lab.dashboard._run_dashboard"
            ) as mock_run:
                main()
                mock_run.assert_called_once()


class TestPublicImports:
    """Verify that the public API is importable from the top-level package."""

    def test_version(self):
        import grpo_loss_lab
        assert hasattr(grpo_loss_lab, "__version__")
        assert isinstance(grpo_loss_lab.__version__, str)

    def test_all_exports(self):
        import grpo_loss_lab
        for name in grpo_loss_lab.__all__:
            assert hasattr(grpo_loss_lab, name), f"Missing export: {name}"

    def test_new_exports_present(self):
        """Verify the newly added exports are importable."""
        from grpo_loss_lab import (
            AdvantageResult,
            sweep_parameter,
            plot_parameter_sweep,
            VARIANT_COLORS,
        )
        assert AdvantageResult is not None
        assert callable(sweep_parameter)
        assert callable(plot_parameter_sweep)
        assert isinstance(VARIANT_COLORS, dict)
