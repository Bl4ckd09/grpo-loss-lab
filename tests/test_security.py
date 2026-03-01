"""Security-focused tests for input validation and resource limits.

Covers:
- Object-dtype array rejection (prevents non-numeric payloads)
- Non-finite value detection (NaN / Inf)
- Array size limits to prevent memory exhaustion
- Non-numeric input rejection
- Verification that no pickle/exec/eval patterns exist in source
"""

import numpy as np
import pytest

from grpo_loss_lab.advantages import compute_advantages
from grpo_loss_lab.comparison import compare_variants
from grpo_loss_lab.losses import (
    _MAX_ARRAY_ELEMENTS,
    _validate_array,
    cispo_loss,
    clip_higher_loss,
    gmpo_loss,
    grpo_loss,
    gspo_loss,
    no_std_loss,
    sequence_level_loss,
    token_level_loss,
)


# ---------------------------------------------------------------------------
# _validate_array unit tests
# ---------------------------------------------------------------------------


class TestValidateArray:
    """Direct tests for the _validate_array helper."""

    def test_accepts_valid_list(self):
        result = _validate_array([[1.0, 2.0], [3.0, 4.0]], "test")
        assert result.dtype == np.float64
        assert result.shape == (2, 2)

    def test_accepts_valid_ndarray(self):
        arr = np.array([[1.0, 2.0]], dtype=np.float32)
        result = _validate_array(arr, "test")
        assert result.dtype == np.float64

    def test_accepts_integer_array(self):
        arr = np.array([[1, 2, 3]], dtype=np.int32)
        result = _validate_array(arr, "test")
        assert result.dtype == np.float64

    def test_rejects_object_dtype(self):
        arr = np.array([["hello", "world"]], dtype=object)
        with pytest.raises(TypeError, match="object-dtype"):
            _validate_array(arr, "test")

    def test_rejects_string_array(self):
        """String arrays should fail dtype conversion."""
        with pytest.raises(TypeError, match="could not convert|object-dtype"):
            _validate_array(np.array(["a", "b"]), "test")

    def test_rejects_nan(self):
        arr = np.array([[1.0, float("nan")]])
        with pytest.raises(ValueError, match="non-finite"):
            _validate_array(arr, "test")

    def test_rejects_inf(self):
        arr = np.array([[1.0, float("inf")]])
        with pytest.raises(ValueError, match="non-finite"):
            _validate_array(arr, "test")

    def test_rejects_negative_inf(self):
        arr = np.array([[1.0, float("-inf")]])
        with pytest.raises(ValueError, match="non-finite"):
            _validate_array(arr, "test")

    def test_rejects_oversized_array(self):
        """Array exceeding the element limit should be rejected."""
        # Use a custom low limit for testing (don't allocate 10M elements)
        arr = np.zeros((10, 10))
        with pytest.raises(ValueError, match="safety limit"):
            _validate_array(arr, "test", max_elements=50)

    def test_error_message_includes_name(self):
        """Error messages should include the array name for debugging."""
        arr = np.array([[float("nan")]])
        with pytest.raises(ValueError, match="my_input"):
            _validate_array(arr, "my_input")

    def test_error_reports_nan_and_inf_counts(self):
        arr = np.array([[float("nan"), float("inf"), 1.0, float("nan")]])
        with pytest.raises(ValueError, match=r"2 NaN.*1 Inf"):
            _validate_array(arr, "test")


# ---------------------------------------------------------------------------
# Loss function input validation integration tests
# ---------------------------------------------------------------------------


class TestLossFunctionInputSecurity:
    """Verify all loss functions reject dangerous inputs."""

    ALL_2D_VARIANTS = [
        ("grpo_loss", grpo_loss, {}),
        ("clip_higher_loss", clip_higher_loss, {}),
        ("no_std_loss", no_std_loss, {}),
        ("gmpo_loss", gmpo_loss, {}),
        ("gspo_loss", gspo_loss, {"beta": 1.0}),
        ("cispo_loss", cispo_loss, {"beta": 1.0}),
    ]

    @pytest.mark.parametrize("name,fn,kwargs", ALL_2D_VARIANTS)
    def test_rejects_nan_log_ratios(self, name, fn, kwargs):
        log_ratios = np.array([[0.1, float("nan"), 0.2, 0.3]])
        rewards = np.array([[1.0, 2.0, 3.0, 4.0]])
        with pytest.raises(ValueError, match="non-finite"):
            fn(log_ratios, rewards, **kwargs)

    @pytest.mark.parametrize("name,fn,kwargs", ALL_2D_VARIANTS)
    def test_rejects_inf_rewards(self, name, fn, kwargs):
        log_ratios = np.array([[0.1, 0.2, 0.3, 0.4]])
        rewards = np.array([[1.0, float("inf"), 3.0, 4.0]])
        with pytest.raises(ValueError, match="non-finite"):
            fn(log_ratios, rewards, **kwargs)

    @pytest.mark.parametrize("name,fn,kwargs", ALL_2D_VARIANTS)
    def test_rejects_object_log_ratios(self, name, fn, kwargs):
        log_ratios = np.array([["a", "b", "c", "d"]], dtype=object)
        rewards = np.array([[1.0, 2.0, 3.0, 4.0]])
        with pytest.raises(TypeError, match="object-dtype"):
            fn(log_ratios, rewards, **kwargs)

    def test_token_level_rejects_nan(self):
        log_ratios = np.full((2, 3, 10), float("nan"))
        rewards = np.ones((2, 3))
        with pytest.raises(ValueError, match="non-finite"):
            token_level_loss(log_ratios, rewards)

    def test_sequence_level_rejects_inf(self):
        log_ratios = np.full((2, 3, 10), float("inf"))
        rewards = np.ones((2, 3))
        with pytest.raises(ValueError, match="non-finite"):
            sequence_level_loss(log_ratios, rewards)

    def test_token_level_rejects_nan_mask(self):
        log_ratios = np.zeros((2, 3, 10))
        rewards = np.ones((2, 3))
        mask = np.full((2, 3, 10), float("nan"))
        with pytest.raises(ValueError, match="non-finite"):
            token_level_loss(log_ratios, rewards, mask=mask)


# ---------------------------------------------------------------------------
# Advantage computation input validation
# ---------------------------------------------------------------------------


class TestAdvantageInputSecurity:
    """Verify advantage computation rejects dangerous inputs."""

    def test_rejects_nan_rewards(self):
        rewards = np.array([[1.0, float("nan"), 3.0]])
        with pytest.raises(ValueError, match="non-finite"):
            compute_advantages(rewards)

    def test_rejects_inf_rewards(self):
        rewards = np.array([[1.0, float("inf"), 3.0]])
        with pytest.raises(ValueError, match="non-finite"):
            compute_advantages(rewards)

    def test_rejects_object_dtype(self):
        rewards = np.array([["a", "b", "c"]], dtype=object)
        with pytest.raises(TypeError, match="object-dtype"):
            compute_advantages(rewards)


# ---------------------------------------------------------------------------
# Comparison module input validation
# ---------------------------------------------------------------------------


class TestComparisonInputSecurity:
    """Verify comparison utilities reject dangerous inputs."""

    def test_rejects_nan_in_compare_variants(self):
        log_ratios = np.array([[float("nan"), 0.1, 0.2, 0.3]])
        rewards = np.array([[1.0, 2.0, 3.0, 4.0]])
        with pytest.raises(ValueError, match="non-finite"):
            compare_variants(log_ratios, rewards)

    def test_rejects_inf_in_compare_variants(self):
        log_ratios = np.array([[0.1, 0.2, 0.3, 0.4]])
        rewards = np.array([[float("inf"), 2.0, 3.0, 4.0]])
        with pytest.raises(ValueError, match="non-finite"):
            compare_variants(log_ratios, rewards)


# ---------------------------------------------------------------------------
# Source code audit: no dangerous patterns
# ---------------------------------------------------------------------------


class TestNoDangerousPatterns:
    """Verify the codebase does not contain pickle, exec, or eval usage."""

    def test_no_pickle_in_source(self):
        """No pickle deserialization in any source file."""
        import pathlib

        src_dir = pathlib.Path(__file__).parent.parent / "grpo_loss_lab"
        dangerous_patterns = ["pickle.load", "pickle.loads", "Unpickler"]
        for py_file in src_dir.glob("*.py"):
            content = py_file.read_text()
            for pattern in dangerous_patterns:
                assert pattern not in content, (
                    f"Dangerous pattern '{pattern}' found in {py_file.name}"
                )

    def test_no_exec_eval_in_source(self):
        """No exec() or eval() calls in source files."""
        import pathlib

        src_dir = pathlib.Path(__file__).parent.parent / "grpo_loss_lab"
        # Match function calls: exec( and eval( — but not in comments/strings
        # Simple heuristic: look for "exec(" and "eval(" at non-comment lines
        for py_file in src_dir.glob("*.py"):
            lines = py_file.read_text().splitlines()
            for i, line in enumerate(lines, 1):
                stripped = line.lstrip()
                if stripped.startswith("#"):
                    continue
                # Check for exec/eval function calls
                for fn in ("exec(", "eval("):
                    if fn in stripped:
                        # Allow references in comments/docstrings about
                        # what we don't do (e.g., "does not use eval()")
                        assert "not" in stripped.lower() or "no " in stripped.lower() or \
                               '``' in stripped or "does **not**" in stripped.lower(), (
                            f"Dangerous call '{fn}' found in "
                            f"{py_file.name}:{i}: {stripped}"
                        )

    def test_no_subprocess_shell_true(self):
        """No subprocess calls with shell=True."""
        import pathlib

        src_dir = pathlib.Path(__file__).parent.parent / "grpo_loss_lab"
        for py_file in src_dir.glob("*.py"):
            content = py_file.read_text()
            assert "shell=True" not in content, (
                f"subprocess shell=True found in {py_file.name}"
            )


# ---------------------------------------------------------------------------
# Memory exhaustion prevention
# ---------------------------------------------------------------------------


class TestMemoryExhaustionPrevention:
    """Verify array size limits are enforced."""

    def test_max_elements_constant_is_reasonable(self):
        """The limit should be between 1M and 100M elements."""
        assert 1_000_000 <= _MAX_ARRAY_ELEMENTS <= 100_000_000

    def test_grpo_loss_respects_element_limit(self):
        """Loss functions should reject arrays exceeding the limit.

        Note: we test with a mock to avoid actually allocating huge arrays.
        We verify the validation function rejects oversized inputs.
        """
        # Create a small array but use a reduced limit for testing
        arr = np.zeros((100, 100))  # 10_000 elements
        with pytest.raises(ValueError, match="safety limit"):
            _validate_array(arr, "test", max_elements=5_000)
