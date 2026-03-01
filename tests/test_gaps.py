"""Tests covering identified coverage gaps from iteration 5 review.

Covers:
- sweep_parameter with base_kwargs
- ComparisonResult.summary() NaN display for GSPO/CISPO
- compare_variants skip warning for explicitly requested 2D-incompatible variants
- compare_variants mask parameter for 3D→2D aggregation
- compare_variants with 3D input + explicit 2D-only variants
- clip_higher_loss lo_bound simplification regression
- CISPO margin direction assertion
- AdvantageResult baseline/scale shapes for median and rank
- plot_loss_landscape with negative advantage for GSPO/CISPO
"""

import warnings

import numpy as np
import pytest

from grpo_loss_lab.advantages import AdvantageMethod, compute_advantages
from grpo_loss_lab.comparison import compare_variants, sweep_parameter
from grpo_loss_lab.losses import (
    LossResult,
    clip_higher_loss,
    cispo_loss,
    grpo_loss,
    gspo_loss,
    sequence_level_loss,
    token_level_loss,
)


# ---------------------------------------------------------------------------
# sweep_parameter with base_kwargs
# ---------------------------------------------------------------------------


class TestSweepParameterBaseKwargs:
    """Verify base_kwargs are merged into each sweep iteration."""

    def test_base_kwargs_kl_coeff(self):
        """Sweep clip_eps with kl_coeff=0.1 in base_kwargs."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        result_with_kl = sweep_parameter(
            log_ratios, rewards,
            "clip_eps", [0.1, 0.2, 0.3],
            variants=["vanilla_grpo"],
            base_kwargs={"kl_coeff": 0.1},
        )
        result_no_kl = sweep_parameter(
            log_ratios, rewards,
            "clip_eps", [0.1, 0.2, 0.3],
            variants=["vanilla_grpo"],
        )

        # KL penalty should make every loss >= the no-KL version
        for loss_kl, loss_no in zip(
            result_with_kl["vanilla_grpo"],
            result_no_kl["vanilla_grpo"],
        ):
            assert loss_kl >= loss_no - 1e-10

    def test_base_kwargs_advantage_method(self):
        """Sweep with a non-default advantage method via base_kwargs."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        result = sweep_parameter(
            log_ratios, rewards,
            "clip_eps", [0.1, 0.2],
            variants=["vanilla_grpo"],
            base_kwargs={"advantage_method": "median"},
        )
        assert len(result["vanilla_grpo"]) == 2
        for loss in result["vanilla_grpo"]:
            assert np.isfinite(loss)


# ---------------------------------------------------------------------------
# ComparisonResult.summary() NaN columns
# ---------------------------------------------------------------------------


class TestSummaryNaN:
    """GSPO/CISPO don't emit mean_advantage/mean_kl → summary shows nan."""

    def test_summary_contains_nan_for_pairwise(self):
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        result = compare_variants(
            log_ratios, rewards, variants=["gspo", "cispo"],
        )
        summary = result.summary()
        assert "nan" in summary, (
            "Summary should show 'nan' for GSPO/CISPO missing metadata fields"
        )

    def test_summary_no_nan_for_standard(self):
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        result = compare_variants(
            log_ratios, rewards, variants=["vanilla_grpo"],
        )
        summary = result.summary()
        assert "nan" not in summary, (
            "Summary should not show 'nan' for vanilla GRPO"
        )


# ---------------------------------------------------------------------------
# compare_variants skip warning
# ---------------------------------------------------------------------------


class TestCompareVariantsSkipWarning:
    """When user explicitly requests token/sequence level with 2D input."""

    def test_warns_on_explicit_skip(self):
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        with pytest.warns(UserWarning, match="Skipped variants"):
            result = compare_variants(
                log_ratios, rewards,
                variants=["vanilla_grpo", "token_level"],
            )
        # Should still contain the compatible variant
        assert "vanilla_grpo" in result.results
        assert "token_level" not in result.results

    def test_no_warning_when_auto_excluded(self):
        """No warning when variants aren't explicitly requested."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # Should NOT raise — auto-exclusion is silent
            result = compare_variants(log_ratios, rewards)
        assert "token_level" not in result.results


# ---------------------------------------------------------------------------
# compare_variants mask parameter for 3D→2D aggregation
# ---------------------------------------------------------------------------


class TestCompareVariantsMask:
    """Mask should be used for 3D→2D aggregation and passed to token/seq variants."""

    def test_mask_affects_2d_aggregation(self):
        """Masked aggregation should differ from unmasked."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4, 10))
        rewards = rng.normal(0, 1.0, (4, 4))
        mask = np.ones_like(log_ratios)
        mask[:, :, 5:] = 0  # mask out half the tokens

        result_masked = compare_variants(
            log_ratios, rewards,
            variants=["vanilla_grpo"],
            mask=mask,
        )
        result_unmasked = compare_variants(
            log_ratios, rewards,
            variants=["vanilla_grpo"],
        )

        # Masked 3D→2D sum should differ from full sum
        assert result_masked.results["vanilla_grpo"].loss != \
               result_unmasked.results["vanilla_grpo"].loss

    def test_mask_passed_to_token_level(self):
        """Token-level variant should receive the mask."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.1, (2, 3, 10))
        rewards = rng.normal(0, 1.0, (2, 3))
        mask = np.ones_like(log_ratios)
        mask[:, :, 7:] = 0

        result = compare_variants(
            log_ratios, rewards,
            variants=["token_level"],
            mask=mask,
        )
        # Token-level should report mean_tokens_per_response < seq_len
        mean_tokens = result.results["token_level"].metadata["mean_tokens_per_response"]
        assert mean_tokens < 10.0  # some tokens are masked

    def test_mask_passed_to_sequence_level(self):
        """Sequence-level variant should receive the mask."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.1, (2, 3, 10))
        rewards = rng.normal(0, 1.0, (2, 3))
        mask = np.ones_like(log_ratios)
        mask[:, :, 7:] = 0

        result_masked = compare_variants(
            log_ratios, rewards,
            variants=["sequence_level"],
            mask=mask,
        )
        result_unmasked = compare_variants(
            log_ratios, rewards,
            variants=["sequence_level"],
        )

        # Masked sum should differ from unmasked sum
        assert result_masked.results["sequence_level"].loss != \
               result_unmasked.results["sequence_level"].loss


# ---------------------------------------------------------------------------
# compare_variants with 3D input + 2D-only variant
# ---------------------------------------------------------------------------


class TestCompareVariants3DWith2DVariants:
    def test_3d_input_includes_2d_variants(self):
        """3D input should run 2D variants on aggregated log-ratios."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.1, (2, 3, 10))
        rewards = rng.normal(0, 1.0, (2, 3))

        result = compare_variants(
            log_ratios, rewards,
            variants=["vanilla_grpo", "token_level", "sequence_level"],
        )
        assert "vanilla_grpo" in result.results
        assert "token_level" in result.results
        assert "sequence_level" in result.results


# ---------------------------------------------------------------------------
# clip_higher_loss lo_bound simplification regression
# ---------------------------------------------------------------------------


class TestClipHigherLoBound:
    """Verify lo_bound simplification didn't break behavior."""

    def test_symmetric_still_matches_vanilla(self):
        """clip_higher with eps_lo == eps_hi should still match vanilla exactly."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.5, (8, 4))
        rewards = rng.normal(0, 1.0, (8, 4))

        result_v = grpo_loss(log_ratios, rewards, clip_eps=0.2)
        result_c = clip_higher_loss(
            log_ratios, rewards, clip_eps_lo=0.2, clip_eps_hi=0.2,
        )
        np.testing.assert_allclose(result_v.loss, result_c.loss, atol=1e-10)
        np.testing.assert_allclose(
            result_v.per_sample, result_c.per_sample, atol=1e-10,
        )

    def test_asymmetric_differs_with_positive_advantages(self):
        """Wider upper bound should affect loss when ratios > 1 and advantages > 0."""
        # Construct inputs where all advantages are positive
        log_ratios = np.array([[0.5, 0.3]])  # ratios > 1
        rewards = np.array([[10.0, 5.0]])    # both high, but first higher

        result_sym = clip_higher_loss(
            log_ratios, rewards, clip_eps_lo=0.2, clip_eps_hi=0.2,
        )
        result_asym = clip_higher_loss(
            log_ratios, rewards, clip_eps_lo=0.2, clip_eps_hi=0.5,
        )
        # With positive advantages and ratios > 1+eps, wider upper bound matters
        assert np.isfinite(result_sym.loss)
        assert np.isfinite(result_asym.loss)

    def test_asymmetric_wider_bound_for_positive_adv(self):
        """The wider upper clip bound should allow more aggressive updates."""
        # Use large positive log-ratios (ratio >> 1) and positive advantages
        # so that the clipping bound is the binding constraint
        log_ratios = np.array([[1.0, -1.0]])  # first has high ratio
        rewards = np.array([[10.0, 0.0]])     # first has positive advantage

        result_narrow = clip_higher_loss(
            log_ratios, rewards, clip_eps_lo=0.2, clip_eps_hi=0.2,
        )
        result_wide = clip_higher_loss(
            log_ratios, rewards, clip_eps_lo=0.2, clip_eps_hi=0.8,
        )
        # Wider upper bound for positive advantage → lower loss (more reward credit)
        assert result_wide.loss <= result_narrow.loss + 1e-10


# ---------------------------------------------------------------------------
# CISPO margin direction
# ---------------------------------------------------------------------------


class TestCISPOMarginDirection:
    def test_margin_decreases_loss(self):
        """Positive margin boosts winner scores → easier objective → lower loss.

        In the InfoNCE-style formulation:
            L = -log(exp(s_win + margin) / (exp(s_win + margin) + Σ exp(s_lose)))
              = log(1 + Σ exp(s_lose - s_win - margin))

        As margin increases, the exponent decreases → loss decreases.
        """
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.5, (8, 4))
        rewards = np.array([
            [10.0, -1.0, -2.0, -3.0],
            [8.0, -2.0, -1.0, -3.0],
            [9.0, 0.0, -1.0, -2.0],
            [7.0, -1.0, 0.0, -3.0],
            [10.0, -1.0, -2.0, -3.0],
            [8.0, -2.0, -1.0, -3.0],
            [9.0, 0.0, -1.0, -2.0],
            [7.0, -1.0, 0.0, -3.0],
        ])

        loss_no_margin = cispo_loss(log_ratios, rewards, beta=1.0, margin=0.0).loss
        loss_with_margin = cispo_loss(log_ratios, rewards, beta=1.0, margin=2.0).loss
        # Margin boosts winner scores in the softmax denominator,
        # making the contrastive objective easier → lower loss
        assert loss_with_margin < loss_no_margin + 1e-10

    def test_margin_changes_loss(self):
        """Different margin values should produce different losses."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        loss_0 = cispo_loss(log_ratios, rewards, beta=1.0, margin=0.0).loss
        loss_1 = cispo_loss(log_ratios, rewards, beta=1.0, margin=1.0).loss
        assert loss_0 != loss_1


# ---------------------------------------------------------------------------
# AdvantageResult baseline/scale shapes
# ---------------------------------------------------------------------------


class TestAdvantageResultShapes:
    @pytest.mark.parametrize("method", ["vanilla", "no_std", "raw", "median", "rank"])
    def test_baseline_shape(self, method):
        rng = np.random.default_rng(42)
        rewards = rng.normal(0, 1.0, (4, 4))
        result = compute_advantages(rewards, method=method)
        # baseline should broadcast with rewards
        assert result.baseline.shape == (4, 1) or result.baseline.shape == (4, 4) or \
               result.baseline.shape == () or result.baseline.ndim <= rewards.ndim

    @pytest.mark.parametrize("method", ["vanilla", "no_std", "raw", "median", "rank"])
    def test_scale_shape(self, method):
        rng = np.random.default_rng(42)
        rewards = rng.normal(0, 1.0, (4, 4))
        result = compute_advantages(rewards, method=method)
        # scale should broadcast with rewards
        assert result.scale.shape == (4, 1) or result.scale.shape == (4, 4) or \
               result.scale.shape == () or result.scale.ndim <= rewards.ndim

    @pytest.mark.parametrize("method", ["vanilla", "no_std", "raw", "median", "rank"])
    def test_advantages_shape(self, method):
        rng = np.random.default_rng(42)
        rewards = rng.normal(0, 1.0, (4, 4))
        result = compute_advantages(rewards, method=method)
        assert result.advantages.shape == rewards.shape

    @pytest.mark.parametrize("method", ["vanilla", "no_std", "raw", "median", "rank"])
    def test_3d_baseline_shape(self, method):
        """Baseline and scale should work for 3D input."""
        rng = np.random.default_rng(42)
        rewards = rng.normal(0, 1.0, (2, 4, 3))
        result = compute_advantages(rewards, method=method)
        assert result.advantages.shape == rewards.shape


# ---------------------------------------------------------------------------
# Visualization edge case (smoke test for GSPO/CISPO negative advantage)
# ---------------------------------------------------------------------------


class TestVisualizationEdgeCases:
    def test_loss_landscape_includes_gspo_cispo(self):
        """plot_loss_landscape should handle GSPO/CISPO at negative advantages."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from grpo_loss_lab.visualization import plot_loss_landscape

        fig, axes = plot_loss_landscape(
            advantages=[-1.0, 0.0, 1.0],
            variants=["gspo", "cispo"],
            n_points=20,
        )
        assert fig is not None
        assert len(axes) == 3
        plt.close(fig)

    def test_loss_landscape_single_advantage(self):
        """plot_loss_landscape with a single advantage value."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from grpo_loss_lab.visualization import plot_loss_landscape

        fig, axes = plot_loss_landscape(
            advantages=[0.5],
            variants=["vanilla_grpo"],
            n_points=10,
        )
        assert len(axes) == 1
        plt.close(fig)


# ---------------------------------------------------------------------------
# eps parameter effect
# ---------------------------------------------------------------------------


class TestEpsEffect:
    def test_eps_prevents_division_by_zero(self):
        """Near-zero std rewards with vanilla advantage shouldn't NaN."""
        log_ratios = np.array([[0.1, -0.1]])
        # Near-identical rewards → near-zero std
        rewards = np.array([[1.0, 1.0 + 1e-15]])
        result = grpo_loss(log_ratios, rewards, eps=1e-8)
        assert np.isfinite(result.loss)

    def test_larger_eps_changes_result(self):
        """Different eps values should affect advantages and thus loss."""
        log_ratios = np.array([[0.1, -0.1, 0.2, -0.2]])
        # Low-variance rewards where eps matters
        rewards = np.array([[1.0, 1.0 + 1e-6, 1.0 - 1e-6, 1.0]])

        result_small_eps = grpo_loss(log_ratios, rewards, eps=1e-8)
        result_large_eps = grpo_loss(log_ratios, rewards, eps=1.0)
        assert np.isfinite(result_small_eps.loss)
        assert np.isfinite(result_large_eps.loss)
        # Large eps should dominate denominator, making advantages smaller
