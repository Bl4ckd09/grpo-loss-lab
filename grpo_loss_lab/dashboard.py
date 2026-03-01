"""Streamlit-based interactive dashboard for GRPO loss variant exploration.

Launch with:  ``streamlit run grpo_loss_lab/dashboard.py``
or:           ``grpo-dashboard``  (if installed via pip)
"""

from __future__ import annotations

import sys


def _check_streamlit() -> bool:
    """Return True if streamlit is importable."""
    try:
        import streamlit  # noqa: F401
        return True
    except ImportError:
        return False


def main() -> None:
    """Entry point for the dashboard."""
    if not _check_streamlit():
        print(
            "Streamlit is required for the dashboard.\n"
            "Install it with:  pip install grpo-loss-lab[dashboard]  "
            "or:  pip install streamlit",
            file=sys.stderr,
        )
        sys.exit(1)

    _run_dashboard()


def _run_dashboard() -> None:
    """Build and render the Streamlit dashboard."""
    import streamlit as st
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")

    from grpo_loss_lab.advantages import AdvantageMethod, compute_advantages
    from grpo_loss_lab.comparison import compare_variants
    from grpo_loss_lab.losses import LOSS_REGISTRY
    from grpo_loss_lab.visualization import (
        plot_advantage_distributions,
        plot_gradient_comparison,
        plot_loss_landscape,
        plot_parameter_sweep,
        plot_variant_comparison,
    )

    st.set_page_config(page_title="GRPO Loss Lab", layout="wide")
    st.title("🔬 GRPO Loss Lab")
    st.markdown(
        "Interactive exploration of Group Relative Policy Optimization "
        "loss variants. Adjust parameters in the sidebar and compare "
        "how different formulations behave."
    )

    # ---- Sidebar controls ----
    st.sidebar.header("⚙️ Parameters")

    batch_size = st.sidebar.slider("Batch size", 1, 32, 8)
    group_size = st.sidebar.slider("Group size", 2, 16, 4)
    clip_eps = st.sidebar.slider("Clip ε", 0.05, 0.5, 0.2, step=0.01)
    kl_coeff = st.sidebar.slider("KL coefficient β", 0.0, 1.0, 0.0, step=0.01)
    gspo_beta = st.sidebar.slider("GSPO/CISPO β", 0.1, 5.0, 1.0, step=0.1)

    st.sidebar.header("📊 Reward Distribution")
    reward_dist = st.sidebar.selectbox(
        "Distribution",
        ["normal", "uniform", "bimodal", "skewed"],
    )
    reward_scale = st.sidebar.slider("Reward scale", 0.1, 5.0, 1.0, step=0.1)

    st.sidebar.header("🎯 Advantage Method")
    adv_method = st.sidebar.selectbox(
        "Method",
        [m.value for m in AdvantageMethod],
    )

    seed = st.sidebar.number_input("Random seed", value=42, step=1)

    st.sidebar.header("📋 Variants")
    all_2d_variants = [v for v in LOSS_REGISTRY if v not in ("token_level", "sequence_level")]
    selected_variants = st.sidebar.multiselect(
        "Select variants",
        all_2d_variants,
        default=all_2d_variants,
    )

    # ---- Generate synthetic data ----
    rng = np.random.default_rng(int(seed))

    if reward_dist == "normal":
        rewards = rng.normal(0, reward_scale, (batch_size, group_size))
    elif reward_dist == "uniform":
        rewards = rng.uniform(-reward_scale, reward_scale, (batch_size, group_size))
    elif reward_dist == "bimodal":
        mask = rng.random((batch_size, group_size)) > 0.5
        rewards = np.where(
            mask,
            rng.normal(reward_scale, 0.3, (batch_size, group_size)),
            rng.normal(-reward_scale, 0.3, (batch_size, group_size)),
        )
    elif reward_dist == "skewed":
        rewards = rng.exponential(reward_scale, (batch_size, group_size)) - reward_scale
    else:
        rewards = rng.normal(0, reward_scale, (batch_size, group_size))

    # Log-ratios: small perturbations from 0 (near-reference policy)
    log_ratios = rng.normal(0, 0.3, (batch_size, group_size))

    # ---- Comparison ----
    if not selected_variants:
        st.warning("Select at least one variant.")
        return

    comparison = compare_variants(
        log_ratios, rewards,
        variants=selected_variants,
        clip_eps=clip_eps,
        kl_coeff=kl_coeff,
        beta=gspo_beta,
        advantage_method=adv_method,
    )

    # ---- Layout ----
    st.header("📊 Loss Comparison")
    col1, col2 = st.columns(2)

    with col1:
        fig, _ = plot_variant_comparison(comparison)
        st.pyplot(fig)

    with col2:
        st.text(comparison.summary())

    # ---- Loss landscape ----
    st.header("🗺️ Loss Landscape")
    st.markdown("Per-sample loss as a function of log-ratio for fixed advantage values.")
    fig, _ = plot_loss_landscape(
        advantages=[-1.0, -0.5, 0.0, 0.5, 1.0],
        variants=selected_variants,
        clip_eps=clip_eps,
    )
    st.pyplot(fig)

    # ---- Gradient comparison ----
    st.header("📐 Gradient Comparison")
    st.markdown("Numerical gradient ∂L/∂(log_ratio) at the current operating point.")
    fig, _ = plot_gradient_comparison(
        log_ratios, rewards,
        variants=selected_variants,
        clip_eps=clip_eps,
    )
    st.pyplot(fig)

    # ---- Advantage distributions ----
    st.header("📈 Advantage Distributions")
    fig, _ = plot_advantage_distributions(rewards)
    st.pyplot(fig)

    # ---- Parameter sweep ----
    st.header("🔄 Parameter Sweep: Clip ε")
    eps_values = np.linspace(0.05, 0.5, 15).tolist()
    sweep_variants = [v for v in selected_variants if v not in ("gspo", "cispo")]
    if sweep_variants:
        fig, _ = plot_parameter_sweep(
            log_ratios, rewards,
            "clip_eps", eps_values,
            variants=sweep_variants,
            kl_coeff=kl_coeff,
        )
        st.pyplot(fig)

    # ---- Raw data ----
    with st.expander("🔍 Raw Data"):
        st.subheader("Rewards")
        st.write(rewards)
        st.subheader("Log Ratios")
        st.write(log_ratios)
        st.subheader("Advantages")
        adv_result = compute_advantages(rewards, method=adv_method)
        st.write(adv_result.advantages)


if __name__ == "__main__":
    if _check_streamlit():
        _run_dashboard()
    else:
        main()
