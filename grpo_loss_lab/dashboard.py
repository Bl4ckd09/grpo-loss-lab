"""Streamlit-based interactive dashboard for GRPO loss variant exploration.

Launch with:  ``streamlit run grpo_loss_lab/dashboard.py``
or:           ``grpo-dashboard``  (if installed via pip)

Security notes
--------------
* The dashboard does **not** accept user-uploaded files, ``eval()``/``exec()``
  expressions, or ``pickle``/deserialization of any kind.
* All data is generated internally via ``numpy.random.default_rng`` with a
  user-controlled seed (integer only, bounded by Streamlit widget ranges).
* All interactive controls use bounded Streamlit widgets (sliders with fixed
  min/max, selectboxes with pre-defined choices, number_input with integer
  step) — there is no free-form text input that reaches computation paths.
* The ``st.write()`` calls display numpy arrays and strings, which Streamlit
  renders safely (no raw HTML injection).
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
    import matplotlib.pyplot as plt

    from grpo_loss_lab.advantages import AdvantageMethod, compute_advantages
    from grpo_loss_lab.comparison import compare_variants
    from grpo_loss_lab.losses import LOSS_REGISTRY
    from grpo_loss_lab.visualization import (
        plot_advantage_distributions,
        plot_gradient_comparison,
        plot_grid_sweep,
        plot_loss_landscape,
        plot_parameter_sweep,
        plot_per_sample_heatmap,
        plot_sensitivity,
        plot_variant_comparison,
    )
    from grpo_loss_lab.comparison import grid_sweep, sensitivity_analysis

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

    seed = st.sidebar.number_input(
        "Random seed", value=42, step=1, min_value=0, max_value=2**31 - 1,
    )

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
        plt.close(fig)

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
    plt.close(fig)

    # ---- Gradient comparison ----
    st.header("📐 Gradient Comparison")
    st.markdown("Numerical gradient ∂L/∂(log_ratio) at the current operating point.")
    fig, _ = plot_gradient_comparison(
        log_ratios, rewards,
        variants=selected_variants,
        clip_eps=clip_eps,
    )
    st.pyplot(fig)
    plt.close(fig)

    # ---- Advantage distributions ----
    st.header("📈 Advantage Distributions")
    fig, _ = plot_advantage_distributions(rewards)
    st.pyplot(fig)
    plt.close(fig)

    # ---- Parameter sweeps ----
    st.header("🔄 Parameter Sweeps")

    sweep_tab1, sweep_tab2, sweep_tab3 = st.tabs([
        "Clip ε", "KL Coefficient", "GSPO/CISPO β",
    ])

    with sweep_tab1:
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
            plt.close(fig)
        else:
            st.info("No clipping-based variants selected.")

    with sweep_tab2:
        kl_values = np.linspace(0.0, 1.0, 15).tolist()
        kl_sweep_variants = [v for v in selected_variants if v not in ("gspo", "cispo")]
        if kl_sweep_variants:
            fig, _ = plot_parameter_sweep(
                log_ratios, rewards,
                "kl_coeff", kl_values,
                variants=kl_sweep_variants,
                clip_eps=clip_eps,
            )
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No KL-penalty variants selected.")

    with sweep_tab3:
        beta_values = np.linspace(0.1, 5.0, 15).tolist()
        beta_sweep_variants = [v for v in selected_variants if v in ("gspo", "cispo")]
        if beta_sweep_variants:
            fig, _ = plot_parameter_sweep(
                log_ratios, rewards,
                "beta", beta_values,
                variants=beta_sweep_variants,
            )
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No GSPO/CISPO variants selected.")

    # ---- Per-sample heatmap ----
    st.header("🧩 Per-Sample Loss Heatmap")
    st.markdown(
        "Visualize per-sample losses across the (batch, group) matrix "
        "for each variant.  Shared color scale enables direct comparison."
    )
    fig, _ = plot_per_sample_heatmap(comparison)
    st.pyplot(fig)
    plt.close(fig)

    # ---- Grid sweep ----
    st.header("🗺️ 2D Parameter Grid Sweep")
    st.markdown(
        "Explore how two parameters interact.  Each cell shows the loss "
        "at that (clip ε, KL coefficient) combination."
    )
    grid_variants = [v for v in selected_variants if v not in ("gspo", "cispo")]
    if grid_variants:
        grid_result = grid_sweep(
            log_ratios, rewards,
            "clip_eps", np.linspace(0.05, 0.5, 8).tolist(),
            "kl_coeff", np.linspace(0.0, 0.5, 8).tolist(),
            variants=grid_variants,
        )
        fig, _ = plot_grid_sweep(grid_result)
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("No clipping-based variants selected for grid sweep.")

    # ---- Token-level comparison ----
    st.header("🔤 Token-Level vs Sequence-Level")
    st.markdown(
        "Compare token-level and sequence-level variants using "
        "synthetic 3D log-ratios."
    )

    seq_len = st.slider("Sequence length", 4, 64, 16)
    log_ratios_3d = rng.normal(0, 0.1, (batch_size, group_size, seq_len))
    # Partial masking: last 25% of tokens are padding
    mask_3d = np.ones_like(log_ratios_3d)
    pad_start = max(1, int(seq_len * 0.75))
    mask_3d[:, :, pad_start:] = 0.0

    from grpo_loss_lab.losses import token_level_loss, sequence_level_loss
    tl_result = token_level_loss(
        log_ratios_3d, rewards, mask=mask_3d,
        clip_eps=clip_eps, kl_coeff=kl_coeff,
        advantage_method=adv_method,
    )
    sl_result = sequence_level_loss(
        log_ratios_3d, rewards, mask=mask_3d,
        clip_eps=clip_eps, kl_coeff=kl_coeff,
        advantage_method=adv_method,
    )

    col_tl, col_sl = st.columns(2)
    with col_tl:
        st.metric("Token-Level Loss", f"{tl_result.loss:.6f}")
        st.caption(
            f"Mean tokens/response: "
            f"{tl_result.metadata['mean_tokens_per_response']:.1f}"
        )
    with col_sl:
        st.metric("Sequence-Level Loss", f"{sl_result.loss:.6f}")
        st.caption(
            f"Mean seq log-ratio: "
            f"{sl_result.metadata['mean_seq_log_ratio']:.4f}"
        )

    # ---- Sensitivity analysis ----
    st.header("📏 Parameter Sensitivity")
    st.markdown(
        "Numerical derivatives of loss with respect to each parameter. "
        "Higher absolute values indicate greater sensitivity."
    )
    sens_variants = [v for v in selected_variants if v not in ("token_level", "sequence_level")]
    if sens_variants:
        sens_result = sensitivity_analysis(
            log_ratios, rewards,
            params={"clip_eps": clip_eps, "kl_coeff": kl_coeff, "beta": gspo_beta},
            variants=sens_variants,
        )
        fig, _ = plot_sensitivity(sens_result)
        st.pyplot(fig)
        plt.close(fig)
        with st.expander("Sensitivity Details"):
            st.text(sens_result.summary())
    else:
        st.info("No 2D variants selected for sensitivity analysis.")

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
