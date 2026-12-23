"""
verify_week4_ql.py
Week 4 AI Stretch Verification — Parameter-Sharing Per-AP Tabular Q-Learning (Proposed-QL):
  Phase 1: Held-out training across 90 episodes x 30 s on seeds 100..189
           (30 episodes per lighting mode: daylight / partial_dimming / nighttime,
            cycling 5 / 10 / 20 UEs).
  Phase 2: Strict zero-leakage evaluation on seed 7 (60 s, 10 UEs) across all
           6 controllers and all 3 lighting modes (18 episodes, frozen Q-table).
  Phase 3: Unseen-seed generalization on seeds 10..14 (30 s, daylight & nighttime)
           comparing Greedy-EE, Proposed-Hyst, and Proposed-QL (mean +/- std).
"""

from concurrent.futures import ProcessPoolExecutor
import os
import time
import numpy as np
import matplotlib.pyplot as plt

import config
from algorithms import (
    GreedyEEBaseline,
    HysteresisSleepLBController,
    TabularQLearningSleepLBController,
    get_week4_all_controllers,
)
from verify_week3_baselines import run_episode


def _train_lighting_slice_worker(
    args: tuple[int, str, list[tuple[int, int, int, float]]],
) -> tuple[int, np.ndarray, np.ndarray, list[dict[str, float | int | str]]]:
    """
    Train one lighting-mode slice of the (243, 4) Q-table sequentially across its
    assigned episodes. Because light_bin = state_idx % 3 strictly partitions the
    state table into 3 disjoint 81-row slices, parallelizing across the 3 modes
    is mathematically identical to sequential interleaved training.
    """
    light_bin, mode, ep_specs = args
    ql = TabularQLearningSleepLBController(
        n_lifi_aps=16,
        training=True,
        seed=42 + light_bin,
    )
    history: list[dict[str, float | int | str]] = []
    for ep_idx, ep_seed, n_ues, eps_val in ep_specs:
        ql.epsilon = float(eps_val)
        res = run_episode(
            controller=ql,
            lighting_mode=mode,
            duration_s=config.QL_TRAIN_DURATION_S,
            num_users=n_ues,
            mobility_mode="varying_pause",
            control_interval_s=config.CONTROL_INTERVAL_S,
            seed=ep_seed,
        )
        mean_rew = float(np.mean(ql.episode_rewards)) if ql.episode_rewards else 0.0
        history.append(
            {
                "episode": ep_idx + 1,
                "seed": ep_seed,
                "mode": mode,
                "num_users": n_ues,
                "epsilon": float(eps_val),
                "mean_reward": mean_rew,
                "ee": res["energy_efficiency_mbits_per_joule"],
                "outage_pct": 100.0 * res["outage_probability"],
                "flips_per_min": res["sleep_flip_rate_per_min"],
            }
        )
    return light_bin, ql.q_table[light_bin::3].copy(), ql.visit_counts[light_bin::3].copy(), history


def _eval_controller_worker(
    args: tuple[str, str, str, float, int, int],
) -> tuple[str, str, dict[str, float], dict[str, int] | None]:
    """Run one independent zero-leakage evaluation episode with a frozen Q-table."""
    mode, ctrl_name, qtable_path, duration_s, num_users, seed = args
    controllers = get_week4_all_controllers(
        n_lifi_aps=16, seed=42, qtable_path=qtable_path
    )
    ctrl = [c for c in controllers if c.name == ctrl_name][0]
    q_snap = (
        ctrl.q_table.copy()
        if isinstance(ctrl, TabularQLearningSleepLBController)
        else None
    )
    res = run_episode(
        controller=ctrl,
        lighting_mode=mode,
        duration_s=duration_s,
        num_users=num_users,
        mobility_mode="varying_pause",
        control_interval_s=config.CONTROL_INTERVAL_S,
        seed=seed,
    )
    diag: dict[str, int] | None = None
    if isinstance(ctrl, TabularQLearningSleepLBController):
        assert ctrl.training is False and ctrl.epsilon == 0.0
        assert q_snap is not None and np.array_equal(ctrl.q_table, q_snap), (
            "Zero-leakage violation: Q-table weights changed during evaluation!"
        )
        diag = {
            "sub_timer_flips": ctrl.sub_timer_flips_count,
            "dwell_suppressed_sleep": ctrl.dwell_suppressed_sleep_count,
            "dwell_suppressed_wake": ctrl.dwell_suppressed_wake_count,
            "blockage_ridethrough": ctrl.blockage_ridethrough_count,
            "wifi_cap_enforced": ctrl.wifi_cap_enforced_count,
        }
    return mode, ctrl_name, res, diag


def save_training_curve_plot(
    history: list[dict[str, float | int | str]],
    reachable_cov: float,
    total_cov: float,
    out_path: str = "outputs/week4_ql_training_curve.png",
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    eps = np.array([int(h["episode"]) for h in history])
    rewards = np.array([float(h["mean_reward"]) for h in history])
    flips = np.array([float(h["flips_per_min"]) for h in history])
    ees = np.array([float(h["ee"]) for h in history])
    epsilons = np.array([float(h["epsilon"]) for h in history])
    modes = [str(h["mode"]) for h in history]

    # 9-episode moving average spans one full (3 lighting x 3 density) cycle
    ma_win = 9 if len(eps) >= 9 else 3
    kernel = np.ones(ma_win) / float(ma_win)
    rew_ma = np.convolve(rewards, kernel, mode="valid")
    flips_ma = np.convolve(flips, kernel, mode="valid")
    ma_eps = eps[ma_win - 1 :]
    seed_lo = int(history[0]["seed"])
    seed_hi = int(history[-1]["seed"])

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.8), constrained_layout=True)

    # Panel 1: Mean Episode Reward
    ax = axes[0, 0]
    ax.plot(eps, rewards, "o-", markersize=3.5, color="#90cdf4", alpha=0.75, label="Per-Episode Mean Reward")
    ax.plot(ma_eps, rew_ma, "-", color="#2b6cb0", linewidth=2.4, label=f"{ma_win}-Ep Full-Cycle Moving Avg")
    ax.set_xlabel(f"Training Episode (Held-Out Seeds {seed_lo}–{seed_hi})")
    ax.set_ylabel("Mean Step Reward")
    ax.set_title("TD(0) Episode Mean Reward Convergence")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    # Panel 2: Sleep-Flip Rate Suppression
    ax = axes[0, 1]
    ax.plot(eps, flips, "s-", markersize=3.5, color="#fbd38d", alpha=0.8, label="Per-Episode Flips / min")
    ax.plot(ma_eps, flips_ma, "-", color="#dd6b20", linewidth=2.4, label=f"{ma_win}-Ep Full-Cycle Moving Avg")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Total Sleep Flips / min")
    ax.set_title("Sleep-Flip Suppression Across Training")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    # Panel 3: Training Episode EE by Ambient Lighting Mode
    ax = axes[1, 0]
    mode_colors = {
        "daylight": "#2f855a",
        "partial_dimming": "#3182ce",
        "nighttime": "#6b46c1",
    }
    for m_key, m_label in [
        ("daylight", "Daylight"),
        ("partial_dimming", "Partial Dimming"),
        ("nighttime", "Nighttime"),
    ]:
        idx = [i for i, m in enumerate(modes) if m == m_key]
        ax.plot(
            eps[idx],
            ees[idx],
            "o-",
            color=mode_colors[m_key],
            linewidth=1.8,
            label=m_label,
        )
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Energy Efficiency (Mbits / Joule)")
    ax.set_title("Episode EE by Lighting Mode (5 / 10 / 20 UE Mix)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    # Panel 4: Exploration Schedule & Q-Table Coverage
    ax = axes[1, 1]
    ax.plot(eps, epsilons, "d-", color="#805ad5", linewidth=2.0, label=r"$\epsilon$ Schedule")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel(r"Exploration Rate ($\epsilon$)")
    ax.set_title("Exploration Decay & Q-Table Coverage")
    ax.text(
        0.96,
        0.78,
        f"Reachable (189×4) Coverage: {100.0 * reachable_cov:.1f}%\n"
        f"Full (243×4) Coverage: {100.0 * total_cov:.1f}%\n"
        f"Final ε = {epsilons[-1]:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f7fafc", edgecolor="#cbd5e0"),
    )
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        f"Week 4 Proposed-QL Held-Out Training Convergence ({len(eps)} Episodes × {config.QL_TRAIN_DURATION_S:.0f} s, Seeds {seed_lo}–{seed_hi})",
        fontsize=12,
        fontweight="bold",
    )
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved Q-learning training curve to {out_path}")


def print_learned_policy_table(qtable_path: str) -> None:
    """
    Print a human-verifiable table comparing greedy learned actions (and Q-values)
    in Daylight vs. Nighttime across 5 canonical AP states.
    """
    q = np.load(qtable_path)
    tier_names = {0: "DOZE", 1: "LISTEN_CCA", 2: "REDUCED_CAP", 3: "FULL_ACTIVE"}
    canonical_states = [
        ("Empty AP (u=0, sinr<20, blk=0)", (0, 0, 0, 0)),
        ("1-UE Medium SINR (u=1, 20-30 dB, blk=0)", (1, 1, 0, 0)),
        ("1-UE Strong SINR (u=1, >30 dB, blk=0)", (1, 2, 0, 0)),
        ("1-UE Transient Blk (u=1, 20-30 dB, blk<0.6s)", (1, 1, 0, 1)),
        ("2-UE Loaded (u=2, >30 dB, blk=0)", (2, 2, 0, 0)),
    ]

    print("\n=== LEARNED Q-TABLE POLICY INSPECTION (5 CANONICAL STATES: DAYLIGHT vs. NIGHTTIME) ===")
    print(
        f"{'Canonical State':<45} | {'Daylight Action (Q_max)':<24} | {'Nighttime Action (Q_max)':<24}"
    )
    print("-" * 100)
    for label, (u_b, s_b, wf_b, blk_b) in canonical_states:
        allowed = [2, 3] if u_b == 2 else [0, 1, 2, 3]
        idx_day = int(
            np.ravel_multi_index((u_b, s_b, wf_b, blk_b, 0), TabularQLearningSleepLBController.STATE_SHAPE)
        )
        idx_ngt = int(
            np.ravel_multi_index((u_b, s_b, wf_b, blk_b, 2), TabularQLearningSleepLBController.STATE_SHAPE)
        )
        q_day = q[idx_day, allowed]
        q_ngt = q[idx_ngt, allowed]
        a_day = allowed[int(np.argmax(q_day))]
        a_ngt = allowed[int(np.argmax(q_ngt))]
        day_str = f"{tier_names[a_day]:<11} ({float(np.max(q_day)):+6.2f})"
        ngt_str = f"{tier_names[a_ngt]:<11} ({float(np.max(q_ngt)):+6.2f})"
        print(f"{label:<45} | {day_str:<24} | {ngt_str:<24}")


def save_week4_ql_comparison_plot(
    results_by_mode: dict[str, dict[str, dict[str, float]]],
    controller_names: list[str],
    out_path: str = "outputs/week4_ql_comparison.png",
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    modes = ["daylight", "partial_dimming", "nighttime"]
    mode_labels = ["Daylight", "Partial Dimming", "Nighttime"]
    colors = ["#2b6cb0", "#718096", "#dd6b20", "#2f855a", "#6b46c1", "#d53f8c"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 9.8), constrained_layout=True)

    # Panel 1: Energy Efficiency across Lighting Modes (6 controllers)
    ax = axes[0, 0]
    x = np.arange(len(modes))
    n_c = len(controller_names)
    width = 0.13
    for idx, name in enumerate(controller_names):
        vals = [
            results_by_mode[m][name]["energy_efficiency_mbits_per_joule"]
            for m in modes
        ]
        offset = (idx - (n_c - 1) / 2.0) * width
        ax.bar(x + offset, vals, width, label=name, color=colors[idx % len(colors)])
    ax.set_xticks(x)
    ax.set_xticklabels(mode_labels)
    ax.set_ylabel("Energy Efficiency (Mbits / Joule)")
    ax.set_title("System Energy Efficiency vs. Ambient Lighting (RQ2)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, axis="y", alpha=0.25)

    # Daylight detailed metrics for Panels 2-4
    day = results_by_mode["daylight"]
    bx = np.arange(len(controller_names))
    w2 = 0.34

    # Panel 2: Throughput & Fairness
    ax = axes[0, 1]
    avg_tp = [day[n]["avg_user_throughput_mbps"] for n in controller_names]
    p5_tp = [day[n]["p5_user_throughput_mbps"] for n in controller_names]
    jfi = [day[n]["jains_fairness_index"] for n in controller_names]
    bars1 = ax.bar(bx - w2 / 2, avg_tp, w2, label="Avg Throughput", color="#3182ce")
    ax.bar(bx + w2 / 2, p5_tp, w2, label="5th-Pct Throughput", color="#90cdf4")
    for b, f in zip(bars1, jfi):
        ax.text(
            b.get_x() + w2,
            b.get_height() + 2.5,
            f"JFI={f:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(bx)
    ax.set_xticklabels(controller_names, rotation=16, ha="right")
    ax.set_ylabel("Throughput (Mbps)")
    ax.set_ylim(0, max(avg_tp) * 1.25)
    ax.set_title("User Throughput & Jain's Fairness (Daylight)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel 3: Outage Probability & Wi-Fi Offload Time Ratio
    ax = axes[1, 0]
    outage_pct = [100.0 * day[n]["outage_probability"] for n in controller_names]
    wifi_pct = [day[n]["wifi_offload_time_ratio_pct"] for n in controller_names]
    ax.bar(bx - w2 / 2, outage_pct, w2, label="Outage Prob (%)", color="#e53e3e")
    ax.bar(bx + w2 / 2, wifi_pct, w2, label="Wi-Fi Offload Time (%)", color="#805ad5")
    ax.set_xticks(bx)
    ax.set_xticklabels(controller_names, rotation=16, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Outage Probability & Wi-Fi Offload Ratio (Daylight)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel 4: Stability — Sleep-Flip Rate & Handover Rate
    ax = axes[1, 1]
    flips = [day[n]["sleep_flip_rate_per_min"] for n in controller_names]
    ho_rate = [day[n]["handover_rate_per_s"] for n in controller_names]
    ax_twin = ax.twinx()
    b_flips = ax.bar(
        bx - w2 / 2, flips, w2, label="Sleep Flips / min", color="#dd6b20"
    )
    b_ho = ax_twin.bar(
        bx + w2 / 2, ho_rate, w2, label="Handovers / s", color="#38a169"
    )
    ax.set_xticks(bx)
    ax.set_xticklabels(controller_names, rotation=16, ha="right")
    ax.set_ylabel("Total Sleep Flips / min", color="#dd6b20")
    ax_twin.set_ylabel("Handover Rate (HO / s)", color="#38a169")
    ax.set_title("Control Stability: Sleep Thrashing & Handovers (RQ1)")
    ax.legend(
        [b_flips, b_ho],
        ["Sleep Flips / min", "Handovers / s"],
        fontsize=8,
        loc="upper left",
    )
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Week 4 6-Controller Comparison: Baselines vs. Proposed-Hyst vs. Proposed-QL (16 LiFi + 1 Wi-Fi, 10 UEs, 60 s, seed=7)",
        fontsize=12,
        fontweight="bold",
    )
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved 6-controller comparison figure to {out_path}")


def main() -> None:
    t_start = time.perf_counter()
    lighting_modes = ["daylight", "partial_dimming", "nighttime"]
    train_densities = [5, 10, 20]

    # Disjoint seed splits (Zero Train-on-Test Leakage)
    n_train_eps = config.QL_TRAIN_EPISODES
    train_seeds = list(range(100, 100 + n_train_eps))
    eval_seed = 7
    unseen_seeds = [10, 11, 12, 13, 14]

    assert eval_seed not in train_seeds, "Leakage: eval_seed overlaps train_seeds!"
    assert set(train_seeds).isdisjoint(set(unseen_seeds)), "Leakage: unseen_seeds overlaps train_seeds!"
    assert eval_seed not in unseen_seeds, "Leakage: eval_seed overlaps unseen_seeds!"

    # =========================================================================
    # PHASE 1: HELD-OUT TRAINING (Seeds 100..189, 90 episodes x 30 s)
    # =========================================================================
    print(
        f"\n=== PHASE 1: HELD-OUT Q-LEARNING TRAINING ({n_train_eps} eps x {config.QL_TRAIN_DURATION_S:.0f} s | seeds {train_seeds[0]}–{train_seeds[-1]}) ==="
    )
    ql_train = TabularQLearningSleepLBController(
        n_lifi_aps=16,
        training=True,
        seed=42,
    )

    # Partition episodes by lighting mode (disjoint state_idx % 3 slices) with the
    # exact per-episode epsilon schedule from config.QL_EPSILON_DECAY
    slice_specs: list[list[tuple[int, int, int, float]]] = [[] for _ in lighting_modes]
    eps_cur = config.QL_EPSILON_START
    for ep_idx, ep_seed in enumerate(train_seeds):
        light_bin = ep_idx % len(lighting_modes)
        n_ues = train_densities[(ep_idx // len(lighting_modes)) % len(train_densities)]
        slice_specs[light_bin].append((ep_idx, ep_seed, n_ues, eps_cur))
        eps_cur = max(config.QL_EPSILON_END, eps_cur * config.QL_EPSILON_DECAY)

    worker_jobs = [
        (m_idx, lighting_modes[m_idx], slice_specs[m_idx])
        for m_idx in range(len(lighting_modes))
    ]
    all_hist: list[dict[str, float | int | str]] = []
    with ProcessPoolExecutor(max_workers=len(lighting_modes)) as pool:
        for light_bin, q_slice, v_slice, hist_slice in pool.map(
            _train_lighting_slice_worker, worker_jobs
        ):
            ql_train.q_table[light_bin::3] = q_slice
            ql_train.visit_counts[light_bin::3] = v_slice
            all_hist.extend(hist_slice)

    train_history = sorted(all_hist, key=lambda h: int(h["episode"]))
    for h in train_history:
        ep_num = int(h["episode"])
        if ep_num in {1, 2, 3, 15, 30, 45, 60, 75, n_train_eps - 2, n_train_eps - 1, n_train_eps}:
            print(
                f"  Ep {ep_num:>2d} (seed={int(h['seed'])}, {str(h['mode']):<15}, U={int(h['num_users']):>2d}, eps={float(h['epsilon']):.3f}): "
                f"rew={float(h['mean_reward']):+.3f}, EE={float(h['ee']):5.2f} Mb/J, "
                f"Out={float(h['outage_pct']):5.1f}%, Flips={float(h['flips_per_min']):6.1f}/m"
            )

    t_train = time.perf_counter() - t_start
    qtable_path = ql_train.save_qtable(config.QL_QTABLE_PATH)
    reach_cov = ql_train.reachable_state_action_coverage
    total_cov = ql_train.total_state_action_coverage

    cycle_n = 9 if len(train_history) >= 18 else 3
    early_rew = float(np.mean([h["mean_reward"] for h in train_history[:cycle_n]]))
    late_rew = float(np.mean([h["mean_reward"] for h in train_history[-cycle_n:]]))
    early_flips = float(np.mean([h["flips_per_min"] for h in train_history[:cycle_n]]))
    late_flips = float(np.mean([h["flips_per_min"] for h in train_history[-cycle_n:]]))

    print(
        f"\nPhase 1 complete in {t_train:.1f} s | Saved Q-table ({ql_train.q_table.shape}) to {qtable_path}"
    )
    print(
        f"  Convergence: Ep 1–{cycle_n} mean_rew={early_rew:+.3f} -> Ep {n_train_eps - cycle_n + 1}–{n_train_eps} mean_rew={late_rew:+.3f} | "
        f"flips={early_flips:.1f}/m -> {late_flips:.1f}/m"
    )
    print(
        f"  Coverage: reachable (189x4) = {100.0 * reach_cov:.1f}%, full (243x4) = {100.0 * total_cov:.1f}%"
    )

    assert late_rew > early_rew, (
        f"Training reward did not increase: early={early_rew:.3f}, late={late_rew:.3f}"
    )
    assert late_flips < early_flips, (
        f"Training sleep flips did not decrease: early={early_flips:.1f}, late={late_flips:.1f}"
    )
    assert reach_cov >= 0.85, (
        f"Reachable state-action coverage below 85%: {100.0 * reach_cov:.1f}%"
    )

    save_training_curve_plot(train_history, reach_cov, total_cov)
    print_learned_policy_table(qtable_path)

    # =========================================================================
    # PHASE 2: STRICT ZERO-LEAKAGE EVALUATION (seed = 7, 60 s, 10 UEs, 6 controllers)
    # =========================================================================
    t_eval_start = time.perf_counter()
    num_users_eval = 10
    controllers = get_week4_all_controllers(
        n_lifi_aps=16, seed=42, qtable_path=qtable_path
    )
    controller_names = [c.name for c in controllers]
    ql_eval = [c for c in controllers if isinstance(c, TabularQLearningSleepLBController)][0]

    assert ql_eval.training is False, "Evaluation controller must have training=False!"
    assert ql_eval.epsilon == 0.0, f"Evaluation epsilon must be 0.0, got {ql_eval.epsilon}!"
    q_frozen_snapshot = ql_eval.q_table.copy()

    results_by_mode: dict[str, dict[str, dict[str, float]]] = {m: {} for m in lighting_modes}
    ql_diag_by_mode: dict[str, dict[str, int]] = {}

    eval_jobs = [
        (mode, name, qtable_path, 60.0, num_users_eval, eval_seed)
        for mode in lighting_modes
        for name in controller_names
    ]
    n_workers = min(os.cpu_count() or 4, 6)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for mode, name, res, diag in pool.map(_eval_controller_worker, eval_jobs):
            results_by_mode[mode][name] = res
            if diag is not None:
                ql_diag_by_mode[mode] = diag

    # Verify Q-table artifact on disk stayed strictly unchanged during evaluation
    assert np.array_equal(np.load(qtable_path), q_frozen_snapshot), (
        "Zero-leakage violation: Q-table weights changed during evaluation!"
    )

    t_eval = time.perf_counter() - t_eval_start
    t_phase12 = time.perf_counter() - t_start

    # Print Daylight 6-controller comparison table
    print(
        f"\n=== PHASE 2: ZERO-LEAKAGE 6-CONTROLLER EVALUATION (DAYLIGHT | 10 UEs | 60 s | seed={eval_seed}) ==="
    )
    header = (
        f"{'Controller':<15} | {'EE(Mb/J)':>8} | {'AvgMbps':>7} | {'P5Mbps':>6} | "
        f"{'JFI':>5} | {'Out%':>6} | {'Flips/m':>7} | {'HO/s':>5} | {'WiFi%':>5} | {'MaxChk':>6}"
    )
    print(header)
    print("-" * len(header))
    for name in controller_names:
        r = results_by_mode["daylight"][name]
        print(
            f"{name:<15} | {r['energy_efficiency_mbits_per_joule']:>8.2f} | "
            f"{r['avg_user_throughput_mbps']:>7.1f} | {r['p5_user_throughput_mbps']:>6.1f} | "
            f"{r['jains_fairness_index']:>5.3f} | {100.0 * r['outage_probability']:>5.2f}% | "
            f"{r['sleep_flip_rate_per_min']:>7.1f} | {r['handover_rate_per_s']:>5.2f} | "
            f"{r['wifi_offload_time_ratio_pct']:>5.1f} | {int(r['max_checks_per_ctrl']):>6d}"
        )

    # Print RQ2 Lighting Mode Energy Efficiency table
    print(
        "\n=== ENERGY EFFICIENCY (Mbits/Joule) ACROSS AMBIENT LIGHTING MODES (RQ2) ==="
    )
    print(
        f"{'Controller':<15} | {'Daylight':>10} | {'Partial Dim':>11} | {'Nighttime':>10} | {'Night Illum%':>12}"
    )
    print("-" * 68)
    for name in controller_names:
        d_ee = results_by_mode["daylight"][name]["energy_efficiency_mbits_per_joule"]
        p_ee = results_by_mode["partial_dimming"][name][
            "energy_efficiency_mbits_per_joule"
        ]
        n_ee = results_by_mode["nighttime"][name]["energy_efficiency_mbits_per_joule"]
        n_il = results_by_mode["nighttime"][name]["illum_energy_share_pct"]
        print(
            f"{name:<15} | {d_ee:>10.2f} | {p_ee:>11.2f} | {n_ee:>10.2f} | {n_il:>11.1f}%"
        )

    # Print Proposed-QL Diagnostics & Verify Assertions
    print("\n=== PROPOSED-QL MECHANISM DIAGNOSTICS (FROZEN EVAL) ===")
    for mode in lighting_modes:
        ds = ql_diag_by_mode[mode]
        wf_pct = results_by_mode[mode]["Proposed-QL"]["wifi_offload_time_ratio_pct"]
        print(
            f"  {mode:<16}: sub_timer_flips={ds['sub_timer_flips']}, "
            f"dwell_suppressed(sleep={ds['dwell_suppressed_sleep']}, wake={ds['dwell_suppressed_wake']}), "
            f"blockage_ridethroughs={ds['blockage_ridethrough']}, "
            f"wifi_cap_guards={ds['wifi_cap_enforced']}, wifi_offload={wf_pct:.1f}%"
        )
        if config.QL_USE_DWELL_GUARD:
            assert ds["sub_timer_flips"] == 0, (
                f"Dwell guard violation in {mode}: {ds['sub_timer_flips']} sub-timer flips!"
            )

        ql_ee = results_by_mode[mode]["Proposed-QL"]["energy_efficiency_mbits_per_joule"]
        ao_ee = results_by_mode[mode]["Always-On"]["energy_efficiency_mbits_per_joule"]
        bb_ee = results_by_mode[mode]["Blockage-Blind"]["energy_efficiency_mbits_per_joule"]
        assert ql_ee > ao_ee, (
            f"Proposed-QL EE ({ql_ee:.2f}) did not beat Always-On ({ao_ee:.2f}) in {mode}!"
        )
        assert ql_ee > bb_ee, (
            f"Proposed-QL EE ({ql_ee:.2f}) did not beat Blockage-Blind ({bb_ee:.2f}) in {mode}!"
        )

    ql_day = results_by_mode["daylight"]["Proposed-QL"]
    ql_dim = results_by_mode["partial_dimming"]["Proposed-QL"]
    ql_ngt = results_by_mode["nighttime"]["Proposed-QL"]
    gr_day = results_by_mode["daylight"]["Greedy-EE"]

    assert (
        ql_day["energy_efficiency_mbits_per_joule"]
        > gr_day["energy_efficiency_mbits_per_joule"]
    ), (
        f"Proposed-QL Daylight EE ({ql_day['energy_efficiency_mbits_per_joule']:.2f}) "
        f"did not beat Greedy-EE ({gr_day['energy_efficiency_mbits_per_joule']:.2f})!"
    )
    assert ql_dim["energy_efficiency_mbits_per_joule"] >= 6.80, (
        f"Proposed-QL Partial Dimming EE ({ql_dim['energy_efficiency_mbits_per_joule']:.2f}) < 6.80!"
    )
    assert ql_ngt["energy_efficiency_mbits_per_joule"] >= 4.60, (
        f"Proposed-QL Nighttime EE ({ql_ngt['energy_efficiency_mbits_per_joule']:.2f}) < 4.60!"
    )
    assert ql_day["sleep_flip_rate_per_min"] < 250.0, (
        f"Proposed-QL Daylight flips ({ql_day['sleep_flip_rate_per_min']:.1f}) >= 250/min!"
    )
    assert ql_day["outage_probability"] < 0.34, (
        f"Proposed-QL Daylight outage ({100.0 * ql_day['outage_probability']:.2f}%) >= 34%!"
    )
    assert ql_day["max_checks_per_ctrl"] <= 16 + 16 * num_users_eval, (
        f"Proposed-QL exceeded O(N*U) check bound: {ql_day['max_checks_per_ctrl']}"
    )
    assert t_phase12 < 240.0, (
        f"Phase 1 + Phase 2 runtime exceeded 240 s: {t_phase12:.1f} s"
    )

    save_week4_ql_comparison_plot(results_by_mode, controller_names)
    print(
        f"Phase 2 complete in {t_eval:.1f} s (Phase 1 + Phase 2 total: {t_phase12:.1f} s < 240 s)."
    )

    # =========================================================================
    # PHASE 3: UNSEEN-SEED GENERALIZATION (Seeds 10..14, 30 s, daylight & nighttime)
    # =========================================================================
    print(
        f"\n=== PHASE 3: UNSEEN-SEED GENERALIZATION (Seeds {unseen_seeds[0]}–{unseen_seeds[-1]} | 30 s | 10 UEs) ==="
    )
    t_gen_start = time.perf_counter()
    gen_ctrl_names = ["Greedy-EE", "Proposed-Hyst", "Proposed-QL"]
    q_gen_snap = np.load(qtable_path).copy()

    gen_jobs = [
        (mode, cname, qtable_path, 30.0, 10, s)
        for mode in ["daylight", "nighttime"]
        for cname in gen_ctrl_names
        for s in unseen_seeds
    ]
    gen_runs: dict[tuple[str, str], list[dict[str, float]]] = {
        (m, c): [] for m in ["daylight", "nighttime"] for c in gen_ctrl_names
    }
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for mode, cname, res, _ in pool.map(_eval_controller_worker, gen_jobs):
            gen_runs[(mode, cname)].append(res)

    for mode in ["daylight", "nighttime"]:
        print(f"\n--- {mode.upper()} (Mean ± Std across 5 unseen seeds) ---")
        print(
            f"{'Controller':<15} | {'EE (Mb/J)':>13} | {'Avg Mbps':>13} | {'Outage %':>13} | "
            f"{'Flips / min':>13} | {'HO / s':>11} | {'Wi-Fi %':>11}"
        )
        print("-" * 102)
        for cname in gen_ctrl_names:
            runs = gen_runs[(mode, cname)]
            ee_v = [r["energy_efficiency_mbits_per_joule"] for r in runs]
            tp_v = [r["avg_user_throughput_mbps"] for r in runs]
            ou_v = [100.0 * r["outage_probability"] for r in runs]
            fl_v = [r["sleep_flip_rate_per_min"] for r in runs]
            ho_v = [r["handover_rate_per_s"] for r in runs]
            wf_v = [r["wifi_offload_time_ratio_pct"] for r in runs]
            print(
                f"{cname:<15} | "
                f"{np.mean(ee_v):6.2f} ± {np.std(ee_v):4.2f} | "
                f"{np.mean(tp_v):6.1f} ± {np.std(tp_v):4.1f} | "
                f"{np.mean(ou_v):5.2f} ± {np.std(ou_v):4.2f}% | "
                f"{np.mean(fl_v):6.1f} ± {np.std(fl_v):4.1f} | "
                f"{np.mean(ho_v):4.2f} ± {np.std(ho_v):4.2f} | "
                f"{np.mean(wf_v):4.1f} ± {np.std(wf_v):3.1f}%"
            )

    assert np.array_equal(np.load(qtable_path), q_gen_snap), (
        "Zero-leakage violation: Q-table changed during Phase 3 unseen-seed generalization!"
    )

    # Verify all required artifacts were created cleanly
    for artifact_path in [
        qtable_path,
        "outputs/week4_ql_training_curve.png",
        "outputs/week4_ql_comparison.png",
    ]:
        assert os.path.isfile(artifact_path) and os.path.getsize(artifact_path) > 0, (
            f"Missing or empty required artifact: {artifact_path}"
        )

    t_gen = time.perf_counter() - t_gen_start
    t_total = time.perf_counter() - t_start
    print(
        f"\nPhase 3 complete in {t_gen:.1f} s | Total runtime: {t_total:.1f} s."
    )
    print("All Week 4 AI Stretch (Proposed-QL) assertions & artifact checks passed.")


if __name__ == "__main__":
    main()
