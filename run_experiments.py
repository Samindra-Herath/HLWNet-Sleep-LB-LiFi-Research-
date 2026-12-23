"""
run_experiments.py
Week 6 Monte Carlo Multi-Seed Experiment Runner for the locked hlwnet_sleep_lb
Hybrid LiFi/Wi-Fi simulator (16 LiFi APs, FR=4 + 1 Wi-Fi AP, dt=10 ms, T_ctrl=200 ms).

Features:
  - 5 core parameter sweeps spanning 31 operating points across all 6 controllers
  - Common Random Numbers (CRN) per (setting_label, seed) across all 6 controllers
  - Strict unseen seed partition guard (disjoint from {7}, 10..14, and 100..189)
  - Parallel ProcessPoolExecutor execution with crash-safe main-process CSV checkpointing
  - Partial- and full-job --resume support without duplicate rows
  - Student-t 95% confidence interval aggregation (zero-variance safe, no NaNs)
  - Post-sweep integrity assertions (0 NaN/Inf, sub_timer_flips == 0, Q-table invariance)
  - Reproducible JSON run manifest (week6_run_manifest.json)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Sequence

import numpy as np
import scipy
import scipy.stats

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from config import SimConfig
from channel import compute_lifi_los_gain, compute_lifi_metrics, compute_wifi_metrics
from mobility import MobilityModel
from impairments import ImpairmentModel
from power_model import PowerModel, HandoverDelayTracker, SleepTier
from metrics import StreamingMetrics
from algorithms import (
    AlwaysOnBaseline,
    BaseSleepLBController,
    BlockageBlindTrafficBaseline,
    GreedyEEBaseline,
    HysteresisSleepLBController,
    RandomSleepBaseline,
    TabularQLearningSleepLBController,
    compute_effective_rates,
)

# =============================================================================
# CONSTANTS & SCHEMAS
# =============================================================================

CONTROLLERS: list[str] = [
    "Always-On",
    "Random-Sleep",
    "Blockage-Blind",
    "Greedy-EE",
    "Proposed-Hyst",
    "Proposed-QL",
]

PROPOSED_CONTROLLERS: frozenset[str] = frozenset({"Proposed-Hyst", "Proposed-QL"})

SWEEP_NAMES: list[str] = [
    "lighting",
    "blockage",
    "mobility_orient",
    "mobility_mode",
    "density",
]

LOCKED_FILES: list[str] = [
    "config.py",
    "channel.py",
    "mobility.py",
    "impairments.py",
    "power_model.py",
    "algorithms.py",
    "metrics.py",
    "outputs/qtable_week4.npy",
    "tests/test_week5_validation.py",
]

FORBIDDEN_SEEDS: frozenset[int] = frozenset(
    {7} | set(range(10, 15)) | set(range(100, 190))
)

GROUP_COLS: list[str] = [
    "sweep",
    "setting_label",
    "lighting_mode",
    "blockage_level",
    "orientation_mode",
    "mobility_mode",
    "speed_mps",
    "n_ues",
    "controller",
]

NUMERIC_METRICS: list[str] = [
    "ee_mbits_per_j",
    "avg_throughput_mbps",
    "p5_throughput_mbps",
    "jfi",
    "outage_pct",
    "flips_per_min",
    "sub_timer_flips",
    "ho_per_s",
    "hho_per_s",
    "vho_per_s",
    "wifi_offload_pct",
    "wifi_cap_enforced_count",
    "p_total_avg_w",
    "p_illum_avg_w",
    "illum_power_share_pct",
    "p_comm_avg_w",
    "p_trans_avg_w",
    "max_ctrl_checks",
    "wall_clock_s",
]

RAW_COLUMNS: list[str] = GROUP_COLS + ["seed", "duration_s"] + NUMERIC_METRICS

SUMMARY_COLUMNS: list[str] = (
    GROUP_COLS
    + ["n_seeds"]
    + [
        f"{m}_{suffix}"
        for m in NUMERIC_METRICS
        for suffix in ("mean", "std", "ci95_hw", "ci95_low", "ci95_high")
    ]
)

NOMINAL_V_MIN = 0.5
NOMINAL_V_MAX = 2.5
NOMINAL_SPEED_MPS = 0.5 * (NOMINAL_V_MIN + NOMINAL_V_MAX)  # 1.5 m/s


@dataclass(frozen=True)
class OperatingPoint:
    """Immutable specification of a single Week 6 sweep operating point."""
    sweep: str
    setting_label: str
    lighting_mode: str
    blockage_level: str
    orientation_mode: str
    mobility_mode: str
    speed_mps: float
    n_ues: int
    lambda_scale: float = 1.0
    dur_scale: float = 1.0
    enable_tilt: bool = True
    v_min: float = NOMINAL_V_MIN
    v_max: float = NOMINAL_V_MAX


# =============================================================================
# SEED VALIDATION & STATISTICAL HELPERS
# =============================================================================

def generate_default_seeds(n_seeds: int) -> list[int]:
    """Generate the unseen Week 6 seed list [200, 201, ..., 200 + n_seeds - 1]."""
    if n_seeds < 1:
        raise ValueError(f"--seeds must be >= 1, got {n_seeds}")
    seeds = [200 + i for i in range(n_seeds)]
    return validate_seeds(seeds)


def validate_seeds(seeds: Sequence[int]) -> list[int]:
    """
    Validate that seeds are non-empty, unique, and strictly disjoint from
    forbidden Week 3-5 sets ({7}, range(10, 15), range(100, 190)).
    """
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("Seed sequence must not be empty.")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError(f"Duplicate seeds found in seed sequence: {seed_list}")
    overlap = sorted(set(seed_list) & FORBIDDEN_SEEDS)
    if overlap:
        raise ValueError(
            f"Seed partition violation: seeds {overlap} overlap forbidden Week 3-5 "
            "partitions ({7}, 10..14, 100..189)."
        )
    return seed_list


def mean_std_ci95(values: np.ndarray) -> tuple[float, float, float, float, float]:
    """Compute (mean, sample_std, ci95_hw, ci95_low, ci95_high) using Student-t."""
    arr = np.asarray(values, dtype=float)
    n = arr.size
    mean = float(np.mean(arr))
    if n < 2:
        return mean, 0.0, 0.0, mean, mean
    std = float(np.std(arr, ddof=1))
    if std == 0.0 or not np.isfinite(std):
        return mean, 0.0, 0.0, mean, mean
    t_crit = float(scipy.stats.t.ppf(0.975, df=n - 1))
    hw = t_crit * (std / np.sqrt(n))
    return mean, std, hw, mean - hw, mean + hw


# =============================================================================
# EXPERIMENT MATRIX (5 SUB-SWEEPS, 31 OPERATING POINTS)
# =============================================================================

def build_sweep_matrix() -> dict[str, list[OperatingPoint]]:
    """Build the exact 5-sweep, 31-operating-point Week 6 experiment matrix."""
    lighting_pts = [
        OperatingPoint(
            sweep="lighting",
            setting_label=mode,
            lighting_mode=mode,
            blockage_level="nominal",
            orientation_mode="soltani_tilt",
            mobility_mode="varying_pause",
            speed_mps=NOMINAL_SPEED_MPS,
            n_ues=10,
        )
        for mode in ("daylight", "partial_dimming", "nighttime")
    ]

    blockage_defs = [
        ("none", 0.0, 1.0),
        ("mild", 0.5, 1.0),
        ("nominal", 1.0, 1.0),
        ("heavy", 2.0, 1.0),
        ("severe", 3.0, 1.5),
    ]
    blockage_pts = [
        OperatingPoint(
            sweep="blockage",
            setting_label=lvl,
            lighting_mode="daylight",
            blockage_level=lvl,
            orientation_mode="soltani_tilt",
            mobility_mode="varying_pause",
            speed_mps=NOMINAL_SPEED_MPS,
            n_ues=10,
            lambda_scale=lam_s,
            dur_scale=dur_s,
        )
        for lvl, lam_s, dur_s in blockage_defs
    ]

    mobility_orient_pts: list[OperatingPoint] = []
    for orient_prefix, orient_mode, enable_tilt in (
        ("fixed", "fixed_upward", False),
        ("tilt", "soltani_tilt", True),
    ):
        for spd in (0.1, 1.0, 2.5, 5.0):
            mobility_orient_pts.append(
                OperatingPoint(
                    sweep="mobility_orient",
                    setting_label=f"{orient_prefix}_{spd:.1f}mps",
                    lighting_mode="daylight",
                    blockage_level="nominal",
                    orientation_mode=orient_mode,
                    mobility_mode="constant",
                    speed_mps=spd,
                    n_ues=10,
                    enable_tilt=enable_tilt,
                    v_min=spd,
                    v_max=spd,
                )
            )

    mobility_mode_pts = [
        OperatingPoint(
            sweep="mobility_mode",
            setting_label=m_mode,
            lighting_mode="daylight",
            blockage_level="nominal",
            orientation_mode="soltani_tilt",
            mobility_mode=m_mode,
            speed_mps=NOMINAL_SPEED_MPS,
            n_ues=10,
        )
        for m_mode in ("constant", "varying", "varying_pause")
    ]

    density_pts: list[OperatingPoint] = []
    for prefix, l_mode in (("day", "daylight"), ("night", "nighttime")):
        for n_ues in (5, 10, 15, 20, 25, 30):
            density_pts.append(
                OperatingPoint(
                    sweep="density",
                    setting_label=f"{prefix}_{n_ues}ue",
                    lighting_mode=l_mode,
                    blockage_level="nominal",
                    orientation_mode="soltani_tilt",
                    mobility_mode="varying_pause",
                    speed_mps=NOMINAL_SPEED_MPS,
                    n_ues=n_ues,
                )
            )

    return {
        "lighting": lighting_pts,
        "blockage": blockage_pts,
        "mobility_orient": mobility_orient_pts,
        "mobility_mode": mobility_mode_pts,
        "density": density_pts,
    }


# =============================================================================
# RUNTIME CONFIG & SINGLE-EPISODE SIMULATION LOOP
# =============================================================================

def _make_runtime_cfg(point: OperatingPoint) -> SimConfig:
    """Create an immutable runtime SimConfig copy without mutating config.py."""
    base = SimConfig()
    blk = replace(
        base.blockage,
        lambda_b=base.blockage.lambda_b * point.lambda_scale,
        mean_blockage_dur_s=base.blockage.mean_blockage_dur_s * point.dur_scale,
    )
    return replace(base, blockage=blk)


def _make_controller(
    name: str,
    n_lifi_aps: int,
    seed: int,
    qtable_path: str,
) -> BaseSleepLBController:
    """Instantiate one of the 6 locked controllers in exact Week 4/5 eval mode."""
    if name == "Always-On":
        return AlwaysOnBaseline(n_lifi_aps=n_lifi_aps)
    if name == "Random-Sleep":
        return RandomSleepBaseline(n_lifi_aps=n_lifi_aps, seed=seed + 3000)
    if name == "Blockage-Blind":
        return BlockageBlindTrafficBaseline(n_lifi_aps=n_lifi_aps)
    if name == "Greedy-EE":
        return GreedyEEBaseline(n_lifi_aps=n_lifi_aps)
    if name == "Proposed-Hyst":
        return HysteresisSleepLBController(n_lifi_aps=n_lifi_aps)
    if name == "Proposed-QL":
        return TabularQLearningSleepLBController(
            n_lifi_aps=n_lifi_aps,
            training=False,
            epsilon=0.0,
            qtable_path=qtable_path,
            use_dwell_guard=True,
            seed=seed + 3000,
        )
    raise ValueError(f"Unknown controller name: {name}")


def run_week6_episode(
    controller: BaseSleepLBController,
    point: OperatingPoint,
    duration_s: float,
    seed: int,
    control_interval_s: float | None = None,
) -> dict[str, float | int | str]:
    """
    Execute one end-to-end HLWNet episode matching verify_week3_baselines.run_episode
    with runtime overrides for blockage, orientation, speed, and density.
    Uses strictly O(U) streaming accumulators (zero 10 ms history tensors).
    """
    t0 = time.perf_counter()
    cfg = _make_runtime_cfg(point)
    ap_pos = cfg.room.lifi_ap_positions()
    n_aps = ap_pos.shape[0]
    n_ues = point.n_ues
    dt = cfg.dt_s
    steps = int(round(duration_s / dt))

    t_ctrl = (
        config.CONTROL_INTERVAL_S
        if control_interval_s is None
        else control_interval_s
    )
    ctrl_every = max(1, int(round(t_ctrl / dt)))

    # Common Random Numbers (CRN): identical seeds per (point, seed) across all 6 controllers
    mob = MobilityModel(
        num_users=n_ues,
        cfg=cfg,
        mode=point.mobility_mode,
        v_min=point.v_min,
        v_max=point.v_max,
        seed=seed,
    )
    imp = ImpairmentModel(
        num_users=n_ues,
        cfg=cfg,
        initial_heading=mob.heading,
        enable_tilt=point.enable_tilt,
        enable_blockage=(point.lambda_scale > 0.0),
        seed=seed + 1000,
    )
    pm = PowerModel(n_lifi_aps=n_aps, dt=dt)
    ho = HandoverDelayTracker(
        n_users=n_ues,
        n_lifi_aps=n_aps,
        dt=dt,
        rng=np.random.default_rng(seed + 2000),
    )
    metrics = StreamingMetrics(n_users=n_ues, n_lifi_aps=n_aps, dt=dt)

    controller.reset()

    ap_states = np.full(n_aps, SleepTier.FULL_ACTIVE, dtype=int)
    assoc = np.full(n_ues, -2, dtype=int)
    max_checks = 0

    for t in range(steps):
        # 1. Advance 10 ms physics state
        pos = mob.step()
        ue_norm, b_mask = imp.step(mob.is_paused, mob.heading)

        # 2. Compute optical LoS gain and single-user Wi-Fi baseline rate
        H_los = compute_lifi_los_gain(pos, ue_norm, ap_pos, cfg)
        wifi_single_mbps = compute_wifi_metrics(pos, cfg, num_wifi_users=1)["rate_mbps"]

        prev_ap_states = ap_states.copy()
        prev_assoc = assoc.copy()
        n_hho, n_vho, n_wifi_cap = 0, 0, 0

        # 3. Coarser-timescale AP-sleep & load-balancing control step
        if t == 0 or (t % ctrl_every == 0):
            pot_lifi = compute_lifi_metrics(
                H_los, cfg, blockage_mask=b_mask, active_ap_mask=None
            )
            pot_rates = np.where(
                pot_lifi["sinr_db"] >= cfg.optical.outage_snr_db,
                pot_lifi["rate_mbps"],
                0.0,
            )
            decision = controller.decide(
                lifi_sinr_db=pot_lifi["sinr_db"],
                lifi_rate_full_mbps=pot_rates,
                wifi_rate_single_mbps=wifi_single_mbps,
                prev_ap_states=prev_ap_states,
                prev_assoc=prev_assoc,
                lighting_mode=point.lighting_mode,
                power_model=pm,
            )
            ap_states = decision.ap_states
            assoc = decision.ue_associations
            n_wifi_cap = decision.wifi_cap_enforced
            if decision.checks_performed > max_checks:
                max_checks = int(decision.checks_performed)

            if t == 0:
                prev_ap_states = ap_states.copy()
                prev_assoc = assoc.copy()
            else:
                ho.apply_ap_transitions(prev_ap_states, ap_states)
                n_hho, n_vho = ho.apply_ue_handovers(prev_assoc, assoc)

        # 4. Actual physical rates with sleeping APs turned off (zero interference)
        serving_mask = (ap_states >= SleepTier.REDUCED_CAP).astype(float)
        actual_lifi = compute_lifi_metrics(
            H_los, cfg, blockage_mask=b_mask, active_ap_mask=serving_mask
        )
        actual_lifi_rates = np.where(
            actual_lifi["sinr_db"] >= cfg.optical.outage_snr_db,
            actual_lifi["rate_mbps"],
            0.0,
        )

        nominal_rates_mbps, wifi_util = compute_effective_rates(
            lifi_rate_full_mbps=actual_lifi_rates,
            wifi_rate_single_mbps=wifi_single_mbps,
            ap_states=ap_states,
            ue_associations=assoc,
            power_model=pm,
        )

        # 5. Enforce HHO (200 ms), VHO (500 ms), and AP wake-up blackouts
        interrupted = ho.get_interrupted_mask(assoc)
        delivered_rates_mbps = np.where(interrupted, 0.0, nominal_rates_mbps)

        # 6. Compute decoupled system power and update streaming counters
        p_step = pm.compute_step_power(
            ap_states=ap_states,
            prev_ap_states=prev_ap_states,
            lighting_mode=point.lighting_mode,
            ue_associations=assoc,
            wifi_utilization=wifi_util,
        )
        metrics.update(
            delivered_rate_mbps=delivered_rates_mbps,
            ue_associations=assoc,
            power=p_step,
            n_hho=n_hho,
            n_vho=n_vho,
            wifi_cap_enforced=n_wifi_cap,
        )
        ho.advance_timers()

    wall_clock_s = time.perf_counter() - t0
    summary = metrics.summary()
    sim_time_s = float(summary["sim_duration_s"])

    p_total_avg_w = float(summary["total_energy_j"]) / sim_time_s
    p_illum_avg_w = float(summary["illum_energy_j"]) / sim_time_s
    p_comm_avg_w = float(summary["comm_energy_j"]) / sim_time_s
    p_trans_avg_w = float(summary["trans_energy_j"]) / sim_time_s
    illum_power_share_pct = (
        100.0 * p_illum_avg_w / p_total_avg_w if p_total_avg_w > 0.0 else 0.0
    )
    sub_timer_flips = int(getattr(controller, "sub_timer_flips_count", 0))

    return {
        "sweep": point.sweep,
        "setting_label": point.setting_label,
        "lighting_mode": point.lighting_mode,
        "blockage_level": point.blockage_level,
        "orientation_mode": point.orientation_mode,
        "mobility_mode": point.mobility_mode,
        "speed_mps": float(point.speed_mps),
        "n_ues": int(point.n_ues),
        "controller": controller.name,
        "seed": int(seed),
        "duration_s": sim_time_s,
        "ee_mbits_per_j": float(summary["energy_efficiency_mbits_per_joule"]),
        "avg_throughput_mbps": float(summary["avg_user_throughput_mbps"]),
        "p5_throughput_mbps": float(summary["p5_user_throughput_mbps"]),
        "jfi": float(summary["jains_fairness_index"]),
        "outage_pct": 100.0 * float(summary["outage_probability"]),
        "flips_per_min": float(summary["sleep_flip_rate_per_min"]),
        "sub_timer_flips": sub_timer_flips,
        "ho_per_s": float(summary["handover_rate_per_s"]),
        "hho_per_s": float(summary["hho_count"]) / sim_time_s,
        "vho_per_s": float(summary["vho_count"]) / sim_time_s,
        "wifi_offload_pct": float(summary["wifi_offload_time_ratio_pct"]),
        "wifi_cap_enforced_count": int(round(summary["wifi_cap_enforced_count"])),
        "p_total_avg_w": p_total_avg_w,
        "p_illum_avg_w": p_illum_avg_w,
        "illum_power_share_pct": illum_power_share_pct,
        "p_comm_avg_w": p_comm_avg_w,
        "p_trans_avg_w": p_trans_avg_w,
        "max_ctrl_checks": int(max_checks),
        "wall_clock_s": float(wall_clock_s),
    }


def _run_job_worker(
    args: tuple[OperatingPoint, int, float, list[str], str],
) -> tuple[list[dict[str, float | int | str]], bool]:
    """
    Worker unit: run all requested controllers sequentially for one (point, seed)
    pair, enforcing CRN, frozen Q-table invariance, and dwell-timer invariance.
    """
    point, seed, duration_s, controllers_to_run, qtable_path = args
    q_disk_ref = np.load(qtable_path).copy()
    q_invariant = True
    rows: list[dict[str, float | int | str]] = []

    for ctrl_name in controllers_to_run:
        ctrl = _make_controller(
            name=ctrl_name,
            n_lifi_aps=16,
            seed=seed,
            qtable_path=qtable_path,
        )
        if isinstance(ctrl, TabularQLearningSleepLBController):
            if ctrl.training or ctrl.epsilon != 0.0 or not ctrl.use_dwell_guard:
                raise RuntimeError(
                    "Proposed-QL must run with training=False, epsilon=0.0, use_dwell_guard=True."
                )
            if not np.array_equal(q_disk_ref, ctrl.q_table):
                q_invariant = False

        row = run_week6_episode(
            controller=ctrl,
            point=point,
            duration_s=duration_s,
            seed=seed,
        )

        if isinstance(ctrl, TabularQLearningSleepLBController):
            if not np.array_equal(q_disk_ref, ctrl.q_table):
                q_invariant = False
                raise AssertionError(
                    f"In-memory Q-table mutated during ({point.sweep}, {point.setting_label}, seed={seed})!"
                )

        if ctrl_name in PROPOSED_CONTROLLERS and int(row["sub_timer_flips"]) != 0:
            raise AssertionError(
                f"Dwell-timer invariant violated: {ctrl_name} had "
                f"sub_timer_flips={row['sub_timer_flips']} in "
                f"({point.sweep}, {point.setting_label}, seed={seed})!"
            )

        rows.append(row)

    return rows, q_invariant


# =============================================================================
# CSV I/O, AGGREGATION, INTEGRITY ASSERTIONS & MANIFEST
# =============================================================================

def _format_raw_row(row: dict[str, float | int | str]) -> dict[str, object]:
    """Format a raw row dict cleanly for CSV serialization."""
    int_cols = {"n_ues", "seed", "sub_timer_flips", "wifi_cap_enforced_count", "max_ctrl_checks"}
    str_cols = {"sweep", "setting_label", "lighting_mode", "blockage_level", "orientation_mode", "mobility_mode", "controller"}
    out: dict[str, object] = {}
    for col in RAW_COLUMNS:
        val = row[col]
        if col in str_cols:
            out[col] = str(val)
        elif col in int_cols:
            out[col] = int(val)
        else:
            out[col] = f"{float(val):.8g}" if col in ("speed_mps", "duration_s") else f"{float(val):.6f}"
    return out


def _read_raw_csv(raw_path: Path) -> list[dict[str, float | int | str]]:
    """Read and parse an existing raw CSV into typed row dicts."""
    rows: list[dict[str, float | int | str]] = []
    if not raw_path.is_file():
        return rows
    int_cols = {"n_ues", "seed", "sub_timer_flips", "wifi_cap_enforced_count", "max_ctrl_checks"}
    str_cols = {"sweep", "setting_label", "lighting_mode", "blockage_level", "orientation_mode", "mobility_mode", "controller"}
    with raw_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != RAW_COLUMNS:
            raise ValueError(
                f"Raw CSV schema mismatch in {raw_path}: "
                f"expected {RAW_COLUMNS}, got {reader.fieldnames}"
            )
        for rec in reader:
            parsed: dict[str, float | int | str] = {}
            for col in RAW_COLUMNS:
                raw_val = rec[col]
                if col in str_cols:
                    parsed[col] = raw_val
                elif col in int_cols:
                    parsed[col] = int(round(float(raw_val)))
                else:
                    parsed[col] = float(raw_val)
            rows.append(parsed)
    return rows


def aggregate_sweep_raw_to_summary(
    raw_rows: list[dict[str, float | int | str]],
    sweep_points: list[OperatingPoint],
) -> list[dict[str, object]]:
    """
    Group raw rows by GROUP_COLS and compute n_seeds plus Student-t 95% CI stats
    for every numeric metric in NUMERIC_METRICS, preserving canonical row ordering.
    """
    setting_order = {pt.setting_label: i for i, pt in enumerate(sweep_points)}
    ctrl_order = {c: i for i, c in enumerate(CONTROLLERS)}

    groups: dict[tuple, list[dict[str, float | int | str]]] = {}
    for row in raw_rows:
        key = tuple(row[col] for col in GROUP_COLS)
        groups.setdefault(key, []).append(row)

    sorted_keys = sorted(
        groups.keys(),
        key=lambda k: (
            setting_order.get(str(k[1]), 9999),
            ctrl_order.get(str(k[8]), 9999),
            str(k[1]),
            str(k[8]),
        ),
    )

    summary_rows: list[dict[str, object]] = []
    for key in sorted_keys:
        grp = groups[key]
        out_row: dict[str, object] = {col: val for col, val in zip(GROUP_COLS, key)}
        out_row["n_seeds"] = len(grp)
        for m in NUMERIC_METRICS:
            vals = np.array([float(r[m]) for r in grp], dtype=float)
            mean, std, hw, lo, hi = mean_std_ci95(vals)
            out_row[f"{m}_mean"] = mean
            out_row[f"{m}_std"] = std
            out_row[f"{m}_ci95_hw"] = hw
            out_row[f"{m}_ci95_low"] = lo
            out_row[f"{m}_ci95_high"] = hi
        summary_rows.append(out_row)

    return summary_rows


def _write_summary_csv(summary_rows: list[dict[str, object]], summary_path: Path) -> None:
    """Write aggregated summary CSV cleanly."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    str_cols = {"sweep", "setting_label", "lighting_mode", "blockage_level", "orientation_mode", "mobility_mode", "controller"}
    int_cols = {"n_ues", "n_seeds"}
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in summary_rows:
            formatted: dict[str, object] = {}
            for col in SUMMARY_COLUMNS:
                val = row[col]
                if col in str_cols:
                    formatted[col] = str(val)
                elif col in int_cols:
                    formatted[col] = int(val)
                elif col == "speed_mps":
                    formatted[col] = f"{float(val):.8g}"
                else:
                    formatted[col] = f"{float(val):.6f}"
            writer.writerow(formatted)


def _count_nonfinite_rows(
    rows: list[dict[str, object]],
    numeric_cols: list[str],
) -> tuple[int, int]:
    """Return (nan_count, inf_count) across all numeric columns of rows."""
    nan_cnt = 0
    inf_cnt = 0
    for row in rows:
        for col in numeric_cols:
            v = float(row[col])
            if np.isnan(v):
                nan_cnt += 1
            elif np.isinf(v):
                inf_cnt += 1
    return nan_cnt, inf_cnt


def _git_metadata() -> tuple[str, bool, bool]:
    """Return (git_short_sha, v0_5_week5_locked_ancestor, locked_files_clean)."""
    try:
        sha_proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        git_commit = sha_proc.stdout.strip() if sha_proc.returncode == 0 else "unknown"

        anc_proc = subprocess.run(
            ["git", "merge-base", "--is-ancestor", "v0.5-week5-locked", "HEAD"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        is_ancestor = anc_proc.returncode == 0

        diff_proc = subprocess.run(
            ["git", "diff", "--quiet", "--", *LOCKED_FILES],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        locked_clean = diff_proc.returncode == 0
        return git_commit, is_ancestor, locked_clean
    except OSError:
        return "unknown", False, False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _update_manifest(
    out_dir: Path,
    qtable_path: Path,
    seeds: list[int],
    duration_s: float,
    sweep_updates: dict[str, dict[str, object]],
) -> dict[str, object]:
    """Write or update {out_dir}/week6_run_manifest.json."""
    manifest_path = out_dir / "week6_run_manifest.json"
    existing_sweeps: dict[str, dict[str, object]] = {}
    if manifest_path.is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(old.get("sweeps"), dict):
                existing_sweeps = dict(old["sweeps"])
        except (OSError, json.JSONDecodeError):
            existing_sweeps = {}

    existing_sweeps.update(sweep_updates)
    git_commit, is_ancestor, locked_clean = _git_metadata()

    manifest: dict[str, object] = {
        "git_commit": git_commit,
        "v0_5_week5_locked_ancestor": is_ancestor,
        "locked_files_clean": locked_clean,
        "qtable_sha256": _sha256_file(qtable_path),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "seeds": list(seeds),
        "duration_s": float(duration_s),
        "sweeps": existing_sweeps,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# =============================================================================
# SWEEP ORCHESTRATION
# =============================================================================

def run_sweep(
    sweep_name: str,
    points: list[OperatingPoint],
    seeds: list[int],
    duration_s: float,
    workers: int,
    out_dir: Path,
    qtable_path: Path,
    resume: bool = False,
) -> dict[str, object]:
    """Run one full Week 6 sub-sweep with checkpointing, aggregation, and assertions."""
    t_sweep0 = time.perf_counter()
    raw_dir = out_dir / "raw"
    summary_dir = out_dir / "summary"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    raw_path = raw_dir / f"week6_{sweep_name}_raw.csv"
    summary_path = summary_dir / f"week6_{sweep_name}_summary.csv"

    q_disk_before = np.load(qtable_path).copy()

    completed_keys: set[tuple[str, str, str, int]] = set()
    existing_rows: list[dict[str, float | int | str]] = []
    if resume and raw_path.is_file():
        existing_rows = _read_raw_csv(raw_path)
        for row in existing_rows:
            completed_keys.add(
                (
                    str(row["sweep"]),
                    str(row["setting_label"]),
                    str(row["controller"]),
                    int(row["seed"]),
                )
            )
    else:
        # Fresh run: initialize raw CSV with header
        with raw_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=RAW_COLUMNS)
            writer.writeheader()
            f.flush()

    # Build pending jobs (one job = one (setting_label, seed) pair)
    total_jobs = len(points) * len(seeds)
    pending_jobs: list[tuple[OperatingPoint, int, float, list[str], str]] = []
    for pt in points:
        for seed in seeds:
            missing_ctrls = [
                c
                for c in CONTROLLERS
                if (sweep_name, pt.setting_label, c, seed) not in completed_keys
            ]
            if missing_ctrls:
                pending_jobs.append(
                    (pt, seed, duration_s, missing_ctrls, str(qtable_path))
                )

    jobs_skipped = total_jobs - len(pending_jobs)
    executed_episodes = 0
    all_workers_q_invariant = True

    if not pending_jobs:
        print(
            f"[{sweep_name}] {total_jobs}/{total_jobs} jobs (resumed: 0 new episodes) | 0.0s elapsed | ETA 0.0s"
        )
    else:
        # Ensure header exists if resuming into a missing file
        if not raw_path.is_file():
            with raw_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=RAW_COLUMNS)
                writer.writeheader()
                f.flush()

        t_exec0 = time.perf_counter()
        completed_new = 0

        with raw_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=RAW_COLUMNS)

            if workers <= 1:
                for job in pending_jobs:
                    job_rows, q_ok = _run_job_worker(job)
                    all_workers_q_invariant = all_workers_q_invariant and q_ok
                    for row in job_rows:
                        writer.writerow(_format_raw_row(row))
                    f.flush()
                    executed_episodes += len(job_rows)
                    completed_new += 1
                    elapsed = time.perf_counter() - t_exec0
                    rem = len(pending_jobs) - completed_new
                    eta = (elapsed / completed_new) * rem if completed_new > 0 else 0.0
                    print(
                        f"[{sweep_name}] {jobs_skipped + completed_new}/{total_jobs} jobs | "
                        f"{elapsed:.1f}s elapsed | ETA {eta:.1f}s"
                    )
            else:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(_run_job_worker, job) for job in pending_jobs]
                    for fut in as_completed(futures):
                        job_rows, q_ok = fut.result()
                        all_workers_q_invariant = all_workers_q_invariant and q_ok
                        for row in job_rows:
                            writer.writerow(_format_raw_row(row))
                        f.flush()
                        executed_episodes += len(job_rows)
                        completed_new += 1
                        elapsed = time.perf_counter() - t_exec0
                        rem = len(pending_jobs) - completed_new
                        eta = (elapsed / completed_new) * rem if completed_new > 0 else 0.0
                        print(
                            f"[{sweep_name}] {jobs_skipped + completed_new}/{total_jobs} jobs | "
                            f"{elapsed:.1f}s elapsed | ETA {eta:.1f}s"
                        )

    # Read complete raw CSV back for integrity validation & Student-t aggregation
    all_raw_rows = _read_raw_csv(raw_path)

    # Verify no duplicate (sweep, setting_label, controller, seed) entries
    seen_keys: set[tuple[str, str, str, int]] = set()
    for row in all_raw_rows:
        k = (
            str(row["sweep"]),
            str(row["setting_label"]),
            str(row["controller"]),
            int(row["seed"]),
        )
        if k in seen_keys:
            raise AssertionError(f"Duplicate raw CSV key detected in {raw_path}: {k}")
        seen_keys.add(k)

    # Aggregate raw -> summary CSV
    summary_rows = aggregate_sweep_raw_to_summary(all_raw_rows, points)
    _write_summary_csv(summary_rows, summary_path)

    # Post-sweep integrity assertions (Section 5.5)
    raw_numeric_cols = ["speed_mps", "duration_s"] + NUMERIC_METRICS
    summary_numeric_cols = ["speed_mps"] + [
        f"{m}_{s}"
        for m in NUMERIC_METRICS
        for s in ("mean", "std", "ci95_hw", "ci95_low", "ci95_high")
    ]
    raw_nan, raw_inf = _count_nonfinite_rows(all_raw_rows, raw_numeric_cols)
    sum_nan, sum_inf = _count_nonfinite_rows(summary_rows, summary_numeric_cols)
    total_nan = raw_nan + sum_nan
    total_inf = raw_inf + sum_inf
    assert total_nan == 0 and total_inf == 0, (
        f"Non-finite values in sweep '{sweep_name}': "
        f"raw(nan={raw_nan}, inf={raw_inf}), summary(nan={sum_nan}, inf={sum_inf})"
    )

    proposed_sub_flips = [
        int(row["sub_timer_flips"])
        for row in all_raw_rows
        if str(row["controller"]) in PROPOSED_CONTROLLERS
    ]
    max_prop_sub_flips = max(proposed_sub_flips) if proposed_sub_flips else 0
    assert max_prop_sub_flips == 0, (
        f"Dwell-timer invariant failed in sweep '{sweep_name}': "
        f"max Proposed sub_timer_flips = {max_prop_sub_flips}"
    )

    # Verify disk & loaded in-memory Q-table bit-exact invariance
    q_disk_after = np.load(qtable_path)
    ql_check = TabularQLearningSleepLBController(
        n_lifi_aps=16,
        training=False,
        epsilon=0.0,
        qtable_path=str(qtable_path),
        use_dwell_guard=True,
    )
    q_invariant = (
        all_workers_q_invariant
        and bool(np.array_equal(q_disk_before, q_disk_after))
        and bool(np.array_equal(q_disk_before, ql_check.q_table))
    )
    assert q_invariant, f"Q-table invariance failed after sweep '{sweep_name}'!"

    sweep_wall_s = time.perf_counter() - t_sweep0
    return {
        "raw_rows": len(all_raw_rows),
        "summary_rows": len(summary_rows),
        "nan_count": total_nan,
        "max_proposed_sub_timer_flips": max_prop_sub_flips,
        "qtable_invariant": q_invariant,
        "wall_clock_s": round(sweep_wall_s, 3),
        "executed_episodes": executed_episodes,
    }


# =============================================================================
# CLI ENTRYPOINT
# =============================================================================

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_workers = min(4, max(1, (os.cpu_count() or 2) - 1))
    parser = argparse.ArgumentParser(
        description="Week 6 Multi-Seed Monte Carlo Experiment Runner (hlwnet_sleep_lb)"
    )
    parser.add_argument(
        "--sweep",
        choices=SWEEP_NAMES + ["all"],
        default="all",
        help="Sub-sweep to execute (default: all).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=15,
        help="Number of unseen seeds starting at 200 (default: 15 -> 200..214).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
        help="Episode duration in seconds (default: 30.0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help=f"Number of parallel worker processes (default: {default_workers}; 1=sequential).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs/week6",
        help="Output directory for raw CSVs, summary CSVs, manifest, and figures.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing raw CSV checkpoints, skipping completed episodes.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate IEEE publication figures after completing sweeps.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip simulations and render figures from existing summary CSVs in --out-dir.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, object]:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)

    if args.plot_only:
        import plot_week6_figures

        generated = plot_week6_figures.generate_all_figures(out_dir)
        return {"plot_only": True, "generated_figures": [str(p) for p in generated]}

    if args.duration <= 0.0:
        raise ValueError(f"--duration must be > 0, got {args.duration}")
    if args.workers < 1:
        raise ValueError(f"--workers must be >= 1, got {args.workers}")

    seeds = generate_default_seeds(args.seeds)
    qtable_path = ROOT_DIR / config.QL_QTABLE_PATH
    if not qtable_path.is_file():
        raise FileNotFoundError(f"Frozen Week 4 Q-table not found at {qtable_path}")

    matrix = build_sweep_matrix()
    selected_sweeps = SWEEP_NAMES if args.sweep == "all" else [args.sweep]

    sweep_manifest_entries: dict[str, dict[str, object]] = {}
    sweep_exec_stats: dict[str, dict[str, object]] = {}

    for s_name in selected_sweeps:
        stats = run_sweep(
            sweep_name=s_name,
            points=matrix[s_name],
            seeds=seeds,
            duration_s=args.duration,
            workers=args.workers,
            out_dir=out_dir,
            qtable_path=qtable_path,
            resume=args.resume,
        )
        sweep_exec_stats[s_name] = stats
        # Clean manifest schema fields (Section 5.5)
        sweep_manifest_entries[s_name] = {
            "raw_rows": stats["raw_rows"],
            "summary_rows": stats["summary_rows"],
            "nan_count": stats["nan_count"],
            "max_proposed_sub_timer_flips": stats["max_proposed_sub_timer_flips"],
            "qtable_invariant": stats["qtable_invariant"],
            "wall_clock_s": stats["wall_clock_s"],
        }
        _update_manifest(
            out_dir=out_dir,
            qtable_path=qtable_path,
            seeds=seeds,
            duration_s=args.duration,
            sweep_updates={s_name: sweep_manifest_entries[s_name]},
        )

    generated_figs: list[Path] = []
    if args.plot:
        import plot_week6_figures

        generated_figs = plot_week6_figures.generate_all_figures(out_dir)

    return {
        "out_dir": str(out_dir),
        "seeds": seeds,
        "duration_s": float(args.duration),
        "sweeps": sweep_exec_stats,
        "generated_figures": [str(p) for p in generated_figs],
    }


if __name__ == "__main__":
    main()
