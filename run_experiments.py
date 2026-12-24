"""
run_experiments.py
Week 6 Hardened Monte Carlo Multi-Seed Experiment Runner for the hlwnet_sleep_lb
Hybrid LiFi/Wi-Fi simulator (16 LiFi APs, FR=4 + 1 Wi-Fi AP, dt=10 ms, T_ctrl=200 ms).

Features:
  - 5 self-contained sweeps spanning 31 operating-point slots (27 unique physical
    operating points; cross-sweep duplicates cached bit-exact during --sweep all)
  - Exact 9-controller hardened roster (vanilla, fair, deconfounded, and proposed)
  - Common Random Numbers (CRN) per (operating_point, seed) across all 9 controllers
  - Mutually exclusive 6-cause outage accounting with < 1e-9 sum conservation
  - Strict seed partition table:
      * Forbidden: {7}, 10..14, 100..189 (always rejected)
      * dev:       200..289 (Week 6 development sweeps & diagnostics)
      * smoke:     290..299 (fast smoke checks / pytest)
      * test:      300..499 (requires clean source tree + annotated freeze tag on HEAD)
  - Source-only clean-tree guard (excludes generated outputs/ run directories so
    --resume and Phase 4 diagnostics pass while verifying code & outputs/qtable_week4.npy)
  - Parallel ProcessPoolExecutor execution with crash-safe main-process CSV checkpointing
  - Student-t 95% CI aggregation (zero-variance safe) + JSON run manifest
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
    "Always-On (+Prop. Assoc)",
    "Random-Sleep",
    "Blockage-Blind (half-cap)",
    "Blockage-Blind (full-cap)",
    "Blockage-Blind (full-cap, +Prop. Assoc)",
    "Greedy-EE",
    "Greedy-EE (+Prop. Assoc + Guards)",
    "Proposed-Hyst",
    "Proposed-QL",
]

PROPOSED_CONTROLLERS: frozenset[str] = frozenset({"Proposed-Hyst", "Proposed-QL"})
GUARDED_CONTROLLERS: frozenset[str] = frozenset(
    {"Greedy-EE (+Prop. Assoc + Guards)", "Proposed-Hyst", "Proposed-QL"}
)

SWEEP_NAMES: list[str] = [
    "lighting",
    "blockage",
    "mobility_orient",
    "mobility_mode",
    "density",
]

# Strictly untouched physics, power, metrics, frozen Q-table, and Week 5 test files
LOCKED_PHYSICS_FILES: list[str] = [
    "config.py",
    "channel.py",
    "mobility.py",
    "impairments.py",
    "power_model.py",
    "metrics.py",
    "outputs/qtable_week4.npy",
    "tests/test_week5_validation.py",
]

# Generated output run directories excluded from source-only clean-tree check
EXCLUDED_OUTPUT_PREFIXES: tuple[str, ...] = (
    "outputs/week6_final/",
    "outputs/week6_dev/",
    "outputs/week6_smoke/",
    "outputs/golden/",
)

FORBIDDEN_SEEDS: frozenset[int] = frozenset(
    {7} | set(range(10, 15)) | set(range(100, 190))
)
DEV_SEED_RANGE = range(200, 290)
SMOKE_SEED_RANGE = range(290, 300)
TEST_SEED_RANGE = range(300, 500)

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

OUTAGE_CAUSE_COLS: list[str] = [
    "outage_hho_pct",
    "outage_vho_pct",
    "outage_wakeup_pct",
    "outage_lifi_link_loss_pct",
    "outage_wifi_cap_pct",
    "outage_lifi_cap_pct",
]

NUMERIC_METRICS: list[str] = [
    "ee_mbits_per_j",
    "avg_throughput_mbps",
    "p5_throughput_mbps",
    "jfi",
    "outage_pct",
    *OUTAGE_CAUSE_COLS,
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

    def physical_key(self) -> tuple[object, ...]:
        """Canonical physical configuration key (invariant to sweep/setting_label)."""
        return (
            self.lighting_mode,
            self.blockage_level,
            self.orientation_mode,
            self.mobility_mode,
            round(float(self.speed_mps), 6),
            int(self.n_ues),
            round(float(self.lambda_scale), 6),
            round(float(self.dur_scale), 6),
            bool(self.enable_tilt),
            round(float(self.v_min), 6),
            round(float(self.v_max), 6),
        )


# =============================================================================
# MUTUALLY EXCLUSIVE 6-CAUSE OUTAGE TRACKER (RUNNER-LEVEL; metrics.py UNTOUCHED)
# =============================================================================

class OutageCauseTracker:
    """
    Mutually exclusive 6-cause outage classifier with strict priority order:
      1. outage_hho_pct            : ue_hho_rem_s[u] > 1e-12 (200 ms HHO blackout)
      2. outage_vho_pct            : ue_vho_rem_s[u] > 1e-12 (500 ms VHO blackout)
      3. outage_wakeup_pct         : assoc[u] >= 0 and ap_wakeup_rem_s[assoc[u]] > 1e-12
      4. outage_lifi_link_loss_pct : assoc[u] >= 0 and (sinr < thresh or tier < REDUCED_CAP)
      5. outage_wifi_cap_pct       : assoc[u] == -1 (Wi-Fi airtime shortfall < min_rate)
      6. outage_lifi_cap_pct       : remaining outage UE-ticks (valid LiFi TDMA / reduced-cap shortfall)

    Every UE-tick with delivered_rate < min_rate_mbps is assigned to exactly one bucket,
    guaranteeing sum(causes) == outage_pct within < 1e-9.
    """

    def __init__(
        self,
        n_users: int,
        dt: float = 0.01,
        sinr_threshold_db: float = 20.0,
        min_rate_mbps: float | None = None,
        serial_wake_stacking: bool = False,
    ):
        self.n_users = int(n_users)
        self.dt = float(dt)
        self.sinr_threshold_db = float(sinr_threshold_db)
        self.min_rate_mbps = (
            config.MIN_USER_RATE_MBPS if min_rate_mbps is None else float(min_rate_mbps)
        )
        self.serial_wake_stacking = bool(serial_wake_stacking)
        self.ue_hho_rem_s = np.zeros(self.n_users, dtype=np.float64)
        self.ue_vho_rem_s = np.zeros(self.n_users, dtype=np.float64)

        self.total_ue_ticks = 0
        self.hho_ticks = 0
        self.vho_ticks = 0
        self.wakeup_ticks = 0
        self.lifi_link_loss_ticks = 0
        self.wifi_cap_ticks = 0
        self.lifi_cap_ticks = 0
        self.unassigned_outage_ticks = 0

    def record_handovers(
        self,
        prev_assoc: np.ndarray,
        new_assoc: np.ndarray,
        ho_tracker: HandoverDelayTracker | None = None,
    ) -> None:
        """Mirror HandoverDelayTracker.apply_ue_handovers separately for HHO and VHO."""
        for u in range(self.n_users):
            old_ap = int(prev_assoc[u])
            new_ap = int(new_assoc[u])
            if old_ap == new_ap or old_ap == -2 or new_ap == -2:
                continue
            if old_ap >= 0 and new_ap >= 0:
                self.ue_hho_rem_s[u] = max(self.ue_hho_rem_s[u], config.HHO_DELAY_S)
            elif (old_ap >= 0 and new_ap == -1) or (old_ap == -1 and new_ap >= 0):
                vho_d = (
                    float(ho_tracker.ue_ho_remaining_s[u])
                    if ho_tracker is not None
                    else config.VHO_DELAY_MEAN_S
                )
                self.ue_vho_rem_s[u] = max(self.ue_vho_rem_s[u], vho_d)

    def update(
        self,
        delivered_rates_mbps: np.ndarray,
        ue_associations: np.ndarray,
        ap_states: np.ndarray,
        actual_lifi_sinr_db: np.ndarray,
        ap_wakeup_remaining_s: np.ndarray,
    ) -> None:
        """Classify every outage UE-tick on the current physics tick into one cause."""
        self.total_ue_ticks += self.n_users
        for u in range(self.n_users):
            if float(delivered_rates_mbps[u]) >= self.min_rate_mbps:
                continue

            ap = int(ue_associations[u])
            if self.serial_wake_stacking and ap >= 0 and float(ap_wakeup_remaining_s[ap]) > 1e-12:
                # Under serial stacking (T_wake + T_ho), AP wake-up executes first while
                # UE handover countdown is paused, so wake ticks are attributed directly to wake.
                self.wakeup_ticks += 1
            elif self.ue_hho_rem_s[u] > 1e-12:
                self.hho_ticks += 1
            elif self.ue_vho_rem_s[u] > 1e-12:
                self.vho_ticks += 1
            elif ap >= 0 and float(ap_wakeup_remaining_s[ap]) > 1e-12:
                self.wakeup_ticks += 1
            elif ap >= 0 and (
                float(actual_lifi_sinr_db[ap, u]) < self.sinr_threshold_db
                or int(ap_states[ap]) < int(SleepTier.REDUCED_CAP)
            ):
                self.lifi_link_loss_ticks += 1
            elif ap == -1:
                self.wifi_cap_ticks += 1
            else:
                self.lifi_cap_ticks += 1
                if ap < 0:
                    self.unassigned_outage_ticks += 1

    def advance_timers(
        self,
        ue_associations: np.ndarray | None = None,
        ap_wakeup_remaining_s: np.ndarray | None = None,
    ) -> None:
        """Decrement HHO and VHO timers alongside HandoverDelayTracker.advance_timers."""
        if self.serial_wake_stacking:
            if ue_associations is None or ap_wakeup_remaining_s is None:
                raise ValueError(
                    "ue_associations and ap_wakeup_remaining_s are required when "
                    "serial_wake_stacking=True."
                )
            waking_ue = np.zeros(self.n_users, dtype=bool)
            lifi_mask = ue_associations >= 0
            if np.any(lifi_mask):
                waking_ue[lifi_mask] = (
                    ap_wakeup_remaining_s[ue_associations[lifi_mask]] > 1e-12
                )
            self.ue_hho_rem_s = np.where(
                waking_ue,
                self.ue_hho_rem_s,
                np.maximum(0.0, self.ue_hho_rem_s - self.dt),
            )
            self.ue_vho_rem_s = np.where(
                waking_ue,
                self.ue_vho_rem_s,
                np.maximum(0.0, self.ue_vho_rem_s - self.dt),
            )
        else:
            self.ue_hho_rem_s = np.maximum(0.0, self.ue_hho_rem_s - self.dt)
            self.ue_vho_rem_s = np.maximum(0.0, self.ue_vho_rem_s - self.dt)

    def summary_pct(self) -> dict[str, float]:
        """Return mutually exclusive outage cause percentages summing to outage_pct."""
        denom = float(max(self.total_ue_ticks, 1))
        scale = 100.0 / denom
        return {
            "outage_hho_pct": self.hho_ticks * scale,
            "outage_vho_pct": self.vho_ticks * scale,
            "outage_wakeup_pct": self.wakeup_ticks * scale,
            "outage_lifi_link_loss_pct": self.lifi_link_loss_ticks * scale,
            "outage_wifi_cap_pct": self.wifi_cap_ticks * scale,
            "outage_lifi_cap_pct": self.lifi_cap_ticks * scale,
        }


# =============================================================================
# SEED PARTITIONING, FREEZE GUARD & STATISTICAL HELPERS
# =============================================================================

def infer_partition(seed_start: int) -> str:
    """Infer seed partition from seed_start when --partition is omitted."""
    if seed_start >= 300:
        return "test"
    if 290 <= seed_start <= 299:
        return "smoke"
    return "dev"


def generate_seeds(n_seeds: int, seed_start: int = 200, partition: str | None = None) -> list[int]:
    """Generate and validate a contiguous seed list starting at seed_start."""
    if n_seeds < 1:
        raise ValueError(f"--seeds must be >= 1, got {n_seeds}")
    seeds = [int(seed_start) + i for i in range(n_seeds)]
    return validate_seeds(seeds, partition=partition)


def generate_default_seeds(n_seeds: int) -> list[int]:
    """Backward-compatible helper generating [200, ..., 200 + n_seeds - 1]."""
    return generate_seeds(n_seeds=n_seeds, seed_start=200, partition="dev")


def validate_seeds(
    seeds: Sequence[int],
    partition: str | None = None,
) -> list[int]:
    """
    Validate that seeds are non-empty, unique, disjoint from forbidden Week 3-5
    sets ({7}, 10..14, 100..189), and consistent with the requested partition:
      - 'dev'   : 200..289
      - 'smoke' : 290..299
      - 'test'  : 300..499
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

    if partition is not None:
        if partition not in {"dev", "smoke", "test"}:
            raise ValueError(f"Unknown partition '{partition}'. Expected dev/smoke/test.")
        if partition == "dev":
            bad = [s for s in seed_list if s not in DEV_SEED_RANGE]
            if bad:
                raise ValueError(
                    f"Partition 'dev' requires seeds in 200..289, got invalid seeds: {bad}"
                )
        elif partition == "smoke":
            bad = [s for s in seed_list if s not in SMOKE_SEED_RANGE]
            if bad:
                raise ValueError(
                    f"Partition 'smoke' requires seeds in 290..299, got invalid seeds: {bad}"
                )
        elif partition == "test":
            bad = [s for s in seed_list if s not in TEST_SEED_RANGE]
            if bad:
                raise ValueError(
                    f"Partition 'test' requires seeds in 300..499, got invalid seeds: {bad}"
                )
    return seed_list


def _normalize_git_status_path(line: str) -> str:
    """Extract normalized forward-slash path from a `git status --porcelain` line."""
    # Porcelain v1 format: XY <path> (or XY <orig> -> <new>)
    raw = line[3:].strip()
    if " -> " in raw:
        raw = raw.split(" -> ", 1)[1].strip()
    if raw.startswith('"') and raw.endswith('"'):
        raw = raw[1:-1]
    return raw.replace("\\", "/")


def check_source_tree_and_freeze_tag(
    repo_dir: Path = ROOT_DIR,
    require_freeze: bool = False,
) -> dict[str, object]:
    """
    Inspect Git state for source-only cleanliness and annotated freeze tag on HEAD.
    Excludes generated output run directories (outputs/week6_final/, outputs/week6_dev/,
    outputs/week6_smoke/, outputs/golden/) so --resume and Phase 4 diagnostics pass,
    while explicitly checking outputs/qtable_week4.npy and all tracked/untracked source files.
    """
    info: dict[str, object] = {
        "git_commit": "unknown",
        "git_tag": "",
        "git_tag_annotated": False,
        "v0_5_week5_locked_ancestor": False,
        "locked_files_clean": False,
        "source_tree_clean": False,
        "dirty_source_paths": [],
    }
    try:
        sha_proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        if sha_proc.returncode == 0:
            info["git_commit"] = sha_proc.stdout.strip()

        anc_proc = subprocess.run(
            ["git", "merge-base", "--is-ancestor", "v0.5-week5-locked", "HEAD"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        info["v0_5_week5_locked_ancestor"] = anc_proc.returncode == 0

        diff_locked = subprocess.run(
            ["git", "diff", "--quiet", "HEAD", "--", *LOCKED_PHYSICS_FILES],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        info["locked_files_clean"] = diff_locked.returncode == 0

        tag_proc = subprocess.run(
            ["git", "describe", "--tags", "--exact-match", "HEAD"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        if tag_proc.returncode == 0:
            tag_name = tag_proc.stdout.strip()
            info["git_tag"] = tag_name
            type_proc = subprocess.run(
                ["git", "cat-file", "-t", tag_name],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            info["git_tag_annotated"] = (
                type_proc.returncode == 0 and type_proc.stdout.strip() == "tag"
            )

        status_proc = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        dirty_paths: list[str] = []
        if status_proc.returncode == 0:
            for line in status_proc.stdout.splitlines():
                if not line.strip():
                    continue
                p = _normalize_git_status_path(line)
                # Exclude generated run folders, NEVER exclude outputs/qtable_week4.npy
                if p != config.QL_QTABLE_PATH and any(
                    p.startswith(pref) or (p + "/") == pref
                    for pref in EXCLUDED_OUTPUT_PREFIXES
                ):
                    continue
                dirty_paths.append(p)
        else:
            dirty_paths.append("<git status failed>")

        info["dirty_source_paths"] = dirty_paths
        info["source_tree_clean"] = (
            len(dirty_paths) == 0 and bool(info["locked_files_clean"])
        )
    except OSError:
        info["dirty_source_paths"] = ["<git unavailable>"]

    if require_freeze:
        errors: list[str] = []
        if not info["locked_files_clean"]:
            errors.append("One or more locked physics/test/Q-table files are modified.")
        if not info["source_tree_clean"]:
            errors.append(
                f"Source tree is dirty outside generated outputs/ folders: {info['dirty_source_paths']}"
            )
        if not info["git_tag"] or not info["git_tag_annotated"]:
            errors.append(
                f"HEAD ({info['git_commit']}) must carry an annotated freeze tag "
                f"(e.g., v0.6.1-code-frozen); found tag='{info['git_tag']}', "
                f"annotated={info['git_tag_annotated']}."
            )
        if errors:
            raise RuntimeError(
                "TEST PARTITION FREEZE GATE BLOCKED EXECUTION (seeds >= 300):\n  - "
                + "\n  - ".join(errors)
            )

    return info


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
# EXPERIMENT MATRIX (5 SUB-SWEEPS, 31 SLOTS / 27 UNIQUE OPERATING POINTS)
# =============================================================================

def build_sweep_matrix() -> dict[str, list[OperatingPoint]]:
    """Build the exact 5-sweep, 31-slot (27-unique-point) Week 6 experiment matrix."""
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
    """Instantiate one of the 9 Week 6 hardened controllers."""
    if name == "Always-On":
        return AlwaysOnBaseline(n_lifi_aps=n_lifi_aps)
    if name == "Always-On (+Prop. Assoc)":
        return AlwaysOnBaseline(
            n_lifi_aps=n_lifi_aps,
            use_proposed_assoc=True,
            name="Always-On (+Prop. Assoc)",
        )
    if name == "Random-Sleep":
        return RandomSleepBaseline(n_lifi_aps=n_lifi_aps, seed=seed + 3000)
    if name == "Blockage-Blind (half-cap)":
        return BlockageBlindTrafficBaseline(
            n_lifi_aps=n_lifi_aps,
            use_reduced_cap=True,
            name="Blockage-Blind (half-cap)",
        )
    if name == "Blockage-Blind (full-cap)":
        return BlockageBlindTrafficBaseline(
            n_lifi_aps=n_lifi_aps,
            use_reduced_cap=False,
            use_proposed_assoc=False,
            name="Blockage-Blind (full-cap)",
        )
    if name == "Blockage-Blind (full-cap, +Prop. Assoc)":
        return BlockageBlindTrafficBaseline(
            n_lifi_aps=n_lifi_aps,
            use_reduced_cap=False,
            use_proposed_assoc=True,
            name="Blockage-Blind (full-cap, +Prop. Assoc)",
        )
    if name == "Greedy-EE":
        return GreedyEEBaseline(
            n_lifi_aps=n_lifi_aps,
            use_proposed_assoc_and_guards=False,
            name="Greedy-EE",
        )
    if name == "Greedy-EE (+Prop. Assoc + Guards)":
        return GreedyEEBaseline(
            n_lifi_aps=n_lifi_aps,
            use_proposed_assoc_and_guards=True,
            name="Greedy-EE (+Prop. Assoc + Guards)",
        )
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
    trans_energy_scale: float = 1.0,
    serial_wake_stacking: bool = False,
) -> dict[str, float | int | str]:
    """
    Execute one end-to-end HLWNet episode with runtime overrides for blockage,
    orientation, speed, density, and optional transition-energy scaling.
    Tracks streaming metrics + mutually exclusive 6-cause outage accounting.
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

    # Common Random Numbers (CRN): identical seeds per (point, seed) across controllers
    mob = MobilityModel(
        num_users=n_ues,
        cfg=cfg,
        mode=point.mobility_mode,
        v_min=point.v_min,
        v_max=point.v_max,
        seed=seed,
    )
    stationary_mode = (point.v_min == 0.0 and point.v_max == 0.0)
    pos_init = mob.pos.copy()

    imp = ImpairmentModel(
        num_users=n_ues,
        cfg=cfg,
        initial_heading=mob.heading,
        enable_tilt=point.enable_tilt,
        enable_blockage=(point.lambda_scale > 0.0),
        seed=seed + 1000,
    )
    pm = PowerModel(n_lifi_aps=n_aps, dt=dt)
    if trans_energy_scale != 1.0:
        pm.trans_energy_mat = pm.trans_energy_mat * float(trans_energy_scale)

    ho = HandoverDelayTracker(
        n_users=n_ues,
        n_lifi_aps=n_aps,
        dt=dt,
        rng=np.random.default_rng(seed + 2000),
        serial_wake_stacking=serial_wake_stacking,
    )
    outage_causes = OutageCauseTracker(
        n_users=n_ues,
        dt=dt,
        sinr_threshold_db=cfg.optical.outage_snr_db,
        min_rate_mbps=config.MIN_USER_RATE_MBPS,
        serial_wake_stacking=serial_wake_stacking,
    )
    metrics = StreamingMetrics(n_users=n_ues, n_lifi_aps=n_aps, dt=dt)

    controller.reset()

    ap_states = np.full(n_aps, SleepTier.FULL_ACTIVE, dtype=int)
    assoc = np.full(n_ues, -2, dtype=int)
    max_checks = 0

    for t in range(steps):
        # 1. Advance 10 ms physics state (with stationary 0 m/s finite fallback)
        if stationary_mode:
            pos = mob.step()
            if (not np.all(np.isfinite(pos))) or (not np.allclose(pos, pos_init, atol=0.0)):
                pos = pos_init.copy()
                mob.pos = pos_init.copy()
        else:
            pos = mob.step()
        ue_norm, b_mask = imp.step(mob.is_paused, mob.heading)

        # 2. Compute optical LoS gain and single-user Wi-Fi baseline rate
        H_los = compute_lifi_los_gain(pos, ue_norm, ap_pos, cfg)
        wifi_single_mbps = compute_wifi_metrics(pos, cfg, num_wifi_users=1)["rate_mbps"]

        prev_ap_states = ap_states.copy()
        prev_assoc = assoc.copy()
        n_hho, n_vho, n_wifi_cap = 0, 0, 0

        # 3. Coarser-timescale AP-sleep & load-balancing control step
        # Note: all sleep controllers receive idealized potential optical channel
        # quality (active_ap_mask=None), even for APs currently in DOZE.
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
                outage_causes.record_handovers(prev_assoc, assoc, ho_tracker=ho)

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

        # 6. Classify outage causes, compute decoupled system power, update counters
        outage_causes.update(
            delivered_rates_mbps=delivered_rates_mbps,
            ue_associations=assoc,
            ap_states=ap_states,
            actual_lifi_sinr_db=actual_lifi["sinr_db"],
            ap_wakeup_remaining_s=ho.ap_wakeup_remaining_s,
        )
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
        outage_causes.advance_timers(
            ue_associations=assoc,
            ap_wakeup_remaining_s=ho.ap_wakeup_remaining_s,
        )
        ho.advance_timers(ue_associations=assoc)

    wall_clock_s = time.perf_counter() - t0
    summary = metrics.summary()
    sim_time_s = float(summary["sim_duration_s"])
    outage_pct = 100.0 * float(summary["outage_probability"])
    cause_pcts = outage_causes.summary_pct()

    # Assert exact outage-cause sum conservation (< 1e-9) on every episode
    cause_sum = sum(cause_pcts.values())
    if abs(cause_sum - outage_pct) >= 1e-9:
        raise AssertionError(
            f"Outage cause conservation violated in ({point.sweep}, {point.setting_label}, "
            f"{controller.name}, seed={seed}): sum={cause_sum:.12f} vs outage_pct={outage_pct:.12f}"
        )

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
        "outage_pct": outage_pct,
        **cause_pcts,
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

        if ctrl_name in GUARDED_CONTROLLERS and int(row["sub_timer_flips"]) != 0:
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
        elif col in ("speed_mps", "duration_s"):
            out[col] = f"{float(val):.8g}"
        else:
            out[col] = f"{float(val):.8f}"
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
    partition: str,
    duration_s: float,
    git_info: dict[str, object],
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

    manifest: dict[str, object] = {
        "schema_version": "week6_hardened_v2",
        "git_commit": git_info["git_commit"],
        "git_tag": git_info["git_tag"],
        "git_tag_annotated": git_info["git_tag_annotated"],
        "v0_5_week5_locked_ancestor": git_info["v0_5_week5_locked_ancestor"],
        "locked_files_clean": git_info["locked_files_clean"],
        "source_tree_clean": git_info["source_tree_clean"],
        "qtable_sha256": _sha256_file(qtable_path),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "partition": partition,
        "controllers": list(CONTROLLERS),
        "seeds": list(seeds),
        "duration_s": float(duration_s),
        "sweeps": existing_sweeps,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# =============================================================================
# SWEEP ORCHESTRATION (WITH BIT-EXACT CROSS-SWEEP PHYSICAL CACHE)
# =============================================================================

def _row_physical_key(row: dict[str, float | int | str]) -> tuple[object, ...]:
    """Canonical physical tuple from a parsed raw CSV row (matches OperatingPoint)."""
    return (
        str(row["lighting_mode"]),
        str(row["blockage_level"]),
        str(row["orientation_mode"]),
        str(row["mobility_mode"]),
        round(float(row["speed_mps"]), 6),
        int(row["n_ues"]),
    )


def _point_csv_key(pt: OperatingPoint) -> tuple[object, ...]:
    return (
        pt.lighting_mode,
        pt.blockage_level,
        pt.orientation_mode,
        pt.mobility_mode,
        round(float(pt.speed_mps), 6),
        int(pt.n_ues),
    )


def run_sweep(
    sweep_name: str,
    points: list[OperatingPoint],
    seeds: list[int],
    duration_s: float,
    workers: int,
    out_dir: Path,
    qtable_path: Path,
    resume: bool = False,
    phys_cache: dict[tuple[tuple[object, ...], int, str], dict[str, float | int | str]] | None = None,
) -> dict[str, object]:
    """Run one full Week 6 sub-sweep with checkpointing, physical-key caching, and assertions."""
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
            if phys_cache is not None:
                phys_cache[(_row_physical_key(row), int(row["seed"]), str(row["controller"]))] = row
    else:
        with raw_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=RAW_COLUMNS)
            writer.writeheader()
            f.flush()

    total_jobs = len(points) * len(seeds)
    pending_jobs: list[tuple[OperatingPoint, int, float, list[str], str]] = []
    cached_rows_to_write: list[dict[str, float | int | str]] = []

    for pt in points:
        pkey = _point_csv_key(pt)
        for seed in seeds:
            missing_ctrls: list[str] = []
            for c in CONTROLLERS:
                if (sweep_name, pt.setting_label, c, seed) in completed_keys:
                    continue
                if phys_cache is not None and (pkey, seed, c) in phys_cache:
                    cloned = dict(phys_cache[(pkey, seed, c)])
                    cloned["sweep"] = sweep_name
                    cloned["setting_label"] = pt.setting_label
                    cached_rows_to_write.append(cloned)
                    completed_keys.add((sweep_name, pt.setting_label, c, seed))
                else:
                    missing_ctrls.append(c)
            if missing_ctrls:
                pending_jobs.append(
                    (pt, seed, duration_s, missing_ctrls, str(qtable_path))
                )

    if cached_rows_to_write:
        if not raw_path.is_file():
            with raw_path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=RAW_COLUMNS).writeheader()
        with raw_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=RAW_COLUMNS)
            for row in cached_rows_to_write:
                writer.writerow(_format_raw_row(row))
            f.flush()

    jobs_skipped = total_jobs - len(pending_jobs)
    executed_episodes = 0
    all_workers_q_invariant = True

    if not pending_jobs:
        note = (
            f"reused {len(cached_rows_to_write)} cached rows"
            if cached_rows_to_write
            else "resumed: 0 new episodes"
        )
        print(
            f"[{sweep_name}] {total_jobs}/{total_jobs} jobs ({note}) | 0.0s elapsed | ETA 0.0s"
        )
    else:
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
                        if phys_cache is not None:
                            phys_cache[
                                (_row_physical_key(row), int(row["seed"]), str(row["controller"]))
                            ] = row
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
                            if phys_cache is not None:
                                phys_cache[
                                    (_row_physical_key(row), int(row["seed"]), str(row["controller"]))
                                ] = row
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
    max_cause_err = 0.0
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
        c_sum = sum(float(row[c]) for c in OUTAGE_CAUSE_COLS)
        err = abs(c_sum - float(row["outage_pct"]))
        if err > max_cause_err:
            max_cause_err = err
    assert max_cause_err < 1e-6, (
        f"Outage-cause CSV conservation error {max_cause_err:.2e} exceeded threshold in {raw_path}"
    )

    summary_rows = aggregate_sweep_raw_to_summary(all_raw_rows, points)
    _write_summary_csv(summary_rows, summary_path)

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

    guarded_sub_flips = [
        int(row["sub_timer_flips"])
        for row in all_raw_rows
        if str(row["controller"]) in GUARDED_CONTROLLERS
    ]
    max_guarded_sub_flips = max(guarded_sub_flips) if guarded_sub_flips else 0
    assert max_guarded_sub_flips == 0, (
        f"Dwell-timer invariant failed in sweep '{sweep_name}': "
        f"max guarded sub_timer_flips = {max_guarded_sub_flips}"
    )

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
        "max_proposed_sub_timer_flips": max_guarded_sub_flips,
        "max_outage_cause_err": round(max_cause_err, 12),
        "qtable_invariant": q_invariant,
        "wall_clock_s": round(sweep_wall_s, 3),
        "executed_episodes": executed_episodes,
        "cached_rows_reused": len(cached_rows_to_write),
    }


# =============================================================================
# CLI ENTRYPOINT
# =============================================================================

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_workers = min(4, max(1, (os.cpu_count() or 2) - 1))
    parser = argparse.ArgumentParser(
        description="Week 6 Hardened Multi-Seed Monte Carlo Experiment Runner (hlwnet_sleep_lb)"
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
        help="Number of seeds starting at --seed-start (default: 15).",
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=200,
        help="First seed index (default: 200; dev=200..289, smoke=290..299, test=300..499).",
    )
    parser.add_argument(
        "--partition",
        choices=["dev", "smoke", "test"],
        default=None,
        help="Seed partition mode (default: inferred from --seed-start; 'test' enforces freeze tag + clean source tree).",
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
        default="outputs/week6_dev",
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

    partition = args.partition or infer_partition(args.seed_start)
    seeds = generate_seeds(
        n_seeds=args.seeds, seed_start=args.seed_start, partition=partition
    )

    # Enforce strict freeze gate for any test partition (or seed >= 300)
    require_freeze = (partition == "test") or any(s >= 300 for s in seeds)
    git_info = check_source_tree_and_freeze_tag(require_freeze=require_freeze)

    qtable_path = ROOT_DIR / config.QL_QTABLE_PATH
    if not qtable_path.is_file():
        raise FileNotFoundError(f"Frozen Week 4 Q-table not found at {qtable_path}")

    matrix = build_sweep_matrix()
    selected_sweeps = SWEEP_NAMES if args.sweep == "all" else [args.sweep]

    # Cross-sweep physical-point cache ensures bit-exact identity across repeated
    # nominal slots (daylight x4, nighttime x2) and avoids redundant simulation work.
    phys_cache: dict[tuple[tuple[object, ...], int, str], dict[str, float | int | str]] = {}
    if args.resume:
        for s_name in SWEEP_NAMES:
            r_path = out_dir / "raw" / f"week6_{s_name}_raw.csv"
            if r_path.is_file():
                for row in _read_raw_csv(r_path):
                    phys_cache[
                        (_row_physical_key(row), int(row["seed"]), str(row["controller"]))
                    ] = row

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
            phys_cache=phys_cache,
        )
        sweep_exec_stats[s_name] = stats
        sweep_manifest_entries[s_name] = {
            "raw_rows": stats["raw_rows"],
            "summary_rows": stats["summary_rows"],
            "nan_count": stats["nan_count"],
            "max_proposed_sub_timer_flips": stats["max_proposed_sub_timer_flips"],
            "max_outage_cause_err": stats["max_outage_cause_err"],
            "qtable_invariant": stats["qtable_invariant"],
            "wall_clock_s": stats["wall_clock_s"],
        }
        _update_manifest(
            out_dir=out_dir,
            qtable_path=qtable_path,
            seeds=seeds,
            partition=partition,
            duration_s=args.duration,
            git_info=git_info,
            sweep_updates={s_name: sweep_manifest_entries[s_name]},
        )

    generated_figs: list[Path] = []
    if args.plot:
        import plot_week6_figures

        generated_figs = plot_week6_figures.generate_all_figures(out_dir)

    return {
        "out_dir": str(out_dir),
        "partition": partition,
        "seeds": seeds,
        "duration_s": float(args.duration),
        "sweeps": sweep_exec_stats,
        "generated_figures": [str(p) for p in generated_figs],
    }


if __name__ == "__main__":
    main()
