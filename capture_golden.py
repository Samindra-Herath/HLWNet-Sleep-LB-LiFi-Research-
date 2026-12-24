"""
capture_golden.py
Phase 0 of Week 6 Pre-Manuscript Hardening:
Captures an exact pre-refactor golden snapshot (`outputs/golden/pre_refactor.json`)
against the unmodified v0.6-week6-results codebase before refactoring algorithms.py.

Recorded per (case, controller):
  - Full StreamingMetrics.summary() dictionary (exact IEEE-754 floats)
  - Controller internal counters (sub_timer_flips, ridethrough, wifi_cap, dwell_suppressed, max_checks)
  - Exact SHA-256 of concatenated <i8 per-control-step `ap_states` array
  - Exact SHA-256 of concatenated <i8 per-control-step `ue_associations` array
  - SHA-256 of outputs/qtable_week4.npy and current git HEAD SHA
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from config import SimConfig
from channel import compute_lifi_los_gain, compute_lifi_metrics, compute_wifi_metrics
from mobility import MobilityModel
from impairments import ImpairmentModel
from power_model import HandoverDelayTracker, PowerModel, SleepTier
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

GOLDEN_CONTROLLERS: list[str] = [
    "Always-On",
    "Random-Sleep",
    "Blockage-Blind",
    "Greedy-EE",
    "Proposed-Hyst",
    "Proposed-QL",
]


@dataclass(frozen=True)
class GoldenCase:
    case_id: str
    lighting_mode: str
    blockage_level: str
    orientation_mode: str
    mobility_mode: str
    speed_mps: float
    n_ues: int
    duration_s: float
    seed: int
    ctrl_seed: int
    lambda_scale: float = 1.0
    dur_scale: float = 1.0
    enable_tilt: bool = True
    v_min: float = 0.5
    v_max: float = 2.5


def build_golden_cases() -> list[GoldenCase]:
    """Build the exact Phase 0 golden case matrix (seed 7 x 3 modes + seeds 200-202 x 5 stress pts)."""
    cases: list[GoldenCase] = []

    # 1. Seed 7 (60 s, 10 UEs, varying_pause, all 3 lighting modes, ctrl_seed=42 matches Week 4/5)
    for mode in ("daylight", "partial_dimming", "nighttime"):
        cases.append(
            GoldenCase(
                case_id=f"seed7_{mode}",
                lighting_mode=mode,
                blockage_level="nominal",
                orientation_mode="soltani_tilt",
                mobility_mode="varying_pause",
                speed_mps=1.5,
                n_ues=10,
                duration_s=60.0,
                seed=7,
                ctrl_seed=42,
            )
        )

    # 2. Dev seeds 200-202 (30 s, 5 stress points, ctrl_seed=seed+3000 matches run_experiments.py)
    stress_specs = [
        ("daylight_nom", "daylight", "nominal", "soltani_tilt", "varying_pause", 1.5, 10, 1.0, 1.0, True, 0.5, 2.5),
        ("blockage_severe", "daylight", "severe", "soltani_tilt", "varying_pause", 1.5, 10, 3.0, 1.5, True, 0.5, 2.5),
        ("fixed_5.0mps", "daylight", "nominal", "fixed_upward", "constant", 5.0, 10, 1.0, 1.0, False, 5.0, 5.0),
        ("tilt_5.0mps", "daylight", "nominal", "soltani_tilt", "constant", 5.0, 10, 1.0, 1.0, True, 5.0, 5.0),
        ("density_day_30ue", "daylight", "nominal", "soltani_tilt", "varying_pause", 1.5, 30, 1.0, 1.0, True, 0.5, 2.5),
    ]
    for seed in (200, 201, 202):
        for (
            label,
            l_mode,
            blk_lvl,
            orient,
            m_mode,
            spd,
            n_ues,
            lam_s,
            dur_s,
            tilt,
            vmin,
            vmax,
        ) in stress_specs:
            cases.append(
                GoldenCase(
                    case_id=f"s{seed}_{label}",
                    lighting_mode=l_mode,
                    blockage_level=blk_lvl,
                    orientation_mode=orient,
                    mobility_mode=m_mode,
                    speed_mps=spd,
                    n_ues=n_ues,
                    duration_s=30.0,
                    seed=seed,
                    ctrl_seed=seed + 3000,
                    lambda_scale=lam_s,
                    dur_scale=dur_s,
                    enable_tilt=tilt,
                    v_min=vmin,
                    v_max=vmax,
                )
            )

    return cases


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_legacy_controller(
    name: str,
    n_lifi_aps: int,
    ctrl_seed: int,
    qtable_path: str,
) -> BaseSleepLBController:
    if name == "Always-On":
        return AlwaysOnBaseline(n_lifi_aps=n_lifi_aps)
    if name == "Random-Sleep":
        return RandomSleepBaseline(n_lifi_aps=n_lifi_aps, seed=ctrl_seed)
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
            seed=ctrl_seed,
        )
    raise ValueError(f"Unknown controller: {name}")


def run_golden_episode(
    controller: BaseSleepLBController,
    case: GoldenCase,
    control_interval_s: float | None = None,
) -> dict[str, Any]:
    """
    Execute one episode and record summary metrics, counters, and exact SHA-256
    trajectory hashes of per-control-step ap_states and ue_associations.
    """
    base = SimConfig()
    blk = replace(
        base.blockage,
        lambda_b=base.blockage.lambda_b * case.lambda_scale,
        mean_blockage_dur_s=base.blockage.mean_blockage_dur_s * case.dur_scale,
    )
    cfg = replace(base, blockage=blk)

    ap_pos = cfg.room.lifi_ap_positions()
    n_aps = ap_pos.shape[0]
    n_ues = case.n_ues
    dt = cfg.dt_s
    steps = int(round(case.duration_s / dt))

    t_ctrl = (
        config.CONTROL_INTERVAL_S
        if control_interval_s is None
        else control_interval_s
    )
    ctrl_every = max(1, int(round(t_ctrl / dt)))

    mob = MobilityModel(
        num_users=n_ues,
        cfg=cfg,
        mode=case.mobility_mode,
        v_min=case.v_min,
        v_max=case.v_max,
        seed=case.seed,
    )
    imp = ImpairmentModel(
        num_users=n_ues,
        cfg=cfg,
        initial_heading=mob.heading,
        enable_tilt=case.enable_tilt,
        enable_blockage=(case.lambda_scale > 0.0),
        seed=case.seed + 1000,
    )
    pm = PowerModel(n_lifi_aps=n_aps, dt=dt)
    ho = HandoverDelayTracker(
        n_users=n_ues,
        n_lifi_aps=n_aps,
        dt=dt,
        rng=np.random.default_rng(case.seed + 2000),
    )
    metrics = StreamingMetrics(n_users=n_ues, n_lifi_aps=n_aps, dt=dt)

    controller.reset()

    ap_states = np.full(n_aps, SleepTier.FULL_ACTIVE, dtype=int)
    assoc = np.full(n_ues, -2, dtype=int)
    max_checks = 0
    n_ctrl_steps = 0

    h_ap_states = hashlib.sha256()
    h_assoc = hashlib.sha256()

    for t in range(steps):
        pos = mob.step()
        ue_norm, b_mask = imp.step(mob.is_paused, mob.heading)

        H_los = compute_lifi_los_gain(pos, ue_norm, ap_pos, cfg)
        wifi_single_mbps = compute_wifi_metrics(pos, cfg, num_wifi_users=1)["rate_mbps"]

        prev_ap_states = ap_states.copy()
        prev_assoc = assoc.copy()
        n_hho, n_vho, n_wifi_cap = 0, 0, 0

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
                lighting_mode=case.lighting_mode,
                power_model=pm,
            )
            ap_states = decision.ap_states
            assoc = decision.ue_associations
            n_wifi_cap = decision.wifi_cap_enforced
            if decision.checks_performed > max_checks:
                max_checks = int(decision.checks_performed)

            # Hash exact little-endian int64 trajectory arrays on every control step
            h_ap_states.update(np.asarray(ap_states, dtype="<i8").tobytes())
            h_assoc.update(np.asarray(assoc, dtype="<i8").tobytes())
            n_ctrl_steps += 1

            if t == 0:
                prev_ap_states = ap_states.copy()
                prev_assoc = assoc.copy()
            else:
                ho.apply_ap_transitions(prev_ap_states, ap_states)
                n_hho, n_vho = ho.apply_ue_handovers(prev_assoc, assoc)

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

        interrupted = ho.get_interrupted_mask(assoc)
        delivered_rates_mbps = np.where(interrupted, 0.0, nominal_rates_mbps)

        p_step = pm.compute_step_power(
            ap_states=ap_states,
            prev_ap_states=prev_ap_states,
            lighting_mode=case.lighting_mode,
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

    summary = {k: float(v) for k, v in metrics.summary().items()}
    for k, v in summary.items():
        if not np.isfinite(v):
            raise RuntimeError(
                f"Non-finite summary value in {case.case_id}/{controller.name}: {k}={v}"
            )

    counters = {
        "sub_timer_flips_count": int(getattr(controller, "sub_timer_flips_count", 0)),
        "blockage_ridethrough_count": int(getattr(controller, "blockage_ridethrough_count", 0)),
        "wifi_cap_enforced_count": int(getattr(controller, "wifi_cap_enforced_count", 0)),
        "dwell_suppressed_sleep_count": int(getattr(controller, "dwell_suppressed_sleep_count", 0)),
        "dwell_suppressed_wake_count": int(getattr(controller, "dwell_suppressed_wake_count", 0)),
        "max_checks_per_ctrl": int(max_checks),
    }

    return {
        "summary": summary,
        "counters": counters,
        "n_ctrl_steps": int(n_ctrl_steps),
        "ap_states_sha256": h_ap_states.hexdigest(),
        "ue_associations_sha256": h_assoc.hexdigest(),
    }


def _run_case_worker(args: tuple[GoldenCase, str]) -> tuple[str, dict[str, Any]]:
    case, qtable_path = args
    n_aps = SimConfig().room.num_lifi_aps
    results: dict[str, Any] = {}
    for ctrl_name in GOLDEN_CONTROLLERS:
        ctrl = _make_legacy_controller(
            name=ctrl_name,
            n_lifi_aps=n_aps,
            ctrl_seed=case.ctrl_seed,
            qtable_path=qtable_path,
        )
        q_before = (
            ctrl.q_table.copy()
            if isinstance(ctrl, TabularQLearningSleepLBController)
            else None
        )
        results[ctrl_name] = run_golden_episode(controller=ctrl, case=case)
        if q_before is not None and not np.array_equal(q_before, ctrl.q_table):
            raise RuntimeError(f"Q-table mutated during golden capture on {case.case_id}")
    return case.case_id, results


def _git_output(args: list[str]) -> str:
    try:
        res = subprocess.run(
            ["git"] + args,
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Capture pre-refactor golden snapshot (Phase 0)."
    )
    parser.add_argument(
        "--out",
        type=str,
        default="outputs/golden/pre_refactor.json",
        help="Output path for the golden snapshot JSON.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, max(1, (os.cpu_count() or 2) - 1)),
        help="Parallel worker count.",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Inspect an existing golden snapshot JSON without re-running episodes.",
    )
    args = parser.parse_args()

    out_path = ROOT_DIR / args.out
    if args.inspect:
        with out_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        ordered_cases = payload["cases"]
        n_nonfinite = sum(
            1
            for c in ordered_cases.values()
            for r in c["controllers"].values()
            for v in r["summary"].values()
            if not np.isfinite(float(v))
        )
        print(
            f"Loaded {out_path} | commit={payload['git_short']} tag={payload['git_tag']} "
            f"| cases={len(ordered_cases)} | non_finite={n_nonfinite}"
        )
        print(f"Q-table SHA-256: {payload['qtable_sha256']}")
    else:
        qtable_path = ROOT_DIR / config.QL_QTABLE_PATH
        if not qtable_path.exists():
            raise FileNotFoundError(f"Missing locked Q-table: {qtable_path}")
        q_sha_before = _sha256_file(qtable_path)

        cases = build_golden_cases()
        t0 = time.perf_counter()
        print(f"Capturing golden snapshot for {len(cases)} cases x {len(GOLDEN_CONTROLLERS)} controllers ({len(cases) * len(GOLDEN_CONTROLLERS)} episodes) with {args.workers} workers...")

        case_results: dict[str, dict[str, Any]] = {}
        if args.workers <= 1:
            for idx, c in enumerate(cases, start=1):
                cid, res = _run_case_worker((c, str(qtable_path)))
                case_results[cid] = res
                print(f"  [{idx}/{len(cases)}] {cid} done ({time.perf_counter() - t0:.1f}s)")
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = {
                    ex.submit(_run_case_worker, (c, str(qtable_path))): c
                    for c in cases
                }
                done = 0
                for fut in as_completed(futs):
                    cid, res = fut.result()
                    case_results[cid] = res
                    done += 1
                    print(f"  [{done}/{len(cases)}] {cid} done ({time.perf_counter() - t0:.1f}s)")

        q_sha_after = _sha256_file(qtable_path)
        if q_sha_after != q_sha_before:
            raise RuntimeError("qtable_week4.npy changed during golden capture!")

        # Preserve deterministic case ordering
        ordered_cases = {}
        for c in cases:
            ordered_cases[c.case_id] = {
                "spec": asdict(c),
                "controllers": case_results[c.case_id],
            }

        payload = {
            "schema_version": "week6_golden_v1",
            "git_commit": _git_output(["rev-parse", "HEAD"]),
            "git_short": _git_output(["rev-parse", "--short", "HEAD"]),
            "git_tag": _git_output(["describe", "--tags", "--exact-match", "HEAD"]),
            "qtable_path": config.QL_QTABLE_PATH,
            "qtable_sha256": q_sha_after,
            "controllers": GOLDEN_CONTROLLERS,
            "cases": ordered_cases,
        }

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        elapsed = time.perf_counter() - t0
        print(f"\nSaved golden snapshot to {out_path} in {elapsed:.1f}s")
        print(f"Q-table SHA-256: {q_sha_after}")

    # Print seed-7 summary table for Gate 0 -> 1 inspection
    print("\n=== SEED 7 (60 s, 10 UEs, varying_pause) GOLDEN REFERENCE ===")
    print(f"{'Mode':<16} | {'Controller':<15} | {'EE (Mb/J)':>9} | {'Avg Mbps':>8} | {'Out%':>6} | {'Flips/m':>8} | {'HO/s':>6} | {'SubFlip':>7}")
    print("-" * 92)
    for mode in ("daylight", "partial_dimming", "nighttime"):
        cid = f"seed7_{mode}"
        for cname in GOLDEN_CONTROLLERS:
            rec = ordered_cases[cid]["controllers"][cname]
            s = rec["summary"]
            cnt = rec["counters"]
            print(
                f"{mode:<16} | {cname:<15} | "
                f"{s['energy_efficiency_mbits_per_joule']:>9.3f} | "
                f"{s['avg_user_throughput_mbps']:>8.2f} | "
                f"{100.0 * s['outage_probability']:>6.2f} | "
                f"{s['sleep_flip_rate_per_min']:>8.1f} | "
                f"{s['handover_rate_per_s']:>6.2f} | "
                f"{cnt['sub_timer_flips_count']:>7d}"
            )


if __name__ == "__main__":
    main()
