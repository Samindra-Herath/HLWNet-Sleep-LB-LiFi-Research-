"""
tests/test_week6_runner.py
Fast automated pytest suite (< 20 s) validating the Week 6 experiment runner:
  1. test_seed_partition_guard
  2. test_student_t_ci95_math
  3. test_smoke_lighting_and_qtable_invariance
  4. test_resume_skips_completed_jobs
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import scipy.stats

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
import run_experiments


def test_seed_partition_guard() -> None:
    """Validate unseen Week 6 seed partition against forbidden sets, duplicates, and partition ranges."""
    assert run_experiments.validate_seeds([200, 214]) == [200, 214]
    assert run_experiments.validate_seeds([200, 214], partition="dev") == [200, 214]
    assert run_experiments.validate_seeds([299], partition="smoke") == [299]
    assert run_experiments.validate_seeds([300, 314], partition="test") == [300, 314]

    for bad_seeds in ([7], [10], [14], [100], [189], [200, 200]):
        with pytest.raises(ValueError):
            run_experiments.validate_seeds(bad_seeds)

    # Cross-partition range violations must raise ValueError
    with pytest.raises(ValueError):
        run_experiments.validate_seeds([299], partition="dev")
    with pytest.raises(ValueError):
        run_experiments.validate_seeds([300], partition="dev")
    with pytest.raises(ValueError):
        run_experiments.validate_seeds([200], partition="smoke")
    with pytest.raises(ValueError):
        run_experiments.validate_seeds([299], partition="test")


def test_student_t_ci95_math() -> None:
    """Verify Student-t 95% CI helper handles zero-variance/singleton inputs and matches SciPy."""
    # Zero-variance constant array -> hw == 0.0, no NaN
    mean0, std0, hw0, lo0, hi0 = run_experiments.mean_std_ci95(np.array([0.0, 0.0, 0.0]))
    assert mean0 == 0.0 and std0 == 0.0 and hw0 == 0.0 and lo0 == 0.0 and hi0 == 0.0
    assert all(np.isfinite([mean0, std0, hw0, lo0, hi0]))

    # Singleton array -> hw == 0.0, no NaN
    mean1, std1, hw1, lo1, hi1 = run_experiments.mean_std_ci95(np.array([5.0]))
    assert mean1 == 5.0 and std1 == 0.0 and hw1 == 0.0 and lo1 == 5.0 and hi1 == 5.0
    assert all(np.isfinite([mean1, std1, hw1, lo1, hi1]))

    # Non-constant array -> exact match with scipy.stats.t.interval within 1e-9
    x = np.array([12.4, 13.1, 11.8, 14.0, 12.9, 13.6, 12.2], dtype=float)
    mean, std, hw, lo, hi = run_experiments.mean_std_ci95(x)
    sem = float(np.std(x, ddof=1) / np.sqrt(len(x)))
    ref_lo, ref_hi = scipy.stats.t.interval(0.95, df=len(x) - 1, loc=float(np.mean(x)), scale=sem)

    assert abs(mean - float(np.mean(x))) < 1e-12
    assert abs(std - float(np.std(x, ddof=1))) < 1e-12
    assert abs(lo - float(ref_lo)) < 1e-9
    assert abs(hi - float(ref_hi)) < 1e-9
    assert abs(hw - (float(ref_hi) - mean)) < 1e-9


@pytest.fixture(scope="module")
def smoke_lighting_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Run the 1-seed, 2.0 s lighting sweep once into a shared temporary directory."""
    qtable_path = ROOT_DIR / config.QL_QTABLE_PATH
    assert qtable_path.is_file(), f"Missing frozen Q-table at {qtable_path}"
    q_disk_before = np.load(qtable_path).copy()

    out_dir = tmp_path_factory.mktemp("week6_smoke")
    base_argv = [
        "--sweep", "lighting",
        "--seeds", "1",
        "--seed-start", "299",
        "--partition", "smoke",
        "--duration", "2.0",
        "--workers", "1",
        "--out-dir", str(out_dir),
    ]
    result = run_experiments.main(base_argv)
    return {
        "qtable_path": qtable_path,
        "q_disk_before": q_disk_before,
        "out_dir": out_dir,
        "base_argv": base_argv,
        "result": result,
    }


def test_smoke_lighting_and_qtable_invariance(smoke_lighting_run: dict[str, object]) -> None:
    """Verify lighting smoke sweep (1 seed, 2 s, 1 worker) CSVs, invariants, and Q-table."""
    qtable_path = smoke_lighting_run["qtable_path"]
    q_disk_before = smoke_lighting_run["q_disk_before"]
    out_dir = smoke_lighting_run["out_dir"]
    result = smoke_lighting_run["result"]
    assert isinstance(qtable_path, Path)
    assert isinstance(out_dir, Path)
    assert isinstance(result, dict)

    expected_rows = 3 * len(run_experiments.CONTROLLERS)  # 3 lighting x 10 controllers = 30
    assert expected_rows == 30
    assert result["sweeps"]["lighting"]["executed_episodes"] == expected_rows

    raw_path = out_dir / "raw" / "week6_lighting_raw.csv"
    summary_path = out_dir / "summary" / "week6_lighting_summary.csv"
    manifest_path = out_dir / "week6_run_manifest.json"
    assert raw_path.is_file()
    assert summary_path.is_file()
    assert manifest_path.is_file()

    # Check raw CSV: 27 rows (3 lighting modes x 9 controllers), 0 NaNs, sub_timer_flips == 0
    with raw_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == run_experiments.RAW_COLUMNS
        raw_rows = list(reader)

    assert len(raw_rows) == expected_rows
    for row in raw_rows:
        for col in ["speed_mps", "duration_s"] + run_experiments.NUMERIC_METRICS:
            val = float(row[col])
            assert np.isfinite(val), f"Non-finite value in raw CSV column {col}: {val}"
        if row["controller"] in run_experiments.GUARDED_CONTROLLERS:
            assert int(round(float(row["sub_timer_flips"]))) == 0
        cause_sum = sum(float(row[c]) for c in run_experiments.OUTAGE_CAUSE_COLS)
        assert abs(cause_sum - float(row["outage_pct"])) < 1e-6

    # Check summary CSV: 27 rows, 0 NaNs
    with summary_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == run_experiments.SUMMARY_COLUMNS
        summary_rows = list(reader)

    assert len(summary_rows) == expected_rows
    for row in summary_rows:
        assert int(row["n_seeds"]) == 1
        for m in run_experiments.NUMERIC_METRICS:
            for suf in ("mean", "std", "ci95_hw", "ci95_low", "ci95_high"):
                val = float(row[f"{m}_{suf}"])
                assert np.isfinite(val), f"Non-finite value in summary CSV column {m}_{suf}: {val}"

    # Verify manifest and bit-exact Q-table invariance on disk
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["sweeps"]["lighting"]["raw_rows"] == expected_rows
    assert manifest["sweeps"]["lighting"]["summary_rows"] == expected_rows
    assert manifest["sweeps"]["lighting"]["nan_count"] == 0
    assert manifest["sweeps"]["lighting"]["max_proposed_sub_timer_flips"] == 0
    assert manifest["sweeps"]["lighting"]["qtable_invariant"] is True
    assert np.array_equal(q_disk_before, np.load(qtable_path))


def test_resume_skips_completed_jobs(
    smoke_lighting_run: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-running the same lighting command with --resume executes 0 new episodes and keeps 18 rows."""
    out_dir = smoke_lighting_run["out_dir"]
    base_argv = smoke_lighting_run["base_argv"]
    assert isinstance(out_dir, Path)
    assert isinstance(base_argv, list)

    raw_path = out_dir / "raw" / "week6_lighting_raw.csv"
    raw_bytes_before = raw_path.read_bytes()

    # Guard: fail immediately if any new simulation episode attempts to run on resume
    def _forbid_episode(*args, **kwargs):
        raise AssertionError("run_week6_episode must not execute when all jobs are already complete!")

    monkeypatch.setattr(run_experiments, "run_week6_episode", _forbid_episode)

    second = run_experiments.main(base_argv + ["--resume"])
    assert second["sweeps"]["lighting"]["executed_episodes"] == 0
    assert raw_path.read_bytes() == raw_bytes_before

    with raw_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 30
