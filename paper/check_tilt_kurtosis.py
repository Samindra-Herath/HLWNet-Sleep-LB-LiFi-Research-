"""
paper/check_tilt_kurtosis.py
Stage 1 Audit: Sitting-tilt AR(1) stationary distribution and Fisher excess kurtosis.

Reads locked parameters directly from config.py and verifies the exact implemented
AR(1) update equation in impairments.py:
    c1 = 0.05 ** (dt / Tc)
    c0 = (1.0 - c1) * mean_deg
    sigma_w = sqrt(1.0 - c1**2) * std_deg
    w ~ Laplace(0, sigma_w / sqrt(2))
    theta[n] = clip(c0 + c1 * theta[n-1] + w, 0.0, 89.0)

Writes verification metrics to stdout (redirected/captured to paper/kurtosis_log.txt).
"""

from __future__ import annotations

import inspect
from pathlib import Path
import sys
import numpy as np
from scipy.stats import kurtosis as scipy_kurtosis

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
import impairments


def main() -> None:
    cfg = config.SimConfig()
    dt = float(cfg.dt_s)
    ori = cfg.orientation
    mean_deg = float(ori.sit_mean_deg)
    std_deg = float(ori.sit_std_deg)
    tc = float(ori.sit_coherence_s)

    # Verify impairments.py source contains exact AR(1) Laplace innovation scaling
    src = inspect.getsource(impairments.ImpairmentModel.step)
    assert "c1 = 0.05 ** (dt / tc)" in src, "Unexpected c1 formula in impairments.py"
    assert "sigma_w / np.sqrt(2.0)" in src, "Unexpected Laplace scale in impairments.py"
    assert "np.clip(c0 + c1 * self.theta_deg[u] + w, 0.0, 89.0)" in src, (
        "Unexpected clipping update in impairments.py"
    )

    c1 = 0.05 ** (dt / tc)
    c0 = (1.0 - c1) * mean_deg
    sigma_w = float(np.sqrt(max(1.0 - c1 ** 2, 0.0)) * std_deg)
    laplace_scale_b = sigma_w / float(np.sqrt(2.0))

    # Analytical excess kurtosis for AR(1) with i.i.d. Laplace innovations (kappa_w = 3):
    # kappa_theta = kappa_w * (1 - c1^2)^2 / (1 - c1^4)
    kurt_analytical = 3.0 * ((1.0 - c1 ** 2) ** 2) / (1.0 - c1 ** 4)

    # Monte Carlo simulation: N = 500,000 samples after burn-in = 10,000, seed = 42
    n_samples = 500_000
    burn_in = 10_000
    rng = np.random.default_rng(42)
    innov = rng.laplace(0.0, laplace_scale_b, size=n_samples + burn_in)

    # Both clipped (exact impairments.py behavior) and unclipped (exact analytical reference)
    theta_clipped = np.empty(n_samples + burn_in, dtype=float)
    theta_unclipped = np.empty(n_samples + burn_in, dtype=float)
    x_c = mean_deg
    x_u = mean_deg
    for i in range(n_samples + burn_in):
        x_c = float(np.clip(c0 + c1 * x_c + innov[i], 0.0, 89.0))
        x_u = c0 + c1 * x_u + float(innov[i])
        theta_clipped[i] = x_c
        theta_unclipped[i] = x_u

    samp_c = theta_clipped[burn_in:]
    samp_u = theta_unclipped[burn_in:]

    sim_mean_c = float(np.mean(samp_c))
    sim_std_c = float(np.std(samp_c, ddof=1))
    sim_kurt_c = float(scipy_kurtosis(samp_c, fisher=True, bias=False))
    clip_frac = float(np.mean((samp_c <= 0.0) | (samp_c >= 89.0)))

    sim_mean_u = float(np.mean(samp_u))
    sim_std_u = float(np.std(samp_u, ddof=1))
    sim_kurt_u = float(scipy_kurtosis(samp_u, fisher=True, bias=False))

    lines = [
        "=== Stage 1 Sitting-Tilt AR(1) Excess Kurtosis Audit ===",
        f"Config source      : config.py (SimConfig.orientation, dt_s={dt:.3f} s)",
        f"Code source        : impairments.py (ImpairmentModel.step verified exact)",
        f"Parameters         : mean={mean_deg:.2f} deg, std={std_deg:.2f} deg, Tc={tc:.3f} s",
        f"AR(1) coeffs       : c1={c1:.6f}, c0={c0:.6f} deg, sigma_w={sigma_w:.6f} deg, b_innov={laplace_scale_b:.6f} deg",
        f"Pure Laplace scale : b_marg=std/sqrt(2)={std_deg / np.sqrt(2.0):.4f} deg (excess kurtosis = 3.0000)",
        f"Gaussian reference : excess kurtosis = 0.0000",
        f"Analytical AR(1)   : excess kurtosis = {kurt_analytical:.6f} (3*(1-c1^2)^2/(1-c1^4))",
        f"Simulation setup   : N={n_samples}, burn_in={burn_in}, default_rng(42)",
        f"Simulated (clipped): mean={sim_mean_c:.4f} deg, std={sim_std_c:.4f} deg, "
        f"Fisher excess kurtosis={sim_kurt_c:.6f}, clip_frac={clip_frac:.6e}",
        f"Simulated (unclip) : mean={sim_mean_u:.4f} deg, std={sim_std_u:.4f} deg, "
        f"Fisher excess kurtosis={sim_kurt_u:.6f}",
    ]

    # Spec tolerances
    assert 0.922 <= c1 <= 0.924, f"c1 out of range: {c1}"
    assert 41.0 <= sim_mean_c <= 41.8, f"Stationary mean out of range: {sim_mean_c}"
    assert 7.4 <= sim_std_c <= 8.0, f"Stationary std out of range: {sim_std_c}"
    assert 0.238 <= kurt_analytical <= 0.243, (
        f"Analytical kurtosis out of range: {kurt_analytical}"
    )

    lines.append("ALL ASSERTIONS PASSED (c1, stationary mean/std, analytical excess kurtosis).")
    report = "\n".join(lines) + "\n"
    out_log = Path(__file__).resolve().parent / "kurtosis_log.txt"
    out_log.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
