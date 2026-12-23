# hlwnet_sleep_lb/channel.py
import numpy as np
from config import SimConfig


def ue_normal_from_angles(theta_rad: np.ndarray, omega_rad: np.ndarray) -> np.ndarray:
    """
    Convert polar tilt angle (theta) and azimuth angle (omega) to 3D unit normal vectors.
    theta = 0 -> straight upward [0, 0, 1].
    Returns array of shape (..., 3).
    """
    sin_t = np.sin(theta_rad)
    nx = sin_t * np.cos(omega_rad)
    ny = sin_t * np.sin(omega_rad)
    nz = np.cos(theta_rad)
    return np.stack([nx, ny, nz], axis=-1)


def compute_lifi_los_gain(
    ue_pos: np.ndarray,
    ue_normal: np.ndarray,
    ap_pos: np.ndarray,
    cfg: SimConfig,
) -> np.ndarray:
    """
    Compute Lambertian LoS optical DC channel gain H_LoS(i, u).

    Parameters
    ----------
    ue_pos : (U, 3) array of UE coordinates (x, y, z).
    ue_normal : (U, 3) array of unit UE normal vectors.
    ap_pos : (N, 3) array of LiFi AP coordinates.
    cfg : SimConfig instance.

    Returns
    -------
    H_los : (N, U) array of optical channel gains.
    """
    opt = cfg.optical
    m = opt.lambertian_order
    psi_c_rad = np.deg2rad(opt.fov_half_deg)
    cos_psi_c = np.cos(psi_c_rad)

    # Vector from AP i to UE u: shape (N, U, 3)
    diff = ue_pos[None, :, :] - ap_pos[:, None, :]
    d = np.linalg.norm(diff, axis=-1)
    d_safe = np.maximum(d, 1e-6)

    # AP normal points straight down [0, 0, -1]
    cos_phi = (ap_pos[:, None, 2] - ue_pos[None, :, 2]) / d_safe

    # Vector from UE u to AP i is (-diff); incidence angle against ue_normal
    cos_psi = np.einsum("nuk,uk->nu", -diff, ue_normal) / d_safe

    # Valid link iff UE is below AP and within receiver FOV (0 <= psi <= Psi_c)
    in_fov = (cos_phi > 0.0) & (cos_psi >= cos_psi_c)

    geom_factor = ((m + 1.0) * opt.pd_area_m2) / (2.0 * np.pi * (d_safe ** 2))
    H_raw = (
        geom_factor
        * (np.maximum(cos_phi, 0.0) ** m)
        * opt.optical_filter_gain
        * opt.concentrator_gain
        * np.maximum(cos_psi, 0.0)
    )
    return np.where(in_fov, H_raw, 0.0)


def compute_lifi_metrics(
    H_los: np.ndarray,
    cfg: SimConfig,
    blockage_mask: np.ndarray | None = None,
    active_ap_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """
    Compute LiFi SNR (noise-only), SINR (with FR=4 co-channel interference),
    and VLC data rate using R = B * log2(1 + (e / 2pi) * SINR).

    Parameters
    ----------
    H_los : (N, U) channel gain matrix.
    blockage_mask : (N, U) binary {0, 1} unblocked indicator b_{i,u}. Defaults to all 1s.
    active_ap_mask : (N,) binary {0, 1} AP communication-active mask. Defaults to all 1s.
    """
    opt = cfg.optical
    n_aps, n_ues = H_los.shape

    b_mask = np.ones((n_aps, n_ues), dtype=float) if blockage_mask is None else blockage_mask
    a_mask = np.ones((n_aps, 1), dtype=float) if active_ap_mask is None else active_ap_mask[:, None]

    p_eff = opt.tx_optical_power_w / opt.eta_dco if opt.apply_dco_eta else opt.tx_optical_power_w
    rx_current = opt.pd_responsivity * p_eff * H_los * b_mask * a_mask
    rx_elec_power = rx_current ** 2

    noise_power = opt.noise_psd * opt.bandwidth_hz
    snr_lin = rx_elec_power / noise_power

    # Co-channel interference from other active LiFi APs on the same FR=4 sub-band
    subbands = cfg.room.lifi_fr4_subbands()
    same_band = (subbands[:, None] == subbands[None, :]) & (~np.eye(n_aps, dtype=bool))
    interference_power = same_band.astype(float) @ rx_elec_power

    sinr_lin = rx_elec_power / (noise_power + interference_power)

    eps = 1e-30
    snr_db = 10.0 * np.log10(np.maximum(snr_lin, eps))
    sinr_db = 10.0 * np.log10(np.maximum(sinr_lin, eps))

    # Palitharathna (2024) Eq. 4 VLC lower-bound capacity (Mbps)
    rate_mbps = (opt.bandwidth_hz * np.log2(1.0 + (np.e / (2.0 * np.pi)) * sinr_lin)) / 1e6

    return {
        "snr_lin": snr_lin,
        "sinr_lin": sinr_lin,
        "snr_db": snr_db,
        "sinr_db": sinr_db,
        "rate_mbps": rate_mbps,
    }


def compute_wifi_metrics(
    ue_pos: np.ndarray,
    cfg: SimConfig,
    num_wifi_users: int = 1,
) -> dict[str, np.ndarray]:
    """
    Compute indoor Wi-Fi SNR and shared-airtime per-user throughput (Mbps).
    """
    wf = cfg.wifi
    wifi_pos = cfg.room.wifi_ap_position()

    d = np.linalg.norm(ue_pos - wifi_pos[None, :], axis=-1)
    d_safe = np.maximum(d, 1.0)

    # Free-space reference path loss at d0 = 1 m
    c = 3e8
    pl_d0_db = 20.0 * np.log10(4.0 * np.pi * wf.carrier_freq_hz / c)
    pl_db = pl_d0_db + 10.0 * wf.path_loss_exponent * np.log10(d_safe)

    rx_power_dbm = wf.tx_power_dbm - pl_db
    noise_dbm = wf.noise_psd_dbm_hz + 10.0 * np.log10(wf.bandwidth_hz) + wf.noise_figure_db

    snr_db = rx_power_dbm - noise_dbm
    snr_lin = 10.0 ** (snr_db / 10.0)

    # Realistic 20 MHz indoor Wi-Fi AP aggregate MAC cap (~120 Mbps shared)
    phy_rate_mbps = (wf.bandwidth_hz * np.log2(1.0 + snr_lin)) / 1e6
    agg_wifi_cap_mbps = np.minimum(wf.mac_efficiency * phy_rate_mbps, 120.0)
    eff_rate_mbps = agg_wifi_cap_mbps / max(num_wifi_users, 1)

    return {
        "snr_db": snr_db,
        "snr_lin": snr_lin,
        "rate_mbps": eff_rate_mbps,
    }