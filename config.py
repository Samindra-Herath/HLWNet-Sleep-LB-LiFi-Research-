# hlwnet_sleep_lb/config.py
from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class RoomConfig:
    grid_rows: int = 4
    grid_cols: int = 4
    ap_spacing_m: float = 2.5          # 4x4 grid -> 10m x 10m room
    ceiling_height_m: float = 3.0      # h_z
    ue_height_sit_m: float = 0.8       # h_r (sitting)
    ue_height_walk_m: float = 1.4      # h_r (walking)
    freq_reuse: int = 4                # FR=4 non-overlapping LiFi sub-bands

    @property
    def width_m(self) -> float:
        return self.grid_cols * self.ap_spacing_m

    @property
    def length_m(self) -> float:
        return self.grid_rows * self.ap_spacing_m

    @property
    def num_lifi_aps(self) -> int:
        return self.grid_rows * self.grid_cols

    def lifi_ap_positions(self) -> np.ndarray:
        """Returns (16, 3) array of ceiling LiFi AP coordinates (x, y, z)."""
        xs = np.arange(self.grid_cols) * self.ap_spacing_m + self.ap_spacing_m / 2.0
        ys = np.arange(self.grid_rows) * self.ap_spacing_m + self.ap_spacing_m / 2.0
        xx, yy = np.meshgrid(xs, ys, indexing="xy")
        zz = np.full_like(xx, self.ceiling_height_m)
        return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    def lifi_fr4_subbands(self) -> np.ndarray:
        """Returns (16,) array of FR=4 channel indices in {0, 1, 2, 3}."""
        rows, cols = np.meshgrid(
            np.arange(self.grid_rows), np.arange(self.grid_cols), indexing="ij"
        )
        return ((rows % 2) * 2 + (cols % 2)).ravel()

    def wifi_ap_position(self) -> np.ndarray:
        """Returns (3,) array for the single central Wi-Fi AP."""
        return np.array([self.width_m / 2.0, self.length_m / 2.0, self.ceiling_height_m])


@dataclass(frozen=True)
class OpticalConfig:
    phi_half_deg: float = 60.0         # LED semi-angle (60 deg -> m=1; alt: 30 deg)
    bandwidth_hz: float = 20e6         # 10-20 MHz sweep range
    noise_psd: float = 1e-21           # N_0 (A^2/Hz)
    outage_snr_db: float = 20.0        # gamma_0
    eta_dco: float = 3.0               # DCO-OFDM optical-to-electrical scaling factor
    apply_dco_eta: bool = True         # Scales effective optical AC power by 1/eta_dco

    # Standard Soltani (2019) / Gong (2023) transceiver defaults — verify against your PDFs
    pd_area_m2: float = 1e-4           # A = 1 cm^2
    fov_half_deg: float = 60.0         # Psi_c (receiver half-angle FOV)
    optical_filter_gain: float = 1.0   # T_s(psi)
    refractive_index: float = 1.5      # n (concentrator)
    pd_responsivity: float = 0.53      # R_PD (A/W)
    tx_optical_power_w: float = 3.0    # P_opt per LiFi AP (W)

    # 1st-order NLOS wall/floor/ceiling reflectivities (Soltani Thesis Tbl. 3.2, 5.2)
    rho_wall: float = 0.7              # Sweep: 0.6 - 0.85
    rho_floor: float = 0.2
    rho_ceiling: float = 0.8

    @property
    def lambertian_order(self) -> float:
        return -np.log(2.0) / np.log(np.cos(np.deg2rad(self.phi_half_deg)))

    @property
    def concentrator_gain(self) -> float:
        return (self.refractive_index ** 2) / (np.sin(np.deg2rad(self.fov_half_deg)) ** 2)


@dataclass(frozen=True)
class WiFiConfig:
    # Standard indoor 5 GHz 802.11ax/ac baseline — adjust if referencing a specific Wi-Fi 8 paper
    carrier_freq_hz: float = 5.0e9
    bandwidth_hz: float = 40e6
    tx_power_dbm: float = 20.0
    noise_psd_dbm_hz: float = -174.0
    noise_figure_db: float = 7.0
    path_loss_exponent: float = 2.0    # Indoor open-room LoS
    shadowing_std_db: float = 0.0      # Set >0 for stochastic RF shadowing
    mac_efficiency: float = 0.75       # Shared airtime overhead factor


@dataclass(frozen=True)
class OrientationConfig:
    # Sitting Laplace AR(1) (Soltani 2019 Table I)
    sit_mean_deg: float = 41.39
    sit_std_deg: float = 7.68
    sit_coherence_s: float = 0.373

    # Walking Gaussian AR(1) — verify exact Table I values in Soltani (2019)
    walk_mean_deg: float = 29.67
    walk_std_deg: float = 7.78
    walk_coherence_s: float = 0.130


@dataclass(frozen=True)
class BlockageConfig:
    # 2-state Markov blockage & human prism geometry (Soltani Thesis Tbl. 5.2)
    lambda_b: float = 0.5              # Sweep: [0, 1.5] s^-1
    mean_blockage_dur_s: float = 0.5   # T_bar_b
    human_length_m: float = 0.7        # L_b
    human_width_m: float = 0.2         # W_b
    human_height_m: float = 1.75       # H_b
    self_offset_m: float = 0.3         # d_p
    blockage_degree_thresh: float = 0.5  # Palitharathna (2024) xi_i >= 0.5
    hho_delay_s: float = 0.200         # 200 ms LiFi-LiFi handover
    vho_delay_s: float = 0.500         # 500 ms LiFi-WiFi handover


@dataclass(frozen=True)
class SimConfig:
    dt_s: float = 0.010                # 10 ms physics tick
    t_ctrl_s: float = 0.100            # 100 ms - 1 s control interval
    room: RoomConfig = field(default_factory=RoomConfig)
    optical: OpticalConfig = field(default_factory=OpticalConfig)
    wifi: WiFiConfig = field(default_factory=WiFiConfig)
    orientation: OrientationConfig = field(default_factory=OrientationConfig)
    blockage: BlockageConfig = field(default_factory=BlockageConfig)

# =============================================================================
# WEEK 3: DECOUPLED ILLUMINATION, 4-TIER SLEEP POWER & HANDOVER PARAMETERS
# =============================================================================

# Ambient lighting modes: electrical illumination bias per LiFi LED AP (Watts)
# Nighttime requires full room lighting even when communication hardware sleeps.
ILLUM_POWER_W = {
    "daylight": 0.0,         # Sufficient daylight (no artificial lighting bias)
    "partial_dimming": 4.5,  # 50% dimmed room lighting
    "nighttime": 9.0,        # Full indoor illumination required
}

# 4-tier LiFi AP communication power (Watts) - separate from LED lighting bias
# Tier IDs: 0=DOZE, 1=LISTEN_CCA, 2=REDUCED_CAP, 3=FULL_ACTIVE
LIFI_COMM_POWER_W = {
    0: 0.2,  # Doze / Deep Sleep (cannot serve UEs)
    1: 1.0,  # Listen / CCA (beaconing/sensing only, cannot serve downlink data)
    2: 2.8,  # Reduced Capability (reduced bandwidth/modulation)
    3: 5.0,  # Full Active (full DCO-OFDM capacity)
}

# Downlink capacity multiplier per LiFi sleep tier
LIFI_TIER_CAPACITY_FACTOR = {
    0: 0.0,
    1: 0.0,
    2: 0.5,
    3: 1.0,
}

# Transition energy matrix E_trans[prev_tier, new_tier] in Joules
# Stepping down incurs minimal state-save overhead; waking up costs transition energy.
LIFI_TRANSITION_ENERGY_J = [
    # to:  DOZE  LISTEN  REDUCED  FULL
    [0.00, 0.04, 0.10, 0.15],  # from DOZE
    [0.01, 0.00, 0.06, 0.10],  # from LISTEN_CCA
    [0.01, 0.01, 0.00, 0.04],  # from REDUCED_CAP
    [0.01, 0.01, 0.01, 0.00],  # from FULL_ACTIVE
]

# AP wake-up delay (seconds) when transitioning UP into a serving tier
LIFI_WAKEUP_DELAY_S = {
    (0, 2): 0.050,  # DOZE -> REDUCED_CAP
    (0, 3): 0.050,  # DOZE -> FULL_ACTIVE
    (1, 2): 0.020,  # LISTEN_CCA -> REDUCED_CAP
    (1, 3): 0.020,  # LISTEN_CCA -> FULL_ACTIVE
    (2, 3): 0.010,  # REDUCED_CAP -> FULL_ACTIVE
}

# Wi-Fi AP, backhaul, and UE power budgets (Watts)
WIFI_IDLE_POWER_W = 2.5       # Wi-Fi AP power when 0 UEs are offloaded
WIFI_BASE_POWER_W = 6.0       # Wi-Fi AP active baseline power
WIFI_DYNAMIC_POWER_W = 4.0    # Additional Wi-Fi power at 100% airtime utilization

BACKHAUL_BASE_POWER_W = 8.0   # Central switch / controller static overhead
BACKHAUL_PER_ACTIVE_AP_W = 0.25  # Incremental PoE/backhaul per serving LiFi AP

UE_LIFI_POWER_W = 0.5         # UE optical receiver front-end power
UE_WIFI_POWER_W = 0.8         # UE Wi-Fi RF chain power
UE_IDLE_POWER_W = 0.1         # UE power during blackout/outage

# Handover interruption delays (seconds)
HHO_DELAY_S = 0.200           # Horizontal LiFi-to-LiFi handover (~200 ms)
VHO_DELAY_MEAN_S = 0.500      # Vertical LiFi-to-Wi-Fi handover (~500 ms mean)
VHO_STOCHASTIC = False        # Set True for truncated-exponential VHO delays around 500 ms

# Outage & Control Defaults
MIN_USER_RATE_MBPS = 10.0     # Minimum rate threshold for outage probability
CONTROL_INTERVAL_S = 0.200    # Coarser AP-sleep / LB decision interval (100 ms - 1 s)

# =============================================================================
# WEEK 4: HYSTERESIS AP-SLEEP & LOAD-BALANCING CONTROLLER PARAMETERS
# =============================================================================

# 1. Sliding-window optical SINR smoothing
HYST_SINR_WINDOW_STEPS = 4          # Sliding window length (4 * 200 ms = 0.8 s)
HYST_SINR_EWMA_ALPHA = 0.55         # Exponential recency weight inside window
HYST_SINR_CLIP_FLOOR_DB = 0.0       # Floor (dB) preventing -300 dB log(0) distortion

# 2. Blockage-persistence estimation thresholds (seconds)
HYST_HHO_PERSIST_S = 0.40           # Hold current LiFi AP across <0.4 s dips before active HHO
HYST_VHO_PERSIST_S = 0.60           # Require >=0.6 s drop before AP wake or 500 ms VHO
HYST_AP_IDLE_PERSIST_S = 1.00       # Required idle duration before sleeping an active AP

# 3. Minimum AP sleep/wake dwell (hold) timers (seconds)
HYST_MIN_WAKE_DWELL_S = 2.00        # Min time an AP must stay active after waking
HYST_MIN_SLEEP_DWELL_S = 1.20       # Min time an AP must stay asleep after sleeping

# 4. Wi-Fi congestion-aware load-balancing & handover hysteresis
HYST_WIFI_UTIL_CAP = 0.75           # Max target Wi-Fi airtime utilization (3 of 4 slots)
HYST_HO_MARGIN = 1.28               # Rate-gain factor required for LiFi-to-LiFi HHO
HYST_WAKE_GAIN_FACTOR = 1.32        # Rate-gain factor required to wake a sleeping LiFi AP
HYST_WIFI_OFFLOAD_PENALTY = 1.75    # Extra VHO margin multiplier against voluntary Wi-Fi offload
HYST_VHO_RETURN_MARGIN = 1.35       # Rate-gain factor required for Wi-Fi-to-LiFi VHO
HYST_VHO_RETURN_SINR_DB = 20.5      # Min smoothed SINR (dB) to return from Wi-Fi to LiFi
HYST_SYS_EE_EWMA_ALPHA = 0.25       # EWMA weight for tracking achieved system EE (Mbits/J)
HYST_REDUCED_CAP_EE_FACTOR = 1.00   # Marginal-EE multiplier for FULL_ACTIVE -> REDUCED_CAP
HYST_LISTEN_STANDBY_SINR_DB = 18.5  # Proximity SINR (dB) for LISTEN_CCA warm standby
HYST_ENABLE_LISTEN_STANDBY = False  # Enable LISTEN_CCA intermediate standby tier

# =============================================================================
# WEEK 4 AI STRETCH: TABULAR Q-LEARNING AP-SLEEP CONTROLLER PARAMETERS
# =============================================================================
QL_ALPHA = 0.15                     # Initial tabular Q-learning step size (learning rate)
QL_ALPHA_MIN = 0.03                 # Minimum visit-decayed learning rate floor
QL_GAMMA = 0.90                     # Discount factor across 200 ms control steps
QL_EPSILON_START = 0.35             # Initial per-episode epsilon-greedy exploration rate
QL_EPSILON_END = 0.02               # Minimum epsilon floor during training
QL_EPSILON_DECAY = 0.965            # Per-episode multiplicative epsilon decay (~0.02 by ep 80)
QL_REWARD_W_EE = 1.0                # Normalized system EE reward weight
QL_REWARD_EE_SCALE = 10.0           # EE normalization scale (retained for Week 5 sweeps)
QL_REWARD_W_OUTAGE = 2.5            # Penalty weight on fraction of UEs below MIN_USER_RATE_MBPS
QL_REWARD_W_FLIP = 0.35             # Per-AP sleep-state flip penalty
QL_REWARD_W_WIFI_CAP = 1.0          # Penalty when Wi-Fi utilization exceeds HYST_WIFI_UTIL_CAP
QL_USE_DWELL_GUARD = True           # Enforce minimum dwell & idle-persist timers during eval
QL_TRAIN_EPISODES = 90              # Held-out training episodes (seeds 100..189, 30/mode)
QL_TRAIN_DURATION_S = 30.0          # Episode duration (seconds) during training
QL_QTABLE_PATH = "outputs/qtable_week4.npy"  # Saved NumPy Q-table artifact path