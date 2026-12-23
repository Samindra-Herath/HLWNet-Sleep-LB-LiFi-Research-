# hlwnet_sleep_lb/verify_week2_dynamic.py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from config import SimConfig
from channel import compute_lifi_los_gain, compute_lifi_metrics
from mobility import MobilityModel
from impairments import ImpairmentModel


def run_demo_simulation(duration_s: float = 15.0, num_users: int = 5):
    cfg = SimConfig()
    ap_pos = cfg.room.lifi_ap_positions()
    steps = int(duration_s / cfg.dt_s)

    mob = MobilityModel(num_users=num_users, cfg=cfg, mode="varying_pause", seed=7)
    imp = ImpairmentModel(num_users=num_users, cfg=cfg, initial_heading=mob.heading, seed=19)

    # Record history for this short 15s visualization demo
    pos_hist = np.zeros((steps, num_users, 3))
    tilt_hist = np.zeros((steps, num_users))
    paused_hist = np.zeros((steps, num_users), dtype=bool)
    best_ap_hist = np.zeros((steps, num_users), dtype=int)
    best_sinr_hist = np.zeros((steps, num_users))
    serving_blocked_hist = np.zeros((steps, num_users), dtype=bool)

    for t in range(steps):
        pos = mob.step()
        ue_norm, b_mask = imp.step(mob.is_paused, mob.heading)

        H_los = compute_lifi_los_gain(pos, ue_norm, ap_pos, cfg)
        # Check which AP would be best without blockage vs actual blocked SINR
        unblocked_metrics = compute_lifi_metrics(H_los, cfg, blockage_mask=None)
        actual_metrics = compute_lifi_metrics(H_los, cfg, blockage_mask=b_mask)

        best_ap = np.argmax(actual_metrics["sinr_lin"], axis=0)
        best_sinr = actual_metrics["sinr_db"][best_ap, np.arange(num_users)]
        nominal_best_ap = np.argmax(unblocked_metrics["sinr_lin"], axis=0)
        nominal_blocked = b_mask[nominal_best_ap, np.arange(num_users)] == 0.0

        pos_hist[t] = pos
        tilt_hist[t] = imp.theta_deg
        paused_hist[t] = mob.is_paused
        best_ap_hist[t] = best_ap
        best_sinr_hist[t] = best_sinr
        serving_blocked_hist[t] = nominal_blocked

    return cfg, ap_pos, pos_hist, tilt_hist, paused_hist, best_ap_hist, best_sinr_hist, serving_blocked_hist


def save_static_verification_plots(cfg, ap_pos, pos_hist, tilt_hist, paused_hist, best_sinr_hist, blocked_hist):
    t_axis = np.arange(pos_hist.shape[0]) * cfg.dt_s
    u0 = 0  # Highlight User 0

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)

    # Panel 1: 2D Trajectories
    ax = axes[0]
    ax.scatter(ap_pos[:, 0], ap_pos[:, 1], marker="s", s=55, c="orange", edgecolors="black", label="LiFi APs")
    for u in range(pos_hist.shape[1]):
        alpha = 0.95 if u == u0 else 0.45
        lw = 2.0 if u == u0 else 1.2
        ax.plot(pos_hist[:, u, 0], pos_hist[:, u, 1], alpha=alpha, lw=lw, label=f"UE {u}" if u == u0 else None)
        ax.scatter(pos_hist[0, u, 0], pos_hist[0, u, 1], marker="o", s=30, c="green")
        ax.scatter(pos_hist[-1, u, 0], pos_hist[-1, u, 1], marker="x", s=45, c="red")
    ax.set_xlim(0, cfg.room.width_m)
    ax.set_ylim(0, cfg.room.length_m)
    ax.set_aspect("equal")
    ax.set_title("User Trajectories (15 s)")
    ax.set_xlabel("Room X (m)")
    ax.set_ylabel("Room Y (m)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.25)

    # Panel 2: AR(1) Polar Tilt Trace for UE 0
    ax = axes[1]
    ax.plot(t_axis, tilt_hist[:, u0], color="tab:blue", lw=1.2, label="UE 0 Polar Tilt")
    ax.axhline(cfg.orientation.walk_mean_deg, color="gray", ls="--", lw=1, label=f"Walk mean ({cfg.orientation.walk_mean_deg}°)")
    ax.axhline(cfg.orientation.sit_mean_deg, color="purple", ls="--", lw=1, label=f"Sit mean ({cfg.orientation.sit_mean_deg}°)")
    # Shade paused/sitting intervals
    ax.fill_between(t_axis, 0, 90, where=paused_hist[:, u0], color="purple", alpha=0.12, label="Paused (Sitting)")
    ax.set_ylim(0, 75)
    ax.set_title("UE 0 AR(1) Tilt Trace (Δt = 10 ms)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Polar Tilt θ (deg)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.25)

    # Panel 3: Instantaneous Best-AP LiFi SINR for UE 0
    ax = axes[2]
    sinr_clipped = np.clip(best_sinr_hist[:, u0], 0, 50)
    ax.plot(t_axis, sinr_clipped, color="tab:orange", lw=1.2, label="Best-AP SINR")
    ax.axhline(cfg.optical.outage_snr_db, color="red", ls="--", lw=1.2, label="20 dB Outage Threshold")
    ax.fill_between(t_axis, 0, 50, where=blocked_hist[:, u0], color="red", alpha=0.15, label="Primary AP Blocked")
    ax.set_ylim(0, 45)
    ax.set_title("UE 0 Best-AP LiFi SINR & Blockage")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("SINR (dB)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.25)

    out_path = "outputs/week2_dynamic_check.png"
    plt.savefig(out_path, dpi=180)
    print(f"Saved static verification plot to {out_path}")
    print(f"UE 0 Outage Fraction (<20 dB): {100.0 * np.mean(best_sinr_hist[:, u0] < cfg.optical.outage_snr_db):.1f}%")
    plt.close(fig)


def show_live_animation(cfg, ap_pos, pos_hist, paused_hist, best_ap_hist, best_sinr_hist):
    """Live 2D animation of users walking around the room and switching LiFi APs."""
    steps, num_users, _ = pos_hist.shape
    stride = 5  # Render every 50 ms (20 FPS) for smooth real-time playback
    frames = range(0, steps, stride)

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.set_xlim(0, cfg.room.width_m)
    ax.set_ylim(0, cfg.room.length_m)
    ax.set_aspect("equal")
    ax.set_xlabel("Room X (m)")
    ax.set_ylabel("Room Y (m)")
    ax.grid(True, alpha=0.25)

    ax.scatter(ap_pos[:, 0], ap_pos[:, 1], marker="s", s=70, c="gold", edgecolors="black", zorder=3, label="LiFi APs")
    wifi_pos = cfg.room.wifi_ap_position()
    ax.scatter([wifi_pos[0]], [wifi_pos[1]], marker="^", s=110, c="dodgerblue", edgecolors="black", zorder=4, label="Wi-Fi AP")

    user_dots = ax.scatter([], [], s=80, edgecolors="black", zorder=5)
    trails = [ax.plot([], [], lw=1.2, alpha=0.45)[0] for _ in range(num_users)]
    links = [ax.plot([], [], lw=1.2, ls="--", alpha=0.7)[0] for _ in range(num_users)]
    title_text = ax.set_title("t = 0.00 s")
    ax.legend(loc="upper right", fontsize=8)

    def update(t):
        xy = pos_hist[t, :, :2]
        user_dots.set_offsets(xy)

        colors = []
        for u in range(num_users):
            in_outage = best_sinr_hist[t, u] < cfg.optical.outage_snr_db
            colors.append("red" if in_outage else ("purple" if paused_hist[t, u] else "limegreen"))

            # Short tail of last 1.5 seconds
            start = max(0, t - 150)
            trails[u].set_data(pos_hist[start:t + 1, u, 0], pos_hist[start:t + 1, u, 1])

            # Dashed link line to current best LiFi AP (or Wi-Fi if in LiFi outage)
            if in_outage:
                links[u].set_data([xy[u, 0], wifi_pos[0]], [xy[u, 1], wifi_pos[1]])
                links[u].set_color("red")
            else:
                ap_xy = ap_pos[best_ap_hist[t, u], :2]
                links[u].set_data([xy[u, 0], ap_xy[0]], [xy[u, 1], ap_xy[1]])
                links[u].set_color("green")

        user_dots.set_facecolors(colors)
        title_text.set_text(f"HLWNet Live Physics | t = {t * cfg.dt_s:.2f} s  (Green=Walk, Purple=Sit, Red=LiFi Outage→Wi-Fi)")
        return [user_dots, *trails, *links, title_text]

    anim = FuncAnimation(fig, update, frames=frames, interval=50, blit=False, repeat=True)
    plt.show()
    return anim


def main():
    results = run_demo_simulation(duration_s=15.0, num_users=5)
    cfg, ap_pos, pos_hist, tilt_hist, paused_hist, best_ap_hist, best_sinr_hist, blocked_hist = results
    save_static_verification_plots(cfg, ap_pos, pos_hist, tilt_hist, paused_hist, best_sinr_hist, blocked_hist)
    show_live_animation(cfg, ap_pos, pos_hist, paused_hist, best_ap_hist, best_sinr_hist)


if __name__ == "__main__":
    main()