#!/usr/bin/env python3
"""
plot_phase_b_results.py
-----------------------
Generates high-resolution presentation plots for Phase B:
1. phase_b_latency_vs_bandwidth.png: Latency vs. Bandwidth (src_thumbnail vs. destination vs. adaptive)
   highlighting the theoretical crossover BW* = 15.3 Mbps.
2. phase_b_transition_trace.png: Dynamic adaptation trace across BW* showing latency,
   estimated bandwidth, and decision switching points.
"""

import os
from pathlib import Path

# Fix matplotlib temp dir warning on Windows
os.environ["MPLCONFIGDIR"] = os.path.join(os.environ.get("TEMP", "/tmp"), "mpl_config")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
SWEEP_CSV = RESULTS_DIR / "phase_b_sweep.csv"
TRANSITION_CSV = RESULTS_DIR / "phase_b_transition.csv"
CHAR_CSV = RESULTS_DIR / "phase_b_characterization.csv"
MATRIX_CSV = RESULTS_DIR / "phase_b_matrix.csv"

BW_STAR_KBPS = 15_271


def plot_sweep(sweep_csv: Path = SWEEP_CSV, bw_star_kbps: float = BW_STAR_KBPS):
    if not sweep_csv.exists():
        print(f"Sweep CSV not found at {sweep_csv}, skipping sweep plot.")
        return

    df = pd.read_csv(sweep_csv)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # If multiple images or CPU quotas exist in the CSV, plot the primary/first slice
    # and also allow per-slice plots cleanly.
    slices = [(None, None, df)]
    if "image_name" in df.columns and "cpu_quota" in df.columns:
        combos = list(df.groupby(["image_name", "cpu_quota"]))
        if len(combos) > 1:
            slices = [(img, quota, sub) for (img, quota), sub in combos]

    for idx, (img_name, quota, sub_df) in enumerate(slices):
        _plot_single_sweep(sub_df, bw_star_kbps, img_name, quota, is_primary=(idx == 0))


def _plot_single_sweep(df: pd.DataFrame, bw_star_kbps: float, img_name=None, quota=None, is_primary=True):
    fig, ax = plt.subplots(figsize=(9.5, 6), dpi=300)

    # Styles
    src_color = "#d95f02"   # Orange/Red for thumbnail
    dst_color = "#1f78b4"   # Blue for destination
    adp_color = "#2ca02c"   # Green for adaptive

    # Group by bandwidth and mode requested
    grouped = df.groupby(["bw_kbps", "mode_requested"])

    bws = sorted(df["bw_kbps"].unique())
    bws_mbps = [bw / 1000.0 for bw in bws]

    def _stats(mode):
        meds, p25s, p75s = [], [], []
        for bw in bws:
            if (bw, mode) in grouped.groups:
                vals = grouped.get_group((bw, mode))["latency_s"] * 1000.0
                meds.append(vals.median())
                p25s.append(vals.quantile(0.25))
                p75s.append(vals.quantile(0.75))
            else:
                meds.append(np.nan)
                p25s.append(np.nan)
                p75s.append(np.nan)
        return meds, p25s, p75s

    src_meds, src_p25, src_p75 = _stats("source_thumbnail")
    dst_meds, dst_p25, dst_p75 = _stats("destination")
    adp_meds, adp_p25, adp_p75 = _stats("adaptive")

    # Plot baseline curves + IQR shading
    ax.plot(bws_mbps, src_meds, "o-", color=src_color, linewidth=2.2, markersize=7, label="Fixed: source_thumbnail (~20.5 KB)", zorder=4)
    ax.fill_between(bws_mbps, src_p25, src_p75, color=src_color, alpha=0.12, zorder=2)
    ax.plot(bws_mbps, dst_meds, "s-", color=dst_color, linewidth=2.2, markersize=7, label="Fixed: destination (~1.41 MB)", zorder=4)
    ax.fill_between(bws_mbps, dst_p25, dst_p75, color=dst_color, alpha=0.12, zorder=2)
    ax.plot(bws_mbps, adp_meds, "^--", color=adp_color, linewidth=2.5, markersize=8, label="Adaptive Placement Policy", zorder=5)

    # Vertical line at theoretical crossover BW*
    bw_star_mbps = bw_star_kbps / 1000.0
    ax.axvline(x=bw_star_mbps, color="#666666", linestyle=":", linewidth=2, label=f"Theoretical $BW^* = {bw_star_mbps:.1f}$ Mbps", zorder=2)

    # Shaded regions
    ax.axvspan(min(bws_mbps) * 0.8, bw_star_mbps, color=src_color, alpha=0.06, label="Thumbnail Wins ($BW < BW^*$)")
    ax.axvspan(bw_star_mbps, max(bws_mbps) * 1.2, color=dst_color, alpha=0.06, label="Destination Wins ($BW > BW^*$)")

    ax.set_xscale("log")
    ax.set_xlabel("Bandwidth (Mbps, log scale)", fontsize=12, labelpad=8)
    ax.set_ylabel("End-to-End Latency (ms, Median & IQR)", fontsize=12, labelpad=8)
    subtitle = f"{img_name}, quota={quota}" if img_name else "Compressive Workload, Source CPU = 0.1 core"
    ax.set_title(f"Phase B: Adaptive Preprocessing Placement vs. Bandwidth\n({subtitle})", fontsize=13, fontweight="bold", pad=12)

    # Clean tick marks (avoid overlapping labels in dense 14-20 Mbps region)
    ticks = bws_mbps
    if len(ticks) > 8:
        ticks = [x for x in bws_mbps if x not in (15.0, 15.271, 18.0)]
    ax.set_xticks(ticks)
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}" if x < 10 else f"{int(round(x))}"))
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=9.5, loc="upper right")

    if is_primary:
        out_file = PLOTS_DIR / "phase_b_latency_vs_bandwidth.png"
    else:
        safe_q = str(quota).replace(" ", "_")
        out_file = PLOTS_DIR / f"phase_b_latency_{Path(img_name).stem}_{safe_q}.png"
    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()
    print(f"Saved: {out_file}")


def plot_transition():
    if not TRANSITION_CSV.exists():
        print(f"Transition CSV not found at {TRANSITION_CSV}, skipping transition plot.")
        return

    df = pd.read_csv(TRANSITION_CSV)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, dpi=300)

    seqs = df["global_seq"]
    lat_ms = df["latency_s"] * 1000.0
    bw_target_mbps = df["target_bw_kbps"] / 1000.0
    bw_est_mbps = df["bw_est_kbps"] / 1000.0
    decisions = df["decision"]

    # Colors for decisions
    colors = ["#d95f02" if d == "source_thumbnail" else "#1f78b4" for d in decisions]

    # Top plot: Latency
    ax1.plot(seqs, lat_ms, color="#888888", linestyle="-", alpha=0.5, zorder=2)
    scatter = ax1.scatter(seqs, lat_ms, c=colors, s=70, zorder=3)
    ax1.set_ylabel("Latency (ms)", fontsize=11)
    ax1.set_title("Phase B: Dynamic Bandwidth Transition & Adaptive Switching", fontsize=13, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Highlight switch points
    switch_points = df[df["switched"] == True]
    for _, row in switch_points.iterrows():
        ax1.annotate(
            f"SWITCH\n({row['decision']})",
            xy=(row["global_seq"], row["latency_s"] * 1000),
            xytext=(row["global_seq"], row["latency_s"] * 1000 + 1200),
            arrowprops=dict(facecolor="black", shrink=0.08, width=1.5, headwidth=6),
            fontsize=9, fontweight="bold", ha="center"
        )

    # Custom legend for top plot
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#d95f02', markersize=9, label='Decision: source_thumbnail'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#1f78b4', markersize=9, label='Decision: destination'),
    ]
    if "probed" in df.columns:
        probe_pts = df[df["probed"] == True]
        if not probe_pts.empty:
            ax1.scatter(probe_pts["global_seq"], probe_pts["latency_s"] * 1000, marker="D", s=110, facecolors="none", edgecolors="#2ca02c", linewidths=2, zorder=4)
            legend_elements.append(Line2D([0], [0], marker='D', color='w', markerfacecolor='none', markeredgecolor='#2ca02c', markeredgewidth=2, markersize=8, label='BW Probe triggered'))
    ax1.legend(handles=legend_elements, loc="upper right", frameon=True)

    # Bottom plot: Bandwidth
    ax2.step(seqs, bw_target_mbps, where="mid", color="#333333", linestyle="--", linewidth=1.8, label="Target Shaped Bandwidth")
    ax2.plot(seqs, bw_est_mbps, marker="x", color="#2ca02c", linewidth=2, label="Policy EMA Bandwidth Estimate")
    ax2.axhline(y=BW_STAR_KBPS / 1000.0, color="#d62728", linestyle=":", linewidth=1.8, label=f"BW* Crossover ({BW_STAR_KBPS/1000.0:.1f} Mbps)")

    ax2.set_xlabel("Request Sequence", fontsize=11)
    ax2.set_ylabel("Bandwidth (Mbps)", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", frameon=True)

    out_file = PLOTS_DIR / "phase_b_transition_trace.png"
    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()
    print(f"Saved: {out_file}")


def plot_multi_image_matrix():
    if not CHAR_CSV.exists() or not MATRIX_CSV.exists():
        print("Characterization or matrix CSV not found, skipping multi-image matrix plot.")
        return

    char_df = pd.read_csv(CHAR_CSV)
    mat_df = pd.read_csv(MATRIX_CSV)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=300)

    # Panel A: Isolated BW* across images and CPU quotas (log scale)
    order = [
        "res_720p.jpg", "res_1080p.jpg", "medium_q60.jpg", "medium.jpg",
        "medium_q95.jpg", "medium1.jpg", "medium2.jpg", "medium3.jpg",
    ]
    labels = [
        "720p\n(184 KB)", "1080p\n(460 KB)", "3K Q60\n(669 KB)", "3K Q85\n(1.41 MB)",
        "3K Q95\n(2.15 MB)", "4K-1\n(3.33 MB)", "4K-2\n(2.99 MB)", "4K-3\n(4.84 MB)",
    ]
    x = np.arange(len(order))
    width = 0.36

    bw_01 = [char_df[(char_df["image_name"] == img) & (char_df["cpus"] == 0.1)]["bw_star_kbps"].values[0] / 1000.0 for img in order]
    bw_02 = [char_df[(char_df["image_name"] == img) & (char_df["cpus"] == 0.2)]["bw_star_kbps"].values[0] / 1000.0 for img in order]

    ax1.bar(x - width / 2, bw_01, width, color="#d95f02", alpha=0.88, label="0.1 CPU quota")
    ax1.bar(x + width / 2, bw_02, width, color="#1f78b4", alpha=0.88, label="0.2 CPU quota")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Predicted Crossover $BW^*$ (Mbps, log scale)", fontsize=10.5)
    ax1.set_title("A. Isolated $BW^*$ Across Resolution, Quality & CPU", fontsize=11.5, fontweight="bold")
    ax1.grid(True, axis="y", which="both", linestyle="--", alpha=0.4)
    ax1.legend(frameon=True, fontsize=9)

    # Panel B: Live 0.1-CPU crossover curves (dst - src median latency margin)
    sub = mat_df[mat_df["cpu_quota"] == "10000 100000"]
    palette = {
        "res_720p.jpg": ("#66c2a5", "o-", "720p (184 KB)"),
        "res_1080p.jpg": ("#fc8d62", "s-", "1080p (460 KB)"),
        "medium_q95.jpg": ("#8da0cb", "^-", "3K Q95 (2.15 MB)"),
        "medium1.jpg": ("#e78ac3", "D-", "4K-1 (3.33 MB)"),
        "medium2.jpg": ("#a6d854", "v-", "4K-2 (2.99 MB)"),
    }
    for img_name, (col, fmt, lbl) in palette.items():
        img_df = sub[sub["image_name"] == img_name]
        bws = sorted(img_df["bw_kbps"].unique())
        margins = []
        for bw in bws:
            s_med = img_df[(img_df["bw_kbps"] == bw) & (img_df["mode_requested"] == "source_thumbnail")]["latency_s"].median() * 1000.0
            d_med = img_df[(img_df["bw_kbps"] == bw) & (img_df["mode_requested"] == "destination")]["latency_s"].median() * 1000.0
            margins.append((d_med - s_med) / 1000.0)
        ax2.plot([b / 1000.0 for b in bws], margins, fmt, color=col, linewidth=2.0, markersize=6.5, label=lbl)

    ax2.axhline(0.0, color="#333333", linestyle="--", linewidth=1.3)
    ax2.set_xscale("log")
    ax2.set_xticks([3.196, 12.786, 25.572, 51.144])
    ax2.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}" if v < 10 else f"{int(round(v))}"))
    ax2.set_xlabel("Bandwidth (Mbps, log scale)", fontsize=10.5)
    ax2.set_ylabel("Latency Savings: $T_{\\mathrm{dst}} - T_{\\mathrm{src}}$ (s)\n(>0 means thumbnail wins)", fontsize=10)
    ax2.set_title("B. Live Margin Curves at 0.1 CPU Across Images", fontsize=11.5, fontweight="bold")
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)
    ax2.legend(frameon=True, fontsize=8.5, loc="upper right")

    out_file = PLOTS_DIR / "phase_b_multi_image_matrix.png"
    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()
    print(f"Saved: {out_file}")


def main():
    plot_sweep()
    plot_transition()
    plot_multi_image_matrix()


if __name__ == "__main__":
    main()

