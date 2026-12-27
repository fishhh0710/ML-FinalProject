import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_PATH = r"G:\My Drive\school\ML\FinalProject\report_neurips\figures\fig_playtest_and_speedup.png"


def main():
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.8,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 3.7), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    plt.subplots_adjust(left=0.17, right=0.98, top=0.86, bottom=0.18, wspace=0.30)

    # --- Panel (a): 8-Child Playtest ---
    personas = [
        "No Strategy",
        "Jumpy + Silent",
        "Jumpy (Names)",
        "Repeat Fixator",
        "Fast Flipper",
        "Typical Child",
        "Remembers + Silent",
        "Remembers + Names",
    ]
    ignore_vals = [8.1, 8.1, 6.4, 2.2, 1.3, 0.9, 0.1, 0.0]
    adapt_vals = [1.4, 1.6, 1.6, 1.4, 1.4, 0.9, 0.1, 0.0]

    y = np.arange(len(personas))
    h = 0.36

    b1 = ax1.barh(y - h / 2, ignore_vals, height=h, color="#9aa5b1", label="Child Ignores Prompts")
    b2 = ax1.barh(y + h / 2, adapt_vals, height=h, color="#1f7a6e", label="Child Adapts After Prompt")

    for bar, val in zip(b1, ignore_vals):
        ax1.text(val + 0.14, bar.get_y() + bar.get_height() / 2, f"{val:.1f}",
                 va="center", ha="left", fontsize=8, color="#333333")
    for bar, val in zip(b2, adapt_vals):
        ax1.text(val + 0.14, bar.get_y() + bar.get_height() / 2, f"{val:.1f}",
                 va="center", ha="left", fontsize=8, color="#134e47")

    ax1.set_yticks(y)
    ax1.set_yticklabels(personas, fontsize=8.8)
    ax1.set_xlim(0, 9.6)
    ax1.set_xlabel("Average Prompts per 16-Card Game (20 Games Each)")
    ax1.set_title("(a) Simulated 8-Child Playtest: Targeting & Backoff", fontweight="bold", pad=8)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.2)

    # --- Panel (b): CPU Latency & Speedup ---
    configs = [
        "Serial 1080p\n1.5x Tag",
        "Serial 1080p\n1.0x Tag",
        "Parallel 640px\n+ ROI Tag",
    ]
    latencies = [1587.5, 889.8, 37.2]
    fps_vals = [0.6, 1.1, 26.9]
    colors = ["#c94c4c", "#e08e45", "#2b7a57"]

    x = np.arange(len(configs))
    bars = ax2.bar(x, latencies, width=0.52, color=colors)

    for bar, lat, fps in zip(bars, latencies, fps_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            lat + 38,
            f"{lat:.1f} ms\n({fps:.1f} FPS)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#222222",
        )

    ax2.annotate(
        "42.7x faster\n(0.6 -> 26.9 FPS)",
        xy=(2, 120),
        xytext=(1.35, 1180),
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color="#1b4d3e",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eef7f3", edgecolor="#2b7a57", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#2b7a57", lw=1.2, connectionstyle="arc3,rad=-0.15"),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(configs, fontsize=8.6)
    ax2.set_ylim(0, 1920)
    ax2.set_ylabel("Per-Frame CPU Latency (ms, Lower is Better)")
    ax2.set_title("(b) Real-Time 1080p CPU Vision Speedup", fontweight="bold", pad=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print("Saved:", OUT_PATH)


if __name__ == "__main__":
    main()
