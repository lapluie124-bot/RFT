import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":    0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size":  3,
    "ytick.major.size":  3,
    "font.size":         9,
    "axes.titlesize":    10,
    "axes.titleweight":  "bold",
    "figure.dpi":        150,
})

# ── Colors ────────────────────────────────────────────────────────────
C_A   = "#534AB7"
C_B   = "#D85A30"
C_C   = "#1D9E75"
C_D   = "#185FA5"
C_BL  = "#888780"
C_IDG = "#EF9F27"
C_MMD = "#7F77DD"
C_CUS = "#1D9E75"

MILD_FILL = "#FAEEDA"
MOD_FILL  = "#FAECE7"

# ── Data ──────────────────────────────────────────────────────────────
A_pts = [(30, 6.09), (51, 5.18), (72, 4.92), (90, 3.30)]
B_pts = [(30, 5.60), (51, 4.80), (72, 4.20), (90, 3.95), (110, 3.853)]
C_pts = [(30, 5.40), (51, 4.55), (72, 4.10), (90, 3.82), (110, 3.748)]
D_pts = [(30, 4.70), (51, 2.91), (72, 2.91), (90, 2.91), (110, 2.9089)]

NO_ADAPT   = 3.876
A_BASELINE = 3.298

signals = [
    (3,  0, C_IDG, "0.50"),
    (25, 0, C_IDG, "0.41"),
    (40, 1, C_MMD, ""),
    (9,  2, C_CUS, ""),
    (20, 2, C_CUS, ""),
    (40, 2, C_CUS, ""),
]

steps_d = np.array([1,  30,   51,   72,    90,    110])
delta_B = np.array([0.12, 0.15, 0.18, 0.417, 0.154, 0.09])

# ── Canvas ────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 10))
fig.suptitle(
    "Groups A/B/C/D: Drift Detection x Dynamic Freezing x Attribution-Weighted GRPO — Ablation Study",
    fontsize=11, fontweight="bold", y=0.98
)

gs = gridspec.GridSpec(
    2, 2, figure=fig,
    hspace=0.42, wspace=0.32,
    left=0.07, right=0.97, top=0.93, bottom=0.07
)

# ══════════════════════════════════════════════════════════════════════
# Panel (a) — RMSE Convergence
# ══════════════════════════════════════════════════════════════════════
ax1 = fig.add_subplot(gs[0, 0])

def plot_group(ax, pts, color, label, marker="o", lw=1.6):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, marker=marker,
            markersize=5, markerfacecolor="white", markeredgewidth=1.4,
            label=label, zorder=3)
    ax.plot(xs[-1], ys[-1], color=color, marker=marker,
            markersize=7, markerfacecolor=color, zorder=4)

plot_group(ax1, A_pts, C_A, f"A  Static freeze + Uniform    RMSE={A_pts[-1][1]:.2f}")
plot_group(ax1, B_pts, C_B, f"B  Dynamic freeze + Uniform  RMSE={B_pts[-1][1]:.2f}", marker="s")
plot_group(ax1, C_pts, C_C, f"C  Static freeze + Attr.        RMSE={C_pts[-1][1]:.2f}", marker="^")
plot_group(ax1, D_pts, C_D, f"D  Dynamic freeze + Attr.       RMSE={D_pts[-1][1]:.2f}", marker="D")

ax1.axhline(NO_ADAPT,   color=C_BL, lw=1.0, ls="--", label="No adaptation  3.876")
ax1.axhline(A_BASELINE, color=C_A,  lw=0.8, ls=":",  alpha=0.5)

ax1.annotate("D adapt#2\nSynergy onset",
             xy=(51, 2.91), xytext=(62, 3.40),
             arrowprops=dict(arrowstyle="->", color=C_D, lw=0.9),
             fontsize=7.5, color=C_D)

ax1.set_xlabel("Training step")
ax1.set_ylabel("RMSE")
ax1.set_title("(a)  RMSE Convergence Across Groups")
ax1.legend(fontsize=7.5, frameon=False, loc="upper right")
ax1.set_ylim(2.4, 7.0)
ax1.set_xlim(20, 120)

# ══════════════════════════════════════════════════════════════════════
# Panel (b) — 4 sub-rows, one per group, shared drift background
# ══════════════════════════════════════════════════════════════════════
MILD_FILL = "#FAC775"
MOD_FILL  = "#F0997B"

# ── 顶部：共享漂移状态条（单独一行） ────────────────────────────────
from matplotlib.gridspec import GridSpecFromSubplotSpec

outer_b = GridSpecFromSubplotSpec(
    2, 1, subplot_spec=gs[0, 1],
    height_ratios=[1, 12], hspace=0.04
)

# 漂移状态条
ax_drift = fig.add_subplot(outer_b[0])
ax_drift.axvspan(0,  9,   color="#E8E8E8", alpha=0.6)   # NONE
ax_drift.axvspan(9,  40,  color=MILD_FILL, alpha=0.55)  # MILD
ax_drift.axvspan(40, 120, color=MOD_FILL,  alpha=0.55)  # MODERATE
ax_drift.text(4,   0.5, "NONE",     fontsize=7, ha="center", va="center", color="#888")
ax_drift.text(24,  0.5, "MILD",     fontsize=7, ha="center", va="center",
              color="#8A5A00", fontweight="bold")
ax_drift.text(80,  0.5, "MODERATE", fontsize=7, ha="center", va="center",
              color="#8B2500", fontweight="bold")
ax_drift.set_xlim(0, 122)
ax_drift.set_ylim(0, 1)
ax_drift.axis("off")
ax_drift.set_title(
    "(b)  Per-Group RMSE at Each Adapt Event\n"
    "(shared drift environment: dashed = no-adaptation 3.876)",
    fontsize=9, fontweight="bold", pad=6
)

# 四个子图放在下方
inner_gs = GridSpecFromSubplotSpec(
    4, 1, subplot_spec=outer_b[1], hspace=0.08
)

groups_b = [
    ("D  Dyn. Freeze + Attr. GRPO", D_pts, C_D),
    ("C  Static Freeze + Attr. GRPO", C_pts, C_C),
    ("B  Dyn. Freeze + Uniform GRPO", B_pts, C_B),
    ("A  Static Freeze + Uniform GRPO (baseline)", A_pts, C_A),
]

for i, (title, pts, clr) in enumerate(groups_b):
    ax = fig.add_subplot(inner_gs[i])

    # ── 背景色：淡化版，仅作参考，不再是主角 ────────────────────────
    ax.axvspan(0,  9,   color="#E8E8E8", alpha=0.25, zorder=0)
    ax.axvspan(9,  40,  color=MILD_FILL, alpha=0.15, zorder=0)
    ax.axvspan(40, 120, color=MOD_FILL,  alpha=0.15, zorder=0)

    # ── 无适应基线 ────────────────────────────────────────────────────
    ax.axhline(NO_ADAPT, color=C_BL, lw=0.9, ls="--", zorder=1, alpha=0.8)

    # ── Adapt 竖线 ────────────────────────────────────────────────────
    xs, ys = zip(*pts)
    for step in xs:
        ax.axvline(step, color=clr, lw=0.7, alpha=0.30, ls=":", zorder=2)

    # ── RMSE 折线 ─────────────────────────────────────────────────────
    ax.plot(xs, ys, color=clr, lw=1.6, marker="o",
            markersize=4.5, markerfacecolor="white",
            markeredgewidth=1.4, zorder=4)
    ax.plot(xs[-1], ys[-1], color=clr, marker="o",
            markersize=6.5, zorder=5)

    # ── 数值标签 ──────────────────────────────────────────────────────
    for step, rmse in pts:
        ax.text(step, rmse + 0.18, f"{rmse:.2f}",
                fontsize=6.5, ha="center", color=clr, fontweight="bold")

    # ── 右侧最终值 ────────────────────────────────────────────────────
    ax.text(117, ys[-1], f"{ys[-1]:.2f}",
            fontsize=7.5, va="center", ha="left",
            color=clr, fontweight="bold")

    # ── 组别标签 ──────────────────────────────────────────────────────
    ax.text(2, 6.55, title,
            fontsize=7.5, color=clr, fontweight="bold", va="top")

    ax.set_ylim(2.3, 6.8)
    ax.set_yticks([3, 4, 5, 6])
    ax.set_yticklabels(["3", "4", "5", "6"], fontsize=6.5)
    ax.set_xlim(0, 122)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if i < 3:
        ax.set_xticklabels([])
        ax.tick_params(bottom=False)
    else:
        ax.set_xlabel("Training step", fontsize=8)

    if i == 3:
        ax.text(2, NO_ADAPT + 0.15, "no-adapt 3.876",
                fontsize=6.5, color=C_BL, va="bottom")

fig.text(0.955, 0.72, "RMSE", va="center", rotation=90,
         fontsize=8, color="#555")

inner_gs = gridspec.GridSpecFromSubplotSpec(
    4, 1, subplot_spec=gs[0, 1], hspace=0.08
)

groups_b = [
    ("D  Dyn. Freeze + Attr. GRPO", D_pts, C_D),
    ("C  Static Freeze + Attr. GRPO", C_pts, C_C),
    ("B  Dyn. Freeze + Uniform GRPO", B_pts, C_B),
    ("A  Static Freeze + Uniform GRPO (baseline)", A_pts, C_A),
]

axes_b = []
for i, (title, pts, clr) in enumerate(groups_b):
    ax = fig.add_subplot(inner_gs[i])
    axes_b.append(ax)

    # ── Drift background: MILD then MODERATE layered ──────────────────
    ax.axvspan(9,  120, color=MILD_FILL, alpha=0.28, zorder=0)
    ax.axvspan(40, 120, color=MOD_FILL,  alpha=0.32, zorder=0)

    # ── No-adaptation baseline ────────────────────────────────────────
    ax.axhline(NO_ADAPT, color=C_BL, lw=0.9, ls="--", zorder=1, alpha=0.8)

    # ── Adapt event vertical guide lines ─────────────────────────────
    xs, ys = zip(*pts)
    for step in xs:
        ax.axvline(step, color=clr, lw=0.7, alpha=0.30, ls=":", zorder=2)

    # ── RMSE line ─────────────────────────────────────────────────────
    ax.plot(xs, ys, color=clr, lw=1.6, marker="o",
            markersize=4.5, markerfacecolor="white",
            markeredgewidth=1.4, zorder=4)

    # ── Final point filled ────────────────────────────────────────────
    ax.plot(xs[-1], ys[-1], color=clr, marker="o",
            markersize=6.5, zorder=5)

    # ── RMSE value labels ─────────────────────────────────────────────
    for step, rmse in pts:
        ax.text(step, rmse + 0.18, f"{rmse:.2f}",
                fontsize=6.5, ha="center", color=clr, fontweight="bold")

    # ── Final RMSE badge on right ─────────────────────────────────────
    ax.text(117, ys[-1], f"{ys[-1]:.2f}",
            fontsize=7.5, va="center", ha="left",
            color=clr, fontweight="bold")

    # ── Y axis ────────────────────────────────────────────────────────
    ax.set_ylim(2.3, 6.8)
    ax.set_yticks([3, 4, 5, 6])
    ax.set_yticklabels(["3", "4", "5", "6"], fontsize=6.5)

    # ── X axis ────────────────────────────────────────────────────────
    ax.set_xlim(0, 122)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if i < 3:
        ax.set_xticklabels([])
        ax.tick_params(bottom=False)
    else:
        ax.set_xlabel("Training step", fontsize=8)

    # ── Group label inside row ────────────────────────────────────────
    ax.text(2, 6.55, title,
            fontsize=7.5, color=clr, fontweight="bold", va="top")

    # ── Drift level labels + title on top row only ────────────────────
    if i == 0:
        ax.text(10, 4.0, "MILD",
                fontsize=7, color="#8A5A00", fontweight="bold", va="bottom")
        ax.text(41, 4.0, "MODERATE",
                fontsize=7, color="#8B2500", fontweight="bold", va="bottom")
        ax.set_title(
            "(b)  Per-Group RMSE at Each Adapt Event\n"
            "(dashed = no-adaptation 3.876  |  background = drift level)",
            fontsize=9, fontweight="bold", pad=6
        )

    # ── No-adapt baseline label on bottom row only ────────────────────
    if i == 3:
        ax.text(2, NO_ADAPT + 0.15, "no-adapt 3.876",
                fontsize=6.5, color=C_BL, va="bottom")

# ── Shared y-axis label ───────────────────────────────────────────────
fig.text(0.955, 0.72, "RMSE", va="center", rotation=90,
         fontsize=8, color="#555")

# ══════════════════════════════════════════════════════════════════════
# Panel (c) — Dynamic Freeze State Transitions (Groups B/D)
# ══════════════════════════════════════════════════════════════════════
ax3 = fig.add_subplot(gs[1, 0])

ax3.plot(steps_d, delta_B, color=C_B, lw=1.4, marker="o",
         markersize=4, markerfacecolor="white", markeredgewidth=1.2,
         label="mean_delta (IDG)")

ax3.axhline(0.18, color="#BA7517", lw=0.9, ls="--", label="High threshold  0.18")
ax3.axhline(0.08, color="#0F6E56", lw=0.9, ls=":",  label="Low threshold   0.08")

def strategy_band(ax, x0, x1, label, color, y_label):
    ax.axvspan(x0, x1, alpha=0.12, color=color, zorder=0)
    ax.text((x0 + x1) / 2, y_label, label, ha="center", fontsize=8,
            color=color, fontweight="bold")

strategy_band(ax3, 1,   72,  "tcn_fc\n(50%)",    C_C, 0.52)
strategy_band(ax3, 72,  90,  "full\n(99.8%)",    C_D, 0.52)
strategy_band(ax3, 90,  115, "tcn_fc\n(50%)",    C_C, 0.52)

ax3.annotate("Upgrade to full\n(drift peak)",
             xy=(72, 0.417), xytext=(82, 0.46),
             arrowprops=dict(arrowstyle="->", color=C_D, lw=0.9),
             fontsize=7.5, color=C_D)

ax3.annotate("Back to tcn_fc\n(drift resolved)",
             xy=(90, 0.154), xytext=(97, 0.26),
             arrowprops=dict(arrowstyle="->", color=C_C, lw=0.9),
             fontsize=7.5, color=C_C)

ax3.set_xlabel("Training step")
ax3.set_ylabel("IDG mean_delta")
ax3.set_title("(c)  Dynamic Freeze Strategy Transitions (Groups B / D)")
ax3.legend(fontsize=7.5, frameon=False, loc="upper left")
ax3.set_xlim(0, 118)
ax3.set_ylim(0, 0.62)

# ══════════════════════════════════════════════════════════════════════
# Panel (d) — Ablation Metric Comparison
# ══════════════════════════════════════════════════════════════════════
ax4 = fig.add_subplot(gs[1, 1])

groups     = ["A\nStatic+Unif.", "B\nDyn.+Unif.", "C\nStatic+Attr.", "D\nDyn.+Attr."]
x          = np.arange(len(groups))
rmse_vals  = np.array([3.298, 3.853, 3.748, 2.909])
r2_vals    = np.array([0.779, 0.699, 0.715, 0.828])
forget     = np.array([-6.2, -3.5, -3.5, -9.3])
colors_grp = [C_A, C_B, C_C, C_D]

width = 0.22

ax4.bar(x - width / 2, rmse_vals, width, color=colors_grp,
        alpha=0.78, zorder=3)
ax4.set_ylabel("RMSE", color="#555")
ax4.set_ylim(2.0, 4.6)
ax4.set_xticks(x)
ax4.set_xticklabels(groups, fontsize=8.5)

ax4r = ax4.twinx()
ax4r.spines["top"].set_visible(False)
ax4r.bar(x + width / 2, r2_vals, width, color=colors_grp,
         alpha=0.38, hatch="////", zorder=3)
ax4r.set_ylabel("R²", color="#555")
ax4r.set_ylim(0.5, 0.95)

ax4.axhline(NO_ADAPT, color=C_BL, lw=0.9, ls="--", zorder=2)
ax4.text(3.55, NO_ADAPT + 0.04, "No adapt. 3.876",
         fontsize=7, color=C_BL, ha="right")

for i, (xi, fv) in enumerate(zip(x, forget)):
    ax4.text(xi - width / 2, rmse_vals[i] + 0.06,
             f"{fv:+.1f}%", ha="center", fontsize=7.5, color="#333")

ax4.annotate("Best overall", xy=(3.12, 2.91),
             xytext=(2.55, 3.20),
             arrowprops=dict(arrowstyle="->", color=C_D, lw=0.9),
             fontsize=7.5, color=C_D)

legend_elements = [
    mpatches.Patch(facecolor=c, alpha=0.78, label=g)
    for c, g in zip(colors_grp, ["Group A", "Group B", "Group C", "Group D"])
] + [mpatches.Patch(facecolor="gray", alpha=0.38, hatch="////", label="R² (right axis)")]

ax4.legend(handles=legend_elements, fontsize=7.5, frameon=False,
           loc="upper left", ncol=2)
ax4.set_title("(d)  Ablation Metrics: RMSE / R2 / Forgetting Rate")

plt.savefig("ablation_full.pdf", bbox_inches="tight")
plt.savefig("ablation_full.png", bbox_inches="tight", dpi=200)
plt.show()
print("Saved: ablation_full.pdf / ablation_full.png")