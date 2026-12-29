"""Visual, elaborative Nature-grade Figure 1 (4-band swimlane methodology overview)
rendered at exact 1:1 IEEE JBHI double-column width (7.16 in x 9.35 in) with Times New Roman + STIX math
(uniform outer margins, generous header clearances, full-shaft arrows, ZERO overlapping text).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)
import numpy as np

# figures4papers + Okabe-Ito publication semantic palette
C_BLUE_MAIN = "#0F4D92"
C_BLUE_SEC = "#3775BA"
C_TEAL_OURS = "#006D5B"
C_GREEN = "#2E8B57"
C_GREEN_BG = "#EDF7F1"
C_BLUE_BG = "#EFF5FB"
C_ORANGE = "#D55E00"
C_ORANGE_BG = "#FFF5EC"
C_PURPLE = "#7B4B94"
C_PURPLE_BG = "#F6F0FA"
C_RED = "#B64342"
C_RED_BG = "#FDF0F0"
C_AMBER = "#D97706"
C_AMBER_BG = "#FEF8E7"
C_SLATE = "#1E293B"
C_MUTED = "#475569"
C_BORDER = "#CBD5E1"
C_LIGHT_BG = "#F8FAFC"


def apply_ieee_jbhi_rc() -> None:
    """Lock Times New Roman + STIX math + figures4papers print clarity across all figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.95,
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 300,
    })


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 0.9,
    rad: float = 0.60,
    ls: str = "-",
    zorder: int = 2,
) -> None:
    # pad=0.0 so (x, y, w, h) are EXACT outer coordinates (zero border overhang!)
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(p)


def _arrow(
    ax: plt.Axes,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    col: str = "#334155",
    lw: float = 1.1,
    rad: float = 0.0,
    head_len: float = 4.2,
    head_w: float = 2.4,
    zorder: int = 6,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"-|>,head_length={head_len},head_width={head_w}",
        shrinkA=0.0,
        shrinkB=0.0,
        color=col,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _draw_human_silhouette(ax: plt.Axes, cx: float, cy: float, sx: float = 1.0, sy: float = 1.0) -> None:
    """Anatomical silhouette with pinned Lower-Back IMU (Track A), Dual Wrists (Track C), Bilateral Insoles (Track B)."""
    skin = "#E2E8F0"
    edge = "#475569"

    ax.add_patch(Ellipse((cx, cy + 5.7 * sy), 2.1 * sx, 2.2 * sy, facecolor=skin, edgecolor=edge, lw=0.8, zorder=4))
    ax.add_patch(Rectangle((cx - 0.35 * sx, cy + 4.1 * sy), 0.70 * sx, 0.55 * sy, facecolor=skin, edgecolor=edge, lw=0.6, zorder=4))

    torso = np.array([
        [cx - 2.0 * sx, cy + 4.1 * sy],
        [cx + 2.0 * sx, cy + 4.1 * sy],
        [cx + 1.45 * sx, cy + 0.5 * sy],
        [cx + 1.65 * sx, cy - 1.1 * sy],
        [cx - 1.65 * sx, cy - 1.1 * sy],
        [cx - 1.45 * sx, cy + 0.5 * sy],
    ])
    ax.add_patch(Polygon(torso, closed=True, facecolor=skin, edgecolor=edge, lw=0.8, zorder=4))

    for side in (-1.0, 1.0):
        arm = np.array([
            [cx + side * 2.0 * sx, cy + 4.0 * sy],
            [cx + side * 3.0 * sx, cy + 0.25 * sy],
            [cx + side * 2.35 * sx, cy + 0.00 * sy],
            [cx + side * 1.65 * sx, cy + 2.8 * sy],
        ])
        ax.add_patch(Polygon(arm, closed=True, facecolor=skin, edgecolor=edge, lw=0.75, zorder=4))

    for side in (-1.0, 1.0):
        leg = np.array([
            [cx + side * 0.22 * sx, cy - 1.1 * sy],
            [cx + side * 1.48 * sx, cy - 1.1 * sy],
            [cx + side * 1.24 * sx, cy - 5.9 * sy],
            [cx + side * 0.40 * sx, cy - 5.9 * sy],
        ])
        ax.add_patch(Polygon(leg, closed=True, facecolor=skin, edgecolor=edge, lw=0.75, zorder=4))
        ax.add_patch(Ellipse((cx + side * 0.90 * sx, cy - 6.25 * sy), 1.32 * sx, 0.65 * sy, facecolor=skin, edgecolor=edge, lw=0.75, zorder=4))

    ax.add_patch(Rectangle((cx - 1.55 * sx, cy + 0.12 * sy), 3.10 * sx, 0.58 * sy, facecolor="#CBD5E1", edgecolor=edge, lw=0.5, zorder=5))
    ax.add_patch(FancyBboxPatch((cx - 0.52 * sx, cy + 0.02 * sy), 1.04 * sx, 0.78 * sy,
                                boxstyle="round,pad=0.0,rounding_size=0.15",
                                facecolor=C_BLUE_MAIN, edgecolor="white", lw=0.8, zorder=6))
    for side in (-1.0, 1.0):
        ax.add_patch(Ellipse((cx + side * 2.68 * sx, cy + 0.35 * sy), 0.92 * sx, 0.95 * sy, facecolor=C_PURPLE, edgecolor="white", lw=0.75, zorder=6))
    for side in (-1.0, 1.0):
        ax.add_patch(Ellipse((cx + side * 0.90 * sx, cy - 6.25 * sy), 0.95 * sx, 0.44 * sy, facecolor=C_ORANGE, edgecolor="white", lw=0.7, zorder=6))


def _draw_mini_so3_and_waveform(ax: plt.Axes, x0: float, y0: float, w: float, h: float) -> None:
    """Panel a2: 3D Local (X,Y,Z) -> Canonical (+V,+AP,+ML) SO(3) rotation + aligned gait stride waveform."""
    _rbox(ax, x0, y0, w, h, fc="white", ec=C_BLUE_SEC, lw=0.85, rad=0.55, zorder=3)
    ax.text(x0 + w / 2, y0 + h - 0.80, r"Layer 1: $\mathrm{SO}(3)$ Co-Rotation",
            ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_BLUE_MAIN, zorder=5)

    yc = y0 + h * 0.66
    tx, ty = x0 + 3.8, yc - 1.35
    _arrow(ax, (tx, ty), (tx + 1.0, ty + 2.6), col=C_RED, lw=1.1, head_len=3.6, head_w=2.0)
    _arrow(ax, (tx, ty), (tx + 2.4, ty + 0.5), col=C_GREEN, lw=1.1, head_len=3.6, head_w=2.0)
    _arrow(ax, (tx, ty), (tx - 1.6, ty + 1.15), col=C_BLUE_SEC, lw=1.1, head_len=3.6, head_w=2.0)
    ax.text(tx + 1.15, ty + 2.75, r"$X$", fontsize=7.4, color=C_RED, fontweight="bold", zorder=6)
    ax.text(tx + 2.65, ty + 0.35, r"$Y$", fontsize=7.4, color=C_GREEN, fontweight="bold", zorder=6)
    ax.text(tx - 2.45, ty + 1.25, r"$Z$", fontsize=7.4, color=C_BLUE_SEC, fontweight="bold", zorder=6)
    ax.text(tx + 0.3, ty - 1.50, "Raw", ha="center", fontsize=7.2, color=C_MUTED, zorder=6)

    _arrow(ax, (x0 + 7.4, yc + 0.0), (x0 + 11.9, yc + 0.0), col=C_SLATE, lw=1.1, rad=-0.26, head_len=4.0, head_w=2.2)
    ax.text(x0 + 9.65, yc + 1.55, r"$\mathbf{R}_{\mathrm{SO}(3)}$", ha="center", fontsize=7.9, fontweight="bold", color=C_SLATE, zorder=6)

    ax_x, ax_y = x0 + 14.3, yc - 1.35
    _arrow(ax, (ax_x, ax_y), (ax_x, ax_y + 2.7), col=C_RED, lw=1.15, head_len=3.6, head_w=2.0)
    _arrow(ax, (ax_x, ax_y), (ax_x + 2.1, ax_y), col=C_GREEN, lw=1.15, head_len=3.6, head_w=2.0)
    _arrow(ax, (ax_x, ax_y), (ax_x - 1.35, ax_y - 1.05), col=C_BLUE_SEC, lw=1.15, head_len=3.6, head_w=2.0)
    ax.text(ax_x + 0.25, ax_y + 2.60, "+V", fontsize=7.3, color=C_RED, fontweight="bold", zorder=6)
    ax.text(ax_x + 2.35, ax_y - 0.15, "+AP", fontsize=7.2, color=C_GREEN, fontweight="bold", zorder=6)
    ax.text(ax_x - 1.85, ax_y - 1.90, "+ML", fontsize=7.2, color=C_BLUE_SEC, fontweight="bold", zorder=6)

    ax.text(x0 + w - 3.9, yc + 0.25, "Co-rotate\n" + r"$\mathbf{a}, \mathbf{j}, \boldsymbol{\omega}$",
            ha="center", va="center", fontsize=7.3, color=C_SLATE,
            bbox=dict(boxstyle="round,pad=0.20", facecolor=C_BLUE_BG, edgecolor=C_BLUE_SEC, lw=0.6), zorder=6)

    wx0, wx1 = x0 + 1.5, x0 + w - 1.5
    wy0, wy1 = y0 + 2.55, y0 + h * 0.39
    ax.plot([wx0, wx1], [wy0, wy0], color="#94A3B8", lw=0.65, zorder=4)
    ax.plot([wx0, wx0], [wy0, wy1], color="#94A3B8", lw=0.65, zorder=4)
    t = np.linspace(0, 2 * np.pi, 140)
    sig_v = 0.50 + 0.34 * np.sin(2 * t - 0.4) + 0.13 * np.cos(4 * t)
    sig_ap = 0.46 + 0.22 * np.sin(2 * t + 0.8) - 0.10 * np.sin(t)
    xs = wx0 + (wx1 - wx0) * (t / (2 * np.pi))
    ax.plot(xs, wy0 + (wy1 - wy0) * sig_v, color=C_BLUE_MAIN, lw=1.15, zorder=5)
    ax.plot(xs, wy0 + (wy1 - wy0) * sig_ap, color=C_ORANGE, lw=0.95, ls="--", zorder=5)
    for frac, lbl in [(0.15, "HS"), (0.44, "TO"), (0.65, "HS"), (0.91, "TO")]:
        xp = wx0 + (wx1 - wx0) * frac
        ax.plot([xp, xp], [wy0, wy1], color="#CBD5E1", lw=0.6, ls=":", zorder=4)
        ax.text(xp, wy1 + 0.20, lbl, ha="center", va="bottom", fontsize=7.1, color=C_MUTED, zorder=6)
    ax.text(x0 + w / 2, y0 + 0.55, r"Aligned Stride ($|\omega_V|<0.52$ rad/s QC)", ha="center", va="bottom", fontsize=7.3, color=C_SLATE, zorder=6)


def _draw_mini_harmonics(ax: plt.Axes, x0: float, y0: float, w: float, h: float) -> None:
    """Panel a3: Bellanca 20-Harmonic power spectrum (even vs odd) + 145-D physics summary."""
    _rbox(ax, x0, y0, w, h, fc="white", ec=C_TEAL_OURS, lw=0.85, rad=0.55, zorder=3)
    ax.text(x0 + w / 2, y0 + h - 0.80, "Harmonic Physics",
            ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_TEAL_OURS, zorder=5)

    bx0, bx1 = x0 + 1.5, x0 + w - 1.3
    by0, by1 = y0 + 6.5, y0 + h - 3.7
    ax.plot([bx0, bx1], [by0, by0], color="#64748B", lw=0.7, zorder=4)
    ax.plot([bx0, bx0], [by0, by1], color="#64748B", lw=0.7, zorder=4)
    amps = [0.35, 0.94, 0.27, 0.72, 0.22, 0.50, 0.17, 0.34, 0.14, 0.22, 0.11, 0.16]
    n_b = len(amps)
    bw = (bx1 - bx0) / (n_b + 1.1)
    for idx, amp in enumerate(amps, 1):
        col = C_TEAL_OURS if (idx % 2 == 0) else C_ORANGE
        rx = bx0 + 0.45 * bw + (idx - 1) * bw * 1.03
        rh = amp * (by1 - by0 - 0.4)
        ax.add_patch(Rectangle((rx, by0), bw * 0.76, rh, facecolor=col, edgecolor=C_SLATE, lw=0.35, zorder=5))
    ax.text((bx0 + bx1) / 2, by0 - 0.70, r"Harmonics $H_1 \dots H_{20}$", ha="center", va="top", fontsize=7.3, color=C_MUTED, zorder=6)

    ax.add_patch(Rectangle((x0 + 2.0, y0 + 2.80), 1.3, 0.95, facecolor=C_TEAL_OURS, edgecolor=C_SLATE, lw=0.35, zorder=5))
    ax.text(x0 + 3.7, y0 + 3.27, "Even", va="center", fontsize=7.35, color=C_SLATE, zorder=6)
    ax.add_patch(Rectangle((x0 + w * 0.53, y0 + 2.80), 1.3, 0.95, facecolor=C_ORANGE, edgecolor=C_SLATE, lw=0.35, zorder=5))
    ax.text(x0 + w * 0.53 + 1.7, y0 + 3.27, "Odd", va="center", fontsize=7.35, color=C_SLATE, zorder=6)
    ax.text(x0 + w / 2, y0 + 0.55, r"145-D ($\mathrm{HR}_V, \mathrm{HR}_{AP}, \mathrm{SI}\%$)", ha="center", va="bottom",
            fontsize=7.25, fontweight="bold", color=C_TEAL_OURS, zorder=6)


def _draw_band_b_two_row_engine(ax: plt.Axes) -> None:
    """Band b: 2x3 visual engine (cw=29.8, 3.3-unit wide gutters so EVERY arrow has a full crisp shaft!)."""
    cw = 29.8
    xs = [2.0, 35.1, 68.2]
    y_r1, h_r1 = 74.5, 13.0
    y_r2, h_r2 = 58.1, 13.0

    # ---------------- ROW 1: Streams 1, 2, 3 ----------------
    x = xs[0]
    _rbox(ax, x, y_r1, cw, h_r1, fc=C_AMBER_BG, ec=C_AMBER, lw=0.95, rad=0.55, zorder=3)
    ax.text(x + cw / 2, y_r1 + h_r1 - 0.70, "1. SO3-SW-HNet (fp32)", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#92400E", zorder=5)
    _rbox(ax, x + 1.0, y_r1 + 6.6, 9.6, 2.8, fc="white", ec=C_AMBER, lw=0.65, rad=0.3, zorder=4)
    ax.text(x + 5.8, y_r1 + 8.0, "Incep-1D", ha="center", va="center", fontsize=7.3, color=C_SLATE, zorder=5)
    _rbox(ax, x + 1.0, y_r1 + 2.5, 9.6, 2.8, fc="white", ec=C_AMBER, lw=0.65, rad=0.3, zorder=4)
    ax.text(x + 5.8, y_r1 + 3.9, "Harm. MLP", ha="center", va="center", fontsize=7.3, color=C_SLATE, zorder=5)
    hx, hy, hw, hh = x + 13.4, y_r1 + 6.0, 15.2, 3.5
    _arrow(ax, (x + 10.6, y_r1 + 8.0), (hx - 0.15, hy + hh * 0.72), col="#92400E", lw=0.9, head_len=3.4, head_w=1.9)
    _arrow(ax, (x + 10.6, y_r1 + 3.9), (hx - 0.15, hy + hh * 0.28), col="#92400E", lw=0.9, head_len=3.4, head_w=1.9)
    rng = np.random.default_rng(7)
    mat = rng.uniform(0.18, 0.94, (3, 10))
    for r in range(3):
        for c in range(10):
            col = plt.cm.YlOrRd(mat[r, c]) if c < 7 else plt.cm.Blues(mat[r, c])
            ax.add_patch(Rectangle((hx + c * (hw / 10), hy + r * (hh / 3)), hw / 10, hh / 3,
                                   facecolor=col, edgecolor="white", lw=0.25, zorder=5))
    ax.plot([hx + 7 * (hw / 10), hx + 7 * (hw / 10)], [hy, hy + hh], color=C_SLATE, lw=1.0, zorder=6)
    ax.text(hx + hw / 2, y_r1 + 4.30, r"$\mathbf{z}=[\mathbf{z}_{\mathrm{path}}\parallel\mathbf{z}_{\mathrm{conf}}]$",
            ha="center", va="center", fontsize=7.5, color=C_SLATE, zorder=6)
    ax.text(hx + hw / 2, y_r1 + 1.65, r"U-HSIC $\perp$ (Age, Spd)", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#92400E", zorder=6)

    # 2. SO(2)-Bures-OT
    x = xs[1]
    _rbox(ax, x, y_r1, cw, h_r1, fc=C_BLUE_BG, ec=C_BLUE_MAIN, lw=0.95, rad=0.55, zorder=3)
    ax.text(x + cw / 2, y_r1 + h_r1 - 0.70, "2. SO(2)-Bures-OT (fp64)", ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_BLUE_MAIN, zorder=5)
    mx, my, msz = x + 1.2, y_r1 + 3.4, 4.7
    spd = np.eye(5) * 0.9 + 0.25 * np.exp(-np.abs(np.subtract.outer(np.arange(5), np.arange(5))) / 1.8)
    for r in range(5):
        for c in range(5):
            ax.add_patch(Rectangle((mx + c * (msz / 5), my + (4 - r) * (msz / 5)), msz / 5, msz / 5,
                                   facecolor=plt.cm.PuBu(spd[r, c]), edgecolor="white", lw=0.25, zorder=5))
    ax.add_patch(Rectangle((mx, my), msz, msz, facecolor="none", edgecolor=C_BLUE_MAIN, lw=0.7, zorder=6))
    mx2 = x + 9.4
    for r in range(5):
        for c in range(5):
            ax.add_patch(Rectangle((mx2 + c * (msz / 5), my + (4 - r) * (msz / 5)), msz / 5, msz / 5,
                                   facecolor=plt.cm.YlGn(spd[r, c]), edgecolor="white", lw=0.25, zorder=5))
    ax.add_patch(Rectangle((mx2, my), msz, msz, facecolor="none", edgecolor=C_TEAL_OURS, lw=0.7, zorder=6))
    _arrow(ax, (mx + msz + 0.15, my + msz * 0.56), (mx2 - 0.15, my + msz * 0.56), col=C_BLUE_MAIN, lw=1.1, rad=-0.30, head_len=3.6, head_w=2.0)
    ax.text(x + 7.65, my + msz + 0.20, r"$\mathcal{S}_9^+$ OT", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_BLUE_MAIN, zorder=6)
    ax.text(mx + msz / 2, y_r1 + 1.50, "Src SPD", ha="center", fontsize=7.2, color=C_MUTED, zorder=6)
    ax.text(mx2 + msz / 2, y_r1 + 1.50, "Aligned", ha="center", fontsize=7.2, color=C_TEAL_OURS, zorder=6)
    ax.text(x + 22.1, y_r1 + 8.1, r"$9\times 9$ OAS-SPD", ha="center", va="center", fontsize=7.4, color=C_SLATE, zorder=6)
    ax.text(x + 22.1, y_r1 + 5.4, r"Bound $|\theta|\!\leq\!25^\circ$", ha="center", va="center", fontsize=7.4, color=C_SLATE, zorder=6)
    ax.text(x + 22.1, y_r1 + 2.6, "ZS / U-RPA / HRA", ha="center", va="center", fontsize=7.35, fontweight="bold", color=C_BLUE_MAIN, zorder=6)

    # 3. MB-AIMNet
    x = xs[2]
    _rbox(ax, x, y_r1, cw, h_r1, fc="#EEF4FA", ec=C_BLUE_SEC, lw=0.95, rad=0.55, zorder=3)
    ax.text(x + cw / 2, y_r1 + h_r1 - 0.70, "3. MB-AIMNet (fp64)", ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_BLUE_MAIN, zorder=5)
    slice_cols = ["#93C5FD", "#60A5FA", "#3B82F6", "#2563EB", "#1D4ED8", "#0F4D92"]
    for idx, col in enumerate(slice_cols):
        ax.add_patch(Rectangle((x + 1.5 + idx * 0.80, y_r1 + 2.4 + idx * 0.54), 4.8, 4.1,
                               facecolor=col, edgecolor="white", lw=0.6, alpha=0.93, zorder=4 + idx))
    ax.text(x + 20.3, y_r1 + 8.1, "6-ch Sub-Band / Lag", ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_SLATE, zorder=12)
    ax.text(x + 20.3, y_r1 + 5.4, "Affine-Invariant Bank", ha="center", va="center", fontsize=7.35, color=C_SLATE, zorder=12)
    ax.text(x + 20.3, y_r1 + 2.6, "Log-Euclidean Tangent", ha="center", va="center", fontsize=7.35, fontweight="bold", color=C_BLUE_MAIN, zorder=12)

    # ---------------- ROW 2: Streams 4, 5 + Nested L2 Stacker ----------------
    x = xs[0]
    _rbox(ax, x, y_r2, cw, h_r2, fc=C_GREEN_BG, ec=C_GREEN, lw=0.95, rad=0.55, zorder=3)
    ax.text(x + cw / 2, y_r2 + h_r2 - 0.70, "4. Harmonic LightGBM", ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_TEAL_OURS, zorder=5)
    for t_off, t_col in [(x + 3.8, C_TEAL_OURS), (x + 9.6, C_GREEN)]:
        ry = y_r2 + 8.5
        ax.plot([t_off, t_off - 1.60], [ry, ry - 2.3], color=t_col, lw=0.85, zorder=4)
        ax.plot([t_off, t_off + 1.60], [ry, ry - 2.3], color=t_col, lw=0.85, zorder=4)
        ax.plot([t_off - 1.60, t_off - 2.30], [ry - 2.3, ry - 4.6], color=t_col, lw=0.75, zorder=4)
        ax.plot([t_off - 1.60, t_off - 0.85], [ry - 2.3, ry - 4.6], color=t_col, lw=0.75, zorder=4)
        ax.plot([t_off + 1.60, t_off + 0.85], [ry - 2.3, ry - 4.6], color=t_col, lw=0.75, zorder=4)
        ax.plot([t_off + 1.60, t_off + 2.30], [ry - 2.3, ry - 4.6], color=t_col, lw=0.75, zorder=4)
        for nx, ny, rsz, fc_n in [
            (t_off, ry, 0.50, t_col), (t_off - 1.60, ry - 2.3, 0.44, "white"), (t_off + 1.60, ry - 2.3, 0.44, "white"),
            (t_off - 2.30, ry - 4.6, 0.40, "#A7F3D0"), (t_off - 0.85, ry - 4.6, 0.40, "#FDE68A"),
            (t_off + 0.85, ry - 4.6, 0.40, "#A7F3D0"), (t_off + 2.30, ry - 4.6, 0.40, "#FCA5A5"),
        ]:
            ax.add_patch(Circle((nx, ny), rsz, facecolor=fc_n, edgecolor=t_col, lw=0.7, zorder=6))
    ax.text(x + 21.1, y_r2 + 8.1, "145-D Harmonics", ha="center", va="center", fontsize=7.45, fontweight="bold", color=C_SLATE, zorder=6)
    ax.text(x + 21.1, y_r2 + 5.4, "Bellanca + Kinematics", ha="center", va="center", fontsize=7.3, color=C_SLATE, zorder=6)
    ax.text(x + 21.1, y_r2 + 2.6, "Boosted Leaf Fusion", ha="center", va="center", fontsize=7.35, fontweight="bold", color=C_TEAL_OURS, zorder=6)

    # 5. PatchTST & BiTask-SFA
    x = xs[1]
    _rbox(ax, x, y_r2, cw, h_r2, fc=C_PURPLE_BG, ec=C_PURPLE, lw=0.95, rad=0.55, zorder=3)
    ax.text(x + cw / 2, y_r2 + h_r2 - 0.70, "5. PatchTST & BiTask-SFA", ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_PURPLE, zorder=5)
    pw = 2.25
    pxs = [x + 1.1 + k * 2.70 for k in range(4)]
    py = y_r2 + 3.1
    for k, px in enumerate(pxs):
        _rbox(ax, px, py, pw, 2.8, fc="white", ec=C_PURPLE, lw=0.7, rad=0.22, zorder=5)
        tx = np.linspace(px + 0.22, px + pw - 0.22, 20)
        ty = py + 1.4 + 0.78 * np.sin(np.linspace(0, 2 * np.pi, 20) + k)
        ax.plot(tx, ty, color=C_PURPLE, lw=0.85, zorder=6)
    for i1, i2, rad_a in [(0, 2, -0.40), (1, 3, -0.40), (0, 3, -0.30)]:
        _arrow(ax, (pxs[i1] + pw / 2, py + 2.95), (pxs[i2] + pw / 2, py + 2.95), col=C_PURPLE, lw=0.75, rad=rad_a, head_len=3.0, head_w=1.6)
    ax.text(x + 20.8, y_r2 + 8.1, "RevIN Patched Attn.", ha="center", va="center", fontsize=7.35, fontweight="bold", color=C_SLATE, zorder=6)
    ax.text(x + 20.8, y_r2 + 5.4, "9-ch Temporal Tokens", ha="center", va="center", fontsize=7.25, color=C_SLATE, zorder=6)
    ax.text(x + 20.8, y_r2 + 2.6, "Track C: BiTask-SPD", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_PURPLE, zorder=6)

    # Nested L2 Meta-Stacker
    x = xs[2]
    _rbox(ax, x, y_r2, cw, h_r2, fc="#E6F4F1", ec=C_TEAL_OURS, lw=1.25, rad=0.55, zorder=3)
    ax.text(x + cw / 2, y_r2 + h_r2 - 0.70, "Out-of-Fold L2 Meta-Stacker", ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_TEAL_OURS, zorder=5)
    for f_idx in range(4):
        fy = y_r2 + 8.4 - f_idx * 1.50
        for blk in range(5):
            bx = x + 1.1 + blk * 1.95
            col_b = "#FCA5A5" if blk == f_idx else "#BAE6FD"
            ax.add_patch(Rectangle((bx, fy), 1.72, 1.05, facecolor=col_b, edgecolor=C_SLATE, lw=0.35, zorder=5))
    ax.text(x + 5.9, y_r2 + 1.55, "5-Fold CV", ha="center", fontsize=7.2, color=C_MUTED, zorder=6)
    ax.text(x + 20.4, y_r2 + 8.2, r"$\hat{p}_{\mathrm{v6}}=\sigma(\sum w_m \ell_m\!+\!b)$", ha="center", va="center", fontsize=7.5, color=C_SLATE, zorder=6)
    ax.text(x + 20.4, y_r2 + 5.4, r"Unweighted L2 ($C\!=\!0.15$)", ha="center", va="center", fontsize=7.25, color=C_MUTED, zorder=6)
    ax.text(x + 20.4, y_r2 + 2.5, "AUC 0.838 · ECE 0.028", ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_TEAL_OURS, zorder=6)

    # Clean FULL-SHAFT parallel collector bus from all 5 streams -> Nested L2 Stacker (zero stubby arrows!)
    mid_y = 73.0
    ax.plot([xs[0] + cw / 2, xs[2] + cw / 2], [mid_y, mid_y], color=C_TEAL_OURS, lw=1.15, zorder=5)
    for sx in xs:
        ax.plot([sx + cw / 2, sx + cw / 2], [y_r1, mid_y], color=C_TEAL_OURS, lw=1.0, zorder=5)
    # Top collector enters Stacker cleanly with full 1.9-unit vertical shaft
    _arrow(ax, (xs[2] + cw / 2, mid_y), (xs[2] + cw / 2, y_r2 + h_r2 + 0.05), col=C_TEAL_OURS, lw=1.2, head_len=4.2, head_w=2.4)
    # Stream 5 -> Stacker across full 3.3-unit wide horizontal gutter
    _arrow(ax, (xs[1] + cw, y_r2 + h_r2 * 0.50), (xs[2] - 0.05, y_r2 + h_r2 * 0.50), col=C_TEAL_OURS, lw=1.2, head_len=4.2, head_w=2.4)
    # Stream 4 -> Clean bottom rail (y=56.2) -> enters Stacker bottom center cleanly with 1.9-unit vertical shaft!
    bot_rail = 56.2
    ax.plot([xs[0] + cw / 2, xs[0] + cw / 2, xs[2] + cw / 2], [y_r2, bot_rail, bot_rail], color=C_TEAL_OURS, lw=1.1, zorder=5)
    _arrow(ax, (xs[2] + cw / 2, bot_rail), (xs[2] + cw / 2, y_r2 - 0.05), col=C_TEAL_OURS, lw=1.2, head_len=4.2, head_w=2.4)


def _draw_band_c_safety_xai(ax: plt.Axes, y0: float, h: float) -> None:
    """Band c: Layer 2a OOD + Layer 2b Conformal Triage + Layer 3 XAI (wide 2.6-unit gutters, full-shaft arrows)."""
    # --- c1: Layer 2a Open-Set OOD (x = 2.0..30.6) ---
    x1, w1 = 2.0, 28.6
    _rbox(ax, x1, y0, w1, h, fc=C_ORANGE_BG, ec=C_ORANGE, lw=0.95, rad=0.55, zorder=3)
    ax.text(x1 + w1 / 2, y0 + h - 0.70, "Layer 2a: Open-Set OOD Gate", ha="center", va="top", fontsize=7.95, fontweight="bold", color="#9A3412", zorder=5)

    ex, ey, ew, eh = x1 + 1.0, y0 + 2.6, 11.2, h - 5.6
    _rbox(ax, ex, ey, ew, eh, fc="white", ec="#FDBA74", lw=0.65, rad=0.3, zorder=4)
    ecx, ecy = ex + ew * 0.45, ey + eh * 0.50
    ax.add_patch(Ellipse((ecx, ecy), ew * 0.56, eh * 0.60, angle=18, facecolor="#DCFCE7", edgecolor=C_GREEN, lw=0.95, ls="--", zorder=5))
    rng = np.random.default_rng(11)
    ax.scatter(ecx + rng.normal(0, 1.15, 14), ecy + rng.normal(0, 1.05, 14), s=9, color=C_TEAL_OURS, alpha=0.85, zorder=6)
    for ox, oy in [(ex + ew * 0.85, ey + eh * 0.84), (ex + ew * 0.86, ey + eh * 0.58), (ex + ew * 0.78, ey + eh * 0.20), (ex + ew * 0.16, ey + eh * 0.84)]:
        ax.scatter(ox, oy, s=17, marker="X", color=C_RED, zorder=7)
    ax.text(ex + ew / 2, y0 + 0.55, r"PCA-$d_M^2$ Gate", ha="center", va="bottom", fontsize=7.25, color=C_MUTED, zorder=6)

    tx = x1 + 13.0
    ax.text(tx, y0 + h - 3.2, "OOF Whitened", ha="left", va="top", fontsize=7.45, fontweight="bold", color=C_SLATE, zorder=5)
    ax.text(tx, y0 + h - 5.3, "Min-Mahal.²:\n• Tr. A: 18-D (10%)\n• Tr. B: AIM (5%)\n• Flags Unseen:\n  MS 50% · HD 37%\n  COPD 35%",
            ha="left", va="top", fontsize=7.2, color=C_SLATE, linespacing=1.24, zorder=5)

    # Full-shaft arrow across 2.6-unit gutter
    _arrow(ax, (x1 + w1, y0 + h * 0.50), (33.15, y0 + h * 0.50), col=C_ORANGE, lw=1.2, head_len=4.2, head_w=2.4)

    # --- c2: Layer 2b Conformal Safety Triage (x = 33.2..68.8) ---
    x2, w2 = 33.2, 35.6
    _rbox(ax, x2, y0, w2, h, fc=C_GREEN_BG, ec=C_GREEN, lw=1.0, rad=0.55, zorder=3)
    ax.text(x2 + w2 / 2, y0 + h - 0.70, r"Layer 2b: Conformal Retention ($\alpha = 0.15$)", ha="center", va="top", fontsize=7.95, fontweight="bold", color="#166534", zorder=5)

    bx, by, bw, bh = x2 + 1.0, y0 + 2.6, 7.2, h - 5.6
    _rbox(ax, bx, by, bw, bh, fc="white", ec="#86EFAC", lw=0.65, rad=0.3, zorder=4)
    y_hi = by + bh * 0.70
    y_lo = by + bh * 0.36
    ax.plot([bx + 0.3, bx + bw - 0.3], [y_hi, y_hi], color=C_RED, ls="--", lw=0.8, zorder=5)
    ax.plot([bx + 0.3, bx + bw - 0.3], [y_lo, y_lo], color=C_GREEN, ls="--", lw=0.8, zorder=5)
    rng2 = np.random.default_rng(21)
    ax.scatter(bx + bw / 2 + rng2.normal(0, 1.10, 10), rng2.uniform(y_hi + 0.4, by + bh - 0.5, 10), s=9, color=C_RED, zorder=6)
    ax.scatter(bx + bw / 2 + rng2.normal(0, 0.85, 11), rng2.uniform(y_lo + 0.4, y_hi - 0.4, 11), s=9, color=C_AMBER, zorder=6)
    ax.scatter(bx + bw / 2 + rng2.normal(0, 1.30, 18), rng2.uniform(by + 0.5, y_lo - 0.4, 18), s=9, color=C_GREEN, zorder=6)
    ax.text(bx + bw / 2, y0 + 0.55, r"Risk $\hat{p}_{\mathrm{PD}}$", ha="center", va="bottom", fontsize=7.3, color=C_MUTED, zorder=6)

    lx, lw_box = x2 + 10.6, 23.9
    lanes = [
        (y0 + h - 7.1, 4.0, C_RED_BG, C_RED, "#991B1B", r"$\{\mathrm{PD}\}$ → Retained Positive", "~19% · 34.0% PPV"),
        (y0 + h - 11.9, 4.0, C_AMBER_BG, C_AMBER, "#92400E", r"$\{0,1\}$ / OOD → Review Priority", "~27% → Specialist Review"),
        (y0 + h - 16.7, 4.0, "#DCFCE7", C_GREEN, "#166534", r"$\{\mathrm{Non\text{-}PD}\}$ → Retained Negative", "~53% · 98.6% NPV"),
    ]
    for ly, lh, lfc, lec, ltc, l1, l2 in lanes:
        _rbox(ax, lx, ly, lw_box, lh, fc=lfc, ec=lec, lw=0.8, rad=0.4, zorder=5)
        ax.text(lx + lw_box / 2, ly + lh * 0.67, l1, ha="center", va="center", fontsize=7.4, fontweight="bold", color=ltc, zorder=6)
        ax.text(lx + lw_box / 2, ly + lh * 0.27, l2, ha="center", va="center", fontsize=7.2, color=C_SLATE, zorder=6)
        _arrow(ax, (bx + bw, ly + lh / 2), (lx - 0.05, ly + lh / 2), col=lec, lw=0.95, head_len=3.6, head_w=2.0)

    # Full-shaft arrow across 2.6-unit gutter
    _arrow(ax, (x2 + w2, y0 + h * 0.50), (71.35, y0 + h * 0.50), col=C_PURPLE, lw=1.2, head_len=4.2, head_w=2.4)

    # --- c3: Layer 3 Mechanistic XAI Report Card (x = 71.4..98.0) ---
    x3, w3 = 71.4, 26.6
    _rbox(ax, x3, y0, w3, h, fc=C_PURPLE_BG, ec=C_PURPLE, lw=0.95, rad=0.55, zorder=3)
    ax.text(x3 + w3 / 2, y0 + h - 0.70, "Layer 3: Mechanistic XAI", ha="center", va="top", fontsize=7.95, fontweight="bold", color="#5B21B6", zorder=5)

    hx, hy, hsz = x3 + 1.1, y0 + 5.8, 7.6
    rng3 = np.random.default_rng(33)
    dR = rng3.normal(0, 0.55, (6, 6))
    dR = 0.5 * (dR + dR.T)
    for r in range(6):
        for c in range(6):
            val = np.clip(0.5 + dR[r, c] * 0.45, 0.05, 0.95)
            ax.add_patch(Rectangle((hx + c * (hsz / 6), hy + (5 - r) * (hsz / 6)), hsz / 6, hsz / 6,
                                   facecolor=plt.cm.RdBu_r(val), edgecolor="white", lw=0.25, zorder=5))
    ax.add_patch(Rectangle((hx, hy), hsz, hsz, facecolor="none", edgecolor=C_PURPLE, lw=0.7, zorder=6))
    ax.text(hx + hsz / 2, hy - 1.1, r"$\Delta\mathbf{R}_{\mathrm{PD-RIL}}$", ha="center", va="top", fontsize=7.55, color=C_PURPLE, fontweight="bold", zorder=6)

    tx3 = x3 + 9.9
    ax.text(tx3, y0 + h - 3.2, "Clinical Audit:", ha="left", va="top", fontsize=7.5, fontweight="bold", color=C_SLATE, zorder=5)
    ax.text(tx3, y0 + h - 5.4, "• Bellanca 20-Harm\n  " + r"$\mathrm{HR}_V / \mathrm{HR}_{AP}$" + "\n• Stance SI%\n• PADS Wrist PSD\n• 10-Bin Shortcut\n  " + r"Audit ($p\!=\!0.001$)",
            ha="left", va="top", fontsize=7.25, color=C_SLATE, linespacing=1.26, zorder=5)


def _draw_band_d_validation(ax: plt.Axes) -> None:
    """Band d: Clean 2x2 Validation Cards aligned x=2.0..98.0 with full 4.4-unit header clearance above Row 1!"""
    cw = 47.0
    xs = [2.0, 51.0]
    cards = [
        (xs[0], 9.4, 6.4, C_BLUE_BG, C_BLUE_MAIN, "1. Differential Mimics (Track A, N = 260)",
         "PD vs All: 0.838 [0.76, 0.91] · Age≥55: 0.804\nPD vs Mimics: 0.815 · PD vs RIL: 0.746"),
        (xs[1], 9.4, 6.4, C_AMBER_BG, C_AMBER, "2. Cross-Hospital & Free-Living Transfer",
         "Brand-A→B (XSens→Technoconcept, N = 144)\nMobilise-D 48-Row · FoG-STAR OFF-Med (N = 16)"),
        (xs[0], 2.0, 6.4, C_PURPLE_BG, C_PURPLE, "3. Cross-Sensor External Benchmarks",
         "Frozen gaitndd VGRF: 0.812 (HC) · 0.710 (All)\nPADS Move: 0.831 HC / 0.761 DD (+PDNMS 0.940)"),
        (xs[1], 2.0, 6.4, C_LIGHT_BG, C_SLATE, "4. Statistical Rigor & Reporting Standards",
         "10-Seed 5-Fold Disjoint CV · 2,000× Cluster Boot\nHolm DeLong (m = 15) · TRIPOD+AI & STARD"),
    ]
    for cx, cy, ch, fc, ec, title, body in cards:
        _rbox(ax, cx, cy, cw, ch, fc=fc, ec=ec, lw=0.9, rad=0.5, zorder=3)
        ax.text(cx + 1.1, cy + ch - 0.65, title, ha="left", va="top", fontsize=7.9, fontweight="bold", color=ec, zorder=5)
        ax.text(cx + 1.1, cy + ch - 2.75, body, ha="left", va="top", fontsize=7.35, color=C_SLATE, linespacing=1.34, zorder=5)


def render_figure1_nature_visual(out_stem: Path) -> Tuple[Path, Path]:
    """Render redesigned Figure 1 at exact 1:1 IEEE JBHI width (7.16 in x 9.35 in) with uniform margins & header padding."""
    apply_ieee_jbhi_rc()
    fig, ax = plt.subplots(figsize=(7.16, 9.55))
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 130.0)
    ax.axis("off")

    # =========================================================================
    # BAND a: Wearable Acquisition & Layer-1 Physics (y = 97.5..129.0)
    # =========================================================================
    _rbox(ax, 0.8, 97.5, 98.4, 31.5, fc="#F8FAFC", ec="#94A3B8", lw=0.95, rad=0.9, zorder=1)
    ax.text(2.0, 127.7, "a", ha="left", va="top", fontsize=11.0, fontweight="bold", color=C_SLATE, zorder=6)
    ax.text(4.6, 127.5, "Wearable Acquisition & Layer-1 Canonical Physics",
            ha="left", va="top", fontsize=9.2, fontweight="bold", color=C_SLATE, zorder=6)
    _rbox(ax, 66.2, 124.9, 31.8, 3.0, fc="#E6F4F1", ec=C_TEAL_OURS, lw=0.75, rad=0.45, zorder=5)
    ax.text(82.1, 126.4, "6 Cohorts · 1,086 Pub / 1,078 QC", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=C_TEAL_OURS, zorder=6)

    # a1 (x=2.0..40.6), gutter 2.6, a2 (x=43.2..73.6), gutter 2.6, a3 (x=76.2..98.0)
    _rbox(ax, 2.0, 98.9, 38.6, 24.4, fc="white", ec=C_BORDER, lw=0.85, rad=0.55, zorder=3)
    _draw_human_silhouette(ax, cx=6.3, cy=111.5, sx=1.00, sy=1.40)
    ax.text(6.3, 99.7, "3 Sites", ha="center", va="bottom", fontsize=7.35, fontweight="bold", color=C_MUTED, zorder=6)

    tracks = [
        (116.0, 6.2, C_BLUE_BG, C_BLUE_MAIN, "Track A: Lower-Back IMU (100Hz)", "Paris (260) · Mobilise-D · FoG-STAR", (7.0, 112.1)),
        (108.0, 6.2, C_PURPLE_BG, C_PURPLE, "Track C: Dual Watches (100Hz)", "PADS (469: 276 PD, 114 DD, 79 HC)", (9.0, 111.9)),
        (100.0, 6.2, C_ORANGE_BG, C_ORANGE, "Track B: VGRF Insoles (100Hz)", "gaitpdb (165) → Frozen gaitndd (63)", (7.6, 102.6)),
    ]
    for ty, th, tfc, tec, ttl, sub, pin_pt in tracks:
        _rbox(ax, 11.2, ty, 28.5, th, fc=tfc, ec=tec, lw=0.8, rad=0.42, zorder=4)
        ax.text(11.9, ty + th - 0.85, ttl, ha="left", va="top", fontsize=7.25, fontweight="bold", color=tec, zorder=6)
        ax.text(11.9, ty + 0.90, sub, ha="left", va="bottom", fontsize=7.05, color=C_SLATE, zorder=6)
        _arrow(ax, pin_pt, (11.1, ty + th / 2), col=tec, lw=0.85, head_len=3.4, head_w=1.8)

    _arrow(ax, (40.6, 111.1), (43.15, 111.1), col=C_BLUE_MAIN, lw=1.2, head_len=4.2, head_w=2.4)
    _draw_mini_so3_and_waveform(ax, 43.2, 98.9, 30.4, 24.4)
    _arrow(ax, (73.6, 111.1), (76.15, 111.1), col=C_TEAL_OURS, lw=1.2, head_len=4.2, head_w=2.4)
    _draw_mini_harmonics(ax, 76.2, 98.9, 21.8, 24.4)

    _arrow(ax, (50.0, 97.5), (50.0, 93.3), col=C_SLATE, lw=1.5, head_len=5.2, head_w=3.0)

    # =========================================================================
    # BAND b: GeoHarmonic-v6 Five-Stream Engine (y = 54.7..93.0)
    # =========================================================================
    _rbox(ax, 0.8, 54.7, 98.4, 38.3, fc="#F8FAFC", ec="#94A3B8", lw=0.95, rad=0.9, zorder=1)
    ax.text(2.0, 91.8, "b", ha="left", va="top", fontsize=11.0, fontweight="bold", color=C_SLATE, zorder=6)
    ax.text(4.6, 91.6, "GeoHarmonic-v6 Five-Stream Riemannian–Harmonic Engine (Deterministic fp32 / fp64)",
            ha="left", va="top", fontsize=9.15, fontweight="bold", color=C_SLATE, zorder=6)
    _draw_band_b_two_row_engine(ax)

    # =========================================================================
    # FROZEN WEIGHTS BARRIER RIBBON (EXACT SAME OUTER WIDTH x=0.8, w=98.4!)
    # =========================================================================
    _arrow(ax, (83.1, 54.7), (83.1, 52.5), col=C_RED, lw=1.35, head_len=4.4, head_w=2.5)
    _rbox(ax, 0.8, 48.9, 98.4, 3.4, fc=C_RED_BG, ec=C_RED, lw=1.15, ls="--", rad=0.55, zorder=4)
    ax.text(50.0, 50.6, "100% FROZEN SOURCE WEIGHTS  ·  ZERO TARGET PATIENT LABELS  (External Transfer)",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="#991B1B", zorder=6)
    _arrow(ax, (50.0, 48.9), (50.0, 46.1), col=C_RED, lw=1.5, head_len=5.2, head_w=3.0)

    # =========================================================================
    # BAND c: CGSW & XAI (y = 21.8..45.9 -> full 18.0 inner card height + 4.9 header clearance!)
    # =========================================================================
    _rbox(ax, 0.8, 21.8, 98.4, 24.1, fc="#F8FAFC", ec="#94A3B8", lw=0.95, rad=0.9, zorder=1)
    ax.text(2.0, 44.8, "c", ha="left", va="top", fontsize=11.0, fontweight="bold", color=C_SLATE, zorder=6)
    ax.text(4.6, 44.6, "Conformal Gait Safety Wrapper (CGSW): OOD Gate, Selective Retention & XAI",
            ha="left", va="top", fontsize=9.15, fontweight="bold", color=C_SLATE, zorder=6)
    _draw_band_c_safety_xai(ax, y0=23.0, h=18.0)

    _arrow(ax, (50.0, 21.8), (50.0, 19.6), col=C_SLATE, lw=1.5, head_len=5.2, head_w=3.0)

    # =========================================================================
    # BAND d: Audited Multi-Cohort Validation (y = 0.8..19.4, top=19.4, cards top=15.8 -> full 3.6-unit clearance!)
    # =========================================================================
    _rbox(ax, 0.8, 0.8, 98.4, 18.6, fc="#F8FAFC", ec="#94A3B8", lw=0.95, rad=0.9, zorder=1)
    ax.text(2.0, 18.5, "d", ha="left", va="top", fontsize=11.0, fontweight="bold", color=C_SLATE, zorder=6)
    ax.text(4.6, 18.3, "Audited Multi-Cohort Clinical Validation & Statistical Rigor",
            ha="left", va="top", fontsize=9.15, fontweight="bold", color=C_SLATE, zorder=6)
    _draw_band_d_validation(ax)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_p = out_stem.with_suffix(".png")
    pdf_p = out_stem.with_suffix(".pdf")
    fig.savefig(png_p, dpi=600, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    return png_p, pdf_p
