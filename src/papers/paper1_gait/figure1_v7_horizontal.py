"""Horizontal Nature-grade Figure 1 (left-to-right 4-stage pipeline) for IEEE JBHI.

Designed at exact double-column print width (7.16 in x 2.88 in, aspect ratio 2.49)
to minimize vertical page consumption while preserving crisp Times New Roman + STIX
legibility, anatomical sensor graphics, SO(3) rotation, mini SPD/harmonic visuals,
and zero overlapping labels or dashes.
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

# Palette (Okabe-Ito + figures4papers semantic palette)
C_BLUE = "#0F4D92"
C_BLUE_SEC = "#3775BA"
C_BLUE_BG = "#EFF5FB"
C_TEAL = "#006D5B"
C_TEAL_BG = "#E8F4F1"
C_GREEN = "#2E8B57"
C_GREEN_BG = "#EDF7F1"
C_ORANGE = "#D55E00"
C_ORANGE_BG = "#FFF5EC"
C_PURPLE = "#7B4B94"
C_PURPLE_BG = "#F6F0FA"
C_RED = "#B64342"
C_RED_BG = "#FDF0F0"
C_AMBER = "#B45309"
C_AMBER_BG = "#FEF8E7"
C_SLATE = "#1E293B"
C_MUTED = "#475569"
C_BORDER = "#CBD5E1"
C_BG = "#F8FAFC"


def _apply_rc() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 6.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 300,
    })


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 0.75,
    rad: float = 0.55,
    ls: str = "-",
    zorder: int = 2,
) -> None:
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    ))


def _arr(
    ax: plt.Axes,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    col: str = "#334155",
    lw: float = 0.9,
    rad: float = 0.0,
    hl: float = 3.2,
    hw: float = 1.8,
    zorder: int = 6,
) -> None:
    ax.add_patch(FancyArrowPatch(
        p0, p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"-|>,head_length={hl},head_width={hw}",
        shrinkA=0.0, shrinkB=0.0, color=col, linewidth=lw, zorder=zorder,
    ))


def _draw_silhouette(ax: plt.Axes, cx: float, cy: float, s: float = 0.58) -> None:
    skin = "#E2E8F0"
    edge = "#475569"
    ax.add_patch(Ellipse((cx, cy + 5.7 * s), 2.1 * s, 2.2 * s, facecolor=skin, edgecolor=edge, lw=0.55, zorder=4))
    ax.add_patch(Rectangle((cx - 0.35 * s, cy + 4.1 * s), 0.70 * s, 0.55 * s, facecolor=skin, edgecolor=edge, lw=0.45, zorder=4))
    torso = np.array([
        [cx - 2.0 * s, cy + 4.1 * s], [cx + 2.0 * s, cy + 4.1 * s],
        [cx + 1.45 * s, cy + 0.5 * s], [cx + 1.65 * s, cy - 1.1 * s],
        [cx - 1.65 * s, cy - 1.1 * s], [cx - 1.45 * s, cy + 0.5 * s],
    ])
    ax.add_patch(Polygon(torso, closed=True, facecolor=skin, edgecolor=edge, lw=0.55, zorder=4))
    for side in (-1.0, 1.0):
        arm = np.array([
            [cx + side * 2.0 * s, cy + 4.0 * s], [cx + side * 3.0 * s, cy + 0.25 * s],
            [cx + side * 2.35 * s, cy], [cx + side * 1.65 * s, cy + 2.8 * s],
        ])
        ax.add_patch(Polygon(arm, closed=True, facecolor=skin, edgecolor=edge, lw=0.5, zorder=4))
        leg = np.array([
            [cx + side * 0.22 * s, cy - 1.1 * s], [cx + side * 1.48 * s, cy - 1.1 * s],
            [cx + side * 1.24 * s, cy - 5.9 * s], [cx + side * 0.40 * s, cy - 5.9 * s],
        ])
        ax.add_patch(Polygon(leg, closed=True, facecolor=skin, edgecolor=edge, lw=0.5, zorder=4))
        ax.add_patch(Ellipse((cx + side * 0.90 * s, cy - 6.25 * s), 1.32 * s, 0.65 * s, facecolor=skin, edgecolor=edge, lw=0.5, zorder=4))
        # Dual wrist smartwatches (Track C)
        ax.add_patch(Ellipse((cx + side * 2.68 * s, cy + 0.35 * s), 0.92 * s, 0.95 * s, facecolor=C_PURPLE, edgecolor="white", lw=0.5, zorder=6))
        # Bilateral VGRF insoles (Track B)
        ax.add_patch(Ellipse((cx + side * 0.90 * s, cy - 6.25 * s), 0.95 * s, 0.46 * s, facecolor=C_ORANGE, edgecolor="white", lw=0.45, zorder=6))
    # Lower-back IMU belt (Track A)
    ax.add_patch(Rectangle((cx - 1.55 * s, cy + 0.12 * s), 3.10 * s, 0.58 * s, facecolor="#CBD5E1", edgecolor=edge, lw=0.4, zorder=5))
    ax.add_patch(FancyBboxPatch((cx - 0.55 * s, cy + 0.02 * s), 1.10 * s, 0.78 * s,
                                boxstyle="round,pad=0.0,rounding_size=0.14",
                                facecolor=C_BLUE, edgecolor="white", lw=0.55, zorder=6))


def render_figure1_horizontal(out_stem: Path) -> Tuple[Path, Path]:
    """Render compact horizontal 4-column architecture diagram (7.16 x 2.88 in)."""
    _apply_rc()
    fig = plt.figure(figsize=(7.16, 2.88))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40.2)
    ax.axis("off")

    # Stage outer containers (left-to-right flow)
    y_top, h_stage = 1.4, 37.6
    # a: Acquisition & Layer-1 Physics (0.7..23.5)
    _box(ax, 0.7, y_top, 22.8, h_stage, C_BG, "#94A3B8", lw=0.85, rad=0.7, zorder=1)
    ax.text(1.4, y_top + h_stage - 1.35, "a  Acquisition & Physics",
            ha="left", va="top", fontsize=6.2, fontweight="bold", color=C_SLATE, zorder=5)
    ax.text(22.75, y_top + h_stage - 1.48, "1,089 / 1,078 QC",
            ha="right", va="top", fontsize=4.45, color=C_TEAL, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", facecolor=C_TEAL_BG, edgecolor=C_TEAL, lw=0.45), zorder=5)

    # Top sub-box: human silhouette + 3 tracks
    _box(ax, 1.4, 21.8, 21.4, 13.0, "white", C_BORDER, lw=0.6, rad=0.45, zorder=2)
    _draw_silhouette(ax, 4.35, 28.4, s=0.66)
    ax.text(4.35, 22.65, "3 Sensor Sites", ha="center", va="bottom", fontsize=4.6, color=C_MUTED, zorder=5)

    tracks = [
        (31.2, C_BLUE_BG, C_BLUE, "Track A: Lower-Back IMU (100 Hz)", "Paris 260, Mob.-D 105, FoG 16"),
        (27.0, C_PURPLE_BG, C_PURPLE, "Track C: Dual Watches (100 Hz)", "PADS 469: 276 PD, 114 DD, 79 HC"),
        (22.8, C_ORANGE_BG, C_ORANGE, "Track B: VGRF Insoles (100 Hz)", "gaitpdb 165 -> gaitndd 63"),
    ]
    for yt, bg, ec, title, sub in tracks:
        _box(ax, 7.3, yt, 14.8, 3.35, bg, ec, lw=0.55, rad=0.35, zorder=3)
        ax.text(7.85, yt + 2.25, title, ha="left", va="center", fontsize=5.05, fontweight="bold", color=ec, zorder=5)
        ax.text(7.85, yt + 0.95, sub, ha="left", va="center", fontsize=4.65, color=C_SLATE, zorder=5)

    # Middle sub-box: SO(3) co-rotation + aligned stride waveform
    _box(ax, 1.4, 10.6, 21.4, 10.2, "white", C_BLUE_SEC, lw=0.6, rad=0.45, zorder=2)
    ax.text(12.1, 20.0, r"Layer 1: $\mathrm{SO}(3)$ Co-Rotation ($|\omega_V|<0.52$ rad/s)",
            ha="center", va="top", fontsize=4.8, fontweight="bold", color=C_BLUE, zorder=5)
    # Mini axes raw -> aligned
    tx, ty = 3.2, 13.5
    _arr(ax, (tx, ty), (tx + 0.65, ty + 2.4), col=C_RED, lw=0.8, hl=2.5, hw=1.4)
    _arr(ax, (tx, ty), (tx + 1.85, ty + 0.4), col=C_GREEN, lw=0.8, hl=2.5, hw=1.4)
    _arr(ax, (tx, ty), (tx - 1.0, ty + 0.9), col=C_BLUE_SEC, lw=0.8, hl=2.5, hw=1.4)
    ax.text(tx + 0.3, ty - 1.35, "Raw", ha="center", fontsize=4.6, color=C_MUTED, zorder=5)
    _arr(ax, (5.45, 14.9), (7.65, 14.9), col=C_SLATE, lw=0.8, rad=-0.25, hl=2.6, hw=1.5)
    ax.text(6.55, 16.25, r"$\mathbf{R}_{\mathrm{SO}(3)}$", ha="center", fontsize=5.2, color=C_SLATE, zorder=5)
    ax_x, ax_y = 8.95, 13.5
    _arr(ax, (ax_x, ax_y), (ax_x, ax_y + 2.55), col=C_RED, lw=0.85, hl=2.5, hw=1.4)
    _arr(ax, (ax_x, ax_y), (ax_x + 1.75, ax_y), col=C_GREEN, lw=0.85, hl=2.5, hw=1.4)
    _arr(ax, (ax_x, ax_y), (ax_x - 0.85, ax_y - 0.9), col=C_BLUE_SEC, lw=0.85, hl=2.5, hw=1.4)
    ax.text(ax_x + 0.25, ax_y + 2.5, "+V", fontsize=4.5, color=C_RED, zorder=5)
    ax.text(ax_x + 1.9, ax_y - 0.1, "+AP", fontsize=4.4, color=C_GREEN, zorder=5)
    ax.text(ax_x - 1.1, ax_y - 1.75, "+ML", fontsize=4.4, color=C_BLUE_SEC, zorder=5)
    # Mini waveform right
    wx0, wx1, wy0, wy1 = 12.6, 22.0, 12.6, 17.6
    ax.plot([wx0, wx1], [wy0, wy0], color="#94A3B8", lw=0.45, zorder=3)
    t = np.linspace(0, 2 * np.pi, 100)
    xs = wx0 + (wx1 - wx0) * (t / (2 * np.pi))
    ax.plot(xs, wy0 + (wy1 - wy0) * (0.50 + 0.34 * np.sin(2 * t - 0.4) + 0.12 * np.cos(4 * t)), color=C_BLUE, lw=0.85, zorder=4)
    ax.plot(xs, wy0 + (wy1 - wy0) * (0.46 + 0.22 * np.sin(2 * t + 0.8) - 0.10 * np.sin(t)), color=C_ORANGE, lw=0.7, ls="--", zorder=4)
    ax.text(17.3, 11.45, r"Co-rotated $\tilde{\mathbf{a}}, \tilde{\mathbf{j}}, \tilde{\boldsymbol{\omega}}$ ($9\times 1000$)", ha="center", va="bottom", fontsize=4.65, color=C_SLATE, zorder=5)

    # Bottom sub-box: Bellanca 20-Harmonic bars
    _box(ax, 1.4, 2.3, 21.4, 7.35, "white", C_TEAL, lw=0.6, rad=0.45, zorder=2)
    bx0, bx1, by0, by1 = 2.1, 12.1, 3.65, 8.65
    ax.plot([bx0, bx1], [by0, by0], color="#64748B", lw=0.45, zorder=3)
    amps = [0.35, 0.94, 0.27, 0.72, 0.22, 0.50, 0.17, 0.34, 0.14, 0.22]
    bw = (bx1 - bx0) / (len(amps) + 0.8)
    for idx, amp in enumerate(amps, 1):
        col = C_TEAL if idx % 2 == 0 else C_ORANGE
        rx = bx0 + 0.35 * bw + (idx - 1) * bw * 1.03
        ax.add_patch(Rectangle((rx, by0), bw * 0.72, amp * (by1 - by0 - 0.2), facecolor=col, edgecolor=C_SLATE, lw=0.25, zorder=4))
    ax.text(7.1, 2.65, r"Even / Odd $H_1\ldots H_{20}$", ha="center", va="bottom", fontsize=4.5, color=C_MUTED, zorder=5)
    ax.text(17.4, 7.35, "Harmonic Physics", ha="center", va="center", fontsize=5.2, fontweight="bold", color=C_TEAL, zorder=5)
    ax.text(17.4, 5.50, r"145-D: $\mathrm{HR}_V$, $\mathrm{HR}_{AP}$,", ha="center", va="center", fontsize=4.75, color=C_SLATE, zorder=5)
    ax.text(17.4, 3.85, r"$\mathrm{SI}\%$, Freeze Index", ha="center", va="center", fontsize=4.75, color=C_SLATE, zorder=5)

    # b: GeoHarmonic Five-Stream Engine (24.9..55.5)
    _box(ax, 24.9, y_top, 30.6, h_stage, C_BG, "#94A3B8", lw=0.85, rad=0.7, zorder=1)
    ax.text(25.7, y_top + h_stage - 1.35, "b  GeoHarmonic Five-Stream Engine (fp32 / fp64)",
            ha="left", va="top", fontsize=6.55, fontweight="bold", color=C_SLATE, zorder=5)

    sw = 20.1
    sx = 25.55
    streams = [
        (29.2, 5.75, C_AMBER_BG, C_AMBER, "1. SO3-SW-HNet (fp32)", r"Incep-1D+MLP, U-HSIC $\perp$ (Age, Spd)"),
        (22.65, 5.75, C_BLUE_BG, C_BLUE, "2. SO(2)-Bures-OT (fp64)", r"$9\times 9$ SPD, $|\theta|\leq 25^\circ$, ZS/U-RPA/HRA"),
        (16.1, 5.75, "#EEF4FA", C_BLUE_SEC, "3. MB-AIMNet (fp64)", "Broadband+4-band+lag AIM"),
        (9.55, 5.75, C_GREEN_BG, C_GREEN, "4. Harmonic LightGBM", "145-D Bellanca + kinematic trees"),
        (2.3, 6.45, C_PURPLE_BG, C_PURPLE, "5. PatchTST & BiTask-SFA", "RevIN 6-ch; PADS BiTask-SPD"),
    ]
    for ys, hs, bg, ec, title, desc in streams:
        _box(ax, sx, ys, sw, hs, bg, ec, lw=0.7, rad=0.4, zorder=2)
        ax.text(sx + 5.6, ys + hs * 0.68, title, ha="left", va="center", fontsize=5.0, fontweight="bold", color=ec, zorder=5)
        ax.text(sx + 5.6, ys + hs * 0.28, desc, ha="left", va="center", fontsize=4.22, color=C_SLATE, zorder=5)
        # Compact stream icon on left side (x=sx+0.7..sx+5.1)
        if title.startswith("1."):
            rng = np.random.default_rng(7)
            mat = rng.uniform(0.2, 0.92, (2, 6))
            for r in range(2):
                for c in range(6):
                    col = plt.cm.YlOrRd(mat[r, c]) if c < 4 else plt.cm.Blues(mat[r, c])
                    ax.add_patch(Rectangle((sx + 0.75 + c * 0.70, ys + 1.5 + r * 1.3), 0.68, 1.25, facecolor=col, edgecolor="white", lw=0.2, zorder=4))
            ax.plot([sx + 3.55, sx + 3.55], [ys + 1.5, ys + 4.05], color=C_SLATE, lw=0.65, zorder=5)
        elif title.startswith("2."):
            spd = np.eye(4) * 0.9 + 0.22 * np.exp(-np.abs(np.subtract.outer(np.arange(4), np.arange(4))) / 1.5)
            for r in range(4):
                for c in range(4):
                    ax.add_patch(Rectangle((sx + 0.95 + c * 0.85, ys + 1.15 + (3 - r) * 0.85), 0.83, 0.83, facecolor=plt.cm.PuBu(spd[r, c]), edgecolor="white", lw=0.18, zorder=4))
            ax.add_patch(Rectangle((sx + 0.95, ys + 1.15), 3.4, 3.4, facecolor="none", edgecolor=C_BLUE, lw=0.5, zorder=5))
        elif title.startswith("3."):
            for idx, col in enumerate(["#93C5FD", "#60A5FA", "#3B82F6", "#1D4ED8", "#0F4D92"]):
                ax.add_patch(Rectangle((sx + 0.9 + idx * 0.45, ys + 1.1 + idx * 0.35), 2.55, 2.3, facecolor=col, edgecolor="white", lw=0.35, alpha=0.92, zorder=3 + idx))
        elif title.startswith("4."):
            rx, ry = sx + 2.8, ys + 4.4
            ax.plot([rx, rx - 1.15], [ry, ry - 1.5], color=C_TEAL, lw=0.65, zorder=3)
            ax.plot([rx, rx + 1.15], [ry, ry - 1.5], color=C_TEAL, lw=0.65, zorder=3)
            ax.plot([rx - 1.15, rx - 1.75], [ry - 1.5, ry - 2.9], color=C_TEAL, lw=0.55, zorder=3)
            ax.plot([rx - 1.15, rx - 0.55], [ry - 1.5, ry - 2.9], color=C_TEAL, lw=0.55, zorder=3)
            ax.plot([rx + 1.15, rx + 0.55], [ry - 1.5, ry - 2.9], color=C_TEAL, lw=0.55, zorder=3)
            ax.plot([rx + 1.15, rx + 1.75], [ry - 1.5, ry - 2.9], color=C_TEAL, lw=0.55, zorder=3)
            for nx, ny, fcn in [(rx, ry, C_TEAL), (rx - 1.15, ry - 1.5, "white"), (rx + 1.15, ry - 1.5, "white"),
                                (rx - 1.75, ry - 2.9, "#A7F3D0"), (rx - 0.55, ry - 2.9, "#FDE68A"),
                                (rx + 0.55, ry - 2.9, "#A7F3D0"), (rx + 1.75, ry - 2.9, "#FCA5A5")]:
                ax.add_patch(Circle((nx, ny), 0.34, facecolor=fcn, edgecolor=C_TEAL, lw=0.5, zorder=5))
        else:
            for k in range(3):
                px = sx + 0.75 + k * 1.48
                py = ys + 1.65
                _box(ax, px, py, 1.25, 2.2, "white", C_PURPLE, lw=0.5, rad=0.18, zorder=4)
                txp = np.linspace(px + 0.14, px + 1.11, 16)
                ax.plot(txp, py + 1.1 + 0.55 * np.sin(np.linspace(0, 2 * np.pi, 16) + k), color=C_PURPLE, lw=0.6, zorder=5)
            _arr(ax, (sx + 1.37, ys + 4.0), (sx + 4.33, ys + 4.0), col=C_PURPLE, lw=0.55, rad=-0.35, hl=2.1, hw=1.2)

    # Vertical OOF L2 Meta-Stacker block inside Band b right
    fx, fy, fw, fh = 47.0, 2.3, 7.75, 32.65
    _box(ax, fx, fy, fw, fh, C_TEAL_BG, C_TEAL, lw=0.95, rad=0.5, zorder=3)
    ax.text(fx + fw / 2, fy + fh - 2.1, "Out-of-Fold\nL2 Stacker", ha="center", va="top", fontsize=5.35, fontweight="bold", color=C_TEAL, zorder=5)
    # 5-fold mini grid
    for f_idx in range(4):
        gy = fy + 22.8 - f_idx * 1.65
        for blk in range(5):
            bx = fx + 0.78 + blk * 1.25
            col_b = "#FCA5A5" if blk == f_idx else "#BAE6FD"
            ax.add_patch(Rectangle((bx, gy), 1.10, 1.18, facecolor=col_b, edgecolor=C_SLATE, lw=0.25, zorder=4))
    ax.text(fx + fw / 2, fy + 16.0, "5-Fold CV", ha="center", va="center", fontsize=4.65, color=C_MUTED, zorder=5)
    ax.text(fx + fw / 2, fy + 12.2, r"$\hat{p}_{\mathrm{Geo}}=\sigma(\sum_m w_m \ell_m\!+\!b)$", ha="center", va="center", fontsize=4.05, color=C_SLATE, zorder=5)
    ax.text(fx + fw / 2, fy + 9.2, r"Class-Unw. L2", ha="center", va="center", fontsize=4.55, color=C_MUTED, zorder=5)
    ax.text(fx + fw / 2, fy + 7.1, r"($C=0.15$)", ha="center", va="center", fontsize=4.75, color=C_MUTED, zorder=5)
    ax.text(fx + fw / 2, fy + 3.4, "AUC 0.838\nECE 0.028", ha="center", va="center", fontsize=5.1, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_TEAL, lw=0.55), zorder=5)

    # Arrows from 5 streams to stacker
    for ys, hs, *_ in streams:
        _arr(ax, (sx + sw, ys + hs / 2), (fx - 0.08, ys + hs / 2), col=C_TEAL, lw=0.8, hl=2.6, hw=1.5)

    # Vertical dashed red barrier: Frozen source weights
    ax.plot([56.55, 56.55], [1.4, 39.0], color=C_RED, lw=1.05, ls="--", zorder=4)
    ax.text(56.55, 20.2, "FROZEN WEIGHTS  (ZERO TARGET LABELS)",
            rotation=90, ha="center", va="center", fontsize=4.55, fontweight="bold", color=C_RED,
            bbox=dict(boxstyle="round,pad=0.16", facecolor=C_RED_BG, edgecolor=C_RED, lw=0.45), zorder=6)

    # c: CGSW Safety & XAI (57.9..81.6)
    _box(ax, 57.9, y_top, 23.7, h_stage, C_BG, "#94A3B8", lw=0.85, rad=0.7, zorder=1)
    ax.text(58.7, y_top + h_stage - 1.35, "c  CGSW Safety Wrapper & XAI",
            ha="left", va="top", fontsize=6.55, fontweight="bold", color=C_SLATE, zorder=5)

    # Layer 2a: OOD Gate
    _box(ax, 58.65, 24.4, 22.2, 10.55, C_ORANGE_BG, C_ORANGE, lw=0.75, rad=0.45, zorder=2)
    ax.text(69.75, 34.3, "Layer 2a: Open-Set OOD Gate", ha="center", va="top", fontsize=5.35, fontweight="bold", color="#9A3412", zorder=5)
    ex, ey, ew, eh = 59.35, 25.3, 6.75, 6.95
    _box(ax, ex, ey, ew, eh, "white", "#FDBA74", lw=0.5, rad=0.28, zorder=3)
    ecx, ecy = ex + ew * 0.44, ey + eh * 0.48
    ax.add_patch(Ellipse((ecx, ecy), ew * 0.54, eh * 0.58, angle=18, facecolor="#DCFCE7", edgecolor=C_GREEN, lw=0.7, ls="--", zorder=4))
    rng2 = np.random.default_rng(11)
    ax.scatter(ecx + rng2.normal(0, 0.72, 11), ecy + rng2.normal(0, 0.68, 11), s=4.5, color=C_TEAL, alpha=0.85, zorder=5)
    for ox, oy in [(ex + ew * 0.84, ey + eh * 0.82), (ex + ew * 0.82, ey + eh * 0.25), (ex + ew * 0.17, ey + eh * 0.83)]:
        ax.scatter(ox, oy, s=9.5, marker="X", color=C_RED, zorder=6)
    ax.text(73.4, 30.8, r"OOF PCA-whitened $d_M^2$", ha="center", va="center", fontsize=4.7, color=C_SLATE, zorder=5)
    ax.text(73.4, 28.65, r"Tr. A: 18-D ($\alpha_{\mathrm{out}}=10\%$)", ha="center", va="center", fontsize=4.5, color=C_MUTED, zorder=5)
    ax.text(73.4, 26.6, "Mob-D MS 50%; Tr.B HD 37% (5%)", ha="center", va="center", fontsize=3.85, fontweight="bold", color="#9A3412", zorder=5)

    # Layer 2b: Conformal Retention
    _box(ax, 58.65, 13.0, 22.2, 10.35, C_GREEN_BG, C_GREEN, lw=0.75, rad=0.45, zorder=2)
    ax.text(69.75, 22.75, r"Layer 2b: Conformal Retention ($\alpha=0.15$)", ha="center", va="top", fontsize=5.3, fontweight="bold", color=C_TEAL, zorder=5)
    routes = [
        (19.2, C_RED_BG, C_RED, r"{PD}: ~19% retained (34.0% PPV)"),
        (16.5, C_AMBER_BG, C_AMBER, r"{0,1} / OOD: ~27% specialist review"),
        (13.8, "#DCFCE7", C_TEAL, r"{Non-PD}: ~53% retained (98.6% NPV)"),
    ]
    for yr, bg, ec, lbl in routes:
        _box(ax, 59.45, yr, 20.6, 2.25, bg, ec, lw=0.5, rad=0.28, zorder=3)
        ax.text(69.75, yr + 1.12, lbl, ha="center", va="center", fontsize=4.65, color=C_SLATE, zorder=5)

    # Layer 3: Mechanistic XAI
    _box(ax, 58.65, 2.3, 22.2, 9.65, C_PURPLE_BG, C_PURPLE, lw=0.75, rad=0.45, zorder=2)
    ax.text(69.75, 11.35, "Layer 3: Mechanistic XAI & Audit", ha="center", va="top", fontsize=5.3, fontweight="bold", color=C_PURPLE, zorder=5)
    # Mini 4x4 SPD contrast
    cx, cy, csz = 59.45, 3.25, 5.4
    dR = np.array([[0.90, 0.35, 0.42, 0.50], [0.35, 0.55, 0.48, 0.40], [0.42, 0.48, 0.16, 0.46], [0.50, 0.40, 0.46, 0.72]])
    for r in range(4):
        for c in range(4):
            ax.add_patch(Rectangle((cx + c * (csz / 4), cy + (3 - r) * (csz / 4)), csz / 4, csz / 4,
                                   facecolor=plt.cm.coolwarm(dR[r, c]), edgecolor="white", lw=0.2, zorder=4))
    ax.add_patch(Rectangle((cx, cy), csz, csz, facecolor="none", edgecolor=C_PURPLE, lw=0.55, zorder=5))
    ax.text(73.1, 8.2, r"Bellanca 20-Harm. $\mathrm{HR}_V$", ha="center", va="center", fontsize=4.7, color=C_SLATE, zorder=5)
    ax.text(73.1, 6.25, r"Stance $\mathrm{SI}\%$, PADS PSD", ha="center", va="center", fontsize=4.7, color=C_SLATE, zorder=5)
    ax.text(73.1, 4.30, r"10-Bin Audit ($p\leq 0.001$)", ha="center", va="center", fontsize=4.7, fontweight="bold", color=C_PURPLE, zorder=5)

    # d: Multi-Cohort Clinical Audit (83.0..99.3)
    _box(ax, 83.0, y_top, 16.3, h_stage, C_BG, "#94A3B8", lw=0.85, rad=0.7, zorder=1)
    ax.text(83.75, y_top + h_stage - 1.35, "d  Validation & Rigor",
            ha="left", va="top", fontsize=6.55, fontweight="bold", color=C_SLATE, zorder=5)
    cards = [
        (26.9, 8.0, C_BLUE_BG, C_BLUE, "1. Track A Mimics", "AUROC 0.838 [0.76, 0.91]\nBalAcc 0.786 (Bures-OT)\nPD vs RIL 0.746 / 0.778"),
        (18.7, 7.2, C_ORANGE_BG, C_ORANGE, "2. Cross-Hospital", "XSens->Techno. 0.773\nMob.-D HRA 0.780 (HC)\nFoG-STAR OFF 18.2%"),
        (10.5, 7.2, C_PURPLE_BG, C_PURPLE, "3. Cross-Modality", "gaitndd HC 0.812 (93% S)\nPADS Move 0.831 / 0.761\n+PDNMS 0.940 / 0.820"),
        (2.3, 7.2, "white", "#475569", "4. Statistical Gates", "10-Seed 5-Fold Disjoint\n2,000x Cluster Bootstrap\nHolm DeLong, TRIPOD+AI"),
    ]
    for yc, hc, bg, ec, title, body in cards:
        _box(ax, 83.75, yc, 14.8, hc, bg, ec, lw=0.65, rad=0.4, zorder=2)
        ax.text(84.3, yc + hc - 1.05, title, ha="left", va="top", fontsize=5.15, fontweight="bold", color=ec, zorder=5)
        ax.text(84.3, yc + hc - 2.65, body, ha="left", va="top", fontsize=4.5, color=C_SLATE, linespacing=1.28, zorder=5)

    # Inter-stage horizontal connector arrows (full clean shafts!)
    _arr(ax, (23.55, 20.2), (24.85, 20.2), col=C_SLATE, lw=1.05, hl=3.2, hw=1.9)
    _arr(ax, (55.55, 20.2), (57.85, 20.2), col=C_RED, lw=1.05, hl=3.2, hw=1.9)
    _arr(ax, (81.65, 29.6), (82.95, 29.6), col=C_ORANGE, lw=0.95, hl=2.9, hw=1.7)
    _arr(ax, (81.65, 18.2), (82.95, 18.2), col=C_TEAL, lw=0.95, hl=2.9, hw=1.7)
    _arr(ax, (81.65, 7.1), (82.95, 7.1), col=C_PURPLE, lw=0.95, hl=2.9, hw=1.7)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = out_stem.with_suffix(".pdf")
    png_path = out_stem.with_suffix(".png")
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    return pdf_path, png_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    out_r = root / "results" / "paper1_gait" / "figures" / "figure1_v8_architecture_horizontal"
    out_m = root / "manuscript" / "figures" / "figure1_v8_architecture_horizontal"
    p1, g1 = render_figure1_horizontal(out_r)
    import shutil
    shutil.copy2(p1, out_m.with_suffix(".pdf"))
    shutil.copy2(g1, out_m.with_suffix(".png"))
    print("WROTE:", p1, g1)
