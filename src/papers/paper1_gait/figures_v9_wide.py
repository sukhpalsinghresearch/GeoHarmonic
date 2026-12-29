"""Horizontally expanded, high-legibility v9 figures for IEEE JBHI 8-page edition.

Preserves all verified v6/v7/v8 figures untouched and writes new v9 assets
(PDF + 300-DPI PNG) to both `manuscript/figures/` and `results/paper1_gait/figures/`:
1. figure1_v9_architecture_horizontal.{pdf,png}  (7.16 x 2.62 in, bumped fonts)
2. fig2_v9_track_a_forest_wide.{pdf,png}         (7.16 x 2.52 in, native from table2_v6 CSV)
3. fig3_v9_track_a_bcd_horiz.{pdf,png}           (lossless b & c vector crops + native d)
4. fig4_v9_conformal_abc_wide.{pdf,png}          (7.16 x 2.24 in, native from nb05 + v64 JSON)
5. fig5_v9_layer2_review_wide.{pdf,png}          (3.50 x 2.00 in, native from nb05 JSON)
"""

from __future__ import annotations

import copy
import csv
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
from PIL import Image
from pypdf import PageObject, PdfReader, PdfWriter, Transformation

# Semantic Okabe-Ito / figures4papers palette (consistent with v6/v8)
PAL = {
    "ours": "#006D5B",
    "pd": "#B64342",
    "hc": "#2E8B57",
    "neuro": "#0F4D92",
    "ortho": "#7B4B94",
    "aim": "#3775BA",
    "hnet": "#D55E00",
    "base": "#64748B",
    "grid": "#E2E8F0",
    "slate": "#1E293B",
}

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


def _apply_rc(base_size: float = 8.0) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base_size,
        "axes.titlesize": base_size + 0.6,
        "axes.titleweight": "bold",
        "axes.labelsize": base_size + 0.1,
        "xtick.labelsize": base_size - 0.3,
        "ytick.labelsize": base_size - 0.3,
        "legend.fontsize": base_size - 0.6,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 300,
    })


def _save_dual(fig: plt.Figure, out_r: Path, out_m: Path, pad_inches: float = 0.03) -> None:
    for out_stem in (out_r, out_m):
        out_stem.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=pad_inches)
        fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)


def _save_fig_exact(fig: plt.Figure, out_r: Path, out_m: Path) -> None:
    for out_stem in (out_r, out_m):
        out_stem.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_stem.with_suffix(".pdf"), dpi=300)
        fig.savefig(out_stem.with_suffix(".png"), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Figure 1: Horizontal Architecture (7.16 x 2.62 in, bumped legibility)
# ---------------------------------------------------------------------------

def _box(ax, x, y, w, h, fc, ec, lw=0.75, rad=0.55, ls="-", zorder=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    ))


def _arr(ax, p0, p1, col="#334155", lw=0.95, rad=0.0, hl=3.2, hw=1.8, zorder=6):
    ax.add_patch(FancyArrowPatch(
        p0, p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"-|>,head_length={hl},head_width={hw}",
        shrinkA=0.0, shrinkB=0.0, color=col, linewidth=lw, zorder=zorder,
    ))


def _draw_silhouette(ax, cx, cy, s=0.58):
    skin, edge = "#E2E8F0", "#475569"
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
        ax.add_patch(Ellipse((cx + side * 2.68 * s, cy + 0.35 * s), 0.92 * s, 0.95 * s, facecolor=C_PURPLE, edgecolor="white", lw=0.5, zorder=6))
        ax.add_patch(Ellipse((cx + side * 0.90 * s, cy - 6.25 * s), 0.95 * s, 0.46 * s, facecolor=C_ORANGE, edgecolor="white", lw=0.45, zorder=6))
    ax.add_patch(Rectangle((cx - 1.55 * s, cy + 0.12 * s), 3.10 * s, 0.58 * s, facecolor="#CBD5E1", edgecolor=edge, lw=0.4, zorder=5))
    ax.add_patch(FancyBboxPatch((cx - 0.55 * s, cy + 0.02 * s), 1.10 * s, 0.78 * s,
                                boxstyle="round,pad=0.0,rounding_size=0.14",
                                facecolor=C_BLUE, edgecolor="white", lw=0.55, zorder=6))


def build_figure1_v9(out_r: Path, out_m: Path) -> None:
    _apply_rc(7.2)
    fig = plt.figure(figsize=(7.16, 2.62))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36.6)
    ax.axis("off")

    y_top, h_stage = 1.0, 34.6
    # Panel a: Acquisition & Physics (0.6..24.0)
    _box(ax, 0.6, y_top, 23.4, h_stage, C_BG, "#94A3B8", lw=0.85, rad=0.65, zorder=1)
    ax.text(1.25, y_top + h_stage - 1.1, "a  Acquisition & Physics",
            ha="left", va="top", fontsize=6.5, fontweight="bold", color=C_SLATE, zorder=5)
    ax.text(23.35, y_top + h_stage - 1.25, "1,089 / 1,078 QC",
            ha="right", va="top", fontsize=4.85, color=C_TEAL, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor=C_TEAL_BG, edgecolor=C_TEAL, lw=0.45), zorder=5)

    # Top sub-box: human silhouette + 3 tracks
    _box(ax, 1.25, 19.8, 22.1, 12.1, "white", C_BORDER, lw=0.6, rad=0.42, zorder=2)
    _draw_silhouette(ax, 3.85, 26.0, s=0.60)
    ax.text(3.85, 20.55, "3 Sensor Sites", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=C_MUTED, zorder=5)

    tracks = [
        (28.35, C_BLUE_BG, C_BLUE, "Track A: LB IMU (100 Hz)", "Paris 260, Mob.-D 105, FoG 16"),
        (24.45, C_PURPLE_BG, C_PURPLE, "Track C: Watches (100 Hz)", "PADS 469 (276/114/79)"),
        (20.55, C_ORANGE_BG, C_ORANGE, "Track B: Insoles (100 Hz)", "gaitpdb 165 -> gaitndd 63"),
    ]
    for yt, bg, ec, title, sub in tracks:
        _box(ax, 6.65, yt, 16.05, 3.25, bg, ec, lw=0.55, rad=0.32, zorder=3)
        ax.text(7.2, yt + 2.15, title, ha="left", va="center", fontsize=5.35, fontweight="bold", color=ec, zorder=5)
        ax.text(7.2, yt + 0.88, sub, ha="left", va="center", fontsize=4.9, color=C_SLATE, zorder=5)

    # Middle sub-box: SO(3) co-rotation
    _box(ax, 1.25, 9.6, 22.1, 9.4, "white", C_BLUE_SEC, lw=0.6, rad=0.42, zorder=2)
    ax.text(12.3, 18.3, r"Layer 1: $\mathrm{SO}(3)$ Co-Rotation ($|\omega_V|<0.52$ rad/s)",
            ha="center", va="top", fontsize=5.1, fontweight="bold", color=C_BLUE, zorder=5)
    tx, ty = 3.1, 12.15
    _arr(ax, (tx, ty), (tx + 0.6, ty + 2.25), col=C_RED, lw=0.8, hl=2.4, hw=1.35)
    _arr(ax, (tx, ty), (tx + 1.75, ty + 0.35), col=C_GREEN, lw=0.8, hl=2.4, hw=1.35)
    _arr(ax, (tx, ty), (tx - 0.95, ty + 0.85), col=C_BLUE_SEC, lw=0.8, hl=2.4, hw=1.35)
    ax.text(tx + 0.25, ty - 1.25, "Raw", ha="center", fontsize=4.9, color=C_MUTED, zorder=5)
    _arr(ax, (5.2, 13.5), (7.35, 13.5), col=C_SLATE, lw=0.8, rad=-0.25, hl=2.5, hw=1.45)
    ax.text(6.28, 14.8, r"$\mathbf{R}_{\mathrm{SO}(3)}$", ha="center", fontsize=5.4, color=C_SLATE, zorder=5)
    ax_x, ax_y = 8.65, 12.15
    _arr(ax, (ax_x, ax_y), (ax_x, ax_y + 2.4), col=C_RED, lw=0.85, hl=2.4, hw=1.35)
    _arr(ax, (ax_x, ax_y), (ax_x + 1.65, ax_y), col=C_GREEN, lw=0.85, hl=2.4, hw=1.35)
    _arr(ax, (ax_x, ax_y), (ax_x - 0.82, ax_y - 0.85), col=C_BLUE_SEC, lw=0.85, hl=2.4, hw=1.35)
    ax.text(ax_x + 0.22, ax_y + 2.35, "+V", fontsize=4.8, color=C_RED, zorder=5)
    ax.text(ax_x + 1.8, ax_y - 0.1, "+AP", fontsize=4.7, color=C_GREEN, zorder=5)
    ax.text(ax_x - 1.05, ax_y - 1.65, "+ML", fontsize=4.7, color=C_BLUE_SEC, zorder=5)
    wx0, wx1, wy0, wy1 = 12.4, 22.5, 11.75, 16.1
    ax.plot([wx0, wx1], [wy0, wy0], color="#94A3B8", lw=0.45, zorder=3)
    t = np.linspace(0, 2 * np.pi, 100)
    xs = wx0 + (wx1 - wx0) * (t / (2 * np.pi))
    ax.plot(xs, wy0 + (wy1 - wy0) * (0.50 + 0.34 * np.sin(2 * t - 0.4) + 0.12 * np.cos(4 * t)), color=C_BLUE, lw=0.9, zorder=4)
    ax.plot(xs, wy0 + (wy1 - wy0) * (0.46 + 0.22 * np.sin(2 * t + 0.8) - 0.10 * np.sin(t)), color=C_ORANGE, lw=0.75, ls="--", zorder=4)
    ax.text(17.45, 10.3, r"Co-rotated $\tilde{\mathbf{a}},\tilde{\mathbf{j}},\tilde{\boldsymbol{\omega}}$ ($9\times 1000$)",
            ha="center", va="bottom", fontsize=4.95, color=C_SLATE, zorder=5)

    # Bottom sub-box: Bellanca 20-Harmonic bars
    _box(ax, 1.25, 1.85, 22.1, 6.95, "white", C_TEAL, lw=0.6, rad=0.42, zorder=2)
    bx0, bx1, by0, by1 = 1.9, 11.9, 3.25, 7.9
    ax.plot([bx0, bx1], [by0, by0], color="#64748B", lw=0.45, zorder=3)
    amps = [0.35, 0.94, 0.27, 0.72, 0.22, 0.50, 0.17, 0.34, 0.14, 0.22]
    bw = (bx1 - bx0) / (len(amps) + 0.8)
    for idx, amp in enumerate(amps, 1):
        col = C_TEAL if idx % 2 == 0 else C_ORANGE
        rx = bx0 + 0.35 * bw + (idx - 1) * bw * 1.03
        ax.add_patch(Rectangle((rx, by0), bw * 0.72, amp * (by1 - by0 - 0.15), facecolor=col, edgecolor=C_SLATE, lw=0.25, zorder=4))
    ax.text(6.9, 2.15, r"Even / Odd $H_1\ldots H_{20}$", ha="center", va="bottom", fontsize=4.8, color=C_MUTED, zorder=5)
    ax.text(17.6, 6.9, "Harmonic Physics", ha="center", va="center", fontsize=5.5, fontweight="bold", color=C_TEAL, zorder=5)
    ax.text(17.6, 5.05, r"145-D: $\mathrm{HR}_V$, $\mathrm{HR}_{AP}$,", ha="center", va="center", fontsize=5.0, color=C_SLATE, zorder=5)
    ax.text(17.6, 3.35, r"$\mathrm{SI}\%$, Freeze Index", ha="center", va="center", fontsize=5.0, color=C_SLATE, zorder=5)

    # Panel b: Five-Stream Engine (25.2..55.4)
    _box(ax, 25.2, y_top, 30.2, h_stage, C_BG, "#94A3B8", lw=0.85, rad=0.65, zorder=1)
    ax.text(25.9, y_top + h_stage - 1.1, "b  GeoHarmonic Five-Stream Engine (fp32 / fp64)",
            ha="left", va="top", fontsize=6.75, fontweight="bold", color=C_SLATE, zorder=5)

    sw, sx = 19.75, 25.8
    streams = [
        (26.65, 5.25, C_AMBER_BG, C_AMBER, "1. SO3-SW-HNet (fp32)", r"Incep-1D+MLP, U-HSIC $\perp$ (Age, Spd)"),
        (20.6, 5.25, C_BLUE_BG, C_BLUE, "2. SO(2)-Bures-OT (fp64)", r"$9\times 9$ SPD, $|\theta|\leq 25^\circ$, ZS/U-RPA/HRA"),
        (14.55, 5.25, "#EEF4FA", C_BLUE_SEC, "3. MB-AIMNet (fp64)", "Broadband+4-band+lag AIM"),
        (8.5, 5.25, C_GREEN_BG, C_GREEN, "4. Harmonic LightGBM", "145-D Bellanca + kinematic trees"),
        (1.85, 5.85, C_PURPLE_BG, C_PURPLE, "5. PatchTST & BiTask-SFA", "RevIN 6-ch; PADS BiTask-SPD"),
    ]
    for ys, hs, bg, ec, title, desc in streams:
        _box(ax, sx, ys, sw, hs, bg, ec, lw=0.7, rad=0.38, zorder=2)
        ax.text(sx + 5.25, ys + hs * 0.68, title, ha="left", va="center", fontsize=5.35, fontweight="bold", color=ec, zorder=5)
        ax.text(sx + 5.25, ys + hs * 0.27, desc, ha="left", va="center", fontsize=4.35 if title.startswith("1.") else 4.6, color=C_SLATE, zorder=5)
        if title.startswith("1."):
            rng = np.random.default_rng(7)
            mat = rng.uniform(0.2, 0.92, (2, 6))
            for r in range(2):
                for c in range(6):
                    col = plt.cm.YlOrRd(mat[r, c]) if c < 4 else plt.cm.Blues(mat[r, c])
                    ax.add_patch(Rectangle((sx + 0.65 + c * 0.66, ys + 1.4 + r * 1.18), 0.64, 1.14, facecolor=col, edgecolor="white", lw=0.2, zorder=4))
            ax.plot([sx + 3.29, sx + 3.29], [ys + 1.4, ys + 3.72], color=C_SLATE, lw=0.65, zorder=5)
        elif title.startswith("2."):
            spd = np.eye(4) * 0.9 + 0.22 * np.exp(-np.abs(np.subtract.outer(np.arange(4), np.arange(4))) / 1.5)
            for r in range(4):
                for c in range(4):
                    ax.add_patch(Rectangle((sx + 0.85 + c * 0.79, ys + 1.05 + (3 - r) * 0.79), 0.77, 0.77, facecolor=plt.cm.PuBu(spd[r, c]), edgecolor="white", lw=0.18, zorder=4))
            ax.add_patch(Rectangle((sx + 0.85, ys + 1.05), 3.16, 3.16, facecolor="none", edgecolor=C_BLUE, lw=0.5, zorder=5))
        elif title.startswith("3."):
            for idx, col in enumerate(["#93C5FD", "#60A5FA", "#3B82F6", "#1D4ED8", "#0F4D92"]):
                ax.add_patch(Rectangle((sx + 0.8 + idx * 0.42, ys + 1.0 + idx * 0.31), 2.38, 2.15, facecolor=col, edgecolor="white", lw=0.35, alpha=0.92, zorder=3 + idx))
        elif title.startswith("4."):
            rx, ry = sx + 2.6, ys + 4.05
            ax.plot([rx, rx - 1.05], [ry, ry - 1.38], color=C_TEAL, lw=0.65, zorder=3)
            ax.plot([rx, rx + 1.05], [ry, ry - 1.38], color=C_TEAL, lw=0.65, zorder=3)
            ax.plot([rx - 1.05, rx - 1.6], [ry - 1.38, ry - 2.65], color=C_TEAL, lw=0.55, zorder=3)
            ax.plot([rx - 1.05, rx - 0.5], [ry - 1.38, ry - 2.65], color=C_TEAL, lw=0.55, zorder=3)
            ax.plot([rx + 1.05, rx + 0.5], [ry - 1.38, ry - 2.65], color=C_TEAL, lw=0.55, zorder=3)
            ax.plot([rx + 1.05, rx + 1.6], [ry - 1.38, ry - 2.65], color=C_TEAL, lw=0.55, zorder=3)
            for nx, ny, fcn in [(rx, ry, C_TEAL), (rx - 1.05, ry - 1.38, "white"), (rx + 1.05, ry - 1.38, "white"),
                                (rx - 1.6, ry - 2.65, "#A7F3D0"), (rx - 0.5, ry - 2.65, "#FDE68A"),
                                (rx + 0.5, ry - 2.65, "#A7F3D0"), (rx + 1.6, ry - 2.65, "#FCA5A5")]:
                ax.add_patch(Circle((nx, ny), 0.31, facecolor=fcn, edgecolor=C_TEAL, lw=0.5, zorder=5))
        else:
            for k in range(3):
                px = sx + 0.65 + k * 1.38
                py = ys + 1.5
                _box(ax, px, py, 1.18, 2.05, "white", C_PURPLE, lw=0.5, rad=0.16, zorder=4)
                txp = np.linspace(px + 0.12, px + 1.06, 16)
                ax.plot(txp, py + 1.0 + 0.52 * np.sin(np.linspace(0, 2 * np.pi, 16) + k), color=C_PURPLE, lw=0.6, zorder=5)
            _arr(ax, (sx + 1.24, ys + 3.72), (sx + 4.0, ys + 3.72), col=C_PURPLE, lw=0.55, rad=-0.35, hl=2.1, hw=1.2)

    # Vertical OOF L2 Meta-Stacker block
    fx, fy, fw, fh = 46.8, 1.85, 7.95, 30.05
    _box(ax, fx, fy, fw, fh, C_TEAL_BG, C_TEAL, lw=0.95, rad=0.45, zorder=3)
    ax.text(fx + fw / 2, fy + fh - 1.65, "Out-of-Fold\nL2 Stacker", ha="center", va="top", fontsize=5.65, fontweight="bold", color=C_TEAL, zorder=5)
    for f_idx in range(4):
        gy = fy + 21.1 - f_idx * 1.52
        for blk in range(5):
            bx = fx + 0.85 + blk * 1.26
            col_b = "#FCA5A5" if blk == f_idx else "#BAE6FD"
            ax.add_patch(Rectangle((bx, gy), 1.11, 1.08, facecolor=col_b, edgecolor=C_SLATE, lw=0.25, zorder=4))
    ax.text(fx + fw / 2, fy + 14.9, "5-Fold CV", ha="center", va="center", fontsize=5.0, color=C_MUTED, zorder=5)
    ax.text(fx + fw / 2, fy + 11.4, r"$\hat{p}_{\mathrm{Geo}}=\sigma(\sum_m w_m \ell_m\!+\!b)$", ha="center", va="center", fontsize=4.35, color=C_SLATE, zorder=5)
    ax.text(fx + fw / 2, fy + 8.4, "Class-Unw. L2", ha="center", va="center", fontsize=4.9, color=C_MUTED, zorder=5)
    ax.text(fx + fw / 2, fy + 6.45, r"($C=0.15$)", ha="center", va="center", fontsize=5.0, color=C_MUTED, zorder=5)
    ax.text(fx + fw / 2, fy + 3.05, "AUC 0.838\nECE 0.028", ha="center", va="center", fontsize=5.35, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=C_TEAL, lw=0.55), zorder=5)

    for ys, hs, *_ in streams:
        _arr(ax, (sx + sw, ys + hs / 2), (fx - 0.08, ys + hs / 2), col=C_TEAL, lw=0.8, hl=2.6, hw=1.5)

    # Vertical dashed red barrier
    ax.plot([56.45, 56.45], [1.0, 35.6], color=C_RED, lw=1.05, ls="--", zorder=4)
    ax.text(56.45, 18.3, "FROZEN WEIGHTS  (ZERO TARGET LABELS)",
            rotation=90, ha="center", va="center", fontsize=4.8, fontweight="bold", color=C_RED,
            bbox=dict(boxstyle="round,pad=0.15", facecolor=C_RED_BG, edgecolor=C_RED, lw=0.45), zorder=6)

    # Panel c: CGSW Safety & XAI (57.7..81.6)
    _box(ax, 57.7, y_top, 23.9, h_stage, C_BG, "#94A3B8", lw=0.85, rad=0.65, zorder=1)
    ax.text(58.4, y_top + h_stage - 1.1, "c  CGSW Safety Wrapper & XAI",
            ha="left", va="top", fontsize=6.75, fontweight="bold", color=C_SLATE, zorder=5)

    _box(ax, 58.35, 22.15, 22.6, 9.75, C_ORANGE_BG, C_ORANGE, lw=0.75, rad=0.42, zorder=2)
    ax.text(69.65, 31.3, "Layer 2a: Open-Set OOD Gate", ha="center", va="top", fontsize=5.6, fontweight="bold", color="#9A3412", zorder=5)
    ex, ey, ew, eh = 59.0, 23.0, 6.2, 6.45
    _box(ax, ex, ey, ew, eh, "white", "#FDBA74", lw=0.5, rad=0.25, zorder=3)
    ecx, ecy = ex + ew * 0.44, ey + eh * 0.48
    ax.add_patch(Ellipse((ecx, ecy), ew * 0.54, eh * 0.58, angle=18, facecolor="#DCFCE7", edgecolor=C_GREEN, lw=0.7, ls="--", zorder=4))
    rng2 = np.random.default_rng(11)
    ax.scatter(ecx + rng2.normal(0, 0.66, 11), ecy + rng2.normal(0, 0.62, 11), s=4.5, color=C_TEAL, alpha=0.85, zorder=5)
    for ox, oy in [(ex + ew * 0.84, ey + eh * 0.82), (ex + ew * 0.82, ey + eh * 0.25), (ex + ew * 0.17, ey + eh * 0.83)]:
        ax.scatter(ox, oy, s=9.5, marker="X", color=C_RED, zorder=6)
    ax.text(72.9, 28.05, r"OOF PCA-whitened $d_M^2$", ha="center", va="center", fontsize=5.0, color=C_SLATE, zorder=5)
    ax.text(72.9, 26.05, r"Tr.A: 18-D ($\alpha_{\mathrm{out}}=10\%$)", ha="center", va="center", fontsize=4.8, color=C_MUTED, zorder=5)
    ax.text(72.9, 24.05, "Mob-D MS 50%; Tr.B HD 37% (5%)", ha="center", va="center", fontsize=4.15, fontweight="bold", color="#9A3412", zorder=5)

    _box(ax, 58.35, 11.75, 22.6, 9.5, C_GREEN_BG, C_GREEN, lw=0.75, rad=0.42, zorder=2)
    ax.text(69.65, 20.65, r"Layer 2b: Conformal Retention ($\alpha=0.15$)", ha="center", va="top", fontsize=5.55, fontweight="bold", color=C_TEAL, zorder=5)
    routes = [
        (17.25, C_RED_BG, C_RED, r"{PD}: ~19% retained (34.0% PPV)"),
        (14.8, C_AMBER_BG, C_AMBER, r"{0,1} / OOD: ~27% specialist review"),
        (12.35, "#DCFCE7", C_TEAL, r"{Non-PD}: ~53% retained (98.6% NPV)"),
    ]
    for yr, bg, ec, lbl in routes:
        _box(ax, 59.1, yr, 21.1, 2.08, bg, ec, lw=0.5, rad=0.25, zorder=3)
        ax.text(69.65, yr + 1.04, lbl, ha="center", va="center", fontsize=4.95, color=C_SLATE, zorder=5)

    _box(ax, 58.35, 1.85, 22.6, 9.0, C_PURPLE_BG, C_PURPLE, lw=0.75, rad=0.42, zorder=2)
    ax.text(69.65, 10.25, "Layer 3: Mechanistic XAI & Audit", ha="center", va="top", fontsize=5.55, fontweight="bold", color=C_PURPLE, zorder=5)
    cx, cy, csz = 59.1, 2.7, 5.05
    dR = np.array([[0.90, 0.35, 0.42, 0.50], [0.35, 0.55, 0.48, 0.40], [0.42, 0.48, 0.16, 0.46], [0.50, 0.40, 0.46, 0.72]])
    for r in range(4):
        for c in range(4):
            ax.add_patch(Rectangle((cx + c * (csz / 4), cy + (3 - r) * (csz / 4)), csz / 4, csz / 4,
                                   facecolor=plt.cm.coolwarm(dR[r, c]), edgecolor="white", lw=0.2, zorder=4))
    ax.add_patch(Rectangle((cx, cy), csz, csz, facecolor="none", edgecolor=C_PURPLE, lw=0.55, zorder=5))
    ax.text(72.7, 7.35, r"Bellanca 20-Harm. $\mathrm{HR}_V$", ha="center", va="center", fontsize=5.0, color=C_SLATE, zorder=5)
    ax.text(72.7, 5.5, r"Stance $\mathrm{SI}\%$, PADS PSD", ha="center", va="center", fontsize=5.0, color=C_SLATE, zorder=5)
    ax.text(72.7, 3.65, r"10-Bin Audit ($p\leq 0.001$)", ha="center", va="center", fontsize=5.0, fontweight="bold", color=C_PURPLE, zorder=5)

    # Panel d: Validation & Rigor (82.9..99.4)
    _box(ax, 82.9, y_top, 16.5, h_stage, C_BG, "#94A3B8", lw=0.85, rad=0.65, zorder=1)
    ax.text(83.55, y_top + h_stage - 1.1, "d  Validation & Rigor",
            ha="left", va="top", fontsize=6.75, fontweight="bold", color=C_SLATE, zorder=5)
    cards = [
        (24.7, 7.2, C_BLUE_BG, C_BLUE, "1. Track A Mimics", "AUROC 0.838 [0.76, 0.91]\nBalAcc 0.786 (Bures-OT)\nPD vs RIL 0.746 / 0.778"),
        (17.1, 6.7, C_ORANGE_BG, C_ORANGE, "2. Cross-Hospital", "XSens->Techno. 0.773\nMob.-D HRA 0.780 (HC)\nFoG-STAR OFF 18.2%"),
        (9.5, 6.7, C_PURPLE_BG, C_PURPLE, "3. Cross-Modality", "gaitndd HC 0.812 (93% S)\nPADS Move 0.831 / 0.761\n+PDNMS 0.940 / 0.820"),
        (1.85, 6.75, "white", "#475569", "4. Statistical Gates", "10-Seed 5-Fold Disjoint\n2,000x Cluster Bootstrap\nHolm DeLong, TRIPOD+AI"),
    ]
    for yc, hc, bg, ec, title, body in cards:
        _box(ax, 83.55, yc, 15.2, hc, bg, ec, lw=0.65, rad=0.38, zorder=2)
        ax.text(84.1, yc + hc - 0.9, title, ha="left", va="top", fontsize=5.35, fontweight="bold", color=ec, zorder=5)
        ax.text(84.1, yc + hc - 2.4, body, ha="left", va="top", fontsize=4.75, color=C_SLATE, linespacing=1.24, zorder=5)

    # Inter-stage arrows
    _arr(ax, (24.05, 18.3), (25.15, 18.3), col=C_SLATE, lw=1.05, hl=3.1, hw=1.8)
    _arr(ax, (55.45, 18.3), (57.65, 18.3), col=C_RED, lw=1.05, hl=3.1, hw=1.8)
    _arr(ax, (81.65, 27.0), (82.85, 27.0), col=C_ORANGE, lw=0.95, hl=2.8, hw=1.65)
    _arr(ax, (81.65, 16.5), (82.85, 16.5), col=C_TEAL, lw=0.95, hl=2.8, hw=1.65)
    _arr(ax, (81.65, 6.35), (82.85, 6.35), col=C_PURPLE, lw=0.95, hl=2.8, hw=1.65)

    _save_fig_exact(fig, out_r, out_m)


# ---------------------------------------------------------------------------
# 2. Figure 2: Full-Width Horizontal Track A Forest Plot (7.16 x 2.52 in)
# ---------------------------------------------------------------------------

def _parse_ci(s: str) -> Tuple[float, float, float]:
    nums = [float(x) for x in re.findall(r"-?\d+\.\d+", s)]
    if len(nums) >= 3:
        return nums[0], nums[1], nums[2]
    return nums[0], np.nan, np.nan


def _short_name(raw: str) -> str:
    rep = {
        "Walking Speed Only (LogReg)": "Speed Only",
        "7-Feature LogReg": "7-Feat. LogReg",
        "7-Feature LightGBM": "7-Feat. LGBM",
        "Full-Harmonic LightGBM": "Harm. LGBM",
        "MSPA-Net (2026)": "MSPA-Net",
        "G-MASA-TCN": "G-MASA-TCN",
        "Vanilla Transformer": "Vanilla Trans.",
        "MS-TCN (2-Stage)": "MS-TCN",
        "FM-FoG Backbone": "FM-FoG",
        "ResNet-1D": "ResNet-1D",
        "InceptionTime-1D": "InceptionTime",
        "InceptionTime-1D (6-Mod)": "InceptionTime",
        "PatchTST-1D (RevIN)": "PatchTST-1D",
        "SO3-SW-HNet (Ours)": "SO3-SW-HNet*",
        "SO(2)-Bures-OT (Ours)": "Bures-OT*",
        "MB-AIMNet (Ours)": "MB-AIMNet*",
        "GeoHarmonic-v6 (Ours)": "GeoHarmonic*",
    }
    return rep.get(raw, raw)


def build_figure2_forest_wide(csv_path: Path, out_r: Path, out_m: Path) -> None:
    _apply_rc(7.6)
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Plot along horizontal axis (16 models left->right, AUROC on y-axis!) -> full 7.16 in wide, crisp 7.2-8.2 pt labels!
    fig, ax = plt.subplots(figsize=(7.16, 2.52))
    x = np.arange(len(rows))

    ax.axhline(0.50, color="#6B7280", ls="--", lw=0.8, zorder=1)
    geo_auroc = _parse_ci(rows[-1]["AUROC [95% CI]"])[0]
    ax.axhline(geo_auroc, color=PAL["ours"], ls=":", lw=0.9, alpha=0.75, zorder=1)

    for i, r in enumerate(rows):
        is_ours = "Ours" in r["Model"]
        if is_ours:
            ax.axvspan(i - 0.44, i + 0.44, color="#E6F4F1", alpha=0.65, zorder=0)
        a_pt, a_lo, a_hi = _parse_ci(r["AUROC [95% CI]"])
        m_pt, m_lo, m_hi = _parse_ci(r["PD vs Mimics [95% CI]"])
        ril_pt = float(re.findall(r"-?\d+\.\d+", r["PD vs RIL (AUPRC)"])[0])

        ax.errorbar(
            i - 0.20, a_pt, yerr=[[max(0.0, a_pt - a_lo)], [max(0.0, a_hi - a_pt)]],
            fmt="o", color=PAL["ours"] if is_ours else PAL["neuro"],
            ms=4.8 if is_ours else 4.0, elinewidth=1.0, capsize=2.0, zorder=3,
        )
        ax.errorbar(
            i + 0.02, m_pt, yerr=[[max(0.0, m_pt - m_lo)], [max(0.0, m_hi - m_pt)]],
            fmt="s", color=PAL["pd"],
            ms=4.2 if is_ours else 3.6, elinewidth=0.95, capsize=1.8, zorder=3,
        )
        ax.plot(i + 0.23, ril_pt, "^", color=PAL["ortho"], ms=4.5 if is_ours else 3.8, zorder=3)

    ax.axvline(3.5, color="#CBD5E1", ls="-", lw=0.7, zorder=1)
    ax.axvline(11.5, color="#CBD5E1", ls="-", lw=0.7, zorder=1)

    labels = [_short_name(r["Model"]) for r in rows]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", rotation_mode="anchor", fontsize=7.6)
    for tick, r in zip(ax.get_xticklabels(), rows):
        if "GeoHarmonic" in r["Model"]:
            tick.set_fontweight("bold")
            tick.set_color(PAL["ours"])
        elif "Ours" in r["Model"]:
            tick.set_color(PAL["ours"])

    ax.set_xlim(-0.65, len(rows) - 0.35)
    ax.set_ylim(0.20, 0.99)
    ax.set_ylabel("Subject-Level AUROC\n(2,000-Bootstrap 95% CI)", fontsize=8.1)
    ax.tick_params(axis="y", labelsize=7.7)
    ax.grid(axis="y", color=PAL["grid"], lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    h1 = ax.plot([], [], "o", color=PAL["neuro"], ms=4.8, label="PD vs All (Baseline)")[0]
    h1b = ax.plot([], [], "o", color=PAL["ours"], ms=5.0, label="PD vs All (*Proposed)")[0]
    h2 = ax.plot([], [], "s", color=PAL["pd"], ms=4.4, label="PD vs Mimics (excl. HS)")[0]
    h3 = ax.plot([], [], "^", color=PAL["ortho"], ms=4.8, label="PD vs RIL (point est.)")[0]
    h4 = ax.plot([], [], ":", color=PAL["ours"], lw=1.3, label="GeoHarmonic (0.838)")[0]
    h5 = ax.plot([], [], "--", color="#6B7280", lw=1.0, label="Chance (0.50)")[0]
    ax.legend(
        handles=[h1, h1b, h2, h3, h4, h5],
        loc="lower center", bbox_to_anchor=(0.5, 1.02),
        ncol=6, frameon=False, fontsize=7.0, handletextpad=0.32, columnspacing=0.85,
    )

    fig.tight_layout(pad=0.35)
    _save_dual(fig, out_r, out_m, pad_inches=0.03)


# ---------------------------------------------------------------------------
# 3. Figure 3: Horizontal b, c, d Strip (lossless b, c crops + native d)
# ---------------------------------------------------------------------------

def _crop_pdf_page(src_pdf: Path, frac_box: Tuple[float, float, float, float]) -> PageObject:
    reader = PdfReader(str(src_pdf))
    page = reader.pages[0]
    w, h = float(page.mediabox.width), float(page.mediabox.height)
    x0, y0, x1, y1 = frac_box
    llx, lly, urx, ury = w * x0, h * y0, w * x1, h * y1
    new_w, new_h = urx - llx, ury - lly
    out_page = PageObject.create_blank_page(width=new_w, height=new_h)
    pc = copy.deepcopy(page)
    pc.cropbox.lower_left = (llx, lly)
    pc.cropbox.upper_right = (urx, ury)
    pc.mediabox.lower_left = (llx, lly)
    pc.mediabox.upper_right = (urx, ury)
    out_page.merge_transformed_page(pc, Transformation().translate(-llx, -lly))
    return out_page


def build_figure3_bcd_horiz(
    src_fig2_pdf: Path,
    src_fig2_png: Path,
    nb05_json: Path,
    out_r: Path,
    out_m: Path,
) -> None:
    # Exact verified boxes on figure2_v6_track_a_nature.pdf (right half)
    box_b = (0.578, 0.585, 0.996, 0.996)
    box_c = (0.578, 0.294, 0.996, 0.576)

    page_b = _crop_pdf_page(src_fig2_pdf, box_b)
    page_c = _crop_pdf_page(src_fig2_pdf, box_c)

    # Render native Panel d (Chaibub Neto 10-bin audit) at crisp 7.8-8.6 pt font!
    d5 = json.load(open(nb05_json, encoding="utf-8"))
    cn = d5["chaibub_neto_audits"]["geoharmonic_v6"]
    age_cn, spd_cn = cn["age"], cn["speed"]

    _apply_rc(8.2)
    # Match Panel c's aspect ratio closely so all 3 panels sit harmoniously across 7.16 in!
    fig_d, ax_d = plt.subplots(figsize=(2.85, 2.02))
    ax_d.text(-0.18, 1.07, "d", transform=ax_d.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
    ax_d.hist(age_cn["null_samples"], bins=22, alpha=0.48, color=PAL["neuro"], density=True, label="Age null (n=259)")
    ax_d.hist(spd_cn["null_samples"], bins=22, alpha=0.48, color=PAL["hnet"], density=True, label="Speed null (n=260)")
    obs_a, obs_s = float(age_cn["observed_auroc"]), float(spd_cn["observed_auroc"])
    ax_d.axvline(obs_a, color=PAL["ours"], lw=1.9, label=f"Obs={obs_a:.3f}/{obs_s:.3f}\n(p=0.001)")
    ax_d.set_xlabel("Permuted / Observed AUROC", fontsize=8.3)
    ax_d.set_ylabel("Density", fontsize=8.3)
    ax_d.set_title("Chaibub Neto 10-Bin Audit", loc="left", pad=6, fontsize=8.8, fontweight="bold")
    ax_d.tick_params(labelsize=7.7)
    ax_d.grid(axis="x", color=PAL["grid"], lw=0.6)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.48, -0.27), ncol=2, frameon=False, fontsize=7.2, columnspacing=0.6, handlelength=1.4)
    tmp_d_pdf = out_r.parent / "_tmp_fig3_d.pdf"
    tmp_d_png = out_r.parent / "_tmp_fig3_d.png"
    fig_d.savefig(tmp_d_pdf, bbox_inches="tight", pad_inches=0.03)
    fig_d.savefig(tmp_d_png, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig_d)
    page_d = PdfReader(str(tmp_d_pdf)).pages[0]

    # Compose side-by-side at matched height = target_h scaled cleanly to 7.16 in width
    gap_pt = 12.0
    pages = [page_b, page_c, page_d]
    # Scale each panel so all share equal height H_pt, choosing H_pt so total width = 7.16 in (515.52 pt)
    aspects = [float(p.mediabox.width) / float(p.mediabox.height) for p in pages]
    target_w_pt = 7.16 * 72.0
    target_h_pt = (target_w_pt - gap_pt * (len(pages) - 1)) / sum(aspects)
    canvas = PageObject.create_blank_page(width=target_w_pt, height=target_h_pt)

    cur_x = 0.0
    for p, asp in zip(pages, aspects):
        scale = target_h_pt / float(p.mediabox.height)
        canvas.merge_transformed_page(copy.deepcopy(p), Transformation().scale(scale, scale).translate(cur_x, 0.0))
        cur_x += asp * target_h_pt + gap_pt

    writer = PdfWriter()
    writer.add_page(canvas)
    for stem in (out_r, out_m):
        stem.parent.mkdir(parents=True, exist_ok=True)
        with open(stem.with_suffix(".pdf"), "wb") as f:
            writer.write(f)

    # Mirror PNG composition (for visual inspection)
    im2 = Image.open(src_fig2_png).convert("RGB")
    w2, h2 = im2.size
    def _crop_im(box):
        x0, y0b, x1, y1b = box
        return im2.crop((int(round(w2 * x0)), int(round(h2 * (1 - y1b))), int(round(w2 * x1)), int(round(h2 * (1 - y0b)))))
    imgs = [_crop_im(box_b), _crop_im(box_c), Image.open(tmp_d_png).convert("RGB")]
    px_w = 2148  # 7.16 * 300
    gap_px = int(round(gap_pt / 72.0 * 300))
    px_h = int(round((px_w - gap_px * 2) / sum(im.size[0] / im.size[1] for im in imgs)))
    out_im = Image.new("RGB", (px_w, px_h), (255, 255, 255))
    cx = 0
    for im in imgs:
        nw = int(round(px_h * (im.size[0] / im.size[1])))
        out_im.paste(im.resize((nw, px_h), Image.Resampling.LANCZOS), (cx, 0))
        cx += nw + gap_px
    for stem in (out_r, out_m):
        out_im.save(stem.with_suffix(".png"))

    tmp_d_pdf.unlink(missing_ok=True)
    tmp_d_png.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 4. Figure 4: Wide Conformal Selective Prediction Strip (7.16 x 2.24 in)
# ---------------------------------------------------------------------------

def build_figure4_conformal_wide(nb05_json: Path, v64_json: Path, out_r: Path, out_m: Path) -> None:
    d5 = json.load(open(nb05_json, encoding="utf-8"))
    v64 = json.load(open(v64_json, encoding="utf-8"))

    rc_a = d5["track_a_risk_coverage"]
    rc_naive = d5["track_a_naive_risk_coverage"]
    rc_b = d5["track_b_external"]["risk_coverage"]
    rc_c = v64["pads_strict_per_seed_conformal"]["strict_per_seed_risk_coverage"]

    _apply_rc(8.0)
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.18), gridspec_kw={"wspace": 0.30, "width_ratios": [1.15, 1.0, 1.0]})

    # Panel a: Track A Fold-Disjoint Conformal
    ax_a = axes[0]
    ax_a.text(-0.19, 1.06, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
    cov_a = [100.0 * r["conformal_coverage"] for r in rc_a]
    sacc_a = [100.0 * r["selective_conformal_accuracy"] for r in rc_a]
    sbal_a = [100.0 * r["selective_balanced_accuracy"] for r in rc_a]
    lo_a = [100.0 * r["selective_acc_ci_lo"] for r in rc_a]
    hi_a = [100.0 * r["selective_acc_ci_hi"] for r in rc_a]

    ax_a.fill_between(cov_a, lo_a, hi_a, color=PAL["aim"], alpha=0.16, label="95% Clopper-Pearson")
    ax_a.plot(cov_a, sbal_a, "-s", color=PAL["ours"], lw=1.8, ms=4.5, label="Conf. BalAcc")
    ax_a.plot(cov_a, sacc_a, "-o", color=PAL["aim"], lw=1.5, ms=4.0, label="Conf. Acc")
    cov_n = [100.0 * r["conformal_coverage"] for r in rc_naive]
    sbal_n = [100.0 * r["selective_balanced_accuracy"] for r in rc_naive]
    ax_a.plot(cov_n, sbal_n, "--^", color=PAL["base"], lw=1.2, ms=3.8, label="Naive Margin BalAcc")
    ax_a.axhline(72.8, color=PAL["ours"], ls=":", lw=0.95, label="Per-fold BalAcc (72.8%)")
    ax_a.axhline(78.4, color=PAL["hnet"], ls=":", lw=0.95, label="Pooled BalAcc (78.4%)")

    offsets = {0.05: (22, -16), 0.10: (-4, -24), 0.15: (2, 13), 0.20: (14, 16), 0.25: (-14, -22)}
    for r, xv, yv in zip(rc_a, cov_a, sbal_a):
        dx, dy = offsets.get(round(float(r["alpha"]), 2), (0, 10))
        ax_a.annotate(
            f"α={r['alpha']:.2f}", (xv, yv),
            xytext=(dx, dy), textcoords="offset points", ha="center",
            fontsize=6.9, fontweight="bold" if abs(r["alpha"] - 0.15) < 1e-4 else "normal",
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.55),
        )
    ax_a.set_xlabel("Coverage (% Accepted)", fontsize=8.1)
    ax_a.set_ylabel("Selective Score (%)", fontsize=8.1)
    ax_a.set_title("Track A Fold-Disjoint Conformal", loc="left", pad=6, fontsize=8.4, fontweight="bold")
    ax_a.set_xlim(28, 100)
    ax_a.set_ylim(60, 100)
    ax_a.grid(color=PAL["grid"], lw=0.55)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.26), ncol=2, frameon=False, fontsize=6.8, columnspacing=0.65, handlelength=1.4)

    # Panel b: Cross-Modality Selective Accuracy
    ax_b = axes[1]
    ax_b.text(-0.20, 1.06, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
    for rows, lbl, col, mk in [
        (rc_a, "Track A: Clinical Gait (IMU)", PAL["ours"], "o"),
        (rc_c, "Track C: PADS (Watch)", PAL["ortho"], "s"),
        (rc_b, "Track B: gaitndd (VGRF)", PAL["pd"], "^"),
    ]:
        xs = [100.0 * r["conformal_coverage"] for r in rows]
        ys = [100.0 * r["selective_conformal_accuracy"] for r in rows]
        ax_b.plot(xs, ys, f"-{mk}", color=col, lw=1.7, ms=4.5, label=lbl)
    ax_b.set_xlabel("Coverage (% Accepted)", fontsize=8.1)
    ax_b.set_ylabel("Selective Accuracy (%)", fontsize=8.1)
    ax_b.set_title("Cross-Modality Accuracy", loc="left", pad=6, fontsize=8.4, fontweight="bold")
    ax_b.set_xlim(25, 100)
    ax_b.set_ylim(24, 98)
    ax_b.grid(color=PAL["grid"], lw=0.55)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.26), ncol=1, frameon=False, fontsize=7.0, handlelength=1.5)

    # Panel c: PD Coverage & Selective PPV
    ax_c = axes[2]
    ax_c.text(-0.20, 1.06, "c", transform=ax_c.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
    alphas = [r["alpha"] for r in rc_a]
    pd_cov = [100.0 * r["n_pd_accepted"] / r["n_pos"] for r in rc_a]
    ppvs = [100.0 * r["selective_ppv"] for r in rc_a]
    ax_c.plot(alphas, pd_cov, "-o", color=PAL["pd"], lw=1.8, ms=5.0, label="PD Coverage (%)")
    ax_c.plot(alphas, ppvs, "-s", color=PAL["neuro"], lw=1.8, ms=4.8, label="Selective PPV (%)")
    ann_c = {0.05: (10, -14), 0.10: (-4, 9), 0.15: (0, 9), 0.20: (-2, 8), 0.25: (-10, -14)}
    for a, pc, r in zip(alphas, pd_cov, rc_a):
        dx, dy = ann_c.get(round(float(a), 2), (0, 8))
        ax_c.annotate(
            f"{int(r['n_pd_accepted'])}/24", (a, pc),
            xytext=(dx, dy), textcoords="offset points", ha="center",
            fontsize=7.3, fontweight="bold", color=PAL["pd"],
        )
    ax_c.set_xlabel(r"Miscoverage Level ($\alpha$)", fontsize=8.1)
    ax_c.set_ylabel("Percentage (%)", fontsize=8.1)
    ax_c.set_title("PD Coverage & PPV Audit", loc="left", pad=6, fontsize=8.4, fontweight="bold")
    ax_c.set_xticks(alphas)
    ax_c.set_xlim(0.03, 0.27)
    ax_c.set_ylim(0, 118)
    ax_c.grid(color=PAL["grid"], lw=0.55)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.48, -0.26), ncol=1, frameon=False, fontsize=7.0, handlelength=1.5)

    _save_dual(fig, out_r, out_m, pad_inches=0.03)


# ---------------------------------------------------------------------------
# 5. Figure 5: Single-Column Layer-2 Review Prioritization (3.50 x 2.00 in)
# ---------------------------------------------------------------------------

def build_figure5_review_wide(nb05_json: Path, out_r: Path, out_m: Path) -> None:
    d5 = json.load(open(nb05_json, encoding="utf-8"))
    tb = d5["track_a_triage_010"]
    order = ["HS", "PD", "CIPN", "RIL", "CVA", "ACL", "KOA", "HOA"]
    present = [g for g in order if g in tb]

    _apply_rc(8.2)
    fig, ax = plt.subplots(figsize=(3.50, 2.00))
    y = np.arange(len(present))
    cats = [
        ("correct_singleton", "Correct Singleton", PAL["hc"]),
        ("error_singleton", "Silent Error", PAL["pd"]),
        ("ambiguous", "Ambiguous {0,1}", "#F59E0B"),
    ]
    left = np.zeros(len(present))
    for ck, lbl, col in cats:
        vals = np.array([100.0 * tb[g].get(ck, 0) / max(1, sum(tb[g].values())) for g in present])
        ax.barh(y, vals, left=left, height=0.66, color=col, edgecolor=PAL["slate"], lw=0.55, label=lbl)
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels([f"{g} (n={sum(tb[g].values())})" for g in present], fontsize=7.9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Subjects Routed (%)", fontsize=8.3)
    ax.set_title(r"Layer-2 Review Prioritization ($\alpha=0.10$)", loc="left", pad=6, fontsize=8.6, fontweight="bold")
    ax.tick_params(axis="x", labelsize=7.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.27), ncol=3, frameon=False, fontsize=6.9, columnspacing=0.65, handlelength=1.2)
    _save_dual(fig, out_r, out_m, pad_inches=0.03)


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    rdir = root / "results" / "paper1_gait" / "figures"
    mdir = root / "manuscript" / "figures"
    csv_t2 = root / "PAPER1_COMPLETE_PACKAGE" / "03_tables" / "table2_v6_track_a_benchmark.csv"
    nb05 = root / "results" / "paper1_gait" / "checkpoints_audit" / "nb05_v6_full_results.json"
    v64 = root / "results" / "paper1_gait" / "v64_final_ablation_results.json"

    build_figure1_v9(rdir / "figure1_v9_architecture_horizontal", mdir / "figure1_v9_architecture_horizontal")
    build_figure2_forest_wide(csv_t2, rdir / "fig2_v9_track_a_forest_wide", mdir / "fig2_v9_track_a_forest_wide")
    build_figure3_bcd_horiz(
        mdir / "figure2_v6_track_a_nature.pdf",
        mdir / "figure2_v6_track_a_nature.png",
        nb05,
        rdir / "fig3_v9_track_a_bcd_horiz",
        mdir / "fig3_v9_track_a_bcd_horiz",
    )
    build_figure4_conformal_wide(nb05, v64, rdir / "fig4_v9_conformal_abc_wide", mdir / "fig4_v9_conformal_abc_wide")
    build_figure5_review_wide(nb05, rdir / "fig5_v9_layer2_review_wide", mdir / "fig5_v9_layer2_review_wide")

    for name in [
        "figure1_v9_architecture_horizontal",
        "fig2_v9_track_a_forest_wide",
        "fig3_v9_track_a_bcd_horiz",
        "fig4_v9_conformal_abc_wide",
        "fig5_v9_layer2_review_wide",
    ]:
        p = mdir / f"{name}.pdf"
        rd = PdfReader(str(p))
        mb = rd.pages[0].mediabox
        print(f"  {name:38s}: {float(mb.width)/72:.2f} x {float(mb.height)/72:.2f} in ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
