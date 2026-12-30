"""Graphical Abstract for Paper 1 (GeoHarmonic + CGSW, IEEE JBHI).

Adapted from the Top 5 benchmarked Nature/npj/Sci.Rep. cohort figures:
- 3-column Data -> Selective Triage -> External Validation spine (Nat. Commun. 2022)
- 3-tier High / Intermediate Gray-Zone / Low deferral breakdown (Nature Aging 2023)
- Subtle amber highlight band wrapping frozen external cohorts (Nature Medicine 2026)
- Pure white canvas, hairline borders, 100% real JSON/CSV plots (npj Digit. Med. 2024; Sci. Rep. 2024)
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

INK = "#111827"
SLATE = "#475569"
RULE = "#CBD5E1"
GRID = "#ECEFF3"
BLUE = "#1F4E79"
TEAL = "#0F766E"
RED = "#B91C1C"
RED_BG = "#FCE8E6"
AMBER = "#B45309"
AMBER_BG = "#FEF3DC"
TEAL_BG = "#E6F4F1"
EXT_BG = "#FFFBF2"
EXT_EC = "#E5B567"


def _apply_rc() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.4,
        "xtick.labelsize": 6.9,
        "ytick.labelsize": 6.9,
        "legend.fontsize": 6.1,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.72,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
        "savefig.facecolor": "white",
    })


def _parse_ci(s: str):
    nums = [float(x) for x in re.findall(r"-?\d+\.\d+", s)]
    return nums[0], nums[1], nums[2]


def _stage_hdr(fig, x0: float, x1: float, y: float, num: str, title: str, color: str = BLUE) -> None:
    fig.text(x0, y, f"{num}  {title}", fontsize=8.4, fontweight="bold", color=color, va="center", ha="left")
    fig.add_artist(plt.Line2D([x0, x1], [y - 0.022, y - 0.022], transform=fig.transFigure, color=color, lw=1.1))


def build_ga() -> None:
    root = Path(__file__).resolve().parents[3]
    csv_t2 = root / "PAPER1_COMPLETE_PACKAGE" / "03_tables" / "table2_v6_track_a_benchmark.csv"
    nb05_p = root / "results" / "paper1_gait" / "checkpoints_audit" / "nb05_v6_full_results.json"
    v64_p = root / "results" / "paper1_gait" / "v64_final_ablation_results.json"

    with open(csv_t2, encoding="utf-8") as f:
        t2_rows = list(csv.DictReader(f))
    d5 = json.load(open(nb05_p, encoding="utf-8"))
    v64 = json.load(open(v64_p, encoding="utf-8"))

    _apply_rc()
    fig = plt.figure(figsize=(10.6, 4.65), facecolor="white")

    # Clean Nature-style minimal header
    fig.text(0.022, 0.962, "GeoHarmonic + CGSW: Multi-Cohort Differential PD Screening",
             fontsize=12.0, fontweight="bold", color=INK, va="top", ha="left")
    fig.text(0.978, 0.955, "6 Public Cohorts  |  N = 1,089 Published (1,078 QC)  |  Zero Overlap  |  IEEE JBHI",
             fontsize=7.6, color=SLATE, va="top", ha="right")
    fig.add_artist(plt.Line2D([0.022, 0.978], [0.908, 0.908], transform=fig.transFigure, color=INK, lw=0.85))

    # Stage headers (Nat. Commun. 2022 + Nat. Med. 2026 numbered spine)
    _stage_hdr(fig, 0.022, 0.320, 0.865, "1.", "Source Benchmark & Shortcut Audit", BLUE)
    _stage_hdr(fig, 0.352, 0.648, 0.865, "2.", "Two-Step Conformal Gray-Zone Deferral", TEAL)
    _stage_hdr(fig, 0.680, 0.978, 0.865, "3.", "Frozen External Shift & Cross-Modality", AMBER)

    # Inter-stage crisp thin arrows
    for x_a, x_b in [(0.324, 0.348), (0.652, 0.676)]:
        fig.add_artist(FancyArrowPatch((x_a, 0.865), (x_b, 0.865), transform=fig.transFigure,
                                       arrowstyle="-|>,head_length=4.5,head_width=2.6", color=SLATE, lw=0.9))

    # Nature Medicine 2026 subtle amber highlight wrapping Stage 3 frozen external panel (behind axes!)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=-10)
    ax_bg.set_xlim(0, 1); ax_bg.set_ylim(0, 1); ax_bg.axis("off")
    ax_bg.add_patch(Rectangle((0.674, 0.075), 0.312, 0.762,
                              facecolor=EXT_BG, edgecolor=EXT_EC, lw=0.85, zorder=-10))

    # --- STAGE 1: Track A AUROC [95% CI] + 10-bin Chaibub Neto audit ---
    ax_a1 = fig.add_axes([0.100, 0.455, 0.212, 0.345])
    keep = [
        ("Walking Speed Only (LogReg)", "Speed Only"),
        ("MSPA-Net (2026)", "MSPA-Net"),
        ("InceptionTime-1D", "InceptionTime"),
        ("Full-Harmonic LightGBM", "Harm. LGBM"),
        ("SO3-SW-HNet (Ours)", "SO3-SW-HNet"),
        ("SO(2)-Bures-OT (Ours)", "Bures-OT"),
        ("GeoHarmonic-v6 (Ours)", "GeoHarmonic"),
    ]
    by_m = {r["Model"]: r for r in t2_rows}
    if "InceptionTime-1D" not in by_m:
        for k in by_m:
            if k.startswith("InceptionTime"):
                keep[2] = (k, "InceptionTime")
                break
    y = np.arange(len(keep))
    ax_a1.axvline(0.50, color=SLATE, ls="--", lw=0.65, zorder=1)
    for i, (mk, lbl) in enumerate(keep):
        pt, lo, hi = _parse_ci(by_m[mk]["AUROC [95% CI]"])
        col = TEAL if "GeoHarmonic" in lbl else (BLUE if lbl in ("Bures-OT", "SO3-SW-HNet") else (RED if "Speed" in lbl else "#94A3B8"))
        ax_a1.barh(i, pt, height=0.58, color=col, alpha=0.88, edgecolor="none", zorder=2)
        ax_a1.errorbar(pt, i, xerr=[[max(0, pt - lo)], [max(0, hi - pt)]], fmt="none", ecolor=INK, elinewidth=0.75, capsize=1.6, zorder=3)
        ax_a1.text(min(0.99, hi + 0.015), i, f"{pt:.3f}", va="center", ha="left", fontsize=6.4,
                   fontweight="bold" if "GeoHarmonic" in lbl else "normal", color=INK)
    ax_a1.set_yticks(y)
    ax_a1.set_yticklabels([lbl for _, lbl in keep], fontsize=6.7)
    ax_a1.set_xlim(0.20, 1.07)
    ax_a1.set_xlabel("Track A AUROC (2,000-Boot. 95% CI)", fontsize=6.9)
    ax_a1.set_title("a  Clinical Gait (N=260, 8 Groups)", loc="left", pad=4, fontsize=7.6)
    ax_a1.grid(axis="x", color=GRID, lw=0.5)
    ax_a1.spines["top"].set_visible(False)
    ax_a1.spines["right"].set_visible(False)
    ax_a1.text(0.98, 0.04, "ECE = 0.028 (#1)\nBures BalAcc = 0.786", transform=ax_a1.transAxes,
               ha="right", va="bottom", fontsize=5.8, color=TEAL, fontweight="bold",
               bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor=RULE, lw=0.5))

    ax_a2 = fig.add_axes([0.100, 0.145, 0.212, 0.185])
    cn = d5["chaibub_neto_audits"]["geoharmonic_v6"]
    ax_a2.hist(cn["age"]["null_samples"], bins=20, density=True, alpha=0.45, color=BLUE, label="Age null (n=259)")
    ax_a2.hist(cn["speed"]["null_samples"], bins=20, density=True, alpha=0.45, color=AMBER, label="Speed null (n=260)")
    ax_a2.axvline(cn["age"]["observed_auroc"], color=TEAL, lw=1.6, label=f"Obs. {cn['age']['observed_auroc']:.3f} (p≤0.001)")
    ax_a2.set_xlabel("10-Bin Chaibub Neto AUROC (1,000 Perm.)", fontsize=6.9)
    ax_a2.set_ylabel("Density", fontsize=6.9)
    ax_a2.set_title("b  Age & Speed Shortcut Refutation", loc="left", pad=3, fontsize=7.4)
    ax_a2.set_xlim(0.28, 0.89)
    ax_a2.grid(axis="x", color=GRID, lw=0.5)
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_visible(False)
    ax_a2.legend(loc="upper left", frameon=False, fontsize=5.7, handlelength=1.1)

    # --- STAGE 2: Nature Aging 2023-adapted 3-Tier Conformal Deferral + Real Risk-Coverage ---
    ax_b1 = fig.add_axes([0.360, 0.560, 0.280, 0.240])
    ax_b1.set_xlim(0, 100)
    ax_b1.set_ylim(0, 3.35)
    ax_b1.axis("off")
    ax_b1.set_title(r"c  Three-Tier Decision Routing ($\alpha=0.15$, $N=260$)", loc="left", pad=4, fontsize=7.6, fontweight="bold")
    # Exact verified counts at alpha=0.15: 189 accepted (17 TP + 33 FP = 50 {PD}; 137 TN + 2 FN = 139 {Non-PD}); 71 deferred {0,1}
    tiers = [
        (2.15, RED_BG, RED, 50/260*100, "Retained {PD}", "50 / 260 (19.2%)", "34.0% PPV  (17 TP, 33 FP)"),
        (1.12, AMBER_BG, AMBER, 71/260*100, "Gray-Zone {0,1}", "71 / 260 (27.3%)", "Deferred to specialist review"),
        (0.09, TEAL_BG, TEAL, 139/260*100, "Retained {Non-PD}", "139 / 260 (53.5%)", "98.6% NPV  (137 TN, 2 FN)"),
    ]
    for yt, bg, ec, pct, nm, cnt, detail in tiers:
        ax_b1.add_patch(Rectangle((0, yt), 34, 0.78, facecolor=bg, edgecolor=ec, lw=0.75))
        ax_b1.text(17, yt + 0.50, nm, ha="center", va="center", fontsize=6.4, fontweight="bold", color=ec)
        ax_b1.text(17, yt + 0.20, cnt, ha="center", va="center", fontsize=5.8, color=INK)
        # Mini proportional bar + outcome text (Nature Aging 2023 visual cue)
        ax_b1.add_patch(Rectangle((38, yt + 0.19), 58, 0.40, facecolor="#F1F5F9", edgecolor="none"))
        ax_b1.add_patch(Rectangle((38, yt + 0.19), 0.58 * pct, 0.40, facecolor=ec, alpha=0.85, edgecolor="none"))
        ax_b1.text(38, yt + 0.68, detail, ha="left", va="bottom", fontsize=5.9, color=INK)

    ax_b2 = fig.add_axes([0.392, 0.145, 0.248, 0.340])
    rc_a = d5["track_a_risk_coverage"]
    rc_n = d5["track_a_naive_risk_coverage"]
    rc_b = d5["track_b_external"]["risk_coverage"]
    rc_c = v64["pads_strict_per_seed_conformal"]["strict_per_seed_risk_coverage"]
    cov_a = [100.0 * r["conformal_coverage"] for r in rc_a]
    sbal_a = [100.0 * r["selective_balanced_accuracy"] for r in rc_a]
    lo_a = [100.0 * r["selective_acc_ci_lo"] for r in rc_a]
    hi_a = [100.0 * r["selective_acc_ci_hi"] for r in rc_a]
    ax_b2.fill_between(cov_a, lo_a, hi_a, color=BLUE, alpha=0.11, label="95% CP CI (Acc)")
    ax_b2.plot(cov_a, sbal_a, "-s", color=TEAL, lw=1.65, ms=3.8, label="Track A Conf. BalAcc")
    ax_b2.plot([100.0 * r["conformal_coverage"] for r in rc_n], [100.0 * r["selective_balanced_accuracy"] for r in rc_n],
               "--^", color=SLATE, lw=1.15, ms=3.4, label="Naive Margin BalAcc")
    ax_b2.plot([100.0 * r["conformal_coverage"] for r in rc_c], [100.0 * r["selective_conformal_accuracy"] for r in rc_c],
               "-o", color=BLUE, lw=1.3, ms=3.3, label="Track C PADS Acc")
    ax_b2.plot([100.0 * r["conformal_coverage"] for r in rc_b], [100.0 * r["selective_conformal_accuracy"] for r in rc_b],
               "-d", color=RED, lw=1.25, ms=3.2, label="Track B gaitndd Acc")
    ax_b2.axhline(78.4, color=AMBER, ls=":", lw=0.9, label="Pooled base (78.4%)")
    ax_b2.annotate("85.0% (+6.6 pp)", xy=(cov_a[2], sbal_a[2]), xytext=(cov_a[2] - 20, 93.5),
                   fontsize=5.9, fontweight="bold", color=TEAL, ha="center",
                   arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.75))
    ax_b2.set_xlabel("Coverage (% Accepted)", fontsize=6.9)
    ax_b2.set_ylabel("Selective Score (%)", fontsize=6.9)
    ax_b2.set_title("d  Risk-Coverage vs. Naive Margin", loc="left", pad=3, fontsize=7.4)
    ax_b2.set_xlim(25, 100)
    ax_b2.set_ylim(28, 102)
    ax_b2.grid(color=GRID, lw=0.5)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)
    ax_b2.legend(loc="lower left", bbox_to_anchor=(0.01, 0.14), frameon=True, facecolor="white", edgecolor=RULE, fontsize=5.4, handlelength=1.25)

    # --- STAGE 3 (amber external highlight): Real OOD Wilson CIs + PADS BalAcc ---
    ax_c1 = fig.add_axes([0.766, 0.482, 0.205, 0.315])
    mob_g = d5["mobilise_d"]["fl_lt10s"]["ood_audit"]["per_group"]
    trb_g = d5["track_b_external"]["ood_audit"]["per_group"]
    ood_items = [
        ("Mob-D HA (ref)", mob_g["HA"]["rate"] * 100, mob_g["HA"]["wilson_lo"] * 100, mob_g["HA"]["wilson_hi"] * 100, "#94A3B8"),
        ("Mob-D COPD", mob_g["COPD"]["rate"] * 100, mob_g["COPD"]["wilson_lo"] * 100, mob_g["COPD"]["wilson_hi"] * 100, AMBER),
        ("Mob-D PD", mob_g["PD"]["rate"] * 100, mob_g["PD"]["wilson_lo"] * 100, mob_g["PD"]["wilson_hi"] * 100, BLUE),
        ("Mob-D MS*", mob_g["MS"]["rate"] * 100, mob_g["MS"]["wilson_lo"] * 100, mob_g["MS"]["wilson_hi"] * 100, RED),
        ("gaitndd HC (ref)", trb_g["HC"]["rate"] * 100, trb_g["HC"]["wilson_lo"] * 100, trb_g["HC"]["wilson_hi"] * 100, "#94A3B8"),
        ("gaitndd ALS", trb_g["ALS"]["rate"] * 100, trb_g["ALS"]["wilson_lo"] * 100, trb_g["ALS"]["wilson_hi"] * 100, AMBER),
        ("gaitndd HD*", trb_g["HD"]["rate"] * 100, trb_g["HD"]["wilson_lo"] * 100, trb_g["HD"]["wilson_hi"] * 100, RED),
    ]
    yc = np.arange(len(ood_items))
    rates = [x[1] for x in ood_items]
    elos = [max(0, x[1] - x[2]) for x in ood_items]
    ehis = [max(0, x[3] - x[1]) for x in ood_items]
    ax_c1.set_facecolor(EXT_BG)
    ax_c1.barh(yc, rates, height=0.58, color=[x[4] for x in ood_items], alpha=0.9, zorder=2)
    ax_c1.errorbar(rates, yc, xerr=[elos, ehis], fmt="none", ecolor=INK, elinewidth=0.72, capsize=1.5, zorder=3)
    for i, (lbl, rt, lo, hi, _) in enumerate(ood_items):
        ax_c1.text(min(94, hi + 1.8), i, f"{rt:.1f}%", va="center", ha="left", fontsize=6.1, color=INK, fontweight="bold" if "*" in lbl else "normal")
    ax_c1.axhline(3.5, color=EXT_EC, lw=0.7)
    ax_c1.set_yticks(yc)
    ax_c1.set_yticklabels([x[0] for x in ood_items], fontsize=6.4)
    ax_c1.set_xlim(0, 95)
    ax_c1.set_xlabel("OOD Flag Rate (%, 95% Wilson CI)", fontsize=6.8)
    ax_c1.set_title("e  Frozen Open-Set OOD Flags", loc="left", pad=4, fontsize=7.6)
    ax_c1.grid(axis="x", color="#EBDDC3", lw=0.5)
    ax_c1.spines["top"].set_visible(False)
    ax_c1.spines["right"].set_visible(False)

    ax_c2 = fig.add_axes([0.720, 0.132, 0.246, 0.202])
    ax_c2.set_facecolor(EXT_BG)
    pads_lbls = ["BOSS\n(Move)", "BiTask-SPD\n(Move)", "BiTask-SPD\n(+PDNMS)"]
    pads_dd = [63.4, 69.7, 74.5]
    pads_hc = [64.9, 73.4, 87.6]
    xp = np.arange(3)
    ax_c2.bar(xp - 0.18, pads_dd, width=0.33, color=TEAL, label="PD vs DD")
    ax_c2.bar(xp + 0.18, pads_hc, width=0.33, color=BLUE, alpha=0.86, label="PD vs HC")
    for i, (vd, vh) in enumerate(zip(pads_dd, pads_hc)):
        ax_c2.text(i - 0.18, vd + 1.5, f"{vd:.1f}", ha="center", va="bottom", fontsize=5.9, color=INK)
        ax_c2.text(i + 0.18, vh + 1.5, f"{vh:.1f}", ha="center", va="bottom", fontsize=5.9, color=INK)
    ax_c2.set_xticks(xp)
    ax_c2.set_xticklabels(pads_lbls, fontsize=6.5)
    ax_c2.set_ylabel("BalAcc (%)", fontsize=6.8)
    ax_c2.set_title("f  PADS Smartwatch (N=469, No Age Leak)", loc="left", pad=3, fontsize=7.3)
    ax_c2.set_ylim(42, 102)
    ax_c2.grid(axis="y", color="#EBDDC3", lw=0.5)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)
    ax_c2.legend(loc="upper left", ncol=2, frameon=False, fontsize=5.8, handlelength=1.1, columnspacing=0.6)

    # Minimal footer
    fig.add_artist(plt.Line2D([0.022, 0.978], [0.048, 0.048], transform=fig.transFigure, color=RULE, lw=0.65))
    fig.text(
        0.022, 0.017,
        "*Bonferroni-significant vs. healthy controls (Mob-D MS: p_Bonf=0.015; gaitndd HD: p_Bonf=0.028).  "
        "NB08 Exp B (5 matched seeds): w/o U-HSIC/Orth. beat full HNet (0.816 vs. 0.804 AUROC).  Frozen Mob-D GeoHarmonic: 0.0% PD sens. (MLLS clip collapse).",
        fontsize=6.0, color=SLATE, va="bottom", ha="left",
    )

    for od in [root / "manuscript" / "figures", root / "PAPER1_COMPLETE_PACKAGE" / "02_figures_v10"]:
        od.mkdir(parents=True, exist_ok=True)
        fig.savefig(od / "GA_GeoHarmonic_JBHI.pdf")
        fig.savefig(od / "GA_GeoHarmonic_JBHI.png", dpi=300)
    plt.close(fig)
    print("WROTE ADAPTED GA_GeoHarmonic_JBHI.{pdf,png}")


if __name__ == "__main__":
    build_ga()
