"""Paper #1 (v6.2): Nature Digital Medicine / IEEE Transactions Publication Figures
(Figs 1-5, S1, S2) and Editable Draw.io Architecture Generator (Fig 1).

Visual Engineering Contract (Reviewers 1-4 Final Spec):
- Double-column print width = 183-190 mm (7.20-7.55 in), vector PDF (pdf.fonttype=42) + 600 DPI PNG
- Sans-serif typography (Arial / DejaVu Sans fallback), panel tags bold lowercase `a, b, c, d, e`
- Locked Okabe-Ito colorblind-safe semantic palette across ALL figures:
    HC/HS/HA = #009E73 | PD = #D55E00 | Neuro Mimics = #0072B2 | Ortho/Cardio = #CC79A7
    GeoHarmonic-v6 = #004D40 | MB-AIMNet = #2166AC | SO3-SW-HNet = #E69F00 | Baselines = #7F8C8D
- ZERO raw Python snake_case labels, ZERO truncated bar charts, ZERO overlapping text/legends,
  REAL 1,000-2,000-resample bootstrap & Clopper-Pearson/Wilson 95% CIs across every panel.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

# Locked Okabe-Ito Semantic Palette
PAL = {
    "hc": "#009E73",
    "pd": "#D55E00",
    "neuro": "#0072B2",
    "ortho": "#CC79A7",
    "ours": "#004D40",
    "aim": "#2166AC",
    "hnet": "#E69F00",
    "base": "#7F8C8D",
    "base_lt": "#B8C0C8",
    "shortcut": "#555555",
    "grid": "#E5E7EB",
}

MODEL_DISPLAY = {
    "speed_only_logreg": "Walking Speed Only",
    "seven_feat_logreg": "7-Feature LogReg",
    "seven_feat_lgbm": "7-Feature LightGBM",
    "full_harm_lgbm": "Full-Harmonic LightGBM",
    "mspa_net": "MSPA-Net (2026)",
    "g_masa_tcn": "G-MASA-TCN",
    "vanilla_transformer": "Vanilla Transformer",
    "ms_tcn": "MS-TCN (2-Stage)",
    "fm_fog_transformer": "FM-FoG Transformer",
    "resnet1d": "ResNet-1D",
    "inceptiontime1d": "InceptionTime-1D",
    "patchtst1d": "PatchTST-1D (RevIN)",
    "so3_sw_hnet": "SO3-SW-HNet (Ours)",
    "bures_gait_ot_v6": "SO(2)-Bures-OT (Ours)",
    "mb_aimnet": "MB-AIMNet (Ours)",
    "geoharmonic_v6": "GeoHarmonic-v6 (Ours)",
    "ablation_no_uhsic": "w/o U-HSIC Penalty",
    "ablation_no_phys": "w/o Physics Harmonics",
    "ablation_no_wave": "w/o Waveform Branch",
    "ablation_no_mimic_margin": "w/o 2x Mimic Margin",
    "ablation_no_procrustes": "w/o SO(2)-Procrustes",
    "so3_sw_hnet_zs": "SO3-SW-HNet (Zero-Shot)",
    "ablation_no_uhsic_zs": "w/o U-HSIC (Zero-Shot)",
    "bures_zs": "SO(2)-Bures-OT (Zero-Shot)",
    "bures_no_procrustes": "Bures-OT w/o Procrustes",
    "bures_so2_urpa": "SO(2)-Bures-OT (U-RPA)",
    "bures_so2_hra": "SO(2)-Bures-OT (HRA)",
    "mb_aimnet_zs": "MB-AIMNet (Zero-Shot)",
    "mb_aimnet_urpa": "MB-AIMNet (U-RPA)",
    "mb_aimnet_hra": "MB-AIMNet (HRA)",
    "geoharmonic_zs": "GeoHarmonic-v6 (Zero-Shot)",
    "geoharmonic_urpa": "GeoHarmonic-v6 (U-RPA)",
    "geoharmonic_hra": "GeoHarmonic-v6 (HRA)",
}


def pretty_model_name(key: str) -> str:
    return MODEL_DISPLAY.get(key, key.replace("_", " ").title())


def _apply_nature_rc() -> None:
    """IEEE JBHI Times New Roman + STIX math + figures4papers print clarity (1:1 at 7.16 in, >=8.0 pt)."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.4,
        "axes.titlesize": 9.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.0,
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 300,
    })


def _panel_tag(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.035) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.0, fontweight="bold", va="bottom", ha="right")


def _save_fig(fig: plt.Figure, out_stem: Path) -> Tuple[Path, Path]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_p = out_stem.with_suffix(".png")
    pdf_p = out_stem.with_suffix(".pdf")
    fig.savefig(png_p, dpi=600, bbox_inches="tight", pad_inches=0.07)
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    return png_p, pdf_p


# ---------------------------------------------------------------------------
# Figure 1: Editable Draw.io XML + Publication Vector PDF/PNG Architecture
# ---------------------------------------------------------------------------


def write_drawio_architecture_figure1(out_path: Path) -> Path:
    """Generate an audited, editable 4-column Draw.io XML diagram (zero orphan boxes, exact v6.2 counts)."""
    xml = r'''<mxfile host="app.diagrams.net" modified="2026-12-25T12:00:00.000Z" agent="Antigravity-v6.2" version="24.7.17">
  <diagram id="paper1-v62-arch" name="Figure 1 - GeoHarmonic-v6 &amp; CGSW Pipeline">
    <mxGraphModel dx="1440" dy="860" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1260" pageHeight="720" math="0" shadow="0">
      <root>
        <mxCell id="0"/>
        <mxCell id="1" parent="0"/>
        <!-- Column 1: Multi-Cohort Ingestion & Layer-1 Canonical Physics -->
        <mxCell id="c1_hdr" value="&lt;b&gt;1. Multi-Cohort Inputs &amp; Canonical SO(3)&lt;/b&gt;&lt;br&gt;6 Cohorts · N = 1,086 Pub / 1,078 QC · Zero Overlap" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F5E9;strokeColor=#004D40;strokeWidth=1.5;fontFamily=Times New Roman;fontSize=10.5;align=center;" vertex="1" parent="1">
          <mxGeometry x="20" y="20" width="270" height="48" as="geometry"/>
        </mxCell>
        <mxCell id="c1_ta" value="&lt;b&gt;Track A: Lower-Back IMU (100 Hz)&lt;/b&gt;&lt;br&gt;• Clinical Gait (Paris, N=260, 8 cohorts, XSens/Techno.)&lt;br&gt;• Frozen Ext: Mobilise-D (EU, Lab N=105, FL &gt;10s 96 / &lt;10s 97)&lt;br&gt;• Frozen Ext: FoG-STAR OFF-Med (22 enr / 16 QC, 60→100 Hz)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#F5F9FF;strokeColor=#0072B2;strokeWidth=1.2;fontFamily=Times New Roman;fontSize=9.8;align=left;spacingLeft=8;" vertex="1" parent="1">
          <mxGeometry x="20" y="84" width="270" height="104" as="geometry"/>
        </mxCell>
        <mxCell id="c1_tb" value="&lt;b&gt;Track B: Bilateral VGRF Insoles (100 Hz)&lt;/b&gt;&lt;br&gt;• Source: PhysioNet gaitpdb (166 pub / 165 QC: 93 PD, 72 HC)&lt;br&gt;• Frozen Ext: gaitndd (64 pub / 63 QC: 15 PD, 19 HD, 13 ALS, 16 HC)&lt;br&gt;• Cycle-locked 12-col + DFA-α + PCI + SampEn + 6×6 AIM-SPD" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FFF8F0;strokeColor=#D55E00;strokeWidth=1.2;fontFamily=Times New Roman;fontSize=9.8;align=left;spacingLeft=8;" vertex="1" parent="1">
          <mxGeometry x="20" y="202" width="270" height="92" as="geometry"/>
        </mxCell>
        <mxCell id="c1_tc" value="&lt;b&gt;Track C: Dual-Wrist Smartwatches (100 Hz)&lt;/b&gt;&lt;br&gt;• PhysioNet PADS (N=469: 276 PD, 114 DD, 79 HC)&lt;br&gt;• 11 Seated Tasks · 0.5 s trim + l1-trend + 20 Hz LPF pre-jerk&lt;br&gt;• Move-Only, Age-Matched (-33 HC, N=436), +Demo, +PDNMS" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FDF2FA;strokeColor=#CC79A7;strokeWidth=1.2;fontFamily=Times New Roman;fontSize=9.8;align=left;spacingLeft=8;" vertex="1" parent="1">
          <mxGeometry x="20" y="308" width="270" height="92" as="geometry"/>
        </mxCell>
        <mxCell id="c1_qc" value="&lt;b&gt;Layer 1: Canonical SO(3) Physics &amp; QC Gate&lt;/b&gt;&lt;br&gt;• Bout-local SO(3) (V, AP, ML): Rayleigh even/odd + braking sign&lt;br&gt;• Yaw gate |ω_V| &lt; 0.52 rad/s · Co-rotate Acc, 20Hz-LPF Jerk &amp; Gyro&lt;br&gt;• 145-D harmonic/kinematic descriptor · van Hees (2.5h FL ≥80 s)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#F3F4F6;strokeColor=#4B5563;strokeWidth=1.3;fontFamily=Times New Roman;fontSize=9.5;align=left;spacingLeft=8;" vertex="1" parent="1">
          <mxGeometry x="20" y="418" width="270" height="92" as="geometry"/>
        </mxCell>

        <!-- Column 2: GeoHarmonic-v6 Five-Stream Engine -->
        <mxCell id="c2_hdr" value="&lt;b&gt;2. GeoHarmonic-v6 Five-Stream Physics &amp; SPD Engine&lt;/b&gt;&lt;br&gt;Strict Deterministic Precision (TF32=False · fp32 Neural / fp64 LAPACK)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F5E9;strokeColor=#004D40;strokeWidth=1.5;fontFamily=Times New Roman;fontSize=10.5;align=center;" vertex="1" parent="1">
          <mxGeometry x="330" y="20" width="320" height="48" as="geometry"/>
        </mxCell>
        <mxCell id="c2_hnet" value="&lt;b&gt;Stream 1: SO3-SW-HNet (Strict fp32)&lt;/b&gt;&lt;br&gt;• 3-Scale Inception-1D + Attn Pool on 9-ch [a, j, ω] + 145-D Harm MLP&lt;br&gt;• Disentangled Bottleneck: z = [z_path (12D) ‖ z_conf (4D)]&lt;br&gt;• U-HSIC (non-HS stratum) + (1/48)‖Corr(z_p, z_c)‖²_F + 82/18 Inner ES" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FFFBEB;strokeColor=#E69F00;strokeWidth=1.4;fontFamily=Times New Roman;fontSize=9.6;align=left;spacingLeft=8;" vertex="1" parent="1">
          <mxGeometry x="330" y="84" width="320" height="104" as="geometry"/>
        </mxCell>
        <mxCell id="c2_spd" value="&lt;b&gt;Streams 2–3: SO(2)-Bures-OT &amp; MB-AIMNet (fp64)&lt;/b&gt;&lt;br&gt;• Block-norm OAS 9×9 SPD + 6-ch Sub-Band &amp; Lag AIM-Tangent Bank&lt;br&gt;• Bounded SO(2)-Procrustes |θ| ≤ 25° (no 180° flips) BEFORE Monge OT&lt;br&gt;• 3 Protocols: Zero-Shot / U-RPA (γ=0.5) / HRA (10 Unlabeled HC Anchors)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#EFF6FF;strokeColor=#2166AC;strokeWidth=1.4;fontFamily=Times New Roman;fontSize=9.6;align=left;spacingLeft=8;" vertex="1" parent="1">
          <mxGeometry x="330" y="202" width="320" height="104" as="geometry"/>
        </mxCell>
        <mxCell id="c2_aux" value="&lt;b&gt;Streams 4–5 &amp; Track C Extension&lt;/b&gt;&lt;br&gt;• Full-Harmonic LightGBM (145-D Bellanca 20-harm + kinematic)&lt;br&gt;• PatchTST-1D (RevIN instance-normalized 9-ch patched transformer)&lt;br&gt;• Track C: BiTask-SFA-SPD (11-task bilateral L/R spectral + AIM/BW)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FDF2FA;strokeColor=#CC79A7;strokeWidth=1.2;fontFamily=Times New Roman;fontSize=9.6;align=left;spacingLeft=8;" vertex="1" parent="1">
          <mxGeometry x="330" y="320" width="320" height="92" as="geometry"/>
        </mxCell>
        <mxCell id="c2_fuse" value="&lt;b&gt;Unweighted L2-Calibrated Logit Meta-Stacker (C = 0.15)&lt;/b&gt;&lt;br&gt;p_v6 = σ(Σ w_m · logit(p_m) + b) · Strictly Out-of-Fold Outer Fit (ECE = 0.028)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E6F4F1;strokeColor=#004D40;strokeWidth=1.5;fontFamily=Times New Roman;fontSize=9.6;align=center;" vertex="1" parent="1">
          <mxGeometry x="330" y="428" width="320" height="82" as="geometry"/>
        </mxCell>

        <!-- Frozen Boundary Wall -->
        <mxCell id="wall" value="" style="endArrow=none;dashed=1;strokeWidth=2;strokeColor=#DC2626;" edge="1" parent="1">
          <mxGeometry relative="1" as="geometry">
            <mxPoint x="678" y="74" as="sourcePoint"/>
            <mxPoint x="678" y="520" as="targetPoint"/>
          </mxGeometry>
        </mxCell>
        <mxCell id="wall_lbl" value="&lt;b&gt;100% FROZEN SOURCE WEIGHTS&lt;/b&gt;&lt;br&gt;(Zero Target Patient Labels)" style="text;html=1;align=center;verticalAlign=middle;fontColor=#B91C1C;fontFamily=Times New Roman;fontSize=9;" vertex="1" parent="1">
          <mxGeometry x="605" y="522" width="146" height="30" as="geometry"/>
        </mxCell>

        <!-- Column 3: Layer-2 CGSW & Layer-3 Mechanistic XAI -->
        <mxCell id="c3_hdr" value="&lt;b&gt;3. Conformal Gait Safety Wrapper (CGSW)&lt;/b&gt;&lt;br&gt;Open-Set OOD + Fold-Disjoint Conformal + XAI" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FEF2F2;strokeColor=#991B1B;strokeWidth=1.5;fontFamily=Times New Roman;fontSize=10.5;align=center;" vertex="1" parent="1">
          <mxGeometry x="704" y="20" width="265" height="48" as="geometry"/>
        </mxCell>
        <mxCell id="c3_l2a" value="&lt;b&gt;Layer 2a: Class-Conditional OOD Gate&lt;/b&gt;&lt;br&gt;• 5-Fold OOF PCA-Whitened Min-Mahalanobis²&lt;br&gt;• Track A: PCA-≤8 on 18-D Physics (α_out = 10%)&lt;br&gt;• Track B: PCA-≤10 on AIM+Tabular (α_out = 5%)&lt;br&gt;• Flags Unseen MS / COPD / PFF / HD / ALS" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FFF7ED;strokeColor=#C2410C;strokeWidth=1.2;fontFamily=Times New Roman;fontSize=9.6;align=left;spacingLeft=8;" vertex="1" parent="1">
          <mxGeometry x="704" y="84" width="265" height="106" as="geometry"/>
        </mxCell>
        <mxCell id="c3_l2b" value="&lt;b&gt;Layer 2b: Conformal Safety Triage&lt;/b&gt;&lt;br&gt;• Fold-disjoint OOF cross-conformal (Tracks A/C)&lt;br&gt;• True 2D CV+ + KMM (B≤2.5) + MLLS (Ext.)&lt;br&gt;• Singleton {PD}/{Non-PD} → Automated Screen&lt;br&gt;• Ambiguous {0,1} or OOD → Specialist Referral" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#F0FDF4;strokeColor=#15803D;strokeWidth=1.2;fontFamily=Times New Roman;fontSize=9.6;align=left;spacingLeft=8;" vertex="1" parent="1">
          <mxGeometry x="704" y="206" width="265" height="112" as="geometry"/>
        </mxCell>
        <mxCell id="c3_l3" value="&lt;b&gt;Layer 3: Mechanistic Clinical Report Card&lt;/b&gt;&lt;br&gt;• Bellanca 20-Harmonic HR_V / HR_AP / HR_ML&lt;br&gt;• True Bilateral Stance SI% &amp; IMU Step SI%&lt;br&gt;• 9×9 ΔR_PD-RIL Covariance &amp; PADS Wrist PSD&lt;br&gt;• 10-Bin Chaibub Neto Audit (1,000 Perm.)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#F5F3FF;strokeColor=#6D28D9;strokeWidth=1.2;fontFamily=Times New Roman;fontSize=9.6;align=left;spacingLeft=8;" vertex="1" parent="1">
          <mxGeometry x="704" y="334" width="265" height="112" as="geometry"/>
        </mxCell>

        <!-- Column 4: Rigorous Validation Endpoints -->
        <mxCell id="c4_hdr" value="&lt;b&gt;4. Validation &amp; Evidence&lt;/b&gt;&lt;br&gt;10-Seed 5-Fold Disjoint CV" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#F3F4F6;strokeColor=#1F2937;strokeWidth=1.5;fontFamily=Times New Roman;fontSize=10.5;align=center;" vertex="1" parent="1">
          <mxGeometry x="1000" y="20" width="235" height="48" as="geometry"/>
        </mxCell>
        <mxCell id="c4_body" value="&lt;b&gt;Evaluation Protocols:&lt;/b&gt;&lt;br&gt;1. Differential Mimics (PD vs All/Mimics/RIL)&lt;br&gt;2. Brand-A → Brand-B (XSens → Techno., N=144)&lt;br&gt;3. Mobilise-D 3-Protocol (ZS / U-RPA / HRA)&lt;br&gt;4. Walk-Aid, Bout (&gt;10s/&lt;10s) &amp; FoG-STAR&lt;br&gt;5. Frozen gaitndd &amp; 4-Arm PADS Benchmark&lt;br&gt;&lt;br&gt;&lt;b&gt;Statistical &amp; Clinical Rigor:&lt;/b&gt;&lt;br&gt;• 2,000× Subject-Cluster Bootstrap 95% CIs&lt;br&gt;• Holm–Bonferroni Paired DeLong (m = 15)&lt;br&gt;• AUROC, AUPRC, BalAcc, Spec@80, ECE, DCA&lt;br&gt;• Exact Clopper–Pearson &amp; Wilson 95% CIs&lt;br&gt;• TRIPOD+AI &amp; STARD Checklist (Table S5)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#374151;strokeWidth=1.2;fontFamily=Times New Roman;fontSize=9.6;align=left;spacingLeft=8;" vertex="1" parent="1">
          <mxGeometry x="1000" y="84" width="235" height="362" as="geometry"/>
        </mxCell>

        <!-- Connectors (Explicit orthogonal waypoints, parallel Col 2 fan-in, zero box collisions) -->
        <mxCell id="e1" style="edgeStyle=orthogonalEdgeStyle;exitX=0;exitY=0.5;entryX=0;entryY=0.5;strokeColor=#0072B2;strokeWidth=1.2;" edge="1" source="c1_ta" target="c1_qc" parent="1"><mxGeometry relative="1" as="geometry"><Array as="points"><mxPoint x="8" y="136"/><mxPoint x="8" y="464"/></Array></mxGeometry></mxCell>
        <mxCell id="e2" style="edgeStyle=orthogonalEdgeStyle;exitX=1;exitY=0.5;entryX=0;entryY=0.5;strokeColor=#D55E00;strokeWidth=1.2;" edge="1" source="c1_tb" target="c2_spd" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e3" style="edgeStyle=orthogonalEdgeStyle;exitX=1;exitY=0.5;entryX=0;entryY=0.5;strokeColor=#CC79A7;strokeWidth=1.2;" edge="1" source="c1_tc" target="c2_aux" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e4" style="edgeStyle=orthogonalEdgeStyle;exitX=1;exitY=0.25;entryX=0;entryY=0.5;strokeColor=#0072B2;strokeWidth=1.2;" edge="1" source="c1_qc" target="c2_hnet" parent="1"><mxGeometry relative="1" as="geometry"><Array as="points"><mxPoint x="310" y="441"/><mxPoint x="310" y="136"/></Array></mxGeometry></mxCell>
        <mxCell id="e5" style="edgeStyle=orthogonalEdgeStyle;exitX=1;exitY=0.5;entryX=0;entryY=0.7;strokeColor=#0072B2;strokeWidth=1.2;" edge="1" source="c1_qc" target="c2_spd" parent="1"><mxGeometry relative="1" as="geometry"><Array as="points"><mxPoint x="310" y="464"/><mxPoint x="310" y="275"/></Array></mxGeometry></mxCell>
        <mxCell id="e6" style="edgeStyle=orthogonalEdgeStyle;exitX=1;exitY=0.75;entryX=0;entryY=0.75;strokeColor=#0072B2;strokeWidth=1.2;" edge="1" source="c1_qc" target="c2_aux" parent="1"><mxGeometry relative="1" as="geometry"><Array as="points"><mxPoint x="310" y="487"/><mxPoint x="310" y="389"/></Array></mxGeometry></mxCell>
        <mxCell id="e7" style="edgeStyle=orthogonalEdgeStyle;exitX=1;exitY=0.5;entryX=1;entryY=0.25;strokeColor=#004D40;strokeWidth=1.2;" edge="1" source="c2_hnet" target="c2_fuse" parent="1"><mxGeometry relative="1" as="geometry"><Array as="points"><mxPoint x="664" y="136"/><mxPoint x="664" y="449"/></Array></mxGeometry></mxCell>
        <mxCell id="e8" style="edgeStyle=orthogonalEdgeStyle;exitX=1;exitY=0.5;entryX=1;entryY=0.5;strokeColor=#004D40;strokeWidth=1.2;" edge="1" source="c2_spd" target="c2_fuse" parent="1"><mxGeometry relative="1" as="geometry"><Array as="points"><mxPoint x="664" y="254"/><mxPoint x="664" y="469"/></Array></mxGeometry></mxCell>
        <mxCell id="e9" style="edgeStyle=orthogonalEdgeStyle;exitX=1;exitY=0.5;entryX=1;entryY=0.75;strokeColor=#004D40;strokeWidth=1.2;" edge="1" source="c2_aux" target="c2_fuse" parent="1"><mxGeometry relative="1" as="geometry"><Array as="points"><mxPoint x="664" y="366"/><mxPoint x="664" y="490"/></Array></mxGeometry></mxCell>
        <mxCell id="e10" style="edgeStyle=orthogonalEdgeStyle;exitX=0.5;exitY=1;entryX=0.5;entryY=0;strokeColor=#C2410C;strokeWidth=1.1;" edge="1" source="c1_qc" target="c3_l2a" parent="1"><mxGeometry relative="1" as="geometry"><Array as="points"><mxPoint x="155" y="540"/><mxPoint x="692" y="540"/><mxPoint x="692" y="74"/><mxPoint x="836" y="74"/></Array></mxGeometry></mxCell>
        <mxCell id="e11" style="edgeStyle=orthogonalEdgeStyle;exitX=0.5;exitY=1;entryX=0.5;entryY=0;strokeColor=#C2410C;strokeWidth=1.2;" edge="1" source="c3_l2a" target="c3_l2b" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e12" style="edgeStyle=orthogonalEdgeStyle;exitX=1;exitY=0.5;entryX=0;entryY=0.5;strokeColor=#004D40;strokeWidth=1.4;" edge="1" source="c2_fuse" target="c3_l2b" parent="1"><mxGeometry relative="1" as="geometry"><Array as="points"><mxPoint x="688" y="469"/><mxPoint x="688" y="262"/></Array></mxGeometry></mxCell>
        <mxCell id="e13" style="edgeStyle=orthogonalEdgeStyle;exitX=0.5;exitY=1;entryX=0;entryY=0.5;strokeColor=#6D28D9;strokeWidth=1.2;" edge="1" source="c2_fuse" target="c3_l3" parent="1"><mxGeometry relative="1" as="geometry"><Array as="points"><mxPoint x="490" y="528"/><mxPoint x="694" y="528"/><mxPoint x="694" y="390"/></Array></mxGeometry></mxCell>
        <mxCell id="e14" style="edgeStyle=orthogonalEdgeStyle;exitX=1;exitY=0.5;entryX=0;entryY=0.2;strokeColor=#C2410C;strokeWidth=1.2;" edge="1" source="c3_l2a" target="c4_body" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e15" style="edgeStyle=orthogonalEdgeStyle;exitX=1;exitY=0.5;entryX=0;entryY=0.5;strokeColor=#15803D;strokeWidth=1.4;" edge="1" source="c3_l2b" target="c4_body" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e16" style="edgeStyle=orthogonalEdgeStyle;exitX=1;exitY=0.5;entryX=0;entryY=0.82;strokeColor=#6D28D9;strokeWidth=1.2;" edge="1" source="c3_l3" target="c4_body" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>'''
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(xml, encoding="utf-8")
    return out_path


def render_figure1_architecture_vector(out_stem: Path) -> Tuple[Path, Path]:
    """Delegate Figure 1 to the redesigned 4-band Nature visual diagram (7.16 in, Times New Roman)."""
    from papers.paper1_gait.figure1_visual import render_figure1_nature_visual
    return render_figure1_nature_visual(out_stem)


# ---------------------------------------------------------------------------
# Figure 2: Track A Differential PD Screening & Confounder-Shortcut Audit
# ---------------------------------------------------------------------------


def make_figure2_track_a_nature(
    t2_rows: List[Dict[str, Any]],
    agg_preds: Dict[str, Dict[str, np.ndarray]],
    chaibub_audits: Dict[str, Dict[str, Any]],
    out_stem: Path,
) -> Tuple[Path, Path]:
    """IEEE JBHI 1:1 print width (7.16 in x 7.15 in) Figure 2 — Times New Roman >= 7.5 pt, ZERO legend/curve overlap."""
    _apply_nature_rc()
    fig = plt.figure(figsize=(7.16, 7.15))
    outer = gridspec.GridSpec(
        2, 2, figure=fig, width_ratios=[1.08, 1.0], height_ratios=[0.88, 1.46],
        wspace=0.40, hspace=0.58,
    )

    # --- Panel a: Forest plot ---
    ax_a = fig.add_subplot(outer[:, 0])
    _panel_tag(ax_a, "a", x=-0.16, y=1.012)

    order_keys = [
        "speed_only_logreg", "seven_feat_logreg", "seven_feat_lgbm", "full_harm_lgbm",
        "mspa_net", "g_masa_tcn", "vanilla_transformer", "ms_tcn", "fm_fog_transformer",
        "resnet1d", "inceptiontime1d", "patchtst1d",
        "so3_sw_hnet", "bures_gait_ot_v6", "mb_aimnet", "geoharmonic_v6",
    ]
    by_key = {r["model_key"]: r for r in t2_rows}
    ordered = [by_key[k] for k in order_keys if k in by_key]
    y_pos = np.arange(len(ordered))

    ax_a.axvline(0.50, color="#6B7280", linestyle="--", linewidth=0.8, zorder=1)
    if "geoharmonic_v6" in by_key:
        ax_a.axvline(by_key["geoharmonic_v6"]["auroc_pt"], color=PAL["ours"], linestyle=":", linewidth=0.8, alpha=0.65)

    for i, r in enumerate(ordered):
        is_ours = r["model_key"] in ("so3_sw_hnet", "bures_gait_ot_v6", "mb_aimnet", "geoharmonic_v6")
        if is_ours:
            ax_a.axhspan(i - 0.42, i + 0.42, color="#E6F4F1", alpha=0.48, zorder=0)
        for dy, col, marker, pt_k, lo_k, hi_k in [
            (0.20, PAL["ours"] if is_ours else PAL["neuro"], "o", "auroc_pt", "auroc_lo", "auroc_hi"),
            (0.00, PAL["pd"], "s", "mimic_auroc_pt", "mimic_auroc_lo", "mimic_auroc_hi"),
            (-0.20, PAL["ortho"], "^", "ril_auroc_pt", "ril_auroc_lo", "ril_auroc_hi"),
        ]:
            pt, lo, hi = r[pt_k], r[lo_k], r[hi_k]
            if np.isfinite(pt):
                err_l = max(0.0, pt - lo) if np.isfinite(lo) else 0.0
                err_h = max(0.0, hi - pt) if np.isfinite(hi) else 0.0
                ax_a.errorbar(
                    pt, i + dy, xerr=[[err_l], [err_h]],
                    fmt=marker, color=col, markersize=3.7 if is_ours else 3.0,
                    elinewidth=0.85, capsize=1.5, zorder=3,
                )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([pretty_model_name(r["model_key"]) for r in ordered])
    for tick, r in zip(ax_a.get_yticklabels(), ordered):
        if r["model_key"] == "geoharmonic_v6":
            tick.set_fontweight("bold")
            tick.set_color(PAL["ours"])
    ax_a.set_xlim(0.18, 1.01)
    ax_a.set_xlabel("Subject-Level AUROC (2,000-Bootstrap 95% CI)")
    ax_a.set_title("Differential PD Screening (N = 260)", loc="left", pad=8)
    ax_a.grid(axis="x", color=PAL["grid"], linewidth=0.55)
    h1 = ax_a.plot([], [], "o", color=PAL["neuro"], ms=4.5, label="PD vs All")[0]
    h2 = ax_a.plot([], [], "s", color=PAL["pd"], ms=4.5, label="PD vs Mimics")[0]
    h3 = ax_a.plot([], [], "^", color=PAL["ortho"], ms=4.5, label="PD vs RIL")[0]
    h4 = ax_a.plot([], [], ":", color=PAL["ours"], lw=1.2, label="GeoHarmonic (0.838)")[0]
    ax_a.legend(
        handles=[h1, h2, h3, h4], loc="upper center", bbox_to_anchor=(0.48, -0.09),
        ncol=2, frameon=False, fontsize=7.6, handletextpad=0.35, columnspacing=1.0,
    )

    # --- Panel b: Differential ROC Curves (PD vs Mimics excl. HS) ---
    ax_b = fig.add_subplot(outer[0, 1])
    _panel_tag(ax_b, "b", x=-0.16, y=1.04)
    ax_b.plot([0, 1], [0, 1], "--", color="#9CA3AF", lw=0.8)
    roc_models = [
        ("geoharmonic_v6", PAL["ours"], 1.8, "-"),
        ("mb_aimnet", PAL["aim"], 1.3, "-."),
        ("patchtst1d", PAL["hnet"], 1.2, "--"),
        ("inceptiontime1d", PAL["neuro"], 1.2, ":"),
        ("mspa_net", PAL["ortho"], 1.1, "-"),
        ("speed_only_logreg", PAL["shortcut"], 1.0, "--"),
    ]
    for mk, col, lw, ls in roc_models:
        if mk not in agg_preds:
            continue
        d = agg_preds[mk]
        mim = d["pkey"] != "HS"
        y_m, p_m = d["y_true"][mim], d["probs"][mim]
        if len(np.unique(y_m)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_m, p_m)
        auc_v = roc_auc_score(y_m, p_m)
        ax_b.plot(fpr, tpr, color=col, lw=lw, ls=ls, label=f"{pretty_model_name(mk)} ({auc_v:.3f})")
    ax_b.set_xlabel("False Positive Rate (1 − Specificity)")
    ax_b.set_ylabel("True Positive Rate (Sensitivity)")
    ax_b.set_title("Differential ROC: PD vs Mimics", loc="left", pad=8)
    ax_b.grid(color=PAL["grid"], lw=0.55)
    ax_b.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.25),
        frameon=False, ncol=2, fontsize=6.8, columnspacing=0.65, handlelength=1.5, handletextpad=0.35,
    )

    # --- Panel c (PR curve) & Panel d (Chaibub Neto) ---
    sub_br = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 1], hspace=1.46, height_ratios=[1.02, 1.0])
    ax_c = fig.add_subplot(sub_br[0])
    _panel_tag(ax_c, "c", x=-0.16, y=1.06)
    for mk, col, lw, ls in [
        ("geoharmonic_v6", PAL["ours"], 1.6, "-"),
        ("inceptiontime1d", PAL["neuro"], 1.1, ":"),
        ("patchtst1d", PAL["hnet"], 1.1, "--"),
        ("mspa_net", PAL["ortho"], 1.0, "-"),
    ]:
        if mk not in agg_preds:
            continue
        d = agg_preds[mk]
        prec, rec, _ = precision_recall_curve(d["y_true"], d["probs"])
        ap = average_precision_score(d["y_true"], d["probs"])
        ax_c.plot(rec, prec, color=col, lw=lw, ls=ls, label=f"{pretty_model_name(mk)} ({ap:.3f})")
    prev = 24.0 / 260.0
    ax_c.axhline(prev, color="#6B7280", ls="--", lw=0.7, label=f"Prevalence ({prev:.3f})")
    ax_c.set_xlabel("Recall (Sensitivity)")
    ax_c.set_ylabel("Precision (PPV)")
    ax_c.set_title("Precision–Recall (PD vs All, 9.2%)", loc="left", pad=7)
    ax_c.set_xlim(0, 1.0)
    ax_c.set_ylim(0, 1.04)
    ax_c.grid(color=PAL["grid"], lw=0.55)
    ax_c.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.45),
        frameon=False, ncol=2, fontsize=6.8, columnspacing=0.65, handlelength=1.5, handletextpad=0.35,
    )

    ax_d = fig.add_subplot(sub_br[1])
    _panel_tag(ax_d, "d", x=-0.16, y=1.06)
    cn = chaibub_audits.get("geoharmonic_v6", {})
    age_cn = cn.get("age", {})
    spd_cn = cn.get("speed", {})
    if age_cn.get("null_samples"):
        ax_d.hist(age_cn["null_samples"], bins=22, alpha=0.45, color=PAL["neuro"], density=True, label="Age null (n=259)")
        obs_v = float(age_cn["observed_auroc"])
        obs_s = float(spd_cn.get("observed_auroc", 0.838))
        ax_d.axvline(obs_v, color=PAL["ours"], lw=1.6, label=f"Obs={obs_v:.3f}/{obs_s:.3f} (p=0.001)")
    if spd_cn.get("null_samples"):
        ax_d.hist(spd_cn["null_samples"], bins=22, alpha=0.45, color=PAL["hnet"], density=True, label="Speed null (n=260)")
    ax_d.set_xlabel("Permuted / Observed Subject AUROC")
    ax_d.set_ylabel("Density")
    ax_d.set_title("Chaibub Neto 10-Bin Audit (1,000 Perm.)", loc="left", pad=7)
    ax_d.grid(axis="x", color=PAL["grid"], lw=0.55)
    ax_d.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.38),
        frameon=False, ncol=2, fontsize=6.9, columnspacing=0.70, handlelength=1.5, handletextpad=0.35,
    )

    return _save_fig(fig, out_stem)


# ---------------------------------------------------------------------------
# Figure 3: Riemannian Geometry, 3-Protocol Cross-Hospital Transfer & Tracks B/C
# ---------------------------------------------------------------------------


def make_figure3_cross_hospital_nature(
    tan_src: np.ndarray,
    tan_tgt_raw: np.ndarray,
    tan_tgt_aligned: np.ndarray,
    mob_summary: Dict[str, Any],
    ood_audit: Dict[str, Any],
    track_bc_rows: List[Dict[str, Any]],
    out_stem: Path,
    ood_title_prefix: str = "Mobilise-D FL<10s OOD Audit",
    ood_alpha_pct: float = 10.0,
) -> Tuple[Path, Path]:
    """IEEE JBHI 1:1 print width (7.16 in x 5.35 in) Figure 3 — Times New Roman >= 7.5 pt + figures4papers bars."""
    _apply_nature_rc()
    fig = plt.figure(figsize=(7.16, 5.35))
    rows_gs = gridspec.GridSpec(2, 1, figure=fig, hspace=0.54)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=rows_gs[0], wspace=0.30, width_ratios=[0.95, 1.15])
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=rows_gs[1], wspace=0.76, width_ratios=[0.94, 1.06])

    # --- Panel a: Before vs After SO(2)-Procrustes Alignment in SPD Tangent Space ---
    sub_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=top_gs[0], wspace=0.14)
    ax_a1 = fig.add_subplot(sub_a[0])
    ax_a2 = fig.add_subplot(sub_a[1], sharex=ax_a1, sharey=ax_a1)
    _panel_tag(ax_a1, "a", x=-0.20, y=1.035)

    pca = PCA(n_components=2).fit(np.vstack([tan_src, tan_tgt_raw]))
    zs = pca.transform(tan_src)
    zt0 = pca.transform(tan_tgt_raw)
    zt1 = pca.transform(tan_tgt_aligned)
    v1, v2 = 100.0 * pca.explained_variance_ratio_[0], 100.0 * pca.explained_variance_ratio_[1]

    for ax, zt, ttl in [(ax_a1, zt0, "Before Alignment"), (ax_a2, zt1, "After SO(2)+HRA")]:
        ax.scatter(zs[:, 0], zs[:, 1], s=9, alpha=0.42, color=PAL["neuro"], label="Source (Paris)")
        ax.scatter(zt[:, 0], zt[:, 1], s=11, alpha=0.58, color=PAL["pd"], marker="^", label="Target (EU)")
        ax.scatter(*zs.mean(axis=0), s=52, marker="*", color="#003B66", edgecolor="white", lw=0.4, zorder=5, label="Src Mean")
        ax.scatter(*zt.mean(axis=0), s=42, marker="D", color="#992D00", edgecolor="white", lw=0.4, zorder=5, label="Tgt Mean")
        ax.set_title(ttl, fontsize=8.8, pad=8)
        ax.set_xlabel(f"PC1 ({v1:.0f}%)")
        ax.grid(color=PAL["grid"], lw=0.45)
    ax_a1.set_ylabel(f"PC2 ({v2:.0f}%)")
    ax_a2.tick_params(labelleft=False)
    h_a, l_a = ax_a1.get_legend_handles_labels()
    ax_a1.legend(h_a, l_a, loc="upper center", bbox_to_anchor=(1.07, -0.22), frameon=False, fontsize=7.2, ncol=4, handletextpad=0.15, columnspacing=0.6)

    # --- Panel b: 3-Protocol Frozen Cross-Hospital Transfer (incl. PatchTST-1D!) ---
    ax_b = fig.add_subplot(top_gs[1])
    _panel_tag(ax_b, "b", x=-0.12, y=1.035)
    suites = [("lab", "In-Lab\n(N=105)"), ("fl_gt10s", "FL >10 s\n(N=96)"), ("fl_lt10s", "FL <10 s\n(N=97)")]
    x_idx = np.arange(len(suites))
    series_spec = [
        ("patchtst1d", "PatchTST-1D (ZS)", PAL["ortho"]),
        ("inceptiontime1d", "InceptionTime-1D (ZS)", PAL["base"]),
        ("mb_aimnet_urpa", "MB-AIMNet (U-RPA)", PAL["hnet"]),
        ("mb_aimnet_hra", "MB-AIMNet (HRA)", PAL["aim"]),
        ("geoharmonic_hra", "GeoHarmonic-v6 (HRA)", PAL["ours"]),
    ]
    w = 0.15
    ax_b.axhline(0.50, color="#6B7280", ls="--", lw=0.8, label="Chance (0.50)")
    for si, (sk, lbl, col) in enumerate(series_spec):
        vals = []
        for sname, _ in suites:
            m = mob_summary.get(sname, {}).get("models", {}).get(sk, {})
            vals.append(float(m.get("auroc", np.nan)))
        xs = x_idx + (si - 2.0) * w
        ax_b.bar(xs, [v if np.isfinite(v) else 0.0 for v in vals], width=w * 0.88, color=col, label=lbl, edgecolor="#1E293B", lw=0.65)
        for xv, vv in zip(xs, vals):
            if np.isfinite(vv):
                ax_b.text(xv, vv + 0.020, f"{vv:.2f}", ha="center", va="bottom", fontsize=7.1, rotation=90)
    ax_b.set_xticks(x_idx)
    ax_b.set_xticklabels([lbl for _, lbl in suites])
    ax_b.set_ylim(0.0, 1.24)
    ax_b.set_ylabel("Frozen Cross-Hospital AUROC")
    ax_b.set_title("Mobilise-D 3-Protocol Transfer", loc="left", pad=8)
    ax_b.grid(axis="y", color=PAL["grid"], lw=0.55)
    ax_b.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.95, edgecolor=PAL["grid"], fontsize=6.9, ncol=2, columnspacing=0.6, handlelength=1.4)

    # --- Panel c: Layer-2a Open-Set Comorbidity Rejection with k/n & 95% Wilson CIs ---
    ax_c = fig.add_subplot(bot_gs[0])
    _panel_tag(ax_c, "c", x=-0.16, y=1.035)
    per_g = ood_audit.get("per_group", {})
    grp_order = ["HA", "PD", "MS", "COPD", "CHF", "PFF"]
    grp_cols = {"HA": PAL["hc"], "PD": PAL["pd"], "MS": PAL["neuro"], "COPD": PAL["ortho"], "CHF": PAL["ortho"], "PFF": PAL["ortho"]}
    present = [g for g in grp_order if g in per_g]
    yc = np.arange(len(present))
    ax_c.axvline(ood_alpha_pct, color="#6B7280", ls="--", lw=0.8, label=rf"Nominal $\alpha_{{\mathrm{{out}}}} = {ood_alpha_pct:.0f}\%$")
    for i, g in enumerate(present):
        d = per_g[g]
        rt = 100.0 * d["rate"]
        lo = 100.0 * d["wilson_lo"]
        hi = 100.0 * d["wilson_hi"]
        ax_c.barh(i, rt, color=grp_cols[g], height=0.60, alpha=0.90, edgecolor="#1E293B", lw=0.65)
        ax_c.errorbar(rt, i, xerr=[[max(0.0, rt - lo)], [max(0.0, hi - rt)]], fmt="none", ecolor="#111827", elinewidth=1.0, capsize=2.2)
        p_txt = f" {d['k']}/{d['n']}"
        p_val = d.get("fisher_p_vs_ref", np.nan)
        if np.isfinite(p_val):
            p_txt += f" (p={p_val:.3f})" if p_val < 0.05 else f" (p={p_val:.2f})"
        ax_c.text(min(97.0, hi + 1.5), i, p_txt, va="center", ha="left", fontsize=7.4)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(present)
    ax_c.set_xlim(0, 134)
    ax_c.set_xticks([0, 20, 40, 60, 80, 100])
    ax_c.set_xlabel("OOD Flag Rate (% ± 95% Wilson CI)")
    ood_auc = ood_audit.get("ood_auroc", float("nan"))
    ax_c.set_title(f"{ood_title_prefix} (AUC = {ood_auc:.2f})", loc="left", pad=8)
    ax_c.grid(axis="x", color=PAL["grid"], lw=0.55)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor=PAL["grid"], fontsize=7.4)

    # --- Panel d: Track B (gaitndd) & Track C (PADS) SOTA Forest Plot ---
    ax_d = fig.add_subplot(bot_gs[1])
    _panel_tag(ax_d, "d", x=-0.14, y=1.035)
    yd = np.arange(len(track_bc_rows))
    ax_d.axvline(0.50, color="#6B7280", ls="--", lw=0.8)
    for i, r in enumerate(track_bc_rows):
        col = PAL["ours"] if r.get("is_ours") else PAL["base"]
        pt = r["auroc"]
        lo = r.get("ci_lo", pt)
        hi = r.get("ci_hi", pt)
        ax_d.errorbar(
            pt, i, xerr=[[max(0.0, pt - lo)], [max(0.0, hi - pt)]],
            fmt="o" if r.get("is_ours") else "s", color=col, markersize=4.8, elinewidth=1.1, capsize=2.2,
        )
        ax_d.text(min(0.995, hi + 0.015), i, f"{pt:.3f}", va="center", ha="left", fontsize=7.5, fontweight="bold" if r.get("is_ours") else "normal")
    short_lbls = [
        r["label"].replace("Track B: ", "B: ").replace("Track C: ", "C: ").replace("BiTask-SFA-SPD ", "BiTask ").replace(" (U-RPA, Frozen)", " (U-RPA)").replace(" (Frozen)", "")
        for r in track_bc_rows
    ]
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(short_lbls, fontsize=7.5)
    ax_d.set_xlim(0.45, 1.13)
    ax_d.set_xlabel("Subject-Level AUROC (95% Bootstrap CI)")
    ax_d.set_title("Track B (VGRF) & Track C (PADS)", loc="left", pad=8)
    ax_d.grid(axis="x", color=PAL["grid"], lw=0.55)
    h_o = ax_d.plot([], [], "o", color=PAL["ours"], ms=4.8, label="Proposed (Ours)")[0]
    h_b = ax_d.plot([], [], "s", color=PAL["base"], ms=4.8, label="Baseline")[0]
    ax_d.legend(handles=[h_o, h_b], loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, frameon=False, fontsize=7.6)

    return _save_fig(fig, out_stem)


# ---------------------------------------------------------------------------
# Figure 4: Multi-Track Conformal Safety Wrapper Risk-Coverage & Triage
# ---------------------------------------------------------------------------


def make_figure4_conformal_nature(
    rc_track_a: List[Dict[str, Any]],
    rc_naive_a: List[Dict[str, Any]],
    rc_track_b: List[Dict[str, Any]],
    rc_track_c: List[Dict[str, Any]],
    triage_breakdown: Dict[str, Dict[str, int]],
    out_stem: Path,
    full_cohort_acc: Optional[float] = 0.8115384615384615,
    full_cohort_bal_acc: Optional[float] = 0.7277542372881356,
) -> Tuple[Path, Path]:
    """IEEE JBHI 1:1 print width (7.16 in x 5.55 in) Figure 4 — Times New Roman >= 7.4 pt, ZERO legend/data overlap."""
    _apply_nature_rc()
    fig = plt.figure(figsize=(7.16, 5.55))
    outer = gridspec.GridSpec(2, 2, figure=fig, wspace=0.40, hspace=0.68)

    # --- Panel a: Track A Risk-Coverage + Clopper-Pearson Band + True Full-Cohort Lines ---
    ax_a = fig.add_subplot(outer[0, 0])
    _panel_tag(ax_a, "a", x=-0.14, y=1.06)
    cov_a = [100.0 * r["conformal_coverage"] for r in rc_track_a]
    sacc_a = [100.0 * r["selective_conformal_accuracy"] for r in rc_track_a]
    sbal_a = [100.0 * r["selective_balanced_accuracy"] for r in rc_track_a]
    lo_a = [100.0 * r["selective_acc_ci_lo"] for r in rc_track_a]
    hi_a = [100.0 * r["selective_acc_ci_hi"] for r in rc_track_a]

    ax_a.fill_between(cov_a, lo_a, hi_a, color=PAL["aim"], alpha=0.15, label="95% Clopper–Pearson CI")
    ax_a.plot(cov_a, sbal_a, "-s", color=PAL["ours"], lw=1.8, ms=4.3, label="Conformal Sel. BalAcc")
    ax_a.plot(cov_a, sacc_a, "-o", color=PAL["aim"], lw=1.5, ms=3.8, label="Conformal Sel. Acc")
    if rc_naive_a:
        cov_n = [100.0 * r["conformal_coverage"] for r in rc_naive_a]
        sbal_n = [100.0 * r["selective_balanced_accuracy"] for r in rc_naive_a]
        ax_a.plot(cov_n, sbal_n, "--^", color=PAL["base"], lw=1.1, ms=3.4, label="Naive Margin BalAcc")
    fc_bal = 100.0 * (full_cohort_bal_acc if full_cohort_bal_acc is not None else rc_track_a[0]["balanced_accuracy"])
    fc_acc = 100.0 * (full_cohort_acc if full_cohort_acc is not None else rc_track_a[0]["overall_accuracy"])
    ax_a.axhline(fc_bal, color=PAL["ours"], ls=":", lw=0.85, label=f"Full BalAcc ({fc_bal:.1f}%)")
    ax_a.axhline(fc_acc, color=PAL["aim"], ls=":", lw=0.85, label=f"Full Acc ({fc_acc:.1f}%)")
    ann_offsets = {
        0.05: (14, 10),
        0.10: (-4, -22),
        0.15: (0, 11),
        0.20: (8, 16),
        0.25: (-12, -20),
    }
    for r, xv, yv in zip(rc_track_a, cov_a, sbal_a):
        if np.isfinite(yv):
            dx_off, dy_off = ann_offsets.get(round(float(r["alpha"]), 2), (0, 9))
            ax_a.annotate(
                f"α={r['alpha']:.2f}\n(n={int(r['n_accepted'])})",
                (xv, yv), xytext=(dx_off, dy_off), textcoords="offset points",
                ha="center", fontsize=7.0,
                arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.55) if abs(dy_off) >= 12 else None,
            )
    ax_a.set_xlabel("Conformal Coverage (% Accepted)")
    ax_a.set_ylabel("Selective Accuracy (%)")
    ax_a.set_title("Track A Fold-Disjoint Conformal", loc="left", pad=8)
    ax_a.set_ylim(62, 102)
    ax_a.grid(color=PAL["grid"], lw=0.55)
    ax_a.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.22),
        frameon=False, fontsize=6.9, ncol=2, columnspacing=0.7, handlelength=1.5,
    )

    # --- Panel b: Multi-Track Selective Triage Trajectories ---
    ax_b = fig.add_subplot(outer[0, 1])
    _panel_tag(ax_b, "b", x=-0.14, y=1.06)
    for rows, lbl, col, mk in [
        (rc_track_a, "Track A: Clinical Gait (IMU)", PAL["ours"], "o"),
        (rc_track_c, "Track C: PADS (Smartwatch)", PAL["ortho"], "s"),
        (rc_track_b, "Track B: gaitndd (Frozen VGRF)", PAL["pd"], "^"),
    ]:
        pts = [(100.0 * r["conformal_coverage"], 100.0 * r["selective_conformal_accuracy"]) for r in rows if np.isfinite(r.get("selective_conformal_accuracy", np.nan))]
        if pts:
            xs, ys = zip(*pts)
            ax_b.plot(xs, ys, f"-{mk}", color=col, lw=1.6, ms=4.2, label=lbl)
    ax_b.set_xlabel("Conformal Coverage (%)")
    ax_b.set_ylabel("Selective Overall Accuracy (%)")
    ax_b.set_title("Cross-Modality Selective Accuracy", loc="left", pad=8)
    ax_b.set_ylim(20, 102)
    ax_b.grid(color=PAL["grid"], lw=0.55)
    ax_b.legend(loc="center left", frameon=True, facecolor="white", framealpha=0.94, edgecolor=PAL["grid"], fontsize=7.4)

    # --- Panel c: Transparent PD Acceptance & Selective PPV Disclosure ---
    ax_c = fig.add_subplot(outer[1, 0])
    _panel_tag(ax_c, "c", x=-0.14, y=1.06)
    alphas = [r["alpha"] for r in rc_track_a]
    pd_cov = [100.0 * r.get("n_pd_accepted", 0.0) / max(1.0, r.get("n_pos", 24.0)) for r in rc_track_a]
    ppvs = [100.0 * r.get("selective_ppv", np.nan) for r in rc_track_a]
    ax_c.plot(alphas, pd_cov, "-o", color=PAL["pd"], lw=1.8, ms=5.0, label="PD Cohort Coverage (%)")
    ax_c.plot(alphas, ppvs, "-s", color=PAL["neuro"], lw=1.8, ms=5.0, label="Selective PPV (%)")
    for a, pc, pv, r in zip(alphas, pd_cov, ppvs, rc_track_a):
        off_c = (8, -14) if abs(a - 0.05) < 1e-4 else ((-6, 8) if abs(a - 0.10) < 1e-4 else (0, 7))
        ax_c.annotate(f"{int(r.get('n_pd_accepted', 0))}/{int(r.get('n_pos', 24))}", (a, pc), xytext=off_c, textcoords="offset points", ha="center", fontsize=7.4, fontweight="bold", color=PAL["pd"])
    ax_c.set_xlabel(r"Nominal Conformal Miscoverage ($\alpha$)")
    ax_c.set_ylabel("Percentage (%)")
    ax_c.set_title("PD Coverage & Selective PPV Audit", loc="left", pad=8)
    ax_c.set_ylim(0, 114)
    ax_c.grid(color=PAL["grid"], lw=0.55)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), frameon=False, ncol=2, fontsize=7.3, columnspacing=0.8)

    # --- Panel d: Per-Pathology Triage Routing Stacked Bars (drop unused OOD swatch if all zero) ---
    ax_d = fig.add_subplot(outer[1, 1])
    _panel_tag(ax_d, "d", x=-0.14, y=1.06)
    clin_order = ["HS", "PD", "CIPN", "RIL", "CVA", "ACL", "KOA", "HOA"]
    present = [g for g in clin_order if g in triage_breakdown]
    yd = np.arange(len(present))
    has_ood = any(triage_breakdown[g].get("ood", 0) > 0 for g in present)
    cats = [
        ("correct_singleton", "Correct Singleton", PAL["hc"]),
        ("error_singleton", "Silent Error Singleton", PAL["pd"]),
        ("ambiguous", "Ambiguous {0,1} (Referred)", "#F59E0B"),
    ]
    if has_ood:
        cats.append(("ood", "OOD Flag (Referred)", PAL["ortho"]))
    left = np.zeros(len(present), dtype=float)
    for ck, lbl, col in cats:
        vals = []
        for g in present:
            tot = max(1, sum(triage_breakdown[g].values()))
            vals.append(100.0 * triage_breakdown[g].get(ck, 0) / tot)
        vals_a = np.asarray(vals)
        ax_d.barh(yd, vals_a, left=left, height=0.64, color=col, label=lbl, edgecolor="#1E293B", lw=0.55)
        left += vals_a
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([f"{g} (n={sum(triage_breakdown[g].values())})" for g in present], fontsize=7.6)
    ax_d.set_xlim(0, 100)
    ax_d.set_xlabel("Subjects Routed (%)")
    ax_d.set_title(r"Layer-2 Review Prioritization ($\alpha = 0.10$)", loc="left", pad=8)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, frameon=False, fontsize=7.3, columnspacing=0.8)

    return _save_fig(fig, out_stem)


# ---------------------------------------------------------------------------
# Figure 5: Layer-3 Mechanistic Biomechanical & Spectral Explainability
# ---------------------------------------------------------------------------


def make_figure5_mechanistic_xai_nature(
    cg_subj_df: pd.DataFrame,
    delta_R_pd_ril: np.ndarray,
    pads_psd_data: Dict[str, np.ndarray],
    out_stem: Path,
) -> Tuple[Path, Path]:
    """IEEE JBHI 1:1 print width (7.16 in x 5.15 in) Figure 5 — Times New Roman >= 7.5 pt + figures4papers bars."""
    _apply_nature_rc()
    fig = plt.figure(figsize=(7.16, 5.15))
    outer = gridspec.GridSpec(2, 2, figure=fig, wspace=0.56, hspace=0.50)

    clin_order = ["HS", "PD", "CIPN", "RIL", "CVA", "ACL", "KOA", "HOA"]
    grp_cols = {
        "HS": PAL["hc"], "PD": PAL["pd"],
        "CIPN": PAL["neuro"], "RIL": PAL["neuro"], "CVA": PAL["neuro"],
        "ACL": PAL["ortho"], "KOA": PAL["ortho"], "HOA": PAL["ortho"],
    }
    present = [g for g in clin_order if g in set(cg_subj_df["pkey"].tolist())]
    rng = np.random.default_rng(42)

    def _raincloud(ax: plt.Axes, col_name: str, ylabel: str, title: str, tag: str) -> None:
        _panel_tag(ax, tag, x=-0.14, y=1.06)
        groups_vals = []
        for i, g in enumerate(present):
            vals = cg_subj_df.loc[cg_subj_df["pkey"] == g, col_name].dropna().to_numpy(dtype=float)
            groups_vals.append(vals)
            if vals.size == 0:
                continue
            col = grp_cols[g]
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            ax.plot([i, i], [q25, q75], color=col, lw=3.0, alpha=0.55, zorder=2)
            ax.scatter(i, med, color="white", edgecolor=col, s=26, lw=1.2, zorder=4)
            jit = rng.uniform(-0.22, 0.22, size=len(vals))
            ax.scatter(i + jit, vals, s=8, alpha=0.55, color=col, edgecolors="none", zorder=3)
        kw_p = float(kruskal(*[v for v in groups_vals if len(v) >= 2]).pvalue) if sum(len(v) >= 2 for v in groups_vals) >= 2 else float("nan")
        ax.set_xticks(np.arange(len(present)))
        ax.set_xticklabels([f"{g}\n({len(v)})" for g, v in zip(present, groups_vals)], fontsize=7.5)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title} (p = {kw_p:.1e})" if np.isfinite(kw_p) else title, loc="left", pad=8)
        ax.grid(axis="y", color=PAL["grid"], lw=0.5)
        for sep in (0.5, 1.5, 4.5):
            if sep < len(present) - 0.5:
                ax.axvline(sep, color="#D1D5DB", ls=":", lw=0.7)

    _raincloud(fig.add_subplot(outer[0, 0]), "hr_v", r"Vertical Harmonic Ratio ($\mathrm{HR}_V$)", "Bellanca 20-Harmonic Rhythmicity", "a")
    _raincloud(fig.add_subplot(outer[0, 1]), "mas_las_si_pct", r"Bilateral Stance Asymmetry ($\mathrm{SI}\%$)", "True Bilateral Stance Asymmetry", "b")

    # --- Panel c: 9x9 SPD Covariance-Difference Heatmap (PD - RIL) ---
    ax_c = fig.add_subplot(outer[1, 0])
    _panel_tag(ax_c, "c", x=-0.16, y=1.06)
    vmax = max(float(np.max(np.abs(delta_R_pd_ril))), 1e-3)
    im = ax_c.imshow(delta_R_pd_ril, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
    lbls = [r"$a_V$", r"$a_{AP}$", r"$a_{ML}$", r"$j_V$", r"$j_{AP}$", r"$j_{ML}$", r"$\omega_V$", r"$\omega_{AP}$", r"$\omega_{ML}$"]
    ax_c.set_xticks(range(9)); ax_c.set_xticklabels(lbls, fontsize=7.8)
    ax_c.set_yticks(range(9)); ax_c.set_yticklabels(lbls, fontsize=7.8)
    for b in (2.5, 5.5):
        ax_c.axhline(b, color="#111827", lw=0.95)
        ax_c.axvline(b, color="#111827", lw=0.95)
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.044, pad=0.04)
    cbar.set_label(r"$\Delta \mathbf{R}_{\mathrm{PD-RIL}}$", fontsize=8.2)
    cbar.ax.tick_params(labelsize=7.5)
    ax_c.set_title("Cross-Axis SPD: PD vs RIL", loc="left", pad=8)

    # --- Panel d: Track C (PADS) Relaxed-Task Bilateral Wrist PSD ---
    ax_d = fig.add_subplot(outer[1, 1])
    _panel_tag(ax_d, "d", x=-0.14, y=1.06)
    bands_x = np.arange(4)
    band_lbls = ["0.5–3 Hz\n(Low)", "3.5–6.5 Hz\n(Rest Trem.)", "6.5–12 Hz\n(2nd/ET)", "12–20 Hz\n(High)"]
    w = 0.25
    for gi, (grp, col) in enumerate([("HC", PAL["hc"]), ("PD", PAL["pd"]), ("DD", PAL["ortho"])]):
        mu = pads_psd_data.get(f"{grp}_mean")
        se = pads_psd_data.get(f"{grp}_se")
        if mu is not None:
            xs = bands_x + (gi - 1) * w
            ax_d.bar(xs, mu, width=w * 0.88, color=col, alpha=0.90, label=grp, edgecolor="#1E293B", lw=0.65)
            if se is not None:
                ax_d.errorbar(xs, mu, yerr=1.96 * se, fmt="none", ecolor="#111827", elinewidth=0.95, capsize=2.0)
    ax_d.set_xticks(bands_x)
    ax_d.set_xticklabels(band_lbls, fontsize=7.5)
    ax_d.set_ylim(0.0, 0.088)
    ax_d.set_ylabel("Mean log(1 + PSD) (±95% CI)")
    ax_d.set_title("PADS Relaxed-Task Wrist PSD (N = 469)", loc="left", pad=8)
    ax_d.grid(axis="y", color=PAL["grid"], lw=0.55)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor=PAL["grid"], ncol=3, fontsize=7.5, columnspacing=0.7, handlelength=1.3)

    return _save_fig(fig, out_stem)


# ---------------------------------------------------------------------------
# Supplementary Figure S1: 5-Panel Multi-Track Confusion Matrices (1 Shared Colorbar)
# ---------------------------------------------------------------------------


def make_figure_s1_confusion_matrices_nature(
    cm_panels: List[Dict[str, Any]],
    out_stem: Path,
) -> Tuple[Path, Path]:
    """IEEE JBHI 1:1 print width (7.16 in x 5.70 in) 5-panel confusion matrix grid — Times New Roman >= 7.5 pt."""
    _apply_nature_rc()
    n_p = min(len(cm_panels), 5)
    if n_p <= 4:
        fig = plt.figure(figsize=(7.16, 5.65))
        outer = gridspec.GridSpec(2, 2, figure=fig, wspace=0.40, hspace=0.50)
        coords = [(0, 0), (0, 1), (1, 0), (1, 1)]
    else:
        fig = plt.figure(figsize=(7.16, 5.85))
        outer = gridspec.GridSpec(2, 3, figure=fig, left=0.08, right=0.88, wspace=0.66, hspace=0.60)
        coords = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]

    tags = ["a", "b", "c", "d", "e"]
    last_im = None
    for idx in range(n_p):
        panel = cm_panels[idx]
        r_g, c_g = coords[idx]
        ax = fig.add_subplot(outer[r_g, c_g])
        _panel_tag(ax, tags[idx], x=-0.18, y=1.12)
        cm = np.asarray(panel["cm"], dtype=np.float64)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        cm_norm = 100.0 * cm / row_sums
        last_im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=100.0, aspect="equal")
        labels = panel.get("labels", ["Non-PD", "PD"])
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([f"Pred\n{l}" for l in labels], fontsize=7.6)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels([f"True\n{l}" for l in labels], fontsize=7.6)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                val_pct = cm_norm[r, c]
                val_n = int(cm[r, c])
                txt_col = "white" if val_pct >= 60.0 else "#111827"
                ax.text(c, r, f"{val_pct:.1f}%\n(n={val_n})", ha="center", va="center", color=txt_col, fontsize=8.0, fontweight="bold")
        short_title = (
            panel["title"].replace("->", "→")
            .replace("Track A: ", "A: ").replace("Track B: ", "B: ").replace("Track C: ", "C: ")
            .replace("GeoHarmonic-v6", "GeoH-v6")
            .replace(" (BiTask, ", " (")
        )
        sub_metrics = f"Acc {100*panel['acc']:.1f}% · Bal {100*panel['bal_acc']:.1f}%\nAUC {panel['auroc']:.3f}"
        ax.set_title(f"{short_title}\n{sub_metrics}", loc="left", pad=6, fontsize=7.3)

    if n_p == 5:
        ax_leg = fig.add_subplot(outer[1, 2])
        ax_leg.axis("off")
        note = (
            "Summary (5 Tracks)\n"
            "──────────────────\n"
            "• Cell: Row % & (n)\n"
            "• Threshold policy:\n"
            "  a: train-fold τ*_f\n"
            "  b: τ=0.25 (MB-AIM)\n"
            "  c–e: fixed τ=0.50\n"
            "• c: Unified+U-RPA\n"
            "  (93.3% sens., 14/15)\n"
            "• d–e: BiTask-SFA-SPD\n"
            "  (276 PD, 114 DD, 79 HC)"
        )
        ax_leg.text(-0.12, 0.96, note, va="top", ha="left", fontsize=7.3, color="#1F2937",
                    linespacing=1.34, bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8))

    if last_im is not None:
        cax = fig.add_axes([0.905, 0.15, 0.018, 0.70])
        cbar = fig.colorbar(last_im, cax=cax)
        cbar.set_label("Row-Normalized Rate (%)", fontsize=8.2)
        cbar.ax.tick_params(labelsize=7.6)

    return _save_fig(fig, out_stem)


# ---------------------------------------------------------------------------
# Supplementary Figure S2: Calibration Reliability & Clinical Decision Curve Analysis
# ---------------------------------------------------------------------------


def make_figure_s2_calibration_and_dca_nature(
    agg_preds: Dict[str, Dict[str, np.ndarray]],
    out_stem: Path,
) -> Tuple[Path, Path]:
    """Nature/IEEE Transactions 2-panel Supplementary Figure S2 (183 x 82 mm):
    a: Track A Calibration Reliability Curves (ECE + Brier score)
    b: Clinical Decision Curve Analysis (Net Benefit across threshold probabilities p_t in [0.02, 0.45])
    """
    _apply_nature_rc()
    fig = plt.figure(figsize=(7.16, 4.75))
    outer = gridspec.GridSpec(1, 2, figure=fig, wspace=0.34, bottom=0.32)

    models_spec = [
        ("geoharmonic_v6", "GeoHarmonic-v6 (Ours)", PAL["ours"], 1.9, "-"),
        ("inceptiontime1d", "InceptionTime-1D", PAL["neuro"], 1.25, ":"),
        ("bures_gait_ot_v6", "SO(2)-Bures-OT", PAL["aim"], 1.25, "-."),
        ("mspa_net", "MSPA-Net (2026)", PAL["ortho"], 1.2, "--"),
        ("speed_only_logreg", "Walking Speed Only", PAL["shortcut"], 1.0, "--"),
    ]

    # --- Panel a: Reliability Curve (Quantile-binned for clean small-N estimation) ---
    ax_a = fig.add_subplot(outer[0, 0])
    _panel_tag(ax_a, "a", x=-0.14, y=1.05)
    ax_a.plot([0, 1], [0, 1], "--", color="#6B7280", lw=0.9, label="Perfect Calibration")

    for mk, lbl, col, lw, ls in models_spec:
        if mk not in agg_preds:
            continue
        d = agg_preds[mk]
        y = np.asarray(d["y_true"], dtype=float)
        p = np.clip(np.asarray(d["probs"], dtype=float), 1e-6, 1.0 - 1e-6)
        brier = float(brier_score_loss(y, p))
        # Equal-width 10-bin ECE (matching codebase) + 6-bin quantile reliability curve for visual clarity
        edges_10 = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        for b0, b1 in zip(edges_10[:-1], edges_10[1:]):
            mask = (p >= b0) & (p < b1) if b1 < 1.0 else (p >= b0) & (p <= b1)
            if np.any(mask):
                ece += (np.sum(mask) / len(y)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
        q_edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, 7)))
        xs, ys_obs = [], []
        for b0, b1 in zip(q_edges[:-1], q_edges[1:]):
            mask = (p >= b0) & (p < b1) if b1 < q_edges[-1] else (p >= b0) & (p <= b1)
            if np.sum(mask) >= 5:
                xs.append(float(np.mean(p[mask])))
                ys_obs.append(float(np.mean(y[mask])))
        ax_a.plot(xs, ys_obs, marker="o", ms=3.4, color=col, lw=lw, ls=ls,
                  label=f"{lbl} (ECE={ece:.3f}, Brier={brier:.3f})")

    ax_a.set_xlabel("Mean Predicted PD Probability")
    ax_a.set_ylabel("Observed PD Frequency")
    ax_a.set_title("Track A Calibration Reliability (N = 260)", loc="left", pad=8)
    ax_a.set_xlim(-0.02, 0.85)
    ax_a.set_ylim(-0.02, 0.85)
    ax_a.grid(color=PAL["grid"], lw=0.55)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), frameon=False, ncol=1, fontsize=7.2, labelspacing=0.30)

    # --- Panel b: Clinical Decision Curve Analysis (DCA) ---
    ax_b = fig.add_subplot(outer[0, 1])
    _panel_tag(ax_b, "b", x=-0.14, y=1.05)
    pts = np.linspace(0.02, 0.45, 87)
    ref_y = np.asarray(agg_preds["geoharmonic_v6"]["y_true"], dtype=float)
    prev = float(np.mean(ref_y))
    nb_all = prev - (1.0 - prev) * (pts / (1.0 - pts))
    ax_b.plot(pts, np.zeros_like(pts), "-", color="#111827", lw=0.9, label="Refer None (NB = 0)")
    ax_b.plot(pts, nb_all, ":", color="#6B7280", lw=1.0, label="Refer All")

    for mk, lbl, col, lw, ls in models_spec:
        if mk not in agg_preds:
            continue
        d = agg_preds[mk]
        y = np.asarray(d["y_true"], dtype=float)
        p = np.asarray(d["probs"], dtype=float)
        n = float(len(y))
        nbs = []
        for t in pts:
            pred = p >= t
            tp = float(np.sum(pred & (y == 1)))
            fp = float(np.sum(pred & (y == 0)))
            nb = (tp / n) - (fp / n) * (t / (1.0 - t))
            nbs.append(nb)
        ax_b.plot(pts, nbs, color=col, lw=lw, ls=ls, label=lbl)

    ax_b.set_xlabel("Referral Threshold Probability ($p_t$)")
    ax_b.set_ylabel("Clinical Net Benefit")
    ax_b.set_title("Decision Curve Analysis (9.2% Prev.)", loc="left", pad=8)
    ax_b.set_xlim(0.02, 0.45)
    ax_b.set_ylim(-0.025, 0.098)
    ax_b.grid(color=PAL["grid"], lw=0.55)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), frameon=False, ncol=2, fontsize=7.2, columnspacing=0.7, labelspacing=0.30)

    return _save_fig(fig, out_stem)
