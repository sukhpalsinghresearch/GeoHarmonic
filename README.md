# GeoHarmonic & Conformal Gait Safety Wrapper (CGSW)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![Target Venue](https://img.shields.io/badge/Journal-IEEE%20JBHI-0F4D92.svg)](https://ieeexplore.ieee.org/xpl/RecentIssue.jsp?punumber=6221020)

**Physics-Constrained Riemannian-Harmonic Gait Analysis and Conformal Selective Screening for Parkinson's Disease**

**Authors:**  
- **Sukhpal Singh**\* (Corresponding Author) — Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology, Patiala, India ([ORCID: 0009-0005-5458-1300](https://orcid.org/0009-0005-5458-1300)) · `ssingh1_phd23@thapar.edu`  
- **Husanbir Singh Pannu** — Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology, Patiala, India ([ORCID: 0000-0002-8375-5235](https://orcid.org/0000-0002-8375-5235)) · `hspannu@thapar.edu`  
- **Poonam Saini** — Department of Computer Science and Engineering, Punjab Engineering College, Chandigarh, India ([ORCID: 0000-0002-5271-7025](https://orcid.org/0000-0002-5271-7025)) · `poonamsaini@pec.edu.in`

---

## Overview

Wearable gait classifiers for Parkinson's disease (PD) frequently degrade outside curated case-control benchmarks due to walking-speed and age shortcuts, incompatible sensor frames across brands and hospitals, unseen comorbidities (MS, COPD, CHF, PFF, HD, ALS), and uncalibrated probabilities under distribution shift. **GeoHarmonic**, paired with the **Conformal Gait Safety Wrapper (CGSW)**, addresses these challenges in a single zero-overlap, reproducible benchmark across six public cohorts (`N = 1,089` published, `1,086` extractable, `1,078` QC-passed):

- **Layer 1 — Canonical `SO(3)` Physics Alignment & Modality Harmonization:** Guarded SI unit conversion, static-coverage-gated van Hees autocalibration, zero-phase 20 Hz LPF prior to jerk differentiation, and bout-local Rayleigh-quotient `SO(3)` co-rotation into `(+V, +AP, +ML)`, extracting `9 x 1000` waveforms, `145-D` Bellanca 20-harmonic vectors, bilateral VGRF `gaitndd` features (`6 x 6` OAS SPD), and PADS dual-smartwatch spectral/SPD representations (zero age leakage in movement-only arms).
- **Five-Stream `GeoHarmonic` Engine (`fp32` / `fp64`):** Combines `SO3-SW-HNet` (`fp32`, 3-block Inception-ResNet + 145-D MLP), `SO(2)-Bures-OT` (`fp64`, isometric Bures-Wasserstein tangent map + bounded `|theta| <= 25 deg` Procrustes), `MB-AIMNet` (`fp64`, broadband + 4 sub-bands + quarter-stride lag AIM tangent ensemble), `Full-Harmonic LightGBM`, and RevIN `PatchTST-1D` / `BiTask-SFA-SPD` (PADS) via a class-unweighted out-of-fold L2 logistic meta-stacker (`C = 0.15`).
- **Layer 2 — Conformal Gait Safety Wrapper (`CGSW`):** Pairs source-fit PCA-whitened Mahalanobis OOD gating (`Layer 2a`) with fold-disjoint class-conditional Mondrian conformal sets on Track A (`mondrian=True`) and pooled shift-adjusted sets externally (`mondrian=False`, ESS-capped KMM + Saerens EM MLLS).
- **Layer 3 — Mechanistic XAI & Confounder Auditing:** Links predictions to Bellanca 20-harmonic `HR_V`, stance asymmetry `SI%`, `9 x 9` SPD contrast (`Delta R_{PD-RIL}`), PADS wrist PSD, and 10-bin Chaibub Neto age/speed permutation tests (`1,000` permutations).

---

## Key Verified Results Summary

| Evaluation | Metric | Verified Value |
|---|---|---|
| **Track A ranking & calibration** (`N = 260`, 8 pathologies) | `GeoHarmonic` AUROC / Nested CV / ECE / Mimics | **`0.838 [0.756, 0.912]` (#1)** / **`0.830`** / **`0.028` (#1)** / `0.815` (`p_Holm >= 0.628` vs. top baselines) |
| **Track A thresholded mimic leader** | `SO(2)-Bures-OT` BalAcc / PD vs Mimics / PD vs RIL | **`0.786` (#1)** / **`0.816` (#1)** / **`0.778` (#1)** |
| **Layer-1 `SO(3)` ablation** (NB08 Exp A, 1,356/1,356) | Cross-brand `XSens -> Technoconcept` (`N = 144`) | `Bures-OT` **`0.432 -> 0.756` (+32.4 pp)**; `MB-AIMNet` **`0.638 -> 0.773` (+13.5 pp)**; Track A `Bures-OT` vs unrot. jerk **`+0.091 [+0.024, +0.163]`** (within-site `gravity_only` edges 1D/LGBM) |
| **Confounder shortcut audit** (10-bin Chaibub Neto) | Age (`n = 259`) / Speed (`n = 260`) permutation `p` | **`p <= 0.001`** (`obs 0.839` vs. `0.589`, `0.838` vs. `0.511`; 5 non-empty older PD deciles) |
| **Track A `CGSW` retention** (`alpha = 0.15`, `72.7%` cov.) | Retained BalAcc / NPV / Base-model CGSW | **`85.0%`** (`+6.6 pp` vs. pooled `78.4%`; **`98.6%`** NPV); `Bures-OT` `81.7%` (`68.5%` cov.), `LGBM` `79.9%` (`76.9%` cov.) |
| **Naive margin comparator** (matched coverage) | Naive vs. conformal (`alpha in [0.05, 0.25]`) | Naive margin leads Acc (`85.4–88.7%`), PPV, and 4/5 `alpha` BalAcc (`COUNTEREVIDENCE_REPORT.md`) |
| **Cross-brand transfer** (`XSens -> Technoconcept`, `N = 144`) | `MB-AIMNet` zero-shot AUROC / Acc / Spec | `0.773` / `85.4%` / `93.6%` (`tau = 0.25`) |
| **Frozen Mobilise-D** (`N = 105 / 96 / 97`) | `PatchTST-1D` raw / Paired HRA vs. ZS / OOD | `0.619 / 0.617 / 0.692` (5f `0.640` FL>10s); paired Lab `0.780` vs. `0.800` ZS (20-draw **`0.581 +/- 0.087`**); MS **`50.0%` (`p_Bonf = 0.015`)** |
| **Frozen shift boundary** (Mobilise-D all 3 splits) | Saerens EM MLLS & frozen `GeoHarmonic` | MLLS clipped to `[0.97, 0.03]`; `0.0%` PD sens., OOD-only deferral |
| **Track B insoles** (`gaitpdb -> gaitndd`, `N = 63`) | PD-vs-HC AUROC / Open-set OOD (`HD`) | **`0.812`** (`93.3%` Sens) / **`0.733`** (`HD 36.8%, p_Bonf = 0.028`); `PD vs HD+ALS` Spec `0.0%` |
| **Track C smartwatches** (`PADS`, `N = 469`, no age leak) | `BiTask-SFA-SPD` Move-Only / +PDNMS (PD vs DD) | **`69.7%`** BalAcc (`0.761` AUROC) / **`74.5%`** BalAcc (`0.820` AUROC; HC **`0.940`**; `alpha=0.25`: `5.8%` empty `{}`) |
| **Completed NB08 ablations (`A–F`, L4 `5,512 s`)** | U-HSIC neg. / Procrustes / Nested CV / Brand `HR_V` | `no_uhsic_orth` **`0.816` vs. `0.804`** (`A->B` `0.667` vs. `0.645`); `theta*` `-3.73..+0.14 deg`; harmonized fp32 `0.779–0.824`; `HR_V` resolved by brand (`TC` PD `3.66` vs. HS `3.67`; `XS` PD `3.10` vs. HS `3.10`) |

---

## Public Cohorts (Not Redistributed)

Raw de-identified datasets are excluded from this repository; download each directly from its original published source:

| Track | Cohort | Source DOI | `N` Pub / QC | Key Composition |
|---|---|---|---:|---|
| A (Source) | Clinical Gait (Paris) | `10.1038/s41597-025-05959-w` | 260 / 260 | 24 PD, 73 HS, 51 RIL, 49 CVA, 19 CIPN, 18 KOA, 15 HOA, 11 ACL (1,356 trials) |
| A (Frozen Ext.) | Mobilise-D TVS (EU) | `10.1038/s41598-024-51766-5` | 108 / 105 | 20 PD, 20 HA, 19 MS, 17 COPD, 18 PFF, 11 CHF (Lab + FL `>10 s` / `<10 s`) |
| A (Frozen Ext.) | FoG-STAR | `10.1038/s41597-026-06645-1` | 22 / 16 | Advanced OFF-medication PD (`12.74%` NaN) |
| B (Source) | PhysioNet `gaitpdb` | `10.1161/01.cir.101.23.e215` | 166 / 165 | 93 PD, 72 HC (100 Hz bilateral VGRF insoles) |
| B (Frozen Ext.) | PhysioNet `gaitndd` | `10.1152/jappl.2000.88.6.2045` | 64 / 63 | 15 PD, 16 HC, 19 HD, 13 ALS (100 Hz bilateral VGRF insoles) |
| C (Seated DD) | PhysioNet PADS | `10.1038/s41531-023-00625-7` | 469 / 469 | 276 PD, 114 DD (incl. 15 Atypical), 79 HC + 30-item PDNMS |

---

## Repository Structure

```text
GeoHarmonic/
├── src/
│   ├── fpcsw/                        # Shared conformal / QC / XAI / DGX utilities
│   └── papers/paper1_gait/           # Cohort loaders, SO3-SW-HNet, Bures-OT, MB-AIMNet,
│                                     # ablations, and publication figure scripts
├── notebooks/                        # 01–07 executed notebooks + 08_v8_reviewer_ablations.ipynb
├── scripts/
│   └── run_v6_colab.py               # Standalone end-to-end Colab / DGX runner
├── tests/
│   └── test_paper1_gait.py           # Unit tests (SO(3), Bures isometry, GL(d) AIM, PADS, CV+)
├── figures/
│   ├── figure1_v6_architecture.drawio # Editable Draw.io source for Figure 1
│   └── *.{pdf,png}                   # Main v9 expanded figures and supplementary v6 figures
├── results/
│   ├── checkpoints_audit/            # Audited Colab JSON summaries & execution_log_v8_ablations.jsonl
│   ├── table*_v6.{csv,tex}           # Publication tables & confusion_matrices_v6.json
│   ├── EXPERIMENT_RUN_LOG*.md
│   └── v64_final_ablation_results.json
├── evidence_integrity/
│   ├── MASTER_AUDIT_REPORT.md        # 4-reviewer Master Research Integrity Audit (Deliverables A-H)
│   └── protocol_s22_33/              # All 10 mandatory Section 22–33 audit deliverables
├── CHANGELOG.md
├── CITATION.cff
├── LICENSE                           # MIT License
├── pyproject.toml
├── requirements.txt
└── requirements-colab.txt
```

---

## Installation & Unit Tests

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q tests/test_paper1_gait.py
```

Or using standard-library `unittest`:

```bash
# Linux / macOS:
PYTHONPATH=src python -m unittest discover -s tests -p "test_paper1_gait.py" -v

# Windows PowerShell:
$env:PYTHONPATH="src"; python -m unittest discover -s tests -p "test_paper1_gait.py" -v
```

The unit tests verify bout-local `SO(3)` co-rotation with rotated jerk, exact Bures-Wasserstein tangent isometry, `GL(d)`-invariance of AIM, bounded `SO(2)`-Procrustes recovery, exact PADS label separation, and zero-self-leakage CV+ conformal sets without requiring raw patient downloads (`test_torch_slip_harmonic_net_if_available` skips automatically on CPU-only machines without PyTorch).

---

## Reproducing Key Analyses & Figures

1. **Full pipeline notebooks (`notebooks/01_*.ipynb` through `08_*.ipynb`):** All eight notebooks (including all six Notebook 08 reviewer ablations `A–F` run on NVIDIA L4, `5,512.1 s`, zero errors) are executed and verified; re-run pointing to your downloaded cohorts as needed.
2. **Portable CLI runner:**
   ```bash
   PYTHONPATH=src python scripts/run_v6_colab.py --stage all
   ```
3. **Horizontally expanded publication Figures 1–5 (`v9`):**
   ```bash
   python src/papers/paper1_gait/figures_v9_wide.py
   ```

---

## License & Citation

This repository is released under the **MIT License** ([`LICENSE`](LICENSE)). Raw gait and wearable datasets remain under their original published licenses. No external funding was received for this work.

```bibtex
@article{Singh2026GeoHarmonic,
  author  = {Singh, Sukhpal and Pannu, Husanbir Singh and Saini, Poonam},
  title   = {GeoHarmonic: Physics-Constrained Riemannian-Harmonic Gait Analysis and Conformal Selective Screening for {Parkinson's} Disease},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  year    = {2026},
  note    = {Submitted manuscript; code at https://github.com/sukhpalsinghresearch/GeoHarmonic}
}
```
