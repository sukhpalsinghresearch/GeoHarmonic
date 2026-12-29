# GeoHarmonic & Conformal Gait Safety Wrapper (CGSW)

Official MIT-licensed code, unit tests, notebooks, verified tables, publication figures, and research-integrity audit artefacts for:

> **GeoHarmonic: Physics-Constrained Riemannian-Harmonic Gait Analysis and Conformal Selective Screening for Parkinson's Disease**  
> *Sukhpal Singh, Husanbir Singh Pannu, and Poonam Saini (2026)*  
> *IEEE Journal of Biomedical and Health Informatics (JBHI) — Final Audited v9 Release*

---

## What This Paper Is About

Wearable gait classifiers for Parkinson's disease (PD) face four coupled failure modes outside curated case-control benchmarks:

1. **Walking-speed and age shortcuts:** In clinics where non-PD mimics (stroke/CVA, leukoencephalopathy/RIL, osteoarthritis, peripheral neuropathy) walk slower than PD patients, speed-driven models fail differential screening.
2. **Sensor-frame heterogeneity:** Different lower-back IMU brands, mounting tilts, sampling rates, and noise floors corrupt cross-axis covariance geometry unless canonicalized into a shared anatomical frame.
3. **Unseen comorbidities & distribution shift:** External hospital cohorts contain conditions absent from training (MS, COPD, CHF, PFF, HD, ALS), causing unconstrained alignment to drift and uncalibrated probabilities to emit confident errors.
4. **Inconsistent benchmarking:** Mixing atypical parkinsonism into PD labels or leaking age into movement-only arms obscures true differential performance.

**GeoHarmonic + CGSW** addresses these jointly in one subject-disjoint evaluation pipeline spanning six public cohorts (`N = 1,089` published, `1,086` extractable, `1,078` QC-passed; zero subject overlap).

---

## Architecture Overview

1. **Layer 1 — Canonical `SO(3)` Physics Alignment & Modality Harmonization:**
   - Guarded SI unit conversion, static-coverage-gated van Hees autocalibration, zero-phase 20 Hz LPF prior to jerk differentiation, and bout-local Rayleigh-quotient `SO(3)` co-rotation into `(+V, +AP, +ML)`.
   - Produces `9 x 1000` co-rotated waveforms (`acc, jerk, gyro`), `145-D` Bellanca 20-harmonic / Freeze Index / symmetry vectors, and modality-specific insole (`gaitndd` 12-col + `6 x 6` OAS SPD) and bilateral smartwatch (4-band wrist power + AIM/BW distances, no age leakage) representations.
2. **GeoHarmonic Five-Stream Engine (`fp32 / fp64`):**
   - `SO3-SW-HNet` (`fp32`, 3-block Inception-ResNet + 145-D harmonic MLP),
   - `SO(2)-Bures-OT` (`fp64`, isometric Bures-Wasserstein tangent map + bounded `|theta| <= 25 deg` Procrustes),
   - `MB-AIMNet` (`fp64`, broadband + 4 sub-bands + quarter-stride lag AIM tangent ensemble),
   - `Full-Harmonic LightGBM` (145-D Bellanca + kinematic trees), and
   - `PatchTST-1D` (RevIN 6-channel Transformer) / `BiTask-SFA-SPD` (on PADS smartwatches).
   - Combined via a class-unweighted out-of-fold L2 logistic meta-stacker (`C = 0.15`).
3. **Layer 2 — Conformal Gait Safety Wrapper (`CGSW`):**
   - **Layer 2a (OOD Gate):** Source-fit PCA-whitened Mahalanobis distance flagging shifted unseen pathologies.
   - **Layer 2b (Conformal Retention):** Fold-disjoint class-conditional Mondrian sets on Track A (`mondrian=True`) and pooled shift-adjusted sets externally (`mondrian=False` with ESS-capped KMM + Saerens EM MLLS).
4. **Layer 3 — Mechanistic XAI & Confounder Auditing:**
   - Bellanca 20-harmonic vertical `HR_V`, stance asymmetry `SI%`, `9 x 9` SPD contrast (`Delta R_{PD-RIL}`), PADS wrist PSD, and 10-bin Chaibub Neto age/speed permutation tests.

---

## Six Public Cohorts (Not Redistributed)

Raw de-identified datasets are excluded from this repository; download each directly from its original publication:

| Track | Cohort | Hardware & Rate | `N` Pub / QC | Key Composition |
|---|---|---|---:|---|
| A (Source) | Clinical Gait (Paris) | XSens / Technoconcept LB IMU, 100 Hz | 260 / 260 | 24 PD, 73 HS, 51 RIL, 49 CVA, 19 CIPN, 18 KOA, 15 HOA, 11 ACL (1,356 trials) |
| A (Frozen Ext.) | Mobilise-D TVS (EU) | Dynaport MM+ LB IMU, 100 Hz | 108 / 105 | 20 PD, 20 HA, 19 MS, 17 COPD, 18 PFF, 11 CHF (Lab + FL `>10 s` / `<10 s`) |
| A (Frozen Ext.) | FoG-STAR | LB IMU, 60 -> 100 Hz spline | 22 / 16 | Advanced OFF-medication PD (`12.74%` NaN) |
| B (Source) | PhysioNet `gaitpdb` | Bilateral VGRF insoles, 100 Hz | 166 / 165 | 93 PD, 72 HC |
| B (Frozen Ext.) | PhysioNet `gaitndd` | Bilateral VGRF insoles, 100 Hz | 64 / 63 | 15 PD, 16 HC, 19 HD, 13 ALS |
| C (Seated DD) | PhysioNet PADS | Bilateral smartwatches, 100 Hz | 469 / 469 | 276 PD, 114 DD (incl. 15 Atypical), 79 HC + 30-item PDNMS |

---

## Verified v9 Results & Honest Operational Boundaries

- **Track A Differential Benchmark (`N = 260`, 5-fold canonical subject-disjoint CV, `2,000x` cluster bootstrap):**
  - `GeoHarmonic`: **AUROC `0.838 [0.756, 0.912]` (#1)**, **ECE `0.028` (#1)**, Brier `0.069`, mimic AUROC `0.815`, 10-bin Chaibub Neto age/speed audit **`p <= 0.001`**, leading DCA net benefit (`p_t in [0.06, 0.22]`).
  - `SO(2)-Bures-OT`: **BalAcc `0.786` (#1)**, PD vs Mimics `0.816`, PD vs RIL `0.778`.
  - Pairwise Holm-Bonferroni DeLong tests across top canonicalized models yield `p_Holm >= 0.628` (low paired power, `N_PD = 24`; MDE `0.11–0.20` AUROC), supporting **purpose-dependent model selection** rather than a single universal winner.
- **Conformal Selective Prediction (`CGSW`):**
  - At `alpha = 0.15` (`72.7%` coverage, `189/260`), retention reached **`85.0%` BalAcc** (`+6.6 pp` vs. pooled `tau_bar = 0.160` base `78.4%`; `+12.2 pp` vs. per-fold `72.8%`; `98.6%` NPV vs. `90.8%` base; Acc `-3.1 pp`).
  - **Transparent comparator finding:** Matched-coverage naive margin abstention outperformed conformal prediction on selective accuracy (`85.4%–88.7%`), PPV, and 4/5 `alpha` BalAcc levels (`0.05, 0.10, 0.20, 0.25`); see `audits/protocol_s22_33/COUNTEREVIDENCE_REPORT.md`.
- **Cross-Brand, Cross-Hospital & Cross-Modality Validation:**
  - `XSens -> Technoconcept` (`N = 144`): `0.773` zero-shot AUROC (`85.4%` Acc, `93.6%` Spec).
  - Frozen Mobilise-D: `PatchTST-1D (RevIN)` led raw ranking (`0.619` Lab, `0.617` FL `>10 s`, `0.692` FL `<10 s`); healthy anchors lifted `MB-AIMNet` PD-vs-HC to `0.780` (`N = 30`). Frozen `GeoHarmonic` had `0.0%` PD sensitivity and OOD-only deferral (`MS 50.0%, p_Bonf = 0.015`), and Saerens EM MLLS collapsed to the `[0.97, 0.03]` clip floor—identifying where new sites require local labeled recalibration.
  - Track B `gaitndd`: **`0.812`** PD-vs-HC AUROC (`93.3%` Sens) and **`0.733`** OOD AUROC (`HD 36.8%, p_Bonf = 0.028`); `PD vs HD+ALS` specificity collapsed to `0.0%`.
  - Track C PADS (`N = 469`, zero age leakage): `BiTask-SFA-SPD` reached **`69.7%`** movement-only (`0.761` AUROC) and **`74.5%`** +PDNMS (`0.820` AUROC; `0.940` PD-vs-HC) PD-vs-DD BalAcc.
- **Completed Live Negative Ablation (Notebook 08 Exp B, Colab L4, 5 matched seeds):**
  - Removing `U-HSIC` and orthogonality (`lam_u = lam_orth = 0` vs. `0.05`) **improved** Track A AUROC (`0.816` vs. `0.804`; BalAcc `0.664` vs. `0.653`; Age >= 55 `0.779` vs. `0.766`), Mobilise-D In-Lab 5f (`0.469` vs. `0.444`), and FL `>10 s` 5f (`0.626` vs. `0.623`; FL `<10 s` `0.558` vs. `0.578`). This is documented transparently in `v9` and `results/paper1_gait/checkpoints_audit/nb08_v8_expB_summary.json`.

---

## Repository Structure

```text
GeoHarmonic/
├── src/
│   ├── fpcsw/                    # Layer-1 SO(3) physics, Layer-2 CGSW conformal/OOD, Layer-3 XAI & bootstrap
│   └── papers/
│       └── paper1_gait/          # Cohort loaders, SO3-SW-HNet, Bures-OT, MB-AIMNet, ablations, figure scripts (incl. figures_v9_wide.py)
├── notebooks/paper1_gait/        # Notebooks 01..07 (executed) + 08_v8_reviewer_ablations.ipynb
├── scripts/run_v6_colab.py       # Portable end-to-end Colab / DGX runner
├── tests/test_paper1_gait.py     # Unit tests (SO(3), Bures isometry, GL(d) AIM, PADS labels, CV+)
├── results/paper1_gait/
│   ├── figures/                  # Main v9 expanded figures (PDF + PNG) and supplementary v6 figures
│   ├── checkpoints_audit/        # Audited Colab JSON summaries & execution_log_v8_ablations.jsonl
│   ├── table*_v6.{csv,tex}       # Publication tables & confusion_matrices_v6.json
│   ├── EXPERIMENT_RUN_LOG*.md
│   └── v64_final_ablation_results.json
├── audits/
│   ├── MASTER_AUDIT_REPORT.md    # 4-reviewer Master Research Integrity Audit (Deliverables A-H)
│   └── protocol_s22_33/          # All 10 mandatory evidence-integrity & literature protocol artefacts
├── CHANGELOG.md
├── CITATION.cff
├── LICENSE
├── requirements.txt
└── requirements-colab.txt
```

---

## Quick Start & Verification

```bash
pip install -r requirements.txt

# Linux / macOS:
PYTHONPATH=src python -m unittest discover -s tests -p "test_paper1_gait.py" -v

# Windows PowerShell:
$env:PYTHONPATH="src"; python -m unittest discover -s tests -p "test_paper1_gait.py" -v
```

`test_torch_slip_harmonic_net_if_available` skips automatically when PyTorch is absent on a CPU-only machine.

To reproduce GPU stages on Colab L4/A100 or DGX after placing the six public cohorts in the configured data directory:

```bash
PYTHONPATH=src python scripts/run_v6_colab.py --stage all
```

Or run `notebooks/paper1_gait/01_*.ipynb` through `08_v8_reviewer_ablations.ipynb` sequentially (Exp B checkpoints in Notebook 08 are cached automatically; remaining optional ablations are `A, C, D, E, F`).

---

## License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for bibliographic details.  
Corresponding author: Sukhpal Singh (`ssingh1_phd23@thapar.edu`), Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology, Patiala, India.
