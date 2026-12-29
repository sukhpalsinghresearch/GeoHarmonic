# GeoHarmonic & Conformal Gait Safety Wrapper (CGSW)

Official MIT-licensed code, unit tests, notebooks, verified result tables, figures, and research-integrity audit artefacts for:

> **GeoHarmonic: Physics-Constrained Riemannian-Harmonic Gait Analysis and Conformal Selective Screening for Parkinson's Disease**  
> *Sukhpal Singh, Husanbir Singh Pannu, and Poonam Saini (2026)*  
> *IEEE Journal of Biomedical and Health Informatics (JBHI), v8 audited release*

Raw de-identified patient datasets are not redistributed in this repository; download each cohort directly from its original published source listed below.

---

## Key Highlights (v8 Audited Release)

- **Six Public Cohorts (`N = 1,089` published, `1,086` extractable, `1,078` QC-passed, zero subject overlap):**
  - **Track A (Lower-Back 100 Hz IMU):** Paris Clinical Gait (`N=260`, 1,356 trials, 8 pathologies across XSens & Technoconcept), frozen Mobilise-D TVS (`N=105` In-Lab; `N=96` FL >10 s; `N=97` FL <10 s across 6 chronic cohorts), and frozen OFF-medication FoG-STAR (`N=22` enrolled / `16` QC-passed).
  - **Track B (Bilateral 100 Hz VGRF Insoles):** PhysioNet `gaitpdb` (`N=166` pub / `165` QC) -> frozen `gaitndd` (`N=64` pub / `63` QC: 15 PD, 16 HC, 19 HD, 13 ALS).
  - **Track C (Bilateral 100 Hz Smartwatches):** PhysioNet PADS (`N=469`: 276 PD, 114 DD incl. 15 Atypical Parkinsonism, 79 HC; zero age leakage in movement-only arms).
- **Track A Differential Benchmark (`5-fold` canonical subject-disjoint split, `2,000x` cluster bootstrap):**
  - `GeoHarmonic-v6`: **AUROC `0.838 [0.756, 0.912]` (#1)**, **ECE `0.028` (#1)**, mimic AUROC `0.815`, 10-bin Chaibub Neto age/speed permutation audit **`p <= 0.001`**, leading Decision Curve Analysis net benefit across `p_t in [0.06, 0.22]`.
  - `SO(2)-Bures-OT`: **BalAcc `0.786` (#1)** and RIL separation `0.778`.
  - Pairwise DeLong tests across top models yield `p_Holm >= 0.628`, supporting **purpose-dependent model selection** rather than a single universal winner.
- **Conformal Selective Prediction (`CGSW`):**
  - At `alpha=0.15` (`72.7%` coverage), fold-disjoint conformal retention reached **`85.0%` BalAcc** (`+6.6 pp` over matched pooled base `78.4%`; `+12.2 pp` over per-fold `72.8%`; `98.6%` NPV vs. `90.8%` prevalence base; Acc `-3.1 pp`).
  - Benchmarked transparently against naive margin abstention, which beats conformal on selective accuracy, PPV, and 4/5 `alpha` BalAcc levels (`audits/protocol_s22_33/COUNTEREVIDENCE_REPORT.md`).
- **Cross-Hospital, Open-Set OOD & Cross-Modality Validation:**
  - `XSens -> Technoconcept` (`N=144`): `0.773` zero-shot AUROC.
  - Frozen Mobilise-D: healthy-reference anchoring (`N=30`) lifted `MB-AIMNet` PD-vs-HC AUROC to `0.780`, while `PatchTST-1D` was the strongest raw ranker. Frozen `GeoHarmonic` showed `0.0%` PD sensitivity and OOD-only deferral (`MS 50.0%, p_Bonf=0.015`), and Saerens EM MLLS collapsed to the `[0.97, 0.03]` clip floor—marking where external sites require local labeled recalibration.
  - Track B `gaitndd`: `0.812` PD-vs-HC AUROC and `0.733` open-set OOD AUROC (`HD 36.8%, p_Bonf=0.028`).
  - Track C PADS: `BiTask-SFA-SPD` reached **`69.7%`** movement-only and **`74.5%`** +PDNMS PD-vs-DD BalAcc.

## Live Notebook 08 Ablation Status (`08_v8_reviewer_ablations.ipynb`)

- **Experiment B (`U-HSIC` / Orthogonality matched 5-seed ablation) — COMPLETED on Colab NVIDIA L4** (`results/paper1_gait/checkpoints_audit/nb08_v8_expB_summary.json`):
  - `matched_no_uhsic_orth` (`lam_u=0.0, lam_orth=0.0`) outperformed `matched_full_hnet` (`0.05, 0.05`) on Track A AUROC (`0.816` vs. `0.804`, BalAcc `0.664` vs. `0.653`, Age>=55 `0.779` vs. `0.766`), Mobilise-D Lab 5f (`0.469` vs. `0.444`), and FL>10 s 5f (`0.626` vs. `0.623`), while `matched_full_hnet` only edged FL<10 s 5f (`0.578` vs. `0.558`).
  - This confirms the internal `v64` falsification (`0.842` vs. `0.829`); `U-HSIC`/orthogonality is flagged for demotion to a negative ablation in any future `v9` revision.
- **Experiments A & C patched and ready:** Run `notebooks/paper1_gait/08_v8_reviewer_ablations.ipynb` on Colab L4 (cached Exp B checkpoints skip automatically) to finish `A, C, D, E, F`.

---

## Repository Structure

```text
GeoHarmonic/
├── src/
│   ├── fpcsw/                    # Layer-1 SO(3) physics, Layer-2 CGSW conformal/OOD, Layer-3 XAI & bootstrap
│   └── papers/
│       └── paper1_gait/          # Cohort loaders, SO3-SW-HNet, Bures-OT, MB-AIMNet, ablations, figure scripts
├── notebooks/paper1_gait/        # Notebooks 01..07 (executed) + 08_v8_reviewer_ablations.ipynb
├── scripts/run_v6_colab.py       # Portable end-to-end Colab/DGX runner
├── tests/test_paper1_gait.py     # Unit tests (SO(3), Bures isometry, GL(d) AIM, PADS labels, CV+)
├── results/paper1_gait/
│   ├── figures/                  # Main v8/v7 figures and supplementary v6 figures (PDF + PNG)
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

Note: `test_torch_slip_harmonic_net_if_available` skips automatically when PyTorch is not installed in a CPU-only local environment.

To reproduce GPU experiments end-to-end on Colab L4/A100 or DGX (after placing the six public cohorts in the configured Drive/data directory):

```bash
PYTHONPATH=src python scripts/run_v6_colab.py --stage all
```

Or open the notebooks sequentially from `notebooks/paper1_gait/01_*.ipynb` through `08_v8_reviewer_ablations.ipynb`.

---

## License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for bibliographic metadata.
