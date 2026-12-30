# VENUE_SPECIFIC_COVER_LETTER — IEEE JBHI (Section 37)

**To:** Editor-in-Chief, *IEEE Journal of Biomedical and Health Informatics*  
**Date:** 2026-12-30  
**Article Type:** Regular Paper (8-page fee-free format, with Supplementary Material)  
**Title:** *GeoHarmonic: Physics-Constrained Riemannian-Harmonic Gait Analysis and Conformal Selective Screening for Parkinson's Disease*  
**Authors:** Sukhpal Singh (Corresponding Author), Husanbir Singh Pannu, and Poonam Saini  

Dear Editor,

Please find enclosed our Regular Paper submission, *GeoHarmonic: Physics-Constrained Riemannian-Harmonic Gait Analysis and Conformal Selective Screening for Parkinson's Disease*, for consideration in the *IEEE Journal of Biomedical and Health Informatics*.

Although wearable inertial, insole, and smartwatch studies report strong discrimination for Parkinson's disease (PD), real-world screening clinics confront slow-walking non-PD mimics, heterogeneous hardware mounting frames across hospitals, unseen chronic comorbidities, and uncalibrated probabilities under shift. Existing studies typically evaluate discrimination on single cohorts without jointly auditing physics alignment, mimic trade-offs, calibration, selective prediction against naive margin baselines, open-set shift detection, and confounder shortcuts.

This study contributes an integrated, subject-disjoint evaluation framework across six public de-identified cohorts (`N = 1,089` published; `1,078` QC-passed; zero participant overlap) combining bout-local `SO(3)` co-rotation, a five-stream Riemannian-harmonic and neural ensemble (`GeoHarmonic`), and a Conformal Gait Safety Wrapper (`CGSW`). Key verified findings include:

1. On 8-pathology Clinical Gait (`N = 260`), `GeoHarmonic` achieves `0.838` AUROC (`95% CI [0.756, 0.912]`; true two-level nested CV `0.830 [0.731, 0.912]`; `p_Holm >= 0.628` vs. top canonicalized baselines), lowest ECE (`0.028`), and `0.815` mimic AUROC while clearing 10-bin age and speed permutations (`p <= 0.001`). `SO(2)-Bures-OT` leads balanced accuracy (`0.786`) and RIL separation (`0.778`), supporting purpose-dependent model selection.
2. Controlled 1,356-trial Layer-1 ablations show canonical `SO(3)` co-rotation lifts cross-brand `XSens -> Technoconcept` transfer (`N = 144`) from `0.432` to `0.756` (`+32.4 pp`, `SO(2)-Bures-OT`) and `0.638` to `0.773` (`+13.5 pp`, `MB-AIMNet`), while improving Track A `Bures-OT` over unrotated jerk (`+0.091 [+0.024, +0.163]`); within-site gravity-only slightly edges full `SO(3)` for 1D deep and tabular baselines, reported transparently.
3. Retrospective fold-disjoint conformal retention (`alpha = 0.15`, `72.7%` coverage) reaches `85.0%` BalAcc (`+6.6 pp` vs. pooled `78.4%`; `98.6%` NPV), reported alongside matched-coverage naive margin abstention (which leads selective accuracy and 4/5 `alpha` BalAcc levels) and base-model CGSW (`Bures-OT 81.7%`, `LightGBM 79.9%`).
4. Frozen cross-hospital and cross-modality audits expose concrete operating boundaries: on Mobilise-D, paired `N = 30` healthy anchoring showed high draw variance (`0.581 +/- 0.087`) with no In-Lab lift (`0.780` vs. `0.800` ZS), Saerens EM MLLS collapsed to `[0.97, 0.03]` with `0.0%` frozen PD sensitivity and OOD-only deferral (`MS 50.0%`, `p_Bonf = 0.015`; `gaitndd` `HD 36.8%`, `p_Bonf = 0.028`). Brand stratification resolved the pooled `HR_V` elevation (`Technoconcept` PD `3.66` vs. HS `3.67`; `XSens` PD `3.10` vs. HS `3.10`). On PADS (`N = 469`, zero age leakage), `BiTask-SFA-SPD` reaches `69.7%` move-only and `74.5%` +PDNMS PD-vs-DD BalAcc (`5.8%` empty `{}` sets isolated at `alpha = 0.25`).
5. Completed matched 5-seed ablations (Notebook 08, Experiments A–F, Table S7b) transparently report `U-HSIC`/orthogonality as a negative ablation (`0.816` vs. `0.804` Track A; `0.667` vs. `0.645` Brand A->B) and harmonized `fp32`/40-epoch 1D baselines (`0.779–0.824` AUROC, ECE `0.107–0.216`).

These findings align directly with *IEEE JBHI*'s focus on trustworthy, calibrated, and rigorously audited biomedical informatics rather than single-metric benchmark reporting. All code, unit tests, notebooks, and integrity audit artefacts are publicly available under the MIT license at https://github.com/sukhpalsinghresearch/GeoHarmonic.

**Declarations (to be verified by all authors prior to portal upload):**
- Originality: This manuscript is original, has not been published previously, and is not under consideration elsewhere.
- Ethics: All six datasets are public, de-identified secondary cohorts approved under their original institutional protocols; no new human data were collected.
- Funding: This work received no external funding.
- Conflicts of interest: None declared.
- Author approval: All three authors have reviewed and approved the final manuscript.

Sincerely,  
**Sukhpal Singh** (Corresponding Author)  
Department of Computer Science and Engineering  
Thapar Institute of Engineering and Technology, Patiala, India  
E-mail: `ssingh1_phd23@thapar.edu` | ORCID: `0009-0005-5458-1300`
