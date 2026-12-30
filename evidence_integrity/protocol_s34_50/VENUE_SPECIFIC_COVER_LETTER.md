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

1. On 8-pathology Clinical Gait (`N = 260`), `GeoHarmonic` achieves `0.838` AUROC (`95% CI [0.756, 0.912]`, `p_Holm >= 0.628` vs. top canonicalized baselines), lowest ECE (`0.028`), and `0.815` mimic AUROC while clearing 10-bin age and speed permutations (`p <= 0.001`). `SO(2)-Bures-OT` leads balanced accuracy (`0.786`) and RIL separation (`0.778`), supporting purpose-dependent model selection.
2. Retrospective fold-disjoint conformal retention (`alpha = 0.15`, `72.7%` coverage) reaches `85.0%` BalAcc (`+6.6 pp` vs. pooled `78.4%`; `98.6%` NPV), reported transparently alongside matched-coverage naive margin abstention, which leads selective accuracy and 4/5 `alpha` BalAcc levels.
3. Frozen cross-hospital and cross-modality audits expose concrete operating boundaries: healthy anchors lift `MB-AIMNet` PD-vs-HC to `0.780` on Mobilise-D (`N = 30`), whereas Saerens EM MLLS collapses to `[0.97, 0.03]` with `0.0%` frozen PD sensitivity and OOD-only deferral (`MS 50.0%`, `p_Bonf = 0.015`; `gaitndd` `HD 36.8%`, `p_Bonf = 0.028`). On PADS (`N = 469`, zero age leakage), `BiTask-SFA-SPD` reaches `69.7%` move-only and `74.5%` +PDNMS PD-vs-DD BalAcc.
4. A matched 5-seed ablation confirms that removing `U-HSIC` and orthogonality improves Track A (`0.816` vs. `0.804` AUROC) and two Mobilise-D splits, reported transparently as a negative ablation.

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
