# METHODOLOGICAL_BIAS_REGISTER — Paper 1 (Section 44)

| ID | Category | Source | Mitigation | Residual |
|---|---|---|---|---|
| `B01` | Selection bias | Volunteer/clinic recruitment in public secondary cohorts | Multi-cohort design across 6 datasets | High external uncertainty |
| `B02` | Sampling bias | Severe PD imbalance in Track A (24/260 = 9.2%) | Report BalAcc, AUPRC, Spec@80, PPV/NPV | Low PD statistical precision |
| `B03` | Measurement bias | Cross-brand axis polarity, 60 vs 100 Hz, noise floors | Guarded SI + van Hees + SO(3) co-rotation | Residual device noise shift |
| `B04` | Information bias | Incomplete clinical staging (medication/UPDRS-III missing in Paris) | Explicitly disclosed in Sec III-A & V | Unresolved in public data |
| `B05` | Verification bias | Clinical PD diagnosis has 18–20% revision rate (Rizzo 2016) | Acknowledged; focus on screening/deferral | Label noise ceiling |
| `B06` | Confounding | Age gap (PD 74.3 vs HS 39.8 yr) & speed gap (CVA 0.71 < PD 0.94) | 10-bin Chaibub Neto audit + age-free PADS | Residual confounding in older bins |
| `B07` | Label uncertainty | Mixing Atypical Parkinsonism with PD inflates PADS benchmarks | Strictly isolated inside DD (276/114/79) | Mitigated |
| `B08` | Dataset artefacts | Corridor length / turning / walking aids affect HR_V & FL bouts | Straight-bout gate (`|omega_V|<0.52`), subgroup disclosure | Moderate residual effect |
| `B09` | Site/device effects | Paris vs EU Mobilise-D Dynaport MM+ hardware & case-mix | 3-protocol transfer audit + OOD gate | Requires local recalibration |
| `B10` | Demographic imbalance | Age/sex skew across cohorts (`gaitndd` 51.7 yr vs Paris PD 74.3 yr) | PADS age-matched arm (`N=436`, sex-weighted) | Partially mitigated |
| `B11` | Data leakage | Subject/trial/window overlap; outer-test tuning | Subject-disjoint splits; inner ES; OOF stacker disclosed | Mild outer-train OOF coupling |
| `B12` | Estimation bias | Fixed-OOF cluster bootstrap excludes retraining variance | Disclosed in Sec III-D & Supp S4 | Residual CI optimism |
| `B13` | Selective reporting | Highlighting conformal gains or U-HSIC while hiding null results | Both reported prominently in main text & COUNTEREVIDENCE | Mitigated |
| `B14` | Shared dependencies | Single-cohort reuse across T1_12, T1_05, REF_ALHARTHI2026 | Added Mobilise-D, FoG-STAR, gaitndd, PADS | Moderate concentration |
