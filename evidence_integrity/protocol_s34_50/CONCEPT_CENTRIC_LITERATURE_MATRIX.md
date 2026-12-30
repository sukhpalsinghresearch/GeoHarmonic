# CONCEPT_CENTRIC_LITERATURE_MATRIX — Paper 1 (Webster & Watson 2002, Section 41)

| Concept Theme | Representative Studies | Convergent / Divergent Evidence | Link to Research Question |
|---|---|---|---|
| Multi-pathology mimic & differential gait | `T1_12`, `T1_24`, `T1_23`, `Khan2026NeuroEdgeX`, `Xue2026Turning` | Multi-cohort datasets enable mimic testing, but few evaluate calibration + OOD together. | Defines Track A (8-group) & Track C (PD/DD/HC) tasks. |
| Physics frame & harmonic symmetry | `REF_ZIJLSTRA2003`, `REF_BELLANCA2013`, `REF_VANHEES2014`, `REF_PLOTNIK2007` | Classical `HR_V` reductions in PD diverge from our Paris PD `3.61 > HS 3.25` finding. | Motivates canonical `SO(3)` co-rotation + Layer-3 HR audit. |
| Riemannian SPD & optimal transport | `REF_PENNEC2006`, `REF_BARACHANT2012`, `REF_BHATIA2019`, `REF_MALAGO2018`, `REF_RODRIGUES2019`, `REF_BLEUZE2022` | Strong BCI/EEG transfer; in gait `SO(2)-Bures-OT` leads Track A BalAcc (`0.786`) yet collapses on Mobilise-D. | Tests manifold alignment boundaries under real hospital shift. |
| Deep wearable gait models | `REF_ISMAILFAWAZ2020`, `REF_KIM2022`, `REF_NIE2023`, `T1_05`, `REF_ALHARTHI2026`, `T1_06`, `T1_29`, `T1_19`, `T1_11`, `T1_21` | High single-cohort accuracy; rarely tested frozen across unseen comorbidities with calibrated probabilities. | Forms 8 unified 6-ch baselines + `PatchTST-1D` stream. |
| Conformal, shift & selective prediction | `REF_BARBER2021`, `REF_TIBSHIRANI2019`, `REF_HUANG2006`, `REF_SAERENS2002`, `REF_LIPTON2018` | Finite-sample theory assumes weighted exchangeability; MLLS hits `[0.97, 0.03]` clip floor under severe shift. | Grounds `CGSW` + honest naive-margin comparison. |
| Confounder & shortcut auditing | `REF_FRENKEL2005`, `T1_47`, `Wang2026Shortcuts`, `Aslam2026ConfoundHD` | 2026 audits independently confirm demographic/speed shortcuts dominate naive differential gait accuracy. | Drives 10-bin Chaibub Neto audit & age-free PADS arms. |

Full item-level CSV covering all **46** entries saved to `CONCEPT_CENTRIC_LITERATURE_MATRIX.csv`.
