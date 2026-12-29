# EVIDENCE_DEPENDENCY_REPORT (Section 23)

| Foundational Claim | Source Basis | Dependency / Circularity Risk |
|---|---|---|
| 18-20% PD diagnostic revision rate | REF_RIZZO2016 (meta-analysis, Neurology 2016) | Low (established consensus review; cite primary autopsy series if needed) |
| SO(3) Rayleigh-quotient AP axis & Bellanca 20-HR | REF_ZIJLSTRA2003, REF_BELLANCA2013 (primary) | Medium (HR_V paradox PD 3.61 > HS 3.25 in Clinical Gait contradicts Bellanca classical reduction) |
| Bures-Wasserstein tangent isometry & GL(d) AIM | REF_BHATIA2019, REF_MALAGO2018, REF_PENNEC2006 (primary math) | Low (independently proved in Supp S1.A/B & unit-tested <1e-7) |
| Conformal finite-sample weighted exchangeability | REF_BARBER2021, REF_TIBSHIRANI2019 (primary math) | High if misstated (heuristic omega_med + external mondrian=False + MLLS clip relax theorem) |
| Track A 16-model benchmark & mimic claims | Single cohort: T1_12 Clinical Gait (N=260, N_PD=24) | High benchmark concentration (T1_12, T1_05, REF_ALHARTHI2026 all reuse the same 260-subject Paris cohort) |
| PADS differential smartwatch claims | Single cohort: T1_24 PADS (N=469) | Medium (NeuroEdge-X 2026 also targets PADS/smartwatch — compare before v9) |
| U-HSIC invariance improves FL transfer | Earlier NB04 confounded checkpoint (invalidated) | CRITICAL — FALSIFIED by live nb08_v8_expB_summary.json! Demote claim in v9. |
