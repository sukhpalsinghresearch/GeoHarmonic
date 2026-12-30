# EDITORIAL_SCREENING_REPORT — Paper 1 (Section 38, Pre-Peer-Review)

> *Per Section 38, no artificial acceptance probabilities are assigned.*

| # | Editor Question | Assessment | Status / Action |
|---|---|---|---|
| 1 | What is the research problem? | Differential wearable PD screening fails from speed shortcuts, frame shift, unseen mimics, and uncalibrated probabilities. | Clear in title, abstract, Intro P1–P2. |
| 2 | Why is it important? | 18–20% clinical PD revision rate; screening clinics see CVA, RIL, CIPN, HOA/KOA, ACL, HD, ALS. | Clear with `REF_RIZZO2016`. |
| 3 | What is genuinely unresolved? | Joint evaluation of physics alignment, calibration, naive-margin vs conformal retention, open-set OOD, and confounder audits. | Clear after integrating 2026 refs (`Khan2026NeuroEdgeX`, `Wang2026Shortcuts`, `Aslam2026ConfoundHD`, `Xue2026Turning`). |
| 4 | What did the researchers actually do? | Canonical `SO(3)` + 5-stream engine + CGSW across 6 cohorts (`N=1,089` pub / `1,078` QC). | Clear; exact code-verified equations (1)–(9). |
| 5 | What did they discover? | Purpose-dependent leadership (`0.838`/`0.028` vs `0.786`), `p<=0.001` permutation pass, `+6.6 pp` BalAcc retention, OOD flags (`MS 50%`, `HD 36.8%`), frozen MLLS collapse, `U-HSIC` falsification. | Clear & honest. |
| 6 | Distinctive contribution? | Unified evaluative/auditing protocol + failure-boundary characterization (not overstated architectural breakthrough). | Honest & defensible. |
| 7 | Evidence proportional to claims? | Yes: `p_Holm >= 0.628` stated explicitly, naive margin lead disclosed, `0.0%` frozen PD sens. disclosed, `U-HSIC` demoted. | **SATISFIED** |
| 8 | Why IEEE JBHI? | Strong wearable signal processing + trustworthy biomedical ML + public MIT code. | **SATISFIED** |
| 9 | Differentiated from existing work? | Now explicitly cites 2026 competitors (`NeuroEdge-X`, `Wang2026Shortcuts`, `Aslam2026ConfoundHD`, `Xue2026Turning`) alongside `MSPA-Net`, `G-MASA-TCN`, `FM-FoG`, `PADS`. | **SATISFIED** |
| 10 | Desk-rejection risks? | (a) Small `N_PD=24` in Track A (explicitly reported MDE `0.11–0.20`); (b) Stacked OOF vs 2-level nested CV — **RESOLVED by NB08 Exp D** (`0.830` nested CV, `-0.008` gap); (c) All NB08 ablations `A, B, C, D, E, F` — **COMPLETED on NVIDIA L4 (`5,512.1 s`, zero errors)** and integrated into Paper 1 `v11` + Table S7b. | **LOW / MITIGATED** |
