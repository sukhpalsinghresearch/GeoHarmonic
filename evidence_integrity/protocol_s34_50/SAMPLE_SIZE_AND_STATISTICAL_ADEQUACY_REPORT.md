# SAMPLE_SIZE_AND_STATISTICAL_ADEQUACY_REPORT — Paper 1 (Section 43)

- **Independent Experimental Unit:** Unique human participant (never trials, bouts, or windows). Zero subject-ID overlap verified programmatically across all 6 cohorts (`N=1,089` pub / `1,086` extractable / `1,078` QC-passed).
- **Fixed Retrospective Sample Sizes & Estimation Precision (No Manufactured Retrospective Power):**
  - **Clinical Gait (`N=260`, `N_PD=24`, 9.2% prevalence):** Paired DeLong MDE (`80%` power, `alpha=0.05`) is approximately **`0.11–0.20` AUROC**, explaining why `p_Holm >= 0.628` across top canonicalized models. Only **5 of 10 age deciles** contain PD cases (`PD 74.3 +/- 11.4` vs `HS 39.8 +/- 20.2` yr). Events-per-variable (EPV) for the 5-stream L2 stacker is `24 / 5 = 4.8` (regularized `C=0.15` mitigates overfitting, but variance remains wide: `95% CI [0.756, 0.912]`).
  - **Mobilise-D TVS (`N=105` In-Lab, `96` FL`>10 s`, `97` FL`<10 s`; `19–20` PD):** Small subgroup sizes (`10–20`/pathology) yield wide Wilson CIs on OOD flag rates (e.g., MS `9/18 = 50.0% [29.0%, 71.0%]`). HRA excludes 9–10 healthy anchors (`N_eval=95/87/88`; PD-vs-HC `N=30`).
  - **FoG-STAR (`N=22` enrolled / `16` QC-passed):** High variance exploratory OFF-med boundary check only.
  - **`gaitpdb` -> `gaitndd` (`N=165 -> 63`; 15 PD, 16 HC, 19 HD, 13 ALS):** Adequate for binary OOD signal detection (`HD 7/19 = 36.8%`), underpowered for fine multi-class intervals.
  - **PADS (`N=469`: 276 PD, 114 DD, 79 HC):** Strongest statistical precision across the study (`EPV` favorable; `5x5` repeated stratified CV).
- **Clustered Resampling:** Track A 95% CIs use `2,000x` participant-level cluster bootstrap (reflecting test-sampling variance of fixed OOF scores, not full retraining variance).
