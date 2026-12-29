# Master Research Integrity, Scientific Quality, and Pre-Submission Audit Report

**Paper:** *GeoHarmonic: Physics-Constrained Riemannian-Harmonic Gait Analysis and Conformal Selective Screening for Parkinson's Disease*  
**Target Venue:** *IEEE Journal of Biomedical and Health Informatics* (JBHI), 8-page fee-free regular paper  
**Audited Edition:** `paper1_ieee_jbhi_8page_v8.{tex,pdf}` (8 pages, 699,273 B) & `supplementary_ieee_jbhi_8page_v8.{tex,pdf}` (9 pages)  
**Audit Date:** 2026-12-29  
**Audit Scope:** Objectives, citations/BibTeX (46/46), cohorts/leakage, Python implementation vs. Eqs. (1)–(9), 5 raw executed Colab JSON checkpoints, `v64_final_ablation_results.json`, manuscript/supplement prose, figures, tables, reproducibility, and 4 independent adversarial reviewer assessments.

---

## A. Research Audit Report (`AUDIT-001` – `AUDIT-021`)

| ID | Severity | Affected File / Section | Description of Problem | Supporting Evidence | Proposed Corrective Action | Action Actually Taken | Verification Performed | Status |
|---|---|---|---|---|---|---|---|---|
| `AUDIT-001` | CRITICAL | `v8.tex` Eqs. (4), (8); Fig. 1 | Eq. (8) & Fig. 1 omitted learned L2 weights $w_m$ and collided with mimic weight $w_m=1.15$ in Eq. (4). | `stage_runners_v6.py:739-756`; `nb04_v61_geoharmonic_stack.json` | Rename mimic weight to $\omega_{\mathrm{mim}}=1.15$; write $\hat{p}_{\mathrm{Geo}}=\sigma(\sum_m w_m \ell_m + b)$; state `class_weight=None`. | Applied in `v8.tex`, `figure1_v8_architecture_horizontal.{pdf,png}`, and Supp. S4 exact weights. | Checked vs. JSON (`[0.2050, 0.0848, 0.1911, 0.1352, 0.0563]`, $b=-0.3513$) & visual inspection. | RECTIFIED |
| `AUDIT-002` | CRITICAL | `supp_v8.tex` Table S9 (`T1_19`, `T1_11`) | Unverified `93.0% / 0.925 F1` attributed to paywalled `T1_19` Zhao et al. (IEEE JBHI 2026); `T1_11` also ABS-only. | OpenAlex abstract for `10.1109/jbhi.2025.3605772` lacks `93.0%` and `0.925 F1`. | Remove unverified numbers; mark `T1_19` & `T1_11` honestly as `abs. only; paywalled`. | Removed `93.0%/0.925 F1`; updated Table S9 and Table S8 (`N/R (abs.)`). | Inspected Supp. p. 8 PDF render & BibTeX JSON. | RECTIFIED |
| `AUDIT-003` | CRITICAL | `v8.tex` Abstract, Sec. I, IV-D, VI; Fig. 4a; `supp_v8.tex` Table S3 (`R3-01`) | Headline `+12.2 pp` conformal BalAcc gain mixed two different base thresholds: `85.0%` came from `nb05` pooled $\bar{\tau}=0.160$ (`78.4%` BalAcc, `84.6%` Acc), NOT Table II per-fold $\tau_f^*$ (`72.8%` BalAcc, `81.2%` Acc). True gain over matched pooled base is `+6.6 pp`, while Acc drops `-3.1 pp`. | `nb05_v6_full_results.json` (`track_a_risk_coverage`) vs. `nb04_v6_oof_geoharmonic_v6.json` (`subject_metrics`). | Report both bases explicitly across Abstract, Intro, Results IV-D, Fig. 4a, Table S3 footnote, and Conclusion. | Updated all locations in `v8.tex` & `supp_v8.tex` Table S3 footnote. | Re-verified arithmetic (`85.03-78.43=+6.60 pp`, `81.48-84.62=-3.13 pp`). | RECTIFIED |
| `AUDIT-004` | CRITICAL | `v8.tex` Sec. I, IV-D; `supp_v8.tex` Table S3 (`R3-02`) | Text highlighted only $\alpha=0.15$ BalAcc (`85.0%` vs `78.2%`) against naive margin, omitting that naive margin beats conformal on Acc (`85.4%–88.7%`), PPV, and 4/5 $\alpha$ BalAcc levels (`0.05, 0.10, 0.20, 0.25`). | `nb05_v6_full_results.json` (`track_a_naive_risk_coverage`). | Add full naive margin columns to Table S3 and state trade-offs transparently in Intro & IV-D. | Added 3 columns (`Naive Acc%`, `Naive BalAcc%`, `Naive PPV%`) to Table S3; revised prose neutrally. | Verified all 15 naive cells directly from `nb05_v6_full_results.json`. | RECTIFIED |
| `AUDIT-005` | CRITICAL | `v8.tex` Abstract, Sec. IV-C, Table III; `supp_v8.tex` S4 & Table S6 (`R3-03`) | Mobilise-D Saerens EM MLLS collapsed to its `[0.97, 0.03]` clip floor on all 3 splits (true PD `19.0%–19.8%`); `GeoHarmonic (HRA+CGSW)` had `0.0%` PD sensitivity, `0.0%` conformal ambiguity, `0.0%` sel. PPV, and `0.500` sel. BalAcc (all deferrals = OOD flags). Track B `PD vs HD+ALS` had `0.0%` specificity. | `nb05_v6_full_results.json` (`mobilise_d`, `track_b_external`). | Disclose MLLS collapse, `0.0%` ambiguity/sens, `0.500` sel. BalAcc, and `0.0%` Track B specificity explicitly. | Disclosed in Abstract, Sec. IV-C, Table III footnote, Discussion, Supp. S4 item (6), and Table S6 footnote. | Verified exact JSON values on all 3 Mobilise-D splits and `gaitndd`. | RECTIFIED |
| `AUDIT-006` | MAJOR | `v8.tex` Sec. I, IV-A, V; Fig. 1 (`R1-01`) | Claiming $\mathrm{SO}(3)$ "stabilizes eight deep networks" lacked a raw-vs-$\mathrm{SO}(3)$ ablation (`so3_layer1_ablation` in `v64` matched `0/1356` trials due to a `Path(lb).stem` key bug). | `v64_final_ablation_results.json:4135` (`n_matched_trials: 0`). | Remove causal "stabilizes" wording; keep unexecuted raw-vs-$\mathrm{SO}(3)$ sweep clearly listed as future work/unresolved Colab run. | Revised Intro, IV-A, Discussion to "canonicalizes/placed... in one frame"; retained boundary in Sec. V. | Text grep & Section G tracking. | UNRESOLVED (wording fixed; ablation unexecuted) |
| `AUDIT-007` | MAJOR | `v8.tex` Sec. IV-A, IV-C; `supp_v8.tex` S4 (`R1-02`) | Internal matched `w/o U-HSIC/Orth.` ablation (`0.842` AUROC, `0.701` BalAcc) outperformed parent (`0.829`, `0.655`); external Table S6 `w/o U-HSIC` used an earlier confounded NB04 checkpoint ($\lambda_h=0.10, \omega_{\mathrm{mim}}=2.0$, no inner ES). | `v64_final_ablation_results.json` vs. `stage_runners_v6.py:662-664`. | Disclose exact mismatch and report both internal gain (`+1.3 pp` AUROC, `+4.6 pp` BalAcc) and external checkpoint caveat; run matched external checkpoint later on Colab. | Updated `v8.tex` IV-A, IV-C, Sec. V, and Supp. S4 item (4). | Verified code & JSON checkpoints. | UNRESOLVED (wording fixed; matched ext. run pending) |
| `AUDIT-008` | MAJOR | `v8.tex` Sec. III-B, IV-A, V; Fig. 1 (`R2-01`) | Fig. 1 & prose claimed all 8 deep baselines consumed 9-ch co-rotated jerk, whereas `stage_runners_v6.py` feeds 6-ch `[acc, gyro]` (no jerk) to all 8 deep baselines including `PatchTST-1D`. | `stage_runners_v6.py:489, 526-534, 1141`. | Fix Fig. 1 box 5 to `"RevIN 6-ch"` and clarify 6-ch vs 9-ch inputs throughout prose. | Fixed `figure1_v7_horizontal.py`, re-rendered Fig. 1 `v8`, updated Intro, III-B, IV-A, V, and Supp. S4. | Visual check of `figure1_v8_architecture_horizontal.png` & text read. | RECTIFIED |
| `AUDIT-009` | MAJOR | `v8.tex` Sec. IV-C; `supp_v8.tex` Table S6 (`R1-06`, `R2-02`) | `Bures-OT w/o Procrustes` disabled *both* Procrustes *and* 3-quantile speed maps (`n_speed_quantiles=1`), and was compared against `U-RPA` while all Mobilise-D values sat near chance (`0.407–0.513`). | `stage_runners_v6.py:1004-1009, 1168-1169`. | Rename comparator honestly to `Bures-OT w/o Proc./SpdMap (U-RPA)` and drop claim that Procrustes improved AUROC. | Renamed in IV-C & all 3 splits of Table S6; stated Procrustes did not raise cross-site AUROC. | Verified PDF render of p. 5 & Supp. p. 7. | RECTIFIED (rerun with `n_speed_quantiles=3` optional) |
| `AUDIT-010` | MAJOR | `v8.tex` Sec. III-D, Table III; `supp_v8.tex` S4 & Table S6 (`R2-03`) | Blanket "class-conditional Mondrian" wording contradicted code passing `mondrian=False` on both external tracks (`gaitndd`, Mobilise-D). | `stage_runners_v6.py:1164, 1277`. | Explicitly distinguish Track A (`mondrian=True`, 1D) from Track B & Mobilise-D (`mondrian=False`, pooled). | Added right after Eq. (9), Table III footnote, Supp. S4 item (6), Table S6 footnote. | Code-to-prose cross-check. | RECTIFIED |
| `AUDIT-011` | MAJOR | `v8.tex` Sec. III-C; `supp_v8.tex` S4 (`R1-04`, `R2-04`, `R2-06`) | Track C `BiTask-SFA-SPD` was unspecified, misinterpretable as pyts symbolic SFA (it contains none), omitted `use_gender_w=True` on `age_matched`, and didn't note `73.0%->83.6%` came from `v64` (superseding `nb04` `73.7%->84.7%`) or `+PDNMS` empty-set non-monotonicity (`98.7%->91.7%`). | `stage_runners_v6.py:830-866, 908`; `v64_final_ablation_results.json`; `nb04_v61_pads_4arms.json`. | Fully specify `BiTask-SFA-SPD` (`0.55 MB-AIMNet + 0.45 [0.65 LGBM + 0.35 LogReg]`, 556-D), clarify `SFA`, sex-weighting, `v64` source, and `{}` empty sets. | Updated `v8.tex` III-C, IV-D, and Supp. S4 item (5). | Verified against `v64` and `nb04` JSONs. | RECTIFIED |
| `AUDIT-012` | MAJOR | `v8.tex` Abstract, Sec. IV-A, IV-B, V, VI (`R1-03`, `R1-11`, `R3-07`, `R3-08`) | Non-significant DeLong tests (`p_Holm >= 0.628`, low paired power `MDE 0.11–0.20`) and "confounder-invariant (`p=0.001`)" overclaimed despite 5/10 empty PD age deciles. | Table II; `nb05` `pd_per_bin`: `{0,0,0,0,4,0,3,4,6,7}`. | Add `p_Holm >= 0.628` and MDE in text; change to `p <= 0.001` "above-age/speed-null" and note 5 non-empty PD age deciles. | Updated Abstract, Intro, IV-A, IV-B, Discussion, Conclusion, Fig. 1 `v8`. | Recalculated Hanley-McNeil SE & verified `pd_per_bin`. | RECTIFIED |
| `AUDIT-013` | MAJOR | `v8.tex` Sec. IV-C, Table III, `supp_v8.tex` S4 (`R3-04`, `R3-06`, `R1-09`) | Selective Bonferroni reporting (`COPD p=0.037`, `PD p=0.042` unadjusted next to `MS p_Bonf=0.015`); unpaired HRA `N=30` vs ZS `N=40` without CI; `n_PD=1` walking-aid stratum; `Faithful BOSS` trailed published BOSS by `14.1/5.8 pp`. | `nb05_v6_full_results.json`; `nb03_v6_pads_baseline_summary.json`. | Add `p_Bonf` (`0.183`, `0.211`, `m=15: 0.046`), qualify `N=30`/unpaired, flag `n_PD=1`, note `3/6` QC-failed FoG-STAR, tone down Varghese delta. | Updated Sec. IV-C, IV-C Track C paragraph, Table III, and Supp. S4. | Verified Fisher & exact counts from JSONs. | RECTIFIED |
| `AUDIT-014` | MAJOR | `v8.tex` Sec. III-D, V; `supp_v8.tex` S4 (`R1-07`, `R2-05`, `R3-05`) | Training/eval hygiene disclosures: OOF stacker coupling (`Z_all[tr]`), in-sample $\tau_f^*$ vs 3-fold inner CV, Fold-0 80%-source ext. neural weights, `SO3-SW-HNet` full-train temp $T$, `bf16` 30-ep baselines vs `fp32` 40-ep `HNet`, and internal vs external LightGBM hyperparameter mismatch. | `baselines.py:53-66`; `stage_runners_v6.py:642, 662, 1018-1022`; `slip_harmonic_net.py:212-218`. | Disclose all 6 asymmetries explicitly in Methods/Discussion/Supp. S4; optional harmonization rerun noted in Sec. G. | Disclosed completely in `v8.tex` III-D, V and `supp_v8.tex` S4 items (1), (2), (7). | Inspected Python code & compiled PDFs. | RECTIFIED (optional rerun in Sec. G) |
| `AUDIT-015` | MAJOR | `supp_v8.tex` Tables S8 & S9 (`R1-08`, `R1-10`) | Table S8 asserted definitive `"No"` for paywalled `T1_19`/`T1_11`; Table S9 row 6 mixed `PatchTST-1D` `FL<10s` (`0.692`) with `MB-AIMNet` In-Lab `HRA PD-vs-HC` (`0.780`); `FM-FoG` scratch labeled `Direct`. | `supp_v8.tex` lines 292-341. | Use `"N/R (abs.)"`/`"N/R"` in S8; split `PatchTST-1D` into 2 rows in S9; label `FM-FoG` as `Arch. Adapt. (No Pretrain)`. | Updated both tables cleanly. | Visually verified Supp. p. 8 PDF. | RECTIFIED |
| `AUDIT-016` | MAJOR | `results/paper1_gait/checkpoints_audit/` (`AUDIT-006`) | Verify every numeric cell in Table II, III, S1, S2, S3, S6 (all 48 rows) against raw Drive JSON checkpoints. | 5 JSONs downloaded from Drive `1q5qMmvBh9tet7RkJhOIHZGgYqlr1S_--`. | Programmatic audit across all 5 JSONs. | Downloaded & archived locally in `checkpoints_audit/`; confirmed 100.0% match on Table III, 48/48 Table S6, S1, S2, S3, `meta_coef`, `intercept`, `fold_taus`. | Python diff script + Reviewer 2 & 3 spot-checks. | VERIFIED |
| `AUDIT-017` | MAJOR | `v8.tex` Abstract, I, III-A, Table I, V, VI; `supp_v8.tex` S5, S8; Fig. 1 (`R3-10`) | `N_Pub` totaled `1,086` using extractable Mobilise-D `105` instead of published `108` (`1,089` total); PD age `74.2500` rounded down to `74.2` (banker's rounding); `100 pts/wk` rounded `53+19+27=99` and called non-PD "mimics"; `Five study boundaries` had 4 clauses. | `xai_summary.PD.age_mean = 74.2500`; `T1_23` (`N=108`). | Update to `1,089 pub / 1,086 extr. / 1,078 QC`, PD age `74.3`, `non-PD` & rounded sum note, `Four study boundaries`. | Updated across `v8.tex`, `supp_v8.tex`, and `figure1_v8`. | Visual PDF checks on pp. 1–3, 7 and Supp. pp. 7–8. | RECTIFIED |
| `AUDIT-018` | MINOR | `references.bib` (`T1_06`, `REF_BLEUZE2022`) (`R1-14`, `R4`) | `T1_06` listed `Chuntian Chi` (published `Chun-Tian Chi` per ACM/Semantic Scholar/ORCID); `REF_BLEUZE2022` listed `Arthur Bleuzé` (published `Alexandre Bleuzé` per CrossRef). | `citation_audit_raw.json`; publisher search for `10.1145/3831651`. | Correct both first names in `references.bib` and recompile. | Both fixed in `references.bib`; recompiled into `v8.pdf` (`[16] C.-T. Chi`, `[33] A. Bleuzé`). | Inspected rendered `v8.pdf` p. 8 references. | RECTIFIED |
| `AUDIT-019` | MINOR | `v8.tex` Sec. III-B, III-C, Eqs. (2), (4); `supp_v8.tex` Fig. S4d, S4, layout (`R2-07`, `R2-08`, `R2-09`, `R2-10`) | Minor precision/notation notes: guarded `deg/s->rad/s` (`p99.9>6.0`), `f_step ≈ 2 f_0`, `non-HS` stratum, z-scored `h,c`, Eq. (2)/(4)/(8) stabilizers, `nanmedian` & OOD PCA fit disclosures, Fig. S4d `Relaxed-Task` -> `Relaxed`, Supplement References split across pp. 2–5. | Code lines cited in Reviewer 2 report; Supp. PDF pp. 2–5. | Apply wording/caption fixes and add `\clearpage` before supplement References. | Applied all fixes; supplement References now start cleanly on p. 9. | Visual PDF check on Supp. pp. 5 & 9. | RECTIFIED |
| `AUDIT-020` | MINOR | `v8.tex` line 42 (`\thanks{}`) | Four author-supplied submission metadata placeholders remain: corresponding email, ORCIDs, funding/grant ID, public GitHub/Zenodo repository URL. | Cannot be inferred without fabricating personal/grant info. | Leave explicitly bracketed for researcher completion prior to IEEE ScholarOne upload. | Preserved intact as `[insert...]`. | Grep check confirms only these 4 placeholders remain. | APPROVAL REQUIRED |
| `AUDIT-021` | MINOR | `results/paper1_gait/figures/fig2_*.pdf`, `fig3_*.pdf`, `figure_s1/s2/s4` | Raster/vector legend text inside pre-rendered `v6` split figures still displays `"GeoHarmonic-v6 (Ours)"` (and `"Relaxed-Task"` in `figS4d`), though prose/tables use `"GeoHarmonic"` (`geoharmonic_v6` disclosed in Supp. S4). | Visual inspection of `v8.pdf` pp. 4–5 and `supp_v8.pdf` p. 5. | Re-plot `figures_v6.py` if exact legend string alignment is desired prior to camera-ready. | Preserved `v6` vector figures untouched to prevent data-plot drift; documented `geoharmonic_v6` key equivalence in Supp. S4. | Visual PDF inspection. | UNRESOLVED (cosmetic; camera-ready polish) |

---

## B. Research Traceability Matrix

| Pillar | Research Gap | Research Question | Hypothesis | Methodology | Experiment | Verified Result | Interpretation | Contribution | Primary Source Evidence |
|---|---|---|---|---|---|---|---|---|---|
| 1. Physics Alignment | Arbitrary yaw/tilt & unrotated jerk distort cross-site IMU geometry. | Does bout-local $\mathrm{SO}(3)$ canonicalization align multi-brand gait signals? | Canonical $(+V,+\mathrm{AP},+\mathrm{ML})$ places diverse models in one frame. | Layer-1 Rayleigh-quotient AP estimation (`Eq. 1`), Bellanca 20-HR (`Eq. 2`), FI/SI% (`Eq. 3`). | Track A (`N=260`), Brand A→B (`n=144`), Mobilise-D (`N=105`). | 8 6-ch deep baselines + LGBM reach `0.772–0.819` AUROC; raw-vs-$\mathrm{SO}(3)$ ablation unexecuted (`0/1356`). | Provides unified anatomical preprocessing; causal gain needs raw-vs-$\mathrm{SO}(3)$ sweep. | Reproducible `SO(3)` pipeline + unit-tested invariants (`test_paper1_gait.py`). | `physics_preprocessing.py`; `v8.tex` Sec. III-B, IV-A |
| 2. Multi-Stream Differential Screening | Single metrics hide mimic confusion, imbalance, and calibration drift. | Which Riemannian, harmonic, or neural model serves each screening criterion? | Different inductive biases peak on ranking, BalAcc, and calibration. | 5-stream `GeoHarmonic` (`Eqs. 4–8`), L2 stacker ($C=0.15$), 16-model 5-fold benchmark + 10-bin Chaibub Neto audit. | Clinical Gait (`N=260`, 8 pathologies), single-factor ablations (Table S7). | `GeoHarmonic` `0.838` AUROC (`p_Holm>=0.628`), `0.028` ECE; `SO(2)-Bures-OT` `0.786` BalAcc / `0.778` RIL; `w/o U-HSIC/Orth.` `0.842`; age/speed null `p<=0.001`. | Purpose-dependent selection rather than universal winner (paired MDE `0.11–0.20`). | Calibrated benchmark exposing trade-offs & beyond-null signal (5 older deciles). | `nb04_v61_geoharmonic_stack.json`; `nb04_v6_oof_geoharmonic_v6.json`; `v64_final_ablation_results.json` |
| 3. Conformal & OOD Reliability | Softmax probabilities yield confident errors on mimics and unseen diseases. | Can conformal gating & PCA-Mahalanobis OOD flag uncertain/shifted cases? | Layer-2a flags unseen diseases; Layer-2b raises retained BalAcc over base. | OOF PCA-Mahalanobis (`Eq. 9a`) + fold-disjoint conformal sets (`Eq. 9b`), KMM+MLLS externally. | Track A $\alpha\in[0.05,0.25]$ vs. naive margin; Mobilise-D & `gaitndd` OOD. | Track A $\alpha=0.15$: `85.0%` BalAcc (`+6.6 pp` vs pooled `78.4%`; `+12.2 pp` vs per-fold `72.8%`), `98.6%` NPV; naive leads Acc/PPV & 4/5 $\alpha$ BalAcc; MS OOD `50.0%` (`p_Bonf=0.015`), HD `36.8%` (`p_Bonf=0.028`). | OOD gating effectively flags unseen shift; naive margin rivals conformal on Track A selective risk. | Transparent risk-coverage + honest failure audit (MLLS `[0.97,0.03]` clip). | `nb05_v6_full_results.json`; `layer2_conformal.py` |
| 4. Cross-Site & Cross-Modality Transfer | Frozen gait models degrade across hospitals, sensors, and body sites. | Where do ZS, U-RPA, and HRA transfer, and where is local recalibration needed? | Modality-specific AIM-SPD/spectral models extend across insoles & wrists. | Frozen Mobilise-D (ZS/U-RPA/HRA), FoG-STAR, `gaitpdb→gaitndd` (`Unified+U-RPA`), PADS 4-arm (`BiTask-SFA-SPD`). | 4 external/cross-modality evaluations (`N=105`, `16`, `63`, `469`). | Brand A→B `0.773`; Mob-D `PatchTST` `0.619–0.692`, `MB-AIMNet` HRA `0.780` (`N=30`); FoG-STAR `18.2%/6.25%`; `gaitndd` HC `0.812` (`HD+ALS` Spec `0.0%`); PADS DD `69.7%/74.5%` BalAcc. | Cross-site PD screening needs local labeled recalibration; frozen `GeoHarmonic` compresses PD tail (`0.0%` sens). | Honest operational boundary map across 3 wearable sites and 14 pathologies. | `nb05_v6_full_results.json`; `nb03_v6_pads_baseline_summary.json`; `nb04_v61_pads_4arms.json`; `v64` |

---

## C. Verified Result Inventory

| Principal Metric / Table | Reported Value (`v8`) | Cohort / Split | Code / Config Key | Originating Checkpoint / JSON | Status |
|---|---|---|---|---|---|
| Track A `GeoHarmonic` AUROC / AUPRC / Acc / BalAcc / ECE / Brier | `0.838 [0.756,0.912]` / `0.409` / `81.2%` / `0.728` / `0.028` / `0.069` | Clinical Gait (`N=260`, 5-fold, per-fold $\tau_f^*$) | `geoharmonic_v6`, L2 `C=0.15` | `nb04_v6_oof_geoharmonic_v6.json` | VERIFIED |
| Meta-stacker weights / intercept / `fold_taus` | `[0.2050, 0.0848, 0.1911, 0.1352, 0.0563]`, `-0.3513`, `[0.17, 0.19, 0.19, 0.08, 0.17]` | Track A (`N=260`) | `stage_runners_v6.py:739-756` | `nb04_v61_geoharmonic_stack.json` | VERIFIED |
| Track A `GeoHarmonic` Subgroups (PD vs HS / Mimics / RIL / Age$\ge$55) | `0.892` / `0.815` / `0.746` / `0.804` | Clinical Gait (`N=260`) | `subject_metrics` | `nb04_v6_oof_geoharmonic_v6.json` | VERIFIED |
| Track A Table II DeLong $p_{\text{Holm}}$ ($m=15$) | All 15 values exact (`<0.001, 0.013, 0.446, 0.628..1.000`) | Clinical Gait (`N=260`) | `m=15` Holm-Bonferroni | Verified by Reviewer 3 vs. JSON | VERIFIED |
| Track A Table S7 `w/o U-HSIC/Orth.` / `w/o Harm.` / `w/o Wave.` | `0.842` / `0.820` / `0.777` | Clinical Gait (`N=260`, 10 seeds) | `unconfounded_ablations` | `v64_final_ablation_results.json` | VERIFIED |
| Track A Chaibub Neto 10-bin (Age `n=259`, Speed `n=260`) | All 12 runs `p <= 0.001` (`1/1001` floor) | Clinical Gait | `chaibub_neto_audits` | `nb05_v6_full_results.json` | VERIFIED |
| Track A Conformal `@ alpha=0.15` vs. Pooled Base | `189/260 (72.7%)`, `81.5%` Acc, `85.0%` BalAcc, `34.0%` PPV, `98.6%` NPV (base `84.6%/78.4%`) | Clinical Gait (`mondrian=True`) | `track_a_risk_coverage` | `nb05_v6_full_results.json` | VERIFIED |
| Track A Naive Margin (`alpha=0.05..0.25`) | Acc `83.1, 88.7, 87.8, 85.8, 85.4`; Bal `90.6, 89.3, 78.2, 78.7, 77.6` | Clinical Gait | `track_a_naive_risk_coverage` | `nb05_v6_full_results.json` | VERIFIED |
| Track A Triage `@ alpha=0.10` (Fig. 5) | `42.3%` deferred; CIPN `57.9%`, RIL `51.0%`, PD `50.0%` | Clinical Gait (`N=260`) | `track_a_triage_010` | `nb05_v6_full_results.json` | VERIFIED |
| Cross-Brand `XSens -> Technoconcept` (`MB-AIMNet`) | ZS `0.773` (`85.4%` Acc, `62.6%` BalAcc); U-RPA `0.761` | Paris (`n=144, 19 PD`, $\tau=0.25$) | `brand_a_to_b` | `nb05_v6_full_results.json` | VERIFIED |
| Mobilise-D 48-Row Frozen Sweep (Table S6) | 48/48 rows exact match (`0` diffs) | Lab `105/95`, FL>10 `96/87`, FL<10 `97/88` | `mobilise_d` | `nb05_v6_full_results.json` | VERIFIED |
| Mobilise-D MLLS Priors & `GeoHarmonic HRA` Ambiguity | `[0.97, 0.03]` all 3 splits; `0.0%` sens, `0.0%` ambig, `0.500` sel. BalAcc | Mobilise-D (`mondrian=False`) | `mobilise_d` | `nb05_v6_full_results.json` | VERIFIED |
| Mobilise-D FL `<10s` OOD Fisher tests vs HA | MS `9/18=50.0%` (`p_Bonf=0.015`); COPD `35.3%` (`0.183`); PD `36.8%` (`0.211`) | Mobilise-D FL `<10s` (`N=97`) | `alpha_out=0.10`, `m=5` | `nb05_v6_full_results.json` | VERIFIED |
| FoG-STAR OFF-Medication Frozen | `4/22=18.2%` all; `1/16=6.25%` QC; `3/6` QC-failed; mean `0.126` | FoG-STAR (`60->100 Hz`) | `fog_star_offmed` | `nb05_v6_full_results.json` | VERIFIED |
| Track B `gaitpdb -> gaitndd` + OOD | PD-vs-HC `0.812` (`14/15`, `7/16`); HD OOD `36.8%` (`p_Bonf=0.028`); `HD+ALS` Spec `0.0%` | `gaitndd` (`N=63`, `mondrian=False`) | `track_b_external` | `nb05_v6_full_results.json` | VERIFIED |
| Track C PADS Baselines (`Faithful BOSS`, `LightGBM Move`) | BOSS `0.701/0.663` (`64.9/63.4%` Bal); LGBM `0.812/0.712` (`72.0/63.8%` Bal) | PADS (`N=469`, `5x5` CV) | `nb03_v6_pads_baseline_summary` | `nb03_v6_pads_baseline_summary.json` | VERIFIED |
| Track C PADS 4 Arms (`BiTask-SFA-SPD`) | Move `0.831/0.761` (`73.4/69.7%`); +PDNMS `0.940/0.820` (`87.6/74.5%`) | PADS (`N=469/436`, `5x5` CV) | `nb04_v61_pads_4arms` | `nb04_v61_pads_4arms.json` | VERIFIED |
| Track C Per-Seed Strict Conformal | `73.0% -> 83.6%` BalAcc ($\alpha=0.25\to 0.05$) | PADS (`N=469`, 5 seeds) | `pads_strict_per_seed_conformal` | `v64_final_ablation_results.json` | VERIFIED |
| Layer-3 `delta_R_pd_ril` (`a_V,a_V`, `a_ML,a_ML`) | `+0.3338` (`+0.334`), `-0.1906` (`-0.191`) | Clinical Gait (`PD` vs `RIL`) | `delta_R_pd_ril` | `nb05_v6_full_results.json` | VERIFIED |
| Layer-3 Kruskal-Wallis (`HR_V`, `Stance SI%`) | `p=2.3e-9`, `p=4.5e-10` | Clinical Gait (`N=260`) | `figures_v6.py` (`scipy.stats.kruskal`) | Computed in figure script (not JSON) | UNRESOLVED (re-export to JSON recommended) |

---

## D. Citation Verification Report (All 46 / 46 References)

Every BibTeX entry in `manuscript/references.bib` was audited against CrossRef and OpenAlex APIs (`citation_audit_raw.json`): **46/46 exist, 0 retracted, 46/46 cited in main manuscript**.

| Key | First Author (Year) | Venue | DOI | Exists | Retracted | Relevant | Supports Claim | Verification Notes |
|---|---|---|---|---|---|---|---|---|
| `REF_BARBER2021` | Rina Foygel Barber (2021) | The Annals of Statistics | `10.1214/20-aos1965` | Yes | No | Yes | Yes | CROSSREF_OK |
| `REF_BELLANCA2013` | Jennica L. Bellanca (2013) | Journal of Biomechanics | `10.1016/j.jbiomech.2012.12.008` | Yes | No | Yes | Yes | HR_V paradox (PD>HS) explicitly noted & attributed to damping/age/brand |
| `REF_BHATIA2019` | Rajendra Bhatia (2019) | Expositiones Mathematicae | `10.1016/j.exmath.2018.01.002` | Yes | No | Yes | Yes | Online 2018 / print 2019 vol 37 iss 2 |
| `REF_CHEN2010` | Yilun Chen (2010) | IEEE Transactions on Signal Processing | `10.1109/tsp.2010.2053029` | Yes | No | Yes | Yes | CROSSREF_OK |
| `REF_DELONG1988` | Elizabeth R. DeLong (1988) | Biometrics | `10.2307/2531595` | Yes | No | Yes | Yes | CROSSREF_OK |
| `REF_FRENKEL2005` | Silvi Frenkel-Toledo (2005) | Journal of NeuroEngineering and Rehabilitation | `10.1186/1743-0003-2-23` | Yes | No | Yes | Yes | OPENALEX_DOI_OK |
| `REF_GOLDBERGER2000` | Ary L. Goldberger (2000) | Circulation | `10.1161/01.cir.101.23.e215` | Yes | No | Yes | Yes | CROSSREF_OK |
| `REF_HAUSDORFF2000` | Jeffrey M. Hausdorff (2000) | Journal of Applied Physiology | `10.1152/jappl.2000.88.6.2045` | Yes | No | Yes | Yes | OPENALEX_DOI_OK |
| `REF_ISMAILFAWAZ2020` | Hassan Ismail Fawaz (2020) | Data Mining and Knowledge Discovery | `10.1007/s10618-020-00710-y` | Yes | No | Yes | Yes | CROSSREF_OK |
| `REF_LIPTON2018` | Zachary Chase Lipton (2018) | International Conference on Machine Learning (ICML) | `10.48550/arxiv.1802.03916` | Yes | No | Yes | Yes | OPENALEX_OK |
| `REF_NIE2023` | Yuqi Nie (2023) | International Conference on Learning Representations (ICLR) | `10.48550/arxiv.2211.14730` | Yes | No | Yes | Yes | OPENALEX_OK |
| `REF_SCHAFER2015` | Patrick Schäfer (2015) | Data Mining and Knowledge Discovery | `10.1007/s10618-014-0377-7` | Yes | No | Yes | Yes | CROSSREF_OK |
| `REF_SONG2012` | Le Song (2012) | Journal of Machine Learning Research | `n/a` | Yes | No | Yes | Yes | OPENALEX_OK |
| `REF_VANHEES2014` | Vincent T. van Hees (2014) | Journal of Applied Physiology | `10.1152/japplphysiol.00421.2014` | Yes | No | Yes | Yes | CROSSREF_OK |
| `REF_ZIJLSTRA2003` | Wiebren Zijlstra (2003) | Gait & Posture | `10.1016/s0966-6362(02)00190-x` | Yes | No | Yes | Yes | CROSSREF_OK |
| `T1_01` | Luigi Borzì (2026) | Scientific Data | `10.1038/s41597-026-06645-1` | Yes | No | Yes | Yes | CROSSREF_OK |
| `T1_04` | King Chung Ho (2026) | npj Parkinson's Disease | `10.1038/s41531-026-01358-z` | Yes | No | Yes | Yes | CROSSREF_OK |
| `T1_05` | Aoli Shen (2026) | IEEE Access | `10.1109/access.2026.3715059` | Yes | No | Yes | Yes | CROSSREF_OK |
| `REF_ALHARTHI2026` | Abdullah S. Alharthi (2026) | Mathematics | `10.3390/math14020230` | Yes | No | Yes | Yes | OPENALEX_DOI_OK |
| `T1_06` | Chun-Tian Chi (2026) | Proc. ACM IMWUT | `10.1145/3831651` | Yes | No | Yes | Yes (backbone adapt. disclosed) | Author corrected `Chuntian` -> `Chun-Tian Chi` in `references.bib` |
| `T1_11` | Reem Ibrahim Alkanhel (2026) | IEEE JBHI | `10.1109/jbhi.2026.3740707` | Yes | No | Yes | Qualified (ABS only; paywalled) | Early Access 2026; Table S8 marked `N/R (abs.)` |
| `T1_12` | Cyril Voisard (2025) | Scientific Data | `10.1038/s41597-025-05959-w` | Yes | No | Yes | Yes | CROSSREF_OK |
| `T1_13` | Cameron Kirk (2025) | npj Digital Medicine | `10.1038/s41746-025-01938-y` | Yes | No | Yes | Yes | OPENALEX_DOI_OK |
| `T1_19` | Huan Zhao (2026) | IEEE JBHI | `10.1109/jbhi.2025.3605772` | Yes | No | Yes | Qualified (ABS only; paywalled) | Online 2025 / print 2026 vol 30 iss 11; unverified `93.0%/0.925 F1` removed |
| `T1_21` | Xulong Wang (2026) | IEEE TBME | `10.1109/tbme.2025.3648564` | Yes | No | Yes | Yes | Print 2026 vol 73 iss 9 pp 3168–3180 |
| `T1_23` | Cameron Kirk (2024) | Scientific Reports | `10.1038/s41598-024-51766-5` | Yes | No | Yes | Yes | CROSSREF_OK |
| `T1_24` | Julian Varghese (2024) | npj Parkinson's Disease | `10.1038/s41531-023-00625-7` | Yes | No | Yes | Yes | Published BOSS `78.99%` HC / `69.18%` DD; +PDNMS `91.16%` HC / `72.42%` DD |
| `T1_25` | Weishan Zhang (2024) | npj Digital Medicine | `10.1038/s41746-024-01163-z` | Yes | No | Yes | Yes | OPENALEX_DOI_OK |
| `T1_29` | Po-Kai Yang (2024) | IEEE TNSRE | `10.1109/tnsre.2024.3431208` | Yes | No | Yes | Yes | OPENALEX_DOI_OK |
| `T1_31` | Caroline Moreau (2023) | npj Parkinson's Disease | `10.1038/s41531-023-00585-y` | Yes | No | Yes | Yes | OPENALEX_DOI_OK |
| `T1_38` | Yao Guo (2022) | Frontiers in Aging Neuroscience | `10.3389/fnagi.2022.916971` | Yes | No | Yes | Yes | CROSSREF_OK |
| `T1_47` | Elias Chaibub Neto (2019) | npj Digital Medicine | `10.1038/s41746-019-0178-x` | Yes | No | Yes | Yes | CROSSREF_OK |
| `REF_BLEUZE2022` | Alexandre Bleuzé (2022) | Frontiers in Human Neuroscience | `10.3389/fnhum.2022.1049985` | Yes | No | Yes | Yes | Author corrected `Arthur` -> `Alexandre Bleuzé` in `references.bib` |
| `REF_SAERENS2002` | Marco Saerens (2002) | Neural Computation | `10.1162/089976602753284446` | Yes | No | Yes | Yes | OPENALEX_DOI_OK |
| `REF_PENNEC2006` | Xavier Pennec (2006) | International Journal of Computer Vision | `10.1007/s11263-005-3222-z` | Yes | No | Yes | Yes | CROSSREF_OK |
| `REF_BARACHANT2012` | Alexandre Barachant (2012) | IEEE TBME | `10.1109/TBME.2011.2172210` | Yes | No | Yes | Yes | CROSSREF_OK |
| `REF_PLOTNIK2007` | Meir Plotnik (2007) | Experimental Brain Research | `10.1007/s00221-007-0955-7` | Yes | No | Yes | Yes | CROSSREF_OK |
| `REF_HUANG2006` | Jiayuan Huang (2006) | NeurIPS | `n/a` | Yes | No | Yes | Yes | NeurIPS 2006 / MIT Press book 2007 |
| `REF_MALAGO2018` | Luigi Malagò (2018) | Information Geometry | `10.1007/s41884-018-0014-4` | Yes | No | Yes | Yes | CROSSREF_OK |
| `REF_RICHMAN2000` | Joshua S. Richman (2000) | AJP Heart Circ. Physiol. | `10.1152/ajpheart.2000.278.6.H2039` | Yes | No | Yes | Yes | CROSSREF_OK |
| `REF_RODRIGUES2019` | Pedro Luiz Coelho Rodrigues (2019) | IEEE TBME | `10.1109/TBME.2018.2889705` | Yes | No | Yes | Yes | CROSSREF_OK |
| `REF_TIBSHIRANI2019` | Ryan J. Tibshirani (2019) | NeurIPS | `n/a` | Yes | No | Yes | Yes | Weighted exchangeability relaxed by heuristic $\omega_{\mathrm{med}}$ disclosed |
| `REF_KIM2022` | Taesung Kim (2022) | ICLR | `n/a` | Yes | No | Yes | Yes | OPENALEX_OK |
| `REF_COLLINS2024` | Gary S. Collins (2024) | BMJ | `10.1136/bmj-2023-078378` | Yes | No | Yes | Yes | OPENALEX_DOI_OK |
| `REF_BOSSUYT2015` | Patrick M. Bossuyt (2015) | BMJ | `10.1136/bmj.h5527` | Yes | No | Yes | Yes | OPENALEX_DOI_OK |
| `REF_RIZZO2016` | Giovanni Rizzo (2016) | Neurology | `10.1212/WNL.0000000000002350` | Yes | No | Yes | Yes | CROSSREF_OK |

---

## E. Modification Summary

Prior versions (`v7`, `8page`, `final`, `archive_v65`, `figure1_v7_architecture_horizontal.*`) were left **completely untouched**.

- **`manuscript/references.bib`:** Corrected `T1_06` (`Chuntian` → `Chun-Tian Chi`) and `REF_BLEUZE2022` (`Arthur` → `Alexandre Bleuzé`).
- **`src/papers/paper1_gait/figure1_v7_horizontal.py` → `figure1_v8_architecture_horizontal.{pdf,png}`:** Fixed `1,089 / 1,078 QC`, `3 Sensor Sites`, `Broadband+4-band+lag AIM`, `RevIN 6-ch; PADS BiTask-SPD`, `Mob-D MS 50%; Tr.B HD 37% (5%)`, `p <= 0.001`, and $\hat{p}_{\mathrm{Geo}}=\sigma(\sum_m w_m \ell_m+b)$.
- **`manuscript/paper1_ieee_jbhi_8page_v8.{tex,pdf}`:** Strictly **8 pages** (`699,273 B`), **0** Overfull `\hbox`, **0** undefined/duplicate refs, **46/46** citations, Abstract **202 whitespace / 236 hyphen-split** words, **0** non-ASCII, **0** em/en dashes, **0** unnecessary prose bolding. Applied all Reviewer 1–4 factual, mathematical, statistical, and framing rectifications.
- **`manuscript/supplementary_ieee_jbhi_8page_v8.{tex,pdf}`:** **9 pages**, **0** Overfull `\hbox`, Table S3 naive margin columns + dual base footnote, complete Section S4 disclosures & hyperparameters, Table S5 `1,089` count, Table S6 `Bures-OT w/o Proc./SpdMap (U-RPA)` + MLLS footnote, Table S8 `N/R (abs.)`, Table S9 split `PatchTST-1D` rows & `FM-FoG` label, Fig. S4d `Relaxed`, References cleanly placed on p. 9 via `\clearpage`.
- **`manuscript/paper1_ieee_jbhi_8page_v8_overleaf.zip`:** Overleaf submission bundle with `v8` `.tex`, `references.bib`, and all 9 referenced PDF figures.
- **`PAPER1_COMPLETE_PACKAGE/`**, **`manuscript/CHANGELOG.md`**, **`PAPER1_COMPLETE_PACKAGE/PACKAGE_INDEX.md`:** Refreshed with `v8`, `MASTER_AUDIT_REPORT.md`, `figure1_v8`, and `checkpoints_audit/*.json`.

---

## F. Independent Reviewer Reports (Summary & Actions Taken)

### Reviewer 1 — Scientific Novelty, Significance & SOTA Positioning
- **Verdict:** **Major Revision** *(strict JBHI bar)*
- **Key Concerns & Disposition:**
  - `R1-01` Missing raw-vs-$\mathrm{SO}(3)$ ablation → Wording tightened in `v8`; ablation logged as **UNRESOLVED** (requires Colab GPU).
  - `R1-02` `U-HSIC` contradicted internally (`0.842 > 0.829`) and confounded externally → Fully disclosed in `v8` IV-A/IV-C/S4; matched external run **UNRESOLVED**.
  - `R1-03` No Holm-significant DeLong win over modern baselines → `p_Holm >= 0.628` & low power MDE stated in Abstract, Intro, IV-A, Conclusion (**RECTIFIED**).
  - `R1-04` Architecture substitution & unspecified `BiTask-SFA-SPD` → Fully specified in III-C & Supp. S4; Tracks B/C framed as modality-specific adaptations (**RECTIFIED**).
  - `R1-05` Engineering assembly + `SO(2)-Bures-OT` chance on Mobilise-D → Acknowledged honestly in IV-C (**RECTIFIED**).
  - `R1-06` Apples-to-oranges Procrustes comparison → Renamed `Bures-OT w/o Proc./SpdMap (U-RPA)` (**RECTIFIED**).
  - `R1-07` `fp32`/40-ep vs `bf16`/30-ep baselines & `FM-FoG` scratch label → Disclosed in V & S4; S9 relabeled `Arch. Adapt. (No Pretrain)` (**RECTIFIED**; matched rerun optional in Sec. G).
  - `R1-08` Table S9 row 6 mixed `PatchTST FL<10s` with `HRA PD-vs-HC 0.780` → Split into 2 clean rows (**RECTIFIED**).
  - `R1-09` `Faithful BOSS` `14.1/5.8 pp` gap & unquantified PADS gains → Explicitly noted in IV-C (**RECTIFIED**).
  - `R1-10` Table S8 definitive `"No"` for paywalled `T1_19`/`T1_11` → Replaced with `N/R (abs.)` / `N/R` (**RECTIFIED**).
  - `R1-11` `"confounder-invariant"` overclaim → Replaced with `"above-age/speed-null (p <= 0.001)"` (**RECTIFIED**).
  - `R1-12` Clinical-readiness & `100 pts/wk` extrapolation → Qualified as illustrative source-cohort scaling with base rates & `0.0%` Mobilise-D sensitivity (**RECTIFIED**).
  - `R1-13` Missing explicit hypotheses / `GeoHarmonic` on Brand A→B → Noted in Sec. G.
  - `R1-14` `T1_06` author & `Five study boundaries` count → Both **RECTIFIED**.

### Reviewer 2 — Methodology, Mathematics, Code Fidelity & Reproducibility
- **Verdict:** **Major Revision** *(strict JBHI bar)*
- **Eqs. (1)–(9) Verification Table:** Eq. (1) PARTIAL (`f_step ≈ 2 f_0`), Eq. (2) PARTIAL (`+1e-12`), Eq. (3) **MATCH**, Eq. (4) PARTIAL (z-scored targets, trial-level batches), Eq. (5) **MATCH**, Eq. (6) **MATCH** (Proof S1.A exact), Eq. (7) **MATCH**, Eq. (8) **MATCH** (`meta_coef`, `b`, `fold_taus` exact to 4 decimals; Proof S1.B exact), Eq. (9) **MATCH** on Track A / **MISMATCH fixed** on external (`mondrian=False`).
- **Key Concerns & Disposition:** `R2-01` (6-ch vs 9-ch), `R2-02` (Procrustes + speed-map confound), `R2-03` (`mondrian=False`), `R2-04` (`BiTask-SFA-SPD` no pyts SFA, 556-D), `R2-05` (LightGBM internal vs external hyperparameters), `R2-06` (`v64` vs `nb04` PADS + `use_gender_w=True`), `R2-07` (`nanmedian` & OOD PCA notes), `R2-08` (Dynaport `p99.9 > 6.0`, `f_step`, `non-HS`), `R2-09` (notation stabilizers & Bonferroni `m`), `R2-10` (Fig. S4d `Relaxed`, Fig. 1 labels, `n_PD=1`, `~25 non-PD`) → **All disclosed/rectified in `v8`**. `R2-11` (4 author placeholders) → **APPROVAL REQUIRED**.

### Reviewer 3 — Biostatistics, Data Leakage, Confounding & External Validity
- **Verdict:** **Major Revision** *(strict JBHI bar)*
- **JSON Spot-Check Highlights:** **48/48** Table S6 rows exact; **5/5** Table S1 confusion matrices exact; **12/12** Chaibub Neto audits exact; **15/15** Holm-Bonferroni DeLong exact; **5/5** Table S3 Clopper-Pearson CIs exact; `meta_coef`/`intercept`/`fold_taus` exact.
- **Key Concerns & Disposition:** `R3-01` (`+12.2 pp` base mismatch → `+6.6 pp` pooled), `R3-02` (naive margin leads 4/5 $\alpha$ BalAcc + Acc/PPV), `R3-03` (MLLS `[0.97,0.03]` clip collapse & `0.0%` ambiguity/sens; Track B `HD+ALS` Spec `0.0%`), `R3-04` (unpaired `N=30` HRA & `n_PD=1` walking-aid), `R3-06` (`COPD p_Bonf=0.183`, `PD p_Bonf=0.211`, Chaibub floor), `R3-07` (MDE `0.11–0.20`, FoG-STAR `3/6` QC-fail, fixed-OOF bootstrap), `R3-08` (5 empty PD age deciles), `R3-09` (`+PDNMS` `{}` empty sets), `R3-10` (`N_Pub=1,089`, PD age `74.3`, `99` rounded sum) → **All rectified/disclosed in `v8`**. `R3-05` (nested CV, uniform inner-CV $\tau_f^*$, 5-fold ext. ensemble, inner-val $T$, exact KMM atom weight) → **Disclosed in `v8`; optional Colab reruns listed in Sec. G**.

### Reviewer 4 — Editorial Quality, Citations & Consistency
- **Verdict:** **Minor Revision** *(after `v8` fixes)*
- **Key Findings & Disposition:** 46/46 citations exist, 0 retracted, 46/46 cited in main; 2 author first-name corrections applied (`T1_06`, `REF_BLEUZE2022`); 0 non-ASCII, 0 em/en dashes, 0 unnecessary prose bolding, 0 undefined/duplicate labels, 0 Overfull `\hbox`, Abstract `202 / 236` words, Supplement References cleanly separated onto p. 9. Cosmetic legend residue `"GeoHarmonic-v6"` inside pre-rendered `v6` PDF plots logged as `AUDIT-021`.

---

## G. Outstanding Issues

### 1. `APPROVAL REQUIRED` (Must Be Completed by Authors Before ScholarOne Submission)
1. Corresponding author e-mail (`[insert.corresponding@institution.edu]`)
2. Author ORCIDs (`[insert ORCIDs]`)
3. Funding / grant ID (`[None declared / Insert Grant ID]`)
4. Public GitHub / Zenodo MIT repository URL (`[insert repository URL]`)

### 2. `UNRESOLVED` (Targeted Colab GPU Reruns to Satisfy Strict JBHI Major-Revision Bar)
1. **Raw-vs-$\mathrm{SO}(3)$ 16-model (or 4-stream + 2-baseline) ablation:** Fix the `Path(lb).stem` filename key bug in `v64_final_ablation_pass.py` (previously `0/1356` matched trials).
2. **Matched external `w/o U-HSIC/Orth.` checkpoint evaluation** on frozen Mobilise-D (resolving the NB04 vs. `v64` hyperparameter confound).
3. **Single-factor Procrustes ablation** on Mobilise-D keeping `n_speed_quantiles=3` constant.
4. **Compute/precision-matched 1D baseline rerun** (`fp32`, 40 epochs, cosine schedule, inner-val ES, temperature scaling) + uniform inner-CV thresholding + 5-fold external neural ensembles + inner-val $T$ scaling + true 2-level nested CV stacking (if desired to remove all protocol asymmetries).
5. **Paired `N=30` Mobilise-D ZS vs. HRA `PD vs HA` comparison with bootstrap CIs** (and multi-draw anchor variance); separate `{}` empty sets from `{0,1}` sets in Track C `+PDNMS` risk-coverage schema.
6. **Export subject-level arrays for Kruskal-Wallis `p=2.3e-9 / 4.5e-10`** into a checkpointed JSON (currently computed inside `figures_v6.py`) and stratify `HR_V` by sensor brand/age.
7. **Cosmetic figure re-export (`AUDIT-021`):** Re-render `fig2`, `fig3`, `figure_s1/s2/s4` without `-v6` legend suffix and `"Relaxed-Task"` label for camera-ready polish.
8. **Environment check:** `test_paper1_gait.py` PyTorch GPU test skipped on CPU-only Windows (passes on Colab L4).
9. **Prospective multi-center validation** with predefined operating thresholds and MDS-UPDRS-III ratings (outside scope of this secondary-data study).

---

## H. Final Publication-Readiness Verdict

**Verdict: Major corrections required.**

**Evidence-Based Justification:**  
All manuscript-level, citation, mathematical-notation, reporting-transparency, and statistical-honesty defects uncovered by the forensic audit and four independent reviewers are **rectified and verified in `v8`** (`paper1_ieee_jbhi_8page_v8.pdf`: exactly 8 pages, 0 Overfull `\hbox`, 0 undefined/duplicate refs, Abstract 202 whitespace / 236 hyphen-split words, 46/46 verified non-retracted citations, 100.0% raw JSON numeric match across 48/48 Mobilise-D rows, Table S1, S2, S3, and Track B/C tables). However, under the strict Section 20-H standard of the *IEEE Journal of Biomedical and Health Informatics*, three core **experimental** gaps remain unexecuted on Colab GPU—(1) the missing raw-vs-$\mathrm{SO}(3)$ ablation, (2) the unconfounded external `w/o U-HSIC/Orth.` check, and (3) the precision/threshold/nested-CV harmonization across baselines—alongside the **4 author metadata placeholders** (`APPROVAL REQUIRED`). The manuscript is scientifically honest and transparent as written, but the authors should complete the 4 metadata fields and decide whether to execute the prioritized Colab ablations in Section G.2 prior to initial JBHI submission.
