# Changelog — GeoHarmonic v6.5 to v7 Final (IEEE JBHI)

Previous manuscript files are preserved intact (never overwritten) in `manuscript/archive_v65/`.

## 1. Title & Framework Branding
- **Title changed** from `"Physics-Constrained Riemannian--Harmonic Gait Analysis and Conformal Safety Triage for Differential Parkinson's Disease Screening Across Heterogeneous Wearables"` to **`"GeoHarmonic: Physics-Constrained Riemannian-Harmonic Gait Analysis and Conformal Selective Screening for Parkinson's Disease"`** to match accepted IEEE JBHI branded-framework title conventions (e.g., `TF-GaitDT²`, `GaVA-CLIP`, and the authors' own `SpectroXAI`) and remove retrospective "clinical triage" phrasing.
- **Alternative title candidates documented:**
  1. Selected (JBHI publication-oriented): *GeoHarmonic: Physics-Constrained Riemannian-Harmonic Gait Analysis and Conformal Selective Screening for Parkinson's Disease*
  2. Most technically precise: *GeoHarmonic: Canonical SO(3) Riemannian-Harmonic Gait Learning With Conformal Reliability Auditing for Subject-Level Differential Parkinson's Disease Screening*
  3. Shorter alternative: *GeoHarmonic: Riemannian-Harmonic Gait Learning and Conformal Selective Screening for Parkinson's Disease*
- **Unified framework identity:** Standardized on `GeoHarmonic` (with CGSW safety wrapper) consistently across title, abstract, Introduction, Methods, Results, Discussion, Conclusion, and captions.

## 2. Authors & Affiliations (Verified From IEEE Xplore `10.1109/ISBI61048.2026.11515559`)
- Updated author block and running header from single-author `Sukhpal Singh` to the exact 3-author order and affiliations verified on IEEE Xplore (`11515559`):
  1. **Sukhpal Singh** — Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology, Patiala, India
  2. **Husanbir Singh Pannu** — Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology, Patiala, India
  3. **Poonam Saini** — Department of Computer Science and Engineering, Punjab Engineering College, Chandigarh, India
- Updated `\markboth` running head to `Singh et al.`.

## 3. Page-Limit Compliance (IEEE JBHI 12-Page Hard Ceiling)
- **Previous length (v6.5):** 15 pages (3 pages over IEEE JBHI's 12-page regular-paper hard limit).
- **Moved Level-6 single-factor ablation table** (`Table IV` in v6.5) to **Supplementary Table S7** (`supplementary_ieee_jbhi_final.tex`), preserving exact verified ablation numbers in Section IV-A prose and adding verified `BalAcc` and `ECE` columns from `v64_final_ablation_results.json`.
- **Compacted vertical whitespace of Figs. 2–5** in `src/papers/paper1_gait/figures_v6.py` while keeping `7.16 in` full double-column `1:1` print scale (zero font shrinkage) and fixing Panel `c`/`d` legend clearance on Figure 2.
- **Resulting main manuscript length:** Strictly $\le 12$ pages (verified in `COMPILATION_AND_PAGE_REPORT.md`).

## 4. Scientific Precision & Maximum-Value Reframing
- **Evaluation protocol boundary:** Clarified that Track A uses a fixed canonical 5-fold subject-disjoint split with inside-fold threshold selection, inner-fold early stopping, and out-of-fold meta-stacking (fixed architectures/hyperparameters across folds), removing loose "nested CV" phrasing.
- **Purpose-dependent leadership:** Elevated multi-metric leadership (`GeoHarmonic` leading ranking & calibration; `SO(2)-Bures-OT` leading balanced accuracy & RIL; `InceptionTime-1D` leading AUPRC; `Full-Harmonic LightGBM` leading Spec@80) and overlapping bootstrap intervals as a primary scientific finding rather than an apologetic caveat.
- **Retrospective selective-prediction boundary:** Replaced "clinical triage" with "conformal selective prediction", "retained-set performance", and "review prioritization" in main text, stating the retrospective boundary concisely once in Methods and once in Limitations.
- **Percentage-point impact reporting:** Added explicit percentage-point gains ($+12.2$ pp balanced accuracy at $72.7\%$ coverage; $+19.0$ pp HRA PD-vs-HC AUROC; $+17.9$ pp bounded Procrustes recovery; $+2.1$ pp PADS multimodal PD-vs-DD).
- **Finding-led captions:** Rewrote all 5 main figure captions and 2 supplementary figure captions to open with the verified scientific finding.

## 5. Editorial Polish and Stylistic Consistency
- Removed all 47 LaTeX em dashes (`---`), all prose en-dash asides (`--`), all 11 bold inline-header vertical lists (`\textbf{...:}`), all superficial `-ing` participle tails, all mechanical mid-paragraph boldface, and promotional filler words while preserving 100% of empirical values, CIs, p-values, equations, and all 46 references.

## 6. Remaining Submission Placeholders
- Corresponding author email, ORCIDs, funding grant ID, and public repository URL remain cleanly bracketed in `\thanks` and itemized in `UNRESOLVED_METADATA.md`.


---

## Addendum: 8-Page Fee-Free IEEE JBHI Humanized Edition (`paper1_ieee_jbhi_8page.*`)
- **Non-overwriting versioning:** Preserved `paper1_ieee_jbhi_final.tex`/`.pdf` (12 pages) and `supplementary_ieee_jbhi_final.tex`/`.pdf` (7 pages) untouched.
- **Main Manuscript (`paper1_ieee_jbhi_8page.tex` -> `paper1_ieee_jbhi_8page.pdf`):**
  - Compiled to **exactly 8 pages** (fee-free IEEE JBHI Regular Paper ceiling; avoids \$250/p mandatory overlength charges on pages 9–10 and \$350/p on pages 11–12).
  - **0 Overfull hbox**, **0 undefined/duplicate references**, **0 non-ASCII characters**, **46/46 BibTeX references preserved**.
  - **Abstract:** 224 whitespace words / 249 punctuation-split tokens (<= 250 under both counters), preserving IEEE JBHI 5-part structured format (`Objective`, `Methods`, `Results`, `Conclusion`, `Clinical Impact`).
  - **Editorial style audit:** Applied draft -> self-audit -> final rewrite loop across all sections. Caught and removed generic opener clichés (`"fastest-growing..."` -> direct 18%–20% diagnostic revision statistic), copula avoidance (`"serves as"` -> direct verbs), participle tails (`", explaining..."`), `"clinical triage"` / `"triage"` phrasing in retrospective selective prediction, em/en dashes, promotional filler vocabulary, and bold inline-colon lists. Automated post-compile audit returned **0 hits**.
  - **Figures & Tables in Main Paper:** Retained 3 full-width high-legibility Times Roman figures (`Fig. 1` Architecture, `Fig. 2` Track A + Chaibub Neto, `Fig. 3` Conformal Selective Prediction) and 3 core tables (`Table I` 6-cohort manifest, `Table II` 16-model Track A benchmark, `Table III` Frozen Mobilise-D + Track B + Track C).
- **Synchronized Supplement (`supplementary_ieee_jbhi_8page.tex` -> `supplementary_ieee_jbhi_8page.pdf`):**
  - Compiled to **9 pages**, **0 Overfull hbox**, **0 undefined/duplicate references**, **0 humanizer tells**.
  - Moved Cross-Hospital/Cross-Modality figure (`Fig. S3`), Layer-3 XAI figure (`Fig. S4`), and Qualitative/Quantitative Literature tables (`Table S8`, `Table S9`) into the supplement alongside `Figs. S1–S2` and `Tables S1–S7`.
  - Fixed Table S5 cross-reference (`Fig. 3c` -> `Fig. S3c`) and fixed Fig. S1 summary box (`a: nested train τ*_f` -> `a: train-fold τ*_f`) plus Draw.io XML labels.


---

## Addendum: v7 8-Page Edition (`paper1_ieee_jbhi_8page_v7.*`) & Complete Review Package
- **Non-overwriting versioning:** Preserved `paper1_ieee_jbhi_final.*` (12 pages), `paper1_ieee_jbhi_8page.*` (8 pages v1), and `archive_v65/` untouched.
- **Horizontal Figure 1 (`figure1_v7_architecture_horizontal.{pdf,png}`):** Redesigned from `5.63 x 7.43 in` vertical stack into a compact left-to-right `7.16 x 2.88 in` 4-stage horizontal diagram (aspect ratio 2.49, less than half the height).
- **Split Figures 2 and 3 (lossless `pypdf` vector crops/composition):**
  - Old Fig. 2 split into `fig2_track_a_forest.pdf` (single-column Panel a) and `fig3_track_a_bcd.pdf` (single-column stacked Panels b, c, d).
  - Old Fig. 3 (conformal) split into `fig4_conformal_abc_horiz.pdf` (horizontal full-width strip of Panels a, b, c) and `fig5_layer2_review_col.pdf` (independent single-column Panel d).
- **Equations expanded from 2 to 9 numbered code-verified equations:** `eq:so3` (Rayleigh quotient), `eq:hr` (Bellanca 20-harmonic HR), `eq:fi_si` (Freeze Index & SI%), `eq:loss` (SO3-SW-HNet multi-task loss), `eq:hsic` (Song et al. unbiased U-statistic), `eq:bures` (exact isometric tangent map), `eq:procrustes` (bounded SO(2) alignment), `eq:aim_stack` (AIM tangent map + unweighted OOF L2 stacker), `eq:cgsw` (PCA-Mahalanobis OOD + fold-disjoint Mondrian conformal set).
- **Formatting polish:** Zero em dashes, zero prose en dashes, zero unnecessary bold words inside prose or captions (all 43 `\textbf` tags in the main `.tex` are strictly best-value cells in Tables II & III).
- **Verification:** `paper1_ieee_jbhi_8page_v7.pdf` = **8 pages**, **0 Overfull hbox**, **0 undefined/duplicate refs**, **0 non-ASCII**, **46/46 BibTeX refs**, **224 ws / 249 split abstract words**. `supplementary_ieee_jbhi_8page_v7.pdf` = **9 pages**, **0 Overfull hbox**, **0 undefined refs**.
- **Complete Review Folder:** Built `PAPER1_COMPLETE_PACKAGE/` (116+ files, 18.05 MB) with `PACKAGE_INDEX.md`.


## 2026-12-29 — v8 Master Research Integrity Audit & 4-Reviewer Rectification
- Added `paper1_ieee_jbhi_8page_v8.{tex,pdf}` (exactly 8 pages, 0 Overfull hbox, Abstract 202/236 words, 46/46 refs, 0 non-ASCII, 0 em/en dashes, 0 prose bolding).
- Added `supplementary_ieee_jbhi_8page_v8.{tex,pdf}` (9 pages, Table S3 Naive Margin columns + dual bases, Table S6 honest Procrustes/MLLS note, Table S8 N/R (abs.), Table S9 split PatchTST-1D, References cleanly moved to p. 9).
- Added `figure1_v8_architecture_horizontal.{pdf,png}` (exact meta-stacker formula, `1,089 / 1,078 QC`, `RevIN 6-ch`, `3 Sensor Sites`, `p <= 0.001`).
- Fixed `references.bib` first-author names: `T1_06` (`Chun-Tian Chi`) and `REF_BLEUZE2022` (`Alexandre Bleuzé`).
- Rectified `AUDIT-001`–`AUDIT-019` including `+6.6 pp` matched pooled conformal base, naive margin comparison, Mobilise-D MLLS `[0.97,0.03]` clip collapse & `0.0%` sens/ambiguity, `mondrian=False` external disclosure, `BiTask-SFA-SPD` full spec, `p_Holm >= 0.628` & MDE `0.11–0.20`, `p_Bonf` adjustments, `N_Pub=1,089`, PD age `74.3`.
- Added `MASTER_AUDIT_REPORT.md` containing Deliverables A–H and verdict `Major corrections required` pending 4 author placeholders + optional Colab ablations.
- Preserved all prior versions (`v7`, `8page`, `final`, `archive_v65`) untouched.

- Added standalone Colab ablation notebook `notebooks/paper1_gait/08_v8_reviewer_ablations.ipynb` and module `src/papers/paper1_gait/v8_reviewer_ablations.py` covering Experiments A–F (fixed raw-vs-SO(3) ablation, matched external U-HSIC/Orth., single-factor Procrustes, harmonized fp32/40-ep/inner-val-T baselines + 2-level nested CV, paired N=30 HRA + PADS `{}` empty-set audit + standalone CGSW, Kruskal-Wallis/brand-stratified `HR_V` + clean figure re-export).

## 2026-12-29 — Live Notebook 08 Exp B, Exp A/C Patches & Section 22–33 Protocol Artefacts
- **Notebook 08 Exp B COMPLETED on Colab NVIDIA L4 (`nb08_v8_expB_summary.json`, 5 seeds, matched hyperparams):** `matched_no_uhsic_orth` beat `matched_full_hnet` on Track A AUROC (`0.816` vs `0.804`, BalAcc `0.664` vs `0.653`, Age>=55 `0.779` vs `0.766`), Mobilise-D Lab 5f (`0.469` vs `0.444`), and FL>10s 5f (`0.626` vs `0.623`); `matched_full_hnet` only edged FL<10s 5f (`0.578` vs `0.558`). Confirms `v64` internal falsification (`0.842` vs `0.829`); `U-HSIC`/Orth. flagged for demotion to negative ablation in `v9`.
- **Notebook 08 Exp A & Exp C patched and synced to Drive** (Exp A: `replace("_raw_data_LB.txt", "_meta.json")` + `*_meta.json` glob fallback + `"processed"` filter, checkpoint key bumped to `nb08_v8_expA_v2_*`; Exp C: `_subject_equal_weights` passed via `sample_weights=`). Updated `08_v8_reviewer_ablations.ipynb`, `v8_reviewer_ablations.py`, and `paper1_v8_src_bundle.zip` in place on Drive.
- **Additional Mandatory Research Protocol (Sections 22–33) executed retrospectively:** Live multi-source discovery (`343` raw -> `327` deduplicated; `46` relevant / `44` new, `61` potentially relevant, `20` uncertain, `200` irrelevant) + 7-seed OpenAlex citation snowballing (`21` internal citation edges). Generated all 10 mandatory Section 33 artefacts (17 JSON/CSV/MD files) in `manuscript/audit_protocol_s22_33/`, mirrored to `PAPER1_COMPLETE_PACKAGE/05_audits_and_reports/protocol_s22_33/`, and archived as `manuscript/paper1_protocol_s22_33_artefacts.zip`. Flagged 8 newly discovered 2026 competitors (including `NeuroEdge-X` `10.3390/diagnostics16223797` and `Demographic Shortcuts...` `10.3390/bioengineering13091092`) in `HUMAN_REVIEW_REQUIRED.md`.
- Note: Europe PMC returned HTTP 500/503, Crossref returned HTTP 429 on 3 queries, and Scopus/WoS/Google Scholar were inaccessible; logged transparently in `LITERATURE_SEARCH_LOG.{json,md}` with zero fabricated hits.

## 2026-12-29 — v9 Final Placeholder-Free Release (Expanded Figures, Live Exp B, Private GitHub Repo)
- Added `paper1_ieee_jbhi_8page_v9.{tex,pdf}` (**exactly 8 pages**, 0 Overfull hbox, 0 undefined/duplicate refs, 0 `[insert...]` placeholders, 0 non-ASCII, 0 em/en dashes, 46/46 BibTeX refs, abstract 202/231 words) and `supplementary_ieee_jbhi_8page_v9.{tex,pdf}` (**9 pages**, 0 Overfull hbox, 0 undefined refs).
- Populated verified author metadata from prior repo (`NeuroFusion-QA`): corresponding author e-mail `ssingh1_phd23@thapar.edu`, Funding: no external funding, MIT repository URL `https://github.com/sukhpalsinghresearch/GeoHarmonic` (zero fabricated ORCIDs).
- Added `src/papers/paper1_gait/figures_v9_wide.py` generating 5 horizontally expanded high-legibility `v9` figures (`figure1_v9_architecture_horizontal`, `fig2_v9_track_a_forest_wide`, `fig3_v9_track_a_bcd_horiz`, `fig4_v9_conformal_abc_wide`, `fig5_v9_layer2_review_wide`).
- Integrated completed live Notebook 08 Exp B (`nb08_v8_expB_summary.json`, matched 5-seed ablation) consistently in Main Sec IV-A, IV-C, V Boundary (1), and Supplement Sec S4 + Table S5.

## v11 — Complete NB08 Ablations (Exp A–F), Single-Column Supplement & Final Editorial Sync
- Completed all six Notebook 08 reviewer ablations (`A–F`) on NVIDIA L4 (`5,512.1 s`, zero errors) and integrated results into Paper 1 `v11` (exact 8 pages, 239-word abstract, `50/50` refs) and Supplement `v11` (**Table S7b**, preserving exact `S8`/`S9` numbering).
- Converted `supplementary_ieee_jbhi_8page_v11.tex` to compact single-column IEEE layout (`8` balanced pages, `0` Overfull `\hbox`, `0` duplicate PDF objects, unified References section) eliminating all two-column float whitespace gaps and orphaned tables.

## v12 — Final US English Copy-Editing & Academic Phrasebank Polish
- Authored `paper1_ieee_jbhi_8page_v12.{tex,pdf}` (exact `8` pages, `249`-word abstract, `50/50` refs, `0` Overfull `\hbox`, `0` undefined refs) and `supplementary_ieee_jbhi_8page_v12.{tex,pdf}` (exact `8` balanced single-column pages, `0` Overfull `\hbox`, `0` duplicate PDF objects).
- Completed two independent copy-editing passes aligned with Manchester Academic Phrasebank conventions and IEEE US English style: fixed British spelling (`artefacts` -> `artifacts`), resolved parallel-structure and `\thanks` wording slips, standardized `\textit{et al.}` across main and supplement tables (`roman_etal=0`), removed internal notebook/code identifiers from prose (`Panels A through F`), eliminated caption layout jargon, clarified MLLS binary class-prior clipping bounds and `SO3-SW-HNet` vs. 1D baseline grouping, and expanded telegraphic prose abbreviations with zero scientific numeric drift.
- Built `paper1_ieee_jbhi_8page_v9_overleaf.zip`, synced `PAPER1_COMPLETE_PACKAGE/01_manuscript_v9/` and `02_figures_v9/`, uploaded all 3 `v9` files to Google Drive, and prepared the standalone private GitHub repository `sukhpalsinghresearch/GeoHarmonic`.
