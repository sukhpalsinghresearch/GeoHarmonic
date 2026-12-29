# HUMAN_REVIEW_REQUIRED (Sections 27, 32, 33)

Items requiring explicit human researcher judgment, institutional access, or final sign-off before submitting Paper #1 to *IEEE JBHI*:

## 1. Author-Owned Submission Metadata (`v8.tex` line 42)
- [ ] Corresponding author e-mail (`[insert.corresponding@institution.edu]`)
- [ ] Author ORCIDs (`[insert ORCIDs]`)
- [ ] Funding / grant ID (`[None declared / Insert Grant ID]`)
- [ ] Public MIT GitHub / Zenodo repository URL (`[insert repository URL]`)

## 2. Substantive Scientific Decision Triggered by Live Notebook 08 Exp B
- [ ] **Demote `U-HSIC` / Orthogonality to a negative ablation in `v9`:** Today's matched 5-seed Colab run (`nb08_v8_expB_summary.json`) showed `matched_no_uhsic_orth` **beat** `matched_full_hnet` on Track A (`0.816` vs `0.804`), Mobilise-D Lab 5f (`0.469` vs `0.444`), and FL>10s 5f (`0.626` vs `0.623`). Approve removing any positive invariance claim for `U-HSIC` in `v9`.
- [ ] **Re-run patched Notebook 08 (`A, C, D, E, F`) on Colab L4** (Exp B is already cached on Drive and will be skipped automatically in <1 s; ~10–14 min remaining).

## 3. Paywalled Full-Text Verification & Inaccessible Databases
- [ ] Verify full texts via institutional subscription for: `T1_19` (Zhao 2026), `T1_11` (Alkanhel 2026), `T1_05` (Shen 2026), `T1_06` (Chi 2026), `T1_21` (Wang 2026), plus newly discovered **2026 competitors**:
  - `10.3390/diagnostics16223797` (*NeuroEdge-X*, 2026 — PADS/smartwatch multi-expert fusion)
  - `10.3390/bioengineering13091092` (*Demographic Shortcuts Account for Most... Four-Class Gait*, 2026)
  - `10.1088/2057-1976/aed22e` (*Confound-Aware and Reliability-Centered Evaluation of Gait-Based HD*, 2026)
  - `10.3389/fnagi.2026.2040725` (*Turning and dual-task gait in differential diagnosis*, 2026)
  - `10.64898/2026.09.23.26363849` (*Validity Gates Expose Limits of Longitudinal Multimodal PD*, medRxiv 2026)
- [ ] Optionally run searches in **Scopus** and **Web of Science** (inaccessible here) to complete institutional database coverage.

## 4. Human Audit of AI Screening Sample
- [ ] Spot-check the **20 sampled AI-excluded records** in `LITERATURE_SEARCH_LOG.md` to confirm acceptable false-exclusion rate.
- [ ] Review the **20 uncertain records** saved in scratch `live_lit_discovery.json` (`uncertain_for_human_review`).

## 5. Final Researcher Sign-Off
- [ ] Independent human peer review & researcher confirmation of core RQ, hypothesis wording, and limitations (AI reviewer reports never replace human peer review).
