# RESEARCH_GAP_ANALYSIS (Sections 25, 29, 30)

## Verified Research Gaps (Supported by Multi-Source Search + Snowballing)
1. **Multi-pathology differential screening with explicit reliability auditing:** While `MSPA-Net` (`T1_05`), `G-MASA-TCN` (`REF_ALHARTHI2026`), and `NeuroEdge-X` (2026, `10.3390/diagnostics16223797`) advance discrimination on Clinical Gait or PADS, our live 5-database search (`327` deduplicated works) found very few studies that *jointly* evaluate calibration (`ECE`/Brier/DCA), selective abstention vs. naive margin, open-set OOD rejection across unseen comorbidities (MS/COPD/CHF/PFF/HD/ALS), and 10-bin confounder permutations in one subject-disjoint protocol.
2. **Operational boundaries of frozen cross-hospital transfer:** Most cited works evaluate single-cohort CV or personalized fine-tuning; isolated Zero-Shot / U-RPA / HRA auditing exposing MLLS collapse and `0.0%` frozen PD sensitivity remains rare.
3. **Confounder/shortcut auditing in differential gait:** Newly discovered 2026 studies (`10.3390/bioengineering13091092`, `10.1088/2057-1976/aed22e`) independently reinforce the urgent need to test whether apparent gait differential accuracy stems from demographic or speed shortcuts.

## Exploratory / Non-Gap Caveats (Section 29 Guardrail)
- Sparse citation links between the **Riemannian BCI/EEG** cluster (`REF_RODRIGUES2019`, `REF_BLEUZE2022`) and the **Clinical Gait** cluster (`T1_12`, `T1_23`) reflect distinct research communities, NOT proof that Riemannian alignment automatically outperforms simpler RevIN Transformers on IMU gait (`PatchTST-1D` led frozen Mobilise-D, and `SO(2)-Bures-OT` collapsed to chance on Mobilise-D).
- **Scopus, Web of Science, Google Scholar, and paywalled IEEE/ACM full texts were inaccessible**; gaps involving paywalled 2025–2026 papers require human full-text verification before asserting "first study".
