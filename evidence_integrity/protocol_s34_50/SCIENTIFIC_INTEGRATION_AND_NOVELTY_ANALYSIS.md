# SCIENTIFIC_INTEGRATION_AND_NOVELTY_ANALYSIS — Paper 1 (Torraco 2005, Section 45)

- **"Strip-the-Branding" Test:** Removing the name `GeoHarmonic + CGSW` leaves a clear, testable scientific statement: *canonicalizing wearable IMU signals into an anatomical `SO(3)` frame, profiling Riemannian/harmonic/neural streams jointly across discrimination and calibration, auditing predictions with confounder permutations and open-set OOD gating, and testing frozen transfer boundaries exposes both purpose-dependent selection and where local site recalibration is mandatory.*
- **What Each Component Adds (Empirical Grounding):**
  - `9-ch waveform branch`: dropping costs **`-5.2 pp`** AUROC (`0.777` vs `0.829`).
  - `Harmonic reconstruction`: dropping costs **`-1.0 pp`** AUROC (`0.820` vs `0.829`).
  - `U-HSIC / Orthogonality`: **NEGATIVE** — dropping *improves* Track A (`0.842` internal `v64`; **`0.816` vs `0.804`** matched 5-seed NB08 Exp B) and 2/3 Mobilise-D splits. **Demoted to negative ablation.**
  - `5-stream stacking`: leads AUROC (`0.838`) & ECE (`0.028`), but **no statistically significant AUROC win** over `Vanilla Transformer` (`0.819`), `Harmonic LightGBM` (`0.818`), or `SO(2)-Bures-OT` (`0.829`) (`p_Holm >= 0.628`).
  - `Conformal retention vs naive margin`: conformal gives `+6.6 pp` BalAcc at `alpha=0.15` (`85.0%` vs `78.4%`) and class-conditional coverage structure, while naive margin leads Acc/PPV and 4/5 `alpha` BalAcc levels.
- **Honest Novelty Classification:** **Integrative / Evaluative / Empirical** (not a first-in-kind neural architecture breakthrough).
