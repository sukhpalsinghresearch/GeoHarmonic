# RISK_OF_BIAS_ASSESSMENT — Paper 1 (PROBAST+AI 2025, Section 46/50)

| Domain | Rating | Primary Rationale |
|---|---|---|
| **1. Participants** | **Some Concerns** | Public de-identified cohorts with zero overlap (`N=1,089/1,078`), but Paris Clinical Gait lacks uniform medication/UPDRS-III staging and exhibits a 34.5-year PD-vs-HS age gap. |
| **2. Predictors** | **Low** | Automated, deterministic `SO(3)` physics preprocessing and 100 Hz harmonization; age excluded from PADS movement-only arms; zero target-label leakage into layer-1 transforms. |
| **3. Outcome** | **Some Concerns** | Standard published clinical diagnosis labels (no autopsy confirmation; ~18–20% revision rate per Rizzo 2016). PADS atypical parkinsonism (`n=15`) strictly isolated inside DD. |
| **4. Analysis** | **Some Concerns / High (Track A precision)** | Strong leakage controls (subject-disjoint splits, inner ES, zero-overlap guards, 2,000x cluster bootstrap, Holm/Bonferroni tests, honest negative ablations). Concerns: Track A `N_PD=24` (`EPV=4.8` for 5-stream stacker), stacked outer-train OOF coupling (not 2-level nested CV), and in-sample training-fold thresholds for neural/SPD models. |

**Overall Rating:** **Some Concerns** — appropriate for retrospective methodological/evaluative reporting, **not** clinical deployment without prospective multi-center validation.
