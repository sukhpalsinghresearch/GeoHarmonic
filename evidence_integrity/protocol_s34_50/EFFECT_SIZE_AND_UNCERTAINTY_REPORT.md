# EFFECT_SIZE_AND_UNCERTAINTY_REPORT — Paper 1 (Section 43)

| Contrast / Metric | Point Estimate | 95% CI / Uncertainty | Multiple-Comparison Adj. | Source |
|---|---:|---|---|---|
| Track A `GeoHarmonic` AUROC | `0.838` | `[0.756, 0.912]` (2,000x cluster boot.) | `p_Holm >= 0.628` vs top (`m=15`); `<0.001` vs Speed | `table2_v6` |
| Track A `SO(2)-Bures-OT` BalAcc | `0.786` | `[0.684, 0.880]` | Purpose-dependent (no universal winner) | `table2_v6` |
| `GeoHarmonic` vs `SO3-SW-HNet` / `Bures` | `+0.009` | `[-0.052, +0.039]` / `[-0.042, +0.025]` | Overlapping intervals | `v64` / Table S7 |
| Conformal `alpha=0.15` BalAcc vs pooled base | `+6.6 pp` (`85.0%` vs `78.4%`) | Acc `81.5% [75.2%, 86.7%]` Clopper-Pearson | Per-fold ref: `+12.2 pp` (`72.8%`); Acc `-3.1 pp` | Table S3 / `nb05` |
| Chaibub Neto age / speed audit | `0.839` / `0.838` | Null `0.589+/-0.060` / `0.511+/-0.062` | `p_floor = 1/1001 ≈ 0.001` | `nb05` |
| Mobilise-D FL `<10 s` OOD `MS` vs `HA` | `50.0%` vs `5.3%` | MS `[29.0%, 71.0%]` Wilson | Fisher `p=0.003`, `p_Bonf=0.015` (`m=5`; `m=15: 0.046`) | `nb05` |
| Mobilise-D FL `<10 s` OOD `COPD` / `PD` | `35.3%` / `36.8%` | Wilson CIs in `nb05` | `p_Bonf=0.183` / `0.211` (n.s.) | `nb05` |
| Track B `gaitndd` OOD `HD` vs `HC` | `36.8%` vs `0.0%` | HD `[19.1%, 59.0%]` Wilson | Fisher `p=0.009`, `p_Bonf=0.028` (`m=3`) | `nb05` |
| PADS `BiTask-SFA-SPD` Move / +PDNMS DD BalAcc | `69.7%` / `74.5%` | `+0.5 pp` / `+2.1 pp` vs Varghese 2024 (no paired CI) | 5x5 repeated stratified CV | `nb04_v61_pads_4arms` |
| NB08 Exp B `w/o U-HSIC/Orth.` vs full HNet | `+0.012` AUROC (`0.816` vs `0.804`) | 5 matched seeds (Colab L4) | Negative ablation confirming `v64` | `nb08_v8_expB_summary` |
