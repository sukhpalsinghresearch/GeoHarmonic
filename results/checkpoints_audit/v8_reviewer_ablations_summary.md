# Paper #1 (v8) Reviewer Ablations Summary
Elapsed: 5512.1 s | Experiments: A, B, C, D, E, F

## Exp A: Layer-1 SO(3) Ablation (1356/1356 trials)
| Regime | Bures AUROC | AIM AUROC | LGBM AUROC | PatchTST AUROC | IncepTime AUROC | HNet AUROC | Brand A->B (AIM) |
|---|---|---|---|---|---|---|---|
| `raw_sensor` | 0.765 | 0.841 | 0.803 | 0.769 | 0.731 | 0.781 | 0.638 |
| `gravity_only` | 0.806 | 0.839 | 0.831 | 0.806 | 0.804 | 0.820 | 0.696 |
| `so3_unrotated_jerk` | 0.738 | 0.829 | 0.818 | 0.790 | 0.801 | 0.824 | 0.728 |
| `full_so3_corot` | 0.829 | 0.812 | 0.818 | 0.790 | 0.801 | 0.802 | 0.773 |

## Exp B: Matched Internal & External U-HSIC / Orth. Ablations
| Variant | Track A AUROC | BalAcc | ECE | Age>=55 | Mob-D Lab (5f) | FL>10s (5f) | FL<10s (5f) | Brand A->B (5f) |
|---|---|---|---|---|---|---|---|---|
| `matched_full_hnet` | 0.804 | 0.653 | 0.051 | 0.766 | 0.444 | 0.623 | 0.578 | 0.645 |
| `matched_no_uhsic_orth` | 0.816 | 0.664 | 0.054 | 0.779 | 0.469 | 0.626 | 0.558 | 0.667 |
| `matched_no_uhsic_only` | 0.766 | 0.647 | 0.051 | 0.742 | 0.459 | 0.625 | 0.534 | 0.644 |
| `matched_no_orth_only` | 0.790 | 0.657 | 0.065 | 0.756 | 0.459 | 0.638 | 0.571 | 0.673 |

## Exp C: Single-Factor SO(2)-Procrustes Ablation (Fixed `n_speed_quantiles=3`)
| Suite | theta* (deg) | U-RPA No-Proc | U-RPA With-Proc | dAUROC | HRA No-Proc | HRA With-Proc |
|---|---|---|---|---|---|---|
| `lab` | -3.73 | 0.523 | 0.513 | -0.010 | 0.531 | 0.505 |
| `fl_gt10s` | -1.61 | 0.493 | 0.494 | +0.001 | 0.491 | 0.489 |
| `fl_lt10s` | +0.14 | 0.408 | 0.407 | -0.001 | 0.403 | 0.452 |

## Exp D: Harmonized fp32/40-ep Baselines, Inner-CV Thresholds & 2-Level Nested CV
- **True 2-Level Nested L2 Stacker (`C=0.15`):** AUROC `0.830` [0.731, 0.912], AUPRC `0.370`, BalAcc `0.744`, Acc `0.773`, ECE `0.050`, Brier `0.072`
| Model (fp32/40ep/inner-val T) | AUROC | BalAcc (Inner-CV tau) | ECE | Mob-D Lab (5f / f0) | FL>10s (5f / f0) | FL<10s (5f / f0) |
|---|---|---|---|---|---|---|
| `mspa_net` | 0.779 | 0.643 | 0.216 | 0.507 / 0.484 | 0.583 / 0.565 | 0.673 / 0.675 |
| `g_masa_tcn` | 0.802 | 0.737 | 0.107 | 0.485 / 0.458 | 0.621 / 0.636 | 0.644 / 0.663 |
| `ms_tcn` | 0.819 | 0.752 | 0.114 | 0.566 / 0.540 | 0.559 / 0.526 | 0.661 / 0.624 |
| `inceptiontime1d` | 0.824 | 0.744 | 0.116 | 0.585 / 0.567 | 0.577 / 0.530 | 0.660 / 0.640 |
| `patchtst1d` | 0.795 | 0.690 | 0.159 | 0.613 / 0.549 | 0.640 / 0.638 | 0.642 / 0.644 |

## Exp E: Paired N=30 Mobilise-D HRA, PADS Empty Sets & Base-Model CGSW
### Paired Mobilise-D HRA vs ZS on Identical Held-Out Subjects (`MB-AIMNet` PD-vs-HA)
- `lab` (`N_eval=95`, `N_pd_ha=30`): ZS `0.800`, HRA `0.780`, paired dAUROC `-0.020` [-0.111, +0.054]; 20-draw HRA `0.581 +/- 0.087` (range `0.330`..`0.700`)
- `fl_gt10s` (`N_eval=87`, `N_pd_ha=29`): ZS `0.584`, HRA `0.647`, paired dAUROC `+0.063` [-0.028, +0.162]; 20-draw HRA `0.610 +/- 0.070` (range `0.484`..`0.753`)
- `fl_lt10s` (`N_eval=88`, `N_pd_ha=29`): ZS `0.611`, HRA `0.605`, paired dAUROC `-0.005` [-0.084, +0.066]; 20-draw HRA `0.601 +/- 0.062` (range `0.500`..`0.721`)

### PADS `{0,1}` Ambiguous vs `{}` Empty Sets (`+PDNMS`)
- alpha=0.05: singleton `45.4%`, `{0,1}` `54.6%`, `{}` `0.0%`, selAcc `89.7%`, selBal `89.8%`
- alpha=0.10: singleton `69.3%`, `{0,1}` `30.7%`, `{}` `0.0%`, selAcc `85.2%`, selBal `85.4%`
- alpha=0.15: singleton `84.4%`, `{0,1}` `15.6%`, `{}` `0.0%`, selAcc `82.1%`, selBal `82.1%`
- alpha=0.20: singleton `96.6%`, `{0,1}` `3.4%`, `{}` `0.0%`, selAcc `79.2%`, selBal `79.3%`
- alpha=0.25: singleton `94.2%`, `{0,1}` `0.0%`, `{}` `5.8%`, selAcc `79.9%`, selBal `79.9%`

## Exp F: Kruskal-Wallis & Brand/Age-Stratified `HR_V` Audit
- `hr_v`: H=`54.097`, p=`2.251e-09`
- `stance_si`: H=`57.606`, p=`4.530e-10`
- `imu_step_si`: H=`5.179`, p=`6.382e-01`
- `speed`: H=`109.793`, p=`1.014e-20`
- `HR_V brand_Technoconcept`: {'CIPN': {'n': 18, 'mean': 3.7858764268163654, 'sd': 1.2493063346773314}, 'CVA': {'n': 49, 'mean': 2.393294686678893, 'sd': 1.6122095454251135}, 'HS': {'n': 19, 'mean': 3.6739597634870993, 'sd': 1.8352937939582086}, 'PD': {'n': 22, 'mean': 3.6569069668627936, 'sd': 0.7236710161174208}, 'RIL': {'n': 44, 'mean': 2.933963793646335, 'sd': 1.3411842939375607}}
- `HR_V brand_XSens`: {'ACL': {'n': 11, 'mean': 2.0112214673749405, 'sd': 0.6728479539512736}, 'CIPN': {'n': 1, 'mean': 3.686791661313684, 'sd': 0.0}, 'HOA': {'n': 15, 'mean': 1.980877150462168, 'sd': 0.7306050837596533}, 'HS': {'n': 54, 'mean': 3.0954929192814262, 'sd': 1.0530382811243209}, 'KOA': {'n': 18, 'mean': 2.476829518312965, 'sd': 0.7921091946919503}, 'PD': {'n': 2, 'mean': 3.104293459771224, 'sd': 0.2296713626367114}, 'RIL': {'n': 7, 'mean': 2.3630176177969275, 'sd': 0.8282605947162827}}
- `HR_V age_ge_55`: {'ACL': {'n': 1, 'mean': 2.4962466200913314, 'sd': 0.0}, 'CIPN': {'n': 15, 'mean': 3.6515497848752667, 'sd': 1.1655506752408626}, 'CVA': {'n': 33, 'mean': 2.51064872120663, 'sd': 1.7475675235154802}, 'HOA': {'n': 14, 'mean': 2.0349098883160277, 'sd': 0.7264174641146404}, 'HS': {'n': 17, 'mean': 3.2842390652843023, 'sd': 1.0235480662832737}, 'KOA': {'n': 15, 'mean': 2.5018100850080085, 'sd': 0.8637602760677823}, 'PD': {'n': 24, 'mean': 3.6108558412718303, 'sd': 0.710490029736233}, 'RIL': {'n': 35, 'mean': 3.0908481156736545, 'sd': 1.3356216347304437}}
- Clean figures status: `patched_only`
