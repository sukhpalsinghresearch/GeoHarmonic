# Paper #1 (Wearable Gait PD Screening) — Final v5.2 Publishable Run & Audit Log

- **Hardware:** `NVIDIA L4` (`24GB_L4`, `23.66 GB VRAM`, `8` CPU workers)
- **Precision Policy:** `TF32=False` globally; `fp32` (AMP OFF) for `SLIP-HarmonicNet` (10 seeds: 42..51); `fp64` CPU LAPACK `eigh` (`OMP=1`) for `Bures-GaitOT`, `CV+/Jackknife+`, `KMM-CP`, `BBSE`, and `OAS`; `bf16`/`fp16` AMP for 1D-CNN/Transformer baselines (10 seeds: 42..51).

## 1. Cohort Processing, Mobilise-D TVS & QC Audit (NB02)
```json
{
  "clinical_gait": {
    "trials": 1356,
    "subjects": 260,
    "errors": 0,
    "qc_pass_rate": 0.9336283185840708
  },
  "fog_star": {
    "subjects": 22,
    "errors": 0
  },
  "gaitpdb": {
    "subjects": 165
  },
  "gaitndd": {
    "subjects": 64,
    "groups": {
      "HD": 20,
      "HC": 16,
      "PD": 15,
      "ALS": 13
    }
  },
  "pads": {
    "subjects": 469,
    "errors": 0,
    "groups": {
      "PD": 291,
      "DD": 99,
      "HC": 79
    }
  },
  "mobilise_d": {
    "PD": {
      "lab_trials": 79,
      "lab_subjects": 20,
      "fl_gt10s": 61,
      "fl_lt10s": 64,
      "van_hees_applied": 2,
      "status": "RESUMED"
    },
    "HA": {
      "lab_trials": 80,
      "lab_subjects": 20,
      "fl_gt10s": 48,
      "fl_lt10s": 48,
      "van_hees_applied": 3,
      "status": "RESUMED"
    },
    "MS": {
      "lab_trials": 72,
      "lab_subjects": 18,
      "fl_gt10s": 47,
      "fl_lt10s": 45,
      "van_hees_applied": 3,
      "status": "RESUMED"
    },
    "COPD": {
      "lab_trials": 68,
      "lab_subjects": 17,
      "fl_gt10s": 47,
      "fl_lt10s": 48,
      "van_hees_applied": 3,
      "status": "RESUMED"
    },
    "CHF": {
      "lab_trials": 34,
      "lab_subjects": 9,
      "fl_gt10s": 36,
      "fl_lt10s": 20,
      "van_hees_applied": 4,
      "status": "RESUMED"
    },
    "PFF": {
      "lab_trials": 60,
      "lab_subjects": 17,
      "fl_gt10s": 37,
      "fl_lt10s": 25,
      "van_hees_applied": 2,
      "status": "RESUMED"
    }
  }
}
```

## 2. Table 2 — Track A Benchmark (Clinical Gait, N=260, 10-Seed 5-Fold Subject-Disjoint CV)
| Model                    | AUROC_95CI           | BalAcc_95CI          |   Overall_Acc |   Spec_at_80Sens |   ECE |   PD_vs_HS_AUROC |   PD_vs_Mimics_AUROC |   PD_vs_RIL_AUROC |   Age55_AUROC | DeLong_p_vs_Unified   |
|:-------------------------|:---------------------|:---------------------|--------------:|-----------------:|------:|-----------------:|---------------------:|------------------:|--------------:|:----------------------|
| speed_only_logreg        | 0.436 [0.309, 0.561] | 0.521 [0.509, 0.536] |         0.131 |            0.148 | 0.401 |            0.586 |                0.369 |             0.344 |         0.353 | 0.0000                |
| seven_feat_logreg        | 0.677 [0.561, 0.783] | 0.666 [0.561, 0.771] |         0.7   |            0.386 | 0.355 |            0.717 |                0.659 |             0.609 |         0.645 | 0.0279                |
| seven_feat_lgbm          | 0.728 [0.648, 0.814] | 0.701 [0.618, 0.783] |         0.627 |            0.576 | 0.065 |            0.779 |                0.705 |             0.608 |         0.702 | 0.1975                |
| resnet1d                 | 0.777 [0.694, 0.861] | 0.745 [0.656, 0.824] |         0.673 |            0.665 | 0.125 |            0.875 |                0.733 |             0.65  |         0.731 | 0.6510                |
| inceptiontime1d          | 0.802 [0.716, 0.887] | 0.771 [0.683, 0.855] |         0.754 |            0.678 | 0.114 |            0.888 |                0.764 |             0.684 |         0.758 | 0.8965                |
| patchtst1d               | 0.800 [0.723, 0.877] | 0.762 [0.683, 0.833] |         0.669 |            0.678 | 0.058 |            0.865 |                0.771 |             0.689 |         0.787 | 0.9335                |
| mspa_net                 | 0.678 [0.568, 0.791] | 0.648 [0.558, 0.725] |         0.496 |            0.487 | 0.347 |            0.735 |                0.653 |             0.599 |         0.628 | 0.0886                |
| g_masa_tcn               | 0.723 [0.613, 0.822] | 0.695 [0.600, 0.774] |         0.615 |            0.547 | 0.073 |            0.846 |                0.668 |             0.562 |         0.67  | 0.0673                |
| fm_fog_transformer       | 0.761 [0.679, 0.850] | 0.695 [0.608, 0.783] |         0.615 |            0.542 | 0.068 |            0.836 |                0.728 |             0.642 |         0.714 | 0.3962                |
| ms_tcn                   | 0.746 [0.648, 0.846] | 0.709 [0.618, 0.797] |         0.642 |            0.432 | 0.073 |            0.836 |                0.706 |             0.634 |         0.72  | 0.2829                |
| slip_harmonic_net        | 0.753 [0.664, 0.836] | 0.686 [0.590, 0.769] |         0.6   |            0.542 | 0.097 |            0.818 |                0.724 |             0.605 |         0.715 | 0.1898                |
| bures_gait_ot            | 0.774 [0.675, 0.864] | 0.724 [0.619, 0.820] |         0.804 |            0.542 | 0.143 |            0.779 |                0.771 |             0.76  |         0.76  | 0.4876                |
| unified_slip_bures       | 0.797 [0.713, 0.870] | 0.733 [0.633, 0.820] |         0.754 |            0.593 | 0.101 |            0.822 |                0.786 |             0.74  |         0.771 | -                     |
| ablation_no_uhsic        | 0.762 [0.670, 0.845] | 0.707 [0.609, 0.791] |         0.638 |            0.581 | 0.1   |            0.818 |                0.737 |             0.629 |         0.723 | 0.2991                |
| ablation_no_phys         | 0.758 [0.666, 0.842] | 0.701 [0.614, 0.780] |         0.592 |            0.568 | 0.099 |            0.813 |                0.734 |             0.623 |         0.721 | 0.2619                |
| ablation_untrimmed_bw    | 0.773 [0.672, 0.863] | 0.717 [0.611, 0.815] |         0.792 |            0.551 | 0.143 |            0.777 |                0.771 |             0.761 |         0.759 | 0.4610                |
| ablation_no_mimic_margin | 0.767 [0.663, 0.858] | 0.719 [0.616, 0.819] |         0.796 |            0.534 | 0.142 |            0.786 |                0.758 |             0.742 |         0.745 | 0.3936                |

## 3. Table 3 — Frozen Cross-Hospital Mobilise-D, FoG-STAR, Track B (`gaitpdb -> gaitndd`), & Track C (`PADS`)
| Evaluation                                                     |   AUROC |   PD_vs_HC_AUROC |   PD_vs_Mimic_AUROC |   Overall_Acc |   Selective_Conf_Acc |   Coverage |   Bal_Acc |   ECE |
|:---------------------------------------------------------------|--------:|-----------------:|--------------------:|--------------:|---------------------:|-----------:|----------:|------:|
| Mobilise-D Lab | MSPA-Net (Unadapted)                          |   0.43  |            0.387 |               0.443 |         0.188 |              nan     |      1     |     0.475 | 0.283 |
| Mobilise-D Lab | InceptionTime1D (Unadapted)                   |   0.566 |            0.45  |               0.604 |         0.564 |              nan     |      1     |     0.521 | 0.099 |
| Mobilise-D Lab | FM-FoG (Unadapted)                            |   0.551 |            0.492 |               0.57  |         0.792 |              nan     |      1     |     0.607 | 0.13  |
| Mobilise-D Lab | Bures-GaitOT (Unadapted)                      |   0.549 |            0.545 |               0.55  |         0.812 |              nan     |      1     |     0.525 | 0.167 |
| Mobilise-D Lab | Bures-GaitOT (Untrimmed BW)                   |   0.54  |            0.537 |               0.541 |         0.752 |              nan     |      1     |     0.526 | 0.122 |
| Mobilise-D Lab | Bures-GaitOT (Trimmed Huber BW)               |   0.538 |            0.532 |               0.539 |         0.772 |              nan     |      1     |     0.519 | 0.117 |
| Mobilise-D Lab | SLIP-HarmonicNet                              |   0.444 |            0.38  |               0.465 |         0.653 |              nan     |      1     |     0.464 | 0.168 |
| Mobilise-D Lab | Unified SLIP+Trimmed Bures (FP-CSW)           |   0.523 |            0.49  |               0.534 |         0.752 |                0.5   |      0.02  |     0.507 | 0.119 |
| Mobilise-D 2.5h >10s | MSPA-Net (Unadapted)                    |   0.541 |            0.318 |               0.602 |         0.542 |              nan     |      1     |     0.511 | 0.088 |
| Mobilise-D 2.5h >10s | InceptionTime1D (Unadapted)             |   0.7   |            0.739 |               0.69  |         0.396 |              nan     |      1     |     0.608 | 0.178 |
| Mobilise-D 2.5h >10s | FM-FoG (Unadapted)                      |   0.602 |            0.75  |               0.561 |         0.625 |              nan     |      1     |     0.437 | 0.166 |
| Mobilise-D 2.5h >10s | Bures-GaitOT (Unadapted)                |   0.612 |            0.602 |               0.614 |         0.438 |              nan     |      1     |     0.507 | 0.326 |
| Mobilise-D 2.5h >10s | Bures-GaitOT (Untrimmed BW)             |   0.553 |            0.534 |               0.558 |         0.604 |              nan     |      1     |     0.52  | 0.218 |
| Mobilise-D 2.5h >10s | Bures-GaitOT (Trimmed Huber BW)         |   0.541 |            0.5   |               0.552 |         0.604 |              nan     |      1     |     0.52  | 0.19  |
| Mobilise-D 2.5h >10s | SLIP-HarmonicNet                        |   0.521 |            0.409 |               0.552 |         0.667 |              nan     |      1     |     0.56  | 0.187 |
| Mobilise-D 2.5h >10s | Unified SLIP+Trimmed Bures (FP-CSW)     |   0.531 |            0.489 |               0.542 |         0.583 |              nan     |      0     |     0.538 | 0.152 |
| Mobilise-D 2.5h <10s | MSPA-Net (Unadapted)                    |   0.31  |            0.023 |               0.399 |         0.356 |              nan     |      1     |     0.266 | 0.221 |
| Mobilise-D 2.5h <10s | InceptionTime1D (Unadapted)             |   0.741 |            0.625 |               0.776 |         0.489 |              nan     |      1     |     0.631 | 0.088 |
| Mobilise-D 2.5h <10s | FM-FoG (Unadapted)                      |   0.628 |            0.648 |               0.622 |         0.689 |              nan     |      1     |     0.487 | 0.109 |
| Mobilise-D 2.5h <10s | Bures-GaitOT (Unadapted)                |   0.46  |            0.477 |               0.455 |         0.578 |              nan     |      1     |     0.505 | 0.285 |
| Mobilise-D 2.5h <10s | Bures-GaitOT (Untrimmed BW)             |   0.441 |            0.477 |               0.43  |         0.622 |              nan     |      1     |     0.535 | 0.299 |
| Mobilise-D 2.5h <10s | Bures-GaitOT (Trimmed Huber BW)         |   0.439 |            0.455 |               0.434 |         0.578 |              nan     |      1     |     0.505 | 0.256 |
| Mobilise-D 2.5h <10s | SLIP-HarmonicNet                        |   0.46  |            0.295 |               0.51  |         0.644 |              nan     |      1     |     0.488 | 0.264 |
| Mobilise-D 2.5h <10s | Unified SLIP+Trimmed Bures (FP-CSW)     |   0.39  |            0.318 |               0.413 |         0.511 |              nan     |      0     |     0.43  | 0.161 |
| FoG-STAR OFF-med vs Mobilise-D HA | Bures-GaitOT               |   0.627 |            0.627 |             nan     |         0.69  |              nan     |      1     |     0.705 | 0.268 |
| FoG-STAR OFF-med vs Mobilise-D HA | Unified                    |   0.584 |            0.584 |             nan     |         0.667 |              nan     |      1     |     0.68  | 0.377 |
| Track B Frozen gaitndd All | Unadapted                         |   0.611 |          nan     |             nan     |         0.469 |              nan     |      1     |     0.561 | 0.412 |
| Track B Frozen gaitndd All | Trimmed Bures+Kinematics (FP-CSW) |   0.612 |          nan     |             nan     |         0.469 |                0.667 |      0.281 |     0.584 | 0.419 |
| Track B Frozen gaitndd PD vs HC | Trimmed Bures+Kinematics     |   0.808 |          nan     |             nan     |         0.71  |              nan     |      1     |     0.713 | 0.167 |
| Track B Frozen gaitndd PD vs HD+ALS | Unadapted                |   0.517 |          nan     |             nan     |         0.417 |              nan     |      1     |     0.503 | 0.474 |
| Track B Frozen gaitndd PD vs HD+ALS | Trimmed Bures+Kinematics |   0.517 |          nan     |             nan     |         0.417 |              nan     |      1     |     0.521 | 0.477 |
| Track C PADS (N=469) | BOSS (T1_24) PD vs All                  |   0.521 |          nan     |             nan     |         0.571 |              nan     |      1     |     0.544 | 0.12  |
| Track C PADS (N=469) | BOSS (T1_24) PD vs DD                   |   0.566 |          nan     |             nan     |         0.623 |              nan     |      1     |     0.591 | 0.246 |
| Track C PADS (N=469) | Bilateral Bures+LGBM PD vs DD           |   0.714 |          nan     |             nan     |         0.723 |              nan     |      1     |     0.614 | 0.119 |
| Track C PADS (N=469) | Unified SLIP+Bilateral Bures PD vs All  |   0.758 |          nan     |             nan     |         0.71  |                0.765 |      0.399 |     0.67  | 0.083 |
| Track C PADS (N=469) | Unified SLIP+Bilateral Bures PD vs DD   |   0.728 |          nan     |             nan     |         0.733 |              nan     |      1     |     0.635 | 0.094 |

### Mobilise-D Cross-Hospital Open-Set Outlier Rejection & BBSE Summary
```json
{
  "lab": {
    "n_subjects": 101,
    "n_records": 393,
    "group_counts": {
      "PD": 20,
      "HA": 20,
      "MS": 18,
      "COPD": 17,
      "PFF": 17,
      "CHF": 9
    },
    "outlier_rate_by_group": {
      "PD": 0.15,
      "HA": 0.05,
      "MS": 0.16666666666666666,
      "COPD": 0.17647058823529413,
      "CHF": 0.2222222222222222,
      "PFF": 0.11764705882352941
    },
    "bbse_estimated_target_priors": [
      0.9862288215132344,
      0.013771178486765477
    ]
  },
  "fl_gt10s": {
    "n_subjects": 48,
    "n_records": 276,
    "group_counts": {
      "PD": 11,
      "COPD": 8,
      "HA": 8,
      "MS": 8,
      "PFF": 7,
      "CHF": 6
    },
    "outlier_rate_by_group": {
      "PD": 1.0,
      "HA": 1.0,
      "MS": 1.0,
      "COPD": 1.0,
      "CHF": 1.0,
      "PFF": 1.0
    },
    "bbse_estimated_target_priors": [
      0.6733905752658955,
      0.3266094247341045
    ]
  },
  "fl_lt10s": {
    "n_subjects": 45,
    "n_records": 250,
    "group_counts": {
      "PD": 11,
      "COPD": 8,
      "HA": 8,
      "MS": 8,
      "PFF": 5,
      "CHF": 5
    },
    "outlier_rate_by_group": {
      "PD": 0.8181818181818182,
      "HA": 0.875,
      "MS": 0.875,
      "COPD": 0.875,
      "CHF": 0.8,
      "PFF": 0.8
    },
    "bbse_estimated_target_priors": [
      0.7116483405869467,
      0.2883516594130533
    ]
  }
}
```

### FoG-STAR OFF-Med Frozen Transfer (Source-Frozen Balanced-Acc Threshold + vs Mobilise-D HA)
```json
{
  "n_subjects": 22,
  "source_frozen_tau_bures": 0.46,
  "source_frozen_tau_slip": 0.060000000000000005,
  "source_frozen_tau_unified": 0.25,
  "bures_sensitivity_at_source_tau": 0.2727272727272727,
  "slip_sensitivity_at_source_tau": 0.18181818181818182,
  "unified_sensitivity_at_source_tau": 0.2727272727272727,
  "mean_prob_bures": 0.250340784066995,
  "mean_prob_slip": 0.023793925028153216,
  "mean_prob_unified": 0.13706735454757413,
  "vs_mobilise_d_ha_bures_ot": {
    "overall_accuracy": 0.6904761904761905,
    "balanced_accuracy": 0.7045454545454546,
    "macro_f1": 0.6676810712111991,
    "auroc": 0.6272727272727272,
    "spec_at_80_sens": 0.050000000000000044,
    "ece": 0.26776086352514195,
    "brier": 0.2725132810569627,
    "n_subjects": 42.0
  },
  "vs_mobilise_d_ha_unified": {
    "overall_accuracy": 0.6666666666666666,
    "balanced_accuracy": 0.6795454545454546,
    "macro_f1": 0.6466346153846154,
    "auroc": 0.584090909090909,
    "spec_at_80_sens": 0.050000000000000044,
    "ece": 0.37684898010095746,
    "brier": 0.3462184917119304,
    "n_subjects": 42.0
  }
}
```

### Track B Open-Set HD/ALS Rejection Summary
```json
{
  "PD": 0.26666666666666666,
  "HC": 0.0,
  "HD": 0.05,
  "ALS": 0.15384615384615385
}
```

## 4. Chaibub Neto Confounder-Controlled Permutation Audit (1,000 permutations)
- **Age-controlled:** `{"observed_auroc": 0.7985815602836879, "null_mean_auroc": 0.5783005319148935, "null_std_auroc": 0.056972335955716644, "p_value": 0.000999000999000999}`
- **Walking-speed-controlled:** `{"observed_auroc": 0.7967867231638418, "null_mean_auroc": 0.504621645480226, "null_std_auroc": 0.06154604942695336, "p_value": 0.000999000999000999}`

## 5. Mechanistic XAI Summary Across 8 Clinical Gait Pathologies
```json
{
  "ACL": {
    "n_subjects": 11,
    "hr_v_mean": 3.2140410028162165,
    "hr_v_std": 1.596958688288414,
    "mas_las_si_pct_mean": 2.1976142645910444,
    "v_walk_mean": 1.3549900303401528,
    "age_mean": 36.72727272727273
  },
  "CIPN": {
    "n_subjects": 19,
    "hr_v_mean": 4.764356243429058,
    "hr_v_std": 1.973576256335532,
    "mas_las_si_pct_mean": 1.1968289392262883,
    "v_walk_mean": 1.0497329823862274,
    "age_mean": 63.36842105263158
  },
  "CVA": {
    "n_subjects": 49,
    "hr_v_mean": 2.4804834295161413,
    "hr_v_std": 1.603657170209453,
    "mas_las_si_pct_mean": 2.004645035866063,
    "v_walk_mean": 0.8116233922746906,
    "age_mean": 58.96938775510204
  },
  "HOA": {
    "n_subjects": 15,
    "hr_v_mean": 2.48254648232543,
    "hr_v_std": 0.7729066948035546,
    "mas_las_si_pct_mean": 3.5212330250030854,
    "v_walk_mean": 1.0009743825614548,
    "age_mean": 69.73333333333333
  },
  "HS": {
    "n_subjects": 73,
    "hr_v_mean": 4.763314493208612,
    "hr_v_std": 1.6340558173784732,
    "mas_las_si_pct_mean": 1.924699834509578,
    "v_walk_mean": 1.440567187583114,
    "age_mean": 39.720358998582896
  },
  "KOA": {
    "n_subjects": 18,
    "hr_v_mean": 3.650428719022522,
    "hr_v_std": 1.485399549171978,
    "mas_las_si_pct_mean": 3.2457206865096335,
    "v_walk_mean": 0.9726492088627958,
    "age_mean": 69.72222222222223
  },
  "PD": {
    "n_subjects": 24,
    "hr_v_mean": 4.281856535363313,
    "hr_v_std": 1.2579132398515007,
    "mas_las_si_pct_mean": 1.8756805949136683,
    "v_walk_mean": 1.0668358047606439,
    "age_mean": 74.3125
  },
  "RIL": {
    "n_subjects": 51,
    "hr_v_mean": 3.436294055895045,
    "hr_v_std": 1.7745943611513952,
    "mas_las_si_pct_mean": 2.554008194460264,
    "v_walk_mean": 0.9143056505481577,
    "age_mean": 59.9163596491228
  }
}
```