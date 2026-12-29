# LITERATURE_SEARCH_LOG (Sections 24–27)
**Date:** 2026-12-29 | **Raw retrieved:** 343 | **Deduplicated:** 327 | **Already in `references.bib`:** 4
**Screening:** `relevant=46` (`44` NEW), `potentially_relevant=61`, `uncertain=20`, `irrelevant=200`

## Accessible Database Queries
| Database | Query ID | Status | Total Available | Retrieved | Access / Restrictions |
|---|---|---|---|---|---|
| OpenAlex API | `Q1_MIMIC_DIFF` | OK | 282 | 25 | Open API (abstracts reconstructed from inverted index when publisher allows) |
| PubMed E-utilities | `Q1_MIMIC_DIFF` | OK | 60 | 20 | Open API (titles/metadata retrieved; full text varies by PMC OA) |
| Europe PMC REST API | `Q1_MIMIC_DIFF` | ERROR (HTTP Error 500: Internal Server Error) | n/a | 0 | HTTP error |
| Crossref REST API | `Q1_MIMIC_DIFF` | ERROR (HTTP Error 429: Too Many Requests) | n/a | 0 | HTTP error |
| arXiv API | `Q1_MIMIC_DIFF` | OK | n/a | 6 | Open preprint repository |
| OpenAlex API | `Q2_RIEMANN_SPD` | OK | 1 | 1 | Open API (abstracts reconstructed from inverted index when publisher allows) |
| PubMed E-utilities | `Q2_RIEMANN_SPD` | OK | 203 | 20 | Open API (titles/metadata retrieved; full text varies by PMC OA) |
| Europe PMC REST API | `Q2_RIEMANN_SPD` | ERROR (HTTP Error 500: Internal Server Error) | n/a | 0 | HTTP error |
| Crossref REST API | `Q2_RIEMANN_SPD` | OK | 210975 | 15 | Open metadata API (full text requires publisher access) |
| arXiv API | `Q2_RIEMANN_SPD` | OK | n/a | 12 | Open preprint repository |
| OpenAlex API | `Q3_CONFORMAL_OOD` | OK | 243 | 25 | Open API (abstracts reconstructed from inverted index when publisher allows) |
| PubMed E-utilities | `Q3_CONFORMAL_OOD` | OK | 28 | 20 | Open API (titles/metadata retrieved; full text varies by PMC OA) |
| Europe PMC REST API | `Q3_CONFORMAL_OOD` | ERROR (HTTP Error 503: Service Temporarily Unav) | n/a | 0 | HTTP error |
| Crossref REST API | `Q3_CONFORMAL_OOD` | OK | 2279389 | 15 | Open metadata API (full text requires publisher access) |
| arXiv API | `Q3_CONFORMAL_OOD` | OK | n/a | 12 | Open preprint repository |
| OpenAlex API | `Q4_PADS_VGRF` | OK | 1 | 1 | Open API (abstracts reconstructed from inverted index when publisher allows) |
| PubMed E-utilities | `Q4_PADS_VGRF` | OK | 21 | 20 | Open API (titles/metadata retrieved; full text varies by PMC OA) |
| Europe PMC REST API | `Q4_PADS_VGRF` | ERROR (HTTP Error 503: Service Temporarily Unav) | n/a | 0 | HTTP error |
| Crossref REST API | `Q4_PADS_VGRF` | ERROR (HTTP Error 429: Too Many Requests) | n/a | 0 | HTTP error |
| arXiv API | `Q4_PADS_VGRF` | OK | n/a | 4 | Open preprint repository |
| OpenAlex API | `Q5_COUNTER_CONFOUND` | OK | 10 | 10 | Open API (abstracts reconstructed from inverted index when publisher allows) |
| PubMed E-utilities | `Q5_COUNTER_CONFOUND` | OK | 112 | 20 | Open API (titles/metadata retrieved; full text varies by PMC OA) |
| Europe PMC REST API | `Q5_COUNTER_CONFOUND` | ERROR (HTTP Error 503: Service Temporarily Unav) | n/a | 0 | HTTP error |
| Crossref REST API | `Q5_COUNTER_CONFOUND` | ERROR (HTTP Error 429: Too Many Requests) | n/a | 0 | HTTP error |
| arXiv API | `Q5_COUNTER_CONFOUND` | OK | n/a | 12 | Open preprint repository |

## Inaccessible or Partial Databases (Never Claimed as Searched)
| Database | Status | Reason |
|---|---|---|
| Scopus | INACCESSIBLE | No institutional subscription / API key in environment |
| Web of Science | INACCESSIBLE | No institutional subscription / API key in environment |
| Google Scholar | INACCESSIBLE | Automated scraping disallowed / gated; no public API |
| IEEE Xplore Full-Text PDF | PARTIAL (metadata via Crossref/OpenAlex only) | Paywalled full text (e.g., T1_19, T1_11 require institutional download) |
| ACM Digital Library Full-Text PDF | PARTIAL (metadata via Crossref/OpenAlex only) | Paywalled full text (e.g., T1_06 requires institutional download) |

## 7-Seed Backward & Forward Citation Snowballing (OpenAlex)
| Seed Key | Label | DOI | Backward Refs | Forward Total | Forward Retrieved |
|---|---|---|---|---|---|
| `T1_12` | Voisard 2025 Clinical Gait | `10.1038/s41597-025-05959-w` | 60 | 33 | 15 |
| `T1_23` | Kirk 2024 Mobilise-D | `10.1038/s41598-024-51766-5` | 55 | 118 | 15 |
| `T1_24` | Varghese 2024 PADS | `10.1038/s41531-023-00625-7` | 53 | 105 | 15 |
| `REF_RODRIGUES2019` | Rodrigues 2019 RPA | `10.1109/TBME.2018.2889705` | 47 | 326 | 15 |
| `REF_BHATIA2019` | Bhatia 2019 Bures-Wasserstein | `10.1016/j.exmath.2018.01.002` | 35 | 611 | 15 |
| `REF_BARBER2021` | Barber 2021 CV+ | `10.1214/20-aos1965` | 31 | 904 | 15 |
| `T1_47` | Chaibub Neto 2019 Permutation | `10.1038/s41746-019-0178-x` | 24 | 132 | 15 |

## Excluded-Sample AI Screening Audit (20 Stratified Records)
Full excluded inventory preserved in scratch `excluded_inventory.json` (`N=200`). Sample below is flagged for human spot-check:
| # | Year | Title | Reason |
|---|---|---|---|
| 1 | 2022 | Stepping up to meet the challenge of freezing of gait in Parkinson’s disease | Does not meet combined PD/gait + wearable/methodological inclusion criteria |
| 2 | 2026 | Why Use Immersive Virtual Reality to Assess Gait in Functional Motor Disorders? | Does not meet combined PD/gait + wearable/methodological inclusion criteria |
| 3 | 2026 | DNA Methylation of the SNCA Intron 1 and Alpha-Synuclein Expression in the CD45+ Bloo | Does not meet combined PD/gait + wearable/methodological inclusion criteria |
| 4 | 2026 | Geo-Mamba: Geometry-informed state-space learning of functional brain organization. | Does not meet combined PD/gait + wearable/methodological inclusion criteria |
| 5 | 2020 | Manifold-valued image processing with SPD matrices | Does not meet combined PD/gait + wearable/methodological inclusion criteria |
| 6 | 2026 | Hessian-matching Based Weighting for Attitude Determination Using Short-Range DoA Mea | Does not meet combined PD/gait + wearable/methodological inclusion criteria |
| 7 | 2026 | Deep neurobehavioral phenotyping uncovers neural fingerprints of locomotor deficits i | Out-of-scope domain (non-wearable-gait / non-human / imaging-only) |
| 8 | 2026 | Cross-Species Transfer Learning Enables Automated Vigilance-State Classification and  | Does not meet combined PD/gait + wearable/methodological inclusion criteria |
| 9 | 2026 | Synergy of postural adaptation and exteroception for robust CPG-driven quadrupedal lo | Out-of-scope domain (non-wearable-gait / non-human / imaging-only) |
| 10 | 2026 | Reliable Medical Image Classification Through Out-of-Distribution Detection, Uncertai | Does not meet combined PD/gait + wearable/methodological inclusion criteria |
| 11 | 2026 | HybridDualPathNet: Cross-Fusion Attention of EfficientNetV2 and Swin Transformer for  | Out-of-scope domain (non-wearable-gait / non-human / imaging-only) |
| 12 | 2022 | Differential, Stage Dependent Detection of Peptidylarginine Deiminases and Protein De | Out-of-scope domain (non-wearable-gait / non-human / imaging-only) |
| 13 | 2026 | Artificial intelligence in Parkinson's disease: A critical review of multimodal bioma | Does not meet combined PD/gait + wearable/methodological inclusion criteria |
| 14 | 2026 | Sex- and age-specific risk factors for possible sarcopenic obesity in community-dwell | Does not meet combined PD/gait + wearable/methodological inclusion criteria |
| 15 | 2026 | A Labeled Accelerometry Dataset of Steps and Postures Across Diverse Mobility and Fra | Does not meet combined PD/gait + wearable/methodological inclusion criteria |
| 16 | 2026 | Artificial Intelligence in Neurology: A Critical Narrative Review of Clinical Evidenc | Does not meet combined PD/gait + wearable/methodological inclusion criteria |
| 17 | 2026 | This Person Does Not Exist: Synthetic-Subject Augmentation for Cross-Subject EEG Deco | Does not meet combined PD/gait + wearable/methodological inclusion criteria |
| 18 | 2026 | Reciprocal Lie-Trotter limits for alternative means of positive definite matrices | Does not meet combined PD/gait + wearable/methodological inclusion criteria |
| 19 | 2026 | Leakage-aware evaluation and reference-anchored learning for cross-study generalisati | Does not meet combined PD/gait + wearable/methodological inclusion criteria |
| 20 | 2026 | İmgelenen konuşma EEG sınıflandırmasında pencere düzeyinde veri sızıntısının nicel an | Does not meet combined PD/gait + wearable/methodological inclusion criteria |
