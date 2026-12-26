# Explainable Acoustic & Prosodic Feature Report

**Dataset:** Synthetic Reach-Every-Reader Benchmark (90 train / 30 test, 720 WAV clips)  
**Students Evaluated:** 90 | **Validation:** 5-Fold Strict Student-Grouped CV (`StrictGroupKFold`) | **Tree Engine:** `pure_python_gbt`

## 1. Executive Ablation Summary (Signal Beyond Traditional Correctness)

| Model Variant | Features | OOF $R^2$ (Primary) | RMSE | MAE | Pearson $r$ | Spearman $\rho$ |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (Screening Scores Only)** | 11 | `0.3883` | `11.4553` | `9.1183` | `0.6290` | `0.6075` |
| **Audio-Only (Acoustic & Prosodic)** | 101 | `0.5559` | `9.7605` | `7.3789` | `0.7457` | `0.7581` |
| **Full Multimodal Engineered Ensemble** | 116 | **`0.8366`** | **`5.9214`** | **`4.6957`** | **`0.9147`** | **`0.9230`** |

- **Incremental Predictive Gain ($\Delta R^2$ over Screening Baseline):** **`+0.4482`**
- **Error Reduction ($\Delta \text{RMSE}$ vs. Screening Baseline):** **`+5.5339`** points
- **Per-Fold $R^2$ (Full Multimodal):** `[0.886464, 0.856451, 0.84134, 0.812259, 0.75303]`
- **Ensemble Blend Weights (Full):** Ridge=`0.80`, GBT=`0.20`

## 2. Which Acoustic Features Carry Signal Beyond Correctness? (Residual Analysis)

Each speech feature below is correlated directly against the **out-of-fold residuals** of the traditional screening baseline ($y_{\text{true}} - \hat{y}_{\text{baseline}}$). Strong correlations identify speech markers that predict end-of-year reading growth even among children with identical beginning-of-year correctness and IRT theta scores.

| Rank | Feature | Domain Family | Pearson $r$ vs. Baseline Residual | Spearman $\rho$ vs. Residual |
|---:|---|---|---:|---:|
| 1 | `cohort_z_ac_onset_latency_sec_mean` | Onset Latency & Hesitation Pauses | `-0.8681` | `-0.8666` |
| 2 | `ac_pause_duration_max_max` | Onset Latency & Hesitation Pauses | `-0.8403` | `-0.8220` |
| 3 | `ac_onset_latency_sec_mean` | Onset Latency & Hesitation Pauses | `-0.8389` | `-0.8271` |
| 4 | `ac_onset_latency_sec_min` | Onset Latency & Hesitation Pauses | `-0.8305` | `-0.8270` |
| 5 | `task_sentence_repetition_onset_latency_sec_mean` | Onset Latency & Hesitation Pauses | `-0.8301` | `-0.8219` |
| 6 | `task_deletion_onset_latency_sec_mean` | Onset Latency & Hesitation Pauses | `-0.8207` | `-0.8001` |
| 7 | `task_blending_onset_latency_sec_mean` | Onset Latency & Hesitation Pauses | `-0.8192` | `-0.8169` |
| 8 | `ac_fluency_hesitation_index_max` | Onset Latency & Hesitation Pauses | `-0.8188` | `-0.8027` |
| 9 | `ac_correct_onset_latency_sec_mean` | Onset Latency & Hesitation Pauses | `-0.8167` | `-0.7966` |
| 10 | `inter_automaticity_index` | Multimodal Fluency Interactions | `+0.8129` | `+0.8134` |
| 11 | `cohort_z_ac_fluency_hesitation_index_mean` | Onset Latency & Hesitation Pauses | `-0.8129` | `-0.8117` |
| 12 | `ac_onset_latency_sec_max` | Onset Latency & Hesitation Pauses | `-0.8099` | `-0.7996` |
| 13 | `ac_fluency_hesitation_index_mean` | Onset Latency & Hesitation Pauses | `-0.7931` | `-0.7837` |
| 14 | `ac_syllable_rate_per_sec_mean` | Speech Rate & Prosodic Rhythm | `+0.7830` | `+0.7766` |
| 15 | `ac_correct_fluency_hesitation_index_mean` | Onset Latency & Hesitation Pauses | `-0.7677` | `-0.7718` |

## 3. Out-of-Fold Permutation Importance (Top Features)

| Rank | Feature | Domain Family | Mean OOF $\Delta R^2$ Drop | Fold Std |
|---:|---|---|---:|---:|
| 1 | `inter_theta_minus_hesitation` | Onset Latency & Hesitation Pauses | `+0.05017` | `0.05994` |
| 2 | `inter_correctness_x_fluency` | Multimodal Fluency Interactions | `+0.02643` | `0.01946` |
| 3 | `inter_theta_per_age` | Multimodal Fluency Interactions | `+0.02133` | `0.02042` |
| 4 | `task_deletion_onset_latency_sec_mean` | Onset Latency & Hesitation Pauses | `+0.01816` | `0.01639` |
| 5 | `cohort_z_irt_theta` | Multimodal Fluency Interactions | `+0.01801` | `0.03576` |
| 6 | `task_sentence_repetition_fluency_hesitation_index_mean` | Onset Latency & Hesitation Pauses | `+0.01751` | `0.02331` |
| 7 | `task_blending_onset_latency_sec_mean` | Onset Latency & Hesitation Pauses | `+0.01372` | `0.01076` |
| 8 | `irt_theta` | Traditional Screening Baseline | `+0.01259` | `0.02023` |
| 9 | `task_sentence_repetition_onset_latency_sec_mean` | Onset Latency & Hesitation Pauses | `+0.01139` | `0.00992` |
| 10 | `ac_onset_latency_sec_mean` | Onset Latency & Hesitation Pauses | `+0.01065` | `0.01613` |
| 11 | `inter_composite_fluency_score` | Multimodal Fluency Interactions | `+0.00798` | `0.00792` |
| 12 | `inter_correct_automaticity` | Multimodal Fluency Interactions | `+0.00754` | `0.00779` |
| 13 | `ac_pause_duration_max_mean` | Onset Latency & Hesitation Pauses | `+0.00742` | `0.00468` |
| 14 | `ac_pause_duration_max_max` | Onset Latency & Hesitation Pauses | `+0.00695` | `0.01093` |
| 15 | `inter_fluency_per_age` | Multimodal Fluency Interactions | `+0.00641` | `0.00696` |

## 4. Feature-Family Contribution Summary

| Acoustic / Feature Family | Features | Sum Positive OOF $\Delta R^2$ | Peak Single Feature $\Delta R^2$ |
|---|---:|---:|---:|
| Onset Latency & Hesitation Pauses | 42 | `0.17368` | `0.05017` |
| Multimodal Fluency Interactions | 8 | `0.09244` | `0.02643` |
| Speech Rate & Prosodic Rhythm | 24 | `0.02710` | `0.00624` |
| Traditional Screening Baseline | 5 | `0.01704` | `0.01259` |
| Spectral Articulation & Voice Quality | 19 | `0.00854` | `0.00326` |
| Pitch (F0) Stability & Voicing | 14 | `0.00588` | `0.00151` |
| Other Engineered Features | 4 | `0.00082` | `0.00081` |

## 5. Scientific Rigor, Leakage Prevention & Child-Audio Privacy Checklist

- **Strict Student-Level Grouping:** Zero speaker/student overlap between training and validation folds (`StrictGroupKFold`).
- **Zero Preprocessing Leakage:** Missing-value medians, cohort z-score statistics (`grade x assessment_type`), and feature scalers are fit strictly inside each training fold.
- **Nested Blend Weighting:** Out-of-fold ensemble weights are optimized with leave-one-fold-out nesting so no validation fold influences its own blend weight.
- **Child Voice Privacy Compliance:** All WAV feature extraction runs 100% locally in Python; zero recordings are sent to external cloud APIs.
