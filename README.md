# Wild Features Kit (`wild_features_kit`)

**Open-Source Acoustic, Prosodic, and Leakage-Safe Multimodal Speech Literacy Modeling Kit**

Built for the **Where the Wild Features Are: Literacy Speech Modeling Challenge** (K-12 AI Infrastructure Platform / DrivenData, in partnership with MIT Gabrieli Lab, MIT Senseable Intelligence Group, and the Florida Center for Reading Research at FSU).

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Privacy: 100% Local](https://img.shields.io/badge/Audio%20Privacy-100%25%20Local-brightgreen.svg)](#child-audio-privacy--competition-compliance)

---

## Scientific Motivation

Early childhood literacy screeners (such as *Reach Every Reader* tasks: **Blending**, **Deletion**, and **Sentence Repetition**) are typically summarized by binary item correctness and IRT ability estimates ($\theta$). Yet two kindergarteners with identical correctness scores can differ dramatically in **oral fluency and phonological automaticity** — one responds promptly with rhythmic syllables and steady voicing, while the other hesitates before onset, inserts long internal pauses, and exhibits prosodic instability.

`wild_features_kit` extracts **36 interpretable acoustic & prosodic features** directly from uncompressed PCM `.wav` recordings, engineers **task-specific and correctness-conditioned fluency contrasts**, validates models under **strict student-grouped cross-validation (`StrictGroupKFold`)**, and automatically generates **Phase 2 scientific write-up reports** quantifying predictive signal ($R^2$, $\Delta R^2$, residual correlations, and out-of-fold permutation importance) beyond traditional screening scores.

---

## Key Capabilities

1. **Zero-Dependency Core + Optional Acceleration (`acoustic_features.py`)**
   - 100% pure-Python stdlib core (`wave`, `struct`, `math`, iterative radix-2 Cooley-Tukey FFT) with automatic vectorized NumPy acceleration (`backend` parity verified by unit tests).
   - Handles 8/16/24/32-bit PCM mono & stereo `.wav` files, automatic DC removal, parallel multi-threaded directory extraction.
   - Extracts **36 interpretable speech markers**:
     - *Temporal & Hesitation:* `onset_latency_sec`, `active_speech_sec`, `speech_span_sec`, `speech_ratio`, `trailing_silence_sec`, `pause_ratio`, `pause_count`, `long_pause_count` ($\ge 250\text{ ms}$), `pause_duration_mean/max/std`, `fluency_hesitation_index`.
     - *Syllable Rate & Rhythm:* `syllable_nuclei_count`, `syllable_rate_per_sec`, `articulation_rate_per_sec`, `envelope_peak_cv`, `prosodic_rhythm_regularity`.
     - *Child-Voice Pitch ($F_0$ `140–520 Hz`):* `f0_mean_hz`, `f0_std_hz`, `f0_cv`, `f0_voiced_ratio`, `f0_stability_score` (normalized autocorrelation with parabolic peak refinement).
     - *Spectral & Voice Quality:* `rms_mean/std/max/p90`, `rms_dynamic_range_db`, `zcr_mean/std`, `spectral_centroid_mean/std_hz`, `spectral_rolloff85_mean_hz`, `spectral_flatness_mean`, `snr_estimate_db`, `clipping_ratio`.

2. **Leakage-Safe Student-Level Feature Engineering (`tabular_features.py`)**
   - Aggregates clips to student level globally, by screening task (`blending`, `deletion`, `sentence_repetition`), by session half (fatigue drift), and **conditioned on item correctness** (`ac_correct_*` vs. `ac_incorrect_*` latency & hesitation gaps).
   - `StrictGroupKFold` guarantees **zero speaker/student overlap** between train and validation folds with target-balanced serpentine assignment.
   - `LeakageSafeFeatureEngineer` fits medians, `grade × assessment_type` (`KTEA-3` / `WJ-IV`) cohort z-scores, and scalers **strictly on training folds**.

3. **Baseline vs. Engineered Ensemble Evaluator (`trainer.py`)**
   - Optimizes and reports **$R^2$** (primary leaderboard metric), RMSE, MAE, Pearson $r$, and Spearman $\rho$.
   - Pure-Python `RidgeRegressor`, L2-regularized `GradientBoostedTreesRegressor`, `LogisticBinaryClassifier` (for early-risk screening), optional `LightGBMAdapter` (automatically engages `lightgbm.LGBMRegressor` when installed), and **nested leave-one-fold-out `WeightedBlendEnsemble`**.
   - Automatic CSV writer & strict validator (`write_submission_csv`, `validate_submission_csv`).

4. **MIT Phase 2 Explainable Report Builder (`report_builder.py`)**
   - Generates `MIT_WRITEUP_FEATURE_REPORT.md` and `feature_report.json` with:
     - 3-way ablation table (*Baseline Screening* vs. *Audio-Only* vs. *Full Multimodal Ensemble*),
     - **Baseline residual correlations** ($y_{\text{true}} - \hat{y}_{\text{baseline}}$) revealing exact acoustic features carrying signal beyond correctness/$\theta$,
     - Out-of-fold permutation importance and acoustic feature-family attribution.

---

## Verified End-to-End Benchmark Results

Measured on the built-in synthetic *Reach Every Reader* benchmark (`90` train / `30` holdout test students, `720` synthesized 16 kHz PCM `.wav` clips across Blending, Deletion, and Sentence Repetition, 5-fold `StrictGroupKFold`, pure-Python GBT + Ridge blend):

| Model Variant | OOF $R^2$ (Primary) | OOF RMSE | OOF MAE | Pearson $r$ | Spearman $\rho$ |
|---|---:|---:|---:|---:|---:|
| **Baseline (Screening Scores Only)** | `0.3883` | `11.4553` | `9.1183` | `0.6290` | `0.6075` |
| **Audio-Only (Acoustic & Prosodic WAV)** | `0.5559` | `9.7605` | `7.3789` | `0.7457` | `0.7581` |
| **Full Multimodal Engineered Ensemble** | **`0.8366`** | **`5.9214`** | **`4.6957`** | **`0.9147`** | **`0.9230`** |

- **Incremental gain over traditional screening baseline:** **`ΔR² = +0.4482`** (`-5.53` RMSE points)
- **Holdout test set (30 unseen students):** **`R² = 0.8864`**, **`RMSE = 4.1734`**
- **Top speech markers correlated with baseline residuals:** `cohort_z_ac_onset_latency_sec_mean` ($r = -0.868$), `ac_pause_duration_max_max` ($r = -0.840$), `ac_onset_latency_sec_mean` ($r = -0.839$), `task_sentence_repetition_onset_latency_sec_mean` ($r = -0.830$).
- **End-to-end wall time (720 WAVs + extraction + 5-fold CV + permutation importance + report):** `37.2 s` on a standard 6-core CPU.

See pre-generated example outputs in [`examples/MIT_WRITEUP_FEATURE_REPORT.md`](examples/MIT_WRITEUP_FEATURE_REPORT.md) and [`examples/sample_submission.csv`](examples/sample_submission.csv).

---

## Quick Start

### 1. Run Unit & End-to-End Tests (Zero External Dependencies Required)

```bash
python -m unittest discover -s tests -v
```

### 2. Run End-to-End Synthetic WAV Benchmark

```bash
python run_benchmark.py --mode benchmark --n-train 90 --n-test 30 --clips-per-student 6 --output-dir ./benchmark_outputs
```

Force the 100% stdlib pure-Python DSP backend (without NumPy):

```bash
python run_benchmark.py --mode benchmark --pure-python --output-dir ./benchmark_outputs_pure
```

### 3. Run on Real Competition Data

Place the prepared manifests (`train_clips.csv`, `train_students.csv`, `test_clips.csv`, `test_students.csv`) and local audio folder inside `./competition_data/` and run:

```bash
pip install -e ".[accel]"  # optional: enables NumPy + LightGBM acceleration
python run_benchmark.py --mode competition --data-dir ./competition_data --output-dir ./competition_outputs
```

Outputs generated inside `./competition_outputs/`:
- `submission.csv` (schema-validated, finite predictions in exact test ID order)
- `reports/MIT_WRITEUP_FEATURE_REPORT.md` (Phase 2 scientific write-up draft)
- `reports/feature_report.json` (structured ablation & feature attribution JSON)

---

## Child Audio Privacy & Competition Compliance

- **100% Local Execution:** Audio recordings are processed exclusively on local hardware. Zero clips, transcripts, or derived vectors are uploaded to external cloud AI APIs.
- **No Human Listening / Manual Labeling:** All feature extraction and inference are strictly automated.
- **Open-Source MIT License:** Fully documented, reproducible, and released under the [MIT License](LICENSE).

---

## Repository Layout

```text
├── wild_features_kit/
│   ├── __init__.py
│   ├── acoustic_features.py     # 36 acoustic & prosodic WAV extractors (pure-Python + NumPy)
│   ├── tabular_features.py      # StrictGroupKFold & leakage-safe student/task feature engineering
│   ├── trainer.py               # Ridge, GBT, Logistic, LightGBM adapter, nested blend & CSV validator
│   ├── report_builder.py        # MIT Phase 2 Markdown & JSON explainability report generator
│   └── synthetic_benchmark.py   # Realistic 16 kHz child-speech WAV + screening data simulator
├── tests/
│   └── test_wild_features.py    # 22 unit & end-to-end verification tests
├── examples/
│   ├── MIT_WRITEUP_FEATURE_REPORT.md
│   ├── feature_report.json
│   └── sample_submission.csv
├── run_benchmark.py             # CLI entrypoint (benchmark & competition modes)
├── pyproject.toml
├── LICENSE
└── README.md
```
