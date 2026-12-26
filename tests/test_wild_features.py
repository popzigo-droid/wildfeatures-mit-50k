"""Comprehensive Unit & End-to-End Tests for Wild Features Kit.

Covers:
  - PCM WAV decoding (8-bit, 16-bit mono/stereo, 24-bit, silence, clipping)
  - Pure-Python vs. NumPy DSP & FFT parity
  - Child-voice F0 pitch accuracy, onset latency, pauses, syllable nuclei, SNR
  - Strict GroupKFold speaker isolation & zero preprocessing leakage
  - Student-level & task/correctness-contrast feature aggregation
  - Ridge, GradientBoostedTrees, LogisticBinaryClassifier, WeightedBlendEnsemble
  - Full WAV -> Features -> CV -> Submission CSV -> MIT Write-up Report pipeline
"""

from __future__ import annotations

import csv
import json
import math
import random
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from run_benchmark import run_competition_pipeline, run_synthetic_benchmark
from wild_features_kit import (
    ACOUSTIC_FEATURE_NAMES,
    AcousticConfig,
    GradientBoostedTreesRegressor,
    LeakageSafeFeatureEngineer,
    LightGBMAdapter,
    LogisticBinaryClassifier,
    RidgeRegressor,
    StrictGroupKFold,
    WeightedBlendEnsemble,
    aggregate_clips_to_student,
    build_writeup_report,
    evaluate_baseline_vs_engineered,
    extract_directory_features,
    extract_wav_features,
    mae,
    pearson_r,
    r2_score,
    read_wav_mono,
    rmse,
    spearman_r,
    validate_submission_csv,
    write_submission_csv,
)
from wild_features_kit.acoustic_features import (
    _fft_radix2_pure,
    extract_features_from_samples,
)
from wild_features_kit.synthetic_benchmark import (
    synthesize_child_utterance,
    write_pcm16_wav,
)
from wild_features_kit.trainer import roc_auc_score


def _write_wav_custom(
    path: Path,
    samples: list[float],
    sample_rate: int = 16000,
    sampwidth: int = 2,
    n_channels: int = 1,
) -> None:
    buf = bytearray()
    for s in samples:
        v = max(-1.0, min(1.0, s))
        for _ in range(n_channels):
            if sampwidth == 1:
                buf.append(max(0, min(255, int(round(v * 127.0 + 128.0)))))
            elif sampwidth == 2:
                buf.extend(struct.pack("<h", int(round(v * 32767.0))))
            elif sampwidth == 3:
                iv = int(round(v * 8388607.0))
                if iv < 0:
                    iv += 0x1000000
                buf.extend(bytes((iv & 0xFF, (iv >> 8) & 0xFF, (iv >> 16) & 0xFF)))
            else:
                raise ValueError(sampwidth)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(buf))


class TestAcousticFeatures(unittest.TestCase):
    def test_01_wav_reader_mono_stereo_8bit_24bit(self) -> None:
        sr = 16000
        sig = [0.5 * math.sin(2.0 * math.pi * 300.0 * i / sr) for i in range(1600)]
        with tempfile.TemporaryDirectory() as tmp:
            p16 = Path(tmp) / "m16.wav"
            p_st = Path(tmp) / "st16.wav"
            p8 = Path(tmp) / "m8.wav"
            p24 = Path(tmp) / "m24.wav"
            _write_wav_custom(p16, sig, sr, sampwidth=2, n_channels=1)
            _write_wav_custom(p_st, sig, sr, sampwidth=2, n_channels=2)
            _write_wav_custom(p8, sig, sr, sampwidth=1, n_channels=1)
            _write_wav_custom(p24, sig, sr, sampwidth=3, n_channels=1)

            s16, r16 = read_wav_mono(p16)
            sst, rst = read_wav_mono(p_st)
            s8, _ = read_wav_mono(p8)
            s24, _ = read_wav_mono(p24)

            self.assertEqual(r16, sr)
            self.assertEqual(rst, sr)
            self.assertEqual(len(s16), len(sig))
            self.assertEqual(len(sst), len(sig))
            self.assertAlmostEqual(s16[40], sst[40], places=4)
            self.assertAlmostEqual(s16[40], s24[40], places=4)
            self.assertAlmostEqual(s16[40], s8[40], delta=0.03)

    def test_02_wav_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            read_wav_mono("nonexistent_clip_xyz_12345.wav")

    def test_03_silence_and_clipping_edge_cases(self) -> None:
        sr = 16000
        silence = [0.0] * sr
        feats_sil = extract_features_from_samples(
            silence, sr, AcousticConfig(use_numpy=False)
        )
        self.assertEqual(set(feats_sil.keys()), set(ACOUSTIC_FEATURE_NAMES))
        self.assertAlmostEqual(feats_sil["rms_mean"], 0.0, places=6)
        self.assertAlmostEqual(feats_sil["active_speech_sec"], 0.0, places=4)
        self.assertAlmostEqual(feats_sil["onset_latency_sec"], 1.0, places=4)

        clipped = [1.0 if (i % 40) < 20 else -1.0 for i in range(4000)]
        feats_clip = extract_features_from_samples(
            clipped, sr, AcousticConfig(use_numpy=False)
        )
        self.assertGreater(feats_clip["clipping_ratio"], 0.95)

    def test_04_radix2_fft_matches_exact_sine_peak(self) -> None:
        n = 512
        sr = 16000
        target_bin = 16  # 500 Hz
        sig = [math.sin(2.0 * math.pi * target_bin * i / n) for i in range(n)]
        spec = _fft_radix2_pure(sig)
        mags = [abs(spec[k]) for k in range(n // 2 + 1)]
        peak_bin = max(range(len(mags)), key=lambda k: mags[k])
        self.assertEqual(peak_bin, target_bin)

    def test_05_child_f0_pitch_detection_accuracy(self) -> None:
        sr = 16000
        target_f0 = 285.0
        sig = [
            0.5 * math.sin(2.0 * math.pi * target_f0 * i / sr)
            + 0.25 * math.sin(2.0 * math.pi * 2.0 * target_f0 * i / sr)
            for i in range(int(0.8 * sr))
        ]
        feats = extract_features_from_samples(
            sig, sr, AcousticConfig(use_numpy=False)
        )
        self.assertAlmostEqual(feats["f0_mean_hz"], target_f0, delta=4.0)
        self.assertGreater(feats["f0_voiced_ratio"], 0.9)
        self.assertGreater(feats["f0_stability_score"], 0.85)

    def test_06_onset_latency_and_internal_pause_detection(self) -> None:
        sr = 16000
        rng = random.Random(7)
        samples = synthesize_child_utterance(
            sample_rate=sr,
            onset_latency_sec=0.45,
            syllable_durations=[0.18, 0.18, 0.18],
            pause_durations=[0.32, 0.30],
            base_f0_hz=290.0,
            f0_jitter_ratio=0.02,
            speech_amp=0.45,
            noise_amp=0.008,
            rng=rng,
            trailing_sec=0.20,
        )
        feats = extract_features_from_samples(
            samples, sr, AcousticConfig(use_numpy=False)
        )
        self.assertAlmostEqual(feats["onset_latency_sec"], 0.45, delta=0.08)
        self.assertGreaterEqual(feats["pause_count"], 2.0)
        self.assertGreaterEqual(feats["long_pause_count"], 2.0)
        self.assertGreater(feats["pause_ratio"], 0.30)
        self.assertGreaterEqual(feats["syllable_nuclei_count"], 3.0)
        self.assertGreater(feats["snr_estimate_db"], 18.0)

    def test_07_pure_python_and_numpy_backend_parity(self) -> None:
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("NumPy not installed")
        sr = 16000
        rng = random.Random(99)
        samples = synthesize_child_utterance(
            sample_rate=sr,
            onset_latency_sec=0.25,
            syllable_durations=[0.16, 0.17, 0.15, 0.18],
            pause_durations=[0.04, 0.28, 0.05],
            base_f0_hz=310.0,
            f0_jitter_ratio=0.04,
            speech_amp=0.40,
            noise_amp=0.015,
            rng=rng,
        )
        f_py = extract_features_from_samples(
            samples, sr, AcousticConfig(use_numpy=False)
        )
        f_np = extract_features_from_samples(
            samples, sr, AcousticConfig(use_numpy=True)
        )
        for key in ACOUSTIC_FEATURE_NAMES:
            self.assertAlmostEqual(
                f_py[key],
                f_np[key],
                delta=1e-3 if "hz" not in key else 0.5,
                msg=f"Backend mismatch on feature '{key}': py={f_py[key]}, np={f_np[key]}",
            )

    def test_08_parallel_directory_extraction_deterministic(self) -> None:
        sr = 16000
        rng = random.Random(12)
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for idx in range(4):
                p = Path(tmp) / f"clip_{idx:02d}.wav"
                s = synthesize_child_utterance(
                    sr,
                    0.15 + 0.1 * idx,
                    [0.15, 0.15],
                    [0.12],
                    270.0 + 10 * idx,
                    0.02,
                    0.4,
                    0.01,
                    rng,
                )
                write_pcm16_wav(p, s, sr)
                paths.append(p)
            batch = extract_directory_features(paths, max_workers=4)
            single = extract_wav_features(paths[2])
            self.assertEqual(len(batch), 4)
            self.assertEqual(batch["clip_02"], single)


class TestTabularAndLeakageSafety(unittest.TestCase):
    def test_09_strict_group_kfold_zero_speaker_overlap(self) -> None:
        groups = [f"STU_{i // 3:02d}" for i in range(60)]
        y = [80.0 + (i % 20) * 2.0 for i in range(60)]
        splits = StrictGroupKFold(n_splits=5).split(groups=groups, y=y)
        self.assertEqual(len(splits), 5)
        seen_val = []
        for tr_idx, va_idx in splits:
            tr_g = {groups[i] for i in tr_idx}
            va_g = {groups[i] for i in va_idx}
            self.assertTrue(tr_g.isdisjoint(va_g))
            seen_val.extend(va_idx)
        self.assertEqual(sorted(seen_val), list(range(60)))

    def test_10_strict_group_kfold_insufficient_groups_raises(self) -> None:
        with self.assertRaises(ValueError):
            StrictGroupKFold(n_splits=5).split(groups=["A", "A", "B", "B"])

    def test_11_aggregate_clips_task_and_correctness_contrasts(self) -> None:
        clips = [
            {
                "clip_id": "c1",
                "student_id": "S1",
                "task": "blending",
                "item_order": 1,
                "item_correct": 1,
                "onset_latency_sec": 0.20,
                "fluency_hesitation_index": 0.15,
                "pause_ratio": 0.05,
                "articulation_rate_per_sec": 4.2,
                "f0_stability_score": 0.85,
            },
            {
                "clip_id": "c2",
                "student_id": "S1",
                "task": "deletion",
                "item_order": 2,
                "item_correct": 0,
                "onset_latency_sec": 0.80,
                "fluency_hesitation_index": 0.65,
                "pause_ratio": 0.40,
                "articulation_rate_per_sec": 2.4,
                "f0_stability_score": 0.55,
            },
            {
                "clip_id": "c3",
                "student_id": "S1",
                "task": "sentence_repetition",
                "item_order": 3,
                "item_correct": 1,
                "onset_latency_sec": 0.30,
                "fluency_hesitation_index": 0.25,
                "pause_ratio": 0.10,
                "articulation_rate_per_sec": 3.8,
                "f0_stability_score": 0.80,
            },
            {
                "clip_id": "c4",
                "student_id": "S1",
                "task": "deletion",
                "item_order": 4,
                "item_correct": 1,
                "onset_latency_sec": 0.40,
                "fluency_hesitation_index": 0.35,
                "pause_ratio": 0.15,
                "articulation_rate_per_sec": 3.4,
                "f0_stability_score": 0.75,
            },
        ]
        meta = {
            "S1": {
                "student_id": "S1",
                "irt_theta": 0.45,
                "age_months": 67.0,
                "grade": "K",
                "assessment_type": "WJ-IV",
                "target_score": 108.0,
            }
        }
        rows = aggregate_clips_to_student(clips, meta)
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertAlmostEqual(r["item_correct_rate"], 0.75, places=6)
        self.assertAlmostEqual(r["is_wj4"], 1.0, places=6)
        self.assertAlmostEqual(r["ac_correct_onset_latency_sec_mean"], 0.30, places=6)
        self.assertAlmostEqual(r["ac_incorrect_onset_latency_sec_mean"], 0.80, places=6)
        self.assertAlmostEqual(
            r["ac_correct_minus_incorrect_onset_latency_sec"], -0.50, places=6
        )
        self.assertGreater(r["contrast_deletion_minus_blending_hesitation"], 0.0)

    def test_12_no_leakage_cohort_stats_frozen_after_fit(self) -> None:
        train_rows = [
            {
                "student_id": f"T{i}",
                "cohort_key": "K|KTEA-3",
                "irt_theta": float(i) * 0.2,
                "item_correct_rate": 0.5 + 0.02 * i,
                "items_attempted": 6.0,
                "age_months": 64.0 + i * 0.3,
                "is_wj4": 0.0,
                "ac_onset_latency_sec_mean": 0.2 + 0.03 * i,
                "ac_fluency_hesitation_index_mean": 0.3 + 0.02 * i,
                "ac_articulation_rate_per_sec_mean": 3.5,
                "ac_f0_stability_score_mean": 0.75,
                "ac_prosodic_rhythm_regularity_mean": 0.8,
                "ac_pause_ratio_mean": 0.1,
                "ac_snr_estimate_db_mean": 20.0,
            }
            for i in range(10)
        ]
        eng = LeakageSafeFeatureEngineer(mode="full").fit(train_rows)
        snap_medians = dict(eng.medians_)
        snap_cohort = {k: dict(v) for k, v in eng.cohort_stats_.items()}

        extreme_test = [
            dict(
                train_rows[0],
                student_id="EXTREME",
                irt_theta=999.0,
                ac_onset_latency_sec_mean=float("nan"),
            )
        ]
        x_test = eng.transform(extreme_test, standardize=True)
        self.assertEqual(eng.medians_, snap_medians)
        self.assertEqual(eng.cohort_stats_, snap_cohort)
        self.assertTrue(all(math.isfinite(v) for v in x_test[0]))


class TestModelsAndMetrics(unittest.TestCase):
    def test_13_regression_metrics_exactness(self) -> None:
        yt = [100.0, 110.0, 90.0, 120.0]
        yp = [100.0, 110.0, 90.0, 120.0]
        self.assertAlmostEqual(r2_score(yt, yp), 1.0, places=6)
        self.assertAlmostEqual(rmse(yt, yp), 0.0, places=6)
        self.assertAlmostEqual(mae(yt, yp), 0.0, places=6)
        self.assertAlmostEqual(pearson_r(yt, yp), 1.0, places=6)
        self.assertAlmostEqual(spearman_r(yt, yp), 1.0, places=6)

        mean_pred = [105.0] * 4
        self.assertAlmostEqual(r2_score(yt, mean_pred), 0.0, places=6)

    def test_14_ridge_regressor_pure_vs_numpy_parity(self) -> None:
        rng = random.Random(101)
        x = [[rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(50)]
        y = [100.0 + 5.0 * r[0] - 3.5 * r[1] + 1.2 * r[2] + rng.gauss(0, 0.3) for r in x]
        m_py = RidgeRegressor(alpha=1.0, use_numpy=False).fit(x, y)
        p_py = m_py.predict(x)
        self.assertGreater(r2_score(y, p_py), 0.98)
        self.assertAlmostEqual(sum(m_py.feature_importances_), 1.0, places=5)

        try:
            import numpy  # noqa: F401
        except ImportError:
            return
        m_np = RidgeRegressor(alpha=1.0, use_numpy=True).fit(x, y)
        for wp, wn in zip(m_py.weights_, m_np.weights_):
            self.assertAlmostEqual(wp, wn, places=6)

    def test_15_gradient_boosted_trees_learns_nonlinear_signal(self) -> None:
        rng = random.Random(202)
        x = [[rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0)] for _ in range(120)]
        y = [
            100.0 + (12.0 if r[0] > 0 else -12.0) + 4.0 * r[0] * r[1] + rng.gauss(0, 1.0)
            for r in x
        ]
        model = GradientBoostedTreesRegressor(
            n_estimators=60, learning_rate=0.08, max_depth=2, random_state=42
        ).fit(x[:90], y[:90])
        preds = model.predict(x[90:])
        self.assertGreater(r2_score(y[90:], preds), 0.75)
        self.assertAlmostEqual(sum(model.feature_importances_), 1.0, places=5)

    def test_16_logistic_binary_classifier_auc(self) -> None:
        rng = random.Random(303)
        x = [[rng.gauss(-1.2, 0.8), rng.gauss(0, 1)] for _ in range(40)] + [
            [rng.gauss(1.2, 0.8), rng.gauss(0, 1)] for _ in range(40)
        ]
        y = [0] * 40 + [1] * 40
        clf = LogisticBinaryClassifier(l2_reg=0.5, lr=0.2, max_iter=250).fit(x, y)
        probs = clf.predict_proba(x)
        auc = roc_auc_score(y, probs)
        self.assertGreater(auc, 0.90)

    def test_17_weighted_blend_ensemble_beats_or_matches_components(self) -> None:
        yt = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
        p1 = [12.0, 18.0, 33.0, 37.0, 53.0, 57.0]
        p2 = [8.0, 22.0, 27.0, 43.0, 47.0, 63.0]
        blender = WeightedBlendEnsemble(step=0.05)
        weights = blender.fit_weights([p1, p2], yt)
        blended = blender.blend([p1, p2])
        self.assertAlmostEqual(sum(weights), 1.0, places=4)
        self.assertGreater(r2_score(yt, blended), max(r2_score(yt, p1), r2_score(yt, p2)))

    def test_18_lightgbm_adapter_runs_gracefully(self) -> None:
        rng = random.Random(404)
        x = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(40)]
        y = [50.0 + 8.0 * r[0] - 4.0 * r[1] for r in x]
        adapter = LightGBMAdapter(random_state=42, n_estimators=30).fit(x, y)
        preds = adapter.predict(x)
        self.assertGreater(r2_score(y, preds), 0.70)
        self.assertIn(adapter.used_backend_, ("lightgbm", "pure_python_gbt"))

    def test_19_submission_csv_write_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp) / "sub.csv"
            ids = ["STU_1", "STU_2", "STU_3"]
            preds = [95.1234, 102.5678, 114.9]
            write_submission_csv(sub, ids, preds)
            res = validate_submission_csv(sub, expected_ids=ids)
            self.assertTrue(res["valid"])
            self.assertEqual(res["rows"], 3)

            with self.assertRaises(ValueError):
                validate_submission_csv(sub, expected_ids=["STU_2", "STU_1", "STU_3"])


class TestEndToEndPipelines(unittest.TestCase):
    def test_20_end_to_end_wav_to_cv_beats_baseline_and_builds_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bench"
            summary = run_synthetic_benchmark(
                output_dir=out,
                n_train=45,
                n_test=15,
                clips_per_student=3,
                n_splits=5,
                pure_python=False,
            )
            self.assertEqual(summary["wav_clips_processed"], 180)
            self.assertGreater(
                summary["full_multimodal_oof_metrics"]["r2"],
                summary["baseline_oof_metrics"]["r2"] + 0.08,
                msg="Full multimodal speech model must meaningfully outperform tabular baseline",
            )
            self.assertGreater(summary["delta_r2_over_baseline"], 0.08)
            self.assertGreater(summary["holdout_test_r2"], 0.55)
            self.assertTrue(summary["submission_validation"]["valid"])
            self.assertTrue(Path(summary["artifacts"]["submission_csv"]).is_file())
            md_path = Path(summary["artifacts"]["writeup_markdown"])
            js_path = Path(summary["artifacts"]["writeup_json"])
            self.assertTrue(md_path.is_file())
            self.assertTrue(js_path.is_file())
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("Signal Beyond Traditional Correctness", md_text)
            payload = json.loads(js_path.read_text(encoding="utf-8"))
            self.assertGreater(len(payload["top_baseline_residual_correlations"]), 0)

    def test_21_competition_csv_mode_end_to_end(self) -> None:
        rng = random.Random(505)
        sr = 16000
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "comp_data"
            audio_dir = data_dir / "audio"
            audio_dir.mkdir(parents=True, exist_ok=True)

            def _make_csv_split(prefix: str, n: int, has_target: bool) -> None:
                clip_rows = []
                stu_rows = []
                for i in range(n):
                    sid = f"{prefix}_{i:03d}"
                    phon = rng.gauss(0, 1)
                    flu = rng.gauss(0, 1)
                    stu = {
                        "student_id": sid,
                        "irt_theta": f"{phon:.4f}",
                        "age_months": f"{64 + i % 8}",
                        "grade": "K",
                        "assessment_type": "KTEA-3",
                    }
                    if has_target:
                        stu["target_score"] = f"{100.0 + 7.5 * phon + 7.0 * flu:.4f}"
                    stu_rows.append(stu)
                    for c in range(3):
                        task = ("blending", "deletion", "sentence_repetition")[c]
                        rel = f"audio/{sid}_{c}.wav"
                        lat = max(0.1, 0.45 - 0.15 * flu)
                        s = synthesize_child_utterance(
                            sr, lat, [0.14, 0.14], [max(0.03, 0.18 - 0.06 * flu)],
                            280.0, 0.03, 0.4, 0.012, rng
                        )
                        write_pcm16_wav(data_dir / rel, s, sr)
                        clip_rows.append(
                            {
                                "clip_id": f"{sid}_{c}",
                                "student_id": sid,
                                "task": task,
                                "item_order": str(c + 1),
                                "item_correct": "1" if phon > -0.2 else "0",
                                "wav_relpath": rel,
                            }
                        )
                clip_name = "train_clips.csv" if has_target else "test_clips.csv"
                stu_name = "train_students.csv" if has_target else "test_students.csv"
                with (data_dir / clip_name).open("w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(clip_rows[0].keys()))
                    w.writeheader()
                    w.writerows(clip_rows)
                with (data_dir / stu_name).open("w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(stu_rows[0].keys()))
                    w.writeheader()
                    w.writerows(stu_rows)

            _make_csv_split("TR", 25, has_target=True)
            _make_csv_split("TE", 8, has_target=False)

            out_dir = Path(tmp) / "comp_out"
            res = run_competition_pipeline(
                data_dir=data_dir,
                output_dir=out_dir,
                n_splits=5,
                pure_python=True,
            )
            self.assertTrue(res["submission_validation"]["valid"])
            self.assertEqual(res["submission_validation"]["rows"], 8)
            self.assertTrue((out_dir / "submission.csv").is_file())
            self.assertTrue((out_dir / "reports" / "MIT_WRITEUP_FEATURE_REPORT.md").is_file())

    def test_22_report_builder_family_classification_and_json_schema(self) -> None:
        rng = random.Random(606)
        rows = []
        for i in range(30):
            phon = rng.gauss(0, 1)
            flu = rng.gauss(0, 1)
            rows.append(
                {
                    "student_id": f"S{i:02d}",
                    "group_id": f"S{i:02d}",
                    "cohort_key": "K|KTEA-3",
                    "irt_theta": phon,
                    "item_correct_rate": 0.5 + 0.1 * phon,
                    "items_attempted": 6.0,
                    "age_months": 66.0,
                    "is_wj4": 0.0,
                    "blending_correct_rate": 0.6,
                    "deletion_correct_rate": 0.5,
                    "sentence_repetition_correct_rate": 0.7,
                    "ac_onset_latency_sec_mean": max(0.05, 0.5 - 0.15 * flu),
                    "ac_fluency_hesitation_index_mean": max(0.05, 0.45 - 0.15 * flu),
                    "ac_articulation_rate_per_sec_mean": 3.5 + 0.5 * flu,
                    "ac_f0_stability_score_mean": 0.7 + 0.08 * flu,
                    "ac_prosodic_rhythm_regularity_mean": 0.75 + 0.05 * flu,
                    "ac_pause_ratio_mean": max(0.02, 0.25 - 0.08 * flu),
                    "ac_snr_estimate_db_mean": 22.0,
                    "target_score": 100.0 + 7.0 * phon + 7.5 * flu + rng.gauss(0, 1.5),
                }
            )
        rep = evaluate_baseline_vs_engineered(rows, n_splits=5)
        with tempfile.TemporaryDirectory() as tmp:
            paths = build_writeup_report(rep, tmp, dataset_label="Unit Test Dataset")
            data = json.loads(paths["json"].read_text(encoding="utf-8"))
            self.assertIn("ablation_summary", data)
            self.assertIn("feature_family_contributions", data)
            self.assertGreater(data["ablation_summary"]["delta_r2_over_baseline"], 0.1)


if __name__ == "__main__":
    unittest.main()
