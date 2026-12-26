#!/usr/bin/env python3
"""End-to-End CLI Runner for Wild Features Kit.

Supports two execution modes:
  1. ``--mode benchmark`` (default): synthesizes realistic 16 kHz child-speech
     WAV clips + literacy screening metadata, extracts acoustic/prosodic
     features in parallel, evaluates Tabular Baseline vs Audio-Only vs Full
     Multimodal Ensemble under strict student GroupKFold, generates and
     validates ``submission.csv``, and builds the MIT Phase 2 write-up report.
  2. ``--mode competition``: runs the exact same leakage-safe pipeline on
     downloaded DrivenData / K-12 AI Infrastructure competition CSVs and WAVs.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from wild_features_kit import (
    AcousticConfig,
    aggregate_clips_to_student,
    build_writeup_report,
    evaluate_baseline_vs_engineered,
    extract_directory_features,
    r2_score,
    rmse,
    validate_submission_csv,
    write_submission_csv,
)
from wild_features_kit.synthetic_benchmark import generate_synthetic_benchmark_dataset


def _load_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _merge_clip_features(
    manifest: List[Dict[str, Any]],
    acoustic_by_stem: Dict[str, Dict[str, float]],
) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    for rec in manifest:
        stem = Path(rec["wav_path"]).stem
        feats = acoustic_by_stem.get(stem, {})
        combined = dict(rec)
        combined.update(feats)
        merged.append(combined)
    return merged


def run_synthetic_benchmark(
    output_dir: Path,
    n_train: int = 90,
    n_test: int = 30,
    clips_per_student: int = 6,
    n_splits: int = 5,
    pure_python: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_manifest, train_meta, test_manifest, test_meta = (
        generate_synthetic_benchmark_dataset(
            output_dir=output_dir / "synthetic_data",
            n_train_students=n_train,
            n_test_students=n_test,
            clips_per_student=clips_per_student,
        )
    )
    t_gen = time.perf_counter()

    all_wavs = [m["wav_path"] for m in train_manifest] + [
        m["wav_path"] for m in test_manifest
    ]
    cfg = AcousticConfig(use_numpy=False if pure_python else None)
    acoustic_map = extract_directory_features(all_wavs, config=cfg)
    t_ext = time.perf_counter()

    train_clips = _merge_clip_features(train_manifest, acoustic_map)
    test_clips = _merge_clip_features(test_manifest, acoustic_map)

    train_students = aggregate_clips_to_student(train_clips, train_meta)
    test_students = aggregate_clips_to_student(test_clips, test_meta)

    eval_report = evaluate_baseline_vs_engineered(
        train_rows=train_students,
        test_rows=test_students,
        n_splits=n_splits,
    )
    t_cv = time.perf_counter()

    sub_path = write_submission_csv(
        output_path=output_dir / "submission.csv",
        student_ids=eval_report.test_student_ids,
        predictions=eval_report.test_predictions,
    )
    sub_check = validate_submission_csv(
        csv_path=sub_path,
        expected_ids=eval_report.test_student_ids,
    )

    # Check holdout test R^2 against hidden synthetic ground truth
    hidden_truth = [
        float(test_meta[sid]["ground_truth_hidden"])
        for sid in eval_report.test_student_ids
    ]
    holdout_r2 = round(r2_score(hidden_truth, eval_report.test_predictions), 6)
    holdout_rmse = round(rmse(hidden_truth, eval_report.test_predictions), 6)

    report_paths = build_writeup_report(
        report=eval_report,
        output_dir=output_dir / "reports",
        dataset_label=f"Synthetic Reach-Every-Reader Benchmark ({n_train} train / {n_test} test, {len(all_wavs)} WAV clips)",
    )

    summary = {
        "mode": "benchmark",
        "wav_clips_processed": len(all_wavs),
        "n_train_students": n_train,
        "n_test_students": n_test,
        "n_splits": n_splits,
        "tree_engine": eval_report.backend_tree_engine,
        "baseline_oof_metrics": eval_report.baseline.metrics,
        "audio_only_oof_metrics": eval_report.audio_only.metrics,
        "full_multimodal_oof_metrics": eval_report.full_multimodal.metrics,
        "delta_r2_over_baseline": eval_report.delta_r2_over_baseline,
        "delta_rmse_over_baseline": eval_report.delta_rmse_over_baseline,
        "holdout_test_r2": holdout_r2,
        "holdout_test_rmse": holdout_rmse,
        "top_5_residual_speech_features": eval_report.residual_correlations[:5],
        "top_5_permutation_features": eval_report.permutation_importance[:5],
        "submission_validation": sub_check,
        "artifacts": {
            "submission_csv": str(sub_path),
            "writeup_markdown": str(report_paths["markdown"]),
            "writeup_json": str(report_paths["json"]),
        },
        "timings_sec": {
            "wav_generation": round(t_gen - t0, 3),
            "acoustic_extraction": round(t_ext - t_gen, 3),
            "cv_and_explainability": round(t_cv - t_ext, 3),
            "total": round(time.perf_counter() - t0, 3),
        },
    }
    (output_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def run_competition_pipeline(
    data_dir: Path,
    output_dir: Path,
    n_splits: int = 5,
    id_col: str = "student_id",
    target_col: str = "target_score",
    sub_target_col: str = "predicted_reading_score",
    pure_python: bool = False,
) -> Dict[str, Any]:
    """Run pipeline on real competition CSV manifests and local WAV directory.

    Expected files inside ``data_dir``:
      - ``train_clips.csv`` (columns: clip_id, student_id, task, item_correct, wav_relpath[, item_order])
      - ``train_students.csv`` (columns: student_id, irt_theta, target_score[, age_months, grade, assessment_type, group_id])
      - ``test_clips.csv`` (columns: clip_id, student_id, task, item_correct, wav_relpath[, item_order])
      - ``test_students.csv`` (columns: student_id, irt_theta[, age_months, grade, assessment_type, group_id])
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    tr_clips_raw = _load_csv_rows(data_dir / "train_clips.csv")
    te_clips_raw = _load_csv_rows(data_dir / "test_clips.csv")
    tr_meta_rows = _load_csv_rows(data_dir / "train_students.csv")
    te_meta_rows = _load_csv_rows(data_dir / "test_students.csv")

    for rec in tr_clips_raw + te_clips_raw:
        rel = rec.get("wav_relpath") or rec.get("wav_path") or ""
        p = Path(rel)
        rec["wav_path"] = str(p if p.is_absolute() else (data_dir / p))

    all_wavs = sorted({r["wav_path"] for r in tr_clips_raw + te_clips_raw if Path(r["wav_path"]).is_file()})
    cfg = AcousticConfig(use_numpy=False if pure_python else None)
    acoustic_map = extract_directory_features(all_wavs, config=cfg)

    train_meta: Dict[str, Dict[str, Any]] = {}
    for r in tr_meta_rows:
        sid = str(r[id_col])
        entry = dict(r)
        entry["student_id"] = sid
        entry["target_score"] = float(r[target_col])
        train_meta[sid] = entry

    test_meta: Dict[str, Dict[str, Any]] = {}
    test_id_order: List[str] = []
    for r in te_meta_rows:
        sid = str(r[id_col])
        entry = dict(r)
        entry["student_id"] = sid
        test_meta[sid] = entry
        test_id_order.append(sid)

    train_students = aggregate_clips_to_student(
        _merge_clip_features(tr_clips_raw, acoustic_map), train_meta
    )
    test_students_unsorted = aggregate_clips_to_student(
        _merge_clip_features(te_clips_raw, acoustic_map), test_meta
    )
    by_sid = {r["student_id"]: r for r in test_students_unsorted}
    test_students = [by_sid[sid] for sid in test_id_order]

    eval_report = evaluate_baseline_vs_engineered(
        train_rows=train_students,
        test_rows=test_students,
        n_splits=n_splits,
    )
    sub_path = write_submission_csv(
        output_path=output_dir / "submission.csv",
        student_ids=eval_report.test_student_ids,
        predictions=eval_report.test_predictions,
        id_col=id_col,
        target_col=sub_target_col,
    )
    sub_check = validate_submission_csv(
        csv_path=sub_path,
        expected_ids=test_id_order,
        id_col=id_col,
        target_col=sub_target_col,
    )
    report_paths = build_writeup_report(
        report=eval_report,
        output_dir=output_dir / "reports",
        dataset_label="DrivenData / MIT Reach Every Reader Competition Dataset",
    )
    return {
        "mode": "competition",
        "wav_clips_processed": len(all_wavs),
        "baseline_oof_metrics": eval_report.baseline.metrics,
        "full_multimodal_oof_metrics": eval_report.full_multimodal.metrics,
        "delta_r2_over_baseline": eval_report.delta_r2_over_baseline,
        "submission_validation": sub_check,
        "artifacts": {
            "submission_csv": str(sub_path),
            "writeup_markdown": str(report_paths["markdown"]),
            "writeup_json": str(report_paths["json"]),
        },
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Wild Features Kit — Speech Literacy Modeling & Benchmark CLI"
    )
    parser.add_argument(
        "--mode",
        choices=("benchmark", "competition"),
        default="benchmark",
        help="Execution mode (default: benchmark)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("./competition_data"),
        help="Input dataset folder for competition mode",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./benchmark_outputs"),
        help="Directory for generated submission CSV and reports",
    )
    parser.add_argument("--n-train", type=int, default=90)
    parser.add_argument("--n-test", type=int, default=30)
    parser.add_argument("--clips-per-student", type=int, default=6)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument(
        "--pure-python",
        action="store_true",
        help="Force 100% stdlib pure-Python DSP backend (ignore NumPy)",
    )
    args = parser.parse_args(argv)

    if args.mode == "benchmark":
        summary = run_synthetic_benchmark(
            output_dir=args.output_dir,
            n_train=args.n_train,
            n_test=args.n_test,
            clips_per_student=args.clips_per_student,
            n_splits=args.n_splits,
            pure_python=args.pure_python,
        )
    else:
        summary = run_competition_pipeline(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            n_splits=args.n_splits,
            pure_python=args.pure_python,
        )

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
