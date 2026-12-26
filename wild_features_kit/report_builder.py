"""Explainable Feature Report Generator for MIT Gabrieli Lab Phase 2 Write-Up.

Produces both a structured JSON artifact and a publication-ready Markdown report
detailing ablation performance (R^2, RMSE, MAE, Pearson r, Spearman rho),
feature-family contributions, out-of-fold permutation importances, and residual
correlations proving which acoustic speech features add predictive value beyond
traditional binary correctness and IRT theta scores.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .trainer import EvaluationReport


FEATURE_FAMILY_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (
        "Onset Latency & Hesitation Pauses",
        ("onset_latency", "pause_", "hesitation", "long_pause"),
    ),
    (
        "Speech Rate & Prosodic Rhythm",
        ("syllable_", "articulation_", "rhythm", "envelope_peak", "speech_ratio"),
    ),
    (
        "Pitch (F0) Stability & Voicing",
        ("f0_",),
    ),
    (
        "Spectral Articulation & Voice Quality",
        ("spectral_", "zcr_", "rms_", "snr_", "clipping"),
    ),
    (
        "Task & Correctness Contrasts",
        ("task_", "contrast_", "correct_minus_incorrect", "ac_correct_", "ac_incorrect_"),
    ),
    (
        "Multimodal Fluency Interactions",
        ("inter_", "cohort_z_"),
    ),
    (
        "Traditional Screening Baseline",
        ("irt_theta", "item_correct", "items_attempted", "age_months", "is_wj4"),
    ),
)


def classify_feature_family(feature_name: str) -> str:
    lower = feature_name.lower()
    for family, tokens in FEATURE_FAMILY_RULES:
        if any(tok in lower for tok in tokens):
            return family
    return "Other Engineered Features"


def _summarize_families(
    perm_importance: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[float]] = defaultdict(list)
    for item in perm_importance:
        fam = classify_feature_family(str(item["feature"]))
        grouped[fam].append(float(item["mean_r2_drop"]))

    summary: List[Dict[str, Any]] = []
    for fam, vals in grouped.items():
        pos_sum = sum(max(0.0, v) for v in vals)
        summary.append(
            {
                "family": fam,
                "feature_count": len(vals),
                "total_positive_r2_drop": round(pos_sum, 6),
                "max_single_feature_r2_drop": round(max(vals) if vals else 0.0, 6),
            }
        )
    summary.sort(key=lambda d: d["total_positive_r2_drop"], reverse=True)
    return summary


def build_writeup_report(
    report: EvaluationReport,
    output_dir: str | Path,
    dataset_label: str = "Synthetic Reach-Every-Reader Benchmark",
    top_k: int = 15,
) -> Dict[str, Path]:
    """Generate Markdown and JSON explainability reports for Phase 2 write-up."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    family_summary = _summarize_families(report.permutation_importance)
    top_perm = report.permutation_importance[:top_k]
    top_resid = report.residual_correlations[:top_k]
    top_gain = [
        {"feature": f, "normalized_importance": v}
        for f, v in report.full_multimodal.gain_importance[:top_k]
    ]

    payload: Dict[str, Any] = {
        "dataset_label": dataset_label,
        "validation_protocol": {
            "splitter": "StrictGroupKFold (speaker/student-level, zero overlap)",
            "n_students": report.n_students,
            "n_splits": report.n_splits,
            "tree_engine": report.backend_tree_engine,
            "privacy_mode": "100% local audio processing (no external API uploads)",
        },
        "ablation_summary": {
            "baseline_tabular": {
                "metrics": report.baseline.metrics,
                "fold_r2": report.baseline.fold_r2,
                "blend_weights": report.baseline.blend_weights,
                "n_features": len(report.baseline.feature_names),
            },
            "audio_only": {
                "metrics": report.audio_only.metrics,
                "fold_r2": report.audio_only.fold_r2,
                "blend_weights": report.audio_only.blend_weights,
                "n_features": len(report.audio_only.feature_names),
            },
            "full_multimodal": {
                "metrics": report.full_multimodal.metrics,
                "fold_r2": report.full_multimodal.fold_r2,
                "blend_weights": report.full_multimodal.blend_weights,
                "n_features": len(report.full_multimodal.feature_names),
            },
            "delta_r2_over_baseline": report.delta_r2_over_baseline,
            "delta_rmse_over_baseline": report.delta_rmse_over_baseline,
        },
        "feature_family_contributions": family_summary,
        "top_permutation_importance": top_perm,
        "top_baseline_residual_correlations": top_resid,
        "top_model_gain_importance": top_gain,
    }

    json_path = out_dir / "feature_report.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    b_m = report.baseline.metrics
    a_m = report.audio_only.metrics
    f_m = report.full_multimodal.metrics

    lines: List[str] = [
        "# Explainable Acoustic & Prosodic Feature Report",
        "",
        f"**Dataset:** {dataset_label}  ",
        f"**Students Evaluated:** {report.n_students} | **Validation:** {report.n_splits}-Fold Strict Student-Grouped CV (`StrictGroupKFold`) | **Tree Engine:** `{report.backend_tree_engine}`",
        "",
        "## 1. Executive Ablation Summary (Signal Beyond Traditional Correctness)",
        "",
        "| Model Variant | Features | OOF $R^2$ (Primary) | RMSE | MAE | Pearson $r$ | Spearman $\\rho$ |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **Baseline (Screening Scores Only)** | {len(report.baseline.feature_names)} | `{b_m['r2']:.4f}` | `{b_m['rmse']:.4f}` | `{b_m['mae']:.4f}` | `{b_m['pearson_r']:.4f}` | `{b_m['spearman_r']:.4f}` |",
        f"| **Audio-Only (Acoustic & Prosodic)** | {len(report.audio_only.feature_names)} | `{a_m['r2']:.4f}` | `{a_m['rmse']:.4f}` | `{a_m['mae']:.4f}` | `{a_m['pearson_r']:.4f}` | `{a_m['spearman_r']:.4f}` |",
        f"| **Full Multimodal Engineered Ensemble** | {len(report.full_multimodal.feature_names)} | **`{f_m['r2']:.4f}`** | **`{f_m['rmse']:.4f}`** | **`{f_m['mae']:.4f}`** | **`{f_m['pearson_r']:.4f}`** | **`{f_m['spearman_r']:.4f}`** |",
        "",
        f"- **Incremental Predictive Gain ($\\Delta R^2$ over Screening Baseline):** **`{report.delta_r2_over_baseline:+.4f}`**",
        f"- **Error Reduction ($\\Delta \\text{{RMSE}}$ vs. Screening Baseline):** **`{report.delta_rmse_over_baseline:+.4f}`** points",
        f"- **Per-Fold $R^2$ (Full Multimodal):** `{report.full_multimodal.fold_r2}`",
        f"- **Ensemble Blend Weights (Full):** Ridge=`{report.full_multimodal.blend_weights['ridge']:.2f}`, GBT=`{report.full_multimodal.blend_weights['gbt']:.2f}`",
        "",
        "## 2. Which Acoustic Features Carry Signal Beyond Correctness? (Residual Analysis)",
        "",
        "Each speech feature below is correlated directly against the **out-of-fold residuals** of the traditional screening baseline ($y_{\\text{true}} - \\hat{y}_{\\text{baseline}}$). Strong correlations identify speech markers that predict end-of-year reading growth even among children with identical beginning-of-year correctness and IRT theta scores.",
        "",
        "| Rank | Feature | Domain Family | Pearson $r$ vs. Baseline Residual | Spearman $\\rho$ vs. Residual |",
        "|---:|---|---|---:|---:|",
    ]

    for idx, item in enumerate(top_resid, start=1):
        fam = classify_feature_family(item["feature"])
        lines.append(
            f"| {idx} | `{item['feature']}` | {fam} | `{item['pearson_r_with_baseline_residual']:+.4f}` | `{item['spearman_r_with_baseline_residual']:+.4f}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Out-of-Fold Permutation Importance (Top Features)",
            "",
            "| Rank | Feature | Domain Family | Mean OOF $\\Delta R^2$ Drop | Fold Std |",
            "|---:|---|---|---:|---:|",
        ]
    )
    for idx, item in enumerate(top_perm, start=1):
        fam = classify_feature_family(item["feature"])
        lines.append(
            f"| {idx} | `{item['feature']}` | {fam} | `{item['mean_r2_drop']:+.5f}` | `{item['std_r2_drop']:.5f}` |"
        )

    lines.extend(
        [
            "",
            "## 4. Feature-Family Contribution Summary",
            "",
            "| Acoustic / Feature Family | Features | Sum Positive OOF $\\Delta R^2$ | Peak Single Feature $\\Delta R^2$ |",
            "|---|---:|---:|---:|",
        ]
    )
    for fam in family_summary:
        lines.append(
            f"| {fam['family']} | {fam['feature_count']} | `{fam['total_positive_r2_drop']:.5f}` | `{fam['max_single_feature_r2_drop']:.5f}` |"
        )

    lines.extend(
        [
            "",
            "## 5. Scientific Rigor, Leakage Prevention & Child-Audio Privacy Checklist",
            "",
            "- **Strict Student-Level Grouping:** Zero speaker/student overlap between training and validation folds (`StrictGroupKFold`).",
            "- **Zero Preprocessing Leakage:** Missing-value medians, cohort z-score statistics (`grade x assessment_type`), and feature scalers are fit strictly inside each training fold.",
            "- **Nested Blend Weighting:** Out-of-fold ensemble weights are optimized with leave-one-fold-out nesting so no validation fold influences its own blend weight.",
            "- **Child Voice Privacy Compliance:** All WAV feature extraction runs 100% locally in Python; zero recordings are sent to external cloud APIs.",
            "",
        ]
    )

    md_path = out_dir / "MIT_WRITEUP_FEATURE_REPORT.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"markdown": md_path, "json": json_path}
