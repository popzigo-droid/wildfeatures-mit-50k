"""Reading Fluency & Tabular Feature Engineering with Strict No-Leakage Guarantees.

Combines per-clip acoustic/prosodic features with beginning-of-year literacy
screening metadata (item correctness, IRT theta scores, task type, age/grade
cohort, and assessment instrument) into student-level feature vectors.

All cohort normalizations and imputations are fit strictly on training folds
inside a speaker/student-grouped cross-validation splitter (StrictGroupKFold).
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


KEY_ACOUSTIC_SIGNALS: Tuple[str, ...] = (
    "onset_latency_sec",
    "pause_ratio",
    "pause_duration_max",
    "long_pause_count",
    "syllable_rate_per_sec",
    "articulation_rate_per_sec",
    "prosodic_rhythm_regularity",
    "f0_mean_hz",
    "f0_cv",
    "f0_stability_score",
    "spectral_centroid_mean_hz",
    "spectral_rolloff85_mean_hz",
    "spectral_flatness_mean",
    "zcr_mean",
    "rms_dynamic_range_db",
    "snr_estimate_db",
    "fluency_hesitation_index",
    "speech_ratio",
)

SUPPORTED_TASKS: Tuple[str, ...] = (
    "blending",
    "deletion",
    "sentence_repetition",
)

BASELINE_TABULAR_COLS: Tuple[str, ...] = (
    "irt_theta",
    "item_correct_rate",
    "items_attempted",
    "age_months",
    "is_wj4",
    "blending_correct_rate",
    "deletion_correct_rate",
    "sentence_repetition_correct_rate",
)


def _safe_float(value: Any, default: float = float("nan")) -> float:
    if value is None or value == "":
        return default
    try:
        v = float(value)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _mean_std_min_max(values: Sequence[float]) -> Tuple[float, float, float, float]:
    clean = [v for v in values if math.isfinite(v)]
    if not clean:
        return float("nan"), float("nan"), float("nan"), float("nan")
    n = len(clean)
    m = sum(clean) / n
    var = sum((x - m) * (x - m) for x in clean) / n if n > 1 else 0.0
    return m, math.sqrt(max(var, 0.0)), min(clean), max(clean)


def _median(values: Sequence[float]) -> float:
    clean = sorted(v for v in values if math.isfinite(v))
    if not clean:
        return 0.0
    n = len(clean)
    mid = n // 2
    if n % 2 == 1:
        return clean[mid]
    return 0.5 * (clean[mid - 1] + clean[mid])


def aggregate_clips_to_student(
    clip_records: Sequence[Dict[str, Any]],
    student_metadata: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Aggregate clip-level acoustic & item records into student-level rows.

    Each item in ``clip_records`` is expected to contain:
      - ``student_id`` (str): unique speaker/student identifier
      - ``task`` (str): e.g. 'blending', 'deletion', 'sentence_repetition'
      - ``item_correct`` (0/1 or float)
      - ``item_order`` (optional int): administration order for fatigue/trend features
      - acoustic feature keys from ``extract_wav_features``

    ``student_metadata`` (optional) maps ``student_id`` -> dict with keys such as
    ``irt_theta``, ``age_months``, ``grade``, ``assessment_type`` ('KTEA-3' or 'WJ-IV'),
    ``school_id``, and optional ``target_score``.
    """
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in clip_records:
        sid = str(rec["student_id"])
        grouped[sid].append(rec)

    meta_map = student_metadata or {}
    all_students = sorted(set(grouped.keys()) | set(meta_map.keys()))
    rows: List[Dict[str, Any]] = []

    for sid in all_students:
        clips = grouped.get(sid, [])
        clips_sorted = sorted(
            clips,
            key=lambda r: (
                int(r.get("item_order", 0)),
                str(r.get("clip_id", "")),
            ),
        )
        meta = meta_map.get(sid, {})

        correct_vals = [
            _safe_float(c.get("item_correct"))
            for c in clips_sorted
            if math.isfinite(_safe_float(c.get("item_correct")))
        ]
        correct_rate = sum(correct_vals) / len(correct_vals) if correct_vals else float("nan")

        assessment = str(meta.get("assessment_type", "KTEA-3")).upper()
        row: Dict[str, Any] = {
            "student_id": sid,
            "group_id": str(meta.get("group_id", meta.get("student_id", sid))),
            "cohort_key": f"{meta.get('grade', 'K')}|{assessment}",
            "assessment_type": assessment,
            "is_wj4": 1.0 if "WJ" in assessment else 0.0,
            "age_months": _safe_float(meta.get("age_months", 66.0)),
            "irt_theta": _safe_float(meta.get("irt_theta")),
            "item_correct_rate": correct_rate,
            "items_attempted": float(len(clips_sorted)),
            "missing_audio_flag": 1.0 if len(clips_sorted) == 0 else 0.0,
        }
        if "target_score" in meta and meta["target_score"] is not None:
            row["target_score"] = _safe_float(meta["target_score"])

        # Global acoustic aggregations across all clips of this student
        for feat in KEY_ACOUSTIC_SIGNALS:
            vals = [_safe_float(c.get(feat)) for c in clips_sorted]
            m, s, mn, mx = _mean_std_min_max(vals)
            row[f"ac_{feat}_mean"] = m
            row[f"ac_{feat}_std"] = s
            row[f"ac_{feat}_max"] = mx
            if feat in ("onset_latency_sec", "fluency_hesitation_index", "snr_estimate_db"):
                row[f"ac_{feat}_min"] = mn

        # Fatigue / adaptation slope (2nd half minus 1st half of screening session)
        if len(clips_sorted) >= 4:
            half = len(clips_sorted) // 2
            first_half = clips_sorted[:half]
            second_half = clips_sorted[half:]
            for feat in ("onset_latency_sec", "fluency_hesitation_index", "articulation_rate_per_sec"):
                m1, _, _, _ = _mean_std_min_max([_safe_float(c.get(feat)) for c in first_half])
                m2, _, _, _ = _mean_std_min_max([_safe_float(c.get(feat)) for c in second_half])
                row[f"ac_{feat}_session_drift"] = (
                    m2 - m1 if (math.isfinite(m1) and math.isfinite(m2)) else float("nan")
                )
        else:
            for feat in ("onset_latency_sec", "fluency_hesitation_index", "articulation_rate_per_sec"):
                row[f"ac_{feat}_session_drift"] = float("nan")

        # Crucial scientific signal for MIT Gabrieli Lab:
        # Speech fluency & hesitation specifically ON CORRECT answers vs INCORRECT answers!
        correct_clips = [c for c in clips_sorted if _safe_float(c.get("item_correct"), -1.0) >= 0.5]
        incorrect_clips = [c for c in clips_sorted if 0.0 <= _safe_float(c.get("item_correct"), -1.0) < 0.5]
        for feat in ("onset_latency_sec", "fluency_hesitation_index", "pause_ratio", "articulation_rate_per_sec", "f0_stability_score"):
            mc, _, _, _ = _mean_std_min_max([_safe_float(c.get(feat)) for c in correct_clips])
            mi, _, _, _ = _mean_std_min_max([_safe_float(c.get(feat)) for c in incorrect_clips])
            row[f"ac_correct_{feat}_mean"] = mc
            row[f"ac_incorrect_{feat}_mean"] = mi
            row[f"ac_correct_minus_incorrect_{feat}"] = (
                mc - mi if (math.isfinite(mc) and math.isfinite(mi)) else float("nan")
            )

        # Task-specific aggregations (Blending, Deletion, Sentence Repetition)
        for task in SUPPORTED_TASKS:
            t_clips = [c for c in clips_sorted if str(c.get("task", "")).lower() == task]
            t_corr = [
                _safe_float(c.get("item_correct"))
                for c in t_clips
                if math.isfinite(_safe_float(c.get("item_correct")))
            ]
            row[f"{task}_correct_rate"] = (
                sum(t_corr) / len(t_corr) if t_corr else float("nan")
            )
            for feat in ("onset_latency_sec", "fluency_hesitation_index", "pause_ratio", "articulation_rate_per_sec", "prosodic_rhythm_regularity"):
                tm, _, _, _ = _mean_std_min_max([_safe_float(c.get(feat)) for c in t_clips])
                row[f"task_{task}_{feat}_mean"] = tm

        # Cross-task contrast features (phonological manipulation vs repetition fluency)
        b_hes = row.get("task_blending_fluency_hesitation_index_mean", float("nan"))
        d_hes = row.get("task_deletion_fluency_hesitation_index_mean", float("nan"))
        s_hes = row.get("task_sentence_repetition_fluency_hesitation_index_mean", float("nan"))
        row["contrast_deletion_minus_blending_hesitation"] = (
            d_hes - b_hes if (math.isfinite(d_hes) and math.isfinite(b_hes)) else float("nan")
        )
        row["contrast_deletion_minus_sentrep_hesitation"] = (
            d_hes - s_hes if (math.isfinite(d_hes) and math.isfinite(s_hes)) else float("nan")
        )

        rows.append(row)

    return rows


class StrictGroupKFold:
    """Deterministic speaker/student GroupKFold with zero group overlap.

    Optionally balances folds by target value quantiles when ``y`` is provided
    (stratified group assignment via greedy bin-balanced allocation).
    """

    def __init__(self, n_splits: int = 5):
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2")
        self.n_splits = n_splits

    def split(
        self,
        groups: Sequence[Any],
        y: Optional[Sequence[float]] = None,
    ) -> List[Tuple[List[int], List[int]]]:
        n = len(groups)
        group_to_indices: Dict[str, List[int]] = defaultdict(list)
        for idx, g in enumerate(groups):
            group_to_indices[str(g)].append(idx)

        unique_groups = sorted(group_to_indices.keys())
        if len(unique_groups) < self.n_splits:
            raise ValueError(
                f"Cannot create {self.n_splits} folds with only {len(unique_groups)} unique groups."
            )

        if y is not None:
            # Sort groups by their mean target descending so serpentine allocation
            # balances target distributions across folds deterministically.
            group_order = sorted(
                unique_groups,
                key=lambda g: (
                    sum(float(y[i]) for i in group_to_indices[g]) / len(group_to_indices[g]),
                    g,
                ),
                reverse=True,
            )
        else:
            group_order = sorted(
                unique_groups,
                key=lambda g: (-len(group_to_indices[g]), g),
            )

        fold_indices: List[List[int]] = [[] for _ in range(self.n_splits)]
        fold_sizes = [0] * self.n_splits

        if y is not None:
            # Serpentine assignment across sorted target groups
            for rank, g in enumerate(group_order):
                cycle = rank // self.n_splits
                pos = rank % self.n_splits
                fold_id = pos if (cycle % 2 == 0) else (self.n_splits - 1 - pos)
                fold_indices[fold_id].extend(group_to_indices[g])
                fold_sizes[fold_id] += len(group_to_indices[g])
        else:
            for g in group_order:
                fold_id = min(range(self.n_splits), key=lambda f: (fold_sizes[f], f))
                fold_indices[fold_id].extend(group_to_indices[g])
                fold_sizes[fold_id] += len(group_to_indices[g])

        splits: List[Tuple[List[int], List[int]]] = []
        all_idx_set = set(range(n))
        for f in range(self.n_splits):
            val_idx = sorted(fold_indices[f])
            val_set = set(val_idx)
            train_idx = sorted(all_idx_set - val_set)
            # Hard invariant: strictly disjoint groups
            train_groups = {str(groups[i]) for i in train_idx}
            val_groups = {str(groups[i]) for i in val_idx}
            assert train_groups.isdisjoint(val_groups), "Group leakage detected!"
            splits.append((train_idx, val_idx))
        return splits


@dataclass
class LeakageSafeFeatureEngineer:
    """Fold-safe tabular + acoustic feature transformer (fit on train only).

    Supports three feature modes for principled ablation studies:
      - ``baseline``: traditional screening metadata & correctness only
      - ``audio_only``: acoustic & prosodic speech features only
      - ``full``: screening + acoustic + cohort z-scores + domain interactions
    """

    mode: str = "full"
    feature_names_: List[str] = field(default_factory=list)
    medians_: Dict[str, float] = field(default_factory=dict)
    global_mean_: Dict[str, float] = field(default_factory=dict)
    global_std_: Dict[str, float] = field(default_factory=dict)
    cohort_stats_: Dict[str, Dict[str, Tuple[float, float]]] = field(default_factory=dict)
    _is_fit: bool = False

    COHORT_NORM_COLS: Tuple[str, ...] = (
        "irt_theta",
        "ac_onset_latency_sec_mean",
        "ac_fluency_hesitation_index_mean",
        "ac_articulation_rate_per_sec_mean",
        "ac_f0_stability_score_mean",
        "ac_prosodic_rhythm_regularity_mean",
    )

    def _select_raw_columns(self, rows: Sequence[Dict[str, Any]]) -> List[str]:
        if not rows:
            return []
        non_feature_keys = {"student_id", "group_id", "cohort_key", "assessment_type", "target_score"}
        all_keys = sorted(
            k for k in rows[0].keys() if k not in non_feature_keys
        )
        if self.mode == "baseline":
            return [c for c in BASELINE_TABULAR_COLS if c in all_keys]
        if self.mode == "audio_only":
            return [
                c
                for c in all_keys
                if c.startswith("ac_")
                or c.startswith("task_")
                or c.startswith("contrast_")
                or c == "missing_audio_flag"
            ]
        if self.mode == "full":
            return all_keys
        raise ValueError(f"Unsupported feature mode: {self.mode}")

    def _derive_interactions(self, row: Dict[str, float]) -> Dict[str, float]:
        """Compute domain-grounded speech-fluency x screening interactions."""
        out: Dict[str, float] = {}
        if self.mode == "baseline":
            theta = row.get("irt_theta", 0.0)
            corr = row.get("item_correct_rate", 0.5)
            age = row.get("age_months", 66.0)
            out["inter_theta_x_correct"] = theta * corr
            out["inter_theta_per_age"] = theta / max(age / 60.0, 0.5)
            return out

        lat = row.get("ac_onset_latency_sec_mean", 0.5)
        hes = row.get("ac_fluency_hesitation_index_mean", 0.5)
        art = row.get("ac_articulation_rate_per_sec_mean", 3.0)
        rhythm = row.get("ac_prosodic_rhythm_regularity_mean", 0.5)
        f0_stab = row.get("ac_f0_stability_score_mean", 0.5)
        snr = row.get("ac_snr_estimate_db_mean", 15.0)
        pause = row.get("ac_pause_ratio_mean", 0.15)
        corr_hes = row.get("ac_correct_fluency_hesitation_index_mean", hes)

        fluency_score = (art * rhythm) / (1.0 + lat + pause)
        out["inter_composite_fluency_score"] = fluency_score
        out["inter_snr_weighted_f0_stability"] = f0_stab * min(1.0, max(0.1, snr / 25.0))
        out["inter_automaticity_index"] = art / (0.25 + lat + corr_hes)

        if self.mode == "full":
            theta = row.get("irt_theta", 0.0)
            corr = row.get("item_correct_rate", 0.5)
            age = row.get("age_months", 66.0)
            out["inter_theta_x_correct"] = theta * corr
            out["inter_theta_per_age"] = theta / max(age / 60.0, 0.5)
            out["inter_correctness_x_fluency"] = corr * fluency_score
            out["inter_theta_minus_hesitation"] = theta - 1.5 * hes
            out["inter_correct_automaticity"] = corr / (0.25 + corr_hes)
            out["inter_fluency_per_age"] = fluency_score / max(age / 60.0, 0.5)

        return out

    def fit(self, train_rows: Sequence[Dict[str, Any]]) -> "LeakageSafeFeatureEngineer":
        """Fit imputers and cohort/global scaling statistics strictly on train_rows."""
        raw_cols = self._select_raw_columns(train_rows)
        self.medians_ = {}
        for col in raw_cols:
            vals = [_safe_float(r.get(col)) for r in train_rows]
            self.medians_[col] = _median(vals)

        # Compute cohort-specific mean/std strictly on training data
        self.cohort_stats_ = {}
        norm_cols = [c for c in self.COHORT_NORM_COLS if c in raw_cols]
        cohorts: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in train_rows:
            cohorts[str(r.get("cohort_key", "default"))].append(r)

        for col in norm_cols:
            all_vals = [
                _safe_float(r.get(col), self.medians_[col]) for r in train_rows
            ]
            gm, gs, _, _ = _mean_std_min_max(all_vals)
            self.cohort_stats_[col] = {"__global__": (gm, gs if gs > 1e-6 else 1.0)}
            for ck, c_rows in cohorts.items():
                if len(c_rows) >= 5:
                    c_vals = [_safe_float(r.get(col), self.medians_[col]) for r in c_rows]
                    cm, cs, _, _ = _mean_std_min_max(c_vals)
                    self.cohort_stats_[col][ck] = (cm, cs if cs > 1e-6 else 1.0)

        # Build engineered dicts on train to compute final standardization stats
        eng_rows = [self._row_to_engineered_dict(r, raw_cols) for r in train_rows]
        self.feature_names_ = sorted(eng_rows[0].keys()) if eng_rows else []
        self.global_mean_ = {}
        self.global_std_ = {}
        for fname in self.feature_names_:
            vals = [er[fname] for er in eng_rows]
            m, s, _, _ = _mean_std_min_max(vals)
            self.global_mean_[fname] = m if math.isfinite(m) else 0.0
            self.global_std_[fname] = s if (math.isfinite(s) and s > 1e-6) else 1.0

        self._raw_cols_ = raw_cols
        self._is_fit = True
        return self

    def _row_to_engineered_dict(
        self,
        row: Dict[str, Any],
        raw_cols: Sequence[str],
    ) -> Dict[str, float]:
        filled: Dict[str, float] = {}
        for col in raw_cols:
            v = _safe_float(row.get(col))
            filled[col] = v if math.isfinite(v) else self.medians_[col]

        # Cohort-normalized z-scores (strictly using training-fold cohort stats)
        ck = str(row.get("cohort_key", "default"))
        for col, stats_by_cohort in self.cohort_stats_.items():
            mean_c, std_c = stats_by_cohort.get(ck, stats_by_cohort["__global__"])
            filled[f"cohort_z_{col}"] = (filled[col] - mean_c) / std_c

        interactions = self._derive_interactions(filled)
        filled.update(interactions)
        return filled

    def transform(
        self,
        rows: Sequence[Dict[str, Any]],
        standardize: bool = True,
    ) -> List[List[float]]:
        """Transform rows into feature matrix using only training-fold parameters."""
        if not self._is_fit:
            raise RuntimeError("LeakageSafeFeatureEngineer must be fit before transform().")

        matrix: List[List[float]] = []
        for r in rows:
            er = self._row_to_engineered_dict(r, self._raw_cols_)
            if standardize:
                vec = [
                    (er[f] - self.global_mean_[f]) / self.global_std_[f]
                    for f in self.feature_names_
                ]
            else:
                vec = [er[f] for f in self.feature_names_]
            matrix.append(vec)
        return matrix

    def fit_transform(
        self,
        train_rows: Sequence[Dict[str, Any]],
        standardize: bool = True,
    ) -> List[List[float]]:
        self.fit(train_rows)
        return self.transform(train_rows, standardize=standardize)
