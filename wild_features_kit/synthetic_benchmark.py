"""Realistic Synthetic Child-Speech Audio & Literacy Screening Benchmark Generator.

Synthesizes 16 kHz 16-bit mono PCM WAV recordings mimicking early childhood
oral literacy screening tasks (Blending, Deletion, Sentence Repetition) paired
with standardized end-of-year reading scores (KTEA-3 / WJ-IV scale).

Two partially orthogonal latent traits govern the simulation:
  1. Phonological correctness (captured by traditional IRT theta & right/wrong).
  2. Oral fluency & automaticity (manifested acoustically in shorter onset
     latency, fewer internal hesitation pauses, steadier syllable rhythm, and
     higher child-voice F0 stability — even on items marked 'correct').

This validates that the acoustic pipeline extracts genuine predictive signal
directly from raw WAV waveforms beyond traditional screening scores.
"""

from __future__ import annotations

import math
import random
import struct
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover
    _np = None


TASKS: Tuple[str, ...] = ("blending", "deletion", "sentence_repetition")


def write_pcm16_wav(
    wav_path: Path,
    samples: List[float],
    sample_rate: int = 16000,
    n_channels: int = 1,
) -> None:
    """Write normalized [-1, 1] mono samples to an uncompressed 16-bit PCM WAV."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    clamped = [max(-1.0, min(1.0, s)) for s in samples]
    if n_channels == 1:
        ints = [int(round(s * 32767.0)) for s in clamped]
    else:
        ints = []
        for s in clamped:
            iv = int(round(s * 32767.0))
            for _ in range(n_channels):
                ints.append(iv)
    raw = struct.pack(f"<{len(ints)}h", *ints)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)


def synthesize_child_utterance(
    sample_rate: int,
    onset_latency_sec: float,
    syllable_durations: List[float],
    pause_durations: List[float],
    base_f0_hz: float,
    f0_jitter_ratio: float,
    speech_amp: float,
    noise_amp: float,
    rng: random.Random,
    trailing_sec: float = 0.14,
) -> List[float]:
    """Synthesize a physically realistic child-speech-like utterance waveform."""
    total_sec = (
        onset_latency_sec
        + sum(syllable_durations)
        + sum(pause_durations)
        + trailing_sec
    )
    n_total = max(1024, int(round(total_sec * sample_rate)))

    if _np is not None:
        np_rng = _np.random.default_rng(rng.randint(0, 2**31 - 1))
        buf = np_rng.normal(0.0, noise_amp, size=n_total)
        cursor = int(round(onset_latency_sec * sample_rate))
        two_pi = 2.0 * math.pi
        for s_idx, syl_dur in enumerate(syllable_durations):
            n_syl = max(160, int(round(syl_dur * sample_rate)))
            end = min(n_total, cursor + n_syl)
            actual_n = end - cursor
            if actual_n <= 0:
                break
            t = _np.arange(actual_n, dtype=_np.float64) / float(sample_rate)
            # Smooth raised-sine syllable amplitude envelope
            env = _np.sin(_np.pi * _np.linspace(0.0, 1.0, actual_n)) ** 1.25
            # Slight intonation arc + individual F0 instability
            f0_local = base_f0_hz * (1.0 + rng.uniform(-f0_jitter_ratio, f0_jitter_ratio))
            f0_curve = f0_local * (
                1.0
                + 0.04 * _np.sin(two_pi * 1.5 * t)
                + f0_jitter_ratio * 0.5 * _np.sin(two_pi * 9.0 * t)
            )
            phase = two_pi * _np.cumsum(f0_curve) / float(sample_rate)
            # Child voice harmonics (F0, 2*F0, 3*F0, 4*F0) + slight consonant burst
            voiced = (
                0.55 * _np.sin(phase)
                + 0.28 * _np.sin(2.0 * phase)
                + 0.12 * _np.sin(3.0 * phase)
                + 0.05 * _np.sin(4.0 * phase)
            )
            # Brief unvoiced onset frication (first 15% of syllable)
            fric_n = max(1, int(0.15 * actual_n))
            fric = _np.zeros(actual_n, dtype=_np.float64)
            fric[:fric_n] = np_rng.normal(0.0, 0.22, size=fric_n)
            buf[cursor:end] += speech_amp * env * (voiced + fric)
            cursor = end
            if s_idx < len(pause_durations):
                cursor += int(round(pause_durations[s_idx] * sample_rate))
        _np.clip(buf, -0.96, 0.96, out=buf)
        return [float(x) for x in buf]

    # Pure-Python fallback synthesizer
    buf_py = [rng.gauss(0.0, noise_amp) for _ in range(n_total)]
    cursor = int(round(onset_latency_sec * sample_rate))
    two_pi = 2.0 * math.pi
    for s_idx, syl_dur in enumerate(syllable_durations):
        n_syl = max(160, int(round(syl_dur * sample_rate)))
        end = min(n_total, cursor + n_syl)
        actual_n = end - cursor
        if actual_n <= 0:
            break
        f0_local = base_f0_hz * (1.0 + rng.uniform(-f0_jitter_ratio, f0_jitter_ratio))
        phase = 0.0
        fric_n = max(1, int(0.15 * actual_n))
        for k in range(actual_n):
            frac = k / float(max(actual_n - 1, 1))
            env = math.sin(math.pi * frac) ** 1.25
            t = k / float(sample_rate)
            f0_inst = f0_local * (
                1.0
                + 0.04 * math.sin(two_pi * 1.5 * t)
                + f0_jitter_ratio * 0.5 * math.sin(two_pi * 9.0 * t)
            )
            phase += two_pi * f0_inst / float(sample_rate)
            voiced = (
                0.55 * math.sin(phase)
                + 0.28 * math.sin(2.0 * phase)
                + 0.12 * math.sin(3.0 * phase)
                + 0.05 * math.sin(4.0 * phase)
            )
            fric = rng.gauss(0.0, 0.22) if k < fric_n else 0.0
            buf_py[cursor + k] += speech_amp * env * (voiced + fric)
        cursor = end
        if s_idx < len(pause_durations):
            cursor += int(round(pause_durations[s_idx] * sample_rate))
    return [max(-0.96, min(0.96, v)) for v in buf_py]


def generate_synthetic_benchmark_dataset(
    output_dir: str | Path,
    n_train_students: int = 90,
    n_test_students: int = 30,
    clips_per_student: int = 6,
    sample_rate: int = 16000,
    seed: int = 2026,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Generate train & test WAV clips + screening metadata on disk.

    Returns:
        (train_clip_manifest, train_student_meta, test_clip_manifest, test_student_meta)
    """
    out = Path(output_dir)
    audio_dir = out / "wav_clips"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    def _build_split(
        prefix: str,
        n_students: int,
        include_target: bool,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        manifest: List[Dict[str, Any]] = []
        meta: Dict[str, Dict[str, Any]] = {}

        for s_idx in range(n_students):
            sid = f"{prefix}_{s_idx + 1:04d}"
            assessment = "KTEA-3" if (s_idx % 2 == 0) else "WJ-IV"
            age_months = round(rng.uniform(58.0, 74.0), 1)
            # Two weakly correlated latent factors
            phon_skill = rng.gauss(0.0, 1.0)
            fluency_skill = 0.20 * phon_skill + math.sqrt(1.0 - 0.04) * rng.gauss(0.0, 1.0)
            irt_theta = round(phon_skill + rng.gauss(0.0, 0.25), 4)

            # End-of-year standardized reading score (mean ~100, std ~15)
            # Both phonological correctness AND oral speech fluency contribute!
            base_offset = 100.0 if assessment == "KTEA-3" else 101.5
            target_score = (
                base_offset
                + 8.2 * phon_skill
                + 7.6 * fluency_skill
                + 1.8 * (fluency_skill * max(0.0, phon_skill + 0.5))
                + 0.18 * (age_months - 66.0)
                + rng.gauss(0.0, 3.6)
            )
            target_score = round(max(55.0, min(145.0, target_score)), 4)

            meta_entry: Dict[str, Any] = {
                "student_id": sid,
                "group_id": sid,
                "grade": "K",
                "age_months": age_months,
                "assessment_type": assessment,
                "irt_theta": irt_theta,
            }
            if include_target:
                meta_entry["target_score"] = target_score
            else:
                meta_entry["ground_truth_hidden"] = target_score
            meta[sid] = meta_entry

            # Child-specific baseline voice parameters (independent noise & pitch)
            child_f0 = rng.uniform(245.0, 335.0)
            classroom_noise = rng.uniform(0.008, 0.024)
            voice_amp = rng.uniform(0.30, 0.48)

            for c_idx in range(clips_per_student):
                task = TASKS[c_idx % len(TASKS)]
                clip_id = f"{sid}_c{c_idx + 1:02d}_{task}"
                wav_path = audio_dir / f"{clip_id}.wav"

                # Item correctness depends mostly on phonological skill
                logit = 0.65 + 1.35 * phon_skill + (0.25 if task == "sentence_repetition" else -0.15)
                prob_correct = 1.0 / (1.0 + math.exp(-logit))
                item_correct = 1 if rng.random() < prob_correct else 0

                # Acoustic expression of fluency_skill (+ modest difficulty bump for deletion)
                task_load = 0.14 if task == "deletion" else (0.06 if task == "blending" else 0.0)
                dysfluency = max(0.0, 1.35 - 0.55 * fluency_skill + task_load + (0.18 if item_correct == 0 else 0.0))

                onset_lat = max(
                    0.08,
                    min(1.10, 0.16 + 0.24 * dysfluency + rng.gauss(0.0, 0.05)),
                )
                n_syl = 4 if task == "sentence_repetition" else 3
                syl_base = max(0.11, min(0.24, 0.13 + 0.032 * dysfluency))
                syl_jitter = 0.012 + 0.028 * max(0.0, dysfluency - 0.5)
                syllable_durs = [
                    max(0.09, syl_base + rng.gauss(0.0, syl_jitter))
                    for _ in range(n_syl)
                ]
                pause_durs: List[float] = []
                for _ in range(n_syl - 1):
                    if rng.random() < min(0.85, 0.15 + 0.30 * dysfluency):
                        p_dur = max(0.09, 0.10 + 0.15 * dysfluency + rng.uniform(0.0, 0.10))
                    else:
                        p_dur = rng.uniform(0.02, 0.055)
                    pause_durs.append(p_dur)

                f0_jit = max(0.01, min(0.18, 0.018 + 0.045 * dysfluency))
                samples = synthesize_child_utterance(
                    sample_rate=sample_rate,
                    onset_latency_sec=onset_lat,
                    syllable_durations=syllable_durs,
                    pause_durations=pause_durs,
                    base_f0_hz=child_f0,
                    f0_jitter_ratio=f0_jit,
                    speech_amp=voice_amp,
                    noise_amp=classroom_noise,
                    rng=rng,
                )
                write_pcm16_wav(wav_path, samples, sample_rate=sample_rate)

                manifest.append(
                    {
                        "clip_id": clip_id,
                        "student_id": sid,
                        "task": task,
                        "item_order": c_idx + 1,
                        "item_correct": item_correct,
                        "wav_path": str(wav_path),
                    }
                )
        return manifest, meta

    train_manifest, train_meta = _build_split("STU_TR", n_train_students, include_target=True)
    test_manifest, test_meta = _build_split("STU_TE", n_test_students, include_target=False)
    return train_manifest, train_meta, test_manifest, test_meta
