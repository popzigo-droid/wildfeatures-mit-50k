"""Acoustic & Prosodic Speech Feature Extractor for Early Childhood Literacy.

Extracts interpretable, scientifically grounded acoustic and prosodic features
directly from PCM WAV files using a zero-dependency Python stdlib core (wave,
struct, math) with optional NumPy acceleration. Both backends produce
numerically consistent outputs on identical inputs.

Privacy guarantee: 100% local processing. Audio files are never transmitted to
external services or third-party APIs.
"""

from __future__ import annotations

import cmath
import math
import os
import struct
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover
    _np = None


ACOUSTIC_FEATURE_NAMES: Tuple[str, ...] = (
    "duration_sec",
    "active_speech_sec",
    "speech_span_sec",
    "speech_ratio",
    "onset_latency_sec",
    "trailing_silence_sec",
    "rms_mean",
    "rms_std",
    "rms_max",
    "rms_p90",
    "rms_dynamic_range_db",
    "pause_ratio",
    "pause_count",
    "long_pause_count",
    "pause_duration_mean",
    "pause_duration_max",
    "pause_duration_std",
    "syllable_nuclei_count",
    "syllable_rate_per_sec",
    "articulation_rate_per_sec",
    "envelope_peak_cv",
    "prosodic_rhythm_regularity",
    "zcr_mean",
    "zcr_std",
    "spectral_centroid_mean_hz",
    "spectral_centroid_std_hz",
    "spectral_rolloff85_mean_hz",
    "spectral_flatness_mean",
    "f0_mean_hz",
    "f0_std_hz",
    "f0_cv",
    "f0_voiced_ratio",
    "f0_stability_score",
    "snr_estimate_db",
    "fluency_hesitation_index",
    "clipping_ratio",
)


@dataclass(frozen=True)
class AcousticConfig:
    """Configuration for framing, VAD, pitch (child-voice range), and pauses."""

    frame_size: int = 512
    hop_size: int = 256
    f0_min_hz: float = 140.0
    f0_max_hz: float = 520.0
    f0_corr_threshold: float = 0.45
    min_pause_sec: float = 0.08
    long_pause_sec: float = 0.25
    min_syllable_gap_sec: float = 0.11
    min_onset_frames: int = 3
    clip_threshold: float = 0.98
    use_numpy: Optional[bool] = None  # None -> auto-detect numpy


def _should_use_numpy(config: AcousticConfig) -> bool:
    if config.use_numpy is False:
        return False
    if config.use_numpy is True:
        if _np is None:
            raise RuntimeError("NumPy was explicitly requested but is not installed.")
        return True
    return _np is not None


def read_wav_mono(path: str | Path) -> Tuple[List[float], int]:
    """Read an uncompressed PCM WAV file and return mono samples in [-1.0, 1.0].

    Supports 8-bit unsigned, 16-bit signed, 24-bit signed, and 32-bit signed PCM,
    automatically downmixing multi-channel recordings to mono and removing DC bias.
    """
    wav_path = Path(path)
    if not wav_path.is_file():
        raise FileNotFoundError(f"WAV file not found: {wav_path}")

    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        comptype = wf.getcomptype()
        if comptype != "NONE":
            raise ValueError(f"Unsupported compressed WAV type: {comptype}")
        if sample_rate <= 0:
            raise ValueError(f"Invalid WAV sample rate: {sample_rate}")
        raw = wf.readframes(n_frames)

    if n_frames == 0 or not raw:
        return [], sample_rate

    total_samples = n_frames * n_channels
    if sampwidth == 1:
        # 8-bit PCM is unsigned [0, 255]
        ints = struct.unpack(f"<{total_samples}B", raw)
        scale = 128.0
        floats = [(v - 128.0) / scale for v in ints]
    elif sampwidth == 2:
        ints = struct.unpack(f"<{total_samples}h", raw)
        scale = 32768.0
        floats = [v / scale for v in ints]
    elif sampwidth == 3:
        # 24-bit little-endian signed PCM
        floats = []
        scale = 8388608.0
        mv = memoryview(raw)
        for i in range(0, len(raw), 3):
            b0, b1, b2 = mv[i], mv[i + 1], mv[i + 2]
            val = b0 | (b1 << 8) | (b2 << 16)
            if val & 0x800000:
                val -= 0x1000000
            floats.append(val / scale)
    elif sampwidth == 4:
        ints = struct.unpack(f"<{total_samples}i", raw)
        scale = 2147483648.0
        floats = [v / scale for v in ints]
    else:
        raise ValueError(f"Unsupported PCM sample width: {sampwidth} bytes")

    if n_channels == 1:
        mono = floats
    else:
        inv_ch = 1.0 / n_channels
        mono = [
            sum(floats[i : i + n_channels]) * inv_ch
            for i in range(0, total_samples, n_channels)
        ]

    # Remove DC offset
    if mono:
        mean_val = sum(mono) / len(mono)
        if abs(mean_val) > 1e-9:
            mono = [x - mean_val for x in mono]

    return mono, sample_rate


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile matching numpy.percentile on sorted input."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = (n - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / n
    if n == 1:
        return m, 0.0
    var = sum((v - m) * (v - m) for v in vals) / n
    return m, math.sqrt(max(var, 0.0))


def _hann_window(n: int) -> List[float]:
    if n <= 1:
        return [1.0] * n
    factor = 2.0 * math.pi / (n - 1)
    return [0.5 * (1.0 - math.cos(factor * i)) for i in range(n)]


def _fft_radix2_pure(signal: Sequence[float]) -> List[complex]:
    """Iterative Cooley-Tukey radix-2 FFT in pure Python (O(N log N))."""
    n = len(signal)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FFT length must be a power of 2, got {n}")
    bits = n.bit_length() - 1
    a: List[complex] = [0j] * n
    for i in range(n):
        # Bit-reversal permutation
        rev = 0
        x = i
        for _ in range(bits):
            rev = (rev << 1) | (x & 1)
            x >>= 1
        a[rev] = complex(signal[i], 0.0)

    size = 2
    while size <= n:
        half = size // 2
        angle = -2.0 * math.pi / size
        w_step = complex(math.cos(angle), math.sin(angle))
        for start in range(0, n, size):
            w = 1.0 + 0j
            for j in range(half):
                u = a[start + j]
                t = w * a[start + j + half]
                a[start + j] = u + t
                a[start + j + half] = u - t
                w *= w_step
        size <<= 1
    return a


def _frame_spectral_features_pure(
    frame: Sequence[float],
    window: Sequence[float],
    sample_rate: int,
) -> Tuple[float, float, float]:
    """Compute (spectral_centroid_hz, spectral_rolloff85_hz, spectral_flatness)."""
    n = len(frame)
    windowed = [frame[i] * window[i] for i in range(n)]
    spec = _fft_radix2_pure(windowed)
    half = n // 2 + 1
    mags = [abs(spec[k]) for k in range(half)]
    mag_sum = sum(mags)
    if mag_sum <= 1e-12:
        return 0.0, 0.0, 0.0

    freq_step = sample_rate / float(n)
    centroid = sum((k * freq_step) * mags[k] for k in range(half)) / mag_sum

    powers = [m * m for m in mags]
    total_power = sum(powers)
    rolloff_target = 0.85 * total_power
    cum_power = 0.0
    rolloff_hz = (half - 1) * freq_step
    for k, p in enumerate(powers):
        cum_power += p
        if cum_power >= rolloff_target:
            rolloff_hz = k * freq_step
            break

    eps = 1e-12
    log_mean = sum(math.log(m + eps) for m in mags) / half
    arith_mean = (mag_sum / half) + eps
    flatness = min(1.0, max(0.0, math.exp(log_mean) / arith_mean))
    return centroid, rolloff_hz, flatness


def _frame_f0_autocorr_pure(
    frame: Sequence[float],
    sample_rate: int,
    f0_min_hz: float,
    f0_max_hz: float,
    corr_threshold: float,
) -> Optional[float]:
    """Normalized autocorrelation F0 detector tuned for children's voices."""
    n = len(frame)
    lag_min = max(2, int(sample_rate / f0_max_hz))
    lag_max = min(n // 2, int(sample_rate / f0_min_hz))
    if lag_max <= lag_min:
        return None

    # Remove frame mean
    mean_v = sum(frame) / n
    centered = [x - mean_v for x in frame]
    energy = sum(x * x for x in centered)
    if energy <= 1e-10:
        return None

    best_lag = -1
    best_corr = -1.0
    corrs: Dict[int, float] = {}

    for lag in range(lag_min, lag_max + 1):
        length = n - lag
        num = 0.0
        e1 = 0.0
        e2 = 0.0
        for i in range(length):
            a = centered[i]
            b = centered[i + lag]
            num += a * b
            e1 += a * a
            e2 += b * b
        denom = math.sqrt(e1 * e2)
        c = num / denom if denom > 1e-12 else 0.0
        corrs[lag] = c
        if c > best_corr:
            best_corr = c
            best_lag = lag

    if best_corr < corr_threshold or best_lag <= 0:
        return None

    # Parabolic interpolation around best_lag for sub-sample precision
    refined_lag = float(best_lag)
    if (best_lag - 1) in corrs and (best_lag + 1) in corrs:
        y0 = corrs[best_lag - 1]
        y1 = corrs[best_lag]
        y2 = corrs[best_lag + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            shift = 0.5 * (y0 - y2) / denom
            if abs(shift) <= 0.5:
                refined_lag += shift

    if refined_lag <= 0.0:
        return None
    f0 = sample_rate / refined_lag
    if f0_min_hz <= f0 <= f0_max_hz:
        return f0
    return None


def _compute_frame_metrics_numpy(
    samples: Sequence[float],
    sample_rate: int,
    config: AcousticConfig,
) -> Tuple[List[float], List[float], List[float], List[float], List[float], List[Optional[float]]]:
    """Vectorized NumPy implementation matching the pure-Python core."""
    assert _np is not None
    arr = _np.asarray(samples, dtype=_np.float64)
    n_samples = arr.shape[0]
    fs = config.frame_size
    hop = config.hop_size

    if n_samples < fs:
        padded = _np.zeros(fs, dtype=_np.float64)
        padded[:n_samples] = arr
        frames = padded[_np.newaxis, :]
    else:
        n_frames = 1 + (n_samples - fs) // hop
        starts = _np.arange(n_frames) * hop
        idx = starts[:, _np.newaxis] + _np.arange(fs)[_np.newaxis, :]
        frames = arr[idx]

    # RMS per frame
    rms_arr = _np.sqrt(_np.mean(frames * frames, axis=1))

    # Zero-crossing rate per frame
    signs = frames >= 0.0
    zcr_arr = _np.mean(signs[:, 1:] != signs[:, :-1], axis=1)

    # Spectral features via rfft with identical Hann window
    window = _np.asarray(_hann_window(fs), dtype=_np.float64)
    windowed = frames * window[_np.newaxis, :]
    spec = _np.fft.rfft(windowed, axis=1)
    mags = _np.abs(spec)
    mag_sum = _np.sum(mags, axis=1)
    freqs = _np.arange(mags.shape[1], dtype=_np.float64) * (sample_rate / float(fs))

    safe_mag_sum = _np.where(mag_sum > 1e-12, mag_sum, 1.0)
    centroids = _np.where(
        mag_sum > 1e-12,
        _np.sum(mags * freqs[_np.newaxis, :], axis=1) / safe_mag_sum,
        0.0,
    )

    powers = mags * mags
    total_power = _np.sum(powers, axis=1)
    cum_power = _np.cumsum(powers, axis=1)
    targets = 0.85 * total_power[:, _np.newaxis]
    reached = cum_power >= targets
    rolloff_idx = _np.argmax(reached, axis=1)
    rolloffs = _np.where(mag_sum > 1e-12, freqs[rolloff_idx], 0.0)

    eps = 1e-12
    log_mean = _np.mean(_np.log(mags + eps), axis=1)
    arith_mean = _np.mean(mags, axis=1) + eps
    flatness = _np.where(
        mag_sum > 1e-12,
        _np.clip(_np.exp(log_mean) / arith_mean, 0.0, 1.0),
        0.0,
    )

    # F0 autocorrelation per frame (vectorized over lags)
    lag_min = max(2, int(sample_rate / config.f0_max_hz))
    lag_max = min(fs // 2, int(sample_rate / config.f0_min_hz))
    f0_list: List[Optional[float]] = []

    if lag_max <= lag_min:
        f0_list = [None] * frames.shape[0]
    else:
        centered = frames - _np.mean(frames, axis=1, keepdims=True)
        energies = _np.sum(centered * centered, axis=1)
        n_lags = lag_max - lag_min + 1
        corr_mat = _np.zeros((frames.shape[0], n_lags), dtype=_np.float64)
        for idx_l, lag in enumerate(range(lag_min, lag_max + 1)):
            a = centered[:, : fs - lag]
            b = centered[:, lag:]
            num = _np.sum(a * b, axis=1)
            denom = _np.sqrt(_np.sum(a * a, axis=1) * _np.sum(b * b, axis=1))
            corr_mat[:, idx_l] = _np.where(denom > 1e-12, num / _np.where(denom > 1e-12, denom, 1.0), 0.0)

        best_idx = _np.argmax(corr_mat, axis=1)
        best_vals = corr_mat[_np.arange(frames.shape[0]), best_idx]
        for fi in range(frames.shape[0]):
            if energies[fi] <= 1e-10 or best_vals[fi] < config.f0_corr_threshold:
                f0_list.append(None)
                continue
            li = int(best_idx[fi])
            lag = lag_min + li
            refined = float(lag)
            if 0 < li < n_lags - 1:
                y0 = float(corr_mat[fi, li - 1])
                y1 = float(corr_mat[fi, li])
                y2 = float(corr_mat[fi, li + 1])
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-12:
                    shift = 0.5 * (y0 - y2) / denom
                    if abs(shift) <= 0.5:
                        refined += shift
            f0 = sample_rate / refined if refined > 0 else 0.0
            if config.f0_min_hz <= f0 <= config.f0_max_hz:
                f0_list.append(float(f0))
            else:
                f0_list.append(None)

    return (
        [float(x) for x in rms_arr],
        [float(x) for x in zcr_arr],
        [float(x) for x in centroids],
        [float(x) for x in rolloffs],
        [float(x) for x in flatness],
        f0_list,
    )


def _compute_frame_metrics_pure(
    samples: Sequence[float],
    sample_rate: int,
    config: AcousticConfig,
) -> Tuple[List[float], List[float], List[float], List[float], List[float], List[Optional[float]]]:
    """Pure-Python stdlib implementation with O(N log N) Cooley-Tukey FFT."""
    n_samples = len(samples)
    fs = config.frame_size
    hop = config.hop_size
    window = _hann_window(fs)

    if n_samples < fs:
        frames: List[List[float]] = [list(samples) + [0.0] * (fs - n_samples)]
    else:
        n_frames = 1 + (n_samples - fs) // hop
        frames = [list(samples[i * hop : i * hop + fs]) for i in range(n_frames)]

    rms_list: List[float] = []
    zcr_list: List[float] = []
    centroids: List[float] = []
    rolloffs: List[float] = []
    flatnesses: List[float] = []
    f0_list: List[Optional[float]] = []

    inv_fs = 1.0 / fs
    inv_zcr = 1.0 / max(fs - 1, 1)

    for frame in frames:
        rms = math.sqrt(sum(x * x for x in frame) * inv_fs)
        rms_list.append(rms)

        crossings = 0
        prev_pos = frame[0] >= 0.0
        for x in frame[1:]:
            cur_pos = x >= 0.0
            if cur_pos != prev_pos:
                crossings += 1
                prev_pos = cur_pos
        zcr_list.append(crossings * inv_zcr)

        c, r, fl = _frame_spectral_features_pure(frame, window, sample_rate)
        centroids.append(c)
        rolloffs.append(r)
        flatnesses.append(fl)

        f0 = _frame_f0_autocorr_pure(
            frame,
            sample_rate=sample_rate,
            f0_min_hz=config.f0_min_hz,
            f0_max_hz=config.f0_max_hz,
            corr_threshold=config.f0_corr_threshold,
        )
        f0_list.append(f0)

    return rms_list, zcr_list, centroids, rolloffs, flatnesses, f0_list


def _median_smooth_bool(mask: Sequence[bool]) -> List[bool]:
    """3-frame majority filter to remove isolated 1-frame VAD glitches."""
    n = len(mask)
    if n < 3:
        return list(mask)
    out = [mask[0]]
    for i in range(1, n - 1):
        votes = int(mask[i - 1]) + int(mask[i]) + int(mask[i + 1])
        out.append(votes >= 2)
    out.append(mask[-1])
    return out


def _moving_average(vals: Sequence[float], width: int = 5) -> List[float]:
    n = len(vals)
    if n == 0 or width <= 1:
        return list(vals)
    half = width // 2
    out: List[float] = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(sum(vals[lo:hi]) / (hi - lo))
    return out


def _detect_syllable_peaks(
    rms_env: Sequence[float],
    speech_thresh: float,
    hop_sec: float,
    min_gap_sec: float,
) -> List[int]:
    """Detect syllable nuclei as prominent local maxima in smoothed RMS envelope."""
    n = len(rms_env)
    if n < 3:
        return [0] if (n > 0 and max(rms_env) > speech_thresh) else []

    smooth = _moving_average(rms_env, width=5)
    min_gap_frames = max(1, int(round(min_gap_sec / max(hop_sec, 1e-6))))
    candidates: List[int] = []
    for i in range(1, n - 1):
        val = smooth[i]
        if val <= speech_thresh:
            continue
        if val >= smooth[i - 1] and val > smooth[i + 1]:
            candidates.append(i)

    # Enforce minimum inter-syllable spacing and prominence ratio
    selected: List[int] = []
    for idx in candidates:
        if not selected:
            selected.append(idx)
            continue
        prev_idx = selected[-1]
        if idx - prev_idx < min_gap_frames:
            if smooth[idx] > smooth[prev_idx]:
                selected[-1] = idx
            continue
        valley = min(smooth[prev_idx : idx + 1])
        if smooth[idx] >= valley * 1.15:
            selected.append(idx)
        elif smooth[idx] > smooth[prev_idx]:
            selected[-1] = idx

    return selected


def extract_features_from_samples(
    samples: Sequence[float],
    sample_rate: int,
    config: Optional[AcousticConfig] = None,
) -> Dict[str, float]:
    """Extract all acoustic & prosodic features from mono float samples in [-1, 1]."""
    cfg = config or AcousticConfig()
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")

    if not samples:
        return {name: 0.0 for name in ACOUSTIC_FEATURE_NAMES}

    n_samples = len(samples)
    duration_sec = n_samples / float(sample_rate)
    hop_sec = cfg.hop_size / float(sample_rate)
    clip_count = sum(1 for x in samples if abs(x) >= cfg.clip_threshold)
    clipping_ratio = clip_count / float(n_samples)

    if _should_use_numpy(cfg):
        rms_list, zcr_list, centroids, rolloffs, flatnesses, f0_list = (
            _compute_frame_metrics_numpy(samples, sample_rate, cfg)
        )
    else:
        rms_list, zcr_list, centroids, rolloffs, flatnesses, f0_list = (
            _compute_frame_metrics_pure(samples, sample_rate, cfg)
        )

    n_frames = len(rms_list)
    sorted_rms = sorted(rms_list)
    noise_floor = _percentile(sorted_rms, 15.0)
    rms_p90 = _percentile(sorted_rms, 90.0)
    speech_peak = _percentile(sorted_rms, 95.0)
    rms_max = max(rms_list) if rms_list else 0.0
    rms_mean, rms_std = _mean_std(rms_list)

    # Dynamic range & SNR estimate
    snr_db = 20.0 * math.log10((speech_peak + 1e-6) / (noise_floor + 1e-6))
    snr_db = min(60.0, max(0.0, snr_db))
    dyn_range_db = 20.0 * math.log10((rms_max + 1e-6) / (noise_floor + 1e-6))
    dyn_range_db = min(80.0, max(0.0, dyn_range_db))

    # Adaptive energy VAD
    speech_thresh = max(
        0.008,
        noise_floor * 2.2,
        noise_floor + 0.14 * max(0.0, speech_peak - noise_floor),
    )
    raw_active = [r > speech_thresh for r in rms_list]
    active_mask = _median_smooth_bool(raw_active)

    # Find speech onset (first contiguous run of >= min_onset_frames)
    onset_frame: Optional[int] = None
    run = 0
    for idx, is_act in enumerate(active_mask):
        if is_act:
            run += 1
            if run >= cfg.min_onset_frames:
                onset_frame = idx - cfg.min_onset_frames + 1
                break
        else:
            run = 0

    if onset_frame is None:
        # Fallback to first single active frame if clip is very short
        for idx, is_act in enumerate(active_mask):
            if is_act:
                onset_frame = idx
                break

    last_active_frame: Optional[int] = None
    for idx in range(n_frames - 1, -1, -1):
        if active_mask[idx]:
            last_active_frame = idx
            break

    active_frame_indices = [i for i, a in enumerate(active_mask) if a]
    active_speech_sec = len(active_frame_indices) * hop_sec
    speech_ratio = min(1.0, active_speech_sec / max(duration_sec, 1e-6))

    if onset_frame is not None and last_active_frame is not None and last_active_frame >= onset_frame:
        onset_latency_sec = onset_frame * hop_sec
        speech_span_sec = (last_active_frame - onset_frame + 1) * hop_sec
        trailing_silence_sec = max(0.0, duration_sec - (last_active_frame + 1) * hop_sec)
        # Measure internal pauses strictly between speech onset and speech offset
        pauses_sec: List[float] = []
        in_pause = False
        pause_len = 0
        for idx in range(onset_frame, last_active_frame + 1):
            if not active_mask[idx]:
                in_pause = True
                pause_len += 1
            else:
                if in_pause:
                    dur = pause_len * hop_sec
                    if dur >= cfg.min_pause_sec:
                        pauses_sec.append(dur)
                    in_pause = False
                    pause_len = 0
    else:
        onset_latency_sec = duration_sec
        speech_span_sec = 0.0
        trailing_silence_sec = 0.0
        pauses_sec = []

    total_pause_sec = sum(pauses_sec)
    pause_ratio = min(1.0, total_pause_sec / max(speech_span_sec, 1e-6)) if speech_span_sec > 0 else 1.0
    pause_count = float(len(pauses_sec))
    long_pause_count = float(sum(1 for p in pauses_sec if p >= cfg.long_pause_sec))
    pause_mean, pause_std = _mean_std(pauses_sec)
    pause_max = max(pauses_sec) if pauses_sec else 0.0

    # Syllable nuclei & prosodic rhythm
    peaks = _detect_syllable_peaks(
        rms_list,
        speech_thresh=speech_thresh,
        hop_sec=hop_sec,
        min_gap_sec=cfg.min_syllable_gap_sec,
    )
    syllable_count = float(len(peaks))
    syllable_rate = syllable_count / max(speech_span_sec, 0.1) if speech_span_sec > 0 else 0.0
    articulation_rate = syllable_count / max(active_speech_sec, 0.1) if active_speech_sec > 0 else 0.0

    if len(peaks) >= 3:
        iois = [(peaks[i + 1] - peaks[i]) * hop_sec for i in range(len(peaks) - 1)]
        ioi_mean, ioi_std = _mean_std(iois)
        envelope_peak_cv = ioi_std / max(ioi_mean, 1e-6)
    else:
        envelope_peak_cv = 0.0
    prosodic_rhythm_regularity = 1.0 / (1.0 + envelope_peak_cv)

    # Summarize ZCR, spectral, and F0 strictly on active speech frames when available
    stat_indices = active_frame_indices if active_frame_indices else list(range(n_frames))
    zcr_mean, zcr_std = _mean_std([zcr_list[i] for i in stat_indices])
    centroid_mean, centroid_std = _mean_std([centroids[i] for i in stat_indices])
    rolloff_mean, _ = _mean_std([rolloffs[i] for i in stat_indices])
    flatness_mean, _ = _mean_std([flatnesses[i] for i in stat_indices])

    voiced_f0 = [f0_list[i] for i in stat_indices if f0_list[i] is not None]
    f0_voiced_ratio = len(voiced_f0) / float(max(len(stat_indices), 1))
    f0_mean, f0_std = _mean_std([float(v) for v in voiced_f0])
    f0_cv = f0_std / max(f0_mean, 1e-6) if voiced_f0 else 0.0
    f0_stability_score = (f0_voiced_ratio / (1.0 + f0_cv)) if voiced_f0 else 0.0

    # Composite fluency hesitation index (higher = more hesitant / dysfluent)
    fluency_hesitation_index = (
        0.35 * min(onset_latency_sec / 1.5, 2.0)
        + 0.35 * pause_ratio
        + 0.20 * min(pause_max / 1.0, 2.0)
        + 0.10 * (1.0 / (1.0 + articulation_rate))
    )

    return {
        "duration_sec": round(duration_sec, 6),
        "active_speech_sec": round(active_speech_sec, 6),
        "speech_span_sec": round(speech_span_sec, 6),
        "speech_ratio": round(speech_ratio, 6),
        "onset_latency_sec": round(onset_latency_sec, 6),
        "trailing_silence_sec": round(trailing_silence_sec, 6),
        "rms_mean": round(rms_mean, 6),
        "rms_std": round(rms_std, 6),
        "rms_max": round(rms_max, 6),
        "rms_p90": round(rms_p90, 6),
        "rms_dynamic_range_db": round(dyn_range_db, 6),
        "pause_ratio": round(pause_ratio, 6),
        "pause_count": round(pause_count, 6),
        "long_pause_count": round(long_pause_count, 6),
        "pause_duration_mean": round(pause_mean, 6),
        "pause_duration_max": round(pause_max, 6),
        "pause_duration_std": round(pause_std, 6),
        "syllable_nuclei_count": round(syllable_count, 6),
        "syllable_rate_per_sec": round(syllable_rate, 6),
        "articulation_rate_per_sec": round(articulation_rate, 6),
        "envelope_peak_cv": round(envelope_peak_cv, 6),
        "prosodic_rhythm_regularity": round(prosodic_rhythm_regularity, 6),
        "zcr_mean": round(zcr_mean, 6),
        "zcr_std": round(zcr_std, 6),
        "spectral_centroid_mean_hz": round(centroid_mean, 6),
        "spectral_centroid_std_hz": round(centroid_std, 6),
        "spectral_rolloff85_mean_hz": round(rolloff_mean, 6),
        "spectral_flatness_mean": round(flatness_mean, 6),
        "f0_mean_hz": round(f0_mean, 6),
        "f0_std_hz": round(f0_std, 6),
        "f0_cv": round(f0_cv, 6),
        "f0_voiced_ratio": round(f0_voiced_ratio, 6),
        "f0_stability_score": round(f0_stability_score, 6),
        "snr_estimate_db": round(snr_db, 6),
        "fluency_hesitation_index": round(fluency_hesitation_index, 6),
        "clipping_ratio": round(clipping_ratio, 6),
    }


def extract_wav_features(
    wav_path: str | Path,
    config: Optional[AcousticConfig] = None,
) -> Dict[str, float]:
    """Read a WAV file from disk and extract acoustic & prosodic features."""
    samples, sample_rate = read_wav_mono(wav_path)
    return extract_features_from_samples(samples, sample_rate, config=config)


def extract_directory_features(
    wav_paths: Iterable[str | Path],
    config: Optional[AcousticConfig] = None,
    max_workers: Optional[int] = None,
) -> Dict[str, Dict[str, float]]:
    """Extract acoustic features for multiple WAV files in parallel threads.

    Returns a dictionary keyed by filename stem (deterministic sorted order).
    """
    paths = sorted(Path(p) for p in wav_paths)
    if not paths:
        return {}
    workers = max_workers or min(os.cpu_count() or 4, 12, len(paths))

    def _work(p: Path) -> Tuple[str, Dict[str, float]]:
        return p.stem, extract_wav_features(p, config=config)

    if workers <= 1 or len(paths) == 1:
        return dict(_work(p) for p in paths)

    results: Dict[str, Dict[str, float]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for clip_id, feats in pool.map(_work, paths):
            results[clip_id] = feats
    return results
