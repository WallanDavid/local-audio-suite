"""Loudness measurement and normalization using ITU-R BS.1770-4 (pyloudnorm)."""

import numpy as np
import pyloudnorm as pyln


def measure_lufs(audio: np.ndarray, sample_rate: int) -> float:
    """Measure integrated LUFS of mono or stereo float audio."""
    data = np.asarray(audio, dtype=np.float64)
    if data.ndim == 1:
        # pyloudnorm requires at least 0.4s for gated measurement; pad short SFX safely
        min_len = int(sample_rate * 0.45)
        if len(data) < min_len:
            padded = np.zeros(min_len, dtype=np.float64)
            padded[: len(data)] = data
            data = padded
    meter = pyln.Meter(sample_rate)
    lufs = float(meter.integrated_loudness(data))
    if not np.isfinite(lufs):
        return -70.0
    return lufs


def normalize_lufs(
    audio: np.ndarray,
    sample_rate: int,
    target_lufs: float = -14.0,
    peak_limit: float = 0.98,
) -> tuple[np.ndarray, float, float]:
    """Normalize audio to target_lufs and return (normalized_audio, lufs_before, lufs_after)."""
    data = np.asarray(audio, dtype=np.float64)
    lufs_before = measure_lufs(data, sample_rate)

    if np.max(np.abs(data)) < 1e-8:
        return data.astype(np.float32), lufs_before, lufs_before

    gain_db = target_lufs - lufs_before
    gain = 10.0 ** (gain_db / 20.0)
    normalized = data * gain

    peak = float(np.max(np.abs(normalized)))
    if peak > peak_limit:
        normalized = normalized * (peak_limit / peak)

    lufs_after = measure_lufs(normalized, sample_rate)
    return normalized.astype(np.float32), round(lufs_before, 3), round(lufs_after, 3)
