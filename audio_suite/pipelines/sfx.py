"""Procedural sound-effects (SFX) synthesizer (MIT, pure NumPy, prompt + seed driven)."""

from typing import Tuple
import numpy as np


SFX_MODEL_ID = "dsp-procedural-sfx-v1"
SFX_SOURCE = "local://audio_suite/pipelines/sfx.py"
SFX_LICENSE = "MIT"


def generate_sfx(
    prompt: str,
    duration_sec: float = 1.2,
    seed: int = 42,
    sample_rate: int = 24000,
) -> Tuple[np.ndarray, int, dict]:
    """Generate short procedural SFX guided by prompt keywords and deterministic seed."""
    if not prompt or not prompt.strip():
        raise ValueError("SFX input 'prompt' must be a non-empty string.")
    if duration_sec < 0.1 or duration_sec > 15.0:
        raise ValueError("SFX 'duration_sec' must be between 0.1 and 15.0 seconds.")

    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * sample_rate))
    t = np.linspace(0.0, duration_sec, n, endpoint=False)
    p = prompt.lower()

    if any(k in p for k in ("laser", "zap", "sci-fi", "beam")):
        f_start = 1400.0 + float(rng.uniform(-150.0, 200.0))
        f_end = 180.0
        freq = f_start * ((f_end / f_start) ** (t / duration_sec))
        phase = 2.0 * np.pi * np.cumsum(freq) / sample_rate
        sig = np.sin(phase) + 0.25 * np.sin(2.0 * phase)
        env = np.exp(-4.5 * t / duration_sec)
    elif any(k in p for k in ("whoosh", "wind", "sweep", "air")):
        noise = rng.normal(0.0, 1.0, n)
        # Simple moving-average lowpass modulated over time
        win = 15
        kernel = np.ones(win) / win
        sig = np.convolve(noise, kernel, mode="same")
        env = np.sin(np.pi * t / duration_sec) ** 1.8
    elif any(k in p for k in ("boom", "impact", "hit", "explosion", "thud")):
        freq = 130.0 * np.exp(-5.0 * t / duration_sec) + 38.0
        phase = 2.0 * np.pi * np.cumsum(freq) / sample_rate
        thump = np.sin(phase)
        noise = rng.normal(0.0, 0.35, n) * np.exp(-8.0 * t / duration_sec)
        sig = thump + noise
        env = np.exp(-4.0 * t / duration_sec)
    else:
        # Crisp chime / UI notification default
        f0 = 660.0 + float(rng.uniform(-40.0, 80.0))
        sig = (
            0.65 * np.sin(2.0 * np.pi * f0 * t)
            + 0.25 * np.sin(2.0 * np.pi * f0 * 1.5 * t)
            + 0.10 * np.sin(2.0 * np.pi * f0 * 2.0 * t)
        )
        env = np.exp(-5.5 * t / duration_sec)

    fade_out = min(int(0.015 * sample_rate), n // 6)
    if fade_out > 0:
        env[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)

    audio = (sig * env * 0.6).astype(np.float32)
    meta = {
        "model": SFX_MODEL_ID,
        "source": SFX_SOURCE,
        "license": SFX_LICENSE,
    }
    return audio, sample_rate, meta
