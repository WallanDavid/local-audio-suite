"""Procedural loopable background music synthesizer (MIT, pure NumPy, zero crossfade)."""

from typing import Tuple
import numpy as np


MUSIC_MODEL_ID = "dsp-polyphonic-loop-v1"
MUSIC_SOURCE = "local://audio_suite/pipelines/music.py"
MUSIC_LICENSE = "MIT"


def generate_music(
    prompt: str,
    duration_sec: float = 16.0,
    seed: int = 42,
    sample_rate: int = 24000,
) -> Tuple[np.ndarray, int, dict]:
    """Generate a deterministic, phase-aligned seamless loop (15-30s recommended) without crossfading."""
    if not prompt or not prompt.strip():
        raise ValueError("Music input 'prompt' must be a non-empty string.")
    if duration_sec < 1.0 or duration_sec > 120.0:
        raise ValueError("Music 'duration_sec' must be between 1.0 and 120.0 seconds.")

    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate

    p = prompt.lower()
    # Select scale & tempo mood from prompt keywords
    if any(k in p for k in ("dark", "minor", "tense", "cyber", "synth")):
        ratios = [1.0, 6 / 5, 4 / 3, 3 / 2, 8 / 5]
        root_hz = 110.0
        bpm = 120.0
    elif any(k in p for k in ("upbeat", "happy", "arcade", "bright")):
        ratios = [1.0, 9 / 8, 5 / 4, 3 / 2, 5 / 3]
        root_hz = 130.81
        bpm = 120.0
    else:
        # Warm ambient / lo-fi default
        ratios = [1.0, 9 / 8, 5 / 4, 3 / 2, 15 / 8]
        root_hz = 110.0
        bpm = 90.0

    # Snap every oscillator frequency to an exact integer number of cycles over duration_sec
    # so sample[0] == sample[n] in phase & slope with zero crossfade needed.
    def exact_hz(freq: float) -> float:
        cycles = max(1, int(round(freq * duration_sec)))
        return cycles / duration_sec

    bar_hz = exact_hz(bpm / 60.0 / 4.0)
    beat_hz = exact_hz(bpm / 60.0)

    # Pad chord layer (integer cycles)
    pad = np.zeros(n, dtype=np.float64)
    chord_idxs = rng.choice(len(ratios), size=3, replace=False)
    for idx in chord_idxs:
        f1 = exact_hz(root_hz * ratios[idx] * 2.0)
        f2 = exact_hz(root_hz * ratios[idx] * 4.0)
        pad += 0.22 * np.sin(2.0 * np.pi * f1 * t) + 0.08 * np.sin(2.0 * np.pi * f2 * t)

    # Subtle bar-synced pulse & bass (integer cycles)
    bass_f = exact_hz(root_hz)
    pulse_env = 0.55 + 0.45 * np.sin(2.0 * np.pi * beat_hz * t)
    bass = 0.30 * np.sin(2.0 * np.pi * bass_f * t) * pulse_env

    # Gentle arpeggio modulation locked to bar frequency
    arp_f = exact_hz(root_hz * ratios[int(rng.integers(0, len(ratios)))] * 4.0)
    arp_gate = 0.5 + 0.5 * np.sin(2.0 * np.pi * bar_hz * 4.0 * t)
    arp = 0.14 * np.sin(2.0 * np.pi * arp_f * t) * arp_gate

    mix = (pad + bass + arp) * 0.45
    meta = {
        "model": MUSIC_MODEL_ID,
        "source": MUSIC_SOURCE,
        "license": MUSIC_LICENSE,
        "loop_seamless_integer_cycles": True,
    }
    return mix.astype(np.float32), sample_rate, meta
