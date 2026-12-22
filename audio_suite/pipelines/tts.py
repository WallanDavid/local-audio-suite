"""TTS pipeline: Kokoro-82M (Apache-2.0) real backend + deterministic offline mock backend."""

from typing import Tuple
import numpy as np


KOKORO_MODEL_ID = "hexgrad/Kokoro-82M"
KOKORO_SOURCE = "https://huggingface.co/hexgrad/Kokoro-82M"
KOKORO_LICENSE = "Apache-2.0"

MOCK_MODEL_ID = "mock-formant-tts-v1"
MOCK_SOURCE = "local://audio_suite/pipelines/tts.py"
MOCK_LICENSE = "MIT"


class ModelNotFoundError(RuntimeError):
    """Raised when local weights or runtime dependencies for a model backend are missing."""


def generate_tts(
    text: str,
    seed: int = 42,
    backend: str = "mock",
    voice: str = "af_heart",
    sample_rate: int = 24000,
) -> Tuple[np.ndarray, int, dict]:
    """Generate speech audio from text using Kokoro-82M or the offline mock synthesizer."""
    if not text or not text.strip():
        raise ValueError("TTS input 'text' must be a non-empty string.")

    if backend == "mock":
        audio = _synth_mock_speech(text.strip(), seed=seed, sample_rate=sample_rate)
        meta = {
            "model": MOCK_MODEL_ID,
            "source": MOCK_SOURCE,
            "license": MOCK_LICENSE,
            "voice": "mock_preset",
        }
        return audio, sample_rate, meta

    if backend == "kokoro":
        try:
            from kokoro import KPipeline  # type: ignore
        except ImportError as exc:
            raise ModelNotFoundError(
                f"Kokoro backend requested, but 'kokoro' package or '{KOKORO_MODEL_ID}' weights are not installed. "
                "Install with: pip install kokoro>=0.9.4, or run with --backend mock for offline testing."
            ) from exc

        try:
            pipeline = KPipeline(lang_code="a")
            chunks = []
            for _gs, _ps, audio_chunk in pipeline(text.strip(), voice=voice):
                chunks.append(np.asarray(audio_chunk, dtype=np.float32))
        except Exception as exc:
            raise ModelNotFoundError(
                f"Failed to load or run '{KOKORO_MODEL_ID}' ({KOKORO_SOURCE}): {exc}"
            ) from exc

        if not chunks:
            raise RuntimeError("Kokoro pipeline returned empty audio.")
        audio = np.concatenate(chunks)
        meta = {
            "model": KOKORO_MODEL_ID,
            "source": KOKORO_SOURCE,
            "license": KOKORO_LICENSE,
            "voice": voice,
        }
        return audio, 24000, meta

    raise ValueError(f"Unsupported TTS backend '{backend}'. Choose 'mock' or 'kokoro'.")


def _synth_mock_speech(text: str, seed: int, sample_rate: int) -> np.ndarray:
    """Deterministic syllable-paced formant synthesis for offline CI/testing."""
    rng = np.random.default_rng(seed)
    words = max(1, len(text.split()))
    dur = float(np.clip(words * 0.28, 1.2, 8.0))
    n = int(dur * sample_rate)
    t = np.linspace(0.0, dur, n, endpoint=False)

    base_f0 = 135.0 + float(rng.uniform(-15.0, 20.0))
    f0 = base_f0 + 18.0 * np.sin(2.0 * np.pi * 2.2 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    carrier = 0.6 * np.sin(phase) + 0.28 * np.sin(2.0 * phase) + 0.12 * np.sin(3.0 * phase)

    # Word-level amplitude envelope
    syllable_rate = max(2.5, words / dur)
    env = 0.5 * (1.0 - np.cos(2.0 * np.pi * syllable_rate * t))
    env = np.clip(env, 0.08, 1.0)
    fade = min(int(0.02 * sample_rate), n // 10)
    if fade > 0:
        env[:fade] *= np.linspace(0.0, 1.0, fade)
        env[-fade:] *= np.linspace(1.0, 0.0, fade)
    return (carrier * env * 0.4).astype(np.float32)
