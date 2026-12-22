"""Offline test suite for Local Audio Suite (--backend mock)."""

import json
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf

from audio_suite.cli import main
from audio_suite.loudness import measure_lufs, normalize_lufs
from audio_suite.pipelines.music import generate_music
from audio_suite.pipelines.sfx import generate_sfx
from audio_suite.pipelines.tts import ModelNotFoundError, generate_tts


def test_tts_batch_json_mock(tmp_path: Path) -> None:
    batch = tmp_path / "tts.json"
    batch.write_text(
        json.dumps([{"id": "line1", "text": "Testing offline speech output.", "seed": 7}]),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_tts"
    rc = main(["tts", "--batch", str(batch), "--out-dir", str(out_dir), "--backend", "mock"])
    assert rc == 0

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["count"] == 1
    item = manifest["items"][0]
    for key in ("input", "model", "source", "license", "seed", "duration_sec", "lufs_before", "lufs_after"):
        assert key in item
    assert item["license"] == "MIT"
    assert abs(item["lufs_after"] - (-14.0)) <= 0.6
    assert (out_dir / item["output_file"]).exists()


def test_music_batch_csv_seamless_loop(tmp_path: Path) -> None:
    batch = tmp_path / "music.csv"
    batch.write_text("id,prompt,duration_sec,seed\nloop1,calm ambient loop,15.0,11\n", encoding="utf-8")
    out_dir = tmp_path / "out_music"
    rc = main(["music", "--batch", str(batch), "--out-dir", str(out_dir)])
    assert rc == 0

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    item = manifest["items"][0]
    assert item["duration_sec"] == pytest.approx(15.0, abs=0.05)
    assert item["license"] == "MIT"
    assert abs(item["lufs_after"] - (-14.0)) <= 0.6

    audio, _sr = sf.read(out_dir / item["output_file"])
    # Integer-cycle phase-aligned loop: boundary jump must not exceed normal 1-sample step
    max_step = float(np.max(np.abs(np.diff(audio))))
    assert abs(float(audio[0]) - float(audio[-1])) <= max_step * 1.15


def test_sfx_batch_json(tmp_path: Path) -> None:
    batch = tmp_path / "sfx.json"
    batch.write_text(
        json.dumps([
            {"id": "zap", "prompt": "laser beam", "duration_sec": 0.9, "seed": 1},
            {"id": "whoosh", "prompt": "air whoosh", "duration_sec": 1.0, "seed": 2},
        ]),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_sfx"
    rc = main(["sfx", "--batch", str(batch), "--out-dir", str(out_dir)])
    assert rc == 0
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["count"] == 2
    for item in manifest["items"]:
        assert item["license"] == "MIT"
        # Short percussive SFX may hit peak limiter (0.98) before reaching -14.0 LUFS
        assert item["lufs_after"] > item["lufs_before"]
        assert item["lufs_after"] <= -13.0


def test_loudness_target_on_synthetic_audio() -> None:
    sr = 24000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
    sine = (0.1 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    norm, before, after = normalize_lufs(sine, sr, target_lufs=-14.0)
    assert before < -20.0
    assert abs(after - (-14.0)) <= 0.3
    assert abs(measure_lufs(norm, sr) - (-14.0)) <= 0.3


def test_bad_inputs_and_missing_model_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        generate_tts("", backend="mock")
    with pytest.raises(ValueError, match="non-empty"):
        generate_music("   ")
    with pytest.raises(ValueError, match="between 0.1 and 15.0"):
        generate_sfx("boom", duration_sec=99.0)

    # Simulate missing kokoro package cleanly
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "kokoro":
            raise ImportError("No module named 'kokoro'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ModelNotFoundError, match="Kokoro-82M"):
        generate_tts("hello", backend="kokoro")

    rc_missing = main(["tts", "--batch", str(tmp_path / "does_not_exist.json")])
    assert rc_missing == 2
