# Local Audio Suite (Offline-First TTS + Music + SFX)

An offline-first local audio generation suite for small video production:
1. **TTS (`tts`):** Text -> speech `.wav` using **Kokoro-82M** (`Apache-2.0`) or `--backend mock` for offline CI.
2. **Background Music (`music`):** Text prompt -> seamless, deterministic 15–30s loop `.wav` via pure-NumPy DSP (`MIT`, integer-cycle phase-aligned, no crossfade).
3. **Sound Effects (`sfx`):** Text prompt + seed -> short procedural `.wav` via DSP (`MIT`).
4. **Loudness Normalization:** Every output is normalized to `-14.0 LUFS` (configurable via `--target-lufs`) using `pyloudnorm` (`ITU-R BS.1770-4`), recording `lufs_before` and `lufs_after` in `manifest.json`.

---

## Model & License Table (Commercial-Safe Only)

| Pipeline | Model / Engine | Official Source | License | Hardware |
|---|---|---|---|---|
| TTS (real) | `hexgrad/Kokoro-82M` | https://huggingface.co/hexgrad/Kokoro-82M | **Apache-2.0** (weights & code) | CPU or ≤ 4 GB VRAM |
| TTS (offline CI) | `mock-formant-tts-v1` | `audio_suite/pipelines/tts.py` | **MIT** | CPU |
| Music | `dsp-polyphonic-loop-v1` | `audio_suite/pipelines/music.py` | **MIT** | CPU |
| SFX | `dsp-procedural-sfx-v1` | `audio_suite/pipelines/sfx.py` | **MIT** | CPU |

**Why these choices?**
- Popular neural music models such as Meta's `MusicGen` (`CC-BY-NC 4.0`) and `AudioLDM2` (`CC-BY-NC-SA`) carry non-commercial weights and are intentionally excluded.
- `Kokoro-82M` uses `Apache-2.0` weights and runs on ordinary CPUs.
- All DSP pipelines (`music`, `sfx`) and `mock` TTS are pure Python + NumPy (`MIT`), guaranteeing clean commercial redistribution and deterministic offline execution.

---

## Voice Cloning Policy & Warning

> **Consent & Restriction Notice:** Third-party voice cloning is **not** a feature of this suite. The TTS pipeline only exposes built-in preset voices (`af_heart`, etc.). If you ever extend this tool with custom voice cloning, you must restrict it strictly to **your own voice** or voices with **documented written consent** from the speaker.

---

## Dependencies & Justifications

| Package | License | Why Required |
|---|---|---|
| `numpy` | BSD-3-Clause | Waveform synthesis, DSP filtering, array math |
| `soundfile` | BSD-3-Clause | Reliable 16-bit PCM `.wav` encoding/decoding |
| `pyloudnorm` | MIT | ITU-R BS.1770-4 integrated LUFS measurement & normalization |
| `kokoro` *(optional)* | Apache-2.0 | Real neural TTS backend (`hexgrad/Kokoro-82M`) |

---

## Measured Runtime per Minute of Audio (CPU Test Machine)

Measured on Windows 11 (CPU-only, `--backend mock` / DSP pipelines, including `-14 LUFS` normalization & WAV export):
- **TTS (`mock`):** `~0.23 sec / min of audio`
- **Music (`dsp-polyphonic-loop-v1`, 16s loop):** `~0.36 sec / min of audio`
- **SFX (`dsp-procedural-sfx-v1`):** `~0.23–0.39 sec / min of audio`

---

## Exact Commands Used for Included Samples

> **Note on Kokoro-82M (`--backend kokoro`):** `hexgrad/Kokoro-82M` (`Apache-2.0`) is the real neural TTS backend implemented in `audio_suite/pipelines/tts.py`. On our Windows 11 + Python 3.14.10 test environment, `pip install kokoro` failed to build its transitive dependency `blis`/`spacy` from source (`Cython` error on Python 3.14). Per honest reporting, the included `tts_intro_01.wav` sample is the deterministic offline CI **`--backend mock`** output. On Python 3.11–3.12 with `kokoro>=0.9.4` installed, switch `--backend mock` to `--backend kokoro`.

```bash
python -m audio_suite tts --batch samples/batches/tts_batch.json --out-dir samples/outputs/tts --backend mock
python -m audio_suite music --batch samples/batches/music_batch.csv --out-dir samples/outputs/music
python -m audio_suite sfx --batch samples/batches/sfx_batch.json --out-dir samples/outputs/sfx
```

## Running Offline Tests

```bash
python -m pytest -v
```
