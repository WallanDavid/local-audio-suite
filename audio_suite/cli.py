"""Unified CLI for Local Audio Suite (tts, music, sfx) with JSON/CSV batch support."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import soundfile as sf

from audio_suite.loudness import normalize_lufs
from audio_suite.manifest import write_manifest
from audio_suite.pipelines.music import generate_music
from audio_suite.pipelines.sfx import generate_sfx
from audio_suite.pipelines.tts import ModelNotFoundError, generate_tts


def load_batch(batch_path: Path) -> list[dict[str, Any]]:
    """Load batch items from a .json or .csv file."""
    if not batch_path.exists():
        raise FileNotFoundError(f"Batch file not found: {batch_path}")

    suffix = batch_path.suffix.lower()
    if suffix == ".json":
        data = json.loads(batch_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "items" in data:
            data = data["items"]
        if not isinstance(data, list) or not data:
            raise ValueError(f"JSON batch must be a non-empty list of objects: {batch_path}")
        return data

    if suffix == ".csv":
        with batch_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"CSV batch has no rows: {batch_path}")
        return rows

    raise ValueError(f"Unsupported batch format '{suffix}'. Use .json or .csv.")


def run_batch(args: argparse.Namespace) -> Path:
    """Execute a batch for tts, music, or sfx and write outputs + manifest.json."""
    items = load_batch(Path(args.batch))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_entries: list[dict[str, Any]] = []

    for idx, item in enumerate(items, start=1):
        seed = int(item.get("seed", 42))
        name = str(item.get("id") or f"{args.command}_{idx:02d}")
        t0 = time.perf_counter()

        if args.command == "tts":
            text = str(item.get("text") or "")
            voice = str(item.get("voice") or args.voice)
            audio, sr, meta = generate_tts(
                text=text, seed=seed, backend=args.backend, voice=voice
            )
            input_val = text
        elif args.command == "music":
            prompt = str(item.get("prompt") or "")
            dur = float(item.get("duration_sec", args.duration))
            audio, sr, meta = generate_music(prompt=prompt, duration_sec=dur, seed=seed)
            input_val = prompt
        elif args.command == "sfx":
            prompt = str(item.get("prompt") or "")
            dur = float(item.get("duration_sec", args.duration))
            audio, sr, meta = generate_sfx(prompt=prompt, duration_sec=dur, seed=seed)
            input_val = prompt
        else:
            raise ValueError(f"Unknown command: {args.command}")

        norm_audio, lufs_before, lufs_after = normalize_lufs(
            audio, sr, target_lufs=args.target_lufs
        )
        out_file = out_dir / f"{name}.wav"
        sf.write(str(out_file), norm_audio, sr, subtype="PCM_16")
        elapsed = round(time.perf_counter() - t0, 4)
        duration_sec = round(len(norm_audio) / sr, 3)

        manifest_entries.append(
            {
                "id": name,
                "pipeline": args.command,
                "input": input_val,
                "model": meta["model"],
                "source": meta["source"],
                "license": meta["license"],
                "seed": seed,
                "sample_rate": sr,
                "duration_sec": duration_sec,
                "target_lufs": args.target_lufs,
                "lufs_before": lufs_before,
                "lufs_after": lufs_after,
                "runtime_sec": elapsed,
                "output_file": out_file.name,
            }
        )

    manifest_path = Path(args.manifest) if args.manifest else (out_dir / "manifest.json")
    return write_manifest(manifest_entries, manifest_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audio_suite",
        description="Offline-first Local Audio Suite: TTS, loopable Music, and procedural SFX.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd in ("tts", "music", "sfx"):
        p = sub.add_parser(cmd, help=f"Run {cmd} batch pipeline")
        p.add_argument("--batch", required=True, help="Path to JSON or CSV batch file")
        p.add_argument("--out-dir", default=f"outputs/{cmd}", help="Output directory")
        p.add_argument("--manifest", default="", help="Optional manifest.json path")
        p.add_argument("--target-lufs", type=float, default=-14.0, help="Target LUFS (default -14.0)")
        if cmd == "tts":
            p.add_argument("--backend", default="mock", choices=["mock", "kokoro"])
            p.add_argument("--voice", default="af_heart", help="Preset voice ID (no 3rd-party cloning)")
        elif cmd == "music":
            p.add_argument("--duration", type=float, default=16.0, help="Default loop duration in seconds")
        elif cmd == "sfx":
            p.add_argument("--duration", type=float, default=1.2, help="Default SFX duration in seconds")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        manifest_path = run_batch(args)
        print(f"Wrote manifest: {manifest_path}")
        return 0
    except (FileNotFoundError, ValueError, ModelNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
