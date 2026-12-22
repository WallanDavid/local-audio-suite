"""Manifest generation for reproducible batch audio outputs."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def write_manifest(entries: list[dict[str, Any]], out_path: Path) -> Path:
    """Write batch manifest JSON containing model, license, seed, duration, and LUFS metrics."""
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "count": len(entries),
        "items": entries,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
