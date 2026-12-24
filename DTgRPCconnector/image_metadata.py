"""Standard PNG metadata for generated images.

Two representations are written so that different ecosystems can read the
same file:

- **A1111 / Forge style** — a ``parameters`` text chunk with the prompt,
  negative prompt and settings. LoRAs are emitted as ``<lora:name:weight>``
  tokens in the prompt line.
- **Draw Things style** — ``Description``, ``Comment`` (sorted-key JSON) and
  ``Software`` chunks. The JSON follows Draw Things' keys (``c``/``uc`` for
  prompt/negative prompt, ``lora`` with ``model``/``weight`` entries).

``build_metadata()`` produces the canonical dictionary from an
``ImageGenerationConfig``; ``pnginfo_from_metadata()`` turns any dictionary
(including older dtline-style dicts) into a ``PIL.PngImagePlugin.PngInfo``.

Example:
    from image_metadata import build_metadata
    metadata = build_metadata(config, prompt, negative_prompt="- blurry")
    client.save_images(images, output_dir="output", metadata=metadata)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from PIL import Image, PngImagePlugin

DEFAULT_SOFTWARE = "DTgRPCconnector"

# Aliases used by older tooling (dtline) -> canonical Draw Things keys.
_KEY_ALIASES = {
    "prompt": "c",
    "negative_prompt": "uc",
    "cfg": "scale",
    "guidance_scale": "scale",
    "scheduler": "sampler",
    "loras": "lora",
    "size_label": "size",
}


def _number(value: float) -> str:
    """Format a number the way A1111 does: 1.0 -> '1', 3.50 -> '3.5'."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        return str(value)
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def _normalize_lora(entry: Any) -> Optional[Dict[str, Any]]:
    """Convert a LoRA entry to Draw Things' ``{"model", "weight"}`` form."""
    if isinstance(entry, Mapping):
        model = entry.get("model") or entry.get("file") or entry.get("name")
        if not model:
            return None
        weight = entry.get("weight", 1.0)
    elif isinstance(entry, str):
        model, weight = entry, 1.0
    elif isinstance(entry, (tuple, list)) and entry:
        model = entry[0]
        weight = entry[1] if len(entry) > 1 else 1.0
    else:
        # LoRAConfig and similar objects.
        model = getattr(entry, "file", None) or getattr(entry, "model", None)
        if not model:
            return None
        weight = getattr(entry, "weight", 1.0)
    return {"model": str(model), "weight": float(weight)}


def normalize_metadata(metadata: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a canonical, JSON-serializable metadata dictionary.

    Accepts prompt/negative_prompt/loras aliases and LoRA entries as dicts,
    ``(name, weight)`` pairs, strings or ``LoRAConfig`` objects.
    """
    normalized: Dict[str, Any] = {}
    for key, value in metadata.items():
        key = _KEY_ALIASES.get(key, key)
        if key == "lora":
            if isinstance(value, Mapping):
                value = [value]
            if not isinstance(value, (list, tuple)):
                continue
            entries = [entry for entry in (_normalize_lora(v) for v in value) if entry]
            if entries:
                normalized["lora"] = entries
            continue
        if key == "control" and isinstance(value, Sequence) and not isinstance(
            value, (str, bytes)
        ):
            normalized[key] = [dict(v) for v in value if isinstance(v, Mapping)]
            continue
        if value is None or value == "":
            continue
        if isinstance(value, (str, int, float, bool)):
            normalized[key] = value
    return normalized


def build_metadata(
    config: Any,
    prompt: str = "",
    negative_prompt: str = "",
    model: Optional[str] = None,
    **extra: Any,
) -> Dict[str, Any]:
    """Build canonical metadata from an ``ImageGenerationConfig``.

    Args:
        config: The generation configuration that produced the image.
        prompt: Positive prompt used for the generation.
        negative_prompt: Negative prompt, if any.
        model: Model filename; defaults to ``config.model``.
        **extra: Additional metadata keys (for example ``preset``).
    """
    metadata: Dict[str, Any] = {
        "c": prompt,
        "uc": negative_prompt,
        "steps": int(config.steps),
        "sampler": config.scheduler,
        "scale": float(config.cfg_scale),
        "seed": int(config.seed) if config.seed is not None else None,
        "size": f"{int(config.width)}x{int(config.height)}",
        "model": model or config.model,
        "strength": float(config.strength),
        "seed_mode": int(config.seed_mode),
    }
    if float(config.shift) != 1.0:
        metadata["shift"] = float(config.shift)
    if int(config.clip_skip) > 1:
        metadata["clip_skip"] = int(config.clip_skip)
    if getattr(config, "loras", None):
        metadata["lora"] = list(config.loras)
    if getattr(config, "controls", None):
        metadata["control"] = [
            {
                "file": control.file,
                "weight": float(control.weight),
                "no_prompt": bool(control.no_prompt),
                "guidance_start": float(control.guidance_start),
                "guidance_end": float(control.guidance_end),
            }
            for control in config.controls
        ]
    metadata.update(extra)
    return normalize_metadata(metadata)


def lora_tokens(metadata: Mapping[str, Any]) -> List[str]:
    """Return A1111-style ``<lora:name:weight>`` tokens for the metadata."""
    tokens = []
    for entry in normalize_metadata(metadata).get("lora", []):
        stem = Path(entry["model"]).stem
        tokens.append(f"<lora:{stem}:{_number(entry['weight'])}>")
    return tokens


def parameters_text(metadata: Mapping[str, Any]) -> str:
    """Build an A1111/Forge-compatible ``parameters`` text chunk."""
    meta = normalize_metadata(metadata)
    prompt = str(meta.get("c", "")).strip()
    tokens = lora_tokens(meta)
    if tokens:
        prompt = " ".join(part for part in (prompt, " ".join(tokens)) if part)

    lines: List[str] = []
    if prompt:
        lines.append(prompt)
    if meta.get("uc"):
        lines.append(f"Negative prompt: {meta['uc']}")

    settings: List[str] = []
    if "steps" in meta:
        settings.append(f"Steps: {meta['steps']}")
    if meta.get("sampler"):
        settings.append(f"Sampler: {meta['sampler']}")
    if "scale" in meta:
        settings.append(f"CFG scale: {_number(meta['scale'])}")
    if "seed" in meta:
        settings.append(f"Seed: {meta['seed']}")
    if meta.get("size"):
        settings.append(f"Size: {meta['size']}")
    if meta.get("model"):
        settings.append(f"Model: {meta['model']}")
    if "strength" in meta:
        settings.append(f"Strength: {_number(meta['strength'])}")
    if "shift" in meta:
        settings.append(f"Shift: {_number(meta['shift'])}")
    if "clip_skip" in meta:
        settings.append(f"Clip skip: {meta['clip_skip']}")
    if settings:
        lines.append(", ".join(settings))
    return "\n".join(lines)


def description_text(metadata: Mapping[str, Any]) -> str:
    """Build a human-readable one-line description (Draw Things style)."""
    meta = normalize_metadata(metadata)
    parts: List[str] = []
    if meta.get("model"):
        parts.append(f"Model: {meta['model']}")
    if meta.get("size"):
        parts.append(f"Size: {meta['size']}")
    if "steps" in meta:
        parts.append(f"Steps: {meta['steps']}")
    if meta.get("sampler"):
        parts.append(f"Sampler: {meta['sampler']}")
    if "scale" in meta:
        parts.append(f"CFG scale: {_number(meta['scale'])}")
    if "seed" in meta:
        parts.append(f"Seed: {meta['seed']}")
    if "strength" in meta:
        parts.append(f"Strength: {_number(meta['strength'])}")
    for entry in meta.get("lora", []):
        parts.append(
            f"LoRA Model: {entry['model']}, LoRA Weight: {_number(entry['weight'])}"
        )
    return ", ".join(parts)


def pnginfo_from_metadata(
    metadata: Mapping[str, Any],
    *,
    software: str = DEFAULT_SOFTWARE,
    include_a1111: bool = True,
    description: Optional[str] = None,
    extra_chunks: Optional[Mapping[str, str]] = None,
) -> PngImagePlugin.PngInfo:
    """Create a ``PngInfo`` carrying A1111 and Draw Things metadata chunks."""
    meta = normalize_metadata(metadata)
    info = PngImagePlugin.PngInfo()
    if include_a1111:
        info.add_text("parameters", parameters_text(meta))
    info.add_text("Description", description or description_text(meta))
    info.add_text(
        "Comment",
        json.dumps(meta, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
    )
    info.add_text("Software", software)
    for key, value in (extra_chunks or {}).items():
        info.add_text(key, value)
    return info


def save_png(
    image: Image.Image,
    path: Any,
    metadata: Optional[Mapping[str, Any]] = None,
    **kwargs: Any,
) -> str:
    """Save a PIL image as PNG, embedding metadata when provided."""
    if metadata is not None:
        kwargs.setdefault("pnginfo", pnginfo_from_metadata(metadata))
    image.save(path, "PNG", **kwargs)
    return str(path)


__all__ = [
    "DEFAULT_SOFTWARE",
    "build_metadata",
    "description_text",
    "lora_tokens",
    "normalize_metadata",
    "parameters_text",
    "pnginfo_from_metadata",
    "save_png",
]
