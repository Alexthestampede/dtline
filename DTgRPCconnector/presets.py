"""Bundled Draw Things generation presets.

The JSON catalog in ``preset_data/`` is synced from dtline. Presets can be
looked up by filename stem (for example ``"krea2_turbo"``) or display name
(for example ``"Krea 2 Turbo (Official)"``).
"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


PRESET_DIRECTORY = Path(__file__).resolve().parent / "preset_data"

SAMPLER_ID_TO_NAME = {
    0: "DPM++ 2M Karras",
    1: "Euler A",
    2: "DDIM",
    3: "PLMS",
    4: "DPM++ SDE Karras",
    5: "UniPC",
    6: "LCM",
    7: "Euler A Substep",
    8: "DPM++ SDE Substep",
    9: "TCD",
    10: "Euler A Trailing",
    11: "DPM++ SDE Trailing",
    12: "DPM++ 2M AYS",
    13: "Euler A AYS",
    14: "DPM++ SDE AYS",
    15: "DPM++ 2M Trailing",
    16: "DDIM Trailing",
    17: "UniPC Trailing",
    18: "UniPC AYS",
    19: "TCD Trailing",
}

_FIELD_ALIASES = {
    "cfg": "cfg_scale",
    "guidance_scale": "cfg_scale",
    "hires_fix_width": "hires_fix_start_width",
    "hires_fix_height": "hires_fix_start_height",
}

# DTLine's snake_case presets store these values in pixels. Native Draw Things
# camelCase exports already use 64-pixel scale units for the same fields.
_PIXEL_UNIT_KEYS = {
    "hires_fix_start_width",
    "hires_fix_start_height",
    "hires_fix_width",
    "hires_fix_height",
    "hiresFixWidth",
    "hiresFixHeight",
    "decoding_tile_width",
    "decoding_tile_height",
    "decoding_tile_overlap",
}

_COMPRESSION_METHODS = {"disabled": 0, "h264": 1, "h265": 2, "jpeg": 3}
_COLOR_CALIBRATION = {"none": 0, "disabled": 0, "lab": 1}


class PresetNotFoundError(KeyError):
    """Raised when a preset name is not in the bundled catalog."""


def _camel_to_snake(value: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", value).lower()


def _normalize_name(value: str) -> str:
    return " ".join(value.strip().casefold().replace("_", " ").split())


def _normalize_sampler(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        try:
            return SAMPLER_ID_TO_NAME[value]
        except KeyError as exc:
            raise ValueError(f"Unknown sampler ID in preset: {value}") from exc
    raise ValueError(f"Invalid sampler value in preset: {value!r}")


def _enum_value(value: Any, mapping: Dict[str, int], field_name: str) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    try:
        return mapping[str(value).lower()]
    except KeyError as exc:
        choices = ", ".join(sorted(mapping))
        raise ValueError(
            f"Unknown {field_name} value {value!r}; expected one of {choices}"
        ) from exc


@dataclass(frozen=True)
class GenerationPreset:
    """A generation recipe that can create an ``ImageGenerationConfig``."""

    key: str
    name: str
    data: Dict[str, Any]
    source_path: Optional[Path] = None

    @property
    def description(self) -> str:
        return self.data.get("description", "")

    @property
    def notes(self) -> str:
        return self.data.get("notes", "")

    @property
    def base_resolution(self) -> int:
        return int(self.data.get("base_resolution", self.data.get("baseResolution", 1024)))

    @property
    def prompt_expander_system(self) -> str:
        """Optional system prompt for an external prompt-expander model."""
        return self.data.get("prompt_expander_system", "")

    @property
    def llm(self) -> Dict[str, Any]:
        """Optional LLM sampling settings for prompt expansion (metadata only).

        Accepts the flat block used by carderp/dtline, e.g.::

            "llm": {"num_ctx": 8192, "top_p": 0.9, "top_k": 40,
                    "repeat_last_n": 512, "temperature": 0.85}

        CamelCase keys (``numCtx``, ``topP``) are normalized. The gRPC client
        never calls an LLM; downstream tools read and apply these settings.
        """
        from image_metadata import normalize_llm

        value = self.data.get("llm", self.data.get("llm_settings", {}))
        return normalize_llm(value)

    def to_dict(self) -> Dict[str, Any]:
        """Return a copy of the source preset, including its lookup key."""
        return {"key": self.key, **deepcopy(self.data)}

    def to_config(self, model: str, **overrides):
        """Create an ``ImageGenerationConfig`` for ``model``.

        Keyword overrides replace preset values. For example, pass ``seed=42``,
        ``width=768`` or ``loras=[]`` without modifying the bundled JSON.
        """
        from drawthings_client import (
            ControlNetConfig,
            ImageGenerationConfig,
            LoRAConfig,
            SCHEDULER_MAP,
        )

        config_fields = {item.name for item in fields(ImageGenerationConfig)}
        kwargs: Dict[str, Any] = {}

        for raw_key, value in self.data.items():
            normalized_key = _camel_to_snake(raw_key)
            key = _FIELD_ALIASES.get(normalized_key, normalized_key)
            if key not in config_fields or key in {
                "model",
                "steps",
                "cfg_scale",
                "scheduler",
            }:
                continue

            if raw_key in _PIXEL_UNIT_KEYS:
                value = int(value) // 64
            elif key == "compression_artifacts":
                value = _enum_value(value, _COMPRESSION_METHODS, key)
            elif key == "color_calibration":
                value = _enum_value(value, _COLOR_CALIBRATION, key)
            elif key == "loras":
                value = self._convert_loras(value, LoRAConfig)
            elif key == "controls":
                value = self._convert_controls(value, ControlNetConfig)

            kwargs[key] = value

        steps = self.data.get("steps", self.data.get("recommended_steps", 16))
        cfg_scale = self.data.get(
            "cfg_scale",
            self.data.get(
                "cfg",
                self.data.get(
                    "guidanceScale",
                    self.data.get(
                        "guidance_scale", self.data.get("recommended_cfg", 5.0)
                    ),
                ),
            ),
        )
        sampler = self.data.get("scheduler", self.data.get("sampler", 10))
        kwargs["steps"] = int(steps)
        kwargs["cfg_scale"] = float(cfg_scale)
        kwargs["scheduler"] = _normalize_sampler(sampler)
        if kwargs["scheduler"] not in SCHEDULER_MAP:
            raise ValueError(
                f"Unknown scheduler in preset {self.key!r}: {kwargs['scheduler']!r}"
            )

        base_resolution = self.base_resolution
        if base_resolution <= 0:
            raise ValueError(f"Preset {self.key!r} has an invalid base_resolution")
        kwargs["width"] = int(kwargs.get("width") or base_resolution)
        kwargs["height"] = int(kwargs.get("height") or base_resolution)

        kwargs.update(overrides)
        return ImageGenerationConfig(model=model, **kwargs)

    @staticmethod
    def _convert_loras(values: Any, config_class) -> List[Any]:
        if not isinstance(values, (list, tuple)):
            raise ValueError("Preset loras must be a list")

        result = []
        for value in values:
            if isinstance(value, config_class):
                result.append(value)
            elif isinstance(value, str):
                result.append(config_class(file=value, weight=1.0))
            elif isinstance(value, dict):
                file = value.get("file", value.get("name"))
                if not file:
                    raise ValueError("Each preset LoRA needs a file or name")
                result.append(
                    config_class(
                        file=file,
                        weight=float(value.get("weight", 1.0)),
                        mode=int(value.get("mode", 0)),
                    )
                )
            else:
                raise ValueError(f"Invalid preset LoRA: {value!r}")
        return result

    @staticmethod
    def _convert_controls(values: Any, config_class) -> List[Any]:
        if not isinstance(values, (list, tuple)):
            raise ValueError("Preset controls must be a list")

        config_fields = {item.name for item in fields(config_class)}
        result = []
        for value in values:
            if isinstance(value, config_class):
                result.append(value)
            elif isinstance(value, dict):
                kwargs = {}
                for raw_key, item in value.items():
                    key = _camel_to_snake(raw_key)
                    if key in config_fields:
                        kwargs[key] = item
                result.append(config_class(**kwargs))
            else:
                raise ValueError(f"Invalid preset control: {value!r}")
        return result


def _preset_from_path(path: Path) -> GenerationPreset:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Preset file must contain a JSON object: {path}")
    return GenerationPreset(
        key=path.stem,
        name=data.get("name", path.stem),
        data=data,
        source_path=path,
    )


@lru_cache(maxsize=1)
def _bundled_presets() -> tuple:
    presets = [_preset_from_path(path) for path in PRESET_DIRECTORY.glob("*.json")]
    return tuple(sorted(presets, key=lambda preset: preset.key))


def list_presets() -> List[GenerationPreset]:
    """List all bundled generation presets, sorted by filename stem."""
    return list(_bundled_presets())


def load_preset(path: Union[str, Path]) -> GenerationPreset:
    """Load a custom preset JSON file using the DTLine/Draw Things schema."""
    return _preset_from_path(Path(path))


def get_preset(name: Union[str, GenerationPreset]) -> GenerationPreset:
    """Resolve a filename stem or display name, case-insensitively."""
    if isinstance(name, GenerationPreset):
        return name
    if not isinstance(name, str):
        raise TypeError("Preset must be a name or GenerationPreset")

    normalized = _normalize_name(name)
    for preset in _bundled_presets():
        if normalized in {_normalize_name(preset.key), _normalize_name(preset.name)}:
            return preset

    available = ", ".join(preset.key for preset in _bundled_presets())
    raise PresetNotFoundError(
        f"Unknown preset {name!r}. Available presets: {available}"
    )
