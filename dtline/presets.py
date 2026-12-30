"""Preset, aspect ratio, and negative prompt loading from settings/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple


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

SAMPLER_NAME_TO_ID = {v: k for k, v in SAMPLER_ID_TO_NAME.items()}


class AspectRatio(NamedTuple):
    label: str
    width: int
    height: int
    original: str


def _normalize_sampler(sampler_value) -> str:
    if isinstance(sampler_value, str):
        return sampler_value
    elif isinstance(sampler_value, int):
        return SAMPLER_ID_TO_NAME.get(sampler_value, "Euler A Trailing")
    else:
        return "Euler A Trailing"


class Preset:
    def __init__(self, name: str, data: dict, source_path: Path | None = None):
        self.name = name
        self.data = data
        self.source_path = source_path

    @property
    def description(self) -> str:
        return self.data.get("description", "")

    @property
    def base_resolution(self) -> int:
        return self.data.get("base_resolution", 1024)

    @property
    def recommended_steps(self) -> int:
        return self.data.get("steps", self.data.get("recommended_steps", 16))

    @property
    def recommended_cfg(self) -> float:
        return self.data.get("guidanceScale", self.data.get("recommended_cfg", 5.0))

    @property
    def sampler(self) -> str:
        return _normalize_sampler(self.data.get("sampler", 10))

    @property
    def shift(self) -> float:
        return float(self.data.get("shift", 1.0))

    @property
    def resolution_dependent_shift(self) -> bool:
        return bool(self.data.get("resolutionDependentShift", self.data.get("resolution_dependent_shift", False)))

    @property
    def clip_skip(self) -> int:
        return int(self.data.get("clip_skip", 1))

    @property
    def seed_mode(self) -> int:
        return int(self.data.get("seedMode", 2))

    @property
    def tea_cache(self) -> bool:
        return bool(self.data.get("teaCache", False))

    @property
    def refiner_model(self) -> str:
        return str(self.data.get("refinerModel", self.data.get("refiner_model", "")) or "")

    @property
    def refiner_start(self) -> float:
        return float(self.data.get("refinerStart", self.data.get("refiner_start", 0.85)))

    @property
    def loras(self) -> list:
        return self.data.get("loras", [])

    @property
    def controls(self) -> list:
        return self.data.get("controls", [])

    @property
    def num_frames(self) -> int:
        return int(self.data.get("num_frames", self.data.get("numFrames", 1)))

    @property
    def width(self) -> int:
        return int(self.data.get("width", 0))

    @property
    def height(self) -> int:
        return int(self.data.get("height", 0))

    @property
    def hires_fix(self) -> bool:
        return bool(self.data.get("hiresFix", self.data.get("hires_fix", False)))

    @property
    def hires_fix_start_width(self) -> int:
        return int(self.data.get("hires_fix_start_width", self.data.get("hiresFixWidth", 0)))

    @property
    def hires_fix_start_height(self) -> int:
        return int(self.data.get("hires_fix_start_height", self.data.get("hiresFixHeight", 0)))

    @property
    def hires_fix_strength(self) -> float:
        return float(self.data.get("hires_fix_strength", self.data.get("hiresFixStrength", 0.7)))

    @property
    def stochastic_sampling_gamma(self) -> float:
        return float(self.data.get("stochastic_sampling_gamma", self.data.get("stochasticSamplingGamma", 0.3)))

    @property
    def compression_artifacts(self) -> str:
        # Returns the string name; client converts to int enum
        return self.data.get("compression_artifacts", self.data.get("compressionArtifacts", "disabled"))

    @property
    def compression_artifacts_quality(self) -> float:
        return float(self.data.get("compression_artifacts_quality", self.data.get("compressionArtifactsQuality", 43.1)))

    @property
    def expand_prompt_to_json(self) -> bool:
        return bool(self.data.get("expandPromptToJson", self.data.get("expand_prompt_to_json", False)))

    @property
    def tiled_decoding(self) -> bool:
        return bool(self.data.get("tiledDecoding", self.data.get("tiled_decoding", False)))

    @property
    def tiled_diffusion(self) -> bool:
        return bool(self.data.get("tiledDiffusion", self.data.get("tiled_diffusion", False)))

    @property
    def decoding_tile_width(self) -> int:
        return int(self.data.get("decodingTileWidth", self.data.get("decoding_tile_width", 0)))

    @property
    def decoding_tile_height(self) -> int:
        return int(self.data.get("decodingTileHeight", self.data.get("decoding_tile_height", 0)))

    @property
    def decoding_tile_overlap(self) -> int:
        return int(self.data.get("decodingTileOverlap", self.data.get("decoding_tile_overlap", 0)))

    @property
    def shift_for_audio(self) -> float:
        return float(self.data.get("shiftForAudio", self.data.get("shift_for_audio", 0)))

    @property
    def uses_sol_attention(self) -> bool:
        return bool(self.data.get("usesSolAttention", self.data.get("uses_sol_attention", False)))

    @property
    def sol_attention_start(self) -> int:
        return int(self.data.get("solAttentionStart", self.data.get("sol_attention_start", 0)))

    @property
    def sol_attention_tau(self) -> float:
        return float(self.data.get("solAttentionTau", self.data.get("sol_attention_tau", 0)))

    @property
    def color_calibration(self) -> int:
        """ColorCalibration enum: Disabled=0, Lab=1. DT export uses string names."""
        raw = self.data.get("colorCalibration", self.data.get("color_calibration", "none"))
        if isinstance(raw, int):
            return raw
        mapping = {"none": 0, "disabled": 0, "lab": 1}
        return mapping.get(str(raw).lower(), 0)

    @property
    def tea_cache_start(self) -> int:
        return int(self.data.get("teaCacheStart", self.data.get("tea_cache_start", 5)))

    @property
    def tea_cache_end(self) -> int:
        return int(self.data.get("teaCacheEnd", self.data.get("tea_cache_end", -1)))

    @property
    def tea_cache_threshold(self) -> float:
        return float(self.data.get("teaCacheThreshold", self.data.get("tea_cache_threshold", 0.2)))

    @property
    def tea_cache_max_skip_steps(self) -> int:
        return int(self.data.get("teaCacheMaxSkipSteps", self.data.get("tea_cache_max_skip_steps", 3)))

    @property
    def guidance_embed(self) -> float:
        return float(self.data.get("guidanceEmbed", self.data.get("guidance_embed", 0)))

    @property
    def speed_up_with_guidance_embed(self) -> bool:
        return bool(self.data.get("speedUpWithGuidanceEmbed", self.data.get("speed_up_with_guidance_embed", True)))

    @property
    def t5_text_encoder(self) -> bool:
        return bool(self.data.get("t5TextEncoder", self.data.get("t5_text_encoder", True)))

    @property
    def image_prior_steps(self) -> int:
        return int(self.data.get("imagePriorSteps", self.data.get("image_prior_steps", 5)))

    @property
    def causal_inference_pad(self) -> int:
        return int(self.data.get("causalInferencePad", self.data.get("causal_inference_pad", 0)))

    @property
    def prompt_expander(self) -> str:
        return self.data.get("prompt_expander_system", "")

    @property
    def llm(self) -> dict:
        """Recommended prompt-expander sampling settings (metadata only).

        Accepts camelCase or snake_case keys; normalized via the connector's
        image_metadata.normalize_llm so the block matches what build_metadata()
        records. dtline never calls an LLM itself.
        """
        raw = self.data.get("llm")
        if not raw:
            return {}
        try:
            import sys

            connector_dir = Path(__file__).parent.parent / "DTgRPCconnector"
            if str(connector_dir) not in sys.path:
                sys.path.insert(0, str(connector_dir))
            from image_metadata import normalize_llm

            return normalize_llm(raw)
        except Exception:
            return dict(raw) if isinstance(raw, dict) else {}

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "base_resolution": self.base_resolution,
            "recommended_steps": self.recommended_steps,
            "recommended_cfg": self.recommended_cfg,
            "sampler": self.sampler,
            "shift": self.shift,
            "resolution_dependent_shift": self.resolution_dependent_shift,
            "clip_skip": self.clip_skip,
            "seed_mode": self.seed_mode,
            "tea_cache": self.tea_cache,
            "loras": self.loras,
            "controls": self.controls,
            "prompt_expander": self.prompt_expander,
            "llm": self.llm,
            "num_frames": self.num_frames,
            "hires_fix": self.hires_fix,
            "hires_fix_start_width": self.hires_fix_start_width,
            "hires_fix_start_height": self.hires_fix_start_height,
            "hires_fix_strength": self.hires_fix_strength,
            "stochastic_sampling_gamma": self.stochastic_sampling_gamma,
            "compression_artifacts": self.compression_artifacts,
            "compression_artifacts_quality": self.compression_artifacts_quality,
            "expand_prompt_to_json": self.expand_prompt_to_json,
            "tiled_decoding": self.tiled_decoding,
            "tiled_diffusion": self.tiled_diffusion,
            "decoding_tile_width": self.decoding_tile_width,
            "decoding_tile_height": self.decoding_tile_height,
            "decoding_tile_overlap": self.decoding_tile_overlap,
            "shift_for_audio": self.shift_for_audio,
            "uses_sol_attention": self.uses_sol_attention,
            "sol_attention_start": self.sol_attention_start,
            "sol_attention_tau": self.sol_attention_tau,
            "color_calibration": self.color_calibration,
            "tea_cache_start": self.tea_cache_start,
            "tea_cache_end": self.tea_cache_end,
            "tea_cache_threshold": self.tea_cache_threshold,
            "tea_cache_max_skip_steps": self.tea_cache_max_skip_steps,
            "guidance_embed": self.guidance_embed,
            "speed_up_with_guidance_embed": self.speed_up_with_guidance_embed,
            "t5_text_encoder": self.t5_text_encoder,
            "image_prior_steps": self.image_prior_steps,
            "causal_inference_pad": self.causal_inference_pad,
        }


class NegativePrompt:
    def __init__(self, name: str, data: dict, source_path: Path | None = None):
        self.name = name
        self.data = data
        self.source_path = source_path

    @property
    def negative_prompt(self) -> str:
        return self.data.get("negative_prompt", "")

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "negative_prompt": self.negative_prompt,
        }


class PresetManager:
    def __init__(self, settings_dir: Path | None = None):
        if settings_dir is None:
            settings_dir = Path(__file__).parent.parent / "settings"
        self.settings_dir = settings_dir
        self.presets_dir = settings_dir / "presets"
        self.negative_prompts_dir = settings_dir / "negative_prompts"
        self.aspect_ratio_file = settings_dir / "aspectratio.txt"

        self._presets_cache: dict[str, Preset] | None = None
        self._negative_prompts_cache: dict[str, NegativePrompt] | None = None
        self._aspect_ratios_cache: list[AspectRatio] | None = None

    def _load_presets(self) -> dict[str, Preset]:
        presets = {}
        if not self.presets_dir.exists():
            return presets
        for filepath in self.presets_dir.glob("*.json"):
            try:
                with open(filepath) as f:
                    data = json.load(f)
                name = data.get("name", filepath.stem)
                presets[name] = Preset(name, data, filepath)
                presets[filepath.stem] = Preset(name, data, filepath)
            except Exception:
                pass
        return presets

    def _load_negative_prompts(self) -> dict[str, NegativePrompt]:
        prompts = {}
        if not self.negative_prompts_dir.exists():
            return prompts
        for filepath in self.negative_prompts_dir.glob("*.json"):
            try:
                with open(filepath) as f:
                    data = json.load(f)
                name = data.get("name", filepath.stem)
                prompts[name] = NegativePrompt(name, data, filepath)
            except Exception:
                pass
        return prompts

    def _load_aspect_ratios(self, base_resolution: int = 1024) -> list[AspectRatio]:
        ratios = []
        scale_factor = base_resolution / 1024.0
        if not self.aspect_ratio_file.exists():
            return [
                AspectRatio("1:1 1024x1024", 1024, 1024, "1:1 1024x1024"),
            ]
        for line in self.aspect_ratio_file.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                label = parts[0]
                dimensions = parts[1]
                if "x" in dimensions:
                    try:
                        w, h = dimensions.split("x")
                        w = int(int(w) * scale_factor)
                        h = int(int(h) * scale_factor)
                        display = f"{label} {w}x{h}"
                        ratios.append(AspectRatio(display, w, h, line))
                    except ValueError:
                        continue
        return ratios

    def get_preset(self, name: str) -> Preset | None:
        if self._presets_cache is None:
            self._presets_cache = self._load_presets()
        preset = self._presets_cache.get(name)
        if preset:
            return preset
        for p in self._presets_cache.values():
            if name.lower() in p.name.lower() or p.name.lower() in name.lower():
                return p
        return None

    def get_negative_prompt(self, name: str) -> NegativePrompt | None:
        if self._negative_prompts_cache is None:
            self._negative_prompts_cache = self._load_negative_prompts()
        prompt = self._negative_prompts_cache.get(name)
        if prompt:
            return prompt
        for p in self._negative_prompts_cache.values():
            if name.lower() in p.name.lower() or p.name.lower() in name.lower():
                return p
        return None

    def get_aspect_ratio(self, identifier: str | None) -> AspectRatio | None:
        if identifier is None:
            return None
        if self._aspect_ratios_cache is None:
            self._aspect_ratios_cache = self._load_aspect_ratios()
        for ar in self._aspect_ratios_cache:
            if identifier in ar.label or identifier == ar.original:
                return ar
        return None

    def list_presets(self) -> list[Preset]:
        if self._presets_cache is None:
            self._presets_cache = self._load_presets()
        seen = set()
        result = []
        for p in self._presets_cache.values():
            if p.name not in seen:
                seen.add(p.name)
                result.append(p)
        return result

    def list_negative_prompts(self) -> list[NegativePrompt]:
        if self._negative_prompts_cache is None:
            self._negative_prompts_cache = self._load_negative_prompts()
        seen = set()
        result = []
        for p in self._negative_prompts_cache.values():
            if p.name not in seen:
                seen.add(p.name)
                result.append(p)
        return result

    def list_aspect_ratios(self, base_resolution: int = 1024) -> list[AspectRatio]:
        if (
            self._aspect_ratios_cache is None
            or self._aspect_ratios_cache[0].width != base_resolution
        ):
            self._aspect_ratios_cache = self._load_aspect_ratios(base_resolution)
        return self._aspect_ratios_cache
