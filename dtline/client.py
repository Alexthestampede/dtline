"""Wrapper around DrawThingsClient with error handling and dtline-specific logic."""

from __future__ import annotations

import sys
import time
import random
import os
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from typing import Any, Callable, Optional

sys.path.insert(0, str(Path(__file__).parent.parent / "DTgRPCconnector"))

from drawthings_client import (
    DrawThingsClient,
    ImageGenerationConfig,
    LoRAConfig,
    ReferenceImage,
)
from tensor_decoder import tensor_to_pil

from . import __version__
from .errors import (
    DtlineError,
    connection_error,
    auth_error,
    model_not_found,
    generation_error,
    invalid_config,
    image_not_found,
    server_busy,
)
from .presets import PresetManager, SAMPLER_NAME_TO_ID


class ProgressTracker:
    def __init__(self, total_steps: int, verbose: bool = False):
        self.total_steps = total_steps
        self.verbose = verbose
        self.current_step = 0
        self.start_time = time.time()
        self._bar_width = 30

    def update(self, stage: str, step: int) -> None:
        self.current_step = step
        if self.verbose:
            pct = step / self.total_steps if self.total_steps > 0 else 0
            filled = int(self._bar_width * pct)
            bar = "█" * filled + "░" * (self._bar_width - filled)
            elapsed = time.time() - self.start_time
            sys.stderr.write(
                f"\r[sampling] {bar} {step}/{self.total_steps} steps | {elapsed:.1f}s    "
            )
            sys.stderr.flush()

    def finish(self) -> None:
        if self.verbose:
            sys.stderr.write("\n")
            sys.stderr.flush()


class DtlineClient:
    def __init__(
        self,
        server: str,
        insecure: bool = False,
        verify_ssl: bool = False,
        ssl_cert_path: str | None = None,
    ):
        self.server = server
        self.insecure = insecure
        self.verify_ssl = verify_ssl
        self.ssl_cert_path = ssl_cert_path
        self._client: DrawThingsClient | None = None
        self._preset_manager = PresetManager()
        self._model_cache: dict[str, list[dict]] | None = None
        self._lora_cache: list[dict] | None = None

    def _fetch_model_metadata(self) -> dict[str, list[dict]]:
        if self._model_cache is not None:
            return self._model_cache
        try:
            import json

            client = self._get_client()
            response = client.echo("list_files")
            if response.HasField("override"):
                self._model_cache = json.loads(response.override.models)
            else:
                self._model_cache = []
        except Exception:
            self._model_cache = []
        return self._model_cache

    def _fetch_lora_metadata(self) -> list[dict]:
        """Fetch LoRA metadata from override.loras (separate from model metadata)."""
        if self._lora_cache is not None:
            return self._lora_cache
        try:
            import json

            client = self._get_client()
            response = client.echo("list_files")
            if response.HasField("override"):
                self._lora_cache = (
                    json.loads(response.override.loras)
                    if response.override.loras
                    else []
                )
            else:
                self._lora_cache = []
        except Exception:
            self._lora_cache = []
        return self._lora_cache

    def _resolve_model_name(self, model_name: str) -> str:
        metadata = self._fetch_model_metadata()
        # Exact display-name / filename match first
        for m in metadata:
            if m.get("name") == model_name or m.get("file") == model_name:
                return m.get("file", model_name)
        # Fuzzy match: bracketed qualifiers and quants make exact names brittle
        # ("LTX-2.3 22B [distilled] (6-bit)" vs "[distilled] 1.1 (6-bit)").
        # Normalize both sides and match on a shared leading segment.
        from .community_models import _display_core, _common_head, _file_core

        want_display = _display_core(model_name)
        want_file = _file_core(model_name)
        if want_display or want_file:
            best = None

            def have_variants(m):
                return (
                    _display_core(m.get("name", "")),
                    _file_core(m.get("file", "")),
                )

            def strength_of(want, have):
                """0=none, 1=strong fuzzy (containment), 2=exact."""
                if not want or not have:
                    return 0
                if want == have:
                    return 2
                head = _common_head(want, have)
                # family-prefix containment only: want fully contained at the
                # front of have ('ltx2322b' ⊂ 'ltx2322bdistilled11') or vice
                # versa. A bare common segment >= N is NOT enough: it glues
                # unrelated family members (qwen_image_1.0 -> 2.1 Turbo).
                if head == want or head == have:
                    return 1
                return 0

            for m in metadata:
                hn, hf = have_variants(m)
                s = max(strength_of(want_display, hn), strength_of(want_display, hf),
                        strength_of(want_file, hn), strength_of(want_file, hf))
                if s:
                    score = (s, len(_common_head(want_display, hn)), m.get("name", ""))
                    if best is None or score > best[0]:
                        best = (score, m)
            if best:
                resolved = best[1].get("file", model_name)
                if best[1].get("name") != model_name:
                    print(
                        f"NOTE: '{model_name}' matched server model "
                        f"'{best[1].get('name')}' (fuzzy model-name match).",
                        file=sys.stderr,
                    )
                return resolved
            if best:
                resolved = best[1].get("file", model_name)
                if best[1].get("name") != model_name:
                    print(
                        f"NOTE: '{model_name}' matched server model "
                        f"'{best[1].get('name')}' (fuzzy model-name match).",
                        file=sys.stderr,
                    )
                return resolved
        print(
            f"WARNING: Model '{model_name}' not found on server. Check "
            f"`dtline list-models` — wrong names can crash the server.",
            file=sys.stderr,
        )
        return model_name

    def _resolve_lora_name(self, lora_name: str) -> str:
        """Resolve LoRA display name to filename.

        LoRA metadata lives in override.loras (separate from override.models).
        Names that already end in .ckpt/.safetensors are passed through as
        direct filenames. Unknown names are passed through with a warning:
        the server drops unrecognized LoRAs silently.
        """
        loras = self._fetch_lora_metadata()
        for l in loras:
            if l.get("name") == lora_name or l.get("file") == lora_name:
                return l.get("file", lora_name)
        if not lora_name.endswith((".ckpt", ".safetensors")):
            print(
                f"WARNING: LoRA '{lora_name}' not found on server — unknown LoRA "
                f"names are dropped silently by the server. Check "
                f"`dtline list-models` for exact filenames.",
                file=sys.stderr,
            )
        return lora_name

    def _get_model_latent_size(self, model_filename: str) -> int:
        """Get the latent size for a model. SDXL models have latent_size=128."""
        metadata = self._fetch_model_metadata()
        for m in metadata:
            if m.get("file") == model_filename or m.get("name") == model_filename:
                default_scale = m.get("default_scale")
                if default_scale:
                    return 1024 // default_scale
        return 64  # Default SD 1.5 latent size

    def _get_client(self) -> DrawThingsClient:
        if self._client is None:
            self._client = DrawThingsClient(
                server_address=self.server,
                insecure=self.insecure,
                verify_ssl=self.verify_ssl,
                ssl_cert_path=self.ssl_cert_path,
            )
        return self._client

    def close(self) -> None:
        if self._client:
            self._client.close()
            self._client = None

    @staticmethod
    def _resolve_output_target(output_name: str | None, out_dir: Path, timestamp: str, seed: int) -> Path | None:
        """Resolve --output to a target path.

        Accepts a full path, a bare filename, a directory (auto-name inside),
        or a extensionless stem (suffix added later per output type).
        """
        if not output_name:
            return None
        target = Path(output_name).expanduser()
        if target.suffix == "" and target.exists() and target.is_dir():
            target = target / f"dtline_{timestamp}_{seed}"
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    @staticmethod
    def _save_png_with_metadata(pil_img, filepath: Path, metadata: dict) -> None:
        """Save a PNG with two metadata chunks:

        - 'parameters': A1111-style human/ecosystem-readable generation info
        - 'dtline': structured JSON blob for programmatic access by agents
        """
        import json as _json

        from PIL import PngImagePlugin

        # A1111-style 'parameters' text chunk
        params_lines = [metadata.get("prompt", metadata.get("instruction", ""))]
        if metadata.get("negative_prompt"):
            params_lines.append(f"Negative prompt: {metadata['negative_prompt']}")
        settings_bits = []
        if metadata.get("model"):
            settings_bits.append(metadata["model"])
        if metadata.get("size_label"):
            settings_bits.append(metadata["size_label"])
        if metadata.get("steps") is not None:
            settings_bits.append(f"Steps: {metadata['steps']}")
        if metadata.get("scheduler"):
            settings_bits.append(f"Sampler: {metadata['scheduler']}")
        if metadata.get("cfg") is not None:
            settings_bits.append(f"CFG scale: {metadata['cfg']}")
        if metadata.get("seed") is not None:
            settings_bits.append(f"Seed: {metadata['seed']}")
        if metadata.get("strength") is not None:
            settings_bits.append(f"Strength: {metadata['strength']}")
        if metadata.get("loras"):
            lora_list = metadata["loras"]
            settings_bits.append(
                "LoRA: " + ", ".join(
                    f"{n}:{w}" if isinstance(w, (int, float)) else str(n)
                    for n, w in lora_list
                )
            )
        params_lines.append(", ".join(settings_bits))

        png_info = PngImagePlugin.PngInfo()
        png_info.add_text("parameters", "\n".join(params_lines))
        png_info.add_text("dtline", _json.dumps(metadata, indent=2, default=str))

        pil_img.save(filepath, "PNG", pnginfo=png_info)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def connect(self) -> None:
        try:
            client = self._get_client()
            client.echo("dtline")
        except Exception as e:
            error_str = str(e).lower()
            if "ssl" in error_str or "tls" in error_str or "certificate" in error_str:
                raise auth_error(
                    "TLS/SSL connection failed",
                    "If using a self-signed certificate, ensure root_ca.crt is available. "
                    "Try: --ssl-cert ~/.local/dtline/root_ca.crt or --insecure",
                ) from e
            elif "connection refused" in error_str or "failed to connect" in error_str:
                raise connection_error(str(e)) from e
            else:
                raise connection_error(str(e)) from e

    def list_models(self) -> tuple[list[str], list[str]]:
        try:
            client = self._get_client()
            response = client.echo("list_models")
            models = []
            loras = []

            if response.HasField("override"):
                import json

                try:
                    models_data = (
                        json.loads(response.override.models)
                        if response.override.models
                        else []
                    )
                    loras_data = (
                        json.loads(response.override.loras)
                        if response.override.loras
                        else []
                    )

                    for m in models_data:
                        if m.get("file"):
                            models.append(m.get("name", m["file"]))

                    for l in loras_data:
                        if l.get("file"):
                            loras.append(l.get("name", l["file"]))
                except (json.JSONDecodeError, AttributeError):
                    pass

            if not models and response.files:
                for filename in response.files:
                    lower = filename.lower()
                    if ".ckpt" in lower or ".safetensors" in lower:
                        if "lora" not in lower:
                            models.append(filename)
                        else:
                            loras.append(filename)

            return sorted(models), sorted(loras)
        except Exception as e:
            raise connection_error(str(e)) from e

    def get_model_info(self, model_name: str) -> dict:
        """Return server metadata for a model.

        Surfaces the fields that distinguish model families/versions — e.g.
        Anima 1.x is `cosmos2.5_2b` while Anima 2.9 is `cosmos2.5_2.9b`
        (same VAE and text encoder, so `version` is the discriminator).
        """
        resolved = self._resolve_model_name(model_name)
        for m in self._fetch_model_metadata():
            if m.get("file") in (resolved, model_name) or m.get("name") in (model_name, resolved):
                info = {k: v for k, v in m.items() if k != "converted"}
                note = info.get("note")
                if isinstance(note, str) and len(note) > 400:
                    info["note"] = note[:400] + "…"
                # Put the discriminating fields first, then everything else
                priority = ["name", "file", "version", "modifier", "default_scale",
                            "autoencoder", "text_encoder", "frames_per_second", "note"]
                ordered = {k: info[k] for k in priority if k in info}
                ordered.update({k: v for k, v in info.items() if k not in ordered})
                return ordered
        # Fall back to the flat listing (files can exist on disk unregistered)
        models, _ = self.list_models()
        if model_name in models or resolved != model_name:
            return {"name": model_name, "available": True}
        raise model_not_found(model_name)

    def generate(
        self,
        prompt: str,
        model: str,
        steps: int,
        cfg: float,
        scheduler: str,
        width: int,
        height: int,
        seed: int | None = None,
        negative_prompt: str = "",
        input_image: str | None = None,
        mask_image: str | None = None,
        loras: list[tuple[str, float]] | None = None,
        controls: list[dict] | None = None,
        shift: float = 1.0,
        clip_skip: int = 1,
        seed_mode: int = 2,
        tea_cache: bool = False,
        hires_fix: bool = False,
        hires_fix_start_width: int = 0,
        hires_fix_start_height: int = 0,
        hires_fix_strength: float = 0.7,
        num_frames: int = 1,
        stochastic_sampling_gamma: float = 0.3,
        compression_artifacts: int = 0,
        compression_artifacts_quality: float = 43.1,
        expand_prompt_to_json: bool = False,
        tiled_decoding: bool = False,
        tiled_diffusion: bool = False,
        decoding_tile_width: int = 0,
        decoding_tile_height: int = 0,
        decoding_tile_overlap: int = 0,
        shift_for_audio: float = 3.0,
        uses_sol_attention: bool = False,
        sol_attention_start: int = 2,
        sol_attention_tau: float = 0.5,
        color_calibration: int = 0,
        tea_cache_start: int = 5,
        tea_cache_end: int = -1,
        tea_cache_threshold: float = 0.2,
        tea_cache_max_skip_steps: int = 3,
        guidance_embed: float = 0.0,
        speed_up_with_guidance_embed: bool = True,
        t5_text_encoder: bool = True,
        image_prior_steps: int = 5,
        causal_inference_pad: int = 0,
        progress_callback: Callable[[str, int], None] | None = None,
        verbose: bool = False,
        output_dir: str | None = None,
        output_name: str | None = None,
        preset_name: str | None = None,
    ) -> tuple[list[Path], dict]:
        if seed is None:
            seed = random.randint(0, 2**32 - 1)

        # Validate video frame range (Draw Things: 8+1=9 up to 257 frames)
        if num_frames > 1 and not (9 <= num_frames <= 257):
            raise invalid_config(
                f"num_frames must be 9-257 for video generation (got {num_frames})"
            )

        model_filename = self._resolve_model_name(model)

        if loras:
            lora_configs = [
                LoRAConfig(file=self._resolve_lora_name(name), weight=weight) for name, weight in loras
            ]
        else:
            lora_configs = []

        config = ImageGenerationConfig(
            model=model_filename,
            steps=steps,
            width=width,
            height=height,
            cfg_scale=cfg,
            scheduler=scheduler,
            seed=seed,
            shift=shift,
            clip_skip=clip_skip,
            seed_mode=seed_mode,
            tea_cache=tea_cache,
            hires_fix=hires_fix,
            hires_fix_start_width=hires_fix_start_width // 64,
            hires_fix_start_height=hires_fix_start_height // 64,
            hires_fix_strength=hires_fix_strength,
            loras=lora_configs,
            batch_count=1,
            batch_size=1,
            num_frames=num_frames,
            stochastic_sampling_gamma=stochastic_sampling_gamma,
        )
        if compression_artifacts:
            config.compression_artifacts = compression_artifacts
            config.compression_artifacts_quality = compression_artifacts_quality
        if expand_prompt_to_json:
            config.expand_prompt_to_json = True
        if tiled_decoding:
            config.tiled_decoding = True
            # Config tile dims are in scale units (64px); presets carry pixels
            if decoding_tile_width:
                config.decoding_tile_width = decoding_tile_width // 64
            if decoding_tile_height:
                config.decoding_tile_height = decoding_tile_height // 64
            if decoding_tile_overlap:
                config.decoding_tile_overlap = decoding_tile_overlap // 64
        if tiled_diffusion:
            config.tiled_diffusion = True
        if shift_for_audio:
            config.shift_for_audio = shift_for_audio
        if uses_sol_attention:
            config.uses_sol_attention = True
            config.sol_attention_start = sol_attention_start
            config.sol_attention_tau = sol_attention_tau
        if color_calibration:
            config.color_calibration = color_calibration
        if tea_cache:
            config.tea_cache_start = tea_cache_start
            config.tea_cache_end = tea_cache_end
            config.tea_cache_threshold = tea_cache_threshold
            config.tea_cache_max_skip_steps = tea_cache_max_skip_steps
        if guidance_embed:
            config.guidance_embed = guidance_embed
            config.speed_up_with_guidance_embed = speed_up_with_guidance_embed
        if not t5_text_encoder:
            config.t5_text_encoder = False
        config.image_prior_steps = image_prior_steps
        if causal_inference_pad:
            config.causal_inference_pad = causal_inference_pad

        # SDXL conditioning: only set original/target dimensions for SDXL models (latent_size=128)
        latent_size = self._get_model_latent_size(model_filename)
        if latent_size == 128:  # SDXL models
            config.original_image_width = width
            config.original_image_height = height
            config.target_image_width = width
            config.target_image_height = height

        if hires_fix:
            config.original_image_width = width
            config.original_image_height = height
            config.target_image_width = width
            config.target_image_height = height

        if input_image:
            input_path = Path(input_image)
            if not input_path.exists():
                raise image_not_found(str(input_path))

        if mask_image:
            mask_path = Path(mask_image)
            if not mask_path.exists():
                raise image_not_found(str(mask_path))

        try:
            client = self._get_client()
            tracker = ProgressTracker(steps, verbose=verbose)

            def progress_wrapper(stage: str, step: int):
                tracker.update(stage, step)
                if progress_callback:
                    progress_callback(stage, step)

            is_video = num_frames > 1

            if is_video:
                result = client.generate_media(
                    prompt=prompt,
                    config=config,
                    negative_prompt=negative_prompt,
                    input_image=input_image,
                    mask_image=mask_image,
                    progress_callback=progress_wrapper,
                )
                generated_images = result.images
                # Audio chunks are fpzip-compressed CCV tensors; save_video()
                # decodes and sanitizes them itself.
                generated_audio = list(result.audio) if result.audio else None
            else:
                generated_images = client.generate_image(
                    prompt=prompt,
                    config=config,
                    negative_prompt=negative_prompt,
                    input_image=input_image,
                    mask_image=mask_image,
                    progress_callback=progress_wrapper,
                )
                generated_audio = None

            tracker.finish()

            if not generated_images:
                raise generation_error("No images were returned from the server")

            out_dir = Path(output_dir) if output_dir else Path("outputs")
            out_dir.mkdir(parents=True, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")

            # Resolve output target: --output may be a full path, a directory,
            # or a bare filename. None means auto-name in out_dir.
            target = self._resolve_output_target(output_name, out_dir, timestamp, seed)

            # Base metadata for embedding in PNGs and returning to caller
            metadata = {
                "model": model,
                "model_file": model_filename,
                "steps": steps,
                "cfg": cfg,
                "scheduler": scheduler,
                "width": width,
                "height": height,
                "seed": seed,
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "clip_skip": clip_skip,
                "shift": shift,
                "dtline_version": __version__,
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            if preset_name:
                metadata["preset"] = preset_name
            if lora_configs:
                metadata["loras"] = [
                    {"file": lc.file, "weight": lc.weight} for lc in lora_configs
                ]
            if hires_fix:
                metadata["hires_fix"] = True

            image_metadata = {
                **metadata,
                "size_label": f"{width}x{height}",
            }

            if is_video:
                # save_video() decodes CCV tensor frames itself (and flattens
                # RGBA to RGB for the video codec); pass them straight through.
                # LTX video models output at a fixed 25 fps; H3 family is 24 fps
                # with 32 kHz stereo audio; other video models default to 24 kHz.
                model_lower = model_filename.lower()
                is_ltx = "ltx" in model_lower
                actual_fps = 25 if is_ltx else 24
                if is_ltx:
                    audio_sample_rate = 48000
                elif "minimax_h3" in model_lower or "fast_h3" in model_lower or "fasth3" in model_lower:
                    audio_sample_rate = 32000
                else:
                    audio_sample_rate = 24000

                filename = f"dtline_video_{timestamp}_{seed}.mp4"
                filepath = target if target is not None else out_dir / filename
                if filepath.suffix == "":
                    filepath = filepath.with_suffix(".mp4")
                client.save_video(
                    frames=generated_images,
                    output_path=str(filepath),
                    fps=actual_fps,
                    audio=generated_audio,
                    audio_sample_rate=audio_sample_rate,
                )
                output_paths = [filepath]
            else:
                output_paths = []
                for i, image_data in enumerate(generated_images):
                    buffer = StringIO()
                    with redirect_stdout(buffer), redirect_stderr(buffer):
                        pil_img = tensor_to_pil(image_data)
                    if target is not None:
                        if len(generated_images) == 1:
                            filename = target.name
                            filepath = target if target.suffix else target.with_suffix(".png")
                        else:
                            stem = target.stem if target.suffix else str(target)
                            suffix = target.suffix if target.suffix else ".png"
                            filepath = target.parent / f"{stem}_{i + 1}{suffix}"
                    else:
                        filename = f"dtline_{timestamp}_{seed}_{i + 1}.png"
                        filepath = out_dir / filename
                    self._save_png_with_metadata(pil_img, filepath, image_metadata)
                    output_paths.append(filepath)

            metadata["duration_seconds"] = time.time() - tracker.start_time
            if is_video:
                metadata["num_frames"] = num_frames
                metadata["video"] = str(output_paths[0])
                if generated_audio:
                    metadata["audio"] = True

            return output_paths, metadata

        except DtlineError:
            raise
        except Exception as e:
            error_str = str(e).lower()
            if "connection" in error_str or "refused" in error_str:
                raise connection_error(str(e)) from e
            elif "ssl" in error_str or "tls" in error_str or "certificate" in error_str:
                raise auth_error("TLS error during generation", str(e)) from e
            else:
                raise generation_error(str(e)) from e

    def apply_preset(
        self,
        preset_name: str,
        base_resolution: int = 1024,
    ) -> dict:
        preset = self._preset_manager.get_preset(preset_name)
        if not preset:
            from .errors import preset_not_found

            raise preset_not_found(preset_name)

        return {
            "steps": preset.recommended_steps,
            "cfg": preset.recommended_cfg,
            "scheduler": preset.sampler,
            "shift": preset.shift,
            "resolution_dependent_shift": preset.resolution_dependent_shift,
            "clip_skip": preset.clip_skip,
            "seed_mode": preset.seed_mode,
            "tea_cache": preset.tea_cache,
            "base_resolution": preset.base_resolution,
        }

    def _is_edit_model(self, model_name: str) -> bool:
        """Check if a model is an edit/kontext model that requires strength=1.0.

        Edit models include:
        - Flux Klein (kontext models)
        - Qwen Image Edit / Qwen Image 2.1 (modifier 'kontext' in server metadata)
        - InstructPix2Pix models
        - Other reference-based edit models
        """
        name_lower = model_name.lower()
        edit_keywords = [
            "klein",
            "kontext",
            "edit",
            "instruct",
            "pix2pix",
        ]
        if any(keyword in name_lower for keyword in edit_keywords):
            return True
        # Server metadata carries a 'modifier' field (e.g. 'kontext') that
        # names alone miss: "Qwen Image 2.1" is kontext-modified without
        # having any edit keyword in its display name.
        try:
            metadata = self._fetch_model_metadata()
            resolved = self._resolve_model_name(model_name)
            for m in metadata:
                if m.get("file") == resolved:
                    modifier = str(m.get("modifier", "")).lower()
                    return any(k in modifier for k in ("kontext", "edit", "instruct", "pix2pix"))
        except Exception:
            pass
        return False

    def _encode_reference_image(
        self, image_path: str, target_size: int = 1024
    ) -> tuple[bytes, bytes]:
        """Encode a reference image for moodboard/IP-Adapter.

        Args:
            image_path: Path to the reference image
            target_size: Target size for resizing (default 1024)

        Returns:
            Tuple of (image_tensor, sha256_hash)
        """
        from PIL import Image as PILImage
        import hashlib

        img = PILImage.open(image_path)
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Resize if too large (preserving aspect ratio)
        if max(img.size) > target_size:
            ratio = target_size / max(img.size)
            new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
            img = img.resize(new_size, PILImage.Resampling.LANCZOS)

        # Round to 64 pixels
        width = ((img.width + 32) // 64) * 64
        height = ((img.height + 32) // 64) * 64
        if img.size != (width, height):
            img = img.resize((width, height), PILImage.Resampling.LANCZOS)

        # Encode to tensor
        client = self._get_client()
        tensor = client._encode_image(img, width, height)
        sha256 = hashlib.sha256(tensor).digest()

        return tensor, sha256

    def edit(
        self,
        input_image: str,
        instruction: str,
        model: str,
        steps: int,
        cfg: float,
        scheduler: str,
        strength: float | None = None,
        image_guidance_scale: float = 1.5,
        seed: int | None = None,
        negative_prompt: str = "",
        loras: list[tuple[str, float]] | None = None,
        shift: float = 1.0,
        clip_skip: int = 1,
        seed_mode: int = 2,
        tea_cache: bool = False,
        resolution_dependent_shift: bool = False,
        progress_callback: Callable[[str, int], None] | None = None,
        verbose: bool = False,
        output_dir: str | None = None,
        output_name: str | None = None,
        preset_name: str | None = None,
    ) -> tuple[list[Path], dict]:
        """Edit an image using AI instructions (img2img/edit models).

        For edit/kontext models (Klein, Qwen Edit, etc.), strength is automatically
        set to 1.0 regardless of user input, as required by these models.

        Args:
            input_image: Path to input image to edit
            instruction: Text instruction for the edit (e.g., "make it sunset")
            model: Model name/filename to use
            steps: Number of generation steps
            cfg: CFG scale
            scheduler: Scheduler/sampler name
            strength: Edit strength (0.0-1.0). Default is 0.75 for standard img2img,
                     automatically set to 1.0 for edit/kontext models.
            image_guidance_scale: Image guidance for edit models, default 1.5
            seed: Random seed (None for random)
            negative_prompt: Negative prompt
            loras: List of (name, weight) tuples
            shift: Shift parameter
            clip_skip: CLIP skip layers
            seed_mode: Seed mode
            tea_cache: Enable TeaCache
            resolution_dependent_shift: Auto-calculate shift from resolution
            progress_callback: Progress callback
            verbose: Verbose output
            output_dir: Output directory

        Returns:
            Tuple of (list of output paths, metadata dict)
        """
        import math

        if seed is None:
            seed = random.randint(0, 2**32 - 1)

        model_filename = self._resolve_model_name(model)

        # Auto-detect edit models and enforce strength=1.0
        if self._is_edit_model(model_filename):
            effective_strength = 1.0
            if strength is not None and strength != 1.0 and verbose:
                print(
                    f"Note: Edit model detected ({model}), forcing strength=1.0 (was {strength})"
                )
        else:
            effective_strength = strength if strength is not None else 0.75

        # Load and validate input image
        input_path = Path(input_image)
        if not input_path.exists():
            raise image_not_found(str(input_path))

        # Load image to get dimensions
        from PIL import Image as PILImage

        pil_img = PILImage.open(input_path)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")

        # Cap to max resolution (edit models work best at 1024-1536px)
        MAX_EDIT_PIXELS = 2048
        longest_side = max(pil_img.width, pil_img.height)
        if longest_side > MAX_EDIT_PIXELS:
            scale_down = MAX_EDIT_PIXELS / longest_side
            new_w = int(pil_img.width * scale_down)
            new_h = int(pil_img.height * scale_down)
            pil_img = pil_img.resize((new_w, new_h), PILImage.Resampling.LANCZOS)

        # Round to nearest 64 pixels (required for VAE)
        width = ((pil_img.width + 32) // 64) * 64
        height = ((pil_img.height + 32) // 64) * 64

        if pil_img.size != (width, height):
            pil_img = pil_img.resize((width, height), PILImage.Resampling.LANCZOS)

        # Calculate resolution-dependent shift if enabled
        final_shift = float(shift)
        if resolution_dependent_shift:
            resolution_factor = (width * height) / 256
            final_shift = math.exp(
                ((resolution_factor - 256) * (1.15 - 0.5) / (4096 - 256)) + 0.5
            )

        if loras:
            lora_configs = [
                LoRAConfig(file=self._resolve_lora_name(name), weight=weight) for name, weight in loras
            ]
        else:
            lora_configs = []

        # Build generation config
        config = ImageGenerationConfig(
            model=model_filename,
            steps=steps,
            width=width,
            height=height,
            cfg_scale=cfg,
            scheduler=scheduler,
            seed=seed,
            strength=effective_strength,
            image_guidance_scale=image_guidance_scale,
            shift=final_shift,
            clip_skip=clip_skip,
            seed_mode=seed_mode,
            tea_cache=tea_cache,
            resolution_dependent_shift=resolution_dependent_shift,
            loras=lora_configs,
            batch_count=1,
            batch_size=1,
        )

        # Set original/target dimensions for edit models
        config.original_image_width = width
        config.original_image_height = height
        config.target_image_width = width
        config.target_image_height = height

        try:
            client = self._get_client()
            tracker = ProgressTracker(steps, verbose=verbose)

            def progress_wrapper(stage: str, step: int):
                tracker.update(stage, step)
                if progress_callback:
                    progress_callback(stage, step)

            # Encode image and send request
            image_tensor = client._encode_image(pil_img, width, height)
            image_hash = __import__("hashlib").sha256(image_tensor).digest()

            import imageService_pb2

            config_bytes = config.to_flatbuffer()

            request = imageService_pb2.ImageGenerationRequest(
                prompt=instruction,
                negativePrompt=negative_prompt if negative_prompt else "",
                configuration=config_bytes,
                scaleFactor=1,
                user="dtline",
                device=imageService_pb2.LAPTOP,
                chunked=True,
                image=image_hash,
                contents=[image_tensor],
            )

            # Stream response
            generated_images = []
            image_chunks = []

            for response in client.stub.GenerateImage(request):
                # Handle progress signposts
                if response.HasField("currentSignpost"):
                    signpost = response.currentSignpost
                    if signpost.HasField("sampling"):
                        progress_wrapper("Sampling", signpost.sampling.step)
                    elif signpost.HasField("textEncoded"):
                        progress_wrapper("Text Encoded", 0)
                    elif signpost.HasField("imageEncoded"):
                        progress_wrapper("Image Encoded", 0)
                    elif signpost.HasField("imageDecoded"):
                        progress_wrapper("Image Decoded", 0)

                # Handle chunked responses
                if response.generatedImages:
                    for img_data in response.generatedImages:
                        image_chunks.append(img_data)

                    if response.chunkState == imageService_pb2.LAST_CHUNK:
                        if len(image_chunks) > 1:
                            combined = b"".join(image_chunks)
                            generated_images.append(combined)
                        elif len(image_chunks) == 1:
                            generated_images.append(image_chunks[0])
                        image_chunks = []

            tracker.finish()

            if not generated_images:
                raise generation_error("No images were returned from the server")

            out_dir = Path(output_dir) if output_dir else Path("outputs")
            out_dir.mkdir(parents=True, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            target = self._resolve_output_target(output_name, out_dir, timestamp, seed)

            metadata = {
                "model": model,
                "model_file": model_filename,
                "steps": steps,
                "cfg": cfg,
                "scheduler": scheduler,
                "strength": effective_strength,
                "image_guidance_scale": image_guidance_scale,
                "width": width,
                "height": height,
                "seed": seed,
                "instruction": instruction,
                "negative_prompt": negative_prompt,
                "shift": final_shift,
                "dtline_version": __version__,
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            if preset_name:
                metadata["preset"] = preset_name
            if lora_configs:
                metadata["loras"] = [
                    {"file": lc.file, "weight": lc.weight} for lc in lora_configs
                ]

            image_metadata = {
                **metadata,
                "size_label": f"{width}x{height}",
                "prompt": instruction,
            }

            output_paths = []
            for i, image_data in enumerate(generated_images):
                buffer = StringIO()
                with redirect_stdout(buffer), redirect_stderr(buffer):
                    pil_img = tensor_to_pil(image_data)
                if target is not None:
                    if len(generated_images) == 1:
                        filepath = target if target.suffix else target.with_suffix(".png")
                    else:
                        stem = target.stem if target.suffix else str(target)
                        suffix = target.suffix if target.suffix else ".png"
                        filepath = target.parent / f"{stem}_{i + 1}{suffix}"
                else:
                    filename = f"dtline_edit_{timestamp}_{seed}_{i + 1}.png"
                    filepath = out_dir / filename
                self._save_png_with_metadata(pil_img, filepath, image_metadata)
                output_paths.append(filepath)

            metadata["duration_seconds"] = time.time() - tracker.start_time

            return output_paths, metadata

        except DtlineError:
            raise
        except Exception as e:
            error_str = str(e).lower()
            if "connection" in error_str or "refused" in error_str:
                raise connection_error(str(e)) from e
            elif "ssl" in error_str or "tls" in error_str or "certificate" in error_str:
                raise auth_error("TLS error during generation", str(e)) from e
            else:
                raise generation_error(str(e)) from e

    def moodboard(
        self,
        instruction: str,
        model: str,
        reference_images: list[str],
        steps: int,
        cfg: float,
        scheduler: str,
        seed: int | None = None,
        negative_prompt: str = "",
        loras: list[tuple[str, float]] | None = None,
        shift: float = 1.0,
        clip_skip: int = 1,
        seed_mode: int = 2,
        tea_cache: bool = False,
        resolution_dependent_shift: bool = False,
        progress_callback: Callable[[str, int], None] | None = None,
        verbose: bool = False,
        output_dir: str | None = None,
        output_name: str | None = None,
        preset_name: str | None = None,
    ) -> tuple[list[Path], dict]:
        """Generate image using multiple reference images (moodboard/IP-Adapter).

        This combines multiple reference images (person from image 1, suit from image 2,
        background from image 3, etc.) using IP-Adapter Plus for style/composition reference.

        Args:
            instruction: Text instruction combining the references
                       (e.g., "person from image 1 with the suit from image 2")
            model: Model name/filename to use
            reference_images: List of paths to reference images (2-4 recommended)
            steps: Number of generation steps
            cfg: CFG scale
            scheduler: Scheduler/sampler name
            seed: Random seed (None for random)
            negative_prompt: Negative prompt
            loras: List of (name, weight) tuples
            shift: Shift parameter
            clip_skip: CLIP skip layers
            seed_mode: Seed mode
            tea_cache: Enable TeaCache
            resolution_dependent_shift: Auto-calculate shift from resolution
            progress_callback: Progress callback
            verbose: Verbose output
            output_dir: Output directory

        Returns:
            Tuple of (list of output paths, metadata dict)
        """
        import math

        if seed is None:
            seed = random.randint(0, 2**32 - 1)

        model_filename = self._resolve_model_name(model)

        # Validate reference images
        if len(reference_images) < 1:
            raise invalid_config("At least one reference image is required")
        if len(reference_images) > 5:
            raise invalid_config("Maximum 5 reference images supported")

        # Build LoRA configs
        if loras:
            lora_configs = [
                LoRAConfig(file=self._resolve_lora_name(name), weight=weight) for name, weight in loras
            ]
        else:
            lora_configs = []

        # Default size for moodboard (1024x1024 is standard)
        width, height = 1024, 1024

        # Calculate shift
        final_shift = float(shift)
        if resolution_dependent_shift:
            resolution_factor = (width * height) / 256
            final_shift = math.exp(
                ((resolution_factor - 256) * (1.15 - 0.5) / (4096 - 256)) + 0.5
            )

        try:
            client = self._get_client()
            tracker = ProgressTracker(steps, verbose=verbose)

            def progress_wrapper(stage: str, step: int):
                tracker.update(stage, step)
                if progress_callback:
                    progress_callback(stage, step)

            # Build generation config
            config = ImageGenerationConfig(
                model=model_filename,
                steps=steps,
                width=width,
                height=height,
                cfg_scale=cfg,
                scheduler=scheduler,
                seed=seed,
                shift=final_shift,
                clip_skip=clip_skip,
                seed_mode=seed_mode,
                tea_cache=tea_cache,
                resolution_dependent_shift=resolution_dependent_shift,
                loras=lora_configs,
                image_guidance_scale=1.5,
                guidance_embed=3.5,
                t5_text_encoder=True,
                batch_count=1,
                batch_size=1,
            )

            # Build reference images using new DTgRPCconnector ReferenceImage
            reference_image_objects = []
            for img_path in reference_images:
                ref = ReferenceImage(
                    image=img_path,
                    weight=1.0 / len(reference_images),
                    hint_type="shuffle",  # Use "shuffle" for edit models like Klein
                )
                reference_image_objects.append(ref)

            # Use the updated generate_image with reference_images support
            generated_images = client.generate_image(
                prompt=instruction,
                config=config,
                negative_prompt=negative_prompt,
                reference_images=reference_image_objects,
                progress_callback=progress_wrapper,
            )

            if not generated_images:
                raise generation_error("No images were returned from the server")

            out_dir = Path(output_dir) if output_dir else Path("outputs")
            out_dir.mkdir(parents=True, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            target = self._resolve_output_target(output_name, out_dir, timestamp, seed)

            metadata = {
                "model": model,
                "model_file": model_filename,
                "steps": steps,
                "cfg": cfg,
                "scheduler": scheduler,
                "width": width,
                "height": height,
                "seed": seed,
                "reference_images": len(reference_image_objects),
                "instruction": instruction,
                "negative_prompt": negative_prompt,
                "shift": final_shift,
                "dtline_version": __version__,
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            if preset_name:
                metadata["preset"] = preset_name
            if lora_configs:
                metadata["loras"] = [
                    {"file": lc.file, "weight": lc.weight} for lc in lora_configs
                ]

            image_metadata = {
                **metadata,
                "size_label": f"{width}x{height}",
                "prompt": instruction,
            }

            output_paths = []
            for i, image_data in enumerate(generated_images):
                buffer = StringIO()
                with redirect_stdout(buffer), redirect_stderr(buffer):
                    pil_img = tensor_to_pil(image_data)
                if target is not None:
                    if len(generated_images) == 1:
                        filepath = target if target.suffix else target.with_suffix(".png")
                    else:
                        stem = target.stem if target.suffix else str(target)
                        suffix = target.suffix if target.suffix else ".png"
                        filepath = target.parent / f"{stem}_{i + 1}{suffix}"
                else:
                    filename = f"dtline_moodboard_{timestamp}_{seed}_{i + 1}.png"
                    filepath = out_dir / filename
                self._save_png_with_metadata(pil_img, filepath, image_metadata)
                output_paths.append(filepath)

            metadata["duration_seconds"] = time.time() - tracker.start_time

            return output_paths, metadata

        except DtlineError:
            raise
        except Exception as e:
            error_str = str(e).lower()
            if "connection" in error_str or "refused" in error_str:
                raise connection_error(str(e)) from e
            elif "ssl" in error_str or "tls" in error_str or "certificate" in error_str:
                raise auth_error("TLS error during generation", str(e)) from e
            else:
                raise generation_error(str(e)) from e
