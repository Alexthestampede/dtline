"""Command-line interface for dtline."""

from __future__ import annotations

import argparse
import sys
import os
import json
from pathlib import Path

from . import __version__
from .client import DtlineClient
from .config import ConfigLoader
from .presets import PresetManager
from .output import (
    GenerationOutput,
    ListModelsOutput,
    ModelInfoOutput,
    PresetListOutput,
    AspectRatioListOutput,
    NegativePromptListOutput,
    ConfigOutput,
)
from .errors import DtlineError


SERVER_WARNING = (
    "WARNING: The Draw Things server processes ONE request at a time. "
    "Do not send parallel requests."
)


def _add_json_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json", action="store_true", default=False, help="Output in JSON format"
    )


def _compression_to_int(value) -> int:
    """Convert compression artifacts setting to enum int. Disabled=0, H264=1, H265=2, Jpeg=3."""
    if isinstance(value, int):
        return value
    mapping = {"disabled": 0, "h264": 1, "h265": 2, "jpeg": 3}
    return mapping.get(str(value).lower(), 0)


def _resolve_aspect_ratio(
    args: argparse.Namespace, config_loader: ConfigLoader, preset_dims: tuple[int, int] | None = None
) -> tuple[int, int]:
    pm = PresetManager()
    ar = (
        pm.get_aspect_ratio(args.aspect_ratio)
        if hasattr(args, "aspect_ratio")
        else None
    )
    if ar:
        return ar.width, ar.height
    if (
        hasattr(args, "width")
        and hasattr(args, "height")
        and args.width
        and args.height
    ):
        return args.width, args.height
    if preset_dims:
        return preset_dims
    default_config = config_loader.load()
    ar = pm.get_aspect_ratio(default_config.size)
    if ar:
        return ar.width, ar.height
    return 1024, 1024


def cmd_generate(args: argparse.Namespace, config_loader: ConfigLoader) -> int:
    if not args.quiet and not args.json:
        print(f"Generating image...")
        print(f"Prompt: {args.prompt}")
        if args.verbose:
            print(SERVER_WARNING)

    cfg = config_loader.load()

    server = args.server or cfg.server
    insecure = args.insecure if args.insecure is not None else cfg.insecure
    verify_ssl = args.verify_ssl if args.verify_ssl is not None else cfg.verify_ssl
    ssl_cert_path = args.ssl_cert or cfg.ssl_cert_path
    output_dir = args.output_dir or cfg.output_dir

    if args.model:
        model = args.model
    elif cfg.model:
        model = cfg.model
    elif cfg.last_used_model:
        model = cfg.last_used_model
    else:
        print(
            "ERROR: No model specified. Use --model or set default in config.",
            file=sys.stderr,
        )
        return 1

    if args.preset:
        pm = PresetManager()
        preset = pm.get_preset(args.preset)
        if not preset:
            print(f"ERROR: Preset not found: {args.preset}", file=sys.stderr)
            return 1
        steps = args.steps or preset.recommended_steps
        cfg_value = args.cfg or preset.recommended_cfg
        scheduler = args.scheduler or preset.sampler
        shift = preset.shift
        clip_skip = preset.clip_skip
        if args.clip_skip is not None:
            clip_skip = args.clip_skip
        seed_mode = preset.seed_mode
        tea_cache = preset.tea_cache
        base_res = preset.base_resolution
        hires_fix = preset.hires_fix
        hires_fix_start_width = preset.hires_fix_start_width
        hires_fix_start_height = preset.hires_fix_start_height
        hires_fix_strength = preset.hires_fix_strength
        refiner_model = preset.refiner_model
        refiner_start = preset.refiner_start
        num_frames = args.num_frames if args.num_frames else preset.num_frames
        stochastic_gamma = preset.stochastic_sampling_gamma
        compression_artifacts = _compression_to_int(preset.compression_artifacts)
        compression_quality = preset.compression_artifacts_quality
        expand_prompt_to_json = preset.expand_prompt_to_json
        tiled_decoding = preset.tiled_decoding
        tiled_diffusion = preset.tiled_diffusion
        decoding_tile_width = preset.decoding_tile_width
        decoding_tile_height = preset.decoding_tile_height
        decoding_tile_overlap = preset.decoding_tile_overlap
        shift_for_audio = preset.shift_for_audio
        uses_sol_attention = preset.uses_sol_attention
        sol_attention_start = preset.sol_attention_start
        sol_attention_tau = preset.sol_attention_tau
        color_calibration = preset.color_calibration
        tea_cache_start = preset.tea_cache_start
        tea_cache_end = preset.tea_cache_end
        tea_cache_threshold = preset.tea_cache_threshold
        tea_cache_max_skip = preset.tea_cache_max_skip_steps
        guidance_embed = preset.guidance_embed
        speed_up_guidance = preset.speed_up_with_guidance_embed
        t5_text_encoder = preset.t5_text_encoder
        image_prior_steps = preset.image_prior_steps
        causal_pad = preset.causal_inference_pad
        preset_dims = (preset.width, preset.height) if preset.width and preset.height else None

        # Load LoRAs from preset
        preset_loras = preset.loras
    else:
        steps = args.steps or cfg.steps
        cfg_value = args.cfg or cfg.cfg
        scheduler = args.scheduler or cfg.scheduler
        shift = 1.0
        clip_skip = 1
        seed_mode = 2
        tea_cache = False
        base_res = 1024
        clip_skip = args.clip_skip if args.clip_skip is not None else 1
        preset_loras = []
        hires_fix = False
        hires_fix_start_width = 0
        hires_fix_start_height = 0
        hires_fix_strength = 0.7
        refiner_model = ""
        refiner_start = 0.85
        num_frames = args.num_frames if args.num_frames else 1
        stochastic_gamma = 0.3
        compression_artifacts = 0
        compression_quality = 43.1
        expand_prompt_to_json = False
        tiled_decoding = False
        tiled_diffusion = False
        decoding_tile_width = 0
        decoding_tile_height = 0
        decoding_tile_overlap = 0
        shift_for_audio = 3.0
        uses_sol_attention = False
        sol_attention_start = 2
        sol_attention_tau = 0.5
        color_calibration = 0
        tea_cache_start = 5
        tea_cache_end = -1
        tea_cache_threshold = 0.2
        tea_cache_max_skip = 3
        guidance_embed = 0.0
        speed_up_guidance = True
        t5_text_encoder = True
        image_prior_steps = 5
        causal_pad = 0
        preset_dims = None

    if args.refiner_model:
        refiner_model = args.refiner_model
    if args.refiner_start is not None:
        refiner_start = args.refiner_start

    width, height = _resolve_aspect_ratio(args, config_loader, preset_dims)

    negative_prompt = ""
    if args.negative_prompt:
        negative_prompt = args.negative_prompt
    elif args.negative_preset:
        pm = PresetManager()
        np_obj = pm.get_negative_prompt(args.negative_preset)
        if np_obj:
            negative_prompt = np_obj.negative_prompt

    loras = None
    if args.lora or preset_loras:
        loras = []
        # Add preset LoRAs first
        for lora in preset_loras:
            if isinstance(lora, dict):
                loras.append((lora.get("file", lora.get("name", "")), lora.get("weight", 1.0)))
        # Add command-line LoRAs (can override or add to preset)
        if args.lora:
            for lora_arg in args.lora:
                if ":" in lora_arg:
                    lora_name, weight_str = lora_arg.rsplit(":", 1)
                    try:
                        weight = float(weight_str)
                    except ValueError:
                        weight = 1.0
                    loras.append((lora_name, weight))
                else:
                    loras.append((lora_arg, 1.0))

    client = DtlineClient(
        server=server,
        insecure=insecure,
        verify_ssl=verify_ssl,
        ssl_cert_path=ssl_cert_path,
    )

    try:
        if args.dry_run:
            print("Dry run - configuration is valid:")
            print(f"  Server: {server}")
            print(f"  Model: {model}")
            print(f"  Steps: {steps}, CFG: {cfg_value}")
            print(f"  Scheduler: {scheduler}")
            print(f"  Size: {width}x{height}")
            return 0

        if not args.quiet and not args.json:
            print(f"Model: {model}")
            print(f"Size: {width}x{height}")
            if args.preset:
                print(f"Preset: {args.preset}")

        paths, metadata = client.generate(
            prompt=args.prompt,
            model=model,
            steps=steps,
            cfg=cfg_value,
            scheduler=scheduler,
            width=width,
            height=height,
            seed=args.seed,
            negative_prompt=negative_prompt,
            input_image=args.input_image,
            mask_image=args.mask_image,
            loras=loras,
            shift=shift,
            clip_skip=clip_skip,
            seed_mode=seed_mode,
            tea_cache=tea_cache,
            hires_fix=hires_fix,
            hires_fix_start_width=hires_fix_start_width,
            hires_fix_start_height=hires_fix_start_height,
            hires_fix_strength=hires_fix_strength,
            refiner_model=refiner_model,
            refiner_start=refiner_start,
            num_frames=num_frames,
            stochastic_sampling_gamma=stochastic_gamma,
            compression_artifacts=compression_artifacts,
            compression_artifacts_quality=compression_quality,
            expand_prompt_to_json=expand_prompt_to_json,
            tiled_decoding=tiled_decoding,
            tiled_diffusion=tiled_diffusion,
            decoding_tile_width=decoding_tile_width,
            decoding_tile_height=decoding_tile_height,
            decoding_tile_overlap=decoding_tile_overlap,
            shift_for_audio=shift_for_audio,
            uses_sol_attention=uses_sol_attention,
            sol_attention_start=sol_attention_start,
            sol_attention_tau=sol_attention_tau,
            color_calibration=color_calibration,
            tea_cache_start=tea_cache_start,
            tea_cache_end=tea_cache_end,
            tea_cache_threshold=tea_cache_threshold,
            tea_cache_max_skip_steps=tea_cache_max_skip,
            guidance_embed=guidance_embed,
            speed_up_with_guidance_embed=speed_up_guidance,
            t5_text_encoder=t5_text_encoder,
            image_prior_steps=image_prior_steps,
            causal_inference_pad=causal_pad,
            verbose=args.verbose,
            output_dir=output_dir,
            output_name=args.output,
            preset_name=args.preset,
        )

        if args.json:
            output = GenerationOutput(
                success=True,
                images=[
                    {
                        "path": str(p),
                        "bytes": p.stat().st_size,
                        "seed": metadata.get("seed"),
                    }
                    for p in paths
                ],
                metadata=metadata,
            )
            output.print_json()
        else:
            output = GenerationOutput(success=True)
            output.images = [
                {
                    "path": str(p),
                    "bytes": p.stat().st_size,
                    "seed": metadata.get("seed"),
                }
                for p in paths
            ]
            output.metadata = metadata
            output.print_human(verbose=args.verbose)

        return 0

    except DtlineError as e:
        if args.json:
            import json

            print(json.dumps(e.to_dict(), indent=2))
        else:
            print(f"ERROR: {e.message}", file=sys.stderr)
            if e.details:
                print(f"  {e.details}", file=sys.stderr)
        return 1
    finally:
        client.close()


def cmd_list_models(args: argparse.Namespace, config_loader: ConfigLoader) -> int:
    cfg = config_loader.load()
    server = args.server or cfg.server
    insecure = args.insecure if args.insecure is not None else cfg.insecure
    verify_ssl = args.verify_ssl if args.verify_ssl is not None else cfg.verify_ssl
    ssl_cert_path = args.ssl_cert or cfg.ssl_cert_path

    client = DtlineClient(
        server=server,
        insecure=insecure,
        verify_ssl=verify_ssl,
        ssl_cert_path=ssl_cert_path,
    )

    try:
        models, loras = client.list_models()
        output = ListModelsOutput(models=models, loras=loras)
        if args.json:
            output.print_json()
        else:
            output.print_human()
        return 0
    except DtlineError as e:
        if args.json:
            import json

            print(json.dumps(e.to_dict(), indent=2))
        else:
            print(f"ERROR: {e.message}", file=sys.stderr)
        return 1
    finally:
        client.close()


def cmd_info(args: argparse.Namespace, config_loader: ConfigLoader) -> int:
    cfg = config_loader.load()
    server = args.server or cfg.server
    insecure = args.insecure if args.insecure is not None else cfg.insecure
    verify_ssl = args.verify_ssl if args.verify_ssl is not None else cfg.verify_ssl
    ssl_cert_path = args.ssl_cert or cfg.ssl_cert_path

    client = DtlineClient(
        server=server,
        insecure=insecure,
        verify_ssl=verify_ssl,
        ssl_cert_path=ssl_cert_path,
    )

    try:
        info = client.get_model_info(args.model)
        output = ModelInfoOutput(name=args.model, metadata=info)
        if args.json:
            output.print_json()
        else:
            output.print_human()
        return 0
    except DtlineError as e:
        if args.json:
            import json

            print(json.dumps(e.to_dict(), indent=2))
        else:
            print(f"ERROR: {e.message}", file=sys.stderr)
        return 1
    finally:
        client.close()


def cmd_list_presets(args: argparse.Namespace, config_loader: ConfigLoader) -> int:
    pm = PresetManager()
    presets = pm.list_presets()
    output = PresetListOutput([p.to_dict() for p in presets])
    if args.json:
        output.print_json()
    else:
        output.print_human()
    return 0


def cmd_list_aspect_ratios(
    args: argparse.Namespace, config_loader: ConfigLoader
) -> int:
    pm = PresetManager()
    base_res = args.base_resolution if hasattr(args, "base_resolution") else 1024
    ratios = pm.list_aspect_ratios(base_res)
    output = AspectRatioListOutput(
        [{"label": r.label, "width": r.width, "height": r.height} for r in ratios]
    )
    if args.json:
        output.print_json()
    else:
        output.print_human()
    return 0


def cmd_list_negative_prompts(
    args: argparse.Namespace, config_loader: ConfigLoader
) -> int:
    pm = PresetManager()
    prompts = pm.list_negative_prompts()
    output = NegativePromptListOutput([p.to_dict() for p in prompts])
    if args.json:
        output.print_json()
    else:
        output.print_human()
    return 0


def cmd_config(args: argparse.Namespace, config_loader: ConfigLoader) -> int:
    cfg = config_loader.load()
    output = ConfigOutput(cfg.to_dict())
    if args.json:
        output.print_json()
    else:
        output.print_human()
    return 0


def cmd_preset_info(args: argparse.Namespace, config_loader: ConfigLoader) -> int:
    pm = PresetManager()
    preset = pm.get_preset(args.preset)
    if not preset:
        print(f"ERROR: Preset not found: {args.preset}", file=sys.stderr)
        return 1
    
    if args.json:
        print(json.dumps(preset.to_dict(), indent=2))
    else:
        print(f"Preset: {preset.name}")
        if preset.description:
            print(f"Description: {preset.description}")
        print(f"Steps: {preset.recommended_steps}")
        print(f"CFG: {preset.recommended_cfg}")
        print(f"Sampler: {preset.sampler}")
        print(f"Shift: {preset.shift}")
        print(f"CLIP Skip: {preset.clip_skip}")
        if preset.data.get("prompt_expander_system"):
            print(f"\nPrompt Expander System (for AI agents):")
            print(f"  This model requires prompts in its expanded format.")
            print(f"  Run with --json and read .prompt_expander for the full system prompt.")
            print(f"  Length: ~{len(preset.data['prompt_expander_system'])} chars")
        if preset.data.get("notes"):
            print(f"\nNotes: {preset.data['notes']}")
    return 0


def cmd_edit(args: argparse.Namespace, config_loader: ConfigLoader) -> int:
    """Edit an image using AI instructions."""
    if not args.quiet and not args.json:
        print(f"Editing image...")
        print(f"Image: {args.image}")
        print(f"Instruction: {args.instruction}")
        if args.verbose:
            print(SERVER_WARNING)

    cfg = config_loader.load()

    server = args.server or cfg.server
    insecure = args.insecure if args.insecure is not None else cfg.insecure
    verify_ssl = args.verify_ssl if args.verify_ssl is not None else cfg.verify_ssl
    ssl_cert_path = args.ssl_cert or cfg.ssl_cert_path
    output_dir = args.output_dir or cfg.output_dir

    if args.model:
        model = args.model
    elif cfg.model:
        model = cfg.model
    elif cfg.last_used_model:
        model = cfg.last_used_model
    else:
        print(
            "ERROR: No model specified. Use --model or set default in config.",
            file=sys.stderr,
        )
        return 1

    if args.preset:
        pm = PresetManager()
        preset = pm.get_preset(args.preset)
        if not preset:
            print(f"ERROR: Preset not found: {args.preset}", file=sys.stderr)
            return 1
        steps = args.steps or preset.recommended_steps
        cfg_value = args.cfg or preset.recommended_cfg
        scheduler = args.scheduler or preset.sampler
        shift = preset.shift
        clip_skip = preset.clip_skip
        if args.clip_skip is not None:
            clip_skip = args.clip_skip
        seed_mode = preset.seed_mode
        tea_cache = preset.tea_cache
        resolution_dependent_shift = preset.resolution_dependent_shift
    else:
        steps = args.steps or cfg.steps
        cfg_value = args.cfg or cfg.cfg
        scheduler = args.scheduler or cfg.scheduler
        shift = 1.0
        clip_skip = 1
        seed_mode = 2
        tea_cache = False
        resolution_dependent_shift = False
        clip_skip = args.clip_skip if args.clip_skip is not None else 1

    # Get strength and image_guidance_scale
    # strength=None means auto-detect (0.75 for standard img2img, 1.0 for edit models)
    strength = args.strength if args.strength is not None else None
    image_guidance_scale = (
        args.image_guidance_scale if args.image_guidance_scale is not None else 1.5
    )

    negative_prompt = ""
    if args.negative_prompt:
        negative_prompt = args.negative_prompt
    elif args.negative_preset:
        pm = PresetManager()
        np_obj = pm.get_negative_prompt(args.negative_preset)
        if np_obj:
            negative_prompt = np_obj.negative_prompt

    loras = None
    if args.lora:
        loras = []
        for lora_arg in args.lora:
            if ":" in lora_arg:
                lora_name, weight_str = lora_arg.rsplit(":", 1)
                try:
                    weight = float(weight_str)
                except ValueError:
                    weight = 1.0
                loras.append((lora_name, weight))
            else:
                loras.append((lora_arg, 1.0))

    client = DtlineClient(
        server=server,
        insecure=insecure,
        verify_ssl=verify_ssl,
        ssl_cert_path=ssl_cert_path,
    )

    try:
        if args.dry_run:
            print("Dry run - configuration is valid:")
            print(f"  Server: {server}")
            print(f"  Model: {model}")
            print(f"  Steps: {steps}, CFG: {cfg_value}")
            print(f"  Scheduler: {scheduler}")
            print(f"  Strength: {strength}")
            print(f"  Image Guidance: {image_guidance_scale}")
            print(f"  Input Image: {args.image}")
            return 0

        if not args.quiet and not args.json:
            print(f"Model: {model}")
            if strength is not None:
                print(f"Strength: {strength}")
            print(f"Image Guidance: {image_guidance_scale}")
            if args.preset:
                print(f"Preset: {args.preset}")

        paths, metadata = client.edit(
            input_image=args.image,
            instruction=args.instruction,
            model=model,
            steps=steps,
            cfg=cfg_value,
            scheduler=scheduler,
            strength=strength,
            image_guidance_scale=image_guidance_scale,
            seed=args.seed,
            negative_prompt=negative_prompt,
            loras=loras,
            shift=shift,
            clip_skip=clip_skip,
            seed_mode=seed_mode,
            tea_cache=tea_cache,
            resolution_dependent_shift=resolution_dependent_shift,
            verbose=args.verbose,
            output_dir=output_dir,
            output_name=args.output,
            preset_name=args.preset,
        )

        if args.json:
            output = GenerationOutput(
                success=True,
                images=[
                    {
                        "path": str(p),
                        "bytes": p.stat().st_size,
                        "seed": metadata.get("seed"),
                    }
                    for p in paths
                ],
                metadata=metadata,
            )
            output.print_json()
        else:
            output = GenerationOutput(success=True)
            output.images = [
                {
                    "path": str(p),
                    "bytes": p.stat().st_size,
                    "seed": metadata.get("seed"),
                }
                for p in paths
            ]
            output.metadata = metadata
            output.print_human(verbose=args.verbose)

        return 0

    except DtlineError as e:
        if args.json:
            import json

            print(json.dumps(e.to_dict(), indent=2))
        else:
            print(f"ERROR: {e.message}", file=sys.stderr)
            if e.details:
                print(f"  {e.details}", file=sys.stderr)
        return 1
    finally:
        client.close()


def cmd_moodboard(args: argparse.Namespace, config_loader: ConfigLoader) -> int:
    """Generate image using multiple reference images."""
    if not args.quiet and not args.json:
        print(f"Generating moodboard image...")
        print(f"Instruction: {args.instruction}")
        print(f"Reference images: {len(args.images)}")
        if args.verbose:
            print(SERVER_WARNING)

    cfg = config_loader.load()

    server = args.server or cfg.server
    insecure = args.insecure if args.insecure is not None else cfg.insecure
    verify_ssl = args.verify_ssl if args.verify_ssl is not None else cfg.verify_ssl
    ssl_cert_path = args.ssl_cert or cfg.ssl_cert_path
    output_dir = args.output_dir or cfg.output_dir

    if args.model:
        model = args.model
    elif cfg.model:
        model = cfg.model
    elif cfg.last_used_model:
        model = cfg.last_used_model
    else:
        print(
            "ERROR: No model specified. Use --model or set default in config.",
            file=sys.stderr,
        )
        return 1

    if args.preset:
        pm = PresetManager()
        preset = pm.get_preset(args.preset)
        if not preset:
            print(f"ERROR: Preset not found: {args.preset}", file=sys.stderr)
            return 1
        steps = args.steps or preset.recommended_steps
        cfg_value = args.cfg or preset.recommended_cfg
        scheduler = args.scheduler or preset.sampler
        shift = preset.shift
        clip_skip = preset.clip_skip
        if args.clip_skip is not None:
            clip_skip = args.clip_skip
        seed_mode = preset.seed_mode
        tea_cache = preset.tea_cache
        resolution_dependent_shift = preset.resolution_dependent_shift
    else:
        steps = args.steps or cfg.steps
        cfg_value = args.cfg or cfg.cfg
        scheduler = args.scheduler or cfg.scheduler
        shift = 1.0
        clip_skip = 1
        seed_mode = 2
        tea_cache = False
        resolution_dependent_shift = False
        clip_skip = args.clip_skip if args.clip_skip is not None else 1

    negative_prompt = ""
    if args.negative_prompt:
        negative_prompt = args.negative_prompt
    elif args.negative_preset:
        pm = PresetManager()
        np_obj = pm.get_negative_prompt(args.negative_preset)
        if np_obj:
            negative_prompt = np_obj.negative_prompt

    loras = None
    if args.lora:
        loras = []
        for lora_arg in args.lora:
            if ":" in lora_arg:
                lora_name, weight_str = lora_arg.rsplit(":", 1)
                try:
                    weight = float(weight_str)
                except ValueError:
                    weight = 1.0
                loras.append((lora_name, weight))
            else:
                loras.append((lora_arg, 1.0))

    client = DtlineClient(
        server=server,
        insecure=insecure,
        verify_ssl=verify_ssl,
        ssl_cert_path=ssl_cert_path,
    )

    try:
        if args.dry_run:
            print("Dry run - configuration is valid:")
            print(f"  Server: {server}")
            print(f"  Model: {model}")
            print(f"  Steps: {steps}, CFG: {cfg_value}")
            print(f"  Scheduler: {scheduler}")
            print(f"  Reference images: {len(args.images)}")
            for i, img in enumerate(args.images):
                print(f"    {i + 1}. {img}")
            return 0

        if not args.quiet and not args.json:
            print(f"Model: {model}")
            print(f"Processing {len(args.images)} reference images...")

        paths, metadata = client.moodboard(
            instruction=args.instruction,
            model=model,
            reference_images=args.images,
            steps=steps,
            cfg=cfg_value,
            scheduler=scheduler,
            seed=args.seed,
            negative_prompt=negative_prompt,
            loras=loras,
            shift=shift,
            clip_skip=clip_skip,
            seed_mode=seed_mode,
            tea_cache=tea_cache,
            resolution_dependent_shift=resolution_dependent_shift,
            verbose=args.verbose,
            output_dir=output_dir,
            output_name=args.output,
            preset_name=args.preset,
        )

        if args.json:
            output = GenerationOutput(
                success=True,
                images=[
                    {
                        "path": str(p),
                        "bytes": p.stat().st_size,
                        "seed": metadata.get("seed"),
                    }
                    for p in paths
                ],
                metadata=metadata,
            )
            output.print_json()
        else:
            output = GenerationOutput(success=True)
            output.images = [
                {
                    "path": str(p),
                    "bytes": p.stat().st_size,
                    "seed": metadata.get("seed"),
                }
                for p in paths
            ]
            output.metadata = metadata
            output.print_human(verbose=args.verbose)

        return 0

    except DtlineError as e:
        if args.json:
            import json

            print(json.dumps(e.to_dict(), indent=2))
        else:
            print(f"ERROR: {e.message}", file=sys.stderr)
            if e.details:
                print(f"  {e.details}", file=sys.stderr)
        return 1
    finally:
        client.close()


def _parse_stage_spec(spec: str) -> dict:
    """Parse 'MODEL[:STEPS[:PRESET[:STRENGTH]]]' into a stage dict.

    Model display names and preset names must not contain ':' (filenames
    never do). Empty segments are treated as omitted.
    """
    parts = spec.split(":")
    model = parts[0].strip()
    if not model:
        raise ValueError(f"stage has no model: {spec!r}")
    stage = {"model": model, "steps": None, "preset": None, "strength": None}
    if len(parts) > 1 and parts[1].strip():
        stage["steps"] = int(parts[1])
    if len(parts) > 2 and parts[2].strip():
        stage["preset"] = parts[2].strip()
    if len(parts) > 3 and parts[3].strip():
        stage["strength"] = float(parts[3])
    return stage


def cmd_chain(args: argparse.Namespace, config_loader: ConfigLoader) -> int:
    """Text-to-image, then img2img through successive models (same prompt/seed)."""
    if not args.quiet and not args.json:
        print("Chaining models...")
        print(f"Prompt: {args.prompt}")
        if args.verbose:
            print(SERVER_WARNING)

    cfg = config_loader.load()
    server = args.server or cfg.server
    insecure = args.insecure if args.insecure is not None else cfg.insecure
    verify_ssl = args.verify_ssl if args.verify_ssl is not None else cfg.verify_ssl
    ssl_cert_path = args.ssl_cert or cfg.ssl_cert_path
    output_dir = args.output_dir or cfg.output_dir

    try:
        stages = [_parse_stage_spec(s) for s in args.stage]
    except (ValueError, TypeError) as e:
        print(f"ERROR: invalid --stage: {e}", file=sys.stderr)
        return 1
    if len(stages) < 2:
        print("ERROR: chain needs at least two --stage entries", file=sys.stderr)
        return 1

    pm = PresetManager()
    width, height = _resolve_aspect_ratio(args, config_loader)

    negative_prompt = ""
    if args.negative_prompt:
        negative_prompt = args.negative_prompt
    elif args.negative_preset:
        np_obj = pm.get_negative_prompt(args.negative_preset)
        if np_obj:
            negative_prompt = np_obj.negative_prompt

    # Validate presets before spending any GPU time
    for st in stages:
        if st["preset"] and not pm.get_preset(st["preset"]):
            print(f"ERROR: Preset not found: {st['preset']}", file=sys.stderr)
            return 1

    if args.dry_run:
        print("Dry run - chain configuration is valid:")
        print(f"  Server: {server}")
        print(f"  Size: {width}x{height}")
        for idx, st in enumerate(stages):
            preset = pm.get_preset(st["preset"]) if st["preset"] else None
            steps = st["steps"] or (preset.recommended_steps if preset else cfg.steps)
            kind = "t2i" if idx == 0 else "i2i"
            print(f"  stage {idx + 1} ({kind}): {st['model']} | steps={steps}"
                  f" | preset={st['preset'] or '-'}"
                  + ("" if idx == 0 else f" | strength={st['strength'] or args.strength}"))
        return 0

    client = DtlineClient(
        server=server,
        insecure=insecure,
        verify_ssl=verify_ssl,
        ssl_cert_path=ssl_cert_path,
    )

    try:
        prev_path = None
        stage_results = []
        final_metadata = {}
        for idx, st in enumerate(stages):
            preset = pm.get_preset(st["preset"]) if st["preset"] else None
            steps = st["steps"] or (preset.recommended_steps if preset else cfg.steps)
            cfg_value = preset.recommended_cfg if preset else cfg.cfg
            sampler = preset.sampler if preset else cfg.scheduler
            shift = preset.shift if preset else 1.0
            clip_skip = preset.clip_skip if preset else 1
            seed_mode = preset.seed_mode if preset else 2
            tea_cache = preset.tea_cache if preset else False
            preset_loras = [
                (l.get("file", l.get("name", "")), l.get("weight", 1.0))
                for l in (preset.loras if preset else [])
            ]
            is_final = idx == len(stages) - 1
            target_name = args.output if (is_final and args.output) else None

            if idx == 0:
                paths, meta = client.generate(
                    prompt=args.prompt,
                    model=st["model"],
                    steps=steps,
                    cfg=cfg_value,
                    scheduler=sampler,
                    width=width,
                    height=height,
                    seed=args.seed,
                    negative_prompt=negative_prompt,
                    loras=preset_loras or None,
                    shift=shift,
                    clip_skip=clip_skip,
                    seed_mode=seed_mode,
                    tea_cache=tea_cache,
                    hires_fix=preset.hires_fix if preset else False,
                    hires_fix_start_width=preset.hires_fix_start_width if preset else 0,
                    hires_fix_start_height=preset.hires_fix_start_height if preset else 0,
                    hires_fix_strength=preset.hires_fix_strength if preset else 0.7,
                    expand_prompt_to_json=preset.expand_prompt_to_json if preset else False,
                    verbose=args.verbose,
                    output_dir=output_dir,
                    output_name=target_name,
                    preset_name=st["preset"],
                )
            else:
                strength = st["strength"] if st["strength"] is not None else args.strength
                paths, meta = client.edit(
                    input_image=str(prev_path),
                    instruction=args.prompt,
                    model=st["model"],
                    steps=steps,
                    cfg=cfg_value,
                    scheduler=sampler,
                    strength=strength,
                    seed=args.seed,
                    negative_prompt=negative_prompt,
                    loras=preset_loras or None,
                    shift=shift,
                    clip_skip=clip_skip,
                    seed_mode=seed_mode,
                    tea_cache=tea_cache,
                    resolution_dependent_shift=preset.resolution_dependent_shift if preset else False,
                    verbose=args.verbose,
                    output_dir=output_dir,
                    output_name=target_name,
                    preset_name=st["preset"],
                )

            prev_path = paths[-1]
            final_metadata = meta
            stage_results.append(
                {
                    "stage": idx + 1,
                    "model": st["model"],
                    "model_file": meta.get("model_file"),
                    "preset": st["preset"],
                    "steps": meta.get("steps"),
                    "strength": meta.get("strength"),
                    "path": str(paths[-1]),
                }
            )
            if not args.quiet and not args.json:
                print(f"  stage {idx + 1}: {st['model']} -> {paths[-1]}")

        # Record the whole chain in the final image's metadata (dtline chunk +
        # Draw Things Comment), keeping the last stage's own fields.
        final_metadata = dict(final_metadata)
        final_metadata["chain"] = stage_results
        from PIL import Image as _PILImage

        final_img = _PILImage.open(prev_path)
        DtlineClient._save_png_with_metadata(final_img, prev_path, final_metadata)

        output_paths = [prev_path]
        if args.json:
            output = GenerationOutput(
                success=True,
                images=[
                    {
                        "path": str(p),
                        "bytes": p.stat().st_size,
                        "seed": final_metadata.get("seed"),
                    }
                    for p in output_paths
                ],
                metadata=final_metadata,
            )
            output.print_json()
        else:
            output = GenerationOutput(success=True)
            output.images = [
                {
                    "path": str(p),
                    "bytes": p.stat().st_size,
                    "seed": final_metadata.get("seed"),
                }
                for p in output_paths
            ]
            output.metadata = final_metadata
            output.print_human(verbose=args.verbose)

        return 0

    except DtlineError as e:
        if args.json:
            import json

            print(json.dumps(e.to_dict(), indent=2))
        else:
            print(f"ERROR: {e.message}", file=sys.stderr)
            if e.details:
                print(f"  {e.details}", file=sys.stderr)
        return 1
    finally:
        client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dtline",
        description="AI Agent Image Generation CLI for Draw Things gRPC Server",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    gen_parser = subparsers.add_parser(
        "generate",
        help="Generate an image",
        description=f"{SERVER_WARNING}",
    )
    gen_parser.add_argument("prompt", help="Text prompt for image generation")
    gen_parser.add_argument("--model", help="Model filename")
    gen_parser.add_argument("--preset", help="Preset name (from settings/presets/)")
    gen_parser.add_argument("--aspect-ratio", help="Aspect ratio (e.g., 3:4, 1:1)")
    gen_parser.add_argument("--width", type=int, help="Image width in pixels")
    gen_parser.add_argument("--height", type=int, help="Image height in pixels")
    gen_parser.add_argument("--steps", type=int, help="Number of steps")
    gen_parser.add_argument("--cfg", type=float, help="CFG scale")
    gen_parser.add_argument("--scheduler", help="Sampler name")
    gen_parser.add_argument("--clip-skip", type=int, help="CLIP skip layers")
    gen_parser.add_argument("--seed", type=int, help="Random seed")
    gen_parser.add_argument("--negative-prompt", help="Negative prompt")
    gen_parser.add_argument("--negative-preset", help="Negative prompt preset name")
    gen_parser.add_argument("--input-image", help="Input image for img2img")
    gen_parser.add_argument("--mask-image", help="Mask image for inpainting")
    gen_parser.add_argument(
        "--refiner-model",
        help="Switch to this model mid-run (must share the base model's latent family; e.g. style change)",
    )
    gen_parser.add_argument(
        "--refiner-start",
        type=float,
        help="Fraction of steps the base model runs before switching to the refiner (0.0-1.0, default 0.85)",
    )
    gen_parser.add_argument(
        "--lora", action="append", help="LoRA in file:weight format"
    )
    gen_parser.add_argument(
        "--control-net", action="append", help="ControlNet file:type format"
    )
    gen_parser.add_argument("--output", help="Output filename")
    gen_parser.add_argument("--output-dir", help="Output directory")
    gen_parser.add_argument(
        "--num-frames",
        type=int,
        help="Number of video frames, 9-257 (video models like LTX 2.3; preset may set this)",
    )
    gen_parser.add_argument("--insecure", action="store_true", help="Disable TLS")
    gen_parser.add_argument(
        "--verify-ssl", action="store_true", help="Verify TLS certificates"
    )
    gen_parser.add_argument("--ssl-cert", help="Path to root CA certificate")
    gen_parser.add_argument("--server", help="gRPC server address")
    gen_parser.add_argument("--retries", type=int, default=3, help="Number of retries")
    gen_parser.add_argument(
        "--json", action="store_true", default=False, help="JSON output"
    )
    gen_parser.add_argument(
        "--dry-run", action="store_true", help="Validate without generating"
    )
    gen_parser.add_argument("--verbose", action="store_true", help="Verbose output")
    gen_parser.add_argument(
        "--quiet", action="store_true", help="Suppress progress output"
    )
    gen_parser.set_defaults(func=cmd_generate)

    models_parser = subparsers.add_parser(
        "list-models",
        help="List available models",
    )
    models_parser.add_argument("--json", action="store_true", default=False)
    models_parser.add_argument("--server", help="gRPC server address")
    models_parser.add_argument("--insecure", action="store_true")
    models_parser.add_argument("--verify-ssl", action="store_true")
    models_parser.add_argument("--ssl-cert", help="Path to root CA certificate")
    models_parser.set_defaults(func=cmd_list_models)

    info_parser = subparsers.add_parser(
        "info",
        help="Get model information",
    )
    info_parser.add_argument("model", help="Model name")
    info_parser.add_argument("--json", action="store_true", default=False)
    info_parser.add_argument("--server", help="gRPC server address")
    info_parser.add_argument("--insecure", action="store_true")
    info_parser.add_argument("--verify-ssl", action="store_true")
    info_parser.add_argument("--ssl-cert", help="Path to root CA certificate")
    info_parser.set_defaults(func=cmd_info)

    presets_parser = subparsers.add_parser(
        "list-presets",
        help="List available presets",
    )
    presets_parser.add_argument("--json", action="store_true", default=False)
    presets_parser.set_defaults(func=cmd_list_presets)

    ar_parser = subparsers.add_parser(
        "list-aspect-ratios",
        help="List available aspect ratios",
    )
    ar_parser.add_argument("--json", action="store_true", default=False)
    ar_parser.add_argument("--base-resolution", type=int, default=1024)
    ar_parser.set_defaults(func=cmd_list_aspect_ratios)

    np_parser = subparsers.add_parser(
        "list-negative-prompts",
        help="List available negative prompt presets",
    )
    np_parser.add_argument("--json", action="store_true", default=False)
    np_parser.set_defaults(func=cmd_list_negative_prompts)

    config_parser = subparsers.add_parser(
        "config",
        help="Show current configuration",
    )
    config_parser.add_argument("--json", action="store_true", default=False)
    config_parser.set_defaults(func=cmd_config)

    # Preset info subcommand
    preset_info_parser = subparsers.add_parser(
        "preset-info",
        help="Show detailed preset information",
        description="Show detailed preset information including prompt expander system prompts for models like Ernie that require prompt expansion. Use --json for programmatic access.",
    )
    preset_info_parser.add_argument("preset", help="Preset name")
    preset_info_parser.add_argument("--json", action="store_true", default=False)
    preset_info_parser.set_defaults(func=cmd_preset_info)

    # Edit subcommand
    edit_parser = subparsers.add_parser(
        "edit",
        help="Edit an image using AI instructions",
        description=f"Edit an image using AI instructions. {SERVER_WARNING}",
    )
    edit_parser.add_argument("image", help="Path to input image to edit")
    edit_parser.add_argument(
        "instruction", help="Edit instruction (e.g., 'make it sunset')"
    )
    edit_parser.add_argument("--model", help="Model filename")
    edit_parser.add_argument("--preset", help="Preset name (from settings/presets/)")
    edit_parser.add_argument("--steps", type=int, help="Number of steps")
    edit_parser.add_argument("--cfg", type=float, help="CFG scale")
    edit_parser.add_argument("--scheduler", help="Sampler name")
    edit_parser.add_argument(
        "--strength",
        type=float,
        help="Edit strength (0.0-1.0). Auto-set to 1.0 for edit models (Klein, Qwen Edit, etc.)",
    )
    edit_parser.add_argument(
        "--image-guidance-scale", type=float, help="Image guidance scale, default: 1.5"
    )
    edit_parser.add_argument("--clip-skip", type=int, help="CLIP skip layers")
    edit_parser.add_argument("--seed", type=int, help="Random seed")
    edit_parser.add_argument("--negative-prompt", help="Negative prompt")
    edit_parser.add_argument("--negative-preset", help="Negative prompt preset name")
    edit_parser.add_argument(
        "--lora", action="append", help="LoRA in file:weight format"
    )
    edit_parser.add_argument("--output", help="Output filename or path")
    edit_parser.add_argument("--output-dir", help="Output directory")
    edit_parser.add_argument("--insecure", action="store_true", help="Disable TLS")
    edit_parser.add_argument(
        "--verify-ssl", action="store_true", help="Verify TLS certificates"
    )
    edit_parser.add_argument("--ssl-cert", help="Path to root CA certificate")
    edit_parser.add_argument("--server", help="gRPC server address")
    edit_parser.add_argument("--retries", type=int, default=3, help="Number of retries")
    edit_parser.add_argument(
        "--json", action="store_true", default=False, help="JSON output"
    )
    edit_parser.add_argument(
        "--dry-run", action="store_true", help="Validate without editing"
    )
    edit_parser.add_argument("--verbose", action="store_true", help="Verbose output")
    edit_parser.add_argument(
        "--quiet", action="store_true", help="Suppress progress output"
    )
    edit_parser.set_defaults(func=cmd_edit)

    # Moodboard subcommand
    moodboard_parser = subparsers.add_parser(
        "moodboard",
        help="Generate image using multiple reference images (IP-Adapter)",
        description=f"Generate image using multiple reference images. Uses 'shuffle' hint type for edit models (Klein) or 'ipadapterplus' for style transfer. {SERVER_WARNING}",
    )
    moodboard_parser.add_argument(
        "instruction",
        help="Instruction combining references (e.g., 'person from image 1 wearing outfit from image 2')",
    )
    moodboard_parser.add_argument(
        "images", nargs="+", help="Reference image paths (2-5 images recommended)"
    )
    moodboard_parser.add_argument("--model", help="Model filename")
    moodboard_parser.add_argument(
        "--preset", help="Preset name (from settings/presets/)"
    )
    moodboard_parser.add_argument("--steps", type=int, help="Number of steps")
    moodboard_parser.add_argument("--cfg", type=float, help="CFG scale")
    moodboard_parser.add_argument("--scheduler", help="Sampler name")
    moodboard_parser.add_argument("--clip-skip", type=int, help="CLIP skip layers")
    moodboard_parser.add_argument("--seed", type=int, help="Random seed")
    moodboard_parser.add_argument("--negative-prompt", help="Negative prompt")
    moodboard_parser.add_argument(
        "--negative-preset", help="Negative prompt preset name"
    )
    moodboard_parser.add_argument(
        "--lora", action="append", help="LoRA in file:weight format"
    )
    moodboard_parser.add_argument("--output", help="Output filename or path")
    moodboard_parser.add_argument("--output-dir", help="Output directory")
    moodboard_parser.add_argument("--insecure", action="store_true", help="Disable TLS")
    moodboard_parser.add_argument(
        "--verify-ssl", action="store_true", help="Verify TLS certificates"
    )
    moodboard_parser.add_argument("--ssl-cert", help="Path to root CA certificate")
    moodboard_parser.add_argument("--server", help="gRPC server address")
    moodboard_parser.add_argument(
        "--json", action="store_true", default=False, help="JSON output"
    )
    moodboard_parser.add_argument(
        "--dry-run", action="store_true", help="Validate without generating"
    )
    moodboard_parser.add_argument(
        "--verbose", action="store_true", help="Verbose output"
    )
    moodboard_parser.add_argument(
        "--quiet", action="store_true", help="Suppress progress output"
    )
    moodboard_parser.set_defaults(func=cmd_moodboard)

    # Chain subcommand: t2i then successive img2img stages
    chain_parser = subparsers.add_parser(
        "chain",
        help="Generate, then img2img through other models (same prompt and seed)",
        description=(
            "Text-to-image with the first stage model, then pass the result as "
            "img2img input to each following stage (same prompt and seed). "
            "Stage format: MODEL[:STEPS[:PRESET[:STRENGTH]]]. "
            f"{SERVER_WARNING}"
        ),
    )
    chain_parser.add_argument("prompt", help="Prompt used for every stage")
    chain_parser.add_argument(
        "--stage",
        action="append",
        required=True,
        help="MODEL[:STEPS[:PRESET[:STRENGTH]]] — repeat; first is text-to-image, rest are img2img",
    )
    chain_parser.add_argument(
        "--strength",
        type=float,
        default=0.75,
        help="img2img strength for stages after the first (default 0.75; per-stage override in --stage)",
    )
    chain_parser.add_argument("--aspect-ratio", help="Aspect ratio for stage 1 (e.g., 3:4)")
    chain_parser.add_argument("--width", type=int, help="Stage 1 width")
    chain_parser.add_argument("--height", type=int, help="Stage 1 height")
    chain_parser.add_argument("--seed", type=int, help="Seed for every stage")
    chain_parser.add_argument("--negative-prompt", help="Negative prompt")
    chain_parser.add_argument("--negative-preset", help="Negative prompt preset name")
    chain_parser.add_argument("--output", help="Final stage output filename or path")
    chain_parser.add_argument("--output-dir", help="Output directory")
    chain_parser.add_argument("--insecure", action="store_true", help="Disable TLS")
    chain_parser.add_argument("--verify-ssl", action="store_true", help="Verify TLS certificates")
    chain_parser.add_argument("--ssl-cert", help="Path to root CA certificate")
    chain_parser.add_argument("--server", help="gRPC server address")
    chain_parser.add_argument("--json", action="store_true", default=False, help="JSON output")
    chain_parser.add_argument("--dry-run", action="store_true", help="Validate stages without generating")
    chain_parser.add_argument("--verbose", action="store_true", help="Verbose output")
    chain_parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    chain_parser.set_defaults(func=cmd_chain)

    args = parser.parse_args(argv)
    config_loader = ConfigLoader()

    from .update_check import start_update_check, finish_update_check

    # --version/--help exit inside parse_args; the check never starts there,
    # which is fine (they don't need the notice).
    start_update_check(__version__)

    try:
        return args.func(args, config_loader)
    finally:
        # Bound the exit wait so even fast subcommands complete the check when
        # it's due (fetch timeout is 2s; at most 3s here, and only when due).
        finish_update_check(3.0)


if __name__ == "__main__":
    sys.exit(main())
