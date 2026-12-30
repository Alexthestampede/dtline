# AGENTS.md — dtline

AI Agent Image Generation CLI for Draw Things gRPC Server.

## ALWAYS Check Available Models First

> ⚠️ **Model names vary per server.** Between versions and quantizations
> (e.g. `LTX-2.3 22B [distilled] 1.1 (6-bit)` vs `LTX-2.3 22B [distilled] (6-bit)`),
> never assume a model exists. **Run `dtline list-models` before generating.**
> Requesting a missing model can crash the Draw Things server.

Same for LoRAs — wrong names fail **silently** server-side; check `list-models`
output for exact filenames.

Docs and examples use generic placeholders (`<model-a>`, `<model-b>`) — never
hardcode specific checkpoint names; they differ per server.

## Architecture

```
dtline/                 # Main CLI package
├── cli.py              # Entry point: argparse subcommands
├── client.py           # DtlineClient wrapper around DrawThingsClient
├── config.py           # Settings loader (env + settings/config.json)
├── presets.py          # Preset/aspect-ratio/negative-prompt loading
├── errors.py           # Error classes with codes
└── output.py           # Human + JSON formatters

DTgRPCconnector/         # gRPC client library (subdirectory, not pip)
├── drawthings_client.py # Core client: DrawThingsClient, ImageGenerationConfig, video
├── tensor_encoder.py    # CCV tensor format encoding
├── tensor_decoder.py    # CCV tensor → PIL Image
└── *Service_pb2*.py    # Generated protobuf code

settings/               # Configuration presets
├── config.json         # User settings (gitignored)
├── presets/*.json      # Model presets (36 files, incl. video + expander presets)
│                       # DTgRPCconnector/preset_data mirrors this dir: keep both in sync
└── negative_prompts/*.json
```

## Entry Point

```python
# pyproject.toml
[project.scripts]
dtline = "dtline.cli:main"
```

## Key Dependencies

- `DTgRPCconnector/` is imported directly (path inserted at runtime in `client.py`)
- No pytest, no linting, no typecheck config — just manual testing
- Outputs go to `outputs/` (gitignored)
- Output PNGs embed metadata via DTgRPCconnector's `image_metadata` module:
  A1111 `parameters` (with `<lora:stem:weight>` tokens), Draw Things
  `Description`/`Comment`/`Software` chunks, plus a `dtline` JSON chunk
  (display model, model_file, preset, seed, loras, dtline_version). Do not
  write PNG chunks ad hoc — extend `image_metadata` upstream instead. Read the
  `dtline` chunk to recover exact parameters for reruns/edits.
- `--json` keeps stdout pure: status lines go nowhere when `--json` is set,
  and library debug prints are banned from stdout. Don't add prints without
  routing them to stderr.
- Update check: daily-cached (state advances only on SUCCESSFUL fetch),
  bounded exit-wait (3s max, only when a check is due) so fast subcommands
  still show the notice; stderr-only; `DTLINE_NO_UPDATE_CHECK=1` opts out.
  `--version` exits before the check starts (argparse) — by design.

## Critical Implementation Details

### Edit Models — Auto strength=1.0

For FLUX Klein, Qwen Edit, etc., strength **must** be 1.0. dtline auto-detects these:

```python
# client.py _is_edit_model()
edit_keywords = ["klein", "kontext", "edit", "instruct", "pix2pix"]
# Falls back to server metadata 'modifier' field (e.g. 'kontext') for models
# whose display name has no keyword: "Qwen Image 2.1" is a kontext edit model.
```

If user passes `--strength`, it's ignored for edit models (with verbose notice).

### Moodboard / Reference Images

Uses `DTgRPCconnector.ReferenceImage` with `hint_type="shuffle"` for edit models:

```python
from drawthings_client import ReferenceImage

ref = ReferenceImage(
    image=path,
    weight=1.0 / num_images,
    hint_type="shuffle",  # NOT "ipadapterplus" for edit models
)
```

The `shuffle` type VAE-encodes references as visual tokens — required for Klein models to produce actual subject content vs generic style transfer.

### Model Family / Version Detection

Server metadata carries a `version` field (upstream ModelVersion) that is the
reliable discriminator when display names look alike. Example: **Anima 1.x is
`cosmos2.5_2b`, Anima 2.9 is `cosmos2.5_2.9b`** — same VAE
(`qwen_image_vae_f16`), same text encoder (`qwen_3_0.6b_q8p`), same
`default_scale`, so nothing else tells them apart. LoRAs are not
interchangeable across those versions (they import differently and mixing
fails).

```bash
dtline info "<model name>"   # prints name/file/version/modifier/scale/VAE/text encoder
```

Check `version` before applying a LoRA built for a different Anima generation.

### LoRAs

- `--lora` accepts display name OR full filename (extension required for direct file use)
- Presets can bundle LoRAs under `"loras"` — applied automatically; CLI `--lora` adds more
- Wrong LoRA names fail silently server-side; check `list-models` output for exact filenames

### Model Name Resolution

`--model` accepts display name OR filename:
- `"Z Image Turbo 1.0 (8-bit S)"` → resolves via `list-models` metadata
- `z_image_turbo_1.0_q6p.ckpt` → used directly

Resolution is exact first, then **fuzzy** by containment only (exact equality
or one name fully containing the other at the front): bracket/quant variants
(`[distilled] (6-bit)` vs `[distilled] 1.1 (6-bit)`) match with a stderr NOTE
of what was picked. A bare shared segment is NOT enough — `qwen_image_1.0`
fuzzy-matched `Qwen Image 2.1 Turbo` on a shared 8-char 'qwenimage' head
until the rule was tightened. If the exact model is absent but a same-family
member exists (server has only 2.1 Turbo, preset names base 2.1), the family
member is picked WITH a NOTE — preferred over passing a missing model name
through (that crashes the server). Truly unmatched names warn on stderr and
pass through. `dtline/community_models.py` caches the official
drawthingsai/community-models catalog (models/loras/builtin/uncurated, 24h)
for the normalizer; per-model `metadata.json` there carries `default_scale`
(latent size) and `frames_per_second` for video models. Note: DT UI quant
labels differ from filenames — `i4x` = "4-bit S".

### Pony/SDXL Models

Must specify `--clip-skip 2` or model crashes:

```bash
dtline generate "1girl" --model "Wendigo2 (8-bit)" --preset "Pony/SDXL (Official)" --clip-skip 2
```

### Refiner / Mid-Run Model Switch

`--refiner-model` + `--refiner-start` map to flatbuffer slots 28/38
(`refiner_model`, `refiner_start`). `refiner_start` is the fraction of steps
the BASE runs before switching (default 0.85). The server accepts ANY
checkpoint filename in the refiner slot — cross-model switching works as a
style change, but base and refiner must share a latent family (compare the
`version` field from `dtline info`, same rule as LoRAs). Preset keys
`refinerModel`/`refinerStart` flow through `Preset.refiner_model` /
`Preset.refiner_start`; runs record both in the `dtline` PNG metadata chunk.

### Chained Models (`dtline chain`)

`--stage MODEL[:STEPS[:PRESET[:STRENGTH]]]` (repeat): stage 1 is text-to-image
via `generate()`; later stages are img2img via `edit()` with the previous
stage's output as `input_image`, same prompt and seed. `--strength` (default
0.75) applies to img2img stages, with a per-stage override in the fourth
field. Intermediate files are kept; the final PNG records a `chain` list
(stage, model_file, steps, strength, path) in both the `dtline` chunk and the
Draw Things `Comment` chunk (upstream `image_metadata` preserves structured
list-of-mapping blocks). Stages may span model families — img2img needs no
shared latent family (unlike the refiner slot).

### Video Generation (LTX 2.3)

Video models set `num_frames` in their preset. When `num_frames > 1`, dtline uses
`generate_media()` + `save_video()` from DTgRPCconnector and outputs an mp4
(with audio when the model provides it). Requires the `video` extra:

```bash
pip install -e ".[video]"   # imageio + imageio-ffmpeg
dtline generate "prompt" --model "LTX-2.3 22B [distilled] 1.1 (6-bit)" --preset ltx23_official --num-frames 9
```

Key video constraints:
- **Frames: 9 to 257** (9 = 8 latent + 1; DT stops at 257). Use `--num-frames 9` for quick tests — the official preset default is 121 (slow)
- **LTX outputs fixed 25 fps** regardless of settings
- **Audio arrives as fpzip-compressed CCV tensors** `(channels, samples)`, chunked like images — DTgRPCconnector's `save_video()` decodes them (`decode_audio_tensor`, channel-interleaved f32le) and sanitizes NaN/Inf from LTX's AudioVAE before AAC muxing
- **Audio sample rate: 48000 Hz for LTX 2.3**, 24000 for most other video models
- Frames are also CCV tensors — decoded with `tensor_to_pil()` before writing to video
- Preset can also set explicit `width`/`height` (used when no --aspect-ratio/--width/--height given)

### Prompt Expander Models (Ernie, Ideogram 4)

Some models require prompts in an expanded/structured format. The full system
prompt lives in the preset under `prompt_expander_system`:

- **Ernie**: long-form detailed image description (~1000 tokens)
- **Ideogram 4 Instant**: strict minified JSON `{"aspect_ratio":"W:H","high_level_description":"...",...}`

Presets may also declare recommended expander sampling settings under
`llm` (num_ctx/top_p/top_k/repeat_last_n/temperature, camelCase accepted);
`dtline preset-info --json` exposes them as `llm` via `Preset.llm`. These are
metadata only — dtline never calls an LLM. The connector's
`image_metadata.normalize_llm()` normalizes the block.

AI agents MUST run `dtline preset-info <name> --json` and apply the expander
to the user's prompt BEFORE passing it to `dtline generate`.

## Server Constraint

Draw Things gRPC server processes **ONE request at a time**. Parallel requests will fail or corrupt.

## Bridge Mode (Draw Things+ cloud relay) — Avoid

Bridge mode forwards workloads to the official cloud. Observed behaviors (as of
2026-10): some models produce **noise** through the bridge (Anima Turbo f16,
Z Image Turbo f16/q8p-S, ERNIE Turbo f16, Qwen Image 2.1 i4x) while others work
(Krea 2 Turbo 6-bit); local-compute mode is reliable for all. An independent
project (Draw_Things_Controller) records similar flakiness (`throttlePolicy,
24_hour in 500` refusals). If output is noise through a bridge, retry on local
compute before suspecting dtline. Missing-model requests still crash servers
in both modes.

Update 2026-10-02 (local .150 iPad): **Anima crashes the server locally too**
(`Socket closed` mid-load), independent of bridge mode; server recovers after
~60-90s. Isolation: crash depends on the **filename shape used** — catalog-style
filenames (`anima_aesthetic_1.1_f16.ckpt`) crash, while server display names
(`anima_aestheticV11`) generate fine, with or without the turbo LoRA. Root
cause was a hand-edited server model JSON referencing the f16 full model,
which the app can't reconcile/delete. Rule: when `Socket closed` hits one
name, retry the same model via its `list-models` display name before blaming
the model, preset, or pipeline.

## Quick Test

```bash
# After install
python -m dtline list-models
python -m dtline list-presets
dtline generate "a cat" --dry-run
```

## DTgRPCconnector Updates

`DTgRPCconnector/` is vendored here (not a submodule). It includes video/audio
fixes: `_sanitize_audio_for_mux()` (handles NaN/Inf, WAV/raw PCM ambiguity,
duration matching) — synced from the MuddleMeThis dev version.

If moodboard/edit/video issues appear, update DTgRPCconnector first:

```bash
cd DTgRPCconnector && git pull && cd ..
```

Then test with the examples from `DTgRPCconnector/examples/`.
