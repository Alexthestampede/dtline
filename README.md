# dtline

AI Agent Image Generation CLI for Draw Things gRPC Server.

## Features

- Simple command-line interface for Draw Things image and video generation
- **Video generation** (LTX 2.3) with audio muxing — 9 to 257 frames
- **Image editing with automatic edit model detection** (auto-sets strength=1.0 for Klein, Qwen Edit, etc.)
- **Moodboard support** - Combine multiple reference images for composition (person from image 1 + outfit from image 2)
- **Preset LoRA bundling** - Presets can carry LoRAs, applied automatically; CLI `--lora` adds more
- **LoRA name resolution** - `--lora` accepts display name or filename (like `--model`)
- **Prompt expander presets** - Ernie and Ideogram 4 ship their required expansion prompts, exposed via `preset-info --json`
- Preset and aspect ratio support from existing settings
- JSON output for agent consumption
- TLS support with automatic certificate handling
- Multiple subcommands for model/preset discovery

## ALWAYS Check Available Models First

> ⚠️ **Model names vary per server.** Between all the versions and quantizations
> (e.g. `LTX-2.3 22B [distilled] 1.1 (6-bit)` vs `LTX-2.3 22B [distilled] (6-bit)`),
> you can't assume a model exists. **Always run `dtline list-models` before
> generating.** Requesting a wrong model name can crash the Draw Things server.

```bash
dtline list-models                    # human-readable
dtline list-models --json           # for agents
```

`--model` accepts either the display name (e.g., `"Z Image Turbo 1.0 (8-bit S)"`)
or the exact filename (e.g., `z_image_turbo_1.0_q6p.ckpt`), but the model must
exist on the server you're connecting to. Same applies to LoRAs — check
`list-models` output for exact filenames.

## Installation

**Platforms:** Linux and macOS (Intel and Apple Silicon). All dependencies ship
macOS wheels (grpcio universal2, fpzip arm64/x86_64, imageio-ffmpeg darwin).
Requires **Python 3.8+**; the installer prefers the newest `python3.1x` it
finds. On macOS, if the only Python is the Xcode CLT one (often 3.9), it still
works — or use Homebrew's `python3` for a newer interpreter.

### Standard Installation

```bash
git clone https://github.com/Alexthestampede/dtline.git
cd dtline
chmod +x install.sh
./install.sh
```

After installation, add to your PATH:

```bash
# For bash (add to ~/.bashrc)
export PATH="$HOME/.local/dtline/bin:$PATH"

# For zsh (add to ~/.zshrc)
export PATH="$HOME/.local/dtline/bin:$PATH"
```

### AI Agent Installation

For AI agents installing this tool autonomously:

```bash
cd /tmp && git clone https://github.com/Alexthestampede/dtline.git && cd dtline && ./install.sh
source ~/.local/dtline/bin/activate
```

**Note for AI agents:** If shell completions are needed, ask the user whether to auto-install
(modify `~/.bashrc`/`~/.zshrc`) or leave manual. Default to manual if unspecified.

### Verifying Installation

```bash
dtline --version
dtline list-presets
dtline list-aspect-ratios
```

## Configuration

dtline uses settings from `settings/config.json` and environment variables:

| Environment Variable | Description | Default |
|--------------------|-------------|---------|
| `DTLINE_SERVER` | gRPC server address | `localhost:7859` |
| `DTLINE_MODEL` | Default model | - |
| `DTLINE_SCHEDULER` | Default scheduler | `Euler A Trailing` |
| `DTLINE_STEPS` | Default steps | `16` |
| `DTLINE_CFG` | Default CFG scale | `5.0` |
| `DTLINE_SIZE` | Default image size | `1:1 1024x1024` |
| `DTLINE_INSECURE` | Disable TLS (0 or 1) | `0` |
| `DTLINE_VERIFY_SSL` | Verify TLS certs (0 or 1) | `0` |
| `DTLINE_SSL_CERT` | Path to root CA certificate | `~/.local/dtline/root_ca.crt` |
| `DTLINE_OUTPUT_DIR` | Default output directory | `~/.local/dtline/outputs` |
| `DTLINE_CLIP_SKIP` | Default CLIP skip layers | `1` |
| `DTLINE_NO_UPDATE_CHECK` | Disable the daily update check (`1`) | - |

## Image Metadata

Generated PNGs embed two metadata families automatically:

- **A1111/Forge**: `parameters` (prompt, negative prompt, settings, and
  `<lora:stem:weight>` tokens) — readable by the broader SD ecosystem
  (ComfyUI, A1111 PNG-info tools)
- **Draw Things**: `Description`, `Comment` (sorted-key JSON using DT keys:
  `c`/`uc` prompt pair, `model` as the checkpoint filename, `lora` entries)
  and `Software` — so the app and DT tooling can read the file
- **`dtline`** (JSON, extra chunk): full structured record — display model +
  resolved filename, preset, scheduler, shift, clip skip, LoRAs (file +
  weight), dtline version, timestamp. Agents can recover exact generation
  parameters from any output PNG for reruns or follow-up edits:

```bash
python3 -c "from PIL import Image; import json; \
  print(json.loads(Image.open('out.png').info['dtline'])['seed'])"
```

Seed reruns are pixel-identical; only the embedded timestamps differ.

### Update Checks

dtline checks for new versions at most once per 24h (cached check, daemon
thread — never delays startup or blocks offline runs). The notice goes to
**stderr only**, keeping stdout clean for `--json` parsing. Opt out with
`DTLINE_NO_UPDATE_CHECK=1`.

## Usage

### Generate an Image

```bash
dtline generate "a beautiful landscape at sunset"
```

With options:

```bash
dtline generate "a cat" \
  --model "Z Image Turbo 1.0 (8-bit S)" \
  --preset zimage_updated \
  --aspect-ratio 3:4 \
  --steps 8 \
  --seed 42 \
  --clip-skip 2  # Required for Pony/Illustrious models
```

For Pony/Illustrious models (SDXL-based), you must specify `--clip-skip 2`:

```bash
dtline generate "1girl" \
  --model "Wendigo2 (8-bit)" \
  --preset "Pony/SDXL (Official)" \
  --clip-skip 2 \
  --negative-preset "Straysignal's Chroma negative"
```

### Refiner (Mid-Run Model Switch)

Switch models mid-generation: the base model runs the first `--refiner-start`
fraction of the steps, then the refiner checkpoint finishes the same trajectory.
Both models must share a latent family — compare `version` from
`dtline info` on each (e.g. `cosmos2.5_2b` ↔ `cosmos2.5_2b`,
`sdxl_base_v0.9` ↔ `sdxl_base_v0.9`). Beyond the classic refiner use, any
same-family checkpoint works as a style change (photoreal base, retro-anime
refiner):

```bash
dtline generate "1girl, portrait" \
  --model "pornmasterPro_realismILV4 (8-bit)" \
  --refiner-model "WendigoRetro (8-bit)" \
  --refiner-start 0.4 \
  --preset ponysdxl_official --clip-skip 2
```

`--refiner-start` is the fraction of steps the BASE runs (default 0.85 ≈
classic last-15% polish; 0.3–0.5 gives a visible style shift). Presets accept
`refinerModel` / `refinerStart` keys (Draw Things preset exports already carry
`refinerModel`). The refiner model is recorded in the PNG metadata for reruns.

### Edit an Image

Edit an existing image using AI instructions (img2img with edit models):

```bash
dtline edit photo.png "make it sunset"
# --output <file|path> works on generate, edit, and moodboard
```

**Note:** For edit/kontext models (FLUX Klein, Qwen Image Edit, etc.), dtline **automatically sets strength=1.0** regardless of user input. This is required by these models - setting strength lower will corrupt the reference encoding and produce poor results.

```bash
dtline edit photo.png "make the car red" \
  --model "FLUX.2 [klein] 4B (6-bit)" \
  --preset klein_official
  # strength is automatically set to 1.0 for Klein models
```

With options:

```bash
dtline edit photo.png "add cyberpunk style" \
  --model "FLUX.2 [klein] 4B (6-bit)" \
  --preset klein_official \
  --steps 4 \
  --cfg 1.0 \
  --image-guidance-scale 1.5 \
  --seed 42
```

**Workflow Example:**

```bash
# Step 1: Generate base image with Z Image Turbo
dtline generate "a white sports car on mountain road" \
  --model "Z Image Turbo 1.0 (8-bit S)" \
  --preset zimage_updated \
  --seed 42

# Step 2: Edit with FLUX Klein to change color
dtline edit outputs/dtline_*.png "make the car red" \
  --model "FLUX.2 [klein] 4B (8-bit S)" \
  --preset klein_official
```

**Edit Model Detection:**

dtline automatically detects edit models and sets strength=1.0 for:
- FLUX Klein models (kontext)
- Qwen Image Edit models
- InstructPix2Pix models
- Other models with "edit", "kontext", "instruct", or "pix2pix" in the name

For standard img2img models (SD 1.5, SDXL, etc.), you can control strength manually:

```bash
dtline edit photo.png "add oil painting effect" \
  --model "Juggernaut Reborn" \
  --strength 0.75  # Works for standard img2img
```

### Chained Models (Automated img2img)

Generate with one model, then pass the result through other models as img2img —
useful for cross-family looks (composition from one family, rendering from
another). Every stage uses the same prompt and seed; each stage can have its
own preset and step count.

```bash
dtline chain "<prompt>" \
  --stage "<model-a>:<steps>[:<preset>[:<strength>]]" \
  --stage "<model-b>:<steps>[:<preset>[:<strength>]]" \
  [--strength 0.75] [--seed N] [--aspect-ratio 3:4] [--output final.png]
```

- Stage 1 is text-to-image; every later stage is img2img from the previous
  stage's output.
- `--strength` (default 0.75) applies to img2img stages; a per-stage strength
  in the fourth field overrides it.
- Presets supply CFG/sampler/shift/LoRAs for that stage; an explicit step count
  in the stage always wins.
- Intermediate images are kept. The final PNG records the whole chain as a
  `chain` block (stage, model_file, steps, strength, path) in both the `dtline`
  JSON chunk and the Draw Things `Comment` chunk.
- Stages may come from different model families — img2img does not require a
  shared latent family (that constraint applies to the refiner feature).

### Video Generation (LTX 2.3)

Generate video with synchronized audio. Requires the `video` extra
(`pip install -e ".[video]"` for imageio + imageio-ffmpeg).

```bash
# Quick test: 9 frames (fastest)
dtline generate "a cat running through a sunny field" \
  --model "LTX-2.3 22B [distilled] 1.1 (6-bit)" \
  --preset ltx23_official \
  --num-frames 9

# Full quality: 121 frames (official preset default, slow)
dtline generate "a cat running through a sunny field" \
  --model "LTX-2.3 22B [distilled] 1.1 (6-bit)" \
  --preset ltx23_official
```

Key constraints:
- **Frames: 9 to 257** (9 = 8 latent + 1; Draw Things caps at 257). Use `--num-frames 9` for quick tests
- **LTX outputs fixed 25 fps** regardless of settings
- The preset bundles hires fix (640x384 → 1280x768), TCD Trailing sampler, shift 5
- Output is an mp4 with audio muxed in (audio is sanitized — LTX's AudioVAE can emit NaN/Inf samples)

### Prompt Expander Models (Ernie, Ideogram 4)

Some models require prompts in an expanded/structured format before they work
well. dtline bundles the official expansion prompts in the presets:

- **Ernie Image Turbo**: long-form detailed image description (~1000 tokens)
- **Ideogram 4 Instant**: strict minified JSON `{"aspect_ratio":"W:H","high_level_description":"...",...}`

**AI agents MUST retrieve and apply the expander before calling `dtline generate`:**

```bash
# Get the expander system prompt
dtline preset-info ernie --json | jq -r '.prompt_expander'

# Apply it to the user's prompt with your LLM of choice, then:
dtline generate "<expanded prompt>" --model "ERNIE Image Turbo 1.0 (8-bit S)" --preset ernie
```

Skipping the expander gives degraded results — these models are trained to
expect the structured format.

### LoRAs

`--lora` accepts either the display name or the full filename, repeatable:

```bash
dtline generate "a cat" --lora "Hyper SDXL 4-Step" --lora "Detail Tweaker LoRA:0.7"
```

Presets can bundle LoRAs (applied automatically). For example, `anima_turbo`
carries `anima_turbo_lora_v0.2_lora_f16.ckpt` — the turbo LoRA reduces steps
from 30 to 8:

```bash
# LoRA applied automatically from preset
dtline generate "prompt" --model anima_basev10_i8x.ckpt --preset anima_turbo
```

> ⚠️ Wrong LoRA names fail **silently** server-side — always verify with
> `dtline list-models` (LoRA section lists exact filenames).

### Moodboard / Multiple Reference Images

Generate images using multiple reference images (IP-Adapter style) for composition:

```bash
dtline moodboard "person from image 1 wearing outfit from image 2" person.png outfit.png
```

**Note:** For edit/kontext models (FLUX.2 Klein), use `hint_type="shuffle"` internally which properly encodes reference images as visual tokens. For IP-Adapter models, it uses `"ipadapterplus"`.

**Example - Car Showroom:**

```bash
# Generate base images first
dtline generate "white sports car" --model "Z Image Turbo 1.0 (8-bit S)" --preset zimage_updated --seed 42
dtline edit outputs/dtline_*.png "make it red" --model "FLUX.2 [klein] 4B (8-bit S)" --preset klein_official --seed 123
dtline edit outputs/dtline_*.png "make it blue" --model "FLUX.2 [klein] 4B (8-bit S)" --preset klein_official --seed 456

# Then combine them with moodboard
dtline moodboard "the car from image 1 in a showroom, with the car from image 2 on the left and the car from image 3 on the right, keep the colors the same" \
  white_car.png red_car.png blue_car.png \
  --model "FLUX.2 [klein] 9B (6-bit)" \
  --preset klein_official \
  --seed 999
```

**Usage:**

```bash
dtline moodboard <instruction> <image1> [image2] [image3] [image4] [image5] [options]
```

- Supports 1-5 reference images
- Uses `"shuffle"` hint type for edit/kontext models (automatically detected)
- Reference images are weighted equally by default
- Best results with edit models like FLUX.2 Klein

### List Available Models

```bash
dtline list-models
dtline list-models --json
```

### Get Model Information

```bash
dtline info flux_1_schnell_q8p.ckpt
```

### List Presets

```bash
dtline list-presets
dtline list-presets --json
```

### Show Preset Details (including prompt expanders)

```bash
dtline preset-info ernie
dtline preset-info ltx23_official --json   # programmatic access
```

Shows full preset configuration. For models that require prompt expansion
(Ernie, Ideogram 4), the `prompt_expander` field in `--json` output contains
the full system prompt AI agents must apply to user prompts before generating.

### List Aspect Ratios

```bash
dtline list-aspect-ratios
dtline list-aspect-ratios --json
```

### List Negative Prompt Presets

```bash
dtline list-negative-prompts
dtline list-negative-prompts --json
```

### Show Configuration

```bash
dtline config
dtline config --json
```

## Output Formats

### Human Output (Default)

```
Generating image...
Prompt: a beautiful landscape at sunset
Model: Z Image Turbo 1.0 (8-bit S)
Size: 1024x1024
Preset: zimage_updated
✓ Generated: /home/user/.local/dtline/outputs/dtline_20250406_120000_12345.png (1.2MB, seed=12345, 12.3s)
```

### JSON Output

```bash
dtline generate "a cat" --json
```

```json
{
  "success": true,
  "images": [
    {
      "path": "/home/user/.local/dtline/outputs/dtline_20250406_120000_12345.png",
      "bytes": 1245184,
      "seed": 12345
    }
  ],
  "metadata": {
    "model": "Z Image Turbo 1.0 (8-bit S)",
    "steps": 8,
    "cfg": 1.0,
    "scheduler": "UniPC Trailing",
    "width": 1024,
    "height": 1024,
    "seed": 12345,
    "duration_seconds": 12.3,
    "prompt": "a cat"
  }
}
```

### Error Output

```json
{
  "success": false,
  "error": {
    "code": "CONNECTION_ERROR",
    "message": "Failed to connect to Draw Things gRPC server",
    "details": "Connection refused"
  }
}
```

## TLS and Security

The Draw Things server uses a self-signed TLS certificate signed by "Draw Things Root CA".
The installer automatically downloads the root CA certificate to `~/.local/dtline/root_ca.crt`.

If TLS connection fails:

```bash
# Try with certificate verification
dtline generate "a cat" --verify-ssl --ssl-cert ~/.local/dtline/root_ca.crt

# Or disable TLS entirely (not recommended for production)
dtline generate "a cat" --insecure
```

## Updating

```bash
cd ~/.local/dtline
git pull
source bin/activate
pip install -e .
```

## Uninstalling

```bash
chmod +x uninstall.sh
./uninstall.sh
```

Then manually remove dtline-related lines from your `~/.bashrc` or `~/.zshrc`.

## Server Warnings

> ⚠️  The Draw Things server processes ONE request at a time.
> Do not send parallel requests.

> ⚠️  Always check `dtline list-models` before generating — model names differ
> across servers (versions/quantizations), and requesting a missing model can
> crash the server.

## License

MIT License

## Credits

- [Draw Things](https://drawthings.ai/) - Image generation app
- [Draw Things Community](https://github.com/drawthingsai/draw-things-community) - Open-source server implementation
