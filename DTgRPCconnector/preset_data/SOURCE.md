# Preset catalog source

The catalog contains 36 generation preset JSON files:

- 34 were copied from [DTLine](https://github.com/Alexthestampede/dtline),
  directory `settings/presets/`, at commit
  [`b32543494bdb255c9be48a0d5e3925305eb2fda5`](https://github.com/Alexthestampede/dtline/commit/b32543494bdb255c9be48a0d5e3925305eb2fda5)
  (2026-11-21). Those JSON files are unmodified.
- `ideogram46_official.json` and `anima29_official.json` were normalized from
  user-provided official Draw Things exports preserved verbatim at
  `source_exports/ideogram46_official.txt` and
  `source_exports/anima29_official.txt`. Their captured seeds and model
  filenames are intentionally not part of the reusable presets.

`../presets.py` loads this catalog and converts both DTLine's simplified keys
and native Draw Things preset-export keys into `ImageGenerationConfig` values.
Prompt-expander system prompts remain available as preset metadata; the gRPC
client does not call an external LLM itself. A preset may also carry an `llm`
block with recommended expander sampling settings (`num_ctx`, `top_p`,
`top_k`, `repeat_last_n`, `temperature`, …), exposed as `preset.llm`; pass the
same dict to `image_metadata.build_metadata(..., llm=...)` to record the
settings actually used.

After syncing a newer catalog, run `python tests/test_presets.py` and update the
expected catalog count in that test.
