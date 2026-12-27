#!/usr/bin/env python3
"""Offline regression tests for bundled generation presets."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from drawthings_client import (  # noqa: E402
    ControlNetConfig,
    ImageGenerationConfig,
    LoRAConfig,
)
from presets import (  # noqa: E402
    GenerationPreset,
    PresetNotFoundError,
    get_preset,
    list_presets,
    load_preset,
)


class PresetTests(unittest.TestCase):
    def test_catalog_contains_current_preset_snapshot(self):
        presets = list_presets()
        self.assertEqual(len(presets), 36)
        self.assertEqual(len({preset.key for preset in presets}), len(presets))

    def test_every_preset_builds_and_serializes_a_config(self):
        for preset in list_presets():
            with self.subTest(preset=preset.key):
                config = preset.to_config(model="test_model.ckpt")
                self.assertIsInstance(config, ImageGenerationConfig)
                self.assertEqual(config.model, "test_model.ckpt")
                self.assertGreater(config.steps, 0)
                self.assertGreater(config.width, 0)
                self.assertGreater(config.height, 0)
                self.assertTrue(config.to_flatbuffer())

    def test_lookup_accepts_stem_and_display_name(self):
        by_stem = get_preset("krea2_turbo")
        self.assertIs(get_preset("KREA2 TURBO"), by_stem)
        self.assertIs(get_preset("krea 2 turbo (official)"), by_stem)
        with self.assertRaises(PresetNotFoundError):
            get_preset("does_not_exist")

    def test_classmethod_applies_overrides(self):
        config = ImageGenerationConfig.from_preset(
            "krea2_turbo", model="krea.ckpt", seed=42, cfg_scale=0.0
        )
        self.assertEqual(config.steps, 8)
        self.assertEqual(config.scheduler, "Euler A Trailing")
        self.assertEqual(config.shift, 3.0)
        self.assertEqual((config.width, config.height), (1024, 1024))
        self.assertEqual(config.seed, 42)
        self.assertEqual(config.cfg_scale, 0.0)

    def test_numeric_sampler_and_clip_skip(self):
        config = get_preset("ponysdxl_official").to_config(model="pony.ckpt")
        self.assertEqual(config.scheduler, "DPM++ 2M AYS")
        self.assertEqual(config.clip_skip, 2)
        self.assertEqual(config.steps, 16)
        self.assertEqual(config.cfg_scale, 5.0)

    def test_hires_fix_units_match_source_format(self):
        # Native Draw Things export: already in 64-pixel scale units.
        exported = get_preset("sd15_official").to_config(model="sd15.ckpt")
        self.assertTrue(exported.hires_fix)
        self.assertEqual(exported.hires_fix_start_width, 8)
        self.assertEqual(exported.hires_fix_start_height, 8)

        # DTLine simplified preset: pixels converted to scale units.
        simplified = get_preset("ltx23_official").to_config(model="ltx.ckpt")
        self.assertEqual(simplified.hires_fix_start_width, 10)
        self.assertEqual(simplified.hires_fix_start_height, 6)
        self.assertEqual(simplified.num_frames, 121)

    def test_tiled_decoding_pixels_are_converted(self):
        config = get_preset("minimax_h3").to_config(model="h3.ckpt")
        self.assertTrue(config.tiled_decoding)
        self.assertEqual(config.decoding_tile_width, 4)
        self.assertEqual(config.decoding_tile_height, 4)
        self.assertEqual(config.decoding_tile_overlap, 1)

    def test_lora_and_control_conversion(self):
        preset = GenerationPreset(
            key="custom",
            name="Custom",
            data={
                "base_resolution": 512,
                "recommended_steps": 4,
                "recommended_cfg": 1.0,
                "sampler": 10,
                "loras": [{"name": "style.ckpt", "weight": 0.75}],
                "controls": [
                    {
                        "file": "canny.ckpt",
                        "inputOverride": 3,
                        "targetBlocks": ["middle"],
                    }
                ],
            },
        )
        config = preset.to_config(model="custom.ckpt")
        self.assertEqual(config.loras, [LoRAConfig("style.ckpt", 0.75)])
        self.assertEqual(len(config.controls), 1)
        self.assertIsInstance(config.controls[0], ControlNetConfig)
        self.assertEqual(config.controls[0].input_override, 3)
        self.assertEqual(config.controls[0].target_blocks, ["middle"])
        self.assertTrue(config.to_flatbuffer())

        bundled_lora = get_preset("anima_turbo").to_config(model="anima.ckpt")
        self.assertEqual(len(bundled_lora.loras), 1)
        self.assertEqual(bundled_lora.loras[0].weight, 1.0)

    def test_prompt_expander_metadata_is_retained(self):
        preset = get_preset("ideogram4_instant")
        self.assertIn("JSON formatter", preset.prompt_expander_system)
        self.assertTrue(preset.to_config(model="ideogram.ckpt").expand_prompt_to_json)

    def test_ideogram_46_official_export(self):
        for lookup in ("ideogram46_official", "Ideogram 4.6 (Official)"):
            self.assertEqual(get_preset(lookup).key, "ideogram46_official")

        preset = get_preset("ideogram46_official")
        self.assertEqual(preset.name, "Ideogram 4.6 (Official)")
        self.assertNotIn("seed", preset.data)
        self.assertNotIn("model", preset.data)

        config = preset.to_config(model="ideogram_4.6_dev_i4x.ckpt")
        self.assertEqual(config.model, "ideogram_4.6_dev_i4x.ckpt")
        self.assertEqual(config.steps, 12)
        self.assertEqual(config.cfg_scale, 1.0)
        self.assertEqual(config.scheduler, "DDIM Trailing")
        self.assertEqual(config.shift, 3.85)
        self.assertEqual((config.width, config.height), (1024, 1024))
        self.assertFalse(config.expand_prompt_to_json)
        self.assertTrue(config.to_flatbuffer())

    def test_load_custom_json(self):
        data = {
            "name": "Custom",
            "base_resolution": 512,
            "recommended_steps": 4,
            "recommended_cfg": 1.0,
            "sampler": 10,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "custom.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            preset = load_preset(path)

        self.assertEqual(preset.key, "custom")
        self.assertEqual(preset.name, "Custom")
        config = preset.to_config(model="custom.ckpt", cfg_scale=0.0)
        self.assertEqual((config.width, config.height), (512, 512))
        self.assertEqual(config.scheduler, "Euler A Trailing")
        self.assertEqual(config.cfg_scale, 0.0)

    def test_invalid_sampler_fails_clearly(self):
        for sampler in (99, "not a sampler"):
            with self.subTest(sampler=sampler):
                preset = GenerationPreset(
                    key="bad",
                    name="Bad",
                    data={"sampler": sampler},
                )
                with self.assertRaises(ValueError):
                    preset.to_config(model="test.ckpt")


class TestSnapbackSchema(unittest.TestCase):
    """Round-trip the snapback fields synced from upstream config.fbs (slots 92-96)."""

    @staticmethod
    def _config(**overrides):
        kwargs = dict(
            model="test.ckpt",
            steps=20,
            width=512,
            height=512,
            cfg_scale=7.0,
            scheduler="Euler",
            seed=42,
        )
        kwargs.update(overrides)
        return ImageGenerationConfig(**kwargs)

    @staticmethod
    def _table(config):
        import GenerationConfiguration as GC

        return GC.GenerationConfiguration.GetRootAs(config.to_flatbuffer())

    def test_vtable_covers_slot_96(self):
        # All snapback slots written => vtable holds 2 header words + 97 slot offsets.
        config = self._config(
            snapback=True,
            snapback_pixel_difference=25.5,
            snapback_blur=4.0,
            snapback_feather=30.0,
            snapback_shade_match=False,
        )
        buf = config.to_flatbuffer()
        root = int.from_bytes(buf[0:4], "little")
        vtable = root - int.from_bytes(buf[root : root + 4], "little", signed=True)
        vt_size = int.from_bytes(buf[vtable : vtable + 2], "little")
        self.assertGreaterEqual(vt_size, 4 + 2 * 97)

    def test_snapback_overrides_round_trip(self):
        config = self._config(
            snapback=True,
            snapback_pixel_difference=25.5,
            snapback_blur=4.0,
            snapback_feather=30.0,
            snapback_shade_match=False,
        )
        tab = self._table(config)
        self.assertTrue(tab.Snapback())
        self.assertAlmostEqual(tab.SnapbackPixelDifference(), 25.5, places=5)
        self.assertAlmostEqual(tab.SnapbackBlur(), 4.0, places=5)
        self.assertAlmostEqual(tab.SnapbackFeather(), 30.0, places=5)
        self.assertFalse(tab.SnapbackShadeMatch())

    def test_snapback_defaults_match_upstream(self):
        tab = self._table(self._config())
        self.assertFalse(tab.Snapback())
        self.assertAlmostEqual(tab.SnapbackPixelDifference(), 15.0, places=5)
        self.assertAlmostEqual(tab.SnapbackBlur(), 8.0, places=5)
        self.assertAlmostEqual(tab.SnapbackFeather(), 60.0, places=5)
        self.assertTrue(tab.SnapbackShadeMatch())


class PresetLLMMetadataTests(unittest.TestCase):
    def test_preset_llm_block_is_exposed_and_normalized(self):
        preset = {
            "name": "LLM Preset",
            "base_resolution": 1024,
            "recommended_steps": 8,
            "recommended_cfg": 1.0,
            "sampler": "DDIM Trailing",
            "llm": {
                "numCtx": 8192,
                "topP": 0.9,
                "top_k": 40,
                "repeatLastN": 512,
                "temperature": 0.85,
                "junk": 1,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "llm_preset.json"
            path.write_text(json.dumps(preset))
            loaded = load_preset(path)

        self.assertEqual(
            loaded.llm,
            {
                "num_ctx": 8192,
                "top_p": 0.9,
                "top_k": 40,
                "repeat_last_n": 512,
                "temperature": 0.85,
            },
        )
        config = loaded.to_config(model="x.ckpt")
        self.assertEqual(config.steps, 8)
        self.assertEqual(config.scheduler, "DDIM Trailing")


if __name__ == "__main__":
    unittest.main(verbosity=2)
