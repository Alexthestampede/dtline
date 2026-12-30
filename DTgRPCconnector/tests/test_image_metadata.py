#!/usr/bin/env python3
"""Offline tests for standardized PNG metadata (no server required)."""

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from drawthings_client import DrawThingsClient, ImageGenerationConfig, LoRAConfig  # noqa: E402
from image_metadata import (  # noqa: E402
    build_metadata,
    description_text,
    lora_tokens,
    normalize_metadata,
    parameters_text,
    pnginfo_from_metadata,
)
from tensor_decoder import save_tensor_image  # noqa: E402


def _config() -> ImageGenerationConfig:
    return ImageGenerationConfig(
        model="novamatuream_v2029b_i8x.ckpt",
        steps=30,
        width=1024,
        height=1024,
        cfg_scale=4.0,
        scheduler="DDIM Trailing",
        shift=3.1581929,
        clip_skip=2,
        seed=185743714,
        loras=[LoRAConfig(file="anima_turbo_lora_v0.2_lora_f16.ckpt", weight=1.0)],
    )


def _argb_tensor(height: int = 4, width: int = 4):
    header = bytearray(68)
    struct.pack_into("<I", header, 0, 0)  # uncompressed
    struct.pack_into("<I", header, 4, 0x1)
    struct.pack_into("<I", header, 8, 0x02)  # NHWC
    struct.pack_into("<I", header, 12, 0x20000)  # float16
    struct.pack_into("<I", header, 20, 1)
    struct.pack_into("<I", header, 24, height)
    struct.pack_into("<I", header, 28, width)
    struct.pack_into("<I", header, 32, 4)
    pixels = np.zeros((height, width, 4), dtype=np.float16)
    pixels[..., 1] = 1.0  # ARGB: channel 0 is alpha, so this is red
    pixels[..., 0] = 1.0  # opaque
    return bytes(header) + pixels.tobytes()


class ImageMetadataTests(unittest.TestCase):
    def test_build_metadata_uses_draw_things_keys(self):
        meta = build_metadata(_config(), "a portrait", "- blurry")
        self.assertEqual(meta["c"], "a portrait")
        self.assertEqual(meta["uc"], "- blurry")
        self.assertEqual(meta["steps"], 30)
        self.assertEqual(meta["sampler"], "DDIM Trailing")
        self.assertEqual(meta["scale"], 4.0)
        self.assertEqual(meta["seed"], 185743714)
        self.assertEqual(meta["size"], "1024x1024")
        self.assertEqual(meta["model"], "novamatuream_v2029b_i8x.ckpt")
        self.assertAlmostEqual(meta["shift"], 3.1581929)
        self.assertEqual(meta["clip_skip"], 2)
        self.assertEqual(
            meta["lora"],
            [{"model": "anima_turbo_lora_v0.2_lora_f16.ckpt", "weight": 1.0}],
        )
        self.assertNotIn("loras", meta)

    def test_normalize_legacy_dtline_metadata(self):
        meta = normalize_metadata(
            {
                "prompt": "p",
                "negative_prompt": "n",
                "cfg": 3.5,
                "scheduler": "Euler A Trailing",
                "size_label": "512x512",
                "loras": [{"file": "style.ckpt", "weight": 0.8}],
            }
        )
        self.assertEqual(meta["c"], "p")
        self.assertEqual(meta["uc"], "n")
        self.assertEqual(meta["scale"], 3.5)
        self.assertEqual(meta["sampler"], "Euler A Trailing")
        self.assertEqual(meta["size"], "512x512")
        self.assertEqual(meta["lora"], [{"model": "style.ckpt", "weight": 0.8}])

    def test_a1111_parameters_include_lora_tokens(self):
        meta = build_metadata(_config(), "a portrait", "- blurry")
        self.assertEqual(
            lora_tokens(meta), ["<lora:anima_turbo_lora_v0.2_lora_f16:1>"]
        )
        text = parameters_text(meta)
        self.assertIn("a portrait <lora:anima_turbo_lora_v0.2_lora_f16:1>", text)
        self.assertIn("Negative prompt: - blurry", text)
        self.assertIn("Steps: 30", text)
        self.assertIn("Sampler: DDIM Trailing", text)
        self.assertIn("CFG scale: 4", text)
        self.assertIn("Size: 1024x1024", text)
        self.assertIn("Model: novamatuream_v2029b_i8x.ckpt", text)

    def test_description_is_human_readable(self):
        text = description_text(build_metadata(_config(), "a portrait"))
        self.assertIn("Model: novamatuream_v2029b_i8x.ckpt", text)
        self.assertIn("LoRA Model: anima_turbo_lora_v0.2_lora_f16.ckpt", text)

    def test_png_chunks_round_trip(self):
        meta = build_metadata(_config(), "a portrait", "- blurry")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.png"
            Image.new("RGB", (4, 4), (255, 0, 0)).save(
                path, "PNG", pnginfo=pnginfo_from_metadata(meta)
            )
            with Image.open(path) as img:
                info = img.info
                self.assertEqual(info["Software"], "DTgRPCconnector")
                self.assertIn("a portrait", info["parameters"])
                self.assertIn("<lora:anima_turbo_lora_v0.2_lora_f16:1>", info["parameters"])
                self.assertEqual(
                    json.loads(info["Comment"]),
                    meta,
                )
                self.assertIn("Model:", info["Description"])

    def test_save_images_embeds_metadata(self):
        meta = build_metadata(_config(), "a portrait")
        with tempfile.TemporaryDirectory() as tmp:
            saved = DrawThingsClient.save_images(
                None, [_argb_tensor()], output_dir=tmp, prefix="t", metadata=meta
            )
            with Image.open(saved[0]) as img:
                self.assertEqual(img.mode, "RGBA")
                self.assertIn("parameters", img.info)
                self.assertEqual(json.loads(img.info["Comment"]), meta)

    def test_save_tensor_image_embeds_metadata(self):
        meta = build_metadata(_config(), "a portrait")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tensor.png"
            save_tensor_image(_argb_tensor(), str(path), metadata=meta)
            with Image.open(path) as img:
                self.assertIn("parameters", img.info)

    def test_no_metadata_keeps_png_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved = DrawThingsClient.save_images(
                None, [_argb_tensor()], output_dir=tmp, prefix="t"
            )
            with Image.open(saved[0]) as img:
                self.assertNotIn("parameters", img.info)

    def test_llm_settings_are_normalized(self):
        meta = build_metadata(
            _config(),
            "a portrait",
            llm={
                "model": "qwen3:8b",
                "numCtx": 8192,
                "topP": 0.9,
                "top_k": 40,
                "repeatLastN": 512,
                "temperature": 0.85,
                "junk": 1,
                "stop": ["\n", "###"],
            },
        )
        self.assertEqual(
            meta["llm"],
            {
                "model": "qwen3:8b",
                "num_ctx": 8192,
                "top_p": 0.9,
                "top_k": 40,
                "repeat_last_n": 512,
                "temperature": 0.85,
                "stop": ["\n", "###"],
            },
        )

    def test_png_comment_includes_llm_block(self):
        meta = build_metadata(_config(), "p", llm={"num_ctx": 4096, "top_p": 0.9})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "llm.png"
            Image.new("RGB", (2, 2)).save(
                path, "PNG", pnginfo=pnginfo_from_metadata(meta)
            )
            with Image.open(path) as img:
                self.assertEqual(
                    json.loads(img.info["Comment"])["llm"],
                    {"num_ctx": 4096, "top_p": 0.9},
                )

    def test_structured_blocks_survive_normalization(self):
        """List-of-mapping extras (e.g. a multi-stage 'chain') are preserved."""
        meta = normalize_metadata(
            {
                "prompt": "p",
                "chain": [
                    {"stage": 1, "model_file": "a.ckpt", "steps": 10, "strength": None},
                    {"stage": 2, "model_file": "b.ckpt", "steps": 20, "strength": 0.6},
                ],
            }
        )
        self.assertEqual([s["stage"] for s in meta["chain"]], [1, 2])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chain.png"
            Image.new("RGB", (2, 2)).save(
                path, "PNG", pnginfo=pnginfo_from_metadata(meta)
            )
            with Image.open(path) as img:
                comment = json.loads(img.info["Comment"])
                self.assertEqual(len(comment["chain"]), 2)
                self.assertEqual(comment["chain"][1]["strength"], 0.6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
