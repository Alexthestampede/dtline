#!/usr/bin/env python3
"""Offline regression tests for moodboard encoding and gRPC request limits."""

import struct
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from drawthings_client import (  # noqa: E402
    DrawThingsClient,
    ImageGenerationConfig,
    ReferenceImage,
)


def tensor_dimensions(tensor):
    """Return (width, height) from an uncompressed CCV tensor header."""
    height, width = struct.unpack_from("<II", tensor, 24)
    return width, height


def make_config(width=64, height=128):
    return ImageGenerationConfig(
        model="minimax_h3_image_i4x.ckpt",
        steps=6,
        width=width,
        height=height,
        cfg_scale=1.0,
        scheduler="DDIM Trailing",
        shift=3.0,
    )


def make_offline_client():
    client = DrawThingsClient.__new__(DrawThingsClient)
    client.stub = Mock()
    client.stub.GenerateImage.return_value = iter(())
    return client


class ReferenceImageTests(unittest.TestCase):
    def test_references_are_native_size_and_input_uses_canvas(self):
        client = make_offline_client()
        references = [
            ReferenceImage(Image.new("RGB", (8, 6)), weight=0.25),
            {
                "image": Image.new("RGB", (12, 10)),
                "width": 4,
                "height": 2,
                "weight": 0.75,
                "hint_type": "shuffle",
            },
            Image.new("RGB", (3, 9)),
        ]

        result = client.generate_media(
            "test",
            make_config(),
            input_image=Image.new("RGB", (5, 7)),
            reference_images=references,
        )

        self.assertEqual(result.images, [])
        request = client.stub.GenerateImage.call_args.args[0]
        dimensions = [tensor_dimensions(tensor) for tensor in request.contents]
        self.assertEqual(dimensions, [(64, 128), (8, 6), (4, 2), (3, 9)])
        self.assertEqual(len(request.hints), 3)
        self.assertEqual(request.hints[0].tensors[0].weight, 0.25)
        self.assertEqual(request.hints[1].tensors[0].weight, 0.75)

    def test_reference_requires_both_optional_dimensions(self):
        client = make_offline_client()
        with self.assertRaisesRegex(ValueError, "provided together"):
            client.generate_media(
                "test",
                make_config(),
                reference_images=[
                    ReferenceImage(Image.new("RGB", (8, 6)), width=4)
                ],
            )
        client.stub.GenerateImage.assert_not_called()

    def test_encode_image_rejects_non_positive_dimensions(self):
        client = DrawThingsClient.__new__(DrawThingsClient)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            client._encode_image(Image.new("RGB", (8, 6)), 0, 6)


class GrpcOptionTests(unittest.TestCase):
    def test_large_send_limit_and_conservative_keepalive(self):
        with patch("drawthings_client.grpc.insecure_channel") as channel:
            DrawThingsClient("127.0.0.1:1", insecure=True)

        options = dict(channel.call_args.kwargs["options"])
        self.assertEqual(options["grpc.max_send_message_length"], 256 * 1024 * 1024)
        self.assertEqual(options["grpc.keepalive_permit_without_calls"], 0)
        self.assertEqual(options["grpc.http2.max_pings_without_data"], 2)
        self.assertEqual(options["grpc.http2.min_time_between_pings_ms"], 60000)

    def test_send_limit_is_configurable(self):
        with patch("drawthings_client.grpc.insecure_channel") as channel:
            client = DrawThingsClient(
                "127.0.0.1:1", insecure=True, max_send_message_length=123456
            )
            client.close()

        options = dict(channel.call_args.kwargs["options"])
        self.assertEqual(options["grpc.max_send_message_length"], 123456)


if __name__ == "__main__":
    unittest.main(verbosity=2)
