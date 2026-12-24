#!/usr/bin/env python3
"""
Draw Things Tensor Decoder - handles both compressed and uncompressed tensor formats.
Based on: https://github.com/kcjerrell/dt-grpc-ts
"""

import struct
import numpy as np
from PIL import Image
from typing import Optional, Tuple

# Try to import fpzip for compressed responses
try:
    import fpzip
    FPZIP_AVAILABLE = True
except ImportError:
    FPZIP_AVAILABLE = False
    print("Warning: fpzip not available. Only uncompressed responses will work.")
    print("Install with: pip install fpzip")

MAGIC_COMPRESSED = 1012247  # intBuffer[0] value indicating compression
HEADER_SIZE = 68

def decode_tensor(data: bytes) -> Tuple[np.ndarray, int, int, int]:
    """
    Decode Draw Things tensor format to numpy array.
    
    Args:
        data: Raw tensor data from ImageGenerationResponse.generatedImages
        
    Returns:
        Tuple of (image_array, width, height, channels)
        image_array is uint8 RGB for 3-channel tensors or RGBA for 4-channel
        tensors, in range [0, 255]. Draw Things sends 4-channel image tensors in
        ARGB order; this function normalizes them to RGBA.
    """
    # Read header as 32-bit unsigned integers
    header = struct.unpack_from('<32I', data, 0)

    magic = header[0]
    height = header[6]
    width = header[7]
    channels = header[8]

    is_compressed = (magic == MAGIC_COMPRESSED)

    # Get float data
    if is_compressed:
        if not FPZIP_AVAILABLE:
            raise RuntimeError("Response is compressed but fpzip is not available")
        
        # Decompress fpzip data (after 68-byte header)
        compressed_data = data[HEADER_SIZE:]
        
        # fpzip.decompress returns float32 with shape (1, height, width, channels)
        float_data = fpzip.decompress(compressed_data, order='C')
        
        # Remove batch dimension if present and ensure correct shape
        if float_data.ndim == 4 and float_data.shape[0] == 1:
            float_data = float_data[0]  # Remove batch dimension
        
        # Convert to float16 to match uncompressed format
        tensor = float_data.astype(np.float16)
            
    else:
        # Read directly as float16 from offset 68
        expected_floats = width * height * channels
        float_data = np.frombuffer(
            data[HEADER_SIZE:HEADER_SIZE + expected_floats * 2], 
            dtype=np.float16
        )
        # Reshape to image dimensions
        tensor = float_data.reshape((height, width, channels))
    
    
    # Convert from [-1, 1] to [0, 255]
    # CRITICAL: Must use 127.5 for proper symmetry with encoder
    # -1.0 → 0, 0.0 → 127.5 → 128, 1.0 → 255
    image_array = ((tensor + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

    if channels == 4:
        # Draw Things uses ARGB for 4-channel image tensors (alpha first).
        # Treating them as RGBA moves alpha into red and washes out the image
        # (visible with Qwen Image 2.1). Normalize to RGBA for PIL/PNG.
        image_array = image_array[:, :, [1, 2, 3, 0]]

    return image_array, width, height, channels

def tensor_to_pil(data: bytes) -> Image.Image:
    """
    Convert Draw Things tensor data to PIL Image.
    
    Args:
        data: Raw tensor data from ImageGenerationResponse.generatedImages
        
    Returns:
        PIL Image object
    """
    image_array, width, height, channels = decode_tensor(data)
    
    if channels == 3:
        return Image.fromarray(image_array, 'RGB')
    elif channels == 4:
        return Image.fromarray(image_array, 'RGBA')
    else:
        raise ValueError(f"Unsupported channel count: {channels}")

def save_tensor_image(data: bytes, filename: str, metadata: Optional[dict] = None):
    """
    Decode and save tensor data as PNG.
    
    Args:
        data: Raw tensor data from ImageGenerationResponse.generatedImages
        filename: Output filename (e.g., 'output.png')
        metadata: Optional metadata dict (see ``image_metadata.build_metadata``)
    """
    img = tensor_to_pil(data)
    if metadata is not None:
        from image_metadata import pnginfo_from_metadata

        img.save(filename, "PNG", pnginfo=pnginfo_from_metadata(metadata))
    else:
        img.save(filename)
    print(f"✅ Saved to {filename}")
    return img

def decode_audio_tensor(data: bytes) -> Tuple[np.ndarray, int, int]:
    """
    Decode Draw Things audio tensor format to interleaved float32 PCM samples.
    
    Audio arrives as fpzip-compressed CCV tensors of shape (channels, samples)
    — e.g. (2, N) for stereo — with float values in [-1.0, +1.0], exactly like
    image tensors. This mirrors the upstream Swift client, which reads
    Tensor<Float> from response.generatedAudio via Tensor(data:using:[.zip, .fpzip]).
    
    Args:
        data: Raw tensor data from ImageGenerationResponse.generatedAudio
        
    Returns:
        Tuple of (pcm_bytes, channels, sample_count)
        pcm_bytes is interleaved 32-bit little-endian float PCM,
        ready to be piped to ffmpeg as `-f f32le -ac channels`.
    """
    header = struct.unpack_from('<32I', data, 0)
    magic = header[0]
    height = header[6]   # channels for audio tensors
    width = header[7]    # sample count
    channels = header[8]
    
    is_compressed = (magic == MAGIC_COMPRESSED)
    
    if is_compressed:
        if not FPZIP_AVAILABLE:
            raise RuntimeError("Audio tensor is compressed but fpzip is not available")
        compressed_data = data[HEADER_SIZE:]
        float_data = fpzip.decompress(compressed_data, order='C')
        if float_data.ndim == 2:
            float_data = float_data[None, ...]  # add batch dim
    else:
        raise ValueError(
            "Audio tensor is not fpzip-compressed; uncompressed audio is not expected "
            "from the server. If this is intentional, decoding must be added for "
            f"header layout {header[:9]}."
        )
    
    # Normalize to (channels, samples)
    if float_data.ndim == 4:
        # (batch, channels, samples, 1) or similar — squeeze trailing dims
        float_data = np.squeeze(float_data)
    if float_data.ndim == 1:
        float_data = float_data[None, :]  # mono
    
    n_channels, n_samples = float_data.shape[0], float_data.shape[1]
    
    # Interleave channels: (channels, samples) -> (samples, channels)
    interleaved = float_data.T.reshape(-1)
    interleaved = np.clip(interleaved, -1.0, 1.0).astype(np.float32)
    
    return interleaved.tobytes(), n_channels, n_samples

if __name__ == '__main__':
    # Test with our generated image
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python tensor_decoder.py <tensor_file> [output.png]")
        print("\nExample:")
        print("  python tensor_decoder.py output/kitten_scale8.png output/decoded.png")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else 'decoded_output.png'
    
    with open(input_file, 'rb') as f:
        data = f.read()
    
    save_tensor_image(data, output_file)
