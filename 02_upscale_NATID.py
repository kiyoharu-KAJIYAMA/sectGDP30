"""
02_upscale_NATID.py
Upscale 30 arc-second national ID grid to coarser resolutions.

Uses mode (most frequent value) within each block to assign the
dominant country code.
"""
import os
import numpy as np
from config import NATID_PATH, UPSCALED_NATID_DIR, GLB_SHAPE, RESOLUTIONS, ensure_dir


def upscale_natid(input_path, output_path, factor):
    H, W = GLB_SHAPE
    natid_glb = np.fromfile(input_path, dtype=np.uint16).reshape(H, W)

    new_H, new_W = H // factor, W // factor
    result = np.zeros((new_H, new_W), dtype=np.uint16)

    for i in range(new_H):
        for j in range(new_W):
            block = natid_glb[i * factor:(i + 1) * factor,
                              j * factor:(j + 1) * factor].ravel()
            counts = np.bincount(block)
            result[i, j] = np.argmax(counts)

    result.astype(np.uint16).tofile(output_path)
    print(f"Saved: {output_path} | Shape: {result.shape}")


if __name__ == "__main__":
    ensure_dir(UPSCALED_NATID_DIR)

    for res_label, res_info in RESOLUTIONS.items():
        output_file = os.path.join(UPSCALED_NATID_DIR, f"NATID_glb.{res_label}")
        upscale_natid(NATID_PATH, output_file, res_info["factor"])
