"""
01_upscale_GHSPOP.py
Upscale GHS-POP 30 arc-second population data to coarser resolutions.

Aggregates by summing population within blocks, preserving total population.
Produces 0.5-degree (m30) and 5-minute (m5) resolution outputs.
"""
import os
import numpy as np
from config import (
    ghspop_path, UPSCALED_POP_DIR, GLB_SHAPE, YEARS, RESOLUTIONS, ensure_dir
)


def upscale_population(input_path, output_path, upscale_factor):
    in_rows, in_cols = GLB_SHAPE
    out_rows = in_rows // upscale_factor
    out_cols = in_cols // upscale_factor

    data = np.fromfile(input_path, dtype=np.float32).reshape(in_rows, in_cols)
    total_before = np.sum(data)

    crop_rows = out_rows * upscale_factor
    crop_cols = out_cols * upscale_factor
    data_cropped = data[:crop_rows, :crop_cols]

    data_reshaped = data_cropped.reshape(out_rows, upscale_factor, out_cols, upscale_factor)
    data_upscaled = data_reshaped.sum(axis=(1, 3))
    total_after = np.sum(data_upscaled)

    data_upscaled.astype(np.float32).tofile(output_path)
    print(f"Saved: {output_path} | Shape: {data_upscaled.shape}")
    print(f"  Total before: {total_before:,.0f} | Total after: {total_after:,.0f}")


if __name__ == "__main__":
    ensure_dir(UPSCALED_POP_DIR)

    for year in YEARS:
        input_file = ghspop_path(year)
        for res_label, res_info in RESOLUTIONS.items():
            output_file = os.path.join(UPSCALED_POP_DIR, f"GHS_POP_{year}_glb.{res_label}")
            upscale_population(input_file, output_file, res_info["factor"])
