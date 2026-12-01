"""
07_serv_merge_global.py
Merge per-country service GDP maps into a single global map.

Reads sparse .npz files produced by 06_serv_supplier_country.py,
combines them into one global 30 arc-second binary file.
"""
import os
import numpy as np
from config import (
    SERV_COUNTRY_DIR, SERV_GLOBAL_DIR, COUNTRY_LIST_PATH,
    GLB_SHAPE, YEARS, ensure_dir, report_missing_countries
)


def merge_country_maps(year, input_dir, ctr_list_path, output_path):
    with open(ctr_list_path, 'r') as f:
        ctr_list = [line.strip() for line in f if line.strip()]

    merged = np.zeros(GLB_SHAPE, dtype=np.float32)
    overlap_count = np.zeros(GLB_SHAPE, dtype=np.uint16)
    merged_countries = []

    for ctrID in ctr_list:
        fpath = os.path.join(input_dir, str(year), f"{ctrID}_servGDP_{year}.npz")
        if not os.path.exists(fpath):
            continue

        try:
            data = np.load(fpath)
            values = data['gdp']
            iy, ix = data['indices']
        except Exception as e:
            print(f"  [ERROR] {ctrID}: {e}")
            continue

        overlap_mask = merged[iy, ix] > 0
        if np.any(overlap_mask):
            print(f"  [WARNING] Overlap in {ctrID}: {np.sum(overlap_mask)} pixels")

        merged[iy, ix] += np.nan_to_num(values)
        overlap_count[iy, ix] += 1
        merged_countries.append(ctrID)

        print(f"  [{ctrID}] sum = {np.nansum(values):.4f} M$")

    merged.astype(np.float32).tofile(output_path)
    print(f"\nSaved: {output_path}")
    print(f"  Total GDP: {np.sum(merged):.2f} M$")
    print(f"  Overlapping pixels: {np.sum(overlap_count > 1)}")
    print(f"  Max overlap count: {np.max(overlap_count)}")
    report_missing_countries(year, 'serv', ctr_list, merged_countries)

    return merged


if __name__ == '__main__':
    ensure_dir(SERV_GLOBAL_DIR)

    for year in YEARS:
        print(f"\n=== Merging service GDP for {year} ===")
        output_path = os.path.join(SERV_GLOBAL_DIR, f"servGDP_{year}_glb.s30")
        merge_country_maps(year, SERV_COUNTRY_DIR, COUNTRY_LIST_PATH, output_path)
