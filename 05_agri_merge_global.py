"""
05_agri_merge_global.py
Merge per-country agricultural GDP maps into a single global map.

Reads sparse .npz files produced by 04_agri_supplier_country.py,
combines them into one global 30 arc-second binary file, and
reports any overlapping pixels between countries.
"""
import os
import numpy as np
import pandas as pd
from config import (
    AGRI_COUNTRY_DIR, AGRI_GLOBAL_DIR, COUNTRY_LIST_PATH, NATID_PATH, CTRIDX_PATH, GDP_CSV_PATH,
    GLB_SHAPE, YEARS, ensure_dir, ghspop_path, countries_with_sector_gdp, report_missing_countries
)


def conserve_national_totals(merged, year, ctr_list):
    """Make each country sum to its national agriculture GDP (in place).

    The supplier step drops GDP of population cells with no cropland in reach, and countries
    without any cropland stay empty. Countries present are rescaled; empty countries with
    national data are allocated in proportion to population.
    """
    natid_glb = np.fromfile(NATID_PATH, dtype=np.uint16).reshape(GLB_SHAPE)
    pop_glb = np.fromfile(ghspop_path(year), dtype=np.float32).reshape(GLB_SHAPE)
    ctridx = pd.read_csv(CTRIDX_PATH).set_index('GID_0')
    gdp_df = pd.read_csv(GDP_CSV_PATH)
    gdp_df.columns = gdp_df.columns.str.strip()
    col = f"{year} [YR{year}]"
    expected = countries_with_sector_gdp(year, 'agri')

    for ctrID in ctr_list:
        if ctrID not in expected or ctrID not in ctridx.index:
            continue
        rows = gdp_df[gdp_df['Country Code'] == ctrID].set_index('Series Code')[col]
        target = float(rows['NY.GDP.MKTP.KD']) * float(rows['NV.AGR.TOTL.ZS']) / 100 / 1e6
        r = ctridx.loc[ctrID]
        box = (slice(int(r['kita']), int(r['minami']) + 1), slice(int(r['nishi']), int(r['higashi']) + 1))
        mask = natid_glb[box] == int(r['Natid'])
        if target <= 0 or not mask.any():
            continue
        sub = merged[box]
        current = sub[mask].sum(dtype=np.float64)
        if current > 0:
            sub[mask] = (sub[mask].astype(np.float64) * (target / current)).astype(np.float32)
            if current / target < 0.98:
                print(f"  [{ctrID}] rescaled, {100 * current / target:.1f} % was allocated")
        else:
            w = np.clip(pop_glb[box][mask].astype(np.float64), 0, None)
            sub[mask] = (w * (target / w.sum()) if w.sum() > 0 else target / mask.sum()).astype(np.float32)
            print(f"  [{ctrID}] no cropland: {target:.2f} M$ allocated by population")


def merge_country_maps(year, input_dir, ctr_list_path, output_path):
    with open(ctr_list_path, 'r') as f:
        ctr_list = [line.strip() for line in f if line.strip()]

    merged = np.zeros(GLB_SHAPE, dtype=np.float32)
    overlap_count = np.zeros(GLB_SHAPE, dtype=np.uint16)
    merged_countries = []

    for ctrID in ctr_list:
        fpath = os.path.join(input_dir, str(year), f"{ctrID}_agriGDP_{year}.npz")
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

    conserve_national_totals(merged, year, ctr_list)

    merged.astype(np.float32).tofile(output_path)
    print(f"\nSaved: {output_path}")
    print(f"  Total GDP: {np.sum(merged):.2f} M$")
    print(f"  Overlapping pixels: {np.sum(overlap_count > 1)}")
    print(f"  Max overlap count: {np.max(overlap_count)}")
    report_missing_countries(year, 'agri', ctr_list, merged_countries)

    return merged


if __name__ == '__main__':
    ensure_dir(AGRI_GLOBAL_DIR)

    for year in YEARS:
        print(f"\n=== Merging agriculture GDP for {year} ===")
        output_path = os.path.join(AGRI_GLOBAL_DIR, f"agriGDP_{year}_glb.s30")
        merge_country_maps(year, AGRI_COUNTRY_DIR, COUNTRY_LIST_PATH, output_path)
