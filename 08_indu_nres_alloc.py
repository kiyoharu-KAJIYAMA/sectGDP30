"""
08_indu_nres_alloc.py
Industry LUB-method: direct allocation to non-residential (NRES) pixels.

Unlike agriculture and service sectors, industry GDP bypasses the PB-method
step and is directly allocated to non-residential land use pixels proportionally
to their NRES area within each country.

For each country:
    Industry_GDP_per_pixel = Total_Industry_GDP / sum(NRES_i) * NRES_i

Reference: Shoji et al. (2025), Section 2.1.5, Eq. (3)-(4)
"""
import os
import numpy as np
import pandas as pd
from config import (
    NATID_PATH, GDP_CSV_PATH, CTRIDX_PATH, COUNTRY_LIST_PATH,
    nonresidential_path, INDU_GLOBAL_DIR, GLB_SHAPE, YEARS, ensure_dir
)


def get_industry_gdp(year, country_code, gdp_path):
    gdp_df = pd.read_csv(gdp_path)
    gdp_df.columns = gdp_df.columns.str.strip()
    gdp_df = gdp_df.replace("..", np.nan)
    gdp_df = gdp_df.infer_objects(copy=False)

    year_col = f"{year} [YR{year}]"

    total_row = gdp_df[(gdp_df['Country Code'] == country_code) &
                       (gdp_df['Series Code'] == 'NY.GDP.MKTP.KD')]
    indu_row = gdp_df[(gdp_df['Country Code'] == country_code) &
                      (gdp_df['Series Code'] == 'NV.IND.TOTL.ZS')]

    if (total_row.empty or indu_row.empty or
            pd.isna(total_row[year_col].values[0]) or
            pd.isna(indu_row[year_col].values[0])):
        return None

    total_gdp = float(total_row[year_col].values[0])
    indu_ratio = float(indu_row[year_col].values[0])
    indu_gdp = (total_gdp * indu_ratio / 100) / 1e6  # million USD
    return indu_gdp


if __name__ == '__main__':
    ensure_dir(INDU_GLOBAL_DIR)

    ctridx_table = pd.read_csv(CTRIDX_PATH)
    with open(COUNTRY_LIST_PATH, 'r') as f:
        ctr_list = [line.strip() for line in f if line.strip()]

    natid_mask = np.fromfile(NATID_PATH, dtype=np.uint16).reshape(GLB_SHAPE)

    for year in YEARS:
        print(f"\n=== Year: {year} ===")
        nres_glb = np.fromfile(nonresidential_path(year), dtype=np.float32).reshape(GLB_SHAPE)
        indu_glb = np.zeros(GLB_SHAPE, dtype=np.float32)

        total_allocated = 0.0

        for ctrID in ctr_list:
            try:
                natid = int(ctridx_table[ctridx_table['GID_0'] == ctrID]['Natid'].iloc[0])
            except Exception:
                continue

            indu_gdp = get_industry_gdp(year, ctrID, GDP_CSV_PATH)
            if indu_gdp is None:
                continue

            ctr_mask = (natid_mask == natid)
            nres_country = nres_glb[ctr_mask]
            nres_sum = np.sum(nres_country)

            if nres_sum == 0:
                # Fallback: distribute evenly across country pixels
                n_pixels = np.sum(ctr_mask)
                if n_pixels > 0:
                    indu_glb[ctr_mask] = indu_gdp / n_pixels
                    print(f"  [{ctrID}] No NRES pixels, distributed evenly to {n_pixels} pixels")
            else:
                # Proportional allocation to NRES pixels
                gdp_per_nres = indu_gdp / nres_sum
                indu_glb[ctr_mask] = nres_country * gdp_per_nres

            allocated = np.sum(indu_glb[ctr_mask])
            total_allocated += allocated
            print(f"  [{ctrID}] indu_gdp={indu_gdp:.2f} M$ | allocated={allocated:.2f} M$")

        output_path = os.path.join(INDU_GLOBAL_DIR, f"induGDP_{year}_glb.s30")
        indu_glb.astype(np.float32).tofile(output_path)
        print(f"\nSaved: {output_path}")
        print(f"  Total industry GDP allocated: {total_allocated:.2f} M$")
