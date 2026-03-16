"""
04_agri_supplier_country.py
Agriculture LUB-method: per-country supplier effect with cropland allocation.

For each country:
1. Upscale population to intermediate resolution and distribute agricultural GDP
   proportionally (PB-method at coarse resolution)
2. Apply supplier effect: redistribute GDP from population centers to nearby
   cropland pixels using a linear distance-decay function
   (full weight within 150 km, linearly decaying to zero at 300 km)
3. Save per-country sparse GDP maps (.npz)

Reference: Shoji et al. (2025), Section 2.1.3, Eq. (2)
"""
import os
import numpy as np
import pandas as pd
from config import (
    ghspop_path, NATID_PATH, GDP_CSV_PATH, CTRIDX_PATH, COUNTRY_LIST_PATH,
    cropland_path, AGRI_COUNTRY_DIR, GLB_SHAPE, YEARS,
    AGRI_KM_INNER, AGRI_KM_OUTER, AGRI_BLOCK_SIZE, ensure_dir
)


def load_country_info(ctridx_path, ctrID):
    df = pd.read_csv(ctridx_path)
    natid = int(df[df["GID_0"] == ctrID]["Natid"].iloc[0])
    return natid


def get_sectoral_gdp(year, country_code, gdp_path, sector='agri'):
    sector_code_map = {
        'agri': 'NV.AGR.TOTL.ZS',
        'serv': 'NV.SRV.TOTL.ZS',
        'indu': 'NV.IND.TOTL.ZS',
    }
    keyword = sector_code_map[sector]
    gdp_df = pd.read_csv(gdp_path)
    gdp_df.columns = gdp_df.columns.str.strip()
    gdp_df = gdp_df.replace("..", np.nan)
    gdp_df = gdp_df.infer_objects(copy=False)

    year_col = f"{year} [YR{year}]"

    total_row = gdp_df[(gdp_df['Country Code'] == country_code) &
                       (gdp_df['Series Code'] == 'NY.GDP.MKTP.KD')]
    ratio_row = gdp_df[(gdp_df['Country Code'] == country_code) &
                       (gdp_df['Series Code'] == keyword)]

    if (total_row.empty or ratio_row.empty or
            pd.isna(total_row[year_col].values[0]) or
            pd.isna(ratio_row[year_col].values[0])):
        return None

    total_gdp = float(total_row[year_col].values[0])
    ratio = float(ratio_row[year_col].values[0])
    sect_gdp = (total_gdp * ratio / 100) / 1e6  # million USD
    return sect_gdp


def upscale_pop_sparse(ghs_pop, ctr_mask, block_size):
    """Upscale population to coarser resolution, return sparse representation."""
    pop_masked = np.where(ctr_mask, ghs_pop, np.nan)
    up_rows = GLB_SHAPE[0] // block_size
    up_cols = GLB_SHAPE[1] // block_size
    pop_upscaled = np.full((up_rows, up_cols), np.nan, dtype=np.float32)

    for i in range(up_rows):
        for j in range(up_cols):
            block = pop_masked[i * block_size:(i + 1) * block_size,
                               j * block_size:(j + 1) * block_size]
            if not np.isnan(block).all():
                pop_upscaled[i, j] = np.nansum(block)

    valid = ~np.isnan(pop_upscaled)
    total = np.nansum(pop_upscaled)
    if total == 0:
        return None, None
    weights = np.where(valid, pop_upscaled / total, 0).astype(np.float32)
    return weights, (up_rows, up_cols)


def redistribute_to_cropland(gdp_coarse, crop_mask, ctr_mask, block_size,
                             km_inner, km_outer):
    """
    Redistribute coarse-grid GDP to 30-arcsec cropland pixels using supplier effect.

    The supplier effect applies a linear distance-decay function:
    - Full weight (1.0) within km_inner
    - Linear decay from 1.0 to 0.0 between km_inner and km_outer
    - Zero weight beyond km_outer
    """
    gdp_30sec = np.zeros(GLB_SHAPE, dtype=np.float32)
    nlat, nlon = GLB_SHAPE
    km_per_cell = 1.0  # ~1 km per 30-arcsec pixel at equator
    search_radius = int(np.ceil(km_outer / km_per_cell))

    crop_valid = (crop_mask > 0) & ctr_mask

    for i in range(gdp_coarse.shape[0]):
        for j in range(gdp_coarse.shape[1]):
            gdp = gdp_coarse[i, j]
            if np.isnan(gdp) or gdp == 0:
                continue

            center_y = i * block_size + block_size // 2
            center_x = j * block_size + block_size // 2

            y_start = max(center_y - search_radius, 0)
            y_end = min(center_y + search_radius + 1, nlat)
            x_start = max(center_x - search_radius, 0)
            x_end = min(center_x + search_radius + 1, nlon)

            yy, xx = np.meshgrid(
                np.arange(y_start, y_end),
                np.arange(x_start, x_end),
                indexing='ij'
            )
            dist_km = np.sqrt((yy - center_y)**2 + (xx - center_x)**2) * km_per_cell
            is_valid = crop_valid[yy, xx] & (dist_km <= km_outer)

            if not np.any(is_valid):
                continue

            weights = np.ones_like(dist_km, dtype=np.float32)
            decay_zone = (dist_km > km_inner) & (dist_km <= km_outer)
            weights[decay_zone] = (km_outer - dist_km[decay_zone]) / (km_outer - km_inner)
            weights[dist_km > km_outer] = 0.0
            weights *= is_valid

            weight_sum = np.sum(weights)
            if weight_sum == 0:
                continue
            weights /= weight_sum

            gdp_30sec[yy, xx] += gdp * weights

    return gdp_30sec


if __name__ == '__main__':
    block_size = AGRI_BLOCK_SIZE

    with open(COUNTRY_LIST_PATH, 'r') as f:
        ctr_list = [line.strip() for line in f if line.strip()]

    for year in YEARS:
        print(f"\n=== Year: {year} ===")
        ghs_pop = np.fromfile(ghspop_path(year), dtype=np.float32).reshape(GLB_SHAPE)
        natid_mask = np.fromfile(NATID_PATH, dtype=np.uint16).reshape(GLB_SHAPE)
        crop_mask = np.fromfile(cropland_path(year), dtype=np.float32).reshape(GLB_SHAPE)

        outdir = ensure_dir(os.path.join(AGRI_COUNTRY_DIR, str(year)))

        for ctrID in ctr_list:
            outpath = os.path.join(outdir, f"{ctrID}_agriGDP_{year}.npz")
            if os.path.exists(outpath):
                continue

            try:
                natid = load_country_info(CTRIDX_PATH, ctrID)
            except Exception:
                continue

            agri_gdp = get_sectoral_gdp(year, ctrID, GDP_CSV_PATH, 'agri')
            if agri_gdp is None:
                continue

            ctr_mask = (natid_mask == natid)
            weights, coarse_shape = upscale_pop_sparse(ghs_pop, ctr_mask, block_size)
            if weights is None:
                continue

            # PB-method GDP at coarse resolution
            gdp_coarse = weights * agri_gdp

            # Redistribute to cropland with supplier effect
            gdp_30sec = redistribute_to_cropland(
                gdp_coarse.reshape(coarse_shape), crop_mask, ctr_mask,
                block_size, AGRI_KM_INNER, AGRI_KM_OUTER
            )

            valid = ctr_mask & (gdp_30sec > 0)
            if not np.any(valid):
                print(f"  [{ctrID}] No valid GDP cells, skipping.")
                continue

            np.savez_compressed(outpath,
                                gdp=gdp_30sec[valid],
                                indices=np.where(valid),
                                shape=GLB_SHAPE)

            print(f"  [{ctrID}] agri_gdp={agri_gdp:.2f} M$ | "
                  f"allocated={np.sum(gdp_30sec):.2f} M$ | pixels={np.sum(valid)}")
