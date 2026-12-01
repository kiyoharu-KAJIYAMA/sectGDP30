"""
03_pb_method_gdp.py
Population-Based (PB) method: downscale country-level GDP to grid cells.

Distributes national sectoral GDP (agriculture, service, industry) proportionally
to population at each grid cell. This creates the PB-method baseline maps used
both as input for the LUB-method and for comparison/validation.

Output resolution: 0.5 degree (m30) and 5 minutes (m5).
GDP unit: million USD (constant 2015 US$).
"""
import os
import numpy as np
import pandas as pd
from config import (
    UPSCALED_NATID_DIR, UPSCALED_POP_DIR, GDP_CSV_PATH, CTRIDX_PATH,
    PB_GDP_DIR, QUALITY_DIR, GLB_SHAPE, YEARS, RESOLUTIONS, ensure_dir
)


def load_glbdata(year, resolution):
    res_info = RESOLUTIONS[resolution]
    target_shape = res_info["shape"]

    fnatid = os.path.join(UPSCALED_NATID_DIR, f"NATID_glb.{resolution}")
    natid_glb = np.fromfile(fnatid, dtype=np.uint16).reshape(target_shape)

    fpop = os.path.join(UPSCALED_POP_DIR, f"GHS_POP_{year}_glb.{resolution}")
    pop_glb = np.fromfile(fpop, dtype=np.float32).reshape(target_shape)

    return natid_glb, pop_glb


def distribute_gdp_by_pop(year, ctrname, natid_glb, pop_glb, gdp_df, ctridx_table):
    ctrcode_row = np.array([str(i) for i in gdp_df["Country Code"]])
    if ctrname not in ctrcode_row:
        return None

    tgt_df = gdp_df[gdp_df['Country Code'] == ctrname]
    # rows 0-3: total GDP, service, industry, agriculture (other series are not used here)
    tgt_list = np.array(tgt_df.iloc[:4, (year - 1960 + 4)])
    if ".." in tgt_list:
        return None

    natid = int(ctridx_table[ctridx_table['GID_0'] == ctrname]['Natid'].iloc[0])
    pop_map = pop_glb[natid_glb == natid]
    if pop_map.size == 0:
        return None

    if np.sum(pop_map) == 0:
        pop_weights = np.ones_like(pop_map) / pop_map.size
    else:
        pop_weights = pop_map / np.sum(pop_map)

    total_va = float(tgt_df.iloc[0, (year - 1960 + 4)]) / 1e6  # to million USD

    sectarray_list = {}
    for idx, sector in enumerate(["serv", "indu", "agri"]):
        sect_ratio = float(tgt_df.iloc[(idx + 1), (year - 1960 + 4)])
        sect_va = total_va * sect_ratio / 100
        sectarray_list[sector] = sect_va * pop_weights

    return sectarray_list


def process_one_combination(year, resolution):
    print(f"\n--- Processing Year={year}, Resolution={resolution} ---")
    natid_glb, pop_glb = load_glbdata(year, resolution)
    gdp_df = pd.read_csv(GDP_CSV_PATH)
    ctridx_table = pd.read_csv(CTRIDX_PATH)

    target_shape = RESOLUTIONS[resolution]["shape"]
    glb_maps = {s: np.zeros(target_shape, dtype=np.float32) for s in ["serv", "indu", "agri"]}
    error_list = []

    for ctrID in ctridx_table["GID_0"]:
        try:
            natid = int(ctridx_table[ctridx_table['GID_0'] == ctrID]['Natid'].iloc[0])
        except Exception:
            continue

        result = distribute_gdp_by_pop(year, ctrID, natid_glb, pop_glb, gdp_df, ctridx_table)
        if result is None:
            continue

        mask = natid_glb == natid
        for sector in ["serv", "indu", "agri"]:
            glb_maps[sector][mask] = result[sector]

        # Quality check
        tgt_df = gdp_df[gdp_df['Country Code'] == ctrID]
        if tgt_df.empty:
            continue
        try:
            total_va = float(tgt_df.iloc[0, (year - 1960 + 4)]) / 1e6
            for idx, sector in enumerate(["serv", "indu", "agri"]):
                ratio = float(tgt_df.iloc[idx + 1, (year - 1960 + 4)])
                wb_value = total_va * ratio / 100
                dist_value = float(np.sum(result[sector]))
                abs_diff = dist_value - wb_value
                rel_diff = (abs_diff / wb_value) * 100 if wb_value != 0 else np.nan
                error_list.append({
                    "Country": ctrID, "Year": year, "Resolution": resolution,
                    "Sector": sector, "WB_GDP_MUSD": wb_value,
                    "Distributed_GDP_MUSD": dist_value,
                    "Abs_Diff_MUSD": abs_diff, "Rel_Diff_Percent": rel_diff
                })
        except Exception as e:
            print(f"  Error processing {ctrID}: {e}")

    # Save quality check
    ensure_dir(QUALITY_DIR)
    df_err = pd.DataFrame(error_list)
    df_err.to_csv(os.path.join(QUALITY_DIR, f"gdp_popdown_error_{year}_{resolution}.csv"), index=False)

    # Save GDP maps
    savedir = ensure_dir(PB_GDP_DIR)
    for sector, glbmap in glb_maps.items():
        outpath = os.path.join(savedir, f"{sector}GDP_{year}_glb_POP.{resolution}")
        glbmap.tofile(outpath)
        print(f"  Saved: {outpath}")


if __name__ == "__main__":
    for year in YEARS:
        for resolution in RESOLUTIONS:
            process_one_combination(year, resolution)
