"""
09_aggregate_to_municipality.py
Aggregate 30 arc-second sectoral GDP maps to GADM Level 1 administrative units.

For each sector (agriculture, service, industry) and method (LUB, PB),
aggregate GDP to municipality level using a rasterized GADM municipality map,
then further aggregate to GID_1 (sub-national administrative unit) level.

Output: CSV files with GDP by GID_1 for each sector and method.
"""
import os
import numpy as np
import pandas as pd
import netCDF4
from config import (
    MUNICIPALITY_NC_PATH, GADM_TABLE_PATH, PB_GDP_DIR,
    AGRI_GLOBAL_DIR, SERV_GLOBAL_DIR, INDU_GLOBAL_DIR,
    MUNICIPALITY_DIR, GLB_SHAPE, YEARS, ensure_dir
)


def aggregate_gdp_to_municipality(gdp_map_path, municipality_nc_path,
                                  gadm_table_path, output_csv_path):
    """Aggregate 30-arcsec GDP to GID_1 level."""
    gdp_map = np.fromfile(gdp_map_path, dtype=np.float32).reshape(GLB_SHAPE)
    gdp_map = np.nan_to_num(gdp_map)

    with netCDF4.Dataset(municipality_nc_path, 'r') as nc:
        uid_map = nc.variables['gadm_raster_30s'][:]

    df = pd.DataFrame({'gdp': gdp_map.flatten(), 'mID': uid_map.flatten()})
    df = df[df['mID'] != 0]

    gadm_table = pd.read_csv(gadm_table_path, low_memory=False)
    gdp_by_uid = df.groupby('mID')['gdp'].sum()
    merged = pd.merge(gdp_by_uid, gadm_table, left_index=True, right_on='UID', how='left')
    gdp_by_gid1 = merged.groupby('GID_1')['gdp'].sum().reset_index()

    gdp_by_gid1.to_csv(output_csv_path, index=False)
    print(f"  Saved: {output_csv_path} ({len(gdp_by_gid1)} units)")


if __name__ == '__main__':
    ensure_dir(MUNICIPALITY_DIR)

    for year in YEARS:
        print(f"\n=== Year: {year} ===")

        # LUB-method outputs
        tasks = [
            ("agri", "SectGDP30", os.path.join(AGRI_GLOBAL_DIR, f"agriGDP_{year}_glb.s30")),
            ("serv", "SectGDP30", os.path.join(SERV_GLOBAL_DIR, f"servGDP_{year}_glb.s30")),
            ("indu", "SectGDP30", os.path.join(INDU_GLOBAL_DIR, f"induGDP_{year}_glb.s30")),
        ]

        # PB-method outputs (for comparison)
        for sector in ["agri", "serv", "indu"]:
            pb_path = os.path.join(PB_GDP_DIR, f"{sector}GDP_{year}_glb_POP.m5")
            # PB at m5 resolution needs to be broadcast to 30-arcsec for aggregation
            # Instead, we aggregate using the m5 PB map directly with a resolution adapter
            tasks.append((sector, "GDP-POP", pb_path))

        for sector, method, gdp_path in tasks:
            csv_name = f"gdp_by_municipality_{sector}GDP_{year}_{method}.csv"
            output_csv = os.path.join(MUNICIPALITY_DIR, csv_name)

            if not os.path.exists(gdp_path):
                print(f"  [SKIP] {gdp_path} not found")
                continue

            if method == "GDP-POP" and gdp_path.endswith(".m5"):
                # For PB-method at 5-min resolution, broadcast to 30-arcsec
                print(f"  Aggregating {sector} {method} (broadcast from m5)...")
                pb_m5 = np.fromfile(gdp_path, dtype=np.float32).reshape(2160, 4320)
                gdp_30sec = np.repeat(np.repeat(pb_m5, 10, axis=0), 10, axis=1)
                # Divide by 100 to preserve total (since we replicated 10x10)
                gdp_30sec /= 100.0

                temp_path = os.path.join(MUNICIPALITY_DIR, f"_temp_{sector}_{year}_POP.s30")
                gdp_30sec.astype(np.float32).tofile(temp_path)
                aggregate_gdp_to_municipality(
                    temp_path, MUNICIPALITY_NC_PATH, GADM_TABLE_PATH, output_csv
                )
                os.remove(temp_path)
            else:
                print(f"  Aggregating {sector} {method}...")
                aggregate_gdp_to_municipality(
                    gdp_path, MUNICIPALITY_NC_PATH, GADM_TABLE_PATH, output_csv
                )
