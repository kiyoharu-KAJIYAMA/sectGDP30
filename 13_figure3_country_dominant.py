"""
13_figure3_country_dominant.py
Figure 3: Dominant sector maps for France, Thailand, and Japan.

Pixel-level dominant sector determination at 30 arc-second resolution.
Colors: Light blue = Service, Red = Industry, Green = Agriculture
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import cartopy.crs as ccrs
import cartopy.feature as cfeature

from config import (
    AGRI_GLOBAL_DIR, SERV_GLOBAL_DIR, INDU_GLOBAL_DIR,
    CTRIDX_PATH, FIG_DIR, GLB_SHAPE, ensure_dir
)

YEAR = 2010
# Countries for Figure 3
TARGET_COUNTRIES = ['FRA', 'THA', 'JPN']


def get_bbox(gid0, ctridx_path):
    coord_df = pd.read_csv(ctridx_path)
    coord_df.columns = coord_df.columns.str.strip()
    row = coord_df[coord_df["GID_0"] == gid0]
    if row.empty:
        raise ValueError(f"GID_0 {gid0} not found")

    lat_res = lon_res = 1 / 120
    lat_start = int(row["kita"])
    lat_end = int(row["minami"])
    lon_start = int(row["nishi"])
    lon_end = int(row["higashi"])

    # Special bounding boxes for large/split countries
    special = {
        'USA': (24, 50, -125, -66),
        'NZL': (-47, -34, 166, 179),
        'RUS': (41, 82, 19, 179),
        'JPN': (30, 46, 127, 147),
    }
    if gid0 in special:
        lat_min, lat_max, lon_min, lon_max = special[gid0]
        lat_start = int((90 - lat_max) * 120)
        lat_end = int((90 - lat_min) * 120)
        lon_start = int((180 + lon_min) * 120)
        lon_end = int((180 + lon_max) * 120)
    else:
        lat_min = round(90 - lat_end * lat_res, 2)
        lat_max = round(90 - lat_start * lat_res, 2)
        lon_min = round(-180 + lon_start * lon_res, 2)
        lon_max = round(-180 + lon_end * lon_res, 2)

    return {
        "lat_min": lat_min, "lat_max": lat_max,
        "lon_min": lon_min, "lon_max": lon_max,
        "lat_start": lat_start, "lat_end": lat_end,
        "lon_start": lon_start, "lon_end": lon_end,
    }


def pixel_dominant_sector(sector_map, i1, i2, j1, j2):
    """Determine dominant sector at native 30-arcsec pixel resolution."""
    rows = i2 - i1
    cols = j2 - j1
    max_sector = np.zeros((rows, cols), dtype=np.float32)
    max_gdp = np.zeros((rows, cols), dtype=np.float32)

    for idx, (sector, grid) in enumerate(sector_map.items()):
        submap = grid[i1:i2, j1:j2]
        mask = submap > max_gdp
        max_sector[mask] = idx  # 0=Service, 1=Industry, 2=Agriculture
        max_gdp[mask] = submap[mask]

    max_sector[max_gdp == 0] = np.nan
    return max_sector


if __name__ == '__main__':
    output_dir = ensure_dir(os.path.join(FIG_DIR, "country_dominant_sector"))

    paths = {
        "agri": os.path.join(AGRI_GLOBAL_DIR, f"agriGDP_{YEAR}_glb.s30"),
        "serv": os.path.join(SERV_GLOBAL_DIR, f"servGDP_{YEAR}_glb.s30"),
        "indu": os.path.join(INDU_GLOBAL_DIR, f"induGDP_{YEAR}_glb.s30"),
    }

    sector_map = {
        "Service": np.fromfile(paths["serv"], dtype=np.float32).reshape(GLB_SHAPE),
        "Industry": np.fromfile(paths["indu"], dtype=np.float32).reshape(GLB_SHAPE),
        "Agriculture": np.fromfile(paths["agri"], dtype=np.float32).reshape(GLB_SHAPE),
    }

    # Light blue, Red, Green (matching manuscript Figure 3)
    cmap = ListedColormap(["#67c9ff", "#ff271e", "#9adb9a"])
    proj = ccrs.PlateCarree()

    for gid0 in TARGET_COUNTRIES:
        try:
            bbox = get_bbox(gid0, CTRIDX_PATH)
        except Exception as e:
            print(f"  [ERROR] {gid0}: {e}")
            continue

        i1, i2 = bbox["lat_start"], bbox["lat_end"]
        j1, j2 = bbox["lon_start"], bbox["lon_end"]

        dominant = pixel_dominant_sector(sector_map, i1, i2, j1, j2)
        extent = [bbox["lon_min"], bbox["lon_max"], bbox["lat_min"], bbox["lat_max"]]

        fig, ax = plt.subplots(figsize=(8, 6), subplot_kw=dict(projection=proj))
        img = ax.imshow(dominant, extent=extent, origin="upper", transform=proj,
                        cmap=cmap, vmin=0, vmax=2, interpolation='nearest')
        ax.coastlines()
        ax.add_feature(cfeature.BORDERS, linewidth=1)
        gl = ax.gridlines(draw_labels=True)
        gl.top_labels = gl.right_labels = False

        cbar = fig.colorbar(img, ticks=[0.33, 1, 1.66])
        cbar.set_ticklabels(["Service", "Industry", "Agriculture"])

        fimg = os.path.join(output_dir, f"{gid0}_dominant.png")
        plt.savefig(fimg, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  [OK] {gid0}")
