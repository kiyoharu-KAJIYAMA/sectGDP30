"""
11_figure2_global_maps.py
Figure 2 (a-c): Global sectoral GDP maps at 15-minute resolution.

Generates three maps showing the spatial distribution of:
(a) Agriculture GDP, (b) Service GDP, (c) Industry GDP
using logarithmic color scaling.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import warnings
warnings.simplefilter('ignore')

from config import (
    AGRI_GLOBAL_DIR, SERV_GLOBAL_DIR, INDU_GLOBAL_DIR,
    FIG_DIR, GLB_SHAPE, ensure_dir
)

YEAR = 2010
IMG_EXTENT = [-180, 180, -60, 80]


def upscale(array, upscale_factor):
    """Upscale 30 arc-second array to coarser resolution by block-summing."""
    in_rows, in_cols = array.shape
    out_rows = in_rows // upscale_factor
    out_cols = in_cols // upscale_factor

    result = []
    for y in range(out_rows):
        row_sum = np.sum(array[y * upscale_factor:(y + 1) * upscale_factor, :], axis=0)
        result.append(row_sum)
    result = np.array(result)

    final = []
    for x in range(out_cols):
        col_sum = np.sum(result[:, x * upscale_factor:(x + 1) * upscale_factor], axis=1)
        final.append(col_sum)
    return np.array(final).T


def find_indices_15min(lat_range, lon_range):
    """Convert lat/lon range to indices on 15-minute grid."""
    resolution = 1 / 4
    min_lat_idx = int((lat_range[0] + 90) / resolution)
    max_lat_idx = int((lat_range[1] + 90) / resolution)
    min_lon_idx = int((lon_range[0] + 180) / resolution)
    max_lon_idx = int((lon_range[1] + 180) / resolution)

    total_lat = int(180 / resolution)
    return total_lat - max_lat_idx, total_lat - min_lat_idx, min_lon_idx, max_lon_idx


if __name__ == '__main__':
    ensure_dir(FIG_DIR)

    path_dict = {
        'agri': os.path.join(AGRI_GLOBAL_DIR, f"agriGDP_{YEAR}_glb.s30"),
        'serv': os.path.join(SERV_GLOBAL_DIR, f"servGDP_{YEAR}_glb.s30"),
        'indu': os.path.join(INDU_GLOBAL_DIR, f"induGDP_{YEAR}_glb.s30"),
    }
    sector_color = {"serv": "Blues", "indu": "Oranges", "agri": "Greens"}
    sector_vmax = {"serv": 100000, "indu": 100000, "agri": 1000}

    for sector in ["serv", "indu", "agri"]:
        print(f"Processing {sector}...")
        fimg = os.path.join(FIG_DIR, f"{sector}GDP_{YEAR}.jpg")

        MAP = np.fromfile(path_dict[sector], dtype="float32").reshape(GLB_SHAPE)
        MAP = upscale(MAP, 30)  # 30 arc-sec -> 15 min

        kita, minami, nishi, higashi = find_indices_15min(
            [IMG_EXTENT[2], IMG_EXTENT[3]], [IMG_EXTENT[0], IMG_EXTENT[1]]
        )
        MAP = MAP[kita:minami + 1, nishi:higashi + 1]
        MAP[MAP <= 0] = np.nan

        M = sector_vmax[sector]
        m = 1

        proj = ccrs.PlateCarree(central_longitude=0)
        fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection=proj))
        plot = ax.imshow(MAP, extent=IMG_EXTENT, transform=proj,
                         interpolation='nearest', cmap=sector_color[sector],
                         norm=LogNorm(vmin=m, vmax=M))
        ax.coastlines(resolution='10m')
        ax.add_feature(cfeature.RIVERS, linewidth=0.5, color="k")
        ax.add_feature(cfeature.OCEAN, color='lightblue')
        gl = ax.gridlines(crs=proj, draw_labels=True)
        gl.top_labels = False
        gl.right_labels = False

        if sector == "agri":
            ticks = [1, 10, 100, 1000]
        else:
            ticks = [1, 10, 100, 1000, 100000]

        cbar = fig.colorbar(plot, ticks=ticks, orientation="horizontal",
                            pad=0.05, aspect=50)
        cbar.set_ticklabels([str(t) for t in ticks], fontsize=16)
        cbar.set_label("Distributed GDP [million USD]")

        plt.savefig(fimg, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {fimg}")
