"""
12_figure2_dominant_sector.py
Figure 2 (d): Map of the largest GDP sector in each 30 arc-second grid cell.

Colors: Blue = Service, Orange = Industry, Green = Agriculture
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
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


def find_indices(lat_range, lon_range):
    resolution = 1 / 120.0
    min_lat_idx = int((90 - lat_range[1]) / resolution)
    max_lat_idx = int((90 - lat_range[0]) / resolution)
    min_lon_idx = int((lon_range[0] + 180) / resolution)
    max_lon_idx = int((lon_range[1] + 180) / resolution)
    return min_lat_idx, max_lat_idx, min_lon_idx, max_lon_idx


def find_coordinates(i1, i2, j1, j2):
    resolution = 1 / 120.0
    lat_max = 90 - i1 * resolution
    lat_min = 90 - i2 * resolution
    lon_min = -180 + j1 * resolution
    lon_max = -180 + j2 * resolution
    return [lon_min, lon_max, lat_min, lat_max]


if __name__ == '__main__':
    ensure_dir(FIG_DIR)

    paths = {
        'agri': os.path.join(AGRI_GLOBAL_DIR, f"agriGDP_{YEAR}_glb.s30"),
        'serv': os.path.join(SERV_GLOBAL_DIR, f"servGDP_{YEAR}_glb.s30"),
        'indu': os.path.join(INDU_GLOBAL_DIR, f"induGDP_{YEAR}_glb.s30"),
    }

    GDPmap = {
        "Service": np.fromfile(paths['serv'], dtype=np.float32).reshape(GLB_SHAPE),
        "Industry": np.fromfile(paths['indu'], dtype=np.float32).reshape(GLB_SHAPE),
        "Agriculture": np.fromfile(paths['agri'], dtype=np.float32).reshape(GLB_SHAPE),
    }

    lat_range = [IMG_EXTENT[2], IMG_EXTENT[3]]
    lon_range = [IMG_EXTENT[0], IMG_EXTENT[1]]
    i1, i2, j1, j2 = find_indices(lat_range, lon_range)

    agri_clip = GDPmap['Agriculture'][i1:i2, j1:j2]
    indu_clip = GDPmap['Industry'][i1:i2, j1:j2]
    serv_clip = GDPmap['Service'][i1:i2, j1:j2]

    # Dominant sector: 0=Service, 1=Industry, 2=Agriculture
    dominant_map = np.full_like(agri_clip, np.nan)
    for i in range(dominant_map.shape[0]):
        for j in range(dominant_map.shape[1]):
            vals = [serv_clip[i, j], indu_clip[i, j], agri_clip[i, j]]
            if all(np.isnan(vals)) or sum(vals) == 0:
                continue
            dominant_map[i, j] = np.argmax(vals)

    cmap = ListedColormap(["#235098", "#E88542", "#8CC582"])
    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(48, 32), subplot_kw=dict(projection=proj))

    extent = find_coordinates(i1, i2, j1, j2)
    im = ax.imshow(dominant_map[::-1], extent=extent, cmap=cmap, vmin=0, vmax=2,
                   transform=proj, origin="lower")

    ax.coastlines(resolution='10m')
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax.add_feature(cfeature.OCEAN, color='lightblue')

    gl = ax.gridlines(draw_labels=True)
    gl.top_labels = False
    gl.right_labels = False

    cbar = fig.colorbar(im, ticks=[0.33, 1, 1.66], orientation='vertical', aspect=30)
    cbar.set_ticklabels(['Service', 'Industry', 'Agriculture'])

    ax.set_title("Dominant GDP Sector (30 arcsec resolution)", fontsize=14)

    fimg = os.path.join(FIG_DIR, f"dominant_sector_{YEAR}.png")
    plt.savefig(fimg, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fimg}")
