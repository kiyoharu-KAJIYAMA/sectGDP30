"""
16_figure4_country_comparison.py
Figure 4 (e-g): Per-country 6-panel comparison maps.

For each country, generates a 2x3 figure showing:
  Row 1: (1) SectGDP30, (2) PB-method, (3) DOSE reference
  Row 2: (4) SectGDP30 error ratio, (5) PB-method error ratio, (6) Improvement

Separate runs for Agriculture (e), Service (f), and Industry (g).
"""
import os
import numpy as np
import pandas as pd
import netCDF4
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import TwoSlopeNorm

from config import (
    AGRI_COUNTRY_DIR, SERV_COUNTRY_DIR, PB_GDP_DIR, INDU_GLOBAL_DIR,
    NATID_PATH, MUNICIPALITY_NC_PATH, GADM_TABLE_PATH, CTRIDX_PATH,
    DOSE_DIR, DOSE_COUNTRY_LIST_PATH,
    FIG_DIR, GLB_SHAPE, YEARS, ensure_dir
)

YEAR = 2010


def get_bbox(gid0, ctridx_path):
    coord_df = pd.read_csv(ctridx_path)
    coord_df.columns = coord_df.columns.str.strip()
    row = coord_df[coord_df["GID_0"] == gid0]
    if row.empty:
        raise ValueError(f"GID_0 {gid0} not found")

    lat_res = lon_res = 1 / 120

    special = {
        'USA': (24, 50, -125, -66),
        'NZL': (-47, -34, 166, 179),
        'RUS': (41, 82, 19, 179),
    }
    if gid0 in special:
        lat_min, lat_max, lon_min, lon_max = special[gid0]
        lat_start = int((90 - lat_max) * 120)
        lat_end = int((90 - lat_min) * 120)
        lon_start = int((180 + lon_min) * 120)
        lon_end = int((180 + lon_max) * 120)
    else:
        lat_start = int(row["kita"])
        lat_end = int(row["minami"])
        lon_start = int(row["nishi"])
        lon_end = int(row["higashi"])
        lat_min = round(90 - lat_end * lat_res, 2)
        lat_max = round(90 - lat_start * lat_res, 2)
        lon_min = round(-180 + lon_start * lon_res, 2)
        lon_max = round(-180 + lon_end * lon_res, 2)

    return {
        "lon_min": lon_min, "lon_max": lon_max,
        "lat_min": lat_min, "lat_max": lat_max,
        "lat_start": lat_start, "lat_end": lat_end,
        "lon_start": lon_start, "lon_end": lon_end,
    }


def plot_6fig(country_code, sector, bbox, gdp_lub_map, gdp_pop, uid_map,
              natid_glb, gadm_table, ctridx_table, df_diff, output_dir):
    lat_start, lat_end = bbox['lat_start'], bbox['lat_end']
    lon_start, lon_end = bbox['lon_start'], bbox['lon_end']
    lon_min, lon_max = bbox['lon_min'], bbox['lon_max']
    lat_min, lat_max = bbox['lat_min'], bbox['lat_max']

    lat_res = lon_res = 1 / 120
    nlat, nlon = GLB_SHAPE

    natid = int(ctridx_table[ctridx_table["GID_0"] == country_code]["Natid"].iloc[0])
    natid_crop = natid_glb[lat_start:lat_end, lon_start:lon_end]
    mask = (natid_crop == natid)

    uid_crop = uid_map[lat_start:lat_end, lon_start:lon_end]
    uid_to_gid1 = gadm_table.set_index('UID')['GID_1'].dropna().to_dict()
    gid1_set = set(df_diff['GID_1'])
    uid_to_gid1_valid = {uid: gid1 for uid, gid1 in uid_to_gid1.items() if gid1 in gid1_set}
    gid1_to_index = {gid1: i + 1 for i, gid1 in enumerate(sorted(set(uid_to_gid1_valid.values())))}
    uid_to_index = {uid: gid1_to_index[gid1] for uid, gid1 in uid_to_gid1_valid.items()}
    gid1_index_map = np.vectorize(lambda x: uid_to_index.get(int(x), 0))(uid_crop)
    gid1_index_map_masked = np.where(mask, gid1_index_map, 0)

    # LUB GDP
    lub_crop = gdp_lub_map[lat_start:lat_end, lon_start:lon_end]
    lub_masked = np.where(mask, lub_crop, np.nan)

    # POP GDP
    pop_crop = gdp_pop[lat_start:lat_end, lon_start:lon_end]
    pop_masked = np.where(mask, pop_crop, np.nan)

    # Map prefix
    prefix_map = {'agri': 'ag', 'serv': 'serv', 'indu': 'man'}
    prefix = prefix_map[sector]

    # DOSE, ratio maps
    dose_col = f'{prefix}_usd(2015 constant)_DOSE'
    ratio_lub_col = f'{prefix}_ratio_SectGDP30_vs_DOSE'
    ratio_pop_col = f'{prefix}_ratio_GDP-POP_vs_DOSE'

    maps = {
        'lub': lub_masked * 1e6,
        'pop': pop_masked * 1e6,
    }

    for key, col in [('dose', dose_col), ('ratio_lub', ratio_lub_col), ('ratio_pop', ratio_pop_col)]:
        val_map = np.full_like(gid1_index_map_masked, np.nan, dtype=np.float32)
        for gid1, value in df_diff.set_index('GID_1')[col].dropna().items():
            idx = gid1_to_index.get(gid1, 0)
            if idx > 0:
                val_map[gid1_index_map_masked == idx] = value
        if key == 'dose':
            maps[key] = val_map * 1e6
        else:
            maps[key] = val_map

    # Improvement map
    improvement = np.full_like(gid1_index_map_masked, np.nan, dtype=np.float32)
    for gid1 in df_diff['GID_1'].dropna().unique():
        try:
            r_lub = df_diff.set_index('GID_1').at[gid1, ratio_lub_col]
            r_pop = df_diff.set_index('GID_1').at[gid1, ratio_pop_col]
        except KeyError:
            continue
        if pd.notna(r_lub) and pd.notna(r_pop):
            idx = gid1_to_index.get(gid1, 0)
            if idx > 0:
                improvement[gid1_index_map_masked == idx] = abs(r_lub) - abs(r_pop)
    maps['improvement'] = improvement

    # Coordinate edges
    lat_vals = np.linspace(90 - lat_res / 2, -90 + lat_res / 2, nlat)
    lon_vals = np.linspace(-180 + lon_res / 2, 180 - lon_res / 2, nlon)
    lat_crop_vals = lat_vals[lat_start:lat_end]
    lon_crop_vals = lon_vals[lon_start:lon_end]
    lat_edges = np.linspace(lat_crop_vals[0] - lat_res / 2, lat_crop_vals[-1] + lat_res / 2, len(lat_crop_vals) + 1)
    lon_edges = np.linspace(lon_crop_vals[0] - lon_res / 2, lon_crop_vals[-1] + lon_res / 2, len(lon_crop_vals) + 1)
    lon2d, lat2d = np.meshgrid(lon_edges, lat_edges)

    # vmin/vmax for GDP panels
    vmin_main = np.nanmin([np.nanmin(maps[k]) for k in ['lub', 'pop', 'dose'] if not np.all(np.isnan(maps[k]))])
    vmax_main = np.nanmax([np.nanmax(maps[k]) for k in ['lub', 'pop', 'dose'] if not np.all(np.isnan(maps[k]))])

    sector_cmap = {'agri': 'Greens', 'serv': 'Blues', 'indu': 'Oranges'}

    titles = ["SectGDP30", "PB-method", "DOSE",
              "SectGDP30/DOSE ratio", "PB-method/DOSE ratio", "Improvement (negative=better)"]
    keys = ['lub', 'pop', 'dose', 'ratio_lub', 'ratio_pop', 'improvement']

    fig, axs = plt.subplots(2, 3, figsize=(14, 10), subplot_kw={'projection': ccrs.PlateCarree()})
    axs = axs.flatten()

    for i, (ax, title, key) in enumerate(zip(axs, titles, keys)):
        ax.set_title(title)
        ax.coastlines(resolution='10m')
        ax.add_feature(cfeature.BORDERS, linewidth=0.5)
        ax.set_extent([lon_min, lon_max, lat_min, lat_max])

        if "ratio" in key or key == 'improvement':
            cmap = "bwr"
            norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
        else:
            cmap = sector_cmap[sector]
            norm = mcolors.LogNorm(vmin=max(vmin_main, 1), vmax=vmax_main)

        data = np.ma.masked_invalid(maps[key])
        im = ax.pcolormesh(lon2d, lat2d, data, cmap=cmap, norm=norm)

        if (i + 1) % 3 == 0:
            cbar = fig.colorbar(im, ax=ax, orientation='vertical', shrink=0.8, pad=0.02)
            cbar.ax.tick_params(labelsize=8)

    fig_path = os.path.join(output_dir, f"{country_code}_{sector}.png")
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    diff_csv = os.path.join(DOSE_DIR, f"comparison_{YEAR}.csv")
    df_diff = pd.read_csv(diff_csv)
    gadm_table = pd.read_csv(GADM_TABLE_PATH)
    ctridx_table = pd.read_csv(CTRIDX_PATH)
    uid_map = netCDF4.Dataset(MUNICIPALITY_NC_PATH)['gadm_raster_30s'][:].astype(np.int32)
    natid_glb = np.fromfile(NATID_PATH, dtype=np.uint16).reshape(GLB_SHAPE)

    with open(DOSE_COUNTRY_LIST_PATH, "r") as f:
        country_list = [line.strip() for line in f if line.strip()]

    sectors_config = {
        'agri': {
            'lub_dir': AGRI_COUNTRY_DIR,
            'pop_path': os.path.join(PB_GDP_DIR, f"agriGDP_{YEAR}_glb_POP.m5"),
            'global_path': os.path.join(AGRI_GLOBAL_DIR, f"agriGDP_{YEAR}_glb.s30"),
        },
        'serv': {
            'lub_dir': SERV_COUNTRY_DIR,
            'pop_path': os.path.join(PB_GDP_DIR, f"servGDP_{YEAR}_glb_POP.m5"),
            'global_path': os.path.join(SERV_GLOBAL_DIR, f"servGDP_{YEAR}_glb.s30"),
        },
        'indu': {
            'lub_dir': None,
            'pop_path': os.path.join(PB_GDP_DIR, f"induGDP_{YEAR}_glb_POP.m5"),
            'global_path': os.path.join(INDU_GLOBAL_DIR, f"induGDP_{YEAR}_glb.s30"),
        },
    }

    for sector, cfg in sectors_config.items():
        print(f"\n=== {sector.upper()} ===")
        output_dir = ensure_dir(os.path.join(FIG_DIR, f"6fig_{sector}"))

        # Load global LUB map
        gdp_lub = np.fromfile(cfg['global_path'], dtype=np.float32).reshape(GLB_SHAPE)

        # Load PB-method map (broadcast m5 to 30sec)
        pb_m5 = np.fromfile(cfg['pop_path'], dtype=np.float32).reshape(2160, 4320)
        gdp_pop = np.repeat(np.repeat(pb_m5, 10, axis=0), 10, axis=1) / 100.0

        for ctrID in country_list:
            try:
                bbox = get_bbox(ctrID, CTRIDX_PATH)
                plot_6fig(ctrID, sector, bbox, gdp_lub, gdp_pop, uid_map,
                          natid_glb, gadm_table, ctridx_table, df_diff, output_dir)
                print(f"  [OK] {ctrID}")
            except Exception as e:
                print(f"  [ERROR] {ctrID}: {e}")
