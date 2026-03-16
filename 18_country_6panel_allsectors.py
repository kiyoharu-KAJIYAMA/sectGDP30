"""
18_country_6panel_allsectors.py
Per-country 6-panel validation maps for all DOSE-validated countries.

For each country and sector, generates a 2x3 figure:
  Row 1: (1) SectGDP30 (LUB), (2) GDP-POP (from comparison CSV), (3) DOSE reference
  Row 2: (4) SectGDP30/DOSE error ratio, (5) GDP-POP/DOSE error ratio, (6) Improvement

Uses municipality-level GDP-POP values from the comparison CSV (simple normalization).
Separate output directories per sector.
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
    AGRI_COUNTRY_DIR, SERV_COUNTRY_DIR,
    INDU_GLOBAL_DIR, NATID_PATH, MUNICIPALITY_NC_PATH, GADM_TABLE_PATH,
    CTRIDX_PATH, DOSE_DIR, DOSE_COUNTRY_LIST_PATH,
    FIG_DIR, GLB_SHAPE, ensure_dir
)

YEAR = 2010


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


def plot_6panel(country_code, sector, lub_npz_path, uid_map, natid_glb,
                gadm_table, ctridx_table, df_diff, bbox, output_dir):
    """Generate 6-panel figure with municipality-level GDP-POP."""
    lat_start, lat_end = bbox['lat_start'], bbox['lat_end']
    lon_start, lon_end = bbox['lon_start'], bbox['lon_end']
    lon_min, lon_max = bbox['lon_min'], bbox['lon_max']
    lat_min, lat_max = bbox['lat_min'], bbox['lat_max']

    nlat, nlon = GLB_SHAPE
    lat_res = lon_res = 1 / 120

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

    prefix_map = {'agri': 'ag', 'serv': 'serv', 'indu': 'man'}
    prefix = prefix_map[sector]

    # Load LUB GDP from NPZ or global binary
    if lub_npz_path.endswith('.npz'):
        data = np.load(lub_npz_path)
        lub_full = np.full(data['shape'], np.nan, dtype=np.float32)
        lub_full[data['indices'][0], data['indices'][1]] = data['gdp']
    else:
        lub_full = np.fromfile(lub_npz_path, dtype=np.float32).reshape(GLB_SHAPE)

    lub_crop = lub_full[lat_start:lat_end, lon_start:lon_end]
    lub_masked = np.where(mask, lub_crop, np.nan)

    # Map columns
    dose_col = f'{prefix}_usd(2015 constant)_DOSE'
    pop_col = f'{prefix}_usd(2015 constant)_GDP-POP'
    ratio_lub_col = f'{prefix}_ratio_SectGDP30_vs_DOSE'
    ratio_pop_col = f'{prefix}_ratio_GDP-POP_vs_DOSE'

    maps = {'lub': lub_masked * 1e6}

    # GDP-POP and DOSE from comparison CSV (municipality-level)
    for key, col in [('pop', pop_col), ('dose', dose_col),
                     ('ratio_lub', ratio_lub_col), ('ratio_pop', ratio_pop_col)]:
        val_map = np.full_like(gid1_index_map_masked, np.nan, dtype=np.float32)
        if col in df_diff.columns:
            for gid1, value in df_diff.set_index('GID_1')[col].dropna().items():
                idx = gid1_to_index.get(gid1, 0)
                if idx > 0:
                    val_map[gid1_index_map_masked == idx] = value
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

    # vmin/vmax
    gdp_keys = ['lub', 'pop', 'dose']
    vmin_main = np.nanmin([np.nanmin(maps[k]) for k in gdp_keys if not np.all(np.isnan(maps[k]))])
    vmax_main = np.nanmax([np.nanmax(maps[k]) for k in gdp_keys if not np.all(np.isnan(maps[k]))])

    sector_cmap = {'agri': 'Greens', 'serv': 'Blues', 'indu': 'Oranges'}
    titles = ["SectGDP30", "GDP-POP", "DOSE",
              "SectGDP30/DOSE (%)", "GDP-POP/DOSE (%)", "Improvement"]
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
        elif key == 'lub':
            cmap = sector_cmap[sector]
            norm = mcolors.Normalize(vmin=0, vmax=vmax_main)
        else:
            cmap = sector_cmap[sector]
            norm = mcolors.Normalize(vmin=0, vmax=vmax_main)

        data = np.ma.masked_invalid(maps[key])
        if key == 'lub':
            data = data  # already scaled
        im = ax.pcolormesh(lon2d, lat2d, data, cmap=cmap, norm=norm)

        if (i + 1) % 3 == 0:
            cbar = fig.colorbar(im, ax=ax, orientation='vertical', shrink=0.8, pad=0.02)
            cbar.ax.tick_params(labelsize=8)

    fig_path = os.path.join(output_dir, f"{country_code}.png")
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
            'npz_dir': os.path.join(AGRI_COUNTRY_DIR, str(YEAR)),
            'npz_pattern': '{ctrID}_agriGDP_{year}.npz',
            'global_path': None,
        },
        'serv': {
            'npz_dir': os.path.join(SERV_COUNTRY_DIR, str(YEAR)),
            'npz_pattern': '{ctrID}_servGDP_{year}.npz',
            'global_path': None,
        },
        'indu': {
            'npz_dir': None,
            'npz_pattern': None,
            'global_path': os.path.join(INDU_GLOBAL_DIR, f"induGDP_{YEAR}_glb.s30"),
        },
    }

    for sector, cfg in sectors_config.items():
        print(f"\n=== {sector.upper()} ===")
        output_dir = ensure_dir(os.path.join(FIG_DIR, f"6panel_{sector}"))

        for ctrID in country_list:
            try:
                bbox = get_bbox(ctrID, CTRIDX_PATH)
            except Exception as e:
                print(f"  [ERROR] {ctrID}: {e}")
                continue

            if cfg['npz_dir']:
                npz_path = os.path.join(cfg['npz_dir'],
                                        cfg['npz_pattern'].format(ctrID=ctrID, year=YEAR))
                if not os.path.exists(npz_path):
                    continue
                lub_path = npz_path
            else:
                lub_path = cfg['global_path']

            try:
                plot_6panel(ctrID, sector, lub_path, uid_map, natid_glb,
                            gadm_table, ctridx_table, df_diff, bbox, output_dir)
                print(f"  [OK] {ctrID}")
            except Exception as e:
                print(f"  [ERROR] {ctrID}: {e}")
