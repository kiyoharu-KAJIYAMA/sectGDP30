# SectGDP30 - Global Sectoral GDP Map at 30 arc-second resolution

Scripts for generating the SectGDP30 dataset described in:

> Shoji, T., Kajiyama, K., Yamazaki, D., Kita, Y., & Watanabe, M. (2025).
> Global spatially-distributed sectoral GDP map for disaster risk analysis.
> Earth System Science Data.

## Units

All GDP maps are in million constant 2015 US$ per grid cell: World Bank GDP in constant 2015 US$
(`NY.GDP.MKTP.KD`) multiplied by the sector share of GDP (`NV.AGR.TOTL.ZS`, `NV.IND.TOTL.ZS`,
`NV.SRV.TOTL.ZS`).

## Setup

1. Update paths in `config.py` to point to your local data and output directories.
2. Required Python packages: `numpy`, `pandas`, `scipy`, `netCDF4`, `matplotlib`, `cartopy`, `scikit-learn`

## Script execution order

### Phase 1: Data Creation (01-08)

| Script | Description |
|--------|-------------|
| `01_upscale_GHSPOP.py` | Upscale GHS-POP population from 30 arcsec to 0.5° and 5 min |
| `02_upscale_NATID.py` | Upscale national ID grid to 0.5° and 5 min |
| `03_pb_method_gdp.py` | PB-method: distribute country GDP by population for all sectors |
| `04_agri_supplier_country.py` | Agriculture LUB: per-country supplier effect (150/300 km) to cropland |
| `05_agri_merge_global.py` | Merge per-country agriculture maps into global |
| `06_serv_supplier_country.py` | Service LUB: per-country supplier effect (25/50 km) to residential |
| `07_serv_merge_global.py` | Merge per-country service maps into global |
| `08_indu_nres_alloc.py` | Industry LUB: direct NRES proportional allocation |

### Phase 2: Validation (09-10)

| Script | Description |
|--------|-------------|
| `09_aggregate_to_municipality.py` | Aggregate 30 arcsec GDP to GADM Level 1 units |
| `10_compare_with_dose.py` | Compare SectGDP30 and PB-method against DOSE reference |

### Phase 3: Figures (11-18)

| Script | Description |
|--------|-------------|
| `11_figure2_global_maps.py` | Figure 2 (a-c): Global sectoral GDP maps |
| `12_figure2_dominant_sector.py` | Figure 2 (d): Dominant sector map |
| `13_figure3_country_dominant.py` | Figure 3: Dominant sector maps for France, Thailand, Japan |
| `14_figure4_scatter.py` | Figure 4 (a-c): Scatter plots vs DOSE |
| `15_figure4_cdf.py` | Figure 4 (d): CDF of error rates |
| `16_figure4_country_comparison.py` | Per-country 6-panel comparison (LogNorm, pixel-level GDP-POP) |
| `17_figure4_france_panels.py` | Figure 4 (e-g): Individual validation panels for France |
| `18_country_6panel_allsectors.py` | Per-country 6-panel comparison (simple normalization, municipality-level GDP-POP) |

## Method summary

1. **PB-method** (script 03): Country GDP × sectoral ratios → distribute by population at 30 arcsec
2. **Agriculture LUB** (scripts 04-05): PB GDP → supplier effect (inner=150 km, outer=300 km, linear decay) → cropland pixels
3. **Service LUB** (scripts 06-07): PB GDP → supplier effect (inner=25 km, outer=50 km, linear decay) → residential pixels
4. **Industry LUB** (script 08): Country industry GDP / Σ(NRES) × NRES per pixel (direct allocation)

## Data availability

The output SectGDP30 maps are available at:
https://doi.org/10.5281/zenodo.15774017
