"""
SectGDP30 - Global Sectoral GDP Map at 30 arc-second resolution
Configuration file for all processing scripts.

Before running the scripts, update the paths below to match your local environment.
"""
import os

# ==============================================================================
# Base directories - UPDATE THESE TO YOUR LOCAL PATHS
# ==============================================================================

# Directory containing input datasets
DATA_DIR = "/your/data/directory"

# Directory for all output files
OUTPUT_DIR = "/your/output/directory"

# ==============================================================================
# Input data paths
# ==============================================================================

# GHS-POP population grid (30 arc-second, float32, 21600x43200)
# Source: Global Human Settlement Layer (Pesaresi and Politis, 2022)
def ghspop_path(year):
    return os.path.join(DATA_DIR, "GHS_POP", f"GHS_POP_{year}_glb.s30")

# National ID grid (30 arc-second, uint16, 21600x43200)
NATID_PATH = os.path.join(DATA_DIR, "Natid_30s_glb_mod.bin")

# World Bank GDP data (CSV with sectoral ratios)
GDP_CSV_PATH = os.path.join(DATA_DIR, "WorldBank_GDP", "GDP_1960_2021_sectoral.csv")

# Country index table mapping GID_0 to Natid and bounding box
CTRIDX_PATH = os.path.join(DATA_DIR, "Natid_coordinate_idx.csv")

# Country list (one GID_0 code per line)
COUNTRY_LIST_PATH = os.path.join(DATA_DIR, "gid0_list.txt")

# DOSE-validated country list (subset used for validation)
DOSE_COUNTRY_LIST_PATH = os.path.join(DATA_DIR, "dose_valid_gid0_list.txt")

# Cropland extent (30 arc-second, float32, 21600x43200, values 0 or 1)
# Source: Potapov et al., 2022
def cropland_path(year):
    if year < 2011:
        return os.path.join(DATA_DIR, "cropland_glad", "Global_cropland_2007.s30")
    elif year < 2015:
        return os.path.join(DATA_DIR, "cropland_glad", "Global_cropland_2011.s30")
    elif year < 2019:
        return os.path.join(DATA_DIR, "cropland_glad", "Global_cropland_2015.s30")
    else:
        return os.path.join(DATA_DIR, "cropland_glad", "Global_cropland_2019.s30")

# Residential area (30 arc-second, float32, 21600x43200, values 0-10000 m2)
# Source: GHSL R2022 built-up surface (Pesaresi and Politis, 2022)
def residential_path(year):
    return os.path.join(DATA_DIR, "GHSL_R2023", f"RES_{year}_glb.s30")

# Non-residential area (30 arc-second, float32, 21600x43200, values 0-10000 m2)
# Source: GHSL R2022 built-up surface (Pesaresi and Politis, 2022)
def nonresidential_path(year):
    return os.path.join(DATA_DIR, "GHSL_R2023", f"NRES_{year}_glb.s30")

# Municipality raster (NetCDF, 30 arc-second, UID values)
# Source: GADM 4.1 Level 1 (2023)
MUNICIPALITY_NC_PATH = os.path.join(DATA_DIR, "gadm_raster_30s.nc")

# GADM table mapping UID to GID_1
GADM_TABLE_PATH = os.path.join(DATA_DIR, "gadm_table_all.csv")

# DOSE V2 reference dataset (Wenz et al., 2023)
DOSE_CSV_PATH = os.path.join(DATA_DIR, "DOSE_V2.csv")

# ==============================================================================
# Output subdirectories
# ==============================================================================

UPSCALED_POP_DIR   = os.path.join(OUTPUT_DIR, "upscaled_POP")
UPSCALED_NATID_DIR = os.path.join(OUTPUT_DIR, "upscaled_NATID")
PB_GDP_DIR         = os.path.join(OUTPUT_DIR, "pb_method_gdp")
AGRI_COUNTRY_DIR   = os.path.join(OUTPUT_DIR, "agri_country")
AGRI_GLOBAL_DIR    = os.path.join(OUTPUT_DIR, "agri_global")
SERV_COUNTRY_DIR   = os.path.join(OUTPUT_DIR, "serv_country")
SERV_GLOBAL_DIR    = os.path.join(OUTPUT_DIR, "serv_global")
INDU_GLOBAL_DIR    = os.path.join(OUTPUT_DIR, "indu_global")
MUNICIPALITY_DIR   = os.path.join(OUTPUT_DIR, "municipality")
DOSE_DIR           = os.path.join(OUTPUT_DIR, "dose_comparison")
FIG_DIR            = os.path.join(OUTPUT_DIR, "fig")
QUALITY_DIR        = os.path.join(OUTPUT_DIR, "quality")

# ==============================================================================
# Global constants
# ==============================================================================

# Grid dimensions at 30 arc-second resolution
GLB_SHAPE = (21600, 43200)

# Target years
YEARS = [2010, 2015, 2020]

# Supplier effect parameters (from Shoji et al., 2025)
# Agriculture: linear decay from 150 km (full weight) to 300 km (zero weight)
AGRI_KM_INNER = 150.0
AGRI_KM_OUTER = 300.0

# Service: linear decay from 25 km (full weight) to 50 km (zero weight)
SERV_KM_INNER = 25.0
SERV_KM_OUTER = 50.0

# Resolution for intermediate PB-method aggregation
# Agriculture uses 5-minute resolution (block = 10 x 30sec pixels)
AGRI_RESOLUTION = "5min"
AGRI_BLOCK_SIZE = 10

# Service uses 5-minute resolution (block = 10 x 30sec pixels)
SERV_RESOLUTION = "5min"
SERV_BLOCK_SIZE = 10

# Upscaling resolutions for PB-method
RESOLUTIONS = {
    "m30": {"shape": (360, 720),   "factor": 60},   # 0.5 degree
    "m5":  {"shape": (2160, 4320), "factor": 10},    # 5 minutes
}

# ==============================================================================
# Helper functions
# ==============================================================================

def ensure_dir(path):
    """Create directory if it does not exist."""
    os.makedirs(path, exist_ok=True)
    return path
