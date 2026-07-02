# ============================================================
# predictor.py — prediction logic
# Finds nearest SAR image to requested date,
# runs ResNet, returns wind speed + ERA5 direction
# ============================================================

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import torch
import rasterio
from rasterio.enums import Resampling
from pathlib import Path
from datetime import datetime
from model import WindResNetSmall


# ============================================================
#  PATHS — relative to api/ folder
# ============================================================

BASE_DIR   = Path(__file__).parent.parent
SAR_DIR    = BASE_DIR / 'data' / 'patches'
ERA5_DIR   = BASE_DIR / 'data' / 'labels'
MODEL_PATH = BASE_DIR / 'models' / 'resnet_wind_best.pth'

# The 11 good images with their actual dates (from metadata CSV)
IMAGE_DATES = {
    '01': '2024-01-11',
    '02': '2024-02-04',
    '03': '2024-02-28',
    '04': '2024-03-11',
    '15': '2024-08-14',
    '16': '2024-09-07',
    '17': '2024-09-19',
    '18': '2024-10-25',
    '19': '2024-10-13',
    '20': '2024-11-30',
    '21': '2024-11-06',
}

PATCH_SIZE = 256
STRIDE     = 128


# ============================================================
#  DEVICE
# ============================================================

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


# ============================================================
#  LOAD MODEL (once at startup)
# ============================================================

def load_model(device):
    model = WindResNetSmall(in_channels=6, dropout=0.15).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model


# ============================================================
#  FIND NEAREST IMAGE TO REQUESTED DATE
# ============================================================

# ============================================================
#  SEASON MAPPING
# ============================================================

# Which month belongs to which season
MONTH_TO_SEASON = {
    12: 'winter',      1: 'winter',      2: 'winter',
    3:  'pre_monsoon', 4: 'pre_monsoon', 5: 'pre_monsoon',
    6:  'sw_monsoon',  7: 'sw_monsoon',  8: 'sw_monsoon',
    9:  'post_monsoon',10: 'post_monsoon',11: 'post_monsoon'
}

# Which images belong to which month
IMAGE_MONTHS = {
    '01': 1,   # Jan 11
    '02': 2,   # Feb 4
    '03': 2,   # Feb 28
    '04': 3,   # Mar 11
    '15': 8,   # Aug 14
    '16': 9,   # Sep 7
    '17': 9,   # Sep 19
    '18': 10,  # Oct 25
    '19': 10,  # Oct 13
    '20': 11,  # Nov 30
    '21': 11,  # Nov 6
}

# Which season each image belongs to
IMAGE_SEASONS = {
    '01': 'winter',       '02': 'winter',       '03': 'winter',
    '04': 'pre_monsoon',
    '15': 'sw_monsoon',
    '16': 'post_monsoon', '17': 'post_monsoon',
    '18': 'post_monsoon', '19': 'post_monsoon',
    '20': 'post_monsoon', '21': 'post_monsoon'
}


# ============================================================
#  FIND BEST IMAGE — month first, then season fallback
# ============================================================

def find_nearest_image(query_date: str) -> tuple:
    """
    Matching priority:
    1. Exact same month → pick that image (random if multiple)
    2. Same season → pick closest image in that season
    3. Absolute fallback → closest by date (original behavior)
    """
    from datetime import datetime
    import random

    query_dt    = datetime.strptime(query_date, '%Y-%m-%d')
    query_month  = query_dt.month
    query_season = MONTH_TO_SEASON[query_month]

    # Step 1: Find images from exact same month
    same_month_imgs = [
        idx for idx, month in IMAGE_MONTHS.items()
        if month == query_month
    ]

    if same_month_imgs:
        # Pick one randomly (gives variety for same-month queries)
        chosen_idx  = random.choice(same_month_imgs)
        chosen_date = IMAGE_DATES[chosen_idx]
        match_type  = 'exact_month'
        days_diff   = abs((query_dt - datetime.strptime(chosen_date, '%Y-%m-%d')).days)
        return chosen_idx, chosen_date, days_diff, match_type

    # Step 2: Fall back to same season
    same_season_imgs = [
        idx for idx, season in IMAGE_SEASONS.items()
        if season == query_season
    ]

    if same_season_imgs:
        # Pick closest by date within season
        best_idx, best_date, best_diff = None, None, float('inf')
        for idx in same_season_imgs:
            img_dt = datetime.strptime(IMAGE_DATES[idx], '%Y-%m-%d')
            diff   = abs((query_dt - img_dt).days)
            if diff < best_diff:
                best_diff = diff
                best_idx  = idx
                best_date = IMAGE_DATES[idx]
        return best_idx, best_date, best_diff, 'same_season'

    # Step 3: Absolute fallback — closest by date
    best_idx, best_date, best_diff = None, None, float('inf')
    for idx, date_str in IMAGE_DATES.items():
        img_dt = datetime.strptime(date_str, '%Y-%m-%d')
        diff   = abs((query_dt - img_dt).days)
        if diff < best_diff:
            best_diff = diff
            best_idx  = idx
            best_date = date_str
    return best_idx, best_date, best_diff, 'closest_date'

# ============================================================
#  SAR NORMALIZATION
# ============================================================

def normalize_sar(patch: np.ndarray) -> np.ndarray:
    n = np.zeros_like(patch, dtype=np.float32)
    n[0] = np.clip((patch[0] + 30) / 30,  0, 1)   # VV_dB
    n[1] = np.clip((patch[1] + 35) / 30,  0, 1)   # VH_dB
    n[2] = np.clip((patch[2] - 20) / 30,  0, 1)   # inc_angle
    n[3] = np.clip(patch[3] / 0.1,        0, 1)   # sigma0_VV
    n[4] = np.clip(patch[4] / 0.05,       0, 1)   # sigma0_VH
    n[5] = np.clip((patch[5] + 15) / 20,  0, 1)   # VH_VV_ratio
    return n


# ============================================================
#  PREDICT WIND SPEED ON FULL IMAGE (sliding window)
# ============================================================

def predict_wind_speed(sar_path: Path, model, device) -> tuple:
    """
    Runs ResNet on full SAR image using sliding window.
    Returns (pred_map, ocean_mask, H, W)
    """
    with rasterio.open(sar_path) as src:
        sar_data = src.read().astype(np.float32)
        H, W = sar_data.shape[1], sar_data.shape[2]

    sar_data[sar_data == 0] = np.nan
    ocean_mask = ~np.isnan(sar_data[0])

    pred_map  = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)

    with torch.no_grad():
        for row in range(0, H - PATCH_SIZE + 1, STRIDE):
            for col in range(0, W - PATCH_SIZE + 1, STRIDE):
                patch = sar_data[:, row:row+PATCH_SIZE, col:col+PATCH_SIZE]
                if np.mean(~np.isnan(patch[0])) < 0.3:
                    continue
                patch = normalize_sar(np.nan_to_num(patch, nan=0.0))
                x     = torch.FloatTensor(patch).unsqueeze(0).to(device)
                pred  = model(x).cpu().numpy()[0, 0]
                pred_map[row:row+PATCH_SIZE, col:col+PATCH_SIZE]  += pred
                count_map[row:row+PATCH_SIZE, col:col+PATCH_SIZE] += 1

    count_map[count_map == 0] = 1
    pred_map /= count_map
    pred_map[~ocean_mask] = np.nan

    return pred_map, ocean_mask, H, W


# ============================================================
#  LOAD ERA5 WIND DIRECTION
# ============================================================

def load_era5(era5_path: Path, H: int, W: int, ocean_mask: np.ndarray) -> tuple:
    """
    Loads ERA5 data resampled to SAR resolution.
    Returns (era5_speed, U, V) — all ocean-masked.
    """
    with rasterio.open(era5_path) as src:
        era5_data = src.read(
            out_shape=(src.count, H, W),
            resampling=Resampling.bilinear
        ).astype(np.float32)

    era5_speed = era5_data[0].copy()
    U          = era5_data[2].copy()
    V          = era5_data[3].copy()

    era5_speed[~ocean_mask] = np.nan
    U[~ocean_mask]          = np.nan
    V[~ocean_mask]          = np.nan

    return era5_speed, U, V


# ============================================================
#  SAMPLE WIND VECTORS ON GRID
# ============================================================

def sample_wind_vectors(pred_map, U, V, era5_speed, grid_spacing=40):
    """
    Samples wind vectors at regular grid points.
    Returns list of dicts with lat/lon/speed/U/V.
    """
    H, W = pred_map.shape
    vectors = []

    for row in range(0, H, grid_spacing):
        for col in range(0, W, grid_spacing):
            spd = pred_map[row, col]
            u   = U[row, col]
            v   = V[row, col]
            e5  = era5_speed[row, col]

            if np.isnan(spd) or np.isnan(u) or np.isnan(v):
                continue

            # Convert pixel to approximate lat/lon
            # Gujarat bounding box: lat 20.5-24.0, lon 68.5-73.5
            lat = 24.0 - (row / H) * (24.0 - 20.5)
            lon = 68.5 + (col / W) * (73.5 - 68.5)

            vectors.append({
                'lat':           round(float(lat), 4),
                'lon':           round(float(lon), 4),
                'wind_speed_ms': round(float(spd), 3),
                'U_ms':          round(float(u),   3),
                'V_ms':          round(float(v),   3),
                'era5_speed_ms': round(float(e5),  3) if not np.isnan(e5) else None
            })

    return vectors


# ============================================================
#  MAIN PREDICTION FUNCTION
# ============================================================

def run_prediction(query_date: str, lat: float, lon: float, model, device) -> dict:
    """
    Full prediction pipeline.
    Returns dict with wind vectors + metadata.
    """
    # Find nearest SAR image
    img_idx, img_date, days_diff, match_type = find_nearest_image(query_date)

    sar_path  = SAR_DIR  / f'SAR_patch_{img_idx}.tif'
    era5_path = ERA5_DIR / f'ERA5_label_{img_idx}.tif'

    # Predict wind speed
    pred_map, ocean_mask, H, W = predict_wind_speed(sar_path, model, device)

    # Load ERA5 direction
    era5_speed, U, V = load_era5(era5_path, H, W, ocean_mask)

    # Sample wind vectors
    vectors = sample_wind_vectors(pred_map, U, V, era5_speed)

    # Overall stats
    valid_speeds = pred_map[~np.isnan(pred_map)]

    return {
        'status':            'success',
        'query_date':        query_date,
        'matched_image_date': img_date,
        'days_difference':   days_diff,
        'match_type':         match_type,
        'query_lat':         lat,
        'query_lon':         lon,
        'statistics': {
            'mean_wind_speed_ms': round(float(np.nanmean(pred_map)), 3),
            'max_wind_speed_ms':  round(float(np.nanmax(pred_map)),  3),
            'min_wind_speed_ms':  round(float(np.nanmin(pred_map)),  3),
            'total_vectors':      len(vectors)
        },
        'wind_vectors': vectors,
        'metadata': {
            'model':           'WindResNetSmall',
            'sar_source':      'Sentinel-1 GRD IW VV+VH',
            'direction_source':'ERA5 LAND Hourly',
            'region':          'Gujarat Arabian Sea Coast',
            'units': {
                'wind_speed': 'm/s',
                'U':          'm/s (eastward)',
                'V':          'm/s (northward)'
            }
        }
    }
