# ============================================================
# main.py — FastAPI application
# Ocean Wind Field Estimation API
# ============================================================
#
# HOW TO RUN:
#   cd api/
#   uvicorn main:app --reload --host 0.0.0.0 --port 8000
#
# ENDPOINTS:
#   GET /              — API info
#   GET /health        — health check
#   GET /wind          — get wind vectors (JSON)
#   GET /wind/plot     — get wind field plot (PNG image)
# ============================================================

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import io
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for server
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from predictor import (
    load_model, get_device,
    find_nearest_image,
    predict_wind_speed, load_era5,
    sample_wind_vectors, run_prediction
)
from pathlib import Path

# ============================================================
#  APP SETUP
# ============================================================

app = FastAPI(
    title='Ocean Wind Field Estimation API',
    description='''
    Estimates ocean wind speed and direction over the Gujarat Arabian Sea coast
    using Sentinel-1 SAR imagery and a trained ResNet model.

    **How it works:**
    - User provides a date and location (lat/lon)
    - API finds the nearest available SAR image to that date
    - ResNet model predicts wind speed from SAR backscatter
    - ERA5 provides wind direction
    - Returns wind vectors as JSON or as a plot image
    ''',
    version='1.0.0'
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)

# Load model once at startup
device = get_device()
model  = load_model(device)
print(f'Model loaded on device: {device}')

BASE_DIR  = Path(__file__).parent.parent
SAR_DIR   = BASE_DIR / 'data' / 'patches'
ERA5_DIR  = BASE_DIR / 'data' / 'labels'

# Wind color palette (blue -> cyan -> green -> yellow -> red)
WIND_PALETTE = ['#0000cd','#0080ff','#00ffff','#80ff00','#ffff00','#ff8000','#ff0000']
wind_cmap    = LinearSegmentedColormap.from_list('wind', WIND_PALETTE)


# ============================================================
#  ENDPOINTS
# ============================================================

@app.get('/')
def root():
    return {
        'api':     'Ocean Wind Field Estimation',
        'version': '1.0.0',
        'region':  'Gujarat Arabian Sea Coast, India',
        'model':   'WindResNetSmall (SAR -> Wind Speed)',
        'endpoints': {
            '/wind':      'GET wind vectors as JSON',
            '/wind/plot': 'GET wind field as PNG plot',
            '/health':    'API health check',
            '/docs':      'Interactive API documentation'
        },
        'example': '/wind?lat=22.5&lon=70.5&date=2024-06-15'
    }


@app.get('/health')
def health():
    return {
        'status':      'ok',
        'device':      str(device),
        'model_loaded': True,
        'available_dates': [
            '2024-01-11', '2024-02-04', '2024-02-28',
            '2024-03-11', '2024-08-14', '2024-09-07',
            '2024-09-19', '2024-10-25', '2024-10-13',
            '2024-11-30', '2024-11-06'
        ]
    }


@app.get('/wind')
def get_wind(
    lat:  float = Query(..., description='Latitude  (Gujarat range: 20.5 to 24.0)',  ge=20.5, le=24.0),
    lon:  float = Query(..., description='Longitude (Gujarat range: 68.5 to 73.5)', ge=68.5, le=73.5),
    date: str   = Query(..., description='Date in YYYY-MM-DD format. API finds nearest available SAR image.')
):
    """
    Returns ocean wind field vectors as JSON.

    - **lat**: latitude of area of interest (20.5 to 24.0)
    - **lon**: longitude of area of interest (68.5 to 73.5)
    - **date**: target date — API finds nearest SAR image automatically

    Returns wind speed (m/s) from ResNet + wind direction (U,V) from ERA5.
    """
    # Validate date format
    try:
        from datetime import datetime
        datetime.strptime(date, '%Y-%m-%d')
    except ValueError:
        raise HTTPException(status_code=400, detail='Date must be in YYYY-MM-DD format')

    try:
        result = run_prediction(date, lat, lon, model, device)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/wind/plot')
def get_wind_plot(
    lat:  float = Query(..., description='Latitude  (20.5 to 24.0)',  ge=20.5, le=24.0),
    lon:  float = Query(..., description='Longitude (68.5 to 73.5)', ge=68.5, le=73.5),
    date: str   = Query(..., description='Date in YYYY-MM-DD format')
):
    """
    Returns ocean wind field as a PNG plot image.

    Three separate panels:
    - SAR VV backscatter (input)
    - ResNet predicted wind speed (m/s)
    - ERA5 wind direction arrows
    """
    try:
        from datetime import datetime
        datetime.strptime(date, '%Y-%m-%d')
    except ValueError:
        raise HTTPException(status_code=400, detail='Date must be in YYYY-MM-DD format')

    try:
        # Find nearest image
        img_idx, img_date, days_diff, match_type = find_nearest_image(date)
        sar_path  = SAR_DIR  / f'SAR_patch_{img_idx}.tif'
        era5_path = ERA5_DIR / f'ERA5_label_{img_idx}.tif'

        # Run prediction
        pred_map, ocean_mask, H, W = predict_wind_speed(sar_path, model, device)
        era5_speed, U, V = load_era5(era5_path, H, W, ocean_mask)

        # Load SAR VV for background
        import rasterio
        with rasterio.open(sar_path) as src:
            sar_data = src.read(1).astype(np.float32)
        sar_data[sar_data == 0] = np.nan

        # ---- Build 3-panel figure ----
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle(
            f'Gujarat Ocean Wind Field\n'
            f'Query: {date} | Matched SAR: {img_date} ({days_diff} days apart)',
            fontsize=13
        )

        # Panel 1: SAR VV backscatter
        vmin = np.nanpercentile(sar_data, 2)
        vmax = np.nanpercentile(sar_data, 98)
        axes[0].imshow(sar_data, cmap='gray', vmin=vmin, vmax=vmax)
        axes[0].set_title('SAR VV Backscatter (dB)\n[Model Input]', fontsize=11)
        axes[0].axis('off')

        # Panel 2: Predicted wind speed
        vmax_pred = np.nanmax(pred_map)
        im1 = axes[1].imshow(pred_map, cmap=wind_cmap, vmin=0, vmax=vmax_pred)
        axes[1].set_title(f'ResNet Wind Speed (m/s)\nMean: {np.nanmean(pred_map):.2f} m/s', fontsize=11)
        axes[1].axis('off')
        plt.colorbar(im1, ax=axes[1], fraction=0.046, label='m/s')

        # Panel 3: ERA5 wind direction arrows
        vmax_era5 = np.nanmax(era5_speed)
        im2 = axes[2].imshow(era5_speed, cmap=wind_cmap, vmin=0, vmax=vmax_era5)
        step = max(1, H // 18)
        yg, xg = np.mgrid[0:H:step, 0:W:step]
        ug = np.nan_to_num(U[::step, ::step])
        vg = np.nan_to_num(V[::step, ::step])
        valid = ~np.isnan(U[::step,::step]) & ~np.isnan(V[::step,::step])
        sg = np.sqrt(ug**2 + vg**2); sg[sg==0] = 1
        axes[2].quiver(
            xg, yg,
            np.where(valid, ug/sg, np.nan),
            np.where(valid, vg/sg, np.nan),
            color='black', scale=20, width=0.004, headwidth=4
        )
        axes[2].set_title(f'ERA5 Wind Direction\nMean: {np.nanmean(era5_speed):.2f} m/s', fontsize=11)
        axes[2].axis('off')
        plt.colorbar(im2, ax=axes[2], fraction=0.046, label='m/s')

        plt.tight_layout()

        # Save to buffer and return as PNG
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=120, bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)

        return StreamingResponse(buf, media_type='image/png')

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
