"""
Zonal stats compute
"""

import datetime
import logging
import re
from pathlib import Path

import exactextract
import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from .config import ZonalStatsConfig
from .resample import resample
from .types import CdoGriddes
from .util import read_geotiff

logger = logging.getLogger(__name__)


def _slice_extract_core(
    arr2d: np.ndarray,
    *,
    vec: gpd.GeoDataFrame,
    ops: str,
    weights: xr.DataArray | None,
    lat: np.ndarray,
    lon: np.ndarray,
) -> np.ndarray:
    """
    arr2d: 2D numpy array (latitude x longitude) supplied by apply_ufunc
    vec, ops, weights, lat, lon passed via kwargs
    Returns: 1D numpy array of length = number of regions
    """
    # rebuild an xarray.DataArray as we get a numpy array
    da = xr.DataArray(
        arr2d,
        dims=("latitude", "longitude"),
        coords={"latitude": lat, "longitude": lon},
    )
    if not ops.startswith("area_weighted_sum"):
        val: pd.DataFrame = exactextract.exact_extract(
            da, vec, ops, weights=weights, output="pandas"
        )  # type: ignore
    else:
        op_params = ""
        if "(" in ops and ")" in ops:
            # extract the bit between brackets
            if op_match := re.search(r"\((.*)\)", ops):
                op_params = "(" + op_match.group(1) + ")"
            else:
                raise ValueError(f"Invalid operation supplied: {ops}")
            logger.info(f"zonalstats using {op_params=}")
        res: pd.DataFrame = exactextract.exact_extract(
            da,
            vec,
            [f"weighted_sum{op_params}", f"count{op_params}"],
            weights=weights,
            output="pandas",
        )  # type: ignore
        val = res["weighted_sum"] / res["count"]
    ret = val.values.squeeze()
    if ret.shape == ():  # only one region, must return a array
        return np.array([ret])
    else:
        return ret


def zonalstats(
    rast: xr.DataArray,
    vec: gpd.GeoDataFrame,
    ops: str,
    weights: xr.DataArray | None = None,
) -> xr.DataArray:
    """
    Run exactextract over the spatial core dims (latitude, longitude) in parallel
    across any other (non-spatial) dimensions of `rast`.
    Returns an xarray.DataArray whose new core dim is "region".
    """
    kwargs = {
        "vec": vec,
        "ops": ops,
        "weights": weights,
        "lat": rast["latitude"].values,
        "lon": rast["longitude"].values,
    }
    if ops.startswith("area_weighted_sum") and weights is None:
        raise ValueError("area_weighted_sum requires weights to be set")

    result = xr.apply_ufunc(
        _slice_extract_core,
        rast,
        input_core_dims=[["latitude", "longitude"]],
        output_core_dims=[["region"]],
        vectorize=True,  # vectorize across non-core dims (e.g. time, month)
        kwargs=kwargs,
    )
    return result.assign_coords(region=("region", vec.index))


def compute_config(cfg: ZonalStatsConfig) -> xr.DataArray:
    # try reading files
    cfg.check_exists()
    if cfg.raster.suffix != ".nc":
        raise ValueError("Unsupported file format %r", cfg.raster)
    raster_path = cfg.raster
    vec: gpd.GeoDataFrame = gpd.read_file(cfg.shapefile).set_index(cfg.shapefile_id)  # type: ignore
    if not cfg.output.parent.exists():
        cfg.output.parent.mkdir(parents=True, exist_ok=True)
    if cfg.weights is None:
        weights = None
    elif cfg.weights.suffix in [".tif", ".tiff"]:
        weights = read_geotiff(cfg.weights)
    else:
        weights = xr.open_dataarray(cfg.weights)
    if cfg.tmp_path:
        resampled_path: Path = cfg.tmp_path / f"{cfg.raster.stem}.{cfg.resample}.nc"
    else:
        resampled_path: Path = (
            raster_path.parent / f"{cfg.raster.stem}.{cfg.resample}.nc"
        )

    # Close the input files once done: otherwise they stay open until
    # interpreter shutdown, when GDAL errors raised on closing them
    # cannot be reported and print "Error in sys.excepthook"
    try:
        # Resample raster to weights unless resampling = 'off'
        if weights is not None and cfg.resample != "off":
            griddes = CdoGriddes.from_dataset(weights)
            assert griddes.gridtype == "lonlat"
            print(f"resample\t{cfg.raster} -> {resampled_path}")
            raster_path = resample(cfg.resample, raster_path, griddes, resampled_path)

        # At this point, raster and weights grid should be aligned (if using weights)
        # Run exactextract in parallel using dask across non-spatial dimensions
        # Currently only dataarrays are supported
        with xr.open_dataarray(raster_path) as rast:
            da = zonalstats(rast, vec, cfg.operation, weights=weights)
            existing = rast.attrs.get("history", "")
    finally:
        if weights is not None:
            weights.close()
    timestamp = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    new_entry = f"{timestamp}: geoglue zonalstats {cfg}"
    da.attrs["history"] = (new_entry + "\n" + existing).strip()
    return da
