import os
import shutil
import sys
from datetime import datetime

import numpy as np
import pytest
import xarray as xr

from geoglue.types import CdoGriddes
from geoglue.util import (
    find_unique_time_coord,
    get_first_monday,
    get_last_sunday,
    is_lonlat,
    read_geotiff,
    set_lonlat_attrs,
    zero_padded_intrange,
)


@pytest.mark.parametrize("year,date", [(2025, "2025-01-06"), (2018, "2018-01-01")])
def test_get_first_monday(year, date):
    assert get_first_monday(year) == datetime.fromisoformat(date).date()


@pytest.mark.parametrize("year,date", [(2025, "2025-12-28"), (2017, "2017-12-31")])
def test_get_last_sunday(year, date):
    assert get_last_sunday(year) == datetime.fromisoformat(date).date()


@pytest.mark.parametrize(
    "start,end,inclusive,expected",
    [
        (1, 11, False, ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10"]),
        (
            1,
            11,
            True,
            ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11"],
        ),
    ],
)
def test_zero_padded_intrange(start, end, inclusive, expected):
    assert zero_padded_intrange(start, end, inclusive) == expected


def test_is_lonlat():
    assert is_lonlat("data/VNM/era5/VNM-2020-era5.daily_sum.nc") is True


def test_set_lonlat_attrs(temp_dataset):
    """Test that set_lonlat_attrs() sets grid attributes correctly
    so that cdo griddes detects it as a 'lonlat' grid"""

    assert CdoGriddes.from_dataset(temp_dataset).gridtype == "generic"
    # fix gridtype by adding coordinate attributes
    set_lonlat_attrs(temp_dataset)
    assert CdoGriddes.from_dataset(temp_dataset).gridtype == "lonlat"


def test_find_unique_time_coords_success(temp_dataset):
    assert find_unique_time_coord(temp_dataset) == "time"


def test_find_unique_time_coords_success_raises_multiple(
    temp_dataset_multiple_time_axes,
):
    with pytest.raises(ValueError, match="No unique time coordinate found"):
        find_unique_time_coord(temp_dataset_multiple_time_axes)


def test_find_unique_time_fails_without_any_coordinate():
    lat = [0, 1, 2]
    lon = [-1, 0, 1]
    data = np.random.rand(len(lat), len(lon))
    ds = xr.Dataset(
        {"temperature": (["latitude", "longitude"], data)},
        coords={"latitude": lat, "longitude": lon},
    )
    with pytest.raises(ValueError, match="No time coordinate found"):
        find_unique_time_coord(ds)


def _open_files() -> set[str]:
    files = set()
    for fd in os.listdir("/proc/self/fd"):
        try:
            files.add(os.readlink(f"/proc/self/fd/{fd}"))
        except OSError:
            pass
    return files


@pytest.mark.skipif(sys.platform != "linux", reason="uses /proc to list open files")
def test_read_geotiff_close(tmp_path):
    # copy so that no other test has the same file open
    path = tmp_path / "pop.tif"
    shutil.copy("data/SGP/sgp_pop_2015_CN_1km_R2025A_UA_v1.tif", path)
    da = read_geotiff(path)
    da.load()
    assert str(path.resolve()) in _open_files()
    da.close()
    assert str(path.resolve()) not in _open_files()
