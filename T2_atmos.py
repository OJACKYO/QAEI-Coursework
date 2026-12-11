from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from config import GC_REFERENCE_NOX


@dataclass(frozen=True)
class AtmosphereData:
    grid_lon: np.ndarray
    grid_lat: np.ndarray
    population: np.ndarray
    ozone_delta_vv: np.ndarray
    pm_delta_ug_m3: np.ndarray
    global_ozone_delta_kg: float


def load_grid(gc_output):
    import netCDF4
    with netCDF4.Dataset(gc_output / "c48_grid.nc4") as nc:
        longitude = np.asarray(nc["lon_b"][:], dtype=float)
        latitude = np.asarray(nc["lat_b"][:], dtype=float)
    return longitude, latitude


def load_population(gc_output):
    import netCDF4
    with netCDF4.Dataset(gc_output / "Population_2015_c48.nc") as nc:
        population = np.asarray(nc["pop"][0], dtype=float)
    return population


def ozone_burden(base, atlantic):
    ozone_delta = (atlantic["mean_global_O3"].astype(float) - base["mean_global_O3"].astype(float))
    ozone_mass = float(np.sum(ozone_delta))    # kg
    return ozone_mass


def atmospheric_response(gc_output):
    with np.load(gc_output / "base_data_v2.npz", allow_pickle=False) as base, \
         np.load(gc_output / "atlantic_data_v2.npz", allow_pickle=False) as atlantic:
        response_o3 = atlantic["mean_sfc_O3"] - base["mean_sfc_O3"]
        response_pm = (atlantic["mean_sfc_PM"].astype(float) - base["mean_sfc_PM"].astype(float))
        ozone_mass = ozone_burden(base, atlantic)
    return response_o3, response_pm, ozone_mass


def load_atmospheric_data(root: Path) -> AtmosphereData:
    gc_output = root / "GC_Output"
    longitude, latitude = load_grid(gc_output)
    population = load_population(gc_output)
    response_o3, response_pm, ozone_mass = atmospheric_response(gc_output)

    if response_o3.shape != (6, 48, 48) or not response_o3.shape == response_pm.shape == population.shape:
        raise ValueError("Atmospheric and population grid mismatch.")

    return AtmosphereData(
        grid_lon=longitude,
        grid_lat=latitude,
        population=population,
        ozone_delta_vv=response_o3,
        pm_delta_ug_m3=response_pm,
        global_ozone_delta_kg=ozone_mass
    )


def population_exposure(concentration, population):
    exposure = float(np.average(concentration, weights=population))
    return exposure


def T2_atmos(data: AtmosphereData, nox: float):
    nox_scale = nox / GC_REFERENCE_NOX
    ozone_ppbv = data.ozone_delta_vv * nox_scale * 1e9    # ppbv
    pm_ug_m3 = data.pm_delta_ug_m3 * nox_scale    # ug/m^3

    global_ozone = data.global_ozone_delta_kg * nox_scale / 1e9    # Tg

    ozone_exposure = population_exposure(ozone_ppbv, data.population)    # ppbv
    pm_exposure = population_exposure(pm_ug_m3, data.population) * 1000.0    # ng/m^3

    metrics = {
        "global_ozone_change_tg": global_ozone,
        "pop_weighted_surface_ozone_change_ppbv": ozone_exposure,
        "pop_weighted_surface_pm25_change_ng_m3": pm_exposure,
    }

    return metrics, ozone_ppbv, pm_ug_m3
