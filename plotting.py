from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import cartopy.crs as ccrs
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from cartopy.io.shapereader import Reader, natural_earth
from config import LHR_LOCATION, BOS_LOCATION
from T1_mission import Flight, calc_fuel_grid
from T2_atmos import AtmosphereData


DPI = 600
_BASIC_MAPS = {}


def draw_grid(ax, grids, coastlines, limit, signed, regional=False):
    geodetic = ccrs.PlateCarree()

    if regional:
        ax.set_extent([-80, 10, 35, 60], crs=geodetic)
        lon_ticks = np.arange(-80, 11, 10)
        lat_ticks = np.arange(35, 61, 5)
    else:
        ax.set_global()
        lon_ticks = np.arange(-180, 181, 60)
        lat_ticks = np.arange(-60, 61, 30)

    ax.set_facecolor("white")
    ax.set_xticks(lon_ticks, crs=geodetic)
    ax.set_yticks(lat_ticks, crs=geodetic)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(axis="both", labelsize=10, length=3, width=0.6, pad=3)
    ax.gridlines(xlocs=lon_ticks, ylocs=lat_ticks, linewidth=0.35,
                 alpha=0.22, color="#7c8791", linestyle=":", zorder=1.5)
    ax.spines["geo"].set_linewidth(0.7)

    if signed:
        cmap = "RdBu_r"
        vmin = -limit
    else:
        cmap = "viridis"
        vmin = 0.0

    for longitude, latitude, values in grids:
        if not signed:
            values = np.ma.masked_less_equal(values, 0.0)

        mesh = ax.pcolormesh(
            longitude, latitude, values,
            shading="flat", transform=geodetic,
            cmap=cmap, vmin=vmin, vmax=limit,
            edgecolors="none", antialiased=False, zorder=1
        )

    ax.add_geometries(
        coastlines, geodetic,
        edgecolor="#4c535a", facecolor="none",
        linewidth=0.45, zorder=2
    )
    return mesh


def draw_route(ax, flight: Flight, regional=False):
    geodetic = ccrs.PlateCarree()

    longitude = np.r_[LHR_LOCATION[0], flight.track_lon, BOS_LOCATION[0]]
    latitude = np.r_[LHR_LOCATION[1], flight.track_lat, BOS_LOCATION[1]]
    ax.plot(
        longitude, latitude, transform=geodetic,
        color="#222222", linewidth=0.65 if regional else 0.45,
        zorder=3, label="Great-Circle Route"
    )

    airports = (
        (LHR_LOCATION, "LHR", (7, 7)),
        (BOS_LOCATION, "BOS", (-7, -9))
    )

    for (longitude, latitude), label, offset in airports:
        ax.scatter(
            longitude, latitude, s=24 if regional else 15,
            color="#1d2630", edgecolor="white", linewidth=0.6,
            transform=geodetic, zorder=4
        )

        ax.annotate(
            label, (longitude, latitude), xytext=offset,
            textcoords="offset points",
            ha="left" if offset[0] > 0 else "right",
            va="bottom" if offset[1] > 0 else "top",
            fontsize=10, color="#1d2630", fontweight="normal",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0},
            zorder=5
        )

    if regional:
        ax.legend(loc="lower right", fontsize=9, frameon=True,
                  facecolor="white", edgecolor="#d0d4d8", framealpha=0.95)


def draw_map(output_path, title, units, grids, coastlines, limit, signed, flight=None):
    geodetic = ccrs.PlateCarree()
    method = Path(output_path).parent.name
    method = {"Results_Basic": "Basic Method — BAU", "Results_Advanced": "Advanced Method — BAU"}.get(method, "")

    if signed or flight is None:
        fig = plt.figure(figsize=(12, 7.16), facecolor="white")
        ax = fig.add_axes([0.08, 1.08 / 7.16, 0.87, 5.22 / 7.16], projection=geodetic)
    else:
        fig = plt.figure(figsize=(12, 10.92), facecolor="white")
        ax = fig.add_axes([0.08, 4.61 / 10.92, 0.87, 5.22 / 10.92], projection=geodetic)

    mesh = draw_grid(ax, grids, coastlines, limit, signed)

    if not signed and flight is not None:
        draw_route(ax, flight)
        ax.set_title("(a) Global Distribution", loc="left", fontsize=12, pad=6)

        regional = fig.add_axes([0.08, 1.15 / 10.92, 0.87, 2.90 / 10.92], projection=geodetic)
        draw_grid(regional, grids, coastlines, limit, signed, regional=True)
        draw_route(regional, flight, regional=True)
        regional.set_title("(b) North Atlantic Distribution",
                           loc="left", fontsize=12, pad=6)

    fig.suptitle(title, x=0.08, y=1.0 - 0.15 / fig.get_figheight(),
                 ha="left", va="top", fontsize=20, fontweight="bold")
    if method:
        fig.text(0.08, 1.0 - 0.53 / fig.get_figheight(), method,
                 fontsize=12, color="#4c535a", ha="left", va="top")

    # Match the colour bar width to the actual global map, not the figure width.
    fig.canvas.draw()
    position = ax.get_position()
    bar_y = 0.66 / fig.get_figheight()
    bar_height = 0.16 / fig.get_figheight()
    cax = fig.add_axes([position.x0, bar_y, position.width, bar_height])
    colorbar = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    colorbar.locator = MaxNLocator(nbins=6, symmetric=signed, min_n_ticks=3)
    colorbar.update_ticks()
    colorbar.set_label(units, fontsize=12, labelpad=6)
    colorbar.ax.tick_params(labelsize=10, length=3, width=0.6)
    colorbar.outline.set_linewidth(0.6)

    try:
        fig.savefig(output_path, format="png", dpi=DPI, facecolor="white")
    finally:
        plt.close(fig)


def plot_fuel_map(basic, flight: Flight, coastlines, limit, fuel_grid):
    longitude, latitude, density = fuel_grid

    draw_map(
        basic / "Fuelburn.png",
        "Annual Cruise Fuel Burn",
        r"Fuel Burn per Unit Area (kg km$^{-2}$)",
        [(longitude, latitude, density)],
        coastlines,
        limit=limit,
        signed=False,
        flight=flight
    )


def plot_atmospheric_maps(basic, data: AtmosphereData, o3_bau, pm_bau, coastlines, limits):
    ozone_limit, pm_limit = limits

    ozone_grid = list(zip(data.grid_lon, data.grid_lat, o3_bau))
    pm_grid = list(zip(data.grid_lon, data.grid_lat, pm_bau))

    draw_map(
        basic / "Ozone.png",
        "Annual Mean Surface Ozone Change",
        "Change in Ozone Mixing Ratio (pptv)",
        ozone_grid,
        coastlines,
        limit=ozone_limit,
        signed=True
    )

    draw_map(
        basic / "PM.png",
        "Annual Mean Surface PM₂.₅ Change",
        r"Change in PM₂.₅ Concentration (ng m$^{-3}$)",
        pm_grid,
        coastlines,
        limit=pm_limit,
        signed=True
    )


def colour_limit(*values):
    limit = max(float(np.max(np.abs(array))) for array in values)
    if not np.isfinite(limit):
        raise ValueError("Invalid map colour limit.")
    return limit if limit > 0 else 1.0


@lru_cache(maxsize=1)
def load_coastlines():
    asset = Path(__file__).parent / "coastline" / "ne_110m_coastline.shp"
    if not asset.is_file():
        asset = natural_earth(resolution="110m", category="physical", name="coastline")
    reader = Reader(str(asset))
    try:
        return list(reader.geometries())
    finally:
        reader.close()


def make_maps(folder, flight: Flight, data: AtmosphereData, o3_bau, pm_bau, segment_fuel=None):
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    coastlines = load_coastlines()

    fuel_grid = calc_fuel_grid(flight, segment_fuel)
    limits = (colour_limit(fuel_grid[2]), colour_limit(o3_bau), colour_limit(pm_bau))
    key = folder.parent

    if folder.name == "Results_Basic":
        _BASIC_MAPS[key] = (folder, flight, data, o3_bau, pm_bau, fuel_grid, limits)
    elif folder.name == "Results_Advanced" and key in _BASIC_MAPS:
        basic, basic_flight, basic_data, basic_o3, basic_pm, basic_fuel, basic_limits = _BASIC_MAPS.pop(key)
        limits = tuple(max(a, b) for a, b in zip(basic_limits, limits))

        if limits[0] != basic_limits[0]:
            plot_fuel_map(basic, basic_flight, coastlines, limit=limits[0], fuel_grid=basic_fuel)
        if limits[1:] != basic_limits[1:]:
            plot_atmospheric_maps(basic, basic_data, basic_o3, basic_pm, coastlines, limits=limits[1:])

    plot_fuel_map(folder, flight, coastlines, limit=limits[0], fuel_grid=fuel_grid)

    plot_atmospheric_maps(folder, data, o3_bau, pm_bau, coastlines, limits=limits[1:])
