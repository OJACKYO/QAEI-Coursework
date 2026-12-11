from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from config import (
    LHR_LOCATION, BOS_LOCATION, EARTH_RADIUS, CRUISE_ALTITUDE, MACH, LIFT_DRAG_RATIO, OVERALL_EFFICIENCY, FUEL_LHV,
    CRUISE_HUMIDITY, LOAD_FACTOR, SEATS, MASS_PASSENGER, MAX_TAKEOFF_MASS, MAX_FUEL_MASS, ENGINE,
    LTO_FLOW, LTO_NOX, LTO_NVPM_NUMBER, LTO_NVPM_MASS, INSTALLATION_FACTORS, FLIGHTS, SAF_NOX_FACTOR, SAF_PARTICLE_FACTOR, CO2_FUEL, FUEL_SULPHUR,
)


@dataclass(frozen=True)
class Flight:
    distance: float    # km
    duration: float    # h
    final_mass: float    # kg
    initial_mass: float    # kg
    fuel_burn: float    # kg
    fuel_flow: float    # kg/s per engine
    corrected_fuel_flow: float    # kg/s per engine
    nox_ei: float    # g/kg fuel
    nvpm_number_ei: float    # number/kg fuel
    nvpm_mass_ei: float    # mg/kg fuel
    track_lon: np.ndarray    # deg
    track_lat: np.ndarray    # deg


def great_circle_distance(start, end):
    lon1, lat1 = np.radians(start)
    lon2, lat2 = np.radians(end)
    angle = np.arccos(np.sin(lat1) * np.sin(lat2) + np.cos(lat1) * np.cos(lat2) * np.cos(lon2 - lon1))
    distance = EARTH_RADIUS * angle / 1000.0    # km
    return distance


def calc_waypoints(start, end, N):
    lon, lat = np.radians(np.array([start, end])).T
    vectors = np.column_stack((np.cos(lat) * np.cos(lon),np.cos(lat) * np.sin(lon),np.sin(lat)))
    angle = great_circle_distance(start, end) * 1000.0 / EARTH_RADIUS
    fractions = (np.arange(N) + 0.5) / N
    track = (np.sin((1.0 - fractions) * angle)[:, None] * vectors[0] + np.sin(fractions * angle)[:, None] * vectors[1]) / np.sin(angle)
    longitude = np.degrees(np.arctan2(track[:, 1], track[:, 0]))
    latitude = np.degrees(np.arctan2(track[:, 2], np.hypot(track[:, 0], track[:, 1])))
    return longitude, latitude


def route_track():
    distance = great_circle_distance(LHR_LOCATION, BOS_LOCATION)
    segment_count = int(np.ceil(distance / 5.0))    # Maximum segment length of 5 km
    longitude, latitude = calc_waypoints(LHR_LOCATION, BOS_LOCATION, segment_count)
    return distance, longitude, latitude


def cruise_atmosphere():
    temperature = 288.15 - 0.0065 * CRUISE_ALTITUDE    # K
    pressure = 101325.0 * (temperature / 288.15)**(9.80665 / (287.05287 * 0.0065))    # Pa
    return temperature, pressure


def cruise_mission(departure, destination, mach):
    distance = great_circle_distance(departure, destination)
    temperature, pressure = cruise_atmosphere()
    speed = mach * np.sqrt(1.4 * 287.05287 * temperature)    # m/s
    duration = distance * 1000.0 / speed    # s
    return distance, duration


def aircraft_mass():
    empty_mass = MAX_TAKEOFF_MASS - MAX_FUEL_MASS - SEATS * MASS_PASSENGER    # kg
    payload = SEATS * LOAD_FACTOR * MASS_PASSENGER    # kg
    final_mass = empty_mass + payload    # kg
    return final_mass


def cruise_fuel(L_over_D, distance, final_mass):
    exponent = 9.80665 * distance * 1000.0 / (L_over_D * OVERALL_EFFICIENCY * FUEL_LHV)
    fuel_burn = final_mass * (np.exp(exponent) - 1)    # kg
    return fuel_burn


def interpolate_EI(corrected_flow, reference_flows, emission_indices):
    log_flow = np.log(corrected_flow)
    log_reference_flows = np.log(reference_flows)
    log_indices = np.log(emission_indices)
    log_EI = np.interp(log_flow, log_reference_flows, log_indices)
    EI = np.exp(log_EI)
    return EI


def NOx_EI(corrected_flow, reference_flows, theta, delta):
    NOx_SL = interpolate_EI(corrected_flow, reference_flows, LTO_NOX)
    humidity_correction = np.exp(-19.0 * (CRUISE_HUMIDITY - 0.00634))
    NOx_cruise = NOx_SL * np.sqrt(delta**1.02 / theta**3.3) * humidity_correction
    return NOx_cruise    # g/kg fu


def nvPM_EI(corrected_flow, reference_flows):
    nvPM_number = interpolate_EI(corrected_flow, reference_flows, LTO_NVPM_NUMBER)    # number/kg fuel
    nvPM_mass = interpolate_EI(corrected_flow, reference_flows, LTO_NVPM_MASS)    # mg/kg fuel
    return nvPM_number, nvPM_mass


def cruise_emissions(temperature, pressure, fuel_flow):
    theta = temperature / 288.15
    delta = pressure / 101325.0
    corrected_flow = fuel_flow * theta**3.8 / delta * np.exp(0.2 * MACH**2)    # kg/s
    reference_flows = LTO_FLOW * INSTALLATION_FACTORS

    if not reference_flows[0] <= corrected_flow <= reference_flows[-1]:
        raise ValueError("Cruise fuel flow error")

    nox_ei = NOx_EI(corrected_flow, reference_flows, theta, delta)
    nvpm_number_ei, nvpm_mass_ei = nvPM_EI(corrected_flow, reference_flows)
    return corrected_flow, nox_ei, nvpm_number_ei, nvpm_mass_ei


def T1_mission() -> Flight:
    distance, duration_s = cruise_mission(LHR_LOCATION, BOS_LOCATION, MACH)
    _, longitude, latitude = route_track()

    temperature, pressure = cruise_atmosphere()

    final_mass = aircraft_mass()
    fuel_burn = cruise_fuel(LIFT_DRAG_RATIO, distance, final_mass)
    initial_mass = final_mass + fuel_burn
    fuel_flow = fuel_burn / (duration_s * ENGINE)    # kg/s per engine

    corrected_flow, nox_ei, nvpm_number_ei, nvpm_mass_ei = cruise_emissions(temperature, pressure, fuel_flow)

    return Flight(
        distance=distance,
        duration=duration_s / 3600.0,
        final_mass=final_mass,
        initial_mass=initial_mass,
        fuel_burn=fuel_burn,
        fuel_flow=fuel_flow,
        corrected_fuel_flow=corrected_flow,
        nox_ei=nox_ei,
        nvpm_number_ei=nvpm_number_ei,
        nvpm_mass_ei=nvpm_mass_ei,
        track_lon=longitude,
        track_lat=latitude
    )


def calc_area(latitude_edges, longitude_edges):
    d_sin_lat = np.diff(np.sin(np.radians(latitude_edges)))
    d_lon = np.diff(np.radians(longitude_edges))
    area = EARTH_RADIUS**2 * d_sin_lat[:, None] * d_lon[None, :]    # m^2
    return area


def calc_fuel_grid(flight: Flight, segment_fuel=None):
    lon_edges = np.linspace(-180.0 , 180.0 , 361)
    lat_edges = np.linspace(-90.0 , 90.0 , 181)

    altitude_low = np.floor(CRUISE_ALTITUDE / 100.0) * 100.0
    grid_edges = ([altitude_low, altitude_low + 100.0], lat_edges, lon_edges)

    altitude = np.full_like(flight.track_lon, CRUISE_ALTITUDE)
    track = np.column_stack((altitude, flight.track_lat, flight.track_lon))
    annual_fuel = flight.fuel_burn * FLIGHTS    # kg , Annual fuel burn

    if segment_fuel is None:
        segment_weights = np.full(len(track), annual_fuel / len(track))     # Distribute fuel burn
    else:
        segment_fuel = np.asarray(segment_fuel, dtype=float)
        if segment_fuel.shape != (len(track),) or not np.isfinite(segment_fuel).all() or np.any(segment_fuel < 0):
            raise ValueError("Invalid segment fuel burn.")
        segment_weights = (FLIGHTS / 2) * (segment_fuel + segment_fuel[::-1])     # Outbound and return flights
    fuel_inventory, _ = np.histogramdd(track, bins=grid_edges, weights=segment_weights)     # Allocate fuel burn to the 3D grid

    if not np.isclose(fuel_inventory.sum(), annual_fuel):
        raise ValueError("Fuel mass is not conserved.")

    cell_area = calc_area(lat_edges, lon_edges) / 1e6    # km^2 , Grid cell area
    fuel_density = fuel_inventory[0] / cell_area    # kg/km^2 , fuel burn per unit area
    return lon_edges, lat_edges, fuel_density


def annual_emissions(flight: Flight, use_saf: bool):
    annual_fuel = flight.fuel_burn * FLIGHTS    # kg

    if use_saf:
        nox_factor = SAF_NOX_FACTOR
        particle_factor = SAF_PARTICLE_FACTOR
        sulphur_factor = 0.0
    else:
        nox_factor = 1.0
        particle_factor = 1.0
        sulphur_factor = 1.0

    co2 = annual_fuel * CO2_FUEL    # kg
    nox = annual_fuel * flight.nox_ei * nox_factor / 1000.0    # kg
    nvpm_number = annual_fuel * flight.nvpm_number_ei * particle_factor    # number
    nvpm_mass = annual_fuel * flight.nvpm_mass_ei * particle_factor / 1e6    # kg
    so2 = 0.98 * 2.0 * FUEL_SULPHUR * annual_fuel * sulphur_factor    # kg
    return {
        "annual_flights": FLIGHTS,
        "fuel_burn_kg": annual_fuel,
        "co2_kg": co2,
        "nox_kg_no2_equivalent": nox,
        "nvpm_number": nvpm_number,
        "nvpm_mass_kg": nvpm_mass,
        "so2_kg": so2,
    }
