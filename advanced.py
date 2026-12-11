from __future__ import annotations
import numpy as np
from pycontrails import Flight as ModelFlight, JetA
from pycontrails.models.ps_model import PSFlight
from pycontrails.models.emissions import Emissions
from config import (
    LHR_LOCATION, BOS_LOCATION, CRUISE_ALTITUDE, MACH, FUEL_LHV,
    CRUISE_HUMIDITY, ENGINE,
    MAX_TAKEOFF_MASS, MAX_FUEL_MASS, AIRCRAFT_TYPE, ENGINE_UID,
)
from T1_mission import Flight, cruise_atmosphere


def model_trajectory(flight: Flight, final_mass, segment_fuel):
    count = len(segment_fuel)
    duration_s = flight.duration * 3600.0
    dt = duration_s / count
    temperature, _ = cruise_atmosphere()
    speed = MACH * np.sqrt(1.4 * 287.05287 * temperature)

    longitude = np.r_[LHR_LOCATION[0], flight.track_lon, BOS_LOCATION[0]]
    latitude = np.r_[LHR_LOCATION[1], flight.track_lat, BOS_LOCATION[1]]
    elapsed = np.r_[0.0, (np.arange(count) + 0.5) * dt, duration_s]
    time = np.datetime64("2019-01-01T09:00:00") + np.rint(elapsed * 1000).astype("timedelta64[ms]")

    # Aircraft mass = final mass + fuel remaining at each position
    remaining_fuel = np.cumsum(segment_fuel[::-1])[::-1]
    midpoint_mass = final_mass + remaining_fuel - 0.5 * segment_fuel
    aircraft_mass = np.r_[final_mass + segment_fuel.sum(), midpoint_mass, final_mass]

    trajectory = ModelFlight(
        data={
            "longitude": longitude,
            "latitude": latitude,
            "altitude": np.full(count + 2, CRUISE_ALTITUDE),
            "time": time,
            "air_temperature": np.full(count + 2, temperature),
            "specific_humidity": np.full(count + 2, CRUISE_HUMIDITY),
            "true_airspeed": np.full(count + 2, speed),
            "aircraft_mass": aircraft_mass,
        },
        attrs={
            "aircraft_type": AIRCRAFT_TYPE,
            "engine_uid": ENGINE_UID,
            "n_engine": ENGINE,
            "engine_deterioration_factor": 0.0,
        },
        fuel=JetA(q_fuel=FUEL_LHV),
    )
    return trajectory


def ps_performance(model, trajectory):
    # Calculate independent cruise waypoints directly with the mass at each waypoint
    performance = model.calculate_aircraft_performance(
        aircraft_type=AIRCRAFT_TYPE,
        altitude_ft=trajectory.altitude_ft,
        air_temperature=trajectory["air_temperature"],
        time=None,    # Cruise-only calculation, no climb or acceleration
        true_airspeed=trajectory["true_airspeed"],
        aircraft_mass=trajectory["aircraft_mass"],
        engine_efficiency=None,
        fuel_flow=None,
        thrust=None,
        q_fuel=trajectory.fuel.q_fuel,
        correct_fuel_flow=model.params["correct_fuel_flow"],
        engine_deterioration_factor=trajectory.attrs["engine_deterioration_factor"],
    )
    return performance


def poll_schumann(flight: Flight, final_mass):
    count = len(flight.track_lon)
    dt = flight.duration * 3600.0 / count    # s
    segment_fuel = np.full(count, flight.fuel_burn / count)
    model = PSFlight()

    # Iterate fuel consumption while holding the final aircraft mass fixed
    for iteration in range(50):
        trajectory = model_trajectory(flight, final_mass, segment_fuel)
        fuel_flow = np.asarray(ps_performance(model, trajectory).fuel_flow, dtype=float)[1:-1]    # kg/s, aircraft
        new_fuel = fuel_flow * dt    # kg per segment

        if not np.isfinite(new_fuel).all() or np.any(new_fuel <= 0):
            raise ValueError("Invalid Poll-Schumann fuel burn.")

        if np.allclose(new_fuel, segment_fuel, rtol=1e-8, atol=1e-7):
            trajectory = model_trajectory(flight, final_mass, new_fuel)
            converged = ps_performance(model, trajectory)
            trajectory["fuel_flow"] = np.asarray(converged.fuel_flow, dtype=float)
            trajectory["thrust"] = np.asarray(converged.thrust, dtype=float)    # N, aircraft
            return trajectory, new_fuel

        segment_fuel = new_fuel

    raise ValueError("Poll-Schumann fuel burn did not converge.")


def advanced_emissions(performance, segment_fuel, nox_model):
    temperature, pressure = cruise_atmosphere()
    fuel_flow = np.asarray(performance["fuel_flow"][1:-1], dtype=float) / ENGINE

    thrust = np.asarray(performance["thrust"][1:-1], dtype=float) / ENGINE
    nox_result = nox_model.evaluate(fuel_flow, thrust, CRUISE_ALTITUDE,
                                    temperature, pressure, MACH, CRUISE_HUMIDITY)
    corrected_flow = nox_result.corrected_flow
    nox_ei = nox_result.emission_index()

    # MEEM2, using the specified engine in the bundled ICAO EDB
    model = Emissions(use_meem=True, use_default_engine_uid=False)
    result = model.eval(performance)
    if result.attrs.get("engine_uid") != ENGINE_UID or result.attrs.get("nvpm_data_source") != "ICAO EDB (MEEM2)":
        raise ValueError("The specified ICAO engine MEEM2 data are unavailable.")

    nvpm_number = np.asarray(result["nvpm_ei_n"][1:-1], dtype=float)    # number/kg
    nvpm_mass = np.asarray(result["nvpm_ei_m"][1:-1], dtype=float) * 1e6    # mg/kg

    for values in (nox_ei, nvpm_number, nvpm_mass):
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Invalid advanced emission indices.")

    # Fuel-weighted mean emission indices, preserving integrated emissions
    corrected_mean = float(np.average(corrected_flow, weights=segment_fuel))
    nox_mean = float(np.average(nox_ei, weights=segment_fuel))
    number_mean = float(np.average(nvpm_number, weights=segment_fuel))
    mass_mean = float(np.average(nvpm_mass, weights=segment_fuel))
    return corrected_mean, nox_mean, number_mean, mass_mean


def advanced_mission(flight: Flight, nox_model):
    final_mass = flight.final_mass
    performance, segment_fuel = poll_schumann(flight, final_mass)
    fuel_burn = float(segment_fuel.sum())    # kg
    initial_mass = final_mass + fuel_burn    # kg
    fuel_flow = fuel_burn / (flight.duration * 3600.0 * ENGINE)    # kg/s per engine

    if initial_mass > MAX_TAKEOFF_MASS or fuel_burn > MAX_FUEL_MASS:
        raise ValueError("Advanced mission exceeds aircraft mass or fuel capacity.")

    corrected_flow, nox_ei, nvpm_number_ei, nvpm_mass_ei = advanced_emissions(
        performance, segment_fuel, nox_model)

    advanced_flight = Flight(
        distance=flight.distance,
        duration=flight.duration,
        final_mass=final_mass,
        initial_mass=initial_mass,
        fuel_burn=fuel_burn,
        fuel_flow=fuel_flow,
        corrected_fuel_flow=corrected_flow,
        nox_ei=nox_ei,
        nvpm_number_ei=nvpm_number_ei,
        nvpm_mass_ei=nvpm_mass_ei,
        track_lon=flight.track_lon,
        track_lat=flight.track_lat,
    )
    return advanced_flight, segment_fuel
