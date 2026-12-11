import numpy as np
from config import (ADULT_SHARE, OZONE_BASE_MORTALITY, OZONE_LOG_RISK, PM_BASE_MORTALITY, PM_LOG_RISK, NOX_GWP100, SEATS, LOAD_FACTOR, FLIGHTS)

def total_mortality(population, change, rate, log_risk_slope):
    mortality = population * ADULT_SHARE * rate * np.expm1(log_risk_slope * change)
    total = float(np.sum(mortality))
    return total


def o3_to_morts(population, ozone_ppbv):
    mortality = total_mortality(population, ozone_ppbv, OZONE_BASE_MORTALITY, OZONE_LOG_RISK)
    return mortality


def pm25_to_morts(population, pm_ug_m3):
    mortality = total_mortality(population, pm_ug_m3, PM_BASE_MORTALITY, PM_LOG_RISK)
    return mortality


def health_impact(population, ozone_ppbv, pm_ug_m3):
    ozone_mortalities = o3_to_morts(population, ozone_ppbv)
    pm25_mortalities = pm25_to_morts(population, pm_ug_m3)
    metrics = {
        "ozone_mortalities": ozone_mortalities,
        "pm25_mortalities": pm25_mortalities,
    }
    return metrics


def aggregate_co2e(emissions, contrail_impacts):
    co2 = emissions["co2_kg"] / 1000.0    # tCO2e
    nox = emissions["nox_kg_no2_equivalent"] / 1000.0 * NOX_GWP100    # tCO2e
    metrics = {
        "co2_climate_tco2e": co2,
        "nox_climate_tco2e": nox,
    }
    metrics.update(contrail_impacts)
    metrics["total_climate_tco2e"] = co2 + nox + contrail_impacts["contrail_climate_tco2e"]
    return metrics


def deaths_to_usd(deaths, vsl):
    cost = deaths * vsl    # USD2024
    return cost


def co2e_to_usd(co2e, scc):
    cost = co2e * scc    # USD2024
    return cost


def monetize_impacts(impact, scc, vsl, price, contrail):
    co2_cost = co2e_to_usd(impact["co2_climate_tco2e"], scc)
    nox_cost = co2e_to_usd(impact["nox_climate_tco2e"], scc)
    contrail_cost = co2e_to_usd(contrail, scc)
    ozone_cost = deaths_to_usd(impact["ozone_mortalities"], vsl)  
    pm25_cost = deaths_to_usd(impact["pm25_mortalities"], vsl)    
    environmental_cost = co2_cost + nox_cost + contrail_cost + ozone_cost + pm25_cost
    fuel_cost = price * impact["fuel_burn_kg"]
    total_cost = environmental_cost + fuel_cost

    costs = {
        "climate_co2_usd2024": co2_cost,
        "climate_nox_usd2024": nox_cost,
        "climate_contrail_usd2024": contrail_cost,
        "air_quality_ozone_usd2024": ozone_cost,
        "air_quality_pm25_usd2024": pm25_cost,
        "total_climate_usd2024": co2_cost + nox_cost + contrail_cost,
        "total_air_quality_usd2024": ozone_cost + pm25_cost,
        "total_environment_usd2024": environmental_cost,
        "fuel_spend_usd2024": fuel_cost,
        "total_social_and_fuel_usd2024": total_cost,
    }
    return costs


# A passenger here means one occupied seat on a one-way flight.
def seat_costs(costs, distance):
    annual_seats = FLIGHTS * SEATS
    annual_passengers = annual_seats * LOAD_FACTOR
    ask = annual_seats * distance    # Available seat-km
    environment = costs["total_environment_usd2024"]
    fuel = costs["fuel_spend_usd2024"]
    return {
        "annual_available_seats": annual_seats,
        "annual_passenger_legs": annual_passengers,
        "annual_ask_km": ask,
        "environment_per_seat_usd2024": environment / annual_seats,
        "environment_per_passenger_usd2024": environment / annual_passengers,
        "environment_per_return_passenger_usd2024": 2.0 * environment / annual_passengers,
        "environment_per_ask_usd2024": environment / ask,
        "fuel_per_passenger_usd2024": fuel / annual_passengers,
        "social_and_fuel_per_passenger_usd2024": (environment + fuel) / annual_passengers,
    }
