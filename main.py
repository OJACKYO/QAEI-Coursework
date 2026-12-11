from __future__ import annotations
import argparse
import csv
from dataclasses import replace
import numpy as np
from pathlib import Path
from config import (SOCIAL_COST_OF_CARBON, VSL_2024, JET_A_PRICE_2024, SAF_PRICE_FACTOR, SAF_NOX_FACTOR, SAF_CONTRAIL_TESTS, FLIGHTS, SAF_PARTICLE_FACTOR,
                    NOX_PRESSURE_TESTS,)
from T1_mission import T1_mission, annual_emissions
from T2_atmos import load_atmospheric_data, T2_atmos
from T3_contrails import load_contrail_data, T3_contrails
from T4_impact import health_impact, aggregate_co2e, monetize_impacts, seat_costs
from nox_model import PyCycleNOxModel, write_cycle_diagnostics


def write_numerical(
    folder: Path, method: str, scenario: str, metrics: dict[str, float], costs: dict[str, float]
) -> None:
    values = {**metrics, **costs}
    lines = [f"# {method} | {scenario} | ATLANTIC | annual totals, cruise only",
             "# Monetary quantities in constant 2024 USD", "metric\tvalue"]
    lines.extend(f"{name}\t{value:.12g}" for name, value in values.items())
    (folder / "numerical.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_method(folder: Path, method: str, flight, atmosphere, contrail_data, segment_fuel=None):
    scenarios = {}
    for use_saf in (False, True):
        emissions = annual_emissions(flight, use_saf)
        atmos_metrics, ozone_ppbv, pm_ug_m3 = T2_atmos(
            atmosphere, emissions["nox_kg_no2_equivalent"],
        )
        contrail_metrics = T3_contrails(flight, contrail_data, use_saf)
        health = health_impact(atmosphere.population, ozone_ppbv, pm_ug_m3)
        climate = aggregate_co2e(emissions, contrail_metrics)
        metrics = {**emissions, **atmos_metrics, **health, **climate}
        # Maps use pptv for ozone and ng/m3 for PM2.5.
        if not use_saf:
            o3_bau, pm_bau = ozone_ppbv * 1000.0, pm_ug_m3 * 1000.0
        scenarios[use_saf] = metrics

    bau = scenarios[False]
    saf = scenarios[True]

    # Central valuation: SCC at 2% discount rate and US VSL.
    scc = SOCIAL_COST_OF_CARBON
    bau_costs = monetize_impacts(bau, scc, VSL_2024, JET_A_PRICE_2024, bau["contrail_climate_tco2e"])
    saf_costs = monetize_impacts(saf, scc, VSL_2024, JET_A_PRICE_2024 * SAF_PRICE_FACTOR,
                          saf["contrail_climate_tco2e"])

    mission_metrics = {
        "distance_km": flight.distance, "duration_h": flight.duration,
        "one_way_fuel_kg": flight.fuel_burn, "one_way_final_mass_kg": flight.final_mass,
        "one_way_initial_mass_kg": flight.initial_mass,
        "fuel_flow_per_engine_kg_s": flight.fuel_flow,
        "corrected_fuel_flow_kg_s": flight.corrected_fuel_flow,
        "nox_g_per_kg_fuel": flight.nox_ei,
        "nvpm_number_per_kg_fuel": flight.nvpm_number_ei,
        "nvpm_mass_mg_per_kg_fuel": flight.nvpm_mass_ei,
    }
    bau_costs.update(seat_costs(bau_costs, flight.distance))
    saf_costs.update(seat_costs(saf_costs, flight.distance))
    saf_costs["central_saf_net_benefit_usd2024"] = (
        bau_costs["total_social_and_fuel_usd2024"] - saf_costs["total_social_and_fuel_usd2024"]
    )
    benefit = bau_costs["total_environment_usd2024"] - saf_costs["total_environment_usd2024"]
    saf_costs["annual_environmental_benefit_usd2024"] = benefit
    saf_costs["break_even_price_premium_pct"] = 100.0 * benefit / bau_costs["fuel_spend_usd2024"]

    saf_mission = {**mission_metrics,
                   "nox_g_per_kg_fuel": flight.nox_ei * SAF_NOX_FACTOR,
                   "nvpm_number_per_kg_fuel": flight.nvpm_number_ei * SAF_PARTICLE_FACTOR,
                   "nvpm_mass_mg_per_kg_fuel": flight.nvpm_mass_ei * SAF_PARTICLE_FACTOR}
    bau_metrics = {**bau, **mission_metrics}
    saf_metrics = {**saf, **saf_mission}
    (folder / "SAF").mkdir(parents=True, exist_ok=True)
    write_numerical(folder, method, "BAU", bau_metrics, bau_costs)
    write_numerical(folder / "SAF", method, "SAF", saf_metrics, saf_costs)
    from plotting import make_maps
    make_maps(folder, flight, atmosphere, o3_bau, pm_bau, segment_fuel)

    if segment_fuel is not None:
        write_contrail_sensitivity(folder, flight, contrail_data, bau, saf, bau_costs)


# Vary the P3-T3 pressure exponent without repeating the engine cycle solve.
def write_nox_sensitivity(folder, flight, segment_fuel, atmosphere, contrail_data, central):
    rows = []
    for exponent in NOX_PRESSURE_TESTS:
        ei = central.emission_index(exponent)
        nox_ei = float(np.average(ei, weights=segment_fuel))
        test_flight = replace(flight, nox_ei=nox_ei)
        costs = []
        for use_saf in (False, True):
            emissions = annual_emissions(test_flight, use_saf)
            _, o3, pm = T2_atmos(atmosphere, emissions["nox_kg_no2_equivalent"])
            health = health_impact(atmosphere.population, o3, pm)
            climate = aggregate_co2e(emissions, T3_contrails(test_flight, contrail_data, use_saf))
            metrics = {**emissions, **health, **climate}
            price = JET_A_PRICE_2024 * (SAF_PRICE_FACTOR if use_saf else 1.0)
            costs.append(monetize_impacts(metrics, SOCIAL_COST_OF_CARBON, VSL_2024, price,
                                         metrics["contrail_climate_tco2e"]))
        bau, saf = costs
        rows.append({
            "varied_parameter": "pressure_exponent",
            "pressure_exponent": exponent,
            "opr_schedule_exponent": 1.0,
            "nox_g_per_kg_fuel": nox_ei,
            "max_abs_cycle_thrust_error_pct": max(abs(state.thrust_error_pct) for state in (*central.reference_states, *central.cruise_states)),
            "bau_nox_kg": flight.fuel_burn * FLIGHTS * nox_ei / 1000.0,
            "bau_environment_usd2024": bau["total_environment_usd2024"],
            "saf_environment_usd2024": saf["total_environment_usd2024"],
            "saf_annual_environmental_benefit_usd2024": bau["total_environment_usd2024"] - saf["total_environment_usd2024"],
            "saf_annual_net_additional_cost_usd2024": saf["total_social_and_fuel_usd2024"] - bau["total_social_and_fuel_usd2024"],
        })
    with (folder / "nox_sensitivity.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def write_contrail_sensitivity(folder, flight, contrail_data, bau, saf, bau_costs):
    rows = []
    for reduction in SAF_CONTRAIL_TESTS:
        contrail = T3_contrails(flight, contrail_data, True, reduction)
        metrics = {**saf, **contrail}
        metrics["total_climate_tco2e"] = (metrics["co2_climate_tco2e"] + metrics["nox_climate_tco2e"]
                                         + metrics["contrail_climate_tco2e"])
        costs = monetize_impacts(metrics, SOCIAL_COST_OF_CARBON, VSL_2024,
                                JET_A_PRICE_2024 * SAF_PRICE_FACTOR,
                                metrics["contrail_climate_tco2e"])
        climate_keys = ("co2_climate_tco2e", "nox_climate_tco2e", "contrail_climate_tco2e")
        bau_climate = sum(bau[k] for k in climate_keys)
        saf_climate = sum(metrics[k] for k in climate_keys)
        benefit = bau_costs["total_environment_usd2024"] - costs["total_environment_usd2024"]
        additional_cost = costs["total_social_and_fuel_usd2024"] - bau_costs["total_social_and_fuel_usd2024"]
        rows.append({
            "ef_magnitude_reduction_pct": 100 * reduction,
            "saf_contrail_tco2e": metrics["contrail_climate_tco2e"],
            "saf_total_climate_tco2e": saf_climate,
            "climate_change_pct": 100 * (saf_climate / bau_climate - 1),
            "annual_environmental_benefit_usd2024": benefit,
            "annual_net_additional_cost_usd2024": additional_cost,
            "break_even_price_premium_pct": 100 * benefit / bau_costs["fuel_spend_usd2024"],
        })
    with (folder / "contrail_sensitivity.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Annual environmental impact assessment")
    parser.add_argument("data_dir", type=Path, help="Parent of Emissions, GC_Output and QAEI_Contrails")
    args = parser.parse_args()

    flight = T1_mission()

    atmosphere = load_atmospheric_data(args.data_dir)
    contrail_data = load_contrail_data(args.data_dir)

    basic = Path.cwd() / "Results_Basic"
    advanced = Path.cwd() / "Results_Advanced"
    print("Running Basic method (BAU and SAF).", flush=True)
    run_method(basic, "Basic method (Breguet + BFFM2)", flight, atmosphere, contrail_data)
    print("Running Advanced method (Poll-Schumann, pyCycle/P3-T3 and MEEM2).", flush=True)
    from advanced import advanced_mission
    nox_model = PyCycleNOxModel()
    try:
        advanced_flight, segment_fuel = advanced_mission(flight, nox_model=nox_model)
        central_cycle = nox_model.last_result
        advanced.mkdir(parents=True, exist_ok=True)
        write_cycle_diagnostics(advanced / "engine_cycle.csv", central_cycle)
        run_method(advanced, "Advanced method (Poll-Schumann + pyCycle/P3-T3 + MEEM2)",
                   advanced_flight, atmosphere, contrail_data, segment_fuel)
        write_nox_sensitivity(advanced, advanced_flight, segment_fuel, atmosphere, contrail_data, central_cycle)
    finally:
        nox_model.close()

    print(f"Completed ATLANTIC: {FLIGHTS:,} flights, {flight.distance:,.1f} km one way, "
          f"{flight.fuel_burn:,.0f} kg (basic) / {advanced_flight.fuel_burn:,.0f} kg (advanced) fuel per flight.")
    print(f"Results written to {basic.resolve()} and {advanced.resolve()}")


if __name__ == "__main__":
    main()
