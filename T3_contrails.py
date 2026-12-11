from __future__ import annotations
from calendar import monthrange
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from config import SAF_CONTRAIL_REDUCTION, CONTRAIL_CO2E_FACTOR
from T1_mission import Flight


@dataclass(frozen=True)
class ContrailData:
    contrail_ef_j: np.ndarray
    course_contrail_dist_km: float


def load_contrail_data(root: Path) -> ContrailData:
    monthly_ef = []
    course_distances = []

    for month in range(1, 13):
        path = root / "QAEI_Contrails" / f"ATLANTIC_{month:02d}.npz"
        with np.load(path, allow_pickle=False) as month_file:
            energy = np.asarray(month_file["ef"], dtype=float)
            if energy.shape != (monthrange(2019, month)[1],) or not np.isfinite(energy).all():
                raise ValueError(f"Invalid contrail data in {path.name}")
            monthly_ef.append(energy)
            course_distances.append(float(month_file["distance_in_km"].item()))

    if not np.allclose(course_distances, course_distances[0]) or course_distances[0] <= 0:
        raise ValueError("Contrail route distance mismatch.")

    return ContrailData(
        contrail_ef_j=np.concatenate(monthly_ef),
        course_contrail_dist_km=course_distances[0]
    )


def annual_contrail_ef(flight: Flight, data: ContrailData, use_saf: bool,
                       reduction: float = SAF_CONTRAIL_REDUCTION):
    ef_scale = 2.0 * flight.distance / data.course_contrail_dist_km

    # Uniform attenuation of signed daily EF; not a new contrail simulation.
    if not 0.0 <= reduction <= 1.0:
        raise ValueError("Contrail EF reduction must be between zero and one.")
    if use_saf:
        ef_attenuation = 1.0 - reduction
    else:
        ef_attenuation = 1.0
    annual_ef = data.contrail_ef_j * ef_scale * ef_attenuation    # J
    return annual_ef


def contrail_co2e(energy):
    co2e = float(np.sum(energy) * CONTRAIL_CO2E_FACTOR / 1000.0)    # tCO2e
    return co2e


def T3_contrails(flight: Flight, data: ContrailData, use_saf: bool,
                 reduction: float = SAF_CONTRAIL_REDUCTION):
    annual_ef = annual_contrail_ef(flight, data, use_saf, reduction)

    warming = annual_ef > 0
    cooling = annual_ef < 0
    zero = annual_ef == 0

    warm_co2e = contrail_co2e(annual_ef[warming])
    cool_co2e = contrail_co2e(annual_ef[cooling])

    metrics = {
        "warming_contrail_tco2e": warm_co2e,
        "cooling_contrail_tco2e": cool_co2e,
        "contrail_climate_tco2e": warm_co2e + cool_co2e,
        "warming_contrail_flights_pct": float(warming.mean() * 100.0),
        "cooling_contrail_flights_pct": float(cooling.mean() * 100.0),
        "zero_contrail_forcing_flights_pct": float(zero.mean() * 100.0),
    }

    return metrics
