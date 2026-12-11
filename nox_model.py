from __future__ import annotations
from dataclasses import dataclass
import csv
import numpy as np
from config import (ENGINE_RATED_THRUST, LTO_THRUST, LTO_FLOW, LTO_NOX,
                    INSTALLATION_FACTORS, NOX_PRESSURE_EXPONENT, CYCLE_POINTS)


# Use fuel flow only to select the assumed compressor operating schedule.
def operating_point(fuel_flow, temperature, pressure, mach):
    theta = temperature / 288.15
    delta = pressure / 101325.0
    corrected = np.asarray(fuel_flow, dtype=float) * theta**3.8 / delta * np.exp(0.2 * mach**2)
    reference_flows = LTO_FLOW * INSTALLATION_FACTORS
    if (not np.isfinite(corrected).all() or np.any(corrected < reference_flows[0] - 1e-12)
            or np.any(corrected > reference_flows[-1] + 1e-12)):
        raise ValueError('Cruise operating point outside the ICAO fuel-flow reference range.')
    return corrected, np.interp(corrected, reference_flows, LTO_THRUST)


# Match the LTO reference at equal combustor-inlet temperature, then correct
# for pressure and humidity. Both reference and cruise P3/T3 come from pyCycle.
def P3T3_reference(t3, p3, lto_t3, lto_p3, lto_ei=LTO_NOX):
    t3, p3 = np.asarray(t3, dtype=float), np.asarray(p3, dtype=float)
    lto_t3, lto_p3, lto_ei = map(lambda a: np.asarray(a, dtype=float), (lto_t3, lto_p3, lto_ei))
    if (not all(np.isfinite(a).all() for a in (t3, p3, lto_t3, lto_p3, lto_ei))
            or np.any(np.diff(lto_t3) <= 0.0) or np.any(p3 <= 0.0)
            or np.any(lto_p3 <= 0.0) or np.any(lto_ei <= 0.0)):
        raise ValueError('Invalid combustor-state or LTO reference data.')
    if np.any(t3 < lto_t3[0] - 1e-8) or np.any(t3 > lto_t3[-1] + 1e-8):
        raise ValueError('Cruise T3 outside the pyCycle LTO reference temperature range.')
    reference_ei = np.interp(t3, lto_t3, lto_ei)
    reference_p3 = np.exp(np.interp(t3, lto_t3, np.log(lto_p3)))
    return reference_ei, reference_p3


def P3T3_NOx_EI(reference_ei, p3, reference_p3, humidity, pressure_exponent=NOX_PRESSURE_EXPONENT):
    if not np.isfinite(pressure_exponent) or pressure_exponent <= 0.0:
        raise ValueError('Invalid NOx pressure exponent.')
    ei = np.asarray(reference_ei) * (np.asarray(p3) / reference_p3)**pressure_exponent * np.exp(-19.0 * (humidity - 0.00634))
    if not np.isfinite(ei).all() or np.any(ei <= 0.0):
        raise ValueError('Invalid pyCycle P3-T3 NOx emission index.')
    return ei    # g NO2-equivalent/kg fuel


@dataclass(frozen=True)
class NOxEvaluation:
    humidity: float
    corrected_flow: np.ndarray
    sample_indices: np.ndarray
    reference_states: tuple
    cruise_states: tuple
    p3: np.ndarray
    reference_ei: np.ndarray
    reference_p3: np.ndarray

    def emission_index(self, pressure_exponent=NOX_PRESSURE_EXPONENT):
        return P3T3_NOx_EI(self.reference_ei, self.p3, self.reference_p3,
                          self.humidity, pressure_exponent)


class PyCycleNOxModel:
    def __init__(self, schedule=1.0):
        from engine_cycle import EngineCycle
        self.cycle = EngineCycle(schedule)
        self.reference_states = None
        self.last_result = None

    def close(self):
        self.cycle.close()

    def lto_reference(self):
        if self.reference_states is None:
            # Measured uninstalled LTO flows and standard thrust fractions.
            self.reference_states = tuple(self.cycle.solve(0.0, 0.0, float(ff),
                float(s * ENGINE_RATED_THRUST), float(s)) for ff, s in zip(LTO_FLOW, LTO_THRUST))
        return self.reference_states

    def evaluate(self, fuel_flow, thrust, altitude, temperature, pressure, mach, humidity):
        ff, thrust = np.asarray(fuel_flow, dtype=float), np.asarray(thrust, dtype=float)
        if (ff.ndim != 1 or not len(ff) or ff.shape != thrust.shape or not np.isfinite(thrust).all()
                or np.any(thrust <= 0.0)):
            raise ValueError('Expected matching one-dimensional per-engine cruise fuel flow and thrust.')
        corrected, setting = operating_point(ff, temperature, pressure, mach)
        lto = self.lto_reference()
        # Interpolate cycle points along the constant-altitude, constant-Mach cruise.
        idx = np.unique(np.rint(np.linspace(0, len(ff)-1, min(CYCLE_POINTS, len(ff)))).astype(int))
        states = tuple(self.cycle.solve(float(altitude), float(mach), float(ff[i]),
                                       float(thrust[i]), float(setting[i])) for i in idx)
        x = np.arange(len(ff))
        t3 = np.interp(x, idx, [state.t3_k for state in states])
        p3 = np.interp(x, idx, [state.p3_pa for state in states])
        ei, pref = P3T3_reference(t3, p3, [state.t3_k for state in lto], [state.p3_pa for state in lto])
        self.last_result = NOxEvaluation(humidity, corrected, idx, lto, states, p3, ei, pref)
        return self.last_result


def write_cycle_diagnostics(path, evaluation):
    rows = []
    for i, state in enumerate(evaluation.reference_states):
        rows.append({'case': 'LTO', 'segment': i, **vars(state),
                     'thrust_error_pct': state.thrust_error_pct,
                     'thrust_fit_status': 'matched' if abs(state.thrust_error_pct) < 0.25 else 'approximate',
                     'nox_ei_g_kg': LTO_NOX[i]})
    ei = evaluation.emission_index()
    for i, state in zip(evaluation.sample_indices, evaluation.cruise_states):
        rows.append({'case': 'cruise', 'segment': i, **vars(state),
                     'thrust_error_pct': state.thrust_error_pct,
                     'thrust_fit_status': 'matched' if abs(state.thrust_error_pct) < 0.25 else 'approximate',
                     'nox_ei_g_kg': ei[i]})
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
