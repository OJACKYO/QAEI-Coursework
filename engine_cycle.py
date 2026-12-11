from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import os
import subprocess
import sys
import math


@dataclass(frozen=True)
class CycleState:
    altitude_m: float
    mach: float
    fuel_flow_kg_s: float
    thrust_target_n: float
    operating_fraction: float
    opr: float
    fan_pr: float
    air_flow_kg_s: float
    far: float
    p3_pa: float
    t3_k: float
    t4_k: float
    turbine_pr: float
    thrust_n: float
    shaft_residual_w: float
    fuel_residual_kg_s: float

    @property
    def thrust_error_pct(self):
        return 100.0 * (self.thrust_n / self.thrust_target_n - 1.0)


class CyclePointError(RuntimeError):
    pass

_MESSAGE = "QAEI_CYCLE_JSON "


class EngineCycle:
    def __init__(self, schedule=1.0):
        self.schedule = float(schedule)
        if not math.isfinite(self.schedule) or self.schedule <= 0:
            raise ValueError('Invalid pressure-ratio schedule exponent.')

    def solve(self, altitude, mach, fuel_flow, thrust, setting):
        values = list(map(float, (altitude, mach, fuel_flow, thrust, setting)))
        request = json.dumps({'command': 'solve', 'values': values}, allow_nan=False) + '\n'
        env = os.environ.copy()
        for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                     'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
            env[name] = '1'
        env['OPENMDAO_REPORTS'] = '0'
        env['PYTHONUTF8'] = '1'
        script = Path(__file__).resolve()
        # Each operating point uses a fresh solver process.
        for attempt in range(2):
            result = subprocess.run(
                [sys.executable, '-u', '-X', 'faulthandler', str(script),
                 '--cycle-worker', str(self.schedule)],
                input=request, stdout=subprocess.PIPE, encoding='utf-8',
                errors='replace', env=env, cwd=str(script.parent))
            if result.returncode != 0:
                if attempt == 0:
                    print(f'pyCycle exited with code {result.returncode}. Retrying.', flush=True)
                    continue
                raise CyclePointError(f'pyCycle exited with code {result.returncode} at {values}.')
            for line in result.stdout.splitlines():
                if not line.startswith(_MESSAGE):
                    continue
                response = json.loads(line[len(_MESSAGE):])
                if response['status'] == 'ready':
                    continue
                if response['status'] == 'ok':
                    return CycleState(**response['state'])
                if response.get('error_type') == 'ValueError':
                    raise ValueError(response['message'])
                raise CyclePointError(response['message'])
            raise CyclePointError('pyCycle returned no result.')

    def close(self):
        pass


def patch_thermo_add():
    """Apply the scalar conversion from pyCycle issue #116."""
    import inspect
    import re
    import textwrap
    from pycycle.thermo.tabular import thermo_add

    method = thermo_add.ThermoAdd.compute
    source = textwrap.dedent(inspect.getsource(method))
    line = r"(?m)^(\s*W_other_out\[self\.idx_compo\]\s*\+=\s*W_other_mix)([ \t]*)$"
    fixed, count = re.subn(line, r"\1.item()\2", source)
    if count == 1:
        namespace = {}
        exec(compile(fixed, inspect.getsourcefile(method) or 'thermo_add.py', 'exec'),
             vars(thermo_add), namespace)
        thermo_add.ThermoAdd.compute = namespace['compute']
    elif count != 0 or 'W_other_mix.item()' not in source:
        raise RuntimeError('Unsupported ThermoAdd implementation.')


def _worker(schedule):
    from contextlib import redirect_stdout
    import warnings
    import numpy as np
    import openmdao.api as om
    from scipy.optimize import brentq
    from openmdao.components.interp_util.interp import InterpND

    # Use general linear interpolation for tabular thermodynamics.
    original_init = InterpND.__init__
    def stable_init(self, method='slinear', *args, **kwargs):
        if method == '3D-slinear':
            method = 'slinear'
        original_init(self, method, *args, **kwargs)
    InterpND.__init__ = stable_init

    original_interpolate = InterpND.interpolate
    def checked_interpolate(self, x, *args, **kwargs):
        if not np.isfinite(x).all():
            raise om.AnalysisError('Non-finite coordinate in thermodynamic table interpolation.')
        return original_interpolate(self, x, *args, **kwargs)
    InterpND.interpolate = checked_interpolate

    import pycycle.api as pyc
    patch_thermo_add()
    from config import (ENGINE_OPR, ENGINE_BPR, FAN_PR_TAKEOFF,
                        COMPRESSOR_EFFICIENCY, FAN_EFFICIENCY, TURBINE_EFFICIENCY,
                        INLET_RECOVERY, COMBUSTOR_PRESSURE_LOSS, SHAFT_LOSS,
                        NOZZLE_CV, CYCLE_THRUST_TOLERANCE)

    class TurbofanCycle(pyc.Cycle):
        # Aggregate fan, core compressor and turbine; an equivalent power shaft
        # represents the geared/two-spool engine, not its actual spool speeds.
        def setup(self):
            self.options['thermo_method'] = 'TABULAR'
            self.options['thermo_data'] = pyc.AIR_JETA_TAB_SPEC
            self.add_subsystem('fc', pyc.FlightConditions())
            self.add_subsystem('inlet', pyc.Inlet())
            self.add_subsystem('fan', pyc.Compressor(map_data=pyc.FanMap, map_extrap=True),
                               promotes_inputs=['Nmech'])
            self.add_subsystem('splitter', pyc.Splitter())
            self.add_subsystem('comp', pyc.Compressor(map_data=pyc.HPCMap, map_extrap=True),
                               promotes_inputs=['Nmech'])
            self.add_subsystem('burner', pyc.Combustor(fuel_type='FAR'))
            self.add_subsystem('turb', pyc.Turbine(map_data=pyc.LPTMap, map_extrap=True),
                               promotes_inputs=['Nmech'])
            self.add_subsystem('core_nozzle', pyc.Nozzle(nozzType='CV', lossCoef='Cv'))
            self.add_subsystem('bypass_nozzle', pyc.Nozzle(nozzType='CV', lossCoef='Cv'))
            self.add_subsystem('shaft', pyc.Shaft(num_ports=3), promotes_inputs=['Nmech'])
            self.add_subsystem('perf', pyc.Performance(num_nozzles=2, num_burners=1))
            self.set_input_defaults('Nmech', val=10000., units='rpm')

            self.pyc_connect_flow('fc.Fl_O', 'inlet.Fl_I')
            self.pyc_connect_flow('inlet.Fl_O', 'fan.Fl_I')
            self.pyc_connect_flow('fan.Fl_O', 'splitter.Fl_I')
            self.pyc_connect_flow('splitter.Fl_O1', 'comp.Fl_I')
            self.pyc_connect_flow('comp.Fl_O', 'burner.Fl_I')
            self.pyc_connect_flow('burner.Fl_O', 'turb.Fl_I')
            self.pyc_connect_flow('turb.Fl_O', 'core_nozzle.Fl_I')
            self.pyc_connect_flow('splitter.Fl_O2', 'bypass_nozzle.Fl_I')
            self.connect('fc.Fl_O:stat:P', 'core_nozzle.Ps_exhaust')
            self.connect('fc.Fl_O:stat:P', 'bypass_nozzle.Ps_exhaust')
            self.connect('fan.trq', 'shaft.trq_0')
            self.connect('comp.trq', 'shaft.trq_1')
            self.connect('turb.trq', 'shaft.trq_2')
            self.connect('inlet.Fl_O:tot:P', 'perf.Pt2')
            self.connect('comp.Fl_O:tot:P', 'perf.Pt3')
            self.connect('burner.Wfuel', 'perf.Wfuel_0')
            self.connect('inlet.F_ram', 'perf.ram_drag')
            self.connect('core_nozzle.Fg', 'perf.Fg_0')
            self.connect('bypass_nozzle.Fg', 'perf.Fg_1')

            # Solve the turbine expansion ratio so the net shaft work is zero.
            balance = self.add_subsystem('balance', om.BalanceComp())
            balance.add_balance('turb_PR', val=8.0, lower=1.001, upper=60.0,
                                eq_units='hp', rhs_val=0.0)
            self.connect('balance.turb_PR', 'turb.PR')
            self.connect('shaft.pwr_net', 'balance.lhs:turb_PR')
            solver = self.nonlinear_solver = om.NewtonSolver(solve_subsystems=True)
            solver.options['atol'] = 1e-7
            solver.options['rtol'] = 1e-8
            solver.options['maxiter'] = 40
            solver.options['max_sub_solves'] = 100
            solver.options['err_on_non_converge'] = True
            solver.options['reraise_child_analysiserror'] = False
            solver.linesearch = om.BoundsEnforceLS()
            self.linear_solver = om.DirectSolver()
            self.set_order(['balance', 'fc', 'inlet', 'fan', 'splitter', 'comp', 'burner',
                            'turb', 'core_nozzle', 'bypass_nozzle', 'shaft', 'perf'])
            super().setup()


    class LocalEngineCycle:
        def __init__(self, schedule=1.0):
            self.schedule = float(schedule)
            if not np.isfinite(schedule) or schedule <= 0.0:
                raise ValueError('Invalid pressure-ratio schedule exponent.')
            self._setup_problem()

        def _setup_problem(self):
            self.problem = om.Problem(model=TurbofanCycle(design=True), reports=False)
            self.problem.setup(check=False)
            self.problem.set_solver_print(level=-1)
            p = self.problem
            p.set_val('Nmech', 10000.0, units='rpm')
            for name, value in {'inlet.MN': 0.5, 'fan.MN': 0.4, 'splitter.MN1': 0.3,
                                'splitter.MN2': 0.4, 'comp.MN': 0.25, 'burner.MN': 0.15,
                                'turb.MN': 0.35, 'splitter.BPR': ENGINE_BPR,
                                'inlet.ram_recovery': INLET_RECOVERY, 'fan.eff': FAN_EFFICIENCY,
                                'comp.eff': COMPRESSOR_EFFICIENCY, 'burner.dPqP': COMBUSTOR_PRESSURE_LOSS,
                                'turb.eff': TURBINE_EFFICIENCY, 'shaft.fracLoss': SHAFT_LOSS,
                                'core_nozzle.Cv': NOZZLE_CV, 'bypass_nozzle.Cv': NOZZLE_CV}.items():
                p.set_val(name, value)

        def close(self):
            self.problem.cleanup()

        def value(self, name, units=None):
            return float(np.asarray(self.problem.get_val(name, units=units)).item())

        def _run_point(self, altitude, mach, fuel_flow, thrust, setting, far):
            p = self.problem
            # Prescribed OPR and fan-pressure-ratio schedules are shared by LTO and cruise.
            opr = 1.0 + (ENGINE_OPR - 1.0) * setting**self.schedule
            fan_pr = 1.0 + (FAN_PR_TAKEOFF - 1.0) * setting**self.schedule
            # Fuel flow fixes core airflow for any trial fuel/air ratio.
            air_flow = fuel_flow * (1.0 + ENGINE_BPR) / far
            mn = max(mach, 1e-6)    # numerically nonzero Mach for static LTO
            p.set_val('fc.alt', altitude, units='m')
            p.set_val('fc.MN', mn)
            p.set_val('fc.dTs', 0.0)
            p.set_val('fc.W', air_flow, units='kg/s')
            p.set_val('fan.PR', fan_pr)
            p.set_val('comp.PR', opr / fan_pr)
            p.set_val('burner.Fl_I:FAR', far)

            # Ideal-gas starting values only, not used as final cycle or NOx results.
            ta = 288.15 - 0.0065 * altitude
            pa = 101325.0 * (ta / 288.15)**(9.80665 / (287.05287 * 0.0065))
            t2 = ta * (1.0 + 0.2 * mn**2)
            p2 = pa * (1.0 + 0.2 * mn**2)**3.5
            t13 = t2 * (1.0 + (fan_pr**(2/7) - 1.0) / FAN_EFFICIENCY)
            t3 = t13 * (1.0 + ((opr / fan_pr)**(2/7) - 1.0) / COMPRESSOR_EFFICIENCY)
            t4 = t3 + far * 43.2e6 / (1150.0 * (1.0 + far))
            dt = 1005.0 * (t3 - t13 + (1 + ENGINE_BPR) * (t13 - t2)) / (1150.0 * (1+far) * (1-SHAFT_LOSS))
            ratio = max(0.28, 1.0 - dt / (TURBINE_EFFICIENCY * t4))**(-1.33/0.33)
            # Start with enough turbine exit pressure for a physically expanding nozzle.
            limit = max(1.01, 0.95 * p2 * INLET_RECOVERY * opr * (1-COMBUSTOR_PRESSURE_LOSS) / pa)
            p.set_val('balance.turb_PR', max(1.01, min(ratio, limit, 55.0)))
            p.set_val('fc.balance.Pt', p2, units='Pa')
            p.set_val('fc.balance.Tt', t2, units='K')
            p.run_model()

            result = CycleState(altitude, mach, fuel_flow, thrust, setting, opr, fan_pr, air_flow, far,
                                self.value('comp.Fl_O:tot:P', 'Pa'),
                                self.value('comp.Fl_O:tot:T', 'K'),
                                self.value('burner.Fl_O:tot:T', 'K'),
                                self.value('turb.PR'), self.value('perf.Fn', 'N'),
                                self.value('shaft.pwr_net', 'W'),
                                self.value('burner.Wfuel', 'kg/s') - fuel_flow)
            if (not np.isfinite(list(vars(result).values())).all() or result.p3_pa <= 0.0
                    or result.t4_k <= result.t3_k or result.t4_k > 2300.0 or result.thrust_n <= 0.0
                    or abs(result.shaft_residual_w) > 50.0
                    or abs(result.fuel_residual_kg_s) > 1e-6
                    or self.value('turb.Fl_O:tot:P', 'Pa') <= self.value('fc.Fl_O:stat:P', 'Pa')):
                raise CyclePointError('Cycle is not physically balanced at the trial FAR.')
            return result

        def solve(self, altitude, mach, fuel_flow, thrust, setting):
            # Match thrust by varying the fuel-air ratio.
            if not (fuel_flow > 0.0 and thrust > 0.0 and 0.0 < setting <= 1.0):
                raise ValueError('Invalid engine operating point.')
            trials = {}

            def evaluate(far):
                far = float(far)
                if far not in trials:
                    try:
                        trials[far] = self._run_point(altitude, mach, fuel_flow, thrust, setting, far)
                    except (om.AnalysisError, CyclePointError, ValueError):
                        trials[far] = None
                        # Reinitialise after a failed nonlinear trial.
                        self.problem.cleanup()
                        self._setup_problem()
                return trials[far]

            # Sample around a generic fuel/air ratio schedule, with wider trial
            # points to locate a physically feasible thrust match.
            seed = 0.011 + 0.016 * setting
            candidates = np.unique(np.clip(seed * np.array([0.85, 1.0, 1.20, 1.40, 0.70]), 0.006, 0.040))
            for far in candidates[np.argsort(abs(candidates-seed))]:
                state = evaluate(far)
                if state is not None and abs(state.thrust_error_pct) < 0.25:
                    return state
            valid = sorted((far, state) for far, state in trials.items() if state is not None)
            for (lo, a), (hi, b) in zip(valid[:-1], valid[1:]):
                if a.thrust_error_pct * b.thrust_error_pct < 0:
                    def residual(far):
                        state = evaluate(far)
                        if state is None:
                            raise CyclePointError('Invalid cycle inside the thrust bracket.')
                        return state.thrust_error_pct
                    try:
                        far = brentq(residual, lo, hi, xtol=2e-6, maxiter=20)
                        state = evaluate(far)
                        if state is not None and abs(state.thrust_error_pct) < 0.25:
                            return state
                    except (CyclePointError, ValueError, RuntimeError):
                        pass
            valid = [state for state in trials.values() if state is not None]
            if not valid:
                raise CyclePointError(f'No balanced cycle at {fuel_flow:.4f} kg/s and {thrust:.0f} N.')
            best = min(valid, key=lambda x: abs(x.thrust_error_pct))
            if abs(best.thrust_error_pct) > CYCLE_THRUST_TOLERANCE * 100.0:
                raise CyclePointError(f'pyCycle thrust mismatch {best.thrust_error_pct:.1f}% exceeds '
                                      f'{CYCLE_THRUST_TOLERANCE*100:.0f}% at {fuel_flow:.4f} kg/s.')
            warnings.warn(f'Approximate pyCycle thrust fit: {best.thrust_error_pct:+.2f}% at '
                          f'{fuel_flow:.4f} kg/s.', RuntimeWarning)
            return best

    output = sys.stdout
    def send(message):
        output.write(_MESSAGE + json.dumps(message, allow_nan=False) + '\n')
        output.flush()

    model = None
    try:
        with redirect_stdout(sys.stderr):
            model = LocalEngineCycle(schedule)
        send({'status': 'ready'})
        for line in sys.stdin:
            try:
                request = json.loads(line)
                with redirect_stdout(sys.stderr):
                    state = model.solve(*request['values'])
                send({'status': 'ok', 'state': vars(state)})
            except Exception as exc:
                send({'status': 'error', 'error_type': type(exc).__name__, 'message': str(exc)})
    finally:
        if model is not None:
            with redirect_stdout(sys.stderr):
                model.close()


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--cycle-worker':
        raise SystemExit('Run main.py rather than engine_cycle.py directly.')
    _worker(float(sys.argv[2]))
