# QAEI Coursework — A321neo LHR–BOS

Annual cruise environmental impacts for one daily round trip (730 flights per year), comparing conventional Jet A (BAU) and SAF.

## Installation and execution

Python 3.12; install the pinned dependencies in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python3 main.py path/to/data
```

The data directory must contain `Emissions/`, `GC_Output/` and `QAEI_Contrails/`. For the included data, use `python main.py .`. The local Natural Earth coastline files are used for Cartopy maps.

## Methods

| Set | Basic | Advanced |
| --- | --- | --- |
| 1. Emissions | Breguet, BFFM2 | Poll–Schumann, pyCycle/P3–T3, MEEM2 |
| 2. Composition | Scaled GEOS-Chem response | Same |
| 3. Contrails | Supplied daily contrail energy forcing | Same |
| 4. Impact | GWP100, mortality, SCC and VSL | Same |

Aircraft and engine data follow Tutorial 1, including the PW1130G-JM (ICAO UID 01P22PW165). The basic and advanced missions use constant cruise Mach and altitude. Poll–Schumann iterates fuel burn with fixed final mass; MEEM2 predicts nvPM mass and number.

The reduced-order pyCycle turbofan uses design-mode components, an equivalent power shaft and Jet-A tabular thermodynamics. BPR = 11.6; takeoff OPR = 38.1; rated thrust = 147.3 kN. Component efficiencies and pressure losses are generic assumptions in `config.py`, not manufacturer-calibrated off-design maps. The compressor operating schedule uses corrected fuel flow as a load proxy: OPR = 1 + (38.1 − 1)s^k and FPR = 1 + (1.48 − 1)s^k, with k = 1. At each of four ICAO LTO and nine representative cruise points, pyCycle closes shaft power balance and varies FAR to match per-engine thrust. Cruise P3 and T3 are interpolated across the segments. NOx EI is calculated as EI_ref(T3) × (P3/P3_ref(T3))^n × exp[−19(q−0.00634)], with n = 0.4; EI is on an NO2 mass basis. ICAO EI is interpolated linearly and reference pressure logarithmically at the same T3. LTO agreement is an internal consistency check, not independent cruise validation. The 0.25% thrust target and 25% rejection threshold are numerical criteria, not physical validation. The worker uses general linear interpolation and the scalar conversion in pyCycle issue #116.

The atmospheric response is scaled relative to 28.1 Gg NOx/year using the supplied baseline and ATLANTIC fields. Annual mean surface ozone is used as a proxy for MDA8. The supplied response does not resolve independent sulphur and nvPM air-quality effects. SAF reduces NOx by 5%, nvPM by 50%, eliminates fuel sulphur and doubles fuel price. Combustion CO2 and fuel burn are unchanged; lifecycle CO2 is not included. Daily contrail EF is multiplied by 0.56 for SAF; this is a uniform attenuation of signed EF, not a new contrail simulation. Costs are in 2024 USD using the course VSL and SCC approach, with a common US-derived VSL and SCC incorporating future discounting.

## Outputs

Both `Results_Basic/` and `Results_Advanced/` contain BAU `numerical.dat`, `Fuelburn.png`, `Ozone.png`, `PM.png` and `SAF/numerical.dat`. The advanced directory also contains:

- `engine_cycle.csv`: LTO and cruise cycle states and thrust/shaft/fuel residuals.
- `nox_sensitivity.csv`: pressure exponents 0.3, 0.4 and 0.6, using the same cycle states. This is a one-at-a-time sensitivity, not a confidence interval; other engine parameter uncertainties are not quantified.
- `contrail_sensitivity.csv`: SAF EF magnitude reductions of 0%, 26% and 44%.

The included outputs were regenerated on 11 December 2026 from the current source with the pinned Python 3.12 environment (maximum recorded thrust mismatch 0.173%). Optional tests: `python -m unittest tests.test_models -v`.