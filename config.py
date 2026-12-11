import numpy as np


# Mission parameters
DAYS = 365
FLIGHTS = 2 * DAYS
EARTH_RADIUS = 6371000.0    # m
LHR_LOCATION = ( -(27/60+41/3600) , (51+28/60+39/3600) )    # LHR: 51 deg 28' 39"N, 000 deg 27' 41"W
BOS_LOCATION = ( -(71+23/3600) , (42+21/60+47/3600) )   # BOS: 42 deg 21' 47"N, 071 deg 00' 23"W
CRUISE_ALTITUDE = 11000.0    # m
MACH = 0.78
LIFT_DRAG_RATIO = 20.0
OVERALL_EFFICIENCY = 0.30
FUEL_LHV = 43.2e6    # J/kg
CRUISE_HUMIDITY = 0.0    # kg/kg Dry-air approximation
SEATS = 206
LOAD_FACTOR = 0.80
MASS_PASSENGER = 100.0    # kg per passenger
MAX_TAKEOFF_MASS = 97000.0    # kg
MAX_FUEL_MASS = 26300.0    # kg
ENGINE = 2


# PW1130G-JM
# EEDB points are ordered idle, approach, climb-out, takeoff.
LTO_FLOW = np.array([0.099 , 0.279 , 0.839 , 1.023])    # kg/s
LTO_NOX = np.array([5.74 , 10.79 , 22.01 , 28.88])    # g/kg
LTO_NVPM_NUMBER = np.array([3.25e14 , 4.07e13 , 4.01e14 , 3.12e14])    # number/kg
LTO_NVPM_MASS = np.array([2.7 , 0.4 , 31.4 , 37.7])    # mg/kg
INSTALLATION_FACTORS = np.array([1.100 , 1.020 , 1.013 , 1.010])


# Emissions and Climate Impact Parameters
CO2_FUEL = 3.16    # kg CO2/kg fuel
FUEL_SULPHUR = 600e-6   # kg sulphur/kg fuel , conventional-fuel assumption.
NOX_GWP100 = 34.7    # kg CO2e/kg NOx (NO2 mass basis)
GC_REFERENCE_NOX = 28.1e6    # kg/year
CONTRAIL_ERF_RF = 0.42
CO2_AGWP100 = 8.8e-14    # W yr/(m^2 kg)
SECONDS_PER_YEAR = 365.25 * 24 * 3600
CONTRAIL_CO2E_FACTOR = CONTRAIL_ERF_RF / (CO2_AGWP100 * 4 * np.pi * EARTH_RADIUS**2 * SECONDS_PER_YEAR)    # kg CO2e/J


# Parameters for Impacts on Human Health
ADULT_SHARE = 0.65    # Fraction of population aged 30+
PM_BASE_MORTALITY = 0.007     # Annual all-cause mortality rate
OZONE_BASE_MORTALITY = 490e-6    # Annual respiratory mortality rate
PM_LOG_RISK = np.log(1.01)    # Per ug/m^3
OZONE_LOG_RISK = np.log(1.14)/10.0    # Per ppbv


# Parameters for Economic Cost Calculation (2024 USD)
GDP_PC_2006 = np.mean([54927, 54945, 54886, 55216])
GDP_PC_2024 = np.mean([68182, 68623, 69019, 69330])
GDP_DEFLATOR_2006 = 84.071
GDP_DEFLATOR_2020 = 105.377
GDP_DEFLATOR_2024 = 125.587
VSL_2024 = 7.4e6 * (GDP_PC_2024 / GDP_PC_2006)**0.7 * (GDP_DEFLATOR_2024 / GDP_DEFLATOR_2006)  # Value of a Statistical Life
JET_A_PRICE_2024 = 2.338 / (3.785411784 * 0.80)    # USD/kg, jet fuel price
SOCIAL_COST_OF_CARBON = 190.0 * GDP_DEFLATOR_2024 / GDP_DEFLATOR_2020    # USD/tCO2, social cost of carbon


# SAF Parameters
SAF_NOX_FACTOR = 0.95    # 5% reduction in NOx emissions
SAF_PARTICLE_FACTOR = 0.50    # 50% reduction in particle emissions
SAF_PRICE_FACTOR = 2.0
SAF_CONTRAIL_REDUCTION = 0.44    # Magnitude scaling motivated by Teoh et al. (2022), DOI 10.1021/acs.est.2c05781
SAF_CONTRAIL_TESTS = (0.0, 0.26, SAF_CONTRAIL_REDUCTION)    # No change; Markl et al. (2024); central case.


# Aircraft and engine identification
AIRCRAFT_TYPE = "A21N"
ENGINE_UID = "01P22PW165"


# pyCycle-based P3-T3 NOx model (Tutorial 1 PW1130G-JM data card)
ENGINE_OPR = 38.1    # Overall pressure ratio at rated takeoff thrust
LTO_THRUST = np.array([0.07, 0.30, 0.85, 1.00])
COMPRESSOR_EFFICIENCY = 0.90    # Assumed isentropic compressor efficiency
NOX_PRESSURE_EXPONENT = 0.40    # P3-T3 cruise correlation (CAEP)
NOX_PRESSURE_TESTS = (0.30, NOX_PRESSURE_EXPONENT, 0.60)

# Reduced pyCycle turbofan: BPR and rated thrust from Tutorial 1, slide 21.
ENGINE_BPR = 11.6
ENGINE_RATED_THRUST = 147300.0    # N per engine (course data card)
# Generic component assumptions: not manufacturer measurements.
FAN_PR_TAKEOFF = 1.48
FAN_EFFICIENCY = 0.92
TURBINE_EFFICIENCY = 0.92
INLET_RECOVERY = 0.995
COMBUSTOR_PRESSURE_LOSS = 0.05
SHAFT_LOSS = 0.01
NOZZLE_CV = 0.99
CYCLE_THRUST_TOLERANCE = 0.25    # maximum accepted relative mismatch; always reported
CYCLE_POINTS = 9    # solve representative points, interpolate the smooth cruise profile
