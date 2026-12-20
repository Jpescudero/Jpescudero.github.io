/**
 * International Standard Atmosphere (ICAO / ISO 2533) + Compressible Pitot-Static
 * Airspeed (CAS <-> TAS via Static Pressure & OAT) + Sutherland Viscosity.
 *
 * Powers the Real Aircraft & ISA Atmosphere mini-simulator card:
 *  - Given flight altitude h -> computes standard ISA temperature T_ISA(h) & static pressure P(h).
 *  - Allows direct selection of ambient temperature OAT at altitude h (and computes deltaISA).
 *  - Supports two coupled airspeed input modes:
 *      * 'tas'  : user sets True Airspeed U_inf [m/s] directly -> computes Mach, q_c, CAS [m/s & kt]
 *      * 'cas'  : user sets Indicated/Calibrated Airspeed V_CAS [m/s] (Pitot impact pressure q_c) ->
 *                 computes Mach & True Airspeed U_inf [m/s] from the static pressure P(h) and OAT!
 *  - Computes density rho, speed of sound a, dynamic pressure q, total pressure p_t,
 *    Sutherland dynamic/kinematic viscosity mu & nu, air Prandtl number, recovery temperature T_aw,
 *    and chord-based Reynolds number Re_L = U_inf * L / nu.
 */

export type AirspeedInputMode = 'tas' | 'cas';

export interface FlightConditionInput {
  /** Geopotential flight altitude in meters [0 .. 14000] */
  altitudeM: number;
  /** Ambient Outside Air Temperature (OAT) in °C [-75 .. +45] */
  oatC: number;
  /** Whether the user is driving True Airspeed (TAS) or Calibrated/Pitot Airspeed (CAS) */
  speedMode: AirspeedInputMode;
  /** True Airspeed U_inf in m/s (used when speedMode === 'tas') */
  tasMs: number;
  /** Indicated / Calibrated Airspeed V_CAS in m/s (used when speedMode === 'cas') */
  casMs: number;
  /** Wing chord / plate length L in meters [0.2 .. 6.0] */
  chordLengthM: number;
}

export interface FlightAtmosphereState {
  altitudeM: number;
  altitudeFt: number;
  flightLevel: string;
  speedMode: AirspeedInputMode;
  /** True Airspeed U_inf [m/s] used in the aerodynamic boundary-layer solver */
  airspeedMs: number;
  airspeedKt: number;
  /** Calibrated Airspeed V_CAS [m/s] & [kt] (Pitot-static pressure-based speed) */
  casMs: number;
  casKt: number;
  /** Equivalent Airspeed V_EAS [m/s] = TAS * sqrt(rho / rho_0) */
  easMs: number;
  /** ISA Standard temperature at altitude h [°C] */
  isaTempC: number;
  /** ISA temperature deviation OAT - T_ISA(h) [°C] */
  isaDevC: number;
  /** Selected Outside Air Temperature [°C] & [K] */
  oatC: number;
  oatK: number;
  /** Static pressure P(h) [Pa], [hPa], and ratio P/P0 */
  pressurePa: number;
  pressureHpa: number;
  pressureRatio: number;
  /** Dynamic pressure q = 0.5 * rho * U^2 [Pa] & [kPa] */
  dynamicPressurePa: number;
  dynamicPressureKpa: number;
  /** Compressible Pitot impact pressure q_c = p_t - p [Pa] & [kPa] */
  impactPressurePa: number;
  impactPressureKpa: number;
  /** Total (stagnation) pressure p_t = p + q_c [hPa] */
  totalPressureHpa: number;
  /** Air density rho [kg/m^3] and relative density sigma = rho / rho_0 */
  densityKgM3: number;
  densityRatio: number;
  /** Sutherland dynamic & kinematic viscosity */
  muPaS: number;
  nuM2S: number;
  /** Local speed of sound a = sqrt(gamma * R * T) [m/s] */
  speedOfSoundMs: number;
  /** Mach number M = U_inf / a */
  mach: number;
  /** Dry-air Prandtl number Pr(T) */
  prandtlAir: number;
  /** Adiabatic recovery temperature T_aw [°C] (laminar/turbulent blend) */
  recoveryTempC: number;
  /** Chord / surface length L [m] */
  chordLengthM: number;
  /** Chord-based Reynolds number Re_L = U_inf * L / nu */
  reynoldsL: number;
}

// Physical constants (ICAO Standard Atmosphere)
export const T0_K = 288.15;          // Sea-level standard temperature (15.0 °C)
export const P0_PA = 101325.0;       // Sea-level standard pressure (1013.25 hPa)
export const RHO0 = 1.225;           // Sea-level standard density [kg/m^3]
export const G0 = 9.80665;           // Standard gravity [m/s^2]
export const R_AIR = 287.05287;      // Specific gas constant for dry air [J/(kg·K)]
export const GAMMA = 1.4;            // Heat capacity ratio for dry air
export const A0_MS = Math.sqrt(GAMMA * R_AIR * T0_K); // 340.294 m/s
const LAPSE = 0.0065;                // Tropospheric lapse rate [K/m]
const H_TROP = 11000.0;              // Tropopause altitude [m]
const T_TROP_K = T0_K - LAPSE * H_TROP; // 216.65 K (-56.5 °C)
const P_TROP_PA = P0_PA * Math.pow(T_TROP_K / T0_K, G0 / (R_AIR * LAPSE)); // ~22632.1 Pa

// Sutherland's law constants for dry air
const MU_REF = 1.716e-5;             // Pa·s at T_ref
const T_REF_K = 273.15;              // K
const S_SUTH = 110.4;                // K

/** Compute standard ISA temperature (°C) and static pressure (Pa) at altitude h [m]. */
export function getISAStandardAtAltitude(altitudeM: number): { isaTempC: number; isaTempK: number; pressurePa: number } {
  const h = Math.max(0, Math.min(18000, altitudeM));
  let isaTempK: number;
  let pressurePa: number;

  if (h <= H_TROP) {
    isaTempK = T0_K - LAPSE * h;
    pressurePa = P0_PA * Math.pow(isaTempK / T0_K, G0 / (R_AIR * LAPSE));
  } else {
    isaTempK = T_TROP_K;
    pressurePa = P_TROP_PA * Math.exp((-G0 * (h - H_TROP)) / (R_AIR * T_TROP_K));
  }

  return {
    isaTempC: isaTempK - 273.15,
    isaTempK,
    pressurePa,
  };
}

/**
 * Exact compressible ICAO Pitot-static conversion:
 * Given Calibrated Airspeed V_CAS [m/s], static pressure P [Pa], and OAT [K],
 * computes Pitot impact pressure q_c [Pa], Mach number M, and True Airspeed V_TAS [m/s].
 */
export function casToTasFromPressure(
  casMs: number,
  pressurePa: number,
  oatK: number
): { tasMs: number; mach: number; impactPressurePa: number; speedOfSoundMs: number } {
  const vc = Math.max(5, Math.min(260, casMs));
  const speedOfSoundMs = Math.sqrt(GAMMA * R_AIR * oatK);

  // Impact pressure measured by Pitot tube at sea-level calibration:
  // q_c = P0 * [ (1 + 0.2 * (Vc / a0)^2)^(7/2) - 1 ]
  const term0 = 1 + ((GAMMA - 1) / 2) * Math.pow(vc / A0_MS, 2);
  const impactPressurePa = P0_PA * (Math.pow(term0, GAMMA / (GAMMA - 1)) - 1);

  // Invert at flight static pressure P(h) to obtain Mach:
  // M = sqrt( 5 * [ (q_c / P(h) + 1)^(2/7) - 1 ] )
  const ratio = Math.max(0, impactPressurePa / pressurePa);
  const machRaw = Math.sqrt((2 / (GAMMA - 1)) * (Math.pow(ratio + 1, (GAMMA - 1) / GAMMA) - 1));
  const mach = Math.min(0.95, machRaw); // Keep subsonic domain
  const tasMs = mach * speedOfSoundMs;

  return { tasMs, mach, impactPressurePa, speedOfSoundMs };
}

/**
 * Inverse compressible ICAO Pitot-static conversion:
 * Given True Airspeed V_TAS [m/s], static pressure P [Pa], and OAT [K],
 * computes Mach, Pitot impact pressure q_c [Pa], and Calibrated Airspeed V_CAS [m/s].
 */
export function tasToCasFromPressure(
  tasMs: number,
  pressurePa: number,
  oatK: number
): { casMs: number; mach: number; impactPressurePa: number; speedOfSoundMs: number } {
  const u = Math.max(5, Math.min(320, tasMs));
  const speedOfSoundMs = Math.sqrt(GAMMA * R_AIR * oatK);
  const mach = u / speedOfSoundMs;

  const impactPressurePa =
    pressurePa * (Math.pow(1 + ((GAMMA - 1) / 2) * mach * mach, GAMMA / (GAMMA - 1)) - 1);

  const termSea = Math.pow(impactPressurePa / P0_PA + 1, (GAMMA - 1) / GAMMA) - 1;
  const casMs = A0_MS * Math.sqrt(Math.max(0, (2 / (GAMMA - 1)) * termSea));

  return { casMs, mach, impactPressurePa, speedOfSoundMs };
}

/**
 * Computes the maximum TAS and CAS [m/s] that stay within the incompressible
 * regime (Mach <= maxMach, default 0.30) at the given altitude and OAT.
 */
export function getMaxIncompressibleSpeeds(
  altitudeM: number,
  oatC: number,
  maxMach = 0.3
): { maxTasMs: number; maxCasMs: number; speedOfSoundMs: number } {
  const { pressurePa } = getISAStandardAtAltitude(altitudeM);
  const oatK = Math.max(-75, Math.min(45, oatC)) + 273.15;
  const speedOfSoundMs = Math.sqrt(GAMMA * R_AIR * oatK);
  const maxTasMs = maxMach * speedOfSoundMs;
  const { casMs: maxCasMs } = tasToCasFromPressure(maxTasMs, pressurePa, oatK);
  return { maxTasMs, maxCasMs, speedOfSoundMs };
}

export function computeISAFlightState(input: FlightConditionInput): FlightAtmosphereState {
  const h = Math.max(0, Math.min(14000, input.altitudeM));
  const L = Math.max(0.1, Math.min(15, input.chordLengthM));

  const { isaTempC, pressurePa } = getISAStandardAtAltitude(h);

  // Direct ambient temperature OAT selected by the user (clamped to realistic atmospheric bounds)
  const oatC = Math.max(-75, Math.min(45, input.oatC));
  const oatK = oatC + 273.15;
  const isaDevC = oatC - isaTempC;

  // Ideal gas density rho = P(h) / (R * T_OAT)
  const densityKgM3 = pressurePa / (R_AIR * oatK);
  const densityRatio = densityKgM3 / RHO0;
  const pressureRatio = pressurePa / P0_PA;

  // Sutherland dynamic viscosity mu(T_OAT)
  const muPaS = MU_REF * Math.pow(oatK / T_REF_K, 1.5) * ((T_REF_K + S_SUTH) / (oatK + S_SUTH));
  const nuM2S = muPaS / densityKgM3;

  // Dry-air Prandtl number mild temperature dependence (0.728 at 215K -> 0.707 at 310K)
  const prandtlAir = Math.max(0.69, Math.min(0.75, 0.713 - 0.00022 * (oatK - 288.15)));

  // Coupled Pitot-static airspeed resolution
  let airspeedMs: number;
  let casMs: number;
  let mach: number;
  let impactPressurePa: number;
  let speedOfSoundMs: number;

  if (input.speedMode === 'cas') {
    casMs = Math.max(15, Math.min(200, input.casMs));
    const conv = casToTasFromPressure(casMs, pressurePa, oatK);
    airspeedMs = conv.tasMs;
    mach = conv.mach;
    impactPressurePa = conv.impactPressurePa;
    speedOfSoundMs = conv.speedOfSoundMs;
  } else {
    airspeedMs = Math.max(15, Math.min(280, input.tasMs));
    const conv = tasToCasFromPressure(airspeedMs, pressurePa, oatK);
    casMs = conv.casMs;
    mach = conv.mach;
    impactPressurePa = conv.impactPressurePa;
    speedOfSoundMs = conv.speedOfSoundMs;
  }

  const easMs = airspeedMs * Math.sqrt(densityRatio);
  const dynamicPressurePa = 0.5 * densityKgM3 * airspeedMs * airspeedMs;
  const totalPressureHpa = (pressurePa + impactPressurePa) / 100;

  // Chord-based Reynolds number Re_L = U_inf * L / nu
  const reynoldsL = (airspeedMs * L) / nuM2S;

  // Adiabatic recovery temperature T_aw (turbulent r = Pr^(1/3) if Re_L > 2.52e6 else laminar sqrt(Pr))
  const recoveryFactor = reynoldsL > 2.52e6 ? Math.pow(prandtlAir, 1 / 3) : Math.sqrt(prandtlAir);
  const recoveryTempK = oatK * (1 + recoveryFactor * ((GAMMA - 1) / 2) * mach * mach);
  const recoveryTempC = recoveryTempK - 273.15;

  const altitudeFt = h * 3.28084;
  const flNum = Math.round(altitudeFt / 100);
  const flightLevel = h < 150 ? 'SL' : `FL${String(flNum).padStart(3, '0')}`;

  return {
    altitudeM: h,
    altitudeFt,
    flightLevel,
    speedMode: input.speedMode,
    airspeedMs,
    airspeedKt: airspeedMs * 1.94384,
    casMs,
    casKt: casMs * 1.94384,
    easMs,
    isaTempC,
    isaDevC,
    oatC,
    oatK,
    pressurePa,
    pressureHpa: pressurePa / 100,
    pressureRatio,
    dynamicPressurePa,
    dynamicPressureKpa: dynamicPressurePa / 1000,
    impactPressurePa,
    impactPressureKpa: impactPressurePa / 1000,
    totalPressureHpa,
    densityKgM3,
    densityRatio,
    muPaS,
    nuM2S,
    speedOfSoundMs,
    mach,
    prandtlAir,
    recoveryTempC,
    chordLengthM: L,
    reynoldsL,
  };
}

/** Direct wind-tunnel condition inputs (independent of flight altitude h). */
export interface WindTunnelConditionInput {
  /** Test-section freestream velocity V [m/s] */
  velocityMs: number;
  /** Model chord length c [m] */
  chordLengthM: number;
  /** Static air temperature T [°C] */
  tempC: number;
  /** Static air pressure P [Pa] */
  pressurePa: number;
}

export interface WindTunnelFlowState {
  velocityMs: number;
  chordLengthM: number;
  tempC: number;
  tempK: number;
  pressurePa: number;
  pressureHpa: number;
  densityKgM3: number;
  muPaS: number;
  nuM2S: number;
  speedOfSoundMs: number;
  mach: number;
  dynamicPressurePa: number;
  dynamicPressureKpa: number;
  reynoldsC: number;
}

/**
 * Compute aerodynamic flow properties (rho, mu, nu, a, M, q, Re_c) directly from
 * wind-tunnel test-section velocity, chord, static temperature, and static pressure.
 * Reuses the exact ICAO gas constants and Sutherland viscosity law from this module.
 */
export function computeTunnelFlowCondition(input: WindTunnelConditionInput): WindTunnelFlowState {
  const velocityMs = Math.max(0.5, Math.min(280, input.velocityMs));
  const chordLengthM = Math.max(0.02, Math.min(10, input.chordLengthM));
  const tempC = Math.max(-75, Math.min(60, input.tempC));
  const tempK = tempC + 273.15;
  const pressurePa = Math.max(5000, Math.min(500000, input.pressurePa));

  const densityKgM3 = pressurePa / (R_AIR * tempK);
  const muPaS = MU_REF * Math.pow(tempK / T_REF_K, 1.5) * ((T_REF_K + S_SUTH) / (tempK + S_SUTH));
  const nuM2S = muPaS / densityKgM3;
  const speedOfSoundMs = Math.sqrt(GAMMA * R_AIR * tempK);
  const mach = velocityMs / speedOfSoundMs;
  const dynamicPressurePa = 0.5 * densityKgM3 * velocityMs * velocityMs;
  const reynoldsC = (velocityMs * chordLengthM) / nuM2S;

  return {
    velocityMs,
    chordLengthM,
    tempC,
    tempK,
    pressurePa,
    pressureHpa: pressurePa / 100,
    densityKgM3,
    muPaS,
    nuM2S,
    speedOfSoundMs,
    mach,
    dynamicPressurePa,
    dynamicPressureKpa: dynamicPressurePa / 1000,
    reynoldsC,
  };
}
