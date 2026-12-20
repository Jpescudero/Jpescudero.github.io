/**
 * International Standard Atmosphere (ICAO / ISO 2533) + Sutherland viscosity
 * for real-aircraft flat-plate boundary-layer estimation.
 *
 * Computes static pressure p(h), ISA OAT + deltaISA, air density rho,
 * dynamic viscosity mu (Sutherland), kinematic viscosity nu, air Prandtl number,
 * speed of sound a, Mach number M, and plate Reynolds number Re_L = U * L / nu.
 */

export interface FlightConditionInput {
  /** Geometric / geopotential altitude in meters [0 .. 14000] */
  altitudeM: number;
  /** True Airspeed (TAS) in m/s [10 .. 280] */
  airspeedMs: number;
  /** ISA temperature deviation deltaISA in °C (K) [-25 .. +30] */
  isaDevC: number;
  /** Surface / chord length L in meters [0.2 .. 8.0] */
  chordLengthM: number;
}

export interface FlightAtmosphereState {
  altitudeM: number;
  altitudeFt: number;
  flightLevel: string;
  airspeedMs: number;
  airspeedKt: number;
  isaTempC: number;
  oatC: number;
  oatK: number;
  pressurePa: number;
  pressureHpa: number;
  densityKgM3: number;
  muPaS: number;
  nuM2S: number;
  speedOfSoundMs: number;
  mach: number;
  prandtlAir: number;
  chordLengthM: number;
  reynoldsL: number;
}

// Physical constants (ICAO Standard Atmosphere)
const T0_K = 288.15;          // Sea-level standard temperature (15.0 °C)
const P0_PA = 101325.0;       // Sea-level standard pressure (1013.25 hPa)
const G0 = 9.80665;           // Standard gravity [m/s^2]
const R_AIR = 287.05287;      // Specific gas constant for dry air [J/(kg·K)]
const GAMMA = 1.4;            // Heat capacity ratio for dry air
const LAPSE = 0.0065;         // Tropospheric temperature lapse rate [K/m]
const H_TROP = 11000.0;       // Tropopause altitude [m]
const T_TROP_K = T0_K - LAPSE * H_TROP; // 216.65 K (-56.5 °C)
const P_TROP_PA = P0_PA * Math.pow(T_TROP_K / T0_K, G0 / (R_AIR * LAPSE)); // ~22632.1 Pa

// Sutherland's law constants for dry air
const MU_REF = 1.716e-5;      // Pa·s at T_ref
const T_REF_K = 273.15;       // K
const S_SUTH = 110.4;         // K

export function computeISAFlightState(input: FlightConditionInput): FlightAtmosphereState {
  const h = Math.max(0, Math.min(18000, input.altitudeM));
  const u = Math.max(5, Math.min(320, input.airspeedMs));
  const dT = Math.max(-30, Math.min(35, input.isaDevC));
  const L = Math.max(0.1, Math.min(15, input.chordLengthM));

  // ISA temperature & static pressure (troposphere + lower stratosphere)
  let isaTempK: number;
  let pressurePa: number;

  if (h <= H_TROP) {
    isaTempK = T0_K - LAPSE * h;
    pressurePa = P0_PA * Math.pow(isaTempK / T0_K, G0 / (R_AIR * LAPSE));
  } else {
    isaTempK = T_TROP_K;
    pressurePa = P_TROP_PA * Math.exp((-G0 * (h - H_TROP)) / (R_AIR * T_TROP_K));
  }

  // Real OAT with ISA deviation (clamped safely above liquefaction)
  const oatK = Math.max(175, isaTempK + dT);
  const oatC = oatK - 273.15;
  const isaTempC = isaTempK - 273.15;

  // Ideal gas density rho = p / (R * T_OAT)
  const densityKgM3 = pressurePa / (R_AIR * oatK);

  // Sutherland dynamic viscosity mu(T_OAT)
  const muPaS = MU_REF * Math.pow(oatK / T_REF_K, 1.5) * ((T_REF_K + S_SUTH) / (oatK + S_SUTH));
  const nuM2S = muPaS / densityKgM3;

  // Dry-air Prandtl number mild temperature dependence (0.728 at 215K -> 0.707 at 310K)
  const prandtlAir = Math.max(0.69, Math.min(0.75, 0.713 - 0.00022 * (oatK - 288.15)));

  // Acoustic speed & Mach
  const speedOfSoundMs = Math.sqrt(GAMMA * R_AIR * oatK);
  const mach = u / speedOfSoundMs;

  // Chord-based Reynolds number Re_L = U * L / nu
  const reynoldsL = (u * L) / nuM2S;

  const altitudeFt = h * 3.28084;
  const flNum = Math.round(altitudeFt / 100);
  const flightLevel = h < 150 ? 'SL' : `FL${String(flNum).padStart(3, '0')}`;

  return {
    altitudeM: h,
    altitudeFt,
    flightLevel,
    airspeedMs: u,
    airspeedKt: u * 1.94384,
    isaTempC,
    oatC,
    oatK,
    pressurePa,
    pressureHpa: pressurePa / 100,
    densityKgM3,
    muPaS,
    nuM2S,
    speedOfSoundMs,
    mach,
    prandtlAir,
    chordLengthM: L,
    reynoldsL,
  };
}
