/**
 * Thermophysical air properties (ICAO / ISO 2533) and water/ice constants.
 * Reuses the repository's existing `isaAtmosphere.ts` for standard pressure/temp
 * and adds Sutherland thermal conductivity k_a, Prandtl number, and Magnus vapor pressure.
 *
 * Reference: Jpescudero/ice-simulator/src/icing/atmosphere.py
 */

import {
  G0,
  GAMMA,
  P0_PA,
  R_AIR,
  T0_K,
  getISAStandardAtAltitude,
} from '../simulations/isaAtmosphere.ts';
import type { AirProperties } from './types.ts';

export { G0, GAMMA, P0_PA, R_AIR, T0_K };

export const CP_AIR = 1005.0; // J/(kg·K)
export const LAPSE_RATE = 0.0065; // K/m
export const H_TROP_M = 11000.0; // m
const T_TROP_K = T0_K - LAPSE_RATE * H_TROP_M;
const P_TROP_PA = P0_PA * Math.pow(T_TROP_K / T0_K, G0 / (R_AIR * LAPSE_RATE));

// Sutherland constants for dry air
export const MU_REF = 1.716e-5; // Pa·s at 273.15 K
export const T_REF_K = 273.15; // K
export const S_MU_K = 110.4; // K
export const K_REF = 0.0241; // W/(m·K) at 273.15 K
export const S_K_K = 194.0; // K

// Liquid water, vapor, and ice constants (near 0 °C)
export const RHO_WATER = 1000.0; // kg/m³
export const RHO_ICE_RIME = 500.0; // kg/m³ (legacy 'fixed' mode only)
export const RHO_ICE_RIME_MIN = 300.0; // kg/m³ (floor for 'macklin' mode)
export const RHO_ICE_GLAZE = 917.0; // kg/m³
export const CP_WATER = 4218.0; // J/(kg·K)
export const CP_ICE = 2050.0; // J/(kg·K)
export const L_FUSION = 3.334e5; // J/kg
export const L_VAP = 2.501e6; // J/kg
export const M_RATIO = 0.62198; // M_v / M_air
export const LEWIS_FACTOR = Math.pow(0.715 / 0.6, 2.0 / 3.0);

/** Static pressure p [Pa] and ISA temperature [°C] up to 20 km. */
export function isaPressureAndTemp(altitude_m: number): { p: number; T_isa_c: number } {
  const h = Math.min(Math.max(Number(altitude_m), 0.0), 20000.0);
  if (h <= 18000.0) {
    const std = getISAStandardAtAltitude(h);
    return { p: std.pressurePa, T_isa_c: std.isaTempC };
  }
  const p = P_TROP_PA * Math.exp((-G0 * (h - H_TROP_M)) / (R_AIR * T_TROP_K));
  return { p, T_isa_c: T_TROP_K - 273.15 };
}

/** Dry-air properties from altitude h [m] and outside air temperature OAT [°C]. */
export function getAirProperties(altitude_m = 0.0, oat_c = -5.0): AirProperties {
  const { p, T_isa_c } = isaPressureAndTemp(altitude_m);
  const oat = Math.min(Math.max(Number(oat_c), -75.0), 50.0);
  const T_k = oat + 273.15;
  const rho_a = p / (R_AIR * T_k);
  const tRatio = T_k / T_REF_K;
  const tPow15 = Math.pow(tRatio, 1.5);
  const mu_a = MU_REF * tPow15 * ((T_REF_K + S_MU_K) / (T_k + S_MU_K));
  const k_a = K_REF * tPow15 * ((T_REF_K + S_K_K) / (T_k + S_K_K));
  const nu_a = mu_a / rho_a;
  const Pr = (CP_AIR * mu_a) / k_a;
  const a_sound = Math.sqrt(GAMMA * R_AIR * T_k);

  return {
    altitude_m: Number(altitude_m),
    oat_c: oat,
    T_k,
    T_isa_c,
    delta_isa_c: oat - T_isa_c,
    p,
    rho_a,
    mu_a,
    k_a,
    nu_a,
    cp_a: CP_AIR,
    Pr,
    a_sound,
  };
}

/** Saturation vapor pressure over liquid water via Tetens/Magnus [Pa]. */
export function saturationVaporPressure(temp_c: number): number {
  const t = Number(temp_c);
  return 610.94 * Math.exp((17.625 * t) / (t + 243.04));
}

/**
 * Empirical rime ice density according to Macklin (1962) [kg/m³]:
 *   rho_rime = clamp(110 * (r_um * v_imp / (-t_surface_c))^0.76, RHO_ICE_RIME_MIN, RHO_ICE_GLAZE)
 * where r_um = MVD / 2 [µm], v_imp = impact_speed_factor * v_inf [m/s], and t_surface_c < 0 [°C].
 */
export function macklinRimeDensity(
  mvd_um: number,
  v_inf: number,
  t_surface_c: number,
  impact_speed_factor = 0.65
): number {
  const tC = Number(t_surface_c);
  if (tC >= -0.05) {
    return RHO_ICE_GLAZE;
  }
  const rUm = 0.5 * Math.max(Number(mvd_um), 1e-3);
  const vImp = Math.max(Number(impact_speed_factor) * Number(v_inf), 0.0);
  const macklinR = (rUm * vImp) / (-tC);
  if (macklinR <= 0.0) {
    return RHO_ICE_RIME_MIN;
  }
  return Math.min(Math.max(110.0 * Math.pow(macklinR, 0.76), RHO_ICE_RIME_MIN), RHO_ICE_GLAZE);
}
