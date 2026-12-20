/**
 * Public entry point for the pure, zero-DOM 2D airfoil aerodynamics engine
 * (MIT-licensed `mfoil` port by K. J. Fidkowski). Designed to be imported directly
 * by UI modules, Web Workers, automated tests, and future icing / IPS projects.
 */

export * from './types.ts';
export {
  buildNaca4Code,
  computeTEInfo,
  generateNacaPoints,
  makeAirfoilPanels,
  parseAirfoilDatText,
  resolveAirfoilGeometry,
} from './geometry.ts';
export { AIRFOIL_PRESETS, CLARK_Y_DAT, type AirfoilPreset } from './presets.ts';
export {
  MFoilEngine,
  computeAeroAlerts,
  computeCpCrit,
  estimateCriticalMach,
  solveAirfoil,
  solvePolar,
} from './solver.ts';
export { inviscidVelocity, buildGamma } from './panel.ts';
export {
  createAirProperties,
  solveAirfoilThermalBL,
  solveFalknerSkanODE,
  solveFalknerSkanThermalExact,
  solveThermalSurface,
  type AirfoilThermalInput,
  type AirfoilThermalResult,
  type FluidProperties,
  type ThermalBC,
  type ThermalSummary,
  type ThermalSurfaceResult,
} from './thermal.ts';
