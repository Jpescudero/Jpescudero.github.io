/**
 * Classic airfoil presets catalog for instant selection in `AirfoilLab`.
 * Includes NACA 4-digit, 5-digit, and embedded Clark Y Selig `.dat` coordinates
 * matching `Jpescudero/Xfoil_Matlab/data/airfoils/clark_y.dat`.
 */

import type { AirfoilSpec } from './types.ts';

export const CLARK_Y_DAT = `CLARK Y AIRFOIL
  1.000000  0.000600
  0.980000  0.004620
  0.950000  0.010530
  0.900000  0.020160
  0.850000  0.029450
  0.800000  0.038350
  0.750000  0.046800
  0.700000  0.054710
  0.650000  0.062000
  0.600000  0.068560
  0.550000  0.074300
  0.500000  0.079130
  0.450000  0.082970
  0.400000  0.085750
  0.350000  0.087420
  0.300000  0.087900
  0.250000  0.086980
  0.200000  0.084390
  0.150000  0.079670
  0.125000  0.076250
  0.100000  0.071890
  0.075000  0.066200
  0.050000  0.058510
  0.035000  0.052260
  0.025000  0.046880
  0.015000  0.039660
  0.010000  0.034680
  0.007500  0.031520
  0.005000  0.027600
  0.002500  0.022100
  0.001000  0.016300
  0.000000  0.000000
  0.001000 -0.006300
  0.002500 -0.009400
  0.005000 -0.012700
  0.007500 -0.015000
  0.010000 -0.016800
  0.015000 -0.019500
  0.025000 -0.023200
  0.035000 -0.025700
  0.050000 -0.028200
  0.075000 -0.030600
  0.100000 -0.031800
  0.125000 -0.032400
  0.150000 -0.032500
  0.200000 -0.031800
  0.250000 -0.030500
  0.300000 -0.029000
  0.350000 -0.027300
  0.400000 -0.025500
  0.450000 -0.023600
  0.500000 -0.021600
  0.550000 -0.019500
  0.600000 -0.017400
  0.650000 -0.015200
  0.700000 -0.013000
  0.750000 -0.010800
  0.800000 -0.008600
  0.850000 -0.006400
  0.900000 -0.004200
  0.950000 -0.002200
  0.980000 -0.001100
  1.000000 -0.000600`;

export interface AirfoilPreset {
  id: string;
  label: string;
  description: string;
  spec: AirfoilSpec;
  defaultAlphaDeg: number;
  defaultRe: number;
  defaultMa: number;
}

export const AIRFOIL_PRESETS: AirfoilPreset[] = [
  {
    id: 'naca4412',
    label: 'NACA 4412',
    description: 'Classic high-lift cambered section (XFOIL 6.99 benchmark)',
    spec: { type: 'naca', code: '4412' },
    defaultAlphaDeg: 3.0,
    defaultRe: 3e5,
    defaultMa: 0.107,
  },
  {
    id: 'naca0012',
    label: 'NACA 0012',
    description: 'Symmetric benchmark section (12% thickness)',
    spec: { type: 'naca', code: '0012' },
    defaultAlphaDeg: 0.0,
    defaultRe: 1e6,
    defaultMa: 0.0,
  },
  {
    id: 'naca2412',
    label: 'NACA 2412',
    description: 'General aviation classic (Cessna 172 family)',
    spec: { type: 'naca', code: '2412' },
    defaultAlphaDeg: 5.0,
    defaultRe: 5e5,
    defaultMa: 0.15,
  },
  {
    id: 'naca23012',
    label: 'NACA 23012',
    description: '5-digit low-moment forward-cambered airfoil',
    spec: { type: 'naca', code: '23012' },
    defaultAlphaDeg: 2.0,
    defaultRe: 1e6,
    defaultMa: 0.2,
  },
  {
    id: 'clark_y',
    label: 'Clark Y',
    description: 'Flat-bottom classic loaded from Selig .dat coordinates',
    spec: { type: 'dat_text', name: 'Clark Y', format: 'selig', text: CLARK_Y_DAT },
    defaultAlphaDeg: 4.0,
    defaultRe: 4e5,
    defaultMa: 0.0,
  },
];
