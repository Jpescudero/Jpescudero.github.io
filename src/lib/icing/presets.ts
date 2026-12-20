/**
 * Quick presets mirrored verbatim from `Jpescudero/ice-simulator/web_contract/validation_cases.json`.
 */

import { DEFAULT_ICING_PARAMS, type IcingInputs } from './types.ts';

export interface IcingPreset {
  id: string;
  label: string;
  description: string;
  validity: 'inside' | 'limit';
  validity_note: string;
  inputs: IcingInputs;
}

export const ICING_PRESETS: IcingPreset[] = [
  {
    id: 'rime_cold',
    label: 'Rime frío',
    description: 'Hielo seco y poroso en el borde de ataque (n ≈ 1, sin runback).',
    validity: 'inside',
    validity_note: 'M ≈ 0.25, flujo adherido, MVD dentro de Apéndice C.',
    inputs: {
      ...DEFAULT_ICING_PARAMS,
      airfoil: '0012',
      chord_m: 0.533,
      altitude_m: 0.0,
      alpha_deg: 0.0,
      v_inf_m_s: 80.0,
      oat_c: -25.0,
      lwc_g_m3: 0.8,
      mvd_um: 25.0,
      time_total_s: 360.0,
      n_steps: 4,
      ks_m: 0.5e-3,
    },
  },
  {
    id: 'mixed_standard',
    label: 'Mixto',
    description: 'Transición intermedia entre Rime y Glaze con runback moderado.',
    validity: 'inside',
    validity_note: 'M ≈ 0.25, ángulo moderado, parámetros nominales de calibración.',
    inputs: {
      ...DEFAULT_ICING_PARAMS,
      airfoil: '0012',
      chord_m: 0.533,
      altitude_m: 0.0,
      alpha_deg: 0.0,
      v_inf_m_s: 80.0,
      oat_c: -10.0,
      lwc_g_m3: 1.0,
      mvd_um: 25.0,
      time_total_s: 300.0,
      n_steps: 4,
      ks_m: 0.5e-3,
    },
  },
  {
    id: 'glaze_severe',
    label: 'Glaze severo',
    description: 'Alto LWC cerca de 0 °C con runback intenso y crecimiento de cuernos.',
    validity: 'limit',
    validity_note:
      'En el límite: los cuernos grandes inducen separación real que el panelado inviscido no resuelve.',
    inputs: {
      ...DEFAULT_ICING_PARAMS,
      airfoil: '0012',
      chord_m: 0.533,
      altitude_m: 0.0,
      alpha_deg: 0.0,
      v_inf_m_s: 80.0,
      oat_c: -4.0,
      lwc_g_m3: 1.5,
      mvd_um: 25.0,
      time_total_s: 480.0,
      n_steps: 4,
      ks_m: 0.5e-3,
    },
  },
  {
    id: 'no_icing',
    label: 'Sin congelación',
    description: 'Calentamiento aerodinámico suficiente para impedir congelación (T_rec > 0 °C).',
    validity: 'limit',
    validity_note:
      'En el límite de compresibilidad (M ≈ 0.36 > 0.35); sirve para demostrar el corte térmico T_rec > 0 °C.',
    inputs: {
      ...DEFAULT_ICING_PARAMS,
      airfoil: '0012',
      chord_m: 0.533,
      altitude_m: 0.0,
      alpha_deg: 0.0,
      v_inf_m_s: 120.0,
      oat_c: -1.0,
      lwc_g_m3: 1.0,
      mvd_um: 25.0,
      time_total_s: 300.0,
      n_steps: 1,
      ks_m: 0.5e-3,
    },
  },
  {
    id: 'cruise_aoa',
    label: 'Alta incidencia',
    description: 'Perfil con curvatura NACA 2412 a +4° con impacto desplazado al intradós.',
    validity: 'inside',
    validity_note: 'M ≈ 0.25, flujo potencial adherido válido a incidencia moderada (α = +4°).',
    inputs: {
      ...DEFAULT_ICING_PARAMS,
      airfoil: '2412',
      chord_m: 0.533,
      altitude_m: 0.0,
      alpha_deg: 4.0,
      v_inf_m_s: 80.0,
      oat_c: -10.0,
      lwc_g_m3: 1.0,
      mvd_um: 25.0,
      time_total_s: 300.0,
      n_steps: 4,
      ks_m: 0.5e-3,
    },
  },
];
