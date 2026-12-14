/**
 * Pure 3D Tailoring & Ease/Strain Heatmap Mathematics for FITSCENE.
 *
 * - Converts Korean shopping mall laid-flat garment measurements (cm) into 3D elliptical cross-sections.
 * - Deforms real CC0 3D garment meshes proportionally to anatomical body landmarks (HPS/CB/waist/crotch/ankle).
 * - Computes per-vertex skin-to-garment clearance (ease_cm), strain heatmap RGB colors, and per-zone summaries.
 */
import type { AnnyLandmarksCm } from './annyClient';

export interface FitHeatmapZone {
  region: string;
  label: string;
  ease_cm: number;
  strain_pct?: number;
  status: 'loose' | 'good' | 'tight';
  status_label: string;
}

export interface FitHeatmapResult {
  easeCm: Float32Array;
  colors: Float32Array;
  summary: FitHeatmapZone[];
  hemYCm: number;
}

const GPU_URL_STORAGE_KEY = 'fitscene_colab_gpu_url';

export function getSavedColabGpuUrl(): string {
  try {
    return (typeof localStorage !== 'undefined' ? localStorage.getItem(GPU_URL_STORAGE_KEY) : '') || '';
  } catch {
    return '';
  }
}

export function setSavedColabGpuUrl(url: string): void {
  try {
    if (typeof localStorage === 'undefined') return;
    const clean = url.trim();
    if (clean) localStorage.setItem(GPU_URL_STORAGE_KEY, clean);
    else localStorage.removeItem(GPU_URL_STORAGE_KEY);
  } catch {
    // ignore storage quota errors
  }
}

/** Ramanujan ellipse perimeter approximation in cm. */
export function ellipsePerimeter(rx: number, rz: number): number {
  const a = Math.max(0.5, rx);
  const b = Math.max(0.5, rz);
  return Math.PI * (3 * (a + b) - Math.sqrt(Math.max(1e-6, (3 * a + b) * (a + 3 * b))));
}

/** Convert laid-flat half-circumference garment measurement (cm) into 3D ellipse semi-axes (rx, rz). */
export function ellipseAxesFromFlat(flatWidthCm: number, aspectK = 0.72): { rx: number; rz: number } {
  const circ = Math.max(12, flatWidthCm * 2);
  const k = Math.max(0.45, Math.min(1.0, aspectK));
  const unitPerim = Math.PI * (3 * (1 + k) - Math.sqrt((3 + k) * (1 + 3 * k)));
  const rx = circ / Math.max(1, unitPerim);
  return { rx, rz: rx * k };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0 || 1e-6), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Map skin-to-garment radial clearance (easeCm) and optional physical fabric strain (0..0.25)
 * to perceptual RGB [0..1] heatmap colors:
 *   - Red/Orange: Tight / pulling (ease < 0.75cm or high strain)
 *   - Green: Comfortable regular fit (0.75 .. 2.8cm)
 *   - Sky/Royal Blue: Relaxed / oversized (2.8cm+)
 */
export function easeAndStrainToRgb(easeCm: number, strain = 0): [number, number, number] {
  // Effective comfort score: positive = looser, negative = tighter
  const strainPenalty = Math.max(0, strain - 0.02) * 18.0;
  const eff = easeCm - strainPenalty;

  // Color stops: [value, r, g, b]
  const stops: [number, number, number, number][] = [
    [-0.4, 0.86, 0.15, 0.15], // #dc2626 Crimson (tight/pulling)
    [0.55, 0.96, 0.45, 0.10], // #f5731a Orange (snug)
    [1.35, 0.16, 0.72, 0.36], // #29b85c Green (good regular fit)
    [2.65, 0.14, 0.74, 0.68], // #24bdad Teal-Green (semi-over)
    [4.20, 0.22, 0.62, 0.96], // #389ef5 Sky Blue (relaxed)
    [6.80, 0.15, 0.39, 0.92], // #2563eb Royal Blue (oversized)
  ];

  if (eff <= stops[0][0]) return [stops[0][1], stops[0][2], stops[0][3]];
  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (eff <= b[0]) {
      const t = (eff - a[0]) / (b[0] - a[0]);
      return [
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
        a[3] + (b[3] - a[3]) * t,
      ];
    }
  }
  const last = stops[stops.length - 1];
  return [last[1], last[2], last[3]];
}

/** Build vertex color buffer directly from backend Warp physics (ease_cm, strain) arrays. */
export function buildPhysicsHeatmapColors(easeCm: number[], strain: number[]): Float32Array {
  const n = Math.min(easeCm.length, strain.length);
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const [r, g, b] = easeAndStrainToRgb(easeCm[i], strain[i]);
    out[i * 3] = r;
    out[i * 3 + 1] = g;
    out[i * 3 + 2] = b;
  }
  return out;
}

/**
 * Deform a real 3D top/outerwear garment mesh (in cm) to match shopping mall size chart cm values
 * anchored precisely to HPS or CB on the avatar.
 */
export function deformTopGarmentToSizeChart(
  srcPositionsCm: Float32Array,
  lm: AnnyLandmarksCm,
  measurements: Record<string, number>,
  topAnchor: 'hps' | 'cb' = 'hps',
  activeVerts?: Uint32Array,
): Float32Array {
  const out = new Float32Array(srcPositionsCm);
  const n = out.length / 3;
  if (n === 0) return out;

  const startY = topAnchor === 'hps' ? lm.hps.y : lm.cb.y;
  const shY = lm.shoulder_left.y;
  const chestY = lm.chest_y;
  const bodyShHalf = Math.max(13, lm.shoulder_width_cm * 0.5);
  const bodyChestHalf = Math.max(11, lm.chest_half_w);
  const bodyChestD = Math.max(6.5, (lm.chest_front_z - lm.chest_back_z) * 0.5);
  const bodyChestK = clamp(bodyChestD / bodyChestHalf, 0.58, 0.85);
  const chestZc = (lm.chest_front_z + lm.chest_back_z) * 0.5;

  // Measure base garment spans strictly over visible garment vertices (never hidden suit trousers/shoes!)
  let baseTopY = -Infinity;
  let baseHemY = Infinity;
  let baseTorsoMaxX = 0;
  let baseTorsoMaxZ = 0;
  let baseShMaxX = 0;

  const shL = lm.shoulder_left;
  const shR = lm.shoulder_right;
  const wrL = lm.wrist_left;
  const wrR = lm.wrist_right;

  const armDirL = [wrL.x - shL.x, wrL.y - shL.y, wrL.z - shL.z];
  const armLenL = Math.hypot(armDirL[0], armDirL[1], armDirL[2]) || 52;
  armDirL[0] /= armLenL; armDirL[1] /= armLenL; armDirL[2] /= armLenL;

  const armDirR = [wrR.x - shR.x, wrR.y - shR.y, wrR.z - shR.z];
  const armLenR = Math.hypot(armDirR[0], armDirR[1], armDirR[2]) || 52;
  armDirR[0] /= armLenR; armDirR[1] /= armLenR; armDirR[2] /= armLenR;

  let baseSleeveMaxProj = 12;

  const sampleCount = activeVerts ? activeVerts.length : n;
  for (let k = 0; k < sampleCount; k++) {
    const i = activeVerts ? activeVerts[k] : k;
    const x = out[i * 3], y = out[i * 3 + 1], z = out[i * 3 + 2];
    const ax = Math.abs(x);
    if (ax < bodyShHalf + 2.5) {
      if (y > baseTopY) baseTopY = y;
      if (y < baseHemY) baseHemY = y;
    }
    if (Math.abs(y - chestY) <= 5.5 && ax < bodyShHalf - 0.5) {
      if (ax > baseTorsoMaxX) baseTorsoMaxX = ax;
      if (Math.abs(z - chestZc) > baseTorsoMaxZ) baseTorsoMaxZ = Math.abs(z - chestZc);
    }
    if (Math.abs(y - shY) <= 3.5 && ax < bodyShHalf + 6.0) {
      if (ax > baseShMaxX) baseShMaxX = ax;
    }
    // Check sleeve projection along left/right arms
    if (ax > bodyShHalf - 1.5 && y <= shY + 4.5) {
      const dir = x >= 0 ? armDirL : armDirR;
      const sh = x >= 0 ? shL : shR;
      const proj = (x - sh.x) * dir[0] + (y - sh.y) * dir[1] + (z - sh.z) * dir[2];
      if (proj > baseSleeveMaxProj) baseSleeveMaxProj = proj;
    }
  }

  if (!Number.isFinite(baseTopY)) baseTopY = startY;
  if (!Number.isFinite(baseHemY)) baseHemY = lm.hip_mid_y;
  if (baseTorsoMaxX < 10) baseTorsoMaxX = bodyChestHalf + 1.5;
  if (baseTorsoMaxZ < 6) baseTorsoMaxZ = bodyChestD + 1.5;
  if (baseShMaxX < 12) baseShMaxX = bodyShHalf + 1.5;

  const targetLength = Number(measurements.length) > 25 ? Number(measurements.length) : Math.max(45, startY - baseHemY);
  const targetHemY = Math.max(8, startY - targetLength);
  const anchorY = Math.min(baseTopY, startY - 2.0);
  const baseTorsoSpan = Math.max(15, anchorY - baseHemY);
  const targetTorsoSpan = Math.max(15, anchorY - targetHemY);

  const targetShHalf = Number(measurements.shoulder) > 25
    ? Math.max(bodyShHalf - 0.8, Number(measurements.shoulder) * 0.5)
    : baseShMaxX;
  const targetChestAxes = Number(measurements.chest) > 25
    ? ellipseAxesFromFlat(Number(measurements.chest), bodyChestK)
    : { rx: baseTorsoMaxX, rz: baseTorsoMaxZ };

  const chestScaleX = clamp(targetChestAxes.rx / Math.max(10, baseTorsoMaxX), 0.78, 1.65);
  const chestScaleZ = clamp(targetChestAxes.rz / Math.max(6, baseTorsoMaxZ), 0.78, 1.65);
  const shScaleX = clamp(targetShHalf / Math.max(12, baseShMaxX), 0.82, 1.48);
  const shDropCm = Math.max(-1.5, Math.min(7.5, targetShHalf - bodyShHalf));

  const targetSleeveCm = Number(measurements.sleeve) > 10 ? Number(measurements.sleeve) : baseSleeveMaxProj;
  // Real-world Korean sleeve length is measured from outer shoulder seam; map proportionally onto actual posed arm length
  const effectiveSleeveTarget = Math.min(armLenL * 1.04, targetSleeveCm * 0.88);
  const sleeveLenScale = clamp(effectiveSleeveTarget / Math.max(14, baseSleeveMaxProj), 0.48, 1.24);
  const sleeveRadScale = clamp(1.0 + (chestScaleX - 1.0) * 0.36, 0.88, 1.28);

  for (let i = 0; i < n; i++) {
    let x = out[i * 3];
    let y = out[i * 3 + 1];
    let z = out[i * 3 + 2];

    const side = x >= 0 ? 1 : -1;
    const sh = side > 0 ? shL : shR;
    const dir = side > 0 ? armDirL : armDirR;
    const proj = (x - sh.x) * dir[0] + (y - sh.y) * dir[1] + (z - sh.z) * dir[2];
    const px = sh.x + dir[0] * Math.max(0, proj);
    const py = sh.y + dir[1] * Math.max(0, proj);
    const pz = sh.z + dir[2] * Math.max(0, proj);
    const radialDist = Math.hypot(x - px, y - py, z - pz);

    // Smooth blend factor: 1 = sleeve vertex, 0 = torso vertex
    const isSleeveMask = smoothstep(bodyShHalf - 1.2, bodyShHalf + 2.4, Math.abs(x))
      * smoothstep(-1.5, 4.5, proj)
      * (1 - smoothstep(12.0, 17.5, radialDist));

    // 1) Torso deformation (length + chest width/depth + shoulder width)
    let tx = x, ty = y, tz = z;
    const wBelowNeck = smoothstep(anchorY + 2.5, anchorY - 4.0, y);
    if (y < anchorY) {
      const tLen = (anchorY - y) / baseTorsoSpan;
      ty = anchorY - tLen * targetTorsoSpan;
    }
    const wShoulder = Math.exp(-Math.pow((y - shY) / 7.5, 2)) * wBelowNeck;
    const wTorsoBody = smoothstep(shY + 2.0, chestY - 1.0, y);
    const sx = 1.0 + (shScaleX - 1.0) * wShoulder + (chestScaleX - 1.0) * wTorsoBody;
    const sz = 1.0 + (chestScaleZ - 1.0) * Math.max(wTorsoBody, wShoulder * 0.45);
    tx = x * sx;
    tz = chestZc + (z - chestZc) * sz;

    // 2) Sleeve deformation (length along arm axis + shoulder drop shift + cuff fullness)
    let sxv = x, syv = y, szv = z;
    if (isSleeveMask > 0.001) {
      const newProj = Math.max(0, proj) * sleeveLenScale;
      const rxv = (x - px) * sleeveRadScale;
      const ryv = (y - py) * sleeveRadScale;
      const rzv = (z - pz) * sleeveRadScale;
      sxv = sh.x + side * shDropCm * 0.55 + dir[0] * newProj + rxv;
      syv = sh.y - Math.max(0, shDropCm) * 0.22 + dir[1] * newProj + ryv;
      szv = sh.z + dir[2] * newProj + rzv;
    }

    out[i * 3] = tx * (1 - isSleeveMask) + sxv * isSleeveMask;
    out[i * 3 + 1] = ty * (1 - isSleeveMask) + syv * isSleeveMask;
    out[i * 3 + 2] = tz * (1 - isSleeveMask) + szv * isSleeveMask;
  }

  return out;
}

/**
 * Deform a real 3D bottom garment mesh (trousers/shorts/skirt, in cm) to match size chart cm values
 * anchored precisely to waist, crotch rise, thigh, and hem.
 */
export function deformBottomGarmentToSizeChart(
  srcPositionsCm: Float32Array,
  lm: AnnyLandmarksCm,
  measurements: Record<string, number>,
  activeVerts?: Uint32Array,
): Float32Array {
  const out = new Float32Array(srcPositionsCm);
  const n = out.length / 3;
  if (n === 0) return out;

  const waistY = lm.waist_y;
  const crotchY = lm.crotch_y;
  const thighY = lm.thigh_y;
  const bodyWaistHw = Math.max(9.5, lm.waist_half_w);
  const bodyWaistD = Math.max(6.0, (lm.waist_front_z - lm.waist_back_z) * 0.5);
  const bodyWaistK = clamp(bodyWaistD / bodyWaistHw, 0.58, 0.88);
  const waistZc = (lm.waist_front_z + lm.waist_back_z) * 0.5;
  const hipZc = (lm.hip_front_z + lm.hip_back_z) * 0.5;
  const legTopX = Math.max(5.5, Math.abs(lm.left_leg_x));
  const legBotX = Math.max(5.0, Math.abs(lm.ankle_leg_x));

  let baseTopY = -Infinity;
  let baseHemY = Infinity;
  let baseWaistMaxX = 0;
  let baseWaistMaxZ = 0;
  let baseThighR = 0;
  let baseHemR = 0;

  const sampleCount = activeVerts ? activeVerts.length : n;
  for (let k = 0; k < sampleCount; k++) {
    const i = activeVerts ? activeVerts[k] : k;
    const x = out[i * 3], y = out[i * 3 + 1], z = out[i * 3 + 2];
    if (y > baseTopY) baseTopY = y;
    if (y < baseHemY) baseHemY = y;
    if (Math.abs(y - waistY) <= 4.5) {
      if (Math.abs(x) > baseWaistMaxX) baseWaistMaxX = Math.abs(x);
      if (Math.abs(z - waistZc) > baseWaistMaxZ) baseWaistMaxZ = Math.abs(z - waistZc);
    }
  }

  if (!Number.isFinite(baseTopY)) baseTopY = waistY;
  if (!Number.isFinite(baseHemY)) baseHemY = lm.ankle_y;
  if (baseWaistMaxX < 9) baseWaistMaxX = bodyWaistHw + 1.0;
  if (baseWaistMaxZ < 5) baseWaistMaxZ = bodyWaistD + 1.0;

  // Measure base leg radii at thigh & near hem (strictly over visible component vertices!)
  for (let k = 0; k < sampleCount; k++) {
    const i = activeVerts ? activeVerts[k] : k;
    const x = out[i * 3], y = out[i * 3 + 1], z = out[i * 3 + 2];
    const side = x >= 0 ? 1 : -1;
    if (Math.abs(y - thighY) <= 5.0) {
      const r = Math.hypot(x - side * legTopX, z - hipZc);
      if (r > baseThighR && r < 22) baseThighR = r;
    }
    if (y <= baseHemY + 6.0) {
      const r = Math.hypot(x - side * legBotX, z - hipZc);
      if (r > baseHemR && r < 22) baseHemR = r;
    }
  }
  if (baseThighR < 6) baseThighR = Math.max(7.5, lm.thigh_half_w + 1.2);
  if (baseHemR < 4.5) baseHemR = Math.max(6.0, lm.ankle_half_w + 2.0);

  const targetLength = Number(measurements.length) > 25 ? Number(measurements.length) : Math.max(35, waistY - baseHemY);
  const targetHemY = Math.max(0.8, waistY - targetLength);
  const riseCm = Number(measurements.rise) > 15 ? Number(measurements.rise) : Math.max(24, waistY - crotchY + 2);
  const targetCrotchY = Math.max(targetHemY + 6, Math.min(crotchY + 1.5, waistY - riseCm + 3.5));

  const targetWaistAxes = Number(measurements.waist) > 20
    ? ellipseAxesFromFlat(Number(measurements.waist), bodyWaistK)
    : { rx: baseWaistMaxX, rz: baseWaistMaxZ };
  const waistScaleX = clamp(targetWaistAxes.rx / Math.max(9, baseWaistMaxX), 0.78, 1.55);
  const waistScaleZ = clamp(targetWaistAxes.rz / Math.max(5.5, baseWaistMaxZ), 0.78, 1.55);

  const targetThighR = Number(measurements.thigh) > 14
    ? ellipseAxesFromFlat(Number(measurements.thigh), 0.94).rx
    : baseThighR;
  const targetHemR = Number(measurements.hem) > 10
    ? ellipseAxesFromFlat(Number(measurements.hem), 0.94).rx
    : baseHemR;

  const thighScale = clamp(targetThighR / Math.max(6, baseThighR), 0.75, 1.85);
  const hemScale = clamp(targetHemR / Math.max(4.5, baseHemR), 0.70, 2.20);

  const basePelvisSpan = Math.max(8, baseTopY - crotchY);
  const targetPelvisSpan = Math.max(8, waistY - targetCrotchY);
  const baseLegSpan = Math.max(10, crotchY - baseHemY);
  const targetLegSpan = Math.max(8, targetCrotchY - targetHemY);

  for (let i = 0; i < n; i++) {
    let x = out[i * 3];
    let y = out[i * 3 + 1];
    let z = out[i * 3 + 2];

    // 1) Vertical piecewise remap: waistband -> targetCrotchY -> targetHemY
    let ny = y;
    if (y >= crotchY) {
      const t = clamp((baseTopY - y) / basePelvisSpan, 0, 1);
      ny = waistY - t * targetPelvisSpan;
    } else {
      const t = clamp((crotchY - y) / baseLegSpan, 0, 1);
      ny = targetCrotchY - t * targetLegSpan;
    }

    // 2) Pelvis waist/hip scaling vs per-leg thigh-to-hem width scaling
    const legWeight = smoothstep(crotchY + 4.5, crotchY - 4.0, y);
    const tLeg = clamp((crotchY - y) / baseLegSpan, 0, 1);

    // Pelvis target position
    const px = x * waistScaleX;
    const pz = waistZc + (z - waistZc) * waistScaleZ;

    // Leg target position (expand radially around each leg's center axis!)
    const side = x >= 0 ? 1 : -1;
    const legAxisX = side * (legTopX * (1 - tLeg) + legBotX * tLeg);
    const legRadScale = thighScale * (1 - tLeg) + hemScale * tLeg;
    const lx = legAxisX + (x - legAxisX) * legRadScale;
    const lz = hipZc + (z - hipZc) * legRadScale;

    out[i * 3] = px * (1 - legWeight) + lx * legWeight;
    out[i * 3 + 1] = ny;
    out[i * 3 + 2] = pz * (1 - legWeight) + lz * legWeight;
  }

  return out;
}

/**
 * Compute per-vertex clearance (ease_cm), heatmap RGB colors, and per-zone ease summaries
 * directly from any 3D garment mesh in cm and the avatar's 1:1 cm anatomical landmarks.
 */
export function computeVertexEaseHeatmap(
  positionsCm: Float32Array,
  lm: AnnyLandmarksCm,
  isBottom: boolean,
): FitHeatmapResult {
  const n = positionsCm.length / 3;
  const easeCm = new Float32Array(n);
  const colors = new Float32Array(n * 3);

  const chestZc = (lm.chest_front_z + lm.chest_back_z) * 0.5;
  const chestRz = Math.max(6.5, (lm.chest_front_z - lm.chest_back_z) * 0.5);
  const waistZc = (lm.waist_front_z + lm.waist_back_z) * 0.5;
  const waistRz = Math.max(6.0, (lm.waist_front_z - lm.waist_back_z) * 0.5);
  const hipZc = (lm.hip_front_z + lm.hip_back_z) * 0.5;
  const hipRz = Math.max(7.0, (lm.hip_front_z - lm.hip_back_z) * 0.5);
  const bodyShHalf = Math.max(13, lm.shoulder_width_cm * 0.5);
  const armTopR = clamp(chestRz * 0.42, 4.2, 6.2);
  const armWrR = armTopR * 0.62;
  const thighR = Math.max(6.2, lm.thigh_half_w);
  const ankleR = Math.max(3.4, lm.ankle_half_w);
  const legTopX = Math.max(5.5, Math.abs(lm.left_leg_x));
  const legBotX = Math.max(5.0, Math.abs(lm.ankle_leg_x));

  const torsoSlices = [
    { y: Math.max(1, lm.crotch_y - 4), rx: lm.hip_half_w * 0.90, rz: hipRz * 0.88, zc: hipZc },
    { y: lm.crotch_y, rx: lm.hip_half_w * 0.96, rz: hipRz * 0.94, zc: hipZc },
    { y: lm.hip_mid_y, rx: lm.hip_half_w, rz: hipRz, zc: hipZc },
    { y: lm.waist_y, rx: lm.waist_half_w, rz: waistRz, zc: waistZc },
    { y: lm.chest_y, rx: lm.chest_half_w, rz: chestRz, zc: chestZc },
    { y: lm.shoulder_left.y, rx: bodyShHalf * 0.94, rz: chestRz * 0.84, zc: chestZc },
    { y: lm.hps.y + 1.0, rx: Math.max(5.6, lm.hps.x * 0.88), rz: Math.max(5.5, chestRz * 0.56), zc: chestZc - 0.5 },
  ].sort((a, b) => a.y - b.y);

  const sampleTorso = (y: number) => {
    if (y <= torsoSlices[0].y) return torsoSlices[0];
    const last = torsoSlices[torsoSlices.length - 1];
    if (y >= last.y) return last;
    for (let s = 0; s < torsoSlices.length - 1; s++) {
      const a = torsoSlices[s];
      const b = torsoSlices[s + 1];
      if (y >= a.y && y <= b.y) {
        const t = (y - a.y) / Math.max(1e-4, b.y - a.y);
        return {
          y,
          rx: a.rx + (b.rx - a.rx) * t,
          rz: a.rz + (b.rz - a.rz) * t,
          zc: a.zc + (b.zc - a.zc) * t,
        };
      }
    }
    return last;
  };

  const capsuleClearance = (
    x: number, y: number, z: number,
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    r0: number, r1: number,
  ) => {
    const abx = bx - ax, aby = by - ay, abz = bz - az;
    const ab2 = Math.max(1e-4, abx * abx + aby * aby + abz * abz);
    const t = clamp(((x - ax) * abx + (y - ay) * aby + (z - az) * abz) / ab2, 0, 1);
    const cx = ax + abx * t, cy = ay + aby * t, cz = az + abz * t;
    const dist = Math.hypot(x - cx, y - cy, z - cz);
    const bodyR = r0 + (r1 - r0) * t;
    return dist - bodyR;
  };

  const buckets: Record<string, number[]> = {
    shoulder: [],
    chest: [],
    waist: [],
    sleeve: [],
    hip: [],
    thigh: [],
    hem: [],
  };

  let minY = Infinity;
  for (let i = 0; i < n; i++) {
    const y = positionsCm[i * 3 + 1];
    if (y < minY) minY = y;
  }

  for (let i = 0; i < n; i++) {
    const x = positionsCm[i * 3];
    const y = positionsCm[i * 3 + 1];
    const z = positionsCm[i * 3 + 2];
    const side = x >= 0 ? 1 : -1;

    let ease = 0;
    let isLimb = false;

    if (!isBottom && Math.abs(x) > bodyShHalf - 1.2 && y <= lm.shoulder_left.y + 4.5) {
      const sh = side > 0 ? lm.shoulder_left : lm.shoulder_right;
      const wr = side > 0 ? lm.wrist_left : lm.wrist_right;
      const armClear = capsuleClearance(x, y, z, sh.x, sh.y, sh.z, wr.x, wr.y, wr.z, armTopR, armWrR);
      if (armClear < 11.0) {
        ease = clamp(armClear, -1.5, 14.0);
        isLimb = true;
      }
    } else if (isBottom && y < lm.crotch_y - 1.5) {
      const legClear = capsuleClearance(
        x, y, z,
        side * legTopX, lm.crotch_y + 1.0, hipZc,
        side * legBotX, lm.ankle_y, hipZc,
        thighR, ankleR,
      );
      ease = clamp(legClear, -1.5, 14.0);
      isLimb = true;
    }

    if (!isLimb) {
      const sl = sampleTorso(y);
      const dx = x;
      const dz = z - sl.zc;
      const nx = dx / Math.max(1, sl.rx);
      const nz = dz / Math.max(1, sl.rz);
      const rad = Math.hypot(nx, nz);
      const surfDist = Math.hypot(dx, dz);
      const bodyRAlong = surfDist / Math.max(1e-4, rad);
      ease = clamp(surfDist - bodyRAlong, -1.5, 16.0);
    }

    easeCm[i] = ease;
    const [r, g, b] = easeAndStrainToRgb(ease, 0);
    colors[i * 3] = r;
    colors[i * 3 + 1] = g;
    colors[i * 3 + 2] = b;

    if (!isBottom) {
      if (isLimb) {
        buckets.sleeve.push(ease);
      } else {
        if (Math.abs(y - lm.shoulder_left.y) <= 4.5) buckets.shoulder.push(ease);
        if (Math.abs(y - lm.chest_y) <= 5.5) buckets.chest.push(ease);
        if (Math.abs(y - lm.waist_y) <= 5.5) buckets.waist.push(ease);
      }
    } else {
      if (!isLimb && Math.abs(y - lm.waist_y) <= 4.5) buckets.waist.push(ease);
      if (!isLimb && Math.abs(y - lm.hip_mid_y) <= 6.0) buckets.hip.push(ease);
      if (isLimb && Math.abs(y - lm.thigh_y) <= 10.0) buckets.thigh.push(ease);
      if (isLimb && y <= minY + 8.0) buckets.hem.push(ease);
    }
  }

  const medianOf = (arr: number[]) => {
    if (!arr.length) return null;
    const sorted = [...arr].sort((a, b) => a - b);
    return sorted[Math.floor(sorted.length / 2)];
  };

  const summary: FitHeatmapZone[] = [];
  const pushZone = (key: string, label: string, tightThr: number, looseThr: number) => {
    const med = medianOf(buckets[key]);
    if (med === null) return;
    const feelCm = Math.round(med * 2.0 * 10) / 10;
    const status: FitHeatmapZone['status'] = med < tightThr ? 'tight' : med >= looseThr ? 'loose' : 'good';
    const status_label = status === 'tight' ? '끼임·당김 주의' : status === 'loose' ? '여유 · 오버핏' : '적당 · 정핏';
    summary.push({ region: key, label, ease_cm: feelCm, status, status_label });
  };

  if (!isBottom) {
    pushZone('shoulder', '어깨', 0.7, 2.5);
    pushZone('chest', '가슴', 0.9, 3.0);
    pushZone('waist', '허리', 1.0, 3.4);
    pushZone('sleeve', '소매', 0.75, 2.6);
  } else {
    pushZone('waist', '허리', 0.55, 2.2);
    pushZone('hip', '엉덩이', 0.8, 2.8);
    pushZone('thigh', '허벅지', 0.8, 2.8);
    pushZone('hem', '밑단', 0.9, 3.2);
  }

  return {
    easeCm,
    colors,
    summary,
    hemYCm: Number.isFinite(minY) ? Math.round(minY * 10) / 10 : 0,
  };
}
