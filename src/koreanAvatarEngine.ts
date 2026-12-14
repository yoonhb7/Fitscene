/**
 * Browser-native Korean 3D Avatar & Real Garment Dressing Engine for FITSCENE.
 *
 * Loads the 6 sculpted Korean avatar presets (남자 1~3, 여자 1~3) from
 * /assets/korean_avatars/ (CC0 MakeHuman base + custom Korean face/skin/eye/hair recipes)
 * and dynamically fits any garment from the user's FITSCENE closet or shopping search
 * in real time (~15ms) with exact .mhclo fitting, visibleBodyIndices body culling,
 * relaxed fashion standing pose skinning, and Poly Haven CC0 PBR fabric maps.
 */
import * as THREE from 'three';
import type { BodyFitProfile, Garment } from './core';
import type { AnnyLandmarksCm } from './annyClient';
import {
  computeVertexEaseHeatmap,
  deformBottomGarmentToSizeChart,
  deformTopGarmentToSizeChart,
  type FitHeatmapZone,
} from './fit3dMath';

const A = '/assets/korean_avatars/';
const CUSTOM = '/assets/korean_avatars/korean_custom/';
const VRM_BASE = '/assets/korean_avatars/vrm/';

export interface KoreanAvatarPreset {
  id: string;
  label: string;
  gender: 'male' | 'female';
  defaultHeightCm: number;
  defaultWeightKg: number;
  isFemale: boolean;
  targetHeight: number;
  headScale: number;
  faceSculpt: { midfaceLift: number; jawSlim: number; eyeOpen: number; lipRecess: number };
  bodySculpt: { shoulderScale: number; waistScale: number; hipScale: number };
  body: { gender: number; age: number; muscle: number; weight: number; race: { african: number; asian: number; caucasian: number } };
  face: Record<string, number>;
  skinTex: string;
  skinNormalTex?: string;
  eyeTex: string;
  eyelashTex?: string;
  vrmUrl?: string;
  hair: { style: string; color: string };
  eyebrows: string | null;
  eyebrowColor: string;
  eyebrowHeight: number;
  glasses: string | null;
  smile: number;
}

export const KOREAN_AVATARS: KoreanAvatarPreset[] = [
  {
    id: 'male_1',
    label: '남자 1 · 지훈',
    gender: 'male',
    defaultHeightCm: 183,
    defaultWeightKg: 73,
    isFemale: false,
    targetHeight: 1.83,
    headScale: 1.01,
    faceSculpt: { midfaceLift: 0.012, jawSlim: 0.022, eyeOpen: 0.004, lipRecess: 0.014 },
    bodySculpt: { shoulderScale: 1.05, waistScale: 0.93, hipScale: 0.96 },
    body: { gender: 0.96, age: 0.38, muscle: 0.56, weight: 0.36, race: { african: 0, asian: 1, caucasian: 0 } },
    face: {
      headWidth: -0.06, headLength: -0.06, chinWidth: -0.24, chinProminent: 0.02, cheekbones: 0.06,
      eyeSize: 0.16, noseSize: -0.10, noseWidth: -0.18, noseLength: -0.04, noseDepth: 0.10,
      noseHump: -0.24, noseTip: 0.06, noseNostrils: -0.14, lips: -0.14, mouthWidth: -0.06,
      earSize: -0.12, earWing: -0.18,
    },
    skinTex: CUSTOM + 'photoreal_m1_jihoon_albedo.jpg',
    skinNormalTex: CUSTOM + 'photoreal_m1_jihoon_normal.png',
    eyeTex: CUSTOM + 'photoreal_m1_jihoon_eye.jpg',
    vrmUrl: VRM_BASE + 'photoreal_fitscene_male_01_jihoon.vrm',
    hair: { style: 'short01', color: '#1b1817' },
    eyebrows: null,
    eyebrowColor: '#25201d',
    eyebrowHeight: 0.34,
    glasses: null,
    smile: 0.22,
  },
  {
    id: 'male_2',
    label: '남자 2 · 서준',
    gender: 'male',
    defaultHeightCm: 180,
    defaultWeightKg: 71,
    isFemale: false,
    targetHeight: 1.80,
    headScale: 1.015,
    faceSculpt: { midfaceLift: 0.012, jawSlim: 0.018, eyeOpen: 0.004, lipRecess: 0.014 },
    bodySculpt: { shoulderScale: 1.04, waistScale: 0.95, hipScale: 0.97 },
    body: { gender: 0.96, age: 0.38, muscle: 0.52, weight: 0.42, race: { african: 0, asian: 1, caucasian: 0 } },
    face: {
      headWidth: -0.02, headLength: -0.08, chinWidth: -0.16, chinProminent: 0.0, cheekbones: 0.08,
      eyeSize: 0.18, noseSize: -0.08, noseWidth: -0.12, noseLength: -0.05, noseDepth: 0.08,
      noseHump: -0.20, noseTip: 0.06, noseNostrils: -0.10, lips: -0.12, mouthWidth: -0.02,
      earSize: -0.10, earWing: -0.16,
    },
    skinTex: CUSTOM + 'photoreal_m2_seojun_albedo.jpg',
    skinNormalTex: CUSTOM + 'photoreal_m2_seojun_normal.png',
    eyeTex: CUSTOM + 'photoreal_m2_seojun_eye.jpg',
    vrmUrl: VRM_BASE + 'photoreal_fitscene_male_02_seojun.vrm',
    hair: { style: 'culturalibre_hair_05', color: '#1d1918' },
    eyebrows: null,
    eyebrowColor: '#25201d',
    eyebrowHeight: 0.34,
    glasses: null,
    smile: 0.18,
  },
  {
    id: 'male_3',
    label: '남자 3 · 도현',
    gender: 'male',
    defaultHeightCm: 176,
    defaultWeightKg: 66,
    isFemale: false,
    targetHeight: 1.76,
    headScale: 1.02,
    faceSculpt: { midfaceLift: 0.014, jawSlim: 0.026, eyeOpen: 0.005, lipRecess: 0.014 },
    bodySculpt: { shoulderScale: 1.02, waistScale: 0.92, hipScale: 0.95 },
    body: { gender: 0.92, age: 0.35, muscle: 0.44, weight: 0.30, race: { african: 0, asian: 1, caucasian: 0 } },
    face: {
      headWidth: -0.08, headLength: -0.10, chinWidth: -0.28, chinProminent: -0.02, cheekbones: 0.04,
      eyeSize: 0.22, noseSize: -0.14, noseWidth: -0.18, noseLength: -0.06, noseDepth: 0.08,
      noseHump: -0.24, noseTip: 0.08, noseNostrils: -0.16, lips: -0.12, mouthWidth: -0.08,
      earSize: -0.12, earWing: -0.18,
    },
    skinTex: CUSTOM + 'photoreal_m3_dohyun_albedo.jpg',
    skinNormalTex: CUSTOM + 'photoreal_m3_dohyun_normal.png',
    eyeTex: CUSTOM + 'photoreal_m3_dohyun_eye.jpg',
    vrmUrl: VRM_BASE + 'photoreal_fitscene_male_03_dohyun.vrm',
    hair: { style: 'short02', color: '#1a1818' },
    eyebrows: null,
    eyebrowColor: '#24201e',
    eyebrowHeight: 0.34,
    glasses: null,
    smile: 0.18,
  },
  {
    id: 'female_1',
    label: '여자 1 · 수아',
    gender: 'female',
    defaultHeightCm: 162,
    defaultWeightKg: 49,
    isFemale: true,
    targetHeight: 1.62,
    headScale: 1.025,
    faceSculpt: { midfaceLift: 0.016, jawSlim: 0.032, eyeOpen: 0.005, lipRecess: 0.012 },
    bodySculpt: { shoulderScale: 0.97, waistScale: 0.93, hipScale: 0.98 },
    body: { gender: 0.0, age: 0.35, muscle: 0.30, weight: 0.34, race: { african: 0, asian: 1, caucasian: 0 } },
    face: {
      headWidth: -0.06, headLength: -0.12, chinWidth: -0.32, chinProminent: -0.08, cheekbones: 0.04,
      eyeSize: 0.24, noseSize: -0.18, noseWidth: -0.20, noseLength: -0.08, noseDepth: 0.04,
      noseHump: -0.28, noseTip: 0.12, noseNostrils: -0.18, lips: -0.08, mouthWidth: -0.10,
      earSize: -0.14, earWing: -0.20,
    },
    skinTex: CUSTOM + 'photoreal_f1_sua_albedo.jpg',
    skinNormalTex: CUSTOM + 'photoreal_f1_sua_normal.png',
    eyeTex: CUSTOM + 'photoreal_f1_sua_eye.jpg',
    eyelashTex: CUSTOM + 'eyelashes_pixar_f.png',
    vrmUrl: VRM_BASE + 'photoreal_fitscene_female_01_sua.vrm',
    hair: { style: 'ponytail01', color: '#211916' },
    eyebrows: null,
    eyebrowColor: '#3a2a22',
    eyebrowHeight: 0.28,
    glasses: null,
    smile: 0.20,
  },
  {
    id: 'female_2',
    label: '여자 2 · 유진',
    gender: 'female',
    defaultHeightCm: 165,
    defaultWeightKg: 51,
    isFemale: true,
    targetHeight: 1.65,
    headScale: 1.02,
    faceSculpt: { midfaceLift: 0.014, jawSlim: 0.038, eyeOpen: 0.005, lipRecess: 0.012 },
    bodySculpt: { shoulderScale: 1.0, waistScale: 0.91, hipScale: 0.97 },
    body: { gender: 0.02, age: 0.37, muscle: 0.36, weight: 0.30, race: { african: 0, asian: 1, caucasian: 0 } },
    face: {
      headWidth: -0.10, headLength: -0.08, chinWidth: -0.36, chinProminent: -0.04, cheekbones: 0.08,
      eyeSize: 0.22, noseSize: -0.16, noseWidth: -0.22, noseLength: -0.06, noseDepth: 0.08,
      noseHump: -0.30, noseTip: 0.10, noseNostrils: -0.20, lips: -0.10, mouthWidth: -0.06,
      earSize: -0.16, earWing: -0.22,
    },
    skinTex: CUSTOM + 'photoreal_f2_yujin_albedo.jpg',
    skinNormalTex: CUSTOM + 'photoreal_f2_yujin_normal.png',
    eyeTex: CUSTOM + 'photoreal_f2_yujin_eye.jpg',
    eyelashTex: CUSTOM + 'eyelashes_pixar_f.png',
    vrmUrl: VRM_BASE + 'photoreal_fitscene_female_02_yujin.vrm',
    hair: { style: 'long01', color: '#181617' },
    eyebrows: null,
    eyebrowColor: '#2d2320',
    eyebrowHeight: 0.30,
    glasses: null,
    smile: 0.18,
  },
  {
    id: 'female_3',
    label: '여자 3 · 채원',
    gender: 'female',
    defaultHeightCm: 169,
    defaultWeightKg: 54,
    isFemale: true,
    targetHeight: 1.69,
    headScale: 1.03,
    faceSculpt: { midfaceLift: 0.020, jawSlim: 0.034, eyeOpen: 0.008, lipRecess: 0.014 },
    bodySculpt: { shoulderScale: 0.99, waistScale: 0.92, hipScale: 1.0 },
    body: { gender: 0.0, age: 0.34, muscle: 0.34, weight: 0.34, race: { african: 0, asian: 1, caucasian: 0 } },
    face: {
      headWidth: -0.04, headLength: -0.14, chinWidth: -0.30, chinProminent: -0.10, cheekbones: 0.02,
      eyeSize: 0.32, noseSize: -0.20, noseWidth: -0.20, noseLength: -0.12, noseDepth: 0.02,
      noseHump: -0.26, noseTip: 0.14, noseNostrils: -0.18, lips: -0.08, mouthWidth: -0.12,
      earSize: -0.14, earWing: -0.18,
    },
    skinTex: CUSTOM + 'photoreal_f3_chaewon_albedo.jpg',
    skinNormalTex: CUSTOM + 'photoreal_f3_chaewon_normal.png',
    eyeTex: CUSTOM + 'photoreal_f3_chaewon_eye.jpg',
    eyelashTex: CUSTOM + 'eyelashes_pixar_f.png',
    vrmUrl: VRM_BASE + 'photoreal_fitscene_female_03_chaewon.vrm',
    hair: { style: 'toigo_curled_under_bob_with_bangs', color: '#3b261d' },
    eyebrows: null,
    eyebrowColor: '#3a2820',
    eyebrowHeight: 0.28,
    glasses: null,
    smile: 0.24,
  },
];

export function resolveKoreanAvatarPreset(bodyFit: BodyFitProfile): KoreanAvatarPreset {
  if (bodyFit.avatarId) {
    const exact = KOREAN_AVATARS.find(a => a.id === bodyFit.avatarId);
    if (exact) return exact;
  }
  return bodyFit.gender === 'female' ? KOREAN_AVATARS[3] : KOREAN_AVATARS[0];
}

// ---- Binary unpacking (direct port of vrm-avatar-maker/web/lib/avatar-core.js) ----
type TypedKind = 'f' | 'I' | 'h' | 'H';
const TYPED: Record<TypedKind, any> = { f: Float32Array, I: Uint32Array, h: Int16Array, H: Uint16Array };

function view(buffer: ArrayBuffer, spec: [number, number, TypedKind, string?]) {
  return new TYPED[spec[2]](buffer, spec[0], spec[1]);
}

async function fetchRetry(url: string, tries = 3): Promise<Response> {
  for (let i = 1; ; i++) {
    try {
      const r = await fetch(url);
      if (r.ok) return r;
      throw new Error(`${r.status} ${url}`);
    } catch (err) {
      if (i >= tries) throw err;
      await new Promise(res => setTimeout(res, 250 * i));
    }
  }
}

async function fetchBin(url: string): Promise<ArrayBuffer> {
  const bytes = await (await fetchRetry(url + '.gz')).arrayBuffer();
  const head = new Uint8Array(bytes, 0, 2);
  if (head[0] !== 0x1f || head[1] !== 0x8b) return bytes;
  return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

function unplane(buffer: ArrayBuffer, layout: Record<string, [number, number, TypedKind, string?]>) {
  for (const [offset, count, , flag] of Object.values(layout)) {
    if (flag !== 'planes' && flag !== 'xyz') continue;
    const u8 = new Uint8Array(buffer, offset, count * 2);
    const copy = u8.slice();
    if (flag === 'planes') {
      for (let i = 0; i < count; i++) {
        u8[i * 2] = copy[i];
        u8[i * 2 + 1] = copy[count + i];
      }
    } else {
      const n = count / 3;
      for (let k = 0; k < 3; k++) {
        for (let i = 0; i < n; i++) {
          const from = k * n + i;
          const to = (i * 3 + k) * 2;
          u8[to] = copy[from];
          u8[to + 1] = copy[count + from];
        }
      }
    }
  }
  return buffer;
}

function sparseTarget(buffer: ArrayBuffer, layout: Record<string, any>, name: string) {
  const gaps: Uint16Array = view(buffer, layout[name + ':g']);
  const idx = new Uint32Array(gaps.length);
  for (let i = 0, v = -1; i < gaps.length; i++) idx[i] = v += gaps[i];
  return { idx, d: view(buffer, layout[name + ':d']) as Int16Array };
}

interface LoadedBase {
  N: number;
  rig: any;
  targets: Record<string, { idx: Uint32Array; d: Int16Array }>;
  faceShapes: Record<string, Float32Array>;
  modifiers: any[];
  expressions: Record<string, [string, number][]>;
  unitsPerMeter: number;
  macro: any;
  quant: number;
  rest: Float32Array;
  body: { source: Uint32Array; uv: Float32Array; indices: Uint32Array };
  joints: Uint16Array;
  weights: Float32Array;
}

interface LoadedItem {
  id: string;
  info: any;
  source: Uint32Array;
  uv: Float32Array;
  indices: Uint32Array;
  refs: Uint32Array;
  weights: Float32Array;
  offsets: Float32Array;
  hides: Uint32Array;
  skin: { joints: Uint16Array; weights: Float32Array };
  faceShapes: Record<string, Float32Array>;
  compIndices?: Map<string, Uint32Array>;
}

let BASE_PROMISE: Promise<LoadedBase> | null = null;
const ITEM_CACHE = new Map<string, Promise<LoadedItem>>();

function itemSkin(baseJoints: Uint16Array, baseWeights: Float32Array, refs: Uint32Array, refWeights: Float32Array) {
  const n = refs.length / 3;
  const joints = new Uint16Array(n * 4);
  const weights = new Float32Array(n * 4);
  for (let v = 0; v < n; v++) {
    const acc = new Map<number, number>();
    for (let r = 0; r < 3; r++) {
      const w = refWeights[v * 3 + r];
      const b = refs[v * 3 + r];
      if (!w) continue;
      for (let k = 0; k < 4; k++) {
        const bw = baseWeights[b * 4 + k];
        if (!bw) continue;
        const j = baseJoints[b * 4 + k];
        acc.set(j, (acc.get(j) ?? 0) + bw * w);
      }
    }
    const top = [...acc].filter(([, w]) => w > 0.001).sort((a, b) => b[1] - a[1]).slice(0, 4);
    const total = top.reduce((s, [, w]) => s + w, 0) || 1;
    top.forEach(([j, w], k) => {
      joints[v * 4 + k] = j;
      weights[v * 4 + k] = w / total;
    });
    if (!top.length) weights[v * 4] = 1;
  }
  return { joints, weights };
}

function itemDeltas(baseDelta: Float32Array, refs: Uint32Array, refWeights: Float32Array) {
  const n = refs.length / 3;
  const out = new Float32Array(n * 3);
  for (let v = 0; v < n; v++) {
    for (let r = 0; r < 3; r++) {
      const w = refWeights[v * 3 + r];
      const b = refs[v * 3 + r] * 3;
      if (w) {
        for (let k = 0; k < 3; k++) out[v * 3 + k] += w * baseDelta[b + k];
      }
    }
  }
  return out;
}

export function loadKoreanBase(): Promise<LoadedBase> {
  if (BASE_PROMISE) return BASE_PROMISE;
  BASE_PROMISE = (async () => {
    const getJSON = (p: string) => fetchRetry(A + p).then(r => r.json());
    const getBin = (p: string) => fetchBin(A + p);
    const [baseInfo, baseBin, macroInfo, macroBin, rig, skinBin, faceInfo, faceBin, modInfo, modBin] = await Promise.all([
      getJSON('base.json'), getBin('base.bin'), getJSON('macros.json'), getBin('macros.bin'),
      getJSON('rig.json'), getBin('skin.bin'), getJSON('faces.json'), getBin('faces.bin'),
      getJSON('modifiers.json'), getBin('modifiers.bin'),
    ]);
    const N: number = baseInfo.vertexCount;
    for (const [bin, info] of [[baseBin, baseInfo], [macroBin, macroInfo], [skinBin, rig], [faceBin, faceInfo], [modBin, modInfo]] as const) {
      unplane(bin, info.layout);
    }
    const targets: Record<string, { idx: Uint32Array; d: Int16Array }> = {};
    for (const name of Object.keys(macroInfo.targets)) {
      if (macroInfo.layout[name + ':g']) targets[name] = sparseTarget(macroBin, macroInfo.layout, name);
    }
    for (const name of Object.keys(modInfo.targets)) {
      targets[name] = sparseTarget(modBin, modInfo.layout, name);
    }
    const faceShapes: Record<string, Float32Array> = {};
    for (const name of Object.keys(faceInfo.targets)) {
      const { idx, d } = sparseTarget(faceBin, faceInfo.layout, name);
      const dense = new Float32Array(N * 3);
      const s = faceInfo.quant / baseInfo.unitsPerMeter;
      for (let i = 0; i < idx.length; i++) {
        for (let k = 0; k < 3; k++) dense[idx[i] * 3 + k] = d[i * 3 + k] * s;
      }
      faceShapes[name] = dense;
    }
    return {
      N, rig, targets, faceShapes,
      modifiers: modInfo.modifiers,
      expressions: faceInfo.expressions,
      unitsPerMeter: baseInfo.unitsPerMeter,
      macro: macroInfo.macro,
      quant: macroInfo.quant,
      rest: view(baseBin, baseInfo.layout.positions),
      body: {
        source: view(baseBin, baseInfo.layout.source),
        uv: view(baseBin, baseInfo.layout.uv),
        indices: view(baseBin, baseInfo.layout.indices),
      },
      joints: view(skinBin, rig.layout.joints),
      weights: view(skinBin, rig.layout.weights),
    };
  })();
  BASE_PROMISE.catch(() => { BASE_PROMISE = null; });
  return BASE_PROMISE;
}

function loadItem(base: LoadedBase, id: string): Promise<LoadedItem> {
  if (!ITEM_CACHE.has(id)) {
    ITEM_CACHE.set(id, (async () => {
      const [info, bin] = await Promise.all([
        fetchRetry(`${A}items/${id}.json`).then(r => r.json()),
        fetchBin(`${A}items/${id}.bin`),
      ]);
      const L = info.layout;
      unplane(bin, L);
      const item: LoadedItem = {
        id,
        info,
        source: view(bin, L.source),
        uv: view(bin, L.uv),
        indices: view(bin, L.indices),
        refs: view(bin, L.refs),
        weights: view(bin, L.weights),
        offsets: view(bin, L.offsets),
        hides: view(bin, L.delete),
        skin: { joints: new Uint16Array(0), weights: new Float32Array(0) },
        faceShapes: {},
      };
      item.skin = itemSkin(base.joints, base.weights, item.refs, item.weights);
      // Only compute happy/smile morphs for face attachments (fast!)
      if (['low-poly', 'eyelashes01', 'teeth_front', 'tongue01'].includes(id) || id.startsWith('eyebrow')) {
        for (const k of ['mouthSmileLeft', 'mouthSmileRight', 'cheekSquintLeft', 'cheekSquintRight', 'eyeSquintLeft', 'eyeSquintRight']) {
          if (base.faceShapes[k]) item.faceShapes[k] = itemDeltas(base.faceShapes[k], item.refs, item.weights);
        }
      }
      return item;
    })());
    ITEM_CACHE.get(id)!.catch(() => ITEM_CACHE.delete(id));
  }
  return ITEM_CACHE.get(id)!;
}

// ---- Morphing & Korean Sculpting (exact port of builder.js) ----
function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function components(base: LoadedBase, name: string, value: number): [string, number][] {
  const out: [string, number][] = [];
  for (const p of base.macro.macrotargets[name].parts) {
    if (value > p.lowest && value < p.highest) {
      const pct = (value - p.lowest) / (p.highest - p.lowest);
      if (p.low) out.push([p.low, 1 - pct]);
      if (p.high) out.push([p.high, pct]);
    }
  }
  return out;
}

function morphBody(base: LoadedBase, body: KoreanAvatarPreset['body'], out: Float32Array, face: Record<string, number>) {
  out.set(base.rest);
  const c: Record<string, [string, number][]> = {
    gender: components(base, 'gender', body.gender),
    age: components(base, 'age', body.age),
    muscle: components(base, 'muscle', body.muscle),
    weight: components(base, 'weight', body.weight),
  };
  const raceSum = (body.race.african + body.race.asian + body.race.caucasian) || 1;
  const stack: [string, number][] = [];
  for (const [r, rw] of Object.entries(body.race)) {
    if (rw / raceSum <= 0.0001) continue;
    for (const [a, aw] of c.age) {
      for (const [g, gw] of c.gender) stack.push([`${r}-${g}-${a}`, (rw / raceSum) * gw * aw]);
    }
  }
  for (const [g, gw] of c.gender) {
    for (const [a, aw] of c.age) {
      for (const [mu, mw] of c.muscle) {
        for (const [we, ww] of c.weight) stack.push([`universal-${g}-${a}-${mu}-${we}`, gw * aw * mw * ww]);
      }
    }
  }
  for (const m of base.modifiers) {
    const v = face[m.id] ?? 0;
    for (const t of (v < 0 ? m.decr : m.incr) ?? []) {
      if (Math.abs(v) > 0.001) stack.push([t, Math.abs(v)]);
    }
  }
  for (const [name, w] of stack) {
    if (w <= 0.01 || !base.targets[name]) continue;
    const { idx, d } = base.targets[name];
    const s = w * base.quant;
    for (let i = 0; i < idx.length; i++) {
      const v = idx[i] * 3;
      out[v] += d[i * 3] * s;
      out[v + 1] += d[i * 3 + 1] * s;
      out[v + 2] += d[i * 3 + 2] * s;
    }
  }
}

function fitRig(rig: any, current: Float32Array) {
  const point = (end: any) => {
    const list: number[] = end.cube ? rig.cubes[end.cube] : end.mean;
    const p = new THREE.Vector3();
    for (const i of list) { p.x += current[i * 3]; p.y += current[i * 3 + 1]; p.z += current[i * 3 + 2]; }
    return p.divideScalar(list.length);
  };
  return {
    heads: rig.bones.map((b: any) => point(b.head)) as THREE.Vector3[],
    tails: rig.bones.map((b: any) => point(b.tail)) as THREE.Vector3[],
  };
}

function computeEffectiveBodyParams(
  preset: KoreanAvatarPreset,
  bodyFit: BodyFitProfile,
): KoreanAvatarPreset['body'] {
  const hM = Math.max(1.40, Math.min(2.05, (bodyFit.heightCm || preset.defaultHeightCm) / 100));
  const wKg = Math.max(38, Math.min(135, bodyFit.weightKg || preset.defaultWeightKg));
  const defH = preset.defaultHeightCm / 100;
  const defBmi = preset.defaultWeightKg / (defH * defH);
  const curBmi = wKg / (hM * hM);
  const bmiDelta = curBmi - defBmi;

  // Map BMI delta organically into MakeHuman's native whole-body weight & muscle blendshapes
  // so neck, shoulders, arms, torso, hips, thighs, and clothes stay 100% seamlessly connected!
  const weightShift = bmiDelta * 0.042;
  const effectiveWeight = Math.max(0.08, Math.min(0.94, preset.body.weight + weightShift));

  let muscleShift = bmiDelta * 0.008;
  if (bodyFit.shoulderType === 'broad') muscleShift += 0.09;
  else if (bodyFit.shoulderType === 'narrow') muscleShift -= 0.07;
  if (bodyFit.lowerBody === 'athletic') muscleShift += 0.07;
  else if (bodyFit.lowerBody === 'slim') muscleShift -= 0.06;
  const effectiveMuscle = Math.max(0.14, Math.min(0.88, preset.body.muscle + muscleShift));

  return {
    ...preset.body,
    weight: effectiveWeight,
    muscle: effectiveMuscle,
  };
}

function sculptBodyAndHeight(base: LoadedBase, current: Float32Array, preset: KoreanAvatarPreset, bodyFit: BodyFitProfile) {
  const { heads } = fitRig(base.rig, current);
  const byName: Record<string, number> = Object.fromEntries(base.rig.bones.map((b: any, i: number) => [b.name, i]));
  const hBone = (vrmName: string) => heads[byName[base.rig.humanoid[vrmName]]];

  const neckPos = hBone('neck');
  const headPos = hBone('head');
  const chestPos = hBone('chest');
  const hipsPos = hBone('hips');
  const leftUpArmPos = hBone('leftUpperArm');
  const leftEyePos = hBone('leftEye');
  const rightEyePos = hBone('rightEye');

  const neckY = neckPos.y;
  const chestY = chestPos.y;
  const pelvisY = hipsPos.y;
  const eyeY = (leftEyePos.y + rightEyePos.y) * 0.5;
  const eyeZ = (leftEyePos.z + rightEyePos.z) * 0.5;
  const waistY = 0.55 * pelvisY + 0.45 * chestY;
  const shoulderY = chestY + 0.55 * (neckY - chestY);
  const torsoHalfX = Math.max(1.35, Math.abs(leftUpArmPos.x) * 0.96);

  // Subtle user shoulder/lower-body adaptation on top of preset's sculpted silhouette
  const shAdj = bodyFit.shoulderType === 'broad' ? 1.05 : bodyFit.shoulderType === 'narrow' ? 0.95 : 1.0;
  const hipAdj = bodyFit.lowerBody === 'athletic' ? 1.05 : bodyFit.lowerBody === 'slim' ? 0.95 : 1.0;
  const shoulderScale = preset.bodySculpt.shoulderScale * shAdj;
  const waistScale = preset.bodySculpt.waistScale;
  const hipScale = preset.bodySculpt.hipScale * hipAdj;
  const targetM = Math.max(1.40, Math.min(2.05, (bodyFit.heightCm || preset.defaultHeightCm) / 100));
  // Keep head size realistic across 145cm~200cm so tall avatars don't get oversized skulls
  const headHeightComp = Math.pow(preset.targetHeight / targetM, 0.32);
  const headScale = Math.max(0.92, Math.min(1.16, preset.headScale * headHeightComp));
  const fs = preset.faceSculpt;

  const mouthY = eyeY - 0.64;
  const chinY = eyeY - 1.02;
  for (let v = 0; v < base.N; v++) {
    let x = current[v * 3], y = current[v * 3 + 1], z = current[v * 3 + 2];
    if (y > neckY - 0.1 && z > headPos.z - 0.1) {
      if (fs.midfaceLift) {
        const wBelowEye = smoothstep(eyeY - 0.18, eyeY - 0.55, y);
        const wAboveNeck = smoothstep(neckY - 0.15, chinY + 0.15, y);
        const wFront = smoothstep(headPos.z - 0.2, headPos.z + 0.5, z);
        y += fs.midfaceLift * wBelowEye * wAboveNeck * wFront;
      }
      if (fs.jawSlim) {
        const dy = (y - (mouthY - 0.12)) / 0.42;
        const wy = Math.exp(-dy * dy);
        const wFront = smoothstep(headPos.z - 0.3, headPos.z + 0.35, z);
        x *= 1.0 - fs.jawSlim * wy * wFront;
      }
      if (fs.lipRecess) {
        const dx = x / 0.32;
        const dy = (y - (mouthY - 0.04)) / 0.18;
        const wLip = Math.exp(-(dx * dx + dy * dy)) * smoothstep(eyeZ - 0.1, eyeZ + 0.35, z);
        z -= fs.lipRecess * wLip;
      }
      const dxCorner = (Math.abs(x) - 0.23) / 0.12;
      const dyCorner = (y - mouthY) / 0.12;
      const wCorner = Math.exp(-(dxCorner * dxCorner + dyCorner * dyCorner)) * smoothstep(eyeZ - 0.1, eyeZ + 0.25, z);
      y += 0.014 * wCorner;

      current[v * 3] = x;
      current[v * 3 + 1] = y;
      current[v * 3 + 2] = z;
    }
  }

  // Arm-isolated torso sculpting: waist/hip never warp hanging forearms/hands,
  // and shoulder widening shifts outer arms rigidly so elbows/wrists stay 100% aligned!
  const shoulderDelta = (shoulderScale - 1) * torsoHalfX;
  for (let v = 0; v < base.N; v++) {
    const x = current[v * 3], y = current[v * 3 + 1], z = current[v * 3 + 2];
    const absX = Math.abs(x);
    const signX = x >= 0 ? 1 : -1;

    // Mask out outstretched A-pose arms (|x| > torsoHalfX) from waist/hip sculpting
    const torsoMask = 1 - smoothstep(torsoHalfX * 0.92, torsoHalfX * 1.38, absX);
    const armMask = 1 - torsoMask;

    const dw = (y - waistY) / 1.35;
    const ww = Math.exp(-dw * dw) * torsoMask;
    const dh = (y - (pelvisY - 0.3)) / 1.55;
    const wh = Math.exp(-dh * dh) * torsoMask;
    const ds = (y - shoulderY) / 1.65;
    const ws = Math.exp(-ds * ds) * (1 - smoothstep(neckY - 0.2, neckY + 0.45, y));

    // Inside torso: smooth multiplicative scale; outside shoulder joint (arms): rigid lateral shift
    const sxTorso = 1 + (waistScale - 1) * ww + (hipScale - 1) * wh + (shoulderScale - 1) * ws * torsoMask;
    const armRigidShift = signX * shoulderDelta * armMask * smoothstep(pelvisY - 1.5, chestY + 0.5, y) * (1 - smoothstep(neckY - 0.1, neckY + 0.5, y));
    const sz = 1 + (waistScale - 1) * ww * 0.78 + (hipScale - 1) * wh * 0.82 + (shoulderScale - 1) * ws * torsoMask * 0.42;

    current[v * 3] = x * sxTorso + armRigidShift;
    current[v * 3 + 2] = z * sz;
  }

  if (Math.abs(headScale - 1.0) > 1e-4) {
    const pivotY = neckY + 0.15;
    const pivotZ = headPos.z;
    for (let v = 0; v < base.N; v++) {
      const x = current[v * 3], y = current[v * 3 + 1], z = current[v * 3 + 2];
      const w = smoothstep(neckY - 0.15, neckY + 0.90, y);
      if (w <= 0) continue;
      const s = 1 + (headScale - 1) * w;
      current[v * 3] = x * s;
      current[v * 3 + 1] = pivotY + (y - pivotY) * s;
      current[v * 3 + 2] = pivotZ + (z - pivotZ) * s;
    }
  }

  // Exact height scaling to user's heightCm (or preset's default height)
  let minY = Infinity, maxY = -Infinity;
  for (let r = 0; r < base.body.source.length; r++) {
    const y = current[base.body.source[r] * 3 + 1];
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const curHeightM = (maxY - minY) / base.unitsPerMeter;
  const hScale = targetM / curHeightM;
  for (let v = 0; v < base.N; v++) {
    current[v * 3] *= hScale;
    current[v * 3 + 1] = minY + (current[v * 3 + 1] - minY) * hScale;
    current[v * 3 + 2] *= hScale;
  }

  // C1-smooth torso/leg proportion warp or custom inseam calibration (preserving exact height & arm integrity!)
  const tlRatio = Number(bodyFit.torsoLegRatio ?? 0);
  const customInseam = bodyFit.customInseamCm;
  if (Math.abs(tlRatio) >= 0.05 || (customInseam && customInseam >= 55 && customInseam <= 108)) {
    const totalSpan = (maxY - minY) * hScale;
    const crotchRawRel = totalSpan * (preset.isFemale ? 0.458 : 0.453);
    const neckRawRel = totalSpan * 0.825;
    let crotchTargetRel = crotchRawRel;
    if (customInseam && customInseam >= 55 && customInseam <= 108) {
      crotchTargetRel = Math.max(totalSpan * 0.37, Math.min(totalSpan * 0.53, (customInseam / 100) * base.unitsPerMeter));
    } else {
      const shiftCm = -tlRatio * 1.1;
      crotchTargetRel = Math.max(totalSpan * 0.38, Math.min(totalSpan * 0.52, crotchRawRel + (shiftCm / 100) * base.unitsPerMeter));
    }
    const deltaCrotch = crotchTargetRel - crotchRawRel;
    const scaledArmCutX = torsoHalfX * hScale * 1.05;

    // Smooth C1 bump peaking at crotchRawRel, smoothly vanishing at floor (0) and neck (neckRawRel)
    // so there is ZERO kink/crease at pelvis or neck, and head/neck remain undistorted!
    const warpShift = (yRel: number) => {
      if (yRel <= 0 || yRel >= neckRawRel) return 0;
      if (yRel <= crotchRawRel) {
        const u = yRel / Math.max(0.1, crotchRawRel);
        return deltaCrotch * (u * u * (3 - 2 * u));
      }
      const u = (yRel - crotchRawRel) / Math.max(0.1, neckRawRel - crotchRawRel);
      return deltaCrotch * (1 - u * u * (3 - 2 * u));
    };

    // For outer arms (|x| > scaledArmCutX), apply a smooth uniform shoulder-anchored shift
    // so hands/forearms never stretch or bend relative to the torso!
    const armAnchorShift = warpShift(totalSpan * 0.72) * 0.65;
    for (let v = 0; v < base.N; v++) {
      const absX = Math.abs(current[v * 3]);
      const yRel = current[v * 3 + 1] - minY;
      const wArm = smoothstep(scaledArmCutX * 0.92, scaledArmCutX * 1.32, absX) * smoothstep(totalSpan * 0.35, totalSpan * 0.52, yRel);
      const shift = warpShift(yRel) * (1 - wArm) + armAnchorShift * wArm;
      current[v * 3 + 1] = minY + yRel + shift;
    }
  }
}

/** Relaxed fashion lookbook standing pose (arms gently down beside body, matching lineup_all6.png!). */
function relaxedStandingMatrices(rig: any, heads: THREE.Vector3[]) {
  const matrices = rig.bones.map(() => new THREE.Matrix4());
  const index: Record<string, number> = Object.fromEntries(rig.bones.map((b: any, i: number) => [b.name, i]));

  const applyBoneRot = (boneName: string, euler: THREE.Euler) => {
    const i = index[boneName];
    if (i === undefined) return;
    const h = heads[i].clone().applyMatrix4(matrices[i]);
    const q = new THREE.Quaternion().setFromEuler(euler);
    const turn = new THREE.Matrix4()
      .makeTranslation(h.x, h.y, h.z)
      .multiply(new THREE.Matrix4().makeRotationFromQuaternion(q))
      .multiply(new THREE.Matrix4().makeTranslation(-h.x, -h.y, -h.z));
    const moved = rig.bones.map(() => false);
    rig.bones.forEach((b: any, j: number) => {
      moved[j] = j === i || (b.parent >= 0 && moved[b.parent]);
    });
    moved.forEach((m: boolean, j: number) => {
      if (m) matrices[j].premultiply(turn);
    });
  };

  // MakeHuman rest pose is ~45 deg A-pose; lowering upperarm by ~26 deg gives a sleek natural standing pose!
  applyBoneRot('upperarm_l', new THREE.Euler(0.04, 0, -0.46));
  applyBoneRot('upperarm_r', new THREE.Euler(0.04, 0, 0.46));
  applyBoneRot('lowerarm_l', new THREE.Euler(0.08, 0.10, -0.06));
  applyBoneRot('lowerarm_r', new THREE.Euler(0.08, -0.10, 0.06));
  return matrices;
}

function skinPositions(positions: Float32Array, joints: Uint16Array, weights: Float32Array, matrices: THREE.Matrix4[]) {
  const out = new Float32Array(positions.length);
  const e = matrices.map(m => m.elements);
  for (let v = 0; v < positions.length / 3; v++) {
    const x = positions[v * 3], y = positions[v * 3 + 1], z = positions[v * 3 + 2];
    let ox = 0, oy = 0, oz = 0;
    for (let k = 0; k < 4; k++) {
      const w = weights[v * 4 + k];
      if (!w) continue;
      const m = e[joints[v * 4 + k]];
      ox += w * (m[0] * x + m[4] * y + m[8] * z + m[12]);
      oy += w * (m[1] * x + m[5] * y + m[9] * z + m[13]);
      oz += w * (m[2] * x + m[6] * y + m[10] * z + m[14]);
    }
    out[v * 3] = ox;
    out[v * 3 + 1] = oy;
    out[v * 3 + 2] = oz;
  }
  return out;
}

function smoothNormals(positions: Float32Array, source: Uint32Array, indices: Uint32Array) {
  const acc = new Float32Array(positions.length);
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  for (let i = 0; i < indices.length; i += 3) {
    const ia = source[indices[i]] * 3;
    const ib = source[indices[i + 1]] * 3;
    const ic = source[indices[i + 2]] * 3;
    a.fromArray(positions, ia);
    b.fromArray(positions, ib).sub(a);
    c.fromArray(positions, ic).sub(a);
    b.cross(c);
    for (const v of [ia, ib, ic]) { acc[v] += b.x; acc[v + 1] += b.y; acc[v + 2] += b.z; }
  }
  for (let v = 0; v < acc.length; v += 3) {
    const l = Math.hypot(acc[v], acc[v + 1], acc[v + 2]);
    if (l > 0) { acc[v] /= l; acc[v + 1] /= l; acc[v + 2] /= l; } else acc[v + 1] = 1;
  }
  return acc;
}

function fitItem(item: LoadedItem, current: Float32Array) {
  const out = new Float32Array(item.info.vertexCount * 3);
  const sc = item.info.scale;
  const axisScale = (axis: string, k: number) =>
    sc[axis] ? Math.abs(current[sc[axis][0] * 3 + k] - current[sc[axis][1] * 3 + k]) / sc[axis][2] : 1;
  const s = [axisScale('x', 0), axisScale('y', 1), axisScale('z', 2)];
  const { refs, weights: w, offsets: o } = item;
  for (let i = 0; i < item.info.vertexCount; i++) {
    const r0 = refs[i * 3] * 3, r1 = refs[i * 3 + 1] * 3, r2 = refs[i * 3 + 2] * 3;
    const w0 = w[i * 3], w1 = w[i * 3 + 1], w2 = w[i * 3 + 2];
    for (let k = 0; k < 3; k++) {
      out[i * 3 + k] = w0 * current[r0 + k] + w1 * current[r1 + k] + w2 * current[r2 + k] + o[i * 3 + k] * s[k];
    }
  }
  return out;
}

function raiseAlongSkin(item: LoadedItem, fitted: Float32Array, normals: Float32Array, h: number) {
  if (!h) return;
  const { refs, weights } = item;
  for (let v = 0; v < item.info.vertexCount; v++) {
    let nx = 0, ny = 0, nz = 0;
    for (let k = 0; k < 3; k++) {
      const w = weights[v * 3 + k], r = refs[v * 3 + k] * 3;
      nx += w * normals[r]; ny += w * normals[r + 1]; nz += w * normals[r + 2];
    }
    const nl = Math.hypot(nx, ny, nz) || 1; nx /= nl; ny /= nl; nz /= nl;
    const tx = -ny * nx, ty = 1 - ny * ny, tz = -ny * nz;
    const tl = Math.hypot(tx, ty, tz) || 1;
    fitted[v * 3] += (h * tx) / tl;
    fitted[v * 3 + 1] += (h * ty) / tl;
    fitted[v * 3 + 2] += (h * tz) / tl;
  }
}

function inflate(item: LoadedItem, fitted: Float32Array, indices: Uint32Array, d: number) {
  if (!d) return;
  const n = smoothNormals(fitted, item.source, indices);
  for (let i = 0; i < fitted.length; i++) fitted[i] += n[i] * d;
}

function tuckBottomUnderTop(
  bottomItem: LoadedItem,
  bottomFitted: Float32Array,
  bottomIndices: Uint32Array,
  topItemRef: LoadedItem,
  topFitted: Float32Array,
  topIndices: Uint32Array,
) {
  // Compute hem STRICTLY over the active visible triangles of the top (ignoring hidden trousers/shoes in multi-piece suits!)
  let hem = Infinity;
  const topSrc = topItemRef.source;
  for (let i = 0; i < topIndices.length; i++) {
    const sv = topSrc[topIndices[i]];
    const y = topFitted[sv * 3 + 1];
    if (y < hem) hem = y;
  }
  if (!Number.isFinite(hem)) return;
  hem -= 0.06;
  const n = smoothNormals(bottomFitted, bottomItem.source, bottomIndices);
  const visited = new Uint8Array(bottomItem.info.vertexCount);
  const botSrc = bottomItem.source;
  for (let i = 0; i < bottomIndices.length; i++) {
    const v = botSrc[bottomIndices[i]];
    if (visited[v]) continue;
    visited[v] = 1;
    const t = Math.min(1, Math.max(0, (bottomFitted[v * 3 + 1] - hem) / 0.24));
    if (t > 0) {
      // Gentle inward tuck (0.11 dm = ~1.1cm) right at waistband only, preserving natural hip/thigh silhouette
      const pull = 0.11 * t * t * (3 - 2 * t);
      for (let k = 0; k < 3; k++) bottomFitted[v * 3 + k] -= n[v * 3 + k] * pull;
    }
  }
}

/** Connected-component index slicing for multi-piece suits (e.g. jacket-only, shirt-only, jeans-only, low-top shoes-only). */
function getComponentIndices(item: LoadedItem, compSpec?: number[]): Uint32Array {
  if (!compSpec || !compSpec.length) return item.indices;
  const key = compSpec.join(',');
  if (!item.compIndices) item.compIndices = new Map();
  const cached = item.compIndices.get(key);
  if (cached) return cached;

  const n = item.info.vertexCount;
  const parent = new Int32Array(n);
  for (let i = 0; i < n; i++) parent[i] = i;
  const find = (a: number) => {
    while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; }
    return a;
  };
  const union = (a: number, b: number) => {
    const ra = find(a), rb = find(b);
    if (ra !== rb) parent[ra] = rb;
  };
  const src = item.source;
  const idx = item.indices;
  for (let i = 0; i < idx.length; i += 3) {
    const a = src[idx[i]], b = src[idx[i + 1]], c = src[idx[i + 2]];
    union(a, b);
    union(a, c);
  }
  const counts = new Map<number, number>();
  for (let v = 0; v < n; v++) {
    const r = find(v);
    counts.set(r, (counts.get(r) ?? 0) + 1);
  }
  const sortedRoots = [...counts.entries()].sort((a, b) => b[1] - a[1]).map(([r]) => r);
  const wanted = new Set(compSpec.map(c => sortedRoots[c]).filter(r => r !== undefined));

  const kept: number[] = [];
  for (let i = 0; i < idx.length; i += 3) {
    if (wanted.has(find(src[idx[i]]))) {
      kept.push(idx[i], idx[i + 1], idx[i + 2]);
    }
  }
  const out = new Uint32Array(kept);
  item.compIndices.set(key, out);
  return out;
}

function visibleBodyIndices(base: LoadedBase, wornEntries: { item: LoadedItem; fullHides: boolean }[]): Uint32Array {
  const hidden = new Uint8Array(base.N);
  for (const { item, fullHides } of wornEntries) {
    if (!fullHides) continue;
    for (let i = 0; i < item.hides.length; i++) hidden[item.hides[i]] = 1;
  }
  const { source, indices } = base.body;
  const out: number[] = [];
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i], b = indices[i + 1], c = indices[i + 2];
    if (!hidden[source[a]] && !hidden[source[b]] && !hidden[source[c]]) out.push(a, b, c);
  }
  return new Uint32Array(out);
}

// ---- Garment Mapping: FITSCENE Garment -> 3D Mesh + Component + Poly Haven PBR Fabric ----
export type FabricKind = 'cotton' | 'denim' | 'knit' | 'wool' | 'nylon' | 'leather' | 'corduroy';

interface GarmentMeshSpec {
  slot: 'top' | 'bottom' | 'outer' | 'shoes';
  itemId: string;
  comps?: number[];
  fabric: FabricKind;
  inflate: number;
  fullHides: boolean;
}

export function selectGarmentSpec(g: Garment, isFemale: boolean): GarmentMeshSpec {
  const text = `${g.name || ''} ${g.material || ''}`.toLowerCase();

  let fabric: FabricKind = 'cotton';
  if (/데님|청바지|진|denim|jean/.test(text)) fabric = 'denim';
  else if (/가죽|레더|로퍼|더비|부츠|구두|leather|boot|loafer/.test(text)) fabric = 'leather';
  else if (/바람막이|나일론|패딩|기능성|트랙|윈드|폴리|nylon|wind/.test(text)) fabric = 'nylon';
  else if (/코듀로이|골덴|corduroy/.test(text)) fabric = 'corduroy';
  else if (/니트|스웨터|캐시미어|후드|맨투맨|스웻|플리스|knit|sweater|hoodie|fleece/.test(text)) fabric = 'knit';
  else if (/울|코트|슬랙스|블레이저|재킷|자켓|트렌치|발마칸|수트|wool|coat|blazer|slacks/.test(text)) fabric = 'wool';

  if (g.category === '반팔') {
    if (/폴로|카라|피케|polo/.test(text)) {
      return { slot: 'top', itemId: 'namuhekam_male_polo_shirt', fabric, inflate: 0.10, fullHides: true };
    }
    return { slot: 'top', itemId: 'toigo_basic_tucked_t-shirt', fabric, inflate: 0.10, fullHides: true };
  }
  if (g.category === '긴팔') {
    if (/셔츠|남방|옥스포드|블라우스|shirt|blouse/.test(text)) {
      return { slot: 'top', itemId: 'male_casualsuit03', comps: [0], fabric, inflate: 0.08, fullHides: false };
    }
    if (/후드|맨투맨|스웻|스웨트|hoodie|sweat/.test(text)) {
      return { slot: 'top', itemId: 'male_casualsuit02', comps: [0], fabric: fabric === 'cotton' ? 'knit' : fabric, inflate: 0.11, fullHides: false };
    }
    return { slot: 'top', itemId: 'toigo_fisherman_sweater', fabric: fabric === 'cotton' && g.warmth >= 3 ? 'knit' : fabric, inflate: 0.12, fullHides: true };
  }
  if (g.category === '아우터') {
    if (/패딩|푸퍼|다운|웰론|구스|덕다운|puffer|down|padded/.test(text)) {
      return { slot: 'outer', itemId: 'male_casualsuit05', comps: [0, 3], fabric: fabric === 'cotton' ? 'nylon' : fabric, inflate: 0.16, fullHides: false };
    }
    if (/바람막이|윈드|트랙|아노락|우븐|후드|집업|점퍼|블루종|쉘|wind|track|anorak|shell|zip/.test(text)) {
      return { slot: 'outer', itemId: 'male_casualsuit02', comps: [0], fabric: fabric === 'cotton' ? 'nylon' : fabric, inflate: 0.14, fullHides: false };
    }
    if (/코트|블레이저|재킷|자켓|트렌치|발마칸|수트|가디건|blazer|coat|jacket|trench|cardigan/.test(text)) {
      return { slot: 'outer', itemId: 'male_casualsuit03', comps: [0], fabric: fabric === 'cotton' ? 'wool' : fabric, inflate: 0.15, fullHides: false };
    }
    return { slot: 'outer', itemId: 'male_casualsuit02', comps: [0], fabric: fabric === 'cotton' ? 'nylon' : fabric, inflate: 0.14, fullHides: false };
  }
  if (g.category === '긴바지') {
    if (/데님|청바지|진|denim|jean/.test(text)) {
      return { slot: 'bottom', itemId: 'male_casualsuit06', comps: [1], fabric: 'denim', inflate: 0.03, fullHides: false };
    }
    if (/카고|cargo/.test(text)) {
      return { slot: 'bottom', itemId: 'cortu_cargo_pants', fabric, inflate: 0.04, fullHides: true };
    }
    return { slot: 'bottom', itemId: 'toigo_wool_pants', fabric: fabric === 'cotton' ? 'wool' : fabric, inflate: 0.03, fullHides: true };
  }
  if (g.category === '반바지') {
    return { slot: 'bottom', itemId: 'cortu_jeans_shorts', fabric, inflate: 0.03, fullHides: true };
  }
  if (g.category === '치마') {
    if (/롱|맥시|플리츠|long|maxi/.test(text)) {
      return { slot: 'bottom', itemId: 'toigo_long_full_skirt', fabric, inflate: 0.04, fullHides: true };
    }
    return { slot: 'bottom', itemId: 'toigo_tiered_mini_skirt', fabric, inflate: 0.04, fullHides: true };
  }
  if (g.category === '신발') {
    if (/부츠|워커|boot/.test(text)) {
      return { slot: 'shoes', itemId: isFemale ? 'toigo_ankle_boots_female' : 'toigo_ankle_boots_male', fabric: 'leather', inflate: 0.0, fullHides: true };
    }
    if (/로퍼|더비|구두|옥스포드|loafer|derby/.test(text)) {
      return { slot: 'shoes', itemId: 'shoes04', comps: [0, 1], fabric: 'leather', inflate: 0.0, fullHides: false };
    }
    return { slot: 'shoes', itemId: 'shoes05', comps: [0, 1], fabric: /가죽|레더/.test(text) ? 'leather' : 'cotton', inflate: 0.0, fullHides: false };
  }
  return { slot: 'top', itemId: 'toigo_fisherman_sweater', fabric, inflate: 0.12, fullHides: true };
}

// ---- Texture helpers (hair recoloring + Poly Haven PBR + pattern overlay + Real Garment Photo UV Projection) ----
const TEX_LOADER = new THREE.TextureLoader();
const SHARED_TEX_CACHE = new Map<string, Promise<THREE.Texture>>();
const RECOLORED_TEX_CACHE = new Map<string, Promise<THREE.CanvasTexture>>();
const GARMENT_PHOTO_TEX_CACHE = new Map<string, Promise<THREE.CanvasTexture | null>>();

function resolveGarmentImageFetchUrl(rawImg: string, category = ''): string {
  const s = (rawImg || '').trim();
  if (!s) return '';
  if (s.startsWith('data:image/') || s.startsWith('/')) return s;
  if (s.startsWith('http://') || s.startsWith('https://')) {
    const catParam = category ? `&category=${encodeURIComponent(category)}` : '';
    return `/api/proxy/image?cutout=1&v=3${catParam}&url=${encodeURIComponent(s)}`;
  }
  return '';
}

function loadGarmentPhotoTexture(rawImg: string, baseHex: string, category = ''): Promise<THREE.CanvasTexture | null> {
  const fetchUrl = resolveGarmentImageFetchUrl(rawImg, category);
  if (!fetchUrl) return Promise.resolve(null);
  const key = `${fetchUrl.slice(0, 160)}|${fetchUrl.length}|${baseHex}`;
  const hit = GARMENT_PHOTO_TEX_CACHE.get(key);
  if (hit) return hit;

  const p = (async (): Promise<THREE.CanvasTexture | null> => {
    try {
      let srcUrl = fetchUrl;
      let revokeAfter = false;
      if (fetchUrl.startsWith('/api/proxy/image')) {
        const resp = await fetch(fetchUrl);
        // 204 means image was a model portrait where garment couldn't be isolated — use crisp PBR fabric instead!
        if (!resp.ok || resp.status === 204) return null;
        const blob = await resp.blob();
        if (!blob || blob.size < 64) return null;
        srcUrl = URL.createObjectURL(blob);
        revokeAfter = true;
      }

      const img = await new Promise<HTMLImageElement | null>(resolve => {
        const el = new Image();
        el.crossOrigin = 'anonymous';
        el.onload = () => resolve(el);
        el.onerror = () => resolve(null);
        el.src = srcUrl;
      });
      if (revokeAfter) URL.revokeObjectURL(srcUrl);
      if (!img || (img.naturalWidth || 0) < 16 || (img.naturalHeight || 0) < 16) return null;

      const size = 512;
      const tmp = document.createElement('canvas');
      tmp.width = img.naturalWidth || 256;
      tmp.height = img.naturalHeight || 256;
      const tctx = tmp.getContext('2d');
      if (!tctx) return null;
      tctx.drawImage(img, 0, 0);

      // Find tight bounding box of opaque foreground pixels so the garment fills [0.06..0.94] UV cleanly
      let minX = 0, minY = 0, maxX = tmp.width - 1, maxY = tmp.height - 1;
      try {
        const data = tctx.getImageData(0, 0, tmp.width, tmp.height).data;
        let bx0 = tmp.width, by0 = tmp.height, bx1 = 0, by1 = 0, count = 0;
        for (let y = 0; y < tmp.height; y += 2) {
          for (let x = 0; x < tmp.width; x += 2) {
            const a = data[(y * tmp.width + x) * 4 + 3];
            if (a > 28) {
              if (x < bx0) bx0 = x;
              if (x > bx1) bx1 = x;
              if (y < by0) by0 = y;
              if (y > by1) by1 = y;
              count++;
            }
          }
        }
        if (count > 30 && bx1 > bx0 + 8 && by1 > by0 + 8) {
          minX = bx0; minY = by0; maxX = bx1; maxY = by1;
        }
      } catch {
        // fallback to full image bounds
      }

      const c = document.createElement('canvas');
      c.width = size;
      c.height = size;
      const ctx = c.getContext('2d');
      if (!ctx) return null;

      // Fill base canvas with garment's real dominant color so side seams/transparent corners blend naturally
      ctx.fillStyle = baseHex || '#2c2f36';
      ctx.fillRect(0, 0, size, size);

      const sw = Math.max(1, maxX - minX + 1);
      const sh = Math.max(1, maxY - minY + 1);
      const pad = Math.round(size * 0.04);
      const avail = size - pad * 2;
      // Draw slightly stretched to fill garment UV silhouette cleanly so chest/hem/sleeves align 1:1
      ctx.drawImage(tmp, minX, minY, sw, sh, pad, pad, avail, avail);

      const tex = new THREE.CanvasTexture(c);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = 4;
      tex.needsUpdate = true;
      return tex;
    } catch {
      return null;
    }
  })();

  GARMENT_PHOTO_TEX_CACHE.set(key, p);
  return p;
}

function applyGarmentPlanarProjectionUVs(geo: THREE.BufferGeometry) {
  const pos = geo.getAttribute('position') as THREE.BufferAttribute | undefined;
  const norm = geo.getAttribute('normal') as THREE.BufferAttribute | undefined;
  const uv = geo.getAttribute('uv') as THREE.BufferAttribute | undefined;
  if (!pos || !uv) return;

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const spanX = Math.max(1.0, maxX - minX);
  const spanY = Math.max(1.0, maxY - minY);

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    // Front view X maps left-to-right cleanly onto U=[0.05..0.95], Y maps bottom-to-top onto V=[0.05..0.95]
    let u = 0.05 + ((x - minX) / spanX) * 0.90;
    const v = 0.05 + ((y - minY) / spanY) * 0.90;
    // Gently pull side-facing seam vertices inward so underarm/side edges sample real garment fabric tone
    if (norm && Math.abs(norm.getX(i)) > 0.78) {
      u = u < 0.5 ? Math.max(0.08, u + 0.03) : Math.min(0.92, u - 0.03);
    }
    uv.setXY(i, u, v);
  }
  uv.needsUpdate = true;
}

function resolveGarmentCmTargets(
  g: Garment,
  lm: AnnyLandmarksCm,
  isBottom: boolean,
): Record<string, number> | null {
  if (g.measurements && Object.values(g.measurements).some(v => typeof v === 'number' && v > 0)) {
    return g.measurements;
  }
  const text = `${g.name || ''} ${g.fitStyle || ''}`.toLowerCase();
  const fs = g.fitStyle
    || (/크롭|숏|crop|short/.test(text) ? 'crop'
      : /와이드|벌룬|배기|wide|balloon/.test(text) ? 'wide'
        : /오버핏|오버사이즈|박시|oversiz/.test(text) ? 'oversized'
          : /세미오버|릴렉스|semi_over/.test(text) ? 'semi_over'
            : /슬림|스키니|타이트|slim|skinny/.test(text) ? 'slim' : 'regular');

  if (fs === 'regular') return null;
  if (!isBottom) {
    const stdLen = Math.max(54, lm.hps.y - lm.hip_mid_y);
    const stdSh = lm.shoulder_width_cm + 2.5;
    const stdChest = lm.chest_half_w * 2 + 7.5;
    if (fs === 'crop') return { length: Math.round(stdLen - 8), shoulder: Math.round(stdSh), chest: Math.round(stdChest) };
    if (fs === 'slim') return { length: Math.round(stdLen - 2), shoulder: Math.round(stdSh - 1.5), chest: Math.round(stdChest - 3.5) };
    if (fs === 'semi_over') return { length: Math.round(stdLen + 2.5), shoulder: Math.round(stdSh + 2.8), chest: Math.round(stdChest + 4.5) };
    if (fs === 'oversized' || fs === 'wide') return { length: Math.round(stdLen + 5.0), shoulder: Math.round(stdSh + 5.0), chest: Math.round(stdChest + 8.5) };
  } else {
    const stdLen = Math.max(84, lm.waist_y - Math.max(3, lm.ankle_y - 1));
    const stdThigh = lm.thigh_half_w * 2 + 4.5;
    const stdHem = lm.ankle_half_w * 2 + 6.5;
    if (fs === 'crop') return { length: Math.round(stdLen - 8), thigh: Math.round(stdThigh), hem: Math.round(stdHem) };
    if (fs === 'slim') return { length: Math.round(stdLen - 1), thigh: Math.round(stdThigh - 2.0), hem: Math.round(stdHem - 3.0) };
    if (fs === 'wide' || fs === 'oversized') return { length: Math.round(stdLen + 2), thigh: Math.round(stdThigh + 6.0), hem: Math.round(stdHem + 8.5) };
    if (fs === 'semi_over') return { length: Math.round(stdLen + 1), thigh: Math.round(stdThigh + 3.0), hem: Math.round(stdHem + 4.0) };
  }
  return null;
}

function loadTextureAsync(url: string, opts: { srgb?: boolean; repeat?: number; flipY?: boolean } = {}): Promise<THREE.Texture> {
  const flip = opts.flipY !== undefined ? opts.flipY : true;
  const key = `${url}|${opts.srgb ? 1 : 0}|${opts.repeat || 1}|${flip ? 1 : 0}`;
  const hit = SHARED_TEX_CACHE.get(key);
  if (hit) return hit;
  const p = TEX_LOADER.loadAsync(url).then(tex => {
    if (opts.srgb) tex.colorSpace = THREE.SRGBColorSpace;
    tex.flipY = flip;
    tex.anisotropy = 4;
    if (opts.repeat && opts.repeat > 1) {
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.repeat.set(opts.repeat, opts.repeat);
    }
    tex.needsUpdate = true;
    return tex;
  });
  SHARED_TEX_CACHE.set(key, p);
  p.catch(() => SHARED_TEX_CACHE.delete(key));
  return p;
}

function loadRecoloredHairTexture(url: string, colorHex: string, mult: number): Promise<THREE.CanvasTexture> {
  const key = `${url}|${colorHex}|${mult}`;
  const hit = RECOLORED_TEX_CACHE.get(key);
  if (hit) return hit;
  const p = (async () => {
    const blob = await (await fetchRetry(url)).blob();
    const bmp = await createImageBitmap(blob);
    const canvas = document.createElement('canvas');
    canvas.width = Math.min(1024, bmp.width);
    canvas.height = Math.min(1024, bmp.height);
    const ctx = canvas.getContext('2d')!;
    ctx.drawImage(bmp, 0, 0, canvas.width, canvas.height);
    const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const src = imgData.data;
    const target = new THREE.Color(colorHex).multiplyScalar(mult);
    const tr = Math.pow(target.r, 1 / 2.2) * 255;
    const tg = Math.pow(target.g, 1 / 2.2) * 255;
    const tb = Math.pow(target.b, 1 / 2.2) * 255;
    let sum = 0, count = 0;
    for (let i = 0; i < src.length; i += 4) {
      if (src[i + 3] > 128) { sum += 0.3 * src[i] + 0.59 * src[i + 1] + 0.11 * src[i + 2]; count++; }
    }
    const mean = sum / Math.max(count, 1) || 1;
    for (let i = 0; i < src.length; i += 4) {
      const l = Math.pow((0.3 * src[i] + 0.59 * src[i + 1] + 0.11 * src[i + 2]) / mean, 0.85);
      src[i] = Math.min(255, tr * l);
      src[i + 1] = Math.min(255, tg * l);
      src[i + 2] = Math.min(255, tb * l);
    }
    ctx.putImageData(imgData, 0, 0);
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.flipY = true;
    tex.needsUpdate = true;
    return tex;
  })();
  RECOLORED_TEX_CACHE.set(key, p);
  p.catch(() => RECOLORED_TEX_CACHE.delete(key));
  return p;
}

const FABRIC_PBR: Record<FabricKind, { repeat: number; normalScale: number; roughness: number; metalness: number; sheen: number; sheenRoughness: number; clearcoat: number; clearcoatRoughness: number }> = {
  cotton: { repeat: 5.0, normalScale: 0.55, roughness: 0.88, metalness: 0.0, sheen: 0.36, sheenRoughness: 0.82, clearcoat: 0.0, clearcoatRoughness: 0.6 },
  denim: { repeat: 5.5, normalScale: 0.85, roughness: 0.86, metalness: 0.02, sheen: 0.25, sheenRoughness: 0.78, clearcoat: 0.0, clearcoatRoughness: 0.6 },
  knit: { repeat: 5.5, normalScale: 1.05, roughness: 0.94, metalness: 0.0, sheen: 0.62, sheenRoughness: 0.88, clearcoat: 0.0, clearcoatRoughness: 0.6 },
  wool: { repeat: 5.2, normalScale: 0.72, roughness: 0.88, metalness: 0.0, sheen: 0.45, sheenRoughness: 0.84, clearcoat: 0.0, clearcoatRoughness: 0.6 },
  nylon: { repeat: 6.0, normalScale: 0.36, roughness: 0.44, metalness: 0.05, sheen: 0.20, sheenRoughness: 0.45, clearcoat: 0.22, clearcoatRoughness: 0.48 },
  leather: { repeat: 4.5, normalScale: 0.62, roughness: 0.36, metalness: 0.04, sheen: 0.12, sheenRoughness: 0.40, clearcoat: 0.32, clearcoatRoughness: 0.35 },
  corduroy: { repeat: 6.0, normalScale: 0.95, roughness: 0.90, metalness: 0.0, sheen: 0.55, sheenRoughness: 0.82, clearcoat: 0.0, clearcoatRoughness: 0.6 },
};

function makePatternTexture(hex: string, pattern: string): THREE.CanvasTexture | null {
  if (!pattern || pattern === '무지') return null;
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d');
  if (!ctx) return null;

  ctx.fillStyle = hex;
  ctx.fillRect(0, 0, 256, 256);

  const col = new THREE.Color(hex);
  const lum = 0.299 * col.r + 0.587 * col.g + 0.114 * col.b;
  const accent = lum > 0.52 ? 'rgba(20,22,26,0.24)' : 'rgba(246,245,240,0.24)';
  const accentSoft = lum > 0.52 ? 'rgba(20,22,26,0.12)' : 'rgba(246,245,240,0.12)';

  if (pattern === '체크') {
    ctx.fillStyle = accentSoft;
    for (let i = 0; i < 256; i += 32) {
      ctx.fillRect(i, 0, 12, 256);
      ctx.fillRect(0, i, 256, 12);
    }
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2;
    for (let i = 6; i < 256; i += 32) {
      ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i, 256); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, i); ctx.lineTo(256, i); ctx.stroke();
    }
  } else if (pattern === '줄무늬') {
    ctx.fillStyle = accent;
    for (let y = 0; y < 256; y += 22) ctx.fillRect(0, y, 256, 8);
  } else if (pattern === '도트') {
    ctx.fillStyle = accent;
    for (let y = 16; y < 256; y += 32) {
      for (let x = 16; x < 256; x += 32) {
        ctx.beginPath();
        ctx.arc(x + ((y / 32) % 2 ? 16 : 0), y, 5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  } else if (pattern === '꽃무늬') {
    ctx.fillStyle = accent;
    for (let y = 24; y < 256; y += 48) {
      for (let x = 24; x < 256; x += 48) {
        for (let a = 0; a < 5; a++) {
          const ang = (a / 5) * Math.PI * 2;
          ctx.beginPath();
          ctx.arc(x + Math.cos(ang) * 6, y + Math.sin(ang) * 6, 3.5, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
  } else if (pattern === '그래픽') {
    ctx.fillStyle = accent;
    ctx.fillRect(56, 94, 144, 14);
    ctx.fillStyle = accentSoft;
    ctx.fillRect(72, 118, 112, 8);
    ctx.fillRect(88, 134, 80, 6);
  }

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3.2, 3.2);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeIndexedGeo(positions: Float32Array, normals: Float32Array, source: Uint32Array, uv: Float32Array, indices: Uint32Array): THREE.BufferGeometry {
  const nRender = source.length;
  const pos = new Float32Array(nRender * 3);
  const norm = new Float32Array(nRender * 3);
  for (let r = 0; r < nRender; r++) {
    const sv = source[r] * 3;
    pos[r * 3] = positions[sv];
    pos[r * 3 + 1] = positions[sv + 1];
    pos[r * 3 + 2] = positions[sv + 2];
    norm[r * 3] = normals[sv];
    norm[r * 3 + 1] = normals[sv + 1];
    norm[r * 3 + 2] = normals[sv + 2];
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(norm, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setAttribute('uv2', new THREE.BufferAttribute(uv, 2));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  return geo;
}

function applySmileMorph(positions: Float32Array, faceShapes: Record<string, Float32Array>, smileAmount: number, scaleToDm: number) {
  if (!smileAmount) return;
  const happy: [string, number][] = [
    ['mouthSmileLeft', 1.0],
    ['mouthSmileRight', 1.0],
    ['cheekSquintLeft', 0.6],
    ['cheekSquintRight', 0.6],
    ['eyeSquintLeft', 0.3],
    ['eyeSquintRight', 0.3],
  ];
  for (const [k, w] of happy) {
    const d = faceShapes[k];
    if (!d) continue;
    const factor = smileAmount * w * scaleToDm;
    for (let i = 0; i < positions.length; i++) positions[i] += d[i] * factor;
  }
}

export interface GarmentHemSummary {
  topHemYCm?: number;
  topLengthCm?: number;
  topName?: string;
  outerHemYCm?: number;
  outerLengthCm?: number;
  outerName?: string;
  bottomHemYCm?: number;
  bottomLengthCm?: number;
  bottomName?: string;
}

export interface BuiltKoreanAvatar {
  group: THREE.Group;
  heightCm: number;
  garmentCount: number;
  preset: KoreanAvatarPreset;
  landmarksCm: AnnyLandmarksCm;
  garmentHems: GarmentHemSummary;
  heatmapSummary?: FitHeatmapZone[];
  dispose: () => void;
}

function percentile(arr: number[], p: number, fallback: number): number {
  if (!arr.length) return fallback;
  const s = [...arr].sort((a, b) => a - b);
  const idx = Math.min(s.length - 1, Math.max(0, Math.floor((p / 100) * (s.length - 1))));
  return s[idx];
}

function extractAvatarLandmarksCm(
  bodyPosCm: Float32Array,
  base: LoadedBase,
  heads: THREE.Vector3[],
  poseMatrices: THREE.Matrix4[],
  lowest: number,
  cmScale: number,
  heightCm: number,
): AnnyLandmarksCm {
  const byName: Record<string, number> = Object.fromEntries(base.rig.bones.map((b: any, i: number) => [b.name, i]));
  const jPos = (vrmName: string, fallback: [number, number, number]) => {
    const bName = base.rig.humanoid[vrmName];
    const bi = bName ? byName[bName] : undefined;
    if (bi === undefined) return new THREE.Vector3(...fallback);
    const p = heads[bi].clone().applyMatrix4(poseMatrices[bi]);
    return new THREE.Vector3(p.x * cmScale, (p.y - lowest) * cmScale, p.z * cmScale);
  };

  const jNeck = jPos('neck', [0, heightCm * 0.83, 0]);
  const jChest = jPos('chest', [0, heightCm * 0.72, 0]);
  const jHips = jPos('hips', [0, heightCm * 0.53, 0]);
  const jUpArmL = jPos('leftUpperArm', [17, heightCm * 0.80, 0]);
  const jUpArmR = jPos('rightUpperArm', [-17, heightCm * 0.80, 0]);
  const jLowArmL = jPos('leftLowerArm', [22, heightCm * 0.65, 1]);
  const jHandL = jPos('leftHand', [26, heightCm * 0.50, 2]);
  const jHandR = jPos('rightHand', [-26, heightCm * 0.50, 2]);
  const jUpLegL = jPos('leftUpperLeg', [9, heightCm * 0.50, 0]);
  const jLowLegL = jPos('leftLowerLeg', [9.5, heightCm * 0.28, 0]);
  const jFootL = jPos('leftFoot', [10, heightCm * 0.045, 0]);

  const src = base.body.source;
  const torsoSlice = (yCenter: number, band: number, maxAbsX: number) => {
    const xs: number[] = [];
    const zs: number[] = [];
    for (let r = 0; r < src.length; r++) {
      const vi = src[r] * 3;
      const x = bodyPosCm[vi], y = bodyPosCm[vi + 1], z = bodyPosCm[vi + 2];
      if (Math.abs(y - yCenter) <= band && Math.abs(x) <= maxAbsX) {
        xs.push(Math.abs(x));
        zs.push(z);
      }
    }
    return {
      hw: Math.round(percentile(xs, 97, 15.5) * 100) / 100,
      fz: Math.round(percentile(zs, 97, 10.5) * 100) / 100,
      bz: Math.round(percentile(zs, 3, -9.5) * 100) / 100,
    };
  };

  const shY = 0.5 * (jUpArmL.y + jUpArmR.y);
  const shX = Math.max(Math.abs(jUpArmL.x), Math.abs(jUpArmR.x)) + 2.4;
  const shZ = 0.5 * (jUpArmL.z + jUpArmR.z);
  const armInnerX = Math.max(12.5, Math.abs(jUpArmL.x) - 1.0);

  const chestY = jChest.y;
  const waistY = 0.55 * jHips.y + 0.45 * jChest.y;
  const pelvisY = jHips.y;
  const kneeY = jLowLegL.y;
  const ankleY = jFootL.y;

  // Crotch saddle from central-axis vertices between knees and pelvis
  const crotchYs: number[] = [];
  for (let r = 0; r < src.length; r++) {
    const vi = src[r] * 3;
    const x = bodyPosCm[vi], y = bodyPosCm[vi + 1];
    if (Math.abs(x) <= 2.4 && y >= kneeY + 10 && y <= pelvisY + 2) crotchYs.push(y);
  }
  const crotchY = crotchYs.length >= 6 ? percentile(crotchYs, 4, pelvisY - 10.5) : pelvisY - 10.5;
  const hipMidY = 0.5 * (pelvisY + crotchY) + 1.5;
  const thighY = crotchY - Math.max(6, (crotchY - kneeY) * 0.28);

  // HPS (High Point Shoulder) & CB (Center Back neck)
  let hpsPt = { x: 6.5, y: Math.max(shY + 3.2, jNeck.y - 0.6), z: jNeck.z };
  let hpsBestY = -Infinity;
  let cbPt = { x: 0, y: jNeck.y, z: jNeck.z - 5.5 };
  let cbBestZ = Infinity;
  for (let r = 0; r < src.length; r++) {
    const vi = src[r] * 3;
    const x = bodyPosCm[vi], y = bodyPosCm[vi + 1], z = bodyPosCm[vi + 2];
    if (x >= 5.0 && x <= 8.5 && y >= shY - 1.0 && y <= jNeck.y + 5.0 && y > hpsBestY) {
      hpsBestY = y;
      hpsPt = { x: Math.round(x * 100) / 100, y: Math.round(y * 100) / 100, z: Math.round(z * 100) / 100 };
    }
    if (Math.abs(x) <= 2.2 && Math.abs(y - jNeck.y) <= 2.2 && z < cbBestZ) {
      cbBestZ = z;
      cbPt = { x: Math.round(x * 100) / 100, y: Math.round(y * 100) / 100, z: Math.round(z * 100) / 100 };
    }
  }

  const ch = torsoSlice(chestY, 3.0, armInnerX);
  const wa = torsoSlice(waistY, 2.5, armInnerX);
  const hi = torsoSlice(hipMidY, 3.0, armInnerX + 4.0);

  // Left thigh & ankle radius
  const thXs: number[] = [], thZs: number[] = [];
  const anXs: number[] = [];
  for (let r = 0; r < src.length; r++) {
    const vi = src[r] * 3;
    const x = bodyPosCm[vi], y = bodyPosCm[vi + 1], z = bodyPosCm[vi + 2];
    if (x > 1.5 && Math.abs(y - thighY) <= 2.8) { thXs.push(x); thZs.push(z); }
    if (x > 1.5 && Math.abs(y - ankleY) <= 2.2) { anXs.push(x); }
  }
  const thighHw = thXs.length >= 6 ? Math.round(((percentile(thXs, 96, 15) - percentile(thXs, 4, 2)) * 0.5) * 100) / 100 : 8.5;
  const thighHd = thZs.length >= 6 ? Math.round(((percentile(thZs, 96, 8) - percentile(thZs, 4, -8)) * 0.5) * 100) / 100 : 8.7;
  const leftLegX = thXs.length >= 6 ? Math.round((thXs.reduce((a, b) => a + b, 0) / thXs.length) * 100) / 100 : Math.abs(jUpLegL.x);
  const ankleHw = anXs.length >= 4 ? Math.round(((percentile(anXs, 95, 13) - percentile(anXs, 5, 5)) * 0.5) * 100) / 100 : 4.1;
  const ankleLegX = anXs.length >= 4 ? Math.round((anXs.reduce((a, b) => a + b, 0) / anXs.length) * 100) / 100 : Math.abs(jFootL.x);

  const armLen = jLowArmL.distanceTo(jUpArmL) + jHandL.distanceTo(jLowArmL);

  const r2 = (n: number) => Math.round(n * 100) / 100;
  return {
    floor_y: 0,
    head_top_y: r2(heightCm),
    hps: hpsPt,
    cb: cbPt,
    shoulder_left: { x: r2(shX), y: r2(shY), z: r2(shZ) },
    shoulder_right: { x: r2(-shX), y: r2(shY), z: r2(shZ) },
    shoulder_width_cm: Math.round(shX * 20) / 10,
    chest_y: r2(chestY),
    chest_half_w: ch.hw,
    chest_front_z: ch.fz,
    chest_back_z: ch.bz,
    waist_y: r2(waistY),
    waist_half_w: wa.hw,
    waist_front_z: wa.fz,
    waist_back_z: wa.bz,
    pelvis_y: r2(pelvisY),
    hip_mid_y: r2(hipMidY),
    hip_half_w: hi.hw,
    hip_front_z: hi.fz,
    hip_back_z: hi.bz,
    wrist_left: { x: r2(jHandL.x), y: r2(jHandL.y), z: r2(jHandL.z) },
    wrist_right: { x: r2(jHandR.x), y: r2(jHandR.y), z: r2(jHandR.z) },
    wrist_y: r2(0.5 * (jHandL.y + jHandR.y)),
    arm_length_cm: Math.round(armLen * 10) / 10,
    crotch_y: r2(crotchY),
    thigh_y: r2(thighY),
    thigh_half_w: thighHw,
    thigh_half_d: thighHd,
    left_leg_x: r2(leftLegX),
    right_leg_x: r2(-leftLegX),
    knee_y: r2(kneeY),
    ankle_y: r2(ankleY),
    ankle_half_w: ankleHw,
    ankle_leg_x: r2(ankleLegX),
    hip_joint_y: r2(jUpLegL.y),
  };
}

/** Build a complete dressed Korean 3D avatar Group in cm units (floor y=0, head top y=heightCm). */
export async function buildDressedKoreanAvatar(
  bodyFit: BodyFitProfile,
  outfitItems: Garment[],
  tryOnId?: string,
  options?: { fitHeatmap?: boolean },
): Promise<BuiltKoreanAvatar> {
  const base = await loadKoreanBase();
  const preset = resolveKoreanAvatarPreset(bodyFit);

  // 1. Morph + sculpt body (in MakeHuman decimeters) with real BMI weight/muscle adaptation
  const current = new Float32Array(base.N * 3);
  const effBody = computeEffectiveBodyParams(preset, bodyFit);
  morphBody(base, effBody, current, preset.face);
  sculptBodyAndHeight(base, current, preset, bodyFit);
  // Apply subtle natural smile expression
  applySmileMorph(current, base.faceShapes, preset.smile * 0.72, base.unitsPerMeter);

  const restNormals = smoothNormals(current, base.body.source, base.body.indices);

  // 2. Determine character attachments + active garment specs (deduped by slot)
  const charSlots: { slot: string; id: string }[] = [
    { slot: 'eyes', id: 'low-poly' },
    ...(preset.isFemale ? [{ slot: 'eyelashes01', id: 'eyelashes01' }] : []),
    { slot: 'teeth_front', id: 'teeth_front' },
    { slot: 'tongue01', id: 'tongue01' },
    { slot: 'hair', id: preset.hair.style },
    ...(preset.eyebrows ? [{ slot: 'eyebrows', id: preset.eyebrows }] : []),
  ];
  if (preset.glasses) charSlots.push({ slot: 'glasses', id: preset.glasses });

  const garmentBySlot = new Map<'top' | 'bottom' | 'outer' | 'shoes', { garment: Garment; spec: GarmentMeshSpec }>();
  for (const g of outfitItems) {
    const spec = selectGarmentSpec(g, preset.isFemale);
    garmentBySlot.set(spec.slot, { garment: g, spec });
  }

  // Load all required items in parallel
  const allIds = new Set<string>([
    ...charSlots.map(s => s.id),
    ...[...garmentBySlot.values()].map(v => v.spec.itemId),
  ]);
  const loadedMap = new Map<string, LoadedItem>();
  await Promise.all([...allIds].map(async id => { loadedMap.set(id, await loadItem(base, id)); }));

  // 3. Fit character attachments
  const charFitted: { slot: string; item: LoadedItem; fitted: Float32Array }[] = [];
  for (const cs of charSlots) {
    const item = loadedMap.get(cs.id)!;
    const fitted = fitItem(item, current);
    if (cs.slot === 'eyebrows') raiseAlongSkin(item, fitted, restNormals, preset.eyebrowHeight / 10);
    if (Object.keys(item.faceShapes).length) {
      applySmileMorph(fitted, item.faceShapes, preset.smile * 0.72, base.unitsPerMeter);
    }
    charFitted.push({ slot: cs.slot, item, fitted });
  }

  // 4. Fit active garments + inflate + tuck bottom under top
  const hasTop = garmentBySlot.has('top');
  const hasOuter = garmentBySlot.has('outer');
  const garmentFitted: { slot: 'top' | 'bottom' | 'outer' | 'shoes'; garment: Garment; spec: GarmentMeshSpec; item: LoadedItem; fitted: Float32Array; indices: Uint32Array }[] = [];

  for (const slot of ['top', 'bottom', 'outer', 'shoes'] as const) {
    const entry = garmentBySlot.get(slot);
    if (!entry) continue;
    const item = loadedMap.get(entry.spec.itemId)!;
    const fitted = fitItem(item, current);
    const indices = getComponentIndices(item, entry.spec.comps);
    const extraInflate = slot === 'outer' && hasTop ? 0.08 : 0.0;
    inflate(item, fitted, indices, entry.spec.inflate + extraInflate);
    garmentFitted.push({ slot, garment: entry.garment, spec: entry.spec, item, fitted, indices });
  }

  const topF = garmentFitted.find(g => g.slot === 'top');
  const botF = garmentFitted.find(g => g.slot === 'bottom');
  const outerF = garmentFitted.find(g => g.slot === 'outer');
  if (topF && botF) {
    tuckBottomUnderTop(botF.item, botF.fitted, botF.indices, topF.item, topF.fitted, topF.indices);
  } else if (outerF && botF) {
    tuckBottomUnderTop(botF.item, botF.fitted, botF.indices, outerF.item, outerF.fitted, outerF.indices);
  }

  // 5. Compute relaxed fashion standing pose matrices & skin body + all items (in cm!)
  const { heads } = fitRig(base.rig, current);
  const poseMatrices = relaxedStandingMatrices(base.rig, heads);
  const bodyPosed = skinPositions(current, base.joints, base.weights, poseMatrices);

  let lowest = Infinity, highest = -Infinity;
  for (let r = 0; r < base.body.source.length; r++) {
    const y = bodyPosed[base.body.source[r] * 3 + 1];
    if (y < lowest) lowest = y;
    if (y > highest) highest = y;
  }
  // Convert decimeters -> cm (100 / unitsPerMeter = 10 cm per dm), floor at y = 0
  const cmScale = 100.0 / base.unitsPerMeter;
  const toCm = (a: Float32Array) => {
    const o = new Float32Array(a.length);
    for (let i = 0; i < a.length; i += 3) {
      o[i] = a[i] * cmScale;
      o[i + 1] = (a[i + 1] - lowest) * cmScale;
      o[i + 2] = a[i + 2] * cmScale;
    }
    return o;
  };
  const bodyPosCm = toCm(bodyPosed);
  const heightCm = Math.round((highest - lowest) * cmScale * 10) / 10;

  // Compute posed joint bounds in cm for surgical multi-piece occlusion & outerwear layering
  const byName: Record<string, number> = Object.fromEntries(base.rig.bones.map((b: any, i: number) => [b.name, i]));
  const posedJointCm = (vrmName: string) => {
    const bi = byName[base.rig.humanoid[vrmName]];
    const p = heads[bi].clone().applyMatrix4(poseMatrices[bi]);
    return new THREE.Vector3(p.x * cmScale, (p.y - lowest) * cmScale, p.z * cmScale);
  };
  const jNeck = posedJointCm('neck');
  const jChest = posedJointCm('chest');
  const jHips = posedJointCm('hips');
  const jUpArmL = posedJointCm('leftUpperArm');
  const jLowArmL = posedJointCm('leftLowerArm');
  const jHandL = posedJointCm('leftHand');
  const jFootL = posedJointCm('leftFoot');
  const jShoulderX = Math.abs(jUpArmL.x);
  const jWaistY = 0.55 * jHips.y + 0.45 * jChest.y;

  // Pre-skin all active garments into cm once so both occlusion culling & hem metrics use exact rendered bounds!
  const posedGarments = garmentFitted.map(gf => {
    const posCm = toCm(skinPositions(gf.fitted, gf.item.skin.joints, gf.item.skin.weights, poseMatrices));
    const src = gf.item.source;
    let minY = Infinity, maxY = -Infinity, sleeveMinY = Infinity;
    for (let i = 0; i < gf.indices.length; i++) {
      const sv = src[gf.indices[i]] * 3;
      const x = Math.abs(posCm[sv]);
      const y = posCm[sv + 1];
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (x > jShoulderX + 0.5 && y < sleeveMinY) sleeveMinY = y;
    }
    return { ...gf, posCm, minY, maxY, sleeveMinY };
  });

  // 6. Body visibility culling (.mhclo hides + garment-bounds-aware safe interior culling -> zero skin gaps at any height/weight!)
  let visBodyIndices = visibleBodyIndices(base, [
    ...charFitted.map(c => ({ item: c.item, fullHides: false })),
    ...garmentFitted.map(g => ({ item: g.item, fullHides: g.spec.fullHides })),
  ]);

  const needsGeoCull = posedGarments.some(g => !g.spec.fullHides);
  if (needsGeoCull) {
    const kept: number[] = [];
    const src = base.body.source;
    const pTop = posedGarments.find(g => g.slot === 'top');
    const pOuter = posedGarments.find(g => g.slot === 'outer');
    const pBot = posedGarments.find(g => g.slot === 'bottom');
    const pShoe = posedGarments.find(g => g.slot === 'shoes');

    const upperCover = pOuter || pTop;
    const upperMinY = upperCover
      ? Math.min(pTop ? pTop.minY : Infinity, pOuter ? pOuter.minY : Infinity)
      : Infinity;
    const upperMaxY = upperCover
      ? Math.max(pTop ? pTop.maxY : -Infinity, pOuter ? pOuter.maxY : -Infinity)
      : -Infinity;
    const armCoverMinY = Math.min(
      pTop && Number.isFinite(pTop.sleeveMinY) ? pTop.sleeveMinY : Infinity,
      pOuter && Number.isFinite(pOuter.sleeveMinY) ? pOuter.sleeveMinY : Infinity,
    );
    const botMinY = pBot ? pBot.minY : Infinity;
    const botMaxY = pBot ? pBot.maxY : -Infinity;

    for (let i = 0; i < visBodyIndices.length; i += 3) {
      const a = visBodyIndices[i], b = visBodyIndices[i + 1], c = visBodyIndices[i + 2];
      const va = src[a] * 3, vb = src[b] * 3, vc = src[c] * 3;
      const cx = Math.abs((bodyPosCm[va] + bodyPosCm[vb] + bodyPosCm[vc]) / 3);
      const cy = (bodyPosCm[va + 1] + bodyPosCm[vb + 1] + bodyPosCm[vc + 1]) / 3;

      let hide = false;
      // Only cull torso skin strictly inside the rendered garment's covered interior (safe 3cm margin from neck & hem!)
      if (upperCover && Number.isFinite(upperMinY) && cx <= jShoulderX + 2.2) {
        if (cy >= upperMinY + 3.2 && cy <= Math.min(jNeck.y - 3.6, upperMaxY - 2.6)) hide = true;
      }
      // Only cull arm skin strictly above the actual rendered cuff + 3.2cm (keeps wrists & hands 100% intact!)
      if (Number.isFinite(armCoverMinY) && cx > jShoulderX - 1.8) {
        if (cy >= Math.max(jHandL.y + 4.2, armCoverMinY + 3.2) && cy <= jUpArmL.y + 3.2) hide = true;
      }
      // Only cull leg skin strictly inside the rendered pants bounds (keeps waist & ankles 100% connected!)
      if (pBot && pBot.garment.category === '긴바지' && Number.isFinite(botMinY) && cx <= jShoulderX + 2.0) {
        if (cy >= Math.max(jFootL.y + 4.5, botMinY + 3.2) && cy <= Math.min(jWaistY - 0.5, botMaxY - 2.2)) hide = true;
      }
      if (pShoe && cy <= jFootL.y - 0.8) hide = true;
      if (!hide) kept.push(a, b, c);
    }
    visBodyIndices = new Uint32Array(kept);
  }

  // 7. Build Three.js Group with real PBR materials & textures
  const group = new THREE.Group();
  const disposables: { geo?: THREE.BufferGeometry; mat?: THREE.Material; tex?: THREE.Texture }[] = [];

  // Body mesh (Korean photoreal custom skin + normal map!)
  const bodyNorms = smoothNormals(bodyPosCm, base.body.source, visBodyIndices);
  const bodyGeo = makeIndexedGeo(bodyPosCm, bodyNorms, base.body.source, base.body.uv, visBodyIndices);
  const [skinTex, skinNormalTex] = await Promise.all([
    loadTextureAsync(preset.skinTex, { srgb: true, flipY: true }),
    preset.skinNormalTex
      ? loadTextureAsync(preset.skinNormalTex, { srgb: false, flipY: true })
      : Promise.resolve(undefined),
  ]);
  const bodyMat = new THREE.MeshPhysicalMaterial({
    map: skinTex,
    ...(skinNormalTex ? { normalMap: skinNormalTex, normalScale: new THREE.Vector2(0.42, 0.42) } : {}),
    color: 0xffffff,
    roughness: 0.60,
    metalness: 0.0,
    sheen: 0.16,
    sheenColor: new THREE.Color(0xffe6d2),
    sheenRoughness: 0.68,
  });
  group.add(new THREE.Mesh(bodyGeo, bodyMat));
  disposables.push({ geo: bodyGeo, mat: bodyMat });

  // Character parts (eyes, eyelashes, teeth, tongue, hair, eyebrows, glasses)
  for (const cf of charFitted) {
    const posCm = toCm(skinPositions(cf.fitted, cf.item.skin.joints, cf.item.skin.weights, poseMatrices));
    const norms = smoothNormals(posCm, cf.item.source, cf.item.indices);
    const geo = makeIndexedGeo(posCm, norms, cf.item.source, cf.item.uv, cf.item.indices);

    let mat: THREE.Material;
    if (cf.slot === 'eyes') {
      const tex = await loadTextureAsync(preset.eyeTex, { srgb: true, flipY: true });
      mat = new THREE.MeshPhysicalMaterial({ map: tex, roughness: 0.12, clearcoat: 0.85, clearcoatRoughness: 0.08 });
    } else if (cf.slot === 'eyelashes01') {
      const tex = await loadTextureAsync(preset.eyelashTex || (CUSTOM + 'eyelashes_ko_female.png'), { srgb: true, flipY: true });
      mat = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.85, transparent: true, alphaTest: 0.28, side: THREE.DoubleSide });
    } else if (cf.slot === 'hair' || cf.slot === 'eyebrows') {
      const texUrl = `${A}textures/${cf.item.info.texture}`;
      const col = cf.slot === 'eyebrows' ? preset.eyebrowColor : preset.hair.color;
      const mult = cf.slot === 'eyebrows' ? 0.72 : 1.0;
      const tex = await loadRecoloredHairTexture(texUrl, col, mult);
      const cut = Boolean(cf.item.info.cutout);
      mat = new THREE.MeshStandardMaterial({
        map: tex,
        roughness: cf.slot === 'hair' ? 0.86 : 0.90,
        metalness: 0.0,
        transparent: cut,
        alphaTest: cf.slot === 'eyebrows' ? 0.28 : (cut ? 0.45 : 0),
        side: THREE.DoubleSide,
      });
    } else if (cf.slot === 'glasses') {
      const texUrl = cf.item.info.texture ? `${A}textures/${cf.item.info.texture}` : '';
      const tex = texUrl ? await loadTextureAsync(texUrl, { srgb: true, flipY: true }) : undefined;
      mat = new THREE.MeshPhysicalMaterial({
        map: tex,
        color: 0x1e1e20,
        roughness: 0.22,
        metalness: 0.18,
        clearcoat: 0.6,
        side: THREE.DoubleSide,
      });
    } else if (cf.slot === 'tongue01') {
      mat = new THREE.MeshStandardMaterial({ color: 0x7a5a5a, roughness: 0.7 });
    } else {
      const texUrl = cf.item.info.texture ? `${A}textures/${cf.item.info.texture}` : '';
      const tex = texUrl ? await loadTextureAsync(texUrl, { srgb: true, flipY: true }) : undefined;
      mat = new THREE.MeshStandardMaterial({ map: tex, color: 0xf7f5f0, roughness: 0.25 });
    }

    const mesh = new THREE.Mesh(geo, mat);
    if (cf.slot === 'eyebrows' || cf.slot === 'eyelashes01') mesh.renderOrder = 2;
    group.add(mesh);
    disposables.push({ geo, mat });
  }

  const landmarksCm = extractAvatarLandmarksCm(bodyPosCm, base, heads, poseMatrices, lowest, cmScale, heightCm);
  let heatmapSummary: FitHeatmapZone[] | undefined;
  const showHeatmap = Boolean(options?.fitHeatmap);

  // Active 3D garments with Real Size-Chart/Fit cm Deformation + Garment Photo UV Projection + Poly Haven PBR!
  const outerItemId = posedGarments.find(g => g.slot === 'outer')?.spec.itemId || '';
  const hasClosedFrontOuter = outerItemId === 'male_casualsuit02';
  const garmentHems: GarmentHemSummary = {};
  for (const gf of posedGarments) {
    // Closed-front outerwear (windbreaker/anorak/zip-up) fully covers the inner top — skip inner top so it never pokes through the chest!
    if (gf.slot === 'top' && hasClosedFrontOuter) continue;

    // Apply real garment cm measurements (or fitStyle offsets) directly to the 3D garment mesh!
    let posCm: Float32Array<ArrayBufferLike> = gf.posCm;
    if (gf.slot !== 'shoes') {
      const isBotSlot = gf.slot === 'bottom';
      const cmTargets = resolveGarmentCmTargets(gf.garment, landmarksCm, isBotSlot);
      if (cmTargets) {
        const usedVerts = new Uint32Array(gf.indices.length);
        for (let i = 0; i < gf.indices.length; i++) usedVerts[i] = gf.item.source[gf.indices[i]];
        posCm = isBotSlot
          ? deformBottomGarmentToSizeChart(posCm, landmarksCm, cmTargets, usedVerts)
          : deformTopGarmentToSizeChart(posCm, landmarksCm, cmTargets, 'hps', usedVerts);
      }
    }

    let indices = gf.indices;

    // Recompute exact rendered hemline after cm deformation so the 3D blue length ruler matches 100%!
    let actualMinY = Infinity;
    const gSrc = gf.item.source;
    for (let i = 0; i < indices.length; i++) {
      const y = posCm[gSrc[indices[i]] * 3 + 1];
      if (y < actualMinY) actualMinY = y;
    }
    if (gf.slot === 'top' && Number.isFinite(actualMinY)) {
      garmentHems.topHemYCm = Math.round(actualMinY * 10) / 10;
      garmentHems.topLengthCm = gf.garment.measurements?.length
        ? Math.round(gf.garment.measurements.length * 10) / 10
        : Math.round(Math.max(35, landmarksCm.hps.y - actualMinY) * 10) / 10;
      garmentHems.topName = gf.garment.name;
    } else if (gf.slot === 'outer' && Number.isFinite(actualMinY)) {
      garmentHems.outerHemYCm = Math.round(actualMinY * 10) / 10;
      garmentHems.outerLengthCm = gf.garment.measurements?.length
        ? Math.round(gf.garment.measurements.length * 10) / 10
        : Math.round(Math.max(40, landmarksCm.hps.y - actualMinY) * 10) / 10;
      garmentHems.outerName = gf.garment.name;
    } else if (gf.slot === 'bottom' && Number.isFinite(actualMinY)) {
      garmentHems.bottomHemYCm = Math.round(actualMinY * 10) / 10;
      garmentHems.bottomLengthCm = gf.garment.measurements?.length
        ? Math.round(gf.garment.measurements.length * 10) / 10
        : Math.round(Math.max(30, landmarksCm.waist_y - actualMinY) * 10) / 10;
      garmentHems.bottomName = gf.garment.name;
    }

    // When layered under an open-front outer jacket, keep ONLY the inner top's front chest/collar V-zone so
    // inner shirt sleeves/shoulders NEVER poke through the outer jacket!
    if (gf.slot === 'top' && hasOuter) {
      const src = gf.item.source;
      const kept: number[] = [];
      const maxX = Math.max(9.5, jShoulderX * 0.62);
      for (let i = 0; i < indices.length; i += 3) {
        const a = indices[i], b = indices[i + 1], c = indices[i + 2];
        const va = src[a] * 3, vb = src[b] * 3, vc = src[c] * 3;
        const cx = Math.abs((posCm[va] + posCm[vb] + posCm[vc]) / 3);
        const cy = (posCm[va + 1] + posCm[vb + 1] + posCm[vc + 1]) / 3;
        const cz = (posCm[va + 2] + posCm[vb + 2] + posCm[vc + 2]) / 3;
        if (cx <= maxX && cz >= jChest.z - 0.5 && cy >= jWaistY - 2.0) {
          kept.push(a, b, c);
        }
      }
      if (kept.length > 0) indices = new Uint32Array(kept);
    }

    const norms = smoothNormals(posCm, gf.item.source, indices);
    const geo = makeIndexedGeo(posCm, norms, gf.item.source, gf.item.uv, indices);

    const pbr = FABRIC_PBR[gf.spec.fabric];
    const baseHex = gf.garment.hex || '#2c2f36';
    const isTryOn = gf.garment.id === tryOnId;
    const applyHeatToThis = showHeatmap && gf.slot !== 'shoes' && (!tryOnId || isTryOn);

    const [norMap, roughMap, aoMap] = await Promise.all([
      loadTextureAsync(`/assets/pbr/${gf.spec.fabric}/nor.jpg`, { repeat: pbr.repeat }),
      loadTextureAsync(`/assets/pbr/${gf.spec.fabric}/rough.jpg`, { repeat: pbr.repeat }),
      loadTextureAsync(`/assets/pbr/${gf.spec.fabric}/ao.jpg`, { repeat: pbr.repeat }),
    ]);

    let mat: THREE.Material;
    let patternTex: THREE.CanvasTexture | null = null;

    if (applyHeatToThis) {
      const renderPos = (geo.getAttribute('position') as THREE.BufferAttribute).array as Float32Array;
      const hm = computeVertexEaseHeatmap(renderPos, landmarksCm, gf.slot === 'bottom');
      geo.setAttribute('color', new THREE.BufferAttribute(hm.colors, 3));
      if (isTryOn || !heatmapSummary) heatmapSummary = hm.summary;
      mat = new THREE.MeshPhysicalMaterial({
        color: 0xffffff,
        vertexColors: true,
        normalMap: norMap,
        normalScale: new THREE.Vector2(pbr.normalScale * 0.65, pbr.normalScale * 0.65),
        roughness: 0.72,
        metalness: 0.0,
        side: THREE.DoubleSide,
      });
    } else {
      // Track A Breakthrough: Project actual scanned/shopping garment photo directly onto 3D garment UVs!
      const photoTex = (gf.slot !== 'shoes' && gf.garment.image)
        ? await loadGarmentPhotoTexture(gf.garment.image, baseHex, gf.garment.category)
        : null;
      if (photoTex) {
        applyGarmentPlanarProjectionUVs(geo);
        const sheenCol = new THREE.Color(baseHex).lerp(new THREE.Color('#ffffff'), 0.35);
        mat = new THREE.MeshPhysicalMaterial({
          color: 0xffffff,
          map: photoTex,
          normalMap: norMap,
          normalScale: new THREE.Vector2(pbr.normalScale * 0.55, pbr.normalScale * 0.55),
          roughness: Math.min(0.92, pbr.roughness + 0.05),
          metalness: 0.0,
          sheen: pbr.sheen * 0.65,
          sheenColor: sheenCol,
          sheenRoughness: pbr.sheenRoughness,
          side: THREE.DoubleSide,
        });
      } else {
        patternTex = makePatternTexture(baseHex, gf.garment.pattern);
        const sheenCol = new THREE.Color(baseHex).lerp(new THREE.Color('#ffffff'), 0.45);
        mat = new THREE.MeshPhysicalMaterial({
          color: patternTex ? 0xffffff : new THREE.Color(baseHex),
          map: patternTex || undefined,
          normalMap: norMap,
          normalScale: new THREE.Vector2(pbr.normalScale, pbr.normalScale),
          roughnessMap: roughMap,
          roughness: pbr.roughness,
          metalness: pbr.metalness,
          aoMap,
          aoMapIntensity: 0.40,
          sheen: pbr.sheen,
          sheenColor: sheenCol,
          sheenRoughness: pbr.sheenRoughness,
          clearcoat: pbr.clearcoat,
          clearcoatRoughness: pbr.clearcoatRoughness,
          side: THREE.DoubleSide,
          emissive: isTryOn ? new THREE.Color(baseHex) : new THREE.Color(0x000000),
          emissiveIntensity: isTryOn ? 0.08 : 0,
        });
      }
    }

    group.add(new THREE.Mesh(geo, mat));
    disposables.push({ geo, mat, tex: patternTex || undefined });
  }

  return {
    group,
    heightCm,
    garmentCount: garmentFitted.length,
    preset,
    landmarksCm,
    garmentHems,
    heatmapSummary,
    dispose: () => {
      for (const d of disposables) {
        d.geo?.dispose();
        d.mat?.dispose();
        d.tex?.dispose();
      }
    },
  };
}

export async function loadFabricPbrMaps(fabricKey: string): Promise<{
  norMap: THREE.Texture;
  roughMap: THREE.Texture;
  aoMap: THREE.Texture;
  pbr: (typeof FABRIC_PBR)['cotton'];
}> {
  const key = (fabricKey in FABRIC_PBR ? fabricKey : 'cotton') as keyof typeof FABRIC_PBR;
  const pbr = FABRIC_PBR[key];
  const [norMap, roughMap, aoMap] = await Promise.all([
    loadTextureAsync(`/assets/pbr/${key}/nor.jpg`, { repeat: pbr.repeat }),
    loadTextureAsync(`/assets/pbr/${key}/rough.jpg`, { repeat: pbr.repeat }),
    loadTextureAsync(`/assets/pbr/${key}/ao.jpg`, { repeat: pbr.repeat }),
  ]);
  return { norMap, roughMap, aoMap, pbr };
}

export interface FitComparisonGarmentResult {
  mesh: THREE.Mesh;
  heatmapSummary: FitHeatmapZone[];
  hemYCm: number;
  fabricKey: keyof typeof FABRIC_PBR;
  rawMesh: { vertices: number[]; faces: number[]; uvs: number[] };
  dispose: () => void;
}

export interface FitComparisonAvatarBase {
  group: THREE.Group;
  heightCm: number;
  preset: KoreanAvatarPreset;
  landmarksCm: AnnyLandmarksCm;
  buildRealtimeGarment: (opts: {
    category: string;
    productName?: string;
    material?: string;
    colorHex?: string;
    measurements: Record<string, number>;
    topAnchor: 'hps' | 'cb';
    showHeatmap: boolean;
  }) => Promise<FitComparisonGarmentResult>;
  dispose: () => void;
}

/**
 * Build the 1:1 cm Korean 3D avatar base for [3D 기장 비교], plus a fast real-time
 * size-chart garment builder using genuine CC0 3D garment meshes + PBR fabric shaders + ease heatmap.
 */
export async function buildFitComparisonAvatar(
  bodyFit: BodyFitProfile,
  compareIsBottom = false,
): Promise<FitComparisonAvatarBase> {
  const base = await loadKoreanBase();
  const preset = resolveKoreanAvatarPreset(bodyFit);

  const current = new Float32Array(base.N * 3);
  morphBody(base, computeEffectiveBodyParams(preset, bodyFit), current, preset.face);
  sculptBodyAndHeight(base, current, preset, bodyFit);
  applySmileMorph(current, base.faceShapes, preset.smile * 0.72, base.unitsPerMeter);
  const restNormals = smoothNormals(current, base.body.source, base.body.indices);

  // Character parts + subtle neutral inner basewear (shorts/tee depending on what's being compared)
  const charSlots: { slot: string; id: string }[] = [
    { slot: 'eyes', id: 'low-poly' },
    ...(preset.isFemale ? [{ slot: 'eyelashes01', id: 'eyelashes01' }] : []),
    { slot: 'teeth_front', id: 'teeth_front' },
    { slot: 'tongue01', id: 'tongue01' },
    { slot: 'hair', id: preset.hair.style },
    ...(preset.eyebrows ? [{ slot: 'eyebrows', id: preset.eyebrows }] : []),
  ];
  if (preset.glasses) charSlots.push({ slot: 'glasses', id: preset.glasses });

  const loadedMap = new Map<string, LoadedItem>();
  await Promise.all(charSlots.map(async s => { loadedMap.set(s.id, await loadItem(base, s.id)); }));

  const { heads } = fitRig(base.rig, current);
  const poseMatrices = relaxedStandingMatrices(base.rig, heads);
  const bodyPosed = skinPositions(current, base.joints, base.weights, poseMatrices);

  let lowest = Infinity, highest = -Infinity;
  for (let r = 0; r < base.body.source.length; r++) {
    const y = bodyPosed[base.body.source[r] * 3 + 1];
    if (y < lowest) lowest = y;
    if (y > highest) highest = y;
  }
  const cmScale = 100.0 / base.unitsPerMeter;
  const toCm = (a: Float32Array) => {
    const o = new Float32Array(a.length);
    for (let i = 0; i < a.length; i += 3) {
      o[i] = a[i] * cmScale;
      o[i + 1] = (a[i + 1] - lowest) * cmScale;
      o[i + 2] = a[i + 2] * cmScale;
    }
    return o;
  };
  const bodyPosCm = toCm(bodyPosed);
  const heightCm = Math.round((highest - lowest) * cmScale * 10) / 10;
  const landmarksCm = extractAvatarLandmarksCm(bodyPosCm, base, heads, poseMatrices, lowest, cmScale, heightCm);

  const group = new THREE.Group();
  const disposables: { geo?: THREE.BufferGeometry; mat?: THREE.Material }[] = [];

  // Body mesh (clean studio Korean avatar skin with surgical occlusion under compared garment so gravity draping never clips skin!)
  const rawVisBody = visibleBodyIndices(base, []);
  const keptBody: number[] = [];
  const srcB = base.body.source;
  const shHalfX = Math.max(13, landmarksCm.shoulder_width_cm * 0.5);
  const neckCutY = landmarksCm.hps.y - 4.2;
  const hipCutY = landmarksCm.pelvis_y - 2.0;
  const wristCutY = landmarksCm.wrist_y + 7.5;
  const armTopY = landmarksCm.shoulder_left.y + 4.5;
  const ankleCutY = landmarksCm.ankle_y + 10.0;
  for (let i = 0; i < rawVisBody.length; i += 3) {
    const a = rawVisBody[i], b = rawVisBody[i + 1], c = rawVisBody[i + 2];
    const va = srcB[a] * 3, vb = srcB[b] * 3, vc = srcB[c] * 3;
    const cx = Math.abs((bodyPosCm[va] + bodyPosCm[vb] + bodyPosCm[vc]) / 3);
    const cy = (bodyPosCm[va + 1] + bodyPosCm[vb + 1] + bodyPosCm[vc + 1]) / 3;
    let hide = false;
    if (!compareIsBottom) {
      // Hide covered torso & upper/mid arms (keep neck/head, hands, and legs completely visible)
      if (cx <= shHalfX + 2.5 && cy >= hipCutY && cy <= neckCutY) hide = true;
      if (cx > shHalfX - 4.5 && cy >= wristCutY && cy <= armTopY) hide = true;
    } else {
      // Hide covered pelvis & upper/mid legs (keep upper torso, arms, head, and ankles/feet visible)
      if (cx <= shHalfX + 2.5 && cy >= ankleCutY && cy <= landmarksCm.waist_y - 1.5) hide = true;
    }
    if (!hide) keptBody.push(a, b, c);
  }
  const visBodyIndices = new Uint32Array(keptBody);
  const bodyNorms = smoothNormals(bodyPosCm, base.body.source, visBodyIndices);
  const bodyGeo = makeIndexedGeo(bodyPosCm, bodyNorms, base.body.source, base.body.uv, visBodyIndices);
  const [skinTex, skinNormalTex] = await Promise.all([
    loadTextureAsync(preset.skinTex, { srgb: true, flipY: true }),
    preset.skinNormalTex
      ? loadTextureAsync(preset.skinNormalTex, { srgb: false, flipY: true })
      : Promise.resolve(undefined),
  ]);
  const bodyMat = new THREE.MeshPhysicalMaterial({
    map: skinTex,
    ...(skinNormalTex ? { normalMap: skinNormalTex, normalScale: new THREE.Vector2(0.42, 0.42) } : {}),
    color: 0xffffff,
    roughness: 0.60,
    metalness: 0.0,
    sheen: 0.16,
    sheenColor: new THREE.Color(0xffe6d2),
    sheenRoughness: 0.68,
  });
  group.add(new THREE.Mesh(bodyGeo, bodyMat));
  disposables.push({ geo: bodyGeo, mat: bodyMat });

  // Character parts
  for (const cs of charSlots) {
    const item = loadedMap.get(cs.id)!;
    const fitted = fitItem(item, current);
    if (cs.slot === 'eyebrows') raiseAlongSkin(item, fitted, restNormals, preset.eyebrowHeight / 10);
    if (Object.keys(item.faceShapes).length) {
      applySmileMorph(fitted, item.faceShapes, preset.smile * 0.72, base.unitsPerMeter);
    }
    const posCm = toCm(skinPositions(fitted, item.skin.joints, item.skin.weights, poseMatrices));
    const norms = smoothNormals(posCm, item.source, item.indices);
    const geo = makeIndexedGeo(posCm, norms, item.source, item.uv, item.indices);

    let mat: THREE.Material;
    if (cs.slot === 'eyes') {
      const tex = await loadTextureAsync(preset.eyeTex, { srgb: true, flipY: true });
      mat = new THREE.MeshPhysicalMaterial({ map: tex, roughness: 0.12, clearcoat: 0.85, clearcoatRoughness: 0.08 });
    } else if (cs.slot === 'eyelashes01') {
      const tex = await loadTextureAsync(preset.eyelashTex || (CUSTOM + 'eyelashes_ko_female.png'), { srgb: true, flipY: true });
      mat = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.85, transparent: true, alphaTest: 0.28, side: THREE.DoubleSide });
    } else if (cs.slot === 'hair' || cs.slot === 'eyebrows') {
      const texUrl = `${A}textures/${item.info.texture}`;
      const col = cs.slot === 'eyebrows' ? preset.eyebrowColor : preset.hair.color;
      const mult = cs.slot === 'eyebrows' ? 0.72 : 1.0;
      const tex = await loadRecoloredHairTexture(texUrl, col, mult);
      const cut = Boolean(item.info.cutout);
      mat = new THREE.MeshStandardMaterial({
        map: tex,
        roughness: cs.slot === 'hair' ? 0.86 : 0.90,
        metalness: 0.0,
        transparent: cut,
        alphaTest: cs.slot === 'eyebrows' ? 0.28 : (cut ? 0.45 : 0),
        side: THREE.DoubleSide,
      });
    } else if (cs.slot === 'glasses') {
      const texUrl = item.info.texture ? `${A}textures/${item.info.texture}` : '';
      const tex = texUrl ? await loadTextureAsync(texUrl, { srgb: true, flipY: true }) : undefined;
      mat = new THREE.MeshPhysicalMaterial({ map: tex, color: 0x1e1e20, roughness: 0.22, metalness: 0.18, clearcoat: 0.6, side: THREE.DoubleSide });
    } else if (cs.slot === 'tongue01') {
      mat = new THREE.MeshStandardMaterial({ color: 0x7a5a5a, roughness: 0.7 });
    } else {
      const texUrl = item.info.texture ? `${A}textures/${item.info.texture}` : '';
      const tex = texUrl ? await loadTextureAsync(texUrl, { srgb: true, flipY: true }) : undefined;
      mat = new THREE.MeshStandardMaterial({ map: tex, color: 0xf7f5f0, roughness: 0.25 });
    }
    const mesh = new THREE.Mesh(geo, mat);
    if (cs.slot === 'eyebrows' || cs.slot === 'eyelashes01') mesh.renderOrder = 2;
    group.add(mesh);
    disposables.push({ geo, mat });
  }

  // Fast real-time garment builder for S / M / L / XL switching (~8ms after item loads once!)
  const buildRealtimeGarment: FitComparisonAvatarBase['buildRealtimeGarment'] = async ({
    category,
    productName = '',
    material = '',
    colorHex = '#2a2e37',
    measurements,
    topAnchor,
    showHeatmap,
  }) => {
    const isBottom = category === '하의' || category === '긴바지' || category === '반바지' || category === '치마' || category === '원피스·치마';
    const mappedCat: Garment['category'] = category === '아우터'
      ? '아우터'
      : category === '치마' || category === '원피스·치마'
        ? '치마'
        : isBottom
          ? ((Number(measurements.length) > 0 && Number(measurements.length) < 62) ? '반바지' : '긴바지')
          : ((Number(measurements.sleeve) > 0 && Number(measurements.sleeve) < 34) ? '반팔' : '긴팔');

    const pseudoGarment: Garment = {
      id: 'fit-preview',
      name: productName || (isBottom ? '와이드 슬랙스' : category === '아우터' ? '재킷' : '니트'),
      category: mappedCat,
      colors: ['검정'],
      hex: colorHex,
      pattern: '무지',
      warmth: 2,
      status: '사용 가능',
      owned: false,
      material,
    };
    const spec = selectGarmentSpec(pseudoGarment, preset.isFemale);
    const item = await loadItem(base, spec.itemId);
    const fitted = fitItem(item, current);
    const indices = getComponentIndices(item, spec.comps);
    inflate(item, fitted, indices, spec.inflate + 0.04);

    const basePosCm = toCm(skinPositions(fitted, item.skin.joints, item.skin.weights, poseMatrices));
    const usedVerts = new Uint32Array(indices.length);
    for (let i = 0; i < indices.length; i++) usedVerts[i] = item.source[indices[i]];
    const deformedPosCm = isBottom
      ? deformBottomGarmentToSizeChart(basePosCm, landmarksCm, measurements, usedVerts)
      : deformTopGarmentToSizeChart(basePosCm, landmarksCm, measurements, topAnchor, usedVerts);

    const norms = smoothNormals(deformedPosCm, item.source, indices);
    const geo = makeIndexedGeo(deformedPosCm, norms, item.source, item.uv, indices);
    const renderPos = (geo.getAttribute('position') as THREE.BufferAttribute).array as Float32Array;
    const hm = computeVertexEaseHeatmap(renderPos, landmarksCm, isBottom);

    const { norMap, roughMap, aoMap, pbr } = await loadFabricPbrMaps(spec.fabric);

    let mat: THREE.Material;
    if (showHeatmap) {
      geo.setAttribute('color', new THREE.BufferAttribute(hm.colors, 3));
      mat = new THREE.MeshPhysicalMaterial({
        color: 0xffffff,
        vertexColors: true,
        normalMap: norMap,
        normalScale: new THREE.Vector2(pbr.normalScale * 0.65, pbr.normalScale * 0.65),
        roughness: 0.72,
        metalness: 0.0,
        side: THREE.DoubleSide,
      });
    } else {
      const sheenCol = new THREE.Color(colorHex).lerp(new THREE.Color('#ffffff'), 0.42);
      mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(colorHex),
        normalMap: norMap,
        normalScale: new THREE.Vector2(pbr.normalScale, pbr.normalScale),
        roughnessMap: roughMap,
        roughness: pbr.roughness,
        metalness: pbr.metalness,
        aoMap,
        aoMapIntensity: 0.42,
        sheen: pbr.sheen,
        sheenColor: sheenCol,
        sheenRoughness: pbr.sheenRoughness,
        clearcoat: pbr.clearcoat,
        clearcoatRoughness: pbr.clearcoatRoughness,
        side: THREE.DoubleSide,
      });
    }

    const mesh = new THREE.Mesh(geo, mat);
    const uvArr = (geo.getAttribute('uv') as THREE.BufferAttribute).array as Float32Array;
    const rawVerts: number[] = new Array(renderPos.length);
    for (let i = 0; i < renderPos.length; i++) rawVerts[i] = Math.round(renderPos[i] * 100) / 100;
    const rawUvs: number[] = new Array(uvArr.length);
    for (let i = 0; i < uvArr.length; i++) rawUvs[i] = Math.round(uvArr[i] * 10000) / 10000;
    return {
      mesh,
      heatmapSummary: hm.summary,
      hemYCm: hm.hemYCm,
      fabricKey: spec.fabric,
      rawMesh: {
        vertices: rawVerts,
        faces: Array.from(indices),
        uvs: rawUvs,
      },
      dispose: () => {
        geo.dispose();
        mat.dispose();
      },
    };
  };

  return {
    group,
    heightCm,
    preset,
    landmarksCm,
    buildRealtimeGarment,
    dispose: () => {
      for (const d of disposables) {
        d.geo?.dispose();
        d.mat?.dispose();
      }
    },
  };
}
