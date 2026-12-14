import type { BodyFitProfile, Garment } from './core';

export interface Pt3 {
  x: number;
  y: number;
  z: number;
}

export interface AnnyLandmarksCm {
  floor_y: number;
  head_top_y: number;
  hps: Pt3;
  cb: Pt3;
  shoulder_left: Pt3;
  shoulder_right: Pt3;
  shoulder_width_cm: number;
  chest_y: number;
  chest_half_w: number;
  chest_front_z: number;
  chest_back_z: number;
  waist_y: number;
  waist_half_w: number;
  waist_front_z: number;
  waist_back_z: number;
  pelvis_y: number;
  hip_mid_y: number;
  hip_half_w: number;
  hip_front_z: number;
  hip_back_z: number;
  wrist_left: Pt3;
  wrist_right: Pt3;
  wrist_y: number;
  arm_length_cm: number;
  crotch_y: number;
  thigh_y: number;
  thigh_half_w: number;
  thigh_half_d: number;
  left_leg_x: number;
  right_leg_x: number;
  knee_y: number;
  ankle_y: number;
  ankle_half_w: number;
  ankle_leg_x: number;
  hip_joint_y: number;
}

export interface AnnyMeshResponse {
  unit: string;
  height_cm: number;
  weight_kg: number;
  gender: string;
  vertex_count: number;
  face_count: number;
  vertices: number[];
  faces: number[];
  landmarks_cm: AnnyLandmarksCm;
}

const MESH_CACHE = new Map<string, AnnyMeshResponse>();
const INFLIGHT = new Map<string, Promise<AnnyMeshResponse>>();

export function bodyFitCacheKey(bodyFit: BodyFitProfile): string {
  return [
    bodyFit.heightCm,
    bodyFit.weightKg,
    bodyFit.gender,
    bodyFit.shoulderType,
    bodyFit.lowerBody,
    bodyFit.torsoLegRatio ?? 0,
    bodyFit.customInseamCm ?? '',
  ].join('|');
}

export function getCachedAnnyMesh(bodyFit: BodyFitProfile): AnnyMeshResponse | null {
  return MESH_CACHE.get(bodyFitCacheKey(bodyFit)) || null;
}

export async function fetchAnnyMesh(bodyFit: BodyFitProfile): Promise<AnnyMeshResponse> {
  const key = bodyFitCacheKey(bodyFit);
  const cached = MESH_CACHE.get(key);
  if (cached) return cached;
  const existing = INFLIGHT.get(key);
  if (existing) return existing;

  const customInseam = bodyFit.customInseamCm;
  const req = fetch('/api/avatar/anny', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      height_cm: bodyFit.heightCm,
      weight_kg: bodyFit.weightKg,
      gender: bodyFit.gender,
      shoulder_type: bodyFit.shoulderType,
      lower_body: bodyFit.lowerBody,
      torso_leg_ratio: bodyFit.torsoLegRatio ?? 0,
      custom_inseam_cm: customInseam && customInseam >= 55 && customInseam <= 108 ? customInseam : null,
    }),
  })
    .then(async r => {
      if (!r.ok) {
        const d = await r.json().catch(() => ({}));
        throw new Error(d.detail || '3D 체형 마네킹을 불러오지 못했어요.');
      }
      const data: AnnyMeshResponse = await r.json();
      MESH_CACHE.set(key, data);
      return data;
    })
    .finally(() => {
      INFLIGHT.delete(key);
    });

  INFLIGHT.set(key, req);
  return req;
}


export interface DressedBodyMesh {
  vertices: number[];
  uvs: number[];
  faces: number[];
  skin_texture: string;
}

export interface DressedCharacterPart {
  kind: 'eyes' | 'eyebrows' | 'eyelashes' | 'hair';
  texture: string;
  normal_map?: string;
  tint?: string;
  vertices: number[];
  uvs: number[];
  faces: number[];
}

export interface DressedGarmentMesh {
  id: string;
  name: string;
  slot: 'top' | 'bottom' | 'outer' | 'shoes';
  asset_id: string;
  fabric: 'cotton' | 'denim' | 'knit' | 'wool' | 'nylon' | 'leather' | 'corduroy';
  hex: string;
  pattern: string;
  vertices: number[];
  uvs: number[];
  faces: number[];
}

export interface HairPresetOption {
  id: string;
  label: string;
  gender: 'male' | 'female';
}

export interface DressedAvatarResponse {
  unit: string;
  height_cm: number;
  weight_kg: number;
  gender: string;
  hair_id: string;
  hair_presets: HairPresetOption[];
  body: DressedBodyMesh;
  character_parts: DressedCharacterPart[];
  garment_meshes: DressedGarmentMesh[];
  inference_ms: number;
}

const DRESS_CACHE = new Map<string, DressedAvatarResponse>();
const DRESS_INFLIGHT = new Map<string, Promise<DressedAvatarResponse>>();
const DRESS_CACHE_MAX = 20;

export function dressedAvatarCacheKey(bodyFit: BodyFitProfile, garments: Garment[]): string {
  const gSig = garments
    .map(g => `${g.id}:${g.category}:${g.name}:${g.hex}:${g.pattern}:${g.material || ''}:${g.warmth}`)
    .sort()
    .join(';');
  return `${bodyFitCacheKey(bodyFit)}|${bodyFit.hairId || ''}|${gSig}`;
}

export function getCachedDressedAvatar(bodyFit: BodyFitProfile, garments: Garment[]): DressedAvatarResponse | null {
  return DRESS_CACHE.get(dressedAvatarCacheKey(bodyFit, garments)) || null;
}

export async function fetchDressedAvatar(bodyFit: BodyFitProfile, garments: Garment[]): Promise<DressedAvatarResponse> {
  const key = dressedAvatarCacheKey(bodyFit, garments);
  const cached = DRESS_CACHE.get(key);
  if (cached) return cached;
  const existing = DRESS_INFLIGHT.get(key);
  if (existing) return existing;

  const customInseam = bodyFit.customInseamCm;
  const req = fetch('/api/avatar/dress', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      height_cm: bodyFit.heightCm,
      weight_kg: bodyFit.weightKg,
      gender: bodyFit.gender,
      shoulder_type: bodyFit.shoulderType,
      lower_body: bodyFit.lowerBody,
      torso_leg_ratio: bodyFit.torsoLegRatio ?? 0,
      custom_inseam_cm: customInseam && customInseam >= 55 && customInseam <= 108 ? customInseam : null,
      hair_id: bodyFit.hairId || null,
      garments: garments.map(g => ({
        id: g.id,
        name: g.name,
        category: g.category,
        hex: g.hex,
        pattern: g.pattern,
        warmth: g.warmth,
        material: g.material || '',
      })),
    }),
  })
    .then(async r => {
      if (!r.ok) {
        const d = await r.json().catch(() => ({}));
        throw new Error(d.detail || '3D 아바타를 불러오지 못했어요.');
      }
      const data: DressedAvatarResponse = await r.json();
      DRESS_CACHE.set(key, data);
      if (DRESS_CACHE.size > DRESS_CACHE_MAX) {
        const oldest = DRESS_CACHE.keys().next().value;
        if (oldest) DRESS_CACHE.delete(oldest);
      }
      return data;
    })
    .finally(() => {
      DRESS_INFLIGHT.delete(key);
    });

  DRESS_INFLIGHT.set(key, req);
  return req;
}
