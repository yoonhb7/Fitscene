"""NAVER LABS Anny 3D Body Mannequin Generator for FITSCENE.

Generates a real parametric 3D human body mesh (Apache-2.0 NAVER LABS Anny + PyTorch CPU)
calibrated with SizeKorea 8th + ANSUR II anthropometric baselines:
- Exact unit normalization: 1 unit = 1 cm, floor y = 0.0, head top y = height_cm.
- Supports torso/leg ratio slider and optional custom pants inseam (cm) while preserving exact total height.
- Extracts exact anatomical landmarks (HPS, CB, shoulders, chest, waist, pelvis, hip mid, wrists,
  crotch, thighs, knees, ankles) directly from Anny's skeleton joints and mesh surface.
- In-memory LRU cache keyed by rounded body parameters for instant repeat responses.
"""
from __future__ import annotations

from collections import OrderedDict
import math
import threading
import time
from typing import Any

import numpy as np

from server.fit_analyzer import estimate_korean_body_baseline

_MODEL_LOCK = threading.Lock()
_ANNY_MODEL: Any = None
_ANNY_FACES_FLAT: list[int] | None = None
_ANNY_BONE_IDX: dict[str, int] = {}

_MESH_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_MESH_CACHE_MAX = 48


def _get_anny_model():
    global _ANNY_MODEL, _ANNY_FACES_FLAT, _ANNY_BONE_IDX
    if _ANNY_MODEL is not None:
        return _ANNY_MODEL, _ANNY_FACES_FLAT, _ANNY_BONE_IDX
    with _MODEL_LOCK:
        if _ANNY_MODEL is not None:
            return _ANNY_MODEL, _ANNY_FACES_FLAT, _ANNY_BONE_IDX
        import torch
        import anny

        model = anny.Anny(phenotypes='all', skinning_method='lbs').to(dtype=torch.float32)
        faces_np = model.faces.detach().cpu().numpy().astype(np.int32)
        if faces_np.ndim == 2 and faces_np.shape[1] == 4:
            tri1 = faces_np[:, [0, 1, 2]]
            tri2 = faces_np[:, [0, 2, 3]]
            faces_np = np.concatenate([tri1, tri2], axis=0)
        _ANNY_MODEL = model
        _ANNY_FACES_FLAT = faces_np.reshape(-1).tolist()
        _ANNY_BONE_IDX = {name: i for i, name in enumerate(model.bone_labels)}
        return _ANNY_MODEL, _ANNY_FACES_FLAT, _ANNY_BONE_IDX


def anny_available() -> bool:
    import importlib.util
    return bool(importlib.util.find_spec('torch') and importlib.util.find_spec('anny'))


def _clamp01(v: float, lo: float = 0.04, hi: float = 0.96) -> float:
    return round(max(lo, min(hi, float(v))), 4)


def map_body_to_anny_phenotypes(body_profile: dict[str, Any]) -> tuple[dict[str, float], dict[str, Any]]:
    """Map Korean user body inputs + SizeKorea/ANSUR baseline into Anny [0, 1] phenotypes."""
    baseline = estimate_korean_body_baseline(body_profile)
    gender = baseline['gender']
    height_cm = float(baseline['height_cm'])
    weight_kg = float(baseline['weight_kg'])
    bmi = float(baseline['bmi'])
    shoulder_type = baseline['shoulder_type']
    lower_body = baseline['lower_body']

    # Verified empirically on Anny 0.6.2: gender=0.0 is Male, gender=1.0 is Female
    g_val = 0.05 if gender == 'male' else (0.95 if gender == 'female' else 0.50)

    ref_h = 173.5 if gender == 'male' else (160.5 if gender == 'female' else 167.0)
    ref_bmi = 22.8 if gender == 'male' else (20.6 if gender == 'female' else 21.7)

    h_pheno = _clamp01(0.50 + (height_cm - ref_h) / 36.0, 0.12, 0.92)
    w_pheno = _clamp01(0.46 + (bmi - ref_bmi) / 14.5, 0.10, 0.92)

    sh_m = {'narrow': -0.14, 'normal': 0.0, 'broad': 0.18}.get(shoulder_type, 0.0)
    lb_m = {'slim': -0.08, 'normal': 0.0, 'athletic': 0.16}.get(lower_body, 0.0)
    base_m = 0.48 if gender == 'male' else (0.36 if gender == 'female' else 0.42)
    muscle_pheno = _clamp01(base_m + sh_m + lb_m * 0.6, 0.14, 0.88)

    prop_adj = {'narrow': -0.05, 'normal': 0.0, 'broad': 0.06}.get(shoulder_type, 0.0)
    prop_adj += {'slim': -0.04, 'normal': 0.0, 'athletic': 0.05}.get(lower_body, 0.0)
    prop_pheno = _clamp01(0.50 + prop_adj, 0.20, 0.80)

    phenotypes = {
        'gender': g_val,
        'age': 0.54,
        'muscle': muscle_pheno,
        'weight': w_pheno,
        'height': h_pheno,
        'proportions': prop_pheno,
        'cupsize': 0.45 if gender == 'female' else 0.0,
        'firmness': 0.55,
        'asian': 0.86,
        'caucasian': 0.10,
        'african': 0.04,
    }
    return phenotypes, baseline


def _smooth_vertical_warp(y_arr: np.ndarray, crotch_raw: float, crotch_target: float, neck_raw: float, total_h: float) -> np.ndarray:
    """Piecewise-linear warp preserving floor (0) and head top (total_h) while shifting crotch height."""
    if abs(crotch_target - crotch_raw) < 0.05:
        return y_arr.copy()
    # Keep head+neck height constant above neck_raw -> shift neck slightly or keep head natural
    head_len = max(16.0, total_h - neck_raw)
    neck_target = min(total_h - head_len * 0.92, max(crotch_target + 24.0, neck_raw))
    out = np.empty_like(y_arr)
    low_mask = y_arr <= crotch_raw
    mid_mask = (y_arr > crotch_raw) & (y_arr <= neck_raw)
    high_mask = y_arr > neck_raw

    out[low_mask] = y_arr[low_mask] * (crotch_target / max(1.0, crotch_raw))
    out[mid_mask] = crotch_target + (y_arr[mid_mask] - crotch_raw) * ((neck_target - crotch_target) / max(1.0, neck_raw - crotch_raw))
    out[high_mask] = neck_target + (y_arr[high_mask] - neck_raw) * ((total_h - neck_target) / max(1.0, total_h - neck_raw))
    return out


def _torso_slice_metrics(verts: np.ndarray, y_center: float, band: float, max_abs_x: float) -> tuple[float, float, float]:
    """Return (half_width_x, front_z, back_z) of central torso vertices (excluding arms)."""
    mask = (np.abs(verts[:, 1] - y_center) <= band) & (np.abs(verts[:, 0]) <= max_abs_x)
    pts = verts[mask]
    if len(pts) < 12:
        mask = np.abs(verts[:, 1] - y_center) <= (band * 2.0)
        pts = verts[mask]
    if len(pts) == 0:
        return 16.0, 10.0, -10.0
    hw = float(np.percentile(np.abs(pts[:, 0]), 97))
    fz = float(np.percentile(pts[:, 2], 97))
    bz = float(np.percentile(pts[:, 2], 3))
    return round(hw, 2), round(fz, 2), round(bz, 2)


def _find_crotch_y(verts: np.ndarray, knee_y: float, pelvis_y: float) -> float:
    """Find true anatomical crotch saddle height from central-axis vertices between knees and pelvis."""
    band = verts[(np.abs(verts[:, 0]) <= 2.4) & (verts[:, 1] >= knee_y + 10.0) & (verts[:, 1] <= pelvis_y + 2.0)]
    if len(band) >= 8:
        return float(np.percentile(band[:, 1], 4))
    return float(pelvis_y - 10.5)


def generate_anny_mannequin(
    height_cm: float = 174.0,
    weight_kg: float = 68.0,
    gender: str = 'male',
    shoulder_type: str = 'normal',
    lower_body: str = 'normal',
    torso_leg_ratio: float = 0.0,
    custom_inseam_cm: float | None = None,
) -> dict[str, Any]:
    """Generate exact cm-normalized Anny 3D mannequin mesh + anatomical landmarks (cached)."""
    h_cm = round(max(140.0, min(205.0, float(height_cm or 174.0))), 1)
    w_kg = round(max(35.0, min(145.0, float(weight_kg or 68.0))), 1)
    norm_gender = str(gender or 'male').lower()
    if norm_gender not in ('male', 'female', 'unisex'):
        norm_gender = 'male'
    norm_sh = str(shoulder_type or 'normal').lower()
    if norm_sh not in ('narrow', 'normal', 'broad'):
        norm_sh = 'normal'
    norm_lb = str(lower_body or 'normal').lower()
    if norm_lb not in ('slim', 'normal', 'athletic'):
        norm_lb = 'normal'
    tl_ratio = round(max(-5.0, min(5.0, float(torso_leg_ratio or 0.0))), 1)
    inseam_opt = None
    if custom_inseam_cm is not None and str(custom_inseam_cm).strip() != '':
        val = float(custom_inseam_cm)
        if 55.0 <= val <= 108.0:
            inseam_opt = round(val, 1)

    cache_key = (h_cm, w_kg, norm_gender, norm_sh, norm_lb, tl_ratio, inseam_opt)
    cached = _MESH_CACHE.get(cache_key)
    if cached is not None:
        _MESH_CACHE.move_to_end(cache_key)
        return cached

    started = time.perf_counter()
    model, faces_flat, bone_idx = _get_anny_model()

    phenotypes, baseline = map_body_to_anny_phenotypes({
        'height_cm': h_cm,
        'weight_kg': w_kg,
        'gender': norm_gender,
        'shoulder_type': norm_sh,
        'lower_body': norm_lb,
    })

    import torch
    with torch.no_grad():
        out = model(phenotype_kwargs=phenotypes)
        v_raw = out['rest_vertices'][0].detach().cpu().numpy().astype(np.float64)
        bh_raw = out['rest_bone_heads'][0].detach().cpu().numpy().astype(np.float64)

    # Convert Blender Z-up (x_left, y_back, z_up) -> Three.js Y-up right-handed cm (x_right/left, y_up, z_front)
    z_min = float(v_raw[:, 2].min())
    z_max = float(v_raw[:, 2].max())
    raw_height_m = max(0.3, z_max - z_min)
    scale_cm = h_cm / raw_height_m

    pelvis_b = bh_raw[bone_idx.get('spine05', 0)]
    y_center_b = float(pelvis_b[1])

    def to_three_cm(pts: np.ndarray) -> np.ndarray:
        res = np.empty_like(pts)
        res[:, 0] = pts[:, 0] * scale_cm
        res[:, 1] = (pts[:, 2] - z_min) * scale_cm
        res[:, 2] = -(pts[:, 1] - y_center_b) * scale_cm
        return res

    verts = to_three_cm(v_raw)
    bones = to_three_cm(bh_raw)

    def bpos(name: str, fallback: tuple[float, float, float]) -> np.ndarray:
        idx = bone_idx.get(name)
        return bones[idx].copy() if idx is not None else np.array(fallback, dtype=np.float64)

    knee_y_raw = float(0.5 * (bpos('lowerleg01.L', (9, h_cm * 0.28, 0))[1] + bpos('lowerleg01.R', (-9, h_cm * 0.28, 0))[1]))
    pelvis_y_raw = float(bpos('spine05', (0, h_cm * 0.53, 0))[1])
    neck_y_raw = float(bpos('neck01', (0, h_cm * 0.83, 0))[1])
    crotch_y_raw = _find_crotch_y(verts, knee_y_raw, pelvis_y_raw)

    # SizeKorea 8th Korean leg-to-height ratio calibration (M 45.3% / F 45.8%) + user ratio / custom inseam
    korean_ratio = 0.453 if norm_gender == 'male' else (0.458 if norm_gender == 'female' else 0.455)
    base_crotch = h_cm * korean_ratio
    # Blend naturally toward Korean baseline + user slider (-5=longer legs, +5=longer torso)
    if inseam_opt is not None:
        crotch_target = max(h_cm * 0.36, min(h_cm * 0.54, inseam_opt))
    else:
        crotch_target = max(h_cm * 0.37, min(h_cm * 0.53, (crotch_y_raw * 0.5 + base_crotch * 0.5) - tl_ratio * 1.1))

    verts[:, 1] = _smooth_vertical_warp(verts[:, 1], crotch_y_raw, crotch_target, neck_y_raw, h_cm)
    bones[:, 1] = _smooth_vertical_warp(bones[:, 1], crotch_y_raw, crotch_target, neck_y_raw, h_cm)

    # Guarantee exact floor=0.0 and head_top=height_cm after warp
    cur_min = float(verts[:, 1].min())
    cur_max = float(verts[:, 1].max())
    if cur_max > cur_min + 10.0:
        fix_s = h_cm / (cur_max - cur_min)
        verts[:, 1] = (verts[:, 1] - cur_min) * fix_s
        bones[:, 1] = (bones[:, 1] - cur_min) * fix_s

    # Extract exact anatomical landmarks in cm from final normalized mesh + skeleton
    neck01 = bpos('neck01', (0, h_cm * 0.83, 0))
    sh_l_bone = bpos('upperarm01.L', (18, h_cm * 0.81, 0))
    sh_r_bone = bpos('upperarm01.R', (-18, h_cm * 0.81, 0))
    sh01_l = bpos('shoulder01.L', (11, h_cm * 0.82, 0))
    sh01_r = bpos('shoulder01.R', (-11, h_cm * 0.82, 0))
    elbow_l = bpos('lowerarm01.L', (30, h_cm * 0.67, 0))
    wrist_l = bpos('wrist.L', (42, h_cm * 0.54, 4))
    wrist_r = bpos('wrist.R', (-42, h_cm * 0.54, 4))
    spine01 = bpos('spine01', (0, h_cm * 0.74, 0))
    spine02 = bpos('spine02', (0, h_cm * 0.68, 0))
    spine04 = bpos('spine04', (0, h_cm * 0.59, 0))
    pelvis = bpos('spine05', (0, h_cm * 0.53, 0))
    up_leg_l = bpos('upperleg01.L', (10, h_cm * 0.52, 0))
    up_leg_r = bpos('upperleg01.R', (-10, h_cm * 0.52, 0))
    thigh_l = bpos('upperleg02.L', (10.5, h_cm * 0.43, 0))
    thigh_r = bpos('upperleg02.R', (-10.5, h_cm * 0.43, 0))
    knee_l = bpos('lowerleg01.L', (12, h_cm * 0.28, 0))
    knee_r = bpos('lowerleg01.R', (-12, h_cm * 0.28, 0))
    ankle_l = bpos('foot.L', (15, h_cm * 0.045, 0))
    ankle_r = bpos('foot.R', (-15, h_cm * 0.045, 0))

    # HPS (High Point Shoulder): surface point at base of neck/shoulder slope (x ~ 6.5cm)
    hps_band = verts[(verts[:, 0] >= 5.0) & (verts[:, 0] <= 8.5) & (verts[:, 1] >= sh_l_bone[1] - 1.0) & (verts[:, 1] <= neck01[1] + 5.0)]
    if len(hps_band) >= 4:
        hps_idx = int(np.argmax(hps_band[:, 1]))
        hps_pt = hps_band[hps_idx]
    else:
        hps_pt = np.array([6.5, max(sh01_l[1], neck01[1] - 0.8), neck01[2]], dtype=np.float64)

    # CB (Center Back neck): backmost surface point near x=0 at neck01 height
    cb_band = verts[(np.abs(verts[:, 0]) <= 2.2) & (np.abs(verts[:, 1] - neck01[1]) <= 2.2)]
    if len(cb_band) >= 4:
        cb_idx = int(np.argmin(cb_band[:, 2]))
        cb_pt = cb_band[cb_idx]
    else:
        cb_pt = np.array([0.0, neck01[1], neck01[2] - 6.0], dtype=np.float64)

    # Shoulder outer points (acromion seam position)
    sh_y = float(0.5 * (sh_l_bone[1] + sh_r_bone[1]))
    sh_x_est = float(max(abs(sh_l_bone[0]), abs(sh_r_bone[0])) + 2.6)
    sh_z = float(0.5 * (sh_l_bone[2] + sh_r_bone[2]))

    # Torso cross-sections (strictly inside arm joints so arms never inflate chest/waist!)
    arm_inner_x = max(13.0, float(abs(sh_l_bone[0])) - 1.2)
    chest_y = float(0.5 * (spine01[1] + spine02[1]))
    chest_hw, chest_fz, chest_bz = _torso_slice_metrics(verts, chest_y, 3.0, arm_inner_x)
    waist_y = float(spine04[1])
    waist_hw, waist_fz, waist_bz = _torso_slice_metrics(verts, waist_y, 2.5, arm_inner_x)
    pelvis_y = float(pelvis[1])
    crotch_y = _find_crotch_y(verts, float(0.5 * (knee_l[1] + knee_r[1])), pelvis_y)
    hip_mid_y = float(0.5 * (pelvis_y + crotch_y) + 1.5)
    hip_hw, hip_fz, hip_bz = _torso_slice_metrics(verts, hip_mid_y, 3.0, arm_inner_x + 4.0)

    # Thigh & ankle metrics (single leg radius)
    thigh_y = float(0.5 * (thigh_l[1] + thigh_r[1]))
    knee_y = float(0.5 * (knee_l[1] + knee_r[1]))
    ankle_y = float(0.5 * (ankle_l[1] + ankle_r[1]))

    left_thigh_pts = verts[(verts[:, 0] > 1.5) & (np.abs(verts[:, 1] - thigh_y) <= 2.5)]
    if len(left_thigh_pts) >= 8:
        thigh_hw = round(float((np.percentile(left_thigh_pts[:, 0], 96) - np.percentile(left_thigh_pts[:, 0], 4)) * 0.5), 2)
        thigh_hd = round(float((np.percentile(left_thigh_pts[:, 2], 96) - np.percentile(left_thigh_pts[:, 2], 4)) * 0.5), 2)
        left_leg_x = round(float(np.mean(left_thigh_pts[:, 0])), 2)
    else:
        thigh_hw, thigh_hd, left_leg_x = 8.8, 9.0, round(float(abs(thigh_l[0])), 2)

    left_ankle_pts = verts[(verts[:, 0] > 1.5) & (np.abs(verts[:, 1] - ankle_y) <= 2.0)]
    if len(left_ankle_pts) >= 6:
        ankle_hw = round(float((np.percentile(left_ankle_pts[:, 0], 95) - np.percentile(left_ankle_pts[:, 0], 5)) * 0.5), 2)
        ankle_leg_x = round(float(np.mean(left_ankle_pts[:, 0])), 2)
    else:
        ankle_hw, ankle_leg_x = 4.2, round(float(abs(ankle_l[0])), 2)

    arm_len = float(np.linalg.norm(elbow_l - sh_l_bone) + np.linalg.norm(wrist_l - elbow_l))

    def pt_dict(arr: np.ndarray) -> dict[str, float]:
        return {'x': round(float(arr[0]), 2), 'y': round(float(arr[1]), 2), 'z': round(float(arr[2]), 2)}

    landmarks_cm = {
        'floor_y': 0.0,
        'head_top_y': round(float(verts[:, 1].max()), 2),
        'hps': pt_dict(hps_pt),
        'cb': pt_dict(cb_pt),
        'shoulder_left': {'x': round(sh_x_est, 2), 'y': round(sh_y, 2), 'z': round(sh_z, 2)},
        'shoulder_right': {'x': round(-sh_x_est, 2), 'y': round(sh_y, 2), 'z': round(sh_z, 2)},
        'shoulder_width_cm': round(sh_x_est * 2.0, 1),
        'chest_y': round(chest_y, 2),
        'chest_half_w': chest_hw,
        'chest_front_z': chest_fz,
        'chest_back_z': chest_bz,
        'waist_y': round(waist_y, 2),
        'waist_half_w': waist_hw,
        'waist_front_z': waist_fz,
        'waist_back_z': waist_bz,
        'pelvis_y': round(pelvis_y, 2),
        'hip_mid_y': round(hip_mid_y, 2),
        'hip_half_w': hip_hw,
        'hip_front_z': hip_fz,
        'hip_back_z': hip_bz,
        'wrist_left': pt_dict(wrist_l),
        'wrist_right': pt_dict(wrist_r),
        'wrist_y': round(float(0.5 * (wrist_l[1] + wrist_r[1])), 2),
        'arm_length_cm': round(arm_len, 1),
        'crotch_y': round(crotch_y, 2),
        'thigh_y': round(thigh_y, 2),
        'thigh_half_w': thigh_hw,
        'thigh_half_d': thigh_hd,
        'left_leg_x': left_leg_x,
        'right_leg_x': round(-left_leg_x, 2),
        'knee_y': round(knee_y, 2),
        'ankle_y': round(ankle_y, 2),
        'ankle_half_w': ankle_hw,
        'ankle_leg_x': ankle_leg_x,
        'hip_joint_y': round(float(0.5 * (up_leg_l[1] + up_leg_r[1])), 2),
    }

    # Lightweight rounded flat arrays ready for Three.js BufferGeometry (1 unit = 1 cm)
    vertices_flat = np.round(verts, 2).reshape(-1).tolist()

    result = {
        'unit': 'cm',
        'height_cm': h_cm,
        'weight_kg': w_kg,
        'gender': norm_gender,
        'torso_leg_ratio': tl_ratio,
        'custom_inseam_cm': inseam_opt,
        'vertex_count': int(verts.shape[0]),
        'face_count': int(len(faces_flat) // 3),
        'vertices': vertices_flat,
        'faces': faces_flat,
        'landmarks_cm': landmarks_cm,
        'body_baseline': baseline,
        'inference_ms': round((time.perf_counter() - started) * 1000, 1),
    }

    _MESH_CACHE[cache_key] = result
    while len(_MESH_CACHE) > _MESH_CACHE_MAX:
        _MESH_CACHE.popitem(last=False)
    return result
