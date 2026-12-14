"""3D Parametric Sewing Pattern + NVIDIA Warp XPBD Cloth Physics Simulator for FITSCENE.

Supports a 2-tier hybrid execution model:
1. Remote Free Google Colab T4 GPU worker (`COLAB_GPU_URL` / `/sim3d`) for high-resolution CUDA draping.
2. Local CPU NVIDIA Warp (`warp-lang`) XPBD cloth solver fallback (0 won, always available).

Generates 2D-pattern-derived 3D garment meshes sized in exact cm from shopping mall size charts,
drapes them over the user's 1:1 cm anatomical body landmarks under gravity & fabric material physics,
and returns per-vertex clearance (`ease_cm`), mechanical fabric tension (`strain`), and regional summary.
"""
from __future__ import annotations

from collections import OrderedDict
import json
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import numpy as np

from server.anny_avatar import generate_anny_mannequin
from server.llm_client import load_dotenv

_WARP_LOCK = threading.Lock()
_WARP_READY = False
_WARP_MOD: Any = None
_SIM_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_SIM_CACHE_MAX = 24

# Fabric physical presets (calibrated XPBD stretch/bend compliance in cm-unit system)
FABRIC_PHYSICS: dict[str, dict[str, Any]] = {
    'cotton': {
        'label': '면 / 코튼',
        'stretch_compliance': 3.5e-6,
        'bend_compliance': 1.2e-4,
        'gravity_scale': 1.0,
        'damping': 0.94,
        'drape_wave': 0.55,
    },
    'denim': {
        'label': '데님',
        'stretch_compliance': 1.2e-6,
        'bend_compliance': 3.8e-5,
        'gravity_scale': 1.10,
        'damping': 0.93,
        'drape_wave': 0.28,
    },
    'knit': {
        'label': '니트 / 스웨터',
        'stretch_compliance': 9.5e-6,
        'bend_compliance': 2.6e-4,
        'gravity_scale': 1.15,
        'damping': 0.94,
        'drape_wave': 0.72,
    },
    'wool': {
        'label': '울 / 모직',
        'stretch_compliance': 4.5e-6,
        'bend_compliance': 8.5e-5,
        'gravity_scale': 1.12,
        'damping': 0.935,
        'drape_wave': 0.46,
    },
    'nylon': {
        'label': '나일론 / 기능성',
        'stretch_compliance': 2.0e-6,
        'bend_compliance': 1.1e-4,
        'gravity_scale': 0.80,
        'damping': 0.95,
        'drape_wave': 0.62,
    },
    'spandex': {
        'label': '스판 / 신축성 혼방',
        'stretch_compliance': 2.2e-5,
        'bend_compliance': 3.2e-4,
        'gravity_scale': 0.95,
        'damping': 0.945,
        'drape_wave': 0.60,
    },
    'leather': {
        'label': '레더 / 가죽',
        'stretch_compliance': 8.0e-7,
        'bend_compliance': 2.0e-5,
        'gravity_scale': 1.05,
        'damping': 0.925,
        'drape_wave': 0.20,
    },
    'corduroy': {
        'label': '코듀로이',
        'stretch_compliance': 2.4e-6,
        'bend_compliance': 6.0e-5,
        'gravity_scale': 1.08,
        'damping': 0.935,
        'drape_wave': 0.35,
    },
}


def detect_fabric_key(material: str = '', product_name: str = '', category: str = '') -> str:
    txt = f'{material} {product_name} {category}'.lower()
    if any(k in txt for k in ('데님', 'denim', '청바지', '진', 'jean')):
        return 'denim'
    if any(k in txt for k in ('스판', '엘라스틴', '폴리우레탄', 'spandex', 'elastane', 'stretch', '레깅스')):
        return 'spandex'
    if any(k in txt for k in ('가죽', '레더', 'leather', '무스탕', '스웨이드')):
        return 'leather'
    if any(k in txt for k in ('코듀로이', '골덴', 'corduroy')):
        return 'corduroy'
    if any(k in txt for k in ('니트', '스웨터', '가디건', '캐시미어', 'knit', 'sweater', 'cardigan')):
        return 'knit'
    if any(k in txt for k in ('울', '모직', '트위드', '플란넬', '슬랙스', 'wool', 'slacks', '블레이저', '코트')):
        return 'wool'
    if any(k in txt for k in ('나일론', '바람막이', '패딩', '폴리', '윈드', 'nylon', 'windbreaker', 'shell')):
        return 'nylon'
    return 'cotton'


def _ellipse_perimeter(rx: float, rz: float) -> float:
    """Ramanujan perimeter approximation for an ellipse with semi-axes (rx, rz)."""
    a = max(0.5, rx)
    b = max(0.5, rz)
    return math.pi * (3.0 * (a + b) - math.sqrt(max(1e-6, (3.0 * a + b) * (a + 3.0 * b))))


def _ellipse_axes_from_flat(flat_width_cm: float, aspect_k: float = 0.72) -> tuple[float, float]:
    """Convert laid-flat garment cross-section width (half-circumference) into 3D ellipse (rx, rz)."""
    circ = max(12.0, float(flat_width_cm) * 2.0)
    k = max(0.45, min(1.0, aspect_k))
    unit_perim = math.pi * (3.0 * (1.0 + k) - math.sqrt((3.0 + k) * (1.0 + 3.0 * k)))
    rx = circ / max(1.0, unit_perim)
    return rx, rx * k


def normalize_gpu_url(raw_url: str) -> str:
    url = (raw_url or '').strip().rstrip('/')
    for suffix in ('/sim3d', '/tryon', '/health'):
        if url.endswith(suffix):
            url = url[:-len(suffix)].rstrip('/')
    if not url:
        return ''
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        raise ValueError('유효한 http:// 또는 https:// 서버 주소를 입력해 주세요.')
    return url


def gpu_server_config(override_url: str = '') -> dict[str, Any]:
    load_dotenv()
    env_url = os.environ.get('COLAB_GPU_URL', '').strip()
    raw = (override_url or env_url).strip()
    valid = False
    normalized = ''
    if raw:
        try:
            normalized = normalize_gpu_url(raw)
            valid = bool(normalized)
        except ValueError:
            valid = False
    return {
        'configured': valid,
        'has_env_url': bool(env_url),
        'url': normalized,
    }


def test_gpu_server(override_url: str = '') -> dict[str, Any]:
    """Ping /health on the configured remote GPU worker."""
    started = time.perf_counter()
    cfg = gpu_server_config(override_url)
    if not cfg['configured']:
        return {
            'configured': False,
            'connected': False,
            'gpu_name': '',
            'capabilities': {'sim3d': False, 'tryon': False},
            'latency_ms': 0.0,
            'message': '외부 고화질 서버 주소가 아직 입력되지 않았어요. 기본 로컬 모드로 바로 사용할 수 있어요.',
        }

    req = urllib.request.Request(
        f"{cfg['url']}/health",
        headers={'User-Agent': 'FITSCENE-GPU-Client/1.0'},
        method='GET',
    )
    try:
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            raw = resp.read().decode('utf-8', errors='replace')
            data = json.loads(raw) if raw.strip().startswith('{') else {}
        latency = round((time.perf_counter() - started) * 1000, 1)
        gpu_name = str(data.get('gpu') or data.get('gpu_name') or '고화질 가속 서버')
        caps = data.get('capabilities') or {}
        sim3d_ok = bool(caps.get('sim3d', True))
        tryon_ok = bool(caps.get('tryon', True))
        return {
            'configured': True,
            'connected': True,
            'gpu_name': gpu_name,
            'capabilities': {'sim3d': sim3d_ok, 'tryon': tryon_ok},
            'latency_ms': latency,
            'message': f'연결됨 ({latency:.0f}ms) · 고화질 물리 시뮬레이션 사용 가능',
        }
    except Exception:
        return {
            'configured': True,
            'connected': False,
            'gpu_name': '',
            'capabilities': {'sim3d': False, 'tryon': False},
            'latency_ms': round((time.perf_counter() - started) * 1000, 1),
            'message': '외부 서버에 응답이 없어요. 꺼져 있는 동안 자동으로 로컬 시뮬레이션이 실행돼요.',
        }


def _init_warp():
    """Initialize NVIDIA Warp lazily on CPU (thread-safe) and compile XPBD cloth kernels."""
    global _WARP_READY, _WARP_MOD
    if _WARP_READY and _WARP_MOD is not None:
        return _WARP_MOD
    with _WARP_LOCK:
        if _WARP_READY and _WARP_MOD is not None:
            return _WARP_MOD
        import warp as wp
        wp.config.quiet = True
        wp.init()

        @wp.kernel
        def predict_positions(
            pos: wp.array(dtype=wp.vec3),
            vel: wp.array(dtype=wp.vec3),
            inv_mass: wp.array(dtype=float),
            anchor_pos: wp.array(dtype=wp.vec3),
            anchor_k: wp.array(dtype=float),
            pred: wp.array(dtype=wp.vec3),
            dt: float,
            gravity_y: float,
            damping: float,
        ):
            i = wp.tid()
            im = inv_mass[i]
            p = pos[i]
            if im <= 0.0:
                pred[i] = p
                return
            v = vel[i] * damping
            v = v + wp.vec3(0.0, gravity_y * dt, 0.0)
            ak = anchor_k[i]
            if ak > 0.0:
                v = v + (anchor_pos[i] - p) * (ak * dt)
            pred[i] = p + v * dt

        @wp.kernel
        def accumulate_edge_constraints(
            pred: wp.array(dtype=wp.vec3),
            inv_mass: wp.array(dtype=float),
            edge_a: wp.array(dtype=int),
            edge_b: wp.array(dtype=int),
            rest_len: wp.array(dtype=float),
            compliance: wp.array(dtype=float),
            delta_sum: wp.array(dtype=wp.vec3),
            delta_cnt: wp.array(dtype=float),
            inv_dt2: float,
        ):
            e = wp.tid()
            a = edge_a[e]
            b = edge_b[e]
            wa = inv_mass[a]
            wb = inv_mass[b]
            w_sum = wa + wb
            if w_sum <= 1e-8:
                return
            pa = pred[a]
            pb = pred[b]
            diff = pa - pb
            dist = wp.length(diff)
            if dist <= 1e-6:
                return
            c = dist - rest_len[e]
            alpha = compliance[e] * inv_dt2
            lam = -c / (w_sum + alpha)
            corr = (diff / dist) * lam
            if wa > 0.0:
                wp.atomic_add(delta_sum, a, corr * wa)
                wp.atomic_add(delta_cnt, a, 1.0)
            if wb > 0.0:
                wp.atomic_add(delta_sum, b, -corr * wb)
                wp.atomic_add(delta_cnt, b, 1.0)

        @wp.kernel
        def apply_deltas_and_collide(
            pred: wp.array(dtype=wp.vec3),
            inv_mass: wp.array(dtype=float),
            delta_sum: wp.array(dtype=wp.vec3),
            delta_cnt: wp.array(dtype=float),
            region_id: wp.array(dtype=int),
            slice_y: wp.array(dtype=float),
            slice_rx: wp.array(dtype=float),
            slice_rz: wp.array(dtype=float),
            slice_zc: wp.array(dtype=float),
            num_slices: int,
            cap_p0: wp.array(dtype=wp.vec3),
            cap_p1: wp.array(dtype=wp.vec3),
            cap_r0: wp.array(dtype=float),
            cap_r1: wp.array(dtype=float),
            skin_margin: float,
            omega: float,
        ):
            i = wp.tid()
            if inv_mass[i] <= 0.0:
                return
            p = pred[i]
            cnt = delta_cnt[i]
            if cnt > 0.0:
                p = p + (delta_sum[i] / cnt) * omega

            # Never sink below floor
            if p[1] < 0.5:
                p = wp.vec3(p[0], 0.5, p[2])

            rid = region_id[i]
            if rid == 0:
                y = p[1]
                y_lo = slice_y[0]
                y_hi = slice_y[num_slices - 1]
                yc = wp.clamp(y, y_lo, y_hi)
                rx = slice_rx[0]
                rz = slice_rz[0]
                zc = slice_zc[0]
                for s in range(0, 7):
                    if s < num_slices - 1:
                        y0 = slice_y[s]
                        y1 = slice_y[s + 1]
                        if yc >= y0 and yc <= y1:
                            t = (yc - y0) / wp.max(1e-4, y1 - y0)
                            rx = slice_rx[s] * (1.0 - t) + slice_rx[s + 1] * t
                            rz = slice_rz[s] * (1.0 - t) + slice_rz[s + 1] * t
                            zc = slice_zc[s] * (1.0 - t) + slice_zc[s + 1] * t
                rx_m = rx + skin_margin
                rz_m = rz + skin_margin
                dx = p[0]
                dz = p[2] - zc
                nx = dx / wp.max(1.0, rx_m)
                nz = dz / wp.max(1.0, rz_m)
                rad = wp.sqrt(nx * nx + nz * nz)
                if rad < 1.0:
                    if rad < 1e-4:
                        p = wp.vec3(dx, p[1], zc + rz_m)
                    else:
                        scale = 1.0 / rad
                        p = wp.vec3(dx * scale, p[1], zc + dz * scale)
            else:
                cidx = rid - 1
                if cidx >= 0 and cidx < 4:
                    a = cap_p0[cidx]
                    b = cap_p1[cidx]
                    ab = b - a
                    ab_len2 = wp.dot(ab, ab)
                    t = wp.clamp(wp.dot(p - a, ab) / wp.max(1e-4, ab_len2), 0.0, 1.0)
                    closest = a + ab * t
                    rad_lim = (cap_r0[cidx] * (1.0 - t) + cap_r1[cidx] * t) + skin_margin
                    diff = p - closest
                    dist = wp.length(diff)
                    if dist < rad_lim:
                        if dist < 1e-4:
                            p = closest + wp.vec3(0.0, 0.0, rad_lim)
                        else:
                            p = closest + (diff / dist) * rad_lim

            pred[i] = p

        @wp.kernel
        def finalize_step(
            pos: wp.array(dtype=wp.vec3),
            pred: wp.array(dtype=wp.vec3),
            vel: wp.array(dtype=wp.vec3),
            inv_mass: wp.array(dtype=float),
            inv_dt: float,
        ):
            i = wp.tid()
            if inv_mass[i] <= 0.0:
                vel[i] = wp.vec3(0.0, 0.0, 0.0)
                return
            p_old = pos[i]
            p_new = pred[i]
            vel[i] = (p_new - p_old) * inv_dt
            pos[i] = p_new

        _WARP_MOD = {
            'wp': wp,
            'predict_positions': predict_positions,
            'accumulate_edge_constraints': accumulate_edge_constraints,
            'apply_deltas_and_collide': apply_deltas_and_collide,
            'finalize_step': finalize_step,
        }
        _WARP_READY = True
        return _WARP_MOD


def _build_body_collider_params(lm: dict[str, Any]) -> dict[str, np.ndarray]:
    """Build exact 1:1 cm analytical torso slices & 4 limb capsules from landmarks_cm."""
    hps_y = float(lm['hps']['y'])
    sh_y = float(lm['shoulder_left']['y'])
    chest_y = float(lm['chest_y'])
    waist_y = float(lm['waist_y'])
    hip_y = float(lm['hip_mid_y'])
    crotch_y = float(lm['crotch_y'])

    chest_zc = 0.5 * (float(lm['chest_front_z']) + float(lm['chest_back_z']))
    chest_rz = max(6.5, 0.5 * (float(lm['chest_front_z']) - float(lm['chest_back_z'])))
    waist_zc = 0.5 * (float(lm['waist_front_z']) + float(lm['waist_back_z']))
    waist_rz = max(6.0, 0.5 * (float(lm['waist_front_z']) - float(lm['waist_back_z'])))
    hip_zc = 0.5 * (float(lm['hip_front_z']) + float(lm['hip_back_z']))
    hip_rz = max(7.0, 0.5 * (float(lm['hip_front_z']) - float(lm['hip_back_z'])))

    sh_hw = max(14.0, float(lm['shoulder_width_cm']) * 0.5)
    chest_hw = max(11.5, float(lm['chest_half_w']))
    waist_hw = max(10.0, float(lm['waist_half_w']))
    hip_hw = max(12.5, float(lm['hip_half_w']))
    neck_hw = max(5.6, float(lm['hps']['x']) * 0.88)

    slices = sorted([
        (max(1.0, crotch_y - 4.0), hip_hw * 0.90, hip_rz * 0.88, hip_zc),
        (crotch_y, hip_hw * 0.96, hip_rz * 0.94, hip_zc),
        (hip_y, hip_hw, hip_rz, hip_zc),
        (waist_y, waist_hw, waist_rz, waist_zc),
        (chest_y, chest_hw, chest_rz, chest_zc),
        (sh_y, sh_hw * 0.94, chest_rz * 0.84, chest_zc),
        (hps_y + 1.0, neck_hw, max(5.5, chest_rz * 0.56), chest_zc - 0.5),
    ], key=lambda item: item[0])

    sy, srx, srz, szc = [], [], [], []
    last_y = -1e6
    for y, rx, rz, zc in slices:
        if y <= last_y + 0.2:
            y = last_y + 0.5
        last_y = y
        sy.append(y)
        srx.append(rx)
        srz.append(rz)
        szc.append(zc)

    sh_l = lm['shoulder_left']
    sh_r = lm['shoulder_right']
    wr_l = lm['wrist_left']
    wr_r = lm['wrist_right']

    thigh_hw = max(6.2, float(lm.get('thigh_half_w', 8.5)))
    ankle_hw = max(3.4, float(lm.get('ankle_half_w', 4.1)))
    leg_x = max(5.5, abs(float(lm.get('left_leg_x', 9.2))))
    ankle_x = max(5.0, abs(float(lm.get('ankle_leg_x', leg_x))))
    ankle_y = max(2.0, float(lm.get('ankle_y', 7.5)))
    arm_top_r = max(4.2, min(6.2, chest_rz * 0.42))
    arm_wr_r = max(2.8, arm_top_r * 0.62)

    cap_p0 = np.array([
        [float(sh_l['x']), float(sh_l['y']), float(sh_l['z'])],
        [float(sh_r['x']), float(sh_r['y']), float(sh_r['z'])],
        [leg_x, crotch_y + 1.5, hip_zc],
        [-leg_x, crotch_y + 1.5, hip_zc],
    ], dtype=np.float32)
    cap_p1 = np.array([
        [float(wr_l['x']), float(wr_l['y']), float(wr_l['z'])],
        [float(wr_r['x']), float(wr_r['y']), float(wr_r['z'])],
        [ankle_x, ankle_y, hip_zc],
        [-ankle_x, ankle_y, hip_zc],
    ], dtype=np.float32)
    cap_r0 = np.array([arm_top_r, arm_top_r, thigh_hw, thigh_hw], dtype=np.float32)
    cap_r1 = np.array([arm_wr_r, arm_wr_r, ankle_hw, ankle_hw], dtype=np.float32)

    return {
        'slice_y': np.array(sy, dtype=np.float32),
        'slice_rx': np.array(srx, dtype=np.float32),
        'slice_rz': np.array(srz, dtype=np.float32),
        'slice_zc': np.array(szc, dtype=np.float32),
        'cap_p0': cap_p0,
        'cap_p1': cap_p1,
        'cap_r0': cap_r0,
        'cap_r1': cap_r1,
    }


def _generate_top_pattern_mesh(
    lm: dict[str, Any],
    measurements: dict[str, float],
    top_anchor: str,
    fabric_cfg: dict[str, Any],
    category: str,
) -> dict[str, Any]:
    """Build a 2D-pattern-derived 3D top/outerwear garment mesh (torso + 2 sleeves) in exact cm."""
    start_y = float(lm['hps']['y']) if top_anchor == 'hps' else float(lm['cb']['y'])
    sh_y = float(lm['shoulder_left']['y'])
    chest_y = float(lm['chest_y'])
    waist_y = float(lm['waist_y'])
    hip_y = float(lm['hip_mid_y'])

    length_cm = float(measurements.get('length') or round(start_y - hip_y + 2.0, 1))
    hem_y = max(8.0, start_y - length_cm)

    body_sh_half = float(lm['shoulder_width_cm']) * 0.5
    body_chest_half = float(lm['chest_half_w'])
    body_chest_d = max(7.0, 0.5 * (float(lm['chest_front_z']) - float(lm['chest_back_z'])))
    body_chest_k = max(0.58, min(0.84, body_chest_d / max(1.0, body_chest_half)))
    body_chest_flat = _ellipse_perimeter(body_chest_half, body_chest_d) * 0.5
    chest_zc = 0.5 * (float(lm['chest_front_z']) + float(lm['chest_back_z']))
    waist_zc = 0.5 * (float(lm['waist_front_z']) + float(lm['waist_back_z']))
    hip_zc = 0.5 * (float(lm['hip_front_z']) + float(lm['hip_back_z']))

    is_outer = category == '아우터'
    sh_half = float(measurements.get('shoulder') or (body_sh_half * 2.0 + (4.5 if is_outer else 2.5))) * 0.5
    chest_flat = float(measurements.get('chest') or (body_chest_flat + (11.0 if is_outer else 8.0)))
    chest_rx_raw, chest_rz_raw = _ellipse_axes_from_flat(chest_flat, body_chest_k)

    sleeve_cm = float(measurements.get('sleeve') or (float(lm['arm_length_cm']) * (0.96 if is_outer else 0.90)))
    sleeve_cm = max(16.0, min(float(lm['arm_length_cm']) + 12.0, sleeve_cm))

    n_u = 36
    n_v = 22
    drape_amp = float(fabric_cfg['drape_wave'])
    ease_chest = chest_rx_raw - body_chest_half
    ease_sh = sh_half - body_sh_half

    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    inv_mass: list[float] = []
    anchor_pos: list[list[float]] = []
    anchor_k: list[float] = []
    region_id: list[int] = []
    faces: list[list[int]] = []

    neck_rx = max(6.8, float(lm['hps']['x']) + 0.9)
    neck_rz = max(6.4, body_chest_d * 0.60)
    sh_rx = max(body_sh_half - 0.6, sh_half)
    sh_rz = max(body_chest_d * 0.80, chest_rz_raw * 0.88)
    chest_rx = max(body_chest_half - 0.8, chest_rx_raw)
    chest_rz = max(body_chest_d - 0.6, chest_rz_raw)
    waist_rx = max(float(lm['waist_half_w']) - 0.6, chest_rx * (0.97 if ease_chest >= 2.5 else 0.93))
    waist_rz = max(0.5 * (float(lm['waist_front_z']) - float(lm['waist_back_z'])) - 0.4, chest_rz * 0.94)
    hem_rx = max(float(lm['hip_half_w']) - 0.5, chest_rx * (0.99 if is_outer else 0.95))
    hem_rz = max(0.5 * (float(lm['hip_front_z']) - float(lm['hip_back_z'])) - 0.4, chest_rz * 0.95)

    for iv in range(n_v):
        tv = iv / (n_v - 1)
        y_base = start_y * (1.0 - tv) + hem_y * tv

        if y_base >= sh_y:
            t_top = max(0.0, min(1.0, (start_y - y_base) / max(1.0, start_y - sh_y)))
            rx = neck_rx + (sh_rx - neck_rx) * (t_top ** 0.72)
            rz = neck_rz + (sh_rz - neck_rz) * (t_top ** 0.75)
            zc = chest_zc
        elif y_base >= chest_y:
            t_sc = (sh_y - y_base) / max(1.0, sh_y - chest_y)
            rx = sh_rx + (chest_rx - sh_rx) * t_sc
            rz = sh_rz + (chest_rz - sh_rz) * t_sc
            zc = chest_zc
        elif y_base >= waist_y:
            t_cw = (chest_y - y_base) / max(1.0, chest_y - waist_y)
            rx = chest_rx + (waist_rx - chest_rx) * t_cw
            rz = chest_rz + (waist_rz - chest_rz) * t_cw
            zc = chest_zc * (1.0 - t_cw) + waist_zc * t_cw
        else:
            t_wh = max(0.0, min(1.0, (waist_y - y_base) / max(1.0, waist_y - min(hem_y, hip_y - 2.0))))
            rx = waist_rx + (hem_rx - waist_rx) * t_wh
            rz = waist_rz + (hem_rz - waist_rz) * t_wh
            zc = waist_zc * (1.0 - t_wh) + hip_zc * t_wh

        for iu in range(n_u):
            ang = (iu / n_u) * math.tau
            ca = math.cos(ang)
            sa = math.sin(ang)

            y = y_base
            if iv <= 2:
                front_scoop = max(0.0, sa) ** 1.6
                back_scoop = max(0.0, -sa) ** 1.8
                collar_drop = (1.0 - iv / 3.0) * (front_scoop * (4.4 if not is_outer else 5.6) + back_scoop * 1.4)
                y -= collar_drop

            # Natural gravity drape fold seeding proportional to excess fabric ease
            fold_factor = max(0.0, min(1.0, max(0.0, ease_chest) / 6.5)) * (tv ** 1.35) * drape_amp
            ripple = 1.0 + fold_factor * (0.045 * math.sin(ang * 6.0 + tv * 2.2) + 0.022 * math.cos(ang * 9.0 - tv * 1.6))

            x = ca * rx * ripple
            z = zc + sa * rz * ripple
            verts.append([x, y, z])
            uvs.append([iu / n_u * 2.2, (1.0 - tv) * (length_cm / 42.0)])

            if iv == 0:
                inv_mass.append(0.0)
                anchor_k.append(0.0)
            elif iv == 1:
                inv_mass.append(0.55)
                anchor_k.append(60.0)
            elif iv == 2 and abs(ca) > 0.62:
                inv_mass.append(0.75)
                anchor_k.append(28.0 if ease_sh < 2.5 else 14.0)
            else:
                inv_mass.append(1.0)
                anchor_k.append(0.0)
            anchor_pos.append([x, y, z])
            region_id.append(0)

    for iv in range(n_v - 1):
        for iu in range(n_u):
            iu_next = (iu + 1) % n_u
            a = iv * n_u + iu
            b = iv * n_u + iu_next
            c = (iv + 1) * n_u + iu
            d = (iv + 1) * n_u + iu_next
            if is_outer and abs(iu - n_u // 4) == 0 and iv >= 1:
                continue
            faces.append([a, c, b])
            faces.append([b, c, d])

    # Left & Right Sleeves along exact avatar arm vectors
    extra_seam_edges: list[tuple[int, int, float]] = []
    n_su = 16
    n_sv = 13
    arm_base_r = max(4.2, min(6.2, body_chest_d * 0.42))
    sleeve_top_r = max(arm_base_r + 0.4, arm_base_r + max(0.3, ease_chest * 0.48))
    sleeve_end_r = max(3.6, sleeve_top_r * (0.90 if sleeve_cm < 34.0 else 0.72))

    for side in [1, -1]:
        sh_b = lm['shoulder_left'] if side > 0 else lm['shoulder_right']
        wr_b = lm['wrist_left'] if side > 0 else lm['wrist_right']
        sh_vec = np.array([float(sh_b['x']), float(sh_b['y']), float(sh_b['z'])], dtype=np.float64)
        wr_vec = np.array([float(wr_b['x']), float(wr_b['y']), float(wr_b['z'])], dtype=np.float64)
        arm_dir = wr_vec - sh_vec
        arm_dir /= max(1e-5, float(np.linalg.norm(arm_dir)))

        ref_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u_ax = np.cross(arm_dir, ref_up)
        if np.linalg.norm(u_ax) < 1e-3:
            u_ax = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u_ax /= np.linalg.norm(u_ax)
        v_ax = np.cross(arm_dir, u_ax)
        v_ax /= np.linalg.norm(v_ax)

        drop_extra = max(0.0, min(5.5, sh_half - body_sh_half))
        sleeve_origin = sh_vec + arm_dir * (drop_extra * 0.35) + np.array([side * drop_extra * 0.25, -0.8, 0.0])

        base_idx = len(verts)
        for iv in range(n_sv):
            tv = iv / (n_sv - 1)
            center = sleeve_origin + arm_dir * (tv * sleeve_cm)
            r_cur = sleeve_top_r * (1.0 - tv) + sleeve_end_r * tv
            for iu in range(n_su):
                ang = (iu / n_su) * math.tau
                fold = 1.0 + max(0.0, min(0.8, max(0.0, ease_chest) / 6.5)) * (tv ** 1.1) * drape_amp * 0.03 * math.sin(ang * 4.0 + tv * 4.0)
                pt = center + (u_ax * math.cos(ang) + v_ax * math.sin(ang)) * (r_cur * fold)
                verts.append([float(pt[0]), float(pt[1]), float(pt[2])])
                uvs.append([iu / n_su * 0.9, tv * (sleeve_cm / 42.0)])
                if iv == 0:
                    inv_mass.append(0.0)
                    anchor_k.append(0.0)
                elif iv == 1:
                    inv_mass.append(0.65)
                    anchor_k.append(45.0)
                else:
                    inv_mass.append(1.0)
                    anchor_k.append(4.0 if iv == n_sv - 1 else 0.0)
                anchor_pos.append([float(pt[0]), float(pt[1]), float(pt[2])])
                region_id.append(1 if side > 0 else 2)

        for iv in range(n_sv - 1):
            for iu in range(n_su):
                iu_next = (iu + 1) % n_su
                a = base_idx + iv * n_su + iu
                b = base_idx + iv * n_su + iu_next
                c = base_idx + (iv + 1) * n_su + iu
                d = base_idx + (iv + 1) * n_su + iu_next
                faces.append([a, b, c])
                faces.append([b, d, c])

        torso_arr = np.array(verts[:n_u * 6], dtype=np.float64)
        for iu in range(0, n_su, 2):
            sv_idx = base_idx + iu
            sv_pt = np.array(verts[sv_idx], dtype=np.float64)
            dists = np.linalg.norm(torso_arr - sv_pt, axis=1)
            nearest = int(np.argmin(dists))
            extra_seam_edges.append((sv_idx, nearest, float(max(0.8, dists[nearest] * 0.98))))

    return {
        'verts': np.array(verts, dtype=np.float32),
        'uvs': np.array(uvs, dtype=np.float32),
        'faces': np.array(faces, dtype=np.int32),
        'inv_mass': np.array(inv_mass, dtype=np.float32),
        'anchor_pos': np.array(anchor_pos, dtype=np.float32),
        'anchor_k': np.array(anchor_k, dtype=np.float32),
        'region_id': np.array(region_id, dtype=np.int32),
        'extra_seam_edges': extra_seam_edges,
        'target_hem_y': hem_y,
    }


def _generate_bottom_pattern_mesh(
    lm: dict[str, Any],
    measurements: dict[str, float],
    fabric_cfg: dict[str, Any],
    is_skirt: bool = False,
) -> dict[str, Any]:
    """Build a 2D-pattern-derived 3D trousers or skirt mesh in exact cm."""
    waist_y = float(lm['waist_y'])
    hip_y = float(lm['hip_mid_y'])
    crotch_y = float(lm['crotch_y'])
    ankle_y = float(lm['ankle_y'])

    length_cm = float(measurements.get('length') or round(waist_y - ankle_y + 2.0, 1))
    hem_y = max(1.0, waist_y - length_cm)
    rise_cm = float(measurements.get('rise') or max(24.0, waist_y - crotch_y + 2.0))
    crotch_shell_y = max(hem_y + 6.0, min(crotch_y + 1.0, waist_y - rise_cm + 3.5))

    body_waist_hw = float(lm['waist_half_w'])
    body_waist_d = max(6.5, 0.5 * (float(lm['waist_front_z']) - float(lm['waist_back_z'])))
    body_waist_k = max(0.58, min(0.88, body_waist_d / max(1.0, body_waist_hw)))
    body_waist_flat = _ellipse_perimeter(body_waist_hw, body_waist_d) * 0.5

    body_hip_hw = float(lm['hip_half_w'])
    body_hip_d = max(7.5, 0.5 * (float(lm['hip_front_z']) - float(lm['hip_back_z'])))
    waist_zc = 0.5 * (float(lm['waist_front_z']) + float(lm['waist_back_z']))
    hip_zc = 0.5 * (float(lm['hip_front_z']) + float(lm['hip_back_z']))

    waist_flat = float(measurements.get('waist') or (body_waist_flat + 2.5))
    waist_rx_raw, waist_rz_raw = _ellipse_axes_from_flat(waist_flat, body_waist_k)
    waist_rx = max(body_waist_hw - 0.8, waist_rx_raw)
    waist_rz = max(body_waist_d - 0.6, waist_rz_raw)
    waist_ease = waist_rx_raw - body_waist_hw

    hip_rx = max(body_hip_hw - 0.4, max(waist_rx + 2.4, body_hip_hw + max(0.8, waist_ease * 0.75)))
    hip_rz = max(body_hip_d - 0.4, body_hip_d + max(0.8, (hip_rx - body_hip_hw) * 0.65))

    body_thigh_hw = max(6.2, float(lm.get('thigh_half_w', 8.5)))
    body_thigh_flat = body_thigh_hw * math.pi  # ~half circumference of circular thigh
    thigh_flat = float(measurements.get('thigh') or (body_thigh_flat + 5.0))
    thigh_rx, thigh_rz = _ellipse_axes_from_flat(thigh_flat, 0.94)
    hem_flat = float(measurements.get('hem') or max(18.0, thigh_flat * 0.72))
    hem_rx, hem_rz = _ellipse_axes_from_flat(hem_flat, 0.94)
    drape_amp = float(fabric_cfg['drape_wave'])

    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    inv_mass: list[float] = []
    anchor_pos: list[list[float]] = []
    anchor_k: list[float] = []
    region_id: list[int] = []
    faces: list[list[int]] = []
    extra_seam_edges: list[tuple[int, int, float]] = []

    if is_skirt:
        n_u = 36
        n_v = 18
        flare_rx = max(hip_rx + 3.5, hem_rx * 1.95)
        flare_rz = max(hip_rz + 2.8, flare_rx * 0.78)
        for iv in range(n_v):
            tv = iv / (n_v - 1)
            y = waist_y * (1.0 - tv) + hem_y * tv
            if y >= hip_y:
                t_wh = (waist_y - y) / max(1.0, waist_y - hip_y)
                rx = waist_rx + (hip_rx - waist_rx) * t_wh
                rz = waist_rz + (hip_rz - waist_rz) * t_wh
                zc = waist_zc * (1.0 - t_wh) + hip_zc * t_wh
            else:
                t_hf = (hip_y - y) / max(1.0, hip_y - hem_y)
                rx = hip_rx + (flare_rx - hip_rx) * t_hf
                rz = hip_rz + (flare_rz - hip_rz) * t_hf
                zc = hip_zc
            for iu in range(n_u):
                ang = (iu / n_u) * math.tau
                ripple = 1.0 + (tv ** 1.4) * drape_amp * 0.06 * math.sin(ang * 8.0)
                x = math.cos(ang) * rx * ripple
                z = zc + math.sin(ang) * rz * ripple
                verts.append([x, y, z])
                uvs.append([iu / n_u * 2.2, (1.0 - tv) * (length_cm / 45.0)])
                inv_mass.append(0.0 if iv == 0 else (0.55 if iv == 1 else 1.0))
                anchor_pos.append([x, y, z])
                anchor_k.append(0.0 if iv != 1 else 55.0)
                region_id.append(0)
        for iv in range(n_v - 1):
            for iu in range(n_u):
                inext = (iu + 1) % n_u
                a = iv * n_u + iu
                b = iv * n_u + inext
                c = (iv + 1) * n_u + iu
                d = (iv + 1) * n_u + inext
                faces.append([a, c, b])
                faces.append([b, c, d])
    else:
        # 1) Pelvis / waistband block (waist_y -> crotch_shell_y)
        n_pu = 32
        n_pv = 10
        for iv in range(n_pv):
            tv = iv / (n_pv - 1)
            y = waist_y * (1.0 - tv) + crotch_shell_y * tv
            t_mid = math.sin(tv * math.pi * 0.65)
            rx = waist_rx + (hip_rx - waist_rx) * t_mid
            rz = waist_rz + (hip_rz - waist_rz) * t_mid
            zc = waist_zc * (1.0 - tv) + hip_zc * tv
            for iu in range(n_pu):
                ang = (iu / n_pu) * math.tau
                x = math.cos(ang) * rx
                z = zc + math.sin(ang) * rz
                verts.append([x, y, z])
                uvs.append([iu / n_pu * 2.0, (1.0 - tv) * (rise_cm / 45.0)])
                inv_mass.append(0.0 if iv == 0 else (0.50 if iv == 1 else 1.0))
                anchor_pos.append([x, y, z])
                anchor_k.append(0.0 if iv != 1 else 60.0)
                region_id.append(0)
        for iv in range(n_pv - 1):
            for iu in range(n_pu):
                inext = (iu + 1) % n_pu
                a = iv * n_pu + iu
                b = iv * n_pu + inext
                c = (iv + 1) * n_pu + iu
                d = (iv + 1) * n_pu + inext
                faces.append([a, c, b])
                faces.append([b, c, d])

        # 2) Twin leg panels (crotch_shell_y -> hem_y)
        n_lu = 20
        n_lv = 18
        leg_x_top = max(5.8, abs(float(lm.get('left_leg_x', 9.2))))
        leg_x_bot = max(5.2, abs(float(lm.get('ankle_leg_x', leg_x_top))))
        thigh_ease = max(0.0, thigh_rx - body_thigh_hw)
        pelvis_bottom_start = (n_pv - 1) * n_pu
        pelvis_bottom_arr = np.array(verts[pelvis_bottom_start:pelvis_bottom_start + n_pu], dtype=np.float64)

        for side in [1, -1]:
            base_idx = len(verts)
            for iv in range(n_lv):
                tv = iv / (n_lv - 1)
                y = crotch_shell_y * (1.0 - tv) + hem_y * tv
                cx = side * (leg_x_top * (1.0 - tv) + leg_x_bot * tv)
                r_x = thigh_rx * (1.0 - tv) + hem_rx * tv
                r_z = thigh_rz * (1.0 - tv) + hem_rz * tv
                for iu in range(n_lu):
                    ang = (iu / n_lu) * math.tau
                    fold = 1.0 + max(0.0, min(1.0, thigh_ease / 5.0)) * (tv ** 1.15) * drape_amp * 0.045 * math.sin(ang * 5.0 + tv * 3.0)
                    x = cx + math.cos(ang) * r_x * fold
                    z = hip_zc + math.sin(ang) * r_z * fold
                    verts.append([x, y, z])
                    uvs.append([iu / n_lu * 1.1, (1.0 - tv) * ((crotch_shell_y - hem_y) / 45.0)])
                    if iv == 0:
                        inv_mass.append(0.30)
                        anchor_k.append(75.0)
                    elif iv == 1:
                        inv_mass.append(0.80)
                        anchor_k.append(22.0)
                    else:
                        inv_mass.append(1.0)
                        anchor_k.append(0.0)
                    anchor_pos.append([x, y, z])
                    region_id.append(3 if side > 0 else 4)

            for iv in range(n_lv - 1):
                for iu in range(n_lu):
                    inext = (iu + 1) % n_lu
                    a = base_idx + iv * n_lu + iu
                    b = base_idx + iv * n_lu + inext
                    c = base_idx + (iv + 1) * n_lu + iu
                    d = base_idx + (iv + 1) * n_lu + inext
                    faces.append([a, c, b])
                    faces.append([b, c, d])

            for iu in range(0, n_lu, 2):
                lv_idx = base_idx + iu
                lv_pt = np.array(verts[lv_idx], dtype=np.float64)
                dists = np.linalg.norm(pelvis_bottom_arr - lv_pt, axis=1)
                nearest = pelvis_bottom_start + int(np.argmin(dists))
                extra_seam_edges.append((lv_idx, nearest, float(max(0.8, dists.min() * 0.98))))

    return {
        'verts': np.array(verts, dtype=np.float32),
        'uvs': np.array(uvs, dtype=np.float32),
        'faces': np.array(faces, dtype=np.int32),
        'inv_mass': np.array(inv_mass, dtype=np.float32),
        'anchor_pos': np.array(anchor_pos, dtype=np.float32),
        'anchor_k': np.array(anchor_k, dtype=np.float32),
        'region_id': np.array(region_id, dtype=np.int32),
        'extra_seam_edges': extra_seam_edges,
        'target_hem_y': hem_y,
    }


def _extract_cloth_constraints(
    verts: np.ndarray,
    faces: np.ndarray,
    extra_seam_edges: list[tuple[int, int, float]],
    fabric_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build structural, shear, and bending XPBD distance constraints from mesh topology."""
    edge_dict: dict[tuple[int, int], tuple[float, float]] = {}
    edge_adj: dict[tuple[int, int], list[int]] = {}
    stretch_c = float(fabric_cfg['stretch_compliance'])
    bend_c = float(fabric_cfg['bend_compliance'])

    def add_edge(a: int, b: int, comp: float, forced_len: float | None = None):
        if a == b:
            return
        k = (a, b) if a < b else (b, a)
        if k in edge_dict:
            return
        dist = forced_len if forced_len is not None else float(np.linalg.norm(verts[a] - verts[b]))
        if dist < 1e-4:
            return
        edge_dict[k] = (dist, comp)

    for f in faces:
        i0, i1, i2 = int(f[0]), int(f[1]), int(f[2])
        for a, b, opp in ((i0, i1, i2), (i1, i2, i0), (i2, i0, i1)):
            k = (a, b) if a < b else (b, a)
            edge_adj.setdefault(k, []).append(opp)
            add_edge(a, b, stretch_c)

    for opps in edge_adj.values():
        if len(opps) == 2:
            add_edge(opps[0], opps[1], bend_c)

    for a, b, rest in extra_seam_edges:
        add_edge(a, b, stretch_c * 0.85, forced_len=rest)

    ea = np.empty(len(edge_dict), dtype=np.int32)
    eb = np.empty(len(edge_dict), dtype=np.int32)
    rl = np.empty(len(edge_dict), dtype=np.float32)
    cp = np.empty(len(edge_dict), dtype=np.float32)
    is_struct = np.empty(len(edge_dict), dtype=np.bool_)

    for idx, ((a, b), (dist, comp)) in enumerate(edge_dict.items()):
        ea[idx] = a
        eb[idx] = b
        rl[idx] = dist
        cp[idx] = comp
        is_struct[idx] = comp <= stretch_c * 1.1

    return ea, eb, rl, cp, is_struct


def _compute_ease_and_strain(
    pos: np.ndarray,
    region_id: np.ndarray,
    collider: dict[str, np.ndarray],
    ea: np.ndarray,
    eb: np.ndarray,
    rl: np.ndarray,
    is_struct: np.ndarray,
    lm: dict[str, Any],
    is_bottom: bool,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Compute exact per-vertex clearance (ease_cm), mechanical fabric strain, and regional summary."""
    n = pos.shape[0]
    ease_cm = np.zeros(n, dtype=np.float32)

    sy = collider['slice_y']
    srx = collider['slice_rx']
    srz = collider['slice_rz']
    szc = collider['slice_zc']
    cap_p0 = collider['cap_p0']
    cap_p1 = collider['cap_p1']
    cap_r0 = collider['cap_r0']
    cap_r1 = collider['cap_r1']

    torso_mask = region_id == 0
    if np.any(torso_mask):
        tp = pos[torso_mask]
        yc = np.clip(tp[:, 1], sy[0], sy[-1])
        rx = np.interp(yc, sy, srx)
        rz = np.interp(yc, sy, srz)
        zc = np.interp(yc, sy, szc)
        dx = tp[:, 0]
        dz = tp[:, 2] - zc
        nx = dx / np.maximum(1.0, rx)
        nz = dz / np.maximum(1.0, rz)
        rad = np.sqrt(nx * nx + nz * nz)
        surf_dist = np.sqrt(dx * dx + dz * dz)
        body_r_along = surf_dist / np.maximum(1e-4, rad)
        ease_cm[torso_mask] = np.clip(surf_dist - body_r_along, -1.5, 16.0)

    for rid in (1, 2, 3, 4):
        m = region_id == rid
        if not np.any(m):
            continue
        lp = pos[m]
        cidx = rid - 1
        a = cap_p0[cidx]
        b = cap_p1[cidx]
        ab = b - a
        ab_len2 = max(1e-4, float(np.dot(ab, ab)))
        t = np.clip(np.sum((lp - a) * ab, axis=1) / ab_len2, 0.0, 1.0)
        closest = a[None, :] + t[:, None] * ab[None, :]
        body_r = cap_r0[cidx] * (1.0 - t) + cap_r1[cidx] * t
        dist = np.linalg.norm(lp - closest, axis=1)
        ease_cm[m] = np.clip(dist - body_r, -1.5, 14.0)

    sa = ea[is_struct]
    sb = eb[is_struct]
    srl = rl[is_struct]
    cur_len = np.linalg.norm(pos[sa] - pos[sb], axis=1)
    edge_strain = np.maximum(0.0, (cur_len - srl) / np.maximum(0.2, srl))

    strain_acc = np.zeros(n, dtype=np.float32)
    strain_cnt = np.zeros(n, dtype=np.float32)
    np.add.at(strain_acc, sa, edge_strain)
    np.add.at(strain_cnt, sa, 1.0)
    np.add.at(strain_acc, sb, edge_strain)
    np.add.at(strain_cnt, sb, 1.0)
    raw_strain = strain_acc / np.maximum(1.0, strain_cnt)

    # Combine true mechanical stretch + tight contact pressure
    contact_pressure = np.clip((1.05 - ease_cm) / 1.25, 0.0, 1.0) * 0.12
    strain = np.clip(raw_strain * 1.6 + contact_pressure, 0.0, 0.25)

    summary: list[dict[str, Any]] = []

    def add_zone(key: str, label: str, mask: np.ndarray, tight_thr: float = 0.85, loose_thr: float = 2.8):
        if not np.any(mask):
            return
        avg_ease = float(np.median(ease_cm[mask]))
        feel_cm = round(avg_ease * 2.0, 1)  # bilateral / laid-flat ease feel in cm
        avg_strain = round(float(np.mean(strain[mask])) * 100.0, 1)
        if avg_ease < tight_thr or avg_strain >= 8.5:
            status, st_label = 'tight', '끼임·당김 주의'
        elif avg_ease >= loose_thr:
            status, st_label = 'loose', '여유 · 오버핏'
        else:
            status, st_label = 'good', '적당 · 정핏'
        summary.append({
            'region': key,
            'label': label,
            'ease_cm': feel_cm,
            'strain_pct': avg_strain,
            'status': status,
            'status_label': st_label,
        })

    if not is_bottom:
        sh_y = float(lm['shoulder_left']['y'])
        chest_y = float(lm['chest_y'])
        waist_y = float(lm['waist_y'])
        add_zone('shoulder', '어깨', (region_id == 0) & (np.abs(pos[:, 1] - sh_y) <= 4.5), 0.7, 2.5)
        add_zone('chest', '가슴', (region_id == 0) & (np.abs(pos[:, 1] - chest_y) <= 5.5), 0.9, 3.0)
        add_zone('waist', '허리', (region_id == 0) & (np.abs(pos[:, 1] - waist_y) <= 5.5), 1.0, 3.4)
        add_zone('sleeve', '소매', (region_id == 1) | (region_id == 2), 0.75, 2.6)
    else:
        waist_y = float(lm['waist_y'])
        hip_y = float(lm['hip_mid_y'])
        thigh_y = float(lm.get('thigh_y', lm['crotch_y'] - 8.0))
        add_zone('waist', '허리', (region_id == 0) & (np.abs(pos[:, 1] - waist_y) <= 4.5), 0.55, 2.2)
        add_zone('hip', '엉덩이', (region_id == 0) & (np.abs(pos[:, 1] - hip_y) <= 6.0), 0.8, 2.8)
        thigh_mask = ((region_id == 3) | (region_id == 4)) & (np.abs(pos[:, 1] - thigh_y) <= 10.0)
        if not np.any(thigh_mask):
            thigh_mask = ((region_id == 3) | (region_id == 4)) & (pos[:, 1] >= float(lm['crotch_y']) - 22.0)
        add_zone('thigh', '허벅지', thigh_mask, 0.8, 2.8)
        hem_min_y = float(np.min(pos[:, 1]))
        add_zone('hem', '밑단', ((region_id == 3) | (region_id == 4)) & (pos[:, 1] <= hem_min_y + 8.0), 0.9, 3.2)

    return ease_cm, strain, summary


def _prepare_external_garment_mesh(
    raw_mesh: dict[str, Any],
    lm: dict[str, Any],
    is_bottom: bool,
    fabric_cfg: dict[str, Any],
) -> dict[str, Any] | None:
    """Weld a real tailored 3D garment mesh across UV seams for tear-free Warp XPBD draping."""
    raw_v = raw_mesh.get('vertices')
    raw_f = raw_mesh.get('faces')
    raw_u = raw_mesh.get('uvs')
    if not isinstance(raw_v, list) or not isinstance(raw_f, list) or len(raw_v) < 90 or len(raw_f) < 30:
        return None
    if len(raw_v) > 36000 * 3:
        return None

    v_orig = np.asarray(raw_v, dtype=np.float32).reshape(-1, 3)
    f_orig = np.asarray(raw_f, dtype=np.int32).reshape(-1, 3)
    u_orig = np.asarray(raw_u, dtype=np.float32).reshape(-1, 2) if isinstance(raw_u, list) and len(raw_u) == len(v_orig) * 2 else np.zeros((len(v_orig), 2), dtype=np.float32)

    # Spatial weld within 0.05 cm so UV seam splits behave as stitched continuous cloth!
    quant = np.round(v_orig * 20.0).astype(np.int32)
    _, unique_idx, inv_map = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    w_verts = v_orig[unique_idx].astype(np.float32)
    w_faces = inv_map[f_orig].astype(np.int32)
    # Remove degenerate triangles
    valid_f = (w_faces[:, 0] != w_faces[:, 1]) & (w_faces[:, 1] != w_faces[:, 2]) & (w_faces[:, 2] != w_faces[:, 0])
    w_faces = w_faces[valid_f]
    if len(w_verts) < 30 or len(w_faces) < 10:
        return None

    n_w = len(w_verts)
    ys = w_verts[:, 1]
    xs = w_verts[:, 0]
    y_max = float(np.max(ys))
    y_min = float(np.min(ys))
    span_y = max(10.0, y_max - y_min)

    inv_mass = np.ones(n_w, dtype=np.float32)
    anchor_k = np.zeros(n_w, dtype=np.float32)
    region_id = np.zeros(n_w, dtype=np.int32)

    body_sh_half = max(13.0, float(lm['shoulder_width_cm']) * 0.5)
    sh_y = float(lm['shoulder_left']['y'])
    crotch_y = float(lm['crotch_y'])

    if not is_bottom:
        # Pin collar neckband & soft-anchor upper shoulder ridge; let torso, hem, and sleeves drape freely
        pin_mask = ys >= (y_max - 2.0)
        soft_mask = (~pin_mask) & (ys >= sh_y - 1.5) & (np.abs(xs) <= body_sh_half + 4.5)
        inv_mass[pin_mask] = 0.0
        inv_mass[soft_mask] = 0.55
        anchor_k[soft_mask] = 42.0
        # Gentle tether on remaining mesh proportional to stiffness so tailored silhouette holds while gravity folds form
        stiff_tether = 14.0 if fabric_cfg['stretch_compliance'] < 3e-6 else 7.5
        free_mask = (~pin_mask) & (~soft_mask)
        anchor_k[free_mask] = stiff_tether

        # Assign arm capsule regions for sleeve vertices
        arm_mask = (np.abs(xs) > body_sh_half - 1.0) & (ys <= sh_y + 4.5)
        region_id[arm_mask & (xs >= 0)] = 1
        region_id[arm_mask & (xs < 0)] = 2
    else:
        pin_mask = ys >= (y_max - 2.2)
        soft_mask = (~pin_mask) & (ys >= y_max - 6.0)
        inv_mass[pin_mask] = 0.0
        inv_mass[soft_mask] = 0.55
        anchor_k[soft_mask] = 50.0
        stiff_tether = 14.0 if fabric_cfg['stretch_compliance'] < 3e-6 else 8.0
        anchor_k[(~pin_mask) & (~soft_mask)] = stiff_tether

        leg_mask = ys < (crotch_y - 1.0)
        region_id[leg_mask & (xs >= 0)] = 3
        region_id[leg_mask & (xs < 0)] = 4

    # Seed subtle natural fabric gravity drape wave proportional to fabric softness
    tv = np.clip((y_max - ys) / span_y, 0.0, 1.0)
    ang = np.arctan2(w_verts[:, 2], w_verts[:, 0])
    wave = float(fabric_cfg['drape_wave']) * 0.42 * (tv ** 1.35) * np.sin(ang * 7.0 + tv * 3.0)
    w_seeded = w_verts.copy()
    free_idx = inv_mass > 0.5
    rad = np.maximum(1.0, np.hypot(w_verts[:, 0], w_verts[:, 2]))
    w_seeded[free_idx, 0] += (w_verts[free_idx, 0] / rad[free_idx]) * wave[free_idx]
    w_seeded[free_idx, 2] += (w_verts[free_idx, 2] / rad[free_idx]) * wave[free_idx]

    return {
        'verts': w_seeded,
        'uvs': u_orig,
        'faces': w_faces,
        'orig_faces': f_orig,
        'inv_map': inv_map,
        'inv_mass': inv_mass,
        'anchor_pos': w_verts.copy(),
        'anchor_k': anchor_k,
        'region_id': region_id,
        'extra_seam_edges': [],
        'target_hem_y': y_min,
        'is_welded_external': True,
    }


def _run_local_warp_simulation(
    lm: dict[str, Any],
    measurements: dict[str, float],
    category: str,
    fabric_key: str,
    top_anchor: str = 'hps',
    steps: int = 48,
    garment_mesh: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run local CPU NVIDIA Warp XPBD cloth draping and compute strain & ease_cm."""
    started = time.perf_counter()
    fabric_cfg = FABRIC_PHYSICS.get(fabric_key, FABRIC_PHYSICS['cotton'])
    is_bottom = category in ('하의', '긴바지', '반바지', '치마', '원피스·치마')
    is_skirt = category in ('치마', '원피스·치마')

    mesh = None
    if isinstance(garment_mesh, dict):
        mesh = _prepare_external_garment_mesh(garment_mesh, lm, is_bottom, fabric_cfg)
    if mesh is None:
        if is_bottom:
            mesh = _generate_bottom_pattern_mesh(lm, measurements, fabric_cfg, is_skirt=is_skirt)
        else:
            mesh = _generate_top_pattern_mesh(lm, measurements, top_anchor, fabric_cfg, category)

    collider = _build_body_collider_params(lm)
    ea, eb, rl, cp, is_struct = _extract_cloth_constraints(
        mesh['verts'], mesh['faces'], mesh['extra_seam_edges'], fabric_cfg
    )

    wm = _init_warp()
    wp = wm['wp']
    device = 'cpu'
    n_verts = int(mesh['verts'].shape[0])
    n_edges = int(ea.shape[0])

    pos_wp = wp.array(mesh['verts'], dtype=wp.vec3, device=device)
    pred_wp = wp.zeros(n_verts, dtype=wp.vec3, device=device)
    vel_wp = wp.zeros(n_verts, dtype=wp.vec3, device=device)
    inv_m_wp = wp.array(mesh['inv_mass'], dtype=float, device=device)
    anch_p_wp = wp.array(mesh['anchor_pos'], dtype=wp.vec3, device=device)
    anch_k_wp = wp.array(mesh['anchor_k'], dtype=float, device=device)
    reg_wp = wp.array(mesh['region_id'], dtype=int, device=device)

    ea_wp = wp.array(ea, dtype=int, device=device)
    eb_wp = wp.array(eb, dtype=int, device=device)
    rl_wp = wp.array(rl, dtype=float, device=device)
    cp_wp = wp.array(cp, dtype=float, device=device)
    dsum_wp = wp.zeros(n_verts, dtype=wp.vec3, device=device)
    dcnt_wp = wp.zeros(n_verts, dtype=float, device=device)

    sy_wp = wp.array(collider['slice_y'], dtype=float, device=device)
    srx_wp = wp.array(collider['slice_rx'], dtype=float, device=device)
    srz_wp = wp.array(collider['slice_rz'], dtype=float, device=device)
    szc_wp = wp.array(collider['slice_zc'], dtype=float, device=device)
    cp0_wp = wp.array(collider['cap_p0'], dtype=wp.vec3, device=device)
    cp1_wp = wp.array(collider['cap_p1'], dtype=wp.vec3, device=device)
    cr0_wp = wp.array(collider['cap_r0'], dtype=float, device=device)
    cr1_wp = wp.array(collider['cap_r1'], dtype=float, device=device)

    dt = 0.0065
    inv_dt = 1.0 / dt
    inv_dt2 = inv_dt * inv_dt
    gravity_y = -115.0 * float(fabric_cfg['gravity_scale'])
    damping = float(fabric_cfg['damping'])
    num_slices = int(collider['slice_y'].shape[0])
    skin_margin = 0.45

    with _WARP_LOCK:
        for _ in range(steps):
            wp.launch(
                wm['predict_positions'],
                dim=n_verts,
                inputs=[pos_wp, vel_wp, inv_m_wp, anch_p_wp, anch_k_wp, pred_wp, dt, gravity_y, damping],
                device=device,
            )
            for _it in range(10):
                dsum_wp.zero_()
                dcnt_wp.zero_()
                wp.launch(
                    wm['accumulate_edge_constraints'],
                    dim=n_edges,
                    inputs=[pred_wp, inv_m_wp, ea_wp, eb_wp, rl_wp, cp_wp, dsum_wp, dcnt_wp, inv_dt2],
                    device=device,
                )
                wp.launch(
                    wm['apply_deltas_and_collide'],
                    dim=n_verts,
                    inputs=[
                        pred_wp, inv_m_wp, dsum_wp, dcnt_wp, reg_wp,
                        sy_wp, srx_wp, srz_wp, szc_wp, num_slices,
                        cp0_wp, cp1_wp, cr0_wp, cr1_wp, skin_margin, 1.12,
                    ],
                    device=device,
                )
            wp.launch(
                wm['finalize_step'],
                dim=n_verts,
                inputs=[pos_wp, pred_wp, vel_wp, inv_m_wp, inv_dt],
                device=device,
            )
        final_pos = pos_wp.numpy().astype(np.float32)

    if not np.all(np.isfinite(final_pos)):
        final_pos = mesh['verts'].copy()

    ease_cm, strain, summary_cm = _compute_ease_and_strain(
        final_pos, mesh['region_id'], collider, ea, eb, rl, is_struct, lm, is_bottom
    )
    actual_hem_y = round(float(np.percentile(final_pos[:, 1], 3)), 1)

    if mesh.get('is_welded_external'):
        inv_map = mesh['inv_map']
        out_pos = final_pos[inv_map]
        out_faces = mesh['orig_faces']
        out_ease = ease_cm[inv_map]
        out_strain = strain[inv_map]
    else:
        out_pos = final_pos
        out_faces = mesh['faces']
        out_ease = ease_cm
        out_strain = strain

    return {
        'ok': True,
        'mode': 'local_cpu',
        'engine_label': '로컬 정밀 물리 시뮬레이션',
        'fabric': fabric_key,
        'fabric_label': fabric_cfg['label'],
        'category': category,
        'vertex_count': int(out_pos.shape[0]),
        'face_count': int(out_faces.shape[0]),
        'vertices': np.round(out_pos, 2).reshape(-1).tolist(),
        'faces': out_faces.reshape(-1).tolist(),
        'uvs': np.round(mesh['uvs'], 4).reshape(-1).tolist(),
        'strain': np.round(out_strain, 4).tolist(),
        'ease_cm': np.round(out_ease, 2).tolist(),
        'summary_cm': summary_cm,
        'hem_y_cm': actual_hem_y,
        'elapsed_ms': round((time.perf_counter() - started) * 1000, 1),
    }


def _try_remote_colab_sim3d(
    base_url: str,
    payload: dict[str, Any],
) -> dict[str, Any] | None:
    """Attempt high-resolution CUDA cloth simulation on remote Colab T4 GPU worker."""
    started = time.perf_counter()
    body = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        f'{base_url}/sim3d',
        data=body,
        headers={'Content-Type': 'application/json', 'User-Agent': 'FITSCENE-Sim3D-Proxy/1.0'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=22.0) as resp:
            data = json.loads(resp.read().decode('utf-8', errors='replace'))
        if (
            isinstance(data, dict)
            and isinstance(data.get('vertices'), list)
            and len(data['vertices']) >= 90
            and isinstance(data.get('faces'), list)
            and isinstance(data.get('strain'), list)
            and isinstance(data.get('ease_cm'), list)
        ):
            data['ok'] = True
            data['mode'] = 'colab_gpu'
            data['engine_label'] = '고화질 서버 물리 시뮬레이션'
            data['elapsed_ms'] = round((time.perf_counter() - started) * 1000, 1)
            return data
    except Exception:
        return None
    return None


def simulate_garment_3d(
    body_profile: dict[str, Any] | None = None,
    category: str = '상의',
    product_name: str = '',
    material: str = '',
    size: str = 'L',
    measurements: dict[str, float] | None = None,
    top_anchor: str = 'hps',
    landmarks_cm: dict[str, Any] | None = None,
    garment_mesh: dict[str, Any] | None = None,
    gpu_url: str = '',
    allow_remote: bool = True,
) -> dict[str, Any]:
    """Run hybrid 3D cloth physics simulation (Colab GPU if reachable, else local CPU Warp)."""
    bp = body_profile or {}
    meas = {k: float(v) for k, v in (measurements or {}).items() if v is not None and float(v) > 0}
    anchor = 'cb' if str(top_anchor).lower() == 'cb' else 'hps'
    fabric_key = detect_fabric_key(material, product_name, category)

    lm = landmarks_cm
    if not isinstance(lm, dict) or 'hps' not in lm or 'waist_y' not in lm:
        mannequin = generate_anny_mannequin(
            height_cm=float(bp.get('height_cm') or bp.get('heightCm') or 174.0),
            weight_kg=float(bp.get('weight_kg') or bp.get('weightKg') or 68.0),
            gender=str(bp.get('gender') or 'male'),
            shoulder_type=str(bp.get('shoulder_type') or bp.get('shoulderType') or 'normal'),
            lower_body=str(bp.get('lower_body') or bp.get('lowerBody') or 'normal'),
            torso_leg_ratio=float(bp.get('torso_leg_ratio') or bp.get('torsoLegRatio') or 0.0),
            custom_inseam_cm=bp.get('custom_inseam_cm') or bp.get('customInseamCm'),
        )
        lm = mannequin['landmarks_cm']

    fallback_note = ''
    if allow_remote:
        cfg = gpu_server_config(gpu_url)
        if cfg['configured']:
            remote_res = _try_remote_colab_sim3d(
                cfg['url'],
                {
                    'body_profile': bp,
                    'landmarks_cm': lm,
                    'category': category,
                    'product_name': product_name,
                    'material': material,
                    'fabric': fabric_key,
                    'size': size,
                    'measurements': meas,
                    'top_anchor': anchor,
                },
            )
            if remote_res is not None:
                remote_res['size'] = size
                remote_res.setdefault('fabric', fabric_key)
                remote_res.setdefault('fabric_label', FABRIC_PHYSICS[fabric_key]['label'])
                return remote_res
            fallback_note = '외부 고화질 서버 응답이 없어 로컬 모드로 자동 전환했어요.'

    cache_key = json.dumps({
        'lm_h': round(float(lm.get('head_top_y', 174)), 1),
        'lm_w': round(float(lm.get('waist_y', 105)), 1),
        'lm_sh': round(float(lm.get('shoulder_width_cm', 42)), 1),
        'lm_ch': round(float(lm.get('chest_half_w', 16)), 1),
        'lm_wr': round(float(lm.get('wrist_left', {}).get('x', 30)), 1),
        'cat': category,
        'fab': fabric_key,
        'anc': anchor,
        'ext': len(garment_mesh.get('vertices', [])) if isinstance(garment_mesh, dict) else 0,
        'm': sorted((k, round(v, 1)) for k, v in meas.items()),
    }, sort_keys=True)

    cached = _SIM_CACHE.get(cache_key)
    if cached is not None:
        _SIM_CACHE.move_to_end(cache_key)
        out = dict(cached)
        out['size'] = size
        if fallback_note:
            out['fallback_note'] = fallback_note
        return out

    result = _run_local_warp_simulation(
        lm=lm,
        measurements=meas,
        category=category,
        fabric_key=fabric_key,
        top_anchor=anchor,
        steps=36 if isinstance(garment_mesh, dict) else 48,
        garment_mesh=garment_mesh,
    )
    result['size'] = size
    if fallback_note:
        result['fallback_note'] = fallback_note

    _SIM_CACHE[cache_key] = result
    while len(_SIM_CACHE) > _SIM_CACHE_MAX:
        _SIM_CACHE.popitem(last=False)
    return result
