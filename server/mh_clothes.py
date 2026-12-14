"""MakeHuman CC0 (.mhclo) Barycentric Avatar & Real 3D Garment Engine for FITSCENE.

Binds genuine 3D CC0 MakeHuman character assets (skin, eyes, eyebrows, eyelashes, male/female hair)
and real 3D garment meshes (t-shirt, polo, button-down shirt, sweater, zip jacket, blazer/coat,
jeans, tailored slacks, shorts, skirts, sneakers, derby, boots) directly onto NAVER LABS Anny
using exact hm08 vertex-index barycentric coordinates + pose-aware local triangle frames.

Features:
- Natural relaxed A-pose (upperarm01.L/R lowered symmetrically by ~22 deg) so the avatar looks like
  a real fashion lookbook model rather than a stiff T-pose.
- Pose-aware local tangent-frame offset rotation: zero back/arm/shoulder gaps or clipping.
- Automatic body triangle occlusion via .mhclo delete_verts + outward layering offset for outerwear.
- Curated Poly Haven CC0 PBR fabric preset mapping (cotton, denim, knit, wool, nylon, leather, corduroy).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

from server.anny_avatar import (
    _get_anny_model,
    _smooth_vertical_warp,
    _find_crotch_y,
    map_body_to_anny_phenotypes,
)

ROOT = Path(__file__).resolve().parent.parent
MH_DIR = ROOT / 'models' / 'mh_assets'

# Curated CC0 asset catalog (relative to models/mh_assets)
# part_filter: None (all verts), 'comp:0,1' (specific largest connected components)
GARMENT_CATALOG: dict[str, dict[str, Any]] = {
    'tshirt': {
        'path': 'shirts01/clothes/toigo_basic_tucked_t-shirt/toigo_basic_tucked_t-shirt.mhclo',
        'part_filter': None,
        'normal_offset_cm': 0.25,
    },
    'polo': {
        'path': 'shirts01/clothes/namuhekam_male_polo_shirt/namuhekam_male_polo_shirt.mhclo',
        'part_filter': None,
        'normal_offset_cm': 0.28,
    },
    'shirt': {
        'path': 'system/clothes/male_casualsuit03/male_casualsuit03.mhclo',
        'part_filter': 'comp:0',  # collared long-sleeve button-down shirt only
        'normal_offset_cm': 0.30,
    },
    'sweater': {
        'path': 'shirts01/clothes/toigo_fisherman_sweater/toigo_fisherman_sweater.mhclo',
        'part_filter': None,
        'normal_offset_cm': 0.38,
    },
    'pullover': {
        'path': 'system/clothes/male_casualsuit02/male_casualsuit02.mhclo',
        'part_filter': 'comp:0',  # long-sleeve sweatshirt/hoodie pullover only
        'normal_offset_cm': 0.36,
    },
    'zip_jacket': {
        'path': 'system/clothes/male_casualsuit05/male_casualsuit05.mhclo',
        'part_filter': 'comp:0,3',  # open-front casual zip jacket + collar (no jeans/inner tee)
        'normal_offset_cm': 1.05,
    },
    'blazer_male': {
        'path': 'suits01/clothes/toigo_male_double-breasted_suit/toigo_male_double-breasted_suit.mhclo',
        'part_filter': 'comp:1',  # tailored open-front blazer/coat only
        'normal_offset_cm': 1.10,
    },
    'blazer_female': {
        'path': 'suits01/clothes/toigo_female_double-breasted_suit/toigo_female_double-breasted_suit.mhclo',
        'part_filter': 'comp:1',  # tailored female blazer/coat only
        'normal_offset_cm': 1.10,
    },
    'slacks': {
        'path': 'pants01/clothes/toigo_wool_pants/toigo_wool_pants.mhclo',
        'part_filter': None,
        'normal_offset_cm': 0.32,
    },
    'jeans': {
        'path': 'system/clothes/male_casualsuit06/male_casualsuit06.mhclo',
        'part_filter': 'comp:1',  # classic straight jeans only
        'normal_offset_cm': 0.32,
    },
    'shorts': {
        'path': 'pants01/clothes/cortu_jeans_shorts/cortu_jeans_shorts.mhclo',
        'part_filter': None,
        'normal_offset_cm': 0.30,
    },
    'mini_skirt': {
        'path': 'skirts01/clothes/frankyaye_mini_skirt_02/frankyaye_mini_skirt_02.mhclo',
        'part_filter': None,
        'normal_offset_cm': 0.35,
    },
    'long_skirt': {
        'path': 'skirts01/clothes/toigo_long_full_skirt/toigo_long_full_skirt.mhclo',
        'part_filter': None,
        'normal_offset_cm': 0.35,
    },
    'sneakers': {
        'path': 'system/clothes/shoes05/shoes05.mhclo',
        'part_filter': 'comp:0,1',  # low-top sneakers only (excludes tall socks comp:2,3)
        'normal_offset_cm': 0.15,
    },
    'derby': {
        'path': 'system/clothes/shoes04/shoes04.mhclo',
        'part_filter': 'comp:0,1',  # low-cut derby/loafers only
        'normal_offset_cm': 0.15,
    },
    'boots': {
        'path': 'system/clothes/shoes03/shoes03.mhclo',
        'part_filter': None,
        'normal_offset_cm': 0.15,
    },
}

HAIR_CATALOG: dict[str, dict[str, Any]] = {
    'short02': {
        'label': '레이어드 숏컷',
        'gender': 'male',
        'path': 'system/hair/short02/short02.mhclo',
        'texture': '/assets/avatar/hair_short02.png',
        'normal_map': '/assets/avatar/hair_short02_nor.jpg',
        'tint': '#221e1c',
    },
    'short04': {
        'label': '가르마 숏컷',
        'gender': 'male',
        'path': 'system/hair/short04/short04.mhclo',
        'texture': '/assets/avatar/hair_short04.png',
        'tint': '#1d1a19',
    },
    'short01': {
        'label': '크롭 컷',
        'gender': 'male',
        'path': 'system/hair/short01/short01.mhclo',
        'texture': '/assets/avatar/hair_short01.png',
        'tint': '#1d1a19',
    },
    'long01': {
        'label': '긴 생머리',
        'gender': 'female',
        'path': 'system/hair/long01/long01.mhclo',
        'texture': '/assets/avatar/hair_long01.png',
        'tint': '#28201c',
    },
    'bob01': {
        'label': '단발 보브',
        'gender': 'female',
        'path': 'system/hair/bob01/bob01.mhclo',
        'texture': '/assets/avatar/hair_bob01.png',
        'tint': '#241d1a',
    },
    'ponytail01': {
        'label': '포니테일',
        'gender': 'female',
        'path': 'system/hair/ponytail01/ponytail01.mhclo',
        'texture': '/assets/avatar/hair_ponytail01.png',
        'tint': '#261f1b',
    },
}

CHARACTER_PARTS = {
    'eyes': {
        'path': 'system/eyes/low-poly/low-poly.mhclo',
        'texture': '/assets/avatar/eye_brown.png',
    },
    'eyebrow_male': {
        'path': 'system/eyebrows/eyebrow001/eyebrow001.mhclo',
        'texture': '/assets/avatar/eyebrow_male.png',
    },
    'eyebrow_female': {
        'path': 'system/eyebrows/eyebrow004/eyebrow004.mhclo',
        'texture': '/assets/avatar/eyebrow_female.png',
    },
    'eyelashes': {
        'path': 'system/eyelashes/eyelashes01/eyelashes01.mhclo',
        'texture': '/assets/avatar/eyelashes.png',
    },
}


@dataclass
class ParsedMhclo:
    asset_id: str
    scale_spec: dict[str, tuple[int, int, float]]
    # Binding arrays for each OBJ vertex kept after part_filter (length M)
    tri_hm_idx: np.ndarray     # (M, 3) int32 hm08 vertex indices
    tri_weights: np.ndarray    # (M, 3) float64 barycentric weights
    tri_offsets: np.ndarray    # (M, 3) float64 raw MH offsets (dx, dy, dz)
    # Welded (v, vt) arrays ready for Three.js indexed BufferGeometry
    welded_src_v: np.ndarray   # (K,) int32 index into 0..M-1
    welded_uvs: np.ndarray     # (K, 2) float32
    faces: np.ndarray          # (F, 3) int32 index into 0..K-1
    delete_verts: frozenset[int]
    normal_offset_cm: float = 0.0


def _parse_delete_verts(lines: list[str]) -> frozenset[int]:
    out: set[int] = set()
    for line in lines:
        for tok in line.replace(',', ' ').split():
            if '-' in tok:
                parts = tok.split('-', 1)
                if parts[0].isdigit() and parts[1].isdigit():
                    a, b = int(parts[0]), int(parts[1])
                    if a <= b and b < 25000:
                        out.update(range(a, b + 1))
            elif tok.isdigit():
                out.add(int(tok))
    return frozenset(out)


def _compute_connected_components(n_verts: int, raw_faces: list[list[int]]) -> list[list[int]]:
    parent = list(range(n_verts))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for f in raw_faces:
        if len(f) >= 2:
            v0 = f[0]
            for vj in f[1:]:
                union(v0, vj)

    groups: dict[int, list[int]] = {}
    for i in range(n_verts):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: -len(g))


@lru_cache(maxsize=64)
def _load_mhclo(rel_path: str, part_filter: str | None = None, normal_offset_cm: float = 0.0) -> ParsedMhclo | None:
    mhclo_path = MH_DIR / rel_path
    if not mhclo_path.is_file():
        return None
    text = mhclo_path.read_text('utf-8', errors='ignore')
    lines = text.splitlines()

    obj_name = ''
    tags_lower: set[str] = set()
    scale_spec: dict[str, tuple[int, int, float]] = {}
    bindings: list[tuple[int, int, int, float, float, float, float, float, float]] = []
    del_lines: list[str] = []
    mode = 'head'

    for raw in lines:
        s = raw.strip()
        if not s or s.startswith('#'):
            continue
        if s.startswith('obj_file '):
            obj_name = s.split(None, 1)[1].strip()
        elif s.startswith('tag '):
            tags_lower.add(s.split(None, 1)[1].strip().lower())
        elif s.startswith(('x_scale ', 'y_scale ', 'z_scale ')):
            parts = s.split()
            if len(parts) >= 4:
                scale_spec[parts[0]] = (int(parts[1]), int(parts[2]), float(parts[3]))
        elif s.startswith('verts '):
            mode = 'verts'
        elif s.startswith('delete_verts'):
            mode = 'delete'
        elif mode == 'verts':
            toks = s.split()
            if len(toks) == 1 and toks[0].isdigit():
                v0 = int(toks[0])
                bindings.append((v0, v0, v0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            elif len(toks) >= 9:
                try:
                    bindings.append((
                        int(toks[0]), int(toks[1]), int(toks[2]),
                        float(toks[3]), float(toks[4]), float(toks[5]),
                        float(toks[6]), float(toks[7]), float(toks[8]),
                    ))
                except ValueError:
                    pass
        elif mode == 'delete':
            del_lines.append(s)

    obj_path = mhclo_path.parent / obj_name
    if not obj_path.is_file() or not bindings:
        return None

    # Parse OBJ vertices (used if helper-cage rebinding is needed), UVs, and faces
    obj_verts_list: list[tuple[float, float, float]] = []
    uv_list: list[tuple[float, float]] = []
    raw_face_v: list[list[int]] = []
    raw_face_vt: list[list[int]] = []

    for raw in obj_path.read_text('utf-8', errors='ignore').splitlines():
        if raw.startswith('v '):
            p = raw.split()
            if len(p) >= 4:
                obj_verts_list.append((float(p[1]), float(p[2]), float(p[3])))
        elif raw.startswith('vt '):
            parts = raw.split()
            if len(parts) >= 3:
                uv_list.append((float(parts[1]), float(parts[2])))
        elif raw.startswith('f '):
            vs: list[int] = []
            vts: list[int] = []
            obj_v_count_now = len(obj_verts_list)
            for tok in raw.split()[1:]:
                sp = tok.split('/')
                vi = int(sp[0]) - 1
                if vi < 0:
                    vi += obj_v_count_now
                vti = -1
                if len(sp) >= 2 and sp[1]:
                    vti = int(sp[1]) - 1
                    if vti < 0:
                        vti += len(uv_list)
                vs.append(vi)
                vts.append(vti)
            if len(vs) >= 3:
                raw_face_v.append(vs)
                raw_face_vt.append(vts)

    obj_v_count = len(obj_verts_list)
    n_verts = min(obj_v_count, len(bindings))
    keep_mask = np.ones(n_verts, dtype=bool)
    if part_filter and part_filter.startswith('comp:'):
        wanted = {int(x) for x in part_filter[5:].split(',') if x.strip().isdigit()}
        comps = _compute_connected_components(n_verts, raw_face_v)
        keep_mask[:] = False
        for c_idx in wanted:
            if 0 <= c_idx < len(comps):
                keep_mask[comps[c_idx]] = True

    old_to_new = np.full(n_verts, -1, dtype=np.int32)
    kept_old = np.nonzero(keep_mask)[0]
    old_to_new[kept_old] = np.arange(len(kept_old), dtype=np.int32)

    kept_bindings = [bindings[int(i)] for i in kept_old]
    tri_hm_idx = np.array([[b[0], b[1], b[2]] for b in kept_bindings], dtype=np.int32)
    tri_weights = np.array([[b[3], b[4], b[5]] for b in kept_bindings], dtype=np.float64)
    tri_offsets = np.array([[b[6], b[7], b[8]] for b in kept_bindings], dtype=np.float64)

    # Rebind any vertices referencing MakeHuman helper cages (indices > max_hm or missing in Anny)
    tables = _get_anny_mh_tables()
    hm_to_anny = tables['hm_to_anny']
    hm_indices = tables['hm_indices']
    max_hm = len(hm_to_anny) - 1
    in_range = (tri_hm_idx >= 0) & (tri_hm_idx <= max_hm)
    safe_idx = np.where(in_range, tri_hm_idx, 0)
    mapped_ok = in_range & (hm_to_anny[safe_idx] >= 0)
    need_rebind = ~np.all(mapped_ok, axis=1)

    if np.any(need_rebind):
        is_hair = 'hair' in rel_path.replace('\\', '/').lower()
        is_shoes = 'shoes' in rel_path.replace('\\', '/').lower()
        ref_key = 'female' if ('female' in tags_lower or 'female' in rel_path.lower()) else (
            'male' if ('male' in tags_lower or 'male' in rel_path.lower()) else 'neutral'
        )
        ref_v = tables['ref_meshes'][ref_key]
        vert_to_tri = tables['vert_to_tri']
        kept_obj = np.array([obj_verts_list[int(i)] for i in kept_old], dtype=np.float64)

        # Compute ref_scales so re-bound offsets obey the exact same x/y/z_scale formula
        ref_scales = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        for axis_i, key in enumerate(('x_scale', 'y_scale', 'z_scale')):
            spec = scale_spec.get(key)
            if spec:
                a, b, ref = spec
                if 0 <= a <= max_hm and 0 <= b <= max_hm and hm_to_anny[a] >= 0 and hm_to_anny[b] >= 0 and ref > 1e-5:
                    dist = abs(float(ref_v[hm_to_anny[a], axis_i] - ref_v[hm_to_anny[b], axis_i]))
                    if dist > 1e-3:
                        ref_scales[axis_i] = dist / ref

        # Restrict candidate body vertices cleanly for hair (head/neck/torso only) or shoes (feet)
        if is_hair:
            cand_mask = (np.abs(ref_v[:, 0]) <= 1.85) & (ref_v[:, 1] >= 1.5)
        elif is_shoes:
            cand_mask = ref_v[:, 1] <= -5.2
        else:
            cand_mask = np.ones(len(ref_v), dtype=bool)
        cand_anny = np.nonzero(cand_mask)[0]
        cand_pts = ref_v[cand_anny]

        bad_indices = np.nonzero(need_rebind)[0]
        # Chunked nearest-neighbor search in pure NumPy (memory-safe & fast)
        chunk = 256
        for start in range(0, len(bad_indices), chunk):
            sub_idx = bad_indices[start:start + chunk]
            q_pts = kept_obj[sub_idx]  # (C, 3)
            # (C, N_cand) squared distances
            diff = q_pts[:, None, :] - cand_pts[None, :, :]
            d2 = np.sum(diff * diff, axis=2)
            nearest_local = np.argmin(d2, axis=1)
            nearest_anny = cand_anny[nearest_local]
            tris = vert_to_tri[nearest_anny]  # (C, 3) anny indices
            tri_hm_idx[sub_idx] = hm_indices[tris]
            tri_weights[sub_idx] = np.array([1.0, 0.0, 0.0])
            raw_off = q_pts - ref_v[tris[:, 0]]
            tri_offsets[sub_idx] = raw_off / ref_scales[None, :]

    # Triangulate faces & weld (new_v, vt) pairs for crisp UV seams in Three.js
    pair_map: dict[tuple[int, int], int] = {}
    welded_src_v: list[int] = []
    welded_uvs: list[tuple[float, float]] = []
    tri_faces: list[tuple[int, int, int]] = []

    def get_welded(nv: int, vt: int) -> int:
        key = (nv, vt)
        idx = pair_map.get(key)
        if idx is not None:
            return idx
        idx = len(welded_src_v)
        pair_map[key] = idx
        welded_src_v.append(nv)
        if 0 <= vt < len(uv_list):
            welded_uvs.append(uv_list[vt])
        else:
            welded_uvs.append((0.0, 0.0))
        return idx

    for fv, fvt in zip(raw_face_v, raw_face_vt):
        if any(v >= n_verts or old_to_new[v] < 0 for v in fv):
            continue
        w_idxs = [get_welded(int(old_to_new[v]), vt) for v, vt in zip(fv, fvt)]
        for k in range(1, len(w_idxs) - 1):
            tri_faces.append((w_idxs[0], w_idxs[k], w_idxs[k + 1]))

    if not tri_faces:
        return None

    # Only keep delete_verts for kept vertices if no part_filter; if part_filter is active,
    # filter delete_verts to those close to kept binding triangles so trousers don't delete torso!
    raw_del = _parse_delete_verts(del_lines)
    if part_filter and raw_del:
        used_hm = set(tri_hm_idx.reshape(-1).tolist())
        # Keep only delete_verts that are directly referenced by kept garment triangles
        raw_del = frozenset(raw_del.intersection(used_hm))

    return ParsedMhclo(
        asset_id=mhclo_path.stem,
        scale_spec=scale_spec,
        tri_hm_idx=tri_hm_idx,
        tri_weights=tri_weights,
        tri_offsets=tri_offsets,
        welded_src_v=np.array(welded_src_v, dtype=np.int32),
        welded_uvs=np.array(welded_uvs, dtype=np.float32),
        faces=np.array(tri_faces, dtype=np.int32),
        delete_verts=raw_del,
        normal_offset_cm=normal_offset_cm,
    )


# Precomputed Anny hm08 index table & welded body UV table
_ANNY_UV_CACHE: dict[str, Any] = {}


def _get_anny_mh_tables() -> dict[str, Any]:
    if _ANNY_UV_CACHE:
        return _ANNY_UV_CACHE
    import torch
    model, _, bone_idx = _get_anny_model()
    hm_indices = model.base_mesh_vertex_indices.detach().cpu().numpy().astype(np.int32)
    max_hm = int(hm_indices.max()) + 1
    hm_to_anny = np.full(max_hm, -1, dtype=np.int32)
    for anny_i, hm_i in enumerate(hm_indices):
        hm_to_anny[hm_i] = anny_i

    faces_v = model.faces.detach().cpu().numpy().astype(np.int32)
    faces_vt = model.face_texture_coordinate_indices.detach().cpu().numpy().astype(np.int32)
    tex_coords = model.texture_coordinates.detach().cpu().numpy().astype(np.float32)

    # Precompute reference MakeHuman decimeter meshes (male, female, neutral) for helper-cage rebinding
    def _ref_mh_dm(g_val: float) -> np.ndarray:
        with torch.no_grad():
            o = model(phenotype_kwargs={'gender': torch.tensor([g_val]), 'age': torch.tensor([0.5])})
            rv = o['rest_vertices'][0].detach().cpu().numpy().astype(np.float64)
        return np.stack([rv[:, 0], rv[:, 2], -rv[:, 1]], axis=1) * 10.0

    ref_meshes = {
        'male': _ref_mh_dm(0.0),
        'female': _ref_mh_dm(1.0),
        'neutral': _ref_mh_dm(0.5),
    }

    # Build vertex -> first incident triangle lookup for fast nearest-triangle binding
    vert_to_tri = np.zeros((len(hm_indices), 3), dtype=np.int32)
    for fi in range(faces_v.shape[0]):
        a, b, c = int(faces_v[fi, 0]), int(faces_v[fi, 1]), int(faces_v[fi, 2])
        if vert_to_tri[a, 1] == 0:
            vert_to_tri[a] = (a, b, c)
        if vert_to_tri[b, 1] == 0:
            vert_to_tri[b] = (b, c, a)
        if vert_to_tri[c, 1] == 0:
            vert_to_tri[c] = (c, a, b)

    pair_map: dict[tuple[int, int], int] = {}
    welded_src_v: list[int] = []
    welded_uvs: list[tuple[float, float]] = []
    welded_faces = np.empty_like(faces_v)

    for fi in range(faces_v.shape[0]):
        for c in range(3):
            vi = int(faces_v[fi, c])
            vti = int(faces_vt[fi, c])
            key = (vi, vti)
            wi = pair_map.get(key)
            if wi is None:
                wi = len(welded_src_v)
                pair_map[key] = wi
                welded_src_v.append(vi)
                if 0 <= vti < tex_coords.shape[0]:
                    welded_uvs.append((float(tex_coords[vti, 0]), float(tex_coords[vti, 1])))
                else:
                    welded_uvs.append((0.0, 0.0))
            welded_faces[fi, c] = wi

    # Map each face's 3 vertices to hm08 vertex IDs for instant delete_verts occlusion
    faces_hm = hm_indices[faces_v]

    _ANNY_UV_CACHE.update({
        'hm_indices': hm_indices,
        'hm_to_anny': hm_to_anny,
        'ref_meshes': ref_meshes,
        'vert_to_tri': vert_to_tri,
        'welded_src_v': np.array(welded_src_v, dtype=np.int32),
        'welded_uvs': np.array(welded_uvs, dtype=np.float32),
        'welded_faces': welded_faces,
        'faces_hm': faces_hm,
        'bone_idx': bone_idx,
    })
    return _ANNY_UV_CACHE


def _rot_y_4x4(deg: float):
    import torch
    rad = np.deg2rad(deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return torch.from_numpy(m).unsqueeze(0)


def _triangle_frames(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute orthonormal local frame (t1, t2, n) for each triangle (M, 3)."""
    e1 = p1 - p0
    e2 = p2 - p0
    e1_len = np.linalg.norm(e1, axis=1, keepdims=True)
    degenerate = e1_len[:, 0] < 1e-6
    t1 = np.where(degenerate[:, None], np.array([[1.0, 0.0, 0.0]]), e1 / np.maximum(e1_len, 1e-6))

    n = np.cross(t1, e2)
    n_len = np.linalg.norm(n, axis=1, keepdims=True)
    deg_n = n_len[:, 0] < 1e-6
    n = np.where(deg_n[:, None], np.array([[0.0, 0.0, 1.0]]), n / np.maximum(n_len, 1e-6))

    t2 = np.cross(n, t1)
    t2_len = np.linalg.norm(t2, axis=1, keepdims=True)
    t2 = t2 / np.maximum(t2_len, 1e-6)
    return t1, t2, n


def _vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Fast area-weighted smooth vertex normals (M, 3)."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(lens, 1e-6)


def _deform_mhclo(
    asset: ParsedMhclo,
    rest_verts_cm: np.ndarray,
    posed_verts_cm: np.ndarray,
    hm_to_anny: np.ndarray,
    extra_normal_offset_cm: float = 0.0,
) -> dict[str, Any]:
    """Bind and deform a parsed MHCLO asset onto the posed Anny mesh in cm."""
    max_hm = len(hm_to_anny) - 1
    hm_idx = np.clip(asset.tri_hm_idx, 0, max_hm)
    anny_idx = hm_to_anny[hm_idx]
    # Replace any missing hm08 indices (teeth/etc.) safely with 0
    valid = anny_idx >= 0
    if not np.all(valid):
        anny_idx = np.where(valid, anny_idx, 0)

    # Compute MakeHuman x_scale / y_scale / z_scale on rest mesh (already in Three.js Y-up cm!)
    scales = np.array([10.0, 10.0, 10.0], dtype=np.float64)
    for axis_i, key in enumerate(('x_scale', 'y_scale', 'z_scale')):
        spec = asset.scale_spec.get(key)
        if spec:
            a, b, ref = spec
            if 0 <= a <= max_hm and 0 <= b <= max_hm and hm_to_anny[a] >= 0 and hm_to_anny[b] >= 0 and ref > 1e-5:
                dist = abs(float(rest_verts_cm[hm_to_anny[a], axis_i] - rest_verts_cm[hm_to_anny[b], axis_i]))
                if dist > 1e-3:
                    scales[axis_i] = dist / ref

    # Offset in rest-pose world cm
    offset_rest = asset.tri_offsets * scales[None, :]

    # Rest and posed triangle vertices (M, 3)
    r0 = rest_verts_cm[anny_idx[:, 0]]
    r1 = rest_verts_cm[anny_idx[:, 1]]
    r2 = rest_verts_cm[anny_idx[:, 2]]
    p0 = posed_verts_cm[anny_idx[:, 0]]
    p1 = posed_verts_cm[anny_idx[:, 1]]
    p2 = posed_verts_cm[anny_idx[:, 2]]

    # Rotate rest offset into posed triangle's local orthonormal frame so arms/shoulders track perfectly!
    rt1, rt2, rn = _triangle_frames(r0, r1, r2)
    pt1, pt2, pn = _triangle_frames(p0, p1, p2)

    c1 = np.sum(offset_rest * rt1, axis=1, keepdims=True)
    c2 = np.sum(offset_rest * rt2, axis=1, keepdims=True)
    cn = np.sum(offset_rest * rn, axis=1, keepdims=True)
    offset_posed = c1 * pt1 + c2 * pt2 + cn * pn

    w = asset.tri_weights
    base_pos = w[:, 0:1] * p0 + w[:, 1:2] * p1 + w[:, 2:3] * p2
    pts = base_pos + offset_posed

    # Optional gentle outward push along vertex normal (prevents z-fighting on layered outerwear!)
    total_push = float(asset.normal_offset_cm) + float(extra_normal_offset_cm)
    if abs(total_push) > 1e-3:
        # Compute normals on welded positions then scatter back or directly on welded mesh
        w_pts = pts[asset.welded_src_v]
        w_norms = _vertex_normals(w_pts, asset.faces)
        w_pts = w_pts + w_norms * total_push
    else:
        w_pts = pts[asset.welded_src_v]

    return {
        'vertices': np.round(w_pts, 2).reshape(-1).tolist(),
        'uvs': np.round(asset.welded_uvs, 4).reshape(-1).tolist(),
        'faces': asset.faces.reshape(-1).tolist(),
    }


_POSED_BODY_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_POSED_BODY_CACHE_MAX = 24


def _get_posed_anny_body(
    height_cm: float,
    weight_kg: float,
    gender: str,
    shoulder_type: str,
    lower_body: str,
    torso_leg_ratio: float,
    custom_inseam_cm: float | None,
) -> dict[str, Any]:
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

    key = (h_cm, w_kg, norm_gender, norm_sh, norm_lb, tl_ratio, inseam_opt)
    cached = _POSED_BODY_CACHE.get(key)
    if cached is not None:
        _POSED_BODY_CACHE.move_to_end(key)
        return cached

    model, _, bone_idx = _get_anny_model()
    phenotypes, baseline = map_body_to_anny_phenotypes({
        'height_cm': h_cm,
        'weight_kg': w_kg,
        'gender': norm_gender,
        'shoulder_type': norm_sh,
        'lower_body': norm_lb,
    })

    import torch
    # Relaxed fashion A-pose: lower arms symmetrically by 22 deg so hands rest naturally beside hips
    pose_dict = {
        'upperarm01.L': _rot_y_4x4(22.0),
        'upperarm01.R': _rot_y_4x4(-22.0),
    }
    with torch.no_grad():
        out = model(pose_parameters=pose_dict, phenotype_kwargs=phenotypes)
        v_rest_raw = out['rest_vertices'][0].detach().cpu().numpy().astype(np.float64)
        v_posed_raw = out['vertices'][0].detach().cpu().numpy().astype(np.float64)
        bh_raw = out['rest_bone_heads'][0].detach().cpu().numpy().astype(np.float64)
        bp_posed_raw = out['bone_poses'][0].detach().cpu().numpy()[:, :3, 3].astype(np.float64)

    z_min = float(v_rest_raw[:, 2].min())
    z_max = float(v_rest_raw[:, 2].max())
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

    rest_cm = to_three_cm(v_rest_raw)
    posed_cm = to_three_cm(v_posed_raw)
    bones_cm = to_three_cm(bh_raw)
    posed_bones_cm = to_three_cm(bp_posed_raw)

    def bpos(name: str, fallback: tuple[float, float, float]) -> np.ndarray:
        idx = bone_idx.get(name)
        return bones_cm[idx].copy() if idx is not None else np.array(fallback, dtype=np.float64)

    def pbpos(name: str, fallback: tuple[float, float, float]) -> np.ndarray:
        idx = bone_idx.get(name)
        return posed_bones_cm[idx].copy() if idx is not None else np.array(fallback, dtype=np.float64)

    knee_y_raw = float(0.5 * (bpos('lowerleg01.L', (9, h_cm * 0.28, 0))[1] + bpos('lowerleg01.R', (-9, h_cm * 0.28, 0))[1]))
    pelvis_y_raw = float(bpos('spine05', (0, h_cm * 0.53, 0))[1])
    neck_y_raw = float(bpos('neck01', (0, h_cm * 0.83, 0))[1])
    crotch_y_raw = _find_crotch_y(rest_cm, knee_y_raw, pelvis_y_raw)

    korean_ratio = 0.453 if norm_gender == 'male' else (0.458 if norm_gender == 'female' else 0.455)
    base_crotch = h_cm * korean_ratio
    if inseam_opt is not None:
        crotch_target = max(h_cm * 0.36, min(h_cm * 0.54, inseam_opt))
    else:
        crotch_target = max(h_cm * 0.37, min(h_cm * 0.53, (crotch_y_raw * 0.5 + base_crotch * 0.5) - tl_ratio * 1.1))

    rest_cm[:, 1] = _smooth_vertical_warp(rest_cm[:, 1], crotch_y_raw, crotch_target, neck_y_raw, h_cm)
    posed_cm[:, 1] = _smooth_vertical_warp(posed_cm[:, 1], crotch_y_raw, crotch_target, neck_y_raw, h_cm)
    posed_bones_cm[:, 1] = _smooth_vertical_warp(posed_bones_cm[:, 1], crotch_y_raw, crotch_target, neck_y_raw, h_cm)

    cur_min = float(posed_cm[:, 1].min())
    cur_max = float(posed_cm[:, 1].max())
    if cur_max > cur_min + 10.0:
        fix_s = h_cm / (cur_max - cur_min)
        rest_cm[:, 1] = (rest_cm[:, 1] - cur_min) * fix_s
        posed_cm[:, 1] = (posed_cm[:, 1] - cur_min) * fix_s
        posed_bones_cm[:, 1] = (posed_bones_cm[:, 1] - cur_min) * fix_s

    joints = {
        'neck_y': float(pbpos('neck01', (0, h_cm * 0.83, 0))[1]),
        'shoulder_y': float(0.5 * (pbpos('upperarm01.L', (16, h_cm * 0.80, 0))[1] + pbpos('upperarm01.R', (-16, h_cm * 0.80, 0))[1])),
        'shoulder_x': float(0.5 * (abs(pbpos('upperarm01.L', (16, h_cm * 0.80, 0))[0]) + abs(pbpos('upperarm01.R', (-16, h_cm * 0.80, 0))[0]))),
        'chest_z': float(pbpos('spine02', (0, h_cm * 0.68, 0))[2]),
        'waist_y': float(pbpos('spine04', (0, h_cm * 0.59, 0))[1]),
        'pelvis_y': float(pbpos('spine05', (0, h_cm * 0.53, 0))[1]),
        'thigh_y': float(0.5 * (pbpos('upperleg02.L', (10, h_cm * 0.43, 0))[1] + pbpos('upperleg02.R', (-10, h_cm * 0.43, 0))[1])),
        'elbow_y': float(0.5 * (pbpos('lowerarm01.L', (25, h_cm * 0.64, 0))[1] + pbpos('lowerarm01.R', (-25, h_cm * 0.64, 0))[1])),
        'wrist_y': float(0.5 * (pbpos('wrist.L', (31, h_cm * 0.51, 0))[1] + pbpos('wrist.R', (-31, h_cm * 0.51, 0))[1])),
        'ankle_y': float(0.5 * (pbpos('foot.L', (12, h_cm * 0.045, 0))[1] + pbpos('foot.R', (-12, h_cm * 0.045, 0))[1])),
    }

    entry = {
        'height_cm': h_cm,
        'weight_kg': w_kg,
        'gender': norm_gender,
        'rest_cm': rest_cm,
        'posed_cm': posed_cm,
        'joints': joints,
        'baseline': baseline,
    }
    _POSED_BODY_CACHE[key] = entry
    while len(_POSED_BODY_CACHE) > _POSED_BODY_CACHE_MAX:
        _POSED_BODY_CACHE.popitem(last=False)
    return entry


def select_garment_asset_and_fabric(garment: dict[str, Any], gender: str = 'male') -> tuple[str, str, str]:
    """Map a FITSCENE garment dict -> (slot, catalog_asset_id, pbr_fabric_id)."""
    cat = str(garment.get('category') or '긴팔').strip()
    name = str(garment.get('name') or '').strip()
    material = str(garment.get('material') or '').strip()
    warmth = int(garment.get('warmth') or 2)
    text = f'{name} {material}'.lower()

    # 1. Select PBR fabric preset (Poly Haven CC0)
    if re.search(r'데님|청바지|진|denim|jean', text):
        fabric = 'denim'
    elif re.search(r'가죽|레더|로퍼|더비|부츠|구두|leather|boot|loafer', text):
        fabric = 'leather'
    elif re.search(r'바람막이|나일론|패딩|기능성|트랙|윈드|폴리|nylon|wind', text):
        fabric = 'nylon'
    elif re.search(r'코듀로이|골덴|corduroy', text):
        fabric = 'corduroy'
    elif re.search(r'니트|스웨터|캐시미어|후드|맨투맨|스웻|플리스|knit|sweater|hoodie|fleece', text):
        fabric = 'knit'
    elif re.search(r'울|코트|슬랙스|블레이저|재킷|자켓|트렌치|발마칸|수트|wool|coat|blazer|slacks', text):
        fabric = 'wool'
    else:
        fabric = 'cotton'

    # 2. Select exact 3D MHCLO asset & slot
    if cat == '반팔':
        asset = 'polo' if re.search(r'폴로|카라|피케|polo', text) else 'tshirt'
        return 'top', asset, fabric
    if cat == '긴팔':
        if re.search(r'셔츠|남방|옥스포드|블라우스|shirt|blouse', text):
            return 'top', 'shirt', fabric
        if re.search(r'후드|맨투맨|스웻|스웨트|hoodie|sweat', text):
            return 'top', 'pullover', fabric if fabric != 'cotton' else 'knit'
        return 'top', 'sweater', fabric if fabric != 'cotton' else ('knit' if warmth >= 3 else 'cotton')
    if cat == '아우터':
        if re.search(r'코트|블레이저|재킷|트렌치|발마칸|수트|blazer|coat', text):
            return 'outer', ('blazer_female' if gender == 'female' else 'blazer_male'), fabric if fabric != 'cotton' else 'wool'
        return 'outer', 'zip_jacket', fabric if fabric != 'cotton' else 'nylon'
    if cat == '긴바지':
        if re.search(r'데님|청바지|진|denim|jean', text):
            return 'bottom', 'jeans', 'denim'
        return 'bottom', 'slacks', fabric if fabric != 'cotton' else 'wool'
    if cat == '반바지':
        return 'bottom', 'shorts', fabric
    if cat == '치마':
        asset = 'long_skirt' if re.search(r'롱|맥시|플리츠|long|maxi', text) else 'mini_skirt'
        return 'bottom', asset, fabric
    if cat == '신발':
        if re.search(r'부츠|워커|boot', text):
            return 'shoes', 'boots', 'leather'
        if re.search(r'로퍼|더비|구두|옥스포드|loafer|derby', text):
            return 'shoes', 'derby', 'leather'
        return 'shoes', 'sneakers', 'leather' if '레더' in text or '가죽' in text else 'cotton'

    return 'top', 'sweater', fabric


def list_hair_presets() -> list[dict[str, str]]:
    return [
        {'id': hid, 'label': info['label'], 'gender': info['gender']}
        for hid, info in HAIR_CATALOG.items()
    ]


def generate_dressed_avatar(
    height_cm: float = 174.0,
    weight_kg: float = 68.0,
    gender: str = 'male',
    shoulder_type: str = 'normal',
    lower_body: str = 'normal',
    torso_leg_ratio: float = 0.0,
    custom_inseam_cm: float | None = None,
    hair_id: str | None = None,
    garments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate a posed Anny character avatar with CC0 hair/eyes/skin + bound 3D clothes."""
    started = time.perf_counter()
    body_pack = _get_posed_anny_body(
        height_cm=height_cm,
        weight_kg=weight_kg,
        gender=gender,
        shoulder_type=shoulder_type,
        lower_body=lower_body,
        torso_leg_ratio=torso_leg_ratio,
        custom_inseam_cm=custom_inseam_cm,
    )
    norm_gender = body_pack['gender']
    rest_cm = body_pack['rest_cm']
    posed_cm = body_pack['posed_cm']

    tables = _get_anny_mh_tables()
    hm_to_anny = tables['hm_to_anny']

    # 1. Bind active garments first so we collect delete_verts for 0% skin clipping!
    garment_meshes: list[dict[str, Any]] = []
    hidden_hm: set[int] = set()
    active_by_slot: dict[str, dict[str, Any]] = {}
    for g in (garments or []):
        slot, asset_id, fabric = select_garment_asset_and_fabric(g, norm_gender)
        active_by_slot[slot] = {**g, '_slot': slot, '_asset_id': asset_id, '_fabric': fabric}

    has_inner_top = 'top' in active_by_slot
    has_outer = 'outer' in active_by_slot
    joints = body_pack['joints']
    for slot in ('top', 'bottom', 'outer', 'shoes'):
        g = active_by_slot.get(slot)
        if not g:
            continue
        spec = GARMENT_CATALOG.get(g['_asset_id'])
        if not spec:
            continue
        parsed = _load_mhclo(spec['path'], spec.get('part_filter'), spec.get('normal_offset_cm', 0.0))
        if not parsed:
            continue
        extra_push = 0.55 if (slot == 'outer' and has_inner_top) else (0.12 if slot == 'top' and not has_outer else 0.0)
        mesh = _deform_mhclo(parsed, rest_cm, posed_cm, hm_to_anny, extra_normal_offset_cm=extra_push)

        # When layered under an outer jacket/blazer, hide inner top's covered sleeves, outer shoulders,
        # and back so ONLY the crisp front V-chest & collar peek cleanly inside the open jacket!
        if slot == 'top' and has_outer:
            gv = np.array(mesh['vertices'], dtype=np.float64).reshape(-1, 3)
            gf = np.array(mesh['faces'], dtype=np.int32).reshape(-1, 3)
            tri_c = (gv[gf[:, 0]] + gv[gf[:, 1]] + gv[gf[:, 2]]) / 3.0
            keep_inner = (
                (np.abs(tri_c[:, 0]) <= max(10.5, joints['shoulder_x'] * 0.68))
                & (tri_c[:, 2] >= joints['chest_z'] - 1.0)
                & (tri_c[:, 1] >= joints['waist_y'] - 2.0)
            )
            if np.any(keep_inner):
                mesh['faces'] = gf[keep_inner].reshape(-1).tolist()

        if slot in ('top', 'bottom', 'shoes') and parsed.delete_verts:
            hidden_hm.update(parsed.delete_verts)
        garment_meshes.append({
            'id': str(g.get('id') or f'{slot}-{g["_asset_id"]}'),
            'name': str(g.get('name') or ''),
            'slot': slot,
            'asset_id': g['_asset_id'],
            'fabric': g['_fabric'],
            'hex': str(g.get('hex') or '#2c2f36'),
            'pattern': str(g.get('pattern') or '무지'),
            **mesh,
        })

    # 2. Bind character parts (eyes, eyebrows, eyelashes, hair)
    chosen_hair = hair_id if (hair_id and hair_id in HAIR_CATALOG) else ('long01' if norm_gender == 'female' else 'short02')
    hair_spec = HAIR_CATALOG[chosen_hair]
    character_parts: list[dict[str, Any]] = []

    part_specs: list[tuple[str, dict[str, Any]]] = [
        ('eyes', CHARACTER_PARTS['eyes']),
        ('eyebrows', CHARACTER_PARTS['eyebrow_female' if norm_gender == 'female' else 'eyebrow_male']),
    ]
    if norm_gender == 'female':
        part_specs.append(('eyelashes', CHARACTER_PARTS['eyelashes']))
    part_specs.append(('hair', hair_spec))

    for kind, spec in part_specs:
        parsed = _load_mhclo(spec['path'], None, 0.0)
        if not parsed:
            continue
        mesh = _deform_mhclo(parsed, rest_cm, posed_cm, hm_to_anny, extra_normal_offset_cm=0.0)
        character_parts.append({
            'kind': kind,
            'texture': spec.get('texture', ''),
            'normal_map': spec.get('normal_map', ''),
            'tint': spec.get('tint', '#ffffff'),
            **mesh,
        })

    # 3. Filter body triangles covered by active garments (both .mhclo delete_verts + geometric limb/torso occlusion)
    #    so skin NEVER pokes through front, back, shoulders, armpits, elbows, or legs!
    welded_faces = tables['welded_faces']
    body_verts = posed_cm[tables['welded_src_v']]
    covered = np.zeros(welded_faces.shape[0], dtype=bool)

    if hidden_hm:
        faces_hm = tables['faces_hm']
        max_hm = int(faces_hm.max()) + 1
        del_lut = np.zeros(max_hm, dtype=bool)
        for v in hidden_hm:
            if 0 <= v < max_hm:
                del_lut[v] = True
        covered |= del_lut[faces_hm[:, 0]] & del_lut[faces_hm[:, 1]] & del_lut[faces_hm[:, 2]]

    tri_c = (body_verts[welded_faces[:, 0]] + body_verts[welded_faces[:, 1]] + body_verts[welded_faces[:, 2]]) / 3.0
    cx = np.abs(tri_c[:, 0])
    cy = tri_c[:, 1]
    sh_x = joints['shoulder_x']

    top_item = active_by_slot.get('top')
    outer_item = active_by_slot.get('outer')
    if top_item or outer_item:
        # Torso region safely below neck collar & above hip
        torso_y_hi = joints['neck_y'] - 2.4
        torso_y_lo = joints['pelvis_y'] + 1.0
        covered |= (cx <= sh_x + 2.5) & (cy >= torso_y_lo) & (cy <= torso_y_hi)
        # Arm sleeves: long sleeve or outer hides arms down near wrist (hands stay 100% visible!)
        is_long_arm = bool(outer_item) or (top_item is not None and top_item['_asset_id'] in ('shirt', 'sweater', 'pullover'))
        if is_long_arm:
            covered |= (cx > sh_x - 2.0) & (cy >= joints['wrist_y'] + 4.2) & (cy <= joints['shoulder_y'] + 4.5)
        else:
            # Short sleeve hides upper bicep down to mid upper-arm
            covered |= (cx > sh_x - 2.0) & (cy >= joints['elbow_y'] + 6.5) & (cy <= joints['shoulder_y'] + 4.5)

    bot_item = active_by_slot.get('bottom')
    if bot_item:
        b_id = bot_item['_asset_id']
        if b_id in ('slacks', 'jeans'):
            covered |= (cx <= sh_x + 2.0) & (cy >= joints['ankle_y'] + 4.5) & (cy <= joints['waist_y'] + 1.0)
        elif b_id == 'shorts':
            covered |= (cx <= sh_x + 2.0) & (cy >= joints['thigh_y'] - 1.0) & (cy <= joints['waist_y'] + 1.0)
        elif b_id in ('mini_skirt', 'long_skirt'):
            skirt_lo = joints['ankle_y'] + 12.0 if b_id == 'long_skirt' else joints['thigh_y'] + 2.0
            covered |= (cx <= sh_x + 2.0) & (cy >= skirt_lo) & (cy <= joints['waist_y'] + 1.0)

    if 'shoes' in active_by_slot:
        covered |= (cy <= joints['ankle_y'] - 0.8)

    visible_faces = welded_faces[~covered]
    skin_tex = '/assets/avatar/skin_female.jpg' if norm_gender == 'female' else '/assets/avatar/skin_male.jpg'

    return {
        'unit': 'cm',
        'height_cm': body_pack['height_cm'],
        'weight_kg': body_pack['weight_kg'],
        'gender': norm_gender,
        'hair_id': chosen_hair,
        'hair_presets': list_hair_presets(),
        'body': {
            'vertices': np.round(body_verts, 2).reshape(-1).tolist(),
            'uvs': np.round(tables['welded_uvs'], 4).reshape(-1).tolist(),
            'faces': visible_faces.reshape(-1).tolist(),
            'skin_texture': skin_tex,
        },
        'character_parts': character_parts,
        'garment_meshes': garment_meshes,
        'inference_ms': round((time.perf_counter() - started) * 1000, 1),
    }
