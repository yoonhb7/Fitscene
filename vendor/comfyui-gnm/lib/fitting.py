"""Photo landmark detection and GNM param fitting.

**Status: not yet finalized.** This module is experimental; behavior and APIs may
change. See docs/FITTING.md.
"""

from __future__ import annotations

import json
import os
from typing import Any

import cv2
import numpy as np

from .gnm_engine import GNMEngine

_FACE_LANDMARKER = None
_MEDIAPIPE_MODEL_NAME = "mediapipe_face_fp32.safetensors"

# MediaPipe Face Mesh v2 indices approximating a 68-point layout.
_MP478_TO_68 = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
    378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109, 10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 19,
    94, 2, 164, 0, 11, 12, 13, 14, 15, 16, 17, 18, 200, 199, 175, 152, 377,
    400, 378, 379,
][:68]

# Coarse 68-point template in normalized face-box space (fallback only).
_TEMPLATE_68 = np.array(
    [
        [0.10, 0.85, 0.0], [0.15, 0.95, 0.0], [0.22, 0.98, 0.0], [0.30, 0.99, 0.0],
        [0.38, 0.98, 0.0], [0.46, 0.95, 0.0], [0.54, 0.98, 0.0], [0.62, 0.99, 0.0],
        [0.70, 0.98, 0.0], [0.78, 0.95, 0.0], [0.85, 0.90, 0.0], [0.90, 0.82, 0.0],
        [0.93, 0.72, 0.0], [0.95, 0.60, 0.0], [0.96, 0.48, 0.0], [0.95, 0.36, 0.0],
        [0.92, 0.25, 0.0], [0.30, 0.30, 0.0], [0.38, 0.22, 0.0], [0.48, 0.20, 0.0],
        [0.58, 0.22, 0.0], [0.66, 0.30, 0.0], [0.52, 0.28, 0.0], [0.52, 0.38, 0.0],
        [0.52, 0.48, 0.0], [0.40, 0.52, 0.0], [0.46, 0.54, 0.0], [0.52, 0.55, 0.0],
        [0.58, 0.54, 0.0], [0.64, 0.52, 0.0], [0.44, 0.62, 0.0], [0.48, 0.64, 0.0],
        [0.52, 0.65, 0.0], [0.56, 0.64, 0.0], [0.60, 0.62, 0.0], [0.34, 0.34, 0.0],
        [0.38, 0.32, 0.0], [0.42, 0.33, 0.0], [0.46, 0.34, 0.0], [0.58, 0.34, 0.0],
        [0.62, 0.33, 0.0], [0.66, 0.32, 0.0], [0.70, 0.34, 0.0], [0.18, 0.78, 0.0],
        [0.24, 0.72, 0.0], [0.32, 0.70, 0.0], [0.40, 0.72, 0.0], [0.64, 0.72, 0.0],
        [0.72, 0.70, 0.0], [0.78, 0.72, 0.0], [0.82, 0.78, 0.0], [0.72, 0.82, 0.0],
        [0.64, 0.84, 0.0], [0.56, 0.85, 0.0], [0.48, 0.85, 0.0], [0.40, 0.84, 0.0],
        [0.32, 0.82, 0.0], [0.24, 0.80, 0.0], [0.32, 0.76, 0.0], [0.40, 0.78, 0.0],
        [0.48, 0.79, 0.0], [0.56, 0.78, 0.0], [0.64, 0.76, 0.0], [0.72, 0.80, 0.0],
        [0.64, 0.82, 0.0], [0.56, 0.83, 0.0], [0.48, 0.83, 0.0], [0.40, 0.82, 0.0],
        [0.32, 0.80, 0.0],
    ],
    dtype=np.float32,
)


def _project_coefficients(
    target_vertices: np.ndarray,
    mean_vertices: np.ndarray,
    basis: np.ndarray,
    indices: np.ndarray | None,
    regularization: float,
) -> np.ndarray:
    GNMEngine.ensure_vendor_path()
    from gnm.shape.fitting_utils import project_on_pca

    result = project_on_pca.project_on_linear_vertex_basis(
        target_vertices[None, ...],
        mean_vertices,
        basis,
        indices=indices,
        regularization=regularization,
        compute_reconstruction=True,
    )
    return result.coefficients[0].astype(np.float32)


def _gather_landmarks(points_v3: np.ndarray, indices: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Barycentric landmark evaluation. points_v3 (V, 3) -> (L, 3)."""
    gathered = points_v3[indices]  # (L, K, 3)
    return np.einsum("lk,lkc->lc", weights, gathered).astype(np.float32)


def _gather_landmark_basis(basis_dv3: np.ndarray, indices: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Landmark basis. basis_dv3 (D, V, 3) -> (D, L, 3)."""
    gathered = basis_dv3[:, indices, :]  # (D, L, K, 3)
    return np.einsum("lk,dlkc->dlc", weights, gathered).astype(np.float32)


def _umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares similarity (scale, R, t) mapping src -> dst."""
    n = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    cov = (dst_c.T @ src_c) / n
    u, d, vt = np.linalg.svd(cov)
    s_fix = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s_fix[2, 2] = -1.0
    rot = u @ s_fix @ vt
    var_src = (src_c ** 2).sum() / n
    scale = float(np.trace(np.diag(d) @ s_fix) / (var_src + 1e-12))
    trans = dst_mean - scale * rot @ src_mean
    return scale, rot, trans


def _align_target_to_template(
    target_landmarks_68: np.ndarray, template_landmarks_68: np.ndarray
) -> np.ndarray:
    scale, rot, trans = _umeyama_similarity(target_landmarks_68, template_landmarks_68)
    return (scale * (rot @ target_landmarks_68.T).T + trans).astype(np.float32)


def fit_params_from_landmarks_3d(
    gnm,
    target_landmarks_68: np.ndarray,
    base_params: dict[str, Any] | None = None,
    fit_identity: bool = True,
    fit_expression: bool = True,
    fit_pose: bool = False,
    regularization: float = 0.01,
) -> dict[str, Any]:
    GNMEngine.ensure_vendor_path()
    from gnm.shape import gnm_landmarks

    params = GNMEngine.merge_params(gnm, base_params)
    landmark_cfg = gnm_landmarks.load_landmarks(
        gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68
    )
    indices = np.asarray(landmark_cfg.indices, dtype=np.int64)
    weights = np.asarray(landmark_cfg.weights, dtype=np.float32)
    if indices.ndim == 1:
        indices = indices[:, None]
        weights = weights[:, None]

    template_vertices = gnm.template_vertex_positions
    template_landmarks = _gather_landmarks(template_vertices, indices, weights)

    # Bring detector landmarks into GNM's coordinate frame/scale.
    target_aligned = _align_target_to_template(
        np.asarray(target_landmarks_68, dtype=np.float32), template_landmarks
    )
    lm_count = template_landmarks.shape[0]
    all_lm_indices = np.arange(lm_count)

    if fit_identity:
        identity_basis_lm = _gather_landmark_basis(
            gnm.vertex_identity_basis, indices, weights
        )
        params["identity"] = np.clip(
            _project_coefficients(
                target_aligned,
                template_landmarks,
                identity_basis_lm,
                all_lm_indices,
                regularization,
            ),
            -4.0,
            4.0,
        ).astype(np.float32)

    if fit_expression:
        posed_vertices = gnm(
            identity=params["identity"],
            expression=np.zeros(gnm.expression_dim, dtype=np.float32),
            rotations=np.zeros((gnm.num_joints, 3), dtype=np.float32),
            translation=np.zeros(3, dtype=np.float32),
        )
        posed_landmarks = _gather_landmarks(np.asarray(posed_vertices), indices, weights)
        expression_basis_lm = _gather_landmark_basis(
            gnm.expression_basis, indices, weights
        )
        params["expression"] = np.clip(
            _project_coefficients(
                target_aligned,
                posed_landmarks,
                expression_basis_lm,
                all_lm_indices,
                regularization,
            ),
            -4.0,
            4.0,
        ).astype(np.float32)

    if fit_pose:
        params = fit_head_pose_to_landmarks(
            gnm,
            params,
            target_aligned,
            indices,
            weights,
        )

    return params


def _kabsch_rigid(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation + translation mapping src -> dst (no scale)."""
    n = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    cov = dst_c.T @ src_c / n
    u, _, vt = np.linalg.svd(cov)
    s_fix = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s_fix[2, 2] = -1.0
    rot = u @ s_fix @ vt
    trans = dst_mean - rot @ src_mean
    return rot.astype(np.float32), trans.astype(np.float32)


def fit_head_pose_to_landmarks(
    gnm,
    params: dict[str, Any],
    target_landmarks_68: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
) -> dict[str, Any]:
    """Estimate root joint rotation + translation to align model landmarks."""
    from scipy.spatial.transform import Rotation

    out = dict(params)
    target = np.asarray(target_landmarks_68, dtype=np.float32)
    verts = gnm(
        identity=out["identity"],
        expression=out["expression"],
        rotations=np.zeros((gnm.num_joints, 3), dtype=np.float32),
        translation=np.zeros(3, dtype=np.float32),
    )
    model_lm = _gather_landmarks(np.asarray(verts), indices, weights)
    rot_mat, trans = _kabsch_rigid(model_lm, target)
    rotvec = Rotation.from_matrix(rot_mat).as_rotvec().astype(np.float32)

    rotations = np.zeros((gnm.num_joints, 3), dtype=np.float32)
    rotations[0] = np.clip(rotvec, -1.2, 1.2)
    out["rotations"] = rotations
    out["translation"] = np.clip(trans, -0.25, 0.25).astype(np.float32)
    return out


def get_landmark_config(gnm):
    GNMEngine.ensure_vendor_path()
    from gnm.shape import gnm_landmarks

    cfg = gnm_landmarks.load_landmarks(gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68)
    indices = np.asarray(cfg.indices, dtype=np.int64)
    weights = np.asarray(cfg.weights, dtype=np.float32)
    if indices.ndim == 1:
        indices = indices[:, None]
        weights = weights[:, None]
    return indices, weights


def gather_landmarks_from_vertices(
    gnm, vertices: np.ndarray, indices: np.ndarray | None = None, weights: np.ndarray | None = None
) -> np.ndarray:
    if indices is None or weights is None:
        indices, weights = get_landmark_config(gnm)
    return _gather_landmarks(np.asarray(vertices, dtype=np.float32), indices, weights)


def landmarks_norm_to_pixels(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    x = (landmarks[:, 0] * 0.5 + 0.5) * float(width)
    y = (0.5 - landmarks[:, 1] * 0.5) * float(height)
    return np.stack([x, y], axis=-1).astype(np.float32)


def project_landmarks_to_image(
    gnm,
    landmarks_3d: np.ndarray,
    vertices: np.ndarray,
    world_to_camera: np.ndarray,
    camera_to_image: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    GNMEngine.ensure_vendor_path()
    from gnm.shape.visualization import render_gnm

    pts = render_gnm.project_points_for_gnm(
        gnm,
        points_world=landmarks_3d.astype(np.float32),
        vertices=vertices.astype(np.float32),
        world_to_camera=world_to_camera,
        camera_to_image=camera_to_image,
        image_size=(width, height),
    )
    if pts.ndim == 3:
        pts = pts[0]
    return pts.astype(np.float32)


def _rgb_float_to_uint8(image_rgb: np.ndarray) -> np.ndarray:
    if image_rgb.dtype != np.uint8:
        return (np.clip(image_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    return image_rgb


def _landmarks478_to_gnm68(
    landmarks_xy: np.ndarray,
    landmarks_3d: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    points = []
    for idx in _MP478_TO_68:
        x_px, y_px = landmarks_xy[idx]
        x = (float(x_px) / width - 0.5) * 2.0
        y = (0.5 - float(y_px) / height) * 2.0
        z = float(landmarks_3d[idx, 2]) / 96.0
        points.append([x, y, z])
    return np.asarray(points, dtype=np.float32)


def _resolve_mediapipe_model_path() -> str | None:
    try:
        import folder_paths

        for folder in folder_paths.get_folder_paths("detection"):
            candidate = os.path.join(folder, _MEDIAPIPE_MODEL_NAME)
            if os.path.isfile(candidate):
                return candidate
        try:
            return folder_paths.get_full_path("detection", _MEDIAPIPE_MODEL_NAME)
        except Exception:
            return None
    except Exception:
        return None


def _get_comfy_face_landmarker():
    global _FACE_LANDMARKER
    if _FACE_LANDMARKER is not None:
        return _FACE_LANDMARKER

    model_path = _resolve_mediapipe_model_path()
    if not model_path:
        return None

    import safetensors.torch
    from comfy_extras.nodes_mediapipe import FaceLandmarkerModel

    state_dict = safetensors.torch.load_file(model_path, device="cpu")
    _FACE_LANDMARKER = FaceLandmarkerModel(state_dict)
    return _FACE_LANDMARKER


def _detect_with_comfy_mediapipe(image_rgb: np.ndarray) -> np.ndarray | None:
    landmarker = _get_comfy_face_landmarker()
    if landmarker is None:
        return None

    image_u8 = _rgb_float_to_uint8(image_rgb)
    if image_u8.ndim == 2:
        image_u8 = cv2.cvtColor(image_u8, cv2.COLOR_GRAY2RGB)
    if image_u8.shape[-1] == 4:
        image_u8 = image_u8[..., :3]

    h, w = image_u8.shape[:2]
    faces_per_image = landmarker.detect_batch(
        [image_u8], num_faces=1, score_thresh=0.5, variant="short"
    )
    if not faces_per_image or not faces_per_image[0]:
        faces_per_image = landmarker.detect_batch(
            [image_u8], num_faces=1, score_thresh=0.5, variant="full"
        )
    if not faces_per_image or not faces_per_image[0]:
        return None

    face = faces_per_image[0][0]
    return _landmarks478_to_gnm68(face["landmarks_xy"], face["landmarks_3d"], w, h)


def _detect_with_legacy_mediapipe(image_rgb: np.ndarray) -> np.ndarray | None:
    try:
        import mediapipe as mp
    except ImportError:
        return None

    if not hasattr(mp, "solutions"):
        return None

    mp_face_mesh = mp.solutions.face_mesh
    h, w = image_rgb.shape[:2]
    image_bgr = cv2.cvtColor(_rgb_float_to_uint8(image_rgb), cv2.COLOR_RGB2BGR)

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as face_mesh:
        results = face_mesh.process(image_bgr)
        if not results.multi_face_landmarks:
            return None

        landmarks = results.multi_face_landmarks[0].landmark
        points = []
        for idx in _MP478_TO_68:
            lm = landmarks[idx]
            points.append([(lm.x - 0.5) * 2.0, (0.5 - lm.y) * 2.0, lm.z * 2.0])
        return np.asarray(points, dtype=np.float32)


def _detect_with_opencv_template(image_rgb: np.ndarray) -> np.ndarray | None:
    gray = cv2.cvtColor(_rgb_float_to_uint8(image_rgb), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
    if len(faces) == 0:
        return None

    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    cx = x + fw * 0.5
    cy = y + fh * 0.55
    size = max(fw, fh) * 1.15

    points = []
    for tpl in _TEMPLATE_68:
        px = cx + (tpl[0] - 0.5) * size
        py = cy + (tpl[1] - 0.5) * size
        x_norm = (px / w - 0.5) * 2.0
        y_norm = (0.5 - py / h) * 2.0
        points.append([x_norm, y_norm, tpl[2]])
    return np.asarray(points, dtype=np.float32)


def detect_landmarks_68_from_image(image_rgb: np.ndarray) -> np.ndarray | None:
    for detector in (
        _detect_with_comfy_mediapipe,
        _detect_with_legacy_mediapipe,
        _detect_with_opencv_template,
    ):
        try:
            result = detector(image_rgb)
        except Exception as exc:
            print(f"ComfyUI-GNM: landmark detector failed ({detector.__name__}): {exc}")
            result = None
        if result is not None:
            return result
    return None


def require_landmarks_68_from_image(image_rgb: np.ndarray) -> np.ndarray:
    target = detect_landmarks_68_from_image(image_rgb)
    if target is not None:
        return target

    model_path = _resolve_mediapipe_model_path()
    if model_path is None:
        raise RuntimeError(
            "No face landmarks detected. Install ComfyUI MediaPipe weights at "
            f"models/detection/{_MEDIAPIPE_MODEL_NAME} "
            "(ComfyUI Manager or HuggingFace Comfy-Org/mediapipe), "
            "or provide landmarks_json to GNM Fit To Landmarks."
        )
    raise RuntimeError(
        "No face landmarks detected in image. Use a clear front-facing portrait, "
        "or provide landmarks_json."
    )


def parse_landmarks_json(text: str) -> np.ndarray:
    data = json.loads(text)
    arr = np.asarray(data, dtype=np.float32)
    if arr.shape != (68, 3):
        raise ValueError(f"Expected landmarks shape (68, 3), got {arr.shape}")
    return arr


def landmarks_to_json(landmarks: np.ndarray) -> str:
    return json.dumps(np.asarray(landmarks, dtype=np.float32).tolist())
