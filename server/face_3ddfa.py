"""Single-photo 3D face parameter inference using cleardusk/3DDFA_V2 (ONNX).

Runs MobileNet 3DMM regression (`mb1_120x120.onnx`) on CPU via ONNX Runtime
without requiring PyTorch or CUDA. Outputs 12 pose parameters, 40 shape identity
parameters, 10 expression parameters, Euler yaw/pitch/roll angles, and estimated
face skin tone for FITSCENE's single-photo 3D avatar flow.
"""
from __future__ import annotations

import math
import threading
from pathlib import Path
import numpy as np
from PIL import Image
import onnxruntime as ort


def _center_face_crop(image: Image.Image) -> Image.Image:
    """Crop a portrait/selfie to a centered square focused on the upper-center face."""
    w, h = image.size
    side = int(min(w, h) * 0.78)
    cx = w // 2
    cy = int(h * 0.44)
    x0 = max(0, min(w - side, cx - side // 2))
    y0 = max(0, min(h - side, cy - side // 2))
    return image.crop((x0, y0, x0 + side, y0 + side))


def _estimate_skin_hex(face_crop: Image.Image) -> str:
    small = face_crop.resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    center = arr[20:46, 20:44].reshape(-1, 3)
    med = np.clip(np.median(center, axis=0), 0, 255).astype(int)
    return f'#{med[0]:02x}{med[1]:02x}{med[2]:02x}'


def _pose_angles_from_p(p_raw: np.ndarray) -> dict[str, float]:
    """Extract approximate Euler yaw/pitch/roll (degrees) from 3x4 pose matrix."""
    p = p_raw.reshape(3, 4)
    r_mat = p[:, :3]
    u, _, vt = np.linalg.svd(r_mat)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1
        rot = u @ vt
    sy = math.sqrt(max(1e-8, float(rot[0, 0] ** 2 + rot[1, 0] ** 2)))
    pitch = math.degrees(math.atan2(float(rot[2, 1]), float(rot[2, 2])))
    yaw = math.degrees(math.atan2(float(-rot[2, 0]), sy))
    roll = math.degrees(math.atan2(float(rot[1, 0]), float(rot[0, 0])))
    return {
        'yaw': round(yaw, 1),
        'pitch': round(pitch, 1),
        'roll': round(roll, 1),
    }


class Face3DDFAEstimator:
    """CPU ONNX Runtime wrapper for 3DDFA_V2 `mb1_120x120.onnx`."""

    def __init__(self, weights: Path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(weights), sess_options=options, providers=['CPUExecutionProvider']
        )
        self.input = self.session.get_inputs()[0]
        self.size = int(self.input.shape[-1]) if isinstance(self.input.shape[-1], int) else 120
        self.lock = threading.Lock()

    def predict(self, image: Image.Image) -> dict:
        crop = _center_face_crop(image)
        resized = crop.resize((self.size, self.size), Image.Resampling.BILINEAR)
        # 3DDFA_V2 MobileNet expects BGR-ordered normalized tensor (x - 127.5) / 128.0
        arr = np.asarray(resized, dtype=np.float32)[..., ::-1]
        tensor = ((arr - 127.5) / 128.0).transpose(2, 0, 1)[None].astype(np.float32)

        with self.lock:
            outputs = self.session.run(None, {self.input.name: tensor})

        vec = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        if vec.size < 62:
            raise ValueError(f'Unexpected 3DDFA_V2 output length: {vec.size} (expected >= 62)')

        pose_raw = vec[:12]
        shape_params = vec[12:52]
        expr_params = vec[52:62]

        return {
            'model': '3DDFA_V2 ONNX',
            'source': 'cleardusk/3DDFA_V2 (MIT)',
            'input_size': self.size,
            'pose': _pose_angles_from_p(pose_raw),
            'shape_params': [round(float(x), 5) for x in shape_params],
            'expression_params': [round(float(x), 5) for x in expr_params],
            'skin': _estimate_skin_hex(crop),
            'image_saved': False,
        }
