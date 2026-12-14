"""Lightweight garment color and pattern analysis using Pillow and NumPy.

Designed for FITSCENE's core garment-classification pipeline so segmented cutouts
(and single-garment photos) receive multi-color tags and explainable pattern
suggestions without requiring additional heavy ML dependencies.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

COLOR_HEX: dict[str, str] = {
    '파란 계열': '#263953',
    '빨간 계열': '#9c4b43',
    '초록 계열': '#77816a',
    '베이지': '#c9b895',
    '흰색': '#efeee6',
    '검정': '#303337',
    '회색': '#93948e',
    '분홍 계열': '#ce9ca5',
}


def _foreground_arrays(image: Image.Image, max_size: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """Return (rgb_array[H,W,3] float32 0..255, foreground_mask[H,W] bool).

    Resizes RGB and Alpha channels independently so PIL never premultiplies RGB by
    zero-alpha pixels on sparse/empty segmentation masks.
    """
    rgb_img = image.convert('RGB')
    rgb_img.thumbnail((max_size, max_size), Image.Resampling.BILINEAR)
    rgb = np.asarray(rgb_img, dtype=np.float32)

    if image.mode == 'RGBA':
        alpha_img = image.getchannel('A').resize(rgb_img.size, Image.Resampling.BILINEAR)
        mask = np.asarray(alpha_img, dtype=np.uint8) >= 128
        if int(mask.sum()) >= max(36, int(mask.size * 0.05)):
            return rgb, mask

    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    y0, y1 = int(h * 0.15), max(int(h * 0.85), int(h * 0.15) + 1)
    x0, x1 = int(w * 0.18), max(int(w * 0.82), int(w * 0.18) + 1)
    mask[y0:y1, x0:x1] = True
    return rgb, mask


def _classify_pixels_hsv(rgb: np.ndarray) -> np.ndarray:
    """Classify Nx3 RGB (0..255) pixels into FITSCENE's 8 Korean color groups."""
    norm = rgb / 255.0
    r, g, b = norm[:, 0], norm[:, 1], norm[:, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    val = cmax

    hue = np.zeros_like(delta)
    nonzero = delta > 1e-6
    r_max = nonzero & (cmax == r)
    g_max = nonzero & (cmax == g) & (~r_max)
    b_max = nonzero & (~r_max) & (~g_max)
    hue[r_max] = (60.0 * (((g[r_max] - b[r_max]) / delta[r_max]) % 6.0))
    hue[g_max] = 60.0 * (((b[g_max] - r[g_max]) / delta[g_max]) + 2.0)
    hue[b_max] = 60.0 * (((r[b_max] - g[b_max]) / delta[b_max]) + 4.0)

    # Bucket indices matching BUCKET_NAMES
    # 0:파란 계열, 1:빨간 계열, 2:초록 계열, 3:베이지, 4:흰색, 5:검정, 6:회색, 7:분홍 계열
    labels = np.full(len(rgb), 6, dtype=np.int32)  # default 회색

    # Dark tones: distinguish dark navy from true black
    very_dark = val < 0.25
    dark_navy = very_dark & (sat >= 0.24) & (hue >= 185.0) & (hue <= 265.0) & (val >= 0.12)
    labels[very_dark] = 5  # 검정
    labels[dark_navy] = 0  # 파란 계열

    # Warm cream / beige can have modest saturation with yellow-orange hue
    warm_hue = (hue >= 22.0) & (hue <= 62.0)
    is_beige = (~very_dark) & warm_hue & (val >= 0.42) & (
        ((sat >= 0.11) & (sat <= 0.48)) | ((val >= 0.68) & (sat >= 0.08) & (sat <= 0.35))
    )

    # Neutral (achromatic) tones
    is_neutral = (~very_dark) & (~is_beige) & (
        (sat < 0.13) | ((val < 0.36) & (sat < 0.22))
    )
    labels[is_neutral & (val >= 0.80)] = 4  # 흰색
    labels[is_neutral & (val < 0.34)] = 5   # 검정
    labels[is_neutral & (val >= 0.34) & (val < 0.80)] = 6  # 회색

    # Chromatic tones
    chroma = (~very_dark) & (~is_neutral)
    # Blue / Navy / Denim
    labels[chroma & (hue >= 175.0) & (hue < 275.0)] = 0
    # Green / Olive / Sage (allow lower saturation for sage/khaki)
    sage_green = (~very_dark) & (hue >= 62.0) & (hue < 175.0) & (sat >= 0.09)
    labels[sage_green] = 2
    # Pink vs Red / Brick / Burgundy
    red_zone = chroma & ((hue < 22.0) | (hue >= 315.0))
    pink_zone = red_zone & (val >= 0.62) & ((hue >= 315.0) | (sat <= 0.46))
    labels[red_zone] = 1
    labels[pink_zone] = 7
    # Yellow/Orange/Brown -> 베이지 or 빨간 계열
    warm_chroma = chroma & (hue >= 22.0) & (hue < 62.0)
    labels[warm_chroma & (val >= 0.38)] = 3
    labels[warm_chroma & (val < 0.38)] = 1
    # Purple -> 파란 계열 or 분홍 계열
    purple = chroma & (hue >= 275.0) & (hue < 315.0)
    labels[purple & (val >= 0.58)] = 7
    labels[purple & (val < 0.58)] = 0

    labels[is_beige] = 3
    return labels


BUCKET_NAMES = [
    '파란 계열',
    '빨간 계열',
    '초록 계열',
    '베이지',
    '흰색',
    '검정',
    '회색',
    '분홍 계열',
]


def analyze_colors(image: Image.Image) -> dict:
    """Extract primary + optional secondary color tags and representative hex."""
    rgb, mask = _foreground_arrays(image, max_size=96)
    pixels = rgb[mask]
    if len(pixels) == 0:
        return {
            'hex': '#93948e',
            'colors': ['회색'],
            'palette': [{'name': '회색', 'hex': '#93948e', 'share': 1.0}],
        }

    labels = _classify_pixels_hsv(pixels)
    total = float(len(labels))
    stats = []
    for idx, name in enumerate(BUCKET_NAMES):
        sel = labels == idx
        count = int(sel.sum())
        if count == 0:
            continue
        mean_rgb = np.clip(np.round(pixels[sel].mean(axis=0)), 0, 255).astype(int)
        hex_code = f'#{mean_rgb[0]:02x}{mean_rgb[1]:02x}{mean_rgb[2]:02x}'
        stats.append({
            'name': name,
            'hex': hex_code,
            'share': round(count / total, 3),
            'count': count,
        })

    stats.sort(key=lambda item: item['count'], reverse=True)
    primary = stats[0]
    chosen = [primary['name']]

    # Add a secondary color when it covers a meaningful portion of the garment
    # (e.g., navy-white check shirt, ivory-beige knit, dark navy & black).
    if len(stats) > 1 and stats[1]['share'] >= 0.16:
        chosen.append(stats[1]['name'])

    palette = [
        {'name': s['name'], 'hex': s['hex'], 'share': s['share']}
        for s in stats[:4]
    ]
    return {
        'hex': primary['hex'],
        'colors': chosen,
        'palette': palette,
    }


def _erode_mask(mask: np.ndarray, steps: int = 3) -> np.ndarray:
    """Shrink boolean mask inward to exclude silhouette boundary edges."""
    out = mask.copy()
    for _ in range(steps):
        if out.shape[0] < 3 or out.shape[1] < 3:
            break
        eroded = np.zeros_like(out)
        eroded[1:-1, 1:-1] = (
            out[1:-1, 1:-1]
            & out[:-2, 1:-1]
            & out[2:, 1:-1]
            & out[1:-1, :-2]
            & out[1:-1, 2:]
        )
        if int(eroded.sum()) < 64:
            break
        out = eroded
    return out


def _profile_periodicity(profile: np.ndarray) -> tuple[float, float, int]:
    """Measure repeating oscillation strength on a 1D luminance profile.

    Returns (fft_peak_ratio, high_freq_std, zero_crossings).
    Single folds, collars, or jacket zippers produce low periodicity and few
    crossings; repeating stripes and check grids produce clear spectral peaks.
    """
    n = len(profile)
    if n < 16:
        return 0.0, 0.0, 0
    # Subtract smooth moving trend (window ~ n/4) so lighting gradients & single folds vanish
    win = max(5, (n // 5) | 1)
    kernel = np.ones(win, dtype=np.float32) / float(win)
    pad = win // 2
    padded = np.pad(profile.astype(np.float32), pad, mode='edge')
    trend = np.convolve(padded, kernel, mode='valid')[:n]
    detrended = profile - trend

    hf_std = float(np.std(detrended))
    if hf_std < 1.2:
        return 0.0, hf_std, 0

    # Zero-crossings of detrended signal (ignore tiny noise < 0.35*std)
    signs = np.sign(np.where(np.abs(detrended) > max(1.2, hf_std * 0.35), detrended, 0.0))
    nz = signs[signs != 0]
    crossings = int(np.sum(nz[1:] * nz[:-1] < 0)) if len(nz) > 1 else 0

    # 1D FFT peak-to-mean ratio over repeating frequencies (>= 2 cycles across garment)
    spec = np.abs(np.fft.rfft(detrended * np.hanning(n)))
    band = spec[2:max(4, n // 2)]
    if len(band) < 3 or float(np.mean(band)) < 1e-5:
        return 0.0, hf_std, crossings
    peak_ratio = float(np.max(band) / (np.mean(band) + 1e-6))
    return peak_ratio, hf_std, crossings


def analyze_pattern(image: Image.Image) -> dict:
    """Classify garment pattern ('무지', '체크', '줄무늬', '도트', '꽃무늬', '그래픽')."""
    rgb_img = image.convert('RGB')
    rgb_img.thumbnail((144, 144), Image.Resampling.BILINEAR)
    # Light blur preserves thin windowpane check lines while damping micro-grain
    smooth_rgb = rgb_img.filter(ImageFilter.GaussianBlur(radius=0.35))
    rgb = np.asarray(smooth_rgb, dtype=np.float32)

    if image.mode == 'RGBA':
        alpha_img = image.getchannel('A').resize(rgb_img.size, Image.Resampling.BILINEAR)
        alpha = np.asarray(alpha_img, dtype=np.uint8) >= 128
        if int(alpha.sum()) >= max(200, int(alpha.size * 0.06)):
            mask = _erode_mask(alpha, steps=4)
        else:
            mask = np.zeros(rgb.shape[:2], dtype=bool)
            h, w = rgb.shape[:2]
            mask[int(h * 0.2):max(int(h * 0.8), int(h * 0.2) + 1),
                 int(w * 0.2):max(int(w * 0.8), int(w * 0.2) + 1)] = True
    else:
        h, w = rgb.shape[:2]
        mask = np.zeros((h, w), dtype=bool)
        mask[int(h * 0.2):max(int(h * 0.8), int(h * 0.2) + 1),
             int(w * 0.2):max(int(w * 0.8), int(w * 0.2) + 1)] = True

    if int(mask.sum()) < 64 or rgb.shape[0] < 16 or rgb.shape[1] < 16:
        return {
            'pattern': '무지',
            'pattern_confidence': 0.5,
            'pattern_reason': '분석 영역이 작아 기본값(무지)으로 제안했어요',
        }

    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    # Sobel gradients inside eroded mask
    gx = (
        -gray[:-2, :-2] + gray[:-2, 2:]
        - 2.0 * gray[1:-1, :-2] + 2.0 * gray[1:-1, 2:]
        - gray[2:, :-2] + gray[2:, 2:]
    ) / 4.0
    gy = (
        -gray[:-2, :-2] - 2.0 * gray[:-2, 1:-1] - gray[:-2, 2:]
        + gray[2:, :-2] + 2.0 * gray[2:, 1:-1] + gray[2:, 2:]
    ) / 4.0

    inner = mask[1:-1, 1:-1]
    if int(inner.sum()) < 32:
        inner = np.ones_like(gx, dtype=bool)

    abs_gx = np.abs(gx[inner])
    abs_gy = np.abs(gy[inner])
    mag = np.sqrt(abs_gx ** 2 + abs_gy ** 2)

    rg_diff = rgb[..., 0] - rgb[..., 1]
    by_diff = rgb[..., 2] - 0.5 * (rgb[..., 0] + rgb[..., 1])
    chroma_std = float(np.std(rg_diff[mask]) + np.std(by_diff[mask]))

    strong_edge_ratio = float(np.mean(mag > 14.0))
    v_energy = float(np.mean(abs_gx))
    h_energy = float(np.mean(abs_gy))

    # Build clean central rectangular patch inside foreground mask for 1D periodicity
    ys, xs = np.where(mask)
    y0, y1 = int(np.percentile(ys, 15)), int(np.percentile(ys, 85))
    x0, x1 = int(np.percentile(xs, 15)), int(np.percentile(xs, 85))
    y1 = max(y1, y0 + 16)
    x1 = max(x1, x0 + 16)
    patch = gray[y0:min(gray.shape[0], y1), x0:min(gray.shape[1], x1)]

    row_prof = patch.mean(axis=1)
    col_prof = patch.mean(axis=0)
    row_peak, row_std, row_cross = _profile_periodicity(row_prof)
    col_peak, col_std, col_cross = _profile_periodicity(col_prof)

    # Distinct significant color buckets inside mask
    pixel_labels = _classify_pixels_hsv(rgb[mask])
    _, counts = np.unique(pixel_labels, return_counts=True)
    major_colors = int(np.sum((counts / float(len(pixel_labels))) >= 0.10))

    # 1. Check / Plaid: repeating periodic lines on BOTH horizontal AND vertical axes
    both_periodic = (
        row_peak >= 2.2 and col_peak >= 2.2
        and row_cross >= 4 and col_cross >= 4
        and row_std >= 1.5 and col_std >= 1.5
    )
    strong_grid = (
        min(v_energy, h_energy) / max(max(v_energy, h_energy), 1e-5) >= 0.55
        and strong_edge_ratio >= 0.18
        and (row_cross >= 4 and col_cross >= 4)
        and (row_std >= 2.0 and col_std >= 2.0)
    )
    if both_periodic or strong_grid:
        conf = round(min(0.90, max(0.64, 0.56 + 0.06 * min(row_peak, col_peak))), 2)
        return {
            'pattern': '체크',
            'pattern_confidence': conf,
            'pattern_reason': '가로·세로 방향의 반복 격자 주기가 감지되어 체크 패턴으로 제안했어요',
        }

    # 2. Stripes: strong repeating periodicity strictly along ONE axis (filters out single zippers/folds)
    axis_ratio = max(v_energy, h_energy) / max(min(v_energy, h_energy), 1e-5)
    h_stripe = row_peak >= 2.5 and row_cross >= 4 and row_std >= 4.0 and col_peak < 2.2
    v_stripe = col_peak >= 2.5 and col_cross >= 4 and col_std >= 4.0 and row_peak < 2.2
    if (h_stripe or v_stripe) and axis_ratio >= 1.55:
        direction = '가로' if h_stripe else '세로'
        conf = round(min(0.88, max(0.62, 0.54 + 0.06 * max(row_peak, col_peak))), 2)
        return {
            'pattern': '줄무늬',
            'pattern_confidence': conf,
            'pattern_reason': f'{direction} 방향의 반복 줄무늬 주기가 뚜렷해 줄무늬로 제안했어요',
        }

    # 3. Floral / Multi-color organic print
    if major_colors >= 3 and chroma_std >= 28.0 and strong_edge_ratio >= 0.22:
        return {
            'pattern': '꽃무늬',
            'pattern_confidence': 0.58,
            'pattern_reason': '여러 색상과 비정형 무늬가 섞여 있어 꽃무늬로 제안했어요',
        }

    # 4. Localized graphic print (high contrast multi-color non-periodic structure)
    if strong_edge_ratio >= 0.28 and major_colors >= 2 and max(row_std, col_std) >= 8.0:
        return {
            'pattern': '그래픽',
            'pattern_confidence': 0.55,
            'pattern_reason': '국소적인 대비 무늬가 감지되어 그래픽으로 제안했어요',
        }

    # 5. Solid (무지)
    conf = round(min(0.92, max(0.64, 0.88 - strong_edge_ratio)), 2)
    return {
        'pattern': '무지',
        'pattern_confidence': conf,
        'pattern_reason': '반복 격자·줄무늬 주기가 없어 단색(무지)으로 분류했어요',
    }


def analyze_garment_attributes(image: Image.Image) -> dict:
    """Return combined multi-color and pattern attributes for a garment image."""
    color_info = analyze_colors(image)
    pattern_info = analyze_pattern(image)
    return {
        **color_info,
        **pattern_info,
    }
