"""Unified 0-won Scan & Enrichment Engine for FITSCENE.

Provides 5 core capabilities:
1. Garment Photo Scan (`scan_garment_photo`):
   - Studio/home background cutout (YOLO26n-seg when available, else clean border-connected flood matting)
   - Rich design feature & fit-style extraction via Gemini Vision + local HSV/Sobel fallback
   - Optional automatic internet material & care lookup
2. Naver Receipt Review-style Receipt / Order History Scan (`scan_receipt_and_lookup`):
   - Stage 1: EXIF auto-orient + document contrast / shadow-cleanup preprocessing
   - Stage 2: Gemini Vision Structured Receipt/Order OCR (paper receipts + Musinsa/29CM/Coupang/Ably screenshots)
              with text/regex fallback
   - Stage 3: Abbreviation & model-code restoration
   - Stage 4: Parallel multi-mall + Google Shopping (Serper) lookup for official product photo,
              accurate color/hex, real material/care instructions, and size chart!
3. Care Label (Washing Tag) Scan (`scan_care_label_photo`) + Internet Material Lookup (`lookup_material_and_care_online`):
   - Gemini Vision + ISO 3758 / KS K 0021 Korean care symbol mapping table
   - 29CM detail API + Serper web search material/laundry auto-fill for tagless or receipt-imported garments
4. Universal Size-Chart Extractor (`parse_garment_size_chart`):
   - Reuses `fit_analyzer.py` to parse pasted text, Ctrl+V screenshots, or 29CM/product queries into `{ size, measurements }[]`
5. Safe In-Memory Image Proxy + Cutout (`fetch_proxied_garment_image`):
   - Lets Three.js WebGL load shopping product thumbnails cleanly as CORS-safe textures for 3D UV projection
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
import re
import time
import urllib.parse
import urllib.request
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from server.attributes import analyze_garment_attributes
from server.fit_analyzer import (
    classify_material_and_care,
    extract_size_chart_from_image,
    fetch_29cm_product_detail,
    parse_size_chart_text,
)
from server.llm_client import call_llm_json, call_llm_vision_json, load_dotenv
from server.style_llm import (
    COLOR_HEX_BY_NAME,
    _extract_model_code,
    _infer_category_from_text,
    _infer_colors_from_text_strict,
    fetch_live_shopping_deals,
    serper_shopping_configured,
)

VALID_CATEGORIES = {'긴팔', '반팔', '긴바지', '반바지', '치마', '아우터', '신발'}
VALID_PATTERNS = {'무지', '체크', '줄무늬', '도트', '꽃무늬', '그래픽'}
VALID_FIT_STYLES = {'crop', 'slim', 'regular', 'semi_over', 'oversized', 'wide'}

# ISO 3758 / KS K 0021 Korean Care Symbol Reference Table
CARE_SYMBOL_GUIDE: dict[str, dict[str, str]] = {
    '물세탁 30°C 약세탁': {'course': '울/섬세 코스', 'temp': '30°C 이하 찬물·미온수', 'tip': '세탁망에 넣어 약하게 세탁하세요'},
    '손세탁': {'course': '손세탁 단독', 'temp': '30°C 이하 찬물', 'tip': '비비지 말고 부드럽게 눌러 빨아주세요'},
    '물세탁 금지': {'course': '드라이클리닝 전용', 'temp': '물세탁 불가', 'tip': '변형 방지를 위해 전문 드라이클리닝을 권장해요'},
    '드라이클리닝': {'course': '드라이클리닝(석유계)', 'temp': '물세탁 비권장', 'tip': '형태 유지를 위해 드라이클리닝해 주세요'},
    '염소표백 금지': {'detergent': '중성세제 (염소/산소 표백제 금지)', 'tip': '표백제 사용 시 변색·탈색 위험이 있어요'},
    '건조기 금지': {'drying': '그늘에서 자연 건조 (기계건조 금지)', 'tip': '건조기 사용 시 수축·변형될 수 있어요'},
    '뉘어서 건조': {'drying': '물기를 가볍게 짠 뒤 그늘에 뉘어서 건조', 'tip': '옷걸이에 걸면 어깨·기장이 늘어날 수 있어요'},
    '옷걸이 그늘 건조': {'drying': '모양을 잡아 그늘에서 옷걸이 건조', 'tip': '직사광선을 피해 그늘에서 말려주세요'},
    '다림질 저온': {'tip': '천을 덮고 80~120°C 저온으로 가볍게 다려주세요'},
    '다림질 금지': {'tip': '열 손상 우려가 있어 다림질을 피해주세요'},
}


def _pil_to_data_url(img: Image.Image, fmt: str = 'PNG', quality: int = 90) -> str:
    buf = io.BytesIO()
    if fmt.upper() == 'PNG':
        img.save(buf, format='PNG', optimize=True)
        mime = 'image/png'
    else:
        img.convert('RGB').save(buf, format='JPEG', quality=quality)
        mime = 'image/jpeg'
    return f'data:{mime};base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


_UPPER_CATS = {'아우터', '긴팔', '반팔'}
_LOWER_CATS = {'긴바지', '반바지', '치마'}


def _crop_rgba_to_alpha(cut: Image.Image, alpha_thresh: int = 36, pad_ratio: float = 0.02) -> Image.Image:
    """Tightly crop an RGBA cutout to its visible foreground mask."""
    rgba = cut.convert('RGBA')
    alpha = np.asarray(rgba)[:, :, 3]
    ys, xs = np.where(alpha > alpha_thresh)
    if ys.size < 32:
        return rgba
    h, w = alpha.shape
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    py = max(2, int((y1 - y0) * pad_ratio))
    px = max(2, int((x1 - x0) * pad_ratio))
    return rgba.crop((max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)))


def _skin_pixel_mask(rgb_arr: np.ndarray) -> np.ndarray:
    """Fast YCbCr + RGB human skin classifier (zero external deps)."""
    r = rgb_arr[:, :, 0].astype(np.float32)
    g = rgb_arr[:, :, 1].astype(np.float32)
    b = rgb_arr[:, :, 2].astype(np.float32)
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return (
        (r > 75.0)
        & (g > 40.0)
        & (b > 25.0)
        & (r > g)
        & (r > b)
        & ((r - g) > 10.0)
        & (cb >= 77.0)
        & (cb <= 127.0)
        & (cr >= 133.0)
        & (cr <= 173.0)
    )


def _has_human_face_in_upper_region(rgba_img: Image.Image) -> bool:
    """Detect if a non-YOLO fallback image contains a human model's face/head in its upper half."""
    arr = np.asarray(rgba_img.convert('RGBA'))
    h, w, _ = arr.shape
    if h < 32 or w < 32:
        return False
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3] > 32
    skin = _skin_pixel_mask(rgb) & alpha

    # Inspect upper-center region (where a model's face/neck sits) vs lower garment body
    top_y1 = max(1, int(h * 0.45))
    bot_y0 = min(h - 1, int(h * 0.52))
    cx0, cx1 = int(w * 0.18), max(int(w * 0.18) + 1, int(w * 0.82))

    top_fg = alpha[:top_y1, cx0:cx1]
    bot_fg = alpha[bot_y0:, cx0:cx1]
    top_fg_cnt = int(top_fg.sum())
    bot_fg_cnt = int(bot_fg.sum())
    if top_fg_cnt < 40:
        return False

    top_skin_ratio = float(skin[:top_y1, cx0:cx1].sum()) / max(top_fg_cnt, 1)
    bot_skin_ratio = float(skin[bot_y0:, cx0:cx1].sum()) / max(bot_fg_cnt, 1) if bot_fg_cnt >= 40 else 0.0

    # A human face/head in the upper half has concentrated skin pixels that differ from the garment below
    if top_skin_ratio >= 0.09 and (top_skin_ratio - bot_skin_ratio) >= 0.055:
        return True

    # Also catch close-up head+collar shots where dark hair/eyes + skin dominate the top half
    top_rgb = rgb[:top_y1, cx0:cx1]
    luma = 0.299 * top_rgb[:, :, 0] + 0.587 * top_rgb[:, :, 1] + 0.114 * top_rgb[:, :, 2]
    dark_ratio = float(((luma < 68.0) & top_fg).sum()) / max(top_fg_cnt, 1)
    if top_skin_ratio >= 0.12 and dark_ratio >= 0.08:
        return True
    return False


def _extract_yolo_garment_cutout(
    image: Image.Image,
    detector: Any = None,
    target_category: str = '',
) -> Image.Image | None:
    """Use YOLO26n-seg (FashionDetector) to isolate ONLY the garment pixels (excluding human face/head/limbs)."""
    if detector is None:
        return None
    try:
        rgb = ImageOps.exif_transpose(image).convert('RGB')
        dets = detector.predict(rgb, threshold=0.22)
    except Exception:
        return None
    if not dets:
        return None

    target_cat = (target_category or '').strip()
    want_upper = target_cat in _UPPER_CATS
    want_lower = target_cat in _LOWER_CATS

    def _det_cat(d: dict[str, Any]) -> str:
        return str(d.get('label') or d.get('category') or '').strip()

    def _det_area(d: dict[str, Any]) -> float:
        box = d.get('box') if isinstance(d.get('box'), dict) else d
        return float(box.get('w', 10.0) or 10.0) * float(box.get('h', 10.0) or 10.0)

    # Filter detections to matching body slot when target_category is known
    candidates = dets
    if want_upper:
        matched = [d for d in dets if _det_cat(d) in _UPPER_CATS]
        if matched:
            candidates = matched
        else:
            # Don't accidentally pick pants when trying on an outer/top
            return None
    elif want_lower:
        matched = [d for d in dets if _det_cat(d) in _LOWER_CATS]
        if matched:
            candidates = matched
        else:
            return None

    def _rank(d: dict[str, Any]) -> float:
        cat = _det_cat(d)
        conf = float(d.get('confidence', 0.3) or 0.3)
        area = _det_area(d)
        bonus = 2.4 if (target_cat and cat == target_cat) else 1.0
        return area * conf * bonus

    best = max(candidates, key=_rank)
    durl = str(best.get('cutout') or best.get('image') or '')
    if ',' not in durl:
        return None
    try:
        raw = base64.b64decode(durl.split(',', 1)[1])
        cut = Image.open(io.BytesIO(raw)).convert('RGBA')
        alpha = np.asarray(cut)[:, :, 3]
        if float((alpha > 30).mean()) < 0.06:
            return None
        cut = _crop_rgba_to_alpha(cut, alpha_thresh=36, pad_ratio=0.02)
        # Gently remove any stray exposed neck skin pixels peeking into the very top collar opening
        if not want_lower:
            arr = np.asarray(cut).copy()
            ch, cw, _ = arr.shape
            neck_h = max(1, int(ch * 0.16))
            nx0, nx1 = int(cw * 0.28), max(int(cw * 0.28) + 1, int(cw * 0.72))
            neck_roi = arr[:neck_h, nx0:nx1, :3]
            neck_alpha = arr[:neck_h, nx0:nx1, 3] > 32
            neck_skin = _skin_pixel_mask(neck_roi) & neck_alpha
            # Only strip if skin is a minority of the garment (so beige/camel garments are never erased!)
            whole_skin = _skin_pixel_mask(arr[:, :, :3]) & (arr[:, :, 3] > 32)
            whole_skin_ratio = float(whole_skin.sum()) / max(int((arr[:, :, 3] > 32).sum()), 1)
            if whole_skin_ratio < 0.28 and int(neck_skin.sum()) > 10:
                arr[:neck_h, nx0:nx1, 3][neck_skin] = 0
                cut = _crop_rgba_to_alpha(Image.fromarray(arr, mode='RGBA'), alpha_thresh=36, pad_ratio=0.02)
        return cut
    except Exception:
        return None


def remove_clean_background(
    image: Image.Image,
    detector: Any = None,
    target_category: str = '',
) -> tuple[Image.Image, bool]:
    """Produce a clean transparent RGBA garment cutout (YOLO26n-seg first, then smart border flood-matting)."""
    # 1. Try existing YOLO26n-seg detector first — cleanly isolates ONLY the garment (no human model head/face!)
    yolo_cut = _extract_yolo_garment_cutout(image, detector=detector, target_category=target_category)
    if yolo_cut is not None:
        return yolo_cut, True

    # 2. Fast, zero-dependency border-connected background matting (excellent on flat-lay/ghost-mannequin shots!)
    rgb = ImageOps.exif_transpose(image).convert('RGB')
    max_dim = 640
    if max(rgb.size) > max_dim:
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape

    # Sample border ring pixels to estimate studio/wall background color
    border = np.concatenate([
        arr[0, :, :],
        arr[h - 1, :, :],
        arr[:, 0, :],
        arr[:, w - 1, :],
    ], axis=0)
    bg_med = np.median(border, axis=0)
    border_std = float(np.mean(np.std(border, axis=0)))

    # Distance of every pixel to border background color
    dist = np.linalg.norm(arr - bg_med[None, None, :], axis=2)
    # Adaptive threshold: tighter if background is uniform white/gray, gentler on slightly textured walls
    thresh = 26.0 if border_std < 18.0 else (34.0 if border_std < 35.0 else 22.0)

    bg_candidate = dist < thresh
    # Flood-fill from all 4 image edges so interior white logos/stripes on the garment are NEVER punched out!
    visited = np.zeros((h, w), dtype=bool)
    stack: list[tuple[int, int]] = []
    for x in range(w):
        if bg_candidate[0, x]:
            visited[0, x] = True
            stack.append((0, x))
        if bg_candidate[h - 1, x]:
            visited[h - 1, x] = True
            stack.append((h - 1, x))
    for y in range(h):
        if bg_candidate[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            stack.append((y, 0))
        if bg_candidate[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            stack.append((y, w - 1))

    while stack:
        cy, cx = stack.pop()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and bg_candidate[ny, nx]:
                visited[ny, nx] = True
                stack.append((ny, nx))

    fg_mask = ~visited
    fg_ratio = float(fg_mask.mean())
    if fg_ratio < 0.08 or fg_ratio > 0.96:
        # Busy outdoor/complex photo where border flood didn't isolate cleanly: keep full crisp image
        return rgb.convert('RGBA'), False

    # Soft feather 1px edge for clean look
    alpha = np.where(fg_mask, 255, 0).astype(np.uint8)
    rgba = np.dstack([arr.astype(np.uint8), alpha])
    out = Image.fromarray(rgba, mode='RGBA')

    # Crop tightly to garment bounding box with 4% breathing padding
    ys, xs = np.where(fg_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad_y = max(4, int((y1 - y0) * 0.04))
    pad_x = max(4, int((x1 - x0) * 0.04))
    cropped = out.crop((max(0, x0 - pad_x), max(0, y0 - pad_y), min(w, x1 + pad_x), min(h, y1 + pad_y)))
    return cropped, True


def infer_fit_style_from_text(text: str, category: str = '') -> str:
    low = (text or '').lower()
    if any(k in low for k in ('크롭', '숏', 'cropped', 'crop', 'short')):
        return 'crop'
    if any(k in low for k in ('와이드', '벌룬', '배기', '루즈', 'wide', 'balloon', 'baggy', 'loose')):
        return 'wide' if category in ('긴바지', '반바지', '치마') else 'oversized'
    if any(k in low for k in ('오버핏', '오버사이즈', '박시', 'oversize', 'oversized', 'boxy')):
        return 'oversized'
    if any(k in low for k in ('세미오버', '세미 오버', '릴렉스', 'relaxed', 'semi-over')):
        return 'semi_over'
    if any(k in low for k in ('슬림', '스키니', '타이트', '머슬', 'slim', 'skinny', 'fitted', 'tight')):
        return 'slim'
    return 'regular'


def preprocess_receipt_image(image: Image.Image) -> Image.Image:
    """Naver Receipt Review-style preprocessing: EXIF orient + resize + gentle contrast boost for crisp OCR."""
    img = ImageOps.exif_transpose(image).convert('RGB')
    max_dim = 1600
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    img = ImageOps.autocontrast(img, cutoff=1)
    img = ImageEnhance.Contrast(img).enhance(1.18)
    img = ImageEnhance.Sharpness(img).enhance(1.22)
    return img


def _serper_web_search(query: str, num: int = 5, timeout: float = 4.5) -> list[dict[str, str]]:
    """Query Serper.dev organic Google web search (uses existing SERPER_API_KEY) for material & care specs."""
    load_dotenv()
    api_key = os.environ.get('SERPER_API_KEY', '').strip()
    if not api_key or not query.strip():
        return []
    body = json.dumps({'q': query.strip(), 'gl': 'kr', 'hl': 'ko', 'num': num}).encode('utf-8')
    req = urllib.request.Request(
        'https://google.serper.dev/search',
        data=body,
        headers={'X-API-KEY': api_key, 'Content-Type': 'application/json', 'User-Agent': 'FITSCENE/1.0'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode('utf-8', errors='replace'))
        out: list[dict[str, str]] = []
        for row in (data.get('organic') or [])[:num]:
            if isinstance(row, dict):
                out.append({
                    'title': str(row.get('title') or ''),
                    'snippet': str(row.get('snippet') or ''),
                    'link': str(row.get('link') or ''),
                })
        return out
    except Exception:
        return []


METRIC_KEYS = ('length', 'shoulder', 'chest', 'sleeve', 'waist', 'hip', 'rise', 'thigh', 'hem')


def _rows_to_size_chart(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert flat fit_analyzer rows `{size, length, chest, ...}` into `{size, measurements}`."""
    out: list[dict[str, Any]] = []
    for i, r in enumerate(rows or []):
        if not isinstance(r, dict):
            continue
        if isinstance(r.get('measurements'), dict):
            meas = {k: round(float(v), 1) for k, v in r['measurements'].items() if k in METRIC_KEYS and v}
        else:
            meas = {}
            for k in METRIC_KEYS:
                if r.get(k) not in (None, ''):
                    try:
                        meas[k] = round(float(r[k]), 1)
                    except Exception:
                        pass
        if meas:
            out.append({
                'size': str(r.get('size') or '').strip() or f'옵션{i + 1}',
                'measurements': meas,
            })
    return out


def _build_structured_care_detail(
    material_text: str,
    care_text: str,
    category: str,
    source_used: str,
) -> dict[str, str]:
    """Turn raw material + care text + fit_analyzer classification into concrete washing recipe."""
    cls = classify_material_and_care(material_text=material_text, care_text=care_text, category=category)
    low = f'{material_text} {care_text}'.lower()
    care_level = str(cls.get('care_level') or '')
    tags = list(cls.get('tags') or [])

    if '드라이클리닝 필수' in care_level:
        course = '드라이클리닝 권장'
        temp = '물세탁 불가'
        detergent = '전문 세탁소 드라이클리닝'
        drying = '형태를 잡아 통풍 좋은 그늘 보관'
    elif '손세탁' in care_level or any(k in low for k in ('울', 'wool', '니트', '캐시미어', '레이온', '린넨')):
        course = '울/섬세 코스 (세탁망 필수)'
        temp = '30°C 이하 찬물'
        detergent = '울 전용 중성세제'
        drying = '물기를 가볍게 눌러 짠 뒤 그늘에 뉘어서 건조'
    elif any(k in low for k in ('데님', 'denim', '청바지', '인디고')):
        course = '단독·뒤집어 표준/약세탁'
        temp = '30°C 이하 찬물'
        detergent = '중성세제 (표백제 금지)'
        drying = '뒤집은 채 그늘 자연 건조'
    elif any(k in low for k in ('나일론', 'nylon', '바람막이', '기능성', '고어텍스', '폴리에스터')):
        course = '지퍼 잠그고 세탁망 약세탁'
        temp = '30°C 이하 찬물'
        detergent = '중성세제 (섬유유연제 금지)'
        drying = '그늘에서 옷걸이 자연 건조'
    else:
        course = '찬물 표준/약세탁'
        temp = '30°C 이하 찬물'
        detergent = '중성세제'
        drying = '그늘에서 자연 건조'

    if any(k in low for k in ('건조기 금지', '기계건조', '자연건조')) and '건조기 금지' not in drying:
        drying = f'{drying} (건조기 금지)'

    tip_parts: list[str] = []
    if care_text:
        tip_parts.append(care_text[:90])
    elif tags:
        tip_parts.append(' · '.join(tags[:3]))
    if cls.get('season_hint'):
        tip_parts.append(str(cls['season_hint']))
    tip = ' / '.join(tip_parts) if tip_parts else '유사 색상끼리 분리해 찬물 세탁하세요.'

    return {
        'course': course,
        'temp': temp,
        'detergent': detergent,
        'drying': drying,
        'tip': tip,
        'source': source_used,
    }


def lookup_material_and_care_online(
    product_name: str,
    category: str = '',
    item_no: int = 0,
    known_material: str = '',
) -> dict[str, Any]:
    """Find real fabric composition, laundry instructions, and optional size chart from 29CM detail + Serper web."""
    clean_name = ' '.join(str(product_name or '').split()).strip()
    raw_material = known_material.strip()
    raw_care_text = ''
    size_chart: list[dict[str, Any]] = []
    source_used = 'rule'

    # 1. If we have a 29CM item_no, pull exact official detail (material + care + size chart text!)
    if item_no and int(item_no) > 0:
        detail = fetch_29cm_product_detail(int(item_no))
        if detail and detail.get('available'):
            if detail.get('material_text') and not raw_material:
                raw_material = str(detail['material_text']).strip()
                source_used = '29cm-detail'
            if detail.get('care_text'):
                raw_care_text = str(detail['care_text']).strip()
            if detail.get('size_text'):
                parsed_chart = parse_size_chart_text(str(detail['size_text']))
                size_chart = _rows_to_size_chart(parsed_chart.get('rows') or [])

    # 2. If material still missing and SERPER_API_KEY is configured, search Korean web snippets for 혼용률/소재
    web_snippets: list[str] = []
    if not raw_material and clean_name and serper_shopping_configured():
        hits = _serper_web_search(f'{clean_name} 소재 혼용률 세탁방법', num=4, timeout=4.2)
        for h in hits:
            sn = f'{h["title"]} {h["snippet"]}'.strip()
            if sn:
                web_snippets.append(sn)
        combined_sn = ' '.join(web_snippets)
        # Extract Korean fiber percentages e.g. "면 80%, 폴리에스터 20%" or "나일론 100%"
        fibers = re.findall(
            r'(?:면|코튼|폴리에스터|폴리에스테르|나일론|울|모|아크릴|레이온|린넨|마|스판덱스|폴리우레탄|캐시미어|데님|가죽|합성가죽|인조가죽|cotton|polyester|nylon|wool|rayon|spandex|linen)\s*\d{1,3}\s*%',
            combined_sn,
            re.I,
        )
        if fibers:
            seen: list[str] = []
            for f in fibers:
                nf = ' '.join(f.split())
                if nf not in seen:
                    seen.append(nf)
            raw_material = ', '.join(seen[:4])
            source_used = 'web-search'

    # 3. Synthesize structured material & care_detail via fit_analyzer
    material_out = raw_material
    if not material_out:
        low = clean_name.lower()
        if any(k in low for k in ('바람막이', '윈드', '나일론', '트랙', '패딩', '우븐')):
            material_out = '나일론·폴리 혼방 (추정)'
        elif any(k in low for k in ('데님', '청바지', '진', 'denim')):
            material_out = '면 데님 100% (추정)'
        elif any(k in low for k in ('니트', '스웨터', '가디건', '울', '코트')):
            material_out = '울·아크릴 니트 혼방 (추정)'
        elif any(k in low for k in ('슬랙스', '블레이저', '재킷', '자켓')):
            material_out = '폴리·레이온 혼방 (추정)'
        elif any(k in low for k in ('후드', '맨투맨', '티셔츠', '셔츠')):
            material_out = '면 100% / 코튼 혼방 (추정)'
        else:
            material_out = '코튼·폴리 혼방 (추정)'

    care_detail = _build_structured_care_detail(
        material_text=material_out,
        care_text=raw_care_text,
        category=category or '상의',
        source_used=source_used,
    )
    care_tip = f'{care_detail["course"]} · {care_detail["temp"]} · {care_detail["drying"]}'

    return {
        'material': material_out,
        'care_tip': care_tip,
        'care_detail': care_detail,
        'size_chart': size_chart,
        'source': source_used,
    }


def scan_garment_photo(
    image: Image.Image,
    detector: Any = None,
    lookup_online: bool = True,
) -> dict[str, Any]:
    """Scan a user's garment photo -> clean cutout + rich design features + fit style + material/care."""
    started = time.perf_counter()
    cutout_img, cutout_ok = remove_clean_background(image, detector=detector)
    cutout_url = _pil_to_data_url(cutout_img, fmt='PNG')
    local_attrs = analyze_garment_attributes(cutout_img)

    # Rich design & feature analysis via Gemini Vision
    system_msg = (
        '너는 한국어 패션 의류 스캔 전문 AI다. 사진 속 메인 의류 1벌을 정밀하게 분석해 JSON으로만 답해라.\n'
        '반드시 실제 사진의 색·로고·프린팅·배색·카라·지퍼·포켓·핏(크롭/슬림/정핏/세미오버/오버핏/와이드) 특색을 정확히 포착해라.\n'
        'JSON 스키마:\n'
        '{"name":"브랜드·색상·특색이 담긴 구체적 한국어 의류명","category":"긴팔|반팔|긴바지|반바지|치마|아우터|신발",'
        '"colors":["흰색"],"hex":"#f2f2ee","pattern":"무지|체크|줄무늬|도트|꽃무늬|그래픽","warmth":2,'
        '"fit_style":"crop|slim|regular|semi_over|oversized|wide",'
        '"design_features":["가슴 로고","옆선 테이핑","후드 집업"],'
        '"material":"추정 소재(예: 나일론 100%, 면 100%)","care_tip":"세탁 한 줄 팁"}'
    )
    vision_data, engine_label = call_llm_vision_json(
        system_msg,
        '사진 속 메인 의류의 카테고리, 실제 색상(hex), 패턴, 핏, 눈에 띄는 디자인 특색 2~4개, 소재와 세탁 팁을 분석해 줘.',
        cutout_img.convert('RGB'),
        max_tokens=420,
    )

    cat = local_attrs.get('category', '긴팔')
    colors = list(local_attrs.get('colors') or ['검정'])
    hex_val = str(local_attrs.get('hex') or '#242426')
    pattern = str(local_attrs.get('pattern') or '무지')
    warmth = 2
    name = f'{colors[0]} {cat}'
    fit_style = 'regular'
    design_features: list[str] = []
    material = ''
    care_tip = ''

    if isinstance(vision_data, dict):
        if vision_data.get('category') in VALID_CATEGORIES:
            cat = str(vision_data['category'])
        v_cols = [c for c in (vision_data.get('colors') or []) if c in COLOR_HEX_BY_NAME]
        if v_cols:
            colors = v_cols[:2]
        v_hex = str(vision_data.get('hex') or '').strip()
        if re.match(r'^#[0-9a-fA-F]{6}$', v_hex):
            hex_val = v_hex.lower()
        if vision_data.get('pattern') in VALID_PATTERNS:
            pattern = str(vision_data['pattern'])
        try:
            warmth = max(1, min(3, int(vision_data.get('warmth', 2))))
        except Exception:
            warmth = 2
        if str(vision_data.get('name') or '').strip():
            name = str(vision_data['name']).strip()[:64]
        fs = str(vision_data.get('fit_style') or '').strip().lower()
        fit_style = fs if fs in VALID_FIT_STYLES else infer_fit_style_from_text(name, cat)
        if isinstance(vision_data.get('design_features'), list):
            design_features = [str(x).strip()[:24] for x in vision_data['design_features'] if str(x).strip()][:5]
        material = str(vision_data.get('material') or '').strip()
        care_tip = str(vision_data.get('care_tip') or '').strip()
    else:
        fit_style = infer_fit_style_from_text(name, cat)

    care_info = lookup_material_and_care_online(
        product_name=name,
        category=cat,
        known_material=material,
    ) if lookup_online else {
        'material': material or '면 혼방 (추정)',
        'care_tip': care_tip or '찬물 약세탁 · 유사 색상 분리 세탁',
        'care_detail': {
            'course': '찬물 약세탁',
            'temp': '30°C 이하',
            'detergent': '중성세제',
            'drying': '그늘 자연 건조',
            'tip': care_tip or '유사 색상끼리 분리 세탁하세요.',
            'source': 'local',
        },
        'size_chart': [],
    }

    return {
        'ok': True,
        'engine': engine_label or 'local-cv',
        'cutout_ok': cutout_ok,
        'cutout_image': cutout_url,
        'garment': {
            'name': name,
            'category': cat,
            'colors': colors,
            'hex': hex_val,
            'pattern': pattern,
            'warmth': warmth,
            'fitStyle': fit_style,
            'designFeatures': design_features,
            'material': care_info['material'],
            'careTip': care_tip or care_info['care_tip'],
            'careDetail': care_info['care_detail'],
            'sizeChart': care_info.get('size_chart') or [],
        },
        'elapsed_ms': round((time.perf_counter() - started) * 1000, 1),
    }


def _parse_receipt_text_fallback(raw_text: str) -> dict[str, Any]:
    """Deterministic parser when user pastes order text or Gemini OCR is unavailable."""
    lines = [ln.strip() for ln in str(raw_text or '').splitlines() if ln.strip()]
    store = ''
    purchased_at = ''
    items: list[dict[str, Any]] = []
    date_m = re.search(r'(202\d[-./]\d{1,2}[-./]\d{1,2})', raw_text or '')
    if date_m:
        purchased_at = date_m.group(1).replace('.', '-').replace('/', '-')
    for kw in ('무신사', '29CM', '코오롱몰', '유니클로', '자라', '나이키', '아디다스', '쿠팡', '에이블리', '지그재그', 'SSG', '롯데백화점', '현대백화점'):
        if kw.lower() in (raw_text or '').lower():
            store = kw
            break

    ignore_re = re.compile(r'(합계|총액|결제|카드|부가세|과세|면세|승인번호|사업자|주소|전화|영수증|할인금액|배송비|포인트|주문번호)', re.I)
    for ln in lines:
        if ignore_re.search(ln) or len(ln) < 3:
            continue
        price_m = re.search(r'(\d{1,3}(?:,\d{3})+|\d{4,7})\s*원?', ln)
        price = int(price_m.group(1).replace(',', '')) if price_m else 0
        title = re.sub(r'(\d{1,3}(?:,\d{3})+|\d{4,7})\s*원?.*$', '', ln).strip(' -·|/')
        if len(title) < 2:
            continue
        size_m = re.search(r'\b(XXS|XS|S|M|L|XL|XXL|2XL|FREE|90|95|100|105|110|2[6-9]|3[0-6])\b', ln, re.I)
        size_label = size_m.group(1).upper() if size_m else ''
        cat = _infer_category_from_text(title, '긴팔')
        items.append({
            'raw_name': title[:80],
            'clean_query': title[:70],
            'brand': store or '',
            'model_code': _extract_model_code(ln),
            'size_label': size_label,
            'price': price,
            'category': cat,
        })
    return {'store': store or '오프라인/온라인 매장', 'purchased_at': purchased_at, 'items': items[:10]}


def scan_receipt_and_lookup(
    image: Image.Image | None = None,
    receipt_text: str = '',
    enrich_online: bool = True,
) -> dict[str, Any]:
    """Naver Receipt Review-style 5-stage Receipt/Order Scanner + Multi-Mall Auto-Enrichment."""
    started = time.perf_counter()
    parsed_receipt: dict[str, Any] | None = None
    engine_label = 'rule-fallback'

    if image is not None:
        prepped = preprocess_receipt_image(image)
        system_msg = (
            '너는 네이버 영수증 리뷰 수준의 한국어 영수증·쇼핑몰 주문내역 OCR 구조화 AI다.\n'
            '종이 영수증이나 쇼핑몰(무신사·29CM·에이블리·쿠팡·유니클로·자라 등) 주문내역 캡쳐에서 '
            '구매한 의류·신발 품목만 정확히 추출해 JSON으로 답해라.\n'
            '쇼핑백·배송비·결제 합계·포인트 행은 제외하고, 영수증 약어(예: JKT→자켓, PT→팬츠, BK→블랙)는 '
            'clean_query에 검색하기 좋은 정식 상품명으로 복원해라.\n'
            'JSON 스키마:\n'
            '{"store":"매장/쇼핑몰명","purchased_at":"YYYY-MM-DD 또는 빈문자열",'
            '"items":[{"raw_name":"영수증 원문 상품명","clean_query":"인터넷 검색용 정식 브랜드+상품명","brand":"브랜드명",'
            '"model_code":"품번(있으면)","color_hint":"색상(있으면)","size_label":"S|M|L|XL|100 등(있으면)",'
            '"price":59000,"category":"긴팔|반팔|긴바지|반바지|치마|아우터|신발"}]}'
        )
        data, eng = call_llm_vision_json(
            system_msg,
            '이 영수증/주문내역 이미지에서 구매한 의류·신발 목록을 빠짐없이 구조화해 줘.',
            prepped,
            max_tokens=700,
        )
        if isinstance(data, dict) and isinstance(data.get('items'), list):
            parsed_receipt = data
            engine_label = eng or 'gemini-vision-ocr'

    if (not parsed_receipt or not parsed_receipt.get('items')) and receipt_text.strip():
        sys_txt = (
            '영수증/주문내역 텍스트에서 의류·신발 품목만 추출해 JSON으로 답해라. '
            'JSON: {"store":"매장명","purchased_at":"YYYY-MM-DD","items":[{"raw_name":"","clean_query":"","brand":"","model_code":"","color_hint":"","size_label":"","price":0,"category":"긴팔|반팔|긴바지|반바지|치마|아우터|신발"}]}'
        )
        data, eng = call_llm_json(sys_txt, receipt_text.strip()[:2500], max_tokens=600)
        if isinstance(data, dict) and isinstance(data.get('items'), list) and data['items']:
            parsed_receipt = data
            engine_label = eng or 'gemini-text-ocr'
        else:
            parsed_receipt = _parse_receipt_text_fallback(receipt_text)
            engine_label = 'regex-fallback'

    if not parsed_receipt:
        parsed_receipt = {'store': '', 'purchased_at': '', 'items': []}

    store = str(parsed_receipt.get('store') or '').strip()
    purchased_at = str(parsed_receipt.get('purchased_at') or '').strip()
    raw_items = [x for x in (parsed_receipt.get('items') or []) if isinstance(x, dict)][:8]

    def _enrich_one(entry: dict[str, Any]) -> dict[str, Any]:
        raw_name = str(entry.get('raw_name') or entry.get('clean_query') or '').strip()
        brand = str(entry.get('brand') or '').strip()
        model_code = str(entry.get('model_code') or _extract_model_code(raw_name)).strip()
        clean_q = str(entry.get('clean_query') or raw_name).strip()
        if brand and brand.lower() not in clean_q.lower():
            clean_q = f'{brand} {clean_q}'.strip()
        if model_code and model_code.lower() not in clean_q.lower():
            clean_q = f'{clean_q} {model_code}'.strip()

        cat = str(entry.get('category') or '')
        if cat not in VALID_CATEGORIES:
            cat = _infer_category_from_text(clean_q, '긴팔')
        color_hint = str(entry.get('color_hint') or '').strip()
        cols, hex_val, _ = _infer_colors_from_text_strict(f'{clean_q} {color_hint}', ['검정'], '#242426')
        size_label = str(entry.get('size_label') or '').strip().upper()
        try:
            price = int(str(entry.get('price') or 0).replace(',', ''))
        except Exception:
            price = 0

        matched_image = ''
        matched_url = ''
        matched_mall = store
        matched_item_no = 0
        matched_title = clean_q or raw_name

        if enrich_online and clean_q:
            try:
                deals = fetch_live_shopping_deals(clean_q, mall='', category=cat, limit=3, timeout=4.2, enrich_colors=True)
                if deals:
                    best = deals[0]
                    matched_image = str(best.get('image_url') or '')
                    matched_url = str(best.get('product_url') or '')
                    matched_mall = str(best.get('mall') or store)
                    matched_item_no = int(best.get('item_no') or 0)
                    if best.get('colors'):
                        cols = list(best['colors'])[:2]
                    if best.get('hex'):
                        hex_val = str(best['hex'])
                    if not price and best.get('sale_price'):
                        price = int(best['sale_price'])
                    if best.get('title') and len(raw_name) < 6:
                        matched_title = str(best['title'])[:64]
            except Exception:
                pass

        care_info = lookup_material_and_care_online(
            product_name=matched_title,
            category=cat,
            item_no=matched_item_no,
        ) if enrich_online else {
            'material': '면·폴리 혼방 (추정)',
            'care_tip': '찬물 약세탁 · 유사 색상 분리 세탁',
            'care_detail': {
                'course': '찬물 약세탁',
                'temp': '30°C 이하',
                'detergent': '중성세제',
                'drying': '그늘 자연 건조',
                'tip': '유사 색상끼리 분리 세탁하세요.',
                'source': 'local',
            },
            'size_chart': [],
        }

        size_chart = care_info.get('size_chart') or []
        matched_meas: dict[str, float] = {}
        if size_chart:
            pick = next((r for r in size_chart if str(r.get('size', '')).upper() == size_label), None)
            if not pick:
                pick = size_chart[min(len(size_chart) - 1, len(size_chart) // 2)]
                if not size_label:
                    size_label = str(pick.get('size') or '')
            matched_meas = dict(pick.get('measurements') or {})

        fit_style = infer_fit_style_from_text(matched_title, cat)
        warmth = 3 if cat == '아우터' or any(k in matched_title for k in ('패딩', '니트', '코트', '기모', '플리스')) else (1 if cat in ('반팔', '반바지') else 2)

        return {
            'raw_name': raw_name,
            'name': matched_title[:64],
            'brand': brand or matched_mall,
            'model_code': model_code,
            'category': cat,
            'colors': cols,
            'hex': hex_val,
            'pattern': '체크' if '체크' in matched_title else ('줄무늬' if any(k in matched_title.lower() for k in ('스트라이프', '단가라', 'stripe')) else '무지'),
            'warmth': warmth,
            'fitStyle': fit_style,
            'sizeLabel': size_label,
            'measurements': matched_meas,
            'sizeChart': size_chart,
            'price': price,
            'image': matched_image,
            'product_url': matched_url,
            'mall': matched_mall,
            'material': care_info['material'],
            'careTip': care_info['care_tip'],
            'careDetail': care_info['care_detail'],
            'receiptStore': store or matched_mall,
            'purchasedAt': purchased_at,
        }

    enriched_items: list[dict[str, Any]] = []
    if raw_items:
        with ThreadPoolExecutor(max_workers=min(4, len(raw_items))) as pool:
            futs = [pool.submit(_enrich_one, item) for item in raw_items]
            for fut in futs:
                try:
                    enriched_items.append(fut.result(timeout=14.0))
                except Exception:
                    continue

    return {
        'ok': True,
        'engine': engine_label,
        'store': store,
        'purchased_at': purchased_at,
        'items': enriched_items,
        'count': len(enriched_items),
        'elapsed_ms': round((time.perf_counter() - started) * 1000, 1),
    }


def scan_care_label_photo(image: Image.Image) -> dict[str, Any]:
    """Scan a garment's inner washing care-label tag -> fiber composition + ISO/KS symbols + care recipe."""
    started = time.perf_counter()
    prepped = preprocess_receipt_image(image)
    system_msg = (
        '너는 한국어 의류 세탁 라벨(케어라벨·혼용률 택) 판독 전문 AI다.\n'
        '사진 속 섬유 혼용률(예: 면 80%, 폴리에스터 20%)과 ISO 3758 / KS K 0021 세탁 기호·취급 주의사항을 정확히 읽어 JSON으로만 답해라.\n'
        'JSON 스키마:\n'
        '{"material":"면 80%, 폴리에스터 20%","care_symbols":["물세탁 30°C 약세탁","염소표백 금지","건조기 금지","뉘어서 건조"],'
        '"course":"울/섬세 코스","temp":"30°C 이하 찬물","detergent":"중성세제","drying":"그늘에 뉘어서 자연 건조",'
        '"tip":"이염 방지를 위해 단독 또는 유사 색상끼리 찬물 세탁하세요.","wash_group":"밝은색|어두운색|니트·울|드라이전용"}'
    )
    data, eng = call_llm_vision_json(
        system_msg,
        '이 세탁 라벨 사진의 혼용률, 세탁 기호, 추천 세탁 코스·물온도·세제·건조법을 추출해 줘.',
        prepped,
        max_tokens=450,
    )

    if isinstance(data, dict) and (data.get('material') or data.get('care_symbols')):
        material = str(data.get('material') or '혼용률 확인 필요').strip()
        symbols = [str(s).strip() for s in (data.get('care_symbols') or []) if str(s).strip()][:8]
        care_detail = {
            'course': str(data.get('course') or '찬물 약세탁'),
            'temp': str(data.get('temp') or '30°C 이하'),
            'detergent': str(data.get('detergent') or '중성세제'),
            'drying': str(data.get('drying') or '그늘 자연 건조'),
            'tip': str(data.get('tip') or '라벨 취급 주의사항에 맞춰 단독 또는 유사 색상 분리 세탁하세요.'),
            'source': 'care-label-ocr',
        }
        care_tip = f'{care_detail["course"]} · {care_detail["temp"]} · {care_detail["drying"]}'
        return {
            'ok': True,
            'engine': eng or 'gemini-vision-care',
            'material': material,
            'care_symbols': symbols,
            'care_tip': care_tip,
            'care_detail': care_detail,
            'wash_group': str(data.get('wash_group') or ''),
            'elapsed_ms': round((time.perf_counter() - started) * 1000, 1),
        }

    # Safe fallback
    return {
        'ok': True,
        'engine': 'local-fallback',
        'material': '혼용률 라벨 미인식 (직접 입력 가능)',
        'care_symbols': ['물세탁 30°C 약세탁', '염소표백 금지', '건조기 금지'],
        'care_tip': '찬물 약세탁 · 중성세제 · 그늘 자연 건조',
        'care_detail': {
            'course': '울/약세탁 코스',
            'temp': '30°C 이하 찬물',
            'detergent': '중성세제',
            'drying': '그늘에서 자연 건조',
            'tip': '라벨 글자가 흐려 기본 안전 세탁법을 적용했어요. 소재를 입력하면 맞춤 세탁법으로 갱신돼요.',
            'source': 'fallback',
        },
        'wash_group': '',
        'elapsed_ms': round((time.perf_counter() - started) * 1000, 1),
    }


def parse_garment_size_chart(
    size_chart_text: str = '',
    size_chart_image: Image.Image | None = None,
    category: str = '자동',
    item_no: int = 0,
    product_query: str = '',
) -> dict[str, Any]:
    """Parse any shopping mall size chart (pasted text, Ctrl+V image, or 29CM item_no) into clean `{ size, measurements }[]`."""
    raw_rows: list[dict[str, Any]] = []
    source = 'text'

    if size_chart_image is not None:
        img_res = extract_size_chart_from_image(ImageOps.exif_transpose(size_chart_image).convert('RGB'))
        if isinstance(img_res, dict) and img_res.get('rows'):
            raw_rows = list(img_res['rows'])
            source = 'image-ocr'

    if not raw_rows and size_chart_text.strip():
        txt_res = parse_size_chart_text(size_chart_text)
        if isinstance(txt_res, dict) and txt_res.get('rows'):
            raw_rows = list(txt_res['rows'])
            source = 'text'

    if not raw_rows and item_no and int(item_no) > 0:
        detail = fetch_29cm_product_detail(int(item_no))
        if detail and detail.get('size_text'):
            txt_res = parse_size_chart_text(str(detail['size_text']))
            if isinstance(txt_res, dict) and txt_res.get('rows'):
                raw_rows = list(txt_res['rows'])
                source = '29cm-detail'

    if not raw_rows and product_query.strip():
        try:
            deals = fetch_live_shopping_deals(product_query.strip(), mall='29CM', limit=2, timeout=4.0, enrich_colors=False)
            for d in deals:
                ino = int(d.get('item_no') or 0)
                if ino > 0:
                    detail = fetch_29cm_product_detail(ino)
                    if detail and detail.get('size_text'):
                        txt_res = parse_size_chart_text(str(detail['size_text']))
                        if isinstance(txt_res, dict) and txt_res.get('rows'):
                            raw_rows = list(txt_res['rows'])
                            source = '29cm-auto'
                            break
        except Exception:
            pass

    clean_rows = _rows_to_size_chart(raw_rows)
    return {
        'ok': True,
        'source': source,
        'sizes': clean_rows,
        'count': len(clean_rows),
    }


def fetch_proxied_garment_image(
    url: str,
    cutout: bool = True,
    detector: Any = None,
    target_category: str = '',
) -> tuple[bytes, str]:
    """Fetch remote https:// product image in memory (CORS-safe for WebGL 3D UV projection, garment-only cutout)."""
    parsed = urllib.parse.urlparse((url or '').strip())
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        raise ValueError('유효한 이미지 URL이 필요합니다.')
    # Block localhost / private SSRF targets
    host = (parsed.hostname or '').lower()
    if host in ('localhost', '127.0.0.1', '0.0.0.0', '::1') or host.startswith(('10.', '192.168.', '169.254.')):
        raise ValueError('허용되지 않는 이미지 주소입니다.')

    req = urllib.request.Request(
        url,
        headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'image/avif,image/webp,image/png,image/jpeg,*/*;q=0.8',
        },
    )
    with urllib.request.urlopen(req, timeout=6.0) as resp:
        raw = resp.read(6_000_000)

    img = Image.open(io.BytesIO(raw))
    if cutout:
        # 1. Strongly prefer YOLO26n-seg garment-only mask so human models (face/head/neck/hands) are NEVER projected!
        yolo_cut = _extract_yolo_garment_cutout(img, detector=detector, target_category=target_category)
        if yolo_cut is not None:
            buf = io.BytesIO()
            yolo_cut.save(buf, format='PNG', optimize=True)
            return buf.getvalue(), 'image/png'

        # 2. Fallback to border flood-matting ONLY if there is no human model face/head in the upper half!
        out_img, _ = remove_clean_background(img, detector=None, target_category=target_category)
        if _has_human_face_in_upper_region(out_img):
            # Refuse to project a human model's face onto the 3D garment — frontend will use clean PBR fabric + color!
            return b'', 'image/png'
        buf = io.BytesIO()
        out_img.save(buf, format='PNG', optimize=True)
        return buf.getvalue(), 'image/png'

    buf = io.BytesIO()
    img.convert('RGB').save(buf, format='JPEG', quality=90)
    return buf.getvalue(), 'image/jpeg'
