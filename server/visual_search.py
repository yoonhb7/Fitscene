"""Zero-cost Visual Lowest-Price Shopping Search for FITSCENE.

Pipeline:
1. Optional YOLO26n-seg segmentation & background removal -> clean garment crop.
2. Gemini Vision tag/label/logo product-code OCR + visual design search queries (2~3).
3. Multi-mall candidate harvesting (Naver Shopping Open API + 29CM live search, 20~30 items)
   passed through the 3-layer accuracy & anti-bait price filter.
4. Two-stage 0-won visual similarity re-ranking:
   - Stage A: Fast local numpy/PIL HSV + spatial color + edge structure cosine similarity.
   - Stage B: Single-call Gemini Vision contact-sheet cross-check against top candidates.
5. Sort visually matching products by lowest final price -> return Top 5.
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
import re
import time
import urllib.request
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from server.attributes import analyze_garment_attributes
from server.style_llm import (
    COLOR_HEX_BY_NAME,
    _extract_model_code,
    _format_deal_reason,
    _parse_user_intent,
    elevenst_configured,
    enrich_deals_color_from_thumbnails,
    fetch_29cm_shopping_deals,
    fetch_elevenst_shopping_deals,
    fetch_kolonmall_shopping_deals,
    fetch_musinsa_shopping_deals,
    fetch_serper_shopping_deals,
    filter_and_rank_deals,
    serper_shopping_configured,
)

VALID_CATEGORIES = {'긴팔', '반팔', '긴바지', '반바지', '치마', '아우터', '신발'}
VALID_PATTERNS = {'무지', '체크', '줄무늬', '도트', '꽃무늬', '그래픽'}


def crop_garment_with_yolo(
    image: Image.Image,
    detector: Any = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Run existing YOLO26n-seg detector to isolate the main garment & remove background."""
    rgb = image.convert('RGB')
    if detector is None:
        return rgb, {'cropped': False, 'category': '', 'confidence': 0.0}
    try:
        detections = detector.predict(rgb, threshold=0.25)
    except Exception:
        return rgb, {'cropped': False, 'category': '', 'confidence': 0.0}

    if not detections:
        return rgb, {'cropped': False, 'category': '', 'confidence': 0.0}

    # Pick dominant garment (area * confidence) — support both FashionDetector top-level keys and nested box keys
    best = max(
        detections,
        key=lambda d: float((d.get('box') or d).get('w', 10))
        * float((d.get('box') or d).get('h', 10))
        * float(d.get('confidence', 0.3)),
    )
    data_url = str(best.get('cutout') or best.get('image') or '')
    if data_url.startswith('data:image/') and ',' in data_url:
        try:
            raw = base64.b64decode(data_url.split(',', 1)[1])
            cutout = Image.open(io.BytesIO(raw)).convert('RGBA')
            alpha = np.asarray(cutout.split()[-1])
            if int((alpha > 30).sum()) >= 64:
                # Composite cleanly onto neutral white studio canvas with 8% padding
                pad = max(8, int(max(cutout.size) * 0.08))
                canvas = Image.new('RGB', (cutout.width + pad * 2, cutout.height + pad * 2), (255, 255, 255))
                canvas.paste(cutout, (pad, pad), cutout)
                return canvas, {
                    'cropped': True,
                    'category': str(best.get('label') or best.get('category') or ''),
                    'confidence': float(best.get('confidence') or 0.0),
                    'box': best.get('box') or {'x': best.get('x', 0), 'y': best.get('y', 0), 'w': best.get('w', 0), 'h': best.get('h', 0)},
                }
        except Exception:
            pass

    # Fallback to bbox crop if cutout alpha was empty
    box = best.get('box') or best
    if box.get('w', 0) > 5 and box.get('h', 0) > 5:
        x1 = max(0, int(rgb.width * float(box['x']) / 100.0))
        y1 = max(0, int(rgb.height * float(box['y']) / 100.0))
        x2 = min(rgb.width, int(rgb.width * (float(box['x']) + float(box['w'])) / 100.0))
        y2 = min(rgb.height, int(rgb.height * (float(box['y']) + float(box['h'])) / 100.0))
        if x2 - x1 >= 32 and y2 - y1 >= 32:
            return rgb.crop((x1, y1, x2, y2)), {
                'cropped': True,
                'category': str(best.get('label') or best.get('category') or ''),
                'confidence': float(best.get('confidence') or 0.0),
                'box': box,
            }
    return rgb, {'cropped': False, 'category': str(best.get('label') or best.get('category') or ''), 'confidence': float(best.get('confidence') or 0.0)}


def _img_to_b64_jpeg(img: Image.Image, max_side: int = 512, quality: int = 84) -> str:
    copy = img.convert('RGB').copy()
    copy.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    copy.save(buf, format='JPEG', quality=quality)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def analyze_garment_photo_for_search(
    original_image: Image.Image,
    cropped_image: Image.Image,
    yolo_info: dict[str, Any],
    hint_text: str = '',
    allow_network: bool = True,
) -> dict[str, Any]:
    """Extract product code/brand OCR + 2~3 precise shopping queries using Gemini Vision (with local fallback)."""
    from server.llm_client import DEFAULT_GEMINI_MODEL, load_dotenv

    attrs = analyze_garment_attributes(cropped_image)
    fallback_cat = yolo_info.get('category') if yolo_info.get('category') in VALID_CATEGORIES else '긴팔'
    fallback_colors = attrs.get('colors') or ['검정']
    fallback_pat = attrs.get('pattern') if attrs.get('pattern') in VALID_PATTERNS else '무지'
    fallback_hex = attrs.get('hex') or COLOR_HEX_BY_NAME.get(fallback_colors[0], '#222428')
    cat_noun = {
        '긴팔': '긴팔 니트 셔츠', '반팔': '반팔 티셔츠', '긴바지': '팬츠 슬랙스',
        '반바지': '반바지 쇼츠', '치마': '스커트', '아우터': '자켓 점퍼', '신발': '스니커즈',
    }.get(fallback_cat, '의류')
    fallback_q = ' '.join(p for p in [hint_text.strip(), fallback_colors[0], '' if fallback_pat == '무지' else fallback_pat, cat_noun] if p).strip()
    fallback_res = {
        'product_code': _extract_model_code(hint_text),
        'brand': '',
        'item_title': f'{fallback_colors[0]} {cat_noun.split()[0]}',
        'category': fallback_cat,
        'colors': fallback_colors[:2],
        'hex': fallback_hex,
        'pattern': fallback_pat,
        'details': f'{fallback_colors[0]} 계열 {fallback_pat} 스타일',
        'search_queries': [fallback_q],
        'engine': 'local-attributes',
    }

    if not allow_network:
        return fallback_res

    load_dotenv()
    gemini_key = os.environ.get('GEMINI_API_KEY', '').strip()
    if not gemini_key:
        return fallback_res

    parts: list[dict[str, Any]] = []
    prompt = (
        '너는 한국 패션 쇼핑몰 최저가 검색 전문가다. 사용자가 올린 옷/신발 사진을 정밀 분석해 JSON으로만 답해라.\n'
        '1) 사진 속 택·라벨·로고·프린트에서 **품번/모델코드(예: DV0833-100, NJ3NP55)**와 **브랜드명**이 읽히면 최우선으로 추출해라. 없으면 빈 문자열로 둬라.\n'
        '2) 품번이 없다면 한국 쇼핑몰(네이버쇼핑·무신사·29CM)에서 똑같은 옷을 찾을 수 있도록 '
        '브랜드(추정 가능 시) + 색상 + 소재 + 네크라인/카라/지퍼/단추/핏 등 핵심 디테일을 조합한 검색어 2~3개를 만들어라.\n'
        '3) 절대로 소품(귀마개/키링 등)이 아닌 실제 사진 속 메인 의류/신발 기준으로 작성해라.\n'
        + (f'사용자 추가 메모: {hint_text.strip()}\n' if hint_text.strip() else '')
        + 'JSON 형식:\n'
        '{\n'
        '  "product_code": "품번 또는 빈 문자열",\n'
        '  "brand": "브랜드명 또는 빈 문자열",\n'
        '  "item_title": "사진 속 옷을 정확히 설명하는 한국어 상품명",\n'
        '  "category": "긴팔|반팔|긴바지|반바지|치마|아우터|신발",\n'
        '  "colors": ["검정|흰색|회색|베이지|파란 계열|빨간 계열|초록 계열|분홍 계열"],\n'
        '  "pattern": "무지|체크|줄무늬|도트|꽃무늬|그래픽",\n'
        '  "details": "넥라인·소재·실루엣·디테일 한 줄 요약",\n'
        '  "search_queries": ["가장 정확한 검색어 1", "조금 넓은 검색어 2", "대안 검색어 3"]\n'
        '}'
    )
    parts.append({'text': prompt})
    parts.append({'inline_data': {'mime_type': 'image/jpeg', 'data': _img_to_b64_jpeg(cropped_image, 512)}})
    if yolo_info.get('cropped'):
        parts.append({'inline_data': {'mime_type': 'image/jpeg', 'data': _img_to_b64_jpeg(original_image, 512)}})

    model = os.environ.get('GEMINI_MODEL', DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}'
    body = {
        'contents': [{'parts': parts}],
        'generationConfig': {
            'temperature': 0.1,
            'maxOutputTokens': 650,
            'responseMimeType': 'application/json',
        },
    }
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=16.0) as resp:
            raw = json.loads(resp.read().decode('utf-8', errors='replace'))
        text = raw['candidates'][0]['content']['parts'][0]['text'].strip()
        text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.I | re.S)
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            return fallback_res

        p_code = str(parsed.get('product_code') or '').strip()
        if not p_code:
            p_code = _extract_model_code(f'{parsed.get("item_title", "")} {hint_text}')
        brand = str(parsed.get('brand') or '').strip()[:40]
        cat = str(parsed.get('category') or '').strip()
        if cat not in VALID_CATEGORIES:
            cat = fallback_cat
        pat = str(parsed.get('pattern') or '').strip()
        if pat not in VALID_PATTERNS:
            pat = fallback_pat
        raw_cols = parsed.get('colors') if isinstance(parsed.get('colors'), list) else fallback_colors
        cols = [c for c in raw_cols if c in COLOR_HEX_BY_NAME][:2] or fallback_colors[:2]
        item_title = str(parsed.get('item_title') or '').strip()[:80] or fallback_res['item_title']
        details = str(parsed.get('details') or '').strip()[:140] or fallback_res['details']

        queries: list[str] = []
        if p_code:
            queries.append(f'{brand} {p_code}'.strip())
            if p_code not in queries:
                queries.append(p_code)
        for q in (parsed.get('search_queries') or []):
            sq = ' '.join(str(q or '').split()).strip()
            if sq and sq not in queries:
                queries.append(sq)
        if not queries:
            queries.append(f'{brand} {item_title}'.strip())

        return {
            'product_code': p_code,
            'brand': brand,
            'item_title': item_title,
            'category': cat,
            'colors': cols,
            'hex': COLOR_HEX_BY_NAME.get(cols[0], fallback_hex),
            'pattern': pat,
            'details': details,
            'search_queries': queries[:3],
            'engine': 'vision-ocr',
        }
    except Exception:
        return fallback_res


def _trim_white_border(img: Image.Image) -> Image.Image:
    rgb = img.convert('RGB')
    arr = np.asarray(rgb)
    # Identify non-background pixels (not nearly pure white)
    mask = (arr[:, :, 0] < 242) | (arr[:, :, 1] < 242) | (arr[:, :, 2] < 242)
    ys, xs = np.where(mask)
    if len(xs) < 40:
        return rgb
    y0, y1 = max(0, int(ys.min()) - 2), min(rgb.height, int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(rgb.width, int(xs.max()) + 3)
    if (x1 - x0) < 12 or (y1 - y0) < 12:
        return rgb
    return rgb.crop((x0, y0, x1, y1))


def compute_visual_feature_vector(img: Image.Image) -> np.ndarray:
    """Fast 0-won visual descriptor: masked HSV histogram + 4x4 spatial color + 4x4 edge texture."""
    trimmed = _trim_white_border(img)
    small = trimmed.resize((64, 64), Image.Resampling.BILINEAR)
    rgb = np.asarray(small, dtype=np.float32) / 255.0
    hsv = np.asarray(small.convert('HSV'), dtype=np.float32)

    # Foreground mask (ignore pure white studio background)
    fg = ~((rgb[:, :, 0] > 0.94) & (rgb[:, :, 1] > 0.94) & (rgb[:, :, 2] > 0.94))
    if int(fg.sum()) < 24:
        fg = np.ones((64, 64), dtype=bool)

    h_hist, _ = np.histogram(hsv[:, :, 0][fg], bins=24, range=(0, 256))
    s_hist, _ = np.histogram(hsv[:, :, 1][fg], bins=8, range=(0, 256))
    v_hist, _ = np.histogram(hsv[:, :, 2][fg], bins=8, range=(0, 256))
    fg_count = float(max(1, int(fg.sum())))
    hist_vec = np.concatenate([
        (h_hist / fg_count) * 1.4,
        (s_hist / fg_count) * 1.0,
        (v_hist / fg_count) * 1.2,
    ])

    # 4x4 spatial RGB average (48 dims)
    grid_rgb = rgb.reshape(4, 16, 4, 16, 3).mean(axis=(1, 3)).reshape(-1) * 0.9

    # 4x4 spatial gradient magnitude (16 dims — captures stripes/checks/knit texture)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1, append=gray[:, -1:]))
    gy = np.abs(np.diff(gray, axis=0, append=gray[-1:, :]))
    grad = np.sqrt(gx * gx + gy * gy)
    grid_edge = grad.reshape(4, 16, 4, 16).mean(axis=(1, 3)).reshape(-1) * 1.8

    vec = np.concatenate([hist_vec, grid_rgb, grid_edge]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def visual_cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    return float(max(0.0, min(1.0, float(np.dot(vec_a, vec_b)))))


def _download_thumb(url: str, timeout: float = 2.6) -> Image.Image | None:
    if not url or not url.startswith(('http://', 'https://')):
        return None
    try:
        req = urllib.request.Request(
            url,
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(2_500_000)
        img = Image.open(io.BytesIO(raw))
        img.load()
        return img.convert('RGB')
    except Exception:
        return None


def _build_contact_sheet(images: list[Image.Image], cols: int = 4, cell: int = 160) -> Image.Image:
    n = len(images)
    rows = max(1, (n + cols - 1) // cols)
    sheet = Image.new('RGB', (cols * cell, rows * cell), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for idx, im in enumerate(images):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell, r * cell
        thumb = im.copy()
        thumb.thumbnail((cell - 8, cell - 8), Image.Resampling.BILINEAR)
        px = x0 + (cell - thumb.width) // 2
        py = y0 + (cell - thumb.height) // 2
        sheet.paste(thumb, (px, py))
        draw.rectangle([x0 + 4, y0 + 4, x0 + 36, y0 + 24], fill=(17, 17, 17))
        draw.text((x0 + 10, y0 + 8), f'#{idx + 1}', fill=(255, 255, 255))
    return sheet


def _gemini_rerank_contact_sheet(
    query_crop: Image.Image,
    candidates_with_thumbs: list[tuple[int, dict[str, Any], Image.Image]],
) -> dict[int, tuple[float, str]]:
    """Single-call Gemini Vision visual cross-check: compares user photo vs numbered candidate grid."""
    from server.llm_client import DEFAULT_GEMINI_MODEL, load_dotenv

    load_dotenv()
    gemini_key = os.environ.get('GEMINI_API_KEY', '').strip()
    if not gemini_key or not candidates_with_thumbs:
        return {}

    sheet = _build_contact_sheet([im for _, _, im in candidates_with_thumbs])
    prompt = (
        '첫 번째 이미지는 사용자가 찾고 싶은 옷 사진이고, 두 번째 이미지는 #1부터 #'
        f'{len(candidates_with_thumbs)}까지 번호가 붙은 쇼핑몰 후보 상품 사진 모음이다.\n'
        '첫 번째 옷과 색상·실루엣·카라/넥라인·소재·디테일이 가장 똑같거나 유사한 번호를 최대 8개 골라 '
        '유사도 점수(0~100)와 짧은 한국어 일치 이유를 JSON으로만 답해라.\n'
        '완전히 다른 옷(색상·종류·디자인이 다름)은 제외하거나 30점 이하로 줘라.\n'
        'JSON 형식: {"matches": [{"num": 1, "score": 92, "reason": "동일한 블랙 집업 칼라와 소매 라인"}]}'
    )
    model = os.environ.get('GEMINI_MODEL', DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}'
    body = {
        'contents': [{
            'parts': [
                {'text': prompt},
                {'inline_data': {'mime_type': 'image/jpeg', 'data': _img_to_b64_jpeg(query_crop, 384)}},
                {'inline_data': {'mime_type': 'image/jpeg', 'data': _img_to_b64_jpeg(sheet, 768, quality=80)}},
            ],
        }],
        'generationConfig': {
            'temperature': 0.1,
            'maxOutputTokens': 550,
            'responseMimeType': 'application/json',
        },
    }
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=16.0) as resp:
            raw = json.loads(resp.read().decode('utf-8', errors='replace'))
        text = raw['candidates'][0]['content']['parts'][0]['text'].strip()
        text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.I | re.S)
        parsed = json.loads(text)
        out: dict[int, tuple[float, str]] = {}
        for m in (parsed.get('matches') or []):
            if not isinstance(m, dict):
                continue
            num = int(m.get('num') or 0)
            if 1 <= num <= len(candidates_with_thumbs):
                orig_idx = candidates_with_thumbs[num - 1][0]
                sc = max(0.0, min(100.0, float(m.get('score') or 0))) / 100.0
                reason = str(m.get('reason') or '').strip()[:100]
                out[orig_idx] = (sc, reason)
        return out
    except Exception:
        return {}


def visual_shopping_search(
    image: Image.Image,
    detector: Any = None,
    hint_text: str = '',
    allow_network: bool = True,
) -> dict[str, Any]:
    """End-to-end 0-won photo-to-lowest-price visual shopping search."""
    started = time.perf_counter()
    cropped, yolo_info = crop_garment_with_yolo(image, detector=detector)
    scan = analyze_garment_photo_for_search(
        original_image=image,
        cropped_image=cropped,
        yolo_info=yolo_info,
        hint_text=hint_text,
        allow_network=allow_network,
    )

    # Preview data URL of the isolated garment crop (tiny JPEG)
    preview_b64 = _img_to_b64_jpeg(cropped, max_side=280, quality=80)
    crop_preview = f'data:image/jpeg;base64,{preview_b64}'

    queries = scan['search_queries']
    primary_query = queries[0] if queries else scan['item_title']
    parsed_intent = _parse_user_intent(
        f'{scan["brand"]} {scan["product_code"]} {primary_query}'.strip(),
        explicit_mall=scan['brand'],
        explicit_category=scan['category'],
    )

    # Harvest 25~40 multi-mall candidates across queries (무신사·29CM·코오롱몰 + optional Serper/11st)
    raw_pool: list[dict[str, Any]] = []
    if allow_network:
        serper_on = serper_shopping_configured()
        elevenst_on = elevenst_configured()
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = []
            for sq in queries[:2]:
                futs.append(pool.submit(fetch_musinsa_shopping_deals, sq, parsed_intent, scan['brand'], 16, 4.8))
                futs.append(pool.submit(fetch_29cm_shopping_deals, sq, parsed_intent, scan['brand'], 15, 4.8))
                futs.append(pool.submit(fetch_kolonmall_shopping_deals, sq, parsed_intent, scan['brand'], 12, 4.8))
                if serper_on:
                    futs.append(pool.submit(fetch_serper_shopping_deals, sq, parsed_intent, scan['brand'], 18, 4.8))
                if elevenst_on:
                    futs.append(pool.submit(fetch_elevenst_shopping_deals, sq, parsed_intent, scan['brand'], 12, 4.5))
            for fut in futs:
                try:
                    raw_pool.extend(fut.result(timeout=6.0))
                except Exception:
                    pass

    candidates = filter_and_rank_deals(raw_pool, primary_query, parsed_intent, limit=24)
    if allow_network and candidates:
        enrich_deals_color_from_thumbnails(candidates, max_items=min(8, len(candidates)))
    for c in candidates:
        c.pop('_color_explicit', None)

    # Visual similarity re-ranking (Stage A local cosine + Stage B Gemini contact-sheet check)
    query_vec = compute_visual_feature_vector(cropped)
    thumbs: dict[int, Image.Image] = {}
    if allow_network and candidates:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = {
                idx: pool.submit(_download_thumb, str(c.get('image_url') or ''), 2.6)
                for idx, c in enumerate(candidates[:18])
                if c.get('image_url')
            }
            for idx, fut in futs.items():
                try:
                    im = fut.result(timeout=3.0)
                    if im is not None:
                        thumbs[idx] = im
                except Exception:
                    pass

    local_scores: dict[int, float] = {}
    for idx, im in thumbs.items():
        local_scores[idx] = visual_cosine_similarity(query_vec, compute_visual_feature_vector(im))

    # Pick top 12 by Stage A visual score for Stage B Gemini contact-sheet cross-check
    ranked_for_vision = sorted(
        [(idx, candidates[idx], thumbs[idx]) for idx in thumbs],
        key=lambda x: local_scores.get(x[0], 0.0),
        reverse=True,
    )[:12]
    vision_scores = _gemini_rerank_contact_sheet(cropped, ranked_for_vision) if allow_network and ranked_for_vision else {}

    scored_candidates: list[dict[str, Any]] = []
    for idx, c in enumerate(candidates):
        item = dict(c)
        loc_s = local_scores.get(idx, 0.45)
        if idx in vision_scores:
            vis_s, v_reason = vision_scores[idx]
            combined_vis = vis_s * 0.72 + loc_s * 0.28
        else:
            vis_s, v_reason = -1.0, ''
            combined_vis = loc_s * 0.75 if vision_scores else loc_s
        # Exact product code match gets strong visual-identity boost
        if scan.get('product_code') and scan['product_code'].lower() in str(item.get('title') or '').lower():
            combined_vis = max(combined_vis, 0.95)
            v_reason = v_reason or f'품번({scan["product_code"]}) 일치 동일 상품'

        item['_vis'] = round(combined_vis, 3)
        item['visual_match_pct'] = int(round(min(99, max(45, combined_vis * 100))))
        if v_reason:
            item['reason'] = v_reason
        elif not item.get('reason'):
            item['reason'] = _format_deal_reason(item, '사진 일치')
        scored_candidates.append(item)

    # Keep visually closest pool, then sort verified matches by LOWEST price!
    if scored_candidates:
        scored_candidates.sort(key=lambda d: d['_vis'], reverse=True)
        top_vis = scored_candidates[0]['_vis']
        matched_pool = [d for d in scored_candidates if d['_vis'] >= max(0.50, top_vis - 0.18)]
        if len(matched_pool) < 5:
            matched_pool = scored_candidates[:min(8, len(scored_candidates))]
        matched_pool.sort(key=lambda d: (d['sale_price'], -d['_vis'], -d.get('discount_rate', 0)))
        top5 = matched_pool[:5]
        min_price = min(d['sale_price'] for d in top5)
        for rank, d in enumerate(top5, 1):
            d['rank'] = rank
            d['is_lowest_price'] = (d['sale_price'] == min_price)
            d.pop('_vis', None)
    else:
        top5 = []

    lowest = min((d['sale_price'] for d in top5 if d.get('sale_price', 0) > 0), default=0)
    if scan.get('product_code') and top5:
        summary = f'사진에서 품번({scan["product_code"]})을 찾아 동일 상품 최저가 {lowest:,}원부터 정리했어요.'
    elif top5:
        summary = f'올려주신 [{scan["item_title"]}] 사진과 가장 비슷한 상품을 비교해 최저가 {lowest:,}원부터 Top {len(top5)}로 정리했어요.'
    else:
        summary = f'사진을 [{scan["item_title"]}]으로 분석했어요. 브랜드나 키워드를 조금 더해 검색해 보시면 더 정확하게 찾을 수 있어요.'

    return {
        'style_summary': summary,
        'scanned': {
            'item_title': scan['item_title'],
            'brand': scan['brand'],
            'product_code': scan['product_code'],
            'category': scan['category'],
            'colors': scan['colors'],
            'hex': scan['hex'],
            'pattern': scan['pattern'],
            'details': scan['details'],
            'search_queries': scan['search_queries'],
            'crop_preview': crop_preview,
        },
        'candidate_count': len(candidates),
        'top5': top5,
        'inference_ms': round((time.perf_counter() - started) * 1000, 1),
    }
