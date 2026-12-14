"""FITSCENE Size-Chart Translator, Material/Care Analyzer & Similar-Body Review Engine.

Combines real open datasets and live endpoints so users never need a tape measure:
1. ANSUR II Public Anthropometric Survey (6,068 measured adults, 108 body dimensions)
   OLS regression coefficients + SizeKorea 8th Korean proportion calibration + KS K 0050/0051.
2. UCSD Clothing Fit Dataset (275,334 real fit & length reviews from RentTheRunway & ModCloth).
3. Live 29CM public JSON endpoints (10-minute in-memory TTL cache per item):
   - cache.29cm.co.kr/item/detail/{itemNo}/ (material, size chart text, care notice, options, price)
   - review-api.29cm.co.kr/api/v4/reviews (buyer height/weight, purchased option, SIZE survey, quotes)
4. Universal size-chart extraction for ANY shopping mall (screenshot via Gemini Vision or pasted text).
5. Wardrobe duplicate & outfit-versatility analysis against the user's own closet.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_PATH = ROOT / 'models' / 'fit_data' / 'fit_benchmark.json'
PROVENANCE_PATH = ROOT / 'models' / 'fit_data' / 'provenance.json'

_DETAIL_CACHE: dict[int, tuple[float, dict[str, Any]]] = {}
_REVIEW_CACHE: dict[int, tuple[float, dict[str, Any]]] = {}
_CACHE_TTL_SEC = 600.0

FIT_PREF_LABELS = {
    'fitted': '딱 맞는 정핏',
    'regular': '단정한 스탠다드핏',
    'semi_over': '적당히 여유로운 세미오버핏',
    'oversized': '넉넉한 오버핏',
}

SURVEY_SIZE_MAP = {
    1: '작아요',
    2: '정사이즈',
    3: '커요',
}

HEIGHT_CM_RE = re.compile(r'(\d{3})\s*cm', re.I)
WEIGHT_KG_RE = re.compile(r'(\d{2,3})\s*kg', re.I)
PAIR_HW_RE = re.compile(r'(1[4-9]\d)\s*(?:cm)?\s*[/·,\s]\s*([4-9]\d|1[0-3]\d)\s*(?:kg)?', re.I)
CATALOG_ID_RE = re.compile(r'catalog/(\d+)')

METRIC_ALIASES: dict[str, list[str]] = {
    'length': ['총장', '총기장', '전체길이', '기장', 'length', 'total length', '뒤총장', '앞총장'],
    'shoulder': ['어깨너비', '어깨단면', '어깨폭', '어깨', 'shoulder'],
    'chest': ['가슴단면', '가슴너비', '가슴폭', '가슴둘레', '가슴', '품', 'chest', 'bust'],
    'sleeve': ['소매길이', '소매기장', '소매', '화장', 'sleeve'],
    'waist': ['허리단면', '허리너비', '허리둘레', '허리', 'waist'],
    'hip': ['엉덩이단면', '엉덩이둘레', '엉덩이', '힙단면', '힙', 'hip'],
    'rise': ['밑위길이', '밑위', 'rise'],
    'thigh': ['허벅지단면', '허벅지너비', '허벅지', 'thigh'],
    'hem': ['밑단단면', '밑단너비', '밑단', 'hem', 'leg opening'],
}

SIZE_TOKEN_RE = re.compile(
    r'^(?:XXXS|XXS|XS|S|M|L|XL|XXL|2XL|3XL|FREE|F|OS|ONE\s*SIZE|'
    r'[SML]\s*\(\d{2,3}\)|'
    r'(?:0|1|2|3|4)\s*(?:호|사이즈)?|'
    r'(?:24|25|26|27|28|29|30|31|32|33|34|35|36|38|44|55|66|77|85|90|95|100|105|110|115))$',
    re.I,
)

INLINE_SIZE_BLOCK_RE = re.compile(
    r'(?:^|[/,|\n\)]|\s(?=(?:XXXS|XXS|XS|S|M|L|XL|XXL|2XL|3XL|FREE|OS)\b))\s*'
    r'(XXXS|XXS|XS|S|M|L|XL|XXL|2XL|3XL|FREE|OS|2[4-9]|3[0-6]|44|55|66|77|85|90|95|100|105|110|[0-4]호)\s+'
    r'(?=(?:총장|총기장|기장|어깨|가슴|소매|허리|엉덩이|힙|밑위|허벅지|밑단))',
    re.I,
)


@lru_cache(maxsize=1)
def load_fit_benchmark() -> dict[str, Any]:
    if not BENCHMARK_PATH.is_file():
        return {}
    try:
        return json.loads(BENCHMARK_PATH.read_text(encoding='utf-8'))
    except Exception:
        return {}


def get_dataset_info() -> dict[str, Any]:
    bench = load_fit_benchmark()
    prov = {}
    if PROVENANCE_PATH.is_file():
        try:
            prov = json.loads(PROVENANCE_PATH.read_text(encoding='utf-8'))
        except Exception:
            prov = {}
    return {
        'loaded': bool(bench),
        'ansur_subjects': bench.get('ansur_total_subjects', 0),
        'total_records': bench.get('total_records', 0),
        'hw_cohort_count': len(bench.get('hw_cohorts', {})),
        'sources': bench.get('sources', []),
        'papers': prov.get('papers', []),
        'compiled_bytes': prov.get('compiled_bytes', 0),
    }


def _predict_ansur(gender_key: str, metric: str, height_cm: float, weight_kg: float) -> float | None:
    bench = load_fit_benchmark()
    reg = ((bench.get('ansur_regression') or {}).get(gender_key) or {}).get('metrics') or {}
    coef = reg.get(metric)
    if not coef:
        return None
    return float(coef['b0']) + float(coef['bh']) * height_cm + float(coef['bw']) * weight_kg


def _ks_standard_code(gender: str, chest_circ_cm: float, waist_circ_cm: float) -> tuple[str, int]:
    """Compute KS K 0050 (male) / KS K 0051 (female) standard size code & waist inches."""
    waist_in = max(23, min(42, round(waist_circ_cm / 2.54)))
    if gender == 'female':
        if chest_circ_cm < 83:
            ks = '여성 44 (XS~S · 가슴 약 82cm)'
        elif chest_circ_cm < 87:
            ks = '여성 55 (S~M · 가슴 약 85cm)'
        elif chest_circ_cm < 92:
            ks = '여성 66 (M~L · 가슴 약 88~90cm)'
        elif chest_circ_cm < 97:
            ks = '여성 77 (L · 가슴 약 94cm)'
        else:
            ks = '여성 88 (XL · 가슴 97cm+)'
        return ks, waist_in
    # KS K 0050 Male: 90 / 95 / 100 / 105 / 110 directly maps to body chest circumference
    step = int(round(chest_circ_cm / 5.0) * 5)
    step = max(85, min(115, step))
    letter = {85: 'XS', 90: 'S', 95: 'M', 100: 'L', 105: 'XL', 110: '2XL', 115: '3XL'}.get(step, 'L')
    return f'남성 {step}호 ({letter} · KS K 0050)', waist_in


def estimate_korean_body_baseline(profile: dict[str, Any]) -> dict[str, Any]:
    """Estimate body garment baselines using ANSUR II OLS regression + SizeKorea 8th calibration."""
    gender = str(profile.get('gender') or 'male').lower()
    if gender not in ('male', 'female', 'unisex'):
        gender = 'male'
    reg_gender = 'female' if gender == 'female' else 'male'

    height = float(profile.get('height_cm') or profile.get('height') or (174 if reg_gender == 'male' else 162))
    height = max(140.0, min(205.0, height))
    default_weight = round(((height / 100.0) ** 2) * (22.5 if reg_gender == 'male' else 20.5), 1)
    weight = float(profile.get('weight_kg') or profile.get('weight') or default_weight)
    weight = max(35.0, min(145.0, weight))

    shoulder_type = str(profile.get('shoulder_type') or 'normal').lower()
    lower_body = str(profile.get('lower_body') or 'normal').lower()
    fit_pref = str(profile.get('fit_pref') or 'semi_over').lower()
    if fit_pref not in FIT_PREF_LABELS:
        fit_pref = 'semi_over'

    bmi = weight / ((height / 100.0) ** 2)
    sh_adj = {'narrow': -1.8, 'normal': 0.0, 'broad': 2.2}.get(shoulder_type, 0.0)
    lb_adj = {'slim': -1.4, 'normal': 0.0, 'athletic': 1.8}.get(lower_body, 0.0)

    # ANSUR II OLS predictions (6,068 subjects) calibrated for Korean clothing garment seam baselines
    biac = _predict_ansur(reg_gender, 'biacromial_cm', height, weight)
    bidelt = _predict_ansur(reg_gender, 'bideltoid_cm', height, weight)
    chest_c = _predict_ansur(reg_gender, 'chest_circ_cm', height, weight)
    waist_c = _predict_ansur(reg_gender, 'waist_circ_cm', height, weight)
    hip_c = _predict_ansur(reg_gender, 'hip_circ_cm', height, weight)
    thigh_c = _predict_ansur(reg_gender, 'thigh_circ_cm', height, weight)
    sleeve_c = _predict_ansur(reg_gender, 'sleeve_cm', height, weight)
    top_hip_c = _predict_ansur(reg_gender, 'top_hip_len_cm', height, weight)
    waist_h = _predict_ansur(reg_gender, 'waist_height_cm', height, weight)
    rise_c = _predict_ansur(reg_gender, 'rise_cm', height, weight)

    used_ansur = biac is not None and chest_c is not None and waist_c is not None
    if used_ansur:
        # Garment shoulder seam sits ~35% between biacromial (bone) and bideltoid (outer deltoid)
        est_shoulder = round((biac * 0.65 + (bidelt or (biac + 8.0)) * 0.35) + sh_adj, 1)
        est_chest_half = round((chest_c / 2.0), 1)
        # SizeKorea 8th Korean leg ratio adjustment (slightly higher waist-to-ankle ratio)
        est_top_hip_len = round((top_hip_c or (height * 0.39)) + (1.2 if reg_gender == 'male' else 0.6), 1)
        est_sleeve = round((sleeve_c or (height * 0.35)) + 1.5, 1)
        est_waist_half = round((waist_c / 2.0) + lb_adj * 0.35, 1)
        est_hip_half = round(((hip_c or 95.0) / 2.0) + lb_adj * 0.5, 1)
        est_thigh_half = round(((thigh_c or 56.0) / 2.0) + lb_adj * 0.6, 1)
        est_pants_len = round((waist_h or (height * 0.595)) * 0.968, 1)  # waist to ankle bone
        est_rise = round((rise_c or 28.5) + 4.5, 1)  # garment front rise curve
    else:
        # Clean fallback if benchmark JSON isn't present
        if reg_gender == 'female':
            chest_c = 85.0 + (bmi - 20.5) * 2.3 + (height - 160.0) * 0.2
            waist_c = 66.5 + (bmi - 20.5) * 2.3
            est_shoulder = round(37.5 + (height - 160.0) * 0.14 + (bmi - 20.5) * 0.45 + sh_adj, 1)
            est_chest_half = round(chest_c / 2.0, 1)
            est_top_hip_len = round(height * 0.372, 1)
            est_sleeve = round(height * 0.348, 1)
            est_waist_half = round(waist_c / 2.0 + lb_adj * 0.4, 1)
            est_hip_half = round(45.5 + (bmi - 20.5) * 1.05 + lb_adj * 0.6, 1)
            est_thigh_half = round(26.5 + (bmi - 20.5) * 0.85 + lb_adj * 0.7, 1)
            est_pants_len = round(height * 0.595, 1)
            est_rise = round(27.0 + (height - 160.0) * 0.12, 1)
        else:
            chest_c = 95.5 + (bmi - 22.8) * 2.5 + (height - 173.5) * 0.24
            waist_c = 79.5 + (bmi - 22.8) * 2.7
            est_shoulder = round(44.2 + (height - 173.5) * 0.16 + (bmi - 22.8) * 0.55 + sh_adj, 1)
            est_chest_half = round(chest_c / 2.0, 1)
            est_top_hip_len = round(height * 0.398, 1)
            est_sleeve = round(height * 0.352, 1)
            est_waist_half = round(waist_c / 2.0 + lb_adj * 0.5, 1)
            est_hip_half = round(48.8 + (bmi - 22.8) * 1.05 + lb_adj * 0.6, 1)
            est_thigh_half = round(29.5 + (bmi - 22.8) * 0.90 + lb_adj * 0.8, 1)
            est_pants_len = round(height * 0.588, 1)
            est_rise = round(29.5 + (height - 173.5) * 0.12, 1)

    ks_code, waist_in = _ks_standard_code(reg_gender, est_chest_half * 2.0, est_waist_half * 2.0)

    return {
        'gender': gender,
        'height_cm': round(height, 1),
        'weight_kg': round(weight, 1),
        'bmi': round(bmi, 1),
        'shoulder_type': shoulder_type,
        'lower_body': lower_body,
        'fit_pref': fit_pref,
        'fit_pref_label': FIT_PREF_LABELS[fit_pref],
        'reference_garment': str(profile.get('reference_garment') or '').strip()[:80],
        'model_source': 'ANSUR II (6,068명 실측 회귀) + SizeKorea 8차 보정' if used_ansur else 'SizeKorea 8차 한국인 비례식',
        'ks_standard_size': ks_code,
        'est_shoulder_cm': est_shoulder,
        'est_chest_half_cm': est_chest_half,
        'est_top_hip_length_cm': est_top_hip_len,
        'est_sleeve_cm': est_sleeve,
        'est_waist_half_cm': est_waist_half,
        'est_hip_half_cm': est_hip_half,
        'est_thigh_half_cm': est_thigh_half,
        'est_pants_length_cm': est_pants_len,
        'est_rise_cm': est_rise,
        'est_waist_inch': waist_in,
    }


def classify_material_and_care(material_text: str = '', care_text: str = '', category: str = '') -> dict[str, Any]:
    """Turn raw fabric composition & care notice into buyer-friendly care difficulty badges."""
    mat = ' '.join(str(material_text or '').split()).strip()
    care = ' '.join(str(care_text or '').split()).strip()
    low = f'{mat} {care}'.lower()

    if not mat and not care:
        return {'available': False}

    # Care difficulty level
    if any(k in low for k in ('드라이클리닝', '드라이 클리닝', '드라이크리닝', '드라이 크리닝', '드라이권장', '드라이 권장', 'dry clean', '캐시미어', 'cashmere', '가죽', '스웨이드', 'leather', 'suede', '실크', 'silk', '울 100', 'wool 100', '모 100')):
        care_level = '드라이클리닝 필수'
        care_tone = 'caution'
    elif any(k in low for k in ('울', 'wool', '모 ', '니트', '알파카', '모헤어', '손세탁', '울코스', '레이온', 'rayon', '텐셀', '리넨', '린넨', 'linen')):
        care_level = '손세탁·울코스 권장'
        care_tone = 'moderate'
    else:
        care_level = '물세탁 가능 (관리 쉬움)'
        care_tone = 'easy'

    tags: list[str] = []
    if any(k in low for k in ('울', 'wool', '아크릴', 'acrylic', '캐시미어', '니트', '부클', '알파카', '모 ')):
        tags.append('보풀 주의')
    if any(k in low for k in ('기계건조금지', '건조기 금지', '건조기금지', '자연건조', '뉘어서', '그늘건조', '레이온', '울', '면 100', 'cotton 100')):
        tags.append('건조기 비추천')
    if any(k in low for k in ('단독세탁', '이염', '데님', 'denim', '인디고', '블랙', '다크')):
        tags.append('이염·단독세탁 주의')
    if any(k in low for k in ('폴리에스터', 'polyester', '나일론', 'nylon')):
        tags.append('구김 적음')
    if any(k in low for k in ('스판', '폴리우레탄', 'spandex', 'elastane', 'polyurethane', '라이크라')):
        tags.append('신축성 있음')
    if any(k in low for k in ('레이온', 'rayon', '린넨', '리넨', 'linen', '면 100')):
        tags.append('수축·구김 체크')

    # Season / temperature suitability hint
    if any(k in low for k in ('캐시미어', '울', 'wool', '모 ', '기모', '플리스', '패딩', '다운', '덕다운', '구스')):
        season = '가을~겨울 (영하~14°C 추천)'
    elif any(k in low for k in ('린넨', '리넨', 'linen', '시어서커', '메쉬', '쿨')):
        season = '늦봄~여름 (20°C 이상 추천)'
    elif category == '아우터':
        season = '봄·가을·초겨울 (8~19°C 활용)'
    else:
        season = '봄·가을·사계절 이너 (10~23°C 활용)'

    return {
        'available': True,
        'material': mat or '상세페이지 참고',
        'care_notice': care[:220],
        'care_level': care_level,
        'care_tone': care_tone,
        'tags': tags[:4],
        'season_hint': season,
    }


def fetch_29cm_product_detail(item_no: int, timeout: float = 5.0) -> dict[str, Any]:
    """Fetch structured JSON detail (material, size text, care notice, stock, price) from 29CM cache."""
    if not item_no:
        return {'available': False}
    now = time.time()
    cached = _DETAIL_CACHE.get(item_no)
    if cached and now - cached[0] < _CACHE_TTL_SEC:
        return cached[1]

    url = f'https://cache.29cm.co.kr/item/detail/{item_no}/'
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Accept': 'application/json',
        'Referer': f'https://product.29cm.co.kr/catalog/{item_no}',
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode('utf-8', errors='replace'))
    except Exception:
        return {'available': False}

    material_text = ''
    size_text = ''
    care_text = ''
    for entry in (data.get('item_details_list') or []):
        if not isinstance(entry, dict):
            continue
        code = int(entry.get('item_details_code') or 0)
        title = str(entry.get('item_details_titles') or '')
        val = str(entry.get('item_details_value') or '').strip()
        if not val or any(skip in val.replace(' ', '') for skip in ('상세페이지참조', '상세페이지참고', '상세참조')):
            continue
        if code == 101101 or '소재' in title:
            material_text = val
        elif code == 101103 or '치수' in title or '사이즈' in title:
            size_text = val
        elif code == 101106 or '세탁' in title:
            care_text = val

    brand_info = data.get('front_brand') if isinstance(data.get('front_brand'), dict) else {}
    brand_name = str(brand_info.get('brand_name_kor') or brand_info.get('brand_name_eng') or '').strip()
    item_name = str(data.get('item_name') or '').strip()
    sale_v2 = data.get('sale_info_v2') if isinstance(data.get('sale_info_v2'), dict) else {}

    options: list[dict[str, Any]] = []
    for opt in (data.get('flat_options') or [])[:12]:
        if not isinstance(opt, dict):
            continue
        raw_name = str(opt.get('option_name') or '').strip()
        short_opt = raw_name.split(']')[-1].strip() if ']' in raw_name else raw_name
        options.append({
            'name': short_opt or raw_name,
            'in_stock': int(opt.get('option_stock_status') or 1) == 1,
        })

    model_sizes = []
    for ms in (data.get('item_model_sizes') or [])[:3]:
        if isinstance(ms, dict):
            model_sizes.append(ms)

    detail = {
        'available': True,
        'item_no': item_no,
        'brand': brand_name,
        'title': f'{brand_name} {item_name}'.strip() if brand_name and brand_name.lower() not in item_name.lower() else item_name,
        'product_url': f'https://product.29cm.co.kr/catalog/{item_no}',
        'material_text': material_text,
        'size_text': size_text,
        'care_text': care_text,
        'delivery_info': str(data.get('delivery_info') or '').strip(),
        'normal_price': int(sale_v2.get('consumer_price') or 0),
        'sale_price': int(sale_v2.get('total_sell_price') or sale_v2.get('sell_price') or 0),
        'discount_rate': int(sale_v2.get('total_sale_rate') or sale_v2.get('sale_rate') or 0),
        'coupon_rate': int(sale_v2.get('coupon_sale_rate') or 0),
        'options': options,
        'model_sizes': model_sizes,
    }
    _DETAIL_CACHE[item_no] = (now, detail)
    return detail


def query_open_fit_benchmark(
    height_cm: float,
    weight_kg: float,
    category: str = '상의',
) -> dict[str, Any]:
    """Look up empirical fit & length distributions from the UCSD 275k benchmark."""
    bench = load_fit_benchmark()
    if not bench:
        return {'available': False}

    hb = f'{int(height_cm // 5) * 5}-{int(height_cm // 5) * 5 + 4}'
    wb = f'{int(weight_kg // 5) * 5}-{int(weight_kg // 5) * 5 + 4}'
    norm_cat = category if category in ('상의', '아우터', '하의', '원피스·치마') else '상의'

    hw = bench.get('hw_cohorts', {})
    hc = bench.get('height_cohorts', {})
    cohort = hw.get(f'{norm_cat}|{hb}|{wb}')
    cohort_label = f'키 {hb}cm · 몸무게 {wb}kg ({norm_cat})'
    if not cohort:
        cohort = hw.get(f'전체|{hb}|{wb}')
        cohort_label = f'키 {hb}cm · 몸무게 {wb}kg (전체 의류)'
    if not cohort:
        best_dist = 1e9
        best_key = ''
        for k, v in hw.items():
            if not k.startswith('전체|'):
                continue
            parts = k.split('|')
            try:
                kh = int(parts[1].split('-')[0]) + 2
                kw = int(parts[2].split('-')[0]) + 2
            except Exception:
                continue
            dist = abs(kh - height_cm) * 1.4 + abs(kw - weight_kg)
            if dist < best_dist:
                best_dist = dist
                best_key = k
                cohort = v
        if best_key:
            p = best_key.split('|')
            cohort_label = f'유사 체형대 키 {p[1]}cm · {p[2]}kg (UCSD 표본)'
    if not cohort:
        cohort = hc.get(f'전체|{hb}') or bench.get('category_fit', {}).get(norm_cat) or {'n': 0, 'small': 0, 'fit': 0, 'large': 0}
        cohort_label = f'키 {hb}cm 구간'

    n = max(1, int(cohort.get('n', 0)))
    small_pct = round(cohort.get('small', 0) * 100 / n)
    fit_pct = round(cohort.get('fit', 0) * 100 / n)
    large_pct = max(0, 100 - small_pct - fit_pct)

    len_stats = bench.get('length_by_height', {}).get(hb)
    length_summary = None
    if len_stats and len_stats.get('n', 0) >= 10:
        ln = len_stats['n']
        length_summary = {
            'n': ln,
            'short_pct': round(len_stats.get('short', 0) * 100 / ln),
            'just_right_pct': round(len_stats.get('just_right', 0) * 100 / ln),
            'long_pct': round(len_stats.get('long', 0) * 100 / ln),
        }

    return {
        'available': True,
        'dataset_name': 'UCSD Clothing Fit Dataset (RentTheRunway + ModCloth, 275,334건)',
        'ansur_subjects': int(bench.get('ansur_total_subjects') or 0),
        'cohort_label': cohort_label,
        'sample_n': int(cohort.get('n', 0)),
        'small_pct': small_pct,
        'fit_pct': fit_pct,
        'large_pct': large_pct,
        'length_feedback': length_summary,
    }


def _match_metric_key(token: str) -> str | None:
    clean = re.sub(r'\(.*?\)|\[.*?\]|\s+', '', token).lower()
    if not clean:
        return None
    for key, aliases in METRIC_ALIASES.items():
        for a in aliases:
            a_clean = a.replace(' ', '').lower()
            if clean == a_clean or (len(a_clean) >= 2 and a_clean in clean):
                return key
    return None


def _normalize_row_metrics(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize circumference vs half-width (e.g., chest 118cm -> half 59cm; waist 80cm -> half 40cm)."""
    out: dict[str, Any] = {'size': str(row.get('size') or '').strip().upper() or 'FREE'}
    for k in ('length', 'shoulder', 'chest', 'sleeve', 'waist', 'hip', 'rise', 'thigh', 'hem'):
        v = row.get(k)
        if v is None or v == '':
            continue
        try:
            num = float(str(v).replace('cm', '').strip())
        except Exception:
            continue
        if num <= 0 or num > 220:
            continue
        if k == 'chest' and num >= 82:
            num = round(num / 2.0, 1)
        elif k == 'waist' and num >= 58:
            num = round(num / 2.0, 1)
        elif k == 'hip' and num >= 78:
            num = round(num / 2.0, 1)
        elif k == 'thigh' and num >= 46:
            num = round(num / 2.0, 1)
        out[k] = round(num, 1)
    return out


def _parse_inline_size_blocks(text: str) -> list[dict[str, Any]]:
    """Parse 29CM inline size format: 'S 총장 104.2 허리 33.7 ... M 총장 105.5 허리 35 ...'."""
    matches = list(INLINE_SIZE_BLOCK_RE.finditer(text))
    if not matches:
        return []
    rows: list[dict[str, Any]] = []
    pair_re = re.compile(
        r'(총장|총기장|기장|어깨너비|어깨단면|어깨|가슴단면|가슴너비|가슴둘레|가슴|소매길이|소매|허리단면|허리둘레|허리|엉덩이단면|엉덩이|힙|밑위|허벅지단면|허벅지|밑단단면|밑단)\s*[:：]?\s*(\d+(?:\.\d+)?)',
    )
    for idx, m in enumerate(matches):
        sz = m.group(1).strip().upper()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        chunk = text[start:end]
        rec: dict[str, Any] = {'size': sz}
        for lbl, num_s in pair_re.findall(chunk):
            mk = _match_metric_key(lbl)
            if mk and mk not in rec:
                rec[mk] = float(num_s)
        if len(rec) >= 2:
            rows.append(_normalize_row_metrics(rec))
    return rows


def parse_size_chart_text(text: str) -> dict[str, Any]:
    """Parse pasted text size tables from Musinsa, 29CM, Uniqlo, Zara, or inline 29CM details."""
    raw_text = str(text or '').strip()
    if not raw_text:
        return {'rows': [], 'category': ''}

    # Check inline multi-size blocks first (e.g., 29CM detail 'S 총장 104.2 허리 33.7 ... M 총장 105.5 ...')
    inline_blocks = _parse_inline_size_blocks(raw_text)
    if len(inline_blocks) >= 1 and len(raw_text.splitlines()) <= 2:
        return {
            'rows': inline_blocks,
            'category': infer_garment_category_from_rows(inline_blocks, raw_text),
        }

    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]

    def tokenize(line: str) -> list[str]:
        if '\t' in line:
            parts = [p.strip() for p in line.split('\t') if p.strip()]
        elif '|' in line:
            parts = [p.strip() for p in line.split('|') if p.strip()]
        else:
            parts = [p.strip() for p in re.split(r'\s{2,}', line) if p.strip()]
            if len(parts) <= 1:
                parts = [p.strip() for p in line.split() if p.strip()]
        return parts

    rows_by_size: dict[str, dict[str, Any]] = {}
    ordered_sizes: list[str] = []

    def ensure_size(sz: str) -> dict[str, Any]:
        key = sz.strip().upper()
        if key not in rows_by_size:
            rows_by_size[key] = {'size': key}
            ordered_sizes.append(key)
        return rows_by_size[key]

    header_metrics: list[str | None] | None = None
    header_has_size_col = False
    header_sizes: list[str] | None = None

    for line in lines:
        toks = tokenize(line)
        if len(toks) < 2:
            continue

        matched_metrics = [_match_metric_key(t) for t in toks]
        metric_count = sum(1 for m in matched_metrics if m)
        if metric_count >= 2 and not any(re.fullmatch(r'\d+(?:\.\d+)?', t) for t in toks):
            header_metrics = matched_metrics
            header_has_size_col = matched_metrics[0] is None
            header_sizes = None
            continue

        size_matches = [t for t in toks if SIZE_TOKEN_RE.match(t)]
        if len(size_matches) >= 2 and metric_count == 0 and len(size_matches) >= len(toks) - 1:
            header_sizes = [t.upper() for t in toks if SIZE_TOKEN_RE.match(t)]
            header_metrics = None
            continue

        if header_metrics:
            nums = [float(m.group(1)) for t in toks[1:] for m in [re.match(r'^(\d+(?:\.\d+)?)\s*(?:cm)?$', t, re.I)] if m]
            if nums:
                sz = toks[0]
                if not re.fullmatch(r'\d+(?:\.\d+)?', sz) or SIZE_TOKEN_RE.match(sz):
                    rec = ensure_size(sz)
                    metric_cols = [m for m in (header_metrics[1:] if header_has_size_col else header_metrics) if m]
                    for mkey, val in zip(metric_cols, nums):
                        rec[mkey] = val
                    continue

        if header_sizes:
            mkey = _match_metric_key(toks[0])
            if mkey:
                nums = [float(m.group(1)) for t in toks[1:] for m in [re.match(r'^(\d+(?:\.\d+)?)\s*(?:cm)?$', t, re.I)] if m]
                for sz, val in zip(header_sizes, nums):
                    ensure_size(sz)[mkey] = val
                continue

        # Inline per-line pairs ("L: 총장 72, 어깨 53, 가슴 61, 소매 62")
        line_blocks = _parse_inline_size_blocks(line)
        if line_blocks:
            for b in line_blocks:
                rec = ensure_size(b['size'])
                for k, v in b.items():
                    if k != 'size':
                        rec[k] = v
            continue

        inline_pairs = re.findall(
            r'(총장|총기장|기장|어깨너비|어깨단면|어깨|가슴단면|가슴너비|가슴둘레|가슴|소매길이|소매|허리단면|허리둘레|허리|엉덩이단면|엉덩이|힙|밑위|허벅지단면|허벅지|밑단단면|밑단)\s*[:：]?\s*(\d+(?:\.\d+)?)',
            line,
        )
        if inline_pairs:
            sz_m = re.match(r'^([A-Za-z0-9()]+)\s*[:\-]', line)
            sz_key = sz_m.group(1) if sz_m and SIZE_TOKEN_RE.match(sz_m.group(1)) else 'FREE'
            rec = ensure_size(sz_key)
            for label, val_str in inline_pairs:
                mk = _match_metric_key(label)
                if mk:
                    rec[mk] = float(val_str)

    normalized = [_normalize_row_metrics(rows_by_size[s]) for s in ordered_sizes]
    normalized = [r for r in normalized if len(r) >= 2]
    if not normalized and inline_blocks:
        normalized = inline_blocks
    inferred_cat = infer_garment_category_from_rows(normalized, raw_text)
    return {'rows': normalized, 'category': inferred_cat}


def infer_garment_category_from_rows(rows: list[dict[str, Any]], hint_text: str = '') -> str:
    low = str(hint_text or '').lower()
    if any(k in low for k in ('팬츠', '바지', '슬랙스', '데님', '청바지', '치노', '쇼츠', '트라우저', 'pants', 'denim', 'jean')):
        return '하의'
    if any(k in low for k in ('스커트', '치마', '원피스', 'dress', 'skirt')):
        return '원피스·치마'
    if any(k in low for k in ('코트', '자켓', '재킷', '패딩', '점퍼', '블레이저', '바람막이', '아우터', '가디건', 'coat', 'jacket')):
        return '아우터'
    if any(k in low for k in ('티셔츠', '니트', '셔츠', '맨투맨', '후드', '스웨터', '긴팔', '반팔', 'top', 'knit', 'shirt')):
        return '상의'
    has_bottom_keys = any(any(k in r for k in ('waist', 'rise', 'thigh', 'hem')) for r in rows)
    has_top_keys = any(any(k in r for k in ('shoulder', 'chest', 'sleeve')) for r in rows)
    if has_bottom_keys and not has_top_keys:
        return '하의'
    return '상의'


def extract_size_chart_from_image(image: Image.Image) -> dict[str, Any]:
    """Use Gemini Vision (0원 free tier) to OCR any shopping mall size chart screenshot."""
    from server.llm_client import DEFAULT_GEMINI_MODEL, load_dotenv

    load_dotenv()
    gemini_key = os.environ.get('GEMINI_API_KEY', '').strip()
    if not gemini_key:
        return {'rows': [], 'category': '', 'product_name': '', 'error': 'GEMINI_API_KEY가 설정되지 않았습니다.'}

    img = image.convert('RGB').copy()
    img.thumbnail((1280, 1280))
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode('ascii')

    prompt = (
        '너는 한국/해외 쇼핑몰(무신사, 29CM, 지그재그, 유니클로, 자라 등) 의류 실측 사이즈표 판독기다.\n'
        '이미지 속 사이즈표의 모든 사이즈 행과 cm 수치를 빠짐없이 추출해 반드시 JSON만 반환하라.\n'
        '총장->length, 어깨->shoulder, 가슴->chest, 소매->sleeve, 허리->waist, 엉덩이->hip, 밑위->rise, 허벅지->thigh, 밑단->hem 키를 써라.\n'
        '이미지에 상품명이나 브랜드가 보이면 product_name에 적고, 없으면 빈 문자열로 둬라.\n'
        'JSON 형식:\n'
        '{\n'
        '  "product_name": "상품명 또는 빈 문자열",\n'
        '  "category": "상의|아우터|하의|원피스·치마",\n'
        '  "rows": [\n'
        '    {"size": "M", "length": 70, "shoulder": 50, "chest": 58, "sleeve": 61}\n'
        '  ]\n'
        '}'
    )
    model = os.environ.get('GEMINI_MODEL', DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}'
    body = {
        'contents': [{
            'parts': [
                {'text': prompt},
                {'inline_data': {'mime_type': 'image/jpeg', 'data': b64}},
            ],
        }],
        'generationConfig': {
            'temperature': 0.05,
            'maxOutputTokens': 1000,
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
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            raw = json.loads(resp.read().decode('utf-8', errors='replace'))
        text = raw['candidates'][0]['content']['parts'][0]['text'].strip()
        text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.I | re.S)
        parsed = json.loads(text)
        rows = [_normalize_row_metrics(r) for r in (parsed.get('rows') or []) if isinstance(r, dict)]
        rows = [r for r in rows if len(r) >= 2]
        cat = str(parsed.get('category') or '').strip()
        if cat not in ('상의', '아우터', '하의', '원피스·치마'):
            cat = infer_garment_category_from_rows(rows, str(parsed.get('product_name') or ''))
        return {
            'rows': rows,
            'category': cat,
            'product_name': str(parsed.get('product_name') or '').strip()[:100],
            'engine': f'Gemini Vision ({model})',
        }
    except Exception as exc:
        return {'rows': [], 'category': '', 'product_name': '', 'error': str(exc)}


def evaluate_size_rows_for_body(
    rows: list[dict[str, Any]],
    baseline: dict[str, Any],
    category: str,
) -> dict[str, Any]:
    """Translate every cm measurement into intuitive body-zone Korean descriptions & pick best size."""
    if not rows:
        return {'recommended_size': '', 'evaluated_rows': []}

    fit_pref = baseline['fit_pref']
    is_bottom = category == '하의'
    is_outer = category == '아우터'

    target_chest_ease = {
        'fitted': 4.5,
        'regular': 7.5,
        'semi_over': 11.5,
        'oversized': 16.0,
    }[fit_pref] + (3.5 if is_outer else 0.0)

    target_waist_ease = {
        'fitted': 0.5,
        'regular': 1.5,
        'semi_over': 2.5,
        'oversized': 3.5,
    }[fit_pref]

    evaluated: list[dict[str, Any]] = []
    for row in rows:
        notes: list[dict[str, str]] = []
        fit_scores: list[float] = []
        penalty = 0.0

        if not is_bottom:
            if 'shoulder' in row:
                sh = float(row['shoulder'])
                diff = round(sh - baseline['est_shoulder_cm'], 1)
                per_side = round(diff / 2.0, 1)
                if diff < -1.5:
                    feel = f'내 추정 어깨({baseline["est_shoulder_cm"]}cm)보다 좁아 끼일 수 있음'
                    short_tag = '어깨 좁음'
                    zone = 'tight'
                    fit_scores.append(-1.2)
                elif diff <= 2.4:
                    feel = '어깨선에 딱 맞게 떨어지는 단정한 정핏 라인'
                    short_tag = '어깨 정핏'
                    zone = 'regular'
                    fit_scores.append(0.0)
                elif diff <= 7.8:
                    feel = f'내 어깨선보다 양쪽 약 {per_side}cm 내려오는 자연스러운 드롭숄더'
                    short_tag = f'드롭 +{per_side}cm'
                    zone = 'semi_over'
                    fit_scores.append(1.0)
                else:
                    feel = f'어깨선이 양쪽 {per_side}cm 이상 넉넉히 떨어지는 루즈·오버핏'
                    short_tag = f'루즈 +{per_side}cm'
                    zone = 'oversized'
                    fit_scores.append(2.0)
                notes.append({'key': 'shoulder', 'metric': '어깨너비', 'value': f'{sh}cm', 'short': short_tag, 'feel': feel, 'zone': zone})

            if 'chest' in row:
                ch = float(row['chest'])
                ease = round(ch - baseline['est_chest_half_cm'], 1)
                penalty += abs(ease - target_chest_ease) * 1.15
                if ease < 3.0:
                    feel = '몸에 딱 붙는 슬림·타이트한 품 (레이어드 어려움)'
                    short_tag = '품 슬림'
                    zone = 'tight'
                    fit_scores.append(-1.5)
                elif ease < 7.0:
                    feel = '단정하게 떨어지는 스탠다드 품 (얇은 이너 가능)'
                    short_tag = '품 스탠다드'
                    zone = 'regular'
                    fit_scores.append(0.0)
                elif ease < 13.5:
                    feel = '적당히 여유로운 세미오버 품 (티·셔츠 레이어드 편함)'
                    short_tag = '품 세미오버'
                    zone = 'semi_over'
                    fit_scores.append(1.0)
                elif ease < 19.0:
                    feel = '충분히 넉넉한 오버핏 품 (후드·니트 레이어드 여유)'
                    short_tag = '품 오버핏'
                    zone = 'oversized'
                    fit_scores.append(2.0)
                else:
                    feel = '품이 상당히 큰 빅오버핏 (체형에 따라 부해 보일 수 있음)'
                    short_tag = '품 빅오버'
                    zone = 'too_big'
                    fit_scores.append(2.8)
                notes.append({'key': 'chest', 'metric': '가슴단면', 'value': f'{ch}cm', 'short': short_tag, 'feel': feel, 'zone': zone})

            if 'length' in row:
                ln = float(row['length'])
                hip_ref = baseline['est_top_hip_length_cm']
                ldiff = round(ln - hip_ref, 1)
                if is_outer and ln >= hip_ref + 14:
                    feel = '무릎 위~허벅지 중간까지 내려오는 하프·롱 코트 기장'
                    short_tag = '하프·롱 기장'
                    zone = 'semi_over'
                elif ldiff < -7.5:
                    feel = '허리~골반 윗선에서 끝나는 짧은 크롭 기장'
                    short_tag = '크롭 기장'
                    zone = 'tight'
                elif ldiff < -1.5:
                    feel = '골반 선에 딱 떨어지는 깔끔한 기장 (다리 길어 보임)'
                    short_tag = '골반선 기장'
                    zone = 'regular'
                elif ldiff <= 5.5:
                    feel = '골반을 지나 엉덩이 절반쯤 덮는 가장 무난한 데일리 기장'
                    short_tag = '엉덩이 절반'
                    zone = 'semi_over'
                elif ldiff <= 11.5:
                    feel = '엉덩이를 거의 다 덮는 여유로운 기장'
                    short_tag = '엉덩이 덮음'
                    zone = 'oversized'
                else:
                    feel = '엉덩이 아래 허벅지 윗선까지 내려오는 롱 기장'
                    short_tag = '롱 기장'
                    zone = 'too_big'
                notes.append({'key': 'length', 'metric': '총장', 'value': f'{ln}cm', 'short': short_tag, 'feel': feel, 'zone': zone})
                if not is_outer:
                    target_ldiff = {'fitted': -2.0, 'regular': 0.5, 'semi_over': 2.5, 'oversized': 5.5}[fit_pref]
                    penalty += abs(ldiff - target_ldiff) * 0.45

            if 'sleeve' in row:
                sl = float(row['sleeve'])
                if sl >= 42:
                    sdiff = round(sl - baseline['est_sleeve_cm'], 1)
                    if sdiff < -3.0:
                        feel = '손목뼈 위쪽으로 살짝 짧게 떨어질 수 있음'
                        short_tag = '소매 살짝 짧음'
                        zone = 'tight'
                    elif sdiff <= 2.5:
                        feel = '손목에 깔끔하게 맞는 길이'
                        short_tag = '손목 딱 맞음'
                        zone = 'regular'
                    elif sdiff <= 6.5:
                        feel = '손등을 살짝 덮는 여유로운 소매 길이'
                        short_tag = '손등 살짝 덮음'
                        zone = 'semi_over'
                    else:
                        feel = '손등을 꽤 덮어 한 번 접어 입기 좋은 긴 소매'
                        short_tag = '소매 긴 편'
                        zone = 'oversized'
                else:
                    feel = '팔꿈치 위~중간에 떨어지는 반팔 소매'
                    short_tag = '반팔 기장'
                    zone = 'regular'
                notes.append({'key': 'sleeve', 'metric': '소매길이', 'value': f'{sl}cm', 'short': short_tag, 'feel': feel, 'zone': zone})
        else:
            if 'waist' in row:
                wa = float(row['waist'])
                wdiff = round(wa - baseline['est_waist_half_cm'], 1)
                penalty += abs(wdiff - target_waist_ease) * 1.9
                if wdiff < -1.5:
                    feel = f'내 추정 허리(약 {baseline["est_waist_inch"]}인치)보다 작아 타이트할 가능성 높음'
                    short_tag = '허리 타이트'
                    zone = 'tight'
                    fit_scores.append(-1.5)
                elif wdiff <= 1.2:
                    feel = '허리에 딱 안정적으로 맞는 정사이즈'
                    short_tag = '허리 정사이즈'
                    zone = 'regular'
                    fit_scores.append(0.0)
                elif wdiff <= 3.5:
                    feel = '허리에 손가락 1~2개 들어가는 편안한 여유 (벨트 없이 가능)'
                    short_tag = '허리 편안'
                    zone = 'semi_over'
                    fit_scores.append(1.0)
                else:
                    feel = '허리가 꽤 넉넉해 벨트 착용 권장'
                    short_tag = '벨트 권장'
                    zone = 'oversized'
                    fit_scores.append(2.0)
                notes.append({'key': 'waist', 'metric': '허리단면', 'value': f'{wa}cm', 'short': short_tag, 'feel': feel, 'zone': zone})

            if 'thigh' in row:
                th = float(row['thigh'])
                tdiff = round(th - baseline['est_thigh_half_cm'], 1)
                if tdiff < 1.0:
                    feel = '허벅지에 핏하게 붙는 슬림 라인'
                    short_tag = '허벅지 슬림'
                    zone = 'tight'
                    fit_scores.append(-1.0)
                elif tdiff <= 4.0:
                    feel = '부담 없이 떨어지는 스트레이트·스탠다드 통'
                    short_tag = '스트레이트 통'
                    zone = 'regular'
                    fit_scores.append(0.0)
                elif tdiff <= 8.0:
                    feel = '다리 라인을 자연스럽게 커버하는 세미와이드·와이드 핏'
                    short_tag = '와이드 핏'
                    zone = 'semi_over'
                    fit_scores.append(1.0)
                else:
                    feel = '풍성하게 떨어지는 와이드·벌룬 실루엣'
                    short_tag = '빅와이드'
                    zone = 'oversized'
                    fit_scores.append(2.0)
                notes.append({'key': 'thigh', 'metric': '허벅지단면', 'value': f'{th}cm', 'short': short_tag, 'feel': feel, 'zone': zone})

            if 'length' in row:
                ln = float(row['length'])
                if ln >= 68:
                    pdiff = round(ln - baseline['est_pants_length_cm'], 1)
                    penalty += abs(pdiff - 1.5) * 0.35
                    if pdiff < -5.5:
                        feel = '복숭아뼈가 드러나는 9부·크롭 기장'
                        short_tag = '9부·크롭'
                        zone = 'tight'
                    elif pdiff <= 0.5:
                        feel = '발목에 깔끔하게 떨어지는 노브레이크 기장'
                        short_tag = '발목선 딱 맞음'
                        zone = 'regular'
                    elif pdiff <= 4.5:
                        feel = '운동화 위로 자연스럽게 살짝 얹히는 데일리 기장'
                        short_tag = '신발 위 얹힘'
                        zone = 'semi_over'
                    else:
                        feel = '기장이 길어 굽 있는 신발이나 밑단 수선 고려'
                        short_tag = '밑단 수선 체크'
                        zone = 'too_big'
                else:
                    feel = '무릎 위~무릎선에 떨어지는 반바지/버뮤다 기장'
                    short_tag = '반바지 기장'
                    zone = 'regular'
                notes.append({'key': 'length', 'metric': '총장', 'value': f'{ln}cm', 'short': short_tag, 'feel': feel, 'zone': zone})

            if 'rise' in row:
                ri = float(row['rise'])
                rdiff = round(ri - baseline['est_rise_cm'], 1)
                if rdiff < -2.0:
                    feel = '골반에 걸쳐 입는 로우~미드라이즈'
                    short_tag = '로우·미드'
                    zone = 'tight'
                elif rdiff <= 2.5:
                    feel = '배꼽 아래 안정적인 미드라이즈'
                    short_tag = '미드라이즈'
                    zone = 'regular'
                else:
                    feel = '허리선을 높여 다리가 길어 보이는 하이웨이스트'
                    short_tag = '하이웨이스트'
                    zone = 'semi_over'
                notes.append({'key': 'rise', 'metric': '밑위', 'value': f'{ri}cm', 'short': short_tag, 'feel': feel, 'zone': zone})

        avg_fit = sum(fit_scores) / len(fit_scores) if fit_scores else 0.5
        if avg_fit <= -0.6:
            fit_label = '타이트·슬림'
        elif avg_fit <= 0.45:
            fit_label = '단정한 정핏'
        elif avg_fit <= 1.45:
            fit_label = '세미오버핏'
        elif avg_fit <= 2.25:
            fit_label = '넉넉한 오버핏'
        else:
            fit_label = '크게 나오는 편'

        evaluated.append({
            'size': row['size'],
            'measurements': {k: v for k, v in row.items() if k != 'size'},
            'fit_label': fit_label,
            'notes': notes,
            '_penalty': round(penalty, 2),
        })

    best = min(evaluated, key=lambda r: r['_penalty'])
    rec_size = best['size']
    for item in evaluated:
        item['recommended'] = item['size'] == rec_size
        item.pop('_penalty', None)

    return {
        'recommended_size': rec_size,
        'evaluated_rows': evaluated,
    }


def _parse_29cm_user_size(user_size: Any) -> tuple[float | None, float | None]:
    if not user_size:
        return None, None
    joined = ' '.join(str(x) for x in user_size) if isinstance(user_size, list) else str(user_size)
    hm = HEIGHT_CM_RE.search(joined)
    wm = WEIGHT_KG_RE.search(joined)
    h = float(hm.group(1)) if hm else None
    w = float(wm.group(1)) if wm else None
    if h is not None and not (135 <= h <= 210):
        h = None
    if w is not None and not (32 <= w <= 150):
        w = None
    return h, w


def _extract_option_size(option_value: Any) -> str:
    if not option_value:
        return ''
    text = ' / '.join(str(x) for x in option_value) if isinstance(option_value, list) else str(option_value)
    if ':' in text:
        tail = text.split(':')[-1].strip()
        if 1 <= len(tail) <= 14:
            return tail
    if ']' in text:
        tail = text.split(']')[-1].strip()
        if 1 <= len(tail) <= 14:
            return tail
    return text.strip()[:20]


def resolve_29cm_item(
    item_no: int = 0,
    product_query: str = '',
    category: str = '',
    timeout: float = 5.0,
) -> tuple[int, str, str]:
    """Resolve (item_no, product_title, match_scope) from item_no, URL, or 29CM search."""
    if item_no:
        return int(item_no), product_query, 'exact'
    if product_query:
        m = CATALOG_ID_RE.search(product_query)
        if m:
            return int(m.group(1)), '', 'exact'

    q = ' '.join(str(product_query or '').split()).strip()
    if not q:
        q = {'상의': '오버핏 니트', '아우터': '바람막이 자켓', '하의': '와이드 슬랙스', '원피스·치마': '미디 스커트'}.get(category, '오버핏 니트')
        scope = 'similar'
    else:
        scope = 'matched_product'

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Accept': 'application/json',
        'Referer': 'https://search.29cm.co.kr/',
    }
    search_url = 'https://search-api.29cm.co.kr/api/v4/products?' + urllib.parse.urlencode({
        'keyword': q,
        'limit': '12',
        'offset': '0',
        'sort': 'RECOMMEND',
    })
    try:
        req = urllib.request.Request(search_url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            sdata = json.loads(resp.read().decode('utf-8', errors='replace'))
        candidates = [r for r in (sdata.get('data') or []) if isinstance(r, dict) and r.get('itemNo')]
        candidates.sort(key=lambda r: int(r.get('reviewCount') or 0), reverse=True)
        if candidates:
            best = candidates[0]
            brand = str(best.get('frontBrandNameKor') or best.get('frontBrandNameEng') or '').strip()
            title = str(best.get('itemName') or '').strip()
            full = f'{brand} {title}'.strip() if brand and brand.lower() not in title.lower() else title
            return int(best['itemNo']), full, scope
    except Exception:
        pass
    return 0, product_query, 'none'


def fetch_29cm_body_reviews(
    height_cm: float,
    weight_kg: float,
    item_no: int,
    product_title: str = '',
    match_scope: str = 'exact',
    timeout: float = 5.5,
) -> dict[str, Any]:
    """Fetch real Korean buyer reviews with height/weight/size feedback from 29CM public API."""
    if not item_no:
        return {'available': False, 'similar_reviews': []}

    now = time.time()
    cached = _REVIEW_CACHE.get(item_no)
    if cached and now - cached[0] < _CACHE_TTL_SEC:
        raw_reviews = cached[1]['raw_reviews']
        total_count = cached[1]['total_count']
        avg_point = cached[1]['avg_point']
    else:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'application/json',
            'Referer': f'https://product.29cm.co.kr/catalog/{item_no}',
        }
        raw_reviews = []
        total_count = 0
        avg_point = 0.0
        for page in (0, 1):
            rev_url = f'https://review-api.29cm.co.kr/api/v4/reviews?itemId={item_no}&page={page}&size=35'
            try:
                req = urllib.request.Request(rev_url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    rdata = json.loads(resp.read().decode('utf-8', errors='replace'))
                block = rdata.get('data') or {}
                total_count = int(block.get('count') or total_count)
                avg_point = float(block.get('averagePoint') or avg_point)
                batch = block.get('results') or []
                if not batch:
                    break
                raw_reviews.extend(batch)
                if len(batch) < 35:
                    break
            except Exception:
                break
        _REVIEW_CACHE[item_no] = (now, {
            'raw_reviews': raw_reviews,
            'total_count': total_count,
            'avg_point': avg_point,
        })

    if not raw_reviews:
        return {
            'available': False,
            'item_no': item_no,
            'product_title': product_title,
            'product_url': f'https://product.29cm.co.kr/catalog/{item_no}',
            'similar_reviews': [],
        }

    survey_counts = {'작아요': 0, '정사이즈': 0, '커요': 0}
    by_size_bodies: dict[str, list[tuple[float, float]]] = {}
    parsed_reviews: list[dict[str, Any]] = []

    for rev in raw_reviews:
        if not isinstance(rev, dict):
            continue
        h, w = _parse_29cm_user_size(rev.get('userSize'))
        size_opt = _extract_option_size(rev.get('optionValue'))
        size_feel = ''
        for sv in (rev.get('surveyList') or []):
            if isinstance(sv, dict) and str(sv.get('surveyType') or '').upper() == 'SIZE':
                size_feel = SURVEY_SIZE_MAP.get(int(sv.get('optionValue') or 0), '')
                if size_feel in survey_counts:
                    survey_counts[size_feel] += 1
        text = ' '.join(str(rev.get('contents') or '').split()).strip()
        if h and w and size_opt:
            by_size_bodies.setdefault(size_opt, []).append((h, w))

        dist = 999.0
        if h is not None and w is not None:
            dist = round(math.hypot((h - height_cm) * 1.15, (w - weight_kg) * 1.0), 1)
        elif h is not None:
            dist = round(abs(h - height_cm) * 1.6 + 6.0, 1)

        if text:
            parsed_reviews.append({
                'height_cm': int(h) if h else None,
                'weight_kg': int(w) if w else None,
                'purchased_size': size_opt or '옵션 미표기',
                'size_feel': size_feel or '체감 미표기',
                'rating': int(rev.get('point') or 5),
                'contents': text[:190] + ('…' if len(text) > 190 else ''),
                'distance': dist,
                'is_similar_body': bool(h is not None and abs(h - height_cm) <= 7 and (w is None or abs(w - weight_kg) <= 9)),
            })

    parsed_reviews.sort(key=lambda r: (r['distance'], -len(r['contents'])))
    similar = [r for r in parsed_reviews if r['is_similar_body']][:6]
    if len(similar) < 3:
        with_body = [r for r in parsed_reviews if r['height_cm'] is not None]
        similar = (with_body or parsed_reviews)[:5]

    survey_total = sum(survey_counts.values())
    survey_pct = {
        'small_pct': round(survey_counts['작아요'] * 100 / survey_total) if survey_total else 0,
        'true_pct': round(survey_counts['정사이즈'] * 100 / survey_total) if survey_total else 0,
        'large_pct': round(survey_counts['커요'] * 100 / survey_total) if survey_total else 0,
        'survey_n': survey_total,
    }

    size_body_guide = []
    for sz, pairs in sorted(by_size_bodies.items(), key=lambda kv: -len(kv[1]))[:5]:
        avg_h = round(sum(p[0] for p in pairs) / len(pairs), 1)
        avg_w = round(sum(p[1] for p in pairs) / len(pairs), 1)
        size_body_guide.append({
            'size': sz,
            'count': len(pairs),
            'avg_height_cm': avg_h,
            'avg_weight_kg': avg_w,
        })

    scope_label = {
        'exact': '실구매 체형 후기',
        'matched_product': '실구매 체형 후기',
        'similar': '유사 체형 참고 후기',
    }.get(match_scope, '체형 참고 후기')

    return {
        'available': True,
        'source': scope_label,
        'match_scope': match_scope,
        'item_no': item_no,
        'product_title': product_title,
        'product_url': f'https://product.29cm.co.kr/catalog/{item_no}',
        'total_review_count': total_count,
        'sampled_count': len(raw_reviews),
        'average_point': round(avg_point, 1),
        'size_survey': survey_pct,
        'size_body_guide': size_body_guide,
        'similar_reviews': similar,
    }


def parse_pasted_external_reviews(
    pasted_text: str,
    height_cm: float,
    weight_kg: float,
) -> list[dict[str, Any]]:
    """Extract height/weight & fit quotes from reviews copied from Musinsa/Uniqlo/Ably."""
    lines = [ln.strip() for ln in str(pasted_text or '').splitlines() if len(ln.strip()) >= 6]
    if not lines:
        return []
    out: list[dict[str, Any]] = []
    for ln in lines[:30]:
        hm = HEIGHT_CM_RE.search(ln)
        wm = WEIGHT_KG_RE.search(ln)
        h = float(hm.group(1)) if hm else None
        w = float(wm.group(1)) if wm else None
        if h is None:
            pm = PAIR_HW_RE.search(ln)
            if pm:
                h, w = float(pm.group(1)), float(pm.group(2))
        feel = '정사이즈'
        if any(k in ln for k in ('커요', '크네요', '넉넉', '오버', '길어요')):
            feel = '커요·여유'
        elif any(k in ln for k in ('작아요', '타이트', '끼어요', '짧아요')):
            feel = '작아요·타이트'
        dist = 999.0
        if h is not None and w is not None:
            dist = round(math.hypot((h - height_cm) * 1.15, (w - weight_kg) * 1.0), 1)
        elif h is not None:
            dist = round(abs(h - height_cm) * 1.6 + 6.0, 1)
        out.append({
            'height_cm': int(h) if h else None,
            'weight_kg': int(w) if w else None,
            'size_feel': feel,
            'contents': ln[:180],
            'distance': dist,
            'is_similar_body': bool(h is not None and abs(h - height_cm) <= 7),
        })
    out.sort(key=lambda r: r['distance'])
    return out[:6]


def analyze_wardrobe_fit_value(
    wardrobe: list[dict[str, Any]],
    category: str,
    product_name: str = '',
) -> dict[str, Any]:
    """Compute duplicate warning, outfit pairing count, and closet gap-filling report."""
    owned = [g for g in (wardrobe or []) if isinstance(g, dict) and g.get('owned', True)]
    if not owned:
        return {'available': False}

    cat_map = {
        '상의': {'긴팔', '반팔'},
        '아우터': {'아우터'},
        '하의': {'긴바지', '반바지'},
        '원피스·치마': {'치마'},
    }
    target_cats = cat_map.get(category, {'긴팔', '반팔'})
    low_name = product_name.lower()

    # Infer product color keywords for duplicate check
    color_hints = []
    for kws, col in [
        (['블랙', '검정', 'black', '차콜'], '검정'),
        (['화이트', '흰', '아이보리', 'white', 'ivory', '크림'], '흰색'),
        (['베이지', '카멜', '오트밀', '브라운', 'beige'], '베이지'),
        (['네이비', '남색', '블루', '데님', 'navy', 'blue'], '파란 계열'),
        (['그레이', '회색', 'gray', 'grey'], '회색'),
        (['카키', '그린', '올리브', 'green', 'khaki'], '초록 계열'),
    ]:
        if any(k in low_name for k in kws):
            color_hints.append(col)

    same_cat_items = [g for g in owned if g.get('category') in target_cats]
    duplicates = [
        g for g in same_cat_items
        if (color_hints and any(c in (g.get('colors') or []) for c in color_hints))
        or any(tok in str(g.get('name') or '').lower() for tok in low_name.split() if len(tok) >= 2)
    ]

    tops = [g for g in owned if g.get('category') in ('긴팔', '반팔')]
    bottoms = [g for g in owned if g.get('category') in ('긴바지', '반바지', '치마')]
    shoes = [g for g in owned if g.get('category') == '신발']

    if category in ('상의', '아우터'):
        pair_count = len(bottoms) * max(1, len(shoes))
        pair_text = f'내 옷장의 하의 {len(bottoms)}벌 · 신발 {len(shoes)}켤레와 바로 {min(12, max(len(bottoms), pair_count))}가지 이상 조합 가능해요.'
    elif category in ('하의', '원피스·치마'):
        pair_count = len(tops) * max(1, len(shoes))
        pair_text = f'내 옷장의 상의 {len(tops)}벌 · 신발 {len(shoes)}켤레와 바로 {min(12, max(len(tops), pair_count))}가지 이상 조합 가능해요.'
    else:
        pair_count = len(tops) + len(bottoms)
        pair_text = f'내 옷장 보유 의류 {len(owned)}벌과 매치해 활용할 수 있어요.'

    duplicate_names = [str(g.get('name') or '') for g in duplicates[:3]]
    if duplicate_names:
        dup_status = 'warning'
        dup_message = f'옷장에 비슷한 아이템({", ".join(duplicate_names)})이 이미 {len(duplicates)}벌 있어요. 핏·소재 차이를 꼭 비교해 보세요.'
    elif len(same_cat_items) <= 1:
        dup_status = 'gap'
        dup_message = f'옷장에 부족한 [{category}] 빈틈을 채워주는 아이템이에요!'
    else:
        dup_status = 'good'
        dup_message = f'보유한 {category}({len(same_cat_items)}벌)과 겹치지 않는 새 조합용 아이템이에요.'

    return {
        'available': True,
        'owned_total': len(owned),
        'same_category_count': len(same_cat_items),
        'duplicate_status': dup_status,
        'duplicate_names': duplicate_names,
        'duplicate_message': dup_message,
        'versatility_message': pair_text,
        'pair_estimate': min(12, pair_count),
    }


def analyze_garment_fit(
    body_profile: dict[str, Any],
    size_chart_text: str = '',
    size_chart_image: Image.Image | None = None,
    pasted_reviews_text: str = '',
    product_query: str = '',
    item_no: int = 0,
    category: str = '자동',
    wardrobe: list[dict[str, Any]] | None = None,
    allow_network: bool = True,
) -> dict[str, Any]:
    """End-to-end size chart parser + ANSUR II/SizeKorea body translator + 29CM detail/reviews + UCSD."""
    baseline = estimate_korean_body_baseline(body_profile)
    rows: list[dict[str, Any]] = []
    chart_source = 'none'
    detected_product = ''
    chart_cat = ''

    # 1. Extract size chart from user screenshot OR pasted text
    if size_chart_image is not None:
        ocr = extract_size_chart_from_image(size_chart_image)
        rows = ocr.get('rows') or []
        detected_product = ocr.get('product_name') or ''
        chart_cat = ocr.get('category') or ''
        chart_source = ocr.get('engine') or 'image-ocr'
    if not rows and size_chart_text.strip():
        parsed = parse_size_chart_text(size_chart_text)
        rows = parsed.get('rows') or []
        chart_cat = parsed.get('category') or chart_cat
        chart_source = 'text-table-parser'

    effective_query = (product_query or detected_product).strip()

    # 2. Resolve 29CM product detail (auto size chart + material/care + stock) & live buyer reviews
    product_detail: dict[str, Any] = {'available': False}
    live_reviews: dict[str, Any] = {'available': False, 'similar_reviews': []}
    if allow_network and (item_no or effective_query or rows):
        pre_cat = category if category in ('상의', '아우터', '하의', '원피스·치마') else (
            chart_cat or infer_garment_category_from_rows(rows, effective_query)
        )
        res_item_no, res_title, match_scope = resolve_29cm_item(
            item_no=item_no,
            product_query=effective_query,
            category=pre_cat,
        )
        if res_item_no:
            product_detail = fetch_29cm_product_detail(res_item_no)
            final_title = product_detail.get('title') or res_title or effective_query
            # If user didn't paste a size chart, auto-parse 29CM's 101103 size text!
            if not rows and product_detail.get('size_text'):
                auto_parsed = parse_size_chart_text(product_detail['size_text'])
                if auto_parsed.get('rows'):
                    rows = auto_parsed['rows']
                    chart_cat = auto_parsed.get('category') or chart_cat
                    chart_source = '29CM 상품 상세 실측 자동 추출'
            live_reviews = fetch_29cm_body_reviews(
                height_cm=baseline['height_cm'],
                weight_kg=baseline['weight_kg'],
                item_no=res_item_no,
                product_title=final_title,
                match_scope=match_scope,
            )

    # 3. Resolve final category
    norm_cat = category if category in ('상의', '아우터', '하의', '원피스·치마') else ''
    if not norm_cat:
        norm_cat = chart_cat or infer_garment_category_from_rows(
            rows,
            f'{effective_query} {product_detail.get("title", "")}',
        )

    # 4. Evaluate parsed size chart against ANSUR II + SizeKorea body baseline
    evaluation = evaluate_size_rows_for_body(rows, baseline, norm_cat)

    # 5. Material & Care difficulty report (from 29CM detail if available)
    material_care = classify_material_and_care(
        product_detail.get('material_text', ''),
        product_detail.get('care_text', ''),
        norm_cat,
    )

    # 6. Optional user-pasted reviews from other malls (Musinsa/Uniqlo/Ably)
    pasted_reviews = parse_pasted_external_reviews(
        pasted_reviews_text,
        baseline['height_cm'],
        baseline['weight_kg'],
    )

    # 7. Wardrobe duplicate & versatility check
    wardrobe_report = analyze_wardrobe_fit_value(
        wardrobe or [],
        norm_cat,
        effective_query or product_detail.get('title', ''),
    )

    # 8. UCSD 275k open fit benchmark
    open_benchmark = query_open_fit_benchmark(baseline['height_cm'], baseline['weight_kg'], norm_cat)

    # 9. Concise Korean verdict
    rec_sz = evaluation.get('recommended_size') or ''
    verdict_parts: list[str] = []
    if rec_sz:
        rec_row = next((r for r in evaluation['evaluated_rows'] if r['size'] == rec_sz), None)
        fit_lbl = rec_row['fit_label'] if rec_row else ''
        verdict_parts.append(
            f'{int(baseline["height_cm"])}cm · {int(baseline["weight_kg"])}kg 체형과 '
            f'선호하시는 {baseline["fit_pref_label"]} 기준으로 [{rec_sz}] 사이즈({fit_lbl})가 가장 잘 맞아요.'
        )
    elif live_reviews.get('available') and live_reviews.get('size_body_guide'):
        best_rev_sz = min(
            live_reviews['size_body_guide'],
            key=lambda g: abs(g['avg_height_cm'] - baseline['height_cm']) * 1.2 + abs(g['avg_weight_kg'] - baseline['weight_kg']),
        )
        rec_sz = best_rev_sz['size']
        verdict_parts.append(
            f'실구매자 체형 분포에서 {int(baseline["height_cm"])}cm · {int(baseline["weight_kg"])}kg와 '
            f'가장 가까운 구매자들이 선택한 사이즈는 [{rec_sz}] (평균 {best_rev_sz["avg_height_cm"]}cm · {best_rev_sz["avg_weight_kg"]}kg)예요.'
        )
    else:
        verdict_parts.append(
            f'{int(baseline["height_cm"])}cm · {int(baseline["weight_kg"])}kg 체형 기준선을 잡았어요. '
            '쇼핑몰 사이즈표 캡처를 붙여넣거나 실측을 보내주시면 사이즈별 체감을 바로 알려드릴게요.'
        )

    if live_reviews.get('available') and live_reviews.get('size_survey', {}).get('survey_n', 0) >= 3:
        sv = live_reviews['size_survey']
        verdict_parts.append(
            f'실구매 체감 설문({sv["survey_n"]}건): 정사이즈 {sv["true_pct"]}% · 커요 {sv["large_pct"]}% · 작아요 {sv["small_pct"]}%. '
        )

    return {
        'category': norm_cat,
        'product_name': product_detail.get('title') or effective_query or live_reviews.get('product_title') or '',
        'chart_source': chart_source,
        'recommended_size': rec_sz,
        'verdict': ' '.join(verdict_parts).strip(),
        'body_baseline': baseline,
        'evaluated_rows': evaluation.get('evaluated_rows') or [],
        'product_detail': product_detail,
        'material_care': material_care,
        'wardrobe_report': wardrobe_report,
        'live_reviews': live_reviews,
        'pasted_reviews': pasted_reviews,
        'open_benchmark': open_benchmark,
    }
