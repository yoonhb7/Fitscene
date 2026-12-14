"""Local Qwen (llama-server / Ollama) style curator and Google Top 5 search builder.

Zero external paid APIs:
- Connects to a locally running OpenAI-compatible LLM server (such as the user's
  `llama-server` running Qwen3.5-9B GGUF on http://127.0.0.1:8080, or Ollama on
  http://127.0.0.1:11434) when available.
- Automatically falls back to a deterministic Korean fashion style parser when
  no local LLM server is running, so the Top 5 curation and Google/mall search
  links always work reliably at 0 cost.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
import os
import re
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
from PIL import Image

DEFAULT_LLM_CANDIDATES = [
    ('llama-server (Qwen)', 'http://127.0.0.1:8080'),
    ('Ollama (Local)', 'http://127.0.0.1:11434'),
]

MALL_CONFIG: dict[str, dict[str, str]] = {
    '무신사': {
        'site': 'musinsa.com',
        'search_url': 'https://www.musinsa.com/search/goods?keyword={q}',
    },
    '29CM': {
        'site': '29cm.co.kr',
        'search_url': 'https://search.29cm.co.kr/?keyword={q}',
    },
    'W컨셉': {
        'site': 'wconcept.co.kr',
        'search_url': 'https://www.wconcept.co.kr/Search?kwd={q}',
    },
    '코오롱몰': {
        'site': 'kolonmall.com',
        'search_url': 'https://www.kolonmall.com/Search?keyword={q}',
    },
    '11번가': {
        'site': '11st.co.kr',
        'search_url': 'https://search.11st.co.kr/Search.tmall?kwd={q}',
    },
    '유니클로': {
        'site': 'uniqlo.com',
        'search_url': 'https://www.google.com/search?q=site:uniqlo.com+{q}',
    },
    '자라': {
        'site': 'zara.com',
        'search_url': 'https://www.zara.com/kr/ko/search?searchTerm={q}',
    },
    'COS': {
        'site': 'cos.com',
        'search_url': 'https://www.cos.com/ko-kr/search.html?q={q}',
    },
    '지그재그': {
        'site': 'zigzag.kr',
        'search_url': 'https://zigzag.kr/search?keyword={q}',
    },
    '네이버쇼핑': {
        'site': 'shopping.naver.com',
        'search_url': 'https://search.shopping.naver.com/search/all?query={q}',
    },
}

BRAND_SITES: dict[str, str] = {
    '나이키': 'nike.com',
    '아디다스': 'adidas.co.kr',
    '뉴발란스': 'nbkorea.com',
    '노스페이스': 'thenorthfacekorea.co.kr',
    '폴로': 'ralphlauren.co.kr',
    '칼하트': 'carhartt-wip.co.kr',
    '스투시': 'stussy.co.kr',
    '아식스': 'asics.co.kr',
    '살로몬': 'salomon.co.kr',
    '아크테릭스': 'arcteryx.co.kr',
}

MALL_ALIASES = {
    'musinsa': '무신사',
    '무신사': '무신사',
    '29cm': '29CM',
    'w컨셉': 'W컨셉',
    'wconcept': 'W컨셉',
    '코오롱몰': '코오롱몰',
    'kolonmall': '코오롱몰',
    '11번가': '11번가',
    '11st': '11번가',
    '유니클로': '유니클로',
    'uniqlo': '유니클로',
    '자라': '자라',
    'zara': '자라',
    '코스': 'COS',
    'cos': 'COS',
    '지그재그': '지그재그',
    '네이버': '네이버쇼핑',
    '나이키': '나이키',
    'nike': '나이키',
    '아디다스': '아디다스',
    'adidas': '아디다스',
    '뉴발란스': '뉴발란스',
    'new balance': '뉴발란스',
    '노스페이스': '노스페이스',
    '폴로': '폴로',
    '랄프로렌': '폴로',
    '칼하트': '칼하트',
    '스투시': '스투시',
    'stussy': '스투시',
    '아식스': '아식스',
    'asics': '아식스',
    '살로몬': '살로몬',
    '아크테릭스': '아크테릭스',
}

COLOR_MAP: list[tuple[list[str], str, str]] = [
    # White / Ivory / Cream (check before dark/neutral so WHITE/IVORY/CREAM never fall through)
    (['화이트', '흰색', '흰', '아이보리', '오프화이트', '크림', '에크루', '스노우', 'white', 'ivory', 'cream', 'off-white', 'offwhite', 'ecru', 'chalk', 'snow', 'wht'], '흰색', '#f4f4f0'),
    # Blue / Sky / Navy
    (['하늘', '소라', '스카이', '라이트블루', '아이스블루', '연청', 'sky', 'light blue', 'lightblue', 'ice blue', 'pastel blue', 'powder blue'], '파란 계열', '#8caed4'),
    (['네이비', '남색', '블루', '데님', '인디고', '코발트', '청록', '중청', '진청', 'navy', 'blue', 'cobalt', 'indigo', 'denim', 'royal', 'azure', 'slate', 'nvy', 'blu'], '파란 계열', '#2b4566'),
    # Green / Lime / Khaki / Olive
    (['라임', '네온', '연두', '형광', 'lime', 'neon', 'chartreuse', 'volt', 'apple green'], '초록 계열', '#b9d14a'),
    (['카키', '올리브', '그린', '세이지', '초록', '민트', '포레스트', '에메랄드', 'khaki', 'olive', 'green', 'sage', 'mint', 'forest', 'emerald', 'moss', 'khk', 'grn'], '초록 계열', '#687960'),
    # Beige / Brown / Camel
    (['베이지', '카멜', '오트밀', '샌드', '브라운', '탄', '코코아', '모카', '초코', '에토프', 'beige', 'camel', 'oatmeal', 'sand', 'brown', 'tan', 'cocoa', 'mocha', 'taupe', 'bge', 'brn'], '베이지', '#c8b694'),
    # Grey / Charcoal / Silver
    (['그레이', '회색', '멜란지', '실버', '스톤', '애쉬', '차콜', 'grey', 'gray', 'silver', 'melange', 'stone', 'ash', 'heather', 'charcoal', 'gry'], '회색', '#8b8d92'),
    # Red / Orange / Yellow / Burgundy
    (['버건디', '와인', '레드', '빨강', '브릭', '테라코타', '오렌지', '코랄', '옐로우', '노랑', '머스타드', 'burgundy', 'wine', 'red', 'brick', 'terracotta', 'crimson', 'orange', 'coral', 'yellow', 'mustard', 'amber'], '빨간 계열', '#a3463d'),
    # Pink / Purple / Lavender
    (['핑크', '분홍', '로즈', '라벤더', '퍼플', '바이올렛', '보라', '모브', '피치', 'pink', 'rose', 'lavender', 'purple', 'violet', 'mauve', 'lilac', 'peach'], '분홍 계열', '#ce9ca5'),
    # Black (check last among explicit colors so "Black/White" or "Dark Navy" doesn't over-trigger)
    (['블랙', '검정', '검은', '흑색', '올블랙', '제트', 'black', 'jet', 'onyx', 'obsidian', 'blk'], '검정', '#222428'),
]

# Short 2-letter fashion color suffixes (e.g. "자켓 BK", "윈드브레이커 WH", "NV")
SHORT_COLOR_CODE_MAP: dict[str, tuple[str, str]] = {
    'wh': ('흰색', '#f4f4f0'),
    'iv': ('흰색', '#f2eee3'),
    'bk': ('검정', '#222428'),
    'nv': ('파란 계열', '#2b4566'),
    'bl': ('파란 계열', '#4a75a8'),
    'sb': ('파란 계열', '#8caed4'),
    'be': ('베이지', '#c8b694'),
    'bg': ('베이지', '#c8b694'),
    'gr': ('회색', '#8b8d92'),
    'gy': ('회색', '#8b8d92'),
    'kh': ('초록 계열', '#687960'),
    'gn': ('초록 계열', '#5d7c58'),
    'lm': ('초록 계열', '#b9d14a'),
    'rd': ('빨간 계열', '#a3463d'),
    'pk': ('분홍 계열', '#ce9ca5'),
}

CATEGORY_KEYWORDS: list[tuple[list[str], str, str]] = [
    (['코트', '발마칸', '더플', '트렌치', '맥코트', '재킷', '자켓', '블레이저', '점퍼', '패딩', '블루종', '가디건', '아우터'], '아우터', '코트·아우터'),
    (['셔츠', '옥스포드', '남방', '니트', '스웨터', '맨투맨', '후드', '긴팔', '가디건'], '긴팔', '긴팔·셔츠·니트'),
    (['반팔', '티셔츠', '폴로', '피케', '반소매'], '반팔', '반팔 티셔츠'),
    (['슬랙스', '데님', '청바지', '치노', '와이드 팬츠', '팬츠', '긴바지', '바지', '트라우저'], '긴바지', '긴바지·슬랙스'),
    (['반바지', '쇼츠', '버뮤다'], '반바지', '반바지'),
    (['치마', '스커트', '원피스'], '치마', '치마·스커트'),
    (['스니커즈', '운동화', '로퍼', '더비', '부츠', '신발', '구두'], '신발', '신발'),
]

MOOD_TEMPLATES: dict[str, dict[str, Any]] = {
    '미니멀': {
        'adjectives': ['미니멀 싱글', '깔끔한 세미오버', '정돈된 히든버튼', '베이직 울 블렌드', '모던 테일러드'],
        'reason': '군더더기 없는 실루엣과 차분한 톤으로 미니멀 무드에 맞췄어요',
        'default_color': ('검정', '#222428'),
    },
    '시크': {
        'adjectives': ['시크 오버핏', '스트럭처드 숄더', '모노톤 테일러드', '롱 실루엣', '다크 울'],
        'reason': '선명한 라인과 모노톤 대비로 시크하고 도회적인 인상을 살렸어요',
        'default_color': ('검정', '#1f2024'),
    },
    '꾸안꾸': {
        'adjectives': ['릴렉스드 핏', '내추럴 워싱', '부드러운 루즈핏', '데일리 에센셜', '세미 와이드'],
        'reason': '과하지 않으면서 편안한 핏으로 일상 코디 활용도를 높였어요',
        'default_color': ('베이지', '#c8b694'),
    },
    '캐주얼': {
        'adjectives': ['데일리 스탠다드', '루즈핏 코튼', '워시드 캐주얼', '레이어드용', '편안한 투웨이'],
        'reason': '보유한 기본 상·하의와 부담 없이 섞어 입기 좋은 캐주얼 조합이에요',
        'default_color': ('파란 계열', '#364d6b'),
    },
    '오피스': {
        'adjectives': ['단정한 테일러드', '포멀 싱글', '클래식 스탠다드', '깔끔한 논아이론', '세미 포멀'],
        'reason': '출근·면접 등 격식 있는 자리에 깔끔하게 어울리는 실루엣이에요',
        'default_color': ('파란 계열', '#263953'),
    },
    '데이트': {
        'adjectives': ['부드러운 텍스처', '웜톤 클래식', '세련된 세미오버', '포인트 칼라', '실루엣 강조'],
        'reason': '부드러운 색감과 깔끔한 비율로 약속·데이트 분위기에 어울려요',
        'default_color': ('베이지', '#d4c3a3'),
    },
    '빈티지': {
        'adjectives': ['빈티지 워싱', '헤링본 텍스처', '레트로 워크웨어', '오버사이즈 트위드', '클래식 아카이브'],
        'reason': '질감과 워싱 디테일이 살아 있어 빈티지 무드를 자연스럽게 더해줘요',
        'default_color': ('초록 계열', '#6d7a64'),
    },
    '스트릿': {
        'adjectives': ['와이드 오버사이즈', '헤비웨이트', '유틸리티 포켓', '크롭드 박스핏', '테크 나일론'],
        'reason': '여유 있는 볼륨감과 디테일로 스트릿 무드를 선명하게 보여줘요',
        'default_color': ('검정', '#222428'),
    },
}

CATEGORY_SUBTYPES: dict[str, list[str]] = {
    '아우터': ['발마칸 코트', '싱글 맥코트', '더플 코트', '테일러드 블레이저', '크롭 울 재킷'],
    '긴팔': ['옥스포드 셔츠', '오버핏 코튼 셔츠', '울 크루넥 니트', '하프집업 니트', '헤비웨이트 롱슬리브'],
    '반팔': ['헤비 코튼 반팔 티', '세미오버 피케 폴로', '니트 반팔 스웨터', '릴렉스드 포켓 티', '미니멀 크루넥 티'],
    '긴바지': ['투턱 와이드 슬랙스', '스트레이트 셀비지 데님', '세미와이드 치노 팬츠', '테이퍼드 울 트라우저', '릴렉스드 카고 팬츠'],
    '반바지': ['원턱 버뮤다 쇼츠', '코튼 트윌 쇼츠', '나일론 릴렉스 쇼츠', '데님 미드 쇼츠', '미니멀 테일러드 쇼츠'],
    '치마': ['A라인 미디 스커트', 'H라인 롱 스커트', '플리츠 미디 스커트', '데님 롱 스커트', '울 랩 스커트'],
    '신발': ['미니멀 레더 스니커즈', '페니 로퍼', '청키 더비 슈즈', '독일군 스니커즈', '스웨이드 첼시 부츠'],
}


def _http_json(url: str, payload: dict | None = None, timeout: float = 1.5) -> dict | None:
    data = json.dumps(payload).encode('utf-8') if payload is not None else None
    headers = {'Content-Type': 'application/json'} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method='POST' if data else 'GET')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode('utf-8', errors='replace')
            return json.loads(raw)
    except Exception:
        return None


def probe_local_llm() -> dict[str, Any]:
    """Check whether a local OpenAI-compatible LLM (llama-server / Ollama) is live."""
    env_url = os.environ.get('FITSCENE_LLM_URL', '').strip().rstrip('/')
    candidates: list[tuple[str, str]] = []
    if env_url:
        candidates.append(('Custom Local LLM', env_url))
    candidates.extend(DEFAULT_LLM_CANDIDATES)

    for label, base in candidates:
        models_resp = _http_json(f'{base}/v1/models', timeout=0.45)
        if isinstance(models_resp, dict):
            model_list = models_resp.get('data') or []
            model_id = (
                os.environ.get('FITSCENE_LLM_MODEL', '').strip()
                or (model_list[0].get('id') if model_list and isinstance(model_list[0], dict) else '')
                or 'qwen3.5-9b'
            )
            return {
                'available': True,
                'provider': label,
                'base_url': base,
                'model': model_id,
            }
    return {
        'available': False,
        'provider': 'rule-fallback',
        'base_url': env_url or 'http://127.0.0.1:8080',
        'model': os.environ.get('FITSCENE_LLM_MODEL', 'Qwen3.5-9B (미연결)'),
    }


def build_search_links(query: str, mall: str = '') -> dict[str, str]:
    """Generate 1-click Google Search, Google Shopping, Naver Lowest-Price, and Mall Search URLs."""
    clean_q = ' '.join(query.split()).strip()
    mall_clean = mall.strip()
    mall_info = MALL_CONFIG.get(mall_clean)
    brand_site = BRAND_SITES.get(mall_clean)
    if mall_info and mall_clean != '네이버쇼핑':
        google_q = f'site:{mall_info["site"]} {clean_q}'
    elif brand_site:
        google_q = f'{mall_clean} {clean_q}' if mall_clean not in clean_q else clean_q
    else:
        google_q = f'{mall_clean} {clean_q}'.strip() if mall_clean and mall_clean not in clean_q else clean_q
    shop_q = f'{mall_clean} {clean_q}'.strip() if mall_clean and mall_clean not in clean_q else clean_q

    enc_google = urllib.parse.quote_plus(google_q)
    enc_shop = urllib.parse.quote_plus(shop_q)
    enc_item = urllib.parse.quote_plus(clean_q)
    enc_lowest = urllib.parse.quote_plus(f'{shop_q} 최저가 할인')

    if mall_info:
        mall_url = mall_info['search_url'].format(q=enc_item)
    elif brand_site:
        mall_url = f'https://www.google.com/search?q={urllib.parse.quote_plus(f"site:{brand_site} {clean_q}")}'
    else:
        mall_url = f'https://www.musinsa.com/search/goods?keyword={enc_shop}&sortCode=PRICE_LOW'
    return {
        'google_search_url': f'https://www.google.com/search?q={enc_google}',
        'google_shopping_url': f'https://www.google.com/search?tbm=shop&q={enc_lowest}',
        'naver_lowest_url': f'https://search.shopping.naver.com/search/all?query={enc_shop}&sort=price_asc',
        'mall_search_url': mall_url,
    }


def _infer_category_from_text(text: str, default: str = '아우터') -> str:
    lower = text.lower()
    for kws, cat, _ in CATEGORY_KEYWORDS:
        if any(k in lower for k in kws):
            return cat
    return default


def _infer_colors_from_text_strict(text: str, default_colors: list[str], default_hex: str) -> tuple[list[str], str, bool]:
    """Match Korean & English color words (including 2-letter codes like WH/BK/NV) and return (colors, hex, explicit)."""
    raw = str(text or '')
    lower = raw.lower()
    found: list[str] = []
    first_hex = default_hex

    for kws, cname, chex in COLOR_MAP:
        hit = False
        for k in kws:
            if k.isascii():
                if re.search(rf'(?<![a-z]){re.escape(k)}(?![a-z])', lower):
                    hit = True
                    break
            elif k in lower:
                hit = True
                break
        if hit and cname not in found:
            found.append(cname)
            if len(found) == 1:
                first_hex = chex

    if not found:
        # Check standalone 2-letter fashion color suffixes at word/bracket boundaries (e.g. "(WH)", "_BK", " NV")
        for m in re.finditer(r'(?:^|[\s_\-\(\[/])(wh|iv|bk|nv|bl|sb|be|bg|gr|gy|kh|gn|lm|rd|pk)(?:$|[\s_\-\)\]/0-9])', lower):
            code = m.group(1)
            if code in SHORT_COLOR_CODE_MAP:
                cname, chex = SHORT_COLOR_CODE_MAP[code]
                if cname not in found:
                    found.append(cname)
                    if len(found) == 1:
                        first_hex = chex

    if found:
        return found[:2], first_hex, True
    return list(default_colors), default_hex, False


def _infer_colors_from_text(text: str, default_colors: list[str], default_hex: str) -> tuple[list[str], str]:
    cols, hx, _ = _infer_colors_from_text_strict(text, default_colors, default_hex)
    return cols, hx


def _classify_rgb_to_color_name(r: float, g: float, b: float) -> str:
    """Classify an RGB (0..255) color into FITSCENE's 8 Korean color families accurately."""
    rf, gf, bf = r / 255.0, g / 255.0, b / 255.0
    mx = max(rf, gf, bf)
    mn = min(rf, gf, bf)
    diff = mx - mn
    sat = 0.0 if mx <= 1e-6 else diff / mx
    val = mx

    if val < 0.23:
        return '검정'
    if sat < 0.11:
        if val >= 0.80:
            return '흰색'
        if val <= 0.34:
            return '검정'
        return '회색'

    if diff <= 1e-6:
        hue = 0.0
    elif mx == rf:
        hue = (60.0 * ((gf - bf) / diff) + 360.0) % 360.0
    elif mx == gf:
        hue = (60.0 * ((bf - rf) / diff) + 120.0) % 360.0
    else:
        hue = (60.0 * ((rf - gf) / diff) + 240.0) % 360.0

    # Low-saturation warm off-white / cream / beige
    if sat < 0.22 and val >= 0.86:
        return '흰색'
    if 22.0 <= hue <= 52.0 and (sat < 0.45 or val < 0.78):
        return '베이지'
    if hue < 22.0 or hue >= 340.0:
        if val >= 0.74 and sat < 0.48:
            return '분홍 계열'
        return '빨간 계열'
    if 22.0 <= hue < 56.0:
        return '베이지' if sat < 0.55 else '빨간 계열'
    if 56.0 <= hue < 168.0:
        return '초록 계열'
    if 168.0 <= hue < 258.0:
        return '파란 계열'
    return '분홍 계열'


def extract_color_from_thumbnail_image(img: Image.Image) -> tuple[str, str] | None:
    """Extract true garment dominant color name & hex from a product thumbnail (handling white/gray studio backdrops)."""
    rgb = img.convert('RGB')
    small = rgb.resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)

    # Estimate studio background RGB from the 4 corners (4x4 patches)
    corners = np.concatenate([
        arr[:4, :4].reshape(-1, 3),
        arr[:4, -4:].reshape(-1, 3),
        arr[-4:, :4].reshape(-1, 3),
        arr[-4:, -4:].reshape(-1, 3),
    ], axis=0)
    bg_rgb = np.median(corners, axis=0)

    # Focus on central garment region (18%..82% width, 16%..84% height)
    center = arr[10:54, 11:53].reshape(-1, 3)
    dist_bg = np.linalg.norm(center - bg_rgb[None, :], axis=1)

    # Foreground pixels sufficiently different from studio background
    fg = center[dist_bg >= 18.0]
    if len(fg) < 40:
        # Very low contrast against bright studio background -> garment itself is likely white/ivory/light-gray!
        bg_bright = float(bg_rgb.mean())
        if bg_bright >= 215.0:
            med = np.median(center, axis=0)
            r, g, b = float(med[0]), float(med[1]), float(med[2])
            if (r + g + b) / 3.0 >= 205.0:
                return '흰색', '#f4f4f0'
        fg = center

    # Exclude human skin tones if a model is wearing the garment (narrow face/hand hue band)
    r_c, g_c, b_c = fg[:, 0], fg[:, 1], fg[:, 2]
    skin_mask = (
        (r_c > 155) & (g_c > 105) & (g_c < 215) & (b_c > 85) & (b_c < 185)
        & ((r_c - g_c) > 12) & ((g_c - b_c) > 6) & ((r_c - b_c) < 88)
    )
    non_skin = fg[~skin_mask]
    if len(non_skin) >= max(35, int(len(fg) * 0.25)):
        fg = non_skin

    # Quantize pixels into 24-step color buckets to find dominant garment color (more robust than raw mean!)
    buckets = (fg // 24).astype(np.int32)
    keys = buckets[:, 0] * 10000 + buckets[:, 1] * 100 + buckets[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    top_key = uniq[int(np.argmax(counts))]
    dom_pixels = fg[keys == top_key]
    med = np.median(dom_pixels, axis=0)
    r, g, b = int(round(float(med[0]))), int(round(float(med[1]))), int(round(float(med[2])))
    cname = _classify_rgb_to_color_name(r, g, b)
    hex_val = f'#{max(0, min(255, r)):02x}{max(0, min(255, g)):02x}{max(0, min(255, b)):02x}'
    return cname, hex_val


def _fetch_thumb_color(url: str, timeout: float = 2.0) -> tuple[str, str] | None:
    if not url or not url.startswith(('http://', 'https://')):
        return None
    try:
        req = urllib.request.Request(
            url,
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(1_200_000)
        img = Image.open(io.BytesIO(raw))
        img.load()
        return extract_color_from_thumbnail_image(img)
    except Exception:
        return None


def enrich_deals_color_from_thumbnails(deals: list[dict[str, Any]], max_items: int = 6) -> list[dict[str, Any]]:
    """Concurrently inspect thumbnails for Top N deals so products without color words get true color & hex."""
    targets = [
        (idx, str(d.get('image_url') or ''))
        for idx, d in enumerate(deals[:max_items])
        if d.get('image_url')
    ]
    if not targets:
        return deals

    with ThreadPoolExecutor(max_workers=min(6, len(targets))) as pool:
        futs = {idx: pool.submit(_fetch_thumb_color, url, 2.0) for idx, url in targets}
        for idx, fut in futs.items():
            try:
                res = fut.result(timeout=2.4)
            except Exception:
                res = None
            if not res:
                continue
            img_cname, img_hex = res
            d = deals[idx]
            if not d.get('_color_explicit'):
                d['colors'] = [img_cname]
                d['hex'] = img_hex
            else:
                # Text explicitly named color: keep text color name, refine exact hex shade if same family
                cur_c = (d.get('colors') or [''])[0]
                if cur_c == img_cname:
                    d['hex'] = img_hex
    return deals


ACCESSORY_NOISE_KEYWORDS = (
    '귀마개', '이어머프', 'earmuff', '장갑', '글러브', 'glove', '미튼', '양말', '삭스', 'socks',
    '키링', '열쇠고리', 'keyring', 'keychain', '목도리', '머플러', '스카프', 'scarf', '넥워머',
    '비니', 'beanie', '볼캡', '캡모자', '버킷햇', '모자', 'ball cap', 'baseball cap', 'bucket hat', '헤어핀', '헤어밴드',
    '곱창밴드', '스크런치', '브로치', '케이스', '파우치', 'pouch', '인형', '옷걸이', '세제',
    '단추', '와펜', '패치', '수선', '신발끈', '슈레이스', '인솔', '깔창', '보풀제거',
    '방수스프레이', '탈취제', '선물포장', '쇼핑백', '벨트', 'belt', '지갑', 'wallet', '카드지갑',
    '에코백', '토트백', '크로스백', '백팩', '가방', 'tote', 'handbag', 'shopper', 'backpack',
    'crossbody', 'clutch', 'satchel', 'tumbler', '선글라스', 'sunglass', '안경',
    '목걸이', '팔찌', '반지', '귀걸이', '시계', '레그워머', '암워머', '토시', '워머',
)
KIDS_NOISE_KEYWORDS = (
    '키즈', '아동', '주니어', '유아', '베이비', '어린이', '초등', '토들러', '여아', '남아',
    'kids', 'kid ', 'junior', 'toddler', 'baby', 'youth', 'infant', 'boys', 'girls',
)
USED_NOISE_KEYWORDS = (
    '중고', '리퍼', '대여', '렌탈', '전시상품', '전시품', '반품', '스크래치', '구제', '빈티지',
    '후루츠패밀리', '세컨웨어', '마인이스', '차란', '번개장터', '중고나라', '헬로마켓', '당근',
    '교체용', '부속품', '단품부품', 'used', 'refurbished', 'rental', 'vintage', 'secondhand', 'pre-owned',
)
MODEL_CODE_RE = re.compile(r'\b(?=[A-Z0-9-]{5,18}\b)(?=[A-Z0-9-]*[A-Z])(?=[A-Z0-9-]*\d{2})[A-Z0-9]+(?:-[A-Z0-9]+)?\b', re.I)
MODEL_CODE_IGNORE = {'29CM', '100CM', '2024FW', '2025SS', '2025FW', '2026SS', '2026FW', 'FREE1', 'SIZE1'}


def _extract_model_code(text: str) -> str:
    for m in MODEL_CODE_RE.finditer(str(text or '')):
        tok = m.group(0).upper()
        if tok in MODEL_CODE_IGNORE or tok.endswith(('CM', 'MM', 'KG', 'ML', 'GB')):
            continue
        return tok
    return ''


def serper_shopping_configured() -> bool:
    """Hot-reload `.env` and check whether Serper.dev (Google Shopping) API key is set."""
    from server.llm_client import load_dotenv

    load_dotenv()
    return bool(os.environ.get('SERPER_API_KEY', '').strip())


def elevenst_configured() -> bool:
    """Hot-reload `.env` and check whether optional 11st Open API key is set."""
    from server.llm_client import load_dotenv

    load_dotenv()
    return bool(os.environ.get('ELEVENST_API_KEY', '').strip())


def multi_mall_status() -> dict[str, Any]:
    return {
        'serper_configured': serper_shopping_configured(),
        'elevenst_configured': elevenst_configured(),
        'domestic_malls': ['무신사', '29CM', '코오롱몰', 'W컨셉'],
    }


def _parse_krw_price(val: Any) -> int:
    if isinstance(val, (int, float)):
        return max(0, int(round(val)))
    s = re.sub(r'[^0-9]', '', str(val or '').split('.')[0])
    return int(s) if s else 0


def _read_http_text(req: urllib.request.Request, timeout: float = 4.8, max_bytes: int = 8_000_000) -> str:
    """Fetch HTTP response with transparent gzip decompression for fast SSR mall pages."""
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(max_bytes)
        enc = (resp.headers.get('Content-Encoding') or '').lower()
        if 'gzip' in enc or raw[:2] == b'\x1f\x8b':
            try:
                raw = gzip.decompress(raw)
            except Exception:
                pass
        return raw.decode('utf-8', errors='replace')


def fetch_musinsa_shopping_deals(
    query: str,
    parsed: dict[str, Any],
    mall: str = '',
    limit: int = 24,
    timeout: float = 4.8,
) -> list[dict[str, Any]]:
    """Fetch live Musinsa deals from SSR search page JSON (0원, no API key required)."""
    clean_q = ' '.join(str(query or '').split()).strip()
    if not clean_q:
        return []

    url = (
        'https://www.musinsa.com/search/goods?'
        + urllib.parse.urlencode({'keyword': clean_q, 'keywordType': 'keyword', 'gf': 'A'})
    )
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        'Accept-Encoding': 'gzip',
        'Accept-Language': 'ko-KR,ko;q=0.9,en-US;q=0.8',
        'Referer': 'https://www.musinsa.com/',
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        html = _read_http_text(req, timeout=timeout, max_bytes=3_000_000)
    except Exception:
        return []

    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        return []
    try:
        nd = json.loads(m.group(1))
    except Exception:
        return []

    # Locate goods items list cleanly (fast direct path + recursive fallback)
    raw_items: list[dict[str, Any]] = []
    try:
        queries = nd['props']['pageProps']['dehydratedState']['queries']
        for q_obj in queries:
            pages = (q_obj.get('state') or {}).get('data', {}).get('pages') or []
            for pg in pages:
                items = pg.get('items') if isinstance(pg, dict) else None
                if isinstance(items, list) and items and isinstance(items[0], dict) and 'goodsNo' in items[0]:
                    raw_items.extend(items)
            if raw_items:
                break
    except Exception:
        pass

    if not raw_items:
        def _walk_musinsa(obj: Any):
            if len(raw_items) >= limit:
                return
            if isinstance(obj, dict):
                if 'goodsNo' in obj and ('goodsName' in obj or 'price' in obj):
                    raw_items.append(obj)
                    return
                for v in obj.values():
                    _walk_musinsa(v)
            elif isinstance(obj, list):
                for it in obj:
                    _walk_musinsa(it)
        _walk_musinsa(nd)

    deals: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for row in raw_items:
        if len(deals) >= limit:
            break
        if not isinstance(row, dict) or row.get('isSoldOut'):
            continue
        goods_no = int(row.get('goodsNo') or 0)
        if not goods_no or goods_no in seen_ids:
            continue
        seen_ids.add(goods_no)

        goods_name = str(row.get('goodsName') or '').strip()
        if not goods_name:
            continue
        brand = str(row.get('brandName') or row.get('brand') or parsed.get('mall') or '무신사').strip()
        normal_price = _parse_krw_price(row.get('normalPrice') or row.get('price') or 0)
        sale_price = _parse_krw_price(row.get('finalPrice') or row.get('couponPrice') or row.get('price') or normal_price)
        if sale_price <= 0:
            continue
        if normal_price < sale_price:
            normal_price = sale_price
        discount_rate = int(row.get('finalDiscount') or row.get('saleRate') or 0)
        if discount_rate == 0 and normal_price > sale_price:
            discount_rate = round((1 - sale_price / normal_price) * 100)
        coupon_rate = int(row.get('couponSaleRate') or 0)

        cat_text = ' '.join(
            str(row.get(k) or '')
            for k in ('displayCategoryDepth1Name', 'displayCategoryDepth2Name', 'displayCategoryDepth3Name')
        )
        full_text = f'{brand} {goods_name} {cat_text}'
        inferred_cat = _infer_category_from_text(full_text, parsed['category'])
        # Match colors on goods_name only so brand names like 코랄리크/블랙야크 never mis-color the garment
        inferred_cols, inferred_hex, color_explicit = _infer_colors_from_text_strict(
            goods_name, parsed['colors'], parsed['hex']
        )

        display_title = f'{brand} {goods_name}' if brand and brand.lower() not in goods_name.lower() else goods_name
        search_q = f'{brand} {re.sub(r"\[.*?\]", "", goods_name).strip()}'.strip()[:70]
        links = build_search_links(search_q, mall or brand)
        product_url = str(row.get('goodsLinkUrl') or '').strip() or f'https://www.musinsa.com/products/{goods_no}'
        if product_url.startswith('/'):
            product_url = f'https://www.musinsa.com{product_url}'
        image_url = str(row.get('thumbnail') or '').strip()
        if image_url.startswith('//'):
            image_url = f'https:{image_url}'

        deals.append({
            'item_no': 0,
            'source_api': 'musinsa',
            'title': display_title,
            'brand': brand,
            'query': search_q,
            'mall': '무신사',
            'category': inferred_cat,
            'colors': inferred_cols,
            'hex': inferred_hex,
            'pattern': parsed['pattern'],
            'normal_price': normal_price,
            'sale_price': sale_price,
            'discount_rate': discount_rate,
            'coupon_rate': coupon_rate,
            'free_shipping': True,
            'product_url': product_url,
            'image_url': image_url,
            '_full_text': full_text,
            '_color_explicit': color_explicit,
            **links,
        })
    return deals


def fetch_kolonmall_shopping_deals(
    query: str,
    parsed: dict[str, Any],
    mall: str = '',
    limit: int = 20,
    timeout: float = 4.8,
) -> list[dict[str, Any]]:
    """Fetch live KolonMall fashion deals (코오롱스포츠·시리즈·나우·커스텀멜로우 등) at 0원."""
    clean_q = ' '.join(str(query or '').split()).strip()
    if not clean_q:
        return []

    url = 'https://www.kolonmall.com/Search?' + urllib.parse.urlencode({'keyword': clean_q})
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml;q=0.9,*/*;q=0.8',
        'Accept-Encoding': 'gzip',
        'Accept-Language': 'ko-KR,ko;q=0.9',
        'Referer': 'https://www.kolonmall.com/',
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        html = _read_http_text(req, timeout=timeout, max_bytes=8_000_000)
    except Exception:
        return []

    cards = re.findall(r'<a data-product-card="true"[^>]*href="(/Product/[^"]+)"[^>]*>(.*?)</a>', html, re.S)
    deals: list[dict[str, Any]] = []
    seen_codes: set[str] = set()
    for href, inner in cards:
        if len(deals) >= limit:
            break
        code = href.split('/Product/', 1)[-1].split('?', 1)[0].strip()
        if not code or code in seen_codes:
            continue
        seen_codes.add(code)

        imgs = re.findall(r'src="(https://images\.kolonmall\.com/[^"]+)"', inner)
        image_url = imgs[0] if imgs else ''
        texts = [_strip_html(t) for t in re.findall(r'>([^<>]+)<', inner)]
        texts = [t for t in texts if t]
        if len(texts) < 3:
            continue

        brand = texts[0]
        item_name = texts[1]
        prices = [_parse_krw_price(t) for t in texts[2:] if '원' in t and _parse_krw_price(t) >= 3000]
        if not prices:
            continue
        sale_price = min(prices)
        normal_price = max(prices)
        disc_match = next((int(re.sub(r'[^0-9]', '', t)) for t in texts[2:] if '%' in t and re.search(r'\d', t)), 0)
        discount_rate = disc_match or (round((1 - sale_price / normal_price) * 100) if normal_price > sale_price else 0)

        full_text = f'{brand} {item_name} {code}'
        inferred_cat = _infer_category_from_text(full_text, parsed['category'])
        inferred_cols, inferred_hex, color_explicit = _infer_colors_from_text_strict(
            item_name, parsed['colors'], parsed['hex']
        )
        display_title = f'{brand} {item_name}' if brand and brand.lower() not in item_name.lower() else item_name
        search_q = f'{brand} {item_name}'.strip()[:70]
        links = build_search_links(search_q, mall or brand)

        deals.append({
            'item_no': 0,
            'source_api': 'kolonmall',
            'title': display_title,
            'brand': brand,
            'query': search_q,
            'mall': '코오롱몰',
            'category': inferred_cat,
            'colors': inferred_cols,
            'hex': inferred_hex,
            'pattern': parsed['pattern'],
            'normal_price': normal_price,
            'sale_price': sale_price,
            'discount_rate': discount_rate,
            'coupon_rate': 0,
            'free_shipping': True,
            'product_url': f'https://www.kolonmall.com{href}',
            'image_url': image_url,
            '_full_text': full_text,
            '_color_explicit': color_explicit,
            **links,
        })
    return deals


def fetch_wconcept_shopping_deals(
    query: str,
    parsed: dict[str, Any],
    mall: str = '',
    limit: int = 16,
    timeout: float = 3.8,
) -> list[dict[str, Any]]:
    """Fetch live W Concept fashion deals when public search payload is available (isolated fail-safe)."""
    clean_q = ' '.join(str(query or '').split()).strip()
    if not clean_q:
        return []
    url = 'https://display.wconcept.co.kr/search?' + urllib.parse.urlencode({'keyword': clean_q})
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
        'Accept-Language': 'ko-KR,ko;q=0.9',
        'Referer': 'https://www.wconcept.co.kr/',
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            html = resp.read(1_200_000).decode('utf-8', errors='replace')
    except Exception:
        return []

    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        return []
    try:
        nd = json.loads(m.group(1))
    except Exception:
        return []

    raw_items: list[dict[str, Any]] = []
    def _walk_wc(obj: Any):
        if len(raw_items) >= limit:
            return
        if isinstance(obj, dict):
            if ('itemCd' in obj or 'productNo' in obj) and ('itemName' in obj or 'productName' in obj) and ('finalPrice' in obj or 'salePrice' in obj or 'customerPrice' in obj):
                raw_items.append(obj)
                return
            for v in obj.values():
                _walk_wc(v)
        elif isinstance(obj, list):
            for it in obj:
                _walk_wc(it)
    _walk_wc(nd.get('props', {}).get('pageProps', {}))

    deals: list[dict[str, Any]] = []
    for row in raw_items[:limit]:
        code = str(row.get('itemCd') or row.get('productNo') or '').strip()
        name = str(row.get('itemName') or row.get('productName') or '').strip()
        if not code or not name:
            continue
        brand = str(row.get('brandNameKr') or row.get('brandNameEn') or 'W컨셉').strip()
        sale_price = _parse_krw_price(row.get('finalPrice') or row.get('salePrice') or row.get('customerPrice') or 0)
        normal_price = _parse_krw_price(row.get('customerPrice') or sale_price)
        if sale_price <= 0:
            continue
        if normal_price < sale_price:
            normal_price = sale_price
        discount_rate = int(row.get('finalDiscountRate') or row.get('discountRate') or 0)
        if discount_rate == 0 and normal_price > sale_price:
            discount_rate = round((1 - sale_price / normal_price) * 100)

        full_text = f'{brand} {name}'
        inferred_cat = _infer_category_from_text(full_text, parsed['category'])
        inferred_cols, inferred_hex, color_explicit = _infer_colors_from_text_strict(
            full_text, parsed['colors'], parsed['hex']
        )
        display_title = f'{brand} {name}' if brand and brand.lower() not in name.lower() else name
        search_q = f'{brand} {name}'.strip()[:70]
        links = build_search_links(search_q, mall or brand)
        img = str(row.get('imageUrlMobile') or row.get('imageUrl') or '').strip()
        if img.startswith('//'):
            img = f'https:{img}'

        deals.append({
            'item_no': 0,
            'source_api': 'wconcept',
            'title': display_title,
            'brand': brand,
            'query': search_q,
            'mall': 'W컨셉',
            'category': inferred_cat,
            'colors': inferred_cols,
            'hex': inferred_hex,
            'pattern': parsed['pattern'],
            'normal_price': normal_price,
            'sale_price': sale_price,
            'discount_rate': discount_rate,
            'coupon_rate': 0,
            'free_shipping': False,
            'product_url': f'https://www.wconcept.co.kr/Product/{code}',
            'image_url': img,
            '_full_text': full_text,
            '_color_explicit': color_explicit,
            **links,
        })
    return deals


def fetch_serper_shopping_deals(
    query: str,
    parsed: dict[str, Any],
    mall: str = '',
    limit: int = 25,
    timeout: float = 4.8,
) -> list[dict[str, Any]]:
    """Query Google Shopping via Serper.dev (gl=kr, hl=ko) when SERPER_API_KEY is set in `.env`."""
    from server.llm_client import load_dotenv

    load_dotenv()
    api_key = os.environ.get('SERPER_API_KEY', '').strip()
    if not api_key:
        return []

    clean_q = ' '.join(str(query or '').split()).strip()
    if not clean_q:
        return []

    body = json.dumps({
        'q': clean_q,
        'gl': 'kr',
        'hl': 'ko',
        'num': min(40, max(limit, 25)),
    }).encode('utf-8')
    headers = {
        'X-API-KEY': api_key,
        'Content-Type': 'application/json',
        'Accept': 'application/json',
        'User-Agent': 'FITSCENE/1.0',
    }
    try:
        req = urllib.request.Request('https://google.serper.dev/shopping', data=body, headers=headers, method='POST')
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode('utf-8', errors='replace'))
    except Exception:
        return []

    deals: list[dict[str, Any]] = []
    for row in (data.get('shopping') or []):
        if not isinstance(row, dict):
            continue
        title = _strip_html(str(row.get('title') or ''))
        if not title:
            continue
        sale_price = _parse_krw_price(row.get('price'))
        if sale_price <= 0:
            continue
        normal_price = _parse_krw_price(row.get('originalPrice') or row.get('oldPrice') or sale_price)
        if normal_price < sale_price:
            normal_price = sale_price
        discount_rate = round((1 - sale_price / normal_price) * 100) if normal_price > sale_price else 0

        source_mall = str(row.get('source') or '').strip() or '구글 쇼핑'
        brand = str(row.get('brand') or '').strip() or source_mall
        full_text = f'{brand} {title} {source_mall}'
        inferred_cat = _infer_category_from_text(full_text, parsed['category'])
        inferred_cols, inferred_hex, color_explicit = _infer_colors_from_text_strict(
            title, parsed['colors'], parsed['hex']
        )
        search_q = title[:70]
        links = build_search_links(search_q, mall or source_mall)
        delivery = str(row.get('delivery') or '')

        deals.append({
            'item_no': 0,
            'source_api': 'serper',
            'title': title,
            'brand': brand,
            'query': search_q,
            'mall': source_mall,
            'category': inferred_cat,
            'colors': inferred_cols,
            'hex': inferred_hex,
            'pattern': parsed['pattern'],
            'normal_price': normal_price,
            'sale_price': sale_price,
            'discount_rate': discount_rate,
            'coupon_rate': 0,
            'free_shipping': ('무료' in delivery or 'free' in delivery.lower()),
            'product_url': str(row.get('link') or '').strip() or links['google_shopping_url'],
            'image_url': str(row.get('imageUrl') or '').strip(),
            '_full_text': full_text,
            '_color_explicit': color_explicit,
            **links,
        })
    return deals


def fetch_elevenst_shopping_deals(
    query: str,
    parsed: dict[str, Any],
    mall: str = '',
    limit: int = 20,
    timeout: float = 4.5,
) -> list[dict[str, Any]]:
    """Query optional 11st official Open API when ELEVENST_API_KEY is set in `.env`."""
    from server.llm_client import load_dotenv

    load_dotenv()
    api_key = os.environ.get('ELEVENST_API_KEY', '').strip()
    if not api_key:
        return []

    clean_q = ' '.join(str(query or '').split()).strip()
    if not clean_q:
        return []

    url = 'https://openapi.11st.co.kr/openapi/OpenApiService.tmall?' + urllib.parse.urlencode({
        'key': api_key,
        'apiCode': 'ProductSearch',
        'keyword': clean_q,
        'pageSize': str(min(30, max(limit, 15))),
        'sortCd': 'CP',
    })
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'FITSCENE/1.0'})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read()
        try:
            xml_text = raw_bytes.decode('euc-kr')
        except Exception:
            xml_text = raw_bytes.decode('utf-8', errors='replace')
        root = ET.fromstring(xml_text)
    except Exception:
        return []

    deals: list[dict[str, Any]] = []
    for prod in root.findall('.//Product'):
        title = _strip_html(prod.findtext('ProductName') or '')
        if not title:
            continue
        sale_price = _parse_krw_price(prod.findtext('SalePrice') or prod.findtext('ProductPrice'))
        normal_price = _parse_krw_price(prod.findtext('ProductPrice') or sale_price)
        if sale_price <= 0:
            continue
        if normal_price < sale_price:
            normal_price = sale_price
        discount_rate = round((1 - sale_price / normal_price) * 100) if normal_price > sale_price else 0
        seller = (prod.findtext('SellerNick') or prod.findtext('Seller') or '11번가').strip()
        delivery = (prod.findtext('Delivery') or '').strip()
        img = (prod.findtext('ProductImage300') or prod.findtext('ProductImage250') or prod.findtext('ProductImage') or '').strip()
        link = (prod.findtext('DetailPageUrl') or '').strip()

        full_text = f'{seller} {title}'
        inferred_cat = _infer_category_from_text(full_text, parsed['category'])
        inferred_cols, inferred_hex, color_explicit = _infer_colors_from_text_strict(
            full_text, parsed['colors'], parsed['hex']
        )
        search_q = title[:70]
        links = build_search_links(search_q, mall or '11번가')

        deals.append({
            'item_no': 0,
            'source_api': '11st',
            'title': title,
            'brand': seller,
            'query': search_q,
            'mall': '11번가',
            'category': inferred_cat,
            'colors': inferred_cols,
            'hex': inferred_hex,
            'pattern': parsed['pattern'],
            'normal_price': normal_price,
            'sale_price': sale_price,
            'discount_rate': discount_rate,
            'coupon_rate': 0,
            'free_shipping': '무료' in delivery,
            'product_url': link or links['mall_search_url'],
            'image_url': img,
            '_full_text': full_text,
            '_color_explicit': color_explicit,
            **links,
        })
    return deals


def fetch_29cm_shopping_deals(
    query: str,
    parsed: dict[str, Any],
    mall: str = '',
    limit: int = 20,
    timeout: float = 5.0,
) -> list[dict[str, Any]]:
    """Fetch live 29CM fashion deals with regular price, coupon final price, free shipping, and catalog URL."""
    clean_q = ' '.join(str(query or '').split()).strip()
    if not clean_q:
        return []

    search_queries: list[str] = [clean_q]
    if parsed.get('model_code') and parsed['model_code'] not in clean_q.upper():
        search_queries.insert(0, parsed['model_code'])
    broad = ' '.join(p for p in [parsed['mall'], parsed['mentioned_noun'] or parsed['category']] if p).strip()
    if broad and broad != clean_q:
        search_queries.append(broad)
    if parsed['mentioned_noun'] and parsed['mentioned_noun'] not in search_queries:
        search_queries.append(parsed['mentioned_noun'])

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36',
        'Accept': 'application/json',
        'Referer': 'https://search.29cm.co.kr/',
    }
    raw_items: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    for sq in search_queries:
        if len(raw_items) >= max(limit, 20):
            break
        url = (
            'https://search-api.29cm.co.kr/api/v4/products?'
            + urllib.parse.urlencode({'keyword': sq, 'limit': str(max(limit, 22)), 'offset': '0', 'sort': 'RECOMMEND'})
        )
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode('utf-8', errors='replace'))
            for row in (data.get('data') or []):
                if not isinstance(row, dict) or row.get('isSoldOut'):
                    continue
                item_no = int(row.get('itemNo') or 0)
                if not item_no or item_no in seen_ids:
                    continue
                seen_ids.add(item_no)
                raw_items.append(row)
        except Exception:
            continue

    deals: list[dict[str, Any]] = []
    for row in raw_items:
        item_no = int(row.get('itemNo') or 0)
        item_name = str(row.get('itemName') or '').strip()
        brand_kor = str(row.get('frontBrandNameKor') or '').strip()
        brand_eng = str(row.get('frontBrandNameEng') or '').strip()
        brand = brand_kor or brand_eng or parsed['mall'] or '29CM'
        sale_v2 = row.get('saleInfoV2') if isinstance(row.get('saleInfoV2'), dict) else {}

        normal_price = int(sale_v2.get('consumerPrice') or row.get('consumerPrice') or 0)
        final_price = int(sale_v2.get('totalSellPrice') or sale_v2.get('sellPrice') or row.get('lastSalePrice') or normal_price)
        if final_price <= 0:
            continue
        if normal_price < final_price:
            normal_price = final_price
        discount_rate = int(sale_v2.get('totalSaleRate') or row.get('lastSalePercent') or 0)
        if discount_rate == 0 and normal_price > final_price:
            discount_rate = round((1 - final_price / normal_price) * 100)
        coupon_rate = int(sale_v2.get('couponSaleRate') or 0)

        cat_info = ' '.join(
            f'{c.get("categoryMediumName", "")} {c.get("categorySmallName", "")}'
            for c in (row.get('frontCategoryInfo') or [])
            if isinstance(c, dict)
        )
        full_text = f'{brand_kor} {brand_eng} {item_name} {cat_info}'
        inferred_cat = _infer_category_from_text(full_text, parsed['category'])
        inferred_cols, inferred_hex, color_explicit = _infer_colors_from_text_strict(
            item_name, parsed['colors'], parsed['hex']
        )

        display_title = f'{brand} {item_name}' if brand and brand.lower() not in item_name.lower() else item_name
        search_q = f'{brand} {re.sub(r"\[.*?\]", "", item_name).strip()}'.strip()[:70]
        links = build_search_links(search_q, mall or brand)
        product_url = f'https://product.29cm.co.kr/catalog/{item_no}'
        img_path = str(row.get('imageUrl') or '').strip()
        image_url = (
            img_path if img_path.startswith('http')
            else (f'https://img.29cm.co.kr{img_path}?width=480' if img_path.startswith('/') else '')
        )

        deals.append({
            'item_no': item_no,
            'source_api': '29cm',
            'title': display_title,
            'brand': brand,
            'query': search_q,
            'mall': '29CM',
            'category': inferred_cat,
            'colors': inferred_cols,
            'hex': inferred_hex,
            'pattern': parsed['pattern'],
            'normal_price': normal_price,
            'sale_price': final_price,
            'discount_rate': discount_rate,
            'coupon_rate': coupon_rate,
            'free_shipping': bool(row.get('isFreeShipping')),
            'product_url': product_url,
            'image_url': image_url,
            '_full_text': full_text,
            '_color_explicit': color_explicit,
            **links,
        })
    return deals


def _is_mismatched_noise_item(title_and_cats: str, parsed: dict[str, Any], raw_query: str) -> bool:
    """Layer 2 filter: reject mismatched accessories, kids, used/refurbished/rental items."""
    low = title_and_cats.lower()
    q_low = raw_query.lower()

    if not parsed.get('explicit_kids') and any(k in low for k in KIDS_NOISE_KEYWORDS):
        return True
    if not parsed.get('explicit_used') and any(k in low for k in USED_NOISE_KEYWORDS):
        return True
    if not parsed.get('explicit_accessory'):
        for kw in ACCESSORY_NOISE_KEYWORDS:
            if kw in low and kw not in q_low:
                return True

    # Cross-category guard: e.g. searching for knit/shirt/jacket shouldn't return shoes/pants
    target_cat = parsed.get('category', '')
    if target_cat in ('긴팔', '반팔', '아우터') and parsed.get('has_explicit_category'):
        if any(k in low for k in ('스니커즈', '운동화', '로퍼', '부츠', '슬리퍼', '샌들')) and not any(k in low for k in ('니트', '셔츠', '자켓', '재킷', '코트', '패딩', '바람막이', '티셔츠', '후드', '맨투맨', '가디건')):
            return True
    if target_cat == '신발' and parsed.get('has_explicit_category'):
        if any(k in low for k in ('티셔츠', '맨투맨', '후드티', '슬랙스', '청바지', '니트', '코트')) and not any(k in low for k in ('신발', '운동화', '스니커즈', '로퍼', '부츠', '더비', '삼바', '가젤', '에어포스', '러닝화')):
            return True
    return False


def filter_and_rank_deals(
    raw_deals: list[dict[str, Any]],
    query: str,
    parsed: dict[str, Any],
    limit: int = 10,
) -> list[dict[str, Any]]:
    """3-Layer Precision Filter:
    1) Structured intent match (model code, brand, item noun, color, category)
    2) Category mismatch accessory / kids / used / rental exclusion
    3) Anti-bait price filter (< 35% of candidate median price removed) + lowest-price sort
    """
    if not raw_deals:
        return []

    clean_q = ' '.join(str(query or '').split()).strip()
    req_tokens = [t.lower() for t in re.split(r'[\s,/]+', clean_q) if len(t) >= 2 and t.lower() not in ('무신사', '29cm', '네이버', '최저가', '할인')]
    req_brand = str(parsed.get('brand') or parsed.get('mall') or '').lower()
    if req_brand in ('무신사', '29cm', 'w컨셉', '네이버쇼핑', '지그재그'):
        req_brand = ''
    req_code = str(parsed.get('model_code') or '').lower()
    req_noun = str(parsed.get('mentioned_noun') or '').lower()
    req_colors = set(parsed.get('colors') or [])
    req_cat = parsed.get('category', '')

    scored: list[dict[str, Any]] = []
    for item in raw_deals:
        d = dict(item)
        price = int(d.get('sale_price') or 0)
        if price < 3000:
            continue
        full_text = str(d.get('_full_text') or f'{d.get("brand", "")} {d.get("title", "")}')
        if _is_mismatched_noise_item(full_text, parsed, clean_q):
            continue

        lower_full = full_text.lower()
        lower_title = str(d.get('title') or '').lower()
        rel = 0
        code_hit = False
        if req_code and req_code in lower_full:
            rel += 65
            code_hit = True
        if req_brand and (req_brand in str(d.get('brand') or '').lower() or req_brand in lower_title):
            rel += 26
        if req_noun and req_noun in lower_full:
            rel += 22
        for tok in req_tokens:
            if tok in lower_title:
                rel += 12
            elif tok in lower_full:
                rel += 7
        if any(c in req_colors for c in (d.get('colors') or [])):
            rel += 9
        if d.get('category') == req_cat:
            rel += 12

        d['_rel'] = rel
        d['_code_hit'] = code_hit
        scored.append(d)

    if not scored:
        return []

    # Layer 1 narrowing: if exact model code matched on any items, keep exact code matches first
    code_matches = [d for d in scored if d['_code_hit']]
    pool = code_matches if code_matches else scored

    # If user requested a specific brand (e.g. 나이키, 아디다스) and genuine brand matches exist, keep only brand matches
    if req_brand:
        brand_aliases = {req_brand}
        for alias, canon in MALL_ALIASES.items():
            if canon.lower() == req_brand:
                brand_aliases.add(alias.lower())
        brand_hits = [
            d for d in pool
            if any(a in str(d.get('brand') or '').lower() or a in str(d.get('title') or '').lower() for a in brand_aliases)
        ]
        if brand_hits:
            pool = brand_hits

    max_rel = max(d['_rel'] for d in pool)
    relevant = [d for d in pool if d['_rel'] >= max(0, max_rel - 28)] or pool

    # Layer 3: Anti-bait price filter (drop listings below 35% of candidate median price)
    if len(relevant) >= 3:
        med_price = statistics.median(d['sale_price'] for d in relevant)
        min_legit_price = med_price * 0.35
        legit = [d for d in relevant if d['sale_price'] >= min_legit_price]
        if legit:
            relevant = legit

    # Deduplicate same (mall, normalized title, sale_price) AND cross-mall near-identical (same title & same price)
    deduped: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, int]] = set()
    relevant.sort(key=lambda d: (d['sale_price'], -d.get('discount_rate', 0), -d['_rel']))
    for d in relevant:
        norm_title = re.sub(r'[^a-z0-9가-힣]', '', str(d.get('title') or '').lower())[:36]
        key = (str(d.get('mall') or '').lower(), norm_title, int(d['sale_price']))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(d)

    # Multi-mall balanced selection: keep #1 true lowest-price deal first, and mix available malls cleanly
    explicit_mall = str(parsed.get('mall') or '').strip()
    explicit_mall_only = explicit_mall in ('무신사', '29CM', 'W컨셉', '코오롱몰', '11번가')
    distinct_malls = {str(d.get('mall') or '').strip() for d in deduped if d.get('mall')}

    if not explicit_mall_only and len(distinct_malls) >= 2 and limit <= 12:
        max_per_mall = 2 if len(distinct_malls) >= 3 else 3
        chosen: list[dict[str, Any]] = []
        overflow: list[dict[str, Any]] = []
        mall_counts: dict[str, int] = {}
        # Guarantee at least one representative from each distinct mall that has competitive pricing (<= 2.6x min)
        global_min = deduped[0]['sale_price']
        picked_ids: set[int] = set()
        # First pass: lowest price overall + diverse mall leaders
        for idx, d in enumerate(deduped):
            m_name = str(d.get('mall') or '').strip()
            if idx == 0:
                chosen.append(d)
                picked_ids.add(idx)
                mall_counts[m_name] = 1
            elif mall_counts.get(m_name, 0) == 0 and d['sale_price'] <= global_min * 3.2 and len(chosen) < min(limit, 4):
                chosen.append(d)
                picked_ids.add(idx)
                mall_counts[m_name] = 1
        # Second pass: fill remaining slots in strict lowest-price order respecting per-mall cap
        for idx, d in enumerate(deduped):
            if idx in picked_ids:
                continue
            m_name = str(d.get('mall') or '').strip()
            if len(chosen) < limit and mall_counts.get(m_name, 0) < max_per_mall:
                chosen.append(d)
                picked_ids.add(idx)
                mall_counts[m_name] = mall_counts.get(m_name, 0) + 1
            else:
                overflow.append(d)
        while len(chosen) < limit and overflow:
            chosen.append(overflow.pop(0))
        chosen.sort(key=lambda d: (d['sale_price'], -d.get('discount_rate', 0)))
        top_deals = chosen[:limit]
    else:
        top_deals = deduped[:limit]

    if top_deals:
        min_price = min(d['sale_price'] for d in top_deals)
        for d in top_deals:
            d['is_lowest_price'] = (d['sale_price'] == min_price)
            d.pop('_rel', None)
            d.pop('_code_hit', None)
            d.pop('_full_text', None)
    return top_deals


def fetch_live_shopping_deals(
    query: str,
    mall: str = '',
    category: str = '',
    limit: int = 12,
    timeout: float = 5.5,
    enrich_colors: bool = True,
) -> list[dict[str, Any]]:
    """Query Korean fashion malls in parallel (무신사·29CM·코오롱몰·W컨셉) + Google Shopping(Serper) + 11st(optional)."""
    clean_q = ' '.join(str(query or '').split()).strip()
    if not clean_q:
        return []
    parsed = _parse_user_intent(clean_q, mall, category)

    tasks: list[tuple[str, Any, tuple[Any, ...]]] = [
        ('musinsa', fetch_musinsa_shopping_deals, (clean_q, parsed, mall, max(limit * 2, 22), min(timeout, 4.8))),
        ('29cm', fetch_29cm_shopping_deals, (clean_q, parsed, mall, max(limit * 2, 20), min(timeout, 4.8))),
        ('kolonmall', fetch_kolonmall_shopping_deals, (clean_q, parsed, mall, max(limit * 2, 18), min(timeout, 4.8))),
        ('wconcept', fetch_wconcept_shopping_deals, (clean_q, parsed, mall, 14, min(timeout, 3.6))),
    ]
    if serper_shopping_configured():
        tasks.append(('serper', fetch_serper_shopping_deals, (clean_q, parsed, mall, max(limit * 2, 25), min(timeout, 4.8))))
    if elevenst_configured():
        tasks.append(('11st', fetch_elevenst_shopping_deals, (clean_q, parsed, mall, 20, min(timeout, 4.5))))

    combined: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futs = [pool.submit(fn, *args) for _, fn, args in tasks]
        for fut in futs:
            try:
                res = fut.result(timeout=timeout + 1.0)
                if res:
                    combined.extend(res)
            except Exception:
                continue

    ranked = filter_and_rank_deals(combined, clean_q, parsed, limit=limit)
    if enrich_colors and ranked:
        enrich_deals_color_from_thumbnails(ranked, max_items=min(6, len(ranked)))
    for d in ranked:
        d.pop('_color_explicit', None)
    return ranked


def _parse_user_intent(prompt: str, explicit_mall: str = '', explicit_category: str = '') -> dict[str, Any]:
    text = prompt.strip()
    lower = text.lower()

    mall = explicit_mall.strip()
    if not mall or mall == '전체':
        mall = ''
        for alias, canonical in MALL_ALIASES.items():
            if alias in lower:
                mall = canonical
                break

    brand = mall if mall in BRAND_SITES else ''
    model_code = _extract_model_code(text)

    category = explicit_category.strip()
    has_explicit_category = bool(category and category != '자동')
    if not category or category == '자동':
        category = '아우터'
        for kws, cat, _ in CATEGORY_KEYWORDS:
            if any(k in lower for k in kws):
                category = cat
                has_explicit_category = True
                break

    colors: list[str] = []
    primary_hex = '#222428'
    for kws, cname, chex in COLOR_MAP:
        if any(k in lower for k in kws):
            if cname not in colors:
                colors.append(cname)
                if len(colors) == 1:
                    primary_hex = chex

    mood = '미니멀'
    for m in MOOD_TEMPLATES:
        if m in text:
            mood = m
            break
    if not colors:
        cname, chex = MOOD_TEMPLATES[mood]['default_color']
        colors = [cname]
        primary_hex = chex

    pattern = '무지'
    for pat in ['체크', '줄무늬', '스트라이프', '도트', '꽃무늬', '그래픽']:
        if pat in text:
            pattern = '줄무늬' if pat == '스트라이프' else pat
            break

    specific_nouns = [
        '더플 코트', '발마칸 코트', '트렌치 코트', '맥코트', '코트', '블레이저', '재킷', '자켓', '바람막이', '윈드브레이커', '트랙탑', '져지', '패딩', '가디건',
        '옥스포드 셔츠', '체크 셔츠', '셔츠', '니트', '스웨터', '맨투맨', '후드티', '후드', '반팔 티셔츠', '티셔츠',
        '트랙팬츠', '조거팬츠', '슬랙스', '와이드 팬츠', '청바지', '데님', '치노 팬츠', '반바지', '버뮤다 쇼츠',
        '롱 스커트', '미디 스커트', '스커트', '치마', '로퍼', '더비 슈즈', '러닝화', '에어포스', '삼바', '가젤', '스니커즈', '운동화',
    ]
    mentioned_noun = next((n for n in specific_nouns if n in text), '')

    return {
        'mall': mall,
        'brand': brand,
        'model_code': model_code,
        'category': category,
        'has_explicit_category': has_explicit_category,
        'colors': colors[:2],
        'hex': primary_hex,
        'mood': mood,
        'pattern': pattern,
        'mentioned_noun': mentioned_noun,
        'explicit_accessory': any(k in lower for k in ACCESSORY_NOISE_KEYWORDS),
        'explicit_kids': any(k in lower for k in KIDS_NOISE_KEYWORDS),
        'explicit_used': any(k in lower for k in USED_NOISE_KEYWORDS),
    }


def _extract_json_block(text: str) -> dict | None:
    cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
    fence = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', cleaned, flags=re.DOTALL)
    candidate = fence.group(1) if fence else cleaned
    start = candidate.find('{')
    end = candidate.rfind('}')
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(candidate[start:end + 1])
    except json.JSONDecodeError:
        return None


def _call_local_qwen(
    llm_info: dict[str, Any],
    prompt: str,
    parsed: dict[str, Any],
    wardrobe_summary: str,
) -> dict | None:
    system_msg = (
        '너는 한국어 패션 스타일리스트다. 사용자 요청(무드·쇼핑몰·의류 종류)과 보유 옷장을 참고해 '
        '구글 검색에 바로 쓸 수 있는 구체적인 추천 아이템 Top 5를 JSON으로만 출력해라. 설명 문장은 JSON 밖으로 쓰지 마라.\n'
        'JSON 형식:\n'
        '{"style_summary":"한 줄 스타일링 제안","top5":[{"title":"상품 스타일명","query":"구글 검색어","category":"아우터|긴팔|반팔|긴바지|반바지|치마|신발","colors":["검정"],"pattern":"무지|체크|줄무늬|도트|꽃무늬|그래픽","reason":"추천 이유 한 문장"}]}'
    )
    user_msg = (
        f'요청: {prompt}\n'
        f'쇼핑몰: {parsed["mall"] or "자유"}\n'
        f'선호 의류군: {parsed["category"]}\n'
        f'보유 옷장 요약: {wardrobe_summary or "기본 뉴트럴 옷장"}\n'
        '서로 다른 핏/소재/디테일의 Top 5를 반환해.'
    )
    payload = {
        'model': llm_info['model'],
        'temperature': 0.45,
        'max_tokens': 700,
        'messages': [
            {'role': 'system', 'content': system_msg},
            {'role': 'user', 'content': user_msg},
        ],
    }
    resp = _http_json(f'{llm_info["base_url"]}/v1/chat/completions', payload=payload, timeout=45.0)
    if not isinstance(resp, dict):
        return None
    choices = resp.get('choices') or []
    if not choices:
        return None
    content = choices[0].get('message', {}).get('content', '')
    return _extract_json_block(content)


def _rule_top5(prompt: str, parsed: dict[str, Any]) -> dict[str, Any]:
    mood = parsed['mood']
    template = MOOD_TEMPLATES.get(mood, MOOD_TEMPLATES['미니멀'])
    cat = parsed['category']
    mall = parsed['mall']
    colors = parsed['colors']
    color_word = colors[0].replace(' 계열', '')
    pat = parsed['pattern']
    pat_word = '' if pat == '무지' else pat

    subtypes = list(CATEGORY_SUBTYPES.get(cat, CATEGORY_SUBTYPES['아우터']))
    if parsed['mentioned_noun']:
        # Put the user's exact requested noun first, then complementary variants
        noun = parsed['mentioned_noun']
        subtypes = [noun] + [s for s in subtypes if noun not in s][:4]

    alt_tones = [
        (colors, parsed['hex'], color_word),
        (['검정'], '#222428', '블랙'),
        (['베이지'], '#c8b694', '베이지'),
        (['회색'], '#8b8d92', '차콜 그레이'),
        (['파란 계열'], '#263953', '네이비'),
    ]

    top5 = []
    for idx in range(5):
        adj = template['adjectives'][idx % len(template['adjectives'])]
        subtype = subtypes[idx % len(subtypes)]
        c_list, c_hex, c_word = alt_tones[0] if idx < 3 else alt_tones[idx % len(alt_tones)]
        brand_prefix = f'{mall} ' if mall and mall not in subtype else ''
        title = ' '.join(part for part in [brand_prefix.strip(), adj, c_word, pat_word, subtype] if part)
        query = ' '.join(part for part in [brand_prefix.strip(), c_word, adj, pat_word, subtype] if part)
        links = build_search_links(query, mall)
        top5.append({
            'rank': idx + 1,
            'title': title,
            'query': query,
            'mall': mall or '구글 쇼핑',
            'category': cat,
            'colors': c_list,
            'hex': c_hex,
            'pattern': pat,
            'reason': f'{template["reason"]} ({subtype} 실루엣 추천)',
            **links,
        })

    mall_label = f'{mall} 기준 ' if mall else ''
    return {
        'style_summary': f'{mall_label}{mood} 무드의 {color_word} {cat} 중심으로, 기존 옷장과 매칭하기 좋은 검색 Top 5를 정리했어요.',
        'top5': top5,
    }


VALID_CATEGORIES = {'긴팔', '반팔', '긴바지', '반바지', '치마', '아우터', '신발'}
VALID_PATTERNS = {'무지', '체크', '줄무늬', '도트', '꽃무늬', '그래픽'}
COLOR_HEX_BY_NAME = {
    '파란 계열': '#263953',
    '빨간 계열': '#9c4b43',
    '초록 계열': '#77816a',
    '베이지': '#c9b895',
    '흰색': '#efeee6',
    '검정': '#222428',
    '회색': '#8b8d92',
    '분홍 계열': '#ce9ca5',
}


def _format_deal_reason(deal: dict[str, Any], mood: str = '') -> str:
    parts: list[str] = []
    if deal.get('is_lowest_price'):
        parts.append('검색 결과 최저가')
    if deal.get('discount_rate', 0) > 0:
        coupon_txt = f' (쿠폰 {deal["coupon_rate"]}% 포함)' if deal.get('coupon_rate', 0) > 0 else ''
        parts.append(f'정가 {deal["normal_price"]:,}원 → {deal["sale_price"]:,}원 ({deal["discount_rate"]}% 할인{coupon_txt})')
    elif deal.get('sale_price', 0) > 0:
        parts.append(f'판매가 {deal["sale_price"]:,}원')
    if deal.get('free_shipping'):
        parts.append('무료배송')
    return ' · '.join(parts) if parts else f'{mood or "추천"} 무드에 맞춘 쇼핑몰 바로가기 상품이에요'


def search_shopping_deals_for_chat(
    query: str,
    mall: str = '',
    category: str = '',
    limit: int = 3,
) -> dict[str, Any]:
    """Fast real-time shopping deal lookup for voice & text chat (returns clickable mall & lowest-price links)."""
    clean_q = ' '.join(str(query or '').split()).strip()
    parsed = _parse_user_intent(clean_q, mall, category)
    live = fetch_live_shopping_deals(clean_q, parsed['mall'], parsed['category'], limit=max(limit, 5), timeout=4.5)
    deals: list[dict[str, Any]] = []
    if live:
        for idx, d in enumerate(live[:limit], 1):
            deals.append({
                'rank': idx,
                **d,
                'reason': _format_deal_reason(d, parsed['mood']),
            })
    else:
        fallback = _rule_top5(clean_q, parsed)
        for d in fallback['top5'][:limit]:
            deals.append({
                **d,
                'brand': parsed['mall'] or d.get('mall', '쇼핑몰'),
                'normal_price': 0,
                'sale_price': 0,
                'discount_rate': 0,
                'coupon_rate': 0,
                'free_shipping': False,
                'is_lowest_price': False,
                'product_url': d.get('mall_search_url') or d.get('google_shopping_url'),
            })
    prices = [d['sale_price'] for d in deals if d.get('sale_price', 0) > 0]
    discounts = [d['discount_rate'] for d in deals if d.get('discount_rate', 0) > 0]
    return {
        'query': clean_q,
        'live_count': len(live),
        'lowest_price': min(prices) if prices else 0,
        'max_discount': max(discounts) if discounts else 0,
        'deals': deals,
    }


def curate_style_top5(
    prompt: str,
    mall: str = '',
    category: str = '',
    wardrobe_items: list[dict] | None = None,
) -> dict[str, Any]:
    """Curate Top 5 real shopping deals (discount & lowest-price aware) + LLM styling curation at 0원."""
    from server.llm_client import call_llm_json, llm_status

    started = time.perf_counter()
    parsed = _parse_user_intent(prompt, mall, category)
    status = llm_status()

    owned_names = {
        str(g.get('name') or '').strip().lower()
        for g in (wardrobe_items or [])
        if g.get('owned', True) and g.get('name')
    }
    wardrobe_summary = ', '.join(
        f'{g.get("name", "")}({g.get("category", "")})'
        for g in (wardrobe_items or [])[:8]
        if g.get('owned', True)
    )

    used_engine = 'rule-fallback'
    model_name = '실시간 최저가 분석'
    style_summary = ''
    top5: list[dict[str, Any]] = []

    # 1. Fetch LIVE real shopping products with real prices, coupon discounts, and direct links (0원)
    live_deals = fetch_live_shopping_deals(prompt, parsed['mall'], parsed['category'], limit=10, timeout=5.5)

    if live_deals:
        used_engine = 'live-deal-search (멀티 패션몰 최저가 비교)'
        model_name = '실시간 다중 쇼핑몰 최저가 검색'
        selected = live_deals[:5]

        # Optional LLM 1-line styling & deal commentary strictly grounded on these real products
        llm_notes: dict[int, str] = {}
        if status['available']:
            deal_lines = '\n'.join(
                f'{idx}. [{d["brand"]}] {d["title"]} | 정가 {d["normal_price"]:,}원 -> 최종가 {d["sale_price"]:,}원 ({d["discount_rate"]}% 할인)'
                for idx, d in enumerate(selected, 1)
            )
            sys_msg = (
                '너는 한국어 패션 최저가 쇼핑 큐레이터다. 아래 [실제 검색된 상품 5개]만 보고 '
                '전체 한 줄 요약과 각 상품(1~5번)의 코디·가성비 한 줄 추천 이유를 JSON으로 출력해라.\n'
                '절대 새 상품을 지어내거나 사용자 보유 옷장을 상품 목록으로 쓰지 마라.\n'
                'JSON: {"style_summary":"할인율·최저가 관점 한 줄 요약","reasons":["1번 이유","2번 이유","3번 이유","4번 이유","5번 이유"]}'
            )
            user_msg = (
                f'검색어: {prompt}\n'
                f'사용자 옷장 참고(어울림 설명용): {wardrobe_summary or "기본 캐주얼 옷장"}\n'
                f'[실제 검색된 상품 5개]\n{deal_lines}'
            )
            llm_data, engine_label = call_llm_json(sys_msg, user_msg, max_tokens=450)
            if isinstance(llm_data, dict):
                used_engine = f'실시간 최저가 + {engine_label}'
                model_name = used_engine
                style_summary = str(llm_data.get('style_summary') or '').strip()
                if isinstance(llm_data.get('reasons'), list):
                    for idx, txt in enumerate(llm_data['reasons'][:5], 1):
                        if str(txt).strip():
                            llm_notes[idx] = str(txt).strip()

        lowest = min(d['sale_price'] for d in selected)
        max_disc = max(d['discount_rate'] for d in selected)
        if not style_summary:
            disc_txt = f'최대 {max_disc}% 할인 적용, ' if max_disc > 0 else ''
            style_summary = f'"{prompt}" 실시간 검색 결과 {disc_txt}최저가 {lowest:,}원부터 할인율·가격순으로 Top {len(selected)}을 정리했어요.'

        for idx, d in enumerate(selected, 1):
            base_deal_txt = _format_deal_reason(d, parsed['mood'])
            reason = llm_notes.get(idx) or base_deal_txt
            top5.append({
                'rank': idx,
                'item_no': d['item_no'],
                'title': d['title'],
                'brand': d['brand'],
                'query': d['query'],
                'mall': d['mall'] or parsed['mall'] or '쇼핑몰',
                'category': d['category'],
                'colors': d['colors'],
                'hex': d['hex'],
                'pattern': d['pattern'],
                'normal_price': d['normal_price'],
                'sale_price': d['sale_price'],
                'discount_rate': d['discount_rate'],
                'coupon_rate': d['coupon_rate'],
                'free_shipping': d['free_shipping'],
                'is_lowest_price': d['is_lowest_price'],
                'product_url': d['product_url'],
                'image_url': d['image_url'],
                'reason': reason,
                'google_search_url': d['google_search_url'],
                'google_shopping_url': d['google_shopping_url'],
                'naver_lowest_url': d['naver_lowest_url'],
                'mall_search_url': d['mall_search_url'],
            })

    # 2. If fewer than 5 live products (e.g. offline/niche query), use Gemini for real market products (NEVER wardrobe items!)
    if len(top5) < 5 and status['available']:
        system_msg = (
            '너는 한국어 패션 쇼핑 큐레이터다. 사용자가 검색한 브랜드·아이템(예: 나이키 블랙 바람막이)에 정확히 맞는 '
            '실제 쇼핑몰에서 살 수 있는 구체적인 상품 Top 5를 JSON으로만 출력해라.\n'
            '매우 중요: 사용자의 [보유 옷장]에 이미 있는 옷 이름은 절대 Top 5 상품명(title)으로 넣지 마라! '
            '오직 새로 구매할 대상 아이템(사용자가 검색한 브랜드·종류·색상) 5종만 제안해라.\n'
            'JSON 형식:\n'
            '{"style_summary":"한 줄 스타일링 제안","top5":[{"title":"실제 구매할 상품명(브랜드+모델/스타일)","query":"구글/네이버 최저가 검색어","category":"아우터|긴팔|반팔|긴바지|반바지|치마|신발","colors":["검정"],"pattern":"무지|체크|줄무늬|도트|꽃무늬|그래픽","reason":"추천 이유 한 문장"}]}'
        )
        user_msg = (
            f'구매 검색어: {prompt}\n'
            f'브랜드/쇼핑몰: {parsed["mall"] or "자유"}\n'
            f'목표 의류 종류: {parsed["category"]}\n'
            f'이미 가진 옷장(여기에 있는 옷은 추천 목록에 넣지 말고, 매칭 참고만 할 것): {wardrobe_summary or "기본 옷장"}\n'
            '서로 다른 모델·핏·디테일의 실제 구매 후보 Top 5를 반환해.'
        )
        llm_data, engine_label = call_llm_json(system_msg, user_msg, max_tokens=700)
        if isinstance(llm_data, dict) and isinstance(llm_data.get('top5'), list) and len(llm_data['top5']) >= 1:
            if not live_deals:
                used_engine = engine_label
                model_name = engine_label
            if not style_summary:
                style_summary = str(llm_data.get('style_summary') or '').strip()
            existing_titles = {x['title'].lower() for x in top5}
            for item in llm_data['top5']:
                if len(top5) >= 5 or not isinstance(item, dict):
                    continue
                title = str(item.get('title') or '').strip()
                if not title or title.lower() in owned_names or title.lower() in existing_titles:
                    continue
                existing_titles.add(title.lower())
                cat = item.get('category') if item.get('category') in VALID_CATEGORIES else parsed['category']
                pat = item.get('pattern') if item.get('pattern') in VALID_PATTERNS else parsed['pattern']
                raw_cols = item.get('colors') if isinstance(item.get('colors'), list) else parsed['colors']
                cols = [c for c in raw_cols if c in COLOR_HEX_BY_NAME] or parsed['colors']
                query = str(item.get('query') or title).strip()
                links = build_search_links(query, parsed['mall'])
                top5.append({
                    'rank': len(top5) + 1,
                    'title': title,
                    'brand': parsed['mall'] or '추천 브랜드',
                    'query': query,
                    'mall': parsed['mall'] or '구글 쇼핑',
                    'category': cat,
                    'colors': cols[:2],
                    'hex': COLOR_HEX_BY_NAME.get(cols[0], parsed['hex']),
                    'pattern': pat,
                    'normal_price': 0,
                    'sale_price': 0,
                    'discount_rate': 0,
                    'coupon_rate': 0,
                    'free_shipping': False,
                    'is_lowest_price': False,
                    'product_url': '',
                    'image_url': '',
                    'reason': str(item.get('reason') or '입력하신 무드와 보유 옷장에 맞춘 추천이에요').strip(),
                    **links,
                })

    if len(top5) < 5:
        fallback = _rule_top5(prompt, parsed)
        if not style_summary:
            style_summary = fallback['style_summary']
        existing_titles = {x['title'] for x in top5}
        for item in fallback['top5']:
            if len(top5) >= 5:
                break
            if item['title'] not in existing_titles:
                item['rank'] = len(top5) + 1
                item.setdefault('brand', parsed['mall'] or item.get('mall', ''))
                item.setdefault('normal_price', 0)
                item.setdefault('sale_price', 0)
                item.setdefault('discount_rate', 0)
                item.setdefault('coupon_rate', 0)
                item.setdefault('free_shipping', False)
                item.setdefault('is_lowest_price', False)
                item.setdefault('product_url', '')
                item.setdefault('image_url', '')
                top5.append(item)

    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    return {
        'engine': used_engine,
        'model': model_name,
        'llm_available': status['available'],
        'llm_url': status.get('base_url', ''),
        'style_summary': style_summary,
        'parsed': parsed,
        'live_deals_count': len(live_deals),
        'top5': top5[:5],
        'inference_ms': elapsed_ms,
        'external_cost': 0,
    }


def _strip_html(raw: str) -> str:
    txt = re.sub(r'<br\s*/?>', ' ', raw, flags=re.IGNORECASE)
    txt = re.sub(r'<[^>]+>', ' ', txt)
    txt = txt.replace('&nbsp;', ' ').replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>').replace('&quot;', '"')
    return ' '.join(txt.split()).strip()


def _bytes_to_compact_data_url(raw_bytes: bytes, max_side: int = 384) -> str:
    """Resize/compress image bytes into a lightweight JPEG data URL safe for IndexedDB storage."""
    import base64
    import io
    from PIL import Image

    img = Image.open(io.BytesIO(raw_bytes))
    if img.mode in ('RGBA', 'LA', 'P'):
        bg = Image.new('RGB', img.size, (248, 248, 249))
        if img.mode == 'P':
            img = img.convert('RGBA')
        bg.paste(img, mask=img.split()[-1] if 'A' in img.mode else None)
        img = bg
    elif img.mode != 'RGB':
        img = img.convert('RGB')
    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=82, optimize=True)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def download_image_as_data_url(url: str, timeout: float = 6.0) -> str:
    if not url or not url.startswith(('http://', 'https://')):
        return ''
    try:
        req = urllib.request.Request(
            url,
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/125.0.0.0 Safari/537.36'},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ctype = str(resp.headers.get('Content-Type') or '').lower()
            raw = resp.read()
        if len(raw) < 1024 or ('image' not in ctype and raw[:2] != b'\xff\xd8' and raw[:4] != b'\x89PNG'):
            return ''
        return _bytes_to_compact_data_url(raw)
    except Exception:
        return ''


def fetch_web_garment_care_info(query: str, timeout: float = 5.5) -> dict[str, Any]:
    """Search live Korean fashion catalog (29CM) to extract real product material, washing care notice, and studio photo."""
    result: dict[str, Any] = {
        'matched_title': '',
        'product_url': '',
        'image_url': '',
        'web_material': '',
        'web_care': '',
        'source': '',
    }
    deals = fetch_live_shopping_deals(query, limit=3, timeout=min(timeout, 4.5))
    if not deals:
        return result
    top = deals[0]
    result['matched_title'] = str(top.get('title') or '')
    result['product_url'] = str(top.get('product_url') or '')
    result['image_url'] = str(top.get('image_url') or '')
    result['source'] = '29CM 상품정보'

    item_no = top.get('item_no')
    if not item_no:
        return result
    try:
        req = urllib.request.Request(
            f'https://product.29cm.co.kr/catalog/{item_no}',
            headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/125.0.0.0 Safari/537.36',
                'Accept': 'text/html,application/xhtml+xml',
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            html = resp.read().decode('utf-8', errors='replace')
        rows = re.findall(r'<th[^>]*>(.*?)</th>\s*<td[^>]*>(.*?)</td>', html, flags=re.IGNORECASE | re.DOTALL)
        for raw_k, raw_v in rows:
            k = _strip_html(raw_k)
            v = _strip_html(raw_v)
            if not v or v in ('상세페이지 참조', '상품상세참조', '별도표기', '-'):
                continue
            if ('소재' in k or '혼용' in k) and not result['web_material']:
                result['web_material'] = v[:120]
            elif ('세탁' in k or '취급' in k) and not result['web_care']:
                result['web_care'] = v[:220]
        # Fallback scan for explicit Korean fabric/wash bullets inside product body
        if not result['web_material']:
            m_mat = re.search(r'(?:면|코튼|폴리에스터|나일론|울|캐시미어|아크릴|레이온|린넨|데님|스판덱스|폴리우레탄)[^<]{0,40}\d{1,3}%[^<]{0,40}', html)
            if m_mat:
                result['web_material'] = _strip_html(m_mat.group(0))[:100]
        if not result['web_care']:
            m_wash = re.search(r'(?:세탁기 사용 가능|단독 손세탁|드라이클리닝|찬물 세탁|중성세제)[^<]{0,80}', html)
            if m_wash:
                result['web_care'] = _strip_html(m_wash.group(0))[:160]
    except Exception:
        pass
    return result


_KO_COLOR_EN = {
    '검정': 'black', '흰색': 'white', '회색': 'heather gray', '베이지': 'beige',
    '파란 계열': 'navy blue', '빨간 계열': 'burgundy red', '초록 계열': 'olive green', '분홍 계열': 'soft pink',
}
_KO_CAT_EN = {
    '긴팔': 'long sleeve top', '반팔': 'short sleeve t-shirt', '긴바지': 'trousers pants',
    '반바지': 'shorts', '치마': 'skirt', '아우터': 'jacket outerwear', '신발': 'sneakers shoes',
}
_KO_PAT_EN = {
    '무지': 'solid plain', '체크': 'plaid checkered', '줄무늬': 'striped',
    '도트': 'polka dot', '꽃무늬': 'floral', '그래픽': 'graphic print',
}


def _build_english_garment_prompt(name: str, category: str, colors: list[str], pattern: str, material: str = '') -> str:
    col_en = ' and '.join(_KO_COLOR_EN.get(c, 'neutral') for c in (colors or [])[:2]) or 'black'
    cat_en = _KO_CAT_EN.get(category, 'fashion garment')
    pat_en = _KO_PAT_EN.get(pattern, 'solid')
    # Translate key Korean garment keywords so AI draws the exact requested silhouette
    kw_map = [
        ('후드', 'oversized hoodie sweatshirt'), ('맨투맨', 'crewneck sweatshirt'), ('니트', 'knitted sweater'),
        ('가디건', 'knit cardigan'), ('셔츠', 'button-up collared shirt'), ('옥스포드', 'oxford button-down shirt'),
        ('바람막이', 'technical windbreaker jacket'), ('트렌치', 'trench coat'), ('코트', 'wool overcoat'),
        ('패딩', 'puffer down jacket'), ('블레이저', 'tailored blazer jacket'), ('자켓', 'casual jacket'),
        ('재킷', 'casual jacket'), ('청바지', 'denim jeans'), ('데님', 'denim jeans'),
        ('슬랙스', 'tailored wide-leg slacks'), ('카고', 'cargo pants'), ('조거', 'jogger pants'),
        ('트랙팬츠', 'athletic track pants'), ('로퍼', 'leather penny loafers'), ('부츠', 'leather chelsea boots'),
        ('스니커즈', 'minimalist sneakers'), ('운동화', 'athletic sneakers'), ('티셔츠', 'cotton t-shirt'),
        ('폴로', 'polo shirt'), ('플리츠', 'pleated skirt'), ('원피스', 'dress'),
    ]
    item_en = next((en for ko, en in kw_map if ko in name), cat_en)
    fit_en = 'oversized' if any(k in name for k in ('오버', '루즈', '와이드')) else ('cropped' if '크롭' in name else 'modern clean')
    mat_en = 'denim' if '데님' in material else ('wool knit' if '울' in material or '니트' in material else ('nylon' if '나일론' in material else ('leather' if '가죽' in material else 'cotton')))
    return (
        f'Clean high-fashion Korean e-commerce studio flat-lay product photograph of a single {fit_en} {col_en} {pat_en} '
        f'{mat_en} {item_en}, centered on a pure white studio background, soft even lighting, crisp fabric texture, '
        f'no mannequin, no human model, no text, no watermark'
    )


def generate_ai_garment_image(
    name: str,
    category: str,
    colors: list[str],
    pattern: str = '무지',
    material: str = '',
    timeout: float = 12.0,
) -> str:
    """Generate a clean white-background studio product photo of the garment using free 0원 AI image generation."""
    prompt = _build_english_garment_prompt(name, category, colors, pattern, material)
    seed = abs(hash(f'{name}:{category}:{",".join(colors)}')) % 999999
    url = (
        f'https://image.pollinations.ai/prompt/{urllib.parse.quote(prompt)}'
        f'?width=512&height=512&nologo=true&seed={seed}'
    )
    return download_image_as_data_url(url, timeout=timeout)


def enrich_voice_garment(garment: dict[str, Any], allow_network: bool = True) -> dict[str, Any]:
    """Enrich a voice/chat-added garment with an AI-generated (or real studio) image + internet-researched care method."""
    if not allow_network:
        return garment

    from concurrent.futures import ThreadPoolExecutor
    from server.llm_client import call_llm_json, llm_status

    name = str(garment.get('name') or '').strip()
    category = str(garment.get('category') or '긴팔')
    colors = list(garment.get('colors') or ['검정'])
    pattern = str(garment.get('pattern') or '무지')
    material = str(garment.get('material') or '')
    has_brand = any(alias in name.lower() for alias in MALL_ALIASES)

    web_info: dict[str, Any] = {}
    ai_img = ''
    web_img = ''

    # Run live web care lookup + AI studio image generation in parallel so total wait stays short!
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_web = pool.submit(fetch_web_garment_care_info, name, 5.5)
        fut_ai_img = pool.submit(generate_ai_garment_image, name, category, colors, pattern, material, 12.0)
        try:
            web_info = fut_web.result(timeout=7.0) or {}
        except Exception:
            web_info = {}

        # If specific brand matched a real studio photo on 29CM, download it too
        if has_brand and web_info.get('image_url'):
            web_img = download_image_as_data_url(web_info['image_url'], timeout=5.0)

        try:
            ai_img = fut_ai_img.result(timeout=13.0) or ''
        except Exception:
            ai_img = ''

    # Prefer AI-generated studio photo for custom/generic items, or real catalog studio photo if AI timed out (or exact brand match!)
    if not ai_img and not web_img and web_info.get('image_url'):
        web_img = download_image_as_data_url(web_info['image_url'], timeout=5.0)

    chosen_img = (web_img or ai_img) if (has_brand and web_img) else (ai_img or web_img)
    if chosen_img:
        garment['image'] = chosen_img
        garment['imageSource'] = '실제 상품 이미지' if chosen_img == web_img else 'AI 생성 이미지'

    # Synthesize accurate Korean material + laundry care instructions using web findings + Gemini
    web_mat = str(web_info.get('web_material') or '').strip()
    web_care = str(web_info.get('web_care') or '').strip()
    if web_mat:
        garment['material'] = web_mat[:40]

    status = llm_status()
    if status.get('available'):
        sys_msg = (
            '너는 한국어 의류 소재·세탁 전문가다. 옷 이름과 인터넷에서 찾은 상품 소재/세탁 정보를 바탕으로 '
            '가장 정확하고 실용적인 한국어 소재와 세탁법을 JSON으로만 출력해라.\n'
            'JSON: {"material":"소재(혼용률)","care_tip":"한 줄 핵심 세탁 팁 (예: 찬물 울코스·세탁망·건조기 금지·그늘 건조)",'
            '"course":"세탁 코스","temp":"물 온도","detergent":"추천 세제","drying":"건조법","tip":"주의사항 한 문장"}'
        )
        user_msg = (
            f'옷 이름: {name}\n카테고리: {category}\n색상: {", ".join(colors)}\n'
            f'인터넷 조회 소재: {web_mat or "없음 (옷 이름과 브랜드 기준으로 가장 일반적인 실제 소재 추정)"}\n'
            f'인터넷 조회 세탁 안내: {web_care or "없음 (소재와 색상에 맞는 정확한 표준 세탁법 작성)"}'
        )
        care_data, _ = call_llm_json(sys_msg, user_msg, max_tokens=320)
        if isinstance(care_data, dict):
            if str(care_data.get('material') or '').strip():
                garment['material'] = str(care_data['material']).strip()[:40]
            if str(care_data.get('care_tip') or '').strip():
                garment['careTip'] = str(care_data['care_tip']).strip()[:90]
            garment['careDetail'] = {
                'course': str(care_data.get('course') or '표준/섬세 코스').strip()[:35],
                'temp': str(care_data.get('temp') or '찬물 (30°C 이하)').strip()[:30],
                'detergent': str(care_data.get('detergent') or '중성세제').strip()[:35],
                'drying': str(care_data.get('drying') or '그늘 자연건조').strip()[:40],
                'tip': str(care_data.get('tip') or garment.get('careTip') or '').strip()[:120],
                'source': '인터넷 상품정보 + AI 분석' if (web_mat or web_care) else 'AI 소재·세탁 분석',
            }
    elif web_care:
        garment['careTip'] = web_care[:90]

    return garment
