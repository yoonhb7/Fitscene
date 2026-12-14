"""Unified LLM client for FITSCENE (Gemini Free Tier API -> Local Qwen -> Rule Fallback).

Supports:
1. Natural-language outfit intent parsing & stylist commentary (/api/outfit/assist)
2. Wear-feedback memo analysis into actionable preference rules (/api/feedback/analyze)
3. Brand/mood Top 5 curation (/api/style/search via style_llm.py)

Zero extra pip dependencies: uses Python stdlib urllib + json and reads `.env`
automatically from the project root if present.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import struct
import time
import urllib.request
from pathlib import Path
from typing import Any

from server.style_llm import COLOR_MAP, MOOD_TEMPLATES, probe_local_llm

ROOT = Path(__file__).resolve().parents[1]
VALID_PURPOSES = ['카페·일상', '데이트·약속', '면접·업무', '스포츠·산책', '여행·나들이']
VALID_COLORS = ['파란 계열', '빨간 계열', '초록 계열', '베이지', '흰색', '검정', '회색', '분홍 계열']
VALID_PATTERNS = ['무지', '체크', '줄무늬', '도트', '꽃무늬', '그래픽']
VALID_CATEGORIES = ['긴팔', '반팔', '긴바지', '반바지', '치마', '아우터', '신발']

CITY_COORDS: dict[str, tuple[float, float]] = {
    '서울': (37.57, 126.98),
    '부산': (35.18, 129.08),
    '제주': (33.50, 126.53),
    '인천': (37.46, 126.71),
    '대구': (35.87, 128.60),
    '대전': (36.35, 127.38),
    '광주': (35.16, 126.85),
    '수원': (37.26, 127.03),
    '울산': (35.54, 129.31),
    '강릉': (37.75, 128.88),
    '전주': (35.82, 127.15),
}
_WEATHER_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def _wmo_label(code: int) -> tuple[str, bool]:
    if code == 0:
        return '맑음', False
    if code in (1, 2):
        return '구름 조금', False
    if code == 3:
        return '흐림', False
    if code in (45, 48):
        return '안개', False
    if 51 <= code <= 67 or 80 <= code <= 82:
        return '비', True
    if 71 <= code <= 77 or 85 <= code <= 86:
        return '눈', True
    if code >= 95:
        return '천둥번개·비', True
    return '흐림', False


def fetch_live_weather(city: str = '서울') -> dict[str, Any] | None:
    """Fetch real-time outdoor weather via free Open-Meteo API (0원, 10-min cache)."""
    city_name = city if city in CITY_COORDS else '서울'
    now = time.time()
    cached = _WEATHER_CACHE.get(city_name)
    if cached and now - cached[0] < 600:
        return cached[1]
    lat, lon = CITY_COORDS[city_name]
    url = (
        f'https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}'
        '&current=temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,weather_code,wind_speed_10m'
        '&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max'
        '&timezone=Asia%2FSeoul&forecast_days=2'
    )
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'FITSCENE/1.0'})
        with urllib.request.urlopen(req, timeout=4.5) as resp:
            data = json.loads(resp.read().decode('utf-8', errors='replace'))
        cur = data.get('current') or {}
        daily = data.get('daily') or {}
        wcode = int(cur.get('weather_code', 0) or 0)
        cond, is_wet = _wmo_label(wcode)
        rain_prob = int((daily.get('precipitation_probability_max') or [0])[0] or 0)
        precip = float(cur.get('precipitation', 0) or 0)
        info = {
            'city': city_name,
            'temperature': round(float(cur.get('temperature_2m', 15)), 1),
            'feels_like': round(float(cur.get('apparent_temperature', cur.get('temperature_2m', 15))), 1),
            'humidity': int(cur.get('relative_humidity_2m', 50) or 50),
            'wind_kmh': round(float(cur.get('wind_speed_10m', 5) or 5), 1),
            'condition': cond,
            'rainy': bool(is_wet or precip > 0.1 or rain_prob >= 55),
            'rain_prob': rain_prob,
            'min_temp': round(float((daily.get('temperature_2m_min') or [10])[0]), 1),
            'max_temp': round(float((daily.get('temperature_2m_max') or [18])[0]), 1),
        }
        _WEATHER_CACHE[city_name] = (now, info)
        return info
    except Exception:
        return None


def classify_garment_vision(image: Any) -> dict[str, Any] | None:
    """Classify ANY garment/shoe photo (flat-lay, hanger, worn, screenshot) via Gemini Vision (0원)."""
    load_dotenv()
    gemini_key = os.environ.get('GEMINI_API_KEY', '').strip()
    if not gemini_key:
        return None
    try:
        img = image.convert('RGB').copy()
        img.thumbnail((512, 512))
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=86)
        b64 = base64.b64encode(buf.getvalue()).decode('ascii')
    except Exception:
        return None

    configured = os.environ.get('GEMINI_MODEL', DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    candidates = [configured] + ([DEFAULT_GEMINI_MODEL] if configured != DEFAULT_GEMINI_MODEL else [])
    prompt = (
        '이 사진 속 중심 의류(또는 신발) 1벌을 분석해서 배경·옷걸이·바닥·피부색은 무시하고 아래 JSON 객체 하나로만 답해라.\n'
        'JSON 스키마:\n'
        '{"name":"자연스러운 한국어 의류명 (예: 블랙 로고 후드집업, 화이트 로우탑 스니커즈, 베이지 와이드 슬랙스)",'
        '"category":"긴팔|반팔|긴바지|반바지|치마|아우터|신발",'
        '"colors":["파란 계열|빨간 계열|초록 계열|베이지|흰색|검정|회색|분홍 계열 중 1~2개"],'
        '"hex":"#RRGGBB (옷 본체의 대표 색상 헥스코드)",'
        '"pattern":"무지|체크|줄무늬|도트|꽃무늬|그래픽",'
        '"warmth":1|2|3,'
        '"material":"추정 소재 짧은 한국어 (예: 면 100%, 울 혼방 니트, 코튼 데님, 나일론 바람막이, 캔버스)",'
        '"care_tip":"실용적인 세탁 한 줄 팁 (예: 뒤집어 찬물 단독 세탁 · 그늘 자연 건조)",'
        '"reason":"인식 근거 짧은 한국어 한 문장"}'
    )
    body = {
        'contents': [{
            'role': 'user',
            'parts': [
                {'inlineData': {'mimeType': 'image/jpeg', 'data': b64}},
                {'text': prompt},
            ],
        }],
        'generationConfig': {
            'temperature': 0.2,
            'maxOutputTokens': 768,
            'responseMimeType': 'application/json',
        },
    }
    payload_bytes = json.dumps(body).encode('utf-8')
    for model in candidates:
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}'
        req = urllib.request.Request(
            url,
            data=payload_bytes,
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=18.0) as resp:
                data = json.loads(resp.read().decode('utf-8', errors='replace'))
            parts = data.get('candidates', [{}])[0].get('content', {}).get('parts', [])
            text = ''.join(str(p.get('text', '')) for p in parts).strip()
            parsed: Any = None
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = _extract_json(text)
            if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                parsed = parsed[0]
            if not isinstance(parsed, dict):
                continue
            cat = str(parsed.get('category') or '').strip()
            if cat not in VALID_CATEGORIES:
                continue
            cols = [c for c in (parsed.get('colors') or []) if c in VALID_COLORS][:2]
            if not cols:
                cols = ['검정']
            pat = str(parsed.get('pattern') or '무지').strip()
            if pat not in VALID_PATTERNS:
                pat = '무지'
            raw_hex = str(parsed.get('hex') or '').strip()
            hex_val = raw_hex if re.fullmatch(r'#[0-9a-fA-F]{6}', raw_hex) else ''
            try:
                warmth = max(1, min(3, int(parsed.get('warmth', 2))))
            except (TypeError, ValueError):
                warmth = 2
            name = str(parsed.get('name') or f'{cols[0]} {cat}').strip()[:40]
            material = str(parsed.get('material') or ('합성가죽·캔버스' if cat == '신발' else '면 혼방')).strip()[:30]
            care_tip = str(parsed.get('care_tip') or ('젖은 천으로 닦아 그늘 건조' if cat == '신발' else '찬물~30°C 중성세제 · 비슷한 색끼리 분리 세탁')).strip()[:80]
            return {
                'name': name,
                'label': cat,
                'colors': cols,
                'hex': hex_val,
                'pattern': pat,
                'warmth': warmth,
                'material': material,
                'care_tip': care_tip,
                'pattern_reason': str(parsed.get('reason') or f'Gemini Vision ({model}) 인식'),
                'engine': f'Gemini Vision ({model})',
            }
        except Exception:
            continue
    return None


def analyze_avatar_from_photo(image: Any) -> dict[str, Any]:
    """Analyze 1 selfie or full-body photo via Gemini Vision to auto-configure FITSCENE 3D K-style character."""
    started = time.perf_counter()
    load_dotenv()
    gemini_key = os.environ.get('GEMINI_API_KEY', '').strip()
    if not gemini_key:
        return {
            'ok': False,
            'error': 'Gemini API 키(.env의 GEMINI_API_KEY)가 설정되어 있어야 사진 자동 분석을 사용할 수 있어요.',
            'inference_ms': round((time.perf_counter() - started) * 1000, 1),
        }

    try:
        img = image.convert('RGB').copy()
        img.thumbnail((512, 512))
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=86)
        b64 = base64.b64encode(buf.getvalue()).decode('ascii')
    except Exception:
        return {'ok': False, 'error': '이미지를 처리하지 못했어요.'}

    configured = os.environ.get('GEMINI_MODEL', DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    candidates = [configured] + ([DEFAULT_GEMINI_MODEL] if configured != DEFAULT_GEMINI_MODEL else [])
    prompt = (
        '이 인물 사진(셀카 또는 전신 사진)을 보고 3D K-스타일 아바타를 자동으로 맞출 수 있도록 아래 JSON 객체 하나로만 답해라.\n'
        '반드시 각 필드의 허용 값 중 가장 잘 맞는 값을 선택해라:\n'
        '{\n'
        '  "photo_type": "selfie|full_body",\n'
        '  "gender": "masculine|feminine|neutral",\n'
        '  "faceShape": "oval|slim|round|angular",\n'
        '  "eyeStyle": "natural|sharp|gentle|wide",\n'
        '  "eyeColor": "#1b1614|#3f2b20|#4f3a2b|#2f3d4d",\n'
        '  "browStyle": "natural|thick|arched|soft",\n'
        '  "noseStyle": "standard|slim|button",\n'
        '  "mouthStyle": "smile|neutral|chic",\n'
        '  "lipColor": "#d8827e|#cc6f6b|#e29892|#b85c5c",\n'
        '  "blush": true|false,\n'
        '  "hairPreset": "two-block|comma|parted|bob|long|ponytail|buzz|none",\n'
        '  "hair": "#181617|#2f241f|#4e382d|#7a5a42|#9ea2ab|#4f2428 또는 사진 속 머리색 #RRGGBB",\n'
        '  "skin": "#fae4d7|#f4d6c4|#ecc4ac|#dfb296|#c69374|#9c6e52 중 가장 가까운 피부톤",\n'
        '  "glasses": "none|round|square|sunglasses",\n'
        '  "hat": "none|cap|beanie|beret",\n'
        '  "height": 152~190 사이 정수 (전신 사진이면 비율 기반 추정, 셀카면 성별 평균치),\n'
        '  "shoulder": 0.90~1.16 사이 소수 (좁음 0.92, 보통 1.0, 넓음 1.10),\n'
        '  "build": 0.88~1.16 사이 소수 (슬림 0.92, 보통 1.0, 탄탄/건장 1.08),\n'
        '  "summary": "인식한 얼굴·헤어·체형 특징을 자연스러운 한국어 한 문장으로 요약"\n'
        '}'
    )
    body = {
        'contents': [{
            'role': 'user',
            'parts': [
                {'inlineData': {'mimeType': 'image/jpeg', 'data': b64}},
                {'text': prompt},
            ],
        }],
        'generationConfig': {
            'temperature': 0.2,
            'maxOutputTokens': 800,
            'responseMimeType': 'application/json',
        },
    }
    payload_bytes = json.dumps(body).encode('utf-8')
    valid_hex = lambda s, fb: str(s).strip() if re.fullmatch(r'#[0-9a-fA-F]{6}', str(s or '').strip()) else fb

    for model in candidates:
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}'
        req = urllib.request.Request(url, data=payload_bytes, headers={'Content-Type': 'application/json'}, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                data = json.loads(resp.read().decode('utf-8', errors='replace'))
            parts = data.get('candidates', [{}])[0].get('content', {}).get('parts', [])
            text = ''.join(str(p.get('text', '')) for p in parts).strip()
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = _extract_json(text)
            if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                parsed = parsed[0]
            if not isinstance(parsed, dict):
                continue

            gender = parsed.get('gender') if parsed.get('gender') in ('masculine', 'feminine', 'neutral') else 'neutral'
            face_shape = parsed.get('faceShape') if parsed.get('faceShape') in ('oval', 'slim', 'round', 'angular') else 'oval'
            eye_style = parsed.get('eyeStyle') if parsed.get('eyeStyle') in ('natural', 'sharp', 'gentle', 'wide') else 'natural'
            brow_style = parsed.get('browStyle') if parsed.get('browStyle') in ('natural', 'thick', 'arched', 'soft') else 'natural'
            nose_style = parsed.get('noseStyle') if parsed.get('noseStyle') in ('standard', 'slim', 'button') else 'standard'
            mouth_style = parsed.get('mouthStyle') if parsed.get('mouthStyle') in ('smile', 'neutral', 'chic') else 'smile'
            hair_preset = parsed.get('hairPreset') if parsed.get('hairPreset') in ('two-block', 'comma', 'parted', 'bob', 'long', 'ponytail', 'buzz', 'none') else ('long' if gender == 'feminine' else 'two-block')
            glasses = parsed.get('glasses') if parsed.get('glasses') in ('none', 'round', 'square', 'sunglasses') else 'none'
            hat = parsed.get('hat') if parsed.get('hat') in ('none', 'cap', 'beanie', 'beret') else 'none'
            photo_type = 'full_body' if parsed.get('photo_type') == 'full_body' else 'selfie'

            default_h = 175 if gender == 'masculine' else (164 if gender == 'feminine' else 170)
            try:
                height = max(150, min(195, int(round(float(parsed.get('height', default_h))))))
            except (TypeError, ValueError):
                height = default_h
            try:
                shoulder = round(max(0.86, min(1.22, float(parsed.get('shoulder', 1.0)))), 2)
            except (TypeError, ValueError):
                shoulder = 1.0
            try:
                build = round(max(0.84, min(1.22, float(parsed.get('build', 1.0)))), 2)
            except (TypeError, ValueError):
                build = 1.0

            return {
                'ok': True,
                'photo_type': photo_type,
                'profile': {
                    'height': height,
                    'shoulder': shoulder,
                    'build': build,
                    'skin': valid_hex(parsed.get('skin'), '#f4d6c4'),
                    'hair': valid_hex(parsed.get('hair'), '#181617'),
                    'hairStyle': 'none' if hair_preset == 'none' else ('long' if hair_preset == 'long' else 'short'),
                },
                'character': {
                    'gender': gender,
                    'faceShape': face_shape,
                    'eyeStyle': eye_style,
                    'eyeColor': valid_hex(parsed.get('eyeColor'), '#1b1614'),
                    'browStyle': brow_style,
                    'noseStyle': nose_style,
                    'mouthStyle': mouth_style,
                    'lipColor': valid_hex(parsed.get('lipColor'), '#d8827e'),
                    'blush': bool(parsed.get('blush', gender == 'feminine')),
                    'hairPreset': hair_preset,
                    'glasses': glasses,
                    'hat': hat,
                },
                'summary': str(parsed.get('summary') or '사진에서 얼굴·헤어·체형 특징을 분석해 3D 캐릭터에 맞췄어요.').strip(),
                'engine': f'Gemini Vision ({model})',
                'inference_ms': round((time.perf_counter() - started) * 1000, 1),
            }
        except Exception:
            continue

    return {
        'ok': False,
        'error': '사진에서 인물 특징을 분석하지 못했어요. 밝은 정면 셀카나 전신 사진으로 다시 시도해 주세요.',
        'inference_ms': round((time.perf_counter() - started) * 1000, 1),
    }


_DOTENV_MTIME: float = -1.0
_DOTENV_KEYS: set[str] = set()


def load_dotenv() -> None:
    """Load KEY=VALUE lines from `<root>/.env` into os.environ (auto-reloads when `.env` is saved)."""
    global _DOTENV_MTIME
    env_path = ROOT / '.env'
    if not env_path.is_file():
        return
    try:
        mtime = env_path.stat().st_mtime
        if mtime == _DOTENV_MTIME:
            return
        _DOTENV_MTIME = mtime
        parsed: dict[str, str] = {}
        for raw in env_path.read_text(encoding='utf-8').splitlines():
            line = raw.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, val = line.split('=', 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                parsed[key] = val
        # Update values managed by .env while preserving externally set env vars
        for key, val in parsed.items():
            if val:
                if key in _DOTENV_KEYS or not os.environ.get(key):
                    os.environ[key] = val
                    _DOTENV_KEYS.add(key)
            elif key in _DOTENV_KEYS:
                os.environ.pop(key, None)
                _DOTENV_KEYS.discard(key)
    except Exception:
        pass


DEFAULT_GEMINI_MODEL = 'gemini-3.5-flash-lite'


def llm_status() -> dict[str, Any]:
    """Return active LLM backend status (Gemini API > Local Qwen > Fallback)."""
    load_dotenv()
    gemini_key = os.environ.get('GEMINI_API_KEY', '').strip()
    if gemini_key:
        model = os.environ.get('GEMINI_MODEL', DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        return {
            'available': True,
            'provider': 'Gemini API',
            'model': model,
        }
    local = probe_local_llm()
    if local['available']:
        return {
            'available': True,
            'provider': local['provider'],
            'model': local['model'],
            'base_url': local['base_url'],
        }
    return {
        'available': False,
        'provider': 'local-rule',
        'model': 'rule-engine',
    }


def _extract_json(text: str) -> dict | None:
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


def call_llm_json(system_prompt: str, user_prompt: str, max_tokens: int = 600) -> tuple[dict | None, str]:
    """Call Gemini Free Tier API if configured, else local OpenAI-compatible Qwen.

    Returns (parsed_json_or_none, engine_label).
    """
    load_dotenv()
    gemini_key = os.environ.get('GEMINI_API_KEY', '').strip()
    if gemini_key:
        configured = os.environ.get('GEMINI_MODEL', DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        candidates = [configured] + ([DEFAULT_GEMINI_MODEL] if configured != DEFAULT_GEMINI_MODEL else [])
        body = {
            'systemInstruction': {'parts': [{'text': system_prompt}]},
            'contents': [{'role': 'user', 'parts': [{'text': user_prompt}]}],
            'generationConfig': {
                'temperature': 0.35,
                'maxOutputTokens': max(max_tokens, 1024),
                'responseMimeType': 'application/json',
            },
        }
        payload_bytes = json.dumps(body).encode('utf-8')
        for model in candidates:
            url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}'
            req = urllib.request.Request(
                url,
                data=payload_bytes,
                headers={'Content-Type': 'application/json'},
                method='POST',
            )
            try:
                with urllib.request.urlopen(req, timeout=20.0) as resp:
                    data = json.loads(resp.read().decode('utf-8', errors='replace'))
                parts = data.get('candidates', [{}])[0].get('content', {}).get('parts', [])
                text = ''.join(str(p.get('text', '')) for p in parts)
                parsed = _extract_json(text)
                if parsed is not None:
                    return parsed, f'Gemini ({model})'
            except Exception:
                continue

    local = probe_local_llm()
    if local['available']:
        body = {
            'model': local['model'],
            'temperature': 0.35,
            'max_tokens': max_tokens,
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_prompt},
            ],
        }
        req = urllib.request.Request(
            f'{local["base_url"]}/v1/chat/completions',
            data=json.dumps(body).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=35.0) as resp:
                data = json.loads(resp.read().decode('utf-8', errors='replace'))
            text = data.get('choices', [{}])[0].get('message', {}).get('content', '')
            parsed = _extract_json(text)
            if parsed is not None:
                return parsed, f'{local["provider"]} ({local["model"]})'
        except Exception:
            pass

    return None, 'local-rule'


def call_llm_vision_json(
    system_prompt: str,
    user_prompt: str,
    image: Any,
    max_tokens: int = 600,
) -> tuple[dict[str, Any] | None, str]:
    """Call Gemini Vision REST API with an image + system/user prompt and parse a JSON object."""
    load_dotenv()
    gemini_key = os.environ.get('GEMINI_API_KEY', '').strip()
    if not gemini_key or image is None:
        return None, 'local-rule'
    try:
        img = image.convert('RGB').copy()
        img.thumbnail((1280, 1280))
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=88)
        b64 = base64.b64encode(buf.getvalue()).decode('ascii')
    except Exception:
        return None, 'local-rule'

    configured = os.environ.get('GEMINI_MODEL', DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    candidates = [configured] + ([DEFAULT_GEMINI_MODEL] if configured != DEFAULT_GEMINI_MODEL else [])
    body = {
        'systemInstruction': {'parts': [{'text': system_prompt}]},
        'contents': [{
            'role': 'user',
            'parts': [
                {'inlineData': {'mimeType': 'image/jpeg', 'data': b64}},
                {'text': user_prompt},
            ],
        }],
        'generationConfig': {
            'temperature': 0.15,
            'maxOutputTokens': max_tokens,
            'responseMimeType': 'application/json',
        },
    }
    payload_bytes = json.dumps(body).encode('utf-8')
    for model in candidates:
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}'
        req = urllib.request.Request(
            url,
            data=payload_bytes,
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=22.0) as resp:
                data = json.loads(resp.read().decode('utf-8', errors='replace'))
            parts = data.get('candidates', [{}])[0].get('content', {}).get('parts', [])
            text = ''.join(str(p.get('text', '')) for p in parts).strip()
            parsed: Any = None
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = _extract_json(text)
            if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                parsed = parsed[0]
            if isinstance(parsed, dict):
                return parsed, f'Gemini Vision ({model})'
        except Exception:
            continue
    return None, 'local-rule'


def _rule_parse_outfit_request(prompt: str) -> dict[str, Any]:
    text = prompt.strip()
    lower = text.lower()

    purpose: str | None = None
    if any(k in text for k in ['면접', '출근', '회사', '발표', '미팅', '격식', '오피스', '업무']):
        purpose = '면접·업무'
    elif any(k in text for k in ['데이트', '소개팅', '기념일', '저녁 약속', '전시회', '약속']):
        purpose = '데이트·약속'
    elif any(k in text for k in ['산책', '운동', '러닝', '헬스', '편하게', '트레이닝', '조깅']):
        purpose = '스포츠·산책'
    elif any(k in text for k in ['여행', '나들이', '소풍', '캠핑', '공항', '기차']):
        purpose = '여행·나들이'
    elif any(k in text for k in ['카페', '일상', '데일리', '성수', '학교', '수업']):
        purpose = '카페·일상'

    preferred_colors: list[str] = []
    avoid_colors: list[str] = []
    # Split negative clauses ("~말고", "~제외", "~빼고", "~피해")
    neg_chunks = re.findall(r'([가-힣a-zA-Z\s]{1,14})(?:말고|제외|빼고|피해|안\s*입)', text)
    neg_text = ' '.join(neg_chunks).lower()

    for kws, cname, _ in COLOR_MAP:
        if any(k in neg_text for k in kws):
            if cname not in avoid_colors:
                avoid_colors.append(cname)
        elif any(k in lower for k in kws):
            if cname not in preferred_colors:
                preferred_colors.append(cname)

    preferred_patterns: list[str] = []
    avoid_patterns: list[str] = []
    for pat, aliases in [
        ('무지', ['무지', '심플', '단정', '깔끔', '미니멀']),
        ('체크', ['체크']),
        ('줄무늬', ['줄무늬', '스트라이프']),
        ('도트', ['도트', '땡땡이']),
        ('꽃무늬', ['꽃무늬', '플로럴']),
        ('그래픽', ['그래픽', '프린트']),
    ]:
        if any(a in neg_text for a in aliases):
            avoid_patterns.append(pat)
        elif any(a in lower for a in aliases):
            preferred_patterns.append(pat)

    warmth_bias = 'neutral'
    if any(k in text for k in ['따뜻', '추워', '춥', '쌀쌀', '도톰', '겨울', '포근']):
        warmth_bias = 'warm'
    elif any(k in text for k in ['시원', '더워', '덥', '가볍', '여름', '얇']):
        warmth_bias = 'cool'

    prefer_outer: bool | None = None
    if any(k in text for k in ['아우터', '재킷', '자켓', '코트', '걸치', '레이어드']):
        prefer_outer = True
    elif any(k in neg_text for k in ['아우터', '재킷', '자켓', '코트']):
        prefer_outer = False

    mood = next((m for m in MOOD_TEMPLATES if m in text), '깔끔한')
    parts = []
    if purpose:
        parts.append(f'{purpose} 상황에 맞춰')
    if preferred_colors:
        parts.append(f'{"·".join(preferred_colors)} 톤을 중심으로')
    if avoid_colors:
        parts.append(f'{"·".join(avoid_colors)}은(는) 피해서')
    if warmth_bias == 'warm':
        parts.append('보온감을 높여')
    elif warmth_bias == 'cool':
        parts.append('가볍고 시원하게')
    comment = (' '.join(parts) + f' {mood} 무드의 조합으로 우선 정렬했어요.').strip()

    return {
        'purpose': purpose,
        'preferred_colors': preferred_colors[:3],
        'avoid_colors': avoid_colors[:3],
        'preferred_patterns': preferred_patterns[:2],
        'avoid_patterns': avoid_patterns[:2],
        'warmth_bias': warmth_bias,
        'prefer_outer': prefer_outer,
        'stylist_comment': comment,
    }


def assist_outfit_request(
    prompt: str,
    wardrobe: list[dict] | None = None,
    context: dict | None = None,
) -> dict[str, Any]:
    """Translate natural-language outfit request into structured rule-engine intent + stylist comment."""
    started = time.perf_counter()
    fallback = _rule_parse_outfit_request(prompt)

    wardrobe_str = ', '.join(
        f'{g.get("name", "")}({g.get("category", "")}/{",".join(g.get("colors", []))}/{g.get("pattern", "")})'
        for g in (wardrobe or [])[:16]
    )
    sys_msg = (
        '너는 한국어 개인 패션 스타일리스트다. 사용자의 자연어 코디 요청을 아래 JSON 스키마로만 변환해라.\n'
        'JSON 스키마:\n'
        '{"purpose":"카페·일상|데이트·약속|면접·업무|스포츠·산책|여행·나들이|null",'
        '"preferred_colors":["파란 계열|빨간 계열|초록 계열|베이지|흰색|검정|회색|분홍 계열"],'
        '"avoid_colors":["위 8색 중 제외할 색"],'
        '"preferred_patterns":["무지|체크|줄무늬|도트|꽃무늬|그래픽"],'
        '"avoid_patterns":["제외할 패턴"],'
        '"warmth_bias":"warm|cool|neutral",'
        '"prefer_outer":true|false|null,'
        '"stylist_comment":"사용자 요청에 맞춘 스타일리스트의 자연스러운 한국어 한두 문장 조언"}'
    )
    user_msg = (
        f'사용자 요청: {prompt}\n'
        f'현재 조건: {json.dumps(context or {}, ensure_ascii=False)}\n'
        f'보유 옷장: {wardrobe_str or "기본 옷장"}'
    )
    llm_data, engine = call_llm_json(sys_msg, user_msg, max_tokens=450)

    result = dict(fallback)
    if isinstance(llm_data, dict):
        p = llm_data.get('purpose')
        if p in VALID_PURPOSES:
            result['purpose'] = p
        if isinstance(llm_data.get('preferred_colors'), list):
            cols = [c for c in llm_data['preferred_colors'] if c in VALID_COLORS]
            if cols:
                result['preferred_colors'] = cols[:3]
        if isinstance(llm_data.get('avoid_colors'), list):
            cols = [c for c in llm_data['avoid_colors'] if c in VALID_COLORS]
            if cols:
                result['avoid_colors'] = cols[:3]
        if isinstance(llm_data.get('preferred_patterns'), list):
            pats = [x for x in llm_data['preferred_patterns'] if x in VALID_PATTERNS]
            if pats:
                result['preferred_patterns'] = pats[:2]
        if isinstance(llm_data.get('avoid_patterns'), list):
            pats = [x for x in llm_data['avoid_patterns'] if x in VALID_PATTERNS]
            if pats:
                result['avoid_patterns'] = pats[:2]
        if llm_data.get('warmth_bias') in ('warm', 'cool', 'neutral'):
            result['warmth_bias'] = llm_data['warmth_bias']
        if isinstance(llm_data.get('prefer_outer'), bool):
            result['prefer_outer'] = llm_data['prefer_outer']
        comment = str(llm_data.get('stylist_comment') or '').strip()
        if comment:
            result['stylist_comment'] = comment

    result['engine'] = engine
    result['inference_ms'] = round((time.perf_counter() - started) * 1000, 1)
    return result


def _rule_analyze_feedback(note: str, garments: list[dict]) -> dict[str, Any]:
    text = note.strip()
    is_neg = any(k in text for k in ['불편', '추웠', '추워', '더웠', '더워', '어색', '별로', '싫', '부담', '끼', '짧', '튀', '안 어울', '무거', '답답'])
    is_pos = any(k in text for k in ['편했', '편하', '좋았', '좋아', '마음에', '예쁘', '깔끔', '딱 맞', '만족', '칭찬', '시원', '따뜻'])

    sentiment = 'negative' if (is_neg and not is_pos) else ('positive' if (is_pos and not is_neg) else 'mixed')
    adjustments: list[dict[str, Any]] = []

    # Target specific mentioned attributes/garments when possible
    mentioned_colors = [cname for kws, cname, _ in COLOR_MAP if any(k in text.lower() for k in kws)]
    mentioned_patterns = [p for p in VALID_PATTERNS if p in text]

    base_delta = -1.2 if sentiment == 'negative' else (1.0 if sentiment == 'positive' else -0.5)

    for c in mentioned_colors[:2]:
        adjustments.append({
            'feature': f'color:{c}',
            'delta': base_delta,
            'label': f'{c} {"가점" if base_delta > 0 else "감점"} ({base_delta:+.1f})',
            'reason': f'메모에서 {c}에 대한 {"긍정" if base_delta > 0 else "아쉬운"} 경험을 확인했어요',
        })
    for p in mentioned_patterns[:1]:
        adjustments.append({
            'feature': f'pattern:{p}',
            'delta': base_delta,
            'label': f'{p} 패턴 {"가점" if base_delta > 0 else "감점"} ({base_delta:+.1f})',
            'reason': f'메모에서 {p} 패턴 선호 신호를 반영했어요',
        })

    if not adjustments and garments:
        # Derive from worn garments (e.g., if cold -> penalize light category or boost warm)
        if any(k in text for k in ['추웠', '추워', '쌀쌀']):
            light = [g for g in garments if g.get('category') in ('반팔', '반바지', '치마')]
            target = light[0] if light else garments[0]
            adjustments.append({
                'feature': f'category:{target.get("category", "반팔")}',
                'delta': -1.0,
                'label': f'{target.get("category", "가벼운 의류")} 우선순위 하향 (-1.0)',
                'reason': '착용 시 추웠던 경험을 반영해 가벼운 의류 가중치를 낮춰요',
            })
        elif any(k in text for k in ['더웠', '더워', '답답']):
            heavy = [g for g in garments if g.get('category') in ('아우터', '긴팔')]
            target = heavy[0] if heavy else garments[0]
            adjustments.append({
                'feature': f'category:{target.get("category", "긴팔")}',
                'delta': -1.0,
                'label': f'{target.get("category", "두꺼운 의류")} 우선순위 하향 (-1.0)',
                'reason': '착용 시 더웠던 경험을 반영해 보온성 높은 의류 비중을 줄여요',
            })
        else:
            seen: set[str] = set()
            for g in garments[:2]:
                for c in (g.get('colors') or [])[:1]:
                    fk = f'color:{c}'
                    if fk not in seen:
                        seen.add(fk)
                        adjustments.append({
                            'feature': fk,
                            'delta': base_delta,
                            'label': f'{c} {"선호 가점" if base_delta > 0 else "우선순위 하향"} ({base_delta:+.1f})',
                            'reason': f'착용한 {g.get("name", "의류")}의 착용 피드백을 반영해요',
                        })
                pat = g.get('pattern')
                if pat and f'pattern:{pat}' not in seen:
                    seen.add(f'pattern:{pat}')
                    adjustments.append({
                        'feature': f'pattern:{pat}',
                        'delta': round(base_delta * 0.8, 1),
                        'label': f'{pat} 패턴 {"가점" if base_delta > 0 else "감점"} ({round(base_delta * 0.8, 1):+.1f})',
                        'reason': f'{g.get("name", "의류")}의 패턴 선호를 조정해요',
                    })

    summary = (
        '착용 시 불편함이나 아쉬운 점이 있어 다음 추천에서 해당 요소의 비중을 낮추는 규칙을 제안해요.'
        if sentiment == 'negative'
        else '만족스러웠던 착용 경험을 바탕으로 비슷한 색상·패턴의 우선순위를 높이는 규칙을 제안해요.'
        if sentiment == 'positive'
        else '메모에서 확인된 착용 신호를 바탕으로 다음 추천 가중치를 미세 조정할 수 있어요.'
    )
    return {
        'sentiment': sentiment,
        'summary': summary,
        'adjustments': adjustments[:3],
    }


def analyze_wear_feedback(note: str, garments: list[dict] | None = None) -> dict[str, Any]:
    """Analyze a natural-language wear memo and propose structured preference updates."""
    started = time.perf_counter()
    garment_list = garments or []
    fallback = _rule_analyze_feedback(note, garment_list)

    worn_str = ', '.join(
        f'{g.get("name", "")}({g.get("category", "")}/{",".join(g.get("colors", []))}/{g.get("pattern", "")})'
        for g in garment_list
    )
    sys_msg = (
        '너는 한국어 개인화 코디 추천 분석기다. 사용자가 남긴 실제 착용 후기 메모와 착용 의류를 보고 '
        '다음 추천에 반영할 특징 가중치 조정안을 JSON으로만 출력해라.\n'
        'feature 형식은 반드시 다음 중 하나여야 한다: '
        '"color:<파란 계열|빨간 계열|초록 계열|베이지|흰색|검정|회색|분홍 계열>", '
        '"pattern:<무지|체크|줄무늬|도트|꽃무늬|그래픽>", '
        '"category:<긴팔|반팔|긴바지|반바지|치마|아우터|신발>"\n'
        'JSON 스키마:\n'
        '{"sentiment":"positive|negative|mixed","summary":"한국어 한 문장 분석 요약",'
        '"adjustments":[{"feature":"color:베이지","delta":1.0,"label":"베이지 선호 가점 (+1.0)","reason":"이유 한 문장"}]}'
    )
    user_msg = f'착용 의류: {worn_str or "정보 없음"}\n착용 후기 메모: {note}'
    llm_data, engine = call_llm_json(sys_msg, user_msg, max_tokens=450)

    result = dict(fallback)
    if isinstance(llm_data, dict):
        if llm_data.get('sentiment') in ('positive', 'negative', 'mixed'):
            result['sentiment'] = llm_data['sentiment']
        if str(llm_data.get('summary') or '').strip():
            result['summary'] = str(llm_data['summary']).strip()
        raw_adj = llm_data.get('adjustments')
        if isinstance(raw_adj, list) and raw_adj:
            valid_adj = []
            for item in raw_adj[:3]:
                if not isinstance(item, dict):
                    continue
                feat = str(item.get('feature') or '')
                if not feat.startswith(('color:', 'pattern:', 'category:')):
                    continue
                try:
                    delta = max(-2.5, min(2.5, round(float(item.get('delta', 0)), 1)))
                except (TypeError, ValueError):
                    continue
                if delta == 0:
                    continue
                valid_adj.append({
                    'feature': feat,
                    'delta': delta,
                    'label': str(item.get('label') or f'{feat.split(":")[1]} ({delta:+.1f})'),
                    'reason': str(item.get('reason') or '착용 메모 분석 결과를 반영해요'),
                })
            if valid_adj:
                result['adjustments'] = valid_adj

    result['engine'] = engine
    result['inference_ms'] = round((time.perf_counter() - started) * 1000, 1)
    return result


_SLOT_MAP = {
    '긴팔': '상의',
    '반팔': '상의',
    '긴바지': '하의',
    '반바지': '하의',
    '치마': '하의',
    '아우터': '아우터',
    '신발': '신발',
}
_VALID_ACCESSORIES = {
    'glasses': {'none', 'round', 'square', 'sunglasses'},
    'hat': {'none', 'cap', 'beanie', 'beret'},
    'bag': {'none', 'crossbody', 'tote'},
}


def build_voice_garment_payload(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Validate and normalize a voice/chat-created garment for direct wardrobe insertion."""
    import uuid
    from server.style_llm import COLOR_HEX_BY_NAME, _infer_category_from_text, _infer_colors_from_text

    name = str(raw.get('name') or '').strip()[:50]
    if not name:
        return None
    raw_cat = str(raw.get('category') or '').strip()
    category = raw_cat if raw_cat in VALID_CATEGORIES else _infer_category_from_text(name, '긴팔')

    raw_cols = raw.get('colors')
    if isinstance(raw_cols, str):
        raw_cols = [c.strip() for c in re.split(r'[,/·\s]+', raw_cols) if c.strip()]
    cols = [c for c in (raw_cols or []) if c in COLOR_HEX_BY_NAME] if isinstance(raw_cols, list) else []
    if not cols:
        cols, inferred_hex = _infer_colors_from_text(name, ['검정'], '#303337')
    else:
        inferred_hex = COLOR_HEX_BY_NAME.get(cols[0], '#303337')

    raw_pat = str(raw.get('pattern') or '').strip()
    pattern = raw_pat if raw_pat in VALID_PATTERNS else '무지'
    if pattern == '무지':
        for p in ('체크', '줄무늬', '도트', '꽃무늬', '그래픽'):
            if p in name:
                pattern = p
                break

    try:
        warmth = int(raw.get('warmth') or 0)
    except (TypeError, ValueError):
        warmth = 0
    if warmth not in (1, 2, 3):
        warmth = 3 if category == '아우터' or any(k in name for k in ('니트', '코트', '패딩', '기모', '울', '후드')) else (
            1 if category in ('반팔', '반바지') else 2
        )

    material = str(raw.get('material') or '').strip()[:40]
    if not material:
        if any(k in name for k in ('데님', '청바지')):
            material = '데님 면'
        elif any(k in name for k in ('니트', '스웨터', '울', '코트')):
            material = '울 혼방'
        elif any(k in name for k in ('바람막이', '나일론', '패딩')):
            material = '나일론·폴리'
        elif any(k in name for k in ('가죽', '레더', '로퍼')):
            material = '천연/합성 가죽'
        elif category == '신발':
            material = '합성피혁·메쉬'
        else:
            material = '면 혼방'

    care_tip = str(raw.get('care_tip') or raw.get('careTip') or '').strip()[:80]
    if not care_tip:
        if '울' in material or '니트' in name:
            care_tip = '울코스 30°C 중성세제 · 세탁망 뉘어서 건조'
        elif '데님' in material:
            care_tip = '뒤집어서 찬물 단독 세탁 · 그늘 건조'
        elif category == '신발':
            care_tip = '중성세제 부분 손세탁 · 그늘 건조'
        else:
            care_tip = '찬물 표준/섬세 코스 · 그늘 건조'

    return {
        'id': f'voice-{uuid.uuid4().hex[:8]}',
        'name': name,
        'category': category,
        'colors': cols[:2],
        'hex': COLOR_HEX_BY_NAME.get(cols[0], inferred_hex),
        'pattern': pattern,
        'warmth': warmth,
        'status': '사용 가능',
        'owned': True,
        'wearCount': 0,
        'material': material,
        'careTip': care_tip,
    }


def _rule_fitting_chat(
    message: str,
    current_ids: list[str],
    wardrobe: list[dict],
) -> dict[str, Any]:
    text = message.strip()
    actions: list[dict[str, Any]] = []
    if any(k in text for k in ['옷장에 추가', '옷장에 넣어', '옷장에 등록', '옷 추가', '추가해줘', '추가해 줘', '등록해줘', '등록해 줘']) and not any(k in text for k in ['아우터 추가', '일정 추가']):
        cleaned_name = re.sub(
            r'(내\s*옷장에|옷장에|옷장으로|새로|하나|좀|바로|추가해\s*줘|추가해줘|등록해\s*줘|등록해줘|넣어\s*줘|넣어줘|옷\s*추가)',
            ' ',
            text,
        )
        cleaned_name = ' '.join(cleaned_name.split()).strip(' .?!,')
        if len(cleaned_name) >= 2:
            g = build_voice_garment_payload({'name': cleaned_name})
            if g:
                actions.append({
                    'op': 'add_garment',
                    'garment': g,
                    'equip_now': any(k in text for k in ['입혀', '입어', '걸쳐', '코디해']),
                    'reason': f'{g["name"]} 옷장 추가',
                })
                return {
                    'reply': f'네! "{g["name"]}" ({g["category"]} · {", ".join(g["colors"])})을(를) 나의 옷장에 바로 추가했어요.',
                    'actions': actions,
                    'quick_followups': ['방금 추가한 옷으로 코디해줘', '나의 옷장 확인하기', '이 옷 세탁법 알려줘'],
                }
    by_slot: dict[str, list[dict]] = {'상의': [], '하의': [], '아우터': [], '신발': []}
    for g in wardrobe:
        slot = _SLOT_MAP.get(str(g.get('category', '')))
        if slot:
            by_slot[slot].append(g)

    current_set = set(current_ids)

    def pick_alt(slot: str, predicate) -> dict | None:
        pool = [g for g in by_slot[slot] if g.get('id') not in current_set and predicate(g)]
        if not pool:
            pool = [g for g in by_slot[slot] if predicate(g)]
        return pool[0] if pool else None

    if any(k in text for k in ['아우터 벗', '재킷 벗', '자켓 벗', '겉옷 벗', '아우터 빼', '아우터 없']):
        actions.append({'op': 'remove', 'slot': '아우터', 'reason': '가볍게 아우터를 벗었어요'})
    elif any(k in text for k in ['아우터', '재킷', '자켓', '코트', '걸쳐', '걸치', '추워', '따뜻']):
        cand = pick_alt('아우터', lambda g: True)
        if cand:
            actions.append({'op': 'equip', 'slot': '아우터', 'garment_id': cand['id'], 'reason': '아우터로 보온감과 무드를 더했어요'})

    if any(k in text for k in ['니트', '부드럽', '부드러', '포근', '따뜻한 상의']):
        cand = pick_alt('상의', lambda g: '니트' in g.get('name', '') or g.get('warmth', 2) >= 3)
        if cand:
            actions.append({'op': 'equip', 'slot': '상의', 'garment_id': cand['id'], 'reason': '부드럽고 따뜻한 인상의 상의로 교체했어요'})
    elif any(k in text for k in ['반팔', '티셔츠', '가볍', '편하게', '캐주얼']):
        cand = pick_alt('상의', lambda g: g.get('category') == '반팔' or g.get('pattern') == '무지')
        if cand:
            actions.append({'op': 'equip', 'slot': '상의', 'garment_id': cand['id'], 'reason': '가볍고 편안한 상의로 바꿨어요'})
    elif any(k in text for k in ['셔츠', '체크', '단정', '깔끔한 상의']):
        cand = pick_alt('상의', lambda g: '셔츠' in g.get('name', '') or g.get('category') == '긴팔')
        if cand:
            actions.append({'op': 'equip', 'slot': '상의', 'garment_id': cand['id'], 'reason': '단정한 상의로 교체했어요'})

    if any(k in text for k in ['어두운 바지', '어둡', '비', '슬랙스', '네이비 바지', '블랙 바지', '단정한 바지']):
        cand = pick_alt('하의', lambda g: any(c in ('검정', '파란 계열', '회색') for c in g.get('colors', [])) and g.get('category') == '긴바지')
        if cand:
            actions.append({'op': 'equip', 'slot': '하의', 'garment_id': cand['id'], 'reason': '차분하고 오염 걱정 적은 어두운 긴바지로 바꿨어요'})
    elif any(k in text for k in ['청바지', '데님']):
        cand = pick_alt('하의', lambda g: '데님' in g.get('name', '') or '파란 계열' in g.get('colors', []))
        if cand:
            actions.append({'op': 'equip', 'slot': '하의', 'garment_id': cand['id'], 'reason': '캐주얼한 데님 팬츠로 교체했어요'})
    elif any(k in text for k in ['베이지 바지', '밝은 바지', '와이드']):
        cand = pick_alt('하의', lambda g: '베이지' in g.get('colors', []))
        if cand:
            actions.append({'op': 'equip', 'slot': '하의', 'garment_id': cand['id'], 'reason': '부드러운 베이지 팬츠로 바꿨어요'})
    elif any(k in text for k in ['반바지', '쇼츠', '시원']):
        cand = pick_alt('하의', lambda g: g.get('category') == '반바지')
        if cand:
            actions.append({'op': 'equip', 'slot': '하의', 'garment_id': cand['id'], 'reason': '활동적이고 시원한 반바지로 바꿨어요'})
    elif any(k in text for k in ['치마', '스커트']):
        cand = pick_alt('하의', lambda g: g.get('category') == '치마')
        if cand:
            actions.append({'op': 'equip', 'slot': '하의', 'garment_id': cand['id'], 'reason': '실루엣이 돋보이는 스커트로 교체했어요'})

    if any(k in text for k in ['카페', '장소 배경', '야외']):
        actions.append({'op': 'set_scene', 'scene': 'cafe', 'reason': '카페 장소 배경으로 전환했어요'})
    elif any(k in text for k in ['스튜디오', '흰 배경', '기본 배경']):
        actions.append({'op': 'set_scene', 'scene': 'studio', 'reason': '깔끔한 스튜디오 배경으로 돌렸어요'})

    if '선글라스' in text:
        val = 'none' if any(k in text for k in ['벗', '빼', '없']) else 'sunglasses'
        actions.append({'op': 'set_accessory', 'kind': 'glasses', 'value': val, 'reason': '선글라스 스타일을 조정했어요'})
    elif '안경' in text:
        val = 'none' if any(k in text for k in ['벗', '빼', '없']) else ('square' if '뿔테' in text or '사각' in text else 'round')
        actions.append({'op': 'set_accessory', 'kind': 'glasses', 'value': val, 'reason': '안경 스타일을 조정했어요'})
    if any(k in text for k in ['모자', '볼캡', '캡', '비니', '베레모']):
        val = 'none' if any(k in text for k in ['벗', '빼', '없']) else ('beanie' if '비니' in text else ('beret' if '베레' in text else 'cap'))
        actions.append({'op': 'set_accessory', 'kind': 'hat', 'value': val, 'reason': '모자 포인트를 조정했어요'})
    if any(k in text for k in ['가방', '백', '크로스', '토트']):
        val = 'none' if any(k in text for k in ['벗', '빼', '없']) else ('tote' if '토트' in text else 'crossbody')
        actions.append({'op': 'set_accessory', 'kind': 'bag', 'value': val, 'reason': '가방 악세사리를 조정했어요'})

    reply = (
        '요청하신 분위기에 맞춰 3D 캐릭터의 착장을 바로 갈아입혀 드렸어요! 돌려보면서 밸런스를 확인해 보세요.'
        if actions
        else '현재 보유 중인 옷장 안에서 바로 바꿀 수 있는 항목을 찾지 못했어요. 상의·하의·아우터나 배경/악세사리 중 바꾸고 싶은 부분을 말씀해 주세요.'
    )
    return {
        'reply': reply,
        'actions': actions,
        'quick_followups': ['여기에 아우터 걸쳐줘', '바지를 어두운 톤으로 바꿔줘', '카페 배경으로 바꿔서 보여줘'],
    }


def fitting_chat(
    message: str,
    history: list[dict] | None = None,
    current_ids: list[str] | None = None,
    wardrobe: list[dict] | None = None,
    context: dict | None = None,
    character: dict | None = None,
    laundry_items: list[dict] | None = None,
) -> dict[str, Any]:
    """Conversational outfit & laundry AI stylist: returns reply + strictly validated outfit actions."""
    started = time.perf_counter()
    wardrobe_list = [g for g in (wardrobe or []) if isinstance(g, dict) and g.get('id')]
    laundry_list = [g for g in (laundry_items or []) if isinstance(g, dict)]
    by_id = {str(g['id']): g for g in wardrobe_list}
    cur_ids = [str(i) for i in (current_ids or [])]
    fallback = _rule_fitting_chat(message, cur_ids, wardrobe_list)

    worn_desc = [
        f'{by_id[i]["name"]}(id={i}, {_SLOT_MAP.get(by_id[i].get("category", ""), by_id[i].get("category", ""))}/{",".join(by_id[i].get("colors", []))}/{by_id[i].get("pattern", "")})'
        for i in cur_ids if i in by_id
    ]
    wardrobe_lines = [
        f'- id="{g["id"]}" | {g.get("name", "")} | 슬롯:{_SLOT_MAP.get(g.get("category", ""), g.get("category", ""))}({g.get("category", "")}) | 색:{",".join(g.get("colors", []))} | 패턴:{g.get("pattern", "무지")} | 보온:{g.get("warmth", 2)}'
        + (f' | 소재:{g["material"]}' if g.get('material') else '')
        + (f' | 마지막착용:{g["lastWornAt"]}' if g.get('lastWornAt') else '')
        + (f' | 착용횟수:{g["wearCount"]}회' if g.get('wearCount') else '')
        for g in wardrobe_list[:35]
    ]
    laundry_lines = [
        f'- {g.get("name", "")} ({g.get("category", "")} / 색:{",".join(g.get("colors", []))} / 소재:{g.get("material") or "일반"} / 상태:{g.get("status", "세탁 대기")})'
        for g in laundry_list[:20]
    ]
    recent_hist = '\n'.join(
        f'{"사용자" if h.get("role") == "user" else "스타일리스트"}: {str(h.get("text", ""))[:160]}'
        for h in (history or [])[-6:]
    )

    cur_scene = str((context or {}).get('scene') or 'studio')
    cur_char = character or {}
    mentioned_city = next((c for c in CITY_COORDS if c in message), None)
    active_city = mentioned_city or str((context or {}).get('city') or '서울')
    live_weather = fetch_live_weather(active_city)
    weather_summary = (
        f'{live_weather["city"]} 실시간 날씨: {live_weather["condition"]}, 현재 {live_weather["temperature"]}°C '
        f'(체감 {live_weather["feels_like"]}°C, 최저 {live_weather["min_temp"]}°C / 최고 {live_weather["max_temp"]}°C, '
        f'강수확률 {live_weather["rain_prob"]}%, 습도 {live_weather["humidity"]}%, 바람 {live_weather["wind_kmh"]}km/h)'
        if live_weather else '실시간 외부 날씨 조회 불가 (현재 설정된 기온 참고)'
    )

    sys_msg = (
        '너는 FITSCENE의 센스 있고 친근한 AI 보이스 코디·옷장 관리·최저가 쇼핑 스타일리스트다.\n'
        '사용자와 자연스러운 일상 대화·날씨 상담·빨래/분리세탁 조언·코디 평가·실시간 쇼핑 추천을 주고받으며, '
        '옷 교체나 아우터 추가/제거가 필요할 때만 구조화된 actions JSON을 반환해라.\n'
        '중요 규칙:\n'
        '1. 일상 대화, 날씨 질문, 빨래통/세탁 방법 질문(예: "지금 빨래통 옷 같이 빨아도 돼?"), 단순 평가 질문일 때는 '
        '현재 착장·[빨래통 목록]·[실시간 외부 날씨]를 근거로 정확히 답하고 actions는 빈 배열 []로 반환해라.\n'
        '2. 사용자가 코디를 바꿔달라고 하면 [선택 가능한 옷장]의 마지막착용(lastWornAt)과 착용횟수(wearCount)를 확인해 '
        '어제 입은 옷이나 세탁 권장 옷은 피하고, 빨래통에 있는 옷은 절대 추천하지 마라. 왜 그 옷을 뺐는지 자연스럽게 말해줘라.\n'
        '3. equip 액션의 garment_id는 반드시 [선택 가능한 옷장]에 적힌 정확한 id만 사용해라. 없는 id나 빨래통 옷은 절대 넣지 마라.\n'
        '4. 특정 부위만 바꾸자고 하면 그 슬롯만 교체하고 나머지는 유지해라. 아우터 벗기는 {"op":"remove","slot":"아우터","reason":"..."}을 써라.\n'
        '5. 사용자가 새 옷을 옷장에 추가/등록해 달라고 하면(예: "검정 후드티 옷장에 추가해줘", "나이키 흰색 바람막이 등록해줘") '
        'actions에 {"op":"add_garment","name":"구체적인 옷 이름","category":"긴팔|반팔|긴바지|반바지|치마|아우터|신발","colors":["검정"],"pattern":"무지|체크|줄무늬|도트|꽃무늬|그래픽","warmth":2,"material":"추정 소재","care_tip":"세탁 한 줄 팁","equip_now":false}을 반드시 넣어라. '
        '사용자가 특정 옷을 빨래통에 넣거나 세탁 완료해 달라고 하면 {"op":"set_laundry","garment_id":"정확한 id","in_laundry":true,"reason":"빨래통 이동"}을 넣어라.\n'
        '6. 사용자가 사고 싶은 옷, 브랜드 제품, 쇼핑몰 링크, 할인·최저가 검색을 요청하면 "shopping_query"에 구체적인 검색어(예: "나이키 블랙 바람막이", "블랙 페니 로퍼")를 넣어라. '
        '옷장 추가 요청일 때는 shopping_query를 비워라.\n'
        '7. 반드시 아래 JSON 스키마만 출력해라:\n'
        '{"reply":"친근하고 자연스러운 한국어 응답 (1~3문장, 말로 읽기 좋은 간결한 구어체)",'
        '"actions":[],'
        '"shopping_query":"",'
        '"quick_followups":["대화를 자연스럽게 이어갈 짧은 버튼 1","버튼 2","버튼 3"]}'
    )
    user_msg = (
        f'[오늘 날짜] {(context or {}).get("date") or "오늘"}\n'
        f'[실시간 외부 날씨] {weather_summary}\n'
        f'[현재 조건] {json.dumps(context or {}, ensure_ascii=False)}\n'
        f'[현재 코디 보드에 선택된 옷]\n{", ".join(worn_desc) or "없음"}\n\n'
        f'[선택 가능한 옷장 (사용 가능 · 반드시 이 id만 사용)]\n' + ('\n'.join(wardrobe_lines) or '없음') + '\n\n'
        f'[현재 빨래통에 담긴 옷 (추천 제외 대상 · 세탁 질문 시 참고)]\n' + ('\n'.join(laundry_lines) or '비어 있음') + '\n\n'
        + (f'[최근 대화]\n{recent_hist}\n\n' if recent_hist else '')
        + f'[사용자 말]\n{message}'
    )

    llm_data, engine = call_llm_json(sys_msg, user_msg, max_tokens=750)

    result = dict(fallback)
    if live_weather and engine == 'local-rule' and any(k in message for k in ['날씨', '기온', '추워', '더워', '비', '눈', '밖']):
        result['reply'] = f'지금 {weather_summary}예요! ' + result['reply']

    if isinstance(llm_data, dict):
        validated_actions: list[dict[str, Any]] = []
        raw_actions = llm_data.get('actions')
        cur_id_set = set(cur_ids)
        if isinstance(raw_actions, list):
            for act in raw_actions[:6]:
                if not isinstance(act, dict):
                    continue
                op = str(act.get('op') or '').strip()
                reason = str(act.get('reason') or '').strip()[:80]
                if op == 'equip':
                    gid = str(act.get('garment_id') or '').strip()
                    g = by_id.get(gid)
                    if not g or gid in cur_id_set:
                        continue
                    slot = _SLOT_MAP.get(str(g.get('category', '')))
                    if not slot:
                        continue
                    validated_actions.append({
                        'op': 'equip',
                        'slot': slot,
                        'garment_id': gid,
                        'reason': reason or f'{g.get("name", "")} 착용',
                    })
                elif op == 'remove':
                    slot = str(act.get('slot') or '').strip()
                    has_outer = any(by_id.get(i, {}).get('category') == '아우터' for i in cur_ids)
                    if slot == '아우터' and has_outer:
                        validated_actions.append({
                            'op': 'remove',
                            'slot': '아우터',
                            'reason': reason or '아우터 제거',
                        })
                elif op == 'set_scene':
                    sc = str(act.get('scene') or '').strip()
                    if sc in ('studio', 'cafe') and sc != cur_scene:
                        validated_actions.append({
                            'op': 'set_scene',
                            'scene': sc,
                            'reason': reason or ('카페 배경 적용' if sc == 'cafe' else '스튜디오 배경 적용'),
                        })
                elif op == 'set_accessory':
                    kind = str(act.get('kind') or '').strip()
                    val = str(act.get('value') or '').strip()
                    if kind in _VALID_ACCESSORIES and val in _VALID_ACCESSORIES[kind] and str(cur_char.get(kind) or 'none') != val:
                        validated_actions.append({
                            'op': 'set_accessory',
                            'kind': kind,
                            'value': val,
                            'reason': reason or f'{kind} 스타일 변경',
                        })
                elif op == 'add_garment':
                    g_payload = build_voice_garment_payload(act.get('garment') if isinstance(act.get('garment'), dict) else act)
                    if g_payload:
                        validated_actions.append({
                            'op': 'add_garment',
                            'garment': g_payload,
                            'equip_now': bool(act.get('equip_now')),
                            'reason': reason or f'{g_payload["name"]} 옷장 추가',
                        })
                elif op == 'set_laundry':
                    gid = str(act.get('garment_id') or '').strip()
                    all_ids = set(by_id.keys()) | {str(x.get('id')) for x in laundry_list if x.get('id')}
                    if gid in all_ids:
                        in_l = bool(act.get('in_laundry', True))
                        validated_actions.append({
                            'op': 'set_laundry',
                            'garment_id': gid,
                            'in_laundry': in_l,
                            'reason': reason or ('빨래통 이동' if in_l else '세탁 완료'),
                        })

        reply_text = str(llm_data.get('reply') or '').strip()
        if reply_text:
            result['reply'] = reply_text
        if isinstance(raw_actions, list):
            if validated_actions:
                result['actions'] = validated_actions
            elif any(a.get('op') == 'add_garment' for a in fallback.get('actions', [])):
                # Preserve deterministic add_garment if LLM forgot to emit the action on an explicit add request
                result['actions'] = fallback['actions']
            else:
                result['actions'] = []
        raw_followups = llm_data.get('quick_followups')
        if isinstance(raw_followups, list):
            fups = [str(x).strip() for x in raw_followups if str(x).strip()][:3]
            if fups:
                result['quick_followups'] = fups

    # Enrich any voice/chat-added garments with AI studio image + internet-researched material & care instructions
    is_wardrobe_add = any(a.get('op') == 'add_garment' for a in result.get('actions', []))
    if is_wardrobe_add:
        from server.style_llm import enrich_voice_garment
        enriched_notes: list[str] = []
        for act in result.get('actions', []):
            if act.get('op') == 'add_garment' and isinstance(act.get('garment'), dict):
                try:
                    act['garment'] = enrich_voice_garment(act['garment'], allow_network=True)
                    g = act['garment']
                    img_lbl = g.get('imageSource') or ('이미지 생성 완료' if g.get('image') else '')
                    care_lbl = g.get('careTip') or ''
                    mat_lbl = g.get('material') or ''
                    note_bits = [b for b in [img_lbl, f'소재: {mat_lbl}' if mat_lbl else '', f'세탁법: {care_lbl}' if care_lbl else ''] if b]
                    if note_bits:
                        enriched_notes.append(' · '.join(note_bits))
                except Exception:
                    pass
        if enriched_notes and '세탁' not in result['reply']:
            result['reply'] = f'{result["reply"]} ({enriched_notes[0]})'

    # Real-time shopping links & lowest-price deals in chat (skip when user asked to add to wardrobe!)
    shopping_query = ''
    if not is_wardrobe_add:
        if isinstance(llm_data, dict):
            shopping_query = str(llm_data.get('shopping_query') or '').strip()
        if not shopping_query and any(
            k in message for k in ['최저가', '할인', '링크', '쇼핑몰', '살까', '살만', '사려고', '구매', '무신사', '29cm', '29CM', '나이키', '아디다스', '뉴발란스', '얼마']
        ):
            shopping_query = re.sub(r'(최저가|할인|링크|보내줘|알려줘|찾아줘|추천해줘|추천해 줘|검색해줘|쇼핑몰|에서|로|좀|줘)', ' ', message).strip()
            shopping_query = ' '.join(shopping_query.split())[:60]

    shopping_deals: list[dict[str, Any]] = []
    if shopping_query:
        try:
            from server.style_llm import search_shopping_deals_for_chat
            shop_res = search_shopping_deals_for_chat(shopping_query, limit=3)
            shopping_deals = shop_res.get('deals') or []
            if shopping_deals and shop_res.get('lowest_price', 0) > 0 and str(shop_res['lowest_price']) not in result['reply'].replace(',', ''):
                disc_note = f' (최대 {shop_res["max_discount"]}% 할인)' if shop_res.get('max_discount', 0) > 0 else ''
                result['reply'] = f'{result["reply"]} 지금 확인된 최저가는 {shop_res["lowest_price"]:,}원{disc_note}이고, 아래 링크에서 바로 이동할 수 있어요.'
        except Exception:
            shopping_deals = []

    result['shopping_query'] = shopping_query
    result['shopping_deals'] = shopping_deals
    result['live_weather'] = live_weather
    result['engine'] = engine
    result['inference_ms'] = round((time.perf_counter() - started) * 1000, 1)
    return result


# Voice profiles calibrated from models/voice_ref.mp3 (male) & models/voice_ref_female.mp3 (female)
DEFAULT_TTS_MODEL = 'gemini-2.5-flash-preview-tts'
DEFAULT_TTS_VOICE = 'Orus'
VOICE_PROFILES: dict[str, dict[str, str]] = {
    'male': {
        'voice': 'Orus',
        'ref_file': 'voice_ref.mp3',
        'ref_text': '우리는 오늘을 살아야 한다. 내일은 미지의 세계이다.',
        'label': '남성 목소리 (Orus)',
    },
    'female': {
        'voice': 'Kore',
        'ref_file': 'voice_ref_female.mp3',
        'ref_text': '안녕하세요, 유니입니다. 이 목소리는 뚜렷한 딕션과 자연스러운 몰입감을 갖춘 한국 여성 목소리로 지식부터 교육 내레이션까지 폭넓게 활용할 수 있습니다.',
        'label': '여성 목소리 (Kore)',
    },
}
_TTS_CACHE: dict[str, tuple[bytes, str]] = {}


def resolve_voice_profile(gender: str | None = None, voice_name: str | None = None) -> dict[str, str]:
    key = 'female' if str(gender or '').strip().lower() == 'female' else 'male'
    prof = dict(VOICE_PROFILES[key])
    if voice_name and voice_name.strip():
        prof['voice'] = voice_name.strip()
    return prof


def _pcm16_to_wav(pcm: bytes, sample_rate: int = 24000, channels: int = 1) -> bytes:
    byte_rate = sample_rate * channels * 2
    block_align = channels * 2
    header = struct.pack(
        '<4sI4s4sIHHIIHH4sI',
        b'RIFF',
        36 + len(pcm),
        b'WAVE',
        b'fmt ',
        16,
        1,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        16,
        b'data',
        len(pcm),
    )
    return header + pcm


def synthesize_speech(text: str, voice_name: str | None = None, gender: str | None = None) -> tuple[bytes, str, str]:
    """Synthesize clean Korean speech (no style prefix!) for selected male/female voice (0원)."""
    clean = re.sub(r'[*#_`~\[\]]+', '', text).strip()[:500]
    if not clean:
        raise ValueError('읽을 텍스트가 비어 있습니다.')

    load_dotenv()
    norm_gender = 'female' if str(gender or '').strip().lower() == 'female' else 'male'
    prof = resolve_voice_profile(gender=norm_gender, voice_name=voice_name)
    voice = prof['voice']
    cache_key = f'{norm_gender}:{voice}:{clean}'
    if cache_key in _TTS_CACHE:
        audio_bytes, mime = _TTS_CACHE[cache_key]
        return audio_bytes, mime, f'cached ({voice})'

    # 1. Optional zero-shot voice clone endpoint (automatically selects male/female ref audio)
    clone_url = os.environ.get('FITSCENE_VOICE_CLONE_URL', '').strip().rstrip('/')
    ref_path = ROOT / 'models' / prof['ref_file']
    if clone_url and ref_path.is_file():
        try:
            payload = json.dumps({
                'text': clean,
                'language': 'ko',
                'ref_audio_b64': base64.b64encode(ref_path.read_bytes()).decode('ascii'),
                'ref_text': prof['ref_text'],
            }).encode('utf-8')
            req = urllib.request.Request(
                f'{clone_url}/tts',
                data=payload,
                headers={'Content-Type': 'application/json'},
                method='POST',
            )
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                raw = resp.read()
                ctype = resp.headers.get('Content-Type', 'audio/wav').split(';')[0]
            if len(raw) > 512:
                _TTS_CACHE[cache_key] = (raw, ctype)
                return raw, ctype, f'zero-shot-clone ({prof["ref_file"]})'
        except Exception:
            pass

    # 2. Gemini Free Tier Neural TTS (prefer gemini-2.5-flash-preview-tts for natural Orus/Kore Korean!)
    gemini_key = os.environ.get('GEMINI_API_KEY', '').strip()
    if not gemini_key:
        raise RuntimeError('GEMINI_API_KEY가 설정되어 있지 않습니다.')

    configured = os.environ.get('GEMINI_TTS_MODEL', '').strip()
    candidates = []
    for m in (DEFAULT_TTS_MODEL, configured, 'gemini-3.1-flash-tts-preview', 'gemini-3.8-flash-lite-tts'):
        if m and m not in candidates:
            candidates.append(m)

    body = {
        'contents': [{'role': 'user', 'parts': [{'text': clean}]}],
        'generationConfig': {
            'responseModalities': ['AUDIO'],
            'speechConfig': {
                'voiceConfig': {
                    'prebuiltVoiceConfig': {'voiceName': voice},
                }
            },
        },
    }
    payload_bytes = json.dumps(body).encode('utf-8')
    last_err = ''
    for model in candidates:
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}'
        req = urllib.request.Request(
            url,
            data=payload_bytes,
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=14.0) as resp:
                data = json.loads(resp.read().decode('utf-8', errors='replace'))
            parts = data.get('candidates', [{}])[0].get('content', {}).get('parts', [])
            inline = next((p.get('inlineData') for p in parts if isinstance(p, dict) and p.get('inlineData')), None)
            if not inline or not inline.get('data'):
                continue
            raw = base64.b64decode(inline['data'])
            mime = str(inline.get('mimeType') or 'audio/wav')
            if raw[:4] != b'RIFF' or 'L16' in mime or 'pcm' in mime.lower():
                m_rate = re.search(r'rate=(\d+)', mime)
                rate = int(m_rate.group(1)) if m_rate else 24000
                raw = _pcm16_to_wav(raw, sample_rate=rate)
                mime = 'audio/wav'
            if len(_TTS_CACHE) > 40:
                _TTS_CACHE.pop(next(iter(_TTS_CACHE)))
            _TTS_CACHE[cache_key] = (raw, mime)
            return raw, mime, f'Gemini TTS ({model} · {voice})'
        except Exception as exc:
            last_err = str(exc)
            continue

    raise RuntimeError(f'음성 합성에 실패했습니다: {last_err[:120]}')


def _rule_laundry_guide(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic Korean laundry separation & per-item care fallback."""
    bright: list[str] = []
    dark_vivid: list[str] = []
    delicate: list[str] = []
    hand_only: list[str] = []
    guides: list[dict[str, Any]] = []

    for g in items:
        name = str(g.get('name') or '의류')
        cat = str(g.get('category') or '')
        cols = [str(c) for c in (g.get('colors') or [])]
        mat = str(g.get('material') or '')
        lower_all = f'{name} {mat} {cat}'.lower()

        is_shoe = cat == '신발' or '스니커즈' in name or '신발' in name
        is_knit_wool = any(k in lower_all for k in ['니트', '울', '캐시미어', '스웨터', '테일러드', '코트', '블레이저'])
        is_denim = any(k in lower_all for k in ['데님', '청바지', '진'])
        is_bright = all(c in ('흰색', '베이지') for c in cols) and bool(cols)
        is_vivid = any(c in ('빨간 계열', '분홍 계열', '파란 계열', '검정', '초록 계열') for c in cols)

        if is_shoe:
            hand_only.append(name)
            guides.append({
                'id': str(g.get('id') or name),
                'name': name,
                'material': mat or '합성가죽·캔버스',
                'course': '세탁기 금지 · 부분 손세탁',
                'temp': '미지근한 물',
                'detergent': '중성세제 소량',
                'drying': '신문지를 넣어 통풍 잘되는 그늘 건조',
                'tip': '세탁기 탈수 시 형태 변형·접착 손상 위험이 있어요.',
            })
        elif is_knit_wool:
            delicate.append(name)
            guides.append({
                'id': str(g.get('id') or name),
                'name': name,
                'material': mat or '울·니트 혼방',
                'course': '울/섬세 코스 (세탁망 필수)',
                'temp': '찬물~30°C 이하',
                'detergent': '울샴푸(중성세제)',
                'drying': '비틀어 짜지 말고 수건으로 물기 제거 후 뉘어서 건조',
                'tip': '건조기나 옷걸이 건조 시 수축·늘어남 주의!',
            })
        elif is_denim:
            dark_vivid.append(name)
            guides.append({
                'id': str(g.get('id') or name),
                'name': name,
                'material': mat or '코튼 데님',
                'course': '표준/울 코스 (지퍼 잠그고 뒤집기)',
                'temp': '찬물 (30°C 이하)',
                'detergent': '중성 액체세제 (표백제 금지)',
                'drying': '뒤집은 상태로 그늘 자연 건조',
                'tip': '물빠짐이 있어 흰색·베이지 옷과 반드시 분리 세탁하세요.',
            })
        else:
            if is_bright and not is_vivid:
                bright.append(name)
            else:
                dark_vivid.append(name)
            guides.append({
                'id': str(g.get('id') or name),
                'name': name,
                'material': mat or '면 혼방',
                'course': '표준 코스 (30°C)' if cat != '치마' else '세탁망 약세탁',
                'temp': '30°C 이하',
                'detergent': '일반/중성 액체세제',
                'drying': '털어서 옷걸이 자연 건조',
                'tip': '어두운 색·빨간 계열과 밝은 색은 분리하면 이염을 막을 수 있어요.',
            })

    groups: list[dict[str, Any]] = []
    if bright:
        groups.append({
            'title': '흰색 · 밝은 색 그룹',
            'course': '표준 코스 · 30°C',
            'detergent': '중성/일반 액체세제',
            'warning': '어두운 옷·데님·빨간 계열과 섞으면 이염될 수 있어 단독 세탁하세요.',
            'item_names': bright,
        })
    if dark_vivid:
        groups.append({
            'title': '어두운 색 · 데님 · 유색 그룹',
            'course': '찬물 표준/약세탁 (데님은 뒤집기)',
            'detergent': '중성 액체세제 (표백제 제외)',
            'warning': '첫 세탁이거나 데님·빨간 계열이 있으면 찬물로 짧게 돌려 물빠짐을 줄이세요.',
            'item_names': dark_vivid,
        })
    if delicate:
        groups.append({
            'title': '니트 · 울 · 아우터 섬세 그룹',
            'course': '울/섬세 코스 · 찬물~30°C (세탁망)',
            'detergent': '울샴푸 (중성세제)',
            'warning': '건조기 금지! 탈수는 약하게 하고 평평하게 뉘어서 말려 주세요.',
            'item_names': delicate,
        })
    if hand_only:
        groups.append({
            'title': '세탁기 제외 · 부분 세척',
            'course': '젖은 천·솔 부분 세척',
            'detergent': '중성세제 소량',
            'warning': '신발은 의류와 분리해 그늘에서 자연 건조해 주세요.',
            'item_names': hand_only,
        })

    can_together = len(groups) <= 1 and not hand_only
    summary = (
        '현재 담은 옷들은 색상과 소재가 비슷해 한 번에 함께 세탁해도 괜찮아요.'
        if can_together
        else f'이염과 옷감 손상을 막기 위해 총 {len(groups)}개 그룹으로 나누어 세탁하는 것을 추천해요.'
    )
    return {
        'summary': summary,
        'can_wash_together': can_together,
        'groups': groups,
        'item_guides': guides,
    }


def generate_laundry_guide(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Generate AI color-bleeding separation & per-item laundry care guide (Gemini + rule fallback)."""
    started = time.perf_counter()
    clean_items = [g for g in (items or []) if isinstance(g, dict) and g.get('name')]
    if not clean_items:
        return {
            'summary': '빨래통이 비어 있어요. 옷장에서 [빨래통]을 눌러 세탁할 옷을 담아 보세요.',
            'can_wash_together': True,
            'groups': [],
            'item_guides': [],
            'engine': 'local-rule',
            'inference_ms': 0.0,
        }

    fallback = _rule_laundry_guide(clean_items)
    items_desc = '\n'.join(
        f'- id="{g.get("id", "")}" | 이름:{g.get("name", "")} | 종류:{g.get("category", "")} | 색:{",".join(g.get("colors", []))} | 패턴:{g.get("pattern", "무지")} | 소재:{g.get("material") or "추정필요"} | 착용횟수:{g.get("wearCount", 0)}회'
        for g in clean_items[:20]
    )
    sys_msg = (
        '너는 한국 가정 세탁·의류 관리 전문가 AI다. 빨래통에 담긴 옷 목록을 보고 '
        '색상 이염 주의 분리 세탁 그룹과 옷별 맞춤 세탁법을 아래 JSON 스키마로만 정확히 작성해라.\n'
        '중요 원칙: 흰색/베이지 vs 검정/네이비/데님/빨간 계열은 반드시 분리하고, 니트/울/테일러드는 울코스·뉘어서 건조·드라이클리닝을 안내해라.\n'
        'JSON 스키마:\n'
        '{"summary":"전체 세탁 핵심 요약 한국어 1~2문장",'
        '"can_wash_together":true|false,'
        '"groups":[{"title":"그룹명","course":"세탁코스·온도","detergent":"추천 세제","warning":"주의사항 한 문장","item_names":["옷이름1"]}],'
        '"item_guides":[{"id":"옷id","name":"옷이름","material":"소재","course":"세탁코스","temp":"물온도","detergent":"세제","drying":"건조법","tip":"핵심 주의 팁 한 문장"}]}'
    )
    user_msg = f'[세탁 대상 의류 목록]\n{items_desc}'
    llm_data, engine = call_llm_json(sys_msg, user_msg, max_tokens=1100)

    result = dict(fallback)
    if isinstance(llm_data, dict):
        if str(llm_data.get('summary') or '').strip():
            result['summary'] = str(llm_data['summary']).strip()
        if isinstance(llm_data.get('can_wash_together'), bool):
            result['can_wash_together'] = llm_data['can_wash_together']
        if isinstance(llm_data.get('groups'), list) and llm_data['groups']:
            valid_groups = []
            for grp in llm_data['groups'][:5]:
                if isinstance(grp, dict) and grp.get('title') and isinstance(grp.get('item_names'), list):
                    valid_groups.append({
                        'title': str(grp['title']).strip(),
                        'course': str(grp.get('course') or '표준 코스 · 30°C').strip(),
                        'detergent': str(grp.get('detergent') or '중성 액체세제').strip(),
                        'warning': str(grp.get('warning') or '').strip(),
                        'item_names': [str(x) for x in grp['item_names'] if x],
                    })
            if valid_groups:
                result['groups'] = valid_groups
        if isinstance(llm_data.get('item_guides'), list) and llm_data['item_guides']:
            valid_guides = []
            for ig in llm_data['item_guides'][:20]:
                if isinstance(ig, dict) and ig.get('name'):
                    valid_guides.append({
                        'id': str(ig.get('id') or ig['name']),
                        'name': str(ig['name']).strip(),
                        'material': str(ig.get('material') or '면 혼방').strip(),
                        'course': str(ig.get('course') or '표준 코스').strip(),
                        'temp': str(ig.get('temp') or '30°C 이하').strip(),
                        'detergent': str(ig.get('detergent') or '중성 액체세제').strip(),
                        'drying': str(ig.get('drying') or '그늘 자연 건조').strip(),
                        'tip': str(ig.get('tip') or '').strip(),
                    })
            if valid_guides:
                result['item_guides'] = valid_guides

    result['engine'] = engine
    result['inference_ms'] = round((time.perf_counter() - started) * 1000, 1)
    return result
