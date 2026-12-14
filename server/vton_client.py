"""Backend proxy for 2D Virtual Try-On (FASHN VTON v1.5 on free Google Colab T4 GPU).

Forwards try-on requests from FITSCENE frontend to the configured Colab/remote VTON URL
without ever retaining user photos on disk.
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from PIL import Image
from server.llm_client import load_dotenv

VALID_VTON_CATEGORIES = {'tops', 'bottoms', 'one-pieces'}
CATEGORY_ALIAS = {
    '상의': 'tops',
    '긴팔': 'tops',
    '반팔': 'tops',
    '아우터': 'tops',
    '하의': 'bottoms',
    '긴바지': 'bottoms',
    '반바지': 'bottoms',
    '치마': 'bottoms',
    '원피스': 'one-pieces',
}


def vton_status() -> dict[str, Any]:
    load_dotenv()
    url = (os.environ.get('VTON_API_URL') or os.environ.get('COLAB_GPU_URL') or '').strip().rstrip('/')
    return {
        'configured': bool(url and url.startswith(('http://', 'https://'))),
        'has_env_url': bool(url),
    }


def normalize_vton_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip('/')
    if url.endswith('/tryon'):
        url = url[:-6].rstrip('/')
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        raise ValueError('유효한 http:// 또는 https:// Colab VTON 서버 주소를 입력해 주세요.')
    return url


def normalize_vton_category(raw_cat: str) -> str:
    c = (raw_cat or 'tops').strip().lower()
    if c in VALID_VTON_CATEGORIES:
        return c
    return CATEGORY_ALIAS.get(raw_cat.strip(), 'tops')


def _ensure_data_url(image_or_url: str, label: str) -> str:
    """Accept either a data:image/... base64 URI or an https:// product image URL (converted in memory)."""
    val = (image_or_url or '').strip()
    if val.startswith(('data:image/jpeg;base64,', 'data:image/png;base64,', 'data:image/webp;base64,')):
        return val
    if val.startswith(('http://', 'https://')):
        parsed = urllib.parse.urlparse(val)
        if not parsed.netloc:
            raise ValueError(f'{label} 이미지 주소가 올바르지 않아요.')
        try:
            req = urllib.request.Request(
                val,
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'},
            )
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                raw = resp.read(10_000_000)
            img = Image.open(io.BytesIO(raw)).convert('RGB')
            buf = io.BytesIO()
            img.save(buf, format='JPEG', quality=92)
            return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')
        except Exception as exc:
            raise ValueError(f'{label} 상품 이미지를 불러오지 못했어요: {exc}') from exc
    raise ValueError(f'{label} 이미지(JPEG/PNG/WEBP)가 필요합니다.')


def proxy_vton_tryon(
    person_image: str,
    garment_image: str,
    category: str = 'tops',
    vton_url: str = '',
) -> dict[str, Any]:
    """Forward person + garment images to remote virtual try-on /tryon endpoint."""
    started = time.perf_counter()
    load_dotenv()

    person_data = _ensure_data_url(person_image, '인물/아바타')
    garment_data = _ensure_data_url(garment_image, '의류')

    target_raw = (vton_url or os.environ.get('VTON_API_URL') or os.environ.get('COLAB_GPU_URL') or '').strip()
    if not target_raw:
        raise ValueError(
            '외부 고화질 서버 주소가 설정되지 않았습니다. '
            '설정에서 무료 Google Colab 터널 주소(https://...trycloudflare.com)를 입력해 주세요.'
        )

    base_url = normalize_vton_url(target_raw)
    vton_cat = normalize_vton_category(category)

    payload = json.dumps({
        'person_image': person_data,
        'garment_image': garment_data,
        'category': vton_cat,
    }).encode('utf-8')

    req = urllib.request.Request(
        f'{base_url}/tryon',
        data=payload,
        headers={'Content-Type': 'application/json', 'User-Agent': 'FITSCENE-VTON-Proxy/1.0'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            ctype = (resp.headers.get('Content-Type') or '').lower()
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')[:240]
        raise RuntimeError(f'Colab VTON 서버 오류 (HTTP {exc.code}): {detail}') from exc
    except Exception as exc:
        raise RuntimeError(f'Colab VTON 서버에 연결하지 못했어요. 터널이 실행 중인지 확인해 주세요. ({exc})') from exc

    if 'application/json' in ctype:
        data = json.loads(raw.decode('utf-8', errors='replace'))
        out_image = str(data.get('image') or '')
        if not out_image.startswith('data:image/'):
            raise RuntimeError('VTON 서버가 유효한 결과 이미지를 반환하지 않았습니다.')
        engine = str(data.get('engine') or 'FASHN VTON v1.5 (Colab)')
    elif ctype.startswith('image/'):
        mime = ctype.split(';')[0]
        out_image = f'data:{mime};base64,' + base64.b64encode(raw).decode('ascii')
        engine = 'FASHN VTON v1.5 (Colab)'
    else:
        raise RuntimeError('VTON 서버 응답 형식을 해석하지 못했습니다.')

    return {
        'ok': True,
        'image': out_image,
        'category': vton_cat,
        'engine': engine,
        'inference_ms': round((time.perf_counter() - started) * 1000, 1),
    }
