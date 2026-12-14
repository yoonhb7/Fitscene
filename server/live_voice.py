"""Real-time bidirectional Gemini Live API WebSocket proxy for FITSCENE 3D AI Fitting Room.

Keeps GEMINI_API_KEY strictly on the FastAPI backend, streams 16kHz/24kHz PCM audio
between the browser and Gemini Live (`gemini-3.1-flash-live-preview`), and executes
validated 3D avatar tool calls (garment equip/remove, scene switch, accessories, live weather).
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from server.llm_client import (
    CITY_COORDS,
    _SLOT_MAP,
    _VALID_ACCESSORIES,
    build_voice_garment_payload,
    fetch_live_weather,
    load_dotenv,
    resolve_voice_profile,
)
from server.style_llm import enrich_voice_garment, search_shopping_deals_for_chat

DEFAULT_LIVE_MODEL = 'gemini-3.1-flash-live-preview'
GEMINI_LIVE_WS_BASE = (
    'wss://generativelanguage.googleapis.com/ws/'
    'google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent'
)

# Foreign non-Korean scripts that Gemini Live ASR occasionally hallucinates on ambient noise
_FOREIGN_SCRIPT_RE = re.compile(
    r'[\u0400-\u052F\u0590-\u06FF\u0900-\u0EFF\u0F00-\u109F\u1780-\u17FF'
    r'\u1EA0-\u1EF9\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]+'
)
_HANGUL_RE = re.compile(r'[가-힣ㄱ-ㅎㅏ-ㅣ]')
_ASCII_WORD_RE = re.compile(r'[A-Za-z0-9]{2,}')


def sanitize_korean_transcript(text: str) -> str:
    """Suppress Thai/Chinese/Japanese/Arabic/Cyrillic ASR hallucinations while keeping Korean & brand names."""
    if not text:
        return ''
    had_foreign = bool(_FOREIGN_SCRIPT_RE.search(text))
    cleaned = _FOREIGN_SCRIPT_RE.sub('', text)
    cleaned = re.sub(r'\s{2,}', ' ', cleaned)
    # If the chunk contained foreign scripts and has no Hangul or meaningful brand word left, drop it completely
    if had_foreign and not _HANGUL_RE.search(cleaned):
        return ''
    if had_foreign and not cleaned.strip():
        return ''
    # Drop isolated stray punctuation left behind after removing foreign noise
    if had_foreign and not _HANGUL_RE.search(cleaned) and not _ASCII_WORD_RE.search(cleaned):
        return ''
    return cleaned


def build_live_setup_payload(
    init_msg: dict[str, Any],
    model: str,
    voice: str,
    live_weather: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Construct Gemini Live setup message + validated wardrobe lookup table."""
    wardrobe_list = [g for g in (init_msg.get('wardrobe') or []) if isinstance(g, dict) and g.get('id')]
    laundry_list = [g for g in (init_msg.get('laundry_items') or []) if isinstance(g, dict)]
    by_id = {str(g['id']): g for g in wardrobe_list}
    cur_ids = [str(i) for i in (init_msg.get('current_ids') or [])]
    context = init_msg.get('context') or {}

    worn_desc = [
        f'{by_id[i]["name"]}(id={i}, {_SLOT_MAP.get(by_id[i].get("category", ""), "")})'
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
        f'- {g.get("name", "")} ({g.get("category", "")} / 색:{",".join(g.get("colors", []))} / 소재:{g.get("material") or "일반"})'
        for g in laundry_list[:20]
    ]
    weather_summary = (
        f'{live_weather["city"]} 실시간 날씨: {live_weather["condition"]}, 현재 {live_weather["temperature"]}도 '
        f'(체감 {live_weather["feels_like"]}도, 강수확률 {live_weather["rain_prob"]}%)'
        if live_weather else '외부 날씨 정보 대기 중'
    )

    sys_text = (
        '너는 FITSCENE의 실시간 한국어 AI 보이스 코디·옷장 관리·최저가 쇼핑 스타일리스트 친구다.\n'
        '사용자는 항상 한국어(ko-KR)로 말하며, 주변 잡음이나 무의미한 소리는 무시하고 한국어로만 자연스럽게 응답해라.\n'
        '간결하고 자연스러운 한국어 구어체(1~2문장)로 또렷하게 대답해라.\n'
        '일상적인 수다, 날씨 상담, 빨래통 분리세탁 질문도 편하게 답해주고, '
        '사용자가 코디 옷이나 아우터를 바꿔달라고 할 때는 즉시 도구를 호출해 코디 보드를 업데이트해라.\n'
        '중요 규칙:\n'
        '- 일상 대화·날씨·빨래 질문일 때는 옷 교체 도구를 호출하지 말고 [빨래통 목록]과 [실시간 외부 날씨]를 근거로 바로 말로 답해라.\n'
        '- 코디를 바꿀 때는 마지막착용(어제 입은 옷)과 빨래통 옷을 피하고, equip_garment에는 [선택 가능한 옷장]의 정확한 id만 사용해라.\n'
        '- 사용자가 새 옷을 옷장에 추가·등록해 달라고 하면(예: "검정 후드티 옷장에 추가해줘", "흰색 나이키 바람막이 등록해줘") 반드시 add_garment 도구를 호출해서 실제로 옷장에 저장한 뒤 완료했다고 말해라. 도구를 호출하지 않고 추가했다고 말하지 마라.\n'
        '- 사용자가 특정 옷을 빨래통에 넣거나 세탁 완료해 달라고 하면 set_laundry_status 도구를 호출해 상태를 반영해라.\n'
        '- 다른 도시의 실시간 날씨를 물어보면 get_live_weather(city)를 호출해 정확한 기온을 확인한 뒤 말해라.\n'
        '- 사용자가 사고 싶은 옷, 브랜드 상품, 쇼핑몰 링크, 할인/최저가를 물어보면 반드시 search_shopping_deals(query, mall, category)를 호출해 화면에 실시간 쇼핑몰 링크 카드를 띄워주고, 핵심 최저가와 할인율만 짧게 안내해라.\n\n'
        f'[오늘 날짜] {context.get("date") or "오늘"}\n'
        f'[실시간 외부 날씨] {weather_summary}\n'
        f'[현재 코디 보드에 선택된 옷] {", ".join(worn_desc) or "없음"}\n'
        f'[선택 가능한 옷장]\n' + ('\n'.join(wardrobe_lines) or '없음') + '\n'
        f'[현재 빨래통에 담긴 옷 (추천 제외 · 세탁 질문 시 참고)]\n' + ('\n'.join(laundry_lines) or '비어 있음')
    )

    tools = [{
        'functionDeclarations': [
            {
                'name': 'equip_garment',
                'description': '보유 중인 옷 1벌을 코디 보드에 즉시 갈아입힌다 (상의·하의·아우터·신발).',
                'parameters': {
                    'type': 'OBJECT',
                    'properties': {
                        'garment_id': {'type': 'STRING', 'description': '선택 가능한 옷장 목록에 있는 정확한 id'},
                        'reason': {'type': 'STRING', 'description': '교체 이유 짧은 한국어'},
                    },
                    'required': ['garment_id'],
                },
            },
            {
                'name': 'remove_outer',
                'description': '코디 보드에 선택된 아우터를 제거한다.',
                'parameters': {
                    'type': 'OBJECT',
                    'properties': {
                        'reason': {'type': 'STRING', 'description': '제거 이유'},
                    },
                },
            },
            {
                'name': 'set_scene',
                'description': '배경을 스튜디오(studio) 또는 카페(cafe)로 전환한다.',
                'parameters': {
                    'type': 'OBJECT',
                    'properties': {
                        'scene': {'type': 'STRING', 'description': 'studio 또는 cafe'},
                        'reason': {'type': 'STRING'},
                    },
                    'required': ['scene'],
                },
            },
            {
                'name': 'set_accessory',
                'description': '안경·모자·가방 악세사리를 착용하거나 해제한다.',
                'parameters': {
                    'type': 'OBJECT',
                    'properties': {
                        'kind': {'type': 'STRING', 'description': 'glasses, hat, 또는 bag'},
                        'value': {'type': 'STRING', 'description': 'glasses: none|round|square|sunglasses, hat: none|cap|beanie|beret, bag: none|crossbody|tote'},
                        'reason': {'type': 'STRING'},
                    },
                    'required': ['kind', 'value'],
                },
            },
            {
                'name': 'get_live_weather',
                'description': '한국 주요 도시의 실시간 외부 날씨(기온·체감·비 여부)를 조회한다.',
                'parameters': {
                    'type': 'OBJECT',
                    'properties': {
                        'city': {'type': 'STRING', 'description': '서울, 부산, 제주, 인천, 대구, 대전, 광주 등'},
                    },
                    'required': ['city'],
                },
            },
            {
                'name': 'search_shopping_deals',
                'description': '실시간 쇼핑몰에서 할인율과 최저가를 비교해 클릭 가능한 구매 링크 카드를 채팅창에 즉시 띄운다.',
                'parameters': {
                    'type': 'OBJECT',
                    'properties': {
                        'query': {'type': 'STRING', 'description': '검색할 구체적인 옷·브랜드 키워드 (예: 나이키 블랙 바람막이, 블랙 페니 로퍼)'},
                        'mall': {'type': 'STRING', 'description': '원하는 브랜드나 쇼핑몰 (예: 무신사, 29CM, 나이키, 없으면 빈 문자열)'},
                        'category': {'type': 'STRING', 'description': '아우터|긴팔|반팔|긴바지|반바지|치마|신발 (선택)'},
                    },
                    'required': ['query'],
                },
            },
            {
                'name': 'add_garment',
                'description': '사용자의 나의 옷장에 새로운 옷 1벌을 실제로 추가·저장한다. 사용자가 옷장에 옷을 추가/등록해 달라고 할 때 반드시 호출한다.',
                'parameters': {
                    'type': 'OBJECT',
                    'properties': {
                        'name': {'type': 'STRING', 'description': '추가할 옷의 구체적인 이름 (예: 검정 오버핏 후드티, 나이키 흰색 바람막이)'},
                        'category': {'type': 'STRING', 'description': '반드시 긴팔|반팔|긴바지|반바지|치마|아우터|신발 중 하나'},
                        'colors': {
                            'type': 'ARRAY',
                            'items': {'type': 'STRING'},
                            'description': '파란 계열|빨간 계열|초록 계열|베이지|흰색|검정|회색|분홍 계열 중 1~2개',
                        },
                        'pattern': {'type': 'STRING', 'description': '무지|체크|줄무늬|도트|꽃무늬|그래픽 중 하나 (기본 무지)'},
                        'warmth': {'type': 'INTEGER', 'description': '보온성 1(가벼움), 2(보통), 3(도톰함)'},
                        'material': {'type': 'STRING', 'description': '추정 소재 (예: 면 100%, 울 니트, 데님, 나일론)'},
                        'care_tip': {'type': 'STRING', 'description': '짧은 세탁 한 줄 팁'},
                        'equip_now': {'type': 'BOOLEAN', 'description': '추가하자마자 오늘 코디 보드에도 바로 입힐지 여부'},
                    },
                    'required': ['name', 'category'],
                },
            },
            {
                'name': 'set_laundry_status',
                'description': '옷장의 특정 옷을 빨래통에 넣거나(in_laundry=true) 세탁 완료 처리(in_laundry=false)한다.',
                'parameters': {
                    'type': 'OBJECT',
                    'properties': {
                        'garment_id': {'type': 'STRING', 'description': '대상 옷의 id 또는 이름'},
                        'in_laundry': {'type': 'BOOLEAN', 'description': 'true면 빨래통 이동, false면 세탁 완료(사용 가능)'},
                        'reason': {'type': 'STRING'},
                    },
                    'required': ['garment_id', 'in_laundry'],
                },
            },
        ]
    }]

    setup_msg = {
        'setup': {
            'model': f'models/{model}',
            'generationConfig': {
                'responseModalities': ['AUDIO'],
                'speechConfig': {
                    'voiceConfig': {'prebuiltVoiceConfig': {'voiceName': voice}}
                },
            },
            'outputAudioTranscription': {},
            'inputAudioTranscription': {},
            'systemInstruction': {'parts': [{'text': sys_text}]},
            'tools': tools,
        }
    }
    return setup_msg, by_id


def validate_tool_call(
    name: str,
    args: dict[str, Any],
    by_id: dict[str, dict[str, Any]],
    state_tracker: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any], dict[str, Any] | None]:
    """Validate a Gemini Live function call -> (fitting_action_or_none, tool_response_dict, live_weather_or_none)."""
    reason = str(args.get('reason') or '').strip()[:80]
    if name == 'equip_garment':
        gid = str(args.get('garment_id') or '').strip()
        g = by_id.get(gid)
        if not g:
            return None, {'ok': False, 'error': f'보유 옷장에 id={gid} 의류가 없습니다.'}, None
        slot = _SLOT_MAP.get(str(g.get('category', '')))
        if not slot:
            return None, {'ok': False, 'error': '지원하지 않는 의류 카테고리입니다.'}, None
        if gid in state_tracker['current_ids']:
            return None, {'ok': True, 'note': f'{g["name"]}은(는) 이미 입고 있습니다.'}, None
        # Update tracker
        state_tracker['current_ids'] = [
            i for i in state_tracker['current_ids']
            if _SLOT_MAP.get(str(by_id.get(i, {}).get('category', ''))) != slot
        ] + [gid]
        action = {'op': 'equip', 'slot': slot, 'garment_id': gid, 'reason': reason or f'{g["name"]} 착용'}
        return action, {'ok': True, 'equipped': g['name'], 'slot': slot}, None

    if name == 'remove_outer':
        had_outer = any(by_id.get(i, {}).get('category') == '아우터' for i in state_tracker['current_ids'])
        if not had_outer:
            return None, {'ok': True, 'note': '현재 아우터를 입고 있지 않습니다.'}, None
        state_tracker['current_ids'] = [
            i for i in state_tracker['current_ids']
            if by_id.get(i, {}).get('category') != '아우터'
        ]
        return {'op': 'remove', 'slot': '아우터', 'reason': reason or '아우터 벗기'}, {'ok': True, 'removed': '아우터'}, None

    if name == 'set_scene':
        sc = str(args.get('scene') or '').strip()
        if sc not in ('studio', 'cafe'):
            return None, {'ok': False, 'error': 'scene은 studio 또는 cafe만 가능합니다.'}, None
        if sc == state_tracker['scene']:
            return None, {'ok': True, 'note': f'이미 {sc} 배경입니다.'}, None
        state_tracker['scene'] = sc
        return {'op': 'set_scene', 'scene': sc, 'reason': reason or ('카페 배경' if sc == 'cafe' else '스튜디오 배경')}, {'ok': True, 'scene': sc}, None

    if name == 'set_accessory':
        kind = str(args.get('kind') or '').strip()
        val = str(args.get('value') or '').strip()
        if kind not in _VALID_ACCESSORIES or val not in _VALID_ACCESSORIES[kind]:
            return None, {'ok': False, 'error': '허용되지 않은 악세사리 값입니다.'}, None
        if str(state_tracker['character'].get(kind) or 'none') == val:
            return None, {'ok': True, 'note': '이미 적용된 악세사리입니다.'}, None
        state_tracker['character'][kind] = val
        return {'op': 'set_accessory', 'kind': kind, 'value': val, 'reason': reason or '악세사리 변경'}, {'ok': True, 'kind': kind, 'value': val}, None

    if name == 'get_live_weather':
        raw_city = str(args.get('city') or '서울').strip()
        city = next((c for c in CITY_COORDS if c in raw_city), '서울')
        lw = fetch_live_weather(city)
        if not lw:
            return None, {'ok': False, 'error': '날씨 정보를 불러오지 못했습니다.'}, None
        return None, {'ok': True, **lw}, lw

    if name == 'search_shopping_deals':
        query = str(args.get('query') or '').strip()
        mall = str(args.get('mall') or '').strip()
        cat = str(args.get('category') or '').strip()
        if not query:
            return None, {'ok': False, 'error': '검색어를 입력해 주세요.'}, None
        shop_res = search_shopping_deals_for_chat(query, mall=mall, category=cat, limit=3)
        summary_items = [
            {
                'title': d['title'],
                'brand': d.get('brand', ''),
                'mall': d.get('mall', ''),
                'sale_price': d.get('sale_price', 0),
                'normal_price': d.get('normal_price', 0),
                'discount_rate': d.get('discount_rate', 0),
                'is_lowest_price': d.get('is_lowest_price', False),
            }
            for d in shop_res['deals']
        ]
        action = {
            'op': 'shopping_deals',
            'query': shop_res['query'],
            'deals': shop_res['deals'],
            'lowest_price': shop_res['lowest_price'],
            'max_discount': shop_res['max_discount'],
        }
        return action, {
            'ok': True,
            'query': shop_res['query'],
            'lowest_price': shop_res['lowest_price'],
            'max_discount': shop_res['max_discount'],
            'deals': summary_items,
            'note': '화면에 클릭 가능한 쇼핑몰·최저가 링크 카드를 표시했습니다. 핵심 최저가와 할인율만 짧게 안내하세요.',
        }, None

    if name == 'add_garment':
        g_payload = build_voice_garment_payload(args)
        if not g_payload:
            return None, {'ok': False, 'error': '추가할 옷 이름을 알려 주세요.'}, None
        # Generate AI garment image + look up real internet fabric & washing instructions!
        if not state_tracker.get('skip_enrich'):
            g_payload = enrich_voice_garment(g_payload, allow_network=True)
        by_id[g_payload['id']] = g_payload
        equip_now = bool(args.get('equip_now'))
        if equip_now:
            slot = _SLOT_MAP.get(g_payload['category'])
            if slot:
                state_tracker['current_ids'] = [
                    i for i in state_tracker['current_ids']
                    if _SLOT_MAP.get(str(by_id.get(i, {}).get('category', ''))) != slot
                ] + [g_payload['id']]
        action = {
            'op': 'add_garment',
            'garment': g_payload,
            'equip_now': equip_now,
            'reason': reason or f'{g_payload["name"]} 옷장 추가',
        }
        return action, {
            'ok': True,
            'added': g_payload['name'],
            'id': g_payload['id'],
            'category': g_payload['category'],
            'colors': g_payload['colors'],
            'material': g_payload.get('material', ''),
            'care_tip': g_payload.get('careTip', ''),
            'has_image': bool(g_payload.get('image')),
            'image_source': g_payload.get('imageSource', ''),
            'equipped': equip_now,
            'note': 'AI 옷 이미지와 인터넷 기반 소재·세탁법까지 함께 찾아 나의 옷장에 저장했습니다. 세탁법 핵심도 한 줄로 같이 알려주세요.',
        }, None

    if name == 'set_laundry_status':
        raw_ref = str(args.get('garment_id') or '').strip()
        in_laundry = bool(args.get('in_laundry', True))
        target = by_id.get(raw_ref)
        if not target and raw_ref:
            target = next((g for g in by_id.values() if raw_ref in str(g.get('name', ''))), None)
        if not target:
            laundry_lookup = state_tracker.get('laundry_by_id') or {}
            target = laundry_lookup.get(raw_ref) or next(
                (g for g in laundry_lookup.values() if raw_ref in str(g.get('name', ''))), None
            )
        if not target or not target.get('id'):
            return None, {'ok': False, 'error': f'"{raw_ref}" 옷을 찾지 못했습니다.'}, None
        action = {
            'op': 'set_laundry',
            'garment_id': target['id'],
            'in_laundry': in_laundry,
            'reason': reason or ('빨래통 이동' if in_laundry else '세탁 완료'),
        }
        return action, {'ok': True, 'garment': target.get('name', ''), 'in_laundry': in_laundry}, None

    return None, {'ok': False, 'error': f'알 수 없는 도구: {name}'}, None


async def handle_fitting_live_ws(websocket: WebSocket) -> None:
    """FastAPI WebSocket endpoint handler proxying Browser <-> Gemini Live API."""
    # Same-origin boundary check for local security
    origin = websocket.headers.get('origin')
    host = websocket.headers.get('host', '')
    if origin and host:
        allowed_hosts = {host, f'http://{host}', f'https://{host}'}
        if origin.rstrip('/') not in allowed_hosts:
            await websocket.close(code=1008, reason='Origin mismatch')
            return

    await websocket.accept()
    load_dotenv()
    gemini_key = os.environ.get('GEMINI_API_KEY', '').strip()
    if not gemini_key:
        await websocket.send_json({'type': 'error', 'message': '.env에 GEMINI_API_KEY가 설정되어 있지 않아요.'})
        await websocket.close(code=1011)
        return

    try:
        import websockets
    except ImportError:
        await websocket.send_json({'type': 'error', 'message': '서버에 websockets 패키지가 설치되어 있지 않아요.'})
        await websocket.close(code=1011)
        return

    try:
        init_raw = await asyncio.wait_for(websocket.receive_text(), timeout=15.0)
        init_msg = json.loads(init_raw)
    except Exception:
        await websocket.close(code=1002)
        return

    context = init_msg.get('context') or {}
    city = str(context.get('city') or '서울')
    live_weather = await asyncio.to_thread(fetch_live_weather, city)

    live_model = os.environ.get('GEMINI_LIVE_MODEL', DEFAULT_LIVE_MODEL).strip() or DEFAULT_LIVE_MODEL
    voice_gender = str(init_msg.get('voice_gender') or 'male')
    voice = resolve_voice_profile(gender=voice_gender)['voice']
    setup_msg, by_id = build_live_setup_payload(init_msg, live_model, voice, live_weather)

    state_tracker = {
        'current_ids': [str(i) for i in (init_msg.get('current_ids') or [])],
        'scene': str(context.get('scene') or 'studio'),
        'character': dict(init_msg.get('character') or {}),
        'laundry_by_id': {
            str(g['id']): g for g in (init_msg.get('laundry_items') or []) if isinstance(g, dict) and g.get('id')
        },
    }

    upstream_url = f'{GEMINI_LIVE_WS_BASE}?key={gemini_key}'
    try:
        async with websockets.connect(upstream_url, max_size=8_000_000, open_timeout=15) as upstream:
            await upstream.send(json.dumps(setup_msg))
            ack_raw = await asyncio.wait_for(upstream.recv(), timeout=12.0)
            ack = json.loads(ack_raw)
            if 'setupComplete' not in ack:
                await websocket.send_json({'type': 'error', 'message': 'Gemini Live 세션 초기화에 실패했어요.'})
                await websocket.close(code=1011)
                return

            await websocket.send_json({
                'type': 'ready',
                'model': live_model,
                'voice': voice,
                'weather': live_weather,
            })

            async def client_to_gemini() -> None:
                try:
                    while True:
                        raw = await websocket.receive_text()
                        msg = json.loads(raw)
                        mtype = msg.get('type')
                        if mtype == 'audio' and msg.get('data'):
                            await upstream.send(json.dumps({
                                'realtimeInput': {
                                    'audio': {
                                        'mimeType': 'audio/pcm;rate=16000',
                                        'data': msg['data'],
                                    }
                                }
                            }))
                        elif mtype == 'text' and msg.get('text'):
                            await upstream.send(json.dumps({
                                'clientContent': {
                                    'turns': [{'role': 'user', 'parts': [{'text': str(msg['text'])}]}],
                                    'turnComplete': True,
                                }
                            }))
                        elif mtype == 'state_sync':
                            if isinstance(msg.get('current_ids'), list):
                                state_tracker['current_ids'] = [str(i) for i in msg['current_ids']]
                            if msg.get('scene') in ('studio', 'cafe'):
                                state_tracker['scene'] = msg['scene']
                            if isinstance(msg.get('character'), dict):
                                state_tracker['character'] = dict(msg['character'])
                        elif mtype == 'stop':
                            break
                except WebSocketDisconnect:
                    pass
                except Exception:
                    pass

            async def gemini_to_client() -> None:
                try:
                    async for raw in upstream:
                        msg = json.loads(raw)

                        if 'toolCall' in msg:
                            fcs = msg['toolCall'].get('functionCalls') or []
                            responses = []
                            client_actions = []
                            fetched_weather = None
                            for fc in fcs:
                                fname = str(fc.get('name') or '')
                                fargs = fc.get('args') or {}
                                action, resp_body, lw = await asyncio.to_thread(
                                    validate_tool_call, fname, fargs, by_id, state_tracker
                                )
                                if action:
                                    client_actions.append(action)
                                if lw:
                                    fetched_weather = lw
                                responses.append({
                                    'id': fc.get('id'),
                                    'name': fname,
                                    'response': resp_body,
                                })
                            await upstream.send(json.dumps({
                                'toolResponse': {'functionResponses': responses}
                            }))
                            if client_actions or fetched_weather:
                                shop_actions = [a for a in client_actions if a.get('op') == 'shopping_deals']
                                outfit_actions = [a for a in client_actions if a.get('op') != 'shopping_deals']
                                if outfit_actions or fetched_weather:
                                    await websocket.send_json({
                                        'type': 'actions',
                                        'actions': outfit_actions,
                                        'weather': fetched_weather,
                                    })
                                for sa in shop_actions:
                                    await websocket.send_json({
                                        'type': 'shopping',
                                        'query': sa.get('query', ''),
                                        'deals': sa.get('deals', []),
                                        'lowest_price': sa.get('lowest_price', 0),
                                        'max_discount': sa.get('max_discount', 0),
                                    })

                        sc = msg.get('serverContent')
                        if not isinstance(sc, dict):
                            continue
                        if sc.get('interrupted'):
                            await websocket.send_json({'type': 'interrupted'})
                        in_tr = sc.get('inputTranscription', {}).get('text')
                        if in_tr:
                            clean_in = sanitize_korean_transcript(str(in_tr))
                            if clean_in:
                                await websocket.send_json({'type': 'user_transcript', 'text': clean_in})
                        out_tr = sc.get('outputTranscription', {}).get('text')
                        if out_tr:
                            clean_out = sanitize_korean_transcript(str(out_tr))
                            if clean_out:
                                await websocket.send_json({'type': 'ai_transcript', 'text': clean_out})

                        model_turn = sc.get('modelTurn') or {}
                        for part in model_turn.get('parts') or []:
                            inline = part.get('inlineData')
                            if inline and inline.get('data'):
                                await websocket.send_json({
                                    'type': 'audio',
                                    'data': inline['data'],
                                    'mimeType': inline.get('mimeType', 'audio/pcm;rate=24000'),
                                })

                        if sc.get('turnComplete'):
                            await websocket.send_json({'type': 'turn_complete'})
                except Exception:
                    pass

            t1 = asyncio.create_task(client_to_gemini())
            t2 = asyncio.create_task(gemini_to_client())
            done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
    except Exception as exc:
        try:
            await websocket.send_json({'type': 'error', 'message': f'실시간 음성 연결 오류: {str(exc)[:140]}'})
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass
