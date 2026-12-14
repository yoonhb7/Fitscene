"""Unit tests for FITSCENE backend attribute analysis and FastAPI core routes."""
from __future__ import annotations

import base64
import io
import unittest
import numpy as np
from PIL import Image

from server.attributes import analyze_colors, analyze_pattern, analyze_garment_attributes


def _solid_image(rgb: tuple[int, int, int], size: int = 96) -> Image.Image:
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2] = rgb
    return Image.fromarray(arr, mode='RGB')


def _check_image(c1: tuple[int, int, int], c2: tuple[int, int, int], step: int = 8, size: int = 96) -> Image.Image:
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    for y in range(size):
        for x in range(size):
            on = ((x // step) % 2 == 0) or ((y // step) % 2 == 0)
            arr[y, x] = c1 if on else c2
    return Image.fromarray(arr, mode='RGB')


def _stripe_image(c1: tuple[int, int, int], c2: tuple[int, int, int], step: int = 8, size: int = 96) -> Image.Image:
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    for y in range(size):
        arr[y, :] = c1 if ((y // step) % 2 == 0) else c2
    return Image.fromarray(arr, mode='RGB')


class AttributesTest(unittest.TestCase):
    def test_solid_color_buckets(self):
        cases = [
            ((38, 57, 83), '파란 계열'),
            ((126, 137, 114), '초록 계열'),
            ((200, 184, 148), '베이지'),
            ((238, 237, 229), '흰색'),
            ((48, 51, 55), '검정'),
            ((150, 72, 61), '빨간 계열'),
            ((210, 155, 168), '분홍 계열'),
        ]
        for rgb, expected in cases:
            res = analyze_colors(_solid_image(rgb))
            self.assertEqual(res['colors'][0], expected, f'RGB {rgb} got {res}')

    def test_multi_color_and_check_pattern(self):
        img = _check_image((38, 57, 83), (238, 237, 229), step=8)
        attrs = analyze_garment_attributes(img)
        self.assertIn('파란 계열', attrs['colors'])
        self.assertIn('흰색', attrs['colors'])
        self.assertEqual(attrs['pattern'], '체크')

    def test_stripe_pattern(self):
        img = _stripe_image((38, 57, 83), (238, 237, 229), step=8)
        res = analyze_pattern(img)
        self.assertEqual(res['pattern'], '줄무늬')

    def test_solid_pattern(self):
        res = analyze_pattern(_solid_image((200, 184, 148)))
        self.assertEqual(res['pattern'], '무지')

    def test_rgba_mask_excludes_background(self):
        # Bright red background (transparent) + dark navy center (opaque)
        arr = np.zeros((96, 96, 4), dtype=np.uint8)
        arr[..., :3] = (230, 40, 40)
        arr[..., 3] = 0
        arr[20:76, 20:76, :3] = (38, 57, 83)
        arr[20:76, 20:76, 3] = 255
        res = analyze_colors(Image.fromarray(arr, mode='RGBA'))
        self.assertEqual(res['colors'], ['파란 계열'])


class ApiRouteTest(unittest.TestCase):
    def test_health_and_analyze_endpoints(self):
        from server.app import ImageRequest, analyze, health

        body = health()
        self.assertEqual(body['status'], 'ok')
        self.assertEqual(body['dataset'], 'DeepFashion2 (13 classes)')

        buf = io.BytesIO()
        _check_image((38, 57, 83), (238, 237, 229)).save(buf, format='PNG')
        b64 = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
        data = analyze(ImageRequest(image=b64))
        self.assertIn('파란 계열', data['colors'])
        self.assertEqual(data['pattern'], '체크')

    def test_empty_alpha_mask_falls_back_without_blackening(self):
        # Beige RGB with all-zero alpha must still return beige, not black (#000000)
        arr = np.zeros((96, 96, 4), dtype=np.uint8)
        arr[..., :3] = (200, 184, 148)
        arr[..., 3] = 0
        res = analyze_colors(Image.fromarray(arr, mode='RGBA'))
        self.assertEqual(res['colors'][0], '베이지')

    def test_3ddfa_helpers_and_health_flag(self):
        from server.app import health
        from server.face_3ddfa import _estimate_skin_hex, _pose_angles_from_p

        body = health()
        self.assertIn('face_3ddfa_configured', body)

        # Identity rotation matrix should yield ~0 yaw/pitch/roll
        p_id = np.array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], dtype=np.float32)
        pose = _pose_angles_from_p(p_id)
        self.assertAlmostEqual(pose['yaw'], 0.0, places=1)
        self.assertAlmostEqual(pose['pitch'], 0.0, places=1)
        self.assertAlmostEqual(pose['roll'], 0.0, places=1)

        skin = _estimate_skin_hex(_solid_image((214, 179, 151)))
        self.assertEqual(skin, '#d6b397')

    def test_style_search_top5_and_google_links(self):
        from server.app import StyleSearchRequest, style_search
        from server.style_llm import _extract_json_block, build_search_links

        links = build_search_links('블랙 발마칸 코트', '무신사')
        self.assertIn('google.com/search?q=site%3Amusinsa.com', links['google_search_url'])
        self.assertIn('google.com/search?tbm=shop', links['google_shopping_url'])
        self.assertIn('musinsa.com/search/goods', links['mall_search_url'])

        parsed_json = _extract_json_block('<think>생각중</think>\n```json\n{"style_summary":"ok","top5":[]}\n```')
        self.assertEqual(parsed_json['style_summary'], 'ok')

        res = style_search(StyleSearchRequest(prompt='무신사에서 시크한 블랙 오버핏 코트', mall='무신사', category='아우터'))
        self.assertEqual(len(res['top5']), 5)
        self.assertEqual(res['external_cost'], 0)
        self.assertTrue(all('google_search_url' in item and 'google_shopping_url' in item for item in res['top5']))
        self.assertEqual(res['parsed']['mall'], '무신사')
        self.assertEqual(res['parsed']['category'], '아우터')

    def test_outfit_assist_and_feedback_analyze(self):
        from server.app import FeedbackAnalyzeRequest, OutfitAssistRequest, feedback_analyze, outfit_assist

        assist = outfit_assist(OutfitAssistRequest(
            prompt='성수동 전시회 가는데 흰색 말고 네이비로 따뜻하게 아우터 걸쳐서',
            wardrobe=[],
            context={'temperature': 16},
        ))
        self.assertEqual(assist['purpose'], '데이트·약속')
        self.assertIn('흰색', assist['avoid_colors'])
        self.assertIn('파란 계열', assist['preferred_colors'])
        self.assertEqual(assist['warmth_bias'], 'warm')
        self.assertTrue(assist['prefer_outer'])
        self.assertTrue(len(assist['stylist_comment']) > 5)

        neg_fb = feedback_analyze(FeedbackAnalyzeRequest(
            note='오늘 반바지 입고 나갔더니 생각보다 추웠어요',
            garments=[{'name': '블랙 쇼츠', 'category': '반바지', 'colors': ['검정'], 'pattern': '무지'}],
        ))
        self.assertEqual(neg_fb['sentiment'], 'negative')
        self.assertTrue(any(adj['delta'] < 0 for adj in neg_fb['adjustments']))

        pos_fb = feedback_analyze(FeedbackAnalyzeRequest(
            note='무지 스타일이 깔끔하고 편해서 정말 마음에 들었어요',
            garments=[{'name': '네이비 슬랙스', 'category': '긴바지', 'colors': ['파란 계열'], 'pattern': '무지'}],
        ))
        self.assertEqual(pos_fb['sentiment'], 'positive')
        self.assertTrue(any(adj['delta'] > 0 and adj['feature'] == 'pattern:무지' for adj in pos_fb['adjustments']))

    def test_fitting_room_chat_validates_actions_and_fallback(self):
        from server.llm_client import _rule_fitting_chat

        wardrobe = [
            {'id': 'navy-shirt', 'name': '남색 체크 셔츠', 'category': '긴팔', 'colors': ['파란 계열'], 'pattern': '체크', 'warmth': 2},
            {'id': 'cream-knit', 'name': '아이보리 니트', 'category': '긴팔', 'colors': ['흰색', '베이지'], 'pattern': '무지', 'warmth': 3},
            {'id': 'navy-pants', 'name': '네이비 슬랙스', 'category': '긴바지', 'colors': ['파란 계열', '검정'], 'pattern': '무지', 'warmth': 2},
            {'id': 'sage-jacket', 'name': '세이지 코튼 재킷', 'category': '아우터', 'colors': ['초록 계열'], 'pattern': '무지', 'warmth': 3},
        ]
        res = _rule_fitting_chat(
            '부드러운 니트로 바꾸고 아우터 걸쳐주고 카페 배경에 선글라스 씌워줘',
            ['navy-shirt', 'navy-pants'],
            wardrobe,
        )
        ops = {(a['op'], a.get('garment_id') or a.get('scene') or a.get('value')) for a in res['actions']}
        self.assertIn(('equip', 'cream-knit'), ops)
        self.assertIn(('equip', 'sage-jacket'), ops)
        self.assertIn(('set_scene', 'cafe'), ops)
        self.assertIn(('set_accessory', 'sunglasses'), ops)

    def test_live_voice_setup_and_tool_validation(self):
        from server.live_voice import build_live_setup_payload, validate_tool_call

        wardrobe = [
            {'id': 'navy-shirt', 'name': '남색 체크 셔츠', 'category': '긴팔', 'colors': ['파란 계열'], 'pattern': '체크', 'warmth': 2},
            {'id': 'cream-knit', 'name': '아이보리 니트', 'category': '긴팔', 'colors': ['흰색'], 'pattern': '무지', 'warmth': 3},
            {'id': 'sage-jacket', 'name': '세이지 코튼 재킷', 'category': '아우터', 'colors': ['초록 계열'], 'pattern': '무지', 'warmth': 3},
        ]
        setup, by_id = build_live_setup_payload(
            {'current_ids': ['navy-shirt'], 'wardrobe': wardrobe, 'context': {'scene': 'studio'}, 'character': {}},
            'gemini-3.1-flash-live-preview',
            'Orus',
            None,
        )
        self.assertEqual(setup['setup']['model'], 'models/gemini-3.1-flash-live-preview')
        self.assertEqual(len(setup['setup']['tools'][0]['functionDeclarations']), 8)

        tracker = {'current_ids': ['navy-shirt'], 'scene': 'studio', 'character': {}}
        # Reject hallucinated garment ID
        act_bad, resp_bad, _ = validate_tool_call('equip_garment', {'garment_id': 'fake-id'}, by_id, tracker)
        self.assertIsNone(act_bad)
        self.assertFalse(resp_bad['ok'])

        # Accept valid garment swap
        act_ok, resp_ok, _ = validate_tool_call('equip_garment', {'garment_id': 'cream-knit', 'reason': '부드럽게'}, by_id, tracker)
        self.assertEqual(act_ok['garment_id'], 'cream-knit')
        self.assertTrue(resp_ok['ok'])
        self.assertIn('cream-knit', tracker['current_ids'])
        self.assertNotIn('navy-shirt', tracker['current_ids'])

        # Deduplicate already-active scene
        act_dup, _, _ = validate_tool_call('set_scene', {'scene': 'studio'}, by_id, tracker)
        self.assertIsNone(act_dup)
        act_cafe, _, _ = validate_tool_call('set_scene', {'scene': 'cafe'}, by_id, tracker)
        self.assertEqual(act_cafe['scene'], 'cafe')

    def test_vton_proxy_validation_and_colab_notebook(self):
        import json
        from pathlib import Path
        from server.app import health
        from server.vton_client import normalize_vton_category, normalize_vton_url, proxy_vton_tryon

        self.assertIn('vton_configured', health())
        self.assertEqual(normalize_vton_url('https://demo-123.trycloudflare.com/tryon/'), 'https://demo-123.trycloudflare.com')
        self.assertEqual(normalize_vton_category('긴바지'), 'bottoms')
        self.assertEqual(normalize_vton_category('아우터'), 'tops')

        with self.assertRaises(ValueError):
            normalize_vton_url('ftp://invalid-host')

        from unittest.mock import patch
        with patch('server.vton_client.load_dotenv', return_value=None), patch.dict(
            'os.environ', {'VTON_API_URL': '', 'COLAB_GPU_URL': ''}, clear=False
        ):
            with self.assertRaises(ValueError):
                proxy_vton_tryon('data:image/png;base64,AA==', 'data:image/png;base64,AA==', 'tops', '')

        nb_path = Path(__file__).resolve().parents[1] / 'tools' / 'fitscene_vton_colab.ipynb'
        nb = json.loads(nb_path.read_text(encoding='utf-8'))
        self.assertEqual(nb['nbformat'], 4)
        self.assertGreaterEqual(len(nb['cells']), 4)

    def test_voice_gender_profiles_and_laundry_separation_guide(self):
        from server.llm_client import _rule_laundry_guide, resolve_voice_profile
        from server.live_voice import build_live_setup_payload

        male_prof = resolve_voice_profile(gender='male')
        female_prof = resolve_voice_profile(gender='female')
        self.assertEqual(male_prof['voice'], 'Orus')
        self.assertEqual(female_prof['voice'], 'Kore')
        self.assertTrue(male_prof['ref_file'].endswith('voice_ref.mp3'))
        self.assertTrue(female_prof['ref_file'].endswith('voice_ref_female.mp3'))

        guide = _rule_laundry_guide([
            {'id': 'w1', 'name': '화이트 코튼 티셔츠', 'category': '반팔', 'colors': ['흰색'], 'material': '면 100%'},
            {'id': 'd1', 'name': '클래식 블루 데님', 'category': '긴바지', 'colors': ['파란 계열'], 'material': '데님 면'},
            {'id': 'k1', 'name': '아이보리 니트', 'category': '긴팔', 'colors': ['베이지'], 'material': '울 혼방 니트'},
        ])
        self.assertFalse(guide['can_wash_together'])
        self.assertGreaterEqual(len(guide['groups']), 2)
        self.assertEqual(len(guide['item_guides']), 3)
        self.assertTrue(all(ig['course'] and ig['temp'] and ig['drying'] for ig in guide['item_guides']))

        setup, _ = build_live_setup_payload(
            {
                'current_ids': ['w1'],
                'wardrobe': [{'id': 'w1', 'name': '화이트 티', 'category': '반팔', 'colors': ['흰색'], 'lastWornAt': '2026-12-02', 'wearCount': 1}],
                'laundry_items': [{'id': 'd1', 'name': '클래식 블루 데님', 'colors': ['파란 계열'], 'material': '데님', 'status': '세탁 중'}],
                'voice_gender': 'female',
            },
            'gemini-3.1-flash-live-preview',
            'Kore',
            None,
        )
        self.assertEqual(
            setup['setup']['generationConfig']['speechConfig']['voiceConfig']['prebuiltVoiceConfig']['voiceName'],
            'Kore',
        )
        sys_txt = setup['setup']['systemInstruction']['parts'][0]['text']
        self.assertIn('클래식 블루 데님', sys_txt)
        self.assertIn('마지막착용:2026-12-02', sys_txt)

    def test_korean_transcript_sanitization_and_shopping_links_in_voice(self):
        from server.live_voice import sanitize_korean_transcript, validate_tool_call
        from server.llm_client import DEFAULT_TTS_MODEL
        from server.style_llm import build_search_links

        self.assertEqual(DEFAULT_TTS_MODEL, 'gemini-2.5-flash-preview-tts')
        # Suppress Thai / Chinese / Japanese / Arabic / Cyrillic hallucinations
        self.assertEqual(sanitize_korean_transcript('สวัสดีครับ'), '')
        self.assertEqual(sanitize_korean_transcript('你好世界'), '')
        self.assertEqual(sanitize_korean_transcript('こんにちは'), '')
        # Preserve Korean + brand English while removing stray foreign noise
        self.assertEqual(sanitize_korean_transcript('나이키 Nike 바람막이 สวัสดี 찾아줘').strip(), '나이키 Nike 바람막이 찾아줘')
        self.assertEqual(sanitize_korean_transcript('오늘 서울 날씨 어때?'), '오늘 서울 날씨 어때?')

        links = build_search_links('나이키 블랙 바람막이', '나이키')
        self.assertIn('sort=price_asc', links['naver_lowest_url'])
        self.assertIn('tbm=shop', links['google_shopping_url'])

        tracker = {'current_ids': [], 'scene': 'studio', 'character': {}, 'skip_enrich': True}
        act, resp, _ = validate_tool_call('search_shopping_deals', {'query': '나이키 블랙 바람막이', 'mall': '나이키'}, {}, tracker)
        self.assertIsNotNone(act)
        self.assertEqual(act['op'], 'shopping_deals')
        self.assertTrue(resp['ok'])
        self.assertGreaterEqual(len(act['deals']), 1)
        self.assertTrue(all('google_shopping_url' in d and 'naver_lowest_url' in d for d in act['deals']))

        # Voice add_garment tool adds normalized garment and registers in by_id
        by_id = {}
        act_add, resp_add, _ = validate_tool_call(
            'add_garment',
            {'name': '검정 오버핏 후드티', 'category': '긴팔', 'colors': ['검정'], 'equip_now': True},
            by_id,
            tracker,
        )
        self.assertIsNotNone(act_add)
        self.assertEqual(act_add['op'], 'add_garment')
        self.assertTrue(resp_add['ok'])
        self.assertIn(act_add['garment']['id'], by_id)
        self.assertEqual(act_add['garment']['category'], '긴팔')
        self.assertTrue(act_add['garment']['owned'])
        self.assertIn(act_add['garment']['id'], tracker['current_ids'])

        # Voice set_laundry_status tool matches by name or id
        act_l, resp_l, _ = validate_tool_call(
            'set_laundry_status',
            {'garment_id': '검정 오버핏 후드티', 'in_laundry': True},
            by_id,
            tracker,
        )
        self.assertIsNotNone(act_l)
        self.assertEqual(act_l['op'], 'set_laundry')
        self.assertTrue(act_l['in_laundry'])
        self.assertTrue(resp_l['ok'])

        from server.style_llm import _build_english_garment_prompt, _strip_html
        en_prompt = _build_english_garment_prompt('검정 오버핏 후드티', '긴팔', ['검정'], '무지', '면 100%')
        self.assertIn('black', en_prompt)
        self.assertIn('hoodie', en_prompt)
        self.assertIn('white studio background', en_prompt)
        self.assertEqual(_strip_html('<b>면 100%</b><br/>찬물 세탁'), '면 100% 찬물 세탁')

    def test_fit_analyzer_ansur_size_chart_care_and_wardrobe(self):
        from server.fit_analyzer import (
            analyze_garment_fit,
            classify_material_and_care,
            estimate_korean_body_baseline,
            get_dataset_info,
            parse_size_chart_text,
        )

        ds = get_dataset_info()
        self.assertTrue(ds['loaded'])
        self.assertGreaterEqual(ds['ansur_subjects'], 6000)
        self.assertGreaterEqual(ds['total_records'], 270000)

        # ANSUR II + SizeKorea baseline
        base_m = estimate_korean_body_baseline({'height_cm': 174, 'weight_kg': 68, 'gender': 'male', 'fit_pref': 'semi_over'})
        self.assertIn('ANSUR II', base_m['model_source'])
        self.assertIn('KS K 0050', base_m['ks_standard_size'])
        self.assertTrue(38 <= base_m['est_shoulder_cm'] <= 50)

        # Horizontal table parser
        parsed_top = parse_size_chart_text('사이즈 총장 어깨너비 가슴단면 소매길이\nM 68 49 56 60\nL 71 52 60 62\nXL 74 55 64 64')
        self.assertEqual(parsed_top['category'], '상의')
        self.assertEqual(len(parsed_top['rows']), 3)
        self.assertEqual(parsed_top['rows'][1]['chest'], 60.0)

        # 29CM inline format parser
        parsed_29 = parse_size_chart_text('S 총장 104.2 허리 33.7 엉덩이 45.7 허벅지 33.7 밑단 26.6 밑위 31.8 /(cm) M 총장 105.5 허리 35 엉덩이 47 허벅지 34.3 밑단 27.1 밑위 32.4')
        self.assertEqual(parsed_29['category'], '하의')
        self.assertEqual(len(parsed_29['rows']), 2)
        self.assertEqual(parsed_29['rows'][0]['waist'], 33.7)

        # Material & care classification
        care_wool = classify_material_and_care('울 80% 나일론 20%', '드라이클리닝, 기계건조금지', '아우터')
        self.assertEqual(care_wool['care_tone'], 'caution')
        self.assertIn('보풀 주의', care_wool['tags'])

        # Full offline fit analysis + wardrobe report + UCSD benchmark + pasted reviews
        res = analyze_garment_fit(
            body_profile={'height_cm': 174, 'weight_kg': 68, 'gender': 'male', 'fit_pref': 'semi_over'},
            size_chart_text='사이즈 총장 어깨너비 가슴단면 소매길이\nM 68 49 56 60\nL 71 52 60 62',
            pasted_reviews_text='174cm 68kg L 구매했는데 세미오버핏으로 딱 좋아요\n165cm 55kg M 커요',
            product_query='블랙 오버핏 니트',
            wardrobe=[
                {'id': 't1', 'name': '검정 울 니트', 'category': '긴팔', 'colors': ['검정'], 'owned': True},
                {'id': 'b1', 'name': '베이지 와이드 팬츠', 'category': '긴바지', 'colors': ['베이지'], 'owned': True},
                {'id': 's1', 'name': '화이트 스니커즈', 'category': '신발', 'colors': ['흰색'], 'owned': True},
            ],
            allow_network=False,
        )
        self.assertIn(res['recommended_size'], ('M', 'L'))
        self.assertEqual(len(res['evaluated_rows']), 2)
        self.assertEqual(res['wardrobe_report']['duplicate_status'], 'warning')
        self.assertEqual(len(res['pasted_reviews']), 2)
        self.assertTrue(res['open_benchmark']['available'])

    def test_multimall_3layer_filter_and_visual_search(self):
        from PIL import Image, ImageDraw
        from server.app import health
        from server.style_llm import (
            _extract_model_code,
            _infer_colors_from_text_strict,
            _parse_user_intent,
            extract_color_from_thumbnail_image,
            filter_and_rank_deals,
        )
        from server.visual_search import compute_visual_feature_vector, visual_cosine_similarity, visual_shopping_search

        h = health()
        self.assertIn('serper_shopping_configured', h)
        self.assertIn('elevenst_configured', h)
        self.assertIn('무신사', h.get('domestic_malls', []))
        self.assertNotIn('naver_shopping_configured', h)
        self.assertEqual(_extract_model_code('나이키 에어포스 DV0833-100 화이트'), 'DV0833-100')
        self.assertEqual(_extract_model_code('29CM 베이지 니트'), '')

        # English color & 2-letter suffix detection (fixes WHITE/BLUE/LIME defaulting to 검정!)
        cols_w, _, exp_w = _infer_colors_from_text_strict('W 고트 우븐 테이핑 자켓 (WHITE)', ['검정'], '#222428')
        self.assertEqual(cols_w[0], '흰색')
        self.assertTrue(exp_w)
        cols_b, _, exp_b = _infer_colors_from_text_strict('Lightweight Windbreaker SKY BLUE', ['검정'], '#222428')
        self.assertEqual(cols_b[0], '파란 계열')
        self.assertTrue(exp_b)
        cols_l, _, exp_l = _infer_colors_from_text_strict('에센셜 후드 자켓 LIME', ['검정'], '#222428')
        self.assertEqual(cols_l[0], '초록 계열')
        self.assertTrue(exp_l)

        # Thumbnail HSV dominant color extraction (light-blue garment on white studio background & white on gray)
        sky_thumb = Image.new('RGB', (120, 120), (252, 252, 252))
        ImageDraw.Draw(sky_thumb).rectangle([25, 20, 95, 100], fill=(150, 180, 224))
        c_sky, hex_sky = extract_color_from_thumbnail_image(sky_thumb)
        self.assertEqual(c_sky, '파란 계열')
        self.assertTrue(hex_sky.startswith('#'))

        white_thumb = Image.new('RGB', (120, 120), (242, 242, 240))
        ImageDraw.Draw(white_thumb).rectangle([25, 20, 95, 100], fill=(248, 248, 246))
        c_white, _ = extract_color_from_thumbnail_image(white_thumb)
        self.assertEqual(c_white, '흰색')

        # Test 3-layer accuracy & anti-bait filter + multi-mall diversity on multi-mall pool
        parsed = _parse_user_intent('베이지 울 니트', '', '긴팔')
        raw_deals = [
            {'title': '메르헨 베이지 니트 귀마개', 'brand': '메르헨', 'mall': '29CM', 'category': '긴팔', 'colors': ['베이지'], 'sale_price': 28000, 'discount_rate': 10},
            {'title': '아동 키즈 베이지 울 니트', 'brand': '키즈브랜드', 'mall': '스마트스토어', 'category': '긴팔', 'colors': ['베이지'], 'sale_price': 31000, 'discount_rate': 5},
            {'title': '중고 리퍼 베이지 울 니트', 'brand': '리셀', 'mall': '스마트스토어', 'category': '긴팔', 'colors': ['베이지'], 'sale_price': 35000, 'discount_rate': 0},
            {'title': '낚시 옵션장난 베이지 울 니트 (+3만원)', 'brand': '미끼몰', 'mall': '스마트스토어', 'category': '긴팔', 'colors': ['베이지'], 'sale_price': 9900, 'discount_rate': 80},
            {'title': '쿠어 베이지 울 크루넥 니트', 'brand': '쿠어', 'mall': '무신사', 'category': '긴팔', 'colors': ['베이지'], 'sale_price': 64000, 'discount_rate': 20},
            {'title': '던스트 베이지 울 크루넥 니트', 'brand': '던스트', 'mall': '29CM', 'category': '긴팔', 'colors': ['베이지'], 'sale_price': 72000, 'discount_rate': 15},
            {'title': '인사일런스 베이지 울 크루넥 니트', 'brand': '인사일런스', 'mall': '코오롱몰', 'category': '긴팔', 'colors': ['베이지'], 'sale_price': 79000, 'discount_rate': 10},
            {'title': '마뗑킴 베이지 울 크루넥 니트', 'brand': '마뗑킴', 'mall': 'W컨셉', 'category': '긴팔', 'colors': ['베이지'], 'sale_price': 86000, 'discount_rate': 5},
        ]
        ranked = filter_and_rank_deals(raw_deals, '베이지 울 니트', parsed, limit=5)
        titles = [d['title'] for d in ranked]
        self.assertEqual(len(ranked), 4)
        self.assertFalse(any('귀마개' in t or '키즈' in t or '중고' in t or '낚시' in t for t in titles))
        self.assertEqual(ranked[0]['mall'], '무신사')
        self.assertEqual(ranked[0]['sale_price'], 64000)
        self.assertTrue(ranked[0]['is_lowest_price'])
        self.assertGreaterEqual(len({d['mall'] for d in ranked}), 3)

        # Visual feature similarity & offline visual search pipeline
        navy_img = Image.new('RGB', (160, 160), (30, 48, 82))
        navy_img2 = Image.new('RGB', (160, 160), (34, 52, 86))
        red_img = Image.new('RGB', (160, 160), (195, 42, 42))
        sim_same = visual_cosine_similarity(compute_visual_feature_vector(navy_img), compute_visual_feature_vector(navy_img2))
        sim_diff = visual_cosine_similarity(compute_visual_feature_vector(navy_img), compute_visual_feature_vector(red_img))
        self.assertGreater(sim_same, sim_diff + 0.15)

        vs = visual_shopping_search(navy_img, detector=None, hint_text='네이비 니트', allow_network=False)
        self.assertIn('scanned', vs)
        self.assertTrue(vs['scanned']['crop_preview'].startswith('data:image/jpeg;base64,'))
        self.assertGreaterEqual(len(vs['scanned']['search_queries']), 1)

    def test_anny_3d_mannequin_height_and_landmarks(self):
        from server.anny_avatar import anny_available, generate_anny_mannequin
        from server.app import health

        self.assertTrue(anny_available())
        self.assertTrue(health()['anny_configured'])

        # Generate exact 176cm male mannequin
        m1 = generate_anny_mannequin(
            height_cm=176.0,
            weight_kg=70.0,
            gender='male',
            shoulder_type='broad',
            lower_body='normal',
            torso_leg_ratio=0.0,
        )
        self.assertEqual(m1['unit'], 'cm')
        self.assertGreater(m1['vertex_count'], 5000)
        self.assertGreater(m1['face_count'], 10000)
        self.assertEqual(len(m1['vertices']), m1['vertex_count'] * 3)
        self.assertEqual(len(m1['faces']), m1['face_count'] * 3)

        # Verify exact floor-to-head height matches requested 176.0 cm within 0.1 cm
        ys = m1['vertices'][1::3]
        self.assertAlmostEqual(min(ys), 0.0, delta=0.1)
        self.assertAlmostEqual(max(ys), 176.0, delta=0.1)

        lm = m1['landmarks_cm']
        self.assertTrue(lm['hps']['y'] > lm['chest_y'] > lm['waist_y'] > lm['pelvis_y'] > lm['crotch_y'] > lm['knee_y'] > lm['ankle_y'] > 0)
        self.assertIn('cb', lm)
        self.assertIn('shoulder_left', lm)
        self.assertIn('wrist_left', lm)

        # Verify custom inseam shifts crotch_y while keeping exact total height 176.0 cm
        m2 = generate_anny_mannequin(
            height_cm=176.0,
            weight_kg=70.0,
            gender='male',
            custom_inseam_cm=84.0,
        )
        self.assertAlmostEqual(m2['landmarks_cm']['head_top_y'], 176.0, delta=0.15)
        self.assertGreater(m2['landmarks_cm']['crotch_y'], lm['crotch_y'] + 1.0)

        # Verify cache hit returns same object instantly
        m1_cached = generate_anny_mannequin(
            height_cm=176.0,
            weight_kg=70.0,
            gender='male',
            shoulder_type='broad',
            lower_body='normal',
            torso_leg_ratio=0.0,
        )
        self.assertIs(m1_cached, m1)

    def test_mhclo_dressed_avatar_character_and_pbr_fabrics(self):
        from server.mh_clothes import generate_dressed_avatar, select_garment_asset_and_fabric

        # Verify smart PBR fabric & asset selection
        self.assertEqual(select_garment_asset_and_fabric({'name': '블랙 바람막이', 'category': '아우터', 'material': '나일론'}, 'male')[2], 'nylon')
        self.assertEqual(select_garment_asset_and_fabric({'name': '인디고 데님 팬츠', 'category': '긴바지'}, 'male')[1:], ('jeans', 'denim'))
        self.assertEqual(select_garment_asset_and_fabric({'name': '울 크루넥 니트', 'category': '긴팔', 'warmth': 3}, 'female')[1:], ('sweater', 'knit'))

        garments = [
            {'id': 'top1', 'name': '브릭 체크 셔츠', 'category': '긴팔', 'hex': '#9c4b43', 'pattern': '체크', 'warmth': 2, 'material': '면'},
            {'id': 'bot1', 'name': '베이지 와이드 팬츠', 'category': '긴바지', 'hex': '#c9b895', 'pattern': '무지', 'warmth': 2, 'material': '울'},
            {'id': 'out1', 'name': '블랙 바람막이', 'category': '아우터', 'hex': '#222428', 'pattern': '무지', 'warmth': 2, 'material': '나일론'},
            {'id': 'sho1', 'name': '화이트 스니커즈', 'category': '신발', 'hex': '#efeee6', 'pattern': '무지', 'warmth': 2},
        ]
        male = generate_dressed_avatar(height_cm=174.0, weight_kg=68.0, gender='male', garments=garments)
        self.assertEqual(male['gender'], 'male')
        self.assertEqual(male['body']['skin_texture'], '/assets/avatar/skin_male.jpg')
        self.assertEqual(len(male['garment_meshes']), 4)
        self.assertTrue(any(p['kind'] == 'hair' for p in male['character_parts']))
        self.assertTrue(any(p['kind'] == 'eyes' for p in male['character_parts']))

        # Ensure every garment sits in its true anatomical vertical band (no collapsed/head-teleported verts!)
        by_slot = {g['slot']: g for g in male['garment_meshes']}
        top_ys = by_slot['top']['vertices'][1::3]
        bot_ys = by_slot['bottom']['vertices'][1::3]
        sho_ys = by_slot['shoes']['vertices'][1::3]
        self.assertTrue(80.0 <= min(top_ys) <= 115.0 and 140.0 <= max(top_ys) <= 165.0)
        self.assertTrue(0.0 <= min(bot_ys) <= 20.0 and 90.0 <= max(bot_ys) <= 115.0)
        self.assertTrue(-5.0 <= min(sho_ys) <= 3.0 and max(sho_ys) <= 22.0)

        female = generate_dressed_avatar(height_cm=163.0, weight_kg=53.0, gender='female', garments=garments[:2])
        self.assertEqual(female['gender'], 'female')
        self.assertEqual(female['body']['skin_texture'], '/assets/avatar/skin_female.jpg')
        self.assertEqual(female['hair_id'], 'long01')
        self.assertTrue(any(p['kind'] == 'eyelashes' for p in female['character_parts']))

    def test_cloth_physics_sim3d_local_warp_and_colab_fallback(self):
        from server.cloth_sim import detect_fabric_key, simulate_garment_3d, test_gpu_server

        # Fabric detection
        self.assertEqual(detect_fabric_key('면 100% 데님', '와이드 진', '하의'), 'denim')
        self.assertEqual(detect_fabric_key('울 70% 캐시미어 30%', '크루넥 니트', '상의'), 'knit')
        self.assertEqual(detect_fabric_key('나일론 100%', '블랙 바람막이', '아우터'), 'nylon')

        body = {'height_cm': 176.0, 'weight_kg': 70.0, 'gender': 'male', 'shoulder_type': 'normal', 'lower_body': 'normal'}
        top_s = simulate_garment_3d(
            body_profile=body,
            category='상의',
            product_name='크루넥 니트',
            material='울 70%',
            size='S',
            measurements={'length': 65.0, 'shoulder': 46.0, 'chest': 50.0, 'sleeve': 58.0},
            allow_remote=False,
        )
        top_l = simulate_garment_3d(
            body_profile=body,
            category='상의',
            product_name='크루넥 니트',
            material='울 70%',
            size='L',
            measurements={'length': 72.0, 'shoulder': 53.0, 'chest': 61.0, 'sleeve': 63.0},
            allow_remote=False,
        )
        self.assertTrue(top_s['ok'] and top_l['ok'])
        self.assertEqual(top_s['mode'], 'local_cpu')
        self.assertEqual(len(top_s['vertices']), top_s['vertex_count'] * 3)
        self.assertEqual(len(top_s['strain']), top_s['vertex_count'])
        self.assertEqual(len(top_s['ease_cm']), top_s['vertex_count'])
        # L must hang noticeably lower than S and have larger chest ease
        self.assertLess(top_l['hem_y_cm'], top_s['hem_y_cm'] - 4.0)
        chest_s = next(z for z in top_s['summary_cm'] if z['region'] == 'chest')['ease_cm']
        chest_l = next(z for z in top_l['summary_cm'] if z['region'] == 'chest')['ease_cm']
        self.assertGreater(chest_l, chest_s + 2.0)

        # Bottoms simulation
        bot = simulate_garment_3d(
            body_profile=body,
            category='하의',
            product_name='와이드 데님 팬츠',
            material='데님',
            size='L',
            measurements={'length': 103.0, 'waist': 42.0, 'rise': 32.0, 'thigh': 35.5, 'hem': 25.0},
            allow_remote=False,
        )
        self.assertTrue(bot['ok'])
        self.assertGreaterEqual(bot['hem_y_cm'], 0.4)
        self.assertTrue(any(z['region'] == 'thigh' for z in bot['summary_cm']))

        # Unreachable remote Colab URL must safely fall back to local CPU without crashing
        fallback = simulate_garment_3d(
            body_profile=body,
            category='상의',
            product_name='티셔츠',
            size='M',
            measurements={'length': 68.0, 'shoulder': 49.0, 'chest': 56.0, 'sleeve': 60.0},
            gpu_url='http://127.0.0.1:19999',
            allow_remote=True,
        )
        self.assertTrue(fallback['ok'])
        self.assertEqual(fallback['mode'], 'local_cpu')
        self.assertIn('로컬', fallback.get('fallback_note', ''))

        # GPU health check with empty / unreachable URL returns clean structured response
        gpu_idle = test_gpu_server('')
        self.assertFalse(gpu_idle['connected'])
        gpu_down = test_gpu_server('http://127.0.0.1:19999')
        self.assertTrue(gpu_down['configured'])
        self.assertFalse(gpu_down['connected'])

    def test_scan_garment_receipt_care_label_size_chart_and_proxy(self):
        from server.scan_engine import (
            fetch_proxied_garment_image,
            lookup_material_and_care_online,
            parse_garment_size_chart,
            remove_clean_background,
            scan_care_label_photo,
            scan_garment_photo,
            scan_receipt_and_lookup,
        )

        # 1. Clean studio background cutout removes white border while keeping blue shirt + white chest stripe intact
        img = Image.new('RGB', (160, 160), (248, 248, 248))
        for y in range(30, 130):
            for x in range(40, 120):
                img.putpixel((x, y), (30, 75, 160))
        for y in range(60, 72):
            for x in range(55, 105):
                img.putpixel((x, y), (250, 250, 250))
        cut, ok = remove_clean_background(img)
        self.assertTrue(ok)
        self.assertEqual(cut.mode, 'RGBA')
        # Center white stripe inside shirt must stay opaque (alpha=255), NOT punched out!
        cx, cy = cut.size[0] // 2, int(cut.size[1] * 0.36)
        self.assertGreater(cut.getpixel((cx, cy))[3], 200)

        # 2. Garment photo scan (offline/rule safe)
        g_res = scan_garment_photo(img, detector=None, lookup_online=False)
        self.assertTrue(g_res['ok'])
        self.assertTrue(g_res['cutout_image'].startswith('data:image/png;base64,'))
        self.assertIn('category', g_res['garment'])
        self.assertIn('fitStyle', g_res['garment'])

        # 3. Naver-style receipt scan (text fallback offline test)
        r_res = scan_receipt_and_lookup(
            image=None,
            receipt_text='무신사 스토어 2026-12-14\n나이키 우븐 윈드러너 자켓 화이트 L 119,000원\n아디다스 삼바 OG 139,000원\n합계 258,000원',
            enrich_online=False,
        )
        self.assertTrue(r_res['ok'])
        self.assertGreaterEqual(r_res['count'], 2)
        self.assertTrue(any('나이키' in it['name'] for it in r_res['items']))
        self.assertTrue(all(it['careTip'] for it in r_res['items']))

        # 4. Care label scan returns valid structured care_detail
        c_res = scan_care_label_photo(img)
        self.assertTrue(c_res['ok'])
        self.assertIn('course', c_res['care_detail'])
        self.assertTrue(isinstance(c_res['care_symbols'], list))

        # 5. Material lookup returns structured laundry care for denim/windbreaker
        m_res = lookup_material_and_care_online('나이키 경량 나일론 바람막이', category='아우터')
        self.assertTrue(m_res['material'])
        self.assertIn('drying', m_res['care_detail'])

        # 6. Universal size-chart parser
        sc_res = parse_garment_size_chart(
            size_chart_text='사이즈 총장 어깨너비 가슴단면 소매길이\nM 68 50 57 61\nL 72 53 61 63',
            category='상의',
        )
        self.assertTrue(sc_res['ok'])
        self.assertEqual(sc_res['count'], 2)
        self.assertEqual(sc_res['sizes'][0]['size'], 'M')
        self.assertEqual(sc_res['sizes'][1]['measurements']['length'], 72.0)

        # 7. Image proxy SSRF guard blocks loopback addresses
        with self.assertRaises(ValueError):
            fetch_proxied_garment_image('http://127.0.0.1:8787/api/health')


if __name__ == '__main__':
    unittest.main()
