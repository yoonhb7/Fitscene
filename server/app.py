"""Local FITSCENE API. Default binding is loopback; garment weights are opt-in.

No image is retained by inference endpoints. Explicit backups are stored in SQLite.
"""
from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
from functools import lru_cache
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError
from server.anny_avatar import anny_available, generate_anny_mannequin
from server.cloth_sim import gpu_server_config, simulate_garment_3d, test_gpu_server
from server.mh_clothes import generate_dressed_avatar
from server.attributes import analyze_garment_attributes
from server.fit_analyzer import analyze_garment_fit, get_dataset_info
from server.live_voice import handle_fitting_live_ws
from server.llm_client import analyze_avatar_from_photo, analyze_wear_feedback, assist_outfit_request, classify_garment_vision, fitting_chat, generate_laundry_guide, llm_status, load_dotenv, synthesize_speech
from server.style_llm import curate_style_top5, enrich_voice_garment, multi_mall_status
from server.visual_search import visual_shopping_search
from server.vton_client import proxy_vton_tryon, vton_status
from server.scan_engine import (
    fetch_proxied_garment_image,
    lookup_material_and_care_online,
    parse_garment_size_chart,
    scan_care_label_photo,
    scan_garment_photo,
    scan_receipt_and_lookup,
)

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('FITSCENE_DATA_DIR', str(ROOT / 'data')))
DATA.mkdir(parents=True, exist_ok=True)
DATABASE = DATA / 'fitscene.sqlite3'
WEIGHTS = os.environ.get('FITSCENE_YOLO_WEIGHTS', '')
ONNX_WEIGHTS = Path(os.environ.get('FITSCENE_ONNX_WEIGHTS',str(ROOT/'models'/'fashion.onnx')))
FACE_3DDFA_WEIGHTS = Path(os.environ.get('FITSCENE_3DDFA_ONNX',str(ROOT/'models'/'3ddfa_v2'/'mb1_120x120.onnx')))
INFERENCE_LOCK = threading.Lock()
Image.MAX_IMAGE_PIXELS = 30_000_000

app = FastAPI(title='FITSCENE local API', version='0.1.0')

from urllib.parse import urlparse

@app.middleware('http')
async def local_api_boundary(request: Request, call_next):
    if request.url.path.startswith('/api/'):
        req_host = (request.headers.get('x-forwarded-host') or request.headers.get('host') or request.base_url.netloc or '').split(',')[0].strip().lower()
        origin = request.headers.get('origin')
        referer = request.headers.get('referer')
        origin_host = (urlparse(origin).netloc or '').lower() if origin else ''
        referer_host = (urlparse(referer).netloc or '').lower() if referer else ''
        same_host = bool(req_host and ((origin_host and origin_host == req_host) or (referer_host and referer_host == req_host)))
        if request.headers.get('sec-fetch-site') == 'cross-site' and not same_host:
            return JSONResponse({'detail':'Cross-site API requests are not allowed.'},status_code=403)
        if request.method not in ('GET','HEAD','OPTIONS'):
            if origin_host and req_host and origin_host != req_host:
                return JSONResponse({'detail':'Origin mismatch.'},status_code=403)
            if int(request.headers.get('content-length','0') or '0') > 30*1024*1024:
                return JSONResponse({'detail':'Request is too large.'},status_code=413)
    return await call_next(request)

def connect():
    connection = sqlite3.connect(DATABASE)
    connection.execute('CREATE TABLE IF NOT EXISTS backups (id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, state_json TEXT NOT NULL)')
    return connection

with connect() as db:
    db.commit()

class ImageRequest(BaseModel):
    image: str = Field(max_length=28_000_000)

class StyleSearchRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=300)
    mall: str = Field(default='', max_length=40)
    category: str = Field(default='', max_length=20)
    wardrobe: list[dict] = Field(default_factory=list)

class VisualSearchRequest(BaseModel):
    image: str = Field(max_length=28_000_000)
    hint: str = Field(default='', max_length=160)

class OutfitAssistRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=300)
    wardrobe: list[dict] = Field(default_factory=list)
    context: dict = Field(default_factory=dict)

class FeedbackAnalyzeRequest(BaseModel):
    note: str = Field(min_length=1, max_length=400)
    garments: list[dict] = Field(default_factory=list)

class FittingChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=350)
    history: list[dict] = Field(default_factory=list)
    current_ids: list[str] = Field(default_factory=list)
    wardrobe: list[dict] = Field(default_factory=list)
    laundry_items: list[dict] = Field(default_factory=list)
    context: dict = Field(default_factory=dict)
    character: dict = Field(default_factory=dict)

class TtsRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    voice: str = Field(default='', max_length=32)
    gender: str = Field(default='male', max_length=12)

class LaundryGuideRequest(BaseModel):
    items: list[dict] = Field(default_factory=list)

class EnrichGarmentRequest(BaseModel):
    name: str
    category: str = '긴팔'
    colors: list[str] = Field(default_factory=list)
    pattern: str = '무지'
    material: str = ''

class ScanGarmentRequest(BaseModel):
    image: str = Field(max_length=28_000_000)
    lookup_online: bool = True

class ScanReceiptRequest(BaseModel):
    image: str = Field(default='', max_length=28_000_000)
    receipt_text: str = Field(default='', max_length=12000)
    enrich_online: bool = True

class ScanCareLabelRequest(BaseModel):
    image: str = Field(max_length=28_000_000)

class MaterialLookupRequest(BaseModel):
    product_name: str = Field(min_length=1, max_length=200)
    category: str = Field(default='', max_length=24)
    item_no: int = Field(default=0, ge=0)
    known_material: str = Field(default='', max_length=160)

class ScanSizeChartRequest(BaseModel):
    size_chart_text: str = Field(default='', max_length=12000)
    size_chart_image: str = Field(default='', max_length=28_000_000)
    category: str = Field(default='자동', max_length=24)
    item_no: int = Field(default=0, ge=0)
    product_query: str = Field(default='', max_length=200)

class FitAnalyzeRequest(BaseModel):
    body_profile: dict = Field(default_factory=dict)
    size_chart_text: str = Field(default='', max_length=12000)
    size_chart_image: str = Field(default='', max_length=28_000_000)
    pasted_reviews_text: str = Field(default='', max_length=12000)
    product_query: str = Field(default='', max_length=200)
    item_no: int = Field(default=0, ge=0)
    category: str = Field(default='자동', max_length=24)
    wardrobe: list[dict] = Field(default_factory=list)

class FitSimulate3DRequest(BaseModel):
    body_profile: dict = Field(default_factory=dict)
    category: str = Field(default='상의', max_length=24)
    product_name: str = Field(default='', max_length=160)
    material: str = Field(default='', max_length=160)
    size: str = Field(default='L', max_length=24)
    measurements: dict[str, float] = Field(default_factory=dict)
    top_anchor: str = Field(default='hps', max_length=8)
    landmarks_cm: dict | None = Field(default=None)
    garment_mesh: dict | None = Field(default=None)
    gpu_url: str = Field(default='', max_length=300)

class GpuTestRequest(BaseModel):
    gpu_url: str = Field(default='', max_length=300)

class VtonTryOnRequest(BaseModel):
    person_image: str = Field(max_length=28_000_000)
    garment_image: str = Field(max_length=28_000_000)
    category: str = Field(default='tops', max_length=24)
    vton_url: str = Field(default='', max_length=300)

class AnnyAvatarRequest(BaseModel):
    height_cm: float = Field(default=174.0, ge=140.0, le=205.0)
    weight_kg: float = Field(default=68.0, ge=35.0, le=145.0)
    gender: str = Field(default='male', max_length=16)
    shoulder_type: str = Field(default='normal', max_length=16)
    lower_body: str = Field(default='normal', max_length=16)
    torso_leg_ratio: float = Field(default=0.0, ge=-5.0, le=5.0)
    custom_inseam_cm: float | None = Field(default=None)

class DressAvatarRequest(AnnyAvatarRequest):
    hair_id: str | None = Field(default=None, max_length=32)
    garments: list[dict] = Field(default_factory=list)

def decode_image(data: str) -> Image.Image:
    if not data.startswith(('data:image/jpeg;base64,','data:image/png;base64,','data:image/webp;base64,')):
        raise HTTPException(400,'JPEG, PNG 또는 WEBP 이미지가 필요합니다.')
    try:
        raw = base64.b64decode(data.split(',',1)[1],validate=True)
        if len(raw)>20*1024*1024: raise HTTPException(413,'20MB 이하 이미지를 선택해 주세요.')
        image = Image.open(io.BytesIO(raw))
        image.load()
        if image.width*image.height>30_000_000: raise HTTPException(413,'이미지 해상도가 너무 큽니다.')
        return image.convert('RGB')
    except (ValueError,UnidentifiedImageError,Image.DecompressionBombError,Image.DecompressionBombWarning) as exc:
        raise HTTPException(400,'이미지를 읽을 수 없습니다.') from exc

@app.get('/api/health')
def health():
    enabled=bool((ONNX_WEIGHTS.is_file() and importlib.util.find_spec('onnxruntime')) or (WEIGHTS and Path(WEIGHTS).is_file() and importlib.util.find_spec('ultralytics')))
    face_3ddfa_ready=bool(FACE_3DDFA_WEIGHTS.is_file() and importlib.util.find_spec('onnxruntime'))
    llm=llm_status()
    malls = multi_mall_status()
    return {
        'status':'ok',
        'storage':'sqlite',
        'yolo_configured':enabled,
        'onnx':ONNX_WEIGHTS.is_file(),
        'face_3ddfa_configured':face_3ddfa_ready,
        'llm_configured':llm['available'],
        'llm_provider':llm['provider'],
        'llm_model':llm['model'],
        'live_voice_configured':bool(llm['available'] and llm['provider']=='Gemini API' and importlib.util.find_spec('websockets')),
        'serper_shopping_configured':malls['serper_configured'],
        'elevenst_configured':malls['elevenst_configured'],
        'domestic_malls':malls['domestic_malls'],
        'anny_configured':anny_available(),
        'vton_configured':vton_status()['configured'],
        'gpu_server_configured':gpu_server_config()['configured'],
        'dataset':'DeepFashion2 (13 classes)',
        'model_arch':'YOLO26n-seg',
        'attribute_classifier':'hsv-multi-color+edge-pattern',
        'inference':'local',
        'image_retention':False,
    }

@app.post('/api/analyze')
def analyze(payload: ImageRequest):
    started=time.perf_counter()
    image=decode_image(payload.image)
    attrs=analyze_garment_attributes(image)
    elapsed_ms=round((time.perf_counter()-started)*1000,1)
    return {
        'method':'hsv_multi_color_and_edge_pattern',
        'hex':attrs['hex'],
        'colors':attrs['colors'],
        'palette':attrs['palette'],
        'pattern':attrs['pattern'],
        'pattern_confidence':attrs['pattern_confidence'],
        'pattern_reason':attrs['pattern_reason'],
        'inference_ms':elapsed_ms,
        'requires_confirmation':['category','colors','pattern','warmth'],
        'ai_classifier':False,
    }

@lru_cache(maxsize=1)
def detector():
    if not WEIGHTS or not Path(WEIGHTS).is_file():
        raise HTTPException(503,'의류용 YOLO 가중치가 설정되지 않았습니다. FITSCENE_YOLO_WEIGHTS를 지정해 주세요.')
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise HTTPException(503,'ultralytics를 설치한 Python 환경에서 서버를 실행해 주세요.') from exc
    return YOLO(WEIGHTS)

@app.post('/api/detect')
def detect(payload: ImageRequest):
    started=time.perf_counter()
    image=decode_image(payload.image)
    boxes=[]
    model_name='YOLO26n-seg DeepFashion2 ONNX'
    if ONNX_WEIGHTS.is_file():
        try:
            boxes=onnx_detector().predict(image)
        except ImportError:
            boxes=[]
    vision=classify_garment_vision(image)
    if vision:
        fallback_attrs=analyze_garment_attributes(image)
        best_hex=vision['hex'] or fallback_attrs['hex']
        if boxes:
            top_box=dict(boxes[0])
            top_box.update({
                'name':vision['name'],
                'label':vision['label'],
                'colors':vision['colors'],
                'hex':best_hex,
                'pattern':vision['pattern'],
                'warmth':vision['warmth'],
                'material':vision.get('material',''),
                'care_tip':vision.get('care_tip',''),
                'pattern_reason':vision['pattern_reason'],
                'confidence':round(max(float(top_box.get('confidence',0.0)),0.92),3),
                'low_confidence':False,
            })
            boxes=[top_box,*boxes[1:]]
            model_name=f'YOLO26n-seg + {vision["engine"]}'
        else:
            boxes=[{
                'x':5.0,'y':5.0,'w':90.0,'h':90.0,
                'name':vision['name'],
                'label':vision['label'],
                'class_name':vision['label'],
                'colors':vision['colors'],
                'hex':best_hex,
                'pattern':vision['pattern'],
                'warmth':vision['warmth'],
                'material':vision.get('material',''),
                'care_tip':vision.get('care_tip',''),
                'pattern_reason':vision['pattern_reason'],
                'confidence':0.92,
                'low_confidence':False,
            }]
            model_name=vision['engine']
    elif not ONNX_WEIGHTS.is_file():
        model=detector()
        categories={'short sleeve top':'반팔','short_sleeve_top':'반팔','short sleeve outwear':'아우터','long sleeve top':'긴팔','long_sleeve_top':'긴팔','long sleeve outwear':'아우터','vest':'반팔','sling':'반팔','shorts':'반바지','trousers':'긴바지','pants':'긴바지','skirt':'치마','short_sleeve_dress':'치마','long_sleeve_dress':'치마','shirt':'긴팔','t-shirt':'반팔','tshirt':'반팔','jacket':'아우터','coat':'아우터','shoes':'신발','shoe':'신발','sneakers':'신발',**{c:c for c in ['긴팔','반팔','반바지','긴바지','치마','아우터','신발']}}
        with INFERENCE_LOCK:
            result=model.predict(image,conf=.3,verbose=False)[0]
        if result.boxes is not None:
            for item in result.boxes:
                name=str(result.names[int(item.cls.item())])
                label=categories.get(name.lower())
                if not label:continue
                x1,y1,x2,y2=item.xyxy[0].tolist()
                conf=round(float(item.conf.item()),3)
                crop=image.crop((max(0,int(x1)),max(0,int(y1)),min(image.width,int(x2)),min(image.height,int(y2))))
                attrs=analyze_garment_attributes(crop)
                boxes.append({'x':round(max(0,x1)/image.width*100,3),'y':round(max(0,y1)/image.height*100,3),'w':round(min(image.width,x2-x1)/image.width*100,3),'h':round(min(image.height,y2-y1)/image.height*100,3),'label':label,'class_name':name,'confidence':conf,'low_confidence':conf<0.55,**attrs})
        model_name='configured-garment-yolo'
    elapsed_ms=round((time.perf_counter()-started)*1000,1)
    return {
        'model':model_name,
        'dataset':'DeepFashion2 + Gemini Vision',
        'low_confidence_threshold':0.55,
        'inference_ms':elapsed_ms,
        'boxes':boxes,
        'requires_confirmation':True,
        'image_saved':False,
    }

@lru_cache(maxsize=1)
def onnx_detector():
    from server.fashion_onnx import FashionDetector
    return FashionDetector(ONNX_WEIGHTS)

@lru_cache(maxsize=1)
def face_3ddfa_estimator():
    if not FACE_3DDFA_WEIGHTS.is_file():
        raise HTTPException(
            503,
            '3DDFA_V2 ONNX 가중치가 아직 설치되지 않았습니다. python tools/setup_3ddfa_v2.py 실행 후 서버를 재시작해 주세요.',
        )
    try:
        from server.face_3ddfa import Face3DDFAEstimator
    except ImportError as exc:
        raise HTTPException(503, 'ONNX Runtime을 설치해 주세요.') from exc
    return Face3DDFAEstimator(FACE_3DDFA_WEIGHTS)

@app.post('/api/face/reconstruct')
def reconstruct_face(payload: ImageRequest):
    started=time.perf_counter()
    image=decode_image(payload.image)
    result=face_3ddfa_estimator().predict(image)
    result['inference_ms']=round((time.perf_counter()-started)*1000,1)
    return result

@app.post('/api/style/search')
def style_search(payload: StyleSearchRequest):
    return curate_style_top5(
        prompt=payload.prompt,
        mall=payload.mall,
        category=payload.category,
        wardrobe_items=payload.wardrobe,
    )

@app.post('/api/shopping/visual-search')
def shopping_visual_search(payload: VisualSearchRequest):
    image = decode_image(payload.image)
    detector = None
    if ONNX_WEIGHTS.is_file():
        try:
            detector = onnx_detector()
        except Exception:
            detector = None
    return visual_shopping_search(
        image=image,
        detector=detector,
        hint_text=payload.hint,
        allow_network=True,
    )

@app.post('/api/outfit/assist')
def outfit_assist(payload: OutfitAssistRequest):
    return assist_outfit_request(
        prompt=payload.prompt,
        wardrobe=payload.wardrobe,
        context=payload.context,
    )

@app.post('/api/feedback/analyze')
def feedback_analyze(payload: FeedbackAnalyzeRequest):
    return analyze_wear_feedback(
        note=payload.note,
        garments=payload.garments,
    )

@app.post('/api/fitting/chat')
def fitting_room_chat(payload: FittingChatRequest):
    return fitting_chat(
        message=payload.message,
        history=payload.history,
        current_ids=payload.current_ids,
        wardrobe=payload.wardrobe,
        context=payload.context,
        character=payload.character,
        laundry_items=payload.laundry_items,
    )

@app.post('/api/laundry/guide')
def laundry_guide(payload: LaundryGuideRequest):
    return generate_laundry_guide(payload.items)

@app.post('/api/garment/enrich')
def garment_enrich(payload: EnrichGarmentRequest):
    return enrich_voice_garment(payload.model_dump(), allow_network=True)

@app.post('/api/scan/garment')
def api_scan_garment(payload: ScanGarmentRequest):
    image = decode_image(payload.image)
    det = None
    if ONNX_WEIGHTS.is_file():
        try:
            det = onnx_detector()
        except Exception:
            det = None
    return scan_garment_photo(image, detector=det, lookup_online=payload.lookup_online)

@app.post('/api/scan/receipt')
def api_scan_receipt(payload: ScanReceiptRequest):
    img = decode_image(payload.image) if payload.image.strip() else None
    if img is None and not payload.receipt_text.strip():
        raise HTTPException(400, '영수증·주문내역 이미지 또는 텍스트를 입력해 주세요.')
    return scan_receipt_and_lookup(image=img, receipt_text=payload.receipt_text, enrich_online=payload.enrich_online)

@app.post('/api/scan/care-label')
def api_scan_care_label(payload: ScanCareLabelRequest):
    image = decode_image(payload.image)
    return scan_care_label_photo(image)

@app.post('/api/scan/material-lookup')
def api_material_lookup(payload: MaterialLookupRequest):
    return lookup_material_and_care_online(
        product_name=payload.product_name,
        category=payload.category,
        item_no=payload.item_no,
        known_material=payload.known_material,
    )

@app.post('/api/scan/size-chart')
def api_scan_size_chart(payload: ScanSizeChartRequest):
    img = decode_image(payload.size_chart_image) if payload.size_chart_image.strip() else None
    return parse_garment_size_chart(
        size_chart_text=payload.size_chart_text,
        size_chart_image=img,
        category=payload.category,
        item_no=payload.item_no,
        product_query=payload.product_query,
    )

@app.get('/api/proxy/image')
def api_proxy_image(url: str, cutout: int = 1, category: str = ''):
    det = None
    if cutout and ONNX_WEIGHTS.is_file():
        try:
            det = onnx_detector()
        except Exception:
            det = None
    try:
        raw, mime = fetch_proxied_garment_image(
            url,
            cutout=bool(cutout),
            detector=det,
            target_category=category,
        )
        if not raw:
            return Response(status_code=204, headers={'Cache-Control': 'public, max-age=1800'})
        return Response(content=raw, media_type=mime, headers={'Cache-Control': 'public, max-age=1800'})
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(502, f'이미지를 불러오지 못했어요: {exc}') from exc

@app.get('/api/fit/dataset')
def fit_dataset_info():
    return get_dataset_info()

@app.post('/api/fit/analyze')
def fit_analyze(payload: FitAnalyzeRequest):
    chart_img = decode_image(payload.size_chart_image) if payload.size_chart_image.strip() else None
    return analyze_garment_fit(
        body_profile=payload.body_profile,
        size_chart_text=payload.size_chart_text,
        size_chart_image=chart_img,
        pasted_reviews_text=payload.pasted_reviews_text,
        product_query=payload.product_query,
        item_no=payload.item_no,
        category=payload.category,
        wardrobe=payload.wardrobe,
        allow_network=True,
    )

@app.post('/api/fit/simulate-3d')
def fit_simulate_3d(payload: FitSimulate3DRequest):
    try:
        return simulate_garment_3d(
            body_profile=payload.body_profile,
            category=payload.category,
            product_name=payload.product_name,
            material=payload.material,
            size=payload.size,
            measurements=payload.measurements,
            top_anchor=payload.top_anchor,
            landmarks_cm=payload.landmarks_cm,
            garment_mesh=payload.garment_mesh,
            gpu_url=payload.gpu_url,
            allow_remote=True,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f'3D 물리 피팅 시뮬레이션 중 오류가 발생했습니다: {exc}') from exc

@app.get('/api/gpu/status')
def gpu_status():
    return gpu_server_config()

@app.post('/api/gpu/test')
def gpu_test(payload: GpuTestRequest):
    return test_gpu_server(payload.gpu_url)

@app.post('/api/avatar/from-photo')
def avatar_from_photo(payload: ImageRequest):
    image=decode_image(payload.image)
    return analyze_avatar_from_photo(image)

@app.post('/api/avatar/anny')
def avatar_anny(payload: AnnyAvatarRequest):
    try:
        return generate_anny_mannequin(
            height_cm=payload.height_cm,
            weight_kg=payload.weight_kg,
            gender=payload.gender,
            shoulder_type=payload.shoulder_type,
            lower_body=payload.lower_body,
            torso_leg_ratio=payload.torso_leg_ratio,
            custom_inseam_cm=payload.custom_inseam_cm,
        )
    except ImportError as exc:
        raise HTTPException(503, '3D 체형 엔진을 불러오지 못했습니다.') from exc
    except Exception as exc:
        raise HTTPException(500, f'3D 체형 생성 중 오류가 발생했습니다: {exc}') from exc

@app.post('/api/avatar/dress')
def avatar_dress(payload: DressAvatarRequest):
    try:
        return generate_dressed_avatar(
            height_cm=payload.height_cm,
            weight_kg=payload.weight_kg,
            gender=payload.gender,
            shoulder_type=payload.shoulder_type,
            lower_body=payload.lower_body,
            torso_leg_ratio=payload.torso_leg_ratio,
            custom_inseam_cm=payload.custom_inseam_cm,
            hair_id=payload.hair_id,
            garments=payload.garments,
        )
    except ImportError as exc:
        raise HTTPException(503, '3D 아바타 엔진을 불러오지 못했습니다.') from exc
    except Exception as exc:
        raise HTTPException(500, f'3D 아바타 착장 생성 중 오류가 발생했습니다: {exc}') from exc

@app.post('/api/tts')
def tts_speak(payload: TtsRequest):
    try:
        audio_bytes, mime, engine = synthesize_speech(payload.text, payload.voice or None, payload.gender or 'male')
        return Response(content=audio_bytes, media_type=mime, headers={'X-FITSCENE-TTS-Engine': engine})
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc

@app.websocket('/ws/fitting/live')
async def fitting_live_ws(websocket: WebSocket):
    await handle_fitting_live_ws(websocket)

@app.post('/api/vton/tryon')
def vton_tryon(payload: VtonTryOnRequest):
    try:
        return proxy_vton_tryon(
            person_image=payload.person_image,
            garment_image=payload.garment_image,
            category=payload.category,
            vton_url=payload.vton_url,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc

@app.post('/api/backups')
async def save_backup(request: Request):
    try:
        state=await request.json()
    except ValueError as exc:raise HTTPException(400,'JSON 백업이 필요합니다.') from exc
    if not isinstance(state,dict) or state.get('version')!=1 or not isinstance(state.get('items'),list) or not isinstance(state.get('plans'),list):
        raise HTTPException(400,'FITSCENE 백업 형식이 아닙니다.')
    created=datetime.now(timezone.utc).isoformat()
    with connect() as db:
        cursor=db.execute('INSERT INTO backups (created_at,state_json) VALUES (?,?)',(created,json.dumps(state,ensure_ascii=False)))
        backup_id=cursor.lastrowid
    return {'id':backup_id,'created_at':created,'message':'로컬 SQLite에 백업했습니다.'}

@app.get('/api/backups')
def list_backups():
    with connect() as db:
        rows=db.execute('SELECT id,created_at FROM backups ORDER BY id DESC LIMIT 30').fetchall()
    return [{'id':row[0],'created_at':row[1]} for row in rows]

@app.get('/api/backups/{backup_id}')
def get_backup(backup_id:int):
    with connect() as db:row=db.execute('SELECT state_json FROM backups WHERE id=?',(backup_id,)).fetchone()
    if not row:raise HTTPException(404,'백업을 찾지 못했습니다.')
    return json.loads(row[0])

@app.delete('/api/backups/{backup_id}')
def delete_backup(backup_id:int):
    with connect() as db:
        cursor=db.execute('DELETE FROM backups WHERE id=?',(backup_id,))
    if not cursor.rowcount:raise HTTPException(404,'백업을 찾지 못했습니다.')
    return {'deleted':True}

# API routes precede the static SPA. No user-uploaded file is served from disk.
if (ROOT/'dist').is_dir():
    @app.get('/', include_in_schema=False)
    def serve_index():
        return Response(
            content=(ROOT / 'dist' / 'index.html').read_bytes(),
            media_type='text/html; charset=utf-8',
            headers={'Cache-Control': 'no-store, no-cache, must-revalidate'},
        )
    app.mount('/',StaticFiles(directory=ROOT/'dist',html=True),name='web')
