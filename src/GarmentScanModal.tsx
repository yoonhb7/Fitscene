import React, { useEffect, useRef, useState } from 'react';
import {
  Camera,
  Check,
  ClipboardPaste,
  Globe,
  Loader2,
  ReceiptText,
  Ruler,
  Shirt,
  Sparkles,
  Tag,
  Upload,
  X,
} from 'lucide-react';
import {
  CATEGORIES,
  COLORS,
  PATTERNS,
  uid,
  type Category,
  type CareDetail,
  type FitStyle,
  type Garment,
  type GarmentSizeEntry,
} from './core';

export type ScanModalTab = 'garment' | 'receipt' | 'care';

interface GarmentScanModalProps {
  initialTab?: ScanModalTab;
  initialTargetGarmentId?: string;
  wardrobe: Garment[];
  onAddGarments: (items: Garment[], equipFirst?: boolean) => void;
  onUpdateGarmentCare: (
    garmentId: string,
    patch: { material?: string; careTip?: string; careDetail?: CareDetail; careSymbols?: string[] },
  ) => void;
  onClose: () => void;
  notify: (msg: string) => void;
}

const FIT_OPTIONS: { value: FitStyle; label: string }[] = [
  { value: 'crop', label: '크롭' },
  { value: 'slim', label: '슬림핏' },
  { value: 'regular', label: '정핏' },
  { value: 'semi_over', label: '세미오버' },
  { value: 'oversized', label: '오버핏' },
  { value: 'wide', label: '와이드' },
];

function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ''));
    reader.onerror = () => reject(new Error('이미지를 읽지 못했어요.'));
    reader.readAsDataURL(file);
  });
}

interface ReceiptItemDraft {
  checked: boolean;
  raw_name: string;
  name: string;
  brand: string;
  model_code: string;
  category: Category;
  colors: string[];
  hex: string;
  pattern: string;
  warmth: number;
  fitStyle: FitStyle;
  sizeLabel: string;
  measurements: Record<string, number>;
  sizeChart: GarmentSizeEntry[];
  price: number;
  image: string;
  material: string;
  careTip: string;
  careDetail?: CareDetail;
  receiptStore: string;
  purchasedAt: string;
}

export function GarmentScanModal({
  initialTab = 'garment',
  initialTargetGarmentId = '',
  wardrobe,
  onAddGarments,
  onUpdateGarmentCare,
  onClose,
  notify,
}: GarmentScanModalProps) {
  const [tab, setTab] = useState<ScanModalTab>(initialTab);

  // Camera state (shared cleanly across all 3 tabs with Naver Receipt guide frame for receipt tab)
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [camActive, setCamActive] = useState(false);
  const [camErr, setCamErr] = useState('');

  // --- Tab 1: Garment Photo Scan ---
  const garmentFileRef = useRef<HTMLInputElement>(null);
  const sizeChartFileRef = useRef<HTMLInputElement>(null);
  const [scanBusy, setScanBusy] = useState(false);
  const [cutoutImg, setCutoutImg] = useState('');
  const [gName, setGName] = useState('');
  const [gCat, setGCat] = useState<Category>('긴팔');
  const [gColors, setGColors] = useState<string[]>(['검정']);
  const [gHex, setGHex] = useState('#242426');
  const [gPattern, setGPattern] = useState('무지');
  const [gWarmth, setGWarmth] = useState(2);
  const [gFitStyle, setGFitStyle] = useState<FitStyle>('regular');
  const [gFeatures, setGFeatures] = useState<string[]>([]);
  const [gMaterial, setGMaterial] = useState('');
  const [gCareTip, setGCareTip] = useState('');
  const [gCareDetail, setGCareDetail] = useState<CareDetail | undefined>(undefined);
  const [gSizeLabel, setGSizeLabel] = useState('');
  const [gMeasurements, setGMeasurements] = useState<Record<string, number>>({});
  const [gSizeChart, setGSizeChart] = useState<GarmentSizeEntry[]>([]);
  const [sizeTextInput, setSizeTextInput] = useState('');
  const [sizeParseBusy, setSizeParseBusy] = useState(false);
  const [matLookupBusy, setMatLookupBusy] = useState(false);

  // --- Tab 2: Receipt / Order History Scan (Naver Receipt Review style) ---
  const receiptFileRef = useRef<HTMLInputElement>(null);
  const [receiptPreview, setReceiptPreview] = useState('');
  const [receiptText, setReceiptText] = useState('');
  const [receiptBusy, setReceiptBusy] = useState(false);
  const [receiptStore, setReceiptStore] = useState('');
  const [receiptDate, setReceiptDate] = useState('');
  const [receiptItems, setReceiptItems] = useState<ReceiptItemDraft[]>([]);

  // --- Tab 3: Care Label (Washing Tag) Scan ---
  const careFileRef = useRef<HTMLInputElement>(null);
  const [carePreview, setCarePreview] = useState('');
  const [careBusy, setCareBusy] = useState(false);
  const [careResult, setCareResult] = useState<{
    material: string;
    care_symbols: string[];
    care_tip: string;
    care_detail: CareDetail;
  } | null>(null);
  const ownedWardrobe = wardrobe.filter(g => g.owned);
  const [targetGarmentId, setTargetGarmentId] = useState(
    initialTargetGarmentId || ownedWardrobe[0]?.id || '',
  );

  function stopCamera() {
    streamRef.current?.getTracks().forEach(t => t.stop());
    streamRef.current = null;
    setCamActive(false);
  }

  useEffect(() => () => stopCamera(), []);

  async function startCamera() {
    setCamErr('');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 960 } },
      });
      streamRef.current = stream;
      setCamActive(true);
      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.play().catch(() => {});
        }
      }, 40);
    } catch {
      setCamErr('카메라에 접근할 수 없어요. 파일 업로드나 Ctrl+V 붙여넣기를 이용해 주세요.');
    }
  }

  function captureFromCamera() {
    const v = videoRef.current;
    if (!v || !v.videoWidth) return;
    const c = document.createElement('canvas');
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(v, 0, 0);
    const dataUrl = c.toDataURL('image/jpeg', 0.92);
    stopCamera();
    if (tab === 'garment') void runGarmentScan(dataUrl);
    else if (tab === 'receipt') void runReceiptScan(dataUrl, receiptText);
    else void runCareLabelScan(dataUrl);
  }

  // Global Ctrl+V paste inside modal: routes cleanly to active tab!
  function handleModalPaste(e: React.ClipboardEvent) {
    const items = Array.from(e.clipboardData?.items || []);
    const imgItem = items.find(i => i.type.startsWith('image/'));
    if (!imgItem) return;
    const file = imgItem.getAsFile();
    if (!file) return;
    e.preventDefault();
    void fileToDataUrl(file).then(durl => {
      if (tab === 'garment') {
        // If user already scanned a garment and focused the size-chart textarea, parse as size chart!
        const activeTag = (document.activeElement as HTMLElement | null)?.dataset?.role;
        if (activeTag === 'size-chart-input') {
          void runSizeChartParse('', durl);
        } else {
          void runGarmentScan(durl);
        }
      } else if (tab === 'receipt') {
        void runReceiptScan(durl, receiptText);
      } else {
        void runCareLabelScan(durl);
      }
    });
  }

  // ---- Tab 1 Actions ----
  async function runGarmentScan(dataUrl: string) {
    setScanBusy(true);
    setCutoutImg(dataUrl);
    try {
      const r = await fetch('/api/scan/garment', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: dataUrl, lookup_online: true }),
      });
      if (!r.ok) throw new Error('옷 사진 분석에 실패했어요.');
      const d = await r.json();
      if (d.cutout_image) setCutoutImg(d.cutout_image);
      const g = d.garment || {};
      if (g.name) setGName(g.name);
      if (g.category && CATEGORIES.includes(g.category)) setGCat(g.category);
      if (Array.isArray(g.colors) && g.colors.length) setGColors(g.colors);
      if (g.hex) setGHex(g.hex);
      if (g.pattern && PATTERNS.includes(g.pattern)) setGPattern(g.pattern);
      if (g.warmth) setGWarmth(Number(g.warmth));
      if (g.fitStyle) setGFitStyle(g.fitStyle as FitStyle);
      setGFeatures(Array.isArray(g.designFeatures) ? g.designFeatures : []);
      if (g.material) setGMaterial(g.material);
      if (g.careTip) setGCareTip(g.careTip);
      if (g.careDetail) setGCareDetail(g.careDetail);
      if (Array.isArray(g.sizeChart) && g.sizeChart.length) {
        setGSizeChart(g.sizeChart);
        const mid = g.sizeChart[Math.min(g.sizeChart.length - 1, Math.floor(g.sizeChart.length / 2))];
        if (mid) {
          setGSizeLabel(mid.size);
          setGMeasurements(mid.measurements || {});
        }
      }
      notify('옷 사진의 색상·특색·소재를 스캔했어요!');
    } catch (err) {
      notify(err instanceof Error ? err.message : '스캔 중 오류가 발생했어요.');
    } finally {
      setScanBusy(false);
    }
  }

  async function runMaterialLookupOnline() {
    if (!gName.trim()) {
      notify('먼저 옷 이름을 입력하거나 사진을 스캔해 주세요.');
      return;
    }
    setMatLookupBusy(true);
    try {
      const r = await fetch('/api/scan/material-lookup', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ product_name: gName.trim(), category: gCat }),
      });
      if (!r.ok) throw new Error('소재 검색에 실패했어요.');
      const d = await r.json();
      if (d.material) setGMaterial(d.material);
      if (d.care_tip) setGCareTip(d.care_tip);
      if (d.care_detail) setGCareDetail(d.care_detail);
      if (Array.isArray(d.size_chart) && d.size_chart.length && !gSizeChart.length) {
        setGSizeChart(d.size_chart);
        const first = d.size_chart[0];
        setGSizeLabel(first.size);
        setGMeasurements(first.measurements || {});
      }
      notify('인터넷에서 소재·세탁법을 찾아 채웠어요!');
    } catch (err) {
      notify(err instanceof Error ? err.message : '소재 조회 중 오류가 발생했어요.');
    } finally {
      setMatLookupBusy(false);
    }
  }

  async function runSizeChartParse(text: string, imgDataUrl = '') {
    setSizeParseBusy(true);
    try {
      const fitCat = gCat === '긴팔' || gCat === '반팔' ? '상의'
        : gCat === '긴바지' || gCat === '반바지' ? '하의'
          : gCat === '아우터' ? '아우터' : '자동';
      const r = await fetch('/api/scan/size-chart', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          size_chart_text: text,
          size_chart_image: imgDataUrl,
          category: fitCat,
          product_query: !text && !imgDataUrl ? gName : '',
        }),
      });
      if (!r.ok) throw new Error('실측표를 읽지 못했어요.');
      const d = await r.json();
      if (Array.isArray(d.sizes) && d.sizes.length) {
        setGSizeChart(d.sizes);
        const mid = d.sizes[Math.min(d.sizes.length - 1, Math.floor(d.sizes.length / 2))];
        setGSizeLabel(mid.size);
        setGMeasurements(mid.measurements || {});
        notify(`실측표에서 ${d.sizes.length}개 사이즈를 불러왔어요!`);
      } else {
        notify('실측 수치를 찾지 못했어요. 표 텍스트나 총장(cm)을 직접 입력해 주세요.');
      }
    } catch (err) {
      notify(err instanceof Error ? err.message : '실측표 분석 오류가 발생했어요.');
    } finally {
      setSizeParseBusy(false);
    }
  }

  function saveScannedGarment(equipNow: boolean) {
    const cleanName = gName.trim() || `${gColors[0] || ''} ${gCat}`.trim();
    const item: Garment = {
      id: uid(),
      name: cleanName,
      category: gCat,
      colors: gColors.length ? gColors : ['검정'],
      hex: gHex || COLORS[gColors[0]] || '#242426',
      pattern: gPattern,
      warmth: gWarmth,
      status: '사용 가능',
      owned: true,
      image: cutoutImg || undefined,
      wearCount: 0,
      fitStyle: gFitStyle,
      designFeatures: gFeatures.length ? gFeatures : undefined,
      material: gMaterial.trim() || undefined,
      careTip: gCareTip.trim() || undefined,
      careDetail: gCareDetail,
      sizeLabel: gSizeLabel.trim() || undefined,
      measurements: Object.keys(gMeasurements).length ? gMeasurements : undefined,
      sizeChart: gSizeChart.length ? gSizeChart : undefined,
    };
    onAddGarments([item], equipNow);
    onClose();
  }

  // ---- Tab 2 Actions (Naver Receipt Review style) ----
  async function runReceiptScan(imgDataUrl: string, textFallback: string) {
    setReceiptBusy(true);
    if (imgDataUrl) setReceiptPreview(imgDataUrl);
    try {
      const r = await fetch('/api/scan/receipt', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image: imgDataUrl,
          receipt_text: textFallback,
          enrich_online: true,
        }),
      });
      if (!r.ok) {
        const err = await r.json().catch(() => ({}));
        throw new Error(err.detail || '영수증 스캔에 실패했어요.');
      }
      const d = await r.json();
      setReceiptStore(d.store || '');
      setReceiptDate(d.purchased_at || '');
      const list: ReceiptItemDraft[] = (d.items || []).map((x: Record<string, unknown>) => ({
        checked: true,
        raw_name: String(x.raw_name || ''),
        name: String(x.name || x.raw_name || '스캔된 의류'),
        brand: String(x.brand || ''),
        model_code: String(x.model_code || ''),
        category: (CATEGORIES.includes(x.category as Category) ? x.category : '긴팔') as Category,
        colors: Array.isArray(x.colors) && x.colors.length ? (x.colors as string[]) : ['검정'],
        hex: String(x.hex || '#242426'),
        pattern: String(x.pattern || '무지'),
        warmth: Number(x.warmth || 2),
        fitStyle: (x.fitStyle as FitStyle) || 'regular',
        sizeLabel: String(x.sizeLabel || ''),
        measurements: (x.measurements as Record<string, number>) || {},
        sizeChart: (x.sizeChart as GarmentSizeEntry[]) || [],
        price: Number(x.price || 0),
        image: String(x.image || ''),
        material: String(x.material || ''),
        careTip: String(x.careTip || ''),
        careDetail: x.careDetail as CareDetail | undefined,
        receiptStore: String(x.receiptStore || d.store || ''),
        purchasedAt: String(x.purchasedAt || d.purchased_at || ''),
      }));
      setReceiptItems(list);
      if (list.length) {
        notify(`영수증에서 의류 ${list.length}벌과 상품 사진·소재를 찾았어요!`);
      } else {
        notify('의류 품목을 찾지 못했어요. 영수증이 선명하게 보이도록 다시 올리거나 품목 텍스트를 입력해 주세요.');
      }
    } catch (err) {
      notify(err instanceof Error ? err.message : '영수증 처리 중 오류가 발생했어요.');
    } finally {
      setReceiptBusy(false);
    }
  }

  function importCheckedReceiptItems() {
    const picked = receiptItems.filter(i => i.checked);
    if (!picked.length) {
      notify('옷장에 등록할 옷을 1벌 이상 선택해 주세요.');
      return;
    }
    const garments: Garment[] = picked.map(p => ({
      id: uid(),
      name: p.name,
      category: p.category,
      colors: p.colors,
      hex: p.hex,
      pattern: p.pattern,
      warmth: p.warmth,
      status: '사용 가능',
      owned: true,
      wearCount: 0,
      image: p.image || undefined,
      fitStyle: p.fitStyle,
      sizeLabel: p.sizeLabel || undefined,
      measurements: Object.keys(p.measurements).length ? p.measurements : undefined,
      sizeChart: p.sizeChart.length ? p.sizeChart : undefined,
      material: p.material || undefined,
      careTip: p.careTip || undefined,
      careDetail: p.careDetail,
      receiptStore: p.receiptStore || undefined,
      purchasedAt: p.purchasedAt || undefined,
      price: p.price || undefined,
    }));
    onAddGarments(garments, true);
    onClose();
  }

  // ---- Tab 3 Actions (Care Label Tag Scan) ----
  async function runCareLabelScan(dataUrl: string) {
    setCareBusy(true);
    setCarePreview(dataUrl);
    try {
      const r = await fetch('/api/scan/care-label', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: dataUrl }),
      });
      if (!r.ok) throw new Error('세탁 택 판독에 실패했어요.');
      const d = await r.json();
      setCareResult({
        material: d.material || '',
        care_symbols: Array.isArray(d.care_symbols) ? d.care_symbols : [],
        care_tip: d.care_tip || '',
        care_detail: d.care_detail,
      });
      notify('세탁 택에서 혼용률과 세탁 기호를 읽었어요!');
    } catch (err) {
      notify(err instanceof Error ? err.message : '세탁 택 스캔 중 오류가 발생했어요.');
    } finally {
      setCareBusy(false);
    }
  }

  function applyCareLabelToGarment() {
    if (!careResult || !targetGarmentId) return;
    onUpdateGarmentCare(targetGarmentId, {
      material: careResult.material,
      careTip: careResult.care_tip,
      careDetail: careResult.care_detail,
      careSymbols: careResult.care_symbols,
    });
    notify('선택한 옷에 소재·세탁 라벨 정보를 저장했어요! 드럼 세탁기 가이드에 자동 반영돼요.');
    onClose();
  }

  const isBottomCat = gCat === '긴바지' || gCat === '반바지' || gCat === '치마';

  return (
    <div className="modal-backdrop" onClick={onClose} onPaste={handleModalPaste}>
      <div className="modal-card wide scan-modal-card" onClick={e => e.stopPropagation()} role="dialog" aria-modal="true">
        <div className="modal-head">
          <div>
            <span className="eyebrow">SMART WARDROBE SCANNER</span>
            <h2>옷 · 영수증 · 세탁 택 스캔 등록</h2>
          </div>
          <button type="button" className="icon-btn" aria-label="닫기" onClick={onClose}><X size={18} /></button>
        </div>

        <div className="scan-mode-tabs" role="tablist">
          <button type="button" role="tab" aria-selected={tab === 'garment'} className={tab === 'garment' ? 'active' : ''} onClick={() => { stopCamera(); setTab('garment'); }}>
            <Shirt size={15} /> 옷 사진 스캔
          </button>
          <button type="button" role="tab" aria-selected={tab === 'receipt'} className={tab === 'receipt' ? 'active' : ''} onClick={() => { stopCamera(); setTab('receipt'); }}>
            <ReceiptText size={15} /> 영수증 · 주문내역 스캔
          </button>
          <button type="button" role="tab" aria-selected={tab === 'care'} className={tab === 'care' ? 'active' : ''} onClick={() => { stopCamera(); setTab('care'); }}>
            <Tag size={15} /> 세탁 택(라벨) 스캔
          </button>
        </div>

        {/* Shared Camera Overlay with Naver-style Guide Frame */}
        {camActive && (
          <div className="scan-camera-box">
            <div className="scan-camera-stage">
              <video ref={videoRef} playsInline muted className="scan-video" />
              <div className={`scan-guide-frame ${tab === 'receipt' ? 'receipt-guide' : ''}`}>
                <span>
                  {tab === 'receipt'
                    ? '영수증 네 모서리를 프레임 안에 맞춰 주세요'
                    : tab === 'care'
                      ? '세탁 라벨 글자와 기호가 선명하게 보이도록 맞춰 주세요'
                      : '옷 전체가 프레임 안에 들어오도록 맞춰 주세요'}
                </span>
              </div>
            </div>
            <div className="scan-camera-actions">
              <button type="button" className="btn primary" onClick={captureFromCamera}><Camera size={15} /> 촬영하고 자동 스캔</button>
              <button type="button" className="btn secondary" onClick={stopCamera}>카메라 닫기</button>
            </div>
          </div>
        )}
        {camErr && <p className="scan-err-inline">{camErr}</p>}

        {/* ================= TAB 1: GARMENT PHOTO SCAN ================= */}
        {tab === 'garment' && (
          <div className="scan-two-col">
            <div className="scan-left-col">
              <input
                ref={garmentFileRef}
                type="file"
                accept="image/*"
                hidden
                onChange={async e => {
                  const f = e.target.files?.[0];
                  e.target.value = '';
                  if (f) await runGarmentScan(await fileToDataUrl(f));
                }}
              />
              <div className="scan-dropzone" onClick={() => garmentFileRef.current?.click()}>
                {scanBusy ? (
                  <div className="scan-drop-empty">
                    <Loader2 size={24} className="spin" />
                    <strong>배경 누끼 · 색상 · 디자인 특색을 분석 중이에요…</strong>
                  </div>
                ) : cutoutImg ? (
                  <img src={cutoutImg} alt="스캔된 옷 미리보기" className="scan-cutout-preview" />
                ) : (
                  <div className="scan-drop-empty">
                    <Upload size={24} />
                    <strong>옷 사진을 올리거나 Ctrl+V로 붙여넣으세요</strong>
                    <small>로고·배색·지퍼·프린팅을 그대로 따와 3D 캐릭터에도 입혀드려요</small>
                  </div>
                )}
              </div>
              <div className="scan-input-actions">
                <button type="button" className="btn secondary small" onClick={() => garmentFileRef.current?.click()}>
                  <Upload size={13} /> 사진 파일 선택
                </button>
                <button type="button" className="btn secondary small" onClick={startCamera}>
                  <Camera size={13} /> 카메라 촬영
                </button>
              </div>
              {gFeatures.length > 0 && (
                <div className="scan-feature-chips">
                  <span>인식된 특색</span>
                  <div>{gFeatures.map(f => <em key={f}>{f}</em>)}</div>
                </div>
              )}
            </div>

            <div className="scan-right-col">
              <div className="scan-form-grid">
                <label className="scan-field full">
                  <span>옷 이름</span>
                  <input value={gName} onChange={e => setGName(e.target.value)} placeholder="예: 나이키 화이트 우븐 바람막이" />
                </label>
                <label className="scan-field">
                  <span>카테고리</span>
                  <select value={gCat} onChange={e => setGCat(e.target.value as Category)}>
                    {CATEGORIES.map(c => <option key={c} value={c}>{c}</option>)}
                  </select>
                </label>
                <label className="scan-field">
                  <span>핏 · 기장 느낌</span>
                  <select value={gFitStyle} onChange={e => setGFitStyle(e.target.value as FitStyle)}>
                    {FIT_OPTIONS.map(o => <option key={o.value} value={o.value}>{o.label}</option>)}
                  </select>
                </label>
                <label className="scan-field">
                  <span>대표 색상</span>
                  <div className="scan-color-row">
                    <input type="color" value={gHex} onChange={e => setGHex(e.target.value)} />
                    <select value={gColors[0] || '검정'} onChange={e => { setGColors([e.target.value]); setGHex(COLORS[e.target.value] || gHex); }}>
                      {Object.keys(COLORS).map(c => <option key={c} value={c}>{c}</option>)}
                    </select>
                  </div>
                </label>
                <label className="scan-field">
                  <span>패턴</span>
                  <select value={gPattern} onChange={e => setGPattern(e.target.value)}>
                    {PATTERNS.map(p => <option key={p} value={p}>{p}</option>)}
                  </select>
                </label>
              </div>

              {/* Material & Laundry (auto-fetched from web or care label) */}
              <div className="scan-subbox">
                <div className="scan-subbox-head">
                  <strong>소재 · 세탁 정보 (세탁기 자동 연동)</strong>
                  <button type="button" className="btn secondary small" disabled={matLookupBusy} onClick={runMaterialLookupOnline}>
                    {matLookupBusy ? <Loader2 size={12} className="spin" /> : <Globe size={12} />} 인터넷 소재 조회
                  </button>
                </div>
                <div className="scan-form-grid">
                  <label className="scan-field">
                    <span>소재</span>
                    <input value={gMaterial} onChange={e => setGMaterial(e.target.value)} placeholder="예: 나일론 100%" />
                  </label>
                  <label className="scan-field">
                    <span>세탁 팁</span>
                    <input value={gCareTip} onChange={e => setGCareTip(e.target.value)} placeholder="예: 찬물 약세탁 · 그늘 건조" />
                  </label>
                </div>
              </div>

              {/* Inline Size-Chart / Real cm Attachment (feeds directly into 3D avatar!) */}
              <div className="scan-subbox">
                <div className="scan-subbox-head">
                  <strong><Ruler size={13} /> 실측표(사이즈 기준표) 첨부 <small>선택 · 3D 기장 자동 반영</small></strong>
                  <div className="scan-inline-btns">
                    <input
                      ref={sizeChartFileRef}
                      type="file"
                      accept="image/*"
                      hidden
                      onChange={async e => {
                        const f = e.target.files?.[0];
                        e.target.value = '';
                        if (f) await runSizeChartParse('', await fileToDataUrl(f));
                      }}
                    />
                    <button type="button" className="btn secondary small" disabled={sizeParseBusy} onClick={() => sizeChartFileRef.current?.click()}>
                      <Upload size={11} /> 표 캡쳐
                    </button>
                    <button type="button" className="btn secondary small" disabled={sizeParseBusy || (!sizeTextInput.trim() && !gName.trim())} onClick={() => runSizeChartParse(sizeTextInput)}>
                      {sizeParseBusy ? <Loader2 size={11} className="spin" /> : <Sparkles size={11} />} 자동 인식
                    </button>
                  </div>
                </div>
                <textarea
                  data-role="size-chart-input"
                  rows={2}
                  value={sizeTextInput}
                  onChange={e => setSizeTextInput(e.target.value)}
                  placeholder="쇼핑몰 실측표 텍스트를 붙여넣거나 여기를 누르고 Ctrl+V로 캡쳐를 붙여넣으세요 (예: M 총장 68 어깨 50 가슴 58)"
                />
                {gSizeChart.length > 0 && (
                  <div className="scan-size-pills">
                    {gSizeChart.map(row => (
                      <button
                        key={row.size}
                        type="button"
                        className={gSizeLabel === row.size ? 'active' : ''}
                        onClick={() => { setGSizeLabel(row.size); setGMeasurements(row.measurements); }}
                      >
                        {row.size} {row.measurements.length ? `(${row.measurements.length}cm)` : ''}
                      </button>
                    ))}
                  </div>
                )}
                <div className="scan-cm-row">
                  <label>
                    <span>사이즈</span>
                    <input value={gSizeLabel} onChange={e => setGSizeLabel(e.target.value)} placeholder="M / L" />
                  </label>
                  <label>
                    <span>총장(cm)</span>
                    <input
                      type="number"
                      value={gMeasurements.length ?? ''}
                      onChange={e => setGMeasurements(m => ({ ...m, length: Number(e.target.value) || 0 }))}
                      placeholder={isBottomCat ? '102' : '69'}
                    />
                  </label>
                  {!isBottomCat ? (
                    <>
                      <label>
                        <span>어깨(cm)</span>
                        <input type="number" value={gMeasurements.shoulder ?? ''} onChange={e => setGMeasurements(m => ({ ...m, shoulder: Number(e.target.value) || 0 }))} placeholder="50" />
                      </label>
                      <label>
                        <span>가슴(cm)</span>
                        <input type="number" value={gMeasurements.chest ?? ''} onChange={e => setGMeasurements(m => ({ ...m, chest: Number(e.target.value) || 0 }))} placeholder="58" />
                      </label>
                    </>
                  ) : (
                    <>
                      <label>
                        <span>허리(cm)</span>
                        <input type="number" value={gMeasurements.waist ?? ''} onChange={e => setGMeasurements(m => ({ ...m, waist: Number(e.target.value) || 0 }))} placeholder="39" />
                      </label>
                      <label>
                        <span>허벅지(cm)</span>
                        <input type="number" value={gMeasurements.thigh ?? ''} onChange={e => setGMeasurements(m => ({ ...m, thigh: Number(e.target.value) || 0 }))} placeholder="33" />
                      </label>
                    </>
                  )}
                </div>
              </div>

              <div className="scan-submit-row">
                <button type="button" className="btn secondary" onClick={() => saveScannedGarment(false)}>옷장에 저장</button>
                <button type="button" className="btn primary" onClick={() => saveScannedGarment(true)}>
                  <Check size={14} /> 저장하고 3D 캐릭터에 바로 입히기
                </button>
              </div>
            </div>
          </div>
        )}

        {/* ================= TAB 2: NAVER-STYLE RECEIPT / ORDER SCAN ================= */}
        {tab === 'receipt' && (
          <div className="scan-receipt-wrap">
            <div className="scan-receipt-top">
              <div className="scan-receipt-input">
                <input
                  ref={receiptFileRef}
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={async e => {
                    const f = e.target.files?.[0];
                    e.target.value = '';
                    if (f) await runReceiptScan(await fileToDataUrl(f), receiptText);
                  }}
                />
                <div className="scan-dropzone compact" onClick={() => receiptFileRef.current?.click()}>
                  {receiptBusy ? (
                    <div className="scan-drop-empty">
                      <Loader2 size={22} className="spin" />
                      <strong>영수증 판독 → 인터넷 상품 사진 · 소재 · 실측표 자동 수집 중…</strong>
                    </div>
                  ) : receiptPreview ? (
                    <img src={receiptPreview} alt="영수증 미리보기" className="scan-cutout-preview" />
                  ) : (
                    <div className="scan-drop-empty">
                      <ReceiptText size={24} />
                      <strong>종이 영수증 사진 또는 쇼핑몰 주문내역 캡쳐(Ctrl+V)</strong>
                      <small>네이버 영수증 스캔처럼 품목을 자동 추출해 인터넷에서 사진·소재·실측을 찾아와요</small>
                    </div>
                  )}
                </div>
                <div className="scan-input-actions">
                  <button type="button" className="btn secondary small" onClick={() => receiptFileRef.current?.click()}>
                    <Upload size={13} /> 영수증/캡쳐 선택
                  </button>
                  <button type="button" className="btn secondary small" onClick={startCamera}>
                    <Camera size={13} /> 영수증 카메라 촬영
                  </button>
                </div>
              </div>

              <div className="scan-receipt-text">
                <label className="scan-field full">
                  <span>또는 주문내역 · 영수증 텍스트 붙여넣기</span>
                  <textarea
                    rows={5}
                    value={receiptText}
                    onChange={e => setReceiptText(e.target.value)}
                    placeholder={'예:\n무신사 스토어 2026-12-14\n나이키 우븐 윈드러너 자켓 화이트 L 119,000원\n아디다스 삼바 OG 화이트 270 139,000원'}
                  />
                </label>
                <button
                  type="button"
                  className="btn primary small"
                  disabled={receiptBusy || (!receiptPreview && !receiptText.trim())}
                  onClick={() => runReceiptScan(receiptPreview, receiptText)}
                >
                  {receiptBusy ? <Loader2 size={13} className="spin" /> : <ClipboardPaste size={13} />} 영수증 품목 스캔 · 인터넷 자동 채움
                </button>
              </div>
            </div>

            {receiptItems.length > 0 && (
              <div className="scan-receipt-results">
                <div className="scan-receipt-head">
                  <strong>
                    {receiptStore ? `${receiptStore} · ` : ''}영수증에서 옷 {receiptItems.length}벌을 찾았어요
                    {receiptDate ? ` (${receiptDate})` : ''}
                  </strong>
                  <button type="button" className="btn primary small" onClick={importCheckedReceiptItems}>
                    <Check size={14} /> 선택한 {receiptItems.filter(i => i.checked).length}벌 옷장에 한 번에 넣기
                  </button>
                </div>
                <div className="scan-receipt-list">
                  {receiptItems.map((it, idx) => (
                    <div key={`${it.raw_name}-${idx}`} className={`scan-receipt-row ${it.checked ? 'checked' : ''}`}>
                      <input
                        type="checkbox"
                        checked={it.checked}
                        onChange={e => setReceiptItems(prev => prev.map((x, j) => j === idx ? { ...x, checked: e.target.checked } : x))}
                      />
                      <div className="scan-receipt-thumb">
                        {it.image ? <img src={it.image} alt={it.name} /> : <span className="swatch-fallback" style={{ background: it.hex }} />}
                      </div>
                      <div className="scan-receipt-info">
                        <input
                          className="scan-receipt-name-input"
                          value={it.name}
                          onChange={e => setReceiptItems(prev => prev.map((x, j) => j === idx ? { ...x, name: e.target.value } : x))}
                        />
                        <div className="scan-receipt-meta">
                          <span>{it.category}</span>
                          <span>{it.colors.join('·')}</span>
                          {it.sizeLabel && <b>사이즈 {it.sizeLabel}</b>}
                          {it.price > 0 && <b>{it.price.toLocaleString()}원</b>}
                          {Object.keys(it.measurements).length > 0 && <em className="ok-tag">실측 cm 자동 연결</em>}
                        </div>
                        <small>소재·세탁: {it.material || '자동 추정'} · {it.careTip}</small>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* ================= TAB 3: CARE LABEL (WASHING TAG) SCAN ================= */}
        {tab === 'care' && (
          <div className="scan-two-col">
            <div className="scan-left-col">
              <input
                ref={careFileRef}
                type="file"
                accept="image/*"
                hidden
                onChange={async e => {
                  const f = e.target.files?.[0];
                  e.target.value = '';
                  if (f) await runCareLabelScan(await fileToDataUrl(f));
                }}
              />
              <div className="scan-dropzone" onClick={() => careFileRef.current?.click()}>
                {careBusy ? (
                  <div className="scan-drop-empty">
                    <Loader2 size={24} className="spin" />
                    <strong>혼용률과 세탁 기호를 판독하고 있어요…</strong>
                  </div>
                ) : carePreview ? (
                  <img src={carePreview} alt="세탁 라벨 미리보기" className="scan-cutout-preview" />
                ) : (
                  <div className="scan-drop-empty">
                    <Tag size={24} />
                    <strong>옷 안쪽 세탁 택(케어라벨) 사진을 올려주세요</strong>
                    <small>혼용률(%)과 물온도·건조기 금지 등 세탁 기호를 읽어 드럼 세탁기에 자동 반영해요</small>
                  </div>
                )}
              </div>
              <div className="scan-input-actions">
                <button type="button" className="btn secondary small" onClick={() => careFileRef.current?.click()}>
                  <Upload size={13} /> 택 사진 선택
                </button>
                <button type="button" className="btn secondary small" onClick={startCamera}>
                  <Camera size={13} /> 카메라 촬영
                </button>
              </div>
            </div>

            <div className="scan-right-col">
              <label className="scan-field full">
                <span>세탁 정보를 적용할 내 옷 선택</span>
                <select value={targetGarmentId} onChange={e => setTargetGarmentId(e.target.value)}>
                  {ownedWardrobe.map(g => (
                    <option key={g.id} value={g.id}>{g.name} ({g.category})</option>
                  ))}
                </select>
              </label>

              {careResult ? (
                <div className="scan-care-result">
                  <div className="scan-care-mat">
                    <span>인식된 혼용률 · 소재</span>
                    <strong>{careResult.material}</strong>
                  </div>
                  {careResult.care_symbols.length > 0 && (
                    <div className="scan-feature-chips">
                      <span>세탁 기호</span>
                      <div>{careResult.care_symbols.map(s => <em key={s}>{s}</em>)}</div>
                    </div>
                  )}
                  <div className="scan-care-grid">
                    <div><span>세탁 코스</span><b>{careResult.care_detail.course}</b></div>
                    <div><span>물 온도</span><b>{careResult.care_detail.temp}</b></div>
                    <div><span>세제</span><b>{careResult.care_detail.detergent}</b></div>
                    <div><span>건조 방법</span><b>{careResult.care_detail.drying}</b></div>
                  </div>
                  <p className="scan-care-tip">{careResult.care_detail.tip}</p>
                  <button type="button" className="btn primary full" onClick={applyCareLabelToGarment}>
                    <Check size={14} /> 선택한 옷에 소재 · 세탁법 적용하기
                  </button>
                </div>
              ) : (
                <div className="scan-subbox">
                  <p style={{ margin: 0, fontSize: 12.5, color: '#52525b', lineHeight: 1.55 }}>
                    세탁 라벨 사진을 올리면 혼용률과 세탁 기호를 자동으로 해석해 선택한 옷에 저장합니다.
                    저장된 정보는 우측 하단 <b>드럼 세탁기 → [분리 세탁 가이드]</b>에 즉시 반영돼요.
                  </p>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
