import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle, ArrowUpRight, CheckCircle2, ImagePlus, Info, Loader2,
  Send, Shirt, SlidersHorizontal, Sparkles, Users, Volume2, VolumeX, X,
} from 'lucide-react';
import { type BodyFitProfile, type Garment, imageData } from './core';
import { FitMannequin3D } from './FitMannequin3D';

export interface FitTriggerTarget {
  id: number;
  item_no?: number;
  product_query: string;
  category?: string;
}

interface FitNote {
  key: string;
  metric: string;
  value: string;
  short: string;
  feel: string;
  zone: string;
}

interface EvaluatedSizeRow {
  size: string;
  measurements: Record<string, number>;
  fit_label: string;
  recommended: boolean;
  notes: FitNote[];
}

interface FitAnalysisResult {
  category: string;
  product_name: string;
  chart_source: string;
  recommended_size: string;
  verdict: string;
  body_baseline: {
    gender: string;
    height_cm: number;
    weight_kg: number;
    bmi: number;
    fit_pref_label: string;
    reference_garment?: string;
    est_shoulder_cm: number;
    est_chest_half_cm: number;
    est_top_hip_length_cm: number;
    est_sleeve_cm: number;
    est_waist_half_cm: number;
    est_thigh_half_cm: number;
    est_pants_length_cm: number;
    est_waist_inch: number;
  };
  evaluated_rows: EvaluatedSizeRow[];
  product_detail?: {
    available: boolean;
    item_no?: number;
    title?: string;
    product_url?: string;
    options?: { name: string; in_stock: boolean }[];
  };
  material_care?: {
    available: boolean;
    material?: string;
    care_notice?: string;
    care_level?: string;
    care_tone?: 'easy' | 'moderate' | 'caution';
    tags?: string[];
    season_hint?: string;
  };
  wardrobe_report?: {
    available: boolean;
    duplicate_status?: 'warning' | 'gap' | 'good';
    duplicate_message?: string;
    versatility_message?: string;
  };
  live_reviews?: {
    available: boolean;
    source?: string;
    product_title?: string;
    product_url?: string;
    total_review_count?: number;
    sampled_count?: number;
    size_survey?: { small_pct: number; true_pct: number; large_pct: number; survey_n: number };
    size_body_guide?: { size: string; count: number; avg_height_cm: number; avg_weight_kg: number }[];
    similar_reviews?: {
      height_cm: number | null;
      weight_kg: number | null;
      purchased_size: string;
      size_feel: string;
      rating: number;
      contents: string;
      is_similar_body: boolean;
    }[];
  };
  pasted_reviews?: {
    height_cm: number | null;
    weight_kg: number | null;
    size_feel: string;
    contents: string;
    is_similar_body: boolean;
  }[];
}

interface FitChatMessage {
  id: string;
  role: 'user' | 'assistant';
  text?: string;
  image?: string;
  result?: FitAnalysisResult;
  loading?: boolean;
}

export const DEFAULT_BODY_FIT: BodyFitProfile = {
  heightCm: 174,
  weightKg: 68,
  gender: 'male',
  shoulderType: 'normal',
  lowerBody: 'normal',
  fitPref: 'semi_over',
  referenceGarment: '',
};

const GENDER_LABEL: Record<BodyFitProfile['gender'], string> = {
  male: '남성',
  female: '여성',
  unisex: '공용',
};

const FIT_PREF_LABEL: Record<BodyFitProfile['fitPref'], string> = {
  fitted: '정핏',
  regular: '스탠다드',
  semi_over: '세미오버핏',
  oversized: '오버핏',
};

const SAMPLE_TOP_CHART = `오버핏 크루넥 니트
사이즈  총장  어깨너비  가슴단면  소매길이
S  65  46  52  58
M  68  49  56  60
L  71  52  60  62
XL  74  55  64  64`;

const SAMPLE_BOTTOM_CHART = `와이드 슬랙스
사이즈  총장  허리단면  밑위  허벅지단면  밑단단면
S  101  37  30  32  23
M  103  39.5  31  34  24
L  105  42  32  35.5  25`;

const METRIC_HINT_RE = /(총장|총기장|기장|어깨|가슴|소매|허리|엉덩이|밑위|허벅지|밑단)/;
const REVIEW_HINT_RE = /(\d{3}\s*cm|\d{2,3}\s*kg|정사이즈|커요|작아요)/i;

function classifyChatInput(raw: string): {
  size_chart_text: string;
  pasted_reviews_text: string;
  product_query: string;
} {
  const trimmed = raw.trim();
  if (!trimmed) return { size_chart_text: '', pasted_reviews_text: '', product_query: '' };
  const lines = trimmed.split(/\r?\n/).map(l => l.trim()).filter(Boolean);
  const hasMetric = METRIC_HINT_RE.test(trimmed) && /\d{2,3}/.test(trimmed);
  if (hasMetric) {
    // If the first line is a product title (no metric keyword and no bare numbers), treat it as product_query
    const first = lines[0] || '';
    const firstIsTitle = lines.length >= 2 && !METRIC_HINT_RE.test(first) && !/\b\d{2,3}(?:\.\d+)?\b/.test(first);
    return {
      size_chart_text: trimmed,
      pasted_reviews_text: '',
      product_query: firstIsTitle ? first.slice(0, 120) : '',
    };
  }
  if (lines.length >= 2 && REVIEW_HINT_RE.test(trimmed)) {
    return { size_chart_text: '', pasted_reviews_text: trimmed, product_query: '' };
  }
  return { size_chart_text: '', pasted_reviews_text: '', product_query: trimmed.slice(0, 180) };
}

function GarmentFitSvg({ category, row }: { category: string; row: EvaluatedSizeRow }) {
  const isBottom = category === '하의';
  const noteOf = (key: string) => row.notes.find(n => n.key === key);

  if (isBottom) {
    const waist = noteOf('waist');
    const rise = noteOf('rise');
    const thigh = noteOf('thigh');
    const length = noteOf('length');
    return (
      <div className="fit-diagram-box">
        <svg viewBox="0 0 264 210" className="fit-diagram-svg" aria-label="하의 실측 부위 도식">
          <path
            d="M78 24 L162 24 L172 190 L132 190 L120 92 L108 190 L68 190 Z"
            fill="#f4f4f2"
            stroke="#18181b"
            strokeWidth="2"
            strokeLinejoin="round"
          />
          <line x1="78" y1="15" x2="162" y2="15" stroke="#18181b" strokeWidth="1.4" strokeDasharray="3 2" />
          <text x="120" y="11" textAnchor="middle" fontSize="10" fill="#18181b" fontWeight="700">
            허리 {waist ? `${waist.value} (${waist.short})` : '-'}
          </text>
          <line x1="120" y1="24" x2="120" y2="92" stroke="#52525b" strokeWidth="1.4" strokeDasharray="3 2" />
          <text x="125" y="62" fontSize="9.5" fill="#52525b" fontWeight="600">
            밑위 {rise ? rise.value : '-'}
          </text>
          <line x1="73" y1="106" x2="117" y2="106" stroke="#18181b" strokeWidth="1.4" />
          <text x="10" y="109" fontSize="9.5" fill="#18181b" fontWeight="600">
            허벅지 {thigh ? thigh.value : '-'}
          </text>
          <line x1="186" y1="24" x2="186" y2="190" stroke="#18181b" strokeWidth="1.5" />
          <line x1="181" y1="24" x2="191" y2="24" stroke="#18181b" strokeWidth="1.4" />
          <line x1="181" y1="190" x2="191" y2="190" stroke="#18181b" strokeWidth="1.4" />
          <text x="193" y="106" fontSize="9.5" fill="#18181b" fontWeight="700">총장</text>
          <text x="193" y="120" fontSize="9.5" fill="#52525b">{length ? length.value : '-'}</text>
          <text x="193" y="134" fontSize="8.5" fill="#18181b">{length ? length.short : ''}</text>
        </svg>
        <small>내 체형 기준 위치 · <b>{row.size}</b> ({row.fit_label})</small>
      </div>
    );
  }

  const shoulder = noteOf('shoulder');
  const chest = noteOf('chest');
  const length = noteOf('length');
  const sleeve = noteOf('sleeve');
  return (
    <div className="fit-diagram-box">
      <svg viewBox="0 0 264 210" className="fit-diagram-svg" aria-label="상의 실측 부위 도식">
        <path
          d="M95 28 Q120 42 145 28 L178 44 L202 106 L176 116 L164 76 L164 184 L76 184 L76 76 L64 116 L38 106 L62 44 Z"
          fill="#f4f4f2"
          stroke="#18181b"
          strokeWidth="2"
          strokeLinejoin="round"
        />
        <line x1="62" y1="20" x2="178" y2="20" stroke="#18181b" strokeWidth="1.5" strokeDasharray="3 2" />
        <text x="120" y="14" textAnchor="middle" fontSize="10" fill="#18181b" fontWeight="700">
          어깨 {shoulder ? `${shoulder.value} (${shoulder.short})` : '-'}
        </text>
        <line x1="76" y1="98" x2="164" y2="98" stroke="#18181b" strokeWidth="1.5" />
        <text x="120" y="92" textAnchor="middle" fontSize="9.5" fill="#18181b" fontWeight="700">
          가슴단면 {chest ? chest.value : '-'}
        </text>
        <text x="120" y="112" textAnchor="middle" fontSize="9" fill="#52525b">
          {chest ? chest.short : ''}
        </text>
        <text x="16" y="132" fontSize="9" fill="#52525b" fontWeight="600">
          소매 {sleeve ? sleeve.value : '-'}
        </text>
        <line x1="184" y1="32" x2="184" y2="184" stroke="#18181b" strokeWidth="1.5" />
        <line x1="179" y1="32" x2="189" y2="32" stroke="#18181b" strokeWidth="1.4" />
        <line x1="179" y1="184" x2="189" y2="184" stroke="#18181b" strokeWidth="1.4" />
        <text x="191" y="142" fontSize="9.5" fill="#18181b" fontWeight="700">총장</text>
        <text x="191" y="156" fontSize="9.5" fill="#52525b">{length ? length.value : '-'}</text>
        <text x="191" y="170" fontSize="8.5" fill="#18181b">{length ? length.short : ''}</text>
      </svg>
      <small>내 체형 기준 위치 · <b>{row.size}</b> ({row.fit_label})</small>
    </div>
  );
}

function FitResultCard({
  msgId,
  result,
  bodyFit,
  onUpdateBodyFit,
  speakingId,
  onSpeak,
  onStopSpeaking,
}: {
  msgId: string;
  result: FitAnalysisResult;
  bodyFit: BodyFitProfile;
  onUpdateBodyFit: (next: BodyFitProfile) => void;
  speakingId: string | null;
  onSpeak: (text: string, id: string) => void;
  onStopSpeaking: () => void;
}) {
  const [activeSize, setActiveSize] = useState(
    result.recommended_size || result.evaluated_rows?.[0]?.size || '',
  );
  const [prevSize, setPrevSize] = useState<string>('');
  const [viewTab, setViewTab] = useState<'2d' | '3d'>('2d');
  const selectedRow = result.evaluated_rows?.find(r => r.size === activeSize) || result.evaluated_rows?.[0] || null;
  const previousRow = prevSize && prevSize !== selectedRow?.size
    ? (result.evaluated_rows?.find(r => r.size === prevSize) || null)
    : null;
  const speakKey = `fit-${msgId}`;

  function selectSizeTab(nextSize: string) {
    if (nextSize === activeSize) return;
    setPrevSize(activeSize);
    setActiveSize(nextSize);
  }

  return (
    <div className="fit-result-wrap">
      <div className="fit-verdict-banner">
        <div className="fit-verdict-main">
          <div className="fit-verdict-badges">
            {result.recommended_size && <span className="fit-rec-badge">{result.recommended_size} 추천</span>}
            <span className="fit-meta-badge">{result.category}</span>
            {result.product_name && <span className="fit-meta-badge">{result.product_name}</span>}
          </div>
          <p className="fit-verdict-text">{result.verdict}</p>
          <div className="fit-baseline-chips">
            <span>추정 어깨 {result.body_baseline.est_shoulder_cm}cm</span>
            <span>추정 가슴단면 {result.body_baseline.est_chest_half_cm}cm</span>
            <span>추정 허리 약 {result.body_baseline.est_waist_inch}인치({result.body_baseline.est_waist_half_cm}cm)</span>
          </div>
        </div>
        <button
          type="button"
          className="chat-speak-btn fit-speak-btn"
          onClick={() => speakingId === speakKey ? onStopSpeaking() : onSpeak(result.verdict, speakKey)}
        >
          {speakingId === speakKey ? <><VolumeX size={13} /> 정지</> : <><Volume2 size={13} /> 듣기</>}
        </button>
      </div>

      {result.evaluated_rows.length > 0 && selectedRow && (
        <div className="fit-translation-block">
          <div className="fit-tabs-toolbar">
            <div className="fit-size-tabs">
              {result.evaluated_rows.map(row => (
                <button
                  type="button"
                  key={row.size}
                  className={`fit-size-tab ${selectedRow.size === row.size ? 'active' : ''}`}
                  onClick={() => selectSizeTab(row.size)}
                >
                  <strong>{row.size}</strong>
                  <span>{row.fit_label}</span>
                  {row.recommended && <em>추천</em>}
                </button>
              ))}
            </div>
            <div className="fit-view-toggle" role="tablist" aria-label="도식 및 3D 마네킹 전환">
              <button type="button" role="tab" aria-selected={viewTab === '2d'} className={viewTab === '2d' ? 'active' : ''} onClick={() => setViewTab('2d')}>
                2D 도식
              </button>
              <button type="button" role="tab" aria-selected={viewTab === '3d'} className={viewTab === '3d' ? 'active' : ''} onClick={() => setViewTab('3d')}>
                3D 기장 비교
              </button>
            </div>
          </div>
          <div className={`fit-translation-grid ${viewTab === '3d' ? 'mode-3d' : ''}`}>
            {viewTab === '2d' ? (
              <GarmentFitSvg category={result.category} row={selectedRow} />
            ) : (
              <FitMannequin3D
                bodyFit={bodyFit}
                onUpdateBodyFit={onUpdateBodyFit}
                category={result.category}
                productName={result.product_name}
                material={result.material_care?.material || ''}
                currentRow={selectedRow}
                previousRow={previousRow}
              />
            )}
            <div className="fit-notes-list">
              <div className="fit-notes-head">
                <strong>{selectedRow.size} 사이즈 내 몸 기준 체감 번역</strong>
                <span className="pill">{selectedRow.fit_label}</span>
              </div>
              {selectedRow.notes.map(n => (
                <div key={n.key} className={`fit-note-row zone-${n.zone}`}>
                  <div className="fit-note-metric">
                    <b>{n.metric}</b>
                    <span>{n.value}</span>
                  </div>
                  <p>{n.feel}</p>
                </div>
              ))}
              {result.body_baseline.reference_garment && (
                <div className="fit-ref-tip"><Info size={13} /> 기준 옷: <b>{result.body_baseline.reference_garment}</b> 대비 여유감을 함께 참고해 보세요.</div>
              )}
            </div>
          </div>
        </div>
      )}

      {(result.material_care?.available || result.wardrobe_report?.available) && (
        <div className="fit-info-two-col">
          {result.material_care?.available && (
            <article className="fit-info-card">
              <div className="fit-info-head">
                <strong>소재 · 관리 난이도 체크</strong>
                <span className={`care-difficulty-badge tone-${result.material_care.care_tone || 'easy'}`}>
                  {result.material_care.care_level}
                </span>
              </div>
              <p className="fit-material-line"><b>혼용률</b> {result.material_care.material}</p>
              {result.material_care.season_hint && <p className="fit-material-line"><b>활용 계절</b> {result.material_care.season_hint}</p>}
              {(result.material_care.tags?.length || 0) > 0 && (
                <div className="fit-tag-row">{result.material_care.tags!.map(t => <span key={t}>{t}</span>)}</div>
              )}
              {result.material_care.care_notice && <small className="fit-care-sub">{result.material_care.care_notice}</small>}
              {(result.product_detail?.options?.length || 0) > 0 && (
                <div className="fit-stock-row">
                  {result.product_detail!.options!.slice(0, 8).map((o, i) => (
                    <span key={i} className={o.in_stock ? 'in-stock' : 'sold-out'}>{o.name}{o.in_stock ? '' : ' 품절'}</span>
                  ))}
                </div>
              )}
            </article>
          )}

          {result.wardrobe_report?.available && (
            <article className="fit-info-card">
              <div className="fit-info-head">
                <strong>내 옷장 기준 "사도 될까?" 리포트</strong>
                <span className={`wardrobe-dup-badge status-${result.wardrobe_report.duplicate_status || 'good'}`}>
                  {result.wardrobe_report.duplicate_status === 'warning'
                    ? '중복 주의'
                    : result.wardrobe_report.duplicate_status === 'gap'
                      ? '옷장 빈틈 보완'
                      : '조합 추천'}
                </span>
              </div>
              <p className="fit-wardrobe-line">
                {result.wardrobe_report.duplicate_status === 'warning' ? <AlertTriangle size={14} /> : <CheckCircle2 size={14} />}
                <span>{result.wardrobe_report.duplicate_message}</span>
              </p>
              <p className="fit-wardrobe-line">
                <Shirt size={14} />
                <span>{result.wardrobe_report.versatility_message}</span>
              </p>
            </article>
          )}
        </div>
      )}

      {result.live_reviews?.available && (
        <div className="fit-reviews-block">
          <div className="fit-reviews-head">
            <div>
              <span className="fit-scope-pill"><Users size={12} /> {result.live_reviews.source || '실구매 체형 후기'}</span>
              <h3>{result.live_reviews.product_title}</h3>
              <small>
                리뷰 {result.live_reviews.total_review_count?.toLocaleString() || result.live_reviews.sampled_count}건 중
                내 체형({result.body_baseline.height_cm}cm · {result.body_baseline.weight_kg}kg)과 가까운 후기 우선 정렬
              </small>
            </div>
            {result.live_reviews.product_url && (
              <a className="btn secondary small" href={result.live_reviews.product_url} target="_blank" rel="noreferrer">
                상품 보기 <ArrowUpRight size={13} />
              </a>
            )}
          </div>

          {result.live_reviews.size_survey && result.live_reviews.size_survey.survey_n > 0 && (
            <div className="fit-survey-bar-wrap">
              <div className="fit-survey-labels">
                <span>작아요 <b>{result.live_reviews.size_survey.small_pct}%</b></span>
                <span>정사이즈 <b>{result.live_reviews.size_survey.true_pct}%</b></span>
                <span>커요 <b>{result.live_reviews.size_survey.large_pct}%</b></span>
              </div>
              <div className="fit-survey-bar">
                <i className="seg-small" style={{ width: `${result.live_reviews.size_survey.small_pct}%` }} />
                <i className="seg-true" style={{ width: `${result.live_reviews.size_survey.true_pct}%` }} />
                <i className="seg-large" style={{ width: `${result.live_reviews.size_survey.large_pct}%` }} />
              </div>
            </div>
          )}

          {(result.live_reviews.size_body_guide?.length || 0) > 0 && (
            <div className="fit-size-body-chips">
              {result.live_reviews.size_body_guide!.map(g => (
                <span key={g.size}>
                  <b>{g.size}</b> 구매자 평균 {g.avg_height_cm}cm · {g.avg_weight_kg}kg ({g.count}명)
                </span>
              ))}
            </div>
          )}

          <div className="fit-review-cards">
            {(result.live_reviews.similar_reviews || []).map((rv, idx) => (
              <article key={idx} className={`fit-review-card ${rv.is_similar_body ? 'similar' : ''}`}>
                <div className="fit-review-meta">
                  <span className="fit-review-body">
                    {rv.height_cm ? `${rv.height_cm}cm` : '키 미표기'}{rv.weight_kg ? ` · ${rv.weight_kg}kg` : ''}
                  </span>
                  <span className="fit-review-opt">{rv.purchased_size}</span>
                  <span className="fit-review-feel">{rv.size_feel}</span>
                  {rv.is_similar_body && <em className="fit-similar-tag">유사 체형</em>}
                </div>
                <p>{rv.contents}</p>
              </article>
            ))}
          </div>
        </div>
      )}

      {(result.pasted_reviews?.length || 0) > 0 && (
        <div className="fit-reviews-block">
          <div className="fit-reviews-head">
            <div>
              <span className="fit-scope-pill"><Users size={12} /> 붙여넣은 리뷰 요약</span>
              <h3>내 체형 기준 유사도순 정렬</h3>
            </div>
          </div>
          <div className="fit-review-cards">
            {result.pasted_reviews!.map((rv, idx) => (
              <article key={idx} className={`fit-review-card ${rv.is_similar_body ? 'similar' : ''}`}>
                <div className="fit-review-meta">
                  <span className="fit-review-body">{rv.height_cm ? `${rv.height_cm}cm` : '체형 미표기'}{rv.weight_kg ? ` · ${rv.weight_kg}kg` : ''}</span>
                  <span className="fit-review-feel">{rv.size_feel}</span>
                  {rv.is_similar_body && <em className="fit-similar-tag">유사 체형</em>}
                </div>
                <p>{rv.contents}</p>
              </article>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export function FitAnalyzerPanel({
  bodyFit,
  onUpdateBodyFit,
  wardrobe,
  pendingTrigger,
  speakingId,
  onSpeak,
  onStopSpeaking,
  notify,
}: {
  bodyFit: BodyFitProfile;
  onUpdateBodyFit: (next: BodyFitProfile) => void;
  wardrobe: Garment[];
  pendingTrigger: FitTriggerTarget | null;
  speakingId: string | null;
  onSpeak: (text: string, id: string) => void;
  onStopSpeaking: () => void;
  notify: (msg: string) => void;
}) {
  const panelRef = useRef<HTMLElement>(null);
  const feedEndRef = useRef<HTMLDivElement>(null);
  const imgInputRef = useRef<HTMLInputElement>(null);
  const chatInputRef = useRef<HTMLTextAreaElement>(null);

  const [showBodyEditor, setShowBodyEditor] = useState(false);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [chatLog, setChatLog] = useState<FitChatMessage[]>([
    {
      id: 'fit-welcome',
      role: 'assistant',
      text: '쇼핑몰 실측표 캡처를 아래 채팅바에 Ctrl+V로 붙여넣거나, 실측 텍스트·상품명을 보내주세요. 내 체형 기준으로 딱 맞는 사이즈와 유사 체형 후기를 바로 정리해 드릴게요.',
    },
  ]);

  async function sendFitMessage(opts: {
    text?: string;
    image?: string;
    item_no?: number;
    category?: string;
    userLabel?: string;
  }) {
    const rawText = (opts.text || '').trim();
    const img = opts.image || '';
    const ino = opts.item_no || 0;
    if (!rawText && !img && !ino) return;

    const classified = classifyChatInput(rawText);
    const userMsgId = `u-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    const botMsgId = `a-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;

    setChatLog(prev => [
      ...prev,
      {
        id: userMsgId,
        role: 'user',
        text: opts.userLabel || rawText || (img ? '실측표 캡처 분석해 줘' : ''),
        image: img || undefined,
      },
      {
        id: botMsgId,
        role: 'assistant',
        loading: true,
        text: img ? '실측표 이미지를 읽고 내 체형 기준으로 분석하고 있어요…' : '내 체형 기준 핏과 유사 체형 후기를 정리하고 있어요…',
      },
    ]);
    setBusy(true);

    try {
      const r = await fetch('/api/fit/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          body_profile: {
            height_cm: bodyFit.heightCm,
            weight_kg: bodyFit.weightKg,
            gender: bodyFit.gender,
            shoulder_type: bodyFit.shoulderType,
            lower_body: bodyFit.lowerBody,
            fit_pref: bodyFit.fitPref,
            reference_garment: bodyFit.referenceGarment || '',
          },
          size_chart_text: classified.size_chart_text,
          size_chart_image: img,
          pasted_reviews_text: classified.pasted_reviews_text,
          product_query: classified.product_query || (ino ? rawText : ''),
          item_no: ino,
          category: opts.category || '자동',
          wardrobe: wardrobe.filter(g => g.owned).map(g => ({
            id: g.id,
            name: g.name,
            category: g.category,
            colors: g.colors,
            owned: g.owned,
          })),
        }),
      });
      if (!r.ok) {
        const err = await r.json().catch(() => ({}));
        throw new Error(err.detail || '실측·체형 분석에 실패했어요.');
      }
      const data: FitAnalysisResult = await r.json();
      setChatLog(prev => prev.map(m => m.id === botMsgId ? { id: botMsgId, role: 'assistant', result: data } : m));
    } catch (e) {
      const msg = e instanceof Error ? e.message : '분석 중 오류가 발생했어요.';
      setChatLog(prev => prev.map(m => m.id === botMsgId ? { id: botMsgId, role: 'assistant', text: msg } : m));
      notify(msg);
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    if (chatLog.length > 1) {
      feedEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [chatLog]);

  // Triggered when user clicks [실측·체형 후기] on any Top 5 shopping card
  useEffect(() => {
    if (!pendingTrigger) return;
    panelRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    sendFitMessage({
      text: pendingTrigger.product_query,
      item_no: pendingTrigger.item_no || 0,
      category: pendingTrigger.category || '자동',
      userLabel: `"${pendingTrigger.product_query}" 실측·체형 후기 알려줘`,
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingTrigger?.id]);

  async function handleImageFileImmediate(file?: File) {
    if (!file || busy) return;
    try {
      const dataUrl = await imageData(file);
      const caption = input.trim();
      setInput('');
      await sendFitMessage({ text: caption, image: dataUrl });
    } catch (e) {
      notify(e instanceof Error ? e.message : '이미지를 읽지 못했어요.');
    }
  }

  function handlePaste(e: React.ClipboardEvent) {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const it of Array.from(items)) {
      if (it.type.startsWith('image/')) {
        const file = it.getAsFile();
        if (file) {
          e.preventDefault();
          handleImageFileImmediate(file);
          return;
        }
      }
    }
  }

  function handleSubmit() {
    if (busy || !input.trim()) return;
    const text = input;
    setInput('');
    sendFitMessage({ text });
  }

  return (
    <section
      ref={panelRef}
      className={`card fit-chat-panel ${dragOver ? 'drag-over' : ''}`}
      onPaste={handlePaste}
      onDragOver={e => { e.preventDefault(); setDragOver(true); }}
      onDragLeave={() => setDragOver(false)}
      onDrop={e => {
        e.preventDefault();
        setDragOver(false);
        const f = e.dataTransfer.files?.[0];
        if (f && f.type.startsWith('image/')) handleImageFileImmediate(f);
      }}
    >
      <div className="fit-chat-header">
        <div>
          <span className="eyebrow">SIZE &amp; FIT ASSISTANT</span>
          <h2>실측표 번역 · 유사 체형 후기 상담</h2>
        </div>
        <button
          type="button"
          className={`fit-body-pill ${showBodyEditor ? 'active' : ''}`}
          onClick={() => setShowBodyEditor(v => !v)}
        >
          <SlidersHorizontal size={13} />
          <span>{bodyFit.heightCm}cm · {bodyFit.weightKg}kg · {GENDER_LABEL[bodyFit.gender]} · {FIT_PREF_LABEL[bodyFit.fitPref]}</span>
          <em>{showBodyEditor ? '닫기' : '체형 수정'}</em>
        </button>
      </div>

      {showBodyEditor && (
        <div className="body-profile-bar">
          <div className="body-profile-head">
            <strong>내 체형 기준 (1회 입력 · 줄자 불필요)</strong>
            <small>바꾸면 다음 상담부터 바로 반영돼요</small>
          </div>
          <div className="body-profile-grid">
            <label>키 (cm)
              <input
                type="number"
                min={140}
                max={205}
                value={bodyFit.heightCm}
                onChange={e => onUpdateBodyFit({ ...bodyFit, heightCm: Number(e.target.value) || 174 })}
              />
            </label>
            <label>몸무게 (kg)
              <input
                type="number"
                min={35}
                max={145}
                value={bodyFit.weightKg}
                onChange={e => onUpdateBodyFit({ ...bodyFit, weightKg: Number(e.target.value) || 68 })}
              />
            </label>
            <label>성별 기준
              <select value={bodyFit.gender} onChange={e => onUpdateBodyFit({ ...bodyFit, gender: e.target.value as BodyFitProfile['gender'] })}>
                <option value="male">남성</option>
                <option value="female">여성</option>
                <option value="unisex">공용</option>
              </select>
            </label>
            <label>어깨 체형
              <select value={bodyFit.shoulderType} onChange={e => onUpdateBodyFit({ ...bodyFit, shoulderType: e.target.value as BodyFitProfile['shoulderType'] })}>
                <option value="narrow">좁은 편</option>
                <option value="normal">보통</option>
                <option value="broad">넓은 편</option>
              </select>
            </label>
            <label>하체 체형
              <select value={bodyFit.lowerBody} onChange={e => onUpdateBodyFit({ ...bodyFit, lowerBody: e.target.value as BodyFitProfile['lowerBody'] })}>
                <option value="slim">슬림</option>
                <option value="normal">보통</option>
                <option value="athletic">허벅지 탄탄</option>
              </select>
            </label>
            <label>선호 핏
              <select value={bodyFit.fitPref} onChange={e => onUpdateBodyFit({ ...bodyFit, fitPref: e.target.value as BodyFitProfile['fitPref'] })}>
                <option value="fitted">딱 맞는 정핏</option>
                <option value="regular">단정한 스탠다드</option>
                <option value="semi_over">세미오버핏</option>
                <option value="oversized">넉넉한 오버핏</option>
              </select>
            </label>
            <label className="body-ref-input">인생핏 기준 옷 (선택)
              <input
                placeholder="예: 유니클로 오버핏 티 L"
                value={bodyFit.referenceGarment || ''}
                onChange={e => onUpdateBodyFit({ ...bodyFit, referenceGarment: e.target.value })}
              />
            </label>
          </div>
        </div>
      )}

      {/* Chat Message Feed */}
      <div className="fit-chat-feed">
        {chatLog.map(msg => (
          <div key={msg.id} className={`fit-chat-row ${msg.role}`}>
            {msg.role === 'user' ? (
              <div className="fit-chat-bubble user">
                {msg.image && <img className="fit-chat-thumb" src={msg.image} alt="첨부한 실측표 캡처" />}
                {msg.text && <p className="fit-chat-text">{msg.text}</p>}
              </div>
            ) : msg.loading ? (
              <div className="fit-chat-bubble assistant loading">
                <Loader2 size={15} className="spin" />
                <span>{msg.text}</span>
              </div>
            ) : msg.result ? (
              <div className="fit-chat-bubble assistant rich">
                <FitResultCard
                  msgId={msg.id}
                  result={msg.result}
                  bodyFit={bodyFit}
                  onUpdateBodyFit={onUpdateBodyFit}
                  speakingId={speakingId}
                  onSpeak={onSpeak}
                  onStopSpeaking={onStopSpeaking}
                />
              </div>
            ) : (
              <div className="fit-chat-bubble assistant">
                <div className="fit-chat-ai-head"><Sparkles size={13} /> <span>사이즈·핏 어시스턴트</span></div>
                <p className="fit-chat-text">{msg.text}</p>
                {msg.id === 'fit-welcome' && (
                  <div className="fit-sample-row">
                    <button type="button" className="fit-sample-chip" disabled={busy} onClick={() => sendFitMessage({ text: SAMPLE_TOP_CHART, category: '상의' })}>상의 실측표 예시로 체험</button>
                    <button type="button" className="fit-sample-chip" disabled={busy} onClick={() => sendFitMessage({ text: SAMPLE_BOTTOM_CHART, category: '하의' })}>와이드 슬랙스 예시로 체험</button>
                  </div>
                )}
              </div>
            )}
          </div>
        ))}
        <div ref={feedEndRef} />
      </div>

      {/* Bottom Chat Composer Bar — click & Ctrl+V screenshot uploads & analyzes immediately */}
      <div className="fit-chat-composer" onClick={() => chatInputRef.current?.focus()}>
        <input
          ref={imgInputRef}
          type="file"
          accept="image/*"
          hidden
          onChange={e => { handleImageFileImmediate(e.target.files?.[0]); e.target.value = ''; }}
        />
        <button
          type="button"
          className="fit-attach-btn"
          title="실측표 캡처 이미지 올리기 (채팅바에서 Ctrl+V로 바로 붙여넣기 가능)"
          aria-label="실측표 캡처 이미지 올리기"
          disabled={busy}
          onClick={e => { e.stopPropagation(); imgInputRef.current?.click(); }}
        >
          <ImagePlus size={19} />
        </button>
        <textarea
          ref={chatInputRef}
          rows={1}
          className="fit-composer-input"
          aria-label="실측표 사진 붙여넣기 또는 실측·상품명 입력"
          placeholder="여기를 눌러 실측표 캡처를 Ctrl+V로 바로 붙여넣거나, 실측 텍스트·상품명을 입력하세요…"
          value={input}
          disabled={busy}
          onChange={e => setInput(e.target.value)}
          onPaste={handlePaste}
          onKeyDown={e => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              handleSubmit();
            }
          }}
        />
        {input && !busy && (
          <button
            type="button"
            className="fit-clear-btn"
            aria-label="입력 지우기"
            onClick={e => { e.stopPropagation(); setInput(''); }}
          >
            <X size={15} />
          </button>
        )}
        <button
          type="button"
          className="fit-send-btn"
          aria-label="분석 요청 보내기"
          disabled={busy || !input.trim()}
          onClick={e => { e.stopPropagation(); handleSubmit(); }}
        >
          {busy ? <Loader2 size={16} className="spin" /> : <Send size={16} />}
        </button>
      </div>
    </section>
  );
}
