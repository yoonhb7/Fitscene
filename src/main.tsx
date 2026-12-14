import React, { useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  ArrowUpRight, Plus, Check, X, Search, Heart,
  CalendarDays, Camera, CloudRain, Sun, Sparkles, ShoppingBag, Shirt,
  ChevronRight, ChevronLeft, RotateCcw, Upload, CheckCheck, Info, Trash2,
  Menu, Loader2, Download, CircleHelp, CheckCircle2, Droplets,
  WandSparkles, Bookmark, Send, Undo2, ArrowLeftRight, Mic, MicOff, Volume2,
  VolumeX, Square, WashingMachine, AlertTriangle, Ruler, ImagePlus, SlidersHorizontal,
  UserRound, ChevronDown, ChevronUp, ReceiptText, Tag,
} from 'lucide-react';
import { LiveVoiceSession, sanitizeKoreanText, type LiveVoiceStatus, type ShoppingDeal } from './liveVoice';
import { FitAnalyzerPanel, DEFAULT_BODY_FIT, type FitTriggerTarget } from './FitAnalyzerPanel';
import { OutfitMannequin3D } from './OutfitMannequin3D';
import { GarmentScanModal, type ScanModalTab } from './GarmentScanModal';
import { getSavedColabGpuUrl, setSavedColabGpuUrl } from './fit3dMath';
import {
  type State, type Garment, type Category, type FitStyle, type GarmentSizeEntry, type Plan, type PreferenceAdjustment,
  type FittingAction, type FittingChange, type BodyFitProfile, type WardrobeNeed, CATEGORIES, COLORS, PATTERNS, CARE,
  day, uid, initialState, readState, writeState, recommend, applyFittingActions,
  learn, applyPreferenceAdjustments, conflicts, reserve, imageData, analyzeColor,
  markWornToday, toggleLaundryBasket, completeLaundryBatch, formatLastWorn, createVoiceGarment,
  analyzeWardrobeNeeds,
} from './core';
import './style.css';

type Page = 'closet' | 'shop';
type VoiceGender = 'male' | 'female';

interface LiveWeather {
  city: string;
  temperature: number;
  feels_like: number;
  condition: string;
  rainy: boolean;
  rain_prob: number;
  min_temp: number;
  max_temp: number;
}
interface FittingMessage {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  changes?: FittingChange[];
  weather?: LiveWeather | null;
  deals?: ShoppingDeal[];
  followups?: string[];
}
type StyleTop5Item = ShoppingDeal;
interface StyleSearchResult {
  engine?: string; model?: string; llm_available?: boolean; llm_url?: string;
  style_summary: string; top5: StyleTop5Item[]; inference_ms: number; live_deals_count?: number;
  is_visual?: boolean;
  scanned?: {
    item_title: string; brand: string; product_code: string; category: string;
    colors: string[]; hex: string; pattern: string; details: string; crop_preview: string;
  };
}
interface FeedbackAnalysis {
  sentiment: 'positive' | 'negative' | 'mixed';
  summary: string;
  adjustments: PreferenceAdjustment[];
  engine?: string;
  inference_ms?: number;
}
interface LaundryGroup {
  title: string; course: string; detergent: string; warning: string; item_names: string[];
}
interface LaundryItemGuide {
  id: string; name: string; material: string; course: string; temp: string;
  detergent: string; drying: string; tip: string;
}
interface LaundryGuideResult {
  summary: string;
  can_wash_together: boolean;
  groups: LaundryGroup[];
  item_guides: LaundryItemGuide[];
  engine?: string;
  inference_ms?: number;
}

const NAV: [Page, string, React.ElementType][] = [
  ['closet', '나의 옷장', Shirt],
  ['shop', '쇼핑 · 추천', ShoppingBag],
];
const CLOSET_TABS: { key: '전체' | '상의' | '하의' | '아우터' | '신발'; match: (g: Garment) => boolean }[] = [
  { key: '전체', match: () => true },
  { key: '상의', match: g => g.category === '긴팔' || g.category === '반팔' },
  { key: '하의', match: g => g.category === '긴바지' || g.category === '반바지' || g.category === '치마' },
  { key: '아우터', match: g => g.category === '아우터' },
  { key: '신발', match: g => g.category === '신발' },
];
const MALLS = ['나이키', '아디다스', '뉴발란스', '무신사', '29CM', 'W컨셉', '유니클로', '자라', 'COS', '스투시', '노스페이스', '폴로', '칼하트'];
const STYLE_PRESETS = ['나이키 블랙 바람막이', '아디다스 삼바 스니커즈', '무신사 시크 블랙 코트', '29CM 베이지 니트'];
const FEEDBACK_PRESETS = ['오늘 산책할 때 편하고 깔끔해서 마음에 들었어요', '이 조합 입고 나갔더니 생각보다 추웠어요', '체크보다 무지가 더 깔끔해서 좋아요'];
const VOICE_PRESETS = [
  '나이키 블랙 바람막이 최저가 링크 찾아줘',
  '어제 입은 거 빼고 오늘 비 오니까 어두운 바지에 아우터 걸쳐줘',
  '지금 빨래통 옷 같이 빨아도 돼?',
  '오늘 서울 날씨 어때? 이 옷 입고 나가도 될까?',
];
const PURPOSES = ['카페·일상', '데이트·약속', '면접·업무', '스포츠·산책', '여행·나들이'];
const SLOTS: { key: '상의' | '하의' | '신발' | '아우터'; match: (g: Garment) => boolean }[] = [
  { key: '상의', match: g => g.category === '긴팔' || g.category === '반팔' },
  { key: '하의', match: g => g.category === '긴바지' || g.category === '반바지' || g.category === '치마' },
  { key: '신발', match: g => g.category === '신발' },
  { key: '아우터', match: g => g.category === '아우터' },
];
const dateLabel = (s: string) => new Date(s + 'T12:00:00').toLocaleDateString('ko-KR', { month: 'long', day: 'numeric', weekday: 'short' });

function Product({ item, className = '', onClick }: { item: Garment; className?: string; onClick?: () => void }) {
  const style: React.CSSProperties = item.sprite !== undefined
    ? { backgroundImage: 'url(/assets/products.png)', backgroundSize: '400% 300%', backgroundPosition: `${(item.sprite % 4) * 100 / 3}% ${Math.floor(item.sprite / 4) * 50}%` }
    : item.image
      ? { backgroundImage: `url(${item.image})`, backgroundSize: 'contain', backgroundPosition: 'center' }
      : {};
  return (
    <div
      className={`product-image ${className}`}
      style={style}
      role={onClick ? 'button' : undefined}
      tabIndex={onClick ? 0 : undefined}
      onClick={onClick}
      onKeyDown={e => { if (e.key === 'Enter') onClick?.(); }}
      aria-label={item.name}
    >
      {!item.image && item.sprite === undefined && <Shirt size={48} style={{ color: item.hex }} />}
    </div>
  );
}

function App() {
  const [state, setState] = useState<State>(initialState);
  const [loaded, setLoaded] = useState(false);
  const [saving, setSaving] = useState(false);
  const [page, setPage] = useState<Page>('closet');
  const [menu, setMenu] = useState(false);
  const [toast, setToast] = useState('');
  const [modal, setModal] = useState<'settings' | 'reserve' | 'capture' | 'body' | 'calendar' | 'taste' | 'laundry' | null>(null);
  const [closetGroup, setClosetGroup] = useState<'전체' | '상의' | '하의' | '아우터' | '신발'>('전체');
  const [voiceExpanded, setVoiceExpanded] = useState(false);
  const [shopTryOn, setShopTryOn] = useState<{ item: Garment; price?: number; normalPrice?: number; mall?: string; url?: string; discountRate?: number } | null>(null);
  const [detail, setDetail] = useState<Garment | null>(null);
  const [detailLaundry, setDetailLaundry] = useState<LaundryItemGuide | null>(null);
  const [detailLaundryBusy, setDetailLaundryBusy] = useState(false);
  const [api, setApi] = useState(false);
  const [yoloReady, setYoloReady] = useState(false);
  const [llmStatus, setLlmStatus] = useState({ ready: false, provider: 'local-rule', model: 'rule-engine' });

  // Today / Voice Outfit state
  const [date, setDate] = useState(day());
  const [purpose, setPurpose] = useState(PURPOSES[0]);
  const [temperature, setTemperature] = useState(18);
  const [rainy, setRainy] = useState(false);
  const [weatherSource, setWeatherSource] = useState('직접 설정');
  const [weatherBusy, setWeatherBusy] = useState(false);
  const [city, setCity] = useState('서울');
  const [fixed, setFixed] = useState('');
  const [usePreferences, setUsePreferences] = useState(true);
  const [outfitIndex, setOutfitIndex] = useState(0);
  const [selectedIds, setSelectedIds] = useState<string[] | null>(null);
  const [outfitVersion, setOutfitVersion] = useState(0);
  const [reservationTitle, setReservationTitle] = useState('카페 약속');
  const [reservationTime, setReservationTime] = useState('14:00');

  // Voice Chat & Live Audio state
  const [chatInput, setChatInput] = useState('');
  const [chatBusy, setChatBusy] = useState(false);
  const [listening, setListening] = useState(false);
  const [voiceReplyOn, setVoiceReplyOn] = useState(true);
  const [speakingId, setSpeakingId] = useState<string | null>(null);
  const [ttsLoadingId, setTtsLoadingId] = useState<string | null>(null);
  const [liveStatus, setLiveStatus] = useState<LiveVoiceStatus>('idle');
  const [liveDetail, setLiveDetail] = useState('');
  const [liveLevel, setLiveLevel] = useState(0);
  const [liveSource, setLiveSource] = useState<'mic' | 'ai'>('mic');
  const [liveMuted, setLiveMuted] = useState(false);
  const [liveUserDraft, setLiveUserDraft] = useState('');
  const [liveAiDraft, setLiveAiDraft] = useState('');
  const [liveDeals, setLiveDeals] = useState<ShoppingDeal[]>([]);
  const [boardBefore, setBoardBefore] = useState<string[] | null>(null);
  const [showingBefore, setShowingBefore] = useState(false);
  const [stageBanner, setStageBanner] = useState('');
  const [messages, setMessages] = useState<FittingMessage[]>([
    {
      id: 'welcome',
      role: 'assistant',
      text: '안녕! 보이스 모드를 켜거나 편하게 말 걸어 줘. 실시간 날씨, 어제 입은 옷, 빨래통 상태까지 챙겨서 오늘 코디를 바로 맞춰 줄게.',
      followups: VOICE_PRESETS.slice(0, 3),
    },
  ]);

  // Wardrobe & Laundry Basket state
  const [search, setSearch] = useState('');
  const [laundryGuide, setLaundryGuide] = useState<LaundryGuideResult | null>(null);
  const [laundryBusy, setLaundryBusy] = useState(false);

  // Shopping / Calendar / Taste / Capture state
  const [stylePrompt, setStylePrompt] = useState('');
  const [styleMall, setStyleMall] = useState('');
  const [styleCat, setStyleCat] = useState('자동');
  const [styleBusy, setStyleBusy] = useState(false);
  const [styleResult, setStyleResult] = useState<StyleSearchResult | null>(null);
  const [visualPreview, setVisualPreview] = useState('');
  const [visualDragOver, setVisualDragOver] = useState(false);
  const [fitTrigger, setFitTrigger] = useState<FitTriggerTarget | null>(null);
  const [monthOffset, setMonthOffset] = useState(0);
  const [feedbackNote, setFeedbackNote] = useState('');
  const [feedbackBusy, setFeedbackBusy] = useState(false);
  const [feedbackLearned, setFeedbackLearned] = useState<{ analysis: FeedbackAnalysis; prevPrefs: Record<string, number>; prevFeedbackId: string } | null>(null);
  const [uploadKind, setUploadKind] = useState<'single' | 'purchase'>('single');
  const [uploadImage, setUploadImage] = useState('');
  const [draft, setDraft] = useState<Garment | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [cameraOn, setCameraOn] = useState(false);
  const [detectMode, setDetectMode] = useState('');
  const [colabGpuUrl, setColabGpuUrl] = useState(() => getSavedColabGpuUrl());
  const [gpuTesting, setGpuTesting] = useState(false);
  const [gpuTestStatus, setGpuTestStatus] = useState<{ connected: boolean; configured: boolean; message: string; gpu_name?: string } | null>(null);
  const [tryOnMode, setTryOnMode] = useState<'3d' | 'photo'>('3d');
  const [vtonBusy, setVtonBusy] = useState(false);
  const [vtonResultImg, setVtonResultImg] = useState('');
  const [vtonError, setVtonError] = useState('');
  const [avatarSnapshot, setAvatarSnapshot] = useState('');
  const shopAvatarCaptureRef = useRef<(() => string | null) | null>(null);
  const avatar2dFileRef = useRef<HTMLInputElement>(null);
  const [scanModal, setScanModal] = useState<{ tab: ScanModalTab; targetId?: string } | null>(null);
  const [tryOnSizeOpen, setTryOnSizeOpen] = useState(false);
  const [tryOnSizeText, setTryOnSizeText] = useState('');
  const [tryOnSizeBusy, setTryOnSizeBusy] = useState(false);
  const tryOnSizeFileRef = useRef<HTMLInputElement>(null);

  // Refs
  const video = useRef<HTMLVideoElement>(null);
  const stream = useRef<MediaStream | null>(null);
  const captureFile = useRef<HTMLInputElement>(null);
  const visualFile = useRef<HTMLInputElement>(null);
  const importFile = useRef<HTMLInputElement>(null);
  const firstPersist = useRef(true);
  const toastTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const bannerTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const chatEndRef = useRef<HTMLDivElement>(null);
  const recognitionRef = useRef<{ stop: () => void } | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const audioUrlRef = useRef<string | null>(null);
  const ttsSeqRef = useRef(0);
  const liveSessionRef = useRef<LiveVoiceSession | null>(null);
  const liveUserRef = useRef('');
  const liveAiRef = useRef('');
  const liveChangesRef = useRef<FittingChange[]>([]);
  const liveWeatherRef = useRef<LiveWeather | null>(null);
  const liveDealsRef = useRef<ShoppingDeal[]>([]);
  const stateRef = useRef(state);
  stateRef.current = state;
  const currentIdsRef = useRef<string[]>([]);

  const voiceGender: VoiceGender = state.profile.voiceGender === 'female' ? 'female' : 'male';
  const voiceGenderRef = useRef<VoiceGender>(voiceGender);
  voiceGenderRef.current = voiceGender;

  const notify = (message: string) => {
    setToast(message);
    if (toastTimer.current) clearTimeout(toastTimer.current);
    toastTimer.current = setTimeout(() => setToast(''), 4200);
  };
  const flashStage = (message: string) => {
    setStageBanner(message);
    if (bannerTimer.current) clearTimeout(bannerTimer.current);
    bannerTimer.current = setTimeout(() => setStageBanner(''), 4800);
  };
  const go = (p: Page) => {
    setPage(p);
    setMenu(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  function setVoiceGender(next: VoiceGender) {
    stopSpeaking();
    setState(s => ({ ...s, profile: { ...s.profile, voiceGender: next } }));
    if (liveSessionRef.current) {
      liveSessionRef.current.stop();
      liveSessionRef.current = null;
      setLiveStatus('idle');
      notify(`${next === 'female' ? '여성 목소리' : '남성 목소리'}로 변경했어요. 보이스 모드를 다시 켜면 바로 적용돼요.`);
    } else {
      notify(`${next === 'female' ? '여성 목소리' : '남성 목소리'}로 설정했어요.`);
    }
  }

  function stopSpeaking() {
    ttsSeqRef.current++;
    if (audioRef.current) { audioRef.current.pause(); audioRef.current = null; }
    if (audioUrlRef.current) { URL.revokeObjectURL(audioUrlRef.current); audioUrlRef.current = null; }
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) window.speechSynthesis.cancel();
    setSpeakingId(null);
    setTtsLoadingId(null);
  }

  async function speakKorean(text: string, id = 'active') {
    const clean = text.replace(/[*#_`]/g, '').trim();
    if (!clean) return;
    stopSpeaking();
    const seq = ++ttsSeqRef.current;
    const activeGender = voiceGenderRef.current;
    setTtsLoadingId(id);
    try {
      const r = await fetch('/api/tts', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: clean, gender: activeGender }),
        signal: AbortSignal.timeout(26000),
      });
      if (!r.ok) throw new Error('tts failed');
      const blob = await r.blob();
      if (seq !== ttsSeqRef.current) return;
      const url = URL.createObjectURL(blob);
      audioUrlRef.current = url;
      const audio = new Audio(url);
      audio.playbackRate = 1.08;
      if ('preservesPitch' in audio) (audio as HTMLAudioElement & { preservesPitch: boolean }).preservesPitch = true;
      audioRef.current = audio;
      setTtsLoadingId(null);
      setSpeakingId(id);
      audio.onended = () => {
        if (seq === ttsSeqRef.current) {
          setSpeakingId(null);
          if (audioUrlRef.current) { URL.revokeObjectURL(audioUrlRef.current); audioUrlRef.current = null; }
        }
      };
      audio.onerror = () => { if (seq === ttsSeqRef.current) { setSpeakingId(null); setTtsLoadingId(null); } };
      await audio.play();
      return;
    } catch {
      if (seq !== ttsSeqRef.current) return;
      setTtsLoadingId(null);
    }
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    try {
      const utter = new SpeechSynthesisUtterance(clean);
      utter.lang = 'ko-KR';
      utter.rate = 1.08;
      utter.pitch = activeGender === 'female' ? 1.08 : 0.88;
      const voices = window.speechSynthesis.getVoices().filter(v => v.lang.toLowerCase().startsWith('ko'));
      const preferred = activeGender === 'female'
        ? voices.find(v => /sunhi|heami|seohyeon|yuna|female|여성/i.test(v.name))
        : voices.find(v => /injoon|hyunsu|bongjin|minsu|male|남성/i.test(v.name));
      const chosen = preferred || voices[0];
      if (chosen) utter.voice = chosen;
      utter.onstart = () => { if (seq === ttsSeqRef.current) setSpeakingId(id); };
      utter.onend = () => { if (seq === ttsSeqRef.current) setSpeakingId(null); };
      window.speechSynthesis.speak(utter);
    } catch {}
  }

  function toggleVoiceListen() {
    if (listening) { recognitionRef.current?.stop(); setListening(false); return; }
    const SR = (window as unknown as { SpeechRecognition?: new () => any; webkitSpeechRecognition?: new () => any }).SpeechRecognition
      || (window as unknown as { webkitSpeechRecognition?: new () => any }).webkitSpeechRecognition;
    if (!SR) { notify('이 브라우저는 음성 인식을 지원하지 않아요. Chrome 또는 Edge에서 사용해 주세요.'); return; }
    try {
      stopSpeaking();
      const rec = new SR();
      rec.lang = 'ko-KR'; rec.interimResults = true; rec.continuous = false;
      let finalTranscript = '';
      rec.onresult = (ev: any) => {
        let interim = '';
        for (let i = ev.resultIndex; i < ev.results.length; i++) {
          const chunk = ev.results[i][0]?.transcript || '';
          if (ev.results[i].isFinal) finalTranscript += chunk;
          else interim += chunk;
        }
        setChatInput((finalTranscript || interim).trim());
      };
      rec.onerror = () => { setListening(false); notify('마이크 입력을 인식하지 못했어요. 마이크 권한을 확인해 주세요.'); };
      rec.onend = () => {
        setListening(false);
        recognitionRef.current = null;
        const spoken = finalTranscript.trim();
        if (spoken) sendVoiceChat(spoken, true);
      };
      recognitionRef.current = rec;
      setListening(true);
      rec.start();
    } catch { setListening(false); notify('음성 인식을 시작하지 못했어요.'); }
  }

  useEffect(() => {
    if (page === 'closet' && voiceExpanded) chatEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }, [messages, chatBusy, page, voiceExpanded]);
  useEffect(() => {
    if (page !== 'closet' && liveSessionRef.current) { liveSessionRef.current.stop(); liveSessionRef.current = null; }
  }, [page]);
  useEffect(() => () => { recognitionRef.current?.stop(); liveSessionRef.current?.stop(); stopSpeaking(); }, []);
  useEffect(() => {
    let active = true;
    readState().then(s => { if (active) { setState(s); setLoaded(true); } });
    fetch('/api/health', { signal: AbortSignal.timeout(1800) })
      .then(r => r.ok ? r.json() : null)
      .then(r => {
        if (active) {
          setApi(r?.status === 'ok');
          setYoloReady(!!r?.yolo_configured);
          if (r) setLlmStatus({ ready: !!r.llm_configured, provider: r.llm_provider || 'local-rule', model: r.llm_model || 'rule-engine' });
        }
      }).catch(() => {});
    return () => { active = false; stream.current?.getTracks().forEach(t => t.stop()); };
  }, []);
  useEffect(() => {
    if (!loaded) return;
    if (firstPersist.current) { firstPersist.current = false; return; }
    setSaving(true);
    let active = true;
    writeState(state)
      .then(() => { if (active) setSaving(false); })
      .catch(() => { if (active) { setSaving(false); notify('저장 공간이 부족해요. 백업을 내려받고 사진 수를 줄여 주세요.'); } });
    return () => { active = false; };
  }, [state, loaded]);
  useEffect(() => { if (cameraOn && video.current && stream.current) video.current.srcObject = stream.current; }, [cameraOn]);
  useEffect(() => {
    const h = (e: KeyboardEvent) => { if (e.key === 'Escape') { setDetail(null); setModal(null); setMenu(false); stopCamera(); } };
    window.addEventListener('keydown', h);
    return () => window.removeEventListener('keydown', h);
  }, []);

  const context = useMemo(() => ({ date, purpose, temperature, rainy, fixed: fixed || undefined }), [date, purpose, temperature, rainy, fixed]);
  const outfits = useMemo(() => recommend(state, context, { usePreferences }), [state.items, state.plans, state.preferences, context, usePreferences, outfitVersion]);
  const outfit = outfits[Math.min(outfitIndex, Math.max(0, outfits.length - 1))];
  const currentIds = selectedIds || outfit?.ids || [];
  currentIdsRef.current = currentIds;
  const displayIds = showingBefore && boardBefore ? boardBefore : currentIds;
  const clothes = state.items.filter(g => displayIds.includes(g.id));
  const owned = state.items.filter(g => g.owned);
  const available = owned.filter(g => conflicts(g, context, state.plans).length === 0);
  const laundryItems = owned.filter(g => g.status !== '사용 가능');
  const nextPlan = state.plans.find(p => p.date >= day());
  const bodyFit = state.profile.bodyFit || DEFAULT_BODY_FIT;
  const activeClosetTab = CLOSET_TABS.find(t => t.key === closetGroup) || CLOSET_TABS[0];
  const closetVisibleItems = useMemo(() => {
    const q = search.trim().toLowerCase();
    return owned.filter(g =>
      g.status === '사용 가능'
      && activeClosetTab.match(g)
      && (!q || [g.name, g.category, ...g.colors, g.pattern, g.material || ''].join(' ').toLowerCase().includes(q))
    );
  }, [owned, activeClosetTab, search]);
  const wardrobeNeeds = useMemo(
    () => analyzeWardrobeNeeds(owned, { temperature, rainy }),
    [owned, temperature, rainy],
  );
  const shopTryOnOutfit = useMemo(() => {
    if (!shopTryOn) return clothes;
    const slot = SLOTS.find(s => s.match(shopTryOn.item));
    const base = slot ? clothes.filter(g => !slot.match(g)) : clothes;
    return [...base, shopTryOn.item];
  }, [clothes, shopTryOn]);
  const purchaseCandidates = useMemo(() => state.items.filter(g => !g.owned), [state.items]);
  const lastAssistantMsg = useMemo(() => [...messages].reverse().find(m => m.role === 'assistant'), [messages]);

  const toggleLike = (g: Garment) => setState(s => {
    const liked = s.liked.includes(g.id) ? s.liked.filter(id => id !== g.id) : [...s.liked, g.id];
    const next = { ...s, liked };
    return !s.liked.includes(g.id) ? learn(next, [g.id], .4, '좋아요를 누른 의류의 특징을 반영') : next;
  });

  function chooseOutfit(index: number) { setOutfitIndex(index); setSelectedIds(null); setBoardBefore(null); setShowingBefore(false); }
  function refresh() { setSelectedIds(null); setBoardBefore(null); setShowingBefore(false); setOutfitIndex(0); setOutfitVersion(x => x + 1); notify('현재 날씨·착용 기록·빨래통 상태를 반영해 코디를 다시 골랐어요.'); }
  function wearCurrentOutfitToday() {
    if (!currentIds.length) return;
    setState(s => markWornToday(s, currentIds, day(), true));
    notify('오늘 이 코디의 착용 기록과 횟수를 저장했어요!');
  }
  function openReserveModal() {
    if (!currentIds.length) return;
    setSelectedIds([...currentIds]);
    setReservationTitle(purpose === '면접·업무' ? '업무 일정' : purpose === '스포츠·산책' ? '산책 약속' : '카페 약속');
    setModal('reserve');
  }
  function saveReservation() {
    const plan: Plan = { id: uid(), title: reservationTitle.trim() || '외출 일정', date, time: reservationTime, purpose, ids: currentIds };
    const result = reserve(state, plan);
    if (result.error) { notify(result.error); return; }
    setState(learn(result.state, currentIds));
    setModal(null);
    setSelectedIds(null);
    notify('코디를 확정하고 의류를 예약했어요.');
    setModal('calendar');
  }

  async function loadWeather() {
    setWeatherBusy(true);
    try {
      const coordinates: Record<string, number[]> = { '서울': [37.57, 126.98], '부산': [35.18, 129.08], '제주': [33.5, 126.53] };
      const [lat, lon] = coordinates[city];
      const r = await fetch(`https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max&timezone=Asia%2FSeoul&forecast_days=16`, { signal: AbortSignal.timeout(8000) });
      if (!r.ok) throw Error();
      const data = await r.json();
      const i = data.daily.time.indexOf(date);
      if (i < 0) { notify('예보 범위 밖의 날짜예요. 예상 기온을 직접 설정해 주세요.'); return; }
      setTemperature(Math.round((data.daily.temperature_2m_max[i] + data.daily.temperature_2m_min[i]) / 2));
      setRainy(data.daily.precipitation_probability_max[i] >= 50);
      setWeatherSource('실시간 예보');
      setSelectedIds(null);
      notify(`${city}의 ${dateLabel(date)} 예보를 반영했어요.`);
    } catch { notify('날씨를 불러오지 못했어요. 기온을 직접 설정할 수 있어요.'); }
    finally { setWeatherBusy(false); }
  }

  function applyVoiceAndChatActions(rawActions: FittingAction[], beforeIds: string[]): { nextIds: string[]; changes: FittingChange[] } {
    let workingItems = [...stateRef.current.items];
    let itemsMutated = false;
    const wardrobeChanges: FittingChange[] = [];
    const outfitActions: FittingAction[] = [];
    const addedNames: string[] = [];

    for (const act of rawActions) {
      if (act.op === 'add_garment' && act.garment) {
        const newG = createVoiceGarment(act.garment);
        if (!workingItems.some(x => x.id === newG.id)) {
          workingItems = [newG, ...workingItems];
          itemsMutated = true;
          addedNames.push(newG.name);
          wardrobeChanges.push({
            kind: 'wardrobe',
            label: '옷장 추가',
            detail: `${newG.name} (${newG.category} · ${newG.material || newG.colors.join('·')}${newG.image ? ' · 이미지 자동 생성' : ''})`,
            reason: act.reason,
          });
        }
        if (act.equip_now) {
          outfitActions.push({ op: 'equip', garment_id: newG.id, reason: act.reason });
        }
      } else if (act.op === 'set_laundry' && act.garment_id) {
        const target = workingItems.find(x => x.id === act.garment_id);
        if (target) {
          const inLaundry = act.in_laundry !== false;
          workingItems = workingItems.map(g => g.id === target.id
            ? { ...g, status: inLaundry ? '세탁 대기' : '사용 가능', wearCount: inLaundry ? (g.wearCount || 0) : 0, readyAt: undefined }
            : g);
          itemsMutated = true;
          setLaundryGuide(null);
          wardrobeChanges.push({
            kind: 'wardrobe',
            label: inLaundry ? '빨래통 이동' : '세탁 완료',
            detail: target.name,
            reason: act.reason,
          });
        }
      } else if (act.op === 'equip' || act.op === 'remove') {
        outfitActions.push(act);
      }
    }

    if (itemsMutated) {
      const nextState = { ...stateRef.current, items: workingItems };
      stateRef.current = nextState;
      setState(nextState);
      if (addedNames.length) {
        notify(`나의 옷장에 "${addedNames.join(', ')}"을(를) 추가했어요!`);
      }
    }

    const applied = applyFittingActions(beforeIds, workingItems, outfitActions);
    const allChanges = [...wardrobeChanges, ...applied.changes];
    if (applied.changes.length > 0) {
      setBoardBefore(beforeIds);
      setShowingBefore(false);
      setSelectedIds(applied.nextIds);
      currentIdsRef.current = applied.nextIds;
    }
    if (allChanges.length > 0) {
      flashStage(allChanges.map(c => `${c.label}: ${c.detail}`).join(' · '));
    }
    return { nextIds: applied.nextIds, changes: allChanges };
  }

  async function sendVoiceChat(customMessage?: string, fromVoice = false) {
    const text = (customMessage ?? chatInput).trim();
    if (!text || chatBusy) return;
    setChatInput('');
    if (liveSessionRef.current && (liveStatus === 'listening' || liveStatus === 'speaking')) {
      setMessages(prev => [...prev, { id: uid(), role: 'user', text }]);
      liveSessionRef.current.sendText(text);
      return;
    }
    const userMsg: FittingMessage = { id: uid(), role: 'user', text };
    setMessages(prev => [...prev, userMsg]);
    setChatBusy(true);
    const beforeIds = [...currentIds];
    try {
      const r = await fetch('/api/fitting/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: text,
          history: messages.slice(-6).map(m => ({ role: m.role, text: m.text })),
          current_ids: beforeIds,
          wardrobe: available.map(g => ({ id: g.id, name: g.name, category: g.category, colors: g.colors, pattern: g.pattern, warmth: g.warmth, lastWornAt: g.lastWornAt, wearCount: g.wearCount || 0, material: g.material })),
          laundry_items: laundryItems.map(g => ({ id: g.id, name: g.name, category: g.category, colors: g.colors, material: g.material, status: g.status })),
          context: { date, purpose, temperature, rainy, city },
        }),
        signal: AbortSignal.timeout(30000),
      });
      if (!r.ok) throw new Error('응답 오류');
      const data = await r.json();
      const rawActions = (Array.isArray(data.actions) ? data.actions : []) as FittingAction[];
      const applied = applyVoiceAndChatActions(rawActions, beforeIds);
      const replyText = String(data.reply || '요청을 확인했어요.');
      const askedWeather = /날씨|기온|추워|춥|더워|덥|비|눈|우산|바람|밖|서울|부산|제주|인천|대구|대전|광주/.test(text);
      const lw = (askedWeather && data.live_weather) ? (data.live_weather as LiveWeather) : null;
      if (lw) {
        setTemperature(Math.round(lw.temperature));
        setRainy(!!lw.rainy);
        setWeatherSource(`${lw.city} 실시간`);
      }
      const msgId = uid();
      const chatDeals = Array.isArray(data.shopping_deals) ? (data.shopping_deals as ShoppingDeal[]) : [];
      setMessages(prev => [...prev, {
        id: msgId,
        role: 'assistant',
        text: replyText,
        changes: applied.changes,
        weather: lw,
        deals: chatDeals.length ? chatDeals : undefined,
        followups: Array.isArray(data.quick_followups) ? data.quick_followups.slice(0, 3) : [],
      }]);
      if (voiceReplyOn || fromVoice) speakKorean(replyText, msgId);
    } catch {
      setMessages(prev => [...prev, { id: uid(), role: 'assistant', text: '지금 응답이 잠시 지연되고 있어요. 다시 한 번 말씀해 주세요.' }]);
    } finally { setChatBusy(false); }
  }

  async function toggleLiveVoice() {
    if (liveSessionRef.current) {
      liveSessionRef.current.stop();
      liveSessionRef.current = null;
      setLiveStatus('idle'); setLiveDetail(''); setLiveLevel(0); setLiveMuted(false); setLiveUserDraft(''); setLiveAiDraft(''); setLiveDeals([]);
      liveUserRef.current = ''; liveAiRef.current = ''; liveChangesRef.current = []; liveWeatherRef.current = null; liveDealsRef.current = [];
      return;
    }
    stopSpeaking();
    if (listening) { recognitionRef.current?.stop(); setListening(false); }
    liveUserRef.current = ''; liveAiRef.current = ''; liveChangesRef.current = []; liveWeatherRef.current = null; liveDealsRef.current = [];
    setLiveUserDraft(''); setLiveAiDraft(''); setLiveDeals([]); setLiveMuted(false);

    const session = new LiveVoiceSession({
      onStatus: (st, detail) => { setLiveStatus(st); if (detail !== undefined) setLiveDetail(detail); },
      onLevel: (lv, src) => { setLiveLevel(lv); setLiveSource(src); },
      onUserTranscript: chunk => {
        const clean = sanitizeKoreanText(chunk);
        if (!clean) return;
        liveUserRef.current += clean;
        setLiveUserDraft(liveUserRef.current.trim());
      },
      onAiTranscript: chunk => {
        const clean = sanitizeKoreanText(chunk);
        if (!clean) return;
        liveAiRef.current += clean;
        setLiveAiDraft(liveAiRef.current.trim());
      },
      onShoppingDeals: (deals, query) => {
        liveDealsRef.current = deals;
        setLiveDeals(deals);
        flashStage(`실시간 최저가 링크 ${deals.length}건 찾음: ${query}`);
      },
      onActions: (actions, weather) => {
        if (weather && typeof weather === 'object') {
          const lw = weather as LiveWeather;
          liveWeatherRef.current = lw;
          setTemperature(Math.round(lw.temperature));
          setRainy(!!lw.rainy);
          setWeatherSource(`${lw.city} 실시간`);
        }
        if (!actions.length) return;
        const prevIds = [...currentIdsRef.current];
        const applied = applyVoiceAndChatActions(actions, prevIds);
        if (applied.changes.length) {
          liveChangesRef.current = [...liveChangesRef.current, ...applied.changes];
        }
      },
      onInterrupted: () => {
        const partial = liveAiRef.current.trim();
        const dl = [...liveDealsRef.current];
        if (partial || dl.length) {
          setMessages(prev => [...prev, { id: uid(), role: 'assistant', text: partial ? partial + ' (중단됨)' : '실시간 최저가 쇼핑 링크를 띄워드렸어요.', changes: [...liveChangesRef.current], deals: dl.length ? dl : undefined }]);
        }
        liveAiRef.current = ''; liveChangesRef.current = []; liveDealsRef.current = []; setLiveAiDraft(''); setLiveDeals([]);
      },
      onTurnComplete: () => {
        const uText = sanitizeKoreanText(liveUserRef.current).trim();
        const aText = sanitizeKoreanText(liveAiRef.current).trim();
        const chs = [...liveChangesRef.current];
        const lw = liveWeatherRef.current;
        const dl = [...liveDealsRef.current];
        if (uText || aText || chs.length || dl.length) {
          setMessages(prev => {
            const next = [...prev];
            if (uText) next.push({ id: uid(), role: 'user', text: uText });
            if (aText || chs.length || dl.length) next.push({
              id: uid(),
              role: 'assistant',
              text: aText || (dl.length ? '요청하신 상품의 실시간 최저가와 쇼핑몰 링크를 가져왔어요.' : '요청하신 대로 코디 보드를 바꿨어요.'),
              changes: chs,
              weather: lw,
              deals: dl.length ? dl : undefined,
            });
            return next;
          });
        }
        liveUserRef.current = ''; liveAiRef.current = ''; liveChangesRef.current = []; liveWeatherRef.current = null; liveDealsRef.current = [];
        setLiveUserDraft(''); setLiveAiDraft(''); setLiveDeals([]);
      },
      onError: msg => { notify(msg); liveSessionRef.current = null; setLiveStatus('idle'); },
    });
    liveSessionRef.current = session;
    await session.start({
      current_ids: [...currentIdsRef.current],
      wardrobe: available.map(g => ({ id: g.id, name: g.name, category: g.category, colors: g.colors, pattern: g.pattern, warmth: g.warmth, lastWornAt: g.lastWornAt, wearCount: g.wearCount || 0, material: g.material })),
      laundry_items: laundryItems.map(g => ({ id: g.id, name: g.name, category: g.category, colors: g.colors, material: g.material, status: g.status })),
      context: { date, purpose, temperature, rainy, city },
      voice_gender: voiceGenderRef.current,
    });
  }

  function interruptLiveVoice() {
    if (liveSessionRef.current) { liveSessionRef.current.interrupt(); return; }
    stopSpeaking();
  }
  function toggleLiveMute() {
    const next = !liveMuted;
    setLiveMuted(next);
    liveSessionRef.current?.setMuted(next);
  }
  function revertBoardChange() {
    if (!boardBefore) return;
    setSelectedIds(boardBefore);
    setBoardBefore(null);
    setShowingBefore(false);
    notify('이전 코디 조합으로 되돌렸어요.');
  }

  // Laundry AI guide
  async function analyzeLaundryBasket(targetItems?: Garment[]) {
    const list = targetItems ?? laundryItems;
    if (!list.length) { notify('빨래통에 담긴 옷이 없어요. 옷장에서 [빨래통]을 눌러 담아 주세요.'); return; }
    setLaundryBusy(true);
    try {
      const r = await fetch('/api/laundry/guide', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          items: list.map(g => ({ id: g.id, name: g.name, category: g.category, colors: g.colors, pattern: g.pattern, material: g.material, careTip: g.careTip, wearCount: g.wearCount || 0, status: g.status })),
        }),
        signal: AbortSignal.timeout(30000),
      });
      if (!r.ok) throw new Error('분석 실패');
      const data = await r.json() as LaundryGuideResult;
      setLaundryGuide(data);
    } catch { notify('AI 세탁 가이드를 불러오지 못했어요. 잠시 후 다시 시도해 주세요.'); }
    finally { setLaundryBusy(false); }
  }

  async function enrichDetailGarment(g: Garment) {
    setDetailLaundryBusy(true);
    try {
      const r = await fetch('/api/garment/enrich', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: g.name, category: g.category, colors: g.colors, pattern: g.pattern, material: g.material || '' }),
        signal: AbortSignal.timeout(25000),
      });
      if (!r.ok) throw new Error('실패');
      const enriched = await r.json();
      const updated: Garment = {
        ...g,
        image: enriched.image || g.image,
        imageSource: enriched.imageSource || g.imageSource,
        material: enriched.material || g.material,
        careTip: enriched.careTip || g.careTip,
        careDetail: enriched.careDetail || g.careDetail,
      };
      setDetail(updated);
      setState(s => ({ ...s, items: s.items.map(x => x.id === updated.id ? updated : x) }));
      notify('AI 옷 이미지와 인터넷 소재·세탁법을 자동으로 채웠어요!');
    } catch { notify('이미지와 세탁 정보를 가져오지 못했어요.'); }
    finally { setDetailLaundryBusy(false); }
  }

  async function analyzeSingleItemLaundry(g: Garment) {
    setDetailLaundryBusy(true);
    setDetailLaundry(null);
    try {
      const r = await fetch('/api/laundry/guide', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ items: [{ id: g.id, name: g.name, category: g.category, colors: g.colors, pattern: g.pattern, material: g.material, wearCount: g.wearCount || 0 }] }),
        signal: AbortSignal.timeout(25000),
      });
      if (!r.ok) throw new Error('실패');
      const data = await r.json() as LaundryGuideResult;
      const first = data.item_guides?.[0];
      if (first) {
        setDetailLaundry(first);
        setDetail(d => d ? { ...d, material: d.material || first.material, careTip: `${first.course} · ${first.temp} · ${first.drying}` } : d);
      }
    } catch { notify('세탁법 분석에 실패했어요.'); }
    finally { setDetailLaundryBusy(false); }
  }

  // Image registration
  async function handleImage(src: string, name: string) {
    setUploadImage(src); setDetectMode(''); setDraft(null); setAnalyzing(true);
    try {
      const color = await analyzeColor(src);
      let next: Garment = {
        id: uid(), name: name.replace(/\.[^.]+$/, '') || '새로운 옷',
        category: uploadKind === 'purchase' ? '아우터' : '긴팔',
        colors: color.colors, hex: color.hex, pattern: '무지', warmth: 2,
        status: '사용 가능', owned: uploadKind !== 'purchase', image: src, wearCount: 0,
      };
      setDetectMode('이미지 색상 자동 제안 · 종류·소재·세탁 팁을 확인해 주세요');
      if (api) {
        try {
          const r = await fetch('/api/detect', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ image: src }), signal: AbortSignal.timeout(30000) });
          const data = await r.json();
          if (r.ok && data.boxes?.length) {
            const best = data.boxes[0];
            const source = best.cutout || src;
            const c = best.colors?.length ? { colors: best.colors, hex: best.hex || color.hex } : await analyzeColor(source);
            const pat = best.pattern && PATTERNS.includes(best.pattern) ? best.pattern : '무지';
            const aiName = typeof best.name === 'string' && best.name.trim() ? best.name.trim() : next.name;
            const aiWarmth = [1, 2, 3].includes(Number(best.warmth)) ? Number(best.warmth) : next.warmth;
            next = {
              ...next,
              name: aiName,
              category: CATEGORIES.includes(best.label) ? best.label : next.category,
              image: source, hex: c.hex, colors: c.colors, pattern: pat, warmth: aiWarmth,
              material: typeof best.material === 'string' && best.material.trim() ? best.material.trim() : next.material,
              careTip: typeof best.care_tip === 'string' && best.care_tip.trim() ? best.care_tip.trim() : next.careTip,
            };
            setDetectMode(`AI 의류·소재 인식 완료 · ${best.pattern_reason || '이름·종류·색상·소재·세탁 팁을 자동으로 채웠어요'}`);
          } else {
            try {
              const ar = await fetch('/api/analyze', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ image: src }), signal: AbortSignal.timeout(10000) });
              if (ar.ok) {
                const ad = await ar.json();
                next = { ...next, colors: ad.colors?.length ? ad.colors : next.colors, hex: ad.hex || next.hex, pattern: ad.pattern && PATTERNS.includes(ad.pattern) ? ad.pattern : next.pattern };
                setDetectMode('색상·패턴 자동 제안 · 종류와 소재를 확인하고 저장해 주세요');
              }
            } catch {}
          }
        } catch { setDetectMode('자동 분석을 완료하지 못했어요. 직접 속성을 지정해 등록할 수 있어요.'); }
      }
      setDraft(next);
    } catch { notify('사진을 분석하지 못했어요. 다른 사진을 선택해 주세요.'); }
    finally { setAnalyzing(false); }
  }
  async function onUpload(file?: File) { if (!file) return; try { await handleImage(await imageData(file), file.name); } catch (e) { notify((e as Error).message); } }
  async function startCamera() { try { stopCamera(); stream.current = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false }); setCameraOn(true); } catch { notify('카메라 권한을 확인해 주세요. 사진 파일로도 등록할 수 있어요.'); } }
  function stopCamera() { stream.current?.getTracks().forEach(t => t.stop()); stream.current = null; setCameraOn(false); }
  function takePicture() { if (!video.current) return; const v = video.current; if (!v.videoWidth) { notify('카메라를 준비 중이에요.'); return; } const c = document.createElement('canvas'); c.width = v.videoWidth; c.height = v.videoHeight; c.getContext('2d')!.drawImage(v, 0, 0); stopCamera(); handleImage(c.toDataURL('image/jpeg', .85), '촬영한 옷'); }
  function saveGarment() {
    if (!draft) return;
    if (!draft.name.trim()) { notify('옷 이름을 입력해 주세요.'); return; }
    const created: Garment = { ...draft, id: uid(), name: draft.name.trim(), wearCount: 0 };
    setState(s => ({ ...s, items: [...s.items, created] }));
    notify(uploadKind === 'purchase' ? '구매 후보에 추가했어요.' : '나의 옷장에 저장했어요.');
    setUploadImage(''); setDraft(null); setModal(null);
    if (uploadKind === 'purchase') {
      setShopTryOn({ item: created });
      go('shop');
    } else {
      equipGarmentOnMannequin(created);
    }
  }
  function equipGarmentOnMannequin(g: Garment) {
    if (g.status !== '사용 가능') {
      notify(`'${g.name}'은(는) 지금 세탁기에 있어요. 세탁 완료 후 입혀주세요.`);
      return;
    }
    const slotDef = SLOTS.find(s => s.match(g));
    if (!slotDef) return;
    setShowingBefore(false);
    const alreadyEquipped = currentIds.includes(g.id);
    if (alreadyEquipped && slotDef.key === '아우터') {
      setSelectedIds(currentIds.filter(id => id !== g.id));
      notify(`'${g.name}'을(를) 벗었어요.`);
      return;
    }
    const nextIds = currentIds.filter(id => {
      const x = state.items.find(it => it.id === id);
      return x && !slotDef.match(x);
    });
    nextIds.push(g.id);
    setSelectedIds(nextIds);
    setStageBanner(`'${g.name}'을(를) 3D 마네킹에 입혔어요`);
    if (bannerTimer.current) clearTimeout(bannerTimer.current);
    bannerTimer.current = setTimeout(() => setStageBanner(''), 3200);
  }
  function tryOnShoppingItem(item: StyleTop5Item) {
    const g: Garment = {
      id: `tryon-${item.rank}-${item.title}`,
      name: item.title,
      category: CATEGORIES.includes(item.category) ? item.category : '아우터',
      colors: item.colors.length ? item.colors : ['검정'],
      hex: item.hex || '#222428',
      pattern: PATTERNS.includes(item.pattern) ? item.pattern : '무지',
      warmth: item.category === '아우터' ? 3 : 2,
      status: '사용 가능',
      owned: false,
      image: item.image_url || undefined,
    };
    setShopTryOn({
      item: g,
      price: item.sale_price,
      normalPrice: item.normal_price,
      mall: item.mall,
      url: item.product_url || item.naver_lowest_url || item.mall_search_url,
      discountRate: item.discount_rate,
    });
    setVtonResultImg('');
    setVtonError('');
    setTryOnSizeOpen(false);
    setTryOnSizeText('');
    notify(`'${item.title}'을(를) 피팅 뷰어에 입혀봤어요!`);

    // Background auto-fetch real size chart for 29CM / matched products so S/M/L buttons appear immediately!
    if ((item.item_no && item.item_no > 0) || item.title) {
      const fitCat = g.category === '긴팔' || g.category === '반팔' ? '상의'
        : g.category === '긴바지' || g.category === '반바지' ? '하의'
          : g.category === '아우터' ? '아우터' : '자동';
      fetch('/api/scan/size-chart', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ item_no: item.item_no || 0, product_query: item.title, category: fitCat }),
      })
        .then(r => r.ok ? r.json() : null)
        .then(d => {
          if (!d || !Array.isArray(d.sizes) || !d.sizes.length) return;
          const sizes = d.sizes as GarmentSizeEntry[];
          const mid = sizes[Math.min(sizes.length - 1, Math.floor(sizes.length / 2))];
          setShopTryOn(prev => {
            if (!prev || prev.item.id !== g.id) return prev;
            return {
              ...prev,
              item: {
                ...prev.item,
                sizeChart: sizes,
                sizeLabel: mid.size,
                measurements: mid.measurements,
              },
            };
          });
        })
        .catch(() => {});
    }
  }
  async function applySizeChartToTryOn(text: string, imgDataUrl = '') {
    if (!shopTryOn) return;
    setTryOnSizeBusy(true);
    try {
      const g = shopTryOn.item;
      const fitCat = g.category === '긴팔' || g.category === '반팔' ? '상의'
        : g.category === '긴바지' || g.category === '반바지' ? '하의'
          : g.category === '아우터' ? '아우터' : '자동';
      const r = await fetch('/api/scan/size-chart', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ size_chart_text: text, size_chart_image: imgDataUrl, category: fitCat }),
      });
      if (!r.ok) throw new Error();
      const d = await r.json();
      const sizes = (d.sizes || []) as GarmentSizeEntry[];
      if (!sizes.length) {
        notify('실측 수치를 인식하지 못했어요. "M 총장 68 어깨 50 가슴 58"처럼 입력하거나 캡쳐를 붙여넣어 주세요.');
        return;
      }
      const mid = sizes[Math.min(sizes.length - 1, Math.floor(sizes.length / 2))];
      setShopTryOn(prev => prev ? ({
        ...prev,
        item: { ...prev.item, sizeChart: sizes, sizeLabel: mid.size, measurements: mid.measurements },
      }) : prev);
      setTryOnSizeOpen(false);
      setTryOnSizeText('');
      notify(`실측표 ${sizes.length}개 사이즈를 3D 아바타에 바로 반영했어요!`);
    } catch {
      notify('실측표를 읽지 못했어요. 다시 시도해 주세요.');
    } finally {
      setTryOnSizeBusy(false);
    }
  }
  function tryOnWardrobeNeed(need: WardrobeNeed) {
    const g: Garment = {
      id: `tryon-${need.id}`,
      name: need.title,
      category: need.category,
      colors: need.colors,
      hex: need.hex,
      pattern: need.pattern,
      warmth: need.category === '아우터' ? 3 : 2,
      status: '사용 가능',
      owned: false,
    };
    setShopTryOn({ item: g });
    notify(`추천 아이템 '${need.title}'을(를) 3D 마네킹에 입혀봤어요!`);
  }

  // Shopping & Taste helpers
  async function runStyleSearch(customPrompt?: string) {
    const q = (customPrompt ?? stylePrompt).trim();
    if (!q) { notify('원하는 무드나 브랜드·옷 종류를 입력하거나 사진을 붙여넣어 주세요.'); return; }
    if (customPrompt) setStylePrompt(customPrompt);
    setVisualPreview('');
    setStyleBusy(true);
    try {
      const r = await fetch('/api/style/search', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: q, mall: styleMall === '전체' ? '' : styleMall, category: styleCat === '자동' ? '' : styleCat, wardrobe: owned.map(g => ({ name: g.name, category: g.category, colors: g.colors, pattern: g.pattern, owned: g.owned })) }),
        signal: AbortSignal.timeout(50000),
      });
      if (!r.ok) throw new Error();
      const data = await r.json() as StyleSearchResult;
      setStyleResult(data);
      notify('조건에 맞는 최저가 Top 5를 찾았어요.');
    } catch { notify('로컬 서버가 실행 중인지 확인해 주세요.'); }
    finally { setStyleBusy(false); }
  }
  async function runVisualShoppingSearch(file?: File) {
    if (!file || styleBusy) return;
    setStyleBusy(true);
    try {
      const dataUrl = await imageData(file);
      setVisualPreview(dataUrl);
      const r = await fetch('/api/shopping/visual-search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: dataUrl, hint: stylePrompt.trim() }),
        signal: AbortSignal.timeout(60000),
      });
      if (!r.ok) throw new Error();
      const data = await r.json() as StyleSearchResult;
      setStyleResult({ ...data, is_visual: true });
      if (data.scanned?.crop_preview) setVisualPreview(data.scanned.crop_preview);
      notify(data.top5?.length ? '사진과 가장 일치하는 최저가 Top 5를 찾았어요!' : '사진 분석을 완료했어요. 키워드를 더해 검색해 보세요.');
    } catch {
      notify('사진 검색을 완료하지 못했어요. 다른 옷 사진으로 다시 시도해 주세요.');
    } finally {
      setStyleBusy(false);
    }
  }
  function handleShoppingPaste(e: React.ClipboardEvent) {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const it of Array.from(items)) {
      if (it.type.startsWith('image/')) {
        const file = it.getAsFile();
        if (file) {
          e.preventDefault();
          runVisualShoppingSearch(file);
          return;
        }
      }
    }
  }
  function addTop5AsCandidate(item: StyleTop5Item) {
    const id = uid();
    const newGarment: Garment = { id, name: item.title, category: CATEGORIES.includes(item.category) ? item.category : '아우터', colors: item.colors.length ? item.colors : ['검정'], hex: item.hex || '#222428', pattern: PATTERNS.includes(item.pattern) ? item.pattern : '무지', warmth: item.category === '아우터' ? 3 : 2, status: '사용 가능', owned: false, image: item.image_url || undefined, wearCount: 0 };
    setState(s => ({ ...s, items: [...s.items, newGarment] }));
    setShopTryOn({
      item: newGarment,
      price: item.sale_price,
      normalPrice: item.normal_price,
      mall: item.mall,
      url: item.product_url || item.naver_lowest_url || item.mall_search_url,
      discountRate: item.discount_rate,
    });
    notify(`'${item.title}'을(를) 구매 후보에 담고 3D 마네킹에 입혀봤어요.`);
  }
  function buyTryOnItemToCloset() {
    if (!shopTryOn) return;
    const g = shopTryOn.item;
    const exists = state.items.find(x => x.id === g.id);
    if (exists) {
      setState(s => ({ ...s, items: s.items.map(x => x.id === g.id ? { ...x, owned: true } : x) }));
    } else {
      const ownedCopy: Garment = { ...g, id: uid(), owned: true, status: '사용 가능', wearCount: 0 };
      setState(s => ({ ...s, items: [ownedCopy, ...s.items] }));
    }
    notify(`'${g.name}'을(를) 나의 옷장에 추가했어요!`);
    setShopTryOn(null);
  }
  async function handleAvatar2dUpload(file?: File) {
    if (!file) return;
    try {
      const dataUrl = await imageData(file);
      setState(s => ({ ...s, profile: { ...s.profile, avatar2d: dataUrl } }));
      setVtonResultImg('');
      setVtonError('');
      notify('전신 인물 사진을 저장했어요.');
    } catch {
      notify('사진을 읽지 못했어요.');
    }
  }
  function captureCurrent3dAvatarForTryOn() {
    const snap = shopAvatarCaptureRef.current?.();
    if (snap) {
      setAvatarSnapshot(snap);
      setVtonResultImg('');
      setVtonError('');
    }
  }
  async function runPhotoVirtualTryOn() {
    if (!shopTryOn?.item.image) {
      setVtonError('상품 사진이 있는 아이템을 먼저 선택해 주세요.');
      return;
    }
    const personSrc = state.profile.avatar2d || avatarSnapshot || shopAvatarCaptureRef.current?.() || '';
    if (!personSrc) {
      setVtonError('내 전신 사진을 올리거나 3D 피팅 탭에서 아바타를 불러와 주세요.');
      return;
    }
    if (!state.profile.avatar2d && !avatarSnapshot) setAvatarSnapshot(personSrc);
    setVtonBusy(true);
    setVtonError('');
    setVtonResultImg('');
    try {
      const r = await fetch('/api/vton/tryon', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          person_image: personSrc,
          garment_image: shopTryOn.item.image,
          category: shopTryOn.item.category,
          vton_url: (colabGpuUrl || getSavedColabGpuUrl()).trim(),
        }),
        signal: AbortSignal.timeout(120000),
      });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) {
        throw new Error(d.detail || '실제 옷 입어보기에 실패했어요.');
      }
      if (d.image) {
        setVtonResultImg(d.image);
        notify('실제 상품 사진 그대로 입혀봤어요!');
      }
    } catch (e) {
      setVtonError(e instanceof Error ? e.message : '실제 옷 입어보기 중 오류가 발생했어요.');
    } finally {
      setVtonBusy(false);
    }
  }
  async function runFeedbackAnalyze(customNote?: string) {
    const text = (customNote ?? feedbackNote).trim();
    if (!text) { notify('착용해 본 느낌이나 아쉬운 점을 적어 주세요.'); return; }
    if (customNote) setFeedbackNote(customNote);
    setFeedbackBusy(true); setFeedbackLearned(null);
    const prevPrefs = { ...state.preferences };
    try {
      const r = await fetch('/api/feedback/analyze', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ note: text, garments: clothes.map(g => ({ name: g.name, category: g.category, colors: g.colors, pattern: g.pattern })) }),
        signal: AbortSignal.timeout(30000),
      });
      if (!r.ok) throw new Error();
      const data = await r.json() as FeedbackAnalysis;
      let createdId = '';
      setState(s => {
        const next = data.adjustments?.length ? applyPreferenceAdjustments(s, data.adjustments, currentIds, text) : learn(s, currentIds, 0, text, '착용');
        createdId = next.feedback[0]?.id || '';
        return next;
      });
      setFeedbackLearned({ analysis: data, prevPrefs, prevFeedbackId: createdId });
      setFeedbackNote('');
      notify('착용 후기를 분석해 나의 취향에 자동으로 학습했어요.');
    } catch { notify('착용 후기를 분석하지 못했어요. 잠시 후 다시 시도해 주세요.'); }
    finally { setFeedbackBusy(false); }
  }
  function undoLastFeedbackLearn() {
    if (!feedbackLearned) return;
    setState(s => ({ ...s, preferences: feedbackLearned.prevPrefs, feedback: s.feedback.filter(f => f.id !== feedbackLearned.prevFeedbackId) }));
    setFeedbackLearned(null);
    notify('방금 학습한 내용을 되돌렸어요.');
  }
  function exportData() {
    const url = URL.createObjectURL(new Blob([JSON.stringify(state, null, 2)], { type: 'application/json' }));
    const a = document.createElement('a'); a.href = url; a.download = `fitscene-backup-${day()}.json`; a.click();
    URL.revokeObjectURL(url); notify('옷장·기록 백업을 내려받았어요.');
  }
  async function importData(file?: File) {
    if (!file) return;
    try {
      const s = JSON.parse(await file.text());
      if (s.version !== 1 || !Array.isArray(s.items) || !Array.isArray(s.plans) || !s.profile || !s.preferences || !Array.isArray(s.feedback) || !Array.isArray(s.liked) || s.items.some((g: Garment) => !g.id || !g.name || !CATEGORIES.includes(g.category))) throw Error();
      setState(s); notify('백업을 복원했어요.');
    } catch { notify('올바른 FITSCENE 백업 파일을 선택해 주세요.'); }
  }
  function miniItem(g: Garment, index?: number) {
    return <button className="mini-item" key={g.id} onClick={() => { setDetail(g); setDetailLaundry(null); }}><Product item={g} /><span>{index !== undefined && <small>{String(index + 1).padStart(2, '0')}</small>}{g.name}<em>{g.category} · {g.pattern}</em></span><ChevronRight size={15} /></button>;
  }

  if (!loaded) return <div className="loading"><span className="logo">FITSCENE<span>®</span></span><Loader2 className="spin" /><p>나의 옷장을 준비하고 있어요</p></div>;

  return <div className="app-shell topnav-layout">
    <header className="topnav">
      <div className="topnav-inner">
        <div className="topnav-brand">
          <button className="mobile-menu icon-button" aria-label="메뉴 열기" onClick={() => setMenu(!menu)}><Menu size={20} /></button>
          <a className="logo" href="#" onClick={e => { e.preventDefault(); go('closet'); }}>FITSCENE<span>®</span></a>
        </div>
        <nav className={`topnav-links ${menu ? 'open' : ''}`} aria-label="주요 메뉴">
          {NAV.map(([id, label, Icon]) => (
            <button key={id} className={`topnav-item ${page === id ? 'active' : ''}`} aria-label={label} onClick={() => go(id)}>
              <Icon size={15} /><span>{label}</span>
              {id === 'closet' && <em>{owned.length}</em>}
              {id === 'shop' && wardrobeNeeds.length > 0 && <em>추천 {wardrobeNeeds.length}</em>}
            </button>
          ))}
        </nav>
        <div className="topnav-right">
          <button className="topnav-util-btn" aria-label="내 체형 설정" title="내 체형 설정" onClick={() => setModal('body')}>
            <UserRound size={15} /><span>{bodyFit.heightCm}cm</span>
          </button>
          <button className="icon-button" aria-label="코디 캘린더" title="코디 캘린더" onClick={() => setModal('calendar')}><CalendarDays size={17} /></button>
          <button className="icon-button" aria-label="나의 취향" title="나의 취향" onClick={() => setModal('taste')}><Heart size={17} /></button>
          <span className="save-status"><span className="live-dot" />{saving ? '저장 중' : '저장됨'}</span>
          <button className="icon-button" aria-label="설정 및 데이터 백업" title="설정 및 백업" onClick={() => setModal('settings')}><CircleHelp size={17} /></button>
        </div>
      </div>
    </header>
    {menu && <div className="mobile-scrim" onClick={() => setMenu(false)} />}

    <div className="app-main"><main className="studio-main">
      {page === 'closet' && (
        <div className="studio-quadrant-grid">
          {/* LEFT COLUMN: Compact Voice Orb (Top) + Large 3D Mannequin (Bottom) */}
          <div className="studio-left-col">
            <section className={`card voice-orb-panel ${liveStatus !== 'idle' ? 'is-live' : ''} ${listening ? 'is-listening' : ''}`}>
              <div className="voice-orb-top">
                <button
                  type="button"
                  className={`voice-orb-btn ${liveStatus !== 'idle' ? 'active' : ''} ${liveStatus === 'speaking' ? 'speaking' : ''}`}
                  aria-label={liveStatus === 'idle' ? '보이스 모드 시작' : '보이스 모드 종료'}
                  onClick={toggleLiveVoice}
                >
                  {liveStatus === 'connecting' ? (
                    <Loader2 size={18} className="spin" />
                  ) : (
                    <span className="voice-orb-bars" aria-hidden="true">
                      {[0.45, 0.9, 0.65, 1.0, 0.55].map((w, idx) => {
                        const h = liveStatus !== 'idle'
                          ? Math.min(100, Math.max(20, Math.round((liveMuted ? 0.16 : Math.max(0.28, liveLevel * (liveSource === 'ai' ? 1.25 : 1.05))) * w * 100)))
                          : Math.round(w * 68);
                        return <i key={idx} style={{ height: `${h}%` }} />;
                      })}
                    </span>
                  )}
                </button>
                <div className="voice-orb-meta">
                  <div className="voice-orb-title-row">
                    <strong>
                      {liveStatus === 'connecting' ? '보이스 연결 중…'
                        : liveStatus === 'speaking' ? 'AI 스타일리스트 답변 중'
                          : liveStatus === 'listening' ? (liveMuted ? '마이크 음소거됨' : '듣고 있어요 · 편하게 말해 주세요')
                            : '보이스 모드'}
                    </strong>
                    <button type="button" className="voice-weather-pill" onClick={loadWeather} disabled={weatherBusy} title="실시간 날씨 새로고침">
                      {weatherBusy ? <Loader2 size={11} className="spin" /> : rainy ? <CloudRain size={12} /> : <Sun size={12} />}
                      <span>{city} {temperature}°C</span>
                    </button>
                  </div>
                  <p className="voice-orb-sub">
                    {liveUserDraft
                      ? `나: ${liveUserDraft}`
                      : liveAiDraft
                        ? liveAiDraft
                        : lastAssistantMsg?.text || '말 한마디로 코디 교체·옷 추가·세탁 상담까지 바로 처리해요.'}
                  </p>
                </div>
                <div className="voice-orb-controls">
                  <div className="voice-gender-mini" role="group" aria-label="목소리 선택">
                    <button type="button" className={voiceGender === 'male' ? 'active' : ''} onClick={() => setVoiceGender('male')}>남</button>
                    <button type="button" className={voiceGender === 'female' ? 'active' : ''} onClick={() => setVoiceGender('female')}>여</button>
                  </div>
                  {liveStatus === 'idle' ? (
                    <button
                      type="button"
                      className={`icon-button mini-sound-btn ${voiceReplyOn ? 'active' : ''}`}
                      aria-label={voiceReplyOn ? '음성 답변 끄기' : '음성 답변 켜기'}
                      title={voiceReplyOn ? '음성 답변 켜짐' : '음성 답변 꺼짐'}
                      onClick={() => { const next = !voiceReplyOn; setVoiceReplyOn(next); if (!next) stopSpeaking(); }}
                    >
                      {voiceReplyOn ? <Volume2 size={14} /> : <VolumeX size={14} />}
                    </button>
                  ) : (
                    <div className="voice-live-mini-btns">
                      <button type="button" className="icon-button" aria-label="음성 중지" title="음성 중지" onClick={interruptLiveVoice}><Square size={12} /></button>
                      <button type="button" className={`icon-button ${liveMuted ? 'danger' : ''}`} aria-label={liveMuted ? '음소거 해제' : '마이크 끄기'} onClick={toggleLiveMute}>{liveMuted ? <MicOff size={13} /> : <Mic size={13} />}</button>
                    </div>
                  )}
                </div>
              </div>

              {liveDeals.length > 0 && (
                <div className="hud-deals compact-deals">
                  {liveDeals.slice(0, 3).map((d, idx) => (
                    <div className="hud-deal-row" key={`${d.title}-${idx}`}>
                      <div className="hud-deal-meta">
                        <strong>{d.title}</strong>
                        {(d.sale_price || 0) > 0 && <span className="hud-deal-price"><b>{d.sale_price!.toLocaleString()}원</b></span>}
                      </div>
                      <div className="hud-deal-actions">
                        <button type="button" className="deal-try-link" onClick={() => { tryOnShoppingItem(d); go('shop'); }}>3D 입어보기</button>
                        <a href={d.product_url || d.mall_search_url} target="_blank" rel="noreferrer">바로가기 <ArrowUpRight size={11} /></a>
                      </div>
                    </div>
                  ))}
                </div>
              )}

              <div className="voice-orb-input-row">
                <button
                  type="button"
                  className={`voice-mic-btn ${listening ? 'listening' : ''}`}
                  aria-label={listening ? '음성 인식 중지' : '한 문장 말하기'}
                  title={listening ? '듣는 중' : '한 문장 말하기'}
                  disabled={chatBusy}
                  onClick={toggleVoiceListen}
                >
                  {listening ? <MicOff size={14} /> : <Mic size={14} />}
                </button>
                <input
                  aria-label="보이스 코디 명령 입력"
                  placeholder={listening ? '듣고 있어요… 편하게 말해 주세요' : '예: 오늘 비 오는데 어두운 바지에 아우터 입혀줘 / 빨래 같이 해도 돼?'}
                  value={chatInput}
                  disabled={chatBusy}
                  onChange={e => setChatInput(e.target.value)}
                  onKeyDown={e => { if (e.key === 'Enter') sendVoiceChat(); }}
                />
                <button type="button" className="voice-send-btn" aria-label="전송" disabled={chatBusy || !chatInput.trim()} onClick={() => sendVoiceChat()}>
                  {chatBusy ? <Loader2 size={14} className="spin" /> : <Send size={14} />}
                </button>
                <button
                  type="button"
                  className={`voice-expand-btn ${voiceExpanded ? 'open' : ''}`}
                  aria-label={voiceExpanded ? '대화 내역 접기' : '대화 내역 펼치기'}
                  title="대화 내역"
                  onClick={() => setVoiceExpanded(v => !v)}
                >
                  {voiceExpanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                </button>
              </div>

              {voiceExpanded && (
                <div className="voice-drawer-feed" aria-live="polite">
                  <div className="voice-quick-chips">
                    {VOICE_PRESETS.slice(0, 3).map(p => (
                      <button key={p} type="button" disabled={chatBusy} onClick={() => sendVoiceChat(p)}>{p}</button>
                    ))}
                  </div>
                  <div className="fitting-chat-feed compact-feed">
                    {messages.slice(-8).map(m => (
                      <div key={m.id} className={`chat-msg ${m.role}`}>
                        <div className="chat-bubble">
                          <p>{m.text}</p>
                          {m.role === 'assistant' && (
                            <div className="chat-audio-row">
                              <button className={`chat-speak-btn ${speakingId === m.id ? 'speaking' : ''}`} onClick={() => speakingId === m.id ? stopSpeaking() : speakKorean(m.text, m.id)}>
                                {ttsLoadingId === m.id ? <><Loader2 size={11} className="spin" /> 생성 중</> : speakingId === m.id ? <><VolumeX size={11} /> 중지</> : <><Volume2 size={11} /> 듣기</>}
                              </button>
                            </div>
                          )}
                          {m.changes && m.changes.length > 0 && (
                            <div className="chat-changes">
                              {m.changes.map((c, i) => <div key={i} className="chat-change-chip"><b>{c.label}</b><span>{c.detail}</span></div>)}
                            </div>
                          )}
                          {m.deals && m.deals.length > 0 && (
                            <div className="chat-deals">
                              {m.deals.slice(0, 3).map((d, idx) => (
                                <div key={`${d.title}-${idx}`} className="chat-deal-card">
                                  <div className="chat-deal-top">
                                    <strong>{d.title}</strong>
                                    {(d.sale_price || 0) > 0 && <div className="deal-price-row"><b className="deal-sale-price">{d.sale_price!.toLocaleString()}원</b></div>}
                                  </div>
                                  <div className="chat-deal-links">
                                    <button className="deal-link primary" onClick={() => { tryOnShoppingItem(d); go('shop'); }}>3D 입어보기</button>
                                    {d.product_url && <a className="deal-link" href={d.product_url} target="_blank" rel="noreferrer">{d.mall} <ArrowUpRight size={11} /></a>}
                                  </div>
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      </div>
                    ))}
                    {chatBusy && <div className="chat-msg assistant"><div className="chat-bubble typing"><Loader2 size={13} className="spin" /><span>확인하고 있어요…</span></div></div>}
                    <div ref={chatEndRef} />
                  </div>
                </div>
              )}
            </section>

            {/* LEFT-BOTTOM: LARGE 3D MANNEQUIN */}
            <section className="card mannequin-stage-card">
              <div className="mannequin-card-head">
                <div>
                  <span className="eyebrow">3D FITTING STUDIO</span>
                  <h2>내 3D 마네킹</h2>
                </div>
                <div className="mannequin-head-actions">
                  {boardBefore && (
                    <button type="button" className={`btn secondary small ${showingBefore ? 'active-chip' : ''}`} onClick={() => setShowingBefore(b => !b)}>
                      <ArrowLeftRight size={12} /> {showingBefore ? '변경 전' : '비교'}
                    </button>
                  )}
                  {boardBefore && <button type="button" className="icon-button" aria-label="되돌리기" onClick={revertBoardChange}><Undo2 size={14} /></button>}
                  <button type="button" className="btn secondary small" onClick={refresh}><WandSparkles size={13} /> 추천</button>
                  <button type="button" className="btn primary small" disabled={!currentIds.length} onClick={wearCurrentOutfitToday}><Check size={13} /> 오늘 입기</button>
                </div>
              </div>

              {stageBanner && !showingBefore && <div className="fitting-swap-banner" role="status"><Sparkles size={12} /><span>{stageBanner}</span></div>}

              <OutfitMannequin3D
                bodyFit={bodyFit}
                outfitItems={clothes}
                onOpenBodySettings={() => setModal('body')}
                onChangeBodyFit={(next: BodyFitProfile) => setState(s => ({ ...s, profile: { ...s.profile, bodyFit: next } }))}
              />

              <div className="equipped-strip">
                {SLOTS.map(({ key, match }) => {
                  const active = clothes.find(match);
                  return (
                    <div key={key} className={`equipped-chip ${active ? 'filled' : 'empty'}`}>
                      <button
                        type="button"
                        className="equipped-chip-main"
                        onClick={() => active && (setDetail(active), setDetailLaundry(null))}
                        disabled={!active}
                      >
                        <small>{key}</small>
                        <span className="equipped-chip-name">
                          {active ? <><i style={{ background: active.hex }} />{active.name}</> : '미착용'}
                        </span>
                      </button>
                      {active && key === '아우터' && (
                        <button
                          type="button"
                          className="equipped-clear-btn"
                          aria-label="아우터 벗기"
                          onClick={() => setSelectedIds(currentIds.filter(id => id !== active.id))}
                        >
                          <X size={11} />
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>

              <div className="mannequin-footer-row">
                <div className="outfit-dots" role="group" aria-label="추천 코디 조합 선택">
                  {outfits.map((o, i) => (
                    <button
                      key={o.id}
                      type="button"
                      className={`outfit-dot-btn ${i === outfitIndex && !selectedIds ? 'active' : ''}`}
                      onClick={() => chooseOutfit(i)}
                    >
                      0{i + 1} · {o.label}
                    </button>
                  ))}
                </div>
                <div className="mannequin-footer-right">
                  {nextPlan && (
                    <button type="button" className="text-button" onClick={() => setModal('calendar')}>
                      <CalendarDays size={12} /> {dateLabel(nextPlan.date)}
                    </button>
                  )}
                  <button type="button" className="text-button" disabled={!currentIds.length} onClick={openReserveModal}>
                    <Bookmark size={12} /> 일정 예약
                  </button>
                </div>
              </div>
            </section>
          </div>

          {/* RIGHT COLUMN: Luxury Boutique Closet (Top, large) + Front-Load Drum Washer (Bottom, compact) */}
          <div className="studio-right-col">
            <section className="card luxury-closet-card">
              <div className="closet-boutique-head">
                <div>
                  <span className="eyebrow">ATELIER WARDROBE</span>
                  <h2>나의 옷장 <small>{available.length}벌 준비됨</small></h2>
                </div>
                <div className="closet-head-tools">
                  <div className="closet-search-mini">
                    <Search size={14} />
                    <input
                      aria-label="옷장 검색"
                      placeholder="옷 이름·색상 검색"
                      value={search}
                      onChange={e => setSearch(e.target.value)}
                    />
                  </div>
                  <button
                    type="button"
                    className="btn secondary small"
                    onClick={() => setScanModal({ tab: 'receipt' })}
                    title="영수증 또는 쇼핑몰 주문내역 캡쳐로 옷 여러 벌 한 번에 등록"
                  >
                    <ReceiptText size={14} /> 영수증 스캔
                  </button>
                  <button
                    type="button"
                    className="btn primary small"
                    onClick={() => setScanModal({ tab: 'garment' })}
                  >
                    <Plus size={14} /> 옷 스캔·등록
                  </button>
                </div>
              </div>

              <div className="closet-cat-pills" role="tablist" aria-label="옷장 카테고리">
                {CLOSET_TABS.map(tab => {
                  const cnt = owned.filter(g => g.status === '사용 가능' && tab.match(g)).length;
                  return (
                    <button
                      key={tab.key}
                      type="button"
                      role="tab"
                      aria-selected={closetGroup === tab.key}
                      className={closetGroup === tab.key ? 'active' : ''}
                      onClick={() => setClosetGroup(tab.key)}
                    >
                      {tab.key} <span>{cnt}</span>
                    </button>
                  );
                })}
              </div>

              <div className="closet-boutique-frame">
                <div className="closet-rail" aria-hidden="true">
                  <span className="closet-rail-bracket left" />
                  <span className="closet-rail-bar" />
                  <span className="closet-rail-bracket right" />
                </div>

                {closetVisibleItems.length > 0 ? (
                  <div className="closet-hanger-grid">
                    {closetVisibleItems.map(g => {
                      const isEquipped = displayIds.includes(g.id);
                      const wornToday = g.lastWornAt === day();
                      const wornLabel = formatLastWorn(g.lastWornAt);
                      return (
                        <article
                          key={g.id}
                          className={`closet-hanger-card ${isEquipped ? 'equipped' : ''}`}
                        >
                          <div className="hanger-hook" aria-hidden="true" />
                          {isEquipped && <span className="hanger-equipped-pill">착용 중</span>}
                          <button
                            type="button"
                            className="hanger-visual-btn"
                            onClick={() => equipGarmentOnMannequin(g)}
                            title="클릭해서 3D 마네킹에 입히기"
                          >
                            <Product item={g} />
                          </button>
                          <div className="hanger-info" onClick={() => equipGarmentOnMannequin(g)}>
                            <strong>{g.name}</strong>
                            <div className="hanger-sub">
                              <span className="hanger-dot" style={{ background: g.hex }} />
                              <span>{g.category}</span>
                              {wornLabel && <em>· {wornLabel}</em>}
                            </div>
                          </div>
                          <div className="hanger-actions">
                            <button
                              type="button"
                              className={`hanger-mini-btn ${wornToday ? 'active' : ''}`}
                              title="오늘 입은 옷으로 기록"
                              onClick={() => { setState(s => markWornToday(s, [g.id])); notify(`'${g.name}' 오늘 착용으로 기록했어요.`); }}
                            >
                              <Check size={11} /> 입음
                            </button>
                            <button
                              type="button"
                              className="hanger-mini-btn"
                              title="세탁기로 넣기"
                              onClick={() => {
                                setState(s => toggleLaundryBasket(s, g.id));
                                setLaundryGuide(null);
                                if (currentIds.includes(g.id)) {
                                  setSelectedIds(currentIds.filter(id => id !== g.id));
                                }
                                notify(`'${g.name}'을(를) 세탁기에 넣었어요.`);
                              }}
                            >
                              <WashingMachine size={11} /> 세탁기
                            </button>
                            <button
                              type="button"
                              className="hanger-mini-btn icon-only"
                              aria-label={`${g.name} 상세 수정`}
                              title="상세 · 세탁법"
                              onClick={() => { setDetail(g); setDetailLaundry(null); }}
                            >
                              <SlidersHorizontal size={11} />
                            </button>
                          </div>
                        </article>
                      );
                    })}
                  </div>
                ) : (
                  <div className="closet-empty-inline">
                    <Shirt size={28} strokeWidth={1.3} />
                    <p>표시할 옷이 없어요. 새 옷을 추가하거나 세탁기를 확인해 보세요.</p>
                  </div>
                )}
              </div>
            </section>

            {/* RIGHT-BOTTOM: COMPACT FRONT-LOAD DRUM WASHING MACHINE */}
            <section className={`card washer-machine-card ${laundryBusy ? 'is-spinning' : ''}`}>
              <div className="washer-deck">
                <div className="washer-deck-left">
                  <span className={`washer-led ${laundryItems.length > 0 ? 'on' : ''}`} />
                  <span className="washer-brand">LAUNDRY CARE</span>
                  <span className="washer-digital-badge">
                    {laundryItems.length > 0 ? `세탁 대기 ${laundryItems.length}벌` : '대기 중 · 0벌'}
                  </span>
                </div>
                <div className="washer-deck-actions">
                  <button
                    type="button"
                    className="btn primary small"
                    disabled={laundryBusy || !laundryItems.length}
                    onClick={() => {
                      setModal('laundry');
                      analyzeLaundryBasket(laundryItems);
                    }}
                  >
                    {laundryBusy ? <Loader2 size={12} className="spin" /> : <Sparkles size={12} />} 분리 세탁 가이드
                  </button>
                  <button
                    type="button"
                    className="btn secondary small"
                    disabled={!laundryItems.length}
                    onClick={() => {
                      const ids = laundryItems.map(g => g.id);
                      setState(s => completeLaundryBatch(s, ids));
                      setLaundryGuide(null);
                      notify(`${ids.length}벌 모두 세탁 완료! 옷장으로 돌아갔어요.`);
                    }}
                  >
                    <CheckCheck size={12} /> 세탁 완료
                  </button>
                </div>
              </div>

              <div className="washer-body">
                <button
                  type="button"
                  className="washer-porthole-wrap"
                  aria-label="세탁기 드럼 열기 · 분리 세탁 가이드 보기"
                  onClick={() => {
                    setModal('laundry');
                    if (laundryItems.length && !laundryGuide) analyzeLaundryBasket(laundryItems);
                  }}
                >
                  <div className="washer-porthole-outer">
                    <div className="washer-porthole-glass">
                      <div className="washer-drum-baffles" aria-hidden="true" />
                      {laundryItems.length > 0 ? (
                        <div className="washer-drum-items">
                          {laundryItems.slice(0, 4).map(g => (
                            <div key={g.id} className="washer-drum-chip" title={g.name}>
                              <Product item={g} />
                            </div>
                          ))}
                          {laundryItems.length > 4 && <span className="washer-drum-more">+{laundryItems.length - 4}</span>}
                        </div>
                      ) : (
                        <div className="washer-drum-empty">
                          <WashingMachine size={24} strokeWidth={1.3} />
                          <span>비어 있음</span>
                        </div>
                      )}
                      <span className="washer-glass-glare" aria-hidden="true" />
                    </div>
                  </div>
                </button>

                <div className="washer-tray-info">
                  {laundryItems.length > 0 ? (
                    <>
                      <div className="washer-item-chips">
                        {laundryItems.map(g => (
                          <div key={g.id} className="washer-item-row">
                            <span className="washer-dot" style={{ background: g.hex }} />
                            <button type="button" className="washer-item-name" onClick={() => { setDetail(g); setDetailLaundry(null); }}>
                              {g.name}
                            </button>
                            <button
                              type="button"
                              className="washer-done-pill"
                              onClick={() => {
                                setState(s => toggleLaundryBasket(s, g.id));
                                setLaundryGuide(null);
                                notify(`'${g.name}' 세탁 완료!`);
                              }}
                            >
                              완료
                            </button>
                          </div>
                        ))}
                      </div>
                      {laundryGuide && (
                        <p className={`washer-verdict-mini ${laundryGuide.can_wash_together ? 'safe' : 'separate'}`}>
                          {laundryGuide.can_wash_together ? <CheckCircle2 size={12} /> : <AlertTriangle size={12} />}
                          <span>{laundryGuide.summary}</span>
                        </p>
                      )}
                    </>
                  ) : (
                    <div className="washer-empty-hint">
                      <strong>세탁기가 깨끗하게 비어 있어요</strong>
                      <p>위 옷장에서 <b>[세탁기]</b>를 누르면 드럼 안에 담기고, 색상 이염 분리 세탁과 맞춤 코스를 알려드려요.</p>
                    </div>
                  )}
                </div>
              </div>
            </section>
          </div>
        </div>
      )}

      {page === 'shop' && (
        <div className="shop-page-wrap">
          {/* SECTION 1: WARDROBE-BASED SMART NEEDS RECOMMENDATIONS */}
          <section className="card wardrobe-needs-panel">
            <div className="section-heading">
              <div>
                <span className="eyebrow">SMART WARDROBE GAP ANALYSIS</span>
                <h2>내 옷장에 지금 필요한 옷 추천</h2>
                <p className="subtle">보유한 상의·하의 비율, 옷 종류(후드·셔츠·니트), 색상 밸런스와 계절 기온({temperature}°C)을 분석했어요.</p>
              </div>
              <div className="button-row">
                <button
                  type="button"
                  className="btn secondary small"
                  onClick={() => { setUploadKind('purchase'); setUploadImage(''); setDraft(null); setModal('capture'); }}
                >
                  <Camera size={14} /> 구매 후보 촬영
                </button>
              </div>
            </div>
            <div className="wardrobe-needs-grid">
              {wardrobeNeeds.map((need, idx) => (
                <article key={need.id} className="need-card">
                  <div className="need-card-head">
                    <span className={`need-badge p-${Math.min(3, idx + 1)}`}>{need.tag}</span>
                    <span className="need-cat-pill">
                      <i style={{ background: need.hex }} /> {need.category}
                    </span>
                  </div>
                  <h3>{need.title}</h3>
                  <p>{need.reason}</p>
                  <div className="need-card-actions">
                    <button
                      type="button"
                      className="btn primary small"
                      onClick={() => tryOnWardrobeNeed(need)}
                    >
                      <Shirt size={13} /> 3D 입어보기
                    </button>
                    <button
                      type="button"
                      className="btn secondary small"
                      onClick={() => runStyleSearch(need.searchQuery)}
                    >
                      <Search size={13} /> 최저가 찾기
                    </button>
                  </div>
                  <span className="need-index">0{idx + 1}</span>
                </article>
              ))}
            </div>
          </section>

          {/* SECTION 2: TWO-COLUMN SHOPPING SEARCH + STICKY 3D TRY-ON MANNEQUIN */}
          <div className="shop-two-col">
            <div className="shop-search-col">
              <section
                className={`card ai-style-panel ${visualDragOver ? 'drag-over' : ''}`}
                onPaste={handleShoppingPaste}
                onDragOver={e => { e.preventDefault(); setVisualDragOver(true); }}
                onDragLeave={() => setVisualDragOver(false)}
                onDrop={e => {
                  e.preventDefault();
                  setVisualDragOver(false);
                  const f = e.dataTransfer.files?.[0];
                  if (f && f.type.startsWith('image/')) runVisualShoppingSearch(f);
                }}
              >
                <input ref={visualFile} type="file" accept="image/*" hidden onChange={e => { runVisualShoppingSearch(e.target.files?.[0]); e.target.value = ''; }} />
                <div className="section-heading">
                  <div>
                    <span className="eyebrow">LOWEST PRICE &amp; PHOTO SEARCH</span>
                    <h2>최저가 쇼핑 · 사진으로 찾기</h2>
                  </div>
                  <span className="pill warm"><Sparkles size={12} /> 실시간 최저가</span>
                </div>
                <div className="ai-style-form">
                  <div className="search-box ai-style-input">
                    <Search size={16} />
                    <input
                      aria-label="원하는 무드나 옷 스타일 입력 또는 옷 사진 붙여넣기"
                      placeholder="예: 와이드 슬랙스 / 블랙 바람막이 · 또는 옷 사진 Ctrl+V"
                      value={stylePrompt}
                      onChange={e => setStylePrompt(e.target.value)}
                      onPaste={handleShoppingPaste}
                      onKeyDown={e => { if (e.key === 'Enter') runStyleSearch(); }}
                    />
                    <button
                      type="button"
                      className="style-photo-btn"
                      title="옷 사진으로 최저가 찾기 (Ctrl+V 가능)"
                      aria-label="옷 사진으로 최저가 찾기"
                      disabled={styleBusy}
                      onClick={() => visualFile.current?.click()}
                    >
                      <ImagePlus size={15} /><span>사진</span>
                    </button>
                  </div>
                  <input className="ai-brand-input" list="brand-mall-list" aria-label="브랜드 또는 쇼핑몰 입력" placeholder="브랜드·쇼핑몰" value={styleMall} onChange={e => setStyleMall(e.target.value)} />
                  <datalist id="brand-mall-list">{MALLS.map(m => <option key={m} value={m} />)}</datalist>
                  <select aria-label="옷 종류 선택" value={styleCat} onChange={e => setStyleCat(e.target.value)}><option>자동</option>{CATEGORIES.map(c => <option key={c}>{c}</option>)}</select>
                  <button className="btn primary" disabled={styleBusy} onClick={() => runStyleSearch()}>{styleBusy ? <Loader2 size={15} className="spin" /> : <Sparkles size={15} />} 최저가 찾기</button>
                </div>
                <div className="ai-style-presets">{STYLE_PRESETS.map(p => <button key={p} onClick={() => runStyleSearch(p)}>{p}</button>)}</div>

                {(visualPreview || (styleBusy && styleResult?.is_visual)) && (
                  <div className="visual-scan-banner">
                    {visualPreview && <img src={visualPreview} alt="스캔한 옷 사진" className="visual-scan-thumb" />}
                    <div className="visual-scan-info">
                      <span className="visual-scan-tag">{styleBusy ? '사진 스캔 중…' : '사진과 가장 일치하는 최저가 Top 5'}</span>
                      {styleBusy ? (
                        <p><Loader2 size={14} className="spin" /> 올린 옷 사진에서 디자인·브랜드·품번을 분석해 비슷한 최저가 상품을 찾고 있어요…</p>
                      ) : styleResult?.scanned ? (
                        <>
                          <strong>
                            {styleResult.scanned.item_title}
                            {styleResult.scanned.product_code ? ` · 품번 ${styleResult.scanned.product_code}` : ''}
                          </strong>
                          <small>{[styleResult.scanned.brand, styleResult.scanned.category, styleResult.scanned.details].filter(Boolean).join(' · ')}</small>
                        </>
                      ) : null}
                    </div>
                    {!styleBusy && (
                      <button type="button" className="btn secondary small" onClick={() => { setVisualPreview(''); if (styleResult?.is_visual) setStyleResult(null); }}>
                        <X size={13} /> 지우기
                      </button>
                    )}
                  </div>
                )}

                {styleResult && (
                  <div className="ai-style-results">
                    <div className="ai-style-summary"><p>{styleResult.style_summary}</p></div>
                    <div className="top5-grid compact-top5">
                      {styleResult.top5.map(item => (
                        <article className={`top5-card ${shopTryOn?.item.name === item.title ? 'is-trying' : ''}`} key={item.rank + '-' + item.title}>
                          <div className="top5-head">
                            {item.image_url ? (
                              <div className="top5-thumb-wrap">
                                <img className="top5-thumb" src={item.image_url} alt={item.title} loading="lazy" />
                                <span className="top5-rank-pin">0{item.rank}</span>
                              </div>
                            ) : (
                              <>
                                <span className="top5-rank">0{item.rank}</span>
                                <span className="top5-swatch" style={{ background: item.hex }} />
                              </>
                            )}
                            <div className="top5-title-col">
                              <div className="chat-deal-badges">
                                {item.is_lowest_price && <span className="deal-lowest-badge">최저가</span>}
                                {item.mall && <span className="deal-mall-badge">{item.mall}</span>}
                                {(item.discount_rate || 0) > 0 && <span className="deal-discount-badge">{item.discount_rate}% OFF</span>}
                                {item.free_shipping && <span className="deal-free-badge">무료배송</span>}
                              </div>
                              <strong>{item.title}</strong>
                              <small>{item.brand || item.mall} · {item.category} · {item.colors.join('·')}</small>
                            </div>
                          </div>
                          {(item.sale_price || 0) > 0 && (
                            <div className="deal-price-row top5-price-row">
                              {(item.normal_price || 0) > (item.sale_price || 0) && <del className="deal-normal-price">{item.normal_price!.toLocaleString()}원</del>}
                              <b className="deal-sale-price">{item.sale_price!.toLocaleString()}원</b>
                            </div>
                          )}
                          <p className="top5-reason">{item.reason}</p>
                          <div className="top5-actions">
                            <button type="button" className="btn primary small" onClick={() => tryOnShoppingItem(item)}>
                              <Shirt size={13} /> 3D 입혀보기
                            </button>
                            {item.product_url && <a className="btn secondary small" href={item.product_url} target="_blank" rel="noreferrer">{item.mall} 바로가기 <ArrowUpRight size={13} /></a>}
                            <a className="btn secondary small" href={item.naver_lowest_url || item.mall_search_url} target="_blank" rel="noreferrer">최저가 비교 <ArrowUpRight size={13} /></a>
                            <button type="button" className="btn secondary small" onClick={() => {
                              const fitCat = item.category === '긴팔' || item.category === '반팔' ? '상의'
                                : item.category === '긴바지' || item.category === '반바지' ? '하의'
                                  : item.category === '아우터' ? '아우터'
                                    : item.category === '치마' ? '원피스·치마' : '자동';
                              setFitTrigger({ id: Date.now(), item_no: item.item_no, product_query: item.title, category: fitCat });
                            }}><Ruler size={13} /> 실측·후기</button>
                            <button type="button" className="btn secondary small" onClick={() => addTop5AsCandidate(item)}><Plus size={13} /> 후보</button>
                          </div>
                        </article>
                      ))}
                    </div>
                  </div>
                )}

                {purchaseCandidates.length > 0 && (
                  <div className="saved-candidates-strip">
                    <span className="eyebrow">저장된 구매 후보 ({purchaseCandidates.length})</span>
                    <div className="candidate-pill-row">
                      {purchaseCandidates.map(c => (
                        <button
                          key={c.id}
                          type="button"
                          className={`candidate-pill-btn ${shopTryOn?.item.id === c.id ? 'active' : ''}`}
                          onClick={() => setShopTryOn({ item: c })}
                        >
                          <i style={{ background: c.hex }} />
                          <span>{c.name}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </section>
            </div>

            {/* RIGHT STICKY: 3D SHOP TRY-ON MANNEQUIN + REAL PHOTO TRY-ON */}
            <aside className="card shop-tryon-card">
              <div className="mannequin-card-head">
                <div>
                  <span className="eyebrow">VIRTUAL TRY-ON</span>
                  <h2>구매 후보 피팅</h2>
                </div>
                <div className="shop-tryon-head-actions">
                  <div className="shop-tryon-mode-tabs" role="tablist" aria-label="피팅 방식 선택">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={tryOnMode === '3d'}
                      className={tryOnMode === '3d' ? 'active' : ''}
                      onClick={() => setTryOnMode('3d')}
                    >
                      3D 피팅
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={tryOnMode === 'photo'}
                      className={tryOnMode === 'photo' ? 'active' : ''}
                      onClick={() => {
                        if (!state.profile.avatar2d && !avatarSnapshot) captureCurrent3dAvatarForTryOn();
                        setTryOnMode('photo');
                      }}
                    >
                      실제 옷 입어보기
                    </button>
                  </div>
                  {shopTryOn && (
                    <button type="button" className="btn secondary small" onClick={() => { setShopTryOn(null); setVtonResultImg(''); setVtonError(''); }}>
                      <RotateCcw size={12} /> 기본
                    </button>
                  )}
                </div>
              </div>

              <div style={{ display: tryOnMode === '3d' ? 'block' : 'none' }}>
                <OutfitMannequin3D
                  bodyFit={bodyFit}
                  outfitItems={shopTryOnOutfit}
                  tryOnId={shopTryOn?.item.id}
                  badgeText={shopTryOn ? `구매 후보 3D 착장 중 · ${shopTryOn.item.name}` : undefined}
                  enableHeatmapToggle
                  captureRef={shopAvatarCaptureRef}
                  onOpenBodySettings={() => setModal('body')}
                  onChangeBodyFit={(next: BodyFitProfile) => setState(s => ({ ...s, profile: { ...s.profile, bodyFit: next } }))}
                />

                {shopTryOn && (
                  <div className="tryon-size-bar">
                    <div className="tryon-size-bar-head">
                      <span><Ruler size={12} /> 3D 실측 기장 반영</span>
                      <button type="button" className="inline-link-btn" onClick={() => setTryOnSizeOpen(v => !v)}>
                        {tryOnSizeOpen ? '닫기' : '실측표 붙여넣기 (Ctrl+V)'}
                      </button>
                    </div>
                    {shopTryOn.item.sizeChart && shopTryOn.item.sizeChart.length > 0 && (
                      <div className="scan-size-pills">
                        {shopTryOn.item.sizeChart.map(row => (
                          <button
                            key={row.size}
                            type="button"
                            className={shopTryOn.item.sizeLabel === row.size ? 'active' : ''}
                            onClick={() => setShopTryOn(prev => prev ? ({
                              ...prev,
                              item: { ...prev.item, sizeLabel: row.size, measurements: row.measurements },
                            }) : prev)}
                          >
                            {row.size} {row.measurements.length ? `(${row.measurements.length}cm)` : ''}
                          </button>
                        ))}
                      </div>
                    )}
                    {tryOnSizeOpen && (
                      <div
                        className="tryon-size-paste-box"
                        onPaste={async e => {
                          const img = Array.from(e.clipboardData?.items || []).find(i => i.type.startsWith('image/'))?.getAsFile();
                          if (img) {
                            e.preventDefault();
                            await applySizeChartToTryOn('', await imageData(img));
                          }
                        }}
                      >
                        <input
                          ref={tryOnSizeFileRef}
                          type="file"
                          accept="image/*"
                          hidden
                          onChange={async e => {
                            const f = e.target.files?.[0];
                            e.target.value = '';
                            if (f) await applySizeChartToTryOn('', await imageData(f));
                          }}
                        />
                        <textarea
                          rows={2}
                          value={tryOnSizeText}
                          onChange={e => setTryOnSizeText(e.target.value)}
                          placeholder="실측표 텍스트 입력 또는 캡쳐 Ctrl+V (예: M 총장 68 어깨 50 / L 총장 72 어깨 53)"
                        />
                        <div className="tryon-size-paste-actions">
                          <button type="button" className="btn secondary small" disabled={tryOnSizeBusy} onClick={() => tryOnSizeFileRef.current?.click()}>
                            <Upload size={11} /> 표 캡쳐 선택
                          </button>
                          <button type="button" className="btn primary small" disabled={tryOnSizeBusy || !tryOnSizeText.trim()} onClick={() => applySizeChartToTryOn(tryOnSizeText)}>
                            {tryOnSizeBusy ? <Loader2 size={11} className="spin" /> : <Check size={11} />} 3D 기장 적용
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>

              {tryOnMode === 'photo' && (
                <div className="shop-vton-panel">
                  <input ref={avatar2dFileRef} type="file" accept="image/*" hidden onChange={e => { handleAvatar2dUpload(e.target.files?.[0]); e.target.value = ''; }} />
                  <div className="shop-vton-compare">
                    <div className="shop-vton-slot">
                      <span>기준 모델</span>
                      {(state.profile.avatar2d || avatarSnapshot) ? (
                        <img src={state.profile.avatar2d || avatarSnapshot} alt="기준 인물 사진" />
                      ) : (
                        <div className="shop-vton-placeholder">전신 사진 또는 3D 아바타</div>
                      )}
                    </div>
                    <div className="shop-vton-slot">
                      <span>{vtonResultImg ? '실제 착용 결과' : '선택한 상품'}</span>
                      {vtonBusy ? (
                        <div className="shop-vton-placeholder"><Loader2 size={20} className="spin" /><small>실제 옷 디테일을 입히는 중…</small></div>
                      ) : vtonResultImg ? (
                        <img src={vtonResultImg} alt="실제 옷 착용 결과" />
                      ) : shopTryOn?.item.image ? (
                        <img src={shopTryOn.item.image} alt={shopTryOn.item.name} />
                      ) : (
                        <div className="shop-vton-placeholder">검색 결과에서 상품 선택</div>
                      )}
                    </div>
                  </div>
                  <div className="shop-vton-controls">
                    <button type="button" className="btn secondary small" onClick={() => avatar2dFileRef.current?.click()}>
                      <Upload size={12} /> 내 사진 올리기
                    </button>
                    {state.profile.avatar2d && (
                      <button
                        type="button"
                        className="btn secondary small"
                        onClick={() => {
                          setState(s => ({ ...s, profile: { ...s.profile, avatar2d: undefined } }));
                          captureCurrent3dAvatarForTryOn();
                        }}
                      >
                        3D 아바타 사용
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn primary small"
                      disabled={vtonBusy || !shopTryOn?.item.image}
                      onClick={runPhotoVirtualTryOn}
                    >
                      {vtonBusy ? <Loader2 size={12} className="spin" /> : <Sparkles size={12} />} 이 옷 그대로 입어보기
                    </button>
                  </div>
                  {vtonResultImg && (
                    <a className="btn secondary small full" href={vtonResultImg} download={`fitscene-tryon-${day()}.png`}>
                      <Download size={12} /> 합성 결과 이미지 저장
                    </a>
                  )}
                  {vtonError && (
                    <div className="shop-vton-notice">
                      <p>{vtonError}</p>
                      <button type="button" className="btn secondary small" onClick={() => setModal('settings')}>
                        외부 고화질 서버 연결 설정
                      </button>
                    </div>
                  )}
                  {!vtonError && !colabGpuUrl.trim() && (
                    <p className="shop-vton-hint">
                      상품 사진의 로고·지퍼·테이핑 라인까지 그대로 입어보려면{' '}
                      <button type="button" className="inline-link-btn" onClick={() => setModal('settings')}>설정에서 무료 외부 서버</button>를 연결해 주세요.
                    </p>
                  )}
                </div>
              )}

              {shopTryOn ? (
                <div className="shop-tryon-meta">
                  <div className="shop-tryon-title">
                    <span className="pill warm">{shopTryOn.mall || '추천 아이템'}</span>
                    <strong>{shopTryOn.item.name}</strong>
                    <small>{shopTryOn.item.category} · {shopTryOn.item.colors.join('·')} · 내 옷장 코디에 미리 입혀본 모습이에요</small>
                  </div>
                  {(shopTryOn.price || 0) > 0 && (
                    <div className="deal-price-row">
                      {(shopTryOn.normalPrice || 0) > (shopTryOn.price || 0) && <del className="deal-normal-price">{shopTryOn.normalPrice!.toLocaleString()}원</del>}
                      <b className="deal-sale-price">{shopTryOn.price!.toLocaleString()}원</b>
                      {(shopTryOn.discountRate || 0) > 0 && <span className="deal-discount-badge">{shopTryOn.discountRate}% OFF</span>}
                    </div>
                  )}
                  <div className="shop-tryon-actions">
                    {shopTryOn.url && (
                      <a className="btn primary full" href={shopTryOn.url} target="_blank" rel="noreferrer">
                        쇼핑몰에서 최저가 보기 <ArrowUpRight size={14} />
                      </a>
                    )}
                    <button type="button" className="btn secondary full" onClick={buyTryOnItemToCloset}>
                      <Check size={14} /> 구매했어요 · 옷장에 추가
                    </button>
                  </div>
                </div>
              ) : (
                <div className="shop-tryon-empty">
                  <p>위 추천 카드나 최저가 검색 결과에서 <b>[3D 입어보기]</b>를 누르면 현재 내 코디 위에 바로 입혀 볼 수 있어요.</p>
                </div>
              )}
            </aside>
          </div>

          {/* SECTION 3: SIZE CHART & SIMILAR BODY REVIEWS */}
          <FitAnalyzerPanel
            bodyFit={bodyFit}
            onUpdateBodyFit={(next: BodyFitProfile) => setState(s => ({ ...s, profile: { ...s.profile, bodyFit: next } }))}
            wardrobe={state.items}
            pendingTrigger={fitTrigger}
            speakingId={speakingId}
            onSpeak={speakKorean}
            onStopSpeaking={stopSpeaking}
            notify={notify}
          />
        </div>
      )}

    </main>
    <footer className="app-footer"><span>FITSCENE <span>© {new Date().getFullYear()}</span></span><span>3D 피팅 · 보이스 옷장 · 스마트 쇼핑</span><button onClick={() => setModal('settings')}>설정·백업 <ArrowUpRight size={12} /></button></footer></div>

    {toast && <div className="toast" role="status"><CheckCircle2 size={18} />{toast}<button aria-label="알림 닫기" onClick={() => setToast('')}><X size={15} /></button></div>}

    {scanModal && (
      <GarmentScanModal
        initialTab={scanModal.tab}
        initialTargetGarmentId={scanModal.targetId}
        wardrobe={state.items}
        onAddGarments={(added, equipFirst) => {
          setState(s => ({ ...s, items: [...added, ...s.items] }));
          if (equipFirst && added[0]) {
            const first = added[0];
            const slotOf = (c: Category) => (c === '긴팔' || c === '반팔') ? 'top'
              : (c === '긴바지' || c === '반바지' || c === '치마') ? 'bot'
                : c === '아우터' ? 'outer' : 'shoes';
            const fSlot = slotOf(first.category);
            const kept = currentIds.filter(id => {
              const g = state.items.find(x => x.id === id);
              return g && slotOf(g.category) !== fSlot;
            });
            setSelectedIds([...kept, first.id]);
            notify(added.length > 1 ? `${added.length}벌을 옷장에 등록하고 '${first.name}'을(를) 3D 캐릭터에 입혔어요!` : `'${first.name}'을(를) 옷장에 등록하고 3D 캐릭터에 입혔어요!`);
          } else {
            notify(`${added.length}벌을 나의 옷장에 저장했어요!`);
          }
        }}
        onUpdateGarmentCare={(gid, patch) => {
          setState(s => ({
            ...s,
            items: s.items.map(x => x.id === gid ? { ...x, ...patch } : x),
          }));
        }}
        onClose={() => setScanModal(null)}
        notify={notify}
      />
    )}

    {modal === 'capture' && <Modal title={uploadKind === 'purchase' ? '구매 후보 옷 촬영·추가' : '나의 옷장에 새 옷 추가'} onClose={() => setModal(null)} wide>
      <div className="capture-tabs">
        {([['single', '내 옷장에 추가', Shirt], ['purchase', '구매 후보', ShoppingBag]] as const).map(([v, l, I]) => (
          <button className={uploadKind === v ? 'active' : ''} key={v} onClick={() => { setUploadKind(v); setUploadImage(''); setDraft(null); }}><I size={16} />{l}</button>
        ))}
      </div>
      <div className="capture-layout modal-capture-layout">
        <section className="capture-panel">
          <input ref={captureFile} type="file" accept="image/*" hidden onChange={e => { onUpload(e.target.files?.[0]); e.target.value = ''; }} />
          {!uploadImage ? <div className="upload-zone" onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); onUpload(e.dataTransfer.files[0]); }}>
            <div className="upload-illustration"><Shirt size={52} strokeWidth={1} /><span><Plus size={18} /></span></div>
            <h3>옷 사진을 올리면 자동으로 채워요</h3>
            <p>종류·색상·소재·세탁 팁까지 자동 분석해요.</p>
            <div className="button-row">
              <button className="btn primary" onClick={() => captureFile.current?.click()}><Upload size={15} /> 사진 선택</button>
              <button className="btn secondary" onClick={startCamera}><Camera size={15} /> 직접 촬영</button>
            </div>
          </div> : <>
            <div className="upload-preview"><img src={uploadImage} alt="등록할 의류 사진" draggable={false} /></div>
            <div className="capture-actions">
              <span>{detectMode || '색상과 종류를 확인해 주세요'}</span>
              <button className="btn secondary small" onClick={() => captureFile.current?.click()}><RotateCcw size={13} /> 다시 선택</button>
            </div>
          </>}
        </section>
        <aside className="registration-form">
          {analyzing && <p className="form-note"><Loader2 size={14} className="spin" /> 의류 이름·종류·색상·소재·세탁 팁을 분석하고 있어요…</p>}
          {draft ? <>
            <label>이름<input value={draft.name} onChange={e => setDraft({ ...draft, name: e.target.value })} /></label>
            <div className="form-row">
              <label>종류<select value={draft.category} onChange={e => setDraft({ ...draft, category: e.target.value as Category })}>{CATEGORIES.map(c => <option key={c}>{c}</option>)}</select></label>
              <label>패턴<select value={draft.pattern} onChange={e => setDraft({ ...draft, pattern: e.target.value })}>{PATTERNS.map(p => <option key={p}>{p}</option>)}</select></label>
            </div>
            <div className="form-row">
              <label>추정 소재<input placeholder="예: 면 100%, 울 니트, 데님" value={draft.material || ''} onChange={e => setDraft({ ...draft, material: e.target.value })} /></label>
              <label>두께<select value={draft.warmth} onChange={e => setDraft({ ...draft, warmth: Number(e.target.value) })}><option value={1}>가벼움</option><option value={2}>보통</option><option value={3}>도톰함</option></select></label>
            </div>
            <label>세탁 한 줄 팁<input placeholder="예: 울코스 30°C 중성세제" value={draft.careTip || ''} onChange={e => setDraft({ ...draft, careTip: e.target.value })} /></label>
            <label>색상
              <div className="color-picks">{Object.entries(COLORS).map(([c, hex]) => <button key={c} className={draft.colors.includes(c) ? 'active' : ''} onClick={() => setDraft({ ...draft, colors: draft.colors.includes(c) ? draft.colors.filter(x => x !== c) : [...draft.colors, c], hex: draft.colors.includes(c) ? draft.hex : hex })}><i style={{ background: hex }} />{c}{draft.colors.includes(c) && <Check size={12} />}</button>)}</div>
            </label>
            <button className="btn primary full" disabled={analyzing} onClick={saveGarment}><Check size={16} />{uploadKind === 'purchase' ? '구매 후보로 저장 · 3D 입어보기' : '옷장에 저장 · 3D 입혀보기'}</button>
          </> : <div className="form-placeholder"><Camera size={32} /><p>사진을 선택하면 등록 정보를 확인할 수 있어요.</p></div>}
        </aside>
      </div>
    </Modal>}

    {modal === 'body' && <Modal title="내 3D 체형 마네킹 설정" onClose={() => setModal(null)}>
      <p className="subtle">입력한 키·몸무게·체형 비율에 맞춰 나의 옷장과 쇼핑 3D 마네킹이 즉시 맞춰져요.</p>
      <div className="form-row">
        <label>키 (cm)
          <input type="number" min={140} max={210} value={bodyFit.heightCm} onChange={e => setState(s => ({ ...s, profile: { ...s.profile, bodyFit: { ...bodyFit, heightCm: Number(e.target.value) || 174 } } }))} />
        </label>
        <label>몸무게 (kg)
          <input type="number" min={35} max={150} value={bodyFit.weightKg} onChange={e => setState(s => ({ ...s, profile: { ...s.profile, bodyFit: { ...bodyFit, weightKg: Number(e.target.value) || 68 } } }))} />
        </label>
      </div>
      <div className="form-row">
        <label>성별 기준
          <select value={bodyFit.gender} onChange={e => setState(s => ({ ...s, profile: { ...s.profile, bodyFit: { ...bodyFit, gender: e.target.value as BodyFitProfile['gender'] } } }))}>
            <option value="male">남성</option><option value="female">여성</option><option value="unisex">공용</option>
          </select>
        </label>
        <label>선호 핏
          <select value={bodyFit.fitPref} onChange={e => setState(s => ({ ...s, profile: { ...s.profile, bodyFit: { ...bodyFit, fitPref: e.target.value as BodyFitProfile['fitPref'] } } }))}>
            <option value="fitted">슬림핏</option><option value="regular">정핏</option><option value="semi_over">세미오버핏</option><option value="oversized">오버핏</option>
          </select>
        </label>
      </div>
      <div className="form-row">
        <label>어깨 체형
          <select value={bodyFit.shoulderType} onChange={e => setState(s => ({ ...s, profile: { ...s.profile, bodyFit: { ...bodyFit, shoulderType: e.target.value as BodyFitProfile['shoulderType'] } } }))}>
            <option value="narrow">좁음</option><option value="normal">보통</option><option value="broad">넓음</option>
          </select>
        </label>
        <label>하체 체형
          <select value={bodyFit.lowerBody} onChange={e => setState(s => ({ ...s, profile: { ...s.profile, bodyFit: { ...bodyFit, lowerBody: e.target.value as BodyFitProfile['lowerBody'] } } }))}>
            <option value="slim">슬림</option><option value="normal">보통</option><option value="athletic">탄탄·허벅지발달</option>
          </select>
        </label>
      </div>
      <label>상·하체 비율 보정 ({(bodyFit.torsoLegRatio || 0) > 0 ? '다리 길게' : (bodyFit.torsoLegRatio || 0) < 0 ? '상체 길게' : '표준'})
        <input type="range" min={-1} max={1} step={0.1} value={bodyFit.torsoLegRatio ?? 0} onChange={e => setState(s => ({ ...s, profile: { ...s.profile, bodyFit: { ...bodyFit, torsoLegRatio: Number(e.target.value) } } }))} />
      </label>
      <label>잘 맞는 바지 인심 (cm, 선택)
        <input type="number" min={55} max={95} placeholder="예: 76" value={bodyFit.customInseamCm || ''} onChange={e => setState(s => ({ ...s, profile: { ...s.profile, bodyFit: { ...bodyFit, customInseamCm: e.target.value ? Number(e.target.value) : undefined } } }))} />
      </label>
      <button type="button" className="btn primary full" onClick={() => { setModal(null); notify('내 3D 마네킹 체형을 저장했어요.'); }}><Check size={15} /> 적용 완료</button>
    </Modal>}

    {modal === 'laundry' && <Modal title="세탁기 · 분리 세탁 가이드" onClose={() => setModal(null)} wide>
      <div className="section-heading">
        <div>
          <span className="eyebrow">LAUNDRY CARE ASSISTANT</span>
          <h3>세탁기 안에 담긴 옷 ({laundryItems.length}벌)</h3>
        </div>
        <div className="button-row">
          <button className="btn primary small" disabled={laundryBusy || !laundryItems.length} onClick={() => analyzeLaundryBasket(laundryItems)}>
            {laundryBusy ? <Loader2 size={13} className="spin" /> : <Sparkles size={13} />} 다시 분석
          </button>
          <button className="btn secondary small" disabled={!laundryItems.length} onClick={() => {
            const ids = laundryItems.map(g => g.id);
            setState(s => completeLaundryBatch(s, ids));
            setLaundryGuide(null);
            setModal(null);
            notify(`${ids.length}벌 모두 세탁 완료 처리했어요!`);
          }}><CheckCheck size={13} /> 전체 세탁 완료</button>
        </div>
      </div>
      {laundryItems.length > 0 && (
        <div className="laundry-item-list">
          {laundryItems.map(g => (
            <div className="laundry-item-row" key={g.id}>
              <Product item={g} onClick={() => { setModal(null); setDetail(g); setDetailLaundry(null); }} />
              <div className="laundry-item-info">
                <strong>{g.name}</strong>
                <small>{g.category} · {g.colors.join('·')} · {g.material || '일반 소재'}</small>
                {g.careTip && <em className="laundry-care-hint">{g.careTip}</em>}
              </div>
              <button className="btn secondary small" onClick={() => { setState(s => toggleLaundryBasket(s, g.id)); setLaundryGuide(null); notify(`'${g.name}' 세탁 완료!`); }}><Check size={13} /> 완료</button>
            </div>
          ))}
        </div>
      )}
      {laundryBusy ? (
        <div className="laundry-loading"><Loader2 size={24} className="spin" /><p>색상 이염 위험과 소재별 세탁 코스를 분석하고 있어요…</p></div>
      ) : laundryGuide ? (
        <div className="laundry-guide-body">
          <div className={`laundry-verdict ${laundryGuide.can_wash_together ? 'safe' : 'separate'}`}>
            {laundryGuide.can_wash_together ? <CheckCircle2 size={18} /> : <AlertTriangle size={18} />}
            <div>
              <strong>{laundryGuide.can_wash_together ? '한 번에 함께 세탁 가능해요' : '색상·소재 분리 세탁이 필요해요'}</strong>
              <p>{laundryGuide.summary}</p>
            </div>
          </div>
          {laundryGuide.groups.length > 0 && (
            <div className="laundry-group-grid">
              {laundryGuide.groups.map((grp, i) => (
                <article className="laundry-group-box" key={i}>
                  <div className="laundry-group-head"><strong>{grp.title}</strong><span>{grp.course}</span></div>
                  <div className="laundry-group-items">{grp.item_names.map(n => <span key={n}>{n}</span>)}</div>
                  <p><b>세제</b> {grp.detergent}</p>
                  {grp.warning && <p className="laundry-warn">{grp.warning}</p>}
                </article>
              ))}
            </div>
          )}
          {laundryGuide.item_guides.length > 0 && (
            <div className="laundry-item-guides">
              {laundryGuide.item_guides.map((ig, i) => (
                <article className="laundry-spec-card" key={`${ig.id}-${i}`}>
                  <div className="laundry-spec-head"><strong>{ig.name}</strong><span>{ig.material}</span></div>
                  <div className="laundry-spec-grid">
                    <div><small>세탁 코스</small><b>{ig.course}</b></div>
                    <div><small>물 온도</small><b>{ig.temp}</b></div>
                    <div><small>추천 세제</small><b>{ig.detergent}</b></div>
                    <div><small>건조법</small><b>{ig.drying}</b></div>
                  </div>
                  {ig.tip && <p className="laundry-spec-tip"><Info size={13} />{ig.tip}</p>}
                </article>
              ))}
            </div>
          )}
        </div>
      ) : (
        <p className="subtle">세탁기에 담긴 옷의 이염 여부와 소재별 세탁 코스를 분석해 드려요.</p>
      )}
    </Modal>}

    {modal === 'calendar' && (() => {
      const current = new Date(); current.setMonth(current.getMonth() + monthOffset, 1);
      const y = current.getFullYear(), m = current.getMonth();
      const start = (new Date(y, m, 1).getDay() + 6) % 7;
      const count = new Date(y, m + 1, 0).getDate();
      const cells = Array.from({ length: Math.ceil((start + count) / 7) * 7 }, (_, i) => i - start + 1);
      const selected = state.plans.filter(p => p.date === date);
      return <Modal title="코디 캘린더 · 의류 예약" onClose={() => setModal(null)} wide>
        <div className="calendar-layout">
          <section className="calendar-card">
            <div className="section-heading"><h3>{y}년 {m + 1}월</h3><div className="button-row"><button className="btn secondary small" onClick={() => { setMonthOffset(0); setDate(day()); }}>오늘</button><button className="icon-button" aria-label="이전 달" onClick={() => setMonthOffset(x => x - 1)}><ChevronLeft size={16} /></button><button className="icon-button" aria-label="다음 달" onClick={() => setMonthOffset(x => x + 1)}><ChevronRight size={16} /></button></div></div>
            <div className="calendar-week">{['월', '화', '수', '목', '금', '토', '일'].map(d => <span key={d}>{d}</span>)}</div>
            <div className="calendar-grid">{cells.map((d, i) => {
              const value = `${y}-${String(m + 1).padStart(2, '0')}-${String(d).padStart(2, '0')}`;
              const ps = state.plans.filter(p => p.date === value);
              return d < 1 || d > count ? <div className="calendar-cell outside" key={i} /> : <button className={`calendar-cell ${date === value ? 'selected' : ''} ${day() === value ? 'today' : ''}`} key={i} onClick={() => setDate(value)}><span>{d}</span>{ps.slice(0, 2).map(p => <small key={p.id}>{p.title}</small>)}{day() === value && <i>오늘</i>}</button>;
            })}</div>
          </section>
          <aside className="schedule-panel">
            <h3>{dateLabel(date)}</h3>
            {selected.length ? selected.map(p => <div className="plan-detail" key={p.id}>
              <div className="plan-title"><span><strong>{p.title}</strong><small>{p.time} · {p.purpose}</small></span><button className="icon-button" aria-label={`${p.title} 예약 취소`} onClick={() => { setState(s => ({ ...s, plans: s.plans.filter(x => x.id !== p.id) })); notify('예약을 취소했어요.'); }}><Trash2 size={15} /></button></div>
              {state.items.filter(g => p.ids.includes(g.id)).map(g => miniItem(g))}
              <div className="plan-state">
                {state.items.filter(g => p.ids.includes(g.id) && g.status !== '사용 가능').map(g => <p key={g.id}><Droplets size={13} />{g.name}: {g.status}</p>)}
                {!state.items.some(g => p.ids.includes(g.id) && g.status !== '사용 가능') && <p><CheckCircle2 size={14} /> 모든 의류가 사용 가능해요.</p>}
              </div>
              <button className="btn secondary full" onClick={() => { setSelectedIds(p.ids); setModal(null); go('closet'); }}>3D 마네킹에 입혀보기</button>
            </div>) : <p className="subtle">선택한 날짜에 예약된 코디가 없어요. 3D 마네킹 하단의 [일정 예약]으로 등록해 보세요.</p>}
          </aside>
        </div>
      </Modal>;
    })()}

    {modal === 'taste' && <Modal title="나의 취향 · 착용 후기 학습" onClose={() => setModal(null)} wide>
      <div className="taste-layout">
        <section className="ai-feedback-card">
          <p className="subtle">입어 본 후기를 남기면 선호·비선호 패턴을 자동으로 학습해 다음 코디 추천에 반영해요.</p>
          <textarea className="ai-feedback-textarea" rows={3} aria-label="착용 후기 입력" placeholder="예: 오늘 산책할 때 편하고 깔끔해서 마음에 들었어요" value={feedbackNote} onChange={e => setFeedbackNote(e.target.value)} />
          <div className="ai-outfit-presets">{FEEDBACK_PRESETS.map(p => <button key={p} disabled={feedbackBusy} onClick={() => runFeedbackAnalyze(p)}>{p}</button>)}</div>
          <div className="button-row">
            <button className="btn primary" disabled={feedbackBusy || !feedbackNote.trim() || !currentIds.length} onClick={() => runFeedbackAnalyze()}>{feedbackBusy ? <Loader2 size={14} className="spin" /> : <Sparkles size={14} />} 후기 남기고 학습</button>
            {feedbackLearned && <button className="btn secondary small" onClick={undoLastFeedbackLearn}><Undo2 size={13} /> 되돌리기</button>}
          </div>
        </section>
        <aside className="taste-summary">
          <h3>지금까지의 취향 ({state.feedback.length}건)</h3>
          {Object.entries(state.preferences).filter(([, v]) => Math.abs(v) >= 0.1).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 6).map(([f, v]) => (
            <div className={`preference-row ${v < 0 ? 'neg' : ''}`} key={f}>
              <span>{f.split(':')[1]} <em>{v > 0 ? '선호' : '비선호'}</em></span>
              <div><i style={{ width: `${Math.min(100, Math.max(12, Math.abs(v) / 6 * 100))}%` }} /></div>
            </div>
          ))}
          {!Object.values(state.preferences).some(v => Math.abs(v) >= 0.1) && <p className="subtle">착용 기록이나 후기가 쌓이면 여기에 표시돼요.</p>}
          <button className="text-button" disabled={!state.feedback.length && !Object.keys(state.preferences).length} onClick={() => { setState(s => ({ ...s, preferences: {}, feedback: [] })); setFeedbackLearned(null); notify('취향 학습 기록을 초기화했어요.'); }}><RotateCcw size={13} /> 취향 초기화</button>
        </aside>
      </div>
    </Modal>}

    {modal === 'reserve' && <Modal title="이 코디로 다음 장면 준비하기" onClose={() => setModal(null)}>
      <p className="subtle">확정한 의류만 예약하고, 같은 날 예약·세탁기 충돌을 확인해요.</p>
      <label>일정 이름<input value={reservationTitle} onChange={e => setReservationTitle(e.target.value)} placeholder="예: 토요일 카페 약속" /></label>
      <div className="form-row">
        <label>외출 날짜<input type="date" min={day()} value={date} onChange={e => setDate(e.target.value)} /></label>
        <label>시간<input type="time" value={reservationTime} onChange={e => setReservationTime(e.target.value)} /></label>
      </div>
      <div className="reservation-items">{clothes.map(g => miniItem(g))}</div>
      <button className="btn primary full" onClick={saveReservation}><Bookmark size={16} /> 코디 확정·의류 예약</button>
    </Modal>}

    {detail && <Modal title="옷 상세 · 세탁 정보" onClose={() => { setDetail(null); setDetailLaundry(null); }} wide>
      <div className="detail-hero">
        <Product item={detail} />
        <div>
          <span className="pill">{detail.owned ? '내 옷장' : '구매 후보'}</span>
          <h2>{detail.name}</h2>
          <p>{detail.category} · {detail.pattern}{detail.material ? ` · ${detail.material}` : ''}</p>
          {(detail.lastWornAt || (detail.wearCount || 0) > 0) && <p className="subtle">{formatLastWorn(detail.lastWornAt)} · 세탁 전 {detail.wearCount || 0}회 착용</p>}
        </div>
      </div>
      <label>옷 이름<input value={detail.name} onChange={e => setDetail({ ...detail, name: e.target.value })} /></label>
      <div className="form-row">
        <label>종류<select value={detail.category} onChange={e => setDetail({ ...detail, category: e.target.value as Category })}>{CATEGORIES.map(c => <option key={c}>{c}</option>)}</select></label>
        <label>패턴<select value={detail.pattern} onChange={e => setDetail({ ...detail, pattern: e.target.value })}>{PATTERNS.map(p => <option key={p}>{p}</option>)}</select></label>
      </div>
      <div className="form-row">
        <label>소재<input placeholder="예: 면 100%, 울 혼방 니트" value={detail.material || ''} onChange={e => setDetail({ ...detail, material: e.target.value })} /></label>
        <label>준비 상태<select value={detail.status} onChange={e => setDetail({ ...detail, status: e.target.value as Garment['status'] })}>{CARE.map(c => <option key={c}>{c}</option>)}</select></label>
      </div>
      <div className="form-row">
        <label>핏 · 기장 느낌
          <select value={detail.fitStyle || 'regular'} onChange={e => setDetail({ ...detail, fitStyle: e.target.value as FitStyle })}>
            <option value="crop">크롭</option>
            <option value="slim">슬림핏</option>
            <option value="regular">정핏</option>
            <option value="semi_over">세미오버</option>
            <option value="oversized">오버핏</option>
            <option value="wide">와이드</option>
          </select>
        </label>
        <label>사이즈 / 총장(cm)
          <div style={{ display: 'flex', gap: 6 }}>
            <input style={{ width: '44%' }} placeholder="예: L" value={detail.sizeLabel || ''} onChange={e => setDetail({ ...detail, sizeLabel: e.target.value })} />
            <input
              style={{ width: '56%' }}
              type="number"
              placeholder="총장 cm"
              value={detail.measurements?.length ?? ''}
              onChange={e => setDetail({
                ...detail,
                measurements: { ...(detail.measurements || {}), length: Number(e.target.value) || 0 },
              })}
            />
          </div>
        </label>
      </div>
      {detail.designFeatures && detail.designFeatures.length > 0 && (
        <div className="scan-feature-chips" style={{ marginBottom: 8 }}>
          <span>인식된 디자인 특색</span>
          <div>{detail.designFeatures.map(f => <em key={f}>{f}</em>)}</div>
        </div>
      )}
      <label>세탁 한 줄 팁<input placeholder="예: 울코스 30°C · 뉘어서 건조" value={detail.careTip || ''} onChange={e => setDetail({ ...detail, careTip: e.target.value })} /></label>
      <label>색상 태그<div className="color-picks">{Object.entries(COLORS).map(([c, hex]) => <button key={c} className={detail.colors.includes(c) ? 'active' : ''} onClick={() => setDetail({ ...detail, colors: detail.colors.includes(c) ? detail.colors.filter(x => x !== c) : [...detail.colors, c], hex: detail.colors.includes(c) ? detail.hex : hex })}><i style={{ background: hex }} />{c}</button>)}</div></label>
      {detail.status !== '사용 가능' && <label>준비 완료 예정<input type="datetime-local" value={detail.readyAt || ''} onChange={e => setDetail({ ...detail, readyAt: e.target.value })} /></label>}
      <div className="detail-laundry-box">
        <div className="button-row">
          <button className="btn secondary small" onClick={() => { const tid = detail.id; setDetail(null); setScanModal({ tab: 'care', targetId: tid }); }}>
            <Tag size={13} /> 세탁 택 스캔
          </button>
          <button className="btn secondary small" disabled={detailLaundryBusy} onClick={() => enrichDetailGarment(detail)}>
            {detailLaundryBusy ? <Loader2 size={13} className="spin" /> : <Sparkles size={14} />} 옷 이미지 · 세탁법 자동 채우기
          </button>
          <button className="btn secondary small" disabled={detailLaundryBusy} onClick={() => analyzeSingleItemLaundry(detail)}>
            {detailLaundryBusy ? <Loader2 size={13} className="spin" /> : <WashingMachine size={14} />} 이 옷 맞춤 세탁법 분석
          </button>
        </div>
        {(detailLaundry || detail.careDetail) && (() => {
          const spec = detailLaundry || {
            id: detail.id, name: detail.name, material: detail.material || '소재 정보',
            ...detail.careDetail!,
          };
          return <div className="laundry-spec-card">
            <div className="laundry-spec-head">
              <strong>{spec.name}</strong>
              <span>{detail.careDetail?.source || spec.material}</span>
            </div>
            <div className="laundry-spec-grid">
              <div><small>세탁 코스</small><b>{spec.course}</b></div>
              <div><small>물 온도</small><b>{spec.temp}</b></div>
              <div><small>추천 세제</small><b>{spec.detergent}</b></div>
              <div><small>건조법</small><b>{spec.drying}</b></div>
            </div>
            {spec.tip && <p className="laundry-spec-tip"><Info size={13} />{spec.tip}</p>}
          </div>;
        })()}
      </div>
      <div className="button-row">
        <button className="btn primary" onClick={() => { setState(s => ({ ...s, items: s.items.map(g => g.id === detail.id ? detail : g) })); setDetail(null); setDetailLaundry(null); notify('의류 정보를 수정했어요.'); }}><Check size={16} /> 변경 저장</button>
        <button className="btn secondary" onClick={() => { if (!detail.owned) { setShopTryOn({ item: detail }); setDetail(null); setDetailLaundry(null); go('shop'); return; } equipGarmentOnMannequin(detail); setDetail(null); setDetailLaundry(null); go('closet'); }}>3D 마네킹에 입히기</button>
        <button className="icon-button danger" aria-label="의류 삭제" onClick={() => { if (state.plans.some(p => p.ids.includes(detail.id))) { notify('예약된 의류예요. 일정 예약을 먼저 취소해 주세요.'); return; } setState(s => ({ ...s, items: s.items.filter(g => g.id !== detail.id), liked: s.liked.filter(id => id !== detail.id) })); if (fixed === detail.id) setFixed(''); setSelectedIds(null); setDetail(null); setDetailLaundry(null); notify('옷장에서 삭제했어요.'); }}><Trash2 size={17} /></button>
      </div>
    </Modal>}

    {modal === 'settings' && <Modal title="FITSCENE 설정 및 데이터 관리" onClose={() => setModal(null)} wide>
      <div className="settings-intro"><span className="profile-circle">Y</span><div><h3>AI 보이스 · 데이터 백업 설정</h3><p>내 옷장, 착용 기록, 빨래통, 체형, 취향 데이터는 이 브라우저에 안전하게 저장돼요.</p></div></div>
      <div className="form-row">
        <label>보이스 선택
          <select value={voiceGender} onChange={e => setVoiceGender(e.target.value as VoiceGender)}>
            <option value="male">남성 목소리 · 차분하고 또렷한 톤</option>
            <option value="female">여성 목소리 · 자연스럽고 명료한 톤</option>
          </select>
        </label>
        <label>기본 날씨 지역
          <select value={city} onChange={e => setCity(e.target.value)}><option>서울</option><option>부산</option><option>제주</option></select>
        </label>
      </div>
      <div className="feature-status">
        <h3>서비스 연결 상태</h3>
        <p><CheckCircle2 size={15} /> <b>의류·소재 자동 분석</b>: {yoloReady ? '활성화됨' : '로컬 서버 연결 필요'}</p>
        <p><CheckCircle2 size={15} /> <b>보이스 코디 · 최저가 · 세탁 가이드</b>: {llmStatus.ready ? '실시간 음성 · 스타일 분석 활성' : '기본 분석 모드'}</p>
      </div>
      <div className="settings-gpu-card">
        <div className="settings-gpu-head">
          <div>
            <h3>외부 고화질 3D · 가상 피팅 서버 (선택)</h3>
            <p className="subtle">무료 Google Colab GPU 터널 주소를 넣으면 고화질 정밀 물리 드레이핑을 더 빠르게 실행해요. 비워 두면 로컬 PC에서 자동으로 실행돼요.</p>
          </div>
          {gpuTestStatus && (
            <span className={`gpu-status-badge ${gpuTestStatus.connected ? 'ok' : 'idle'}`}>
              {gpuTestStatus.connected ? `연결됨${gpuTestStatus.gpu_name ? ` · ${gpuTestStatus.gpu_name}` : ''}` : '로컬 자동 모드'}
            </span>
          )}
        </div>
        <div className="settings-gpu-row">
          <input
            type="url"
            aria-label="외부 고화질 서버 주소"
            placeholder="https://xxxx.trycloudflare.com"
            value={colabGpuUrl}
            onChange={e => setColabGpuUrl(e.target.value)}
          />
          <button
            type="button"
            className="btn secondary small"
            onClick={() => {
              setSavedColabGpuUrl(colabGpuUrl);
              notify(colabGpuUrl.trim() ? '외부 고화질 서버 주소를 저장했어요.' : '외부 서버 주소를 비웠어요.');
            }}
          >
            저장
          </button>
          <button
            type="button"
            className="btn primary small"
            disabled={gpuTesting}
            onClick={async () => {
              setSavedColabGpuUrl(colabGpuUrl);
              setGpuTesting(true);
              try {
                const r = await fetch('/api/gpu/test', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ gpu_url: colabGpuUrl.trim() }),
                });
                const d = await r.json();
                setGpuTestStatus(d);
                notify(d.message || '연결 상태를 확인했어요.');
              } catch {
                setGpuTestStatus({ connected: false, configured: Boolean(colabGpuUrl.trim()), message: '서버 연결 확인에 실패했어요. 로컬 모드로 실행돼요.' });
              } finally {
                setGpuTesting(false);
              }
            }}
          >
            {gpuTesting ? <Loader2 size={13} className="spin" /> : <Check size={13} />} 연결 테스트
          </button>
        </div>
        {gpuTestStatus?.message && <small className="settings-gpu-msg">{gpuTestStatus.message}</small>}
      </div>
      <div className="data-settings">
        <div><h3>내 데이터 관리</h3><p>언제든 JSON 파일로 백업하고 복원할 수 있어요.</p></div>
        <div className="button-row">
          <button className="btn secondary small" onClick={exportData}><Download size={15} /> 백업 저장</button>
          <button className="btn secondary small" onClick={() => importFile.current?.click()}><Upload size={15} /> 백업 복원</button>
          <input type="file" accept="application/json" hidden ref={importFile} onChange={e => { importData(e.target.files?.[0]); e.target.value = ''; }} />
        </div>
      </div>
      <button className="text-button danger" onClick={() => { if (window.confirm('등록 사진, 옷장, 일정, 취향을 모두 지우고 샘플로 돌아갈까요?')) { setState(initialState()); setSelectedIds(null); setFixed(''); setLaundryGuide(null); notify('이 브라우저의 데이터를 초기화했어요.'); } }}><Trash2 size={14} /> 내 데이터 삭제·샘플로 초기화</button>
    </Modal>}

    {cameraOn && <Modal title="옷 사진 촬영" onClose={stopCamera}><video className="camera-video" autoPlay playsInline muted ref={video} /><button className="btn primary full" onClick={takePicture}><Camera size={18} /> 촬영하기</button></Modal>}
  </div>;
}

function Modal({ title, onClose, children, wide = false }: { title: string; onClose: () => void; children: React.ReactNode; wide?: boolean }) {
  const panel = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const before = document.activeElement as HTMLElement | null;
    panel.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Tab') return;
      const xs = Array.from(panel.current?.querySelectorAll<HTMLElement>('button:not(:disabled),input:not([type=hidden]),select,textarea,[tabindex="0"]') || []);
      if (!xs.length) return;
      if (e.shiftKey && document.activeElement === xs[0]) { e.preventDefault(); xs[xs.length - 1].focus(); }
      else if (!e.shiftKey && document.activeElement === xs[xs.length - 1]) { e.preventDefault(); xs[0].focus(); }
    };
    document.addEventListener('keydown', onKey);
    const overflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => { document.removeEventListener('keydown', onKey); document.body.style.overflow = overflow; before?.focus(); };
  }, []);
  return <div className="modal-backdrop" onMouseDown={e => { if (e.target === e.currentTarget) onClose(); }}><div ref={panel} tabIndex={-1} className={`modal ${wide ? 'wide' : ''}`} role="dialog" aria-modal="true" aria-label={title}><div className="modal-heading"><h2>{title}</h2><button className="icon-button" aria-label="닫기" onClick={onClose}><X size={21} /></button></div>{children}</div></div>;
}

createRoot(document.getElementById('root')!).render(<App />);
