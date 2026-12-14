import type { GeneratedFace, FacePhotos } from './face/types';
export type Category = '긴팔' | '반팔' | '긴바지' | '반바지' | '치마' | '아우터' | '신발';
export type Care = '사용 가능' | '세탁 대기' | '세탁 중' | '건조 중';
export type RuleCategory = '날씨' | '목적' | '색상·패턴' | '스타일 요청' | '취향';
export interface StyleIntent {
  prompt: string;
  purpose?: string | null;
  preferredColors: string[];
  avoidColors: string[];
  preferredPatterns: string[];
  avoidPatterns: string[];
  warmthBias: 'warm' | 'cool' | 'neutral';
  preferOuter: boolean | null;
  stylistComment: string;
  engine?: string;
}
export interface PreferenceAdjustment {
  feature: string;
  delta: number;
  label: string;
  reason: string;
}
export type FittingSlot = '상의' | '하의' | '아우터' | '신발';
export interface FittingAction {
  op: 'equip' | 'remove' | 'set_scene' | 'set_accessory' | 'add_garment' | 'set_laundry';
  slot?: FittingSlot;
  garment_id?: string;
  garment?: Partial<Garment>;
  equip_now?: boolean;
  in_laundry?: boolean;
  scene?: 'studio' | 'cafe';
  kind?: 'glasses' | 'hat' | 'bag';
  value?: string;
  reason?: string;
}
export interface FittingChange {
  kind: 'garment' | 'scene' | 'accessory' | 'wardrobe';
  label: string;
  detail: string;
  reason?: string;
}
export interface Box { x: number; y: number; w: number; h: number }
export interface CareDetail {
  course: string;
  temp: string;
  detergent: string;
  drying: string;
  tip: string;
  source?: string;
}
export type FitStyle = 'crop' | 'slim' | 'regular' | 'semi_over' | 'oversized' | 'wide';
export interface GarmentSizeEntry {
  size: string;
  measurements: Record<string, number>;
}
export interface Garment {
  id: string; name: string; category: Category; colors: string[]; hex: string;
  pattern: string; warmth: number; status: Care; owned: boolean;
  sprite?: number; image?: string; box?: Box; source?: string; readyAt?: string;
  lastWornAt?: string; wearCount?: number; material?: string; careTip?: string;
  careDetail?: CareDetail; imageSource?: string;
  sizeLabel?: string;
  measurements?: Record<string, number>;
  sizeChart?: GarmentSizeEntry[];
  fitStyle?: FitStyle;
  designFeatures?: string[];
  careSymbols?: string[];
  receiptStore?: string;
  purchasedAt?: string;
  price?: number;
}
export interface RuleHit { category: RuleCategory; rule: string; delta: number; reason?: string }
export interface Outfit {
  id: string; ids: string[]; score: number; ruleScore: number; preferenceScore: number;
  reasons: string[]; breakdown: RuleHit[]; label: string;
}
export interface Plan { id: string; title: string; date: string; time: string; purpose: string; ids: string[] }
export interface Feedback { id: string; date: string; ids: string[]; kind: '선택' | '순위' | '착용'; note: string }
export interface CharacterStyle {
  gender?: 'neutral' | 'masculine' | 'feminine';
  faceShape?: 'oval' | 'slim' | 'round' | 'angular';
  eyeStyle?: 'natural' | 'sharp' | 'gentle' | 'wide';
  eyeColor?: string;
  browStyle?: 'natural' | 'thick' | 'arched' | 'soft';
  noseStyle?: 'standard' | 'slim' | 'button';
  mouthStyle?: 'neutral' | 'smile' | 'chic';
  lipColor?: string;
  blush?: boolean;
  hairPreset?: 'two-block' | 'comma' | 'parted' | 'bob' | 'long' | 'ponytail' | 'buzz' | 'none';
  glasses?: 'none' | 'round' | 'square' | 'sunglasses';
  hat?: 'none' | 'cap' | 'beanie' | 'beret';
  earring?: 'none' | 'stud' | 'hoop';
  bag?: 'none' | 'crossbody' | 'tote';
}
export interface CustomAvatarModel {
  name: string;
  dataUrl: string;
  tintClothes?: boolean;
}
export interface BodyFitProfile {
  heightCm: number;
  weightKg: number;
  gender: 'male' | 'female' | 'unisex';
  shoulderType: 'narrow' | 'normal' | 'broad';
  lowerBody: 'slim' | 'normal' | 'athletic';
  fitPref: 'fitted' | 'regular' | 'semi_over' | 'oversized';
  referenceGarment?: string;
  torsoLegRatio?: number;
  customInseamCm?: number;
  hairId?: string;
  avatarId?: string;
}
export interface Profile {
  height: number; shoulder: number; build: number; skin: string; hair: string;
  face?: string; generatedFace?: GeneratedFace; facePhotos?: FacePhotos;
  hairStyle?: 'short'|'long'|'none';
  character?: CharacterStyle;
  customModel?: CustomAvatarModel;
  avatar2d?: string;
  vtonUrl?: string;
  voiceGender?: 'male' | 'female';
  bodyFit?: BodyFitProfile;
}
export interface State {
  version: number; items: Garment[]; plans: Plan[]; preferences: Record<string, number>;
  feedback: Feedback[]; liked: string[]; profile: Profile; closetImage: string;
}
export interface Context { date: string; purpose: string; temperature: number; rainy: boolean; fixed?: string; time?:string; intent?: StyleIntent }
export const CATEGORIES: Category[] = ['긴팔', '반팔', '긴바지', '반바지', '치마', '아우터', '신발'];
export const COLORS: Record<string,string> = { '파란 계열':'#263953', '빨간 계열':'#9c4b43', '초록 계열':'#77816a', '베이지':'#c9b895', '흰색':'#efeee6', '검정':'#303337', '회색':'#93948e', '분홍 계열':'#ce9ca5' };
export const PATTERNS = ['무지', '체크', '줄무늬', '도트', '꽃무늬', '그래픽'];
export const CARE: Care[] = ['사용 가능', '세탁 대기', '세탁 중', '건조 중'];
const NEUTRALS = new Set(['흰색', '베이지', '검정', '회색']);
const DARK_TONES = new Set(['검정', '파란 계열', '회색']);
const HARMONY_PAIRS: [string, string][] = [
  ['파란 계열', '베이지'], ['파란 계열', '흰색'], ['파란 계열', '회색'],
  ['초록 계열', '베이지'], ['초록 계열', '흰색'], ['초록 계열', '검정'],
  ['빨간 계열', '베이지'], ['빨간 계열', '흰색'], ['빨간 계열', '검정'], ['빨간 계열', '파란 계열'],
  ['분홍 계열', '흰색'], ['분홍 계열', '회색'], ['분홍 계열', '파란 계열'], ['분홍 계열', '베이지'],
];
export function day(offset = 0) { const d = new Date(); d.setDate(d.getDate()+offset); return `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,'0')}-${String(d.getDate()).padStart(2,'0')}` }
export const uid = () => crypto.randomUUID();
const seed = [
  ['navy-shirt','남색 체크 셔츠','긴팔', ['파란 계열','검정'], '#263953','체크',2,0,{x:22,y:15,w:20,h:47}],
  ['white-tee','화이트 코튼 티셔츠','반팔',['흰색'],'#eeede5','무지',1,1,{x:4,y:16,w:18,h:46}],
  ['cream-knit','아이보리 니트','긴팔',['흰색','베이지'],'#e1d7bc','무지',3,2,{x:42,y:15,w:19,h:47}],
  ['red-shirt','브릭 체크 셔츠','긴팔',['빨간 계열','흰색'],'#96483d','체크',2,3,{x:61,y:15,w:19,h:47}],
  ['beige-pants','베이지 와이드 팬츠','긴바지',['베이지'],'#c8b894','무지',2,4,{x:68,y:74,w:29,h:16}],
  ['blue-jeans','클래식 블루 데님','긴바지',['파란 계열'],'#6486a0','무지',2,5,{x:19,y:76,w:27,h:16}],
  ['navy-pants','네이비 슬랙스','긴바지',['파란 계열','검정'],'#303b4c','무지',2,6,{x:46,y:75,w:22,h:17}],
  ['black-shorts','블랙 쇼츠','반바지',['검정'],'#303337','무지',1,7,undefined],
  ['navy-skirt','네이비 A라인 스커트','치마',['파란 계열'],'#303b4c','무지',2,8,undefined],
  ['white-shoes','화이트 스니커즈','신발',['흰색'],'#efeee6','무지',1,9,{x:3,y:77,w:14,h:13}],
  ['sage-jacket','세이지 코튼 재킷','아우터',['초록 계열'],'#7e8972','무지',3,10,{x:80,y:15,w:18,h:47}],
  ['cream-blazer','크림 테일러드 재킷','아우터',['베이지','흰색'],'#ddd0b4','무지',3,11,undefined],
] as const;
const SEED_CARE: Record<string, [string, string]> = {
  'navy-shirt': ['면 100%', '찬물 약세탁 · 어두운 옷끼리 분리 세탁 후 옷걸이 건조'],
  'white-tee': ['코튼 100%', '흰색 단독 30°C 세탁 · 건조기 저온 또는 자연 건조'],
  'cream-knit': ['울 혼방 니트', '울코스 30°C 중성세제 · 세탁망 사용 후 뉘어서 건조'],
  'red-shirt': ['면 체크 원단', '이염 주의 · 어두운/유색 옷과 분리해 찬물 세탁'],
  'beige-pants': ['코튼 트윌', '밝은 색끼리 30°C 표준 세탁 · 뒤집어 자연 건조'],
  'blue-jeans': ['코튼 데님', '물빠짐 주의 · 지퍼 잠그고 뒤집어 단독 찬물 세탁'],
  'navy-pants': ['폴리·레이온 혼방', '어두운 색끼리 세탁망 울코스 · 구김 방지로 걸어서 건조'],
  'black-shorts': ['면·나일론 혼방', '어두운 옷끼리 30°C 일반 세탁'],
  'navy-skirt': ['폴리 혼방', '세탁망 약세탁 · 옷걸이에 집게로 펴서 건조'],
  'white-shoes': ['합성가죽·캔버스', '물세탁 대신 중성세제 젖은 천으로 닦아 그늘 건조'],
  'sage-jacket': ['코튼 캔버스', '부분 오염 닦기 또는 드라이클리닝·찬물 단독 울코스'],
  'cream-blazer': ['울·폴리 테일러드', '형태 유지를 위해 드라이클리닝 권장'],
};
export function initialState(): State {
  return { version:1, items:seed.map((r)=>({id:r[0],name:r[1],category:r[2],colors:[...r[3]],hex:r[4],pattern:r[5],warmth:r[6],sprite:r[7],box:r[8],status:'사용 가능',owned:r[0]!=='cream-blazer',source:r[8]?'/assets/closet.png':undefined,wearCount:0,material:SEED_CARE[r[0]]?.[0],careTip:SEED_CARE[r[0]]?.[1]})), plans:[], preferences:{}, feedback:[], liked:[], profile:{height:170,shoulder:1,build:1,skin:'#d6b397',hair:'#302b27',voiceGender:'male'}, closetImage:'/assets/closet.png' };
}
export function dateOffset(baseDate: string, offsetDays: number): string {
  const d = new Date(baseDate + 'T12:00:00');
  d.setDate(d.getDate() + offsetDays);
  return `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,'0')}-${String(d.getDate()).padStart(2,'0')}`;
}
export function formatLastWorn(lastWornAt?: string, todayStr = day()): string {
  if (!lastWornAt) return '';
  const diff = Math.round((new Date(todayStr + 'T12:00:00').getTime() - new Date(lastWornAt + 'T12:00:00').getTime()) / 86400000);
  if (diff <= 0) return '오늘 입음';
  if (diff === 1) return '어제 입음';
  return `${diff}일 전 입음`;
}
export function markWornToday(state: State, ids: string[], todayStr = day(), recordFeedback = false): State {
  const target = new Set(ids);
  const items = state.items.map(g => target.has(g.id)
    ? { ...g, lastWornAt: todayStr, wearCount: (g.wearCount || 0) + 1 }
    : g
  );
  const nextState: State = { ...state, items };
  if (recordFeedback && ids.length) {
    const names = items.filter(g => target.has(g.id)).map(g => g.name).join(' · ');
    return learn(nextState, ids, 0.5, `오늘 착용: ${names}`, '착용');
  }
  return nextState;
}
export function toggleLaundryBasket(state: State, id: string): State {
  return {
    ...state,
    items: state.items.map(g => {
      if (g.id !== id) return g;
      if (g.status === '사용 가능') {
        return { ...g, status: '세탁 대기' as const };
      }
      return { ...g, status: '사용 가능' as const, wearCount: 0, readyAt: undefined };
    }),
  };
}
export function completeLaundryBatch(state: State, ids: string[]): State {
  const target = new Set(ids);
  return {
    ...state,
    items: state.items.map(g => target.has(g.id)
      ? { ...g, status: '사용 가능' as const, wearCount: 0, readyAt: undefined }
      : g
    ),
  };
}
export function features(g: Garment) { return [...g.colors.map(c=>'color:'+c), 'pattern:'+g.pattern, 'category:'+g.category] }
export function learn(state: State, ids: string[], strength=1, note='선택한 코디의 색상·패턴을 다음 추천에 반영', kind:Feedback['kind']='선택'): State {
  const preferences={...state.preferences};
  for(const g of state.items.filter(g=>ids.includes(g.id))) for(const f of features(g)) preferences[f]=Math.max(-6,Math.min(6,(preferences[f]||0)+strength));
  return {...state,preferences,feedback:[{id:uid(),date:new Date().toISOString(),ids,kind,note},...state.feedback].slice(0,100)};
}
export function applyPreferenceAdjustments(state: State, adjustments: PreferenceAdjustment[], ids: string[], note: string): State {
  const preferences={...state.preferences};
  for(const adj of adjustments){
    if(!adj.feature)continue;
    preferences[adj.feature]=Math.max(-6,Math.min(6,Math.round(((preferences[adj.feature]||0)+adj.delta)*10)/10));
  }
  return {...state,preferences,feedback:[{id:uid(),date:new Date().toISOString(),ids,kind:'착용' as const,note},...state.feedback].slice(0,100)};
}
export function conflicts(g: Garment, context: Context, plans: Plan[]): string[] {
  const notes:string[]=[];
  if(!g.owned) notes.push('아직 구매하지 않은 의류');
  if(g.status!=='사용 가능') {
    if(!g.readyAt || new Date(g.readyAt).getTime()>new Date(context.date+'T'+(context.time||'08:00')+':00').getTime()) notes.push(g.status);
  }
  for(const p of plans.filter(p=>p.ids.includes(g.id))) {
    if(p.date===context.date&&g.category!=='신발'&&g.category!=='아우터') notes.push(`${p.title}에 예약됨`);
    const gap=(new Date(p.date+'T12:00:00').getTime()-new Date(context.date+'T12:00:00').getTime())/86400000;
    if(gap>0&&gap<=1&&g.category!=='신발'&&g.category!=='아우터') notes.push(`다음 날 ${p.title}에 필요한 옷`);
  }
  return [...new Set(notes)];
}
function hasHarmonyPair(top: Garment, bottom: Garment, outer?: Garment): boolean {
  const allColors = [top.colors, bottom.colors, ...(outer ? [outer.colors] : [])];
  for (let i = 0; i < allColors.length; i++) {
    for (let j = i + 1; j < allColors.length; j++) {
      for (const a of allColors[i]) {
        for (const b of allColors[j]) {
          if (HARMONY_PAIRS.some(([x, y]) => (x === a && y === b) || (x === b && y === a))) return true;
        }
      }
    }
  }
  return false;
}
function evaluateRules(gs: Garment[], top: Garment, bottom: Garment, shoe: Garment, outer: Garment | undefined, context: Context, hasYesterdayWorn = false): RuleHit[] {
  const hits: RuleHit[] = [];
  const add = (category: RuleCategory, rule: string, delta: number, reason?: string) => {
    if (delta !== 0) hits.push({ category, rule, delta, reason });
  };

  // 0. 최근 착용·세탁 주기 자동 회피 규칙
  const yesterday = dateOffset(context.date, -1);
  const repeatedYesterday = [top, bottom].some(g => g.lastWornAt === yesterday);
  if (repeatedYesterday) {
    add('목적', '어제 입은 옷 연속 착용 감점', -24);
  } else if (hasYesterdayWorn) {
    add('목적', '어제 입은 옷 자동 회피', 4, '어제 입은 옷과 겹치지 않게 새 조합으로 골랐어요');
  }
  if ((top.wearCount || 0) >= 3 || (bottom.wearCount || 0) >= 3) {
    add('목적', '세탁 권장 착용 횟수 감점', -6);
  }

  // 1. 색상·패턴 조화 규칙 (Color & Pattern Harmony)
  const palette = new Set(gs.flatMap(g => g.colors));
  if (palette.size <= 3) {
    add('색상·패턴', '3색 이내 컬러 밸런스', 6, `전체 색상을 ${palette.size}가지로 줄여 깔끔하게 맞췄어요`);
  } else if (palette.size >= 5) {
    add('색상·패턴', '색상 과다 감점', -10);
  }
  if (bottom.colors.some(c => NEUTRALS.has(c))) {
    add('색상·패턴', '무채색·뉴트럴 하의 균형', 7, '차분한 하의로 상의의 색과 패턴을 살렸어요');
  }
  if (hasHarmonyPair(top, bottom, outer)) {
    add('색상·패턴', '상·하의 배색 조화', 5, '서로 어울리는 색상 조합으로 균형을 맞췄어요');
  }
  const patterned = gs.filter(g => g.pattern !== '무지');
  if (patterned.length === 1 && bottom.pattern === '무지') {
    add('색상·패턴', '단일 패턴 포인트', 7, '패턴은 한 곳에만, 균형 있게');
  } else if (top.pattern !== '무지' && bottom.pattern !== '무지') {
    add('색상·패턴', '상·하의 패턴 중복 감점', -14);
  } else if (outer && top.pattern !== '무지' && outer.pattern !== '무지') {
    add('색상·패턴', '상의·아우터 패턴 중복 감점', -10);
  }

  // 2. 날씨·기온·강수 규칙 (Weather & Layering)
  const t = context.temperature;
  if (t < 12) {
    if (top.category === '긴팔') add('날씨', '저온 긴팔 우선', 10, `${t}°C 기온에 맞춰 보온성 있는 긴 소매를 골랐어요`);
    if (top.category === '반팔') add('날씨', '저온 반팔 감점', -18);
    if (top.warmth >= 3) add('날씨', '한파 보온성 가점', 8, '쌀쌀한 날씨에 맞춰 도톰한 상의를 선택했어요');
    if (bottom.category === '반바지') add('날씨', '저온 반바지 제한', -30);
    if (outer) add('날씨', '저온 아우터 레이어링', 10, '추운 기온에 맞춰 아우터를 더했어요');
  } else if (t < 20) {
    if (top.category === '긴팔') add('날씨', '간절기 긴팔 적합', 8, `${t}°C에 맞춰 긴 소매를 골랐어요`);
    if (t < 16 && bottom.category === '반바지') add('날씨', '쌀쌀한 날 반바지 감점', -25);
    if (outer && t < 17) add('날씨', '아우터 보온 레이어링', 6, '기온에 맞춰 아우터를 더했어요');
  } else if (t < 23) {
    if (top.warmth <= 2) add('날씨', '쾌적 기온 적정 두께', 4);
    if (top.warmth >= 3) add('날씨', '온화한 날 두꺼운 옷 감점', -6);
  } else {
    if (top.category === '반팔') add('날씨', '고온 반팔 적합', t >= 26 ? 14 : 9, '더운 날에도 가볍게 입을 수 있어요');
    if (t >= 26 && top.category === '긴팔') add('날씨', '무더위 긴팔 감점', -10);
    if (top.warmth === 1) add('날씨', '가벼운 두께 우대', 4);
    if (top.warmth >= 3) add('날씨', '더운 날 고보온 감점', -18);
    if (t >= 26 && bottom.category === '반바지') add('날씨', '무더위 반바지 가점', 6, '높은 기온에 시원한 하의를 맞췄어요');
  }
  if (context.rainy) {
    if (bottom.category === '긴바지' && bottom.colors.some(c => c === '베이지' || c === '흰색')) {
      add('날씨', '우천 밝은 긴바지 오염 주의', -8);
    } else if (bottom.colors.some(c => DARK_TONES.has(c))) {
      add('날씨', '우천 어두운 하의 추천', 5, '비 오는 날 오염 부담이 적은 하의로 골랐어요');
    }
    if (shoe.colors.includes('흰색') && shoe.colors.length === 1) {
      add('날씨', '우천 밝은 신발 주의', -3);
    }
  }

  // 3. T.P.O 목적 규칙 (Purpose Rules)
  if (context.purpose === '면접·업무') {
    const isNeatBottom = (bottom.category === '긴바지' || bottom.category === '치마') && bottom.pattern === '무지' && bottom.colors.some(c => NEUTRALS.has(c) || c === '파란 계열');
    if (bottom.name.includes('슬랙스')) {
      add('목적', '격식 슬랙스 우대', 12, '단정한 슬랙스로 격식을 맞췄어요');
    } else if (isNeatBottom) {
      add('목적', '단정한 무지 하의', 7, '업무 상황에 어울리는 단정한 하의를 골랐어요');
    }
    if (bottom.category === '반바지') add('목적', '업무 반바지 부적합', -35);
    if (['꽃무늬', '그래픽', '도트'].includes(top.pattern)) add('목적', '화려한 패턴 감점', -12);
    if (outer) add('목적', '업무 아우터 격식', 8, '아우터로 단정한 인상을 더했어요');
  } else if (context.purpose === '카페·일상') {
    const hasPoint = top.pattern !== '무지' || !top.colors.every(c => NEUTRALS.has(c));
    if (hasPoint && bottom.colors.some(c => NEUTRALS.has(c) || c === '파란 계열')) {
      add('목적', '일상 포인트 균형', 5, '카페·일상 약속에 부담 없는 깔끔한 조합이에요');
    }
  } else if (context.purpose === '데이트·약속') {
    const warmOrAccent = gs.some(g => g.colors.some(c => ['베이지', '분홍 계열', '빨간 계열', '파란 계열'].includes(c)) || g.pattern === '체크');
    if (warmOrAccent && palette.size <= 3) {
      add('목적', '약속 포인트 스타일', 7, '약속 분위기에 어울리는 포인트 조합으로 맞췄어요');
    }
    if (bottom.category === '치마' || top.warmth === 3) add('목적', '부드러운 실루엣 가점', 4);
  } else if (context.purpose === '스포츠·산책') {
    if (top.category === '반팔' || top.warmth <= 2) add('목적', '활동성 상의', 5, '움직이기 편한 가벼운 조합으로 골랐어요');
    if (bottom.category === '치마') add('목적', '산책 치마 감점', -14);
    if (outer && outer.name.includes('테일러드')) add('목적', '격식 아우터 감점', -6);
  } else if (context.purpose === '여행·나들이') {
    if (bottom.category === '긴바지' || bottom.category === '반바지') {
      add('목적', '이동 편의 하의', 5, '이동이 많은 일정에 편하고 실용적인 조합이에요');
    }
    if (outer && t < 21) add('목적', '일교차 대응 레이어드', 5, '일정 중 기온 변화에 대비해 아우터를 포함했어요');
  }

  // 4. 자연어 AI 스타일 요청 규칙 (Style Intent)
  const intent = context.intent;
  if (intent) {
    if (intent.preferredColors.length) {
      const matched = gs.some(g => g.colors.some(c => intent.preferredColors.includes(c)));
      if (matched) add('스타일 요청', '요청 색상 반영', 11, `요청하신 ${intent.preferredColors.join('·')} 톤을 중심에 맞췄어요`);
    }
    if (intent.avoidColors.length) {
      const hasAvoid = gs.some(g => g.colors.some(c => intent.avoidColors.includes(c)));
      if (hasAvoid) add('스타일 요청', '제외 색상 감점', -22);
    }
    if (intent.preferredPatterns.length) {
      const matched = gs.some(g => intent.preferredPatterns.includes(g.pattern));
      if (matched) add('스타일 요청', '요청 패턴 반영', 8, `원하신 ${intent.preferredPatterns.join('·')} 무드를 반영했어요`);
    }
    if (intent.avoidPatterns.length) {
      const hasAvoid = gs.some(g => intent.avoidPatterns.includes(g.pattern));
      if (hasAvoid) add('스타일 요청', '제외 패턴 감점', -18);
    }
    if (intent.warmthBias === 'warm') {
      if (top.category === '긴팔' || top.warmth >= 3 || outer) add('스타일 요청', '따뜻한 착장 보정', 10, '따뜻하게 입을 수 있는 조합으로 골랐어요');
      if (bottom.category === '반바지') add('스타일 요청', '따뜻한 요청 반바지 감점', -18);
    } else if (intent.warmthBias === 'cool') {
      if (top.category === '반팔' || top.warmth === 1) add('스타일 요청', '가벼운 착장 보정', 10, '가볍고 시원하게 입기 좋은 조합이에요');
      if (top.warmth >= 3) add('스타일 요청', '시원한 요청 두꺼운 상의 감점', -14);
    }
    if (intent.preferOuter === true && outer) add('스타일 요청', '아우터 레이어드 반영', 9, '요청하신 아우터 레이어드를 포함했어요');
    if (intent.preferOuter === false && outer) add('스타일 요청', '아우터 제외 요청', -16);
  }

  return hits;
}
export function recommend(
  state: State,
  context: Context,
  options:{candidate?:Garment; ignoreReservations?:boolean; usePreferences?:boolean}={}
): Outfit[] {
  const usePrefs = options.usePreferences !== false;
  const available=state.items.filter(g=>g.owned&&conflicts(g,context,options.ignoreReservations?[]:state.plans).length===0);
  if(options.candidate) available.push(options.candidate);
  const tops=available.filter(g=>g.category==='긴팔'||g.category==='반팔');
  const bottoms=available.filter(g=>['긴바지','반바지','치마'].includes(g.category));
  const shoes=available.filter(g=>g.category==='신발');
  const outers=available.filter(g=>g.category==='아우터');
  const yesterdayStr=dateOffset(context.date,-1);
  const hasYesterdayWorn=available.some(g=>(g.category!=='신발'&&g.category!=='아우터')&&g.lastWornAt===yesterdayStr);
  const results:Outfit[]=[];
  for(const top of tops) for(const bottom of bottoms) for(const shoe of shoes) {
    const wantOuter = context.intent?.preferOuter === true || context.intent?.warmthBias === 'warm';
    const noOuter = context.intent?.preferOuter === false;
    const outerChoices: (Garment|undefined)[]=noOuter?[undefined]:(wantOuter||context.temperature<17?outers:(context.temperature<=20&&context.rainy&&outers.length?[undefined,...outers]:[undefined]));
    if(options.candidate?.category==='아우터') outerChoices.splice(0,outerChoices.length,options.candidate);
    if(!outerChoices.length) outerChoices.push(undefined);
    for(const outer of outerChoices) {
      const gs=[top,bottom,shoe,...(outer?[outer]:[])];
      if(options.candidate&&!gs.some(g=>g.id===options.candidate!.id)) continue;
      if(context.fixed&&!gs.some(g=>g.id===context.fixed)) continue;

      const breakdown = evaluateRules(gs, top, bottom, shoe, outer, context, hasYesterdayWorn);
      const ruleDelta = breakdown.reduce((sum, h) => sum + h.delta, 0);
      const ruleScore = Math.round(60 + ruleDelta);

      let preferenceScore = 0;
      if (usePrefs) {
        let rawPref = 0;
        for (const g of gs) for (const f of features(g)) rawPref += (state.preferences[f] || 0) * 1.15;
        preferenceScore = Math.round(rawPref * 10) / 10;
        if (Math.abs(preferenceScore) >= 0.5) {
          breakdown.push({
            category: '취향',
            rule: '개인 선택·순위 반영(선택)',
            delta: Math.round(preferenceScore),
            reason: preferenceScore > 0 ? '이전에 선택한 색상과 패턴을 반영했어요' : undefined,
          });
        }
      }

      const totalScore = Math.round(ruleScore + preferenceScore);
      const reasons = breakdown
        .filter(h => h.reason && h.delta > 0)
        .sort((a, b) => b.delta - a.delta)
        .map(h => h.reason as string);
      if (!reasons.length) reasons.push('현재 조건과 준비 상태를 만족하는 기본 조합이에요');

      const ids=gs.map(g=>g.id);
      results.push({
        id:ids.join('|'),
        ids,
        score:totalScore,
        ruleScore,
        preferenceScore:Math.round(preferenceScore),
        reasons:reasons.slice(0,3),
        breakdown,
        label:'',
      });
    }
  }
  results.sort((a,b)=>b.score-a.score||a.id.localeCompare(b.id));
  const chosen:Outfit[]=[];
  while(chosen.length<3&&results.length) {
    let bestIndex=0,best=-Infinity;
    results.forEach((r,i)=>{const similarity=chosen.length?Math.max(...chosen.map(c=>r.ids.filter(id=>c.ids.includes(id)).length)):0;const adjusted=r.score-similarity*9;if(adjusted>best){best=adjusted;bestIndex=i}});
    const [o]=results.splice(bestIndex,1);
    o.label=['오늘의 균형','조금 다른 무드','새로운 조합'][chosen.length];
    chosen.push(o);
  }
  return chosen;
}
export function evaluateOutfit(state: State, ids: string[], context: Context, usePreferences = true): { score: number; ruleScore: number; preferenceScore: number } {
  const gs = state.items.filter(g => ids.includes(g.id));
  const top = gs.find(g => g.category === '긴팔' || g.category === '반팔');
  const bottom = gs.find(g => g.category === '긴바지' || g.category === '반바지' || g.category === '치마');
  const shoe = gs.find(g => g.category === '신발');
  const outer = gs.find(g => g.category === '아우터');
  if (!top || !bottom || !shoe) return { score: 60, ruleScore: 60, preferenceScore: 0 };
  const breakdown = evaluateRules(gs, top, bottom, shoe, outer, context);
  const ruleScore = Math.round(60 + breakdown.reduce((sum, h) => sum + h.delta, 0));
  let preferenceScore = 0;
  if (usePreferences) {
    let rawPref = 0;
    for (const g of gs) for (const f of features(g)) rawPref += (state.preferences[f] || 0) * 1.15;
    preferenceScore = Math.round(rawPref);
  }
  return { score: Math.round(ruleScore + preferenceScore), ruleScore, preferenceScore };
}
const SLOT_CHECK: Record<FittingSlot, (g: Garment) => boolean> = {
  상의: g => g.category === '긴팔' || g.category === '반팔',
  하의: g => g.category === '긴바지' || g.category === '반바지' || g.category === '치마',
  아우터: g => g.category === '아우터',
  신발: g => g.category === '신발',
};
const ACCESSORY_LABELS: Record<string, Record<string, string>> = {
  glasses: { none: '안경 해제', round: '둥근 안경', square: '사각 뿔테', sunglasses: '선글라스' },
  hat: { none: '모자 해제', cap: '볼캡', beanie: '비니', beret: '베레모' },
  bag: { none: '가방 해제', crossbody: '크로스백', tote: '토트백' },
};
export function applyFittingActions(
  currentIds: string[],
  items: Garment[],
  actions: FittingAction[]
): {
  nextIds: string[];
  scene?: 'studio' | 'cafe';
  characterPatch: Partial<CharacterStyle>;
  changes: FittingChange[];
} {
  let ids = [...currentIds];
  let scene: 'studio' | 'cafe' | undefined;
  const characterPatch: Partial<CharacterStyle> = {};
  const changes: FittingChange[] = [];
  const byId = new Map(items.map(g => [g.id, g]));

  for (const act of actions) {
    if (act.op === 'equip' && act.garment_id) {
      const target = byId.get(act.garment_id);
      if (!target) continue;
      const slot: FittingSlot = target.category === '긴팔' || target.category === '반팔' ? '상의'
        : target.category === '아우터' ? '아우터'
        : target.category === '신발' ? '신발' : '하의';
      const prev = ids.map(id => byId.get(id)).find(g => g && SLOT_CHECK[slot](g));
      ids = ids.filter(id => {
        const g = byId.get(id);
        return g && !SLOT_CHECK[slot](g);
      });
      ids.push(target.id);
      if (prev?.id !== target.id) {
        changes.push({
          kind: 'garment',
          label: prev ? `${slot} 교체` : `${slot} 추가`,
          detail: prev ? `${prev.name} → ${target.name}` : target.name,
          reason: act.reason,
        });
      }
    } else if (act.op === 'remove' && act.slot === '아우터') {
      const prev = ids.map(id => byId.get(id)).find(g => g && g.category === '아우터');
      if (prev) {
        ids = ids.filter(id => id !== prev.id);
        changes.push({ kind: 'garment', label: '아우터 벗기', detail: `${prev.name} 제거`, reason: act.reason });
      }
    } else if (act.op === 'set_scene' && (act.scene === 'studio' || act.scene === 'cafe')) {
      scene = act.scene;
      changes.push({
        kind: 'scene',
        label: '배경 전환',
        detail: act.scene === 'cafe' ? '카페 장소 미리보기' : '스튜디오 배경',
        reason: act.reason,
      });
    } else if (act.op === 'set_accessory' && act.kind && act.value) {
      const text = ACCESSORY_LABELS[act.kind]?.[act.value];
      if (text) {
        (characterPatch as Record<string, string>)[act.kind] = act.value;
        changes.push({ kind: 'accessory', label: '악세사리', detail: text, reason: act.reason });
      }
    }
  }
  return { nextIds: ids, scene, characterPatch, changes };
}
export function reserve(state:State, plan:Plan): {state:State; error?:string} {
  if(!plan.ids.length)return {state,error:'먼저 코디를 선택해 주세요.'};
  if(plan.date<day())return {state,error:'지난 날짜에는 새 코디를 예약할 수 없어요.'};
  const context={date:plan.date,time:plan.time,purpose:plan.purpose,temperature:18,rainy:false};
  for(const id of plan.ids){const g=state.items.find(x=>x.id===id);if(!g)return {state,error:'옷장에서 사라진 의류가 있어요.'};
    const bad=conflicts(g,context,state.plans.filter(p=>p.id!==plan.id));if(bad.length)return {state,error:`${g.name}: ${bad[0]}`};}
  return {state:{...state,plans:[...state.plans.filter(p=>p.id!==plan.id),plan].sort((a,b)=>(a.date+a.time).localeCompare(b.date+b.time))}};
}
export async function openStore():Promise<IDBDatabase>{return new Promise((resolve,reject)=>{const r=indexedDB.open('fitscene-local',1);r.onupgradeneeded=()=>r.result.createObjectStore('app');r.onsuccess=()=>resolve(r.result);r.onerror=()=>reject(r.error)})}
export async function readState():Promise<State>{try{const db=await openStore();return await new Promise((resolve,reject)=>{const r=db.transaction('app').objectStore('app').get('state');r.onsuccess=()=>{db.close();resolve(r.result?.version===1?r.result:initialState())};r.onerror=()=>{db.close();reject(r.error)}})}catch{return initialState()}}
export async function writeState(s:State){const db=await openStore();return new Promise<void>((resolve,reject)=>{const t=db.transaction('app','readwrite');t.objectStore('app').put(s,'state');t.oncomplete=()=>{db.close();resolve()};t.onerror=()=>{db.close();reject(t.error)}})}
export async function imageData(file:File):Promise<string>{
  if(!file.type.startsWith('image/'))throw new Error('이미지 파일을 선택해 주세요.');
  if(file.size>20*1024*1024)throw new Error('20MB 이하 이미지를 선택해 주세요.');
  const bitmap=await createImageBitmap(file);const ratio=Math.min(1,1400/Math.max(bitmap.width,bitmap.height));
  const c=document.createElement('canvas');c.width=Math.round(bitmap.width*ratio);c.height=Math.round(bitmap.height*ratio);const ctx=c.getContext('2d')!;ctx.drawImage(bitmap,0,0,c.width,c.height);bitmap.close();return c.toDataURL('image/jpeg',.86);
}
export function classifyRgbColor(r: number, g: number, b: number): string {
  const rn = r / 255, gn = g / 255, bn = b / 255;
  const max = Math.max(rn, gn, bn), min = Math.min(rn, gn, bn), delta = max - min;
  const sat = max > 1e-6 ? delta / max : 0;
  let hue = 0;
  if (delta > 1e-6) {
    if (max === rn) hue = 60 * (((gn - bn) / delta) % 6);
    else if (max === gn) hue = 60 * ((bn - rn) / delta + 2);
    else hue = 60 * ((rn - gn) / delta + 4);
    if (hue < 0) hue += 360;
  }
  if (max < 0.25) {
    if (sat >= 0.24 && hue >= 185 && hue <= 265 && max >= 0.12) return '파란 계열';
    return '검정';
  }
  if (hue >= 22 && hue <= 62 && max >= 0.42 && ((sat >= 0.11 && sat <= 0.48) || (max >= 0.68 && sat >= 0.08 && sat <= 0.35))) {
    return '베이지';
  }
  if (hue >= 62 && hue < 175 && sat >= 0.09) return '초록 계열';
  if (sat < 0.13 || (max < 0.36 && sat < 0.22)) {
    if (max >= 0.80) return '흰색';
    if (max < 0.34) return '검정';
    return '회색';
  }
  if (hue >= 175 && hue < 275) return '파란 계열';
  if (hue < 22 || hue >= 315) {
    if (max >= 0.62 && (hue >= 315 || sat <= 0.46)) return '분홍 계열';
    return '빨간 계열';
  }
  if (hue >= 22 && hue < 62) return max >= 0.38 ? '베이지' : '빨간 계열';
  return max >= 0.58 ? '분홍 계열' : '파란 계열';
}
export async function analyzeColor(src:string, box?:Box):Promise<{hex:string;colors:string[]}>{
  const img=new Image();img.src=src;await img.decode();const c=document.createElement('canvas');c.width=64;c.height=64;const ctx=c.getContext('2d')!;
  const b=box||{x:18,y:15,w:64,h:70};ctx.drawImage(img,img.width*b.x/100,img.height*b.y/100,img.width*b.w/100,img.height*b.h/100,0,0,64,64);
  const d=ctx.getImageData(0,0,64,64).data;
  const groups=new Map<string,{count:number;r:number;g:number;b:number}>();
  let total=0;
  for(let i=0;i<d.length;i+=4){
    if(d[i+3]<128)continue;
    total++;
    const name=classifyRgbColor(d[i],d[i+1],d[i+2]);
    const v=groups.get(name)||{count:0,r:0,g:0,b:0};
    v.count++;v.r+=d[i];v.g+=d[i+1];v.b+=d[i+2];
    groups.set(name,v);
  }
  if(!total)return {hex:'#93948e',colors:['회색']};
  const ordered=[...groups.entries()].sort((a,b)=>b[1].count-a[1].count);
  const [primaryName, pv]=ordered[0];
  const rgb=[pv.r,pv.g,pv.b].map(x=>Math.round(x/pv.count));
  const hex='#'+rgb.map(x=>x.toString(16).padStart(2,'0')).join('');
  const colors=[primaryName];
  if(ordered.length>1 && ordered[1][1].count/total>=0.16) colors.push(ordered[1][0]);
  return {hex,colors};
}
export function createVoiceGarment(raw: Partial<Garment>): Garment {
  const category: Category = raw.category && CATEGORIES.includes(raw.category) ? raw.category : '긴팔';
  const validCols = Array.isArray(raw.colors) ? raw.colors.filter(c => c in COLORS) : [];
  const colors = validCols.length ? validCols.slice(0, 2) : ['검정'];
  const hex = typeof raw.hex === 'string' && /^#[0-9a-fA-F]{6}$/.test(raw.hex) ? raw.hex : (COLORS[colors[0]] || '#303337');
  const pattern = raw.pattern && PATTERNS.includes(raw.pattern) ? raw.pattern : '무지';
  const warmth = [1, 2, 3].includes(Number(raw.warmth)) ? Number(raw.warmth) : (category === '아우터' ? 3 : category === '반팔' || category === '반바지' ? 1 : 2);
  return {
    id: typeof raw.id === 'string' && raw.id.trim() ? raw.id.trim() : uid(),
    name: String(raw.name || '새로 추가한 옷').trim().slice(0, 50),
    category,
    colors,
    hex,
    pattern,
    warmth,
    status: '사용 가능',
    owned: true,
    wearCount: 0,
    image: typeof raw.image === 'string' && raw.image.startsWith('data:image/') ? raw.image : undefined,
    imageSource: typeof raw.imageSource === 'string' && raw.imageSource.trim() ? raw.imageSource.trim() : undefined,
    material: typeof raw.material === 'string' && raw.material.trim() ? raw.material.trim().slice(0, 40) : undefined,
    careTip: typeof raw.careTip === 'string' && raw.careTip.trim() ? raw.careTip.trim().slice(0, 90) : undefined,
    careDetail: raw.careDetail && typeof raw.careDetail === 'object' ? raw.careDetail : undefined,
  };
}

export interface WardrobeNeed {
  id: string;
  tag: string;
  title: string;
  reason: string;
  searchQuery: string;
  category: Category;
  colors: string[];
  hex: string;
  pattern: string;
}

export function analyzeWardrobeNeeds(
  items: Garment[],
  opts: { temperature?: number; rainy?: boolean; month?: number } = {},
): WardrobeNeed[] {
  const owned = items.filter(g => g.owned);
  const tops = owned.filter(g => g.category === '긴팔' || g.category === '반팔');
  const bottoms = owned.filter(g => g.category === '긴바지' || g.category === '반바지' || g.category === '치마');
  const outers = owned.filter(g => g.category === '아우터');
  const shoes = owned.filter(g => g.category === '신발');
  const temp = opts.temperature ?? 16;
  const month = opts.month ?? (new Date().getMonth() + 1);
  const needs: WardrobeNeed[] = [];

  // 1. Bottoms shortage relative to tops
  if (bottoms.length <= 2 || bottoms.length < Math.ceil(tops.length * 0.55)) {
    const hasBlackPants = bottoms.some(b => b.colors.includes('검정'));
    const colorName = hasBlackPants ? '회색' : '검정';
    const query = hasBlackPants ? '차콜 와이드 슬랙스' : '블랙 와이드 슬랙스';
    needs.push({
      id: 'need-bottoms',
      tag: '하의 보강',
      title: hasBlackPants ? '차콜 와이드 슬랙스' : '블랙 와이드 슬랙스',
      reason: `상의(${tops.length}벌) 대비 하의(${bottoms.length}벌)가 적어 코디 조합이 금방 겹쳐요. 어떤 상의와도 받쳐 입기 좋은 기본 하의를 추천해요.`,
      searchQuery: query,
      category: '긴바지',
      colors: [colorName],
      hex: hasBlackPants ? '#3d4045' : '#222428',
      pattern: '무지',
    });
  }

  // 2. Top usage variety (hoodie / shirt / knit / basic tee)
  const topNames = tops.map(t => t.name).join(' ');
  const hasHoodie = /(후드|맨투맨|스웻|스웨트|집업)/.test(topNames);
  const hasShirt = /(셔츠|남방|옥스포드)/.test(topNames);
  const hasKnit = /(니트|스웨터|가디건)/.test(topNames);
  if (!hasHoodie) {
    needs.push({
      id: 'need-top-hoodie',
      tag: '상의 용도 · 캐주얼',
      title: '헤비 코튼 오버핏 후드티',
      reason: '옷장에 편하게 입을 후드·맨투맨 계열 상의가 없어요. 데님·와이드 팬츠와 가볍게 외출할 때 활용도가 높아요.',
      searchQuery: '그레이 오버핏 후드티',
      category: '긴팔',
      colors: ['회색'],
      hex: '#84868b',
      pattern: '무지',
    });
  } else if (!hasShirt) {
    needs.push({
      id: 'need-top-shirt',
      tag: '상의 용도 · 단정',
      title: '스탠다드 옥스포드 셔츠',
      reason: '약속·발표·출근 등 단정한 자리용 셔츠가 부족해요. 단독으로도, 니트 이너로도 사계절 활용돼요.',
      searchQuery: '화이트 옥스포드 셔츠',
      category: '긴팔',
      colors: ['흰색'],
      hex: '#efeee6',
      pattern: '무지',
    });
  } else if (!hasKnit) {
    needs.push({
      id: 'need-top-knit',
      tag: '상의 용도 · 레이어드',
      title: '미니멀 크루넥 울 니트',
      reason: '부드러운 인상을 주는 니트 상의가 없어요. 셔츠 위에 걸치거나 아우터 이너로 활용도가 높아요.',
      searchQuery: '베이지 크루넥 울 니트',
      category: '긴팔',
      colors: ['베이지'],
      hex: '#c9b895',
      pattern: '무지',
    });
  }

  // 3. Seasonal & temperature-aware outerwear recommendation
  const isColdSeason = temp <= 11 || month === 11 || month === 12 || month <= 2;
  const isTransitionSeason = (temp > 11 && temp <= 20) || (month >= 3 && month <= 5) || (month >= 9 && month <= 10);
  const warmOuters = outers.filter(o => o.warmth >= 3);
  const lightOuters = outers.filter(o => o.warmth <= 2);

  if (isColdSeason && warmOuters.length <= 1) {
    needs.push({
      id: 'need-outer-winter',
      tag: `계절 추천 · ${Math.round(temp)}°C`,
      title: '미니멀 블랙 울 발마칸 코트',
      reason: `지금 기온(${Math.round(temp)}°C)과 겨울 시즌에 든든하게 걸칠 헤비 아우터가 ${warmOuters.length}벌뿐이에요. 보온성과 코디 활용도가 높은 코트를 추천해요.`,
      searchQuery: '블랙 울 발마칸 코트',
      category: '아우터',
      colors: ['검정'],
      hex: '#222428',
      pattern: '무지',
    });
  } else if (isTransitionSeason && lightOuters.length <= 1) {
    needs.push({
      id: 'need-outer-transition',
      tag: `계절 추천 · ${Math.round(temp)}°C`,
      title: opts.rainy ? '발수 나일론 블랙 바람막이' : '세미오버 나일론 블루종 · 바람막이',
      reason: `일교차가 큰 환절기(${Math.round(temp)}°C)에 가볍게 걸칠 얇은 아우터가 부족해요. 비·바람에도 부담 없이 입기 좋아요.`,
      searchQuery: '블랙 나일론 바람막이 자켓',
      category: '아우터',
      colors: ['검정'],
      hex: '#26292e',
      pattern: '무지',
    });
  } else if (temp > 21 && tops.filter(t => t.category === '반팔').length <= 1) {
    needs.push({
      id: 'need-summer-top',
      tag: `계절 추천 · ${Math.round(temp)}°C`,
      title: '헤비 코튼 세미오버 반팔 티셔츠',
      reason: `더운 날씨(${Math.round(temp)}°C)에 돌려 입을 반팔 상의가 부족해요. 비침 없는 탄탄한 기본 반팔을 추천해요.`,
      searchQuery: '화이트 헤비 코튼 반팔 티셔츠',
      category: '반팔',
      colors: ['흰색'],
      hex: '#efeee6',
      pattern: '무지',
    });
  }

  // 4. Color palette balance (too dark vs too light) or shoes gap
  const darkCount = tops.filter(t => t.colors.some(c => c === '검정' || c === '파란 계열' || c === '회색')).length;
  const brightCount = tops.filter(t => t.colors.some(c => c === '흰색' || c === '베이지')).length;
  if (tops.length >= 2 && brightCount === 0) {
    needs.push({
      id: 'need-color-bright',
      tag: '색상 밸런스',
      title: '아이보리 코튼 레이어드 이너',
      reason: '상의가 어두운 톤 위주예요. 밝은 아이보리/베이지 상의 1벌만 추가해도 얼굴이 환해지고 조합 수가 확 늘어나요.',
      searchQuery: '아이보리 코튼 긴팔 티셔츠',
      category: '긴팔',
      colors: ['흰색'],
      hex: '#f1efe7',
      pattern: '무지',
    });
  } else if (tops.length >= 2 && darkCount <= 1) {
    needs.push({
      id: 'need-color-dark',
      tag: '색상 밸런스',
      title: '차콜 · 네이비 스탠다드 니트',
      reason: '밝은 상의 비중이 높아 무게감을 잡아줄 어두운 톤 상의가 부족해요. 베이지·데님 하의와 찰떡이에요.',
      searchQuery: '네이비 크루넥 니트',
      category: '긴팔',
      colors: ['파란 계열'],
      hex: '#263953',
      pattern: '무지',
    });
  } else if (shoes.length <= 1) {
    needs.push({
      id: 'need-shoes',
      tag: '신발 보강',
      title: '블랙 레더 더비 · 미니멀 스니커즈',
      reason: `신발이 ${shoes.length}켤레뿐이라 포멀·캐주얼 전환이 아쉬워요. 어떤 바지에도 어울리는 기본 슈즈를 추천해요.`,
      searchQuery: '블랙 미니멀 로퍼 스니커즈',
      category: '신발',
      colors: ['검정'],
      hex: '#222428',
      pattern: '무지',
    });
  }

  return needs.slice(0, 4);
}
