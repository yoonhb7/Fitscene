/**
 * Browser Web Audio + WebSocket client for FITSCENE Gemini Live Real-Time Voice Fitting.
 *
 * - Captures microphone audio -> downsamples to 16kHz Int16 PCM -> streams over `/ws/fitting/live`
 * - Receives 24kHz Int16 PCM audio chunks -> plays gaplessly via Web Audio scheduled queue
 * - Supports instant barge-in interruption (`interrupt()`) and real-time waveform amplitude metering
 * - Never handles or receives GEMINI_API_KEY (strictly proxied through FastAPI)
 */
import type { Category, FittingAction } from './core';

export type LiveVoiceStatus = 'idle' | 'connecting' | 'listening' | 'speaking' | 'error';

export interface ShoppingDeal {
  rank: number;
  item_no?: number;
  title: string;
  brand?: string;
  query: string;
  mall: string;
  category: Category;
  colors: string[];
  hex: string;
  pattern: string;
  normal_price?: number;
  sale_price?: number;
  discount_rate?: number;
  coupon_rate?: number;
  free_shipping?: boolean;
  is_lowest_price?: boolean;
  product_url?: string;
  image_url?: string;
  reason: string;
  google_search_url: string;
  google_shopping_url: string;
  naver_lowest_url?: string;
  mall_search_url: string;
}

const FOREIGN_NOISE_RE = /[\u0400-\u052F\u0590-\u06FF\u0900-\u0EFF\u0F00-\u109F\u1780-\u17FF\u1EA0-\u1EF9\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]+/g;
const HANGUL_RE = /[가-힣ㄱ-ㅎㅏ-ㅣ]/;

export function sanitizeKoreanText(text: string): string {
  if (!text) return '';
  const hadForeign = FOREIGN_NOISE_RE.test(text);
  FOREIGN_NOISE_RE.lastIndex = 0;
  const cleaned = text.replace(FOREIGN_NOISE_RE, '').replace(/\s{2,}/g, ' ');
  if (hadForeign && !HANGUL_RE.test(cleaned)) return '';
  return cleaned;
}

export interface LiveVoiceInit {
  current_ids: string[];
  wardrobe: { id: string; name: string; category: string; colors: string[]; pattern: string; warmth: number; lastWornAt?: string; wearCount?: number; material?: string }[];
  laundry_items?: { id: string; name: string; category: string; colors: string[]; material?: string; status: string }[];
  context: { date: string; purpose: string; temperature: number; rainy: boolean; city: string; scene?: 'studio' | 'cafe' };
  character?: Record<string, unknown>;
  voice_gender?: 'male' | 'female';
}

export interface LiveVoiceCallbacks {
  onStatus: (status: LiveVoiceStatus, detail?: string) => void;
  onLevel: (level: number, source: 'mic' | 'ai') => void;
  onUserTranscript: (chunk: string) => void;
  onAiTranscript: (chunk: string) => void;
  onActions: (actions: FittingAction[], weather?: unknown) => void;
  onShoppingDeals?: (deals: ShoppingDeal[], query: string) => void;
  onTurnComplete: () => void;
  onInterrupted: () => void;
  onError: (message: string) => void;
}

function float32ToInt16Base64(input: Float32Array, inputSampleRate: number, targetSampleRate = 16000): string {
  const ratio = inputSampleRate / targetSampleRate;
  const outLength = Math.max(1, Math.floor(input.length / ratio));
  const pcm = new Int16Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(input.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    let count = 0;
    for (let j = start; j < end; j++) {
      sum += input[j];
      count++;
    }
    const s = Math.max(-1, Math.min(1, count ? sum / count : input[start] || 0));
    pcm[i] = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff);
  }
  const bytes = new Uint8Array(pcm.buffer);
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function base64Pcm16ToFloat32(b64: string): Float32Array {
  const binary = atob(b64);
  const len = binary.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = binary.charCodeAt(i);
  const view = new DataView(bytes.buffer);
  const samples = Math.floor(len / 2);
  const out = new Float32Array(samples);
  for (let i = 0; i < samples; i++) {
    out[i] = view.getInt16(i * 2, true) / 32768;
  }
  return out;
}

export class LiveVoiceSession {
  private ws: WebSocket | null = null;
  private micStream: MediaStream | null = null;
  private captureCtx: AudioContext | null = null;
  private processor: ScriptProcessorNode | null = null;
  private playbackCtx: AudioContext | null = null;
  private activeSources: Set<AudioBufferSourceNode> = new Set();
  private nextPlayTime = 0;
  private closed = false;
  private muted = false;
  private cb: LiveVoiceCallbacks;

  constructor(callbacks: LiveVoiceCallbacks) {
    this.cb = callbacks;
  }

  async start(init: LiveVoiceInit): Promise<void> {
    this.closed = false;
    this.cb.onStatus('connecting', 'Gemini Live 음성 채널 연결 중…');

    // 1. Request microphone first so permission dialog happens immediately on user click
    try {
      this.micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
        video: false,
      });
    } catch {
      this.cb.onStatus('error', '마이크 권한이 필요합니다.');
      this.cb.onError('마이크 권한을 허용해 주세요. 주소창 왼쪽 아이콘에서 마이크를 켤 수 있어요.');
      return;
    }

    if (this.closed) {
      this.stop();
      return;
    }

    // 2. Prepare playback AudioContext (24kHz for Gemini Live PCM output)
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    this.playbackCtx = new AudioCtx({ sampleRate: 24000 });
    await this.playbackCtx.resume().catch(() => {});

    // 3. Connect WebSocket to FastAPI local proxy
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${proto}//${window.location.host}/ws/fitting/live`;
    const ws = new WebSocket(wsUrl);
    this.ws = ws;

    ws.onopen = () => {
      if (this.closed) {
        ws.close();
        return;
      }
      ws.send(JSON.stringify({ type: 'init', ...init }));
    };

    ws.onmessage = (ev) => {
      if (this.closed) return;
      try {
        const msg = JSON.parse(String(ev.data || '{}'));
        switch (msg.type) {
          case 'ready':
            this.startMicStreaming();
            this.cb.onStatus('listening', `LIVE 연결됨 · ${msg.voice || 'Orus'} 보이스`);
            break;
          case 'audio':
            if (msg.data) this.enqueuePcmAudio(String(msg.data));
            break;
          case 'user_transcript': {
            const cleanUser = sanitizeKoreanText(String(msg.text || ''));
            if (cleanUser) this.cb.onUserTranscript(cleanUser);
            break;
          }
          case 'ai_transcript': {
            const cleanAi = sanitizeKoreanText(String(msg.text || ''));
            if (cleanAi) this.cb.onAiTranscript(cleanAi);
            break;
          }
          case 'actions':
            this.cb.onActions(Array.isArray(msg.actions) ? msg.actions : [], msg.weather);
            break;
          case 'shopping':
            if (Array.isArray(msg.deals) && msg.deals.length) {
              this.cb.onShoppingDeals?.(msg.deals as ShoppingDeal[], String(msg.query || ''));
            }
            break;
          case 'interrupted':
            this.flushAudio();
            this.cb.onInterrupted();
            this.cb.onStatus('listening', '말씀해 주세요 (끼어들기 감지)');
            break;
          case 'turn_complete':
            this.cb.onTurnComplete();
            if (this.activeSources.size === 0) {
              this.cb.onStatus('listening', '듣고 있어요… 편하게 말씀해 주세요');
            }
            break;
          case 'error':
            this.cb.onStatus('error', String(msg.message || '연결 오류'));
            this.cb.onError(String(msg.message || '실시간 음성 연결에 문제가 생겼어요.'));
            this.stop();
            break;
        }
      } catch {
        // Ignore malformed frame
      }
    };

    ws.onerror = () => {
      if (!this.closed) {
        this.cb.onStatus('error', '실시간 음성 서버 연결 실패');
        this.cb.onError('실시간 음성 연결이 끊겼어요. 일반 텍스트 채팅은 그대로 사용할 수 있어요.');
      }
    };

    ws.onclose = () => {
      if (!this.closed) {
        this.stop();
      }
    };
  }

  private startMicStreaming(): void {
    if (!this.micStream || this.closed) return;
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AudioCtx();
    this.captureCtx = ctx;
    const source = ctx.createMediaStreamSource(this.micStream);
    // 2048 samples @ 48kHz ~= 42ms latency chunks
    const processor = ctx.createScriptProcessor(2048, 1, 1);
    this.processor = processor;

    let lastSpeechAt = 0;
    const NOISE_GATE_RMS = 0.011;
    const HANGOVER_MS = 750;
    const silenceZeros = new Float32Array(2048);

    processor.onaudioprocess = (ev) => {
      if (this.closed || this.muted || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
      const input = ev.inputBuffer.getChannelData(0);
      // Compute RMS amplitude for live HUD waveform & gentle noise gate (prevents foreign-language ASR hallucinations on room hum)
      let sumSq = 0;
      for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
      const rms = Math.sqrt(sumSq / input.length);
      const nowMs = performance.now();
      if (rms >= NOISE_GATE_RMS) {
        lastSpeechAt = nowMs;
      }
      const gateOpen = (nowMs - lastSpeechAt) <= HANGOVER_MS;
      const normLevel = gateOpen ? Math.min(1, rms * 6.5) : 0.03;
      if (this.activeSources.size === 0) {
        this.cb.onLevel(normLevel, 'mic');
      }
      const frame = gateOpen ? input : silenceZeros;
      const b64 = float32ToInt16Base64(frame, ctx.sampleRate, 16000);
      this.ws.send(JSON.stringify({ type: 'audio', data: b64 }));
    };

    source.connect(processor);
    // Connect through silent gain so ScriptProcessor fires without echoing mic to speakers
    const silent = ctx.createGain();
    silent.gain.value = 0;
    processor.connect(silent);
    silent.connect(ctx.destination);
  }

  private enqueuePcmAudio(b64: string): void {
    if (!this.playbackCtx || this.closed) return;
    const float32 = base64Pcm16ToFloat32(b64);
    if (!float32.length) return;

    // Compute AI voice amplitude for HUD waveform
    let sumSq = 0;
    for (let i = 0; i < float32.length; i += 4) sumSq += float32[i] * float32[i];
    const rms = Math.sqrt(sumSq / Math.max(1, float32.length / 4));
    this.cb.onLevel(Math.min(1, rms * 5.2), 'ai');

    const buf = this.playbackCtx.createBuffer(1, float32.length, 24000);
    buf.getChannelData(0).set(float32);

    const src = this.playbackCtx.createBufferSource();
    src.buffer = buf;
    src.connect(this.playbackCtx.destination);

    const now = this.playbackCtx.currentTime;
    if (this.nextPlayTime < now + 0.02) {
      this.nextPlayTime = now + 0.04;
    }
    src.start(this.nextPlayTime);
    this.nextPlayTime += buf.duration;

    this.activeSources.add(src);
    this.cb.onStatus('speaking', 'AI 스타일리스트가 말하고 있어요');

    src.onended = () => {
      this.activeSources.delete(src);
      if (this.activeSources.size === 0 && !this.closed) {
        this.cb.onLevel(0.05, 'mic');
        this.cb.onStatus('listening', '듣고 있어요… 편하게 말씀해 주세요');
      }
    };
  }

  /** Instantly cut off AI speech so user can barge in or stop playback. */
  flushAudio(): void {
    for (const src of this.activeSources) {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // Already ended
      }
    }
    this.activeSources.clear();
    if (this.playbackCtx) {
      this.nextPlayTime = this.playbackCtx.currentTime;
    }
    this.cb.onLevel(0.04, 'mic');
  }

  interrupt(): void {
    this.flushAudio();
    this.cb.onStatus('listening', '음성 중지됨 · 바로 말씀해 주세요');
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
  }

  syncState(current_ids: string[], scene: 'studio' | 'cafe', character: Record<string, unknown>): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: 'state_sync', current_ids, scene, character }));
    }
  }

  sendText(text: string): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.flushAudio();
      this.ws.send(JSON.stringify({ type: 'text', text }));
    }
  }

  stop(): void {
    this.closed = true;
    this.flushAudio();
    if (this.processor) {
      try {
        this.processor.disconnect();
      } catch {}
      this.processor = null;
    }
    if (this.captureCtx) {
      this.captureCtx.close().catch(() => {});
      this.captureCtx = null;
    }
    if (this.playbackCtx) {
      this.playbackCtx.close().catch(() => {});
      this.playbackCtx = null;
    }
    if (this.micStream) {
      this.micStream.getTracks().forEach((t) => t.stop());
      this.micStream = null;
    }
    if (this.ws) {
      try {
        if (this.ws.readyState === WebSocket.OPEN) {
          this.ws.send(JSON.stringify({ type: 'stop' }));
        }
        this.ws.close();
      } catch {}
      this.ws = null;
    }
    this.cb.onLevel(0, 'mic');
    this.cb.onStatus('idle');
  }
}
