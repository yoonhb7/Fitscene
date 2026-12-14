import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { Flame, Layers, Loader2, RotateCcw, Server, Sparkles, ZoomIn, ZoomOut } from 'lucide-react';
import type { BodyFitProfile } from './core';
import type { AnnyLandmarksCm } from './annyClient';
import {
  buildFitComparisonAvatar,
  loadFabricPbrMaps,
  type FitComparisonAvatarBase,
} from './koreanAvatarEngine';
import {
  buildPhysicsHeatmapColors,
  ellipseAxesFromFlat,
  getSavedColabGpuUrl,
  setSavedColabGpuUrl,
  type FitHeatmapZone,
} from './fit3dMath';

export interface FitSizeRowLite {
  size: string;
  fit_label: string;
  measurements: Record<string, number>;
}

interface PhysicsSimResponse {
  ok: boolean;
  mode: 'local_cpu' | 'colab_gpu';
  engine_label: string;
  fabric: string;
  fabric_label: string;
  category: string;
  size: string;
  vertex_count: number;
  face_count: number;
  vertices: number[];
  faces: number[];
  uvs: number[];
  strain: number[];
  ease_cm: number[];
  summary_cm: FitHeatmapZone[];
  hem_y_cm: number;
  elapsed_ms: number;
  fallback_note?: string;
}

function makeEllipticalRing(
  rx: number,
  rz: number,
  y: number,
  zCenter: number,
  xCenter = 0,
  color = 0x111111,
  dashed = false,
  segments = 64,
): THREE.Line {
  const pts: THREE.Vector3[] = [];
  for (let i = 0; i <= segments; i++) {
    const a = (i / segments) * Math.PI * 2;
    pts.push(new THREE.Vector3(xCenter + Math.cos(a) * rx, y, zCenter + Math.sin(a) * rz));
  }
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const mat = dashed
    ? new THREE.LineDashedMaterial({ color, dashSize: 2.2, gapSize: 1.5, transparent: true, opacity: 0.9 })
    : new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.95 });
  const line = new THREE.Line(geo, mat);
  if (dashed) line.computeLineDistances();
  return line;
}

function describeHemZone(category: string, hemY: number, lm: AnnyLandmarksCm): string {
  const isBot = category === '하의' || category === '긴바지' || category === '반바지' || category === '치마' || category === '원피스·치마';
  if (isBot) {
    if (hemY <= 1.8) return '바닥 가까이 닿음 (굽·수선 체크)';
    if (hemY <= lm.ankle_y + 1.5) return '신발 위로 자연스럽게 얹히는 기장';
    if (hemY <= lm.ankle_y + 5.5) return '발목선에 깔끔하게 떨어짐';
    if (hemY <= lm.knee_y - 4) return '복숭아뼈 위 9부·크롭 기장';
    return '무릎 부근 반바지·버뮤다 기장';
  }
  if (hemY <= lm.crotch_y - 6) return '허벅지 중간~롱 기장';
  if (hemY <= lm.crotch_y + 2) return '엉덩이를 거의 다 덮는 기장';
  if (hemY <= lm.hip_mid_y + 4) return '엉덩이 절반쯤 덮는 데일리 기장';
  if (hemY <= lm.pelvis_y + 4) return '골반선에 딱 떨어지는 기장';
  return '허리~골반 위 짧은 크롭 기장';
}

function makeHemBand(
  rx: number,
  rz: number,
  y: number,
  zCenter: number,
  xCenter = 0,
  color = 0x2563eb,
  thickness = 0.52,
): THREE.Mesh {
  const pts: THREE.Vector3[] = [];
  const segs = 64;
  for (let i = 0; i < segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    pts.push(new THREE.Vector3(xCenter + Math.cos(a) * rx, y, zCenter + Math.sin(a) * rz));
  }
  const curve = new THREE.CatmullRomCurve3(pts, true);
  const geo = new THREE.TubeGeometry(curve, 64, thickness, 8, true);
  const mat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.94 });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.renderOrder = 7;
  return mesh;
}

function makeRulerBadge(text: string, bgHex = '#2563eb', fgHex = '#ffffff'): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 64;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = bgHex;
    ctx.beginPath();
    ctx.roundRect(8, 8, canvas.width - 16, canvas.height - 16, 16);
    ctx.fill();
    ctx.fillStyle = fgHex;
    ctx.font = '700 24px "Pretendard", "Malgun Gothic", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, canvas.width / 2, canvas.height / 2 + 1);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sp = new THREE.Sprite(mat);
  sp.scale.set(21, 5.2, 1);
  sp.renderOrder = 10;
  return sp;
}

function disposeObject3D(obj: THREE.Object3D) {
  obj.traverse(child => {
    const m = child as THREE.Mesh;
    if (m.geometry) m.geometry.dispose();
    if (m.material) {
      const list = Array.isArray(m.material) ? m.material : [m.material];
      list.forEach(mm => {
        const map = (mm as THREE.MeshBasicMaterial).map;
        if (map) map.dispose();
        mm.dispose();
      });
    }
  });
}

export function FitMannequin3D({
  bodyFit,
  onUpdateBodyFit,
  category,
  productName = '',
  material = '',
  currentRow,
  previousRow,
}: {
  bodyFit: BodyFitProfile;
  onUpdateBodyFit: (next: BodyFitProfile) => void;
  category: string;
  productName?: string;
  material?: string;
  currentRow: FitSizeRowLite;
  previousRow: FitSizeRowLite | null;
}) {
  const mountRef = useRef<HTMLDivElement>(null);
  const avatarBaseRef = useRef<FitComparisonAvatarBase | null>(null);
  const physicsCacheRef = useRef<Map<string, PhysicsSimResponse>>(new Map());
  const sceneRef = useRef<{
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    renderer: THREE.WebGLRenderer;
    rootGroup: THREE.Group;
    mannequinGroup: THREE.Group;
    basewearGroup: THREE.Group;
    garmentGroup: THREE.Group;
    overlayGroup: THREE.Group;
    yaw: number;
    targetYaw: number;
    pitch: number;
    targetPitch: number;
    curY: number;
    targetY: number;
    camDist: number;
    targetCamDist: number;
    baseCamDist: number;
  } | null>(null);

  const [avatarReady, setAvatarReady] = useState(false);
  const [landmarks, setLandmarks] = useState<AnnyLandmarksCm | null>(null);
  const [heightCm, setHeightCm] = useState(bodyFit.heightCm);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const [topAnchor, setTopAnchor] = useState<'hps' | 'cb'>('hps');
  const [viewMode, setViewMode] = useState<'front' | 'side' | 'back'>('front');
  const [focusZone, setFocusZone] = useState<'full' | 'upper' | 'lower'>('full');
  const [zoomPct, setZoomPct] = useState(100);
  const [fitMode, setFitMode] = useState<'realtime' | 'physics'>('realtime');
  const [showHeatmap, setShowHeatmap] = useState(false);

  const [realtimeSummary, setRealtimeSummary] = useState<FitHeatmapZone[]>([]);
  const [physicsBusy, setPhysicsBusy] = useState(false);
  const [physicsData, setPhysicsData] = useState<PhysicsSimResponse | null>(null);
  const [physicsErr, setPhysicsErr] = useState('');

  const [showGpuInput, setShowGpuInput] = useState(false);
  const [gpuUrlInput, setGpuUrlInput] = useState(() => getSavedColabGpuUrl());
  const [gpuNotice, setGpuNotice] = useState('');

  const isBottom = category === '하의' || category === '긴바지' || category === '반바지' || category === '치마' || category === '원피스·치마';
  const torsoLegRatio = bodyFit.torsoLegRatio ?? 0;
  const customInseam = bodyFit.customInseamCm;

  const bodySig = [
    bodyFit.avatarId || '',
    bodyFit.gender,
    bodyFit.heightCm,
    bodyFit.weightKg,
    bodyFit.shoulderType,
    bodyFit.lowerBody,
    torsoLegRatio,
    customInseam ?? '',
  ].join('|');

  const measSig = JSON.stringify(currentRow.measurements || {});

  // 1) Initialize Three.js WebGL studio scene once
  useEffect(() => {
    const el = mountRef.current;
    if (!el) return;

    const width = Math.max(240, el.clientWidth || 320);
    const height = Math.max(340, el.clientHeight || 390);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xf6f5f1);

    const camera = new THREE.PerspectiveCamera(30, width / height, 1, 1400);
    camera.position.set(0, 96, 305);

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
    } catch {
      setError('브라우저 3D 화면을 초기화할 수 없어요.');
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    el.innerHTML = '';
    el.appendChild(renderer.domElement);

    // 3-point gallery lighting
    scene.add(new THREE.HemisphereLight(0xffffff, 0xd8d2c7, 1.15));
    const key = new THREE.DirectionalLight(0xfff9f2, 1.28);
    key.position.set(110, 220, 185);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0xeef4ff, 0.56);
    fill.position.set(-140, 135, 115);
    scene.add(fill);
    const rim = new THREE.DirectionalLight(0xfff7ed, 0.62);
    rim.position.set(0, 165, -175);
    scene.add(rim);

    const baseDisc = new THREE.Mesh(
      new THREE.CylinderGeometry(42, 44, 1.2, 52),
      new THREE.MeshStandardMaterial({ color: 0xeae7e0, roughness: 0.9, metalness: 0.02 }),
    );
    baseDisc.position.y = -0.6;
    scene.add(baseDisc);

    const rootGroup = new THREE.Group();
    const mannequinGroup = new THREE.Group();
    const basewearGroup = new THREE.Group();
    const garmentGroup = new THREE.Group();
    const overlayGroup = new THREE.Group();
    rootGroup.add(mannequinGroup);
    rootGroup.add(basewearGroup);
    rootGroup.add(garmentGroup);
    rootGroup.add(overlayGroup);
    scene.add(rootGroup);

    const state = {
      scene,
      camera,
      renderer,
      rootGroup,
      mannequinGroup,
      basewearGroup,
      garmentGroup,
      overlayGroup,
      yaw: 0.10,
      targetYaw: 0.10,
      pitch: 0.04,
      targetPitch: 0.04,
      curY: 92,
      targetY: 92,
      camDist: 295,
      targetCamDist: 295,
      baseCamDist: 295,
    };
    sceneRef.current = state;

    let dragging = false;
    let panning = false;
    let lastX = 0;
    let lastY = 0;
    const activePointers = new Map<number, { x: number; y: number }>();
    let lastPinchDist = 0;
    const dom = renderer.domElement;
    dom.style.cursor = 'grab';
    dom.style.touchAction = 'none';

    const onDown = (e: PointerEvent) => {
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (activePointers.size === 2) {
        const pts = [...activePointers.values()];
        lastPinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        dragging = false;
        return;
      }
      dragging = true;
      panning = e.shiftKey || e.button === 2;
      lastX = e.clientX;
      lastY = e.clientY;
      dom.style.cursor = 'grabbing';
      dom.setPointerCapture?.(e.pointerId);
    };
    const onMove = (e: PointerEvent) => {
      if (activePointers.has(e.pointerId)) {
        activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      }
      if (activePointers.size === 2) {
        const pts = [...activePointers.values()];
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (lastPinchDist > 4 && dist > 4) {
          const nextDist = Math.max(95, Math.min(430, state.targetCamDist * (lastPinchDist / dist)));
          state.targetCamDist = nextDist;
          setZoomPct(Math.round((state.baseCamDist / nextDist) * 100));
        }
        lastPinchDist = dist;
        return;
      }
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      if (panning) {
        state.targetY = Math.max(18, Math.min(185, state.targetY + dy * 0.24));
      } else {
        state.targetYaw += dx * 0.011;
        state.targetPitch = Math.max(-0.30, Math.min(0.40, state.targetPitch + dy * 0.006));
      }
    };
    const onUp = (e: PointerEvent) => {
      activePointers.delete(e.pointerId);
      if (activePointers.size < 2) lastPinchDist = 0;
      if (activePointers.size === 0) {
        dragging = false;
        panning = false;
        dom.style.cursor = 'grab';
      }
    };
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY > 0 ? 1.1 : 0.91;
      const nextDist = Math.max(95, Math.min(430, state.targetCamDist * factor));
      state.targetCamDist = nextDist;
      setZoomPct(Math.round((state.baseCamDist / nextDist) * 100));
    };
    const onCtx = (e: MouseEvent) => e.preventDefault();

    dom.addEventListener('pointerdown', onDown);
    dom.addEventListener('wheel', onWheel, { passive: false });
    dom.addEventListener('contextmenu', onCtx);
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);

    const ro = new ResizeObserver(() => {
      if (!el) return;
      const w = Math.max(220, el.clientWidth);
      const h = Math.max(320, el.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    ro.observe(el);

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      state.yaw += (state.targetYaw - state.yaw) * 0.16;
      state.pitch += (state.targetPitch - state.pitch) * 0.16;
      state.curY += (state.targetY - state.curY) * 0.16;
      state.camDist += (state.targetCamDist - state.camDist) * 0.16;
      rootGroup.rotation.y = state.yaw;
      const camY = state.curY + Math.sin(state.pitch) * state.camDist * 0.38;
      const camZ = Math.cos(state.pitch) * state.camDist;
      camera.position.set(0, camY, camZ);
      camera.lookAt(0, state.curY, 0);
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      dom.removeEventListener('pointerdown', onDown);
      dom.removeEventListener('wheel', onWheel);
      dom.removeEventListener('contextmenu', onCtx);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      avatarBaseRef.current?.dispose();
      avatarBaseRef.current = null;
      renderer.dispose();
      sceneRef.current = null;
    };
  }, []);

  function applyFitFocus(zone: 'full' | 'upper' | 'lower') {
    const st = sceneRef.current;
    if (!st) return;
    const h = heightCm || bodyFit.heightCm || 175;
    const baseDist = isBottom ? Math.max(255, h * 1.54) : Math.max(305, h * 1.82);
    st.baseCamDist = baseDist;
    if (zone === 'upper') {
      st.targetY = h * 0.67;
      st.targetCamDist = baseDist * 0.56;
    } else if (zone === 'lower') {
      st.targetY = h * 0.34;
      st.targetCamDist = baseDist * 0.58;
    } else {
      st.targetY = isBottom ? h * 0.45 : h * 0.51;
      st.targetCamDist = baseDist;
    }
    setZoomPct(Math.round((baseDist / st.targetCamDist) * 100));
  }

  function stepFitZoom(factor: number) {
    const st = sceneRef.current;
    if (!st) return;
    const nextDist = Math.max(95, Math.min(430, st.targetCamDist * factor));
    st.targetCamDist = nextDist;
    setZoomPct(Math.round((st.baseCamDist / nextDist) * 100));
  }

  function resetFitCamera() {
    setFocusZone('full');
    setViewMode('front');
    const st = sceneRef.current;
    if (st) {
      st.targetYaw = 0.08;
      st.targetPitch = 0.04;
    }
    applyFitFocus('full');
  }

  useEffect(() => {
    applyFitFocus(focusZone);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focusZone]);

  // Camera angle preset
  useEffect(() => {
    const st = sceneRef.current;
    if (!st) return;
    if (viewMode === 'front') st.targetYaw = 0.08;
    else if (viewMode === 'side') st.targetYaw = Math.PI * 0.46;
    else st.targetYaw = Math.PI;
  }, [viewMode]);

  // 2) Build the 1:1 cm sculpted Korean 3D avatar base whenever body profile changes
  useEffect(() => {
    let active = true;
    const first = !avatarBaseRef.current;
    if (first) setLoading(true);
    setError('');
    physicsCacheRef.current.clear();

    buildFitComparisonAvatar(bodyFit, isBottom)
      .then(async built => {
        if (!active) {
          built.dispose();
          return;
        }
        const st = sceneRef.current;
        if (!st) {
          built.dispose();
          return;
        }
        while (st.mannequinGroup.children.length) {
          st.mannequinGroup.remove(st.mannequinGroup.children[0]);
        }
        while (st.basewearGroup.children.length) {
          const ch = st.basewearGroup.children.pop()!;
          disposeObject3D(ch);
        }
        avatarBaseRef.current?.dispose();
        avatarBaseRef.current = built;
        st.mannequinGroup.add(built.group);

        // Add subtle neutral studio garment on the opposite body half so the avatar stays cleanly dressed
        try {
          const oppRes = await built.buildRealtimeGarment({
            category: isBottom ? '상의' : '하의',
            productName: isBottom ? '베이직 티셔츠' : '슬림 팬츠',
            material: '면',
            colorHex: '#d5d2ca',
            measurements: {},
            topAnchor: 'hps',
            showHeatmap: false,
          });
          if (active) {
            st.basewearGroup.add(oppRes.mesh);
          } else {
            oppRes.dispose();
          }
        } catch {
          // non-critical basewear
        }

        const lm = built.landmarksCm;
        const baseDist = isBottom ? Math.max(255, built.heightCm * 1.54) : Math.max(305, built.heightCm * 1.82);
        st.baseCamDist = baseDist;
        if (first) {
          st.targetY = isBottom ? lm.waist_y * 0.56 : built.heightCm * 0.525;
          st.curY = st.targetY;
          st.targetCamDist = baseDist;
          st.camDist = baseDist;
          setZoomPct(100);
        }

        setLandmarks(lm);
        setHeightCm(built.heightCm);
        setAvatarReady(true);
        setLoading(false);
      })
      .catch(e => {
        if (active) {
          setError(e instanceof Error ? e.message : '3D 아바타를 불러오지 못했어요.');
          setLoading(false);
        }
      });

    return () => { active = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bodySig, isBottom]);

  // Compute exact geometric hem heights (cm from floor) for current & previous size
  const metrics = useMemo(() => {
    if (!landmarks) return null;
    const curM = currentRow.measurements || {};
    const prevM = previousRow?.measurements || null;

    if (isBottom) {
      const lengthCm = Number(curM.length) || Math.round(landmarks.waist_y - landmarks.ankle_y + 2);
      const startY = landmarks.waist_y;
      const hemY = Math.max(0.8, startY - lengthCm);
      const prevLen = prevM && prevM.length ? Number(prevM.length) : null;
      const prevHemY = prevLen ? Math.max(0.8, startY - prevLen) : null;
      return {
        startY,
        lengthCm,
        hemY: Number(hemY.toFixed(1)),
        prevLen,
        prevHemY: prevHemY !== null ? Number(prevHemY.toFixed(1)) : null,
        zoneText: describeHemZone(category, hemY, landmarks),
      };
    }

    const startY = topAnchor === 'hps' ? landmarks.hps.y : landmarks.cb.y;
    const lengthCm = Number(curM.length) || Math.round(startY - landmarks.hip_mid_y);
    const hemY = Math.max(8.0, startY - lengthCm);
    const prevLen = prevM && prevM.length ? Number(prevM.length) : null;
    const prevHemY = prevLen ? Math.max(8.0, startY - prevLen) : null;
    return {
      startY,
      lengthCm,
      hemY: Number(hemY.toFixed(1)),
      prevLen,
      prevHemY: prevHemY !== null ? Number(prevHemY.toFixed(1)) : null,
      zoneText: describeHemZone(category, hemY, landmarks),
    };
  }, [landmarks, currentRow, previousRow, isBottom, topAnchor, category]);

  // 3) Render hem comparison rings & anatomical reference guides whenever size/anchor changes
  useEffect(() => {
    const st = sceneRef.current;
    if (!st || !landmarks || !metrics) return;

    while (st.overlayGroup.children.length) {
      const ch = st.overlayGroup.children.pop()!;
      disposeObject3D(ch);
    }

    const m = currentRow.measurements || {};
    const hipZc = (landmarks.hip_front_z + landmarks.hip_back_z) * 0.5;
    const waistZc = (landmarks.waist_front_z + landmarks.waist_back_z) * 0.5;

    // Studio vertical ruler + anatomical reference ticks so hemline position is unmistakable!
    const rulerX = Math.max(30, landmarks.shoulder_width_cm * 0.62 + 12);
    st.overlayGroup.add(new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(rulerX, 0, 0),
        new THREE.Vector3(rulerX, landmarks.head_top_y, 0),
      ]),
      new THREE.LineBasicMaterial({ color: 0xb8b4aa, transparent: true, opacity: 0.72 }),
    ));
    for (const tk of [
      { label: '허리', y: landmarks.waist_y },
      { label: '골반', y: landmarks.pelvis_y },
      { label: '엉덩이', y: landmarks.hip_mid_y },
      { label: '무릎', y: landmarks.knee_y },
      { label: '발목', y: landmarks.ankle_y },
    ]) {
      st.overlayGroup.add(new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(rulerX - 2.2, tk.y, 0),
          new THREE.Vector3(rulerX + 1.8, tk.y, 0),
        ]),
        new THREE.LineBasicMaterial({ color: 0x9ca3af, transparent: true, opacity: 0.75 }),
      ));
      const sp = makeRulerBadge(tk.label, 'rgba(246,245,241,0.92)', '#52525b');
      sp.scale.set(14, 3.6, 1);
      sp.position.set(rulerX + 9.2, tk.y, 0);
      st.overlayGroup.add(sp);
    }

    if (!isBottom) {
      const chestD = Math.max(6.5, (landmarks.chest_front_z - landmarks.chest_back_z) * 0.5);
      const chestK = Math.max(0.58, Math.min(0.84, chestD / Math.max(11, landmarks.chest_half_w)));
      const axes = Number(m.chest) > 25
        ? ellipseAxesFromFlat(Number(m.chest), chestK)
        : { rx: landmarks.hip_half_w + 3.0, rz: (landmarks.hip_front_z - landmarks.hip_back_z) * 0.5 + 2.5 };

      // Bold 3D cobalt hem band for current size + pointer to ruler
      st.overlayGroup.add(makeHemBand(axes.rx + 1.2, axes.rz + 1.2, metrics.hemY, hipZc, 0, 0x2563eb, 0.55));
      const ptrLine = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(axes.rx + 1.2, metrics.hemY, 0),
          new THREE.Vector3(rulerX, metrics.hemY, 0),
        ]),
        new THREE.LineDashedMaterial({ color: 0x2563eb, dashSize: 2.0, gapSize: 1.4 }),
      );
      ptrLine.computeLineDistances();
      st.overlayGroup.add(ptrLine);
      const curTag = makeRulerBadge(`${currentRow.size} · ${metrics.lengthCm}cm`, '#2563eb', '#ffffff');
      curTag.position.set(rulerX + 12.5, metrics.hemY + 3.4, 1);
      st.overlayGroup.add(curTag);

      // Previous size crimson hem band for instant visual cm comparison
      if (metrics.prevHemY !== null && previousRow && previousRow.size !== currentRow.size) {
        st.overlayGroup.add(makeHemBand(axes.rx + 2.2, axes.rz + 2.2, metrics.prevHemY, hipZc, 0, 0xdc2626, 0.36));
        const prevTag = makeRulerBadge(`${previousRow.size} · ${metrics.prevLen}cm`, '#dc2626', '#ffffff');
        prevTag.scale.set(19, 4.6, 1);
        prevTag.position.set(rulerX + 11.8, metrics.prevHemY - 3.6, 1);
        st.overlayGroup.add(prevTag);
      }

      // Shoulder drop guide dots
      const shHalf = Number(m.shoulder) > 25 ? Number(m.shoulder) * 0.5 : landmarks.shoulder_width_cm * 0.5 + 1.5;
      const shY = landmarks.shoulder_left.y + 0.8;
      const dotGeo = new THREE.SphereGeometry(1.05, 12, 12);
      const dotMat = new THREE.MeshBasicMaterial({ color: 0x2563eb });
      for (const side of [-1, 1]) {
        const dot = new THREE.Mesh(dotGeo, dotMat);
        dot.position.set(side * shHalf, shY, landmarks.shoulder_left.z);
        st.overlayGroup.add(dot);
      }
    } else {
      const hemR = Number(m.hem) > 10
        ? ellipseAxesFromFlat(Number(m.hem), 0.94).rx
        : Math.max(6.5, landmarks.ankle_half_w + 2.5);
      const legTopX = Math.max(5.5, Math.abs(landmarks.left_leg_x));
      const legBotX = Math.max(5.0, Math.abs(landmarks.ankle_leg_x));
      const tCur = Math.min(1, Math.max(0, (landmarks.crotch_y - metrics.hemY) / Math.max(1, landmarks.crotch_y)));

      // Subtle waist line ring
      st.overlayGroup.add(
        makeEllipticalRing(landmarks.waist_half_w + 1.2, (landmarks.waist_front_z - landmarks.waist_back_z) * 0.5 + 1.2, landmarks.waist_y, waistZc, 0, 0x71717a, true),
      );

      for (const side of [1, -1]) {
        const bx = side * (legTopX * (1 - tCur) + legBotX * tCur);
        st.overlayGroup.add(makeHemBand(hemR + 0.8, hemR * 0.94 + 0.8, metrics.hemY, hipZc, bx, 0x2563eb, 0.45));
        if (metrics.prevHemY !== null && previousRow && previousRow.size !== currentRow.size) {
          const tPrev = Math.min(1, Math.max(0, (landmarks.crotch_y - metrics.prevHemY) / Math.max(1, landmarks.crotch_y)));
          const pbx = side * (legTopX * (1 - tPrev) + legBotX * tPrev);
          st.overlayGroup.add(makeHemBand(hemR + 1.8, hemR * 0.94 + 1.8, metrics.prevHemY, hipZc, pbx, 0xdc2626, 0.30));
        }
      }
      const curTag = makeRulerBadge(`${currentRow.size} · ${metrics.lengthCm}cm`, '#2563eb', '#ffffff');
      curTag.position.set(rulerX + 12.5, metrics.hemY + 3.4, 1);
      st.overlayGroup.add(curTag);
    }
  }, [landmarks, metrics, currentRow, previousRow, isBottom]);

  // 4A) REALTIME MODE: Real 3D garment mesh deformed in exact cm + PBR fabric or live Ease Heatmap
  useEffect(() => {
    if (fitMode !== 'realtime') return;
    const st = sceneRef.current;
    const avatarBase = avatarBaseRef.current;
    if (!st || !avatarBase || !avatarReady) return;

    let active = true;
    avatarBase.buildRealtimeGarment({
      category,
      productName,
      material,
      colorHex: isBottom ? '#282c34' : '#30343d',
      measurements: currentRow.measurements || {},
      topAnchor,
      showHeatmap,
    }).then(builtGarment => {
      if (!active) {
        builtGarment.dispose();
        return;
      }
      while (st.garmentGroup.children.length) {
        const ch = st.garmentGroup.children.pop()!;
        disposeObject3D(ch);
      }
      st.garmentGroup.add(builtGarment.mesh);
      setRealtimeSummary(builtGarment.heatmapSummary);
    }).catch(() => {
      // keep previous garment on transient error
    });

    return () => { active = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fitMode, avatarReady, bodySig, category, productName, material, currentRow.size, measSig, topAnchor, showHeatmap, isBottom]);

  // 4B) PHYSICS MODE: Fetch Warp XPBD cloth simulation on the real cm-deformed 3D garment mesh
  useEffect(() => {
    if (fitMode !== 'physics' || !avatarReady || !landmarks || !avatarBaseRef.current) return;
    const savedUrl = getSavedColabGpuUrl();
    const simKey = `${bodySig}|${category}|${productName}|${material}|${currentRow.size}|${measSig}|${topAnchor}|${savedUrl}`;
    const cached = physicsCacheRef.current.get(simKey);
    if (cached) {
      setPhysicsData(cached);
      setPhysicsErr('');
      setPhysicsBusy(false);
      return;
    }

    let cancelled = false;
    setPhysicsBusy(true);
    setPhysicsErr('');

    (async () => {
      let garmentMeshPayload: { vertices: number[]; faces: number[]; uvs: number[] } | undefined;
      try {
        const baseBuilt = await avatarBaseRef.current!.buildRealtimeGarment({
          category,
          productName,
          material,
          colorHex: isBottom ? '#282c34' : '#30343d',
          measurements: currentRow.measurements || {},
          topAnchor,
          showHeatmap: false,
        });
        garmentMeshPayload = baseBuilt.rawMesh;
        baseBuilt.dispose();
      } catch {
        garmentMeshPayload = undefined;
      }

      if (cancelled) return;

      const r = await fetch('/api/fit/simulate-3d', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          body_profile: {
            height_cm: bodyFit.heightCm,
            weight_kg: bodyFit.weightKg,
            gender: bodyFit.gender,
            shoulder_type: bodyFit.shoulderType,
            lower_body: bodyFit.lowerBody,
            torso_leg_ratio: torsoLegRatio,
            custom_inseam_cm: customInseam ?? null,
          },
          category,
          product_name: productName,
          material,
          size: currentRow.size,
          measurements: currentRow.measurements || {},
          top_anchor: topAnchor,
          landmarks_cm: landmarks,
          garment_mesh: garmentMeshPayload,
          gpu_url: savedUrl,
        }),
      });
      if (!r.ok) {
        const d = await r.json().catch(() => ({}));
        throw new Error(d.detail || '정밀 물리 시뮬레이션에 실패했어요.');
      }
      const data = (await r.json()) as PhysicsSimResponse;
      if (cancelled) return;
      physicsCacheRef.current.set(simKey, data);
      setPhysicsData(data);
      setPhysicsBusy(false);
    })().catch(e => {
      if (cancelled) return;
      setPhysicsErr(e instanceof Error ? e.message : '물리 시뮬레이션 중 오류가 발생했어요.');
      setPhysicsBusy(false);
    });

    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fitMode, avatarReady, landmarks, bodySig, category, productName, material, currentRow.size, measSig, topAnchor]);

  // 4C) Render the simulated physics cloth mesh (with PBR maps OR Strain+Ease Heatmap)
  useEffect(() => {
    if (fitMode !== 'physics' || !physicsData) return;
    const st = sceneRef.current;
    if (!st) return;

    let active = true;
    loadFabricPbrMaps(physicsData.fabric || 'cotton').then(({ norMap, roughMap, aoMap, pbr }) => {
      if (!active) return;

      while (st.garmentGroup.children.length) {
        const ch = st.garmentGroup.children.pop()!;
        disposeObject3D(ch);
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(physicsData.vertices, 3));
      if (physicsData.uvs && physicsData.uvs.length) {
        geo.setAttribute('uv', new THREE.Float32BufferAttribute(physicsData.uvs, 2));
        geo.setAttribute('uv2', new THREE.Float32BufferAttribute(physicsData.uvs, 2));
      }
      geo.setIndex(physicsData.faces);
      geo.computeVertexNormals();

      let mat: THREE.Material;
      if (showHeatmap) {
        const cols = buildPhysicsHeatmapColors(physicsData.ease_cm, physicsData.strain);
        geo.setAttribute('color', new THREE.BufferAttribute(cols, 3));
        mat = new THREE.MeshPhysicalMaterial({
          color: 0xffffff,
          vertexColors: true,
          normalMap: norMap,
          normalScale: new THREE.Vector2(pbr.normalScale * 0.6, pbr.normalScale * 0.6),
          roughness: 0.72,
          metalness: 0.0,
          side: THREE.DoubleSide,
        });
      } else {
        const baseHex = isBottom ? '#282c34' : '#30343d';
        const sheenCol = new THREE.Color(baseHex).lerp(new THREE.Color('#ffffff'), 0.44);
        mat = new THREE.MeshPhysicalMaterial({
          color: new THREE.Color(baseHex),
          normalMap: norMap,
          normalScale: new THREE.Vector2(pbr.normalScale, pbr.normalScale),
          roughnessMap: roughMap,
          roughness: pbr.roughness,
          metalness: pbr.metalness,
          aoMap,
          aoMapIntensity: 0.42,
          sheen: pbr.sheen,
          sheenColor: sheenCol,
          sheenRoughness: pbr.sheenRoughness,
          clearcoat: pbr.clearcoat,
          clearcoatRoughness: pbr.clearcoatRoughness,
          side: THREE.DoubleSide,
        });
      }

      st.garmentGroup.add(new THREE.Mesh(geo, mat));
    });

    return () => { active = false; };
  }, [fitMode, physicsData, showHeatmap, isBottom]);

  function saveInlineGpuUrl() {
    setSavedColabGpuUrl(gpuUrlInput);
    physicsCacheRef.current.clear();
    setGpuNotice(gpuUrlInput.trim() ? '고화질 서버 주소를 저장했어요. 다음 시뮬레이션부터 자동 연결돼요.' : '외부 서버 주소를 비웠어요. 로컬 모드로 실행돼요.');
    if (fitMode === 'physics') {
      setPhysicsData(null);
    }
  }

  const diffCm = metrics && metrics.prevLen !== null ? Number((metrics.lengthCm - metrics.prevLen).toFixed(1)) : null;
  const activeZones = fitMode === 'physics' && physicsData?.summary_cm?.length ? physicsData.summary_cm : realtimeSummary;

  return (
    <div
      className="mannequin-3d-wrap"
      data-size={currentRow.size}
      data-hem-y={metrics?.hemY ?? ''}
      data-prev-hem-y={metrics?.prevHemY ?? ''}
      data-height-cm={heightCm}
      data-fit-mode={fitMode}
      data-heatmap={showHeatmap ? 'on' : 'off'}
      data-sim-engine={fitMode === 'physics' ? (physicsData?.mode || 'pending') : 'realtime'}
    >
      {/* Top Row: [실시간 핏] / [정밀 물리 핏] + [여유·끼임 히트맵] */}
      <div className="mannequin-3d-modebar">
        <div className="mannequin-mode-toggle" role="tablist" aria-label="3D 피팅 시뮬레이션 모드">
          <button
            type="button"
            role="tab"
            aria-selected={fitMode === 'realtime'}
            className={fitMode === 'realtime' ? 'active' : ''}
            onClick={() => setFitMode('realtime')}
          >
            <Layers size={12} /> 실시간 핏
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={fitMode === 'physics'}
            className={fitMode === 'physics' ? 'active' : ''}
            onClick={() => setFitMode('physics')}
          >
            <Sparkles size={12} /> 정밀 물리 핏
          </button>
        </div>

        <button
          type="button"
          className={`mannequin-heatmap-btn ${showHeatmap ? 'active' : ''}`}
          aria-pressed={showHeatmap}
          onClick={() => setShowHeatmap(v => !v)}
        >
          <Flame size={12} /> 여유·끼임 히트맵
        </button>
      </div>

      {/* Second Row: Anchor toggle & Camera viewpoints */}
      <div className="mannequin-3d-toolbar">
        {!isBottom ? (
          <div className="mannequin-anchor-toggle" role="group" aria-label="총장 측정 기준 선택">
            <button type="button" className={topAnchor === 'hps' ? 'active' : ''} onClick={() => setTopAnchor('hps')}>
              어깨 높은 점 기준
            </button>
            <button type="button" className={topAnchor === 'cb' ? 'active' : ''} onClick={() => setTopAnchor('cb')}>
              뒷목 중심 기준
            </button>
          </div>
        ) : (
          <span className="mannequin-subtitle">허리선 · 가랑이(밑위) · 발목 기준 3D 비교</span>
        )}
        <div className="mannequin-cam-btns">
          <button type="button" className={viewMode === 'front' ? 'active' : ''} onClick={() => setViewMode('front')}>정면</button>
          <button type="button" className={viewMode === 'side' ? 'active' : ''} onClick={() => setViewMode('side')}>측면</button>
          <button type="button" className={viewMode === 'back' ? 'active' : ''} onClick={() => setViewMode('back')}>후면</button>
        </div>
      </div>

      {/* Physics mode status bar + optional quick server URL input */}
      {fitMode === 'physics' && (
        <div className="physics-status-bar">
          <div className="physics-status-left">
            <span className={`physics-mode-pill ${physicsData?.mode === 'colab_gpu' ? 'gpu' : 'local'}`}>
              {physicsBusy
                ? '천 물리 주름 계산 중…'
                : physicsData
                  ? `${physicsData.engine_label} · ${physicsData.fabric_label} (${(physicsData.elapsed_ms / 1000).toFixed(2)}초)`
                  : '정밀 물리 핏 대기'}
            </span>
            {physicsData?.fallback_note && <small className="physics-fallback-note">{physicsData.fallback_note}</small>}
            {physicsErr && <small className="physics-err-note">{physicsErr}</small>}
          </div>
          <button
            type="button"
            className="physics-gpu-toggle"
            onClick={() => { setShowGpuInput(v => !v); setGpuNotice(''); }}
          >
            <Server size={11} /> 고화질 서버
          </button>
        </div>
      )}

      {fitMode === 'physics' && showGpuInput && (
        <div className="physics-gpu-inline">
          <input
            type="url"
            placeholder="무료 외부 GPU 터널 주소 (https://xxxx.trycloudflare.com)"
            value={gpuUrlInput}
            onChange={e => setGpuUrlInput(e.target.value)}
          />
          <button type="button" className="btn primary small" onClick={saveInlineGpuUrl}>적용</button>
          {gpuNotice && <small>{gpuNotice}</small>}
        </div>
      )}

      <div className="mannequin-3d-stage">
        <div ref={mountRef} className="mannequin-3d-canvas" />
        {(loading || physicsBusy) && (
          <div className="mannequin-3d-overlay">
            <Loader2 size={22} className="spin" />
            <span>{physicsBusy ? '소재별 주름과 원단 장력을 계산하고 있어요…' : '내 체형 3D 아바타를 준비하고 있어요…'}</span>
          </div>
        )}
        {error && !loading && (
          <div className="mannequin-3d-overlay error">
            <span>{error}</span>
          </div>
        )}
        <div className="mannequin-zoom-hud" role="group" aria-label="확대 및 시점 초점">
          <div className="mannequin-focus-pills">
            <button type="button" className={focusZone === 'full' ? 'active' : ''} onClick={() => setFocusZone('full')}>전신</button>
            <button type="button" className={focusZone === 'upper' ? 'active' : ''} onClick={() => setFocusZone('upper')}>상체</button>
            <button type="button" className={focusZone === 'lower' ? 'active' : ''} onClick={() => setFocusZone('lower')}>하체</button>
          </div>
          <div className="mannequin-zoom-btns">
            <button type="button" aria-label="축소" title="축소" onClick={() => stepFitZoom(1.18)}><ZoomOut size={13} /></button>
            <button type="button" className="zoom-pct-btn" title="기본 배율로 초기화" onClick={resetFitCamera}>{zoomPct}%</button>
            <button type="button" aria-label="확대" title="확대" onClick={() => stepFitZoom(0.84)}><ZoomIn size={13} /></button>
          </div>
        </div>
        <span className="mannequin-drag-hint">드래그 회전 · 휠 확대 · Shift+드래그 상하이동</span>
      </div>

      {/* Heatmap Legend & Regional Ease Chips */}
      {(showHeatmap || fitMode === 'physics') && (
        <div className="fit-heatmap-panel">
          <div className="fit-heatmap-legend">
            <span className="hm-legend-title">{fitMode === 'physics' ? '여유분 · 원단 장력 히트맵' : '체형 대비 여유분 히트맵'}</span>
            <div className="hm-legend-scale">
              <span><i className="hm-dot tight" /> 끼임·당김</span>
              <span><i className="hm-dot good" /> 적당·정핏</span>
              <span><i className="hm-dot loose" /> 여유·오버핏</span>
            </div>
          </div>
          {activeZones.length > 0 && (
            <div className="fit-heatmap-zones">
              {activeZones.map(z => (
                <div key={z.region} className={`hm-zone-chip status-${z.status}`}>
                  <span className="hm-zone-label">{z.label}</span>
                  <b>{z.ease_cm >= 0 ? `+${z.ease_cm}cm` : `${z.ease_cm}cm`}</b>
                  <em>{z.status_label}</em>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {metrics && (
        <div className="mannequin-readout">
          <div className="mannequin-readout-row">
            <span className="readout-dot current" />
            <b>현재 {currentRow.size}</b>
            <span>총장 {metrics.lengthCm}cm · {metrics.zoneText} (바닥에서 {metrics.hemY}cm)</span>
          </div>
          {previousRow && previousRow.size !== currentRow.size && metrics.prevLen !== null && diffCm !== null && (
            <div className="mannequin-readout-row prev">
              <span className="readout-dot prev" />
              <b>이전 {previousRow.size} ({metrics.prevLen}cm)</b>
              <span>
                대비 밑단이 <b>{diffCm > 0 ? `${diffCm}cm 더 내려옴` : diffCm < 0 ? `${Math.abs(diffCm)}cm 더 올라감` : '동일'}</b>
              </span>
            </div>
          )}
        </div>
      )}

      <div className="mannequin-proportion-bar">
        <label className="mannequin-slider-field">
          <span>
            <b>상·하체 비율 보정</b>
            <small>{torsoLegRatio < 0 ? `다리 길게 (${torsoLegRatio})` : torsoLegRatio > 0 ? `상체 길게 (+${torsoLegRatio})` : '표준 비율 (0)'}</small>
          </span>
          <input
            type="range"
            min={-5}
            max={5}
            step={1}
            value={torsoLegRatio}
            onChange={e => onUpdateBodyFit({ ...bodyFit, torsoLegRatio: Number(e.target.value), customInseamCm: undefined })}
          />
          <div className="mannequin-slider-ticks">
            <span>다리 길게</span>
            <span>표준</span>
            <span>상체 길게</span>
          </div>
        </label>

        <label className="mannequin-inseam-field">
          <span><b>잘 맞는 바지 인심 (cm)</b> <small>선택</small></span>
          <div className="mannequin-inseam-row">
            <input
              type="number"
              min={55}
              max={105}
              step={0.5}
              placeholder={landmarks ? `추정 ${Math.round(landmarks.crotch_y)}cm` : '예: 76'}
              value={customInseam ?? ''}
              onChange={e => {
                const raw = e.target.value.trim();
                onUpdateBodyFit({ ...bodyFit, customInseamCm: raw ? Number(raw) : undefined });
              }}
            />
            {(customInseam !== undefined || torsoLegRatio !== 0) && (
              <button
                type="button"
                className="btn secondary small"
                title="비율 기본값으로 되돌리기"
                onClick={() => onUpdateBodyFit({ ...bodyFit, torsoLegRatio: 0, customInseamCm: undefined })}
              >
                <RotateCcw size={12} /> 초기화
              </button>
            )}
          </div>
        </label>
      </div>
    </div>
  );
}
