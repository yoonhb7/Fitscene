import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { Flame, Loader2, Ruler, SlidersHorizontal, ZoomIn, ZoomOut } from 'lucide-react';
import type { BodyFitProfile, Garment } from './core';
import type { AnnyLandmarksCm } from './annyClient';
import type { FitHeatmapZone } from './fit3dMath';
import {
  buildDressedKoreanAvatar,
  KOREAN_AVATARS,
  resolveKoreanAvatarPreset,
  type BuiltKoreanAvatar,
  type GarmentHemSummary,
  type KoreanAvatarPreset,
} from './koreanAvatarEngine';

interface OutfitMannequin3DProps {
  bodyFit: BodyFitProfile;
  outfitItems: Garment[];
  tryOnId?: string;
  onOpenBodySettings?: () => void;
  onChangeBodyFit?: (next: BodyFitProfile) => void;
  compact?: boolean;
  badgeText?: string;
  enableHeatmapToggle?: boolean;
  captureRef?: React.MutableRefObject<(() => string | null) | null>;
}

type FocusZone = 'full' | 'face' | 'upper' | 'lower';

function describeUpperHemZone(hemY: number, lm: AnnyLandmarksCm): string {
  if (hemY <= lm.crotch_y - 6) return '허벅지 중간 롱 기장';
  if (hemY <= lm.crotch_y + 2.5) return '엉덩이 전체 덮음';
  if (hemY <= lm.hip_mid_y + 4) return '엉덩이 중간선';
  if (hemY <= lm.pelvis_y + 4) return '골반선 딱 맞음';
  return '허리 위 크롭 기장';
}

function describeBottomHemZone(hemY: number, lm: AnnyLandmarksCm): string {
  if (hemY <= 2.2) return '바닥 가까이 닿음';
  if (hemY <= lm.ankle_y + 2.5) return '신발 위 얹힘';
  if (hemY <= lm.ankle_y + 6.5) return '발목선 떨어짐';
  if (hemY <= lm.knee_y - 4) return '9부·크롭 기장';
  return '무릎 부근 쇼츠';
}

function createTextSprite(text: string, bgHex = '#111827', fgHex = '#ffffff'): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 64;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = bgHex;
    const r = 16;
    ctx.beginPath();
    ctx.roundRect(8, 8, canvas.width - 16, canvas.height - 16, r);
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
  sp.scale.set(22, 5.5, 1);
  sp.renderOrder = 10;
  return sp;
}

function createHemRibbon(
  rx: number,
  rz: number,
  y: number,
  zCenter: number,
  colorHex: number,
  xCenter = 0,
  thickness = 0.42,
): THREE.Mesh {
  const pts: THREE.Vector3[] = [];
  const segs = 64;
  for (let i = 0; i < segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    pts.push(new THREE.Vector3(xCenter + Math.cos(a) * rx, y, zCenter + Math.sin(a) * rz));
  }
  const curve = new THREE.CatmullRomCurve3(pts, true);
  const geo = new THREE.TubeGeometry(curve, 64, thickness, 8, true);
  const mat = new THREE.MeshBasicMaterial({ color: colorHex, transparent: true, opacity: 0.92 });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.renderOrder = 6;
  return mesh;
}

function disposeGroupTree(group: THREE.Group) {
  while (group.children.length) {
    const ch = group.children.pop()!;
    ch.traverse(obj => {
      const m = obj as THREE.Mesh;
      if (m.geometry) m.geometry.dispose();
      const mat = (m as unknown as { material?: THREE.Material | THREE.Material[] }).material;
      if (mat) {
        const list = Array.isArray(mat) ? mat : [mat];
        for (const mm of list) {
          const map = (mm as THREE.MeshBasicMaterial).map;
          if (map) map.dispose();
          mm.dispose();
        }
      }
    });
  }
}

function buildLengthGuideOverlay(lm: AnnyLandmarksCm, hems: GarmentHemSummary): THREE.Group {
  const g = new THREE.Group();
  const rulerX = Math.max(30, lm.shoulder_width_cm * 0.62 + 12);

  // Subtle vertical studio ruler pole
  const poleGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(rulerX, 0, 0),
    new THREE.Vector3(rulerX, lm.head_top_y, 0),
  ]);
  const poleMat = new THREE.LineBasicMaterial({ color: 0xb8b4aa, transparent: true, opacity: 0.7 });
  g.add(new THREE.Line(poleGeo, poleMat));

  // Anatomical reference ticks along the ruler
  const refTicks: { label: string; y: number }[] = [
    { label: '허리', y: lm.waist_y },
    { label: '골반', y: lm.pelvis_y },
    { label: '엉덩이', y: lm.hip_mid_y },
    { label: '무릎', y: lm.knee_y },
    { label: '발목', y: lm.ankle_y },
  ];
  for (const tk of refTicks) {
    const tGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(rulerX - 2.4, tk.y, 0),
      new THREE.Vector3(rulerX + 1.8, tk.y, 0),
    ]);
    g.add(new THREE.Line(tGeo, new THREE.LineBasicMaterial({ color: 0x9ca3af, transparent: true, opacity: 0.75 })));
    const sp = createTextSprite(tk.label, 'rgba(246,245,241,0.92)', '#52525b');
    sp.scale.set(14.5, 3.8, 1);
    sp.position.set(rulerX + 9.5, tk.y, 0);
    g.add(sp);
  }

  // Highlight active upper garment (outer or top) exact bottom hemline
  const upperHemY = hems.outerHemYCm ?? hems.topHemYCm;
  const upperLen = hems.outerLengthCm ?? hems.topLengthCm;
  if (upperHemY !== undefined) {
    const hipZc = (lm.hip_front_z + lm.hip_back_z) * 0.5;
    const rx = Math.max(lm.hip_half_w, lm.waist_half_w) + 3.4;
    const rz = Math.max((lm.hip_front_z - lm.hip_back_z) * 0.5, (lm.waist_front_z - lm.waist_back_z) * 0.5) + 3.4;
    g.add(createHemRibbon(rx, rz, upperHemY, hipZc, 0x2563eb, 0, 0.48));

    // Horizontal callout pointer from garment hem to ruler
    const ptrGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(rx, upperHemY, 0),
      new THREE.Vector3(rulerX, upperHemY, 0),
    ]);
    const ptrLine = new THREE.Line(
      ptrGeo,
      new THREE.LineDashedMaterial({ color: 0x2563eb, dashSize: 2.0, gapSize: 1.4 }),
    );
    ptrLine.computeLineDistances();
    g.add(ptrLine);

    const lbl = `${hems.outerHemYCm !== undefined ? '아우터' : '상의'} ${upperLen ? `${Math.round(upperLen)}cm` : ''}`.trim();
    const sp = createTextSprite(lbl, '#2563eb', '#ffffff');
    sp.scale.set(22, 5.4, 1);
    sp.position.set(rulerX + 12.5, upperHemY + 3.8, 1);
    g.add(sp);
  }

  // Highlight active bottom garment exact hem
  if (hems.bottomHemYCm !== undefined) {
    const botY = hems.bottomHemYCm;
    const legX = botY < lm.knee_y ? Math.abs(lm.ankle_leg_x) : Math.abs(lm.left_leg_x);
    const rLeg = botY < lm.knee_y ? Math.max(6.2, lm.ankle_half_w + 2.8) : Math.max(8.5, lm.thigh_half_w + 2.4);
    const hipZc = (lm.hip_front_z + lm.hip_back_z) * 0.5;
    for (const side of [1, -1]) {
      g.add(createHemRibbon(rLeg, rLeg * 0.94, botY, hipZc, 0x111827, side * legX, 0.36));
    }
    const ptrGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(legX + rLeg, botY, 0),
      new THREE.Vector3(rulerX, botY, 0),
    ]);
    const ptrLine = new THREE.Line(
      ptrGeo,
      new THREE.LineDashedMaterial({ color: 0x111827, dashSize: 1.8, gapSize: 1.2 }),
    );
    ptrLine.computeLineDistances();
    g.add(ptrLine);
  }

  return g;
}

export function OutfitMannequin3D({
  bodyFit,
  outfitItems,
  tryOnId,
  onOpenBodySettings,
  onChangeBodyFit,
  compact = false,
  badgeText,
  enableHeatmapToggle = false,
  captureRef,
}: OutfitMannequin3DProps) {
  const mountRef = useRef<HTMLDivElement>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [viewMode, setViewMode] = useState<'front' | 'side' | 'back'>('front');
  const [focusZone, setFocusZone] = useState<FocusZone>('full');
  const [zoomPct, setZoomPct] = useState(100);
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [showGuides, setShowGuides] = useState(true);
  const [heatmapSummary, setHeatmapSummary] = useState<FitHeatmapZone[]>([]);
  const [hemReadout, setHemReadout] = useState<{ upper?: string; bottom?: string }>({});
  const [meta, setMeta] = useState<{ heightCm: number; garmentCount: number; avatarId: string; gender: string }>({
    heightCm: bodyFit.heightCm,
    garmentCount: 0,
    avatarId: resolveKoreanAvatarPreset(bodyFit).id,
    gender: resolveKoreanAvatarPreset(bodyFit).gender,
  });

  const activeAvatarRef = useRef<BuiltKoreanAvatar | null>(null);
  const sceneRef = useRef<{
    renderer: THREE.WebGLRenderer;
    camera: THREE.PerspectiveCamera;
    rootGroup: THREE.Group;
    avatarMount: THREE.Group;
    guideMount: THREE.Group;
    baseCamDist: number;
    targetYaw: number;
    yaw: number;
    targetPitch: number;
    pitch: number;
    targetY: number;
    curY: number;
    targetCamDist: number;
    camDist: number;
    dragging: boolean;
    panning: boolean;
    lastX: number;
    lastY: number;
  } | null>(null);

  const activePreset = resolveKoreanAvatarPreset(bodyFit);
  const outfitSig = outfitItems
    .map(g => `${g.id}:${g.category}:${g.name}:${g.hex}:${g.pattern}:${g.material || ''}:${g.warmth}:${g.fitStyle || ''}:${g.sizeLabel || ''}:${JSON.stringify(g.measurements || {})}:${(g.image || '').slice(0, 64)}`)
    .sort()
    .join('|');

  function applyFocusAndZoom(zone: FocusZone, customDist?: number) {
    const st = sceneRef.current;
    const built = activeAvatarRef.current;
    const h = built?.heightCm || bodyFit.heightCm || 175;
    if (!st) return;
    const baseDist = Math.max(305, h * 1.94);
    st.baseCamDist = baseDist;
    if (zone === 'face') {
      st.targetY = h * 0.90;
      st.targetCamDist = customDist ?? Math.max(72, baseDist * 0.27);
    } else if (zone === 'upper') {
      st.targetY = h * 0.67;
      st.targetCamDist = customDist ?? baseDist * 0.56;
    } else if (zone === 'lower') {
      st.targetY = h * 0.34;
      st.targetCamDist = customDist ?? baseDist * 0.60;
    } else {
      st.targetY = h * 0.505;
      st.targetCamDist = customDist ?? baseDist;
    }
    setZoomPct(Math.round((baseDist / st.targetCamDist) * 100));
  }

  function stepZoom(factor: number) {
    const st = sceneRef.current;
    if (!st) return;
    const nextDist = Math.max(68, Math.min(440, st.targetCamDist * factor));
    st.targetCamDist = nextDist;
    setZoomPct(Math.round((st.baseCamDist / nextDist) * 100));
  }

  function resetCamera() {
    setFocusZone('full');
    setViewMode('front');
    const st = sceneRef.current;
    if (st) {
      st.targetYaw = 0.08;
      st.targetPitch = 0.04;
    }
    applyFocusAndZoom('full');
  }

  // Initialize Three.js lookbook studio scene
  useEffect(() => {
    const el = mountRef.current;
    if (!el) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xf3f2ed);

    const w = Math.max(240, el.clientWidth || 380);
    const h = Math.max(300, el.clientHeight || 420);
    const camera = new THREE.PerspectiveCamera(30, w / h, 1, 1600);
    camera.position.set(0, 96, 330);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.03;
    el.innerHTML = '';
    el.appendChild(renderer.domElement);

    // Sculpted 3-point gallery lighting with clearer contour contrast so white/light hems pop cleanly
    scene.add(new THREE.HemisphereLight(0xffffff, 0xcac3b6, 1.08));
    const keyLight = new THREE.DirectionalLight(0xfff9f2, 1.38);
    keyLight.position.set(115, 220, 185);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0xe6f0ff, 0.52);
    fillLight.position.set(-145, 130, 115);
    scene.add(fillLight);
    const rimLight = new THREE.DirectionalLight(0xfff5e8, 0.78);
    rimLight.position.set(0, 165, -180);
    scene.add(rimLight);

    const rootGroup = new THREE.Group();
    scene.add(rootGroup);

    // Architectural studio pedestal disc
    const pedestal = new THREE.Mesh(
      new THREE.CylinderGeometry(42, 44, 1.4, 56),
      new THREE.MeshStandardMaterial({ color: 0xe6e3dc, roughness: 0.9, metalness: 0.02 }),
    );
    pedestal.position.y = -0.8;
    rootGroup.add(pedestal);

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(43.2, 44.3, 56),
      new THREE.MeshBasicMaterial({ color: 0xc8c3b8, side: THREE.DoubleSide }),
    );
    ring.rotation.x = -Math.PI * 0.5;
    ring.position.y = -0.05;
    rootGroup.add(ring);

    const avatarMount = new THREE.Group();
    const guideMount = new THREE.Group();
    rootGroup.add(avatarMount);
    rootGroup.add(guideMount);

    const st = {
      renderer,
      camera,
      rootGroup,
      avatarMount,
      guideMount,
      baseCamDist: 335,
      targetYaw: 0.08,
      yaw: 0.08,
      targetPitch: 0.04,
      pitch: 0.04,
      targetY: 88,
      curY: 88,
      targetCamDist: 335,
      camDist: 335,
      dragging: false,
      panning: false,
      lastX: 0,
      lastY: 0,
    };
    sceneRef.current = st;

    const dom = renderer.domElement;
    dom.style.cursor = 'grab';
    dom.style.touchAction = 'none';

    const activePointers = new Map<number, { x: number; y: number }>();
    let lastPinchDist = 0;

    const onDown = (e: PointerEvent) => {
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (activePointers.size === 2) {
        const pts = [...activePointers.values()];
        lastPinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        st.dragging = false;
        return;
      }
      st.dragging = true;
      st.panning = e.shiftKey || e.button === 2;
      st.lastX = e.clientX;
      st.lastY = e.clientY;
      dom.style.cursor = 'grabbing';
    };
    const onMove = (e: PointerEvent) => {
      if (activePointers.has(e.pointerId)) {
        activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      }
      if (activePointers.size === 2) {
        const pts = [...activePointers.values()];
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (lastPinchDist > 4 && dist > 4) {
          const nextDist = Math.max(68, Math.min(440, st.targetCamDist * (lastPinchDist / dist)));
          st.targetCamDist = nextDist;
          setZoomPct(Math.round((st.baseCamDist / nextDist) * 100));
        }
        lastPinchDist = dist;
        return;
      }
      if (!st.dragging) return;
      const dx = e.clientX - st.lastX;
      const dy = e.clientY - st.lastY;
      st.lastX = e.clientX;
      st.lastY = e.clientY;
      if (st.panning) {
        const hMax = activeAvatarRef.current?.heightCm || 180;
        st.targetY = Math.max(22, Math.min(hMax - 12, st.targetY + dy * 0.25));
      } else {
        st.targetYaw += dx * 0.011;
        st.targetPitch = Math.max(-0.26, Math.min(0.36, st.targetPitch + dy * 0.005));
      }
    };
    const onUp = (e: PointerEvent) => {
      activePointers.delete(e.pointerId);
      if (activePointers.size < 2) lastPinchDist = 0;
      if (activePointers.size === 0) {
        st.dragging = false;
        st.panning = false;
        dom.style.cursor = 'grab';
      }
    };
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY > 0 ? 1.1 : 0.91;
      const nextDist = Math.max(68, Math.min(440, st.targetCamDist * factor));
      st.targetCamDist = nextDist;
      setZoomPct(Math.round((st.baseCamDist / nextDist) * 100));
    };
    const onCtx = (e: MouseEvent) => e.preventDefault();

    dom.addEventListener('pointerdown', onDown);
    dom.addEventListener('wheel', onWheel, { passive: false });
    dom.addEventListener('contextmenu', onCtx);
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);

    const ro = new ResizeObserver(() => {
      if (!mountRef.current) return;
      const nw = Math.max(240, mountRef.current.clientWidth || 380);
      const nh = Math.max(300, mountRef.current.clientHeight || 420);
      camera.aspect = nw / nh;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, nh);
    });
    ro.observe(el);

    let raf = 0;
    const animate = () => {
      raf = requestAnimationFrame(animate);
      st.yaw += (st.targetYaw - st.yaw) * 0.16;
      st.pitch += (st.targetPitch - st.pitch) * 0.16;
      st.curY += (st.targetY - st.curY) * 0.16;
      st.camDist += (st.targetCamDist - st.camDist) * 0.16;
      rootGroup.rotation.y = st.yaw;
      const camY = st.curY + Math.sin(st.pitch) * st.camDist * 0.36;
      const camZ = Math.cos(st.pitch) * st.camDist;
      camera.position.set(0, camY, camZ);
      camera.lookAt(0, st.curY, 0);
      renderer.render(scene, camera);
    };
    animate();

    if (captureRef) {
      captureRef.current = () => {
        try {
          // Temporarily hide length ruler lines during clean 2D VTON snapshot capture
          const prevGuideVis = guideMount.visible;
          guideMount.visible = false;
          renderer.render(scene, camera);
          const dataUrl = renderer.domElement.toDataURL('image/jpeg', 0.92);
          guideMount.visible = prevGuideVis;
          return dataUrl;
        } catch {
          return null;
        }
      };
    }

    return () => {
      if (captureRef) captureRef.current = null;
      cancelAnimationFrame(raf);
      ro.disconnect();
      dom.removeEventListener('pointerdown', onDown);
      dom.removeEventListener('wheel', onWheel);
      dom.removeEventListener('contextmenu', onCtx);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      disposeGroupTree(guideMount);
      activeAvatarRef.current?.dispose();
      activeAvatarRef.current = null;
      renderer.dispose();
      sceneRef.current = null;
    };
  }, []);

  useEffect(() => {
    const st = sceneRef.current;
    if (!st) return;
    if (viewMode === 'front') st.targetYaw = 0.08;
    else if (viewMode === 'side') st.targetYaw = Math.PI * 0.46;
    else st.targetYaw = Math.PI;
  }, [viewMode]);

  useEffect(() => {
    applyFocusAndZoom(focusZone);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focusZone]);

  // Toggle guide overlay visibility
  useEffect(() => {
    const st = sceneRef.current;
    if (st) st.guideMount.visible = showGuides;
  }, [showGuides]);

  // Build & dress the selected Korean avatar natively in browser (~15ms after first base load!)
  useEffect(() => {
    let active = true;
    const isFirstLoad = !activeAvatarRef.current;
    if (isFirstLoad) setLoading(true);
    setError('');

    buildDressedKoreanAvatar(bodyFit, outfitItems, tryOnId, { fitHeatmap: enableHeatmapToggle && showHeatmap })
      .then(built => {
        if (!active) {
          built.dispose();
          return;
        }
        const st = sceneRef.current;
        if (!st) {
          built.dispose();
          return;
        }
        while (st.avatarMount.children.length) {
          st.avatarMount.remove(st.avatarMount.children[0]);
        }
        activeAvatarRef.current?.dispose();
        activeAvatarRef.current = built;
        st.avatarMount.add(built.group);

        // Rebuild crisp 3D hemline & anatomical ruler overlay
        disposeGroupTree(st.guideMount);
        const guideGroup = buildLengthGuideOverlay(built.landmarksCm, built.garmentHems);
        st.guideMount.add(guideGroup);
        st.guideMount.visible = showGuides;

        const baseDist = Math.max(305, built.heightCm * 1.94);
        st.baseCamDist = baseDist;
        if (isFirstLoad) {
          st.targetY = built.heightCm * 0.505;
          st.curY = st.targetY;
          st.targetCamDist = baseDist;
          st.camDist = baseDist;
          setZoomPct(100);
        }

        const hems = built.garmentHems;
        const lm = built.landmarksCm;
        const upperY = hems.outerHemYCm ?? hems.topHemYCm;
        const upperLen = hems.outerLengthCm ?? hems.topLengthCm;
        const upperLbl = upperY !== undefined
          ? `${hems.outerHemYCm !== undefined ? '아우터' : '상의'} ${upperLen ? `${Math.round(upperLen)}cm · ` : ''}${describeUpperHemZone(upperY, lm)}`
          : undefined;
        const bottomLbl = hems.bottomHemYCm !== undefined
          ? `하의 ${hems.bottomLengthCm ? `${Math.round(hems.bottomLengthCm)}cm · ` : ''}${describeBottomHemZone(hems.bottomHemYCm, lm)}`
          : undefined;
        setHemReadout({ upper: upperLbl, bottom: bottomLbl });

        setMeta({
          heightCm: built.heightCm,
          garmentCount: built.garmentCount,
          avatarId: built.preset.id,
          gender: built.preset.gender,
        });
        setHeatmapSummary(built.heatmapSummary || []);
        setLoading(false);
      })
      .catch(e => {
        if (active) {
          setError(e instanceof Error ? e.message : '3D 아바타를 불러오지 못했어요.');
          setLoading(false);
        }
      });

    return () => { active = false; };
  }, [
    bodyFit.avatarId,
    bodyFit.gender,
    bodyFit.heightCm,
    bodyFit.weightKg,
    bodyFit.shoulderType,
    bodyFit.lowerBody,
    bodyFit.torsoLegRatio,
    bodyFit.customInseamCm,
    outfitSig,
    tryOnId,
    enableHeatmapToggle,
    showHeatmap,
    showGuides,
  ]);

  function selectAvatarPreset(preset: KoreanAvatarPreset) {
    if (!onChangeBodyFit) return;
    onChangeBodyFit({
      ...bodyFit,
      avatarId: preset.id,
      gender: preset.gender,
      heightCm: preset.defaultHeightCm,
      weightKg: preset.defaultWeightKg,
    });
  }

  const equippedIds = outfitItems.map(g => g.id).join(',');

  return (
    <div
      className={`outfit-3d-stage ${compact ? 'compact' : ''}`}
      data-equipped={equippedIds}
      data-height-cm={meta.heightCm || ''}
      data-gender={meta.gender}
      data-avatar-id={meta.avatarId}
      data-garment-count={meta.garmentCount}
      data-zoom-pct={zoomPct}
      data-focus-zone={focusZone}
    >
      <div className="outfit-3d-top-bar">
        <div className="outfit-3d-meta">
          <span className="outfit-3d-badge">{badgeText || activePreset.label}</span>
          <small>{bodyFit.heightCm}cm · {bodyFit.weightKg}kg</small>
        </div>
        <div className="outfit-3d-controls">
          <button
            type="button"
            className={`outfit-3d-guide-btn ${showGuides ? 'active' : ''}`}
            aria-pressed={showGuides}
            onClick={() => setShowGuides(v => !v)}
            title="옷 밑단 기장선과 신체 눈금 보기"
          >
            <Ruler size={12} /> 기장선
          </button>
          {enableHeatmapToggle && (
            <button
              type="button"
              className={`outfit-3d-heatmap-btn ${showHeatmap ? 'active' : ''}`}
              aria-pressed={showHeatmap}
              onClick={() => setShowHeatmap(v => !v)}
              title="내 체형 대비 여유·끼임 히트맵 보기"
            >
              <Flame size={12} /> 핏 히트맵
            </button>
          )}
          <div className="mannequin-cam-btns">
            <button type="button" className={viewMode === 'front' ? 'active' : ''} onClick={() => setViewMode('front')}>정면</button>
            <button type="button" className={viewMode === 'side' ? 'active' : ''} onClick={() => setViewMode('side')}>측면</button>
            <button type="button" className={viewMode === 'back' ? 'active' : ''} onClick={() => setViewMode('back')}>후면</button>
          </div>
          {onOpenBodySettings && (
            <button type="button" className="outfit-3d-body-btn" onClick={onOpenBodySettings} title="내 체형 수정">
              <SlidersHorizontal size={13} /> 체형
            </button>
          )}
        </div>
      </div>

      {onChangeBodyFit && (
        <div className="avatar-preset-bar" role="group" aria-label="아바타 선택">
          {KOREAN_AVATARS.map(preset => (
            <button
              key={preset.id}
              type="button"
              className={`avatar-preset-pill ${activePreset.id === preset.id ? 'active' : ''}`}
              onClick={() => selectAvatarPreset(preset)}
            >
              {preset.label}
            </button>
          ))}
        </div>
      )}

      <div className="outfit-3d-viewport">
        <div ref={mountRef} className="outfit-3d-canvas" />
        {loading && (
          <div className="mannequin-3d-overlay">
            <Loader2 size={22} className="spin" />
            <span>3D 아바타를 준비하고 있어요…</span>
          </div>
        )}
        {error && !loading && (
          <div className="mannequin-3d-overlay error">
            <span>{error}</span>
          </div>
        )}

        {/* Focus & Zoom HUD (bottom-left) */}
        <div className="mannequin-zoom-hud" role="group" aria-label="확대 및 시점 초점">
          <div className="mannequin-focus-pills">
            <button type="button" className={focusZone === 'full' ? 'active' : ''} onClick={() => setFocusZone('full')}>전신</button>
            <button type="button" className={focusZone === 'face' ? 'active' : ''} onClick={() => setFocusZone('face')}>얼굴</button>
            <button type="button" className={focusZone === 'upper' ? 'active' : ''} onClick={() => setFocusZone('upper')}>상체</button>
            <button type="button" className={focusZone === 'lower' ? 'active' : ''} onClick={() => setFocusZone('lower')}>하체</button>
          </div>
          <div className="mannequin-zoom-btns">
            <button type="button" aria-label="축소" title="축소" onClick={() => stepZoom(1.18)}><ZoomOut size={13} /></button>
            <button type="button" className="zoom-pct-btn" title="기본 배율로 초기화" onClick={resetCamera}>{zoomPct}%</button>
            <button type="button" aria-label="확대" title="확대" onClick={() => stepZoom(0.84)}><ZoomIn size={13} /></button>
          </div>
        </div>

        <span className="mannequin-drag-hint">드래그 회전 · 휠 확대 · Shift+드래그 상하이동</span>
      </div>

      {showGuides && (hemReadout.upper || hemReadout.bottom) && (
        <div className="outfit-hem-readout">
          {hemReadout.upper && <span className="hem-pill upper"><i /> {hemReadout.upper}</span>}
          {hemReadout.bottom && <span className="hem-pill bottom"><i /> {hemReadout.bottom}</span>}
        </div>
      )}

      {enableHeatmapToggle && showHeatmap && (
        <div className="fit-heatmap-panel compact">
          <div className="fit-heatmap-legend">
            <span className="hm-legend-title">여유·끼임 히트맵</span>
            <div className="hm-legend-scale">
              <span><i className="hm-dot tight" /> 끼임</span>
              <span><i className="hm-dot good" /> 적당</span>
              <span><i className="hm-dot loose" /> 여유</span>
            </div>
          </div>
          {heatmapSummary.length > 0 && (
            <div className="fit-heatmap-zones">
              {heatmapSummary.map(z => (
                <div key={z.region} className={`hm-zone-chip status-${z.status}`}>
                  <span className="hm-zone-label">{z.label}</span>
                  <b>{z.ease_cm >= 0 ? `+${z.ease_cm}cm` : `${z.ease_cm}cm`}</b>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
