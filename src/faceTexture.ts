/**
 * High-DPI (1024x1024) procedural Korean-style stylized 3D character face texture.
 * Renders crisp K-beauty / ZEPETO-inspired eyes (monolid/inner-double/almond/gentle,
 * gradient iris, dual catchlights, subtle aegyo-sal), tapered Korean eyebrows,
 * soft peach/rose cheek blush, and gradient MLBB lips directly onto the head UV.
 */
import * as THREE from 'three';
import type { CharacterStyle } from './core';

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const full = clean.length === 3 ? clean.split('').map(c => c + c).join('') : clean;
  const n = parseInt(full, 16);
  if (Number.isNaN(n)) return [236, 206, 186];
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function shadeHex(hex: string, factor: number): string {
  const [r, g, b] = hexToRgb(hex);
  const clamp = (v: number) => Math.max(0, Math.min(255, Math.round(v)));
  return `rgb(${clamp(r * factor)}, ${clamp(g * factor)}, ${clamp(b * factor)})`;
}

export function createKoreanFaceTexture(
  skinHex: string,
  hairHex: string,
  char: Required<CharacterStyle>,
): THREE.CanvasTexture {
  const W = 1024;
  const H = 1024;
  const c = document.createElement('canvas');
  c.width = W;
  c.height = H;
  const ctx = c.getContext('2d')!;

  // Base skin fill with subtle warm studio shading around jawline/temples
  ctx.fillStyle = skinHex;
  ctx.fillRect(0, 0, W, H);

  // On Three.js SphereGeometry rotated so u=0.5 faces +Z (front center = x:512, y:512)
  const cx = W * 0.5;
  const cy = H * 0.51;

  // Soft facial warm glow in center T-zone & subtle contour along jaw/sides
  const faceGlow = ctx.createRadialGradient(cx, cy - 20, 40, cx, cy, 310);
  faceGlow.addColorStop(0, 'rgba(255, 248, 242, 0.22)');
  faceGlow.addColorStop(0.7, 'rgba(255, 240, 232, 0.04)');
  faceGlow.addColorStop(1, 'rgba(135, 92, 72, 0.14)');
  ctx.fillStyle = faceGlow;
  ctx.fillRect(0, 0, W, H);

  // Soft K-beauty cheek blush (always subtle warmth, stronger when blush=true)
  const blushAlpha = char.blush ? 0.34 : 0.14;
  for (const side of [-1, 1]) {
    const bx = cx + side * 98;
    const by = cy + 54;
    const grad = ctx.createRadialGradient(bx, by, 6, bx, by, 56);
    grad.addColorStop(0, `rgba(238, 134, 136, ${blushAlpha})`);
    grad.addColorStop(0.55, `rgba(242, 152, 148, ${blushAlpha * 0.45})`);
    grad.addColorStop(1, 'rgba(242, 152, 148, 0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(bx, by, 58, 0, Math.PI * 2);
    ctx.fill();
  }

  // Subtle nose bridge & tip highlight + soft shadow under nose
  const noseShade = ctx.createRadialGradient(cx, cy + 44, 2, cx, cy + 44, 24);
  noseShade.addColorStop(0, 'rgba(145, 95, 76, 0.16)');
  noseShade.addColorStop(1, 'rgba(145, 95, 76, 0)');
  ctx.fillStyle = noseShade;
  ctx.beginPath();
  ctx.ellipse(cx, cy + 44, 22, 12, 0, 0, Math.PI * 2);
  ctx.fill();

  // === Korean Stylized Eyes (ZEPETO / Pixar expressive proportions) ===
  const eyeY = cy + 8;
  const eyeOffsetX = 64;
  const eyeStyle = char.eyeStyle; // 'natural' (속쌍) | 'sharp' (무쌍 시크) | 'gentle' (순한 눈) | 'wide' (유쌍 또렷)
  const isMasc = char.gender === 'masculine';

  for (const side of [-1, 1]) {
    const ex = cx + side * eyeOffsetX;
    ctx.save();
    ctx.translate(ex, eyeY);
    if (side === -1) ctx.scale(-1, 1); // draw right-eye anatomy symmetrically

    const ew = eyeStyle === 'wide' ? 48 : eyeStyle === 'sharp' ? 48 : 45;
    const eh = eyeStyle === 'sharp' ? (isMasc ? 23 : 27) : eyeStyle === 'wide' ? 37 : eyeStyle === 'gentle' ? 33 : (isMasc ? 27 : 31);
    const tilt = eyeStyle === 'sharp' ? -0.09 : eyeStyle === 'gentle' ? 0.08 : -0.02;
    ctx.rotate(tilt);

    // Subtle lower aegyo-sal (애교살) soft highlight + shadow
    ctx.strokeStyle = 'rgba(156, 108, 92, 0.24)';
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.moveTo(-ew * 0.65, eh * 0.88);
    ctx.quadraticCurveTo(0, eh * 1.18, ew * 0.65, eh * 0.84);
    ctx.stroke();

    // Eye white (sclera) clipped almond shape
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(-ew, 2);
    ctx.bezierCurveTo(-ew * 0.55, -eh * 1.15, ew * 0.55, -eh * 1.05, ew, 0);
    ctx.bezierCurveTo(ew * 0.55, eh * 0.82, -ew * 0.55, eh * 0.85, -ew, 2);
    ctx.closePath();

    const scleraGrad = ctx.createLinearGradient(0, -eh, 0, eh);
    scleraGrad.addColorStop(0, '#e8e8ee');
    scleraGrad.addColorStop(0.32, '#ffffff');
    scleraGrad.addColorStop(1, '#faf8f7');
    ctx.fillStyle = scleraGrad;
    ctx.fill();
    ctx.clip();

    // Rich gradient iris
    const irisR = eyeStyle === 'sharp' ? 24 : eyeStyle === 'wide' ? 31 : 27.5;
    const irisY = -1;
    const irisGrad = ctx.createRadialGradient(0, irisY + 4, 3, 0, irisY, irisR);
    irisGrad.addColorStop(0, shadeHex(char.eyeColor, 1.55));
    irisGrad.addColorStop(0.55, char.eyeColor);
    irisGrad.addColorStop(1, '#0e0c0c');
    ctx.fillStyle = irisGrad;
    ctx.beginPath();
    ctx.arc(0, irisY, irisR, 0, Math.PI * 2);
    ctx.fill();

    // Crisp pupil
    ctx.fillStyle = '#09080a';
    ctx.beginPath();
    ctx.arc(0, irisY, irisR * 0.48, 0, Math.PI * 2);
    ctx.fill();

    // Upper eyelid soft shadow inside iris
    const lidShadow = ctx.createLinearGradient(0, -eh, 0, -eh * 0.1);
    lidShadow.addColorStop(0, 'rgba(18, 14, 18, 0.42)');
    lidShadow.addColorStop(1, 'rgba(18, 14, 18, 0)');
    ctx.fillStyle = lidShadow;
    ctx.fillRect(-ew, -eh, ew * 2, eh);

    // Dual lively catchlights (key spark + soft lower bounce)
    ctx.fillStyle = 'rgba(255, 255, 255, 0.98)';
    ctx.beginPath();
    ctx.ellipse(-8, irisY - 8, 6.2, 5.0, -0.3, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = 'rgba(255, 255, 255, 0.78)';
    ctx.beginPath();
    ctx.arc(9, irisY + 9, 3.0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Clean Korean upper eyeliner + subtle outer flick
    ctx.strokeStyle = '#181517';
    ctx.lineWidth = isMasc ? 5.6 : 6.8;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(-ew - 1, 2);
    ctx.bezierCurveTo(-ew * 0.52, -eh * 1.15, ew * 0.56, -eh * 1.05, ew + (isMasc ? 2 : 6), eyeStyle === 'gentle' ? 3 : -2);
    ctx.stroke();

    // Subtle delicate lashes for feminine / wide look
    if (!isMasc || eyeStyle === 'wide') {
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      ctx.moveTo(ew - 1, -2);
      ctx.lineTo(ew + 9, -9);
      ctx.moveTo(ew - 8, -8);
      ctx.lineTo(ew + 1, -15);
      ctx.stroke();
    }

    // Soft double-eyelid crease (속쌍/유쌍 — omitted for clean 무쌍 sharp)
    if (eyeStyle === 'wide' || eyeStyle === 'natural' || eyeStyle === 'gentle') {
      const creaseOffset = eyeStyle === 'wide' ? 9 : 6;
      ctx.strokeStyle = 'rgba(130, 88, 74, 0.45)';
      ctx.lineWidth = 2.3;
      ctx.beginPath();
      ctx.moveTo(-ew * 0.75, -eh * 0.45 - creaseOffset * 0.4);
      ctx.quadraticCurveTo(0, -eh * 1.15 - creaseOffset, ew * 0.78, -eh * 0.35 - creaseOffset * 0.3);
      ctx.stroke();
    }

    // Soft lower lashline
    ctx.strokeStyle = 'rgba(72, 52, 48, 0.32)';
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    ctx.moveTo(-ew * 0.7, eh * 0.52);
    ctx.quadraticCurveTo(0, eh * 0.85, ew * 0.75, eh * 0.42);
    ctx.stroke();

    ctx.restore();

    // === Korean Tapered Eyebrows (일자 / 아치 / 진한 / 부드러운) ===
    ctx.save();
    ctx.translate(ex, eyeY - (isMasc ? 52 : 58));
    if (side === -1) ctx.scale(-1, 1);

    const browColor = shadeHex(hairHex, 0.92);
    ctx.fillStyle = browColor;
    ctx.globalAlpha = 0.88;
    const bh = char.browStyle === 'thick' ? 11.5 : char.browStyle === 'soft' ? 7.5 : (isMasc ? 10 : 8.5);
    const archY = char.browStyle === 'arched' ? -10 : char.browStyle === 'soft' ? -2 : -4;
    const tailY = char.browStyle === 'soft' ? 7 : char.browStyle === 'arched' ? 4 : 2;

    ctx.beginPath();
    ctx.moveTo(-42, 4);
    ctx.quadraticCurveTo(-8, archY - bh * 0.65, 22, archY - bh * 0.2);
    ctx.quadraticCurveTo(42, tailY - 2, 50, tailY + 3);
    ctx.quadraticCurveTo(36, tailY + bh * 0.45, 16, archY + bh * 0.55);
    ctx.quadraticCurveTo(-12, bh * 0.75, -42, 4 + bh * 0.55);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  // === Korean Gradient MLBB Lips ===
  const mouthY = cy + 94;
  const mouthW = char.mouthStyle === 'smile' ? 44 : char.mouthStyle === 'chic' ? 35 : 38;
  ctx.save();
  ctx.translate(cx, mouthY);

  // Soft gradient lip tint
  const lipGrad = ctx.createRadialGradient(0, 2, 4, 0, 2, mouthW * 1.15);
  lipGrad.addColorStop(0, char.lipColor);
  lipGrad.addColorStop(0.68, char.lipColor);
  lipGrad.addColorStop(1, 'rgba(235, 175, 165, 0)');

  ctx.fillStyle = lipGrad;
  ctx.globalAlpha = isMasc ? 0.55 : 0.82;
  ctx.beginPath();
  if (char.mouthStyle === 'smile') {
    ctx.moveTo(-mouthW, -3);
    ctx.quadraticCurveTo(-mouthW * 0.35, -10, 0, -6);
    ctx.quadraticCurveTo(mouthW * 0.35, -10, mouthW, -3);
    ctx.quadraticCurveTo(mouthW * 0.45, 20, 0, 20);
    ctx.quadraticCurveTo(-mouthW * 0.45, 20, -mouthW, -3);
  } else {
    ctx.moveTo(-mouthW, 0);
    ctx.quadraticCurveTo(-mouthW * 0.35, -11, 0, -7);
    ctx.quadraticCurveTo(mouthW * 0.35, -11, mouthW, 0);
    ctx.quadraticCurveTo(mouthW * 0.45, 14, 0, 15);
    ctx.quadraticCurveTo(-mouthW * 0.45, 14, -mouthW, 0);
  }
  ctx.closePath();
  ctx.fill();

  // Smile teeth hint or clean lip line
  ctx.globalAlpha = 1;
  if (char.mouthStyle === 'smile') {
    ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
    ctx.beginPath();
    ctx.moveTo(-mouthW * 0.62, 0);
    ctx.quadraticCurveTo(0, 4, mouthW * 0.62, 0);
    ctx.quadraticCurveTo(0, 11, -mouthW * 0.62, 0);
    ctx.closePath();
    ctx.fill();
  }

  // Crisp subtle mouth parting line & lifted corners
  ctx.strokeStyle = shadeHex(char.lipColor, 0.62);
  ctx.lineWidth = 2.4;
  ctx.lineCap = 'round';
  ctx.beginPath();
  if (char.mouthStyle === 'smile') {
    ctx.moveTo(-mouthW * 0.92, -3);
    ctx.quadraticCurveTo(0, 10, mouthW * 0.92, -3);
  } else if (char.mouthStyle === 'chic') {
    ctx.moveTo(-mouthW * 0.86, 1);
    ctx.quadraticCurveTo(0, 2.5, mouthW * 0.86, 1);
  } else {
    ctx.moveTo(-mouthW * 0.88, -1);
    ctx.quadraticCurveTo(0, 4.5, mouthW * 0.88, -1);
  }
  ctx.stroke();

  // Subtle lower-lip gloss highlight
  ctx.fillStyle = 'rgba(255, 255, 255, 0.32)';
  ctx.beginPath();
  ctx.ellipse(0, 8, 12, 3, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  const texture = new THREE.CanvasTexture(c);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  texture.needsUpdate = true;
  return texture;
}
