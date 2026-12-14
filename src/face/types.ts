export type FaceSlot = 'front' | 'left' | 'right';
export type FacePhotos = Partial<Record<FaceSlot, string>>;
export const FACE_VIEWS: { slot: FaceSlot; label: string; hint: string }[] = [
  { slot: 'front', label: '정면', hint: '필수 · 눈높이에서 무표정으로' },
  { slot: 'left', label: '왼쪽 30~60°', hint: '선택 · 코와 양쪽 눈이 보이게' },
  { slot: 'right', label: '오른쪽 30~60°', hint: '선택 · 반대쪽 얼굴도 함께' },
];
export interface FaceViewReport {
  slot: FaceSlot; landmarks: number; yaw: number; neutral: number; projectionError: number;
}
export interface GeneratedFace {
  version: 1; model: 'GNM Head v3' | '3DDFA_V2 ONNX'; createdAt: string;
  positions: number[]; identity: number[]; texture: string; skin: string;
  views: FaceViewReport[]; warnings: string[];
  fit: { initialRmse: number; fittedRmse: number; iterations: number };
}
export interface FaceProgress { percent: number; message: string }
export interface FaceMeshData {
  positions: Float32Array; normals: Float32Array; uv: Float32Array; indices: Uint32Array;
  groups: Map<string, Uint16Array>;
}
