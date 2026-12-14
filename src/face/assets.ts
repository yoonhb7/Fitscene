import type { FaceMeshData } from './types';
export async function localAsset(path: string) {
  const response = await fetch(`/models/face/${path}`);
  if (!response.ok) throw new Error(`얼굴 모델을 불러오지 못했어요 (${response.status}). 앱을 다시 실행해 주세요.`);
  return response;
}
export async function gunzipAsset(path: string) {
  const response = await localAsset(path);
  return new Response(response.body!.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}
function anatomy(buffer: ArrayBuffer) {
  const view = new DataView(buffer), decoder = new TextDecoder();
  if (decoder.decode(new Uint8Array(buffer, 0, 4)) !== 'GNA1') throw new Error('얼굴 부위 데이터 형식 오류');
  let offset = 10;
  const groups = new Map<string, Uint16Array>();
  for (let i = 0; i < view.getUint16(8, true); i++) {
    const length = view.getUint8(offset++);
    const name = decoder.decode(new Uint8Array(buffer, offset, length)); offset += length;
    const count = view.getUint32(offset, true); offset += 4;
    const values = new Uint16Array(count);
    for (let j = 0; j < count; j++) values[j] = view.getUint16(offset + j * 2, true);
    offset += count * 2; groups.set(name, values);
  }
  return groups;
}
let meshPromise: Promise<FaceMeshData> | undefined;
export function loadFaceMesh() {
  return meshPromise ??= Promise.all([
    gunzipAsset('gnm_mesh.bin.gz'), localAsset('gnm_anatomy.gna').then(r => r.arrayBuffer()),
  ]).then(([buffer, groups]) => {
    if (new TextDecoder().decode(new Uint8Array(buffer, 0, 4)) !== 'FSM1') throw new Error('GNM 메시 형식 오류');
    const view = new DataView(buffer), vertices = view.getUint32(4, true), count = view.getUint32(8, true);
    let offset = 12;
    const positions = new Float32Array(buffer, offset, vertices * 3); offset += positions.byteLength;
    const normals = new Float32Array(buffer, offset, vertices * 3); offset += normals.byteLength;
    const uv = new Float32Array(buffer, offset, vertices * 2); offset += uv.byteLength;
    const indices = new Uint32Array(buffer, offset, count);
    return { positions, normals, uv, indices, groups: anatomy(groups) };
  }).catch(e => { meshPromise = undefined; throw e; });
}
export function membership(mesh: FaceMeshData, name: string) {
  const result = new Uint8Array(mesh.positions.length / 3);
  for (const index of mesh.groups.get(name) || []) result[index] = 1;
  return result;
}
