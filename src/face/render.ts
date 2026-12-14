import * as THREE from 'three';
import { loadFaceMesh } from './assets';
import { installGnmEyeMaterials } from './upstream/gnmEyes';
import type { GeneratedFace } from './types';

export async function createPersonalHead(face: GeneratedFace) {
  const data=await loadFaceMesh();
  if(face.version!==1||face.positions.length!==data.positions.length||face.positions.some(x=>!Number.isFinite(x)))throw new Error('저장된 얼굴 모델을 읽을 수 없어요. 얼굴을 다시 생성해 주세요.');
  const geometry=new THREE.BufferGeometry();
  const joinedPositions=new Float32Array(face.positions),chin=face.positions[12346*3+1];
  // Blend only the scan's lower neck into the mannequin's circular neck.
  // Facial identity vertices above the chin are left unchanged.
  for(let i=0;i<joinedPositions.length;i+=3){const y=joinedPositions[i+1];if(y>=chin-.015)continue;const blend=Math.min(1,(chin-.015-y)/.04),radius=Math.hypot(joinedPositions[i],joinedPositions[i+2]-.015);const factor=1+(Math.min(1,.067/Math.max(radius,1e-6))-1)*blend;joinedPositions[i]*=factor;joinedPositions[i+2]=.015+(joinedPositions[i+2]-.015)*factor;}
  geometry.setAttribute('position',new THREE.BufferAttribute(joinedPositions,3));
  geometry.setAttribute('uv',new THREE.BufferAttribute(data.uv.slice(),2));
  // GNM includes a flared scan boundary below the neck. Trim that boundary
  // before joining the head to the existing full-body mannequin.
  const neckCut=face.positions[12346*3+1]-.045;
  const triangles:number[]=[];
  for(let i=0;i<data.indices.length;i+=3){const a=data.indices[i],b=data.indices[i+1],c=data.indices[i+2];if(Math.min(face.positions[a*3+1],face.positions[b*3+1],face.positions[c*3+1])>=neckCut)triangles.push(a,b,c);}
  geometry.setIndex(triangles);geometry.computeVertexNormals();
  const texture=await new THREE.TextureLoader().loadAsync(face.texture);texture.colorSpace=THREE.SRGBColorSpace;texture.anisotropy=4;
  const material=new THREE.MeshStandardMaterial({map:texture,roughness:.84,side:THREE.DoubleSide});
  const mesh=new THREE.Mesh(geometry,material);mesh.name='FITSCENE_GNM_PERSONAL_HEAD';mesh.castShadow=true;mesh.receiveShadow=true;
  installGnmEyeMaterials(mesh,material,1,true,'dark_brown',{vertexCount:data.positions.length/3,groups:data.groups});
  geometry.computeBoundingBox();
  // Original GNM units are metres. Keep the true shape, eyes and neck as a mesh.
  mesh.scale.setScalar(1.1);mesh.position.set(0,1.48,-.03);
  return mesh;
}
export function disposePersonalHead(mesh:THREE.Mesh){
  mesh.geometry.dispose();for(const material of (Array.isArray(mesh.material)?mesh.material:[mesh.material])){(material as THREE.MeshStandardMaterial).map?.dispose();material.dispose();}
}
