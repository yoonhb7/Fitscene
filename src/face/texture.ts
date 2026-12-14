import type { FaceMeshData } from './types';
import type { Landmark } from './upstream/types';
import type { CustomHeadFitRuntime } from './upstream/customHeadGeometryFit';
import { membership } from './assets.ts';

export interface TextureView {
  canvas: OffscreenCanvas; landmarks: Landmark[]; slot: string;
}
const OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

function solve4(matrix: number[][], rhs: number[]) {
  const a = matrix.map((row, i) => [...row, rhs[i]]);
  for (let i = 0; i < 4; i++) {
    let pivot = i;
    for (let j = i + 1; j < 4; j++) if (Math.abs(a[j][i]) > Math.abs(a[pivot][i])) pivot = j;
    [a[i], a[pivot]] = [a[pivot], a[i]];
    const d = a[i][i];
    if (Math.abs(d) < 1e-12) throw new Error('사진의 촬영 각도를 안정적으로 계산하지 못했어요.');
    for (let k = i; k <= 4; k++) a[i][k] /= d;
    for (let j = 0; j < 4; j++) if (j !== i) {
      const factor = a[j][i]; for (let k = i; k <= 4; k++) a[j][k] -= factor * a[i][k];
    }
  }
  return a.map(row => row[4]);
}
export function vertexNormals(positions: Float32Array, indices: Uint32Array) {
  const n = new Float32Array(positions.length);
  for (let t = 0; t < indices.length; t += 3) {
    const a=indices[t]*3,b=indices[t+1]*3,c=indices[t+2]*3;
    const ax=positions[b]-positions[a], ay=positions[b+1]-positions[a+1], az=positions[b+2]-positions[a+2];
    const bx=positions[c]-positions[a], by=positions[c+1]-positions[a+1], bz=positions[c+2]-positions[a+2];
    const x=ay*bz-az*by,y=az*bx-ax*bz,z=ax*by-ay*bx;
    for (const i of [a,b,c]) {n[i]+=x;n[i+1]+=y;n[i+2]+=z;}
  }
  for(let i=0;i<n.length;i+=3){const d=Math.hypot(n[i],n[i+1],n[i+2])||1;n[i]/=d;n[i+1]/=d;n[i+2]/=d;}
  return n;
}

// Fit a weak-perspective camera, then use local landmark residuals to align
// eyebrows/lips to UV geometry. MediaPipe Z is NOT treated as metric depth.
export function projectPhoto(positions: Float32Array, runtime: CustomHeadFitRuntime, landmarks: Landmark[]) {
  const rows = runtime.anchorVertexIndices.map(i => [positions[i*3]*5,(positions[i*3+1]-.25)*5,positions[i*3+2]*5,1]);
  const normal=Array.from({length:4},()=>[0,0,0,0]), bu=[0,0,0,0],bv=[0,0,0,0];
  rows.forEach((row,i)=>{const p=landmarks[runtime.landmarkIndices[i]],w=runtime.pointWeights[i]**2;
    for(let a=0;a<4;a++){bu[a]+=row[a]*p.x*w;bv[a]+=row[a]*p.y*w;for(let b=0;b<4;b++)normal[a][b]+=row[a]*row[b]*w;}});
  for(let a=0;a<3;a++)normal[a][a]+=1e-5;
  const u=solve4(normal,bu),v=solve4(normal,bv);
  const camera=[u[2]*v[1]-u[1]*v[2],u[0]*v[2]-u[2]*v[0],u[1]*v[0]-u[0]*v[1]];
  const length=Math.hypot(...camera)||1;for(let i=0;i<3;i++)camera[i]/=length;
  const residuals=rows.map((row,i)=>{const p=landmarks[runtime.landmarkIndices[i]];return [p.x-row.reduce((s,x,a)=>s+x*u[a],0),p.y-row.reduce((s,x,a)=>s+x*v[a],0)];});
  const xy=new Float32Array(positions.length/3*2);
  for(let i=0;i<positions.length/3;i++){
    const row=[positions[i*3]*5,(positions[i*3+1]-.25)*5,positions[i*3+2]*5,1];
    let x=row.reduce((s,a,j)=>s+a*u[j],0),y=row.reduce((s,a,j)=>s+a*v[j],0),dx=0,dy=0,total=0;
    for(let j=0;j<rows.length;j++){
      const distance=(rows[j][0]-row[0])**2+(rows[j][1]-row[1])**2+(rows[j][2]-row[2])**2;
      const w=1/((distance+.001)**2);dx+=residuals[j][0]*w;dy+=residuals[j][1]*w;total+=w;
    }
    xy[i*2]=x+dx/total;xy[i*2+1]=y+dy/total;
  }
  const error=Math.sqrt(residuals.reduce((s,r)=>s+r[0]**2+r[1]**2,0)/rows.length);
  return {xy,camera,error};
}

function sampleSkin(view: TextureView) {
  const {canvas,landmarks}=view,ctx=canvas.getContext('2d',{willReadFrequently:true})!;
  const colors:number[][]=[];
  for(const id of [50,101,205,280,330,425]){
    const p=landmarks[id],x=clamp(Math.round(p.x*canvas.width),2,canvas.width-3),y=clamp(Math.round(p.y*canvas.height),2,canvas.height-3);
    const data=ctx.getImageData(x-2,y-2,5,5).data;
    for(let i=0;i<data.length;i+=4)if(data[i]>40&&data[i+1]>25&&data[i+2]>15)colors.push([data[i],data[i+1],data[i+2]]);
  }
  if(!colors.length)return [205,164,135];
  return [0,1,2].map(axis=>{const xs=colors.map(c=>c[axis]).sort((a,b)=>a-b);return xs[Math.floor(xs.length/2)];});
}

export async function bakeFaceTexture(mesh: FaceMeshData, positions: Float32Array, runtime: CustomHeadFitRuntime, views: TextureView[], progress: (value:number)=>void) {
  const size=1024, pixels=size*size;
  const rgb=new Float32Array(pixels*3), weights=new Float32Array(pixels);
  const skin=sampleSkin(views[0]), exterior=membership(mesh,'skin_exterior'),normals=vertexNormals(positions,mesh.indices);
  const errors:number[]=[];
  for(let vi=0;vi<views.length;vi++){
    const view=views[vi],w=view.canvas.width,h=view.canvas.height;
    const viewSkin=sampleSkin(view),gain=skin.map((value,i)=>clamp(value/Math.max(1,viewSkin[i]),.82,1.18));
    const source=view.canvas.getContext('2d',{willReadFrequently:true})!.getImageData(0,0,w,h).data;
    const maskCanvas=new OffscreenCanvas(w,h),maskCtx=maskCanvas.getContext('2d')!;
    maskCtx.beginPath();OVAL.forEach((id,i)=>{const p=view.landmarks[id];if(!i)maskCtx.moveTo(p.x*w,p.y*h);else maskCtx.lineTo(p.x*w,p.y*h);});maskCtx.closePath();maskCtx.fillStyle='white';maskCtx.fill();
    const mask=maskCtx.getImageData(0,0,w,h).data;
    const {xy,camera,error}=projectPhoto(positions,runtime,view.landmarks);errors.push(error);
    const facing=new Float32Array(positions.length/3);
    for(let i=0;i<facing.length;i++)facing[i]=Math.max(0,normals[i*3]*camera[0]+normals[i*3+1]*camera[1]+normals[i*3+2]*camera[2]);
    for(let t=0;t<mesh.indices.length;t+=3){
      const a=mesh.indices[t],b=mesh.indices[t+1],c=mesh.indices[t+2];
      if(!exterior[a]||!exterior[b]||!exterior[c]||Math.max(facing[a],facing[b],facing[c])<.18)continue;
      const ax=mesh.uv[a*2]*(size-1),ay=(1-mesh.uv[a*2+1])*(size-1),bx=mesh.uv[b*2]*(size-1),by=(1-mesh.uv[b*2+1])*(size-1),cx=mesh.uv[c*2]*(size-1),cy=(1-mesh.uv[c*2+1])*(size-1);
      const denominator=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy);if(Math.abs(denominator)<1e-7)continue;
      const xmin=clamp(Math.floor(Math.min(ax,bx,cx)),0,size-1),xmax=clamp(Math.ceil(Math.max(ax,bx,cx)),0,size-1),ymin=clamp(Math.floor(Math.min(ay,by,cy)),0,size-1),ymax=clamp(Math.ceil(Math.max(ay,by,cy)),0,size-1);
      for(let y=ymin;y<=ymax;y++)for(let x=xmin;x<=xmax;x++){
        const ba=((by-cy)*(x-cx)+(cx-bx)*(y-cy))/denominator,bb=((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/denominator,bc=1-ba-bb;
        if(ba<-.001||bb<-.001||bc<-.001)continue;
        const sx=(xy[a*2]*ba+xy[b*2]*bb+xy[c*2]*bc)*(w-1),sy=(xy[a*2+1]*ba+xy[b*2+1]*bb+xy[c*2+1]*bc)*(h-1);
        if(sx<1||sx>=w-2||sy<1||sy>=h-2)continue;
        const ix=Math.floor(sx),iy=Math.floor(sy),sourceOffset=(iy*w+ix)*4;
        if(mask[sourceOffset+3]<200)continue;
        const weight=(facing[a]*ba+facing[b]*bb+facing[c]*bc)**5*(view.slot==='front'?1.15:1);
        if(weight<.003)continue;
        const destination=y*size+x,fx=sx-ix,fy=sy-iy;
        weights[destination]+=weight;
        for(let channel=0;channel<3;channel++){
          const top=source[sourceOffset+channel]*(1-fx)+source[sourceOffset+4+channel]*fx;
          const bottom=source[sourceOffset+w*4+channel]*(1-fx)+source[sourceOffset+w*4+4+channel]*fx;
          rgb[destination*3+channel]+=clamp((top*(1-fy)+bottom*fy)*gain[channel],0,255)*weight;
        }
      }
    }
    progress((vi+1)/views.length);
  }
  const output=new Uint8ClampedArray(pixels*4);let covered=0;
  for(let i=0;i<pixels;i++){
    const alpha=clamp(weights[i]/.08,0,1);if(alpha>.5)covered++;
    for(let channel=0;channel<3;channel++)output[i*4+channel]=weights[i]>0?rgb[i*3+channel]/weights[i]*alpha+skin[channel]*(1-alpha):skin[channel];
    output[i*4+3]=255;
  }
  if(covered<1500)throw new Error('사진을 얼굴 표면에 맞추지 못했어요. 얼굴이 선명한 정면 사진으로 다시 시도해 주세요.');
  const atlas=new OffscreenCanvas(size,size);atlas.getContext('2d')!.putImageData(new ImageData(output,size,size),0,0);
  const blob=await atlas.convertToBlob({type:'image/jpeg',quality:.93});
  const buffer=new Uint8Array(await blob.arrayBuffer());let binary='';for(let i=0;i<buffer.length;i+=8192)binary+=String.fromCharCode(...buffer.subarray(i,i+8192));
  return {texture:`data:image/jpeg;base64,${btoa(binary)}`,skin:'#'+skin.map(x=>Math.round(x).toString(16).padStart(2,'0')).join(''),errors,coverage:covered/pixels};
}
