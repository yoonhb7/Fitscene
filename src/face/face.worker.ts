/// <reference lib="webworker" />
import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import { localAsset, gunzipAsset, loadFaceMesh } from './assets';
import { parseWebIdentityRuntime, evaluateWebIdentity } from './upstream/webIdentityRuntime';
import { validateCustomHeadFitRuntime, canonicalizeCustomHeadLandmarks, buildCustomHeadTarget, solveCustomHeadGeometry } from './upstream/customHeadGeometryFit';
import { analyzeCustomHeadView } from './upstream/customHeadMeasurements';
import { bakeFaceTexture } from './texture';
import type { FaceSlot, GeneratedFace } from './types';

const report=(percent:number,message:string)=>self.postMessage({type:'progress',progress:{percent,message}});
type Request={photos:{slot:FaceSlot;bitmap:ImageBitmap}[]};
let landmarker:Promise<FaceLandmarker>|undefined;
async function detector(){
  return landmarker??=FilesetResolver.forVisionTasks('/models/face/wasm',true).then(files=>FaceLandmarker.createFromOptions(files,{
    baseOptions:{modelAssetPath:'/models/face/face_landmarker.task',delegate:'CPU'},
    runningMode:'IMAGE',numFaces:2,outputFaceBlendshapes:true,outputFacialTransformationMatrixes:true,
    minFaceDetectionConfidence:.5,minFacePresenceConfidence:.5,
  }));
}
async function generate(request:Request){
  if(!request.photos.some(p=>p.slot==='front'))throw new Error('정면 사진을 먼저 등록해 주세요.');
  report(5,'사진 분석 모델을 준비하고 있어요');
  const [model,runtime,identity,mesh]=await Promise.all([detector(),localAsset('gnm_custom_head_fit.json').then(r=>r.json()).then(validateCustomHeadFitRuntime),gunzipAsset('gnm_identity_basis.gni.gz').then(parseWebIdentityRuntime),loadFaceMesh()]);
  const views=[];const warnings:string[]=[];
  for(let i=0;i<request.photos.length;i++){
    const {slot,bitmap}=request.photos[i];
    const label=slot==='front'?'정면':slot==='left'?'왼쪽':'오른쪽';
    report(12+i*12,`${label} 사진의 눈·코·입과 윤곽을 분석하고 있어요`);
    const ratio=Math.min(1,1280/Math.max(bitmap.width,bitmap.height)),w=Math.round(bitmap.width*ratio),h=Math.round(bitmap.height*ratio);
    const canvas=new OffscreenCanvas(w,h);canvas.getContext('2d')!.drawImage(bitmap,0,0,w,h);bitmap.close();
    const result=model.detect(canvas);
    if(result.faceLandmarks.length!==1){
      const msg=`${label} 사진에서 ${result.faceLandmarks.length>1?'여러 얼굴이 보여요. 한 사람만 있는 사진을 선택해 주세요.':'얼굴을 찾지 못했어요. 얼굴이 선명하게 보이는 사진을 선택해 주세요.'}`;
      if(slot==='front')throw new Error(msg);
      warnings.push(`${label} 사진에서 얼굴을 찾지 못해 제외하고 나머지 사진으로 생성했어요.`);
      continue;
    }
    const landmarks=result.faceLandmarks[0];
    if(Math.abs(landmarks[152].y-landmarks[10].y)*h<72){
      if(slot==='front')throw new Error('정면 사진의 얼굴이 너무 작아요. 얼굴이 더 크게 보이는 사진을 올려 주세요.');
      warnings.push(`${label} 사진의 얼굴이 작아 제외하고 나머지 사진으로 생성했어요.`);
      continue;
    }
    const categories=result.faceBlendshapes[0]?.categories||[];
    const mappedBlendshapes=categories.map(c=>({name:c.categoryName,score:c.score}));
    let analysis;
    try{
      analysis=analyzeCustomHeadView(slot==='front'?'front':'profile',landmarks,mappedBlendshapes,w/h,true);
    }catch{
      if(slot==='front'){
        analysis=analyzeCustomHeadView('front',landmarks,mappedBlendshapes,w/h,false);
        warnings.push('정면 사진의 고개가 약간 돌아가 있어 기본 보정으로 생성했어요. 정면을 바라본 사진이면 더 자연스러워요.');
      }else{
        warnings.push(`${label} 사진의 측면 각도가 정면과 비슷해 제외하고 나머지 사진으로 생성했어요.`);
        continue;
      }
    }
    const matrix=result.facialTransformationMatrixes[0]?.data;
    const yaw=matrix?Math.atan2(matrix[8],matrix[10])*180/Math.PI:Math.atan(analysis.yawProxy*3)*180/Math.PI;
    if(analysis.neutralScore<.6)warnings.push(`${label} 사진에 표정이 있어 입 주변의 반영 강도를 낮췄어요.`);
    views.push({...analysis,canvas,slot,yaw,coordinates:canonicalizeCustomHeadLandmarks(landmarks,w/h,runtime.landmarkIndices)});
  }
  const front=views.find(v=>v.slot==='front')!, sides=views.filter(v=>v.slot!=='front');
  if(sides.length===2&&Math.sign(sides[0].yaw)===Math.sign(sides[1].yaw))warnings.push('두 측면 사진이 같은 방향으로 보여요. 반대쪽 사진을 추가하면 관찰 범위를 넓힐 수 있어요.');
  if(!sides.length)warnings.push('정면 한 장으로 생성했어요. 좌우 사진을 추가하면 얼굴 깊이와 옆모습을 함께 반영할 수 있어요.');
  report(52,'여러 각도의 얼굴 특징을 하나의 3D 얼굴에 맞추고 있어요');
  const targets=(sides.length?sides:[null]).map(side=>buildCustomHeadTarget(runtime,front,side));
  const target=new Float64Array(runtime.baseAnchors.length);
  for(const item of targets)for(let i=0;i<target.length;i++)target[i]+=item.target[i]/targets.length;
  const fitted=solveCustomHeadGeometry(runtime,target,targets[0].coordinateWeights,null,1);
  const positions=evaluateWebIdentity(identity,fitted.weights);
  report(65,'사진을 얼굴의 입체 표면에 맞춰 피부 텍스처를 만들고 있어요');
  const texture=await bakeFaceTexture(mesh,positions,runtime,[front,...sides],p=>report(65+Math.round(p*28),'각 사진에서 보이는 얼굴 부분을 합치고 있어요'));
  if(texture.errors.some(e=>e>.045))warnings.push('일부 사진과 3D 얼굴의 정렬 오차가 커요. 밝고 무표정인 사진으로 다시 생성하면 좋아요.');
  const face:GeneratedFace={version:1,model:'GNM Head v3',createdAt:new Date().toISOString(),positions:Array.from(positions),identity:Array.from(fitted.weights),texture:texture.texture,skin:texture.skin,
    views:views.map((v,i)=>({slot:v.slot,landmarks:v.landmarks.length,yaw:Math.round(v.yaw),neutral:v.neutralScore,projectionError:texture.errors[i]})),warnings,
    fit:{initialRmse:fitted.diagnostics.initialRmse,fittedRmse:fitted.diagnostics.fittedRmse,iterations:fitted.diagnostics.iterations}};
  report(100,'3D 얼굴 생성이 완료됐어요');self.postMessage({type:'result',face});
}
let running=false;
self.onmessage=async(event:MessageEvent<Request>)=>{
  if(running)return;running=true;
  try{await generate(event.data);}catch(error){for(const p of event.data.photos)try{p.bitmap.close();}catch{}self.postMessage({type:'error',message:error instanceof Error?error.message:String(error)});}
  finally{running=false;}
};
