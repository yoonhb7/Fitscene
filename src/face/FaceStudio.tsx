import { useEffect, useMemo, useRef, useState } from 'react';
import { Camera, CheckCircle2, ChevronDown, ChevronUp, Cpu, Info, Loader2, ScanFace, ShieldCheck, Trash2, Upload } from 'lucide-react';
import Avatar from '../Avatar';
import FaceCamera from './FaceCamera';
import { imageData, type Profile } from '../core';
import { FACE_VIEWS, type FacePhotos, type FaceProgress, type GeneratedFace, type FaceSlot } from './types';

type Engine = 'gnm' | '3ddfa';

interface ThreeDDFAResponse {
  model: string;
  pose: { yaw: number; pitch: number; roll: number };
  shape_params: number[];
  skin: string;
  inference_ms: number;
}

export default function FaceStudio({profile,onApply}:{profile:Profile;onApply:(face:GeneratedFace,photos:FacePhotos)=>void}){
  const [photos,setPhotos]=useState<FacePhotos>(profile.facePhotos||(profile.face?{front:profile.face}:{}));
  const [face,setFace]=useState<GeneratedFace|undefined>(profile.generatedFace);
  const [busy,setBusy]=useState(false),[progress,setProgress]=useState<FaceProgress>({percent:0,message:''});
  const [error,setError]=useState(''),[changed,setChanged]=useState(false);
  const [uploading,setUploading]=useState(0);
  const [hideHair,setHideHair]=useState(false);
  const [cameraSlot,setCameraSlot]=useState<FaceSlot|null>(null);
  const [showSides,setShowSides]=useState(()=>Boolean(profile.facePhotos?.left||profile.facePhotos?.right));
  const [engine,setEngine]=useState<Engine>('gnm');
  const [ddfaReady,setDdfaReady]=useState(false);
  const [ddfaInfo,setDdfaInfo]=useState<ThreeDDFAResponse|null>(null);
  const photosRef=useRef(photos),pendingUploads=useRef(0);
  const worker=useRef<Worker|null>(null),timer=useRef<ReturnType<typeof setTimeout>|null>(null);
  const requestId=useRef(0);
  const previewProfile=useMemo(()=>({...profile,generatedFace:face,face:undefined,hairStyle:hideHair?'none' as const:profile.hairStyle}),[profile,face,hideHair]);

  useEffect(()=>{
    let active=true;
    fetch('/api/health',{signal:AbortSignal.timeout(1800)})
      .then(r=>r.ok?r.json():null)
      .then(r=>{if(active&&r)setDdfaReady(Boolean(r.face_3ddfa_configured));})
      .catch(()=>{});
    return()=>{active=false;requestId.current++;worker.current?.terminate();if(timer.current)clearTimeout(timer.current)};
  },[]);

  async function upload(slot:FaceSlot,file?:File){
    if(!file)return false;setError('');pendingUploads.current++;setUploading(n=>n+1);
    try{
      const image=await imageData(file);
      const bitmap=await createImageBitmap(await (await fetch(image)).blob());
      const small=Math.min(bitmap.width,bitmap.height)<128;bitmap.close();
      if(small)throw Error('가로·세로 128px 이상 사진을 선택해 주세요. 선명한 원본 사진일수록 좋아요.');
      photosRef.current={...photosRef.current,[slot]:image};setPhotos(photosRef.current);setChanged(true);
      return true;
    }catch(e){setError((e as Error).message);return false;}
    finally{pendingUploads.current--;setUploading(n=>n-1);}
  }

  function removePhoto(slot:FaceSlot){
    const next={...photosRef.current};delete next[slot];photosRef.current=next;setPhotos(next);setChanged(true);
  }

  function cancel(){requestId.current++;worker.current?.terminate();worker.current=null;setBusy(false);setProgress({percent:0,message:''});}

  async function generate(){
    if(!photosRef.current.front||busy||pendingUploads.current)return;
    setBusy(true);setError('');setDdfaInfo(null);
    setProgress({percent:2,message:engine==='3ddfa'?'3DDFA_V2 ONNX 서버에서 정면 1장 분석 중…':'로컬 얼굴 모델을 준비하고 있어요'});
    const id=++requestId.current;
    try{
      const snapshot={...photosRef.current};
      let serverDdfa:ThreeDDFAResponse|null=null;
      if(engine==='3ddfa'){
        const res=await fetch('/api/face/reconstruct',{
          method:'POST',
          headers:{'Content-Type':'application/json'},
          body:JSON.stringify({image:snapshot.front}),
          signal:AbortSignal.timeout(30000),
        });
        const payload=await res.json().catch(()=>({detail:'3DDFA_V2 서버 응답을 읽지 못했어요.'}));
        if(!res.ok)throw new Error(payload.detail||'3DDFA_V2 서버 분석에 실패했어요.');
        serverDdfa=payload as ThreeDDFAResponse;
        if(id!==requestId.current)return;
        setDdfaInfo(serverDdfa);
        setProgress({percent:20,message:`3DDFA_V2 ONNX 분석 완료 (${serverDdfa.inference_ms}ms) · 3D 아바타 메시 연결 중`});
      }

      // 3DDFA_V2 mode uses front single photo cleanly; GNM mode uses front + any optional side photos with graceful fallback.
      const targetViews=engine==='3ddfa'
        ?FACE_VIEWS.filter(v=>v.slot==='front')
        :FACE_VIEWS.filter(v=>snapshot[v.slot]);
      const pending=await Promise.all(targetViews.map(async v=>({
        slot:v.slot,
        bitmap:await createImageBitmap(await(await fetch(snapshot[v.slot]!)).blob()),
      })));
      if(id!==requestId.current){pending.forEach(p=>p.bitmap.close());return;}

      const w=new Worker(new URL('./face.worker.ts',import.meta.url),{type:'module'});worker.current=w;
      const finish=()=>{w.terminate();worker.current=null;setBusy(false);if(timer.current)clearTimeout(timer.current)};
      w.onmessage=(event:MessageEvent<{type:string;progress:FaceProgress;face:GeneratedFace;message:string}>)=>{
        if(id!==requestId.current)return;
        if(event.data.type==='progress')setProgress(event.data.progress);
        else if(event.data.type==='result'){
          const resultFace:GeneratedFace=serverDdfa?{
            ...event.data.face,
            model:'3DDFA_V2 ONNX',
            warnings:[
              `3DDFA_V2 ONNX 정면 1장 추론 (${serverDdfa.inference_ms}ms · yaw ${serverDdfa.pose.yaw}° / pitch ${serverDdfa.pose.pitch}°) 결과를 적용했어요.`,
              ...event.data.face.warnings.filter(w=>!w.includes('정면 한 장으로')),
            ],
          }:event.data.face;
          setFace(resultFace);setChanged(false);finish();
        }else{setError(event.data.message);finish();}
      };
      w.onerror=event=>{setError(event.message||'얼굴 생성 중 오류가 발생했어요. 사진과 모델 파일을 확인해 주세요.');finish();};
      timer.current=setTimeout(()=>{setError('분석 시간이 길어졌어요. 사진 크기를 줄이거나 정면 1장으로 다시 시도해 주세요.');finish();},180000);
      w.postMessage({photos:pending},pending.map(p=>p.bitmap));
    }catch(e){setError((e as Error).message);cancel();}
  }

  const sideViews=FACE_VIEWS.filter(v=>v.slot!=='front');
  const sideCount=sideViews.filter(v=>photos[v.slot]).length;

  return <div className="face-studio">
    <div className="face-studio-intro">
      <span className="face-ai-icon"><ScanFace size={26}/></span>
      <div>
        <h3>정면 사진 1장으로, 입체적인 내 얼굴</h3>
        <p>정면 셀카 1장만 올려도 바로 생성돼요. 측면 사진이 어긋나도 자동으로 보정합니다.</p>
      </div>
      <span className="pill">{engine==='3ddfa'?'3DDFA_V2 ONNX':'GNM × MediaPipe'}</span>
    </div>

    <div className="face-engine-bar">
      <button className={engine==='gnm'?'active':''} disabled={busy} onClick={()=>{setEngine('gnm');setError('')}}>
        <ScanFace size={14}/><span><strong>브라우저 GNM (즉시 실행)</strong><small>정면 1장 기본 · 측면 자동 폴백</small></span>
      </button>
      <button className={engine==='3ddfa'?'active':''} disabled={busy} onClick={()=>{setEngine('3ddfa');setError('')}}>
        <Cpu size={14}/><span><strong>3DDFA_V2 ONNX (서버 · 1장)</strong><small>{ddfaReady?'모델 연결됨 · CPU 추론':'가중치 설치 필요'}</small></span>
      </button>
    </div>

    {engine==='3ddfa'&&!ddfaReady&&<div className="face-setup-hint"><Info size={15}/><div><strong>3DDFA_V2 ONNX 가중치가 아직 없습니다</strong><p>터미널에서 <code>python tools/setup_3ddfa_v2.py</code>를 실행해 <code>models/3ddfa_v2/mb1_120x120.onnx</code>를 받은 뒤 서버를 재시작하거나, 왼쪽 <b>브라우저 GNM</b>으로 바로 생성할 수 있어요.</p></div></div>}

    <div className="face-studio-grid">
      <section className="face-photos-panel">
        {cameraSlot!==null?<FaceCamera initialSlot={cameraSlot} photos={photos} onClose={()=>setCameraSlot(null)} onCapture={(slot,blob)=>upload(slot,new File([blob],`camera-${slot}.jpg`,{type:'image/jpeg'}))}/>:<>
          <div
            className={`face-front-hero ${photos.front?'has-photo':''}`}
            onDragOver={e=>e.preventDefault()}
            onDrop={e=>{e.preventDefault();upload('front',e.dataTransfer.files[0])}}
          >
            <label className="face-front-drop">
              {photos.front?<img src={photos.front} alt="정면 얼굴 사진"/>:<><Upload size={26}/><strong>정면 사진 1장 올리기</strong><small>여기로 끌어 놓거나 눌러서 선택 (필수)</small></>}
              <input type="file" accept="image/jpeg,image/png,image/webp" aria-label="정면 얼굴 사진" disabled={busy} onChange={e=>{upload('front',e.target.files?.[0]);e.target.value='';}}/>
              {photos.front&&<span className="face-photo-upload"><Upload size={12}/>정면 사진 바꾸기</span>}
            </label>
            {photos.front&&<button className="face-photo-remove" disabled={busy||uploading>0} aria-label="정면 사진 삭제" onClick={()=>removePhoto('front')}><Trash2 size={12}/></button>}
          </div>

          <div className="face-quick-actions">
            <button className="btn secondary" disabled={busy||uploading>0} onClick={()=>setCameraSlot('front')}><Camera size={15}/> 카메라로 정면 찍기</button>
            {engine==='gnm'&&<button className="btn secondary" disabled={busy} onClick={()=>setShowSides(s=>!s)}>
              {showSides?<ChevronUp size={15}/>:<ChevronDown size={15}/>} 측면 사진 추가 (선택{sideCount?` · ${sideCount}장`:''})
            </button>}
          </div>

          {engine==='gnm'&&showSides&&<div className="face-side-grid">
            {sideViews.map(v=><div className="face-photo-slot" key={v.slot}>
              <label className={photos[v.slot]?'has-photo':''}>
                {photos[v.slot]?<img src={photos[v.slot]} alt={`${v.label} 얼굴 사진`}/>:<><Camera size={22}/><span>{v.label}</span></>}
                <input type="file" accept="image/jpeg,image/png,image/webp" aria-label={`${v.label} 얼굴 사진`} disabled={busy} onChange={e=>{upload(v.slot,e.target.files?.[0]);e.target.value='';}}/>
                <span className="face-photo-upload"><Upload size={11}/>{photos[v.slot]?'바꾸기':'선택'}</span>
              </label>
              <strong>{v.label}</strong>
              <small>각도가 안 맞아도 정면 사진으로 자동 생성돼요</small>
              <button className="face-slot-camera" aria-label={`${v.label} 카메라 촬영`} disabled={busy||uploading>0} onClick={()=>setCameraSlot(v.slot)}><Camera size={12}/>촬영하기</button>
              {photos[v.slot]&&<button className="face-photo-remove" disabled={busy||uploading>0} aria-label={`${v.label} 사진 삭제`} onClick={()=>removePhoto(v.slot)}><Trash2 size={12}/></button>}
            </div>)}
          </div>}

          <div className="face-photo-guide"><Info size={16}/><p>정면 1장만으로도 바로 3D 얼굴이 만들어집니다. 밝은 조명에서 눈·코·입이 선명하게 보이면 가장 자연스러워요.</p></div>
        </>}

        <button className="btn primary full" disabled={!photos.front||busy||uploading>0||cameraSlot!==null||(engine==='3ddfa'&&!ddfaReady)} onClick={generate}>
          {busy||uploading?<Loader2 size={17} className="spin"/>:<ScanFace size={17}/>}
          {uploading?'사진 준비 중…':busy?'3D 얼굴 생성 중…':face?'사진으로 얼굴 다시 생성':'정면 사진으로 3D 얼굴 생성'}
        </button>

        {busy&&<div className="face-progress" role="status"><div><span>{progress.message}</span><strong>{progress.percent}%</strong></div><progress value={progress.percent} max={100}/><button className="text-button" onClick={cancel}>분석 취소</button></div>}
        {error&&<p className="face-error" role="alert">{error}</p>}
        <div className="face-local-note"><ShieldCheck size={15}/><span>GNM 모드는 브라우저 안에서만 처리되고, 3DDFA_V2 모드는 로컬 API에서만 추론하며 원본 사진을 서버에 저장하지 않아요.</span></div>
      </section>

      <section className="face-preview-panel">
        <Avatar clothes={[]} profile={previewProfile} headOnly/>
        <div className="face-preview-caption"><strong>{face?`사진 기반 3D 얼굴 (${face.model})`:'생성 전 기본 아바타'}</strong><span>드래그로 정면·옆모습을 확인하세요</span></div>
        <label className="face-preview-toggle"><input type="checkbox" checked={hideHair} onChange={e=>setHideHair(e.target.checked)}/>헤어 템플릿을 숨기고 얼굴만 확인</label>
        {face&&<div className="face-result">
          <div className="face-view-reports">
            {face.views.map(v=><span key={v.slot}><CheckCircle2 size={13}/>{FACE_VIEWS.find(x=>x.slot===v.slot)?.label} · {v.landmarks}점 분석</span>)}
            {ddfaInfo&&<span><Cpu size={13}/>3DDFA_V2 {ddfaInfo.inference_ms}ms · yaw {ddfaInfo.pose.yaw}°</span>}
          </div>
          <p>얼굴 형태 추정과 사진 텍스처를 함께 적용했어요. 보이지 않는 부분과 헤어는 기본 모델로 보완해요.</p>
          {face.warnings.map((message,i)=><small className="face-warning" key={i}>{message}</small>)}
          {changed&&<small className="face-warning">사진이 바뀌었어요. 다시 생성한 뒤 적용해 주세요.</small>}
          <button className="btn primary full" disabled={busy||changed||cameraSlot!==null} onClick={()=>onApply(face,photos)}><CheckCircle2 size={17}/> 이 얼굴을 전신 아바타에 적용</button>
        </div>}
      </section>
    </div>
    <div className="face-method"><strong>정면 1장 기본 분석 → (선택) 측면 자동 통합·폴백 → 3D 얼굴 형태·피부 텍스처 합성</strong><span>사진으로 추정한 시각적 아바타예요. 정밀 얼굴 스캔이나 신체 측정 결과는 아니에요.</span></div>
  </div>;
}
