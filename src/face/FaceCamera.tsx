import { useEffect, useRef, useState } from 'react';
import { Camera, Check, CheckCircle2, Loader2, RefreshCw, SwitchCamera, Timer, X } from 'lucide-react';
import { FACE_VIEWS, type FacePhotos, type FaceSlot } from './types';

interface Props {
  photos: FacePhotos;
  initialSlot: FaceSlot;
  onCapture: (slot: FaceSlot, photo: Blob) => Promise<boolean>;
  onClose: () => void;
}
const instructions: Record<FaceSlot,string> = {
  front: '카메라를 똑바로 바라보고, 얼굴을 안내선 안에 맞춰 주세요.',
  left: '고개를 왼쪽으로 30~60° 돌려 주세요. 코와 양쪽 눈이 보이면 좋아요.',
  right: '고개를 오른쪽으로 30~60° 돌려 주세요. 앞 사진과 반대쪽 얼굴을 보여 주세요.',
};
function cameraError(error: unknown) {
  const name=error instanceof DOMException?error.name:'';
  if(name==='NotAllowedError'||name==='SecurityError')return '카메라 권한이 꺼져 있어요. 주소창의 사이트 권한에서 카메라를 허용한 뒤 다시 연결해 주세요. 사진 업로드도 사용할 수 있어요.';
  if(name==='NotFoundError'||name==='DevicesNotFoundError')return '연결된 카메라를 찾지 못했어요. 카메라를 연결하거나 사진 업로드를 이용해 주세요.';
  if(name==='NotReadableError'||name==='TrackStartError')return '카메라를 다른 앱에서 사용 중이거나 시작하지 못했어요. 다른 앱의 카메라를 종료하고 다시 연결해 주세요.';
  return '카메라를 시작하지 못했어요. 연결 상태와 사이트 권한을 확인한 뒤 다시 시도해 주세요.';
}

export default function FaceCamera({photos,initialSlot,onCapture,onClose}:Props){
  const video=useRef<HTMLVideoElement>(null),stream=useRef<MediaStream|null>(null);
  const generation=useRef(0),captureTimer=useRef<ReturnType<typeof setInterval>|null>(null);
  const [slot,setSlot]=useState<FaceSlot>(initialSlot),[opening,setOpening]=useState(false),[ready,setReady]=useState(false);
  const [error,setError]=useState(''),[shot,setShot]=useState<{blob:Blob;url:string}|null>(null),[saving,setSaving]=useState(false);
  const [timed,setTimed]=useState(true),[count,setCount]=useState(0),[facing,setFacing]=useState<'user'|'environment'>('user');
  const [devices,setDevices]=useState<MediaDeviceInfo[]>([]),[deviceId,setDeviceId]=useState('');
  const [paused,setPaused]=useState(false);
  const shotRef=useRef(shot);shotRef.current=shot;
  function stop(){
    generation.current++;
    if(captureTimer.current){clearInterval(captureTimer.current);captureTimer.current=null;}
    stream.current?.getTracks().forEach(track=>{track.onended=null;track.stop();});stream.current=null;
    if(video.current)video.current.srcObject=null;
  }
  async function start(id='',direction=facing){
    stop();const current=++generation.current;setOpening(true);setReady(false);setError('');setPaused(false);setCount(0);
    if(!navigator.mediaDevices?.getUserMedia){setError('이 브라우저에서는 카메라를 사용할 수 없어요. localhost 또는 HTTPS에서 열거나 사진 업로드를 이용해 주세요.');setOpening(false);return;}
    try{
      const next=await navigator.mediaDevices.getUserMedia({audio:false,video:{...(id?{deviceId:{exact:id}}:{facingMode:{ideal:direction}}),width:{ideal:1280},height:{ideal:960}}});
      if(current!==generation.current){next.getTracks().forEach(track=>track.stop());return;}
      stream.current=next;
      const track=next.getVideoTracks()[0],settings=track.getSettings();setDeviceId(settings.deviceId||id);
      if(settings.facingMode==='user'||settings.facingMode==='environment')setFacing(settings.facingMode);
      track.onended=()=>{if(current===generation.current){stop();setReady(false);setError('카메라 연결이 끊겼어요. 다시 연결하거나 사진 업로드를 이용해 주세요.');}};
      if(video.current){video.current.srcObject=next;await video.current.play();}
      if(current!==generation.current)return;
      const available=await navigator.mediaDevices.enumerateDevices().catch(()=>[]);
      if(current===generation.current)setDevices(available.filter(d=>d.kind==='videoinput'));
    }catch(e){if(current===generation.current){stop();setReady(false);setError(cameraError(e));}}
    finally{if(current===generation.current||!stream.current)setOpening(false);}
  }
  useEffect(()=>{
    void start();
    const visibility=()=>{if(document.hidden){stop();setReady(false);setOpening(false);setCount(0);setPaused(true);}};
    document.addEventListener('visibilitychange',visibility);
    return()=>{stop();document.removeEventListener('visibilitychange',visibility);if(shotRef.current)URL.revokeObjectURL(shotRef.current.url);};
  },[]);
  function discard(){if(shot)URL.revokeObjectURL(shot.url);setShot(null);setError('');}
  async function capture(){
    const current=generation.current;
    const element=video.current;
    if(!ready||!element||element.readyState<2||!element.videoWidth){setError('카메라 화면을 준비하고 있어요. 잠시 후 다시 촬영해 주세요.');return;}
    const canvas=document.createElement('canvas');const ratio=Math.min(1,1400/Math.max(element.videoWidth,element.videoHeight));
    canvas.width=Math.round(element.videoWidth*ratio);canvas.height=Math.round(element.videoHeight*ratio);
    // CSS mirrors the selfie preview only. Inference receives the original frame.
    canvas.getContext('2d')!.drawImage(element,0,0,canvas.width,canvas.height);
    const blob=await new Promise<Blob|null>(resolve=>canvas.toBlob(resolve,'image/jpeg',.94));
    if(current!==generation.current)return;
    if(!blob){setError('사진을 만들지 못했어요. 다시 촬영해 주세요.');return;}
    setShot({blob,url:URL.createObjectURL(blob)});
  }
  function shutter(){
    if(!ready||opening||count||saving)return;setError('');
    if(!timed){void capture();return;}
    let remaining=3;setCount(remaining);
    captureTimer.current=setInterval(()=>{remaining--;setCount(remaining);if(!remaining){clearInterval(captureTimer.current!);captureTimer.current=null;void capture();}},1000);
  }
  async function usePhoto(){
    if(!shot||saving)return;setSaving(true);
    try{
      if(!await onCapture(slot,shot.blob))return;
      const next=FACE_VIEWS.find(v=>v.slot!==slot&&!photos[v.slot]);
      discard();if(next)setSlot(next.slot);else onClose();
    }finally{setSaving(false);}
  }
  const nextSlot=FACE_VIEWS.find(v=>v.slot!==slot&&!photos[v.slot]);
  return <section className="face-camera" aria-label="얼굴 카메라 촬영">
    <div className="face-camera-heading"><div><Camera size={17}/><strong>내 얼굴 직접 촬영</strong><span className="face-camera-live">{ready&&!paused?'카메라 켜짐':'카메라 준비'}</span></div><button className="icon-button" aria-label="얼굴 카메라 닫기" onClick={onClose}><X size={18}/></button></div>
    <div className="face-camera-steps">{FACE_VIEWS.map((v,i)=><button key={v.slot} className={slot===v.slot?'active':''} disabled={!!count||saving} onClick={()=>{discard();setSlot(v.slot);}}><span>{photos[v.slot]?<Check size={12}/>:i+1}</span>{v.label}</button>)}</div>
    <p className="face-camera-direction">{shot?'표정과 각도가 잘 보이는지 확인해 주세요.':instructions[slot]}</p>
    <div className="face-camera-viewport">
      <video ref={video} autoPlay muted playsInline className={facing==='user'?'mirrored':''} onLoadedData={()=>{if(stream.current?.active&&!document.hidden)setReady(true);}} aria-label="얼굴 카메라 실시간 미리보기"/>
      {!shot&&ready&&!paused&&<div className={`face-camera-oval ${slot==='front'?'':'side'}`}><span>{slot==='front'?'정면':slot==='left'?'왼쪽 30~60°':'오른쪽 30~60°'}</span></div>}
      {shot&&<img className="face-camera-review" src={shot.url} alt={`${FACE_VIEWS.find(v=>v.slot===slot)?.label} 촬영 사진 확인`}/>}
      {opening&&<div className="face-camera-overlay"><Loader2 className="spin" size={28}/><span>카메라를 연결하고 있어요</span></div>}
      {paused&&!opening&&<div className="face-camera-overlay"><Camera size={28}/><span>다른 화면으로 이동해 카메라를 껐어요</span><button className="btn secondary small" onClick={()=>void start(deviceId)}>카메라 다시 켜기</button></div>}
      {count>0&&<div className="face-camera-countdown" role="status" aria-live="assertive">{count}</div>}
      {!opening&&!ready&&!paused&&<div className="face-camera-overlay"><Camera size={35}/><span>카메라 화면이 여기에 표시돼요</span></div>}
    </div>
    {error&&<div className="face-error" role="alert">{error}<button className="text-button" onClick={()=>void start(deviceId)}>카메라 다시 연결</button></div>}
    {!shot&&<div className="face-camera-options"><label><input type="checkbox" checked={timed} disabled={!!count} onChange={e=>setTimed(e.target.checked)}/><Timer size={14}/>3초 타이머</label>{devices.length>1?<select aria-label="얼굴 촬영 카메라 선택" value={deviceId} disabled={opening||!!count} onChange={e=>void start(e.target.value)}>{devices.map((d,i)=><option value={d.deviceId} key={d.deviceId}>{d.label||`카메라 ${i+1}`}</option>)}</select>:<button className="text-button" disabled={opening||!!count} onClick={()=>{const direction=facing==='user'?'environment':'user';setFacing(direction);void start('',direction);}}><SwitchCamera size={14}/>카메라 전환</button>}</div>}
    <div className="face-camera-actions">{shot?<><button className="btn secondary" disabled={saving} onClick={discard}><RefreshCw size={16}/>다시 찍기</button><button className="btn primary" disabled={saving} onClick={()=>void usePhoto()}>{saving?<Loader2 size={16} className="spin"/>:<CheckCircle2 size={16}/>}이 사진 사용 · {nextSlot?'다음 각도':'촬영 완료'}</button></>:<button className="btn primary full" disabled={!ready||opening||!!count||paused} onClick={shutter}><Camera size={17}/>{count?'촬영 준비 중…':timed?'3초 후 촬영':'지금 촬영'}</button>}</div>
    <p className="face-camera-note">셀피 화면은 거울처럼 보여요. 저장할 때는 원본 방향으로 반영해요. 촬영을 마치거나 닫으면 카메라가 꺼져요.</p>
    <button className="text-button face-camera-finish" disabled={saving||!!count} onClick={onClose}>촬영 마치고 사진 확인</button>
  </section>;
}
