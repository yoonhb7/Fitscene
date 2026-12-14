from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
file = root / 'src/main.tsx'
text = file.read_text(encoding='utf-8')
text = text.replace("import Avatar from './Avatar';", "import Avatar from './Avatar';\nimport FaceStudio from './face/FaceStudio';")
text = text.replace("useState<'settings'|'reserve'|null>", "useState<'settings'|'reserve'|'face'|null>")
text = text.replace('const portraitFile=useRef<HTMLInputElement>(null);', '')
text = re.sub(r'  async function uploadPortrait\(file\?:File\).*?\n', '', text)
start = text.index('<input type="file" accept="image/*" hidden ref={portraitFile}')
end = text.index('<div className="feature-status">', start)
text = text[:start] + '''<div className="form-row"><label>헤어 스타일<select value={state.profile.hairStyle||'short'} onChange={e=>setState(s=>({...s,profile:{...s.profile,hairStyle:e.target.value as 'short'|'long'|'none'}}))}><option value="short">짧은 머리</option><option value="long">긴 머리</option><option value="none">헤어 없음 · 얼굴 확인</option></select></label></div><div className="portrait-setting">{(state.profile.facePhotos?.front||state.profile.face)?<img src={state.profile.facePhotos?.front||state.profile.face} alt="등록한 정면 얼굴 사진"/>:<UserRound size={32}/>}<div><strong>{state.profile.generatedFace?'나의 사진 기반 3D 얼굴':'사진으로 나의 3D 얼굴 만들기'}</strong><p>정면·좌우 사진을 분석해 얼굴 형태와 피부를 반영해요.</p></div><button className="btn secondary small" onClick={()=>setModal('face')}>{state.profile.generatedFace?'얼굴 다시 만들기':'내 얼굴 만들기'}</button>{state.profile.generatedFace&&<button className="icon-button" aria-label="생성한 얼굴과 사진 삭제" onClick={()=>{if(window.confirm('생성한 얼굴과 등록 사진을 이 기기에서 삭제할까요?'))setState(s=>({...s,profile:{...s.profile,face:undefined,generatedFace:undefined,facePhotos:undefined}}));}}><Trash2 size={15}/></button>}</div>''' + text[end:]
text = text.replace('실제 3D 회전·의상 템플릿·색상·패턴 변경', '사진 기반 GNM 얼굴 맞춤·다중 시점 피부 합성·전신 연결')
text = text.replace('실제 사진은 기본적으로 서버에 전송하지 않아요.', '얼굴 사진은 브라우저 안에서 분석해요.')
marker = "    {cameraOn&&<Modal"
insert = '''    {modal==='face'&&<Modal title="나의 3D 얼굴 만들기" onClose={()=>setModal(null)} wide><FaceStudio profile={state.profile} onApply={(face,photos)=>{setState(s=>({...s,profile:{...s.profile,generatedFace:face,facePhotos:photos,face:undefined,skin:face.skin}}));setModal(null);go('fitting');notify('사진으로 생성한 3D 얼굴을 전신 아바타에 적용했어요.');}}/></Modal>}
'''
text = text.replace(marker, insert + marker)
text = text.replace('action={<button className="btn secondary" onClick={()=>setModal(\'settings\')}><Settings2 size={16}/> 아바타 설정</button>}', 'action={<div className="button-row"><button className="btn primary" onClick={()=>setModal(\'face\')}><UserRound size={16}/> 내 얼굴 만들기</button><button className="btn secondary" onClick={()=>setModal(\'settings\')}><Settings2 size={16}/> 아바타 설정</button></div>}')
file.write_text(text, encoding='utf-8')
print('Integrated multi-view face studio into settings and fitting room.')
