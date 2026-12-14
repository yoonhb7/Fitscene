import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RotateCcw, Maximize2, Minimize2, Rotate3D, PersonStanding } from 'lucide-react';
import type { CharacterStyle, Garment, Profile } from './core';
import { createPersonalHead, disposePersonalHead } from './face/render';
import { createKoreanFaceTexture } from './faceTexture';

interface Props { clothes:Garment[]; profile:Profile; background?:string; compact?:boolean; headOnly?:boolean; showcasePulse?:number }

export function resolveCharacter(profile: Profile): Required<CharacterStyle> {
  const c = profile.character || {};
  const fallbackHair = profile.hairStyle === 'none' ? 'none' : profile.hairStyle === 'long' ? 'long' : 'two-block';
  return {
    gender: c.gender || 'neutral',
    faceShape: c.faceShape || 'oval',
    eyeStyle: c.eyeStyle || 'natural',
    eyeColor: c.eyeColor || '#261e1a',
    browStyle: c.browStyle || 'natural',
    noseStyle: c.noseStyle || 'standard',
    mouthStyle: c.mouthStyle || 'smile',
    lipColor: c.lipColor || '#d47c78',
    blush: c.blush !== undefined ? c.blush : true,
    hairPreset: profile.hairStyle === 'none' ? 'none' : (c.hairPreset || fallbackHair),
    glasses: c.glasses || 'none',
    hat: c.hat || 'none',
    earring: c.earring || 'none',
    bag: c.bag || 'none',
  };
}

function buildSculptedHeadGeometry(faceShape: Required<CharacterStyle>['faceShape']): THREE.SphereGeometry {
  const geo = new THREE.SphereGeometry(1, 48, 36);
  const pos = geo.attributes.position;
  const v = new THREE.Vector3();
  const jawNarrow = faceShape === 'slim' ? 0.24 : faceShape === 'round' ? 0.08 : faceShape === 'angular' ? 0.14 : 0.18;
  const cheekFull = faceShape === 'round' ? 0.06 : faceShape === 'slim' ? -0.04 : 0.02;

  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    // Remember: before Y=-PI/2 rotation, +X is the front face!
    const isLower = v.y < 0;
    if (isLower) {
      const t = Math.min(1, -v.y);
      // Soft V-line / Korean oval taper toward chin
      const pinch = 1 - jawNarrow * Math.pow(t, 1.35);
      v.z *= pinch;
      if (v.x > 0) {
        // Gentle chin point forward
        v.x *= 1 - jawNarrow * 0.32 * Math.pow(t, 1.5);
      } else {
        v.x *= pinch;
      }
      // Slight soft cheek fullness around y = -0.25
      if (v.x > 0.2 && t > 0.08 && t < 0.55) {
        const cBump = Math.sin(((t - 0.08) / 0.47) * Math.PI) * cheekFull;
        v.z *= 1 + cBump;
      }
    }
    // Slightly flatten very front center so eyes/mouth sit naturally without bulging
    if (v.x > 0.72 && Math.abs(v.y) < 0.55) {
      v.x -= (v.x - 0.72) * 0.16;
    }
    pos.setXYZ(i, v.x, v.y, v.z);
  }
  geo.computeVertexNormals();
  return geo;
}

export default function Avatar({clothes,profile,background,compact=false,headOnly=false,showcasePulse=0}:Props){
  const host=useRef<HTMLDivElement>(null);const [error,setError]=useState(false);const [turn,setTurn]=useState(false);const [pose,setPose]=useState(false);const [zoom,setZoom]=useState(false);
  const [faceStatus,setFaceStatus]=useState('');
  const controller=useRef<{controls:OrbitControls;reset:()=>void}|null>(null);
  const pulseRef=useRef(0);
  useEffect(()=>{if(showcasePulse>0)pulseRef.current=performance.now()},[showcasePulse]);
  const char = resolveCharacter(profile);
  const charKey = JSON.stringify(char);

  useEffect(()=>{
    const target=host.current;if(!target)return;
    let renderer:THREE.WebGLRenderer;
    try{renderer=new THREE.WebGLRenderer({alpha:true,antialias:true,preserveDrawingBuffer:true});setError(false)}catch{setError(true);return}
    renderer.setPixelRatio(Math.min(window.devicePixelRatio,2));renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;renderer.outputColorSpace=THREE.SRGBColorSpace;renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.08;
    target.appendChild(renderer.domElement);

    const hScale = profile.height / 170;
    const headY = 1.72 * hScale + 0.12;
    const scene=new THREE.Scene();const camera=new THREE.PerspectiveCamera(30,1,.1,50);
    const controls=new OrbitControls(camera,renderer.domElement);
    controls.enablePan=false;controls.enableDamping=true;controls.minDistance=headOnly?.44:1.1;controls.maxDistance=headOnly?1.65:6.5;controls.maxPolarAngle=Math.PI*.64;controls.minPolarAngle=.52;controls.autoRotate=turn;controls.autoRotateSpeed=1.5;
    const reset=()=>{
      camera.position.set(0,headOnly?headY+.02:1.38,headOnly?.92:4.85);
      controls.target.set(0,headOnly?headY:1.02,0);
      controls.update();
    };
    reset();controller.current={controls,reset};

    // Soft K-studio beauty lighting (warm key + soft fill + crisp rim)
    scene.add(new THREE.HemisphereLight(0xffffff,0xd4d0d8,1.85));
    const key=new THREE.DirectionalLight(0xfffaf6,2.15);key.position.set(2.4,5.2,4.4);key.castShadow=true;key.shadow.mapSize.set(1024,1024);scene.add(key);
    const fill=new THREE.DirectionalLight(0xf6f2ff,1.05);fill.position.set(-3.0,2.5,3.0);scene.add(fill);
    const rim=new THREE.DirectionalLight(0xffffff,1.5);rim.position.set(-2.6,3.8,-3.2);scene.add(rim);

    const mat=(color:string,roughness=.78,metalness=.02)=>new THREE.MeshStandardMaterial({color,roughness,metalness});
    const model=new THREE.Group();model.position.y=.12;scene.add(model);
    const body=new THREE.Group();model.add(body);
    body.scale.set(profile.build,hScale,1);

    const skinColor = profile.skin || '#f2d6c2';
    const skin=new THREE.MeshPhysicalMaterial({color:skinColor,roughness:.62,metalness:0,sheen:.25,sheenColor:new THREE.Color('#ffddd2')});
    const hairMat=new THREE.MeshPhysicalMaterial({color:profile.hair||'#1c1917',roughness:.48,metalness:.06,clearcoat:.14,clearcoatRoughness:.5});
    const metal=mat('#d4d8e0',.22,.88);
    const darkAcc=mat('#141418',.42,.15);

    const mesh=(geometry:THREE.BufferGeometry,material:THREE.Material,x:number,y:number,z:number,parent:THREE.Group=body)=>{
      const m=new THREE.Mesh(geometry,material);m.position.set(x,y,z);m.castShadow=true;m.receiveShadow=true;parent.add(m);return m;
    };
    const ellipsoid=(x:number,y:number,z:number,sx:number,sy:number,sz:number,material:THREE.Material,parent=body)=>{
      const m=mesh(new THREE.SphereGeometry(1,28,22),material,x,y,z,parent);m.scale.set(sx,sy,sz);return m;
    };
    // Seamless curved tube for continuous limbs & sculpted hair strands (zero visible joints!)
    const tube=(pts:THREE.Vector3[],radius:number,material:THREE.Material,parent:THREE.Group=body,tubularSegs=24,radialSegs=14)=>{
      const curve=new THREE.CatmullRomCurve3(pts);
      const g=new THREE.TubeGeometry(curve,tubularSegs,radius,radialSegs,false);
      return mesh(g,material,0,0,0,parent);
    };
    // Tapered hair lock along a 3D curve (thick at root, tapered tip like Pixar/ZEPETO hair!)
    const hairLock=(pts:THREE.Vector3[],rStart:number,rEnd:number,parent:THREE.Group)=>{
      const curve=new THREE.CatmullRomCurve3(pts);
      const segs=18,radSegs=10;
      const g=new THREE.TubeGeometry(curve,segs,1,radSegs,false);
      const pos=g.attributes.position;
      const frames=curve.computeFrenetFrames(segs,false);
      const center=new THREE.Vector3(),v=new THREE.Vector3();
      for(let i=0;i<=segs;i++){
        const t=i/segs;
        curve.getPointAt(t,center);
        // Smooth bell-to-taper profile
        const r=rStart*(1-t)+rEnd*t;
        const bulge=Math.sin(t*Math.PI)*0.22;
        const finalR=Math.max(0.004,r*(1+bulge));
        for(let j=0;j<=radSegs;j++){
          const idx=i*(radSegs+1)+j;
          v.fromBufferAttribute(pos,idx).sub(center);
          // Slightly flatten hair lock radially so it reads like a ribbon/strand
          const n=frames.normals[i],b=frames.binormals[i];
          const dn=v.dot(n)*finalR*0.65,db=v.dot(b)*finalR*1.25;
          v.copy(center).addScaledVector(n,dn).addScaledVector(b,db);
          pos.setXYZ(idx,v.x,v.y,v.z);
        }
      }
      g.computeVertexNormals();
      return mesh(g,hairMat,0,0,0,parent);
    };

    const top=clothes.find(g=>g.category==='긴팔'||g.category==='반팔');
    const bottom=clothes.find(g=>['긴바지','반바지','치마'].includes(g.category));
    const outer=clothes.find(g=>g.category==='아우터');
    const shoe=clothes.find(g=>g.category==='신발');
    let disposed=false;

    const createWovenClothMaterial=(hex:string,pattern:string)=>{
      const m=new THREE.MeshStandardMaterial({color:hex,roughness:.86,metalness:.02});
      // Subtle high-fashion woven fabric micro-texture so solid uploaded clothes NEVER break or stretch
      const size=128;
      const c=document.createElement('canvas');c.width=size;c.height=size;
      const ctx=c.getContext('2d');
      if(ctx){
        ctx.fillStyle=hex;ctx.fillRect(0,0,size,size);
        ctx.fillStyle='rgba(255,255,255,0.035)';
        for(let y=0;y<size;y+=4)ctx.fillRect(0,y,size,1);
        ctx.fillStyle='rgba(0,0,0,0.04)';
        for(let x=0;x<size;x+=4)ctx.fillRect(x,0,1,size);
        if(pattern!=='무지'){
          ctx.strokeStyle='rgba(245,240,230,.38)';ctx.fillStyle='rgba(245,240,230,.48)';ctx.lineWidth=2;
          if(pattern==='체크'||pattern==='줄무늬'){
            for(let i=0;i<size;i+=24){
              ctx.beginPath();ctx.moveTo(i,0);ctx.lineTo(i,size);ctx.stroke();
              if(pattern==='체크'){ctx.beginPath();ctx.moveTo(0,i);ctx.lineTo(size,i);ctx.stroke();}
            }
          }else{
            for(let a=10;a<size;a+=24)for(let b=10;b<size;b+=24){ctx.beginPath();ctx.arc(a,b,pattern==='도트'?2.5:4.5,0,Math.PI*2);ctx.fill();}
          }
        }
        const tex=new THREE.CanvasTexture(c);
        tex.colorSpace=THREE.SRGBColorSpace;
        tex.wrapS=tex.wrapT=THREE.RepeatWrapping;
        tex.repeat.set(3,3);
        m.color.set('#ffffff');
        m.map=tex;
      }
      return m;
    };

    const garmentMaterial=(g:Garment|undefined,fallback:string)=>{
      if(!g)return createWovenClothMaterial(fallback,'무지');
      const m=createWovenClothMaterial(g.hex||fallback,g.pattern||'무지');
      // For solid ('무지') garments, the clean woven cloth material with the exact extracted hex
      // guarantees uploaded/wrinkled user photos NEVER distort, tear, or leak background onto 3D limbs.
      if(g.pattern==='무지')return m;
      const isWhiteGarment = g.colors.includes('흰색') && g.colors.length === 1;
      const applyPhotoTexture=(src:string,spriteIndex?:number)=>{
        const img=new Image();
        img.crossOrigin='anonymous';
        img.onload=()=>{
          if(disposed)return;
          let sx=0,sy=0,sw=img.width,sh=img.height;
          if(spriteIndex!==undefined){
            const tw=img.width/4,th=img.height/3;
            sx=(spriteIndex%4)*tw;sy=Math.floor(spriteIndex/4)*th;sw=tw;sh=th;
          }
          // Find tight opaque foreground bounds inside cutout first
          const probe=document.createElement('canvas');probe.width=96;probe.height=96;
          const pctx=probe.getContext('2d');if(!pctx)return;
          pctx.drawImage(img,sx,sy,sw,sh,0,0,96,96);
          const pd=pctx.getImageData(0,0,96,96).data;
          let minX=96,maxX=0,minY=96,maxY=0,opaque=0;
          for(let y=0;y<96;y++)for(let x=0;x<96;x++){
            const idx=(y*96+x)*4;
            const r=pd[idx],gg=pd[idx+1],b=pd[idx+2],a=pd[idx+3];
            const bg=!isWhiteGarment && r>232 && gg>232 && b>232 && Math.max(r,gg,b)-Math.min(r,gg,b)<16;
            if(a>=180 && !bg){
              opaque++;if(x<minX)minX=x;if(x>maxX)maxX=x;if(y<minY)minY=y;if(y>maxY)maxY=y;
            }
          }
          if(opaque<400||maxX-minX<18||maxY-minY<18)return;
          const fgW=maxX-minX,fgH=maxY-minY;
          // Sample a clean inner fabric tile avoiding edges, center button plackets, and leg gaps
          const rx=(minX+(g.category==='긴바지'||g.category==='반바지'?fgW*.18:fgW*.24))/96;
          const ry=(minY+fgH*.28)/96;
          const rw=Math.max(12,sw*((g.category==='긴바지'||g.category==='반바지'?fgW*.24:fgW*.32)/96));
          const rh=Math.max(12,sh*((fgH*.32)/96));

          const size=160;
          const c=document.createElement('canvas');c.width=size;c.height=size;
          const ctx=c.getContext('2d');if(!ctx)return;
          ctx.fillStyle=g.hex||fallback;
          ctx.fillRect(0,0,size,size);
          ctx.drawImage(img,sx+sw*rx,sy+sh*ry,rw,rh,0,0,size,size);

          const idata=ctx.getImageData(0,0,size,size);
          const d=idata.data;
          const hex=g.hex||fallback;
          const fr=parseInt(hex.slice(1,3),16)||80,fg=parseInt(hex.slice(3,5),16)||80,fb=parseInt(hex.slice(5,7),16)||80;
          let validCount=0;
          for(let i=0;i<d.length;i+=4){
            const r=d[i],gg=d[i+1],b=d[i+2],a=d[i+3];
            const nearWhite=!isWhiteGarment && r>230 && gg>230 && b>230 && Math.max(r,gg,b)-Math.min(r,gg,b)<18;
            if(a<180||nearWhite){d[i]=fr;d[i+1]=fg;d[i+2]=fb;d[i+3]=255;}else{validCount++;}
          }
          if(validCount<size*size*0.55)return;
          ctx.putImageData(idata,0,0);

          const oldMap=m.map;
          const tex=new THREE.CanvasTexture(c);
          tex.colorSpace=THREE.SRGBColorSpace;
          tex.wrapS=tex.wrapT=THREE.MirroredRepeatWrapping;
          tex.repeat.set(2.2,2.2);
          m.color.set('#ffffff');
          m.map=tex;
          m.needsUpdate=true;
          oldMap?.dispose();
        };
        img.src=src;
      };
      if(g.image)applyPhotoTexture(g.image);
      else if(g.sprite!==undefined)applyPhotoTexture('/assets/products.png',g.sprite);
      return m;
    };

    const shirt=garmentMaterial(top,'#eceae4');
    const pants=garmentMaterial(bottom,'#262c38');
    const jacket=garmentMaterial(outer,'#4d544c');
    const shoes=garmentMaterial(shoe,'#f4f4f6');

    // === Stylish ZEPETO / K-Fashion Stylized Proportions (friendly ~1:5.5 head ratio!) ===
    const isMasc = char.gender === 'masculine';
    const isFem = char.gender === 'feminine';
    const shoulder = (isMasc ? 0.215 : isFem ? 0.175 : 0.195) * profile.shoulder;
    const chestW = isMasc ? 0.205 : isFem ? 0.172 : 0.188;
    const waistW = isMasc ? 0.168 : isFem ? 0.132 : 0.152;
    const hipW = isMasc ? 0.182 : isFem ? 0.192 : 0.185;

    // Smooth sculpted torso (slightly shorter & sleeker to match ZEPETO/Pixar head proportion)
    const points=[
      new THREE.Vector2(hipW,0),
      new THREE.Vector2(hipW*1.02,.08),
      new THREE.Vector2(waistW,.22),
      new THREE.Vector2(chestW,.44),
      new THREE.Vector2(chestW*.90,.53),
      new THREE.Vector2(.072,.58),
    ];
    const torso=mesh(new THREE.LatheGeometry(points,48),shirt,0,.88,0);torso.scale.z=.62;
    // Crisp collar ring
    const collar=mesh(new THREE.TorusGeometry(.075,.014,12,32),shirt,0,1.455,0);collar.rotation.x=Math.PI/2;collar.scale.y=.78;
    // Smooth waist/hip connector
    ellipsoid(0,.885,0,hipW*.98,.11,.122,pants);
    // Slim graceful neck
    mesh(new THREE.CylinderGeometry(.048,.055,.15,24),skin,0,1.525,0);

    // === ZEPETO-Inspired Sculpted Korean 3D Head ===
    const head=new THREE.Group();head.position.set(0,1.72,0);body.add(head);
    const headRx = char.faceShape==='slim' ? 0.158 : char.faceShape==='round' ? 0.176 : char.faceShape==='angular' ? 0.166 : 0.166;
    const headRy = char.faceShape==='round' ? 0.174 : char.faceShape==='slim' ? 0.188 : 0.182;
    const headRz = 0.160;

    const faceTex = createKoreanFaceTexture(skinColor, profile.hair || '#1c1917', char);
    const faceMat = new THREE.MeshPhysicalMaterial({
      map: faceTex,
      roughness: .56,
      metalness: 0,
      sheen: .22,
      sheenColor: new THREE.Color('#ffe0d6'),
    });
    const headGeo = buildSculptedHeadGeometry(char.faceShape);
    const headMesh = mesh(headGeo, faceMat, 0, 0, 0, head);
    // Rotate -PI/2 around Y so SphereGeometry u=0.5 faces directly +Z (front center!)
    headMesh.rotation.y = -Math.PI / 2;
    headMesh.scale.set(headRz, headRy, headRx); // swapped X/Z because of -PI/2 Y rotation

    // Delicate 3D sculpted nose tip for side-view profile
    const noseW = char.noseStyle==='slim' ? .012 : char.noseStyle==='button' ? .017 : .014;
    const noseProj = char.noseStyle==='slim' ? .020 : .016;
    ellipsoid(0,-.024,headRz*.94,noseW,.018,noseProj,skin,head);

    // Soft rounded ears + earrings
    for(const s of [-1,1]){
      const ear=ellipsoid(s*(headRx*.97),-.018,-.008,.026,.042,.020,skin,head);
      ear.rotation.z=s*-.12;
      if(char.earring==='stud'){
        mesh(new THREE.SphereGeometry(.010,12,12),metal,s*(headRx*1.04),-.052,-.004,head);
      }else if(char.earring==='hoop'){
        const hoop=mesh(new THREE.TorusGeometry(.019,.0032,10,24),metal,s*(headRx*1.06),-.062,-.004,head);
        hoop.rotation.y=Math.PI/2;
      }
    }

    // === Lush Sculpted Korean 3D Hairstyles (8 styles with curved locks!) ===
    const hp = char.hairPreset;
    if(hp !== 'none'){
      const hairGroup=new THREE.Group();head.add(hairGroup);
      // Base sculpted hair crown cap + seamless top-front hairline bridge (no forehead gap!)
      const crown=ellipsoid(0,.038,-.018,headRx*1.09,headRy*.94,headRz*1.09,hairMat,hairGroup);
      crown.rotation.x=-.08;
      if(hp!=='buzz'){
        const frontCap=ellipsoid(0,headRy*.62,.045,headRx*.94,headRy*.46,headRz*.78,hairMat,hairGroup);
        frontCap.rotation.x=.22;
      }

      if(hp==='buzz'){
        crown.scale.set(headRx*1.03,headRy*.88,headRz*1.02);
      }else if(hp==='two-block'){
        // Korean Two-Block Dandy: clean back volume + layered wispy bangs curving down forehead
        ellipsoid(0,.008,-.058,headRx*1.04,headRy*.82,headRz*.86,hairMat,hairGroup);
        const bangs = [
          [-0.12, 0.11, 0.08, -0.135, 0.04, 0.132, 0.036, 0.015],
          [-0.075, 0.135, 0.10, -0.082, 0.042, 0.160, 0.042, 0.016],
          [-0.025, 0.145, 0.105, -0.028, 0.045, 0.168, 0.044, 0.016],
          [0.028, 0.145, 0.105, 0.034, 0.044, 0.168, 0.044, 0.016],
          [0.080, 0.132, 0.098, 0.088, 0.042, 0.158, 0.040, 0.016],
          [0.122, 0.108, 0.078, 0.136, 0.04, 0.130, 0.035, 0.015],
        ];
        for(const [x0,y0,z0,x1,y1,z1,r0,r1] of bangs){
          hairLock([
            new THREE.Vector3(x0*.5, headRy*.98, 0.0),
            new THREE.Vector3(x0, y0, z0),
            new THREE.Vector3(x1, y1, z1),
          ], r0, r1, hairGroup);
        }
        // Tapered side locks over ears
        for(const s of [-1,1]){
          hairLock([
            new THREE.Vector3(s*.08, headRy*.86, -.02),
            new THREE.Vector3(s*(headRx*1.02), .05, .03),
            new THREE.Vector3(s*(headRx*.98), -.045, .02),
          ], .038, .016, hairGroup);
        }
      }else if(hp==='comma'){
        // Korean Comma Hair (쉼표머리): sweeping asymmetric bangs curling inward!
        ellipsoid(0,.01,-.055,headRx*1.04,headRy*.82,headRz*.86,hairMat,hairGroup);
        // Right sweeping comma lock
        hairLock([
          new THREE.Vector3(-.03, headRy*.98, .01),
          new THREE.Vector3(.06, .145, .115),
          new THREE.Vector3(.09, .085, .162),
          new THREE.Vector3(.045, .042, .165),
        ], .052, .018, hairGroup);
        // Secondary right volume strand
        hairLock([
          new THREE.Vector3(.02, headRy*.95, .0),
          new THREE.Vector3(.115, .12, .10),
          new THREE.Vector3(.14, .035, .125),
        ], .044, .016, hairGroup);
        // Left swept-out bang
        hairLock([
          new THREE.Vector3(-.04, headRy*.96, .01),
          new THREE.Vector3(-.10, .135, .11),
          new THREE.Vector3(-.145, .055, .125),
          new THREE.Vector3(-.155, -.02, .07),
        ], .048, .018, hairGroup);
      }else if(hp==='parted'){
        // Natural 6:4 K-parted hair
        ellipsoid(0,.008,-.056,headRx*1.05,headRy*.84,headRz*.88,hairMat,hairGroup);
        for(const s of [-1,1]){
          hairLock([
            new THREE.Vector3(s*.015, headRy*.98, .02),
            new THREE.Vector3(s*.09, .14, .115),
            new THREE.Vector3(s*.15, .055, .12),
            new THREE.Vector3(s*.16, -.045, .05),
          ], .052, .018, hairGroup);
          hairLock([
            new THREE.Vector3(s*.04, headRy*.92, -.02),
            new THREE.Vector3(s*(headRx*1.06), .06, .03),
            new THREE.Vector3(s*(headRx*1.02), -.06, -.01),
          ], .046, .020, hairGroup);
        }
      }else if(hp==='bob'){
        // Korean Chic C-Curl Bob (단발 C컬 보브 — like Image 3!)
        ellipsoid(0,-.025,-.055,headRx*1.12,headRy*.98,headRz*.94,hairMat,hairGroup);
        for(const s of [-1,1]){
          // Side sweeping bangs framing forehead & cheeks
          hairLock([
            new THREE.Vector3(s*.02, headRy*.99, .02),
            new THREE.Vector3(s*.11, .145, .105),
            new THREE.Vector3(s*.175, .04, .085),
            new THREE.Vector3(s*.165, -.10, .055),
            new THREE.Vector3(s*.12, -.155, .065),
          ], .056, .026, hairGroup);
          // Cheek/back C-curl lock
          hairLock([
            new THREE.Vector3(s*.07, headRy*.88, -.04),
            new THREE.Vector3(s*.185, .02, -.01),
            new THREE.Vector3(s*.18, -.12, -.03),
            new THREE.Vector3(s*.13, -.17, .01),
          ], .058, .028, hairGroup);
        }
        // Back C-curl fullness
        for(const bx of [-0.08, 0, 0.08]){
          hairLock([
            new THREE.Vector3(bx, headRy*.82, -.08),
            new THREE.Vector3(bx*1.15, -.02, -.165),
            new THREE.Vector3(bx*1.05, -.155, -.135),
          ], .062, .034, hairGroup);
        }
      }else if(hp==='long'){
        // Long Flowing K-Drama Hair with soft side bangs
        ellipsoid(0,-.04,-.06,headRx*1.12,headRy*1.02,headRz*.95,hairMat,hairGroup);
        for(const s of [-1,1]){
          // Front framing side locks flowing past shoulders
          hairLock([
            new THREE.Vector3(s*.02, headRy*.99, .02),
            new THREE.Vector3(s*.115, .14, .105),
            new THREE.Vector3(s*.18, .02, .075),
            new THREE.Vector3(s*.175, -.14, .04),
            new THREE.Vector3(s*.165, -.34, .02),
          ], .056, .026, hairGroup);
          hairLock([
            new THREE.Vector3(s*.08, headRy*.85, -.05),
            new THREE.Vector3(s*.19, .0, -.03),
            new THREE.Vector3(s*.19, -.20, -.06),
            new THREE.Vector3(s*.17, -.42, -.05),
          ], .060, .030, hairGroup);
        }
        // Back long cascade
        for(const bx of [-0.11, -0.04, 0.04, 0.11]){
          hairLock([
            new THREE.Vector3(bx, headRy*.80, -.09),
            new THREE.Vector3(bx*1.1, -.05, -.17),
            new THREE.Vector3(bx*1.05, -.25, -.165),
            new THREE.Vector3(bx, -.46, -.14),
          ], .064, .034, hairGroup);
        }
      }else if(hp==='ponytail'){
        ellipsoid(0,.01,-.04,headRx*1.06,headRy*.86,headRz*.98,hairMat,hairGroup);
        // Soft framing baby-hair side wisps
        for(const s of [-1,1]){
          hairLock([
            new THREE.Vector3(s*.02, headRy*.96, .03),
            new THREE.Vector3(s*.10, .12, .11),
            new THREE.Vector3(s*.15, .02, .09),
          ], .032, .010, hairGroup);
        }
        const tie=mesh(new THREE.TorusGeometry(.028,.009,10,20),darkAcc,0,.06,-headRz*1.16,hairGroup);
        tie.rotation.x=Math.PI/3;
        hairLock([
          new THREE.Vector3(0, .06, -headRz*1.16),
          new THREE.Vector3(0, .03, -headRz*1.52),
          new THREE.Vector3(0, -.12, -headRz*1.65),
          new THREE.Vector3(0, -.30, -headRz*1.52),
        ], .054, .024, hairGroup);
      }
    }

    // === 3D Accessories: Glasses, Hats ===
    const eyeY = .012, eyeZ = headRz * .98;
    if(char.glasses !== 'none'){
      const gGroup=new THREE.Group();gGroup.position.set(0,eyeY,eyeZ+.015);head.add(gGroup);
      const isSun = char.glasses === 'sunglasses';
      const frameMat = char.glasses==='round' ? metal : darkAcc;
      const lensMat = new THREE.MeshStandardMaterial({
        color: isSun ? '#0b0b0e' : '#edf2fa',
        roughness: .08,
        metalness: isSun ? .38 : .08,
        transparent: true,
        opacity: isSun ? .88 : .16,
      });
      for(const s of [-1,1]){
        const gx=s*.058;
        if(char.glasses==='round'){
          mesh(new THREE.TorusGeometry(.036,.0034,10,28),frameMat,gx,0,0,gGroup);
          const l=mesh(new THREE.CircleGeometry(.034,24),lensMat,gx,0,.001,gGroup);l.castShadow=false;
        }else{
          const fw=.070,fh=isSun?.052:.048;
          mesh(new THREE.BoxGeometry(fw,.006,.007),frameMat,gx,fh/2,0,gGroup);
          mesh(new THREE.BoxGeometry(fw,.006,.007),frameMat,gx,-fh/2,0,gGroup);
          mesh(new THREE.BoxGeometry(.006,fh,.007),frameMat,gx-fw/2,0,0,gGroup);
          mesh(new THREE.BoxGeometry(.006,fh,.007),frameMat,gx+fw/2,0,0,gGroup);
          const l=mesh(new THREE.PlaneGeometry(fw-.007,fh-.007),lensMat,gx,0,.001,gGroup);l.castShadow=false;
        }
        mesh(new THREE.BoxGeometry(.004,.005,.145),frameMat,s*(headRx*.97),.002,-.072,gGroup);
      }
      mesh(new THREE.BoxGeometry(.038,.005,.006),frameMat,0,.005,0,gGroup);
    }

    if(char.hat !== 'none'){
      const hatMat=mat('#141418',.72);
      if(char.hat==='cap'){
        const dome=mesh(new THREE.SphereGeometry(headRx*1.15,28,20,0,Math.PI*2,0,Math.PI*.54),hatMat,0,.065,-.006,head);
        dome.scale.set(1,.86,1.06);
        const visor=ellipsoid(0,.076,headRz*1.12,headRx*.90,.012,.095,hatMat,head);
        visor.rotation.x=.14;
      }else if(char.hat==='beanie'){
        const crownHat=ellipsoid(0,.108,-.014,headRx*1.14,headRy*.72,headRz*1.14,hatMat,head);
        crownHat.rotation.x=-.08;
        const cuff=mesh(new THREE.TorusGeometry(headRx*1.10,.028,14,32),hatMat,0,.062,-.01,head);
        cuff.rotation.x=Math.PI/2-.08;cuff.scale.y=1.02;
      }else if(char.hat==='beret'){
        const beret=ellipsoid(.018,.158,-.012,headRx*1.30,.046,headRz*1.25,hatMat,head);
        beret.rotation.z=-.18;beret.rotation.x=-.08;
        mesh(new THREE.CylinderGeometry(.006,.006,.024,10),hatMat,.03,.202,-.012,head);
      }
    }

    // Optional photo-scanned GNM face
    if(profile.generatedFace){
      setFaceStatus('얼굴 모델 로딩 중');
      createPersonalHead(profile.generatedFace).then(personal=>{
        if(disposed){disposePersonalHead(personal);return;}
        head.visible=false;body.add(personal);setFaceStatus('');
        if(hp!=='none'){
          const positions=personal.geometry.getAttribute('position'),normals=personal.geometry.getAttribute('normal'),indices=personal.geometry.getIndex()!;
          const forehead=positions.getY(12354),capPositions=new Float32Array(positions.count*3),capIndices:number[]=[];
          const covered=(i:number)=>positions.getY(i)>forehead-.008-Math.min(.095,Math.max(0,.085-positions.getZ(i))*.65);
          for(let i=0;i<positions.count;i++)for(let a=0;a<3;a++)capPositions[i*3+a]=positions.getComponent(i,a)+normals.getComponent(i,a)*.004;
          for(let i=0;i<indices.count;i+=3){const a=indices.getX(i),b=indices.getX(i+1),c=indices.getX(i+2);if(covered(a)&&covered(b)&&covered(c))capIndices.push(a,b,c);}
          const capGeometry=new THREE.BufferGeometry();capGeometry.setAttribute('position',new THREE.BufferAttribute(capPositions,3));capGeometry.setIndex(capIndices);capGeometry.computeVertexNormals();
          const cap=new THREE.Mesh(capGeometry,hairMat);cap.position.copy(personal.position);cap.scale.copy(personal.scale);body.add(cap);
        }
      }).catch(()=>{if(!disposed)setFaceStatus('얼굴 로딩 실패 · 설정에서 다시 생성해 주세요');});
    }else setFaceStatus('');

    // === 100% Seamless Continuous Limbs (NO separated elbow/knee gaps!) ===
    for(const side of [-1,1]){
      const hip=new THREE.Vector3(side*.092,.89,0);
      const knee=new THREE.Vector3(side*.095,.50,.012);
      const ankle=new THREE.Vector3(side*.102,.11,pose&&side<0?.07:0);
      const shorts=bottom?.category==='반바지';
      const skirt=bottom?.category==='치마';
      const legR = isFem ? .058 : .066;

      if(!skirt && !shorts){
        // One continuous smooth pant leg hip -> ankle!
        tube([hip, knee, ankle], legR*1.08, pants);
        // Clean hem cuff ring
        const cuff=mesh(new THREE.TorusGeometry(legR*1.08,.009,8,20),pants,ankle.x,ankle.y+.01,ankle.z);
        cuff.rotation.x=Math.PI/2;
      }else if(shorts){
        tube([hip, new THREE.Vector3(side*.094,.62,.006)], legR*1.14, pants);
        tube([new THREE.Vector3(side*.094,.64,.006), knee, ankle], legR*.80, skin);
      }else{
        tube([hip, knee, ankle], legR*.80, skin);
      }

      // Stylish chunky minimalist sneaker with crisp white midsole
      const foot=ellipsoid(ankle.x,.084,ankle.z+.052,.064,.048,.138,shoes);foot.rotation.y=side*-.03;
      ellipsoid(ankle.x,.048,ankle.z+.052,.068,.018,.143,mat('#ffffff',.52));

      // Continuous smooth arm (shoulder -> elbow -> wrist!)
      const shoulderInner=new THREE.Vector3(side*(shoulder-.055),1.38,0);
      const shoulderOuter=new THREE.Vector3(side*shoulder,1.35,0);
      const elbow=new THREE.Vector3(side*(pose&&side>0?.31:.255),1.11,pose&&side>0?.05:.005);
      const wrist=new THREE.Vector3(side*(pose&&side>0?.21:.275),.87,pose&&side>0?.15:.025);
      const sleeveMat=outer?jacket:shirt;
      const armR=isFem?.044:.050;
      const isShortSleeve = !outer && top?.category==='반팔';

      if(isShortSleeve){
        const midUpper=shoulderOuter.clone().lerp(elbow,.62);
        tube([shoulderInner, shoulderOuter, midUpper], armR*1.08, sleeveMat);
        tube([midUpper, elbow, wrist], armR*.84, skin);
      }else{
        tube([shoulderInner, shoulderOuter, elbow, wrist], armR, sleeveMat);
        // Clean sleeve cuff
        const sc=mesh(new THREE.TorusGeometry(armR,.008,8,18),sleeveMat,wrist.x,wrist.y+.01,wrist.z);
        sc.rotation.x=Math.PI/2;
      }
      // Smooth rounded hand
      ellipsoid(wrist.x,wrist.y-.042,wrist.z,.034,.056,.024,skin);
    }

    // Skirt
    if(bottom?.category==='치마'){
      const s=mesh(new THREE.CylinderGeometry(hipW*.98,hipW*1.48,.46,48,1,true),pants,0,.71,0);
      s.scale.z=.68;
      (s.material as THREE.MeshStandardMaterial).side=THREE.DoubleSide;
    }

    // Sleek tailored Outerwear
    if(outer){
      const left=ellipsoid(-chestW*.62,1.17,.048,chestW*.48,.295,.108,jacket);left.rotation.z=-.03;
      const right=ellipsoid(chestW*.62,1.17,.048,chestW*.48,.295,.108,jacket);right.rotation.z=.03;
      ellipsoid(0,1.17,-.048,chestW*1.08,.30,.114,jacket);
    }

    // Shirt front buttons
    if(top?.category==='긴팔'&&top.name.includes('셔츠')&&!outer){
      const button=mat('#e4e2dc',.45);
      for(let y=1.0;y<1.42;y+=.075)mesh(new THREE.SphereGeometry(.007,8,8),button,0,y,.125);
    }

    // === 3D Bag Accessory ===
    if(char.bag==='crossbody'){
      const strap=mesh(new THREE.TorusGeometry(.32,.010,8,36),darkAcc,0,1.14,0);
      strap.rotation.y=Math.PI/2;strap.rotation.x=.72;strap.scale.set(.50,1.06,1);
      mesh(new THREE.BoxGeometry(.13,.10,.048),darkAcc,.19,.86,.085);
      mesh(new THREE.BoxGeometry(.038,.011,.052),metal,.19,.885,.085);
    }else if(char.bag==='tote'){
      mesh(new THREE.BoxGeometry(.085,.22,.20),darkAcc,.30,.68,.02);
      const handle=mesh(new THREE.TorusGeometry(.052,.007,8,20,Math.PI),darkAcc,.30,.79,.02);
      handle.rotation.y=Math.PI/2;
    }

    // Gallery plinth stage
    const stage=mesh(new THREE.CylinderGeometry(.66,.70,.055,80),mat('#dadae0',.72),0,.048,0,model);stage.receiveShadow=true;
    const ground=new THREE.Mesh(new THREE.PlaneGeometry(20,20),new THREE.ShadowMaterial({opacity:.16}));ground.rotation.x=-Math.PI/2;ground.position.y=.14;ground.receiveShadow=true;scene.add(ground);

    let mixer: THREE.AnimationMixer | null = null;
    if(profile.customModel?.dataUrl){
      body.visible=false;
      setFaceStatus('3D 캐릭터(.glb/.vrm) 불러오는 중');
      const loader=new GLTFLoader();
      const tintEnabled=profile.customModel.tintClothes!==false;
      const matchGarment=(label:string):Garment|undefined=>{
        const s=label.toLowerCase();
        if(/(shoe|footwear|boot|sneaker|heel|loafer)/.test(s))return shoe;
        if(/(jacket|coat|outer|blazer|cardigan|hoodie)/.test(s))return outer||top;
        if(/(bottom|pant|jean|short|skirt|trouser|lower|legging|slacks)/.test(s))return bottom;
        if(/(top|shirt|tee|sweater|knit|blouse|upper|torso|cloth|outfit)/.test(s))return outer||top;
        return undefined;
      };
      loader.load(profile.customModel.dataUrl,gltf=>{
        if(disposed)return;
        const root=gltf.scene;
        const box=new THREE.Box3().setFromObject(root);
        const sz=new THREE.Vector3();box.getSize(sz);
        const targetH=1.80*hScale;
        const scale=sz.y>1e-4?targetH/sz.y:1;
        root.scale.setScalar(scale);
        const scaledBox=new THREE.Box3().setFromObject(root);
        const scaledCenter=new THREE.Vector3();scaledBox.getCenter(scaledCenter);
        root.position.set(-scaledCenter.x,0.08-scaledBox.min.y,-scaledCenter.z);
        const isVrm0=Boolean((gltf.parser?.json as {extensions?:{VRM?:unknown}})?.extensions?.VRM);
        if(isVrm0)root.rotation.y=Math.PI;

        root.traverse(obj=>{
          if(obj instanceof THREE.Mesh){
            obj.castShadow=true;obj.receiveShadow=true;
            if(tintEnabled){
              const mats=Array.isArray(obj.material)?obj.material:[obj.material];
              const cloned=mats.map(orig=>{
                const g=matchGarment(`${obj.name} ${orig?.name||''}`);
                if(g&&orig&&'color'in orig){
                  const m=orig.clone() as THREE.MeshStandardMaterial;
                  m.color.set(g.hex);
                  return m;
                }
                return orig;
              });
              obj.material=Array.isArray(obj.material)?cloned:cloned[0];
            }
          }
        });
        model.add(root);
        if(gltf.animations?.length){
          mixer=new THREE.AnimationMixer(root);
          mixer.clipAction(gltf.animations[0]).play();
        }
        setFaceStatus('');
      },undefined,()=>{
        if(!disposed){body.visible=true;setFaceStatus('3D 모델 파일을 읽지 못했어요 (.glb / .vrm 확인)');}
      });
    }

    const resize=()=>{const w=target.clientWidth,h=target.clientHeight;if(!w||!h)return;camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h)};
    resize();const ro=new ResizeObserver(resize);ro.observe(target);
    let frame=0;const clock=new THREE.Clock();
    const animate=()=>{
      frame=requestAnimationFrame(animate);
      if(mixer)mixer.update(clock.getDelta());
      if(pulseRef.current>0){
        const elapsed=(performance.now()-pulseRef.current)/1000;
        if(elapsed<1.05){
          model.rotation.y=Math.sin(elapsed/1.05*Math.PI)*0.42;
        }else{
          model.rotation.y=0;
          pulseRef.current=0;
        }
      }
      controls.update();
      renderer.render(scene,camera);
    };animate();
    return()=>{
      disposed=true;cancelAnimationFrame(frame);ro.disconnect();controls.dispose();
      faceTex.dispose();
      scene.traverse(o=>{if(o instanceof THREE.Mesh){o.geometry.dispose();const ms=Array.isArray(o.material)?o.material:[o.material];for(const m of ms){if('map'in m)(m as THREE.MeshStandardMaterial).map?.dispose();if('bumpMap'in m)(m as THREE.MeshStandardMaterial).bumpMap?.dispose();m.dispose()}}});
      renderer.dispose();renderer.domElement.remove();controller.current=null;
    };
  },[clothes.map(g=>g.id+g.hex+g.pattern+(g.image?.length||0)+(g.sprite??'')).join(','),profile.height,profile.shoulder,profile.build,profile.skin,profile.hair,profile.hairStyle,profile.generatedFace?.createdAt,profile.customModel?.name,profile.customModel?.dataUrl?.length,profile.customModel?.tintClothes,charKey,pose,headOnly]);

  useEffect(()=>{if(controller.current)controller.current.controls.autoRotate=turn},[turn]);

  return <div className={`avatar-view ${compact?'compact':''} ${headOnly?'head-preview':''} ${background?'in-scene':''}`} style={background?{backgroundImage:`linear-gradient(0deg,#17332615,#ffffff00),url(${background})`}:undefined}>
    <div className="avatar-meta"><span className="live-dot"/> INTERACTIVE 3D <span className="avatar-template">{profile.customModel?`3D 모델 · ${profile.customModel.name}`:profile.generatedFace?'사진 스캔 얼굴':'K-스타일 3D 캐릭터'}</span></div>
    <div ref={host} className="three-host" role="img" aria-label="드래그해 회전할 수 있는 3D 전신 아바타"/>
    {error&&<div className="webgl-error"><PersonStanding size={48}/><p>이 브라우저에서 3D를 시작하지 못했어요.</p><small>하드웨어 가속을 켜고 다시 열어 주세요.</small></div>}
    {faceStatus&&<div className="avatar-face-status" role="status">{faceStatus}</div>}
    <div className="viewer-hint">드래그하여 회전 · 스크롤하여 확대</div>
    <div className="viewer-tools">
      <button className={turn?'active':''} aria-label="자동 회전" title="자동 회전" onClick={()=>setTurn(!turn)}><Rotate3D size={17}/></button>
      <button aria-label="시점 초기화" title="시점 초기화" onClick={()=>{controller.current?.reset();setZoom(false)}}><RotateCcw size={16}/></button>
      <button aria-label="포즈 변경" title="포즈 변경" className={pose?'active':''} onClick={()=>setPose(!pose)}><PersonStanding size={17}/></button>
      <button aria-label="확대" title="확대" onClick={()=>{if(controller.current){const c=controller.current.controls.object as THREE.PerspectiveCamera;const focus=zoom?new THREE.Vector3(0,1.38,4.85):new THREE.Vector3(0,1.74*profile.height/170+.12,.92);c.position.copy(focus);controller.current.controls.target.set(0,zoom?1.02:1.72*profile.height/170+.12,0);setZoom(!zoom)}}}>{zoom?<Minimize2 size={16}/>:<Maximize2 size={16}/>}</button>
    </div>
  </div>;
}
