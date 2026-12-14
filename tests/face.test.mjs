import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {validateCustomHeadFitRuntime,buildCustomHeadTarget,solveCustomHeadGeometry} from '../src/face/upstream/customHeadGeometryFit.ts';
import {parseWebIdentityRuntime,evaluateWebIdentity} from '../src/face/upstream/webIdentityRuntime.ts';
import {projectPhoto} from '../src/face/texture.ts';

const fit=validateCustomHeadFitRuntime(JSON.parse(readFileSync('public/models/face/gnm_custom_head_fit.json','utf8')));
const bytes=gunzipSync(readFileSync('public/models/face/gnm_identity_basis.gni.gz'));
const identity=parseWebIdentityRuntime(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength));
const canonical=()=>({coordinates:new Float64Array(fit.canonicalAnchors),neutralScore:1});
test('neutral landmarks retain a valid GNM prior rather than an arbitrary face',()=>{
 const {target,coordinateWeights}=buildCustomHeadTarget(fit,canonical(),null);
 const result=solveCustomHeadGeometry(fit,target,coordinateWeights,null,1);
 assert.equal(result.diagnostics.fittedRmse,0);
 assert.ok(result.weights.every((x,i)=>Math.abs(x-fit.priorWeights[i])<1e-5));
});
test('side-view nose geometry changes the actual identity coefficients and 3D vertices',()=>{
 const front=canonical(),side=canonical();
 for(let i=0;i<fit.landmarkIndices.length;i++)if(fit.landmarkRegions[i]==='nose')side.coordinates[i*3+2]+=.06;
 const baseTarget=buildCustomHeadTarget(fit,front,null),multiTarget=buildCustomHeadTarget(fit,front,side);
 assert.notDeepEqual([...baseTarget.target],[...multiTarget.target]);
 const base=solveCustomHeadGeometry(fit,baseTarget.target,baseTarget.coordinateWeights,null,1);
 const multi=solveCustomHeadGeometry(fit,multiTarget.target,multiTarget.coordinateWeights,null,1);
 assert.ok(multi.diagnostics.fittedRmse<multi.diagnostics.initialRmse);
 const a=evaluateWebIdentity(identity,base.weights),b=evaluateWebIdentity(identity,multi.weights);
 assert.equal(b.length,17821*3);assert.ok(b.every(Number.isFinite));
 const rms=Math.sqrt(a.reduce((sum,x,i)=>sum+(x-b[i])**2,0)/a.length);
 assert.ok(rms>1e-5,`side view must change mesh, RMS=${rms}`);
});
test('photo projection recovers known camera correspondences',()=>{
 const positions=evaluateWebIdentity(identity,new Float32Array(fit.priorWeights));
 const landmarks=Array.from({length:478},()=>({x:0,y:0,z:0}));
 fit.landmarkIndices.forEach((id,i)=>{const v=fit.anchorVertexIndices[i];landmarks[id]={x:positions[v*3]*2+.5,y:-positions[v*3+1]*2+.9,z:0};});
 const result=projectPhoto(positions,fit,landmarks);
 assert.ok(result.error<1e-5);assert.ok(result.camera[2]>.99);
 for(const [i,id] of fit.landmarkIndices.entries()){
  const v=fit.anchorVertexIndices[i];assert.ok(Math.abs(result.xy[v*2]-landmarks[id].x)<1e-4);
 }
});
test('invalid model dimensions and damaged fitting assets fail explicitly',()=>{
 assert.throws(()=>validateCustomHeadFitRuntime({...fit,landmarkIndices:[1]}));
 assert.throws(()=>evaluateWebIdentity(identity,new Float32Array(2)));
});
