import test from 'node:test';
import assert from 'node:assert/strict';
import {initialState,day,recommend,evaluateOutfit,applyFittingActions,reserve,conflicts,learn,applyPreferenceAdjustments,classifyRgbColor,markWornToday,toggleLaundryBasket,completeLaundryBatch,formatLastWorn,analyzeWardrobeNeeds} from '../src/core.ts';
import {ellipseAxesFromFlat,ellipsePerimeter,easeAndStrainToRgb,deformTopGarmentToSizeChart,deformBottomGarmentToSizeChart,computeVertexEaseHeatmap} from '../src/fit3dMath.ts';
const context=(offset=0)=>({date:day(offset),purpose:'카페·일상',temperature:18,rainy:false});
test('보유 의류로 이루어진 서로 다른 코디 3안',()=>{
 const s=initialState(),out=recommend(s,context());assert.equal(out.length,3);assert.equal(new Set(out.map(x=>x.id)).size,3);
 assert.ok(out.every(o=>o.ids.every(id=>s.items.find(g=>g.id===id)?.owned)));
 assert.ok(out.every(o=>o.ids.some(id=>s.items.find(g=>g.id===id)?.category==='신발')));
 assert.ok(out.every(o=>Array.isArray(o.breakdown)&&o.breakdown.length>0&&typeof o.ruleScore==='number'));
});
test('준비 완료 예정 없는 세탁 의류는 추천에서 제외',()=>{
 const s=initialState();s.items.find(g=>g.id==='navy-shirt').status='세탁 중';assert.ok(recommend(s,context()).every(o=>!o.ids.includes('navy-shirt')));
});
test('확정 의류만 예약하고 다음 날 예약 의류 보호',()=>{
 const s=initialState(),o=recommend(s,context(1))[0],r=reserve(s,{id:'p',title:'약속',date:day(1),time:'14:00',purpose:'일상',ids:o.ids});
 assert.equal(r.error,undefined);assert.deepEqual(r.state.plans[0].ids,o.ids);
 const top=s.items.find(g=>g.id===o.ids[0]);assert.ok(conflicts(top,context(),r.state.plans).some(x=>x.includes('다음 날')));assert.ok(recommend(r.state,context()).every(x=>!x.ids.includes(top.id)));
});
test('동일 날짜 중복 의류 예약 거절',()=>{
 const s=initialState(),ids=recommend(s,context(2))[0].ids,p={id:'p1',title:'약속',date:day(2),time:'10:00',purpose:'일상',ids};
 const first=reserve(s,p),second=reserve(first.state,{...p,id:'p2',time:'15:00'});assert.ok(second.error);assert.equal(second.state.plans.length,1);
});
test('구매 후보는 미리보기 가능하지만 구매 전 예약 불가',()=>{
 const s=initialState(),candidate=s.items.find(g=>!g.owned),out=recommend(s,context(2),{candidate});assert.ok(out.length);assert.ok(out.every(o=>o.ids.includes(candidate.id)));
 const r=reserve(s,{id:'p',title:'약속',date:day(2),time:'14:00',purpose:'일상',ids:out[0].ids});assert.ok(r.error.includes('구매'));
});
test('세탁 완료 예정과 실제 예약 시간 비교',()=>{
 const s=initialState(),g=s.items.find(g=>g.id==='navy-shirt');g.status='건조 중';g.readyAt=day(3)+'T10:00';assert.ok(conflicts(g,{...context(3),time:'09:00'},[]).length);assert.equal(conflicts(g,{...context(3),time:'14:00'},[]).length,0);
});
test('명시적 선택은 선호를 갱신하고 비선택은 자동 부정 처리 안 함',()=>{
 const s=initialState(),r=learn(s,['navy-shirt']);assert.ok(r.preferences['pattern:체크']>0);assert.ok(r.preferences['color:파란 계열']>0);assert.ok(Object.values(r.preferences).every(x=>x>=0));assert.deepEqual(s.preferences,{});assert.equal(r.feedback.length,1);
});
test('고정 의류는 모든 추천에 포함',()=>{const s=initialState(),out=recommend(s,{...context(),fixed:'white-tee'});assert.ok(out.length);assert.ok(out.every(o=>o.ids.includes('white-tee')))});
test('핵심 종류 부족 시 허위 조합 대신 빈 결과',()=>{const s=initialState();s.items=s.items.filter(g=>g.category!=='신발');assert.deepEqual(recommend(s,context()),[])});
test('지난 날짜 신규 예약 거절',()=>{const s=initialState(),r=reserve(s,{id:'p',date:day(-1),title:'과거',time:'14:00',purpose:'일상',ids:['white-tee']});assert.ok(r.error);assert.equal(r.state.plans.length,0)});
test('같은 날 신발·아우터는 여러 외출에 재사용 가능',()=>{const s=initialState();const g=s.items.find(g=>g.id==='white-shoes');const plans=[{id:'p',title:'오전',date:day(),time:'10:00',purpose:'일상',ids:[g.id]}];assert.equal(conflicts(g,context(),plans).length,0)});
test('규칙 기반 전용 모드(필수)는 취향 가중치를 배제하고 순수 규칙 점수로 추천',()=>{
 const s=learn(learn(initialState(),['red-shirt'],3),['black-shorts'],3);
 const ruleOnly=recommend(s,context(),{usePreferences:false});
 const withPrefs=recommend(s,context(),{usePreferences:true});
 assert.ok(ruleOnly.every(o=>o.preferenceScore===0&&o.score===o.ruleScore));
 assert.ok(withPrefs.some(o=>o.preferenceScore>0));
});
test('저온(8°C)에서는 아우터와 보온 상의를 우선하고 반바지를 배제',()=>{
 const s=initialState(),out=recommend(s,{...context(),temperature:8},{usePreferences:false});
 assert.ok(out.length>0);
 const topPick=out[0];
 assert.ok(topPick.ids.some(id=>s.items.find(g=>g.id===id)?.category==='아우터'));
 assert.ok(!topPick.ids.includes('black-shorts'));
 assert.ok(!topPick.ids.includes('white-tee'));
});
test('고온(28°C)에서는 반팔을 우선하고 두꺼운 니트를 배제',()=>{
 const s=initialState(),out=recommend(s,{...context(),temperature:28},{usePreferences:false});
 assert.ok(out.length>0);
 assert.ok(out[0].ids.includes('white-tee'));
 assert.ok(!out[0].ids.includes('cream-knit'));
});
test('우천 시 베이지 긴바지보다 어두운 하의를 우선',()=>{
 const s=initialState(),out=recommend(s,{...context(),rainy:true,temperature:18},{usePreferences:false});
 assert.ok(out.length>0);
 assert.ok(!out[0].ids.includes('beige-pants'));
});
test('면접·업무 목적은 단정한 슬랙스/긴바지를 우선하고 반바지를 감점',()=>{
 const s=initialState(),out=recommend(s,{...context(),purpose:'면접·업무',temperature:24},{usePreferences:false});
 assert.ok(out.length>0);
 assert.ok(out[0].ids.includes('navy-pants'));
 assert.ok(out.every(o=>!o.ids.includes('black-shorts')));
});
test('상·하의 패턴 중복 조합보다 단일 패턴+무지 조합의 규칙 점수가 높음',()=>{
 const s=initialState();
 s.items.push({id:'check-pants',name:'체크 팬츠',category:'긴바지',colors:['베이지'],hex:'#c8b894',pattern:'체크',warmth:2,status:'사용 가능',owned:true});
 const out=recommend(s,{...context(),fixed:'navy-shirt'},{usePreferences:false});
 assert.ok(out[0].ids.every(id=>id!=='check-pants'));
});
test('HSV 기반 색상 분류가 어두운 남색·세이지·베이지·무채색을 정확히 구분',()=>{
 assert.equal(classifyRgbColor(38,57,83),'파란 계열');
 assert.equal(classifyRgbColor(126,137,114),'초록 계열');
 assert.equal(classifyRgbColor(200,184,148),'베이지');
 assert.equal(classifyRgbColor(238,237,229),'흰색');
 assert.equal(classifyRgbColor(48,51,55),'검정');
 assert.equal(classifyRgbColor(150,72,61),'빨간 계열');
});
test('AI 자연어 스타일 요청(StyleIntent)이 선호/회피 색상·보온성 점수를 반영',()=>{
 const s=initialState();
 const intent={
  prompt:'베이지 말고 네이비 계열로 따뜻하게',
  preferredColors:['파란 계열'],
  avoidColors:['베이지'],
  preferredPatterns:['무지'],
  avoidPatterns:[],
  warmthBias:'warm',
  preferOuter:true,
  stylistComment:'파란 계열 중심으로 따뜻하게 구성했어요.',
 };
 const out=recommend(s,{...context(),intent},{usePreferences:false});
 assert.ok(out.length>0);
 assert.ok(out[0].breakdown.some(h=>h.category==='스타일 요청'));
 assert.ok(!out[0].ids.includes('beige-pants'));
});
test('AI 착용 후기 제안(applyPreferenceAdjustments)이 양수·음수 가중치와 기록을 안전하게 반영',()=>{
 const s=initialState();
 const next=applyPreferenceAdjustments(s,[
  {feature:'color:파란 계열',delta:1.0,label:'파란 계열 가점 (+1.0)',reason:'만족'},
  {feature:'category:반바지',delta:-1.2,label:'반바지 감점 (-1.2)',reason:'추웠음'},
 ],['navy-shirt','black-shorts'],'반바지는 조금 추웠어요');
 assert.equal(next.preferences['color:파란 계열'],1.0);
 assert.equal(next.preferences['category:반바지'],-1.2);
 assert.equal(next.feedback[0].kind,'착용');
 assert.equal(next.feedback[0].note,'반바지는 조금 추웠어요');
});
test('대화형 AI 피팅룸 액션(applyFittingActions)이 슬롯 교체·아우터 제거·배경·악세사리를 정확히 적용',()=>{
 const s=initialState();
 const before=['navy-shirt','beige-pants','white-shoes'];
 const applied=applyFittingActions(before,s.items,[
  {op:'equip',slot:'상의',garment_id:'cream-knit',reason:'부드러운 인상'},
  {op:'equip',slot:'아우터',garment_id:'sage-jacket',reason:'아우터 추가'},
  {op:'set_scene',scene:'cafe'},
  {op:'set_accessory',kind:'glasses',value:'sunglasses'},
 ]);
 assert.ok(applied.nextIds.includes('cream-knit'));
 assert.ok(!applied.nextIds.includes('navy-shirt'));
 assert.ok(applied.nextIds.includes('sage-jacket'));
 assert.equal(applied.scene,'cafe');
 assert.equal(applied.characterPatch.glasses,'sunglasses');
 assert.equal(applied.changes.length,4);
 const removed=applyFittingActions(applied.nextIds,s.items,[{op:'remove',slot:'아우터'}]);
 assert.ok(!removed.nextIds.includes('sage-jacket'));
 const score=evaluateOutfit(s,applied.nextIds,context(),false);
 assert.ok(typeof score.score==='number'&&score.score>0);
});
test('원클릭 착용 기록·빨래통·세탁 완료 및 어제 입은 옷 자동 회피',()=>{
 const s0=initialState();
 const s1=markWornToday(s0,['navy-shirt','navy-pants'],day(-1),false);
 const shirtYesterday=s1.items.find(g=>g.id==='navy-shirt');
 assert.equal(shirtYesterday.lastWornAt,day(-1));
 assert.equal(shirtYesterday.wearCount,1);
 assert.equal(formatLastWorn(day()),'오늘 입음');
 assert.equal(formatLastWorn(day(-1)),'어제 입음');
 assert.equal(formatLastWorn(day(-3)),'3일 전 입음');

 const recs=recommend(s1,context(),{usePreferences:false});
 assert.ok(recs.length>0);
 assert.ok(!recs[0].ids.includes('navy-shirt'));

 const s2=toggleLaundryBasket(s1,'navy-shirt');
 assert.equal(s2.items.find(g=>g.id==='navy-shirt').status,'세탁 대기');
 assert.ok(recommend(s2,context(),{usePreferences:false}).every(o=>!o.ids.includes('navy-shirt')));

 const s3=toggleLaundryBasket(s2,'navy-shirt');
 assert.equal(s3.items.find(g=>g.id==='navy-shirt').status,'사용 가능');
 assert.equal(s3.items.find(g=>g.id==='navy-shirt').wearCount,0);

 const s4=completeLaundryBatch(toggleLaundryBasket(s1,'navy-pants'),['navy-pants']);
 assert.equal(s4.items.find(g=>g.id==='navy-pants').status,'사용 가능');
 assert.equal(s4.items.find(g=>g.id==='navy-pants').wearCount,0);
});
test('내 옷장 기반 필요 의류 추천(하의 부족·상의 용도·계절 아우터·색상 균형)',()=>{
 const topsOnly=[
  {id:'t1',name:'블랙 크루넥 니트',category:'긴팔',colors:['검정'],hex:'#222',pattern:'무지',warmth:2,status:'사용 가능',owned:true},
  {id:'t2',name:'네이비 셔츠',category:'긴팔',colors:['파란 계열'],hex:'#234',pattern:'무지',warmth:2,status:'사용 가능',owned:true},
  {id:'t3',name:'차콜 맨투맨',category:'긴팔',colors:['회색'],hex:'#555',pattern:'무지',warmth:2,status:'사용 가능',owned:true},
  {id:'p1',name:'블랙 슬랙스',category:'긴바지',colors:['검정'],hex:'#222',pattern:'무지',warmth:2,status:'사용 가능',owned:true},
 ];
 const winterNeeds=analyzeWardrobeNeeds(topsOnly,{temperature:4,rainy:false,month:12});
 assert.ok(winterNeeds.some(n=>n.category==='긴바지'),'하의 부족 시 바지 추천');
 assert.ok(winterNeeds.some(n=>n.category==='아우터'),'겨울 기온 시 아우터 추천');
 assert.ok(winterNeeds.some(n=>n.colors.includes('흰색')||n.colors.includes('베이지')),'어두운 상의만 있을 때 밝은 상의 추천');

 const noHoodie=[
  {id:'s1',name:'화이트 셔츠',category:'긴팔',colors:['흰색'],hex:'#eee',pattern:'무지',warmth:2,status:'사용 가능',owned:true},
  {id:'b1',name:'블랙 슬랙스',category:'긴바지',colors:['검정'],hex:'#222',pattern:'무지',warmth:2,status:'사용 가능',owned:true},
  {id:'b2',name:'베이지 치노',category:'긴바지',colors:['베이지'],hex:'#cbb',pattern:'무지',warmth:2,status:'사용 가능',owned:true},
 ];
 const mildNeeds=analyzeWardrobeNeeds(noHoodie,{temperature:16,rainy:true,month:4});
 assert.ok(mildNeeds.some(n=>n.title.includes('후드')),'후드·캐주얼 상의 부족 시 후드티 추천');
 assert.ok(mildNeeds.some(n=>n.category==='아우터'),'환절기 비 오는 날 얇은 아우터 추천');
});
test('3D 실측표 cm 변형(S vs L 기장·품 변화) 및 여유·끼임 히트맵 계산',()=>{
 const axes=ellipseAxesFromFlat(56,0.72);
 const circ=ellipsePerimeter(axes.rx,axes.rz);
 assert.ok(Math.abs(circ-112)<0.4,'가슴단면 56cm -> 둘레 112cm 정확 변환');

 const [rTight,gTight,bTight]=easeAndStrainToRgb(0.0,0.08);
 const [rGood,gGood,bGood]=easeAndStrainToRgb(1.5,0.0);
 const [rLoose,gLoose,bLoose]=easeAndStrainToRgb(5.0,0.0);
 assert.ok(rTight>bTight&&rTight>0.7,'끼임 영역은 붉은색 계열');
 assert.ok(gGood>rGood&&gGood>bGood,'적당 영역은 초록색 계열');
 assert.ok(bLoose>rLoose&&bLoose>0.7,'여유 영역은 파란색 계열');

 const lm={
  floor_y:0,head_top_y:176,
  hps:{x:6.5,y:147,z:0},cb:{x:0,y:145,z:-6},
  shoulder_left:{x:21,y:142,z:0},shoulder_right:{x:-21,y:142,z:0},shoulder_width_cm:42,
  chest_y:129,chest_half_w:16.5,chest_front_z:11.5,chest_back_z:-11.5,
  waist_y:106,waist_half_w:14.5,waist_front_z:10.5,waist_back_z:-10.5,
  pelvis_y:94,hip_mid_y:88,hip_half_w:17,hip_front_z:11.5,hip_back_z:-11.5,
  wrist_left:{x:28,y:86,z:2},wrist_right:{x:-28,y:86,z:2},wrist_y:86,arm_length_cm:58,
  crotch_y:80,thigh_y:70,thigh_half_w:8.5,thigh_half_d:8.5,
  left_leg_x:9,right_leg_x:-9,knee_y:49,ankle_y:8,ankle_half_w:4.1,ankle_leg_x:9,hip_joint_y:89,
 };

 // Synthetic torso + hem vertices for a top
 const baseTop=new Float32Array([
  18,142,0, -18,142,0,
  18,129,0, -18,129,0, 0,129,12, 0,129,-12,
  17,106,0, -17,106,0, 0,106,11, 0,106,-11,
  18,82,0, -18,82,0, 0,82,12, 0,82,-12,
 ]);
 const defS=deformTopGarmentToSizeChart(baseTop,lm,{length:65,shoulder:45,chest:48,sleeve:57},'hps');
 const defL=deformTopGarmentToSizeChart(baseTop,lm,{length:73,shoulder:53,chest:62,sleeve:63},'hps');
 const hmS=computeVertexEaseHeatmap(defS,lm,false);
 const hmL=computeVertexEaseHeatmap(defL,lm,false);
 assert.ok(hmL.hemYCm<hmS.hemYCm-5,'L 사이즈 밑단이 S 대비 5cm 이상 더 내려옴');
 const chestS=hmS.summary.find(z=>z.region==='chest');
 const chestL=hmL.summary.find(z=>z.region==='chest');
 assert.ok(chestS&&chestL&&chestL.ease_cm>chestS.ease_cm+3,'L 사이즈 가슴 여유가 S보다 큼');

 // Synthetic pants vertices for bottoms
 const baseBot=new Float32Array([
  15,106,0, -15,106,0, 0,106,11, 0,106,-11,
  18,88,0, -18,88,0,
  19,70,0, -19,70,0, 9,70,10, -9,70,10,
  16,10,0, -16,10,0, 9,10,7, -9,10,7,
 ]);
 const botS=deformBottomGarmentToSizeChart(baseBot,lm,{length:96,waist:37,rise:29,thigh:30,hem:20});
 const botL=deformBottomGarmentToSizeChart(baseBot,lm,{length:105,waist:43,rise:32,thigh:36,hem:26});
 const hmBotS=computeVertexEaseHeatmap(botS,lm,true);
 const hmBotL=computeVertexEaseHeatmap(botL,lm,true);
 assert.ok(hmBotL.hemYCm<hmBotS.hemYCm-5,'하의 L 사이즈 밑단이 S 대비 더 내려옴');
});
