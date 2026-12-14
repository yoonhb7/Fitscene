// Synthetic browser camera; does not access the user's physical webcam.
const {chromium}=require(process.env.FITSCENE_PLAYWRIGHT||'C:/Users/yoonh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const path=require('node:path'),assert=require('node:assert/strict');
let browser;
(async()=>{
 browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--no-sandbox','--use-fake-device-for-media-stream','--use-file-for-fake-video-capture='+path.resolve('artifacts/face-fixtures/camera.y4m')]});
 const context=await browser.newContext({permissions:['camera'],viewport:{width:1440,height:1100}});
 await context.addInitScript(()=>{
  window.__cameraTracks=[];window.__cameraRequests=[];
  const original=navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
  navigator.mediaDevices.getUserMedia=async options=>{window.__cameraRequests.push(options);const stream=await original(options);window.__cameraTracks.push(...stream.getTracks());return stream;};
 });
 const page=await context.newPage(),errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto('http://127.0.0.1:8787',{waitUntil:'networkidle'});
 await page.getByRole('button',{name:'3D 피팅룸',exact:true}).click();await page.getByRole('button',{name:'내 얼굴 만들기',exact:true}).click();
 assert.equal(await page.evaluate(()=>window.__cameraRequests.length),0,'camera must wait for user action');
 await page.getByRole('button',{name:'카메라로 직접 촬영',exact:false}).click();
 await page.waitForFunction(()=>{const v=document.querySelector('.face-camera video');return v?.readyState>=2&&v.videoWidth>0;});
 assert.ok(await page.getByRole('button',{name:'3초 후 촬영',exact:true}).isEnabled());
 await page.screenshot({path:path.resolve('artifacts/face-camera-live.png'),fullPage:true});
 await page.getByRole('button',{name:'3초 후 촬영',exact:true}).click();await page.locator('.face-camera-review').waitFor({timeout:12000});
 assert.equal(await page.locator('.face-photo-slot img').count(),0,'review must precede photo commit');
 await page.getByRole('button',{name:'다시 찍기',exact:true}).click();await page.getByLabel('3초 타이머',{exact:true}).uncheck();
 await page.getByRole('button',{name:'지금 촬영',exact:true}).click();await page.locator('.face-camera-review').waitFor();
 await page.getByRole('button',{name:'이 사진 사용 · 다음 각도',exact:true}).click();
 await page.waitForFunction(()=>document.querySelector('.face-camera-steps button.active')?.textContent.includes('왼쪽'));
 for(const label of ['이 사진 사용 · 다음 각도','이 사진 사용 · 촬영 완료']){
  await page.getByRole('button',{name:'지금 촬영',exact:true}).click();await page.locator('.face-camera-review').waitFor();
  await page.getByRole('button',{name:label,exact:true}).click();
 }
 await page.waitForFunction(()=>document.querySelectorAll('.face-photo-slot img').length===3);
 assert.ok(await page.evaluate(()=>window.__cameraTracks.every(t=>t.readyState==='ended')),'finish must stop all camera tracks');
 assert.ok(await page.evaluate(()=>window.__cameraRequests.every(r=>r.audio===false)),'no microphone permission');
 assert.equal(await page.locator('.face-studio input[type=file]').count(),3,'existing upload inputs preserved');
 console.log('3-shot camera workflow, timer, review, retake and microphone exclusion passed');
 // Synthetic stream repeats a front-facing photo; keep only its front shot for AI.
 await page.getByLabel('왼쪽 30~60° 사진 삭제',{exact:true}).click();await page.getByLabel('오른쪽 30~60° 사진 삭제',{exact:true}).click();
 await page.getByRole('button',{name:'내 3D 얼굴 생성',exact:true}).click();
 await page.waitForFunction(()=>!!document.querySelector('.face-result')||!!document.querySelector('.face-error'),{},{timeout:90000});
 assert.equal(await page.locator('.face-error').count(),0,await page.locator('.face-error').textContent().catch(()=>''));
 await page.getByRole('button',{name:'이 얼굴을 전신 아바타에 적용',exact:true}).click();
 await page.getByText('기기에 저장됨',{exact:true}).waitFor();console.log('camera frame -> actual MediaPipe/GNM face generation -> full-body application passed');
 await page.getByRole('button',{name:'내 얼굴 만들기',exact:true}).click();await page.getByLabel('정면 카메라 촬영',{exact:true}).click();
 await page.waitForFunction(()=>{const v=document.querySelector('.face-camera video');return v?.readyState>=2;});
 await page.setViewportSize({width:390,height:844});await page.screenshot({path:path.resolve('artifacts/face-camera-mobile.png'),fullPage:true});
 assert.ok(!(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+2)));
 await page.getByLabel('얼굴 카메라 닫기',{exact:true}).click();
 assert.ok(await page.evaluate(()=>window.__cameraTracks.every(t=>t.readyState==='ended')));
 // Closing the whole face dialog must stop capture, too.
 await page.getByLabel('정면 카메라 촬영',{exact:true}).click();await page.waitForFunction(()=>document.querySelector('.face-camera video')?.readyState>=2);
 await page.getByRole('button',{name:'닫기',exact:true}).click();
 assert.ok(await page.evaluate(()=>window.__cameraTracks.every(t=>t.readyState==='ended')));
 console.log('mobile layout and both camera/dialog close cleanup passed');
 const denied=await context.newPage();await denied.addInitScript(()=>{navigator.mediaDevices.getUserMedia=async()=>{throw new DOMException('denied','NotAllowedError');};});
 await denied.goto('http://127.0.0.1:8787',{waitUntil:'networkidle'});await denied.getByRole('button',{name:'3D 피팅룸',exact:true}).click();await denied.getByRole('button',{name:'내 얼굴 만들기',exact:true}).click();
 await denied.getByRole('button',{name:'카메라로 직접 촬영',exact:false}).click();await denied.getByText('카메라 권한이 꺼져 있어요.',{exact:false}).waitFor();
 await denied.getByLabel('얼굴 카메라 닫기',{exact:true}).click();assert.equal(await denied.locator('.face-studio input[type=file]').count(),3);
 assert.equal(errors.length,0,errors.join('\n'));console.log('permission-denied fallback and console clean');
 await browser.close();
})().catch(async e=>{console.error(e);await browser?.close();process.exitCode=1;});
