// Real touch player, generated video and masks, mock analysis service.
const assert=require('node:assert/strict')
const {execFileSync}=require('node:child_process')
const {chromium,webkit}=require('../frontend/node_modules/playwright')
const [video,left,right]=JSON.parse(execFileSync(process.env.UBMS_TEST_PYTHON||'python',['-c',`
import av,io,json,base64,cv2,numpy as np
buf=io.BytesIO()
with av.open(buf,'w',format='mp4') as out:
    s=out.add_stream('libx264',rate=30)
    s.width,s.height,s.pix_fmt=640,360,'yuv420p'
    f=np.full((360,640,3),(178,104,32),np.uint8)
    for i in range(308):
        for p in s.encode(av.VideoFrame.from_ndarray(f,format='bgr24')): out.mux(p)
    for p in s.encode(): out.mux(p)
def mask(x):
    im=np.zeros((1080,1920),np.uint8)
    im[240:360,x:x+120]=255
    return cv2.imencode('.png',im,[cv2.IMWRITE_PNG_BILEVEL,1])[1]
print(json.dumps([base64.b64encode(v).decode() for v in [buf.getvalue(),mask(240),mask(1440)]]))
`])).map(x=>Buffer.from(x,'base64'))
const tracks=Array.from({length:720},(_,i)=>({id:i+1,median:58,first:0,last:307,count:10}))
const frames=Array.from({length:308},(_,i)=>({
  time:i/30,plume:{pixels:i===307?0:14400,coverage_pct:.69,
    offset:i<150?0:left.length,length:i<150?left.length:right.length},
  hits:Array.from({length:24},(_,j)=>{
    const x=120+j%6*310,y=530+Math.floor(j/6)*140-i%40
    return {track:(i*24+j)%720+1,diameter:58,x,y,outline:[[x-25,y],[x,y-25],[x+25,y],[x,y+25]]}
  })
}))
const data=Buffer.from(JSON.stringify({width:1920,height:1080,options:{px_per_mm:null},review_fps:30,tracks,frames}))
const prefix=JSON.stringify({status:'complete',sizes:[video.length,left.length+right.length,data.length]})+'\n'
const review=Buffer.concat([Buffer.from(prefix),video,left,right,data])

async function run(engine){
 const browser=await engine.launch({headless:true,channel:engine===chromium?process.env.BROWSER_CHANNEL:undefined})
 try{
  const page=await browser.newPage({viewport:{width:1194,height:834},hasTouch:true,isMobile:true,deviceScaleFactor:2})
  page.setDefaultTimeout(7000)
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  await page.route('**/*',r=>{
    const url=new URL(r.request().url())
    if(url.protocol==='blob:')return r.continue()
    const path=url.pathname
    if(path==='/api/health')return r.fulfill({json:{device:'gateway'}})
    if(path.endsWith('/close'))return r.fulfill({status:204})
    if(path.startsWith('/api/jobs/')){
      if(r.request().method()==='POST')return r.fulfill({status:202,json:{accepted:true}})
      return r.fulfill({contentType:'application/vnd.ubms.review',body:review})
    }
    if(path==='/'||path.startsWith('/assets/'))return r.fulfill({path:'frontend/dist'+(path==='/'?'/index.html':path)})
    return r.abort()
  })
  await page.goto('http://localhost/')
  await page.locator('input[type=file]').setInputFiles({name:'tablet.mov',mimeType:'video/quicktime',buffer:video})
  await page.getByRole('button',{name:'Start',exact:true}).tap()
  await page.getByRole('heading',{name:'Summary'}).waitFor()
  await page.waitForFunction(()=>{const v=document.querySelector('video');return v?.error||v?.readyState>=2})
  const problem=await page.locator('video').evaluate(v=>v.error&&[v.error.code,v.error.message,v.videoWidth,v.readyState])
  assert.equal(problem,null)
  const mask=page.locator('.plume-mask')
  async function checkMask(i){
    await page.waitForFunction(n=>document.querySelector('.plume-mask')?.dataset.sample===String(n),i)
    const colors=await mask.evaluate(c=>{
      const ctx=c.getContext('2d')
      return [.15625,.5,.78125].map(x=>[...ctx.getImageData(c.width*x,c.height*300/1080,1,1).data])
    })
    assert.deepEqual(colors.map(c=>c[3]),i===307?[0,0,0]:i<150?[255,0,0]:[0,0,255])
    if(i!==307)assert.deepEqual(colors[i<150?0:2].slice(0,3),[255,72,161])
  }
  await checkMask(0)
  const player=page.locator('video')
  await page.getByTitle('Play',{exact:true}).tap()
  await page.waitForFunction(()=>document.querySelector('video').currentTime>.45&&Number(document.querySelector('.plume-mask')?.dataset.sample)>1)
  const t=Date.now()
  await page.getByTitle('Pause',{exact:true}).tap()
  await page.waitForFunction(()=>document.querySelector('video').paused)
  console.log(engine.name(),'Pause ms',Date.now()-t)
  const stopped=await player.evaluate(v=>v.currentTime)
  await page.waitForTimeout(240)
  assert.equal(await player.evaluate(v=>v.currentTime),stopped)
  const slider=page.getByLabel('Timeline')
  const box=await slider.boundingBox()
  await page.touchscreen.tap(box.x+box.width*.65,box.y+box.height/2)
  await page.waitForFunction(()=>document.querySelector('video').currentTime>6)
  const index=await slider.evaluate(s=>Number(s.value))
  await checkMask(index)
  await slider.press('End')
  await checkMask(307)
  await slider.press('Home')
  await checkMask(0)
  if(engine===chromium){
    await page.getByTitle('Play',{exact:true}).tap()
    await page.waitForFunction(()=>document.querySelector('video').currentTime>.2)
    const cdp=await page.context().newCDPSession(page)
    const before=await page.evaluate(()=>scrollY)
    const touch=(type,y)=>cdp.send('Input.dispatchTouchEvent',{type,touchPoints:y?[{x:480,y}]:[]})
    await touch('touchStart',510)
    for(let y=490;y>190;y-=30)await touch('touchMove',y)
    await touch('touchEnd')
    await page.waitForFunction(y=>scrollY>y+90,before)
    await page.getByTitle('Pause',{exact:true}).tap()
    await page.waitForFunction(()=>document.querySelector('video').paused)
  }
  await page.setViewportSize({width:820,height:1180})
  await page.locator('.track-list button').first().tap()
  await page.locator('.active-hit').waitFor()
  await page.getByRole('button',{name:'Clear session'}).tap()
  assert.equal(await player.count(),0)
  assert.deepEqual(errors,[])
  console.log('PASS',engine.name(),'touch playback, seek, masks, rotation and track selection')
 }finally{await browser.close()}
}
run(process.env.WK_ONLY?webkit:chromium).catch(e=>{console.error(e);process.exitCode=1})
