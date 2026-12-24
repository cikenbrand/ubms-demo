// Explicit opt-in. Exercise the public demo with generated video only, with no recording on disk.
const assert = require('node:assert/strict')
const {execFileSync} = require('node:child_process')
const {readFileSync} = require('node:fs')
const {chromium} = require('../frontend/node_modules/playwright')
const large = process.argv.includes('--large')
const origin = 'https://ubms.faridsharby.dev'
let stage = 'setup'

function fixture(frames) {
  const code = 'import sys; from cloud.benchmark_eval import fixture; sys.stdout.buffer.write(fixture('+frames+')[0])'
  const data = execFileSync(process.env.UBMS_TEST_PYTHON || 'python', ['-c',code], {maxBuffer: 48*1024**2})
  assert.equal(data.toString('ascii',4,8),'ftyp')
  return {name:'synthetic-'+frames+'.mp4', mimeType:'video/mp4', buffer:data}
}

function parseReview(buf) {
  let i=0
  const phases = new Set()
  while(i < buf.length) {
    const end=buf.indexOf(10,i)
    assert.ok(end>=0)
    const row=JSON.parse(buf.toString('utf8',i,end))
    phases.add(row.status)
    i=end+1
    if(row.status!=='complete') continue
    const [movie,archive,json] = row.sizes
    assert.ok(movie>0 && archive>0 && json>0)
    assert.equal(i+movie+archive+json,buf.length)
    assert.equal(buf.toString('ascii',i+4,i+8),'ftyp')
    assert.equal(buf.toString('ascii',i+movie,i+movie+2),'PK')
    return {phases:[...phases],result:JSON.parse(buf.toString('utf8',i+movie+archive))}
  }
  throw Error('No completed review')
}

async function exercise(page, clip, frames) {
  let job, released=false
  stage = 'select file'
  if(large){
    // Pad the synthetic MP4 with a valid free-space box in memory.
    await page.locator('input[type=file]').evaluate((input,b64)=>{
      const file=new Blob([Uint8Array.from(atob(b64),c=>c.charCodeAt(0))],{type:'video/mp4'})
      const pad=new Uint8Array(105*1024**2-file.size)
      new DataView(pad.buffer).setUint32(0,pad.length)
      pad.set([102,114,101,101],4)
      const transfer=new DataTransfer()
      transfer.items.add(new File([file,pad],'synthetic.mp4',{type:file.type}))
      input.files=transfer.files
      input.dispatchEvent(new Event('change',{bubbles:true}))
    },clip.buffer.toString('base64'))
    await page.waitForFunction(()=>document.querySelector('video')?.duration>30)
  }else await page.locator('input[type=file]').setInputFiles(clip)
  const start = page.getByRole('button',{name:'Start',exact:true})
  const pending = new Set()
  let uploaded=0
  function watch(r) {
    if(!r.url().startsWith(origin+'/api/jobs/')) return
    if(r.request().method()==='POST' && !r.url().endsWith('/close')) {
      if(r.status()===202){job=r.url();uploaded++}
      console.log('Upload status',r.status())
    }
    if(!large && r.request().method()==='GET' && r.headers()['content-type']?.startsWith('application/vnd.ubms.review')) {
      const body = r.body().catch(()=>null)
      pending.add(body)
    }
    if(r.url().endsWith('/close') && r.status()===204) released=true
  }
  page.on('response',watch)
  try {
    stage = 'processing'
    const t=Date.now()
    await start.click()
    await page.getByRole('heading',{name:'Summary'}).waitFor({timeout:large?480000:180000})
    const wall=(Date.now()-t)/1000
    stage = 'review stream'
    assert.equal(uploaded,large?7:1)
    if(large){
      // The browser may evict a large response before Playwright reads it.
      // Verify the actual player, timeline and measurements for this case.
      assert.equal(await page.locator('.results .panel-title small').innerText().then(s=>s.toLowerCase()),frames+' frames')
      assert.equal(await page.getByLabel('Timeline').getAttribute('max'),String(frames-1))
      const metrics=await page.locator('.metrics strong').allTextContents()
      assert.ok(metrics.slice(0,3).every(x=>parseFloat(x)>0))
      console.log(JSON.stringify({frames,metrics,browser_s:wall}))
    }else{
      assert.ok(pending.size>=1)
      const {phases,result} = parseReview(await [...pending].at(-1))
      const info = result.inference
      const hits = result.frames.flatMap(f=>f.hits)
      console.log(JSON.stringify({frames:result.frames.length,device:info.device_name,runtime:info.runtime,
        fp16:info.fp16_enabled,batch:info.batch_size,execution:info.execution,phases,server_s:info.elapsed_s,
        browser_s:wall,tracks:result.tracks.length,detections:hits.length}))
      assert.match(info.device_name,/L40S/)
      assert.equal(info.runtime,'TensorRT')
      assert.equal(info.batch_size,8)
      assert.equal(info.fp16_enabled,true)
      assert.equal(result.frames.length,frames)
      for(const name of ['bubble','person','unet']) {
        assert.deepEqual(info.execution[name],{accelerated:frames,fallback:0})
      }
      assert.ok(hits.length && result.tracks.length)
      assert.ok(hits.every(h=>h.diameter>0 && h.area>0 && h.track>0 && h.outline.length>=3))
      assert.ok(result.frames.every(f=>f.plume.length>0))
      assert.ok(result.frames.some(f=>f.plume.pixels>0))
    }
    stage = 'video, overlay and measurement labels'
    await page.waitForFunction(()=>document.querySelector('video')?.readyState>=2)
    await page.locator('.plume-mask').first().waitFor({state:'attached'})
    await page.locator('[data-track] text').first().waitFor({state:'attached'})
    assert.ok(await page.locator('.metrics').innerText().then(s=>s.includes('px')))
    await page.locator('.track-list button').first().click()
    await page.locator('.active-hit').waitFor()
    await page.locator('video').evaluate(async v=>{await v.play()})
    await page.waitForTimeout(220)
    await page.locator('video').evaluate(v=>v.pause())
    assert.ok(await page.locator('video').evaluate(v=>v.currentTime>0 && !v.error))
    if(large){
      await page.getByLabel('Timeline').press('End')
      await page.getByText('Frame '+frames+' / '+frames,{exact:true}).waitFor()
    }
    stage = 'cleanup'
    assert.ok(job && released)
    assert.equal((await page.request.get(job)).status(),404)
    await page.getByRole('button',{name:'Clear session'}).click()
    await page.locator('input[type=file]').waitFor({state:'attached'})
    assert.equal(await page.locator('video').count(),0)
    console.log('Player and overlays passed. Session closed with HTTP 204, then HTTP 404.')
  } finally {
    page.off('response',watch)
    if(job && !released) await page.request.post(job+'/close',{headers:{Origin:origin}}).catch(()=>{})
  }
}

async function main() {
  assert.ok(process.env.UBMS_DEMO_PASSWORD_FILE)
  const clips=(large?[930]:[13,120]).map(frames=>({frames,clip:fixture(frames)}))
  const browser=await chromium.launch({headless:true,channel:process.env.BROWSER_CHANNEL || undefined})
  try {
    const page=await browser.newPage({viewport:{width:1440,height:1000}})
    page.setDefaultTimeout(15000)
    stage='unauthenticated access'
    assert.equal((await page.request.get(origin+'/api/health')).status(),401)
    await page.goto(origin+'/',{waitUntil:'domcontentloaded'})
    assert.equal(page.url(),origin+'/')
    assert.equal(await page.locator('form').evaluate(f=>f.action),origin+'/login')
    stage='login'
    await page.locator('input[type=password]').fill(readFileSync(process.env.UBMS_DEMO_PASSWORD_FILE,'utf8').trim())
    await page.getByRole('button',{name:'Enter',exact:true}).click()
    await page.locator('input[type=file]').waitFor({state:'attached'})
    assert.equal((await page.request.get(origin+'/api/health')).status(),200)
    console.log('Protected gateway and login passed.')
    for (const {frames,clip} of clips) await exercise(page, clip, frames)
  } finally {
    await browser.close()
  }
}

if(process.argv.includes('--live')) main().catch(err=>{
  // Browser call logs may include form fields or session URLs.
  console.error('FAIL',stage,err.name,err.code||'',err.stack?.match(/live\.cjs:\d+/)?.[0]||'')
  process.exitCode=1
})
