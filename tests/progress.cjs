// Exercise the compiled UI against a loopback server. No credentials or GPU required.
const assert=require('node:assert/strict')
const {createServer}=require('node:http')
const {readFileSync}=require('node:fs')
const {setTimeout:delay}=require('node:timers/promises')
const {chromium}=require('../frontend/node_modules/playwright')

let uploads=0,closes=0,polls=0,resumed=false
const report={options:{},frames:[{time:0,hits:[]}],tracks:[],review_fps:30,width:320,height:180}
const server=createServer(async (req,res)=>{
  const url=req.url
  function send(data,code=200){
    res.writeHead(code,{'content-type':'application/json'})
    res.end(JSON.stringify(data))
  }
  if(url==='/api/health')return send({device:'gateway'})
  if(url.endsWith('/close')){closes++;return send({})}
  if(req.method==='POST'){
    uploads++
    try {for await(const _ of req){}}
    catch {return} // Stop may interrupt a partially uploaded request.
    await delay(350)
    return send({accepted:true},202)
  }
  if(url.endsWith('/results.json')){
    await delay(400)
    return send(report)
  }
  if(url.endsWith('.mp4')||url.endsWith('.zip'))return res.end()
  if(url.startsWith('/api/jobs/')){
    if(req.headers.accept==='application/vnd.ubms.review'){
      res.writeHead(200,{'content-type':'application/vnd.ubms.review'})
      res.write('{"status":"analysing","frames":2,')
      await delay(50)
      res.write('"phase_progress":0.25}\n')
      await delay(350)
      if(uploads===3){
        if(!resumed){
          resumed=true
          return res.end('{"status":"analysing","resume":true}\n')
        }
        const json=Buffer.from(JSON.stringify(report))
        res.write('{"status":"rendering","phase_progress":0.75,"frames":8}\n')
        await delay(400)
        const header=JSON.stringify({status:'complete',sizes:[4,3,json.length]})
        res.write(Buffer.concat([Buffer.from(header+'\n'),Buffer.from([255,0,10,120,254])]))
        await delay(400)
        return res.end(Buffer.concat([Buffer.from([10,0]),json]))
      }
      // Simulate losing the stream before the job is complete.
      return res.end()
    }
    polls++
    return send(polls===1?{status:'rendering',phase_progress:.75,frames:8}:{status:'complete'})
  }
  if(url==='/'||/^\/assets\/[-.\w]+$/.test(url)){
    res.setHeader('content-type',url.endsWith('.js')?'text/javascript':url.endsWith('.css')?'text/css':url==='/'?'text/html':'font/woff2')
    return res.end(readFileSync('frontend/dist'+(url==='/'?'/index.html':url)))
  }
  send({},404)
})

async function test(){
  const browser=await chromium.launch({headless:true,channel:process.env.BROWSER_CHANNEL||undefined})
  try {
    await new Promise(ok=>server.listen(0,'127.0.0.1',ok))
    const page=await browser.newPage({viewport:{width:1024,height:800}})
    page.setDefaultTimeout(10000)
    await page.goto('http://127.0.0.1:'+server.address().port)
    const session=await page.context().newCDPSession(page)
    await session.send('Network.enable')
    await session.send('Network.emulateNetworkConditions',{offline:false,latency:10,downloadThroughput:-1,uploadThroughput:1200000})
    await page.locator('input[type=file]').setInputFiles({name:'test.mp4',mimeType:'video/mp4',buffer:Buffer.alloc(3000000)})
    const start=page.getByRole('button',{name:'Start',exact:true})
    await start.click()
    await page.waitForFunction(()=>{
      const meter=document.querySelector('[role=progressbar]')
      const n=Number(meter?.getAttribute('aria-valuenow'))
      return meter?.getAttribute('aria-label')==='Uploading video' && n>0 && n<100
    })
    const closed=page.waitForResponse(r=>r.url().endsWith('/close'))
    await page.getByRole('button',{name:'Stop'}).click()
    await start.waitFor()
    await closed
    assert.equal(closes,1)
    await start.click()
    const meter=(label,n)=>page.waitForFunction(([name,value])=>{
      const bar=document.querySelector('[role=progressbar]')
      return bar?.getAttribute('aria-label')===name && bar.getAttribute('aria-valuenow')===value
    },[label,n===undefined?null:String(n)])
    await meter('Uploading video',100)
    await meter('Preparing GPU')
    await meter('Detecting and tracking',25)
    await meter('Detecting and tracking',100)
    await meter('Preparing measurements',75)
    await meter('Preparing measurements',100)
    await meter('Loading results')
    await page.getByRole('heading',{name:'Summary'}).waitFor()
    assert.equal(uploads,2)
    assert.equal(closes,2)
    assert.equal(polls,2)
    await page.getByRole('button',{name:'Clear session'}).click()
    await page.locator('input[type=file]').setInputFiles({name:'small.mp4',mimeType:'video/mp4',buffer:Buffer.alloc(4096)})
    await start.click()
    await meter('Uploading video',100)
    await meter('Loading results')
    await page.getByRole('heading',{name:'Summary'}).waitFor()
    assert.equal(resumed,true)
    assert.equal(uploads,3)
    assert.equal(closes,3)
    assert.equal(polls,2)
    console.log('PASS browser upload progress, Stop, retry, GPU wait, polling fallback, measurements and streamed results')
  }finally{
    await browser.close()
    server.closeAllConnections()
    server.close()
  }
}
test().catch(e=>{console.error(e);process.exitCode=1})
