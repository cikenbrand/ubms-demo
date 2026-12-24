// Run with Miniflare 4. Only the Worker is real. No calls leave the test environment.
const {Miniflare,convertV4MiniflareOptions=opts=>opts} = require('miniflare')
const assert = require('node:assert/strict')
const {randomUUID} = require('node:crypto')
const password = randomUUID()
const origin = 'https://demo.example'
const base = '/api/jobs/'+'b'.repeat(32)
async function test(){
  let calls=0
  const mf=new Miniflare(convertV4MiniflareOptions({
    compatibilityDate:'2026-06-01',
    modules:[{type:'ESModule',path:'cloud/worker.js'},{type:'Text',path:'cloud/login.html'}],
    durableObjects:{GATE:{className:'DemoGate',useSQLite:true}},
    bindings:{DEMO_PASSWORD:password,DEMO_END:'2099-01-01',
      MODAL_URL:'https://demo.us-east.modal.run',MODAL_KEY:'key',MODAL_SECRET:'secret'},
    outboundService:async req=>{
      calls++
      if(req.headers.has('X-Upload-Offset')){
        assert.equal(req.headers.get('X-Upload-Total'),'17')
        assert.equal(Number(req.headers.get('X-Upload-Offset'))+(await req.arrayBuffer()).byteLength,
                     req.headers.get('X-Upload-Offset')==='0'?16:17)
      }
      assert.equal(req.headers.get('Modal-Secret'),'secret')
      assert.equal(req.headers.get('Cookie'),null)
      if(req.headers.get('Accept')==='application/vnd.ubms.review'){
        return new Response('{"status":"complete"}\n',{headers:{'Content-Type':'application/vnd.ubms.review'}})
      }
      return new Response(null,{status:req.method==='GET'?200:202})
    }
  }))
  try{
    const get=(path,cookie='')=>mf.dispatchFetch(origin+path,{headers:{cookie},redirect:'manual'})
    const post=(path,cookie='',value='test video bytes')=>mf.dispatchFetch(origin+path,{
      method:'POST',headers:{cookie,origin,'X-UBMS':'demo','Content-Type':'application/x-www-form-urlencoded',
        'Content-Length':String(value.length)},body:value,redirect:'manual'})
    const login=async pass=>post('/login','','password='+pass)
    const form=await get('/')
    assert.match(await form.text(),/Password/)
    assert.equal(form.headers.get('Referrer-Policy'),'same-origin')
    for(const value of ['null','https://elsewhere.example',undefined]){
      const headers={'Content-Type':'application/x-www-form-urlencoded'}
      if(value) headers.Origin=value
      const response=await mf.dispatchFetch(origin+'/login',{method:'POST',headers,
        body:'password='+password,redirect:'manual'})
      assert.equal(response.status,403)
      assert.equal(response.headers.get('Set-Cookie'),null)
      assert.equal(response.headers.get('Referrer-Policy'),'same-origin')
      assert.match(await response.text(),/<form /)
    }
    assert.equal((await get('/assets/app.js')).status,401)
    assert.equal((await post(base)).status,401)
    const session=async()=>{
      const result=await login(password)
      assert.equal(result.status,303)
      assert.match(result.headers.get('Set-Cookie'),/HttpOnly; Secure; SameSite=Strict/)
      return result.headers.get('Set-Cookie').split(';')[0]
    }
    const a=await session(),b=await session()
    assert.equal((await get('/api/health',a)).status,200)
    assert.equal((await get(base,a)).status,404)
    assert.equal(calls,0)
    assert.equal((await post(base,a)).status,202)
    assert.equal((await post(base,b)).status,409)
    assert.equal((await get(base,b)).status,404)
    assert.equal((await get(base,a)).status,200)
    const stream=await mf.dispatchFetch(origin+base,{headers:{cookie:a,Accept:'application/vnd.ubms.review'}})
    assert.equal(stream.headers.get('Content-Type'),'application/vnd.ubms.review')
    assert.equal(await stream.text(),'{"status":"complete"}\n')
    assert.equal((await post(base+'/close',a)).status,202)
    assert.equal((await post(base,b)).status,202)
    assert.equal((await post(base+'/close',b)).status,202)
    const chunk=(cookie,offset,body)=>mf.dispatchFetch(origin+base,{
      method:'POST',body,headers:{cookie,origin,'X-UBMS':'demo','X-Upload-Offset':String(offset),
        'X-Upload-Total':'17','Content-Length':String(body.length)}})
    assert.equal((await chunk(a,0,'test video bytes')).status,202)
    assert.equal((await chunk(b,16,'x')).status,404)
    assert.equal((await chunk(a,16,'xx')).status,400)
    assert.equal((await chunk(a,16,'x')).status,202)
    assert.equal((await post(base+'/close',a)).status,202)
    // Keep accepting sequential jobs past the former 20-start cap.
    for(let i=0;i<24;i++) {
      const job='/api/jobs/'+i.toString(16).padStart(32,'0')
      assert.equal((await post(job,a)).status,202)
      assert.equal((await post(job,b)).status,409)
      assert.equal((await post(job+'/close',a)).status,202)
    }
    for(let i=0;i<5;i++)assert.equal((await login('wrong')).status,401)
    assert.equal((await login(password)).status,429)
    assert.equal(calls,9+24*2)
    console.log('PASS login, throttling, private assets, health, isolation, single job and chunked uploads')
  } finally {await mf.dispose()}
}
test().catch(e=>{console.error(e);process.exitCode=1})
