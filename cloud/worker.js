import { DurableObject } from 'cloudflare:workers'
import loginPage from './login.html'

const DAY = 86400000
const encode = s => new TextEncoder().encode(s)
const digest = s => crypto.subtle.digest('SHA-256', encode(s))
const hash = async s => Array.from(new Uint8Array(await digest(s)), n => n.toString(16).padStart(2,'0')).join('')
const fail = (status,detail) => Response.json({detail},{status})
const login = (status=200,msg='') => new Response(
  loginPage.replace('<!--notice-->',msg ? '<p role="alert">'+msg+'</p>' : ''),
  {status,headers:{'Content-Type':'text/html; charset=utf-8',
    'Content-Security-Policy':"default-src 'none'; style-src 'unsafe-inline'; img-src data:; form-action 'self'; frame-ancestors 'none'; base-uri 'none'"}})

// One object for the entire demo. No video, original filename or results enter storage.
export class DemoGate extends DurableObject {
  constructor(ctx,env) {
    super(ctx,env)
    this.sql = ctx.storage.sql
    this.sql.exec('CREATE TABLE IF NOT EXISTS access (key TEXT PRIMARY KEY, until INTEGER, attempts INTEGER)')
    // Keep the existing lock and schema across upgrades. The old counter is unused.
    this.sql.exec('CREATE TABLE IF NOT EXISTS quota (n INTEGER PRIMARY KEY, used INTEGER, owner TEXT, until INTEGER)')
    this.sql.exec("INSERT OR IGNORE INTO quota VALUES(1,0,'',0)")
  }
  checkLogin(ip, correct, session, expires) {
    const now = Date.now()
    this.sql.exec('DELETE FROM access WHERE until<=?',now)
    const attempts = this.sql.exec('SELECT attempts FROM access WHERE key=?',ip).toArray()[0]?.attempts || 0
    if(attempts>=5) return 429
    if(!correct) {
      this.sql.exec('INSERT INTO access VALUES(?,?,1) ON CONFLICT(key) DO UPDATE SET attempts=attempts+1',ip,now+60000)
      return 401
    }
    this.sql.exec('DELETE FROM access WHERE key=?',ip)
    this.sql.exec('INSERT INTO access VALUES(?,?,0)',session,expires)
    return 200
  }
  valid(session) {
    return this.sql.exec('SELECT 1 FROM access WHERE key=? AND until>? AND attempts=0',session,Date.now()).toArray().length===1
  }
  permit(owner,start) {
    const now=Date.now()
    const row=this.sql.exec('SELECT owner,until FROM quota WHERE n=1').one()
    if(start && row.until>now) return 409
    if(!start){
      if(row.owner!==owner || row.until<=now) return 404
      if(row.until-now>240000) return 200
    }
    this.sql.exec('UPDATE quota SET owner=?,until=? WHERE n=1',owner,now+300000)
    return 200
  }
  release(owner) {
    this.sql.exec("UPDATE quota SET owner='',until=0 WHERE owner=?",owner)
  }
}

async function handle(req,env) {
  const url=new URL(req.url)
  const path=url.pathname
  const end=Date.parse(env.DEMO_END)
  if(!Number.isFinite(end) || Date.now()>=end) return fail(410,'This demo has ended.')
  if(!env.DEMO_PASSWORD || env.DEMO_PASSWORD.length<16) return fail(503,'Demo unavailable.')
  const post=req.method==='POST'
  if(post && req.headers.get('Origin')!==url.origin) {
    if(path==='/login') return login(403,'Please try again from this page.')
    return fail(403,'Use the demo website.')
  }
  if(!post && req.method!=='GET' && req.method!=='HEAD') return fail(405,'Method unavailable.')
  const gate=env.GATE.getByName('ubms-demo')
  const key=token=>hash('session:'+env.DEMO_PASSWORD+':'+token)
  const length=Number(req.headers.get('content-length')||0)
  if(path==='/login' && post) {
    if(!req.headers.get('content-type')?.startsWith('application/x-www-form-urlencoded') ||
        length<1 || length>1024) return fail(400,'Invalid login request.')
    const input=new URLSearchParams(await req.text()).get('password') || ''
    const ok=crypto.subtle.timingSafeEqual(await digest(input),await digest(env.DEMO_PASSWORD))
    const ip=await hash('ip:'+env.DEMO_PASSWORD+':'+req.headers.get('CF-Connecting-IP'))
    const token=crypto.randomUUID()
    const expires=Math.min(Date.now()+DAY,end)
    const status=await gate.checkLogin(ip,ok,await key(token),expires)
    if(status!==200) return login(status,status===429?'Try again in a minute.':'Incorrect password.')
    return new Response(null,{status:303,headers:{Location:'/',
      'Set-Cookie':'__Host-ubms='+token+'; Path=/; HttpOnly; Secure; SameSite=Strict; Max-Age='+Math.floor((expires-Date.now())/1000)}})
  }
  const token=req.headers.get('Cookie')?.match(/(?:^|;\s*)__Host-ubms=([a-f0-9-]{36})(?:;|$)/)?.[1]
  const session=token && await key(token)
  if(!session || !(await gate.valid(session))) {
    return path==='/' || path==='/login' ? login() : fail(401,'Session expired. Reload to sign in.')
  }
  // The React client pings every 20 seconds. Never wake a GPU on a page view.
  if(path==='/api/health') return Response.json({device:'gateway'})
  if(!path.startsWith('/api/')) return env.ASSETS.fetch(req)
  const route=path.match(/^\/api\/jobs\/([a-f0-9]{32})(?:\/(close|review\.mp4|plume\.zip|results\.json))?$/)
  if(!route || req.method==='HEAD') return fail(404,'Unknown request.')
  const [,job,part]=route
  const start=post && !part, close=part==='close'
  if((close && !post) || (post && part && !close)) return fail(405,'Method unavailable.')
  const offset=req.headers.get('X-Upload-Offset')
  const total=req.headers.get('X-Upload-Total')
  const multipart=offset!==null || total!==null
  if(start){
    if(req.headers.get('X-UBMS')!=='demo'||length<1) return fail(400,'Invalid upload.')
    if(multipart && (!/^\d{1,16}$/.test(offset)||!/^\d{1,16}$/.test(total)||
        !Number.isSafeInteger(Number(total))||Number(offset)+length>Number(total))) return fail(400,'Invalid upload range.')
    if((multipart?Number(total):length)<16) return fail(422,'Empty or incomplete file.')
  }
  if(!/^https:\/\/[a-z0-9-]+(?:\.[a-z0-9-]+)?\.modal\.run$/.test(env.MODAL_URL) || !env.MODAL_KEY || !env.MODAL_SECRET) {
    return fail(503,'Analysis offline.')
  }
  const owner=await hash(session+job)
  const first=start && !Number(offset)
  const access=await gate.permit(owner,first)
  if(access===404) return close?new Response(null,{status:204}):fail(404,'Session ended.')
  if(access===409) return fail(409,'Another analysis is in progress.')
  if(access!==200) return fail(503,'Analysis service unavailable.')
  const headers=new Headers({'Modal-Key':env.MODAL_KEY,'Modal-Secret':env.MODAL_SECRET})
  const accept=req.headers.get('Accept')
  if(req.method==='GET' && !part && ['application/x-ndjson','application/vnd.ubms.review'].includes(accept)){
    headers.set('Accept',accept)
  }
  if(start){
    if(multipart){
      headers.set('X-Upload-Offset',offset)
      headers.set('X-Upload-Total',total)
    }
    headers.set('X-UBMS','demo')
    headers.set('X-Options',req.headers.get('X-Options')||'{}')
    headers.set('Content-Type','application/octet-stream')
  }
  let response
  try {
    response=await fetch(env.MODAL_URL+path,{method:req.method,headers,redirect:'manual',
      body:start?req.body:undefined,cache:'no-store'})
  } finally {
    if(close || (first && !response?.ok)) await gate.release(owner)
  }
  if(response.status>=300 && response.status<400) return fail(504,'Analysis service timed out.')
  if([401,403].includes(response.status)||response.status>=500) return fail(503,'Analysis service unavailable.')
  return new Response(response.body,{status:response.status,headers:{'Content-Type':response.headers.get('Content-Type')||'application/octet-stream'}})
}

export default {
  async fetch(request,env) {
    let res
    try {res=await handle(request,env)} catch {res=fail(503,'Service unavailable.')}
    const out=new Response(res.body,res)
    out.headers.set('Cache-Control','private, no-store')
    out.headers.set('X-Frame-Options','DENY')
    out.headers.set('X-Content-Type-Options','nosniff')
    // no-referrer sends Origin: null on browser form submissions.
    out.headers.set('Referrer-Policy','same-origin')
    return out
  }
}
