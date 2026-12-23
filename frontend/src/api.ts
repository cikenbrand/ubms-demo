export type Recording={url:string; name:string; width:number; height:number; fps?:number; duration:number}
export type Settings={
 minimum:number;px_per_mm:number|null
 threshold:number;plume_threshold:number;min_hits:number
}
export const defaults:Settings={minimum:18,px_per_mm:null,threshold:.5,plume_threshold:.5,min_hits:2}
// Send false explicitly so older local workers also analyse the full frame.
const filters={exclude_hud:false,exclude_divers:true,exclude_reef:true}
export type Hit={track:number;x:number;y:number;diameter:number;area:number;score:number;outline:number[][];extra_outlines?:number[][][];origin:string}
export type Track={id:number;median:number;first:number;last:number;count:number}
export type Result={
 model:string;options:Settings&typeof filters&{step:number};source:string;width:number;height:number;review_fps:number
 inference:{device_name:string;elapsed_s:number}
 tracks:Track[];frames:{time:number;hits:Hit[];plume:{pixels:number;coverage_pct:number;offset:number;length:number}}[]
}
export type Progress={status:string;progress:number;frames:number;error?:string}
export type Review={result:Result;url:string;plume:Blob}
export const fmt=(n:number,d=1)=>n.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d})
export function clock(n:number,ms=true){
 const v=Math.max(0,Math.round(n*1000))
 const pad=(v:number)=>String(v).padStart(2,'0')
 return pad(Math.floor(v/60000))+':'+pad(Math.floor(v/1000)%60)+(ms?'.'+String(v%1000).padStart(3,'0'):'')
}
export function closeJob(id:string){
 const url='/api/jobs/'+id+'/close'
 if(!navigator.sendBeacon?.(url,'')) void fetch(url,{method:'POST',keepalive:true}).catch(()=>{})
}
async function checked(res:Response){
 if(!res.ok){
  const reason=await res.json().catch(()=>null)
  throw Error(reason?.detail||'Analysis service unavailable.')
 }
 return res
}

// Never persist files, session URLs or job IDs in browser storage.
export async function analyse(id:string,file:File,settings:Settings,signal:AbortSignal,update:(v:Progress)=>void):Promise<Review>{
 const base='/api/jobs/'+id
 try{
  await checked(await fetch(base,{method:'POST',headers:{'X-UBMS':'demo','X-Options':JSON.stringify({...settings,...filters})},body:file,signal}))
  for(;;){
   const state:Progress=await (await checked(await fetch(base,{signal}))).json()
   if(state.status==='failed')throw Error(state.error)
   if(state.status==='complete')break
   update(state)
   await new Promise(resolve=>setTimeout(resolve,600))
  }
  update({status:'receiving',progress:1,frames:0})
  const output=async(name:string)=>checked(await fetch(base+'/'+name,{signal}))
  const [video,plume,result]=await Promise.all([
   output('review.mp4').then(r=>r.blob()),
   output('plume.zip').then(r=>r.blob()),
   output('results.json').then(r=>r.json() as Promise<Result>)
  ])
  return {result,url:URL.createObjectURL(video),plume}
 }finally{
  if(!signal.aborted)await fetch(base+'/close',{method:'POST',keepalive:true}).catch(()=>closeJob(id))
 }
}
