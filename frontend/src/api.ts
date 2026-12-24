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
export type Progress=
 | {status:'uploading'|'analysing'|'rendering';progress:number}
 | {status:'queued'|'preparing'|'loading';progress?:undefined}
type JobState={status:'receiving'|'queued'|'preparing'|'analysing'|'rendering'|'complete'|'failed';phase_progress:number|null;frames:number;error?:string}
type Update=(value:Progress)=>void
export type Review={result:Result;url:string;plume:Blob}
const formats=new Map<number,Intl.NumberFormat>()
export function fmt(n:number,d=1){
 if(!formats.has(d))formats.set(d,new Intl.NumberFormat('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}))
 return formats.get(d)!.format(n)
}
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

// Upload completion and server acceptance are separate events on a cold GPU.
async function upload(base:string,file:File,settings:Settings,signal:AbortSignal,update:Update){
 // Keep each request small enough for the proxy. No limit on the number of parts.
 const chunkSize=16*1024**2
 for(let offset=0;offset<file.size;offset+=chunkSize){
  const end=Math.min(file.size,offset+chunkSize)
  await sendPart(offset,end)
 }
 function sendPart(offset:number,end:number){return new Promise<void>((resolve,reject)=>{
  signal.throwIfAborted()
  const xhr=new XMLHttpRequest()
  const abort=()=>xhr.abort()
  xhr.open('POST',base)
  xhr.responseType='json'
  xhr.setRequestHeader('X-UBMS','demo')
  xhr.setRequestHeader('X-Options',JSON.stringify({...settings,...filters}))
  if(file.size>chunkSize){
   xhr.setRequestHeader('X-Upload-Offset',String(offset))
   xhr.setRequestHeader('X-Upload-Total',String(file.size))
  }
  xhr.upload.onprogress=event=>{
   update({status:'uploading',progress:Math.min(end,offset+event.loaded)/file.size})
  }
  xhr.upload.onload=()=>{
   if(end===file.size)update({status:'preparing'})
  }
  xhr.onload=()=>{
   if(xhr.status===202){
    if(file.size>chunkSize && (xhr.response?.received!==end || xhr.response?.accepted!==(end===file.size))){
     reject(Error('Upload incomplete. Please try again.'))
    }else resolve()
   }
   else reject(Error(xhr.response?.detail||'Upload failed. Please try again.'))
  }
  xhr.onerror=()=>reject(Error('Upload interrupted. Check your connection.'))
  xhr.onabort=()=>reject(new DOMException('Upload cancelled','AbortError'))
  xhr.onloadend=()=>signal.removeEventListener('abort',abort)
  signal.addEventListener('abort',abort,{once:true})
  xhr.send(file.slice(offset,end))
 })}
}

const reviewType='application/vnd.ubms.review'

function showStage(state:JobState,update:Update){
 const {status,phase_progress}=state
 if(status==='analysing'||status==='rendering'){
  if(status==='analysing'&&state.frames===0)update({status:'preparing'})
  else if(phase_progress!=null)update({status,progress:phase_progress})
 }else if(status==='queued'||status==='preparing')update({status})
}

type Bytes=Uint8Array<ArrayBuffer>

// The final JSON line contains byte lengths for the three files that follow.
// A network chunk can split a line or contain both a line and binary data.
async function readReview(reader:ReadableStreamDefaultReader<Bytes>,first:Bytes,sizes:number[]){
 if(sizes.length!==3||!sizes.every(n=>Number.isSafeInteger(n)&&n>0))throw Error('Invalid result sizes.')
 const [videoEnd,maskSize,jsonSize]=sizes
 const maskEnd=videoEnd+maskSize
 const parts:BlobPart[]=[first]
 for(;;){
  const {done,value}=await reader.read()
  if(done)break
  parts.push(value)
 }
 const data=new Blob(parts)
 if(data.size!==maskEnd+jsonSize)throw Error('Incomplete download.')
 const result=JSON.parse(await data.slice(maskEnd).text()) as Result
 return {result,url:URL.createObjectURL(data.slice(0,videoEnd,'video/mp4')),plume:data.slice(videoEnd,maskEnd,'application/zip')}
}

async function streamReview(base:string,signal:AbortSignal,update:Update):Promise<Review|undefined|'resume'>{
 const res=await fetch(base,{signal,headers:{Accept:reviewType}})
 if(!res.ok||!res.body||!res.headers.get('Content-Type')?.startsWith(reviewType))return
 const reader=res.body.getReader()
 const decoder=new TextDecoder()
 let partial=''
 try{
  for(;;){
   const {done,value}=await reader.read()
   if(done)return
   let pos=0
   while(pos<value.length){
    const newline=value.indexOf(10,pos)
    if(newline<0){
     partial+=decoder.decode(value.subarray(pos),{stream:true})
     break
    }
    const line=partial+decoder.decode(value.subarray(pos,newline))
    partial=''
    pos=newline+1
    const state=JSON.parse(line) as JobState & {sizes?:number[];resume?:boolean}
    if(state.resume)return 'resume'
    if(state.status==='failed')return
    if(state.status==='complete'){
     if(!state.sizes)return
     update({status:'loading'})
     return await readReview(reader,value.subarray(pos),state.sizes)
    }
    showStage(state,update)
   }
  }
 }finally{await reader.cancel().catch(()=>{})}
}

// Never persist files, session URLs or job IDs in browser storage.
export async function analyse(id:string,file:File,settings:Settings,signal:AbortSignal,update:Update):Promise<Review>{
 const base='/api/jobs/'+id
 try{
  await upload(base,file,settings,signal,update)
  for(;;){
   const review=await streamReview(base,signal,update).catch(()=>{signal.throwIfAborted()})
   if(review==='resume')continue
   if(review)return review
   break
  }
  // A disrupted stream can resume via the original API. Never repeat the upload.
  for(;;){
   const state:JobState=await (await checked(await fetch(base,{signal}))).json()
   if(state.status==='failed')throw Error(state.error||'Analysis failed.')
   if(state.status==='complete')break
   showStage(state,update)
   await new Promise(resolve=>setTimeout(resolve,500))
  }
  update({status:'loading'})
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
