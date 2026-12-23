import {useEffect,useLayoutEffect,useRef,useState} from 'react'
import {createRoot} from 'react-dom/client'
import {ChevronDown,Ruler,TriangleAlert} from 'lucide-react'
import {analyse,closeJob,defaults,type Recording,type Progress,type Review,type Settings,type Track} from './api'
import {Calibration} from './Calibration'
import {Player} from './Player'
import {Dropzone} from './Dropzone'
import {Results} from './Results'
import './style.css'

type Source=Recording & {file:File}
type Notice={title:string;message:string}
const phases:Record<Progress['status'],string>={
 uploading:'Uploading video',preparing:'Preparing GPU',queued:'Waiting for analysis',
 analysing:'Detecting and tracking',rendering:'Preparing measurements',loading:'Loading results'
}

function ProgressIndicator({state,device}:{state:Progress;device:string}){
 // A small file can finish in one browser event. Paint completion briefly
 // while the next phase runs, without delaying requests or the Stop button.
 const previous=useRef(state.status)
 const [finished,setFinished]=useState<Progress['status']>()
 useLayoutEffect(()=>{
  const last=previous.current
  previous.current=state.status
  if(last!==state.status&&(last==='uploading'||last==='analysing'||last==='rendering')){
   setFinished(last)
   const timer=setTimeout(()=>setFinished(undefined),240)
   return ()=>clearTimeout(timer)
  }
  setFinished(undefined)
 },[state.status])
 const stage=finished??state.status
 const label=stage==='preparing'&&device==='CPU'?'Preparing model':phases[stage]
 const percent=finished?100:state.progress===undefined?undefined:Math.floor(state.progress*100)
 return <>
  <div className="row progress"><span role="status">{label}</span>
   {percent!==undefined&&<span className="push" aria-hidden="true">{percent}%</span>}
  </div>
  <div className="meter" role="progressbar" aria-label={label} aria-valuenow={percent}>
   <span key={stage} style={percent===undefined?undefined:{width:percent+'%'}}/>
  </div>
 </>
}

function VideoNotice({notice,dismiss,choose}:{notice:Notice;dismiss:()=>void;choose:()=>void}){
 const ref=useRef<HTMLDialogElement>(null)
 useEffect(()=>{
  const el=ref.current!
  el.showModal()
  return ()=>el.close()
 },[])
 return <dialog ref={ref} className="video-notice" aria-labelledby="notice-title" aria-describedby="notice-message" onCancel={dismiss}>
  <h2 id="notice-title">{notice.title}</h2>
  <p id="notice-message">{notice.message}</p>
  <div className="row">
   <button className="button" onClick={dismiss}>Close</button>
   <button className="button primary" onClick={()=>{ref.current?.close();dismiss();choose()}}>Choose another video</button>
  </div>
 </dialog>
}

function App(){
 const [source,setSource]=useState<Source>()
 const [config,configure]=useState(defaults)
 const [progress,report]=useState<Progress>()
 const [review,setReview]=useState<Review>()
 const [device,online]=useState('')
 const [notice,setNotice]=useState<Notice>()
 const [drag,highlight]=useState(false)
 const [measuring,measure]=useState(false)
 const [at,setAt]=useState(0)
 const [selected,select]=useState<number|null>(null)
 const video=useRef<HTMLVideoElement>(null)
 const input=useRef<HTMLInputElement>(null)
 const current=useRef<{id:string;abort:AbortController}|null>(null)
 const open=()=>input.current?.click()
 const busy=!!progress
 const change=(patch:Partial<Settings>)=>configure(c=>({...c,...patch}))
 useEffect(()=>{
  const ping=()=>fetch('/api/health',{cache:'no-store'}).then(r=>r.json()).then(r=>online(r.device)).catch(()=>online('offline'))
  void ping()
  const timer=setInterval(ping,20000)
  return ()=>clearInterval(timer)
 },[])
 useEffect(()=>{
  const exit=()=>{clear()}
  const back=(ev:PageTransitionEvent)=>{if(ev.persisted)location.reload()}
  window.addEventListener('pagehide',exit)
  window.addEventListener('pageshow',back)
  return ()=>{window.removeEventListener('pagehide',exit);window.removeEventListener('pageshow',back)}
 },[source,review])

 function cancel(){
  const job=current.current
  if(job){current.current=null;job.abort.abort();closeJob(job.id)}
  report(undefined)
 }
 function clear(){
  cancel()
  if(source)URL.revokeObjectURL(source.url)
  if(review)URL.revokeObjectURL(review.url)
  setReview(undefined);setAt(0);select(null)
  setSource(undefined);measure(false);configure(defaults);setNotice(undefined)
  if(input.current)input.current.value=''
 }
 function choose(file?:File){
  if(!file||busy)return
  if(file.size>50*1024*1024)return setNotice({title:'Video too large',message:'The maximum file size is 50 MB.'})
  if(!/\.(mp4|mov|mkv|avi|webm)$/i.test(file.name))return setNotice({title:'Unsupported format',message:'Choose an MP4, MOV, MKV, AVI or WebM file.'})
  if(file.size<16)return setNotice({title:'Invalid video',message:'The file is empty or incomplete.'})
  clear()
  setSource({file,url:URL.createObjectURL(file),name:file.name,width:0,height:0,duration:0})
 }
 function metadata(width:number,height:number,t:number){
  const duration=Number.isFinite(t)?t:0
  if(duration>30.001){
   clear()
   return setNotice({title:'Video too long',message:'Choose a clip up to 30 seconds long.'})
  }
  if(width*height>4194304||Math.max(width,height)>4096){
   clear()
   return setNotice({title:'Resolution too high',message:'Use up to 4 megapixels per frame and 4,096 pixels per side.'})
  }
  setSource(v=>v?{...v,width,height,duration}:v)
 }
 async function run(e:React.FormEvent){
  e.preventDefault()
  if(!source||busy||notice||current.current)return
  video.current?.pause()
  const id=Array.from(crypto.getRandomValues(new Uint8Array(16)),n=>n.toString(16).padStart(2,'0')).join('')
  const abort=new AbortController()
  current.current={id,abort}
  report({status:'uploading',progress:0})
  try{
   const value=await analyse(id,source.file,config,abort.signal,state=>{if(current.current?.id===id)report(state)})
   if(current.current?.id===id){setReview(value);setAt(0);select(null)}
   else URL.revokeObjectURL(value.url)
  }catch(e){
   if(!abort.signal.aborted)setNotice({title:'Analysis failed',message:e instanceof Error?e.message:'Please try again.'})
  }finally{if(current.current?.id===id){report(undefined);current.current=null}}
 }
 function seek(index:number){
  if(!video.current||!review)return
  video.current.pause()
  video.current.currentTime=index/review.result.review_fps
  setAt(index)
 }
 function focus(track:Track){
  select(track.id)
  seek(track.first)
  video.current?.closest('.player')?.scrollIntoView({block:'nearest'})
 }
 useEffect(()=>{
  if(review)video.current?.closest('.player')?.scrollIntoView({block:'nearest'})
 },[review])
 return <div className={'shell'+(drag?' dragging':'')}
  onDragOver={e=>{e.preventDefault();if(!source)highlight(true)}} onDragLeave={e=>{if(!e.currentTarget.contains(e.relatedTarget as Node|null))highlight(false)}}
  onDrop={e=>{e.preventDefault();highlight(false);if(!source)choose(e.dataTransfer.files[0])}}>
  <main>
   <header className="heading">
    <h1>Underwater Bubble Detection and Measurement System Demo</h1>
   </header>
   <input hidden type="file" accept=".mp4,.mov,.mkv,.avi,.webm" ref={input} onChange={e=>{choose(e.target.files?.[0]);e.target.value=''}}/>
   {device==='offline'&&<div className="alert" role="alert"><TriangleAlert/>Analysis service offline.</div>}
   <div className={'layout'+(review?' reviewing':'')}>
    {!source?<Dropzone open={open}/>:<Player key={review?.url||source.url} source={source} review={review} video={video}
      metadata={metadata}
      remove={clear} at={at} setAt={setAt} selected={selected} select={select}/>}
    {review?<Results review={review} at={at} selected={selected} focus={focus} seek={seek}/>:
    <form className="panel settings" onSubmit={run}>
     <header className="panel-title"><h2>Settings</h2>
      <button type="button" className="text-link push" disabled={busy} title="Reset settings" aria-label="Reset settings" onClick={()=>configure({...defaults})}>Reset</button>
     </header>
     <fieldset className="inputs" disabled={busy}>
      <label>Minimum diameter<span className="field"><input type="number" aria-label="Minimum diameter" min="2" max="2000" step="any" required
       value={config.minimum||''} onChange={e=>change({minimum:Number(e.target.value)})}/><small>px</small></span></label>
      <div className="cal-fields"><label>Calibration <small>Optional</small></label>
       <div className="row"><span className="field"><input type="number" aria-label="Calibration" min=".000001" max="1000000" step="any"
        value={config.px_per_mm??''} onChange={e=>change({px_per_mm:e.target.value===''?null:Number(e.target.value)})} placeholder="Uncalibrated"/><small>px/mm</small></span>
        <button type="button" className="button ruler-btn" disabled={!source?.width} title="Calibrate from a frame" aria-label="Calibrate from a frame" onClick={()=>measure(true)}><Ruler/></button>
       </div>
      </div>
     </fieldset>
     <div className="run">
      {progress?<><ProgressIndicator state={progress} device={device}/>
       <button type="button" className="button" onClick={cancel}>Stop</button></>:
       <button type="submit" className="button primary" disabled={!source||device==='offline'}>Start</button>}
     </div>
     <details className="more" onInvalidCapture={e=>{e.currentTarget.open=true}}>
       <summary>Advanced settings<ChevronDown className="push"/></summary>
       <fieldset className="tuning" disabled={busy}>
        {(['threshold','plume_threshold','min_hits'] as const).map((k,i)=>
         <label key={k}>{['YOLO score','U-Net score','Min hits'][i]}
          <span className="field"><input required type="number" min={i===2?1:.05} step={i===2?1:.01} max={i===2?30:1}
           value={config[k]||''} onChange={e=>change({[k]:Number(e.target.value)})}/></span></label>)}
       </fieldset>
     </details>
    </form>}
   </div>
  </main>
  {notice&&<VideoNotice notice={notice} dismiss={()=>setNotice(undefined)} choose={open}/>}
  {measuring&&source&&<Calibration video={source} frame={video.current} close={()=>measure(false)} apply={v=>{change({px_per_mm:Number(v)});measure(false)}}/>}
 </div>
}
createRoot(document.getElementById('root')!).render(<App/>)
