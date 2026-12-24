import {useEffect,useState,useRef,type RefObject} from 'react'
import {Maximize,Minimize,Pause,Play,X} from 'lucide-react'
import {BubbleLayer} from './BubbleLayer'
import {PlumeLayer} from './PlumeLayer'
import {clock,type Review,type Recording} from './api'
import {units} from './measurements'

type Props={
 source:Recording;review?:Review;video:RefObject<HTMLVideoElement|null>;metadata:(w:number,h:number,t:number)=>void
 remove:()=>void;at:number;setAt:(n:number)=>void;selected:number|null;select:(n:number|null)=>void
}

export function Player({source,review,video,metadata,remove,at,setAt,selected,select}:Props){
 const container=useRef<HTMLElement>(null)
 const [expanded,expand]=useState(false)
 const [error,fail]=useState(false)
 const [playing,play]=useState(false)
 const [previewTime,setTime]=useState(0)
 const [speed,rate]=useState(1)
 const result=review?.result
 const frame=result?.frames[at]
 const fps=result?.review_fps||30
 const time=result?at/fps:previewTime
 const end=result?result.frames.length/fps:source.duration
 const width=result?.width||source.width||1280
 const height=result?.height||source.height||720
 const {diameter}=units(result?.options.px_per_mm||null)
 const active=frame?.hits.find(h=>h.track===selected)

 useEffect(()=>{
  function change(){expand(document.fullscreenElement===container.current)}
  document.addEventListener('fullscreenchange',change)
  return ()=>document.removeEventListener('fullscreenchange',change)
 },[])
 function sync(){
  const v=video.current
  if(!v)return
  if(result)setAt(Math.min(result.frames.length-1,Math.max(0,Math.floor(v.currentTime*fps+.0001))))
  else setTime(v.currentTime)
 }
 useEffect(()=>{
  const v=video.current
  if(!playing||!v)return
  if(result&&typeof v.requestVideoFrameCallback==='function'){
   let handle=v.requestVideoFrameCallback(frameTick)
   function frameTick(_:number,frame:VideoFrameCallbackMetadata){
    if(!result||!v||v.paused)return
    setAt(Math.min(result.frames.length-1,Math.max(0,Math.round(frame.mediaTime*fps))))
    handle=v.requestVideoFrameCallback(frameTick)
   }
   return ()=>v.cancelVideoFrameCallback(handle)
  }
  let handle=0
  function tick(){sync();handle=requestAnimationFrame(tick)}
  tick()
  return ()=>cancelAnimationFrame(handle)
 },[playing,result])

 function seek(t:number){
  const v=video.current
  if(!v)return
  v.pause()
  v.currentTime=Math.max(0,Math.min(t,result?(result.frames.length-1)/fps:end))
  sync()
 }
 function toggle(){
  const v=video.current
  if(v) v.paused?void v.play().catch(()=>{}):v.pause()
 }
 return <section ref={container} className="panel player">
  <header className="panel-title"><h2 title={source.name}>{source.name}</h2>
   <button className="icon push" onClick={remove} title="Clear session" aria-label="Clear session"><X/></button>
  </header>
  <div className="stage">
   <div className={'viewport'+(playing?' playing':'')} style={{aspectRatio:width+'/'+height,width:'min(100%, '+(expanded?76:70)*width/height+'vh)'}}>
    <video muted playsInline preload="auto" ref={video} src={review?.url||source.url}
     onClick={toggle} onError={()=>fail(true)} onPlay={()=>play(true)} onPause={()=>{sync();play(false)}}
     onLoadedMetadata={e=>{
      const v=e.currentTarget
      if(!result)metadata(v.videoWidth,v.videoHeight,v.duration)
      sync()
     }} onSeeked={sync} onTimeUpdate={result&&playing?undefined:sync} onEnded={()=>{sync();play(false)}}/>
    {review&&<PlumeLayer archive={review.plume} frames={review.result.frames} at={at}/>}
    {result&&frame&&<BubbleLayer hits={frame.hits} width={width} height={height} scale={result.options.px_per_mm}
     selected={selected} select={id=>{video.current?.pause();select(id)}}/>}
   </div>
   {error&&<div className="preview-error">{review?'Video playback unavailable.':'Browser preview unavailable. Select Start to decode the clip.'}</div>}
   {active&&<div className="active-hit"><b>#{active.track}</b> {diameter(active.diameter)} <button className="icon" title="Deselect track" onClick={()=>select(null)}><X/></button></div>}
   {!error&&!playing&&time===0&&!review&&<button className="start-play" onClick={toggle} aria-label="Play preview"><Play fill="currentColor"/></button>}
  </div>
  {!error&&<div className="transport">
   <input type="range" min="0" max={Math.max(0,result?result.frames.length-1:end)} step={result?1:.001}
    style={{backgroundImage:'linear-gradient(to right,var(--accent) '+100*(result?at/Math.max(1,result.frames.length-1):time/(end||1))+'%,var(--line) 0)'}}
    aria-label="Timeline" value={result?at:time} onChange={e=>seek(+e.target.value/(result?fps:1))}/>
   <div className="row">
    <button className="icon" aria-label={playing?'Pause':'Play'} title={playing?'Pause':'Play'} onClick={toggle}>{playing?<Pause fill="currentColor"/>:<Play fill="currentColor"/>}</button>
    <span className="time">{clock(time)} <span>/ {clock(end)}</span></span>
    <span className="push"/>
    {!!result&&<small className="frame">Frame {at+1} / {result.frames.length}</small>}
    <select aria-label="Playback speed" value={speed} onChange={e=>{rate(+e.target.value);if(video.current)video.current.playbackRate=+e.target.value}}>
     {[.25,.5,1,1.5,2].map(v=><option key={v} value={v}>{v}×</option>)}
    </select>
    {document.fullscreenEnabled&&<button className="icon" title="Fullscreen" onClick={()=>expanded?document.exitFullscreen():container.current?.requestFullscreen()}>{expanded?<Minimize/>:<Maximize/>}</button>}
   </div>
  </div>}
 </section>
}
