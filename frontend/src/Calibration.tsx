import {useEffect,useRef,useState} from 'react'
import {RotateCcw,X} from 'lucide-react'
import {fmt,type Recording} from './api'

type Point={x:number;y:number}
type Props={video:Recording;frame:HTMLVideoElement|null;apply:(value:string)=>void;close:()=>void}

export function Calibration({video,frame,apply,close}:Props){
 const dialog=useRef<HTMLDialogElement>(null)
 const canvas=useRef<HTMLCanvasElement>(null)
 const [points,setPoints]=useState<Point[]>([])
 const [length,setLength]=useState('')
 const [ready,setReady]=useState(false)
 const [failed,setFailed]=useState(false)
 const [preview]=useState(()=>!frame||frame.currentTime===0)
 const {width,height}=video
 const [a,b]=points
 const distance=a&&b?Math.hypot(b.x-a.x,b.y-a.y):0
 const scale=distance/Number(length)
 const valid=distance>=1&&Number.isFinite(scale)&&scale>=.000001&&scale<=1e6
 useEffect(()=>{
  const el=dialog.current!
  el.showModal()
  frame?.pause()
  const draw=(source:CanvasImageSource)=>{
   const ctx=canvas.current?.getContext('2d')
   if(!ctx)return
   ctx.drawImage(source,0,0,width,height)
   setReady(true)
  }
  const capture=()=>{if(frame&&!frame.seeking&&frame.readyState>=2)draw(frame)}
  const unavailable=()=>setFailed(true)
  if(!frame||frame.error)unavailable()
  frame?.addEventListener('loadeddata',capture)
  frame?.addEventListener('seeked',capture)
  frame?.addEventListener('error',unavailable)
  capture()
  return ()=>{
   frame?.removeEventListener('loadeddata',capture)
   frame?.removeEventListener('seeked',capture)
   frame?.removeEventListener('error',unavailable)
   el.close()
  }
 },[frame,width,height])
 function mark(e:React.MouseEvent<SVGSVGElement>){
  if(!ready)return
  const rect=e.currentTarget.getBoundingClientRect()
  const p={x:(e.clientX-rect.left)*width/rect.width,y:(e.clientY-rect.top)*height/rect.height}
  setPoints(points.length===1?[a,p]:[p])
 }
 return <dialog className="calibration" ref={dialog} aria-label="Set calibration" onCancel={close}>
  <div className="bar"><h2>Set calibration</h2><span className="muted">{preview?'First frame':'Paused frame'}</span>
   <button type="button" className="icon push" title="Close calibration" onClick={close}><X/></button>
  </div>
  <div className="ruler" style={{width:'min(100%, '+(height?54*width/height:90)+'vh)'}}>
   <canvas ref={canvas} width={width} height={height}/>
   <svg role="img" aria-label="Reference line" aria-busy={!ready&&!failed} viewBox={'0 0 '+width+' '+height} onClick={mark}>
    {b&&<line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="#ffcf60" strokeWidth="2" vectorEffect="non-scaling-stroke"/>}
    {points.map(({x,y},i)=><circle key={i} cx={x} cy={y} r={width*.006} fill="#ffcf60" stroke="#141619" strokeWidth="1.5" vectorEffect="non-scaling-stroke"/>)}
   </svg>
  </div>
  <div className="ruler-body">
   <div className="row"><span>{failed?'Frame unavailable':!ready?'Loading frame…':!b?'Mark both ends of a reference at bubble depth.':distance<1?'Reference too short':fmt(distance,2)+' px'}</span>
    <button type="button" className="icon push" title="Clear line" onClick={()=>setPoints([])}><RotateCcw/></button>
   </div>
   <div className="row">
    <label>Known length<span className="field"><input aria-label="Known length" type="number" value={length} step="any" min="0"
     onKeyDown={e=>{if(e.key==='Enter'){e.preventDefault();if(valid)apply(String(+scale.toPrecision(9)))}}}
     onChange={e=>setLength(e.target.value)}/><small>mm</small></span></label>
    <output className="mono">{valid?+scale.toPrecision(6):'—'} px/mm</output>
    <button type="button" className="button primary push" disabled={!valid} onClick={()=>apply(String(+scale.toPrecision(9)))}>Use for next run</button>
   </div>
  </div>
 </dialog>
}
