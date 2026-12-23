import {useLayoutEffect,useRef,useState} from 'react'
import type {Hit} from './api'
import {units} from './measurements'

type Props={
 hits:Hit[];width:number;height:number;scale:number|null
 selected:number|null;select:(id:number|null)=>void
}
type Box={x:number;y:number;w:number;h:number}
const clamp=(n:number,lo:number,hi:number)=>Math.max(lo,Math.min(n,hi))

// Keep label sizes readable on a resized player. All geometry stays in source pixels.
function placeLabels({hits,width,height,scale,selected}:Props,font:number){
 const {diameter}=units(scale)
 const gap=font*.25
 const occupied:Box[]=hits.map(hit=>({
  x:hit.x-hit.diameter/2,y:hit.y-hit.diameter/2,w:hit.diameter,h:hit.diameter
 })).sort((a,b)=>a.x-b.x)
 const labels=new Map<number,Box & {text:string}>()
 const ordered=[...hits].sort((a,b)=>Number(b.track===selected)-Number(a.track===selected)||a.track-b.track)
 for(const hit of ordered){
  const text='#'+hit.track+' '+diameter(hit.diameter)
  const w=Math.min(width-2*gap,font*(.61*text.length+.8))
  const h=font*1.45
  const r=hit.diameter/2+gap+.01
  const centre=hit.x-w/2
  let best:Box|undefined
  let distance=Infinity
  // Find the nearest free horizontal interval on each row around the bubble.
  const rows=[hit.y-h/2]
  for(let i=0;i<=4;i++){
   const d=r+i*(h+gap)
   rows.push(hit.y-d-h,hit.y+d)
  }
  for(const row of rows){
   const y=clamp(row,gap,height-gap-h)
   const dy=Math.max(0,hit.y-y-h,y-hit.y)
   if(dy>=distance)continue
   let start=gap
   function consider(end:number){
    if(end-start<w)return
    const x=clamp(centre,start,end-w)
    const dx=Math.max(0,x-hit.x,hit.x-x-w)
    const cost=Math.hypot(dx,dy)+.15*Math.abs(x-centre)
    if(cost<distance&&dx<r+w*.65){
     best={x,y,w,h}
     distance=cost
    }
   }
   for(const b of occupied){
    if(y>=b.y+b.h+gap||y+h+gap<=b.y)continue
    consider(b.x-gap)
    start=Math.max(start,b.x+b.w+gap)
   }
   consider(width-gap)
  }
  if(!best)continue
  labels.set(hit.track,{...best,text})
  const {x}=best
  const pos=occupied.findIndex(b=>b.x>x)
  occupied.splice(pos<0?occupied.length:pos,0,best)
 }
 return labels
}

export function BubbleLayer(props:Props){
 const {hits,width,height,selected,select,scale}=props
 const svg=useRef<SVGSVGElement>(null)
 const [displayWidth,setWidth]=useState(0)
 useLayoutEffect(()=>{
  const node=svg.current!
  setWidth(node.clientWidth)
  const observer=new ResizeObserver(([entry])=>setWidth(entry.contentRect.width))
  observer.observe(node)
  return ()=>observer.disconnect()
 },[])
 const pixels=clamp(displayWidth/86,9,14)
 const font=Math.min(width/17,height/5,pixels*width/(displayWidth||width))
 const labels=placeLabels(props,font)
 const {diameter}=units(scale)
 return <svg ref={svg} className="contours" viewBox={'0 0 '+width+' '+height} preserveAspectRatio="none">
  {hits.map(hit=>{
   const label=labels.get(hit.track)
   return label&&<line key={hit.track} x1={hit.x} y1={hit.y}
    x2={clamp(hit.x,label.x,label.x+label.w)} y2={clamp(hit.y,label.y,label.y+label.h)}
    stroke={selected===hit.track?'#ffcd60':'#53fbec'} strokeWidth="1" vectorEffect="non-scaling-stroke" opacity=".7" pointerEvents="none"/>
  })}
  {hits.map(hit=>{
   const active=selected===hit.track
   const color=active?'#ffcd60':'#53fbec'
   const path=[hit.outline,...(hit.extra_outlines||[])].map(poly=>'M'+poly.map(pt=>pt.join(',')).join('L')+'Z').join(' ')
   const label=labels.get(hit.track)
   return <g key={hit.track} data-track={hit.track} onClick={()=>select(active?null:hit.track)}>
    <title>{label?.text||'Track #'+hit.track+' · '+diameter(hit.diameter)}</title>
    <path d={path} stroke={color} fill={color} fillOpacity={active?.24:.06} vectorEffect="non-scaling-stroke" strokeWidth={active?2.5:1.45} fillRule="evenodd"/>
    {label&&<>
     <rect x={label.x} y={label.y} width={label.w} height={label.h} fill="#06191d" fillOpacity=".86"/>
     <text x={label.x+label.w/2} y={label.y+label.h/2} textAnchor="middle" dominantBaseline="central"
      textLength={Math.min(font*.6*label.text.length,label.w-font*.6)} lengthAdjust="spacingAndGlyphs"
      fontSize={font} fill={color}>{label.text}</text>
    </>}
   </g>
  })}
 </svg>
}
