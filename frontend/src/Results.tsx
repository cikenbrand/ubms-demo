import {memo,useMemo,useState} from 'react'
import {LocateFixed} from 'lucide-react'
import {fmt,clock,type Review,type Track} from './api'
import {summarize,units} from './measurements'

type Props={review:Review;at:number;selected:number|null;focus:(t:Track)=>void;seek:(i:number)=>void}
export function Results({review,at,selected,focus,seek}:Props){
 const {result}=review
 const {tracks,frames}=result
 const stats=useMemo(()=>summarize(result),[result])
 const {unit,size}=units(result.options.px_per_mm)
 const [current,filter]=useState(false)
 const currentTracks=current?new Set(frames[at]?.hits.map(h=>h.track)):null
 const visible=currentTracks?tracks.filter(t=>currentTracks.has(t.id)):tracks
 const peak=Math.max(1,...stats.bins.map(b=>b.count))
 const [hover,setHover]=useState<number|null>(null)
 const bin=hover===null?null:stats.bins[hover]
 return <>
  <section className="panel results">
   <header className="panel-title"><h2>Summary</h2><small className="push">{frames.length} frames</small></header>
   <div className="metrics">
    <div><span>Tracks</span><strong>{fmt(tracks.length,0)}</strong></div>
    <div><span>Detections</span><strong>{fmt(stats.count,0)}</strong></div>
    <div><span>Mean diameter</span><strong>{size(stats.mean)} <small>{unit}</small></strong></div>
    <div><span>Mean plume</span><strong>{fmt(stats.coverage??0,2)} <small>%</small></strong></div>
   </div>
   <div className="distribution">
    <div className="row"><b>Diameter distribution</b><small className="push">{unit}</small></div>
    {stats.count?<><div className="bars" onMouseLeave={()=>setHover(null)}>
     {stats.bins.map((b,i)=><div key={i} onMouseEnter={()=>setHover(i)}><i style={{height:b.count/peak*100+'%'}}/></div>)}
    </div>
    {bin?<div className="axis">{size(bin.start)} â€“ {size(bin.end)} {unit}<span>{bin.count} detections</span></div>:
    <div className="axis"><span>{size(stats.min)}</span><span>Median {size(stats.median)}</span><span>{size(stats.max)}</span></div>}</>:<p>No retained individual bubbles</p>}
   </div>
   <div className="trackTitle row"><h3>Tracks</h3><label className="push"><input type="checkbox" checked={current} onChange={e=>filter(e.target.checked)}/>In frame only</label></div>
   <TrackList filtered={current} tracks={visible} frames={frames} selected={selected} focus={focus} scale={result.options.px_per_mm}/>
  </section>
  <section className="panel chart">
   <div className="panel-title"><h3>Detections per frame</h3><small className="push">{frames[at]?.hits.length} in view</small></div>
   <div className="graph" title="Seek to frame" onClick={e=>{const r=e.currentTarget.getBoundingClientRect();seek(Math.round((e.clientX-r.left)/r.width*(frames.length-1)))}}>
    <svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true">
     <path d={useMemo(()=>{
      const max=frames.reduce((peak,f)=>Math.max(peak,f.hits.length),1)
      return 'M0 100L'+frames.map((f,i)=>[i*1000/Math.max(1,frames.length-1),98-f.hits.length*94/max].join(' ')).join('L')+'L1000 100'
     },[frames])} stroke="var(--accent)" strokeWidth="1.35" vectorEffect="non-scaling-stroke" fill="var(--soft)" fillOpacity=".72"/>
     <line x1={at*1000/Math.max(1,frames.length-1)} x2={at*1000/Math.max(1,frames.length-1)} y1={0} y2={100} stroke="var(--ink)" strokeWidth="2" vectorEffect="non-scaling-stroke"/>
    </svg>
    <div className="axis"><span>00:00</span><span>{clock(frames[frames.length-1].time)}</span></div>
   </div>
  </section>
 </>
}

// The full track list is static during playback, even as the cursor moves.
const TrackList=memo(function TrackList({tracks,frames,selected,focus,scale,filtered}:{
 tracks:Track[];frames:Review['result']['frames'];selected:number|null;focus:Props['focus'];scale:number|null;filtered:boolean
}){
 const {size,unit}=units(scale)
 return (
   <div className="track-list">
    <div className="track-head"><span>ID</span><span>First seen</span><span>Hits</span><span>Median ({unit})</span></div>
    {tracks.map(t=><button className={t.id===selected?'chosen':''} key={t.id} onClick={()=>focus(t)} title={'Locate #'+t.id}>
     <span>#{t.id}</span><span>{clock(frames[t.first].time)}</span><span>{t.count}</span><span>{size(t.median)} <LocateFixed/></span></button>)}
    {!tracks.length&&<p>No tracks {filtered?'in this frame':'in this video'}</p>}
   </div>
 )
})
