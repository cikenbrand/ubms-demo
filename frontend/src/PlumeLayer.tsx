import {useEffect,useId,useState,useRef} from 'react'
import type {Result} from './api'
type Paint={outline:boolean;fill:number;color:string}

// Each stored ZIP entry is a complete PNG. Decode a small window of masks
// from the private in-memory archive while the review is open.
const chunkSize=24
type WindowChunk={urls:string[];failed?:boolean}

function pngSource(png:Blob){
 return new Promise<string>((resolve,reject)=>{
  const reader=new FileReader()
  reader.onload=()=>resolve(String(reader.result))
  reader.onerror=()=>reject(reader.error)
  reader.readAsDataURL(png)
 })
}

export function PlumeLayer({archive,frames,at,paint}:{
 archive:Blob;frames:Result['frames'];at:number;paint:Paint
}){
 const edge=useId()
 const [cache,setCache]=useState<Map<number,WindowChunk>>(new Map())
 const advance=useRef<((id:number)=>void)|undefined>(undefined)
 const block=Math.floor(at/chunkSize)
 useEffect(()=>{
  const chunk=Math.floor(at/chunkSize)
  const pending=new Map<number,AbortController>()
  const ready=new Map<number,WindowChunk>()
  let disposed=false
  function remove(id:number){
   pending.get(id)?.abort()
   pending.delete(id)
   ready.delete(id)
  }
  async function load(id:number){
   const part=frames.slice(id*chunkSize,(id+1)*chunkSize)
   if(!part.length||pending.has(id)||ready.has(id))return
   const cancel=new AbortController()
   pending.set(id,cancel)
   try{
    const first=part[0].plume!,last=part[part.length-1].plume!
    const end=last.offset+last.length
    const bytes=archive.slice(first.offset,end)
    if(bytes.size!==end-first.offset)throw Error('Incomplete mask range')
    if(disposed||cancel.signal.aborted)return
    const urls=await Promise.all(part.map(frame=>{
     const p=frame.plume!
     const start=p.offset-first.offset
     return pngSource(bytes.slice(start,start+p.length,'image/png'))
    }))
    if(disposed||cancel.signal.aborted)return
    ready.set(id,{urls})
   }catch{
    if(disposed||cancel.signal.aborted)return
    ready.set(id,{urls:[],failed:true})
   }
   pending.delete(id)
   setCache(new Map(ready))
  }
  function move(id:number){
   for(const k of [...pending.keys(),...ready.keys()]){
    if(k<id-1||k>id+1)remove(k)
   }
   setCache(new Map(ready))
   void load(id)
   if((id+1)*chunkSize<frames.length)void load(id+1)
  }
  move(chunk)
  advance.current=move
  return ()=>{
   disposed=true
   for(const k of [...pending.keys(),...ready.keys()])remove(k)
   advance.current=undefined
  }
 },[archive,frames])
 useEffect(()=>{advance.current?.(block)},[block])
 const part=cache.get(block)
 const url=part?.urls[at%chunkSize]
 if(part?.failed)return <span className="plume-error" role="alert">Plume mask unavailable</span>
 if(!url||!frames[at].plume?.pixels)return null
 // Draw the rim inside the mask. Expanding it would merge small nearby specks.
 return <div className="plume-layer" aria-hidden="true" style={{filter:paint.outline?'url(#'+edge+')':undefined}}>
  {paint.outline&&<svg><defs>
   <filter id={edge} x="0" y="0" width="100%" height="100%" colorInterpolationFilters="sRGB">
    <feMorphology in="SourceGraphic" operator="erode" radius="1" result="inner"/>
    <feComposite in="SourceGraphic" in2="inner" operator="arithmetic" k2="1" k3={paint.fill-1}/>
   </filter>
  </defs></svg>}
  <div className="plume-mask" data-sample={at}
    style={{maskImage:'url("'+url+'")',backgroundColor:paint.color,opacity:paint.outline?1:paint.fill}}/>
 </div>
}
