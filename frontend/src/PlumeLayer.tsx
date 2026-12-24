import {useLayoutEffect,useRef,useState} from 'react'
import type {Result} from './api'

type Mask=Result['frames'][number]['plume']
// OpenCV writes opaque 1-bit grayscale PNGs. Insert a PNG tRNS chunk after
// IHDR to make black transparent before decoding. The last 4 bytes are the
// CRC of "tRNS" and the two-byte grayscale sample 0.
const transparentBlack=new Uint8Array([0,0,0,2,116,82,78,83,0,0,0x76,0x93,0xcd,0x38])

async function decode(archive:Blob,p:Mask){
 const bytes=new Uint8Array(await archive.slice(p.offset,p.offset+p.length).arrayBuffer())
 if(bytes.length!==p.length||bytes[24]!==1||bytes[25]!==0)throw Error('Invalid binary mask')
 const png=new Blob([bytes.subarray(0,33),transparentBlack,bytes.subarray(33)],{type:'image/png'})
 if(typeof createImageBitmap==='function')return createImageBitmap(png)
 const image=new Image()
 const url=URL.createObjectURL(png)
 try{
  image.src=url
  await image.decode()
  return image
 }finally{URL.revokeObjectURL(url)}
}

type Decoded=ImageBitmap|HTMLImageElement|null
export function PlumeLayer({archive,frames,at}:{
 archive:Blob;frames:Result['frames'];at:number
}){
 const canvas=useRef<HTMLCanvasElement>(null)
 const cache=useRef(new Map<number,Promise<Decoded>>())
 const [failed,setFailed]=useState(false)
 useLayoutEffect(()=>{
  const entries=cache.current
  return ()=>{
   for(const promise of entries.values())release(promise)
   entries.clear()
  }
 },[archive,frames])
 useLayoutEffect(()=>{
  const target=canvas.current!
  const ctx=target.getContext('2d')
  if(!ctx)return
  let current=true
  const entries=cache.current
  for(const [index,promise] of entries){
   if(index<at||index>at+2){
    entries.delete(index)
    release(promise)
   }
  }
  // Only decode the current mask and two frames ahead, even on long clips.
  for(let i=at;i<=at+2;i++){
   const p=frames[i]?.plume
   if(p?.pixels&&!entries.has(i))entries.set(i,decode(archive,p).catch(()=>null))
  }
  ctx.clearRect(0,0,target.width,target.height)
  delete target.dataset.sample
  const pending=entries.get(at)
  if(!pending){
   setFailed(false)
   target.dataset.sample=String(at)
   return
  }
  void pending.then(image=>{
   if(!current)return
   setFailed(!image)
   if(!image)return
   if(target.width!==image.width)target.width=image.width
   if(target.height!==image.height)target.height=image.height
   ctx.drawImage(image,0,0)
   ctx.globalCompositeOperation='source-in'
   ctx.fillStyle='#ff48a1'
   ctx.fillRect(0,0,target.width,target.height)
   ctx.globalCompositeOperation='source-over'
   target.dataset.sample=String(at)
  })
  return ()=>{current=false}
 },[archive,frames,at])
 return <>
  <canvas ref={canvas} className="plume-mask" aria-hidden="true"/>
  {failed&&<span className="plume-error" role="alert">Plume mask unavailable</span>}
 </>
}

function release(promise:Promise<Decoded>){
 void promise.then(image=>{if(image&&'close' in image)image.close()})
}
