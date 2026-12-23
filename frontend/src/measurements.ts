import {fmt,type Result} from './api'

export function summarize(result:Result){
 const values:number[]=[]
 let plume=0,coverageFrames=0,sum=0
 for(const f of result.frames){
  if(f.plume){plume+=f.plume.coverage_pct;coverageFrames++}
  for(const hit of f.hits){
   values.push(hit.diameter)
   sum+=hit.diameter
  }
 }
 values.sort((a,b)=>a-b)
 const count=values.length
 const middle=Math.floor(count/2)
 const min=count?values[0]:null,max=count?values[count-1]:null
 const median=count?(values[middle]+values[Math.floor((count-1)/2)])/2:null
 const bins:number[]=Array(count?min===max?1:Math.min(12,Math.ceil(Math.sqrt(count))):0).fill(0)
 const span=((max??0)-(min??0))/(bins.length||1)
 if(min!=null)for(const value of values){
  const bin=span?Math.min(bins.length-1,Math.floor((value-min)/span)):0
  bins[bin]++
 }
 return {count,min,max,mean:count?sum/count:null,median,coverage:coverageFrames?plume/coverageFrames:null,
  bins:bins.map((n,i)=>({count:n,start:(min??0)+span*i,end:(min??0)+span*(i+1)}))}
}

export function units(scale:number|null){
 const unit=scale?'mm':'px'
 const size=(px:number|null)=>px==null?'—':fmt(px/(scale||1),scale?2:1)
 const diameter=(px:number|null)=>px==null?'—':size(px)+' '+unit
 return {unit,size,diameter}
}

