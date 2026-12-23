export function Dropzone({open}:{open:()=>void}){
 return <section className="panel source">
  <button className="drop" onClick={open} aria-label="Select video" aria-describedby="formats">
   <strong>Drop a video here</strong>
   <span id="formats">MP4, MOV, MKV, AVI or WebM</span>
   <span className="button primary">Select video</span>
  </button>
 </section>
}
