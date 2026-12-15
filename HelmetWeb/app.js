const $=id=>document.getElementById(id)
const models=[
 ['m0-512',12179121,61.75,86.78],['m3-512',5238661,60.31,84.52],['m5-512',2575750,59.61,82.16],
 ['m0-416',12142577,60.68,83.81],['m3-416',5202117,59.40,83.13],['m5-416',2540946,58.64,80.52]]
const canvas=$('view'),ctx=canvas.getContext('2d'),buf=document.createElement('canvas'),g=buf.getContext('2d',{willReadFrequently:true})
let media,video=false,url,stopped=false,results={},ready=false
const now=()=>performance.now(),statusText=t=>$('msg').textContent=t
for(const [id] of models) $('model').add(new Option(id.toUpperCase()+' · '+({m0:'YOLOv8n',m3:'Slim',m5:'P34Lite'})[id.slice(0,2)],id))
function render(){
 $('rows').innerHTML=models.map(([id,b,a,r])=>'<tr class="'+(id===$('model').value?'active':'')+'">'+[id.toUpperCase(),(b/1048576).toFixed(2),a.toFixed(2)+'%',r.toFixed(2)+'%',...(results[id]||Array(7).fill("—"))].map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')
 $('raw').disabled=$('save').disabled=!Object.keys(results).length
}
function reset(){records=[];$("progress").value=0;results={};render()}
function busy(flag){
 for(const id of ['pick','sample','conf','model','bench','run']) $(id).disabled=flag
 $('stop').disabled=!flag
}
function draw(boxes=[]){
 ctx.drawImage(media,0,0,canvas.width,canvas.height)
 const f=Math.max(12,canvas.width/42)
 ctx.font='bold '+f+'px sans-serif'
 for(const {x,y,w,h,c,s} of boxes){
  const label=(c?'Head ':'Helmet ')+Math.round(s*100)+'%'
  ctx.strokeStyle=ctx.fillStyle=c?'#ff9865':'#50edbb'
  ctx.lineWidth=f/7;ctx.strokeRect(x,y,w,h)
  const top=Math.max(0,y-f*1.4)
  ctx.fillRect(x,top,ctx.measureText(label).width+8,f*1.4)
  ctx.fillStyle='#10241f';ctx.fillText(label,x+4,top+f)
 }
 $('count').textContent=boxes.length+' phát hiện'
}
function openMedia(file){
 ready=false;reset()
 if(url) URL.revokeObjectURL(url)
 video=!!file?.type.startsWith('video')
 media=document.createElement(video?'video':'img')
 media.muted=true;media.playsInline=true
 media[video?'onloadeddata':'onload']=()=>{
  canvas.width=media.videoWidth||media.naturalWidth
  canvas.height=media.videoHeight||media.naturalHeight
  draw();ready=true;$('count').textContent='Sẵn sàng';statusText(file?.name||'Ảnh mẫu Kaggle')
 }
 media.onerror=()=>statusText('Không đọc được tệp. Hãy thử PNG, JPEG hoặc MP4 H.264.')
 media.src=file?(url=URL.createObjectURL(file)):'sample.png'
}
function decode(data,n,threshold,scaleX,scaleY,left,top){
 const candidates=[],kept=[]
 for(let i=0;i<n;i++){
  const c=Number(data[5*n+i]>data[4*n+i]),s=data[(4+c)*n+i]
  if(s<threshold) continue
  const w=data[2*n+i]/scaleX,h=data[3*n+i]/scaleY
  candidates.push({x:(data[i]-left)/scaleX-w/2,y:(data[i+n]-top)/scaleY-h/2,w,h,c,s})
 }
 for(const a of candidates.sort((a,b)=>b.s-a.s)){
  if(!kept.some(b=>{
   if(a.c!==b.c)return false
   const area=Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x))*Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y))
   return area/(a.w*a.h+b.w*b.h-area)>.45
  }))kept.push(a)
  if(kept.length===300)break
 }
 return kept
}
async function infer(session,size){
 const start=now(),scale=size/Math.max(canvas.width,canvas.height)
 const w=Math.round(canvas.width*scale),h=Math.round(canvas.height*scale)
 const l=(size-w)>>1,t=(size-h)>>1
 g.fillStyle='#727272';g.fillRect(0,0,size,size);g.drawImage(media,l,t,w,h)
 const rgba=g.getImageData(0,0,size,size).data,k=size*size,x=new Float32Array(k*3)
 for(let i=0;i<k;i++){
  x[i]=rgba[4*i]/255;x[i+k]=rgba[4*i+1]/255;x[i+2*k]=rgba[4*i+2]/255
 }
 const tensor=new ort.Tensor('float32',x,[1,3,size,size])
 const before=now()
 const output=(await session.run({[session.inputNames[0]]:tensor}))[session.outputNames[0]]
 const after=now()
 const boxes=decode(output.data,output.dims[2],+$('conf').value,w/canvas.width,h/canvas.height,l,t)
 return {boxes,net:after-before,total:now()-start}
}
async function seek(t){
 if(Math.abs(media.currentTime-t)<.00001)return
 await new Promise((resolve,reject)=>{
  const timeout=setTimeout(()=>reject(Error('Video không tua được')),10000)
  media.onseeked=()=>{clearTimeout(timeout);resolve()}
  media.currentTime=t
 })
}
const rounds=5, warmup=20, framesPerRun=100
let records=[], startedAt=''
function schedule(){
 const jobs=[]
 // Rotate by five positions so every model gets five distinct slots.
 for(let round=0;round<rounds;round++){
  for(let slot=0;slot<models.length;slot++){
   const id=models[(slot+5*round)%models.length][0]
   jobs.push({id,round:round+1,slot:slot+1})
  }
 }
 return jobs
}
function stats(values){
 const a=[...values].sort((a,b)=>a-b)
 const n=a.length,mean=a.reduce((s,v)=>s+v,0)/n
 const median=(a[Math.floor((n-1)/2)]+a[Math.floor(n/2)])/2
 const sd=Math.sqrt(a.reduce((s,v)=>s+(v-mean)**2,0)/(n-1))
 return [mean,median,a[Math.ceil(.95*n)-1],sd]
}
function metrics(rows){
 const total=stats(rows.map(r=>r.total))
 return [...stats(rows.map(r=>r.net)),...total,1000/total[0]]
}
function update(id){
 const rows=records.filter(r=>r.id===id)
 const v=metrics(rows)
 results[id]=[rows.length/framesPerRun+'/5',... [v[1],...v.slice(4)].map(x=>x.toFixed(2))]
 render()
}
async function measure(session,size,job){
 const batch=[]
 for(let i=-warmup;i<framesPerRun;i++){
  if(stopped)return
  if(document.hidden)throw Error('Trang bị ẩn. Đã dừng để tránh sai lệch.')
  const position=i<0?i+warmup:i
  const time=video?media.duration*(position+.5)/(i<0?warmup:framesPerRun):null
  if(video)await seek(time)
  const result=await infer(session,size)
  if(i>=0)batch.push({...job,frame:i+1,time,net:result.net,total:result.total,boxes:result.boxes.length})
  if(i%5===0||i===99){
   draw(result.boxes)
   statusText('Vòng '+job.round+'/5 · '+job.id.toUpperCase()+' · '+(i<0?'Khởi động '+(position+1)+'/20':'Đo '+(i+1)+'/100'))
   $('progress').value=records.length+batch.length
  }
  await new Promise(resolve=>setTimeout(resolve,0))
 }
 if(stopped)return
 records.push(...batch)
 update(job.id)
}
function download(detail){
 const meta=['confidence','backend','source_type','started_utc','browser','warmup','completed_blocks','expected_blocks']
 const info=[$('conf').value,backend,video?'video':'image',startedAt,navigator.userAgent,warmup,records.length/100,30]
 const rows=[]
 if(detail){
  rows.push(['model','round','order','frame','target_sec','onnx_ms','total_ms','detections',...meta])
  for(const r of records)rows.push([r.id,r.round,r.slot,r.frame,r.time,r.net,r.total,r.boxes,...info])
 }else{
  const fields=['mean','median','p95','sd']
  rows.push(['model','bytes','val_map_pct','val_head_recall_pct','round','order','frames',...['onnx','total'].flatMap(k=>fields.map(v=>k+'_'+v+'_ms')),'fps',...meta])
  for(const model of models){
   const group=records.filter(r=>r.id===model[0])
   if(!group.length)continue
   rows.push([...model,'all','',group.length,...metrics(group),...info])
   for(let i=1;i<=rounds;i++){
    const part=group.filter(r=>r.round===i)
    if(part.length)rows.push([...model,i,part[0].slot,part.length,...metrics(part),...info])
   }
  }
 }
 const csv=rows.map(row=>row.map(v=>'"'+String(v??'').replaceAll('"','""')+'"').join(',')).join('\r\n')
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}))
 a.download='helmet-'+(detail?'frames':'summary')+'-'+startedAt.replace(/[:.]/g,'-')+'.csv'
 a.click()
 setTimeout(()=>URL.revokeObjectURL(a.href),3000)
}


async function run(all){
 if(!ready)return
 if(!window.ort)return statusText('Chưa tải được ONNX Runtime. Kiểm tra Internet và tải lại trang.')
 busy(true);stopped=false
 if(all){reset();startedAt=new Date().toISOString()}
 try{
  for(const job of all?schedule():[{id:$('model').value}]){ const id=job.id
   if(stopped)break
   $('model').value=id;render();statusText('Đang tải '+id)
   const size=Number(id.slice(-3))
   buf.width=buf.height=size
   const session=await ort.InferenceSession.create('./'+id+'.onnx',{executionProviders:['wasm']})
   try{
    if(all){
     await measure(session,size,job)
    }else{
     if(video){await seek(0);await media.play()}
     let frames=0,start=now()
     while(!stopped){
      const result=await infer(session,size)
      draw(result.boxes);frames++
      statusText(id+' · '+result.total.toFixed(1)+' ms'+(video?' · '+(frames*1000/(now()-start)).toFixed(1)+' FPS hiển thị':''))
      if(!video||media.ended)break
      await new Promise(requestAnimationFrame)
     }
    }
   }finally{if(video)media.pause();await session.release()}
  }
  if(stopped||all)statusText(stopped?'Đã dừng':'Đã đo đủ 6 cấu hình.')
 }catch(e){statusText(String(e))}finally{if(all)$('progress').value=records.length;busy(false)}
}
$('run').onclick=()=>run(false)
$('bench').onclick=()=>run(true)
$('stop').onclick=()=>stopped=true
$('conf').oninput=()=>{$('value').textContent=$('conf').value;reset()}
$('model').onchange=render
$('sample').onclick=()=>openMedia()
$('pick').onchange=e=>{if(e.target.files.length)openMedia(e.target.files[0])}
$('save').onclick=()=>download(false)
$('raw').onclick=()=>download(true)
openMedia()
