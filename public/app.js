;(function(){
'use strict'
const $=id=>document.getElementById(id)
const el=(tag,txt,cls)=>{const n=document.createElement(tag);if(txt!=null)n.textContent=txt;if(cls)n.className=cls;return n}
const btn=(txt,action,cls)=>{const b=el('button',txt,cls);b.type='button';b.onclick=action;return b}
const core=window.TJCore, examples=window.examples
const modes={cat:'猫',shiba:'柴犬',husky:'哈士奇',bird:'鸟鸣'}
let clip,mode='cat',a=0,b=0,answer=null,notes=core.history(),ticket=0,dirty=false,exampleId=''
let player,source,stream,recorder,elapsed,timer,drag,editing
const sec=n=>n.toFixed(3).replace(/0$/,'')
const message=(s='',error=false)=>{$('status').className=error?'error':'';$('status').textContent=s}
const warn=e=>message(e.message||String(e),true)
function save(name,text,type='application/json'){
  const url=URL.createObjectURL(new Blob([text],{type:type+';charset=utf-8'}))
  const link=el('a');link.href=url;link.download=name;document.body.append(link);link.click();link.remove()
  setTimeout(()=>URL.revokeObjectURL(url),30000)
}
function askChange(){return !(dirty||$('label').value.trim())||confirm('更换录音会清空当前标注。已导出或确认放弃这些记录？')}
function setMode(next){
  mode=next
  document.querySelectorAll('[data-mode]').forEach(n=>n.setAttribute('aria-pressed',String(n.dataset.mode===mode)))
}
function stop(){
  if(source){source.onended=null;source.stop();source.disconnect();source=null}
  $('play').lastElementChild.textContent='播放选段';$('cursor').hidden=true
}
function draw(){
  if(!clip)return
  const c=$('waveCanvas'),w=c.clientWidth,h=c.clientHeight
  if(!w||!h)return
  const d=Math.min(window.devicePixelRatio||1,3)
  c.width=w*d;c.height=h*d
  const g=c.getContext('2d');g.scale(d,d)
  const x1=a/clip.duration*w,x2=b/clip.duration*w
  g.fillStyle='#265548';g.fillRect(x1,0,x2-x1,h)
  g.fillStyle='#416b60'
  for(let j=0;j<=4;j++)g.fillRect(j*w/4,0,1,h)
  g.fillRect(0,h/2,w,1)
  if(!clip.levels||clip.width!==w){
    clip.width=w;clip.levels=[]
    const y=clip.samples
    for(let x=0;x<w;x+=3){
      let peak=0
      for(let i=Math.floor(x*y.length/w);i<Math.min(y.length,Math.ceil((x+3)*y.length/w));i++)peak=Math.max(peak,Math.abs(y[i]))
      clip.levels.push(peak)
    }
    clip.peak=Math.max(...clip.levels,0.00001)
  }
  clip.levels.forEach((p,i)=>{
    const x=i*3,v=Math.max(1,Math.sqrt(p/clip.peak)*h*.45)
    g.fillStyle=x>=x1&&x<=x2?'#d3efa0':'#73958b'
    g.fillRect(x,h/2-v,1.75,v*2)
  })
  for(const x of [Math.min(w-2,x1),Math.max(0,x2-2)]){
    g.fillStyle='#fbb37c';g.fillRect(x,0,2,h);g.fillRect(Math.max(0,Math.min(w-6,x-2)),0,6,14)
  }
}
function select(x,y,run=false){
  if(!clip)return
  stop();[a,b]=core.interval(x,y,clip.duration)
  $('start').value=String(a);$('end').value=String(b)
  $('start').max=$('end').max=String(clip.duration)
  $('difference').textContent='';answer=null;$('scores').replaceChildren();$('interpret').textContent='当前选段 '+sec(a)+' 至 '+sec(b)+' 秒。选择声音类型后开始分析。'
  $('localState').textContent='等待分析'
  draw();message()
  if(run)analyze()
}
function bounds(){
  if(!clip)return false
  try{const x=$('start').valueAsNumber,y=$('end').valueAsNumber
    if(x!==a||y!==b)select(x,y)
    return true
  }catch(e){warn(e);return false}
}
function analyze(){
  if(!bounds())return
  message();$('difference').textContent='';answer=null;$('scores').replaceChildren()
  try{
    answer=core.analyze(clip.samples,clip.rate,a,b,mode)
    const bird=mode==='bird'
    const groups=bird?[{title:'相似鸟鸣 · 前三位',scores:answer.candidates}]:answer.summary
    for(const group of groups){
      const title=el('h3',group.title)
      if(group.low_confidence)title.append(el('span','建议复核'))
      $('scores').append(title)
      group.scores.slice().sort((x,y)=>y.score-x.score).forEach((item,i)=>{
        const row=el('div',null,'score')
        row.append(el(i?'span':'b',item.label),el('span',bird?item.score.toFixed(3):(100*item.score).toFixed(1)+'%','nums'))
        const bar=el('div',null,'bar'+(i?'':' best')),fill=el('i')
        fill.style.width=item.score*100+'%';bar.append(fill);$('scores').append(row)
        if(bird)$('scores').append(el('small',item.species))
      })
    }
    $('localState').textContent=sec(b-a)+' 秒'
    if(exampleId==='0'&&mode==='cat'&&answer.summary[0].label!=='等待食物'){
      $('difference').textContent='模型首选和录音者的描述有出入。请把实际发生的事记到标注里。'
    }
    $('interpret').textContent=bird?'按 34 种鸟的参考声音排序，分数越高表示越相似。库外鸟种也会得到候选。':
      mode==='cat'?'分数比较三种采集场景。根据录音时的实际情况写下观察，更方便日后核对。':'唤醒度表示人听到的激动程度，效价反映听感偏向。单项最高分低于 60% 时建议结合现场情况复核。'
  }catch(e){$('localState').textContent='请调整选段';$('interpret').textContent=e.message}
}
async function load(bytes,title,kind,id=''){
  const mine=++ticket;stop();message('正在读取录音…')
  try{
    const {samples,rate}=await core.decode(await bytes)
    if(ticket!==mine)return
    const duration=samples.length/rate
    if(duration<.2||duration>60)throw Error('请选择 0.2 至 60 秒的录音。')
    clip={samples,rate,duration}
    notes=core.history();dirty=false;resetEdit();render()
    exampleId=id;$('example').value=id
    $('title').textContent=title;$('len').textContent=sec(duration)+' s'
    $('ruler').replaceChildren(...Array.from({length:5},(_,i)=>el('span',(duration*i/4).toFixed(2))))
    const ref=id?examples[Number(id)]:null
    $('comparison').hidden=!ref
    $('refName').textContent=ref?.mode==='cat'?'录音者的描述':'原始标注'
    $('context').textContent=ref?.context||''
    setMode(kind);select(0,Math.min(10,duration),!!id)
    if(!id)message('已载入录音。请确认动物类型，再分析选段。')
    if(duration>10)message('已选前 10 秒。在波形上拖动可以换一段。')
  }catch(e){if(ticket===mine){$('example').value=exampleId;warn(e)}}
}
function pick(id){
  const item=examples[Number(id)]
  if(!item)return
  load(Uint8Array.from(atob(item.bytes),ch=>ch.charCodeAt(0)).buffer,item.title,item.mode,id)
}
$('example').append(new Option('自己的录音','',false,false));$('example').options[0].disabled=true
examples.forEach((item,i)=>{
  $('example').append(new Option(item.title.startsWith(modes[item.mode])?item.title:modes[item.mode]+' · '+item.title,String(i)))
  const row=el('p'),link=el('a',item.title),lic=el('a',item.license)
  link.href=item.origin;lic.href=item.terms
  for(const a of [link,lic]){a.target='_blank';a.rel='noopener noreferrer'}
  row.append(link,' · '+item.author+' · ',lic,'。'+item.edits);$('sources').append(row)
})
$('example').onchange=e=>{if(askChange())pick(e.target.value);else e.target.value=exampleId}
$('load').onclick=()=>{if(askChange())$('input').click()}
$('input').onchange=e=>{
  const f=e.target.files[0];e.target.value=''
  if(!f)return
  if(f.size>12*1024*1024)return warn(Error('请选择 12 MB 以内的音频。'))
  load(f.arrayBuffer(),f.name,mode)
}
$('start').onchange=$('end').onchange=bounds
$('all').onclick=()=>clip&&select(0,clip.duration)
$('analyze').onclick=analyze
document.querySelectorAll('[data-mode]').forEach(n=>n.onclick=()=>{
  if(!bounds())return
  setMode(n.dataset.mode);analyze()
})
const wave=$('wave')
function position(e){
  const r=wave.getBoundingClientRect()
  return Math.min(clip.duration,Math.max(0,Math.round((e.clientX-r.left)/r.width*clip.duration*1000)/1000))
}
wave.onpointerdown=e=>{
  if(!clip||e.button!==0||drag)return
  drag={id:e.pointerId,from:position(e),a,b};wave.setPointerCapture(e.pointerId)
}
wave.onpointermove=e=>{
  if(drag?.id!==e.pointerId)return
  const x=position(e)
  if(x!==drag.from)select(Math.min(drag.from,x),Math.max(drag.from,x))
}
wave.onpointerup=e=>{
  if(drag?.id!==e.pointerId)return
  const x=position(e),init=drag;drag=null
  if(Math.abs(init.from-x)<.02)return select(init.a,init.b,true)
  select(Math.min(x,init.from),Math.max(x,init.from),true)
}
wave.onpointercancel=e=>{if(drag?.id===e.pointerId){const old=drag;drag=null;select(old.a,old.b)}}
window.addEventListener('resize',draw)
$('play').onclick=async()=>{
  if(source)return stop()
  if(!bounds())return
  try{
    if(!player)player=new (window.AudioContext||window.webkitAudioContext)()
    await player.resume()
    if(source)return
    const buffer=player.createBuffer(1,clip.samples.length,clip.rate)
    buffer.copyToChannel(clip.samples,0)
    const current=source=player.createBufferSource()
    current.buffer=buffer;current.connect(player.destination)
    current.onended=()=>{if(current===source)stop()}
    const t=player.currentTime
    current.start(t,a,b-a)
    $('play').lastElementChild.textContent='停止播放';$('cursor').hidden=false
    const tick=()=>{
      if(source!==current)return
      $('cursor').style.left=Math.min(b,a+player.currentTime-t)/clip.duration*100+'%'
      requestAnimationFrame(tick)
    }
    tick()
  }catch(e){stop();warn(Error('这台设备的浏览器无法播放选段，请在系统浏览器中打开。'))}
}
function release(){
  clearInterval(timer)
  if(stream)stream.getTracks().forEach(t=>t.stop())
  stream=null;recorder=null
  $('recordText').textContent='开始录音';$('record').classList.remove('on')
  for(const id of ['record','example','load','play','add'])$(id).disabled=false
}
$('record').onclick=async()=>{
  if(recorder?.state==='recording'){recorder.stop();return}
  if(!navigator.mediaDevices?.getUserMedia||!window.MediaRecorder)return warn(Error('请通过 HTTPS 在系统浏览器中打开以启用麦克风，或直接导入音频。'))
  if(!askChange())return
  stop();message('请允许浏览器使用麦克风。')
  for(const id of ['record','example','load','play','add'])$(id).disabled=true
  try{
    stream=await navigator.mediaDevices.getUserMedia({audio:true})
    const chunks=[],r=recorder=new MediaRecorder(stream)
    r.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)}
    r.onerror=()=>{r.onstop=null;release();warn(Error('录音中断，请重试或导入文件。'))}
    r.onstop=()=>{
      release()
      if(chunks.length)load(new Blob(chunks,{type:r.mimeType}).arrayBuffer(),'我的录音',mode)
      else warn(Error('未收到声音，请检查麦克风。'))
    }
    r.start();elapsed=performance.now();$('record').disabled=false;$('record').classList.add('on')
    $('recordText').textContent='停止 · 0 s';message('正在录音，30 秒时自动结束。')
    timer=setInterval(()=>{
      const n=Math.floor((performance.now()-elapsed)/1000)
      $('recordText').textContent='停止 · '+n+' s'
      if(n>=30&&r.state==='recording')r.stop()
    },250)
  }catch{release();warn(Error('麦克风暂时无法使用，请在浏览器中检查权限或导入音频。'))}
}
window.addEventListener('beforeunload',e=>{if(dirty||$('label').value.trim()){e.preventDefault();e.returnValue=''}})
window.addEventListener('pagehide',()=>{ticket++;stop();if(recorder){recorder.onstop=null;release()}})
$('useSource').onclick=()=>{
  if($('label').value.trim()&&!confirm('要将输入框中的文字替换为原始记录吗？'))return
  $('label').value=$('context').textContent
  $('label').focus()
}
function resetEdit(){
  $('label').value='';editing=undefined;$('add').textContent='添加标注';$('cancel')?.remove()
}
function render(){
  const rows=notes.rows
  $('count').textContent=rows.length;$('undo').disabled=!notes.canUndo;$('redo').disabled=!notes.canRedo
  $('lanes').replaceChildren();$('rows').replaceChildren()
  const lanes=window.TJTracks.assignTracks(rows)
  $('lanes').style.height=rows.length?Math.min(140,28*(Math.max(...lanes)+1))+'px':'0'
  rows.forEach((r,i)=>{
    const jump=()=>{if(r.analysis)setMode(r.analysis.mode);select(r.start,r.end,true)}
    const seg=btn(r.label,jump)
    seg.title=r.label;seg.style.left=r.start/clip.duration*100+'%';seg.style.width=(r.end-r.start)/clip.duration*100+'%';seg.style.top=lanes[i]*28+'px'
    $('lanes').append(seg)
    const row=el('div',null,'row'),go=btn('',jump,'jump')
    go.append(el('span',sec(r.start)+'–'+sec(r.end)+' s','nums'),el('span',r.label))
    row.append(go,btn('编辑',()=>{
      jump();resetEdit();editing=i;$('label').value=r.label;$('add').textContent='保存修改'
      const cancel=btn('取消',resetEdit,'link');cancel.id='cancel';$('mark').append(cancel);$('label').focus()
    },'link'),btn('删除',()=>{notes.update(null,i);dirty=true;resetEdit();render()},'link remove'))
    $('rows').append(row)
  })
}
$('mark').onsubmit=e=>{
  e.preventDefault()
  if(!bounds())return
  const label=$('label').value.trim()
  if(!label)return warn(Error('请写下观察内容。'))
  try{
    notes.update({start:a,end:b,label,analysis:answer},editing)
    dirty=true;resetEdit();render();message()
  }catch(e){warn(e)}
}
for(const op of ['undo','redo'])$(op).onclick=()=>{notes[op]();dirty=true;resetEdit();render()}
$('download').onclick=()=>{
  if(!bounds())return
  try{
    if($('label').value.trim())throw Error('请先保存输入框中的标注，再导出。')
    const kind=$('format').value
    const text=core.output(kind,notes.rows,{duration:clip.duration,rate:clip.rate,start:a,end:b,analysis:answer,
      source:exampleId?examples[Number(exampleId)].origin:'local'})
    save('tingjian-notes.'+kind,text,{json:'application/json',csv:'text/csv',txt:'text/plain'}[kind])
    dirty=false;message('已请求下载，请在浏览器的下载记录中查看。')
  }catch(e){warn(e)}
}
$('methods').onclick=()=>$('about').showModal()
$('feedback').onclick=()=>$('survey').showModal()
document.querySelectorAll('.close').forEach(n=>n.onclick=()=>n.closest('dialog').close())
let lastFeedback
$('surveyForm').onsubmit=e=>{
  e.preventDefault()
  const fd=new FormData(e.target),comment=fd.get('comment').trim()
  if(!comment.replace(/\u200d/g,'').trim()||/[\p{Cc}\p{Cf}\p{Cs}]/u.test(comment.replace(/[\r\n\t\u200d]/g,''))){
    $('receipt').textContent='请写下具体意见，粘贴的内容请去掉隐藏字符。';return
  }
  const payload={role:fd.get('role'),task:fd.get('task'),outcome:fd.get('outcome'),comment,consent:fd.has('consent')}
  const key=JSON.stringify(payload)
  if(key!==lastFeedback?.key){
    const id=crypto.randomUUID?crypto.randomUUID():'10000000-1000-4000-8000-100000000000'.replace(/[018]/g,c=>(+c^crypto.getRandomValues(new Uint8Array(1))[0]&15>>+c/4).toString(16))
    lastFeedback={key,data:{schema:'tingjian-feedback-v1',id,version:'2026.12.17',createdAt:new Date().toISOString(),...payload}}
  }
  save('tingjian-feedback-'+lastFeedback.data.id+'.json',JSON.stringify(lastFeedback.data,null,2))
  $('receipt').textContent='请把下载的 JSON 文件私下发给小组。再次下载相同意见会沿用本次编号。'
}
pick('1')
})()
