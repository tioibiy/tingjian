;(function(root){
  'use strict'
  const RATE=24000
  // A directed interval is always in seconds. Only the analysis window has a 10 s ceiling.
  function interval(a,b,duration) {
    if(![a,b,duration].every(Number.isFinite)||a<0||b<=a||b>duration+0.000001)
      throw Error('请把起止位置设在录音内，并让终点晚于起点。')
    return [a,Math.min(duration,b)]
  }
  function analyze(samples,rate,start,end,mode) {
    interval(start,end,samples.length/rate)
    const data=samples.subarray(Math.round(start*rate),Math.round(end*rate))
    if(data.length<0.2*rate||data.length>10*rate) throw Error('请选取 0.2 至 10 秒的声音，再开始分析。')
    if(mode==='bird')return {mode,start,end,candidates:root.TJBirds.search(data,rate)}
    return {mode,start,end,...root.TJPet.predict(data,rate,mode)}
  }
  function change(list,item,index) {
    const rows=list.slice()
    if(index===undefined)rows.push(item)
    else if(item===null)rows.splice(index,1)
    else rows[index]=item
    return rows.sort((a,b)=>a.start-b.start||a.end-b.end)
  }
  function history() {
    let rows=[],past=[],future=[]
    return {
      get rows(){return rows},
      get canUndo(){return !!past.length},
      get canRedo(){return !!future.length},
      update(item,index){
        if(index===undefined&&rows.length>=2000) throw Error('已达到 2000 条标注，请先导出。')
        past.push(rows)
        if(past.length>100)past.shift()
        future=[]; rows=change(rows,item,index)
      },
      undo(){if(past.length){future.push(rows); rows=past.pop()}},
      redo(){if(future.length){past.push(rows); rows=future.pop()}}
    }
  }
  function safeCell(value){
    let s=String(value).replace(/[\r\n\t]+/g,' ')
    if(/^\s*[=+\-@＝＋－＠]/u.test(s))s="'"+s
    return '"'+s.replace(/"/g,'""')+'"'
  }
  function output(kind,rows,metadata) {
    if(kind==='json')return JSON.stringify({schema:'tingjian-notes-v1',...metadata,rows},null,2)
    if(!rows.length)throw Error('请先为选段添加一条观察记录。')
    if(kind==='txt')return rows.map(r=>[r.start.toFixed(6),r.end.toFixed(6),r.label.replace(/[\t\r\n]+/g,' ')].join('\t')).join('\n')+'\n'
    return '\uFEFF起点秒,终点秒,观察记录,分析类型\r\n'+rows.map(r=>[r.start.toFixed(6),r.end.toFixed(6),safeCell(r.label),safeCell(r.analysis?.mode||'')].join(',')).join('\r\n')+'\r\n'
  }
  // Read plain PCM directly to keep the original rate for the five fitted heads.
  function pcm(buffer) {
    const v=new DataView(buffer)
    if(buffer.byteLength<44||v.getUint32(0)!==0x52494646||v.getUint32(8)!==0x57415645)return
    let channels=0,rate=0
    for(let at=12;at+8<=v.byteLength;) {
      const tag=v.getUint32(at),size=v.getUint32(at+4,true)
      at+=8
      if(at+size>v.byteLength)throw Error('WAV 文件长度异常，请重新导出录音。')
      if(tag===0x666d7420&&size>=16){
        if(v.getUint16(at,true)!==1||v.getUint16(at+14,true)!==16)return
        channels=v.getUint16(at+2,true); rate=v.getUint32(at+4,true)
        if(![1,2].includes(channels)||rate<8000||rate>48000)return
      }
      if(tag===0x64617461&&channels){
        const n=Math.floor(size/(2*channels))
        if(n>rate*60)throw Error('请选择一分钟以内的录音。')
        const samples=new Float32Array(n)
        for(let i=0;i<n;i++)for(let j=0;j<channels;j++)
          samples[i]+=v.getInt16(at+2*(i*channels+j),true)/(channels*32768)
        return {samples,rate}
      }
      at+=size+size%2
    }
  }
  async function decode(buffer) {
    if(buffer.byteLength>12*1024*1024)throw Error('请将文件缩小到 12 MB 以内。')
    const wav=pcm(buffer)
    if(wav)return wav
    const Offline=root.OfflineAudioContext||root.webkitOfflineAudioContext
    if(!Offline)throw Error('请使用支持 Web Audio 的浏览器，或选择 16 位 PCM WAV 音频。')
    let audio
    try{audio=await new Offline(1,1,RATE).decodeAudioData(buffer)}
    catch{throw Error('浏览器无法解码这段音频，请试试 WAV 或 MP3。')}
    if(audio.duration>60)throw Error('请选择一分钟以内的录音。')
    const samples=new Float32Array(audio.length)
    for(let c=0;c<audio.numberOfChannels;c++){
      const x=audio.getChannelData(c)
      for(let i=0;i<samples.length;i++)samples[i]+=x[i]/audio.numberOfChannels
    }
    for(let i=0;i<samples.length;i++)samples[i]=Math.min(1,Math.max(-1,samples[i]))
    return {samples,rate:audio.sampleRate}
  }
  root.TJCore={interval,analyze,history,output,pcm,decode}
})(globalThis)
