// Execute in a fresh local build. Downloads are intercepted in memory, never written.
;(async function(){
  const $=id=>document.getElementById(id)
  const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms))
  const checks=[]
  const ok=(condition,key)=>{if(!condition)throw Error(key);checks.push(key)}
  async function until(test){
    for(let i=0;i<100;i++){if(test())return;await wait(30)}
    throw Error('time out: '+test.toString())
  }
  const link=HTMLAnchorElement.prototype.click,objectURL=URL.createObjectURL,files=[]
  try{
    HTMLAnchorElement.prototype.click=function(){}
    URL.createObjectURL=function(blob){files.push(blob);return objectURL.call(URL,blob)}
    const change=(id,value)=>{$(id).value=value;$(id).dispatchEvent(new Event('change'))}
    await until(()=>$('scores').textContent.includes('沼泽山雀'))
    ok(document.documentElement.scrollWidth<=innerWidth,'page width')
    for(const i of [0,2,3,4,5,6,7,1]){
      const item=examples[i]
      change('example',String(i))
      await until(()=>$('title').textContent===item.title)
      ok($('scores').querySelectorAll('.score').length===(['cat','bird'].includes(item.mode)?3:6),'example '+i)
      if(i===0)ok($('difference').textContent.includes('出入')||$('scores').querySelector('b').textContent==='等待食物','compare observation')
    }
    const bytes=Uint8Array.from(atob(examples[1].bytes),c=>c.charCodeAt(0))
    const dt=new DataTransfer()
    dt.items.add(new File([bytes],'test-注入<>.wav',{type:'audio/wav'}));$('input').files=dt.files
    $('input').dispatchEvent(new Event('change'))
    await until(()=>$('title').textContent==='test-注入<>.wav')
    $('analyze').click()
    ok($('scores').querySelector('b').textContent==='沼泽山雀'&&$('comparison').hidden,'local wav decoded')
    change('end','2')
    ok($('status').className==='error','invalid interval')
    $('all').click();$('analyze').click()
    const mark=label=>{$('label').value=label;$('mark').requestSubmit()}
    mark('=1+1');change('start','0.1');change('end','0.9');$('analyze').click()
    mark('第二声<em>ok</em>')
    ok($('rows').querySelectorAll('.row').length===2&&!$('rows').querySelector('em'),'text-safe')
    ok($('lanes').children[1].style.top==='28px','overlap')
    $('undo').click();ok($('count').textContent==='1','undo')
    $('redo').click();ok($('count').textContent==='2','redo')
    $('rows').children[1].querySelector('.link').click();mark('第二声')
    ok($('rows').textContent.includes('第二声')&&!$('rows').textContent.includes('em>'),'edit')
    for(const format of ['json','txt','csv']){change('format',format);$('download').click()}
    const [notes,txt,csv]=await Promise.all(files.map(f=>f.text()))
    ok(JSON.parse(notes).rows[1].analysis.candidates[0].species==='Poecile palustris'&&!notes.includes('test-注入'),'analysis & privacy')
    ok(txt.includes('0.100000\t0.900000\t第二声'),'audacity')
    ok(csv.includes('"\u0027=1+1"'),'csv spreadsheet safety')
    $('rows').querySelector('.remove').click();ok($('count').textContent==='1','delete')
    $('feedback').click()
    const form=$('surveyForm'),xs=form.elements
    xs.role.value='study';xs.task.value='label';xs.outcome.value='difficult';xs.comment.value='页面自动测试，勿计入试用。'
    form.requestSubmit();ok(files.length===3,'consent')
    xs.consent.checked=true;form.requestSubmit();form.requestSubmit()
    const feedback=JSON.parse(await files[3].text())
    ok(feedback.id===JSON.parse(await files[4].text()).id&&feedback.consent===true&&!feedback.rows,'feedback receipt')
    $('survey').close()
    ok(!performance.getEntriesByType('resource').some(x=>/^https?:/.test(x.name)),'no external requests')
    ok(document.documentElement.scrollWidth<=innerWidth,'edited width')
    window.testReport={passed:checks.length,checks,feedback}
  }catch(e){window.testReport={error:String(e),stack:e.stack,checks}}
  finally{HTMLAnchorElement.prototype.click=link;URL.createObjectURL=objectURL}
})()
