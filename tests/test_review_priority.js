// Synthetic recordings and in-memory controls. Never persist test ratings.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const html = fs.readFileSync(path.join(__dirname,"../tools/review_priority.html"),"utf8");
const fake = [0,1,2,3].map(i=>({
  audio_id:"fake"+i, sha256:"hash"+i, source_id:i, audio_relpath:"audio/fake"+i+".wav",
  duration_seconds:4, start_seconds:.32,end_seconds:3.52,split:"train",
  label:i===0?"cat":"dog",first_batch:i<2,group_rank:i||1,author:"fixture"
}));
const elements = {};
for(const [,id] of html.matchAll(/id="(\w+)"/g)){
  elements[id]={get value(){return this.v??""},set value(x){this.v=String(x)},
                options:[],add(o){this.options.push(o)},pause(){this.paused=true},
                play(){this.paused=false;this.onplay();return Promise.resolve()}};
}
let result, saved, tick;
const context = {
  document:{getElementById:id=>elements[id], createElement:()=>({click(){}})},
  localStorage:{getItem:()=>null,setItem:(_,data)=>{saved=JSON.parse(data)}},
  Blob, URL:{createObjectURL(blob){result=blob;return "offline"},revokeObjectURL(){}},
  requestAnimationFrame:cb=>{tick=cb},cancelAnimationFrame(){},setTimeout(){},
  Option:function(text,value){this.textContent=text;this.value=value}
};
const script = html.split("<script>")[1].split("</script>")[0].replace("__QUEUE_DATA__",JSON.stringify(fake));
vm.runInNewContext(script,context);
const click=id=>elements[id].onclick();
click("accept");click("export");
assert.equal(result,undefined);
assert.equal(elements.naturalness.value,"");
assert.equal(elements.observed_animal.value,"");
click("clip");
assert.equal(elements.audio.currentTime,.32);
elements.audio.currentTime=3.53; tick();
assert.equal(elements.audio.paused,true);
for(const [name,value] of Object.entries({observed_animal:"cat",call_type:"test",naturalness:"5",
    speech_contamination:"0",music_contamination:"0",reviewer:"unit",caption:"fixture description"})){
  elements[name].value=value;elements[name].oninput();
}
click("accept");
assert.equal(saved.fake0.decision,"accept");
assert.equal(elements.audio.src,"audio/fake1.wav");
click("reject");
assert.equal(elements.audio.src,"audio/fake2.wav");
elements.call_type.value="draft";elements.call_type.oninput();
click("export");
result.text().then(data=>process.stdout.write(data));
