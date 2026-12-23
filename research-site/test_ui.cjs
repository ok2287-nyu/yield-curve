// Lightweight offline regression test of the UI state machine (not a visual browser test).
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
function el(){return {dataset:{}, attrs:{}, children:[], value:'', textContent:'', hidden:false, disabled:false, events:{}, width:512,height:390, append(b){this.children.push(b)}, setAttribute(k,v){this.attrs[k]=v}, addEventListener(k,f){this.events[k]=f}, getContext(){return new Proxy({}, {get:(o,k)=>o[k]??(()=>{}),set:(o,k,v)=>(o[k]=v,true)})}}}
const ids={}; const mode=['concept','forecast','drive'].map(v=>Object.assign(el(),{dataset:{mode:v}}));const action=['brake','coast','go'].map(v=>Object.assign(el(),{dataset:{action:v}}));const context=vm.createContext({ console,document:{getElementById:id=>ids[id]??(ids[id]=el()),createElement:el,querySelectorAll:s=>s==='[data-mode]'?mode:s==='[data-action]'?action:ids.scenarios.children},fetch:async()=>({ok:false}),setInterval:()=>{} });
vm.runInContext(fs.readFileSync(path.join(__dirname,'app.js'),'utf8'),context);
const evaluate=s=>vm.runInContext(s,context);
(async()=>{
 assert.equal(ids.scenarios.children.length,4);
 mode[0].events.click();
 assert.equal(ids['left-metric'].textContent,'Along-route center gap: 14.0 m');
 ids.timeline.value=10; ids.timeline.events.input({target:ids.timeline});
 assert.equal(ids['left-metric'].textContent,'Along-route center gap: 8.0 m');
 assert.equal(ids['right-metric'].textContent,'Along-route center gap: 5.0 m');
 action[1].events.click();ids.timeline.value=10;ids.timeline.events.input({target:ids.timeline});
 assert.equal(ids['left-metric'].textContent,ids['right-metric'].textContent);
 ids.scenarios.children[2].events.click(); assert.equal(ids['left-metric'].textContent,'Relative lead gap: N/A');
 mode[1].events.click();await new Promise(r=>setImmediate(r));assert.equal(ids.play.disabled,true);assert.equal(ids['left-metric'].textContent,'Not computed');assert.match(ids['view-note'].textContent,/unavailable/);
 mode[2].events.click();await new Promise(r=>setImmediate(r));assert.equal(ids['ref-controls'].hidden,false);assert.equal(ids['action-controls'].hidden,true);assert.equal(ids.timeline.max,30);
 mode[0].events.click();assert.equal(ids.play.disabled,false);assert.equal(ids['model-controls'].hidden,true);
 assert.throws(()=>evaluate("validateTrace({},'forecast','following','cnn','go','scripted')"),/metadata mismatch/);
 assert.equal(ids['gain-chart'].children.length,3);assert.equal(ids['crash-chart'].children.length,3);
 console.log('PASS: scenario controls, kinematics, timeline, unavailable run states, trace rejection and charts');
 const offline=path.join(__dirname,'runs','offline.js');
 if(fs.existsSync(offline)&&fs.existsSync(path.join(__dirname,'runs','following','vit','forecast-go.json'))&&fs.existsSync(path.join(__dirname,'runs','following','vit','drive-scripted.json'))){
   context.location={protocol:'file:'};
   context.document.head={append(script){vm.runInContext(fs.readFileSync(offline,'utf8'),context);script.onload()}};
   context.Image=class{constructor(){this.width=this.height=64}set src(value){this.value=value;queueMicrotask(()=>this.onload())}};
   ids.scenarios.children[0].events.click();mode[1].events.click();action[2].events.click();
   await evaluate('loadTrace()');
   assert.equal(ids.play.disabled,false);assert.equal(ids.availability.textContent,'Precomputed model runs');
   const forecast=JSON.parse(fs.readFileSync(path.join(__dirname,'runs','following','vit','forecast-go.json')));assert.ok(ids['view-note'].textContent.includes(`anchor step ${forecast.anchor.step}, v4 step ${forecast.v4.step}`));
   ids.timeline.value=10;ids.timeline.events.input({target:ids.timeline});assert.match(ids['left-metric'].textContent,/Forecast occupancy/);
   mode[2].events.click();await evaluate('loadTrace()');
   const drive=JSON.parse(fs.readFileSync(path.join(__dirname,'runs','following','vit','drive-scripted.json')));for(const [side,recipe] of [['left','anchor'],['right','v4']]){const frames=drive[recipe].frames,last=frames.at(-1),time=((frames.length-1)*.2).toFixed(1);assert.equal(ids[side+'-summary'].textContent,last.collision?`Episode: ${last.collision} collision at ${time} s`:`Episode: no collision through ${time} s`);}
   assert.equal(ids['speed-section'].hidden,false);assert.match(ids['speed-caption'].textContent,/Lines end/);await evaluate('renderResults()');assert.match(ids['result-count'].textContent,/MPC comparisons/);
   console.log('PASS: offline genuine forecast and MPC traces, metadata, scrub, outcomes and speed chart');
 }
})().catch(e=>{console.error(e);process.exitCode=1});
