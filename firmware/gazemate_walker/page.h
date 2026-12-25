// The robot's phone page (served at http://gazemate.local or http://192.168.4.1 on the hotspot). Five tabs:
// Drive (buttons, voice, tasks), Setup (self-test checklist, Wi-Fi, calibration wizard, firmware update),
// Brain (upload or install from the online catalogue), Camera (preview, learn colours), Record (runs, twin test).
#pragma once
const char PAGE[] PROGMEM = R"HTML(<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>GazeMate</title><style>
:root{--bg:#0b1a2b;--card:#12263d;--ink:#d6ecff;--dim:#8fb0cf;--acc:#4fc3f7;--ok:#4caf7d;--bad:#e5735c}
*{box-sizing:border-box}body{margin:0;font:16px system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:12px 16px;display:flex;justify-content:space-between;align-items:center}h1{margin:0;font-size:20px;letter-spacing:.08em}
nav{display:flex;overflow-x:auto;border-bottom:1px solid #24405f}nav button{flex:1;background:none;border:0;color:var(--dim);padding:12px 10px;font:600 15px system-ui}
nav button.on{color:var(--acc);border-bottom:3px solid var(--acc)}section{display:none;padding:12px 16px}section.on{display:block}
.card{background:var(--card);border-radius:12px;padding:12px;margin:10px 0}h2{font-size:15px;margin:0 0 8px;color:var(--acc);letter-spacing:.05em}
button.b{font:600 16px system-ui;padding:14px 16px;margin:4px 4px 4px 0;border-radius:10px;border:1px solid #3d6a94;background:#17365a;color:#fff;min-width:64px}
button.b:focus-visible{outline:3px solid #ffb347}button.go{background:#1f6b45;border-color:#2f9a64}button.stop{background:#7a2b22;border-color:#b5482f}
.row{display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px dashed #24405f;gap:8px}.mono{font:13px ui-monospace,monospace}
.ok{color:var(--ok)}.bad{color:var(--bad)}input,select{font:16px system-ui;padding:10px;border-radius:8px;border:1px solid #3d6a94;background:#0b1a2b;color:var(--ink);width:100%;margin:4px 0}
.small{font-size:13px;color:var(--dim)}#camwrap{position:relative;width:100%;max-width:480px}#camwrap img,#camwrap canvas{width:100%;display:block}#camwrap canvas{position:absolute;inset:0}
.step{font-size:18px;margin:6px 0 10px}</style>
<header><h1>GAZEMATE</h1><span id=hdr class=small></span></header>
<nav id=tabs><button data-t=drive class=on>Drive</button><button data-t=setup>Setup</button><button data-t=brain>Brain</button><button data-t=cam>Camera</button><button data-t=rec>Record</button></nav>

<section id=drive class=on>
<div class=card><button class="b go" onclick="c('walk')">Walk</button><button class="b stop" onclick="c('stop')">Stop</button><button class=b onclick="c('left')">Left</button><button class=b onclick="c('right')">Right</button><button class=b id=mic>🎤 Voice</button><p id=heard class=small></p></div>
<div class=card><h2>MOVES (no brain needed)</h2><button class=b onclick="mv('sway')">Sway</button><button class=b onclick="mv('twist')">Twist</button><button class=b onclick="mv('wave')">Wave</button><button class=b onclick="mv('dance')">Dance</button><br>
<button class=b onclick="tn(90)">↺ 90°</button><button class=b onclick="tn(-90)">↻ 90°</button><button class=b onclick="tn(180)">Turn around</button><p id=mmsg class=small></p></div>
<div class=card><h2>WALKING MODE</h2><button class=b onclick="m(1)">Edge-safe</button><button class=b onclick="m(2)">Step</button><button class=b onclick="m(3)">Patrol</button><button class=b onclick="m(0)">Walk only</button><button class=b onclick="c('calibrate')">Re-zero sensors</button></div>
<div class=card><h2>TASKS (need a task brain + camera)</h2><button class=b onclick="t(5)">Dock on green pad</button><button class=b onclick="t(6)">Push red box</button><button class=b onclick="t(7)">Follow orange ball</button><button class=b onclick="t(8)">Dodge ball</button><br>
<span class=small>8-task brains only:</span><br><button class=b onclick="t(9)">Patrol</button><button class="b go" onclick="c('home')">Go home</button><button class=b onclick="t(10)">Find red box</button><button class=b onclick="t(11)">Find orange ball</button><button class=b onclick="t(12)">Follow blue tape</button><p id=tmsg class=small></p></div>
<div class=card><h2>LIVE</h2><div id=live class=mono></div></div></section>

<section id=setup>
<div class=card><h2>SELF-TEST</h2><div id=checks></div><button class=b onclick="selftest()">Run again</button></div>
<div class=card><h2>CALIBRATION WIZARD</h2><div id=wiz><p>Takes 3 minutes, once after building. Have the robot standing, horns loosely fitted.</p><button class="b go" onclick="wiz(0)">Start</button></div></div>
<div class=card><h2>WI-FI</h2><p id=wifi class=small></p><button class=b onclick="location='/wifi'">Change Wi-Fi</button></div>
<div class=card><h2>FIRMWARE UPDATE</h2><p class=small>Upload a .bin from the GazeMate releases (or Arduino IDE: Sketch → Export compiled binary).</p><input type=file id=fw accept=.bin><button class=b onclick="upfw()">Update</button><p id=fwmsg class=small></p></div></section>

<section id=brain>
<div class=card><h2>CURRENT BRAIN</h2><p id=cur></p><button class=b onclick="fetch('/brain/delete').then(r=>r.text()).then(x=>{bmsg.textContent=x;info()})">Remove</button></div>
<div class=card><h2>UPLOAD A .GMB FILE</h2><input type=file id=bf accept=.gmb><button class="b go" onclick="upbrain(bf.files[0])">Upload</button><p id=bmsg class=small></p></div>
<div class=card><h2>BRAIN CATALOGUE</h2><p class=small>Trained in the simulator. Needs internet on your phone.</p><div id=cat class=small>Loading…</div></div></section>

<section id=cam>
<div class=card><div id=camwrap><img id=cimg alt="Robot camera view"><canvas id=cov></canvas></div><p class=small>Boxes: what the robot detects. Put an object in the middle of the view, then press Learn.</p>
<button class=b onclick="learn(0)">Learn pad (green)</button><button class=b onclick="learn(1)">Learn box (red)</button><button class=b onclick="learn(2)">Learn ball (orange)</button><button class=b onclick="learn(3)">Learn tape (blue)</button>
<button class=b onclick="fetch('/cam?a=hflip')">Mirror</button><button class=b onclick="fetch('/cam?a=vflip')">Flip</button><button class=b onclick="fetch('/cam?a=wide').then(r=>r.text()).then(t=>cmsg.textContent=t)">Wide lens</button><p id=cmsg class=small></p></div></section>

<section id=rec>
<div class=card><h2>RECORD A RUN</h2><input id=lab placeholder="name, e.g. desk_edge_1"><button class="b go" onclick="fetch('/log?a=start&label='+encodeURIComponent(lab.value||'run'))">Start</button><button class="b stop" onclick="fetch('/log?a=stop')">Stop</button><a href=/log.json download><button class=b>Download</button></a><p id=rmsg class=small></p>
<p class=small>Open the file in the Dream Lab → Real runs, or replay it in the simulator: <span class=mono>python sim/biped/replay_real.py file.json</span></p></div>
<div class=card><h2>TWIN TEST (MATCH THE SIMULATOR TO YOUR ROBOT)</h2><p class=small>Put the robot on a flat floor with 50 cm free in front. Weigh it on a kitchen scale. It stands, steps each servo, then walks for 6 s (22 s total).</p>
<input id=mass type=number placeholder="weight in grams, e.g. 152"><button class="b go" onclick="twin()">Run twin test</button><a href=/log.json download><button class=b>Download</button></a><p id=tmsg2 class=small></p>
<p class=small>Then: <span class=mono>python sim/biped/twin_fit.py gazemate_twin.json</span> tunes the simulator to your robot.</p></div></section>

<script>
const $=id=>document.getElementById(id);let INFO={},ST={};
document.querySelectorAll('#tabs button').forEach(b=>b.onclick=()=>{document.querySelectorAll('#tabs button,section').forEach(e=>e.classList.remove('on'));b.classList.add('on');$(b.dataset.t).classList.add('on');if(b.dataset.t=='brain')catalogue()});
function c(x){fetch('/cmd?c='+x)}function mv(n){fetch('/cmd?c=move&n='+n).then(r=>r.text()).then(x=>mmsg.textContent=x=='ok'?n+'…':x)}function tn(d){fetch('/cmd?c=turn&d='+d)}function m(i){fetch('/mode?m='+i)}function t(i){fetch('/cmd?c=task&t='+i).then(r=>r.text()).then(x=>tmsg.textContent=x=='ok'?'Running…':x)}
function info(){fetch('/info').then(r=>r.json()).then(j=>{INFO=j;hdr.textContent=(j.robot=='biped_plus'?'Biped+':'MK 3.1')+' · v'+j.version;
 wifi.textContent=j.ap?'Hotspot mode (no Wi-Fi saved). Tap Change Wi-Fi to connect the robot to your Wi-Fi.':'Connected to '+j.ssid+' · '+j.ip+' · http://gazemate.local';
 checks.innerHTML=j.selftest.map(k=>`<div class=row><span>${k.ok?'✅':'❌'} ${k.name}</span><span class=small>${k.detail}</span></div>${k.ok?'':`<p class="small bad">Fix: ${k.fix}</p>`}`).join('')})}
function selftest(){fetch('/selftest').then(()=>info())}
function live(){fetch('/state').then(r=>r.json()).then(s=>{ST=s;$('live').innerHTML=`${s.running?'<b class=ok>RUNNING</b>':'stopped'} · ${s.mode}<br>tilt ${s.roll}° / ${s.pitch}° · heading ${s.heading}°<br>distance ${s.tof_cm} cm (desk ${s.desk_cm})<br>edge reflex ${s.edge?'<b class=bad>FIRED</b>':'clear'} · ${s.limp?'<b class=bad>LIMP (fall)</b>':'balance ok'}<br>brain: ${s.brain||'none (tuned gait)'}`;
 cur.textContent=s.brain||'None: the robot runs the tuned gait with its reflexes.';rmsg.textContent=s.rec?`Recording… ${s.rows}/${s.cap} rows`:`${s.rows} rows recorded`;
 tmsg2.textContent=s.twin?`Twin test running: phase ${s.twin}`:(s.rows&&!s.rec?'Finished: download the file.':'');drawBlobs(s.blobs)}).catch(()=>{})}
setInterval(live,500);info();live();
// calibration wizard
const HINT={hip:'the toe turns to the LEFT (anticlockwise seen from above)',ankle:'the LEFT edge of the foot lifts',knee:'the foot moves FORWARD (knee bends forward)'};
function wiz(i){const S=ST.servos||[];if(i==0)fetch('/calib?a=start');
 if(i>=S.length){$('wiz').innerHTML='<p class=step>All servos done.</p><button class="b go" onclick="fetch(\'/calib?a=save\').then(()=>fetch(\'/calib?a=end\'));wizdone()">Save and finish</button>';return}
 const n=S[i].name,kind=n.split('_')[0];
 $('wiz').innerHTML=`<p class=small>Servo ${i+1} of ${S.length}</p><p class=step><b>${n}</b>: nudge until the leg is straight and the foot flat.</p>
 ${[-10,-2,2,10].map(v=>`<button class=b onclick="fetch('/calib?a=trim&i=${i}&v=${v}')">${v>0?'+':''}${v} µs</button>`).join('')}
 <p class=step>Hold the robot in the air, press Test. Did ${HINT[kind]}?</p><button class=b onclick="fetch('/calib?a=test&i=${i}&v=0.3');setTimeout(()=>fetch('/calib?a=zero'),1200)">Test</button>
 <button class="b go" onclick="wiz(${i+1})">Yes, next</button><button class="b stop" onclick="fetch('/calib?a=flip&i=${i}');this.textContent='Flipped: test again'">No, flip it</button>
 <p class=small>If it's more than ~100 µs off, lift the horn and re-seat it one notch over, then trim again.</p>`}
function wizdone(){$('wiz').innerHTML='<p class="step ok">Saved. Now tighten the horn screws, put the robot on the floor and press Walk.</p><button class=b onclick="wiz(0)">Redo</button>'}
// brains
function upbrain(f,name){if(!f){bmsg.textContent='Choose a .gmb file first';return}bmsg.textContent='Uploading '+(name||f.name)+'…';const d=new FormData();d.append('f',f,name||f.name);
 fetch('/brain',{method:'POST',body:d}).then(r=>r.text()).then(x=>{bmsg.textContent=x;info()}).catch(e=>bmsg.textContent='Upload failed: '+e)}
const CAT='https://nisaral.github.io/GazeMate/brains/';let catDone=false;
function catalogue(){if(catDone)return;fetch(CAT+'index.json').then(r=>r.json()).then(j=>{catDone=true;const rob=INFO.robot=='biped_plus'?'biped_plus':'biped';
 $('cat').innerHTML=j.brains.filter(b=>b.robot==rob&&(!b.needs_grid||INFO.grid)).map(b=>`<div class=row><span><b>${b.name}</b> · ${b.tasks.join(', ')}<br>score ${b.score_int8??'–'} · ${b.kb} KB</span><button class=b onclick="inst('${b.file}')">Install</button></div>`).join('')||'No brains for this robot and sensor yet.'})
 .catch(()=>{$('cat').textContent='Catalogue unreachable (no internet on this phone?). Download a .gmb on a computer and upload it above.'})}
function inst(f){bmsg.textContent='Downloading '+f+'…';fetch(CAT+f).then(r=>r.blob()).then(b=>upbrain(b,f))}
// camera
function camloop(){if(!$('cam').classList.contains('on'))return setTimeout(camloop,800);const i=new Image();i.onload=()=>{cimg.src=i.src;setTimeout(camloop,150)};i.onerror=()=>setTimeout(camloop,1500);i.src='/cam.jpg?'+Date.now()}camloop();
const COL=['#3ddc84','#ff5a4a','#ffa733','#4a8cff'],NM=['pad','box','ball','tape'];
function drawBlobs(B){const cv=$('cov');if(!B||!cimg.clientWidth)return;cv.width=cimg.clientWidth;cv.height=cimg.clientHeight;const g=cv.getContext('2d');g.clearRect(0,0,cv.width,cv.height);
 B.forEach((b,k)=>{if(!b[2])return;const x=(b[0]+1)/2*cv.width,y=(1-b[1])/2*cv.height,r=b[3]*cv.height/2;g.strokeStyle=COL[k];g.lineWidth=3;g.strokeRect(x-r,y-r,2*r,2*r);g.fillStyle=COL[k];g.font='14px system-ui';g.fillText(NM[k],x-r,y-r-4)})}
function learn(k){fetch('/cam?a=learn&t='+k).then(r=>r.text()).then(x=>cmsg.textContent=NM[k]+': '+x)}
// recorder
function twin(){const g=+mass.value;if(!g){tmsg2.textContent='Enter the weight first';return}fetch('/log?a=twin&mass='+g)}
function upfw(){const f=fw.files[0];if(!f)return;fwmsg.textContent='Uploading… keep the robot powered';const d=new FormData();d.append('f',f);fetch('/update',{method:'POST',body:d}).then(r=>r.text()).then(x=>fwmsg.textContent=x)}
// voice
const R=window.SpeechRecognition||window.webkitSpeechRecognition;
mic.onclick=()=>{if(!R){heard.textContent='Voice needs Chrome';return}const r=new R();r.lang='en-IN';r.onresult=e=>{const x=e.results[0][0].transcript.toLowerCase();heard.textContent='Heard: '+x;
 const mvs=['sway','twist','wave','dance'].filter(k=>x.includes(k));if(x.includes('dancing'))mvs.push('dance');
 if(mvs.length)mv(mvs[0]);else if(x.includes('around'))tn(180);else if(x.includes('turn')&&x.includes('left'))tn(90);else if(x.includes('turn')&&x.includes('right'))tn(-90);else
 if(x.includes('home'))c('home');else if(x.includes('dock'))t(5);else if(x.includes('push'))t(6);else if(x.includes('follow'))t(7);else if(x.includes('dodge'))t(8);
 else if(x.includes('patrol'))t(9);else if(x.includes('box'))t(10);else if(x.includes('ball'))t(11);else if(x.includes('tape')||x.includes('line'))t(12);else if(x.includes('step'))m(2);
 else ['walk','stop','left','right','calibrate'].forEach(k=>{if(x.includes(k)||(k=='walk'&&x.includes('go')))c(k)})};r.start()}
</script></html>)HTML";
