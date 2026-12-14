const $=id=>document.getElementById(id);
const comps=["comp1","comp2","comp3","comp4"],errs=["error1","error2","error3","error4","error5"];
const SENSORS=["volt","rotate","pressure","vibration"];
const where=["Terminal box","Motor and fan","Pump casing","Coupling"];
const colors={good:"#1d7a55",warning:"#a86a0c",critical:"#b42a21"};
const names={good:"Good state",warning:"Early warning: inspect",critical:"Endangered: unsafe"};
const SENSOR_NAME={volt:"voltage",rotate:"rotation speed",pressure:"pressure",vibration:"vibration"};
// Sensor and error links follow the synthetic generator below, not a physical claim.
const LINK={comp1:{sensor:"volt",errors:["error1"]},comp2:{sensor:"rotate",errors:["error2","error3"]},
  comp3:{sensor:"pressure",errors:["error4"]},comp4:{sensor:"vibration",errors:["error5"]}};
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const getJSON=async url=>{const r=await fetch(url);if(!r.ok)throw new Error(url);return r.json()};

let schema=null,all={},current=null,selected=null,borderline=null,parts={};

const field=(box,id)=>$(box).insertAdjacentHTML("beforeend",`<label>${id}<input id="${id}" type="number" min="0" step="any" value="0" required></label>`);
comps.forEach(c=>field("days",c));errs.forEach(e=>field("errors",e));

/* ---------- component chips ---------- */
function chips(scores={},flag=()=>false,color){
  $("chips").innerHTML=comps.map((c,i)=>`<button type="button" class="chip${c===selected?" active":""}" data-comp="${c}" aria-pressed="${c===selected}" style="${flag(c)?"border-top-color:"+color:""}">${c}, ${where[i]}<b>${c in scores?(scores[c]*100).toFixed(0):"–"}</b></button>`).join("");
}
$("chips").addEventListener("click",e=>{
  const b=e.target.closest(".chip");if(!b)return;
  selected=selected===b.dataset.comp?null:b.dataset.comp;
  paint(window.last);detail();
});
chips();

/* ---------- 3D view ---------- */
const manifest=fetch("/assets/manifest.json").then(r=>r.ok?r.json():{}).catch(()=>({}));
if(window.THREE){
  const box=$("view"),scene=new THREE.Scene(),cam=new THREE.PerspectiveCamera(35,1,.1,100);
  const gl=new THREE.WebGLRenderer({antialias:true,alpha:true});
  gl.setPixelRatio(Math.min(devicePixelRatio,2));box.appendChild(gl.domElement);
  const size=()=>{gl.setSize(box.clientWidth,430);cam.aspect=box.clientWidth/430;cam.updateProjectionMatrix()};
  size();addEventListener("resize",size);
  cam.position.set(0,3,9);cam.lookAt(0,0,0);
  scene.add(new THREE.HemisphereLight(0xffffff,0x334155,.9));
  const sun=new THREE.DirectionalLight(0xffffff,.6);sun.position.set(4,6,5);scene.add(sun);
  const stage=new THREE.Group(),demo=new THREE.Group();stage.add(demo);scene.add(stage);stage.rotation.y=.5;
  const add=(geo,x,y,z,color=0x8393a7,turn)=>{const m=new THREE.Mesh(geo,new THREE.MeshStandardMaterial({color,metalness:.35,roughness:.45}));m.position.set(x,y,z);if(turn)m.rotation.z=Math.PI/2;demo.add(m);return m};
  const cyl=(r,h)=>new THREE.CylinderGeometry(r,r,h,40),cube=(x,y,z)=>new THREE.BoxGeometry(x,y,z);
  // procedural fallback pump, used until (or unless) the GLB loads
  add(cube(5,.25,2),0,-1.1,0,0x2f4259);
  add(cyl(.8,1.9),.5,0,0,0x56708f,true);
  for(let x=-.2;x<=1.2;x+=.2)add(cyl(.87,.05),x,0,0,0x56708f,true);
  add(cube(1.6,.3,1.2),.5,-.85,0,0x2f4259);
  add(cyl(.15,1),-.8,0,0,0xb8c2cf,true);
  parts={comp1:add(cube(.8,.5,.8),.5,1.05,0),comp2:add(cyl(.65,.5),1.75,0,0,undefined,true),
    comp3:add(cyl(.85,.6),-1.65,0,0,undefined,true),comp4:add(cube(.45,1.1,.8),-.8,-.4,0)};
  if(THREE.GLTFLoader)manifest.then(m=>new THREE.GLTFLoader().load(m.pump||"/machine.glb",g=>{
    const found=groupParts(g.scene);
    stage.rotation.y=-1.2;
    const bounds=new THREE.Box3().setFromObject(g.scene),s=5/Math.max(...bounds.getSize(new THREE.Vector3()).toArray());
    g.scene.scale.setScalar(s);g.scene.position.copy(bounds.getCenter(new THREE.Vector3())).multiplyScalar(-s);
    stage.remove(demo);stage.add(g.scene);parts=found;
    paint(window.last);
  },undefined,()=>{}));
  let drag=null;
  box.onpointerdown=e=>drag=e.clientX;addEventListener("pointerup",()=>drag=null);
  addEventListener("pointermove",e=>{if(drag!==null){stage.rotation.y+=(e.clientX-drag)/100;drag=e.clientX}});
  (function loop(){gl.render(scene,cam);requestAnimationFrame(loop)})();
}else $("view").textContent="3D view unavailable. Results are shown in the panels.";

// Sorts the pump's meshes into comp1..comp4 by name. B02 spans the whole machine, so it is split along its length.
function groupParts(root){
  root.updateMatrixWorld(true);
  const groups=Object.fromEntries(comps.map(c=>[c,new THREE.Group()]));
  const meshes=[];root.traverse(m=>{if(m.isMesh)meshes.push(m)});
  Object.values(groups).forEach(g=>root.add(g));
  const put=(c,m)=>{m.material=m.material.clone();groups[c].attach(m)};
  const rules=[["comp1",/Electrique|CableEle/],["comp2",/FAN|B04|Bumbe_Bumbe/],["comp3",/Tu_0|pipes/],["comp4",/Fix|V1/]];
  meshes.forEach(m=>{
    if(!/B02/.test(m.name)){const r=rules.find(r=>r[1].test(m.name));if(r)put(r[0],m);return}
    const geo=m.geometry.index?m.geometry.toNonIndexed():m.geometry,pos=geo.attributes.position;
    const pick={comp2:[],comp3:[],comp4:[]},v=new THREE.Vector3();
    for(let i=0;i<pos.count;i+=3){
      let z=0;for(let k=0;k<3;k++)z+=v.fromBufferAttribute(pos,i+k).applyMatrix4(m.matrixWorld).z/3;
      pick[z>0?"comp2":z<-243?"comp3":"comp4"].push(i,i+1,i+2);
    }
    Object.entries(pick).forEach(([c,index])=>{
      const piece=m.clone();piece.geometry=geo.clone();piece.geometry.setIndex(index);
      m.parent.add(piece);piece.updateMatrixWorld(true);put(c,piece);
    });
    m.parent.remove(m);
  });
  return groups;
}

// Risk colour per flagged part; the selected part is highlighted in blue on top of that.
function paint(d){
  const flag=k=>!!d&&d.tier!=="good"&&d.component_scores[k]>=.2;
  Object.entries(parts).forEach(([k,node])=>node.traverse(m=>{
    if(!m.isMesh||!m.material.emissive)return;
    if(k===selected){m.material.emissive.set("#2563a8");m.material.emissiveIntensity=.9}
    else{m.material.emissive.set(flag(k)?colors[d.tier]:"#000000");m.material.emissiveIntensity=.85}
  }));
  chips(d?d.component_scores:{},flag,d?colors[d.tier]:"");
}

/* ---------- selected part readout ---------- */
function readingRows(){return $("readings").value.trim().split("\n").map(l=>l.split(","))}
function detail(){
  const d=window.last,out=[];
  if(borderline)out.push(`<p class="note">Borderline example: no recorded window fell inside this tier, so this is the closest match${typeof borderline.p==="number"?` (model probability ${(borderline.p*100).toFixed(1)}%)`:""}.</p>`);
  if(!selected)out.push("<small>Select a component to see its details.</small>");
  else{
    const i=comps.indexOf(selected),link=LINK[selected],sc=d&&d.component_scores?d.component_scores[selected]:undefined;
    const st=schema&&schema.stats&&schema.stats[link.sensor],rows=readingRows();
    const latest=Number((rows[rows.length-1]||[])[SENSORS.indexOf(link.sensor)+1]);
    out.push(`<h3>${selected}, ${where[i]}</h3><dl>
      <dt>Calibrated 24h score</dt><dd>${sc===undefined?"Run a check to score this part":(sc*100).toFixed(1)+"%"}</dd>
      <dt>Primary sensor</dt><dd>${esc(SENSOR_NAME[link.sensor])}${Number.isFinite(latest)?`, latest ${latest.toFixed(1)}${st?" "+esc(st.unit):""}`:""}</dd>
      <dt>Error code</dt><dd>${link.errors.map(e=>`${e} (${esc($(e).value)} in 24h)`).join(", ")}</dd>
      <dt>Days since replacement</dt><dd>${esc($(selected).value)}</dd></dl>`);
  }
  $("part-detail").innerHTML=out.join("");
}

/* ---------- gauge threshold ticks ---------- */
function ticks(){
  const th=schema&&schema.thresholds;if(!th)return;
  const pt=(f,r)=>{const a=Math.PI*(1-f);return[100+r*Math.cos(a),100-r*Math.sin(a)]};
  $("ticks").innerHTML=[["warn","warn","Warning"],["critical","crit","Critical"]].map(([k,cls,label])=>{
    const f=th[k],[x1,y1]=pt(f,67),[x2,y2]=pt(f,93),[tx,ty]=pt(f,104);
    return `<line class="tick" x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}"><title>${label} threshold ${Math.round(f*100)}%</title></line>`+
      `<text class="tick-label ${cls}" x="${tx.toFixed(1)}" y="${ty.toFixed(1)}" text-anchor="middle">${Math.round(f*100)}%</text>`;
  }).join("");
}

/* ---------- 24h sparklines with a normal band ---------- */
function trends(){
  const rows=readingRows(),stats=(schema&&schema.stats)||{};
  const html=SENSORS.map((n,i)=>{
    const v=rows.map(r=>+r[i+1]).filter(Number.isFinite);
    if(!v.length)return"";
    const s=stats[n],bandLo=s?s.mean-2*s.std:null,bandHi=s?s.mean+2*s.std:null;
    const dMin=Math.min(...v),dMax=Math.max(...v);
    const lo=s?Math.min(bandLo,dMin):dMin,hi=s?Math.max(bandHi,dMax):dMax,span=hi-lo||1;
    const y=val=>(33-(val-lo)/span*30).toFixed(1);
    const band=s?`<rect class="band" x="0" y="${y(bandHi)}" width="230" height="${(y(bandLo)-y(bandHi)).toFixed(1)}"/>`:"";
    const pts=v.map((val,x)=>`${x*10},${y(val)}`).join(" ");
    const unit=s?" "+esc(s.unit):"";
    return `<span class="meta">${esc(SENSOR_NAME[n])}: <b>${v[v.length-1].toFixed(1)}${unit}</b> (min ${dMin.toFixed(1)}, max ${dMax.toFixed(1)})</span>`+
      `<svg viewBox="0 0 230 36" preserveAspectRatio="none">${band}<polyline class="line" points="${pts}"/></svg>`;
  }).join("");
  $("trends").innerHTML=html?html+(Object.keys(stats).length?'<small class="legend">Grey band: training-period mean ± 2 std.</small>':""):"<small>Load a scenario to see sensor trends.</small>";
}
$("readings").onchange=trends;

/* ---------- SHAP labels ---------- */
function nice(f){
  let m=f.match(/^(volt|rotate|pressure|vibration)_(mean|std)_(\d+h)$/);
  if(m)return m[2]==="mean"?`${m[3]} avg ${SENSOR_NAME[m[1]]}`:`${m[3]} ${SENSOR_NAME[m[1]]} std`;
  if(SENSOR_NAME[f])return `Latest ${SENSOR_NAME[f]}`;
  if((m=f.match(/^days_since_(comp\d)$/)))return `Days since ${m[1]} swap`;
  if((m=f.match(/^error(\d)$/)))return `Recent error${m[1]} (24h)`;
  if((m=f.match(/^model_(\d)$/)))return `Machine model ${m[1]}`;
  if(f==="model")return "Machine model";
  if(f==="age")return "Machine age";
  return f.replace(/_/g," ");
}
const num=v=>{v=Number(v);return Number.isInteger(v)?String(v):v.toFixed(2)};

/* ---------- scenarios ---------- */
function fill(p){
  $("model").value=p.model;$("age").value=p.age;
  borderline=p.borderline?{p:p.probability}:null;
  comps.forEach(c=>$(c).value=p.days_since_replacement[c].toFixed(2));
  errs.forEach(e=>$(e).value=p.errors_last_24h[e]);
  $("readings").value=p.readings.map(r=>[r.datetime.slice(0,19),r.volt,r.rotate,r.pressure,r.vibration].join(",")).join("\n");
  trends();$("form").requestSubmit();
}
function scenarios(){
  const list=all[$("model").value]||{};
  $("presets").innerHTML="";
  ["healthy","early_warning","critical"].forEach(k=>{
    const b=document.createElement("button");b.type="button";b.textContent=k.replace("_"," ");
    b.disabled=!list[k];b.onclick=()=>{stopLive();current=k;fill(list[k])};$("presets").appendChild(b);
  });
}
$("model").onchange=()=>{
  scenarios();
  const p=(all[$("model").value]||{})[current];
  if(p)fill(p);else if($("readings").value)$("form").requestSubmit();
};
Promise.all([getJSON("/schema").catch(()=>null),getJSON("/presets")]).then(([s,p])=>{
  schema=s;all=p;ticks();scenarios();
  if(all.model1&&all.model1.healthy){$("model").value="model1";scenarios();current="healthy";fill(all.model1.healthy)}
}).catch(()=>$("error").textContent="Could not load scenarios. Run src/make_presets.py and restart the server.");

// Synthetic input. Healthy and fault levels follow the training-period averages; the spread is approximate.
const base={volt:[171,15],rotate:[447,50],pressure:[101,10],vibration:[40,5]};
const faults={comp1:["volt",191,["error1"]],comp2:["rotate",369,["error2","error3"]],comp3:["pressure",126,["error4"]],comp4:["vibration",50,["error5"]]};
const noise=sd=>sd*Math.sqrt(-2*Math.log(1-Math.random()))*Math.cos(2*Math.PI*Math.random());
function reading(hour,sev){
  const f=faults[$("fault").value],r={datetime:new Date(Date.UTC(2015,11,1,hour)).toISOString().slice(0,19)};
  Object.entries(base).forEach(([n,[mean,sd]])=>{
    const m=f&&f[0]===n?mean+(f[1]-mean)*sev:mean;
    r[n]=+Math.max(0,m+noise(sd)).toFixed(2);
  });
  return r;
}
function machine(readings,sev){
  const key=$("fault").value,f=faults[key];
  return {model:$("model").value,age:+$("age").value||12,readings,
    days_since_replacement:Object.fromEntries(comps.map(c=>[c,c===key?100:30])),
    errors_last_24h:Object.fromEntries(errs.map(e=>[e,f&&f[2].includes(e)&&sev>=.5?1:0]))};
}
let timer=null;
function stopLive(){clearInterval(timer);timer=null;$("live").textContent="Start live"}
$("generate").onclick=()=>{
  stopLive();current=null;
  const sev=$("severity").value/100;
  fill(machine(Array.from({length:24},(_,h)=>reading(h,sev)),sev));
};
// Live mode starts healthy; the chosen fault grows hour by hour up to the chosen severity.
$("live").onclick=()=>{
  if(timer)return stopLive();
  current=null;
  let hour=23,step=0;
  const rows=Array.from({length:24},(_,h)=>reading(h,0));
  $("live").textContent="Stop live";
  timer=setInterval(()=>{
    const sev=Math.min(1,++step/36)*$("severity").value/100;
    rows.shift();rows.push(reading(++hour,sev));
    fill(machine(rows,sev));
  },1000);
};

/* ---------- predict ---------- */
$("form").onsubmit=async e=>{
  e.preventDefault();$("error").textContent="";
  const rows=readingRows();
  if(rows.length!==24||rows.some(r=>r.length!==5||r.slice(1).some(v=>v.trim()===""||!(Number(v)>=0))))
    return $("error").textContent="Enter exactly 24 rows of: time, volt, rotate, pressure, vibration.";
  // /predict forbids extra keys: send exactly these five fields
  const body={model:$("model").value,age:Number($("age").value),
    days_since_replacement:Object.fromEntries(comps.map(c=>[c,Number($(c).value)])),
    errors_last_24h:Object.fromEntries(errs.map(c=>[c,Number($(c).value)])),
    readings:rows.map(r=>({datetime:r[0].trim(),volt:+r[1],rotate:+r[2],pressure:+r[3],vibration:+r[4]}))};
  try{
    const res=await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    const d=await res.json();
    if(!res.ok)return $("error").textContent=(d.details||[{field:"request",message:d.error||res.status}]).map(x=>`${x.field}: ${x.message}`).join("\n");
    show(d);
  }catch{$("error").textContent="Request failed. Check that the server is running."}
};

function show(d){
  window.last=d;
  const c=colors[d.tier],p=d.failure_probability_24h*100;
  $("status").textContent=names[d.tier];$("status").style.background=c;
  $("arc").setAttribute("stroke",c);$("arc").setAttribute("stroke-dasharray",`${p} 100`);
  $("pct").textContent=p.toFixed(1)+"%";
  const w=$("warnings");
  w.innerHTML=(d.warnings||[]).map(x=>`<div>${esc(x)}</div>`).join("");
  w.hidden=!w.innerHTML;
  paint(d);detail();
  const worst=Object.entries(d.component_scores).sort((a,b)=>b[1]-a[1])[0];
  $("parts").textContent=!worst?"Run src/train_components.py and restart to score components.":
    (d.tier==="good"?"No component flagged. ":`Inspect first: ${worst[0]}. `)+"Component scores are calibrated 24h probabilities (%) from separate per-component models. Positions are illustrative.";
  $("reasons").textContent=d.reasons.join(" ");
  const max=Math.max(...d.contributions.map(x=>Math.abs(x.shap)))||1;
  $("bars").innerHTML="<p><small>Red raises the risk score, blue lowers it.</small></p>"+d.contributions.map(x=>
    `<div class="shap"><span>${esc(nice(x.feature))}</span><span>value ${num(x.value)}, ${x.shap>0?"+":""}${x.shap.toFixed(2)}</span></div><div class="bar" style="width:${Math.abs(x.shap)/max*100}%;background:${x.shap>0?colors.critical:"#2563a8"}"></div>`).join("");
}
