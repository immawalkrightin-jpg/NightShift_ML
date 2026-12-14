/* NightShift ML - frontend controller */
(function () {
"use strict";
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const COMPS = ["comp1", "comp2", "comp3", "comp4"];
const ANCHORS = { "PUMP-A1": [-2.2, 0, -1.6], "PUMP-A2": [2.2, 0, -1.6], "PUMP-B1": [-2.2, 0, 1.6], "PUMP-B2": [2.2, 0, 1.6] };
const SENSORS = ["volt", "rotate", "pressure", "vibration"];
const COMP_LABELS = { comp1: "comp1: Terminal box", comp2: "comp2: Motor & fan", comp3: "comp3: Pump casing", comp4: "comp4: Coupling" };
const TIER_COLORS = { good: "#4fa36a", warning: "#e0a030", critical: "#e05a4f" };
const S = { state: null, schema: null, manifest: {}, timer: null, prevStatus: null, bpPump: null, bpComp: "comp1", seen: {}, map: null, bp: null, errTimer: null };

/* ---------- api ---------- */
async function api(path, method, body) {
  try {
    const opt = { method: method || "GET", headers: {} };
    if (body !== undefined) { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
    const r = await fetch(path, opt);
    if (!r.ok) throw new Error(method + " " + path + " -> " + r.status);
    return await r.json();
  } catch (e) { showError(e.message || String(e)); return null; }
}
function showError(msg) {
  const b = $("error-bar"); if (!b) return;
  b.textContent = msg; b.hidden = false;
  clearTimeout(S.errTimer); S.errTimer = setTimeout(() => { b.hidden = true; }, 5000);
}

/* ---------- labels ---------- */
function featLabel(f) {
  let m;
  if ((m = /^(volt|rotate|pressure|vibration)_(mean|sd|std)_(\d+)h$/.exec(f))) {
    const n = { volt: "voltage", rotate: "rotation", pressure: "pressure", vibration: "vibration" }[m[1]];
    return m[3] + "h " + (m[2] === "mean" ? "avg " : "std ") + n;
  }
  if ((m = /^days_since_(comp\d)$/.exec(f))) return "Days since " + m[1] + " swap";
  if ((m = /^error(\d)$/.exec(f))) return "Recent error" + m[1] + " (24h)";
  if ((m = /^model_(\d+)$/.exec(f))) return "Machine model " + m[1];
  if (f === "age") return "Machine age";
  return f.replace(/_/g, " ");
}

/* ---------- state ---------- */
async function loadState() { const s = await api("/sim/state"); if (s) applyState(s); return s; }
function applyState(s) {
  const prev = S.prevStatus;
  S.state = s;
  renderTop(s); renderRail(s); renderMap(s);
  if (S.bpPump) renderBlueprint();
  if ((s.frozen || s.status !== "running") && S.timer) stopPlay();
  if (prev === "running" && (s.status === "survived" || s.status === "failed")) openDebrief(s);
  S.prevStatus = s.status;
}
function renderTop(s) {
  $("clock").textContent = s.clock + " / 06:00";
  $("tick-badge").textContent = "Tick " + s.tick + "/" + s.n_ticks;
  $("temp-val").textContent = Number(s.room_temp_c).toFixed(1) + " C";
  const tb = $("temp-bar");
  tb.style.width = Math.max(0, Math.min(100, ((s.room_temp_c - 18) / 42) * 100)) + "%";
  tb.classList.toggle("hot", !!s.thermal_warning);
  $("cool-val").textContent = s.cooling_pct + "%";
  $("prod-val").textContent = Number(s.production_score).toFixed(0);
  $("saved-val").textContent = "Net saved: $" + Number(s.totals.net_saved).toFixed(0);
  $("btn-freeze").classList.toggle("active", !!s.frozen);
  $("btn-play").textContent = S.timer ? "Pause" : "Start Shift";
}
function renderRail(s) {
  document.querySelectorAll("[data-throttle]").forEach((b) => b.classList.toggle("active", +b.dataset.throttle === s.throttle_pct));
  document.querySelectorAll("[data-reroute]").forEach((b) => b.classList.toggle("active", (b.dataset.reroute || null) === (s.reroute_source_line || null)));
  $("reroute-status").textContent = s.reroute_source_line ? "Line " + s.reroute_source_line + " is feeding the bypass." : "No reroute active.";
  const banner = $("reroute-banner");
  banner.hidden = !s.reroute_source_line;
  banner.textContent = s.reroute_source_line ? "Reroute active: load from line " + s.reroute_source_line + " is shared across the crossover." : "";
  const alerts = Object.values(s.pumps).filter((p) => p.tier && p.tier !== "good");
  $("alert-list").innerHTML = alerts.length ? alerts.map((p) =>
    '<li class="alert-item tier-' + esc(p.tier) + '" data-pump="' + esc(p.pump_id) + '" style="cursor:pointer">' + esc(p.pump_id) + " | " + esc(p.tier) + " | " + (p.failure_probability_24h * 100).toFixed(0) + "%</li>").join("")
    : '<li class="alert-item tier-good">No active alerts</li>';
  $("event-log").innerHTML = s.event_log.slice().reverse().slice(0, 40).map((e) =>
    "<li>" + esc(e.clock) + " " + esc(e.action) + " " + esc(e.pump_id || "") + " " + esc(e.comp || "") + "</li>").join("");
}

/* ---------- map ---------- */
function renderMap(s) {
  const box = $("map-nodes");
  Object.keys(ANCHORS).forEach((id) => {
    const p = s.pumps[id]; if (!p) return;
    let b = box.querySelector('[data-pump="' + id + '"]');
    if (!b) {
      b = document.createElement("button"); b.className = "map-node"; b.dataset.pump = id;
      b.addEventListener("click", () => openBlueprint(id)); box.appendChild(b);
    }
    const flagged = p.tier && p.tier !== "good";
    const acked = S.seen[id] === p.tier;
    b.className = "map-node tier-" + p.tier + (p.status === "replacing" ? " state-replacing" : "") + (p.status === "failed" ? " state-failed" : "") + (flagged && !acked ? " ping" : "");
    b.innerHTML = "<b>" + esc(p.pump_id) + "</b><br>Line " + esc(p.line) + " &middot; " + (p.failure_probability_24h * 100).toFixed(0) + "%<br>" + esc(p.status) +
      (p.load_multiplier > 1 ? ' <span class="overdrive">' + p.load_multiplier.toFixed(1) + "x</span>" : "");
  });
  $("baseline-strip").innerHTML = Object.values(s.pumps).map((p) =>
    '<div class="base-cell' + (p.baseline_failed ? " base-failed" : "") + (p.counterfactual_branched && !p.baseline_failed && p.status !== "failed" ? " base-saved" : "") + '">' +
    esc(p.pump_id) + ": " + esc(p.baseline_status || (p.baseline_failed ? "failed T" + p.baseline_failure_tick : "ok")) + "</div>").join("");
}
function initMap() {
  const T = window.THREE; const host = $("wireframe-canvas");
  if (!T || !host) return;
  const r = new T.WebGLRenderer({ antialias: true }); r.setClearColor(0x091119, 1);
  r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  host.innerHTML = ""; host.appendChild(r.domElement);
  const scene = new T.Scene(), cam = new T.PerspectiveCamera(45, 1, 0.1, 100);
  scene.add(new T.GridHelper(14, 28, 0x2c4560, 0x1a2c3f));
  const mat = (c, o) => new T.LineBasicMaterial({ color: c, transparent: true, opacity: o == null ? 1 : o });
  const line = (pts, m) => { const l = new T.Line(new T.BufferGeometry().setFromPoints(pts.map((p) => new T.Vector3(p[0], p[1], p[2]))), m); scene.add(l); return l; };
  line([[-5, 0, -1.6], [5, 0, -1.6]], mat(0x66b2f2));
  line([[-5, 0, 1.6], [5, 0, 1.6]], mat(0x66b2f2));
  line([[-5, 0, -2.4], [-5, 0, 2.4]], mat(0x4a6784));
  line([[5, 0, -2.4], [5, 0, 2.4]], mat(0x4a6784));
  const bypass = line([[0, 0, -1.6], [0, 0, 1.6]], mat(0x4a6784, 0.35));
  S.map = { r, scene, cam, bypass, yaw: 0.5, drag: null, raf: 0, w: 0, h: 0 };
  r.domElement.addEventListener("pointerdown", (e) => { S.map.drag = e.clientX; r.domElement.setPointerCapture(e.pointerId); });
  r.domElement.addEventListener("pointermove", (e) => { if (S.map.drag != null) { S.map.yaw -= (e.clientX - S.map.drag) * 0.005; S.map.drag = e.clientX; } });
  r.domElement.addEventListener("pointerup", () => { S.map.drag = null; });
  startMap();
}
function startMap() {
  const m = S.map; if (!m || m.raf) return;
  const v = new window.THREE.Vector3();
  const loop = () => {
    m.raf = requestAnimationFrame(loop);
    const host = $("wireframe-canvas"), w = host.clientWidth || 640, h = host.clientHeight || 470;
    if (m.w !== w || m.h !== h) { m.w = w; m.h = h; m.r.setSize(w, h); m.cam.aspect = w / h; m.cam.updateProjectionMatrix(); }
    m.cam.position.set(Math.sin(m.yaw) * 10, 7, Math.cos(m.yaw) * 10); m.cam.lookAt(0, 0, 0);
    const on = S.state && S.state.reroute_source_line;
    m.bypass.material.color.set(on ? 0xe0a030 : 0x4a6784); m.bypass.material.opacity = on ? 1 : 0.35;
    m.r.render(m.scene, m.cam);
    Object.keys(ANCHORS).forEach((id) => {
      const b = $("map-nodes").querySelector('[data-pump="' + id + '"]'); if (!b) return;
      v.set(ANCHORS[id][0], ANCHORS[id][1], ANCHORS[id][2]).project(m.cam);
      b.style.left = ((v.x + 1) / 2) * w + "px"; b.style.top = ((1 - v.y) / 2) * h + "px";
    });
  };
  loop();
}
function stopMap() { if (S.map && S.map.raf) { cancelAnimationFrame(S.map.raf); S.map.raf = 0; } }

/* ---------- blueprint 3D ---------- */
function openBlueprint(id) {
  S.bpPump = id; S.bpComp = "comp1";
  const p = S.state.pumps[id];
  S.seen[id] = p.tier;
  const flagged = p.recommended_comp || COMPS.find((c) => (p.component_scores || {})[c] >= 0.2 && p.tier !== "good");
  if (flagged) S.bpComp = flagged;
  $("map-view").hidden = true; $("blueprint-view").hidden = false; stopMap();
  renderMap(S.state); renderBlueprint(); mountBp3d();
}
function closeBlueprint() {
  disposeBp3d(); S.bpPump = null;
  $("blueprint-view").hidden = true; $("map-view").hidden = false; startMap();
}
function groupBlueprintParts(root, partsOut) {
  const T = window.THREE;
  root.updateMatrixWorld(true);
  const meshes = []; root.traverse((o) => { if (o.isMesh) meshes.push(o); });
  const rules = [["comp1", /Electrique|CableEle/], ["comp2", /FAN|B04|Bumbe_Bumbe/], ["comp3", /Tu_0|pipes/], ["comp4", /Fix|V1/]];
  const style = (c, m) => {
    m.material = new T.MeshStandardMaterial({ color: 0x1b4f82, transparent: true, opacity: 0.82 });
    m.add(new T.LineSegments(new T.EdgesGeometry(m.geometry, 25), new T.LineBasicMaterial({ color: 0x8ec8ff })));
    if (c) partsOut[c].push(m);
  };
  meshes.forEach((m) => {
    if (!/B02/.test(m.name || "")) { const r = rules.find((x) => x[1].test(m.name || "")); style(r ? r[0] : null, m); return; }
    const geo = m.geometry.index ? m.geometry.toNonIndexed() : m.geometry, pos = geo.attributes.position;
    const pick = { comp2: [], comp3: [], comp4: [] }, v = new T.Vector3();
    for (let i = 0; i < pos.count; i += 3) {
      let z = 0; for (let k = 0; k < 3; k++) z += v.fromBufferAttribute(pos, i + k).applyMatrix4(m.matrixWorld).z / 3;
      pick[z > 0 ? "comp2" : z < -243 ? "comp3" : "comp4"].push(i, i + 1, i + 2);
    }
    Object.entries(pick).forEach(([c, index]) => {
      if (!index.length) return;
      const piece = m.clone(); piece.geometry = geo.clone(); piece.geometry.setIndex(index);
      m.parent.add(piece); style(c, piece);
    });
    m.parent.remove(m);
  });
}
function mountBp3d() {
  const T = window.THREE, host = $("bp-3d"), msg = $("bp-3d-msg");
  disposeBp3d(); msg.hidden = false; msg.textContent = "Loading pump model\u2026";
  if (!T || !T.GLTFLoader) { msg.textContent = "3D viewer unavailable: Three.js loader missing."; return; }
  const gl = new T.WebGLRenderer({ antialias: true, alpha: true });
  gl.setPixelRatio(window.devicePixelRatio || 1); gl.setSize(host.clientWidth, host.clientHeight); host.appendChild(gl.domElement);
  const scene = new T.Scene(), cam = new T.PerspectiveCamera(40, host.clientWidth / host.clientHeight, 0.1, 5000);
  scene.add(new T.AmbientLight(0xffffff, 0.8)); const dl = new T.DirectionalLight(0xffffff, 0.8); dl.position.set(3, 5, 4); scene.add(dl);
  const b = { gl, scene, cam, pivot: new T.Group(), parts: { comp1: [], comp2: [], comp3: [], comp4: [] }, raf: 0, drag: null, dead: false };
  scene.add(b.pivot); S.bp = b;
  gl.domElement.addEventListener("pointerdown", (e) => { b.drag = [e.clientX, e.clientY]; gl.domElement.setPointerCapture(e.pointerId); });
  gl.domElement.addEventListener("pointermove", (e) => { if (!b.drag) return; b.pivot.rotation.y += (e.clientX - b.drag[0]) * 0.01; b.pivot.rotation.x += (e.clientY - b.drag[1]) * 0.005; b.drag = [e.clientX, e.clientY]; });
  gl.domElement.addEventListener("pointerup", () => { b.drag = null; });
  const url = S.manifest.pump || "/machine.glb";
  new T.GLTFLoader().load(url, (gltf) => {
    if (b.dead) return;
    const root = gltf.scene;
    groupBlueprintParts(root, b.parts);
    const box = new T.Box3().setFromObject(root), size = box.getSize(new T.Vector3()), ctr = box.getCenter(new T.Vector3());
    root.position.sub(ctr); b.pivot.add(root);
    const d = Math.max(size.x, size.y, size.z) || 1; cam.position.set(d * 1.4, d * 0.9, d * 1.6); cam.lookAt(0, 0, 0); cam.far = d * 20; cam.updateProjectionMatrix();
    msg.hidden = true; paintParts();
  }, undefined, () => { if (!b.dead) { msg.hidden = false; msg.textContent = "Could not load 3D model (" + url + ")."; } });
  const loop = () => { b.raf = requestAnimationFrame(loop); gl.render(scene, cam); };
  loop();
}
function paintParts() {
  const b = S.bp, p = S.state && S.state.pumps[S.bpPump]; if (!b || !p) return;
  COMPS.forEach((c) => b.parts[c].forEach((m) => {
    const score = (p.component_scores || {})[c] || 0;
    let col = 0x000000;
    if (c === S.bpComp) col = 0x66b2f2;
    if (p.tier !== "good" && score >= 0.2) col = p.tier === "critical" ? 0xe05a4f : 0xe0a030;
    m.material.emissive.setHex(col); m.material.emissiveIntensity = col ? 0.6 : 0;
  }));
}
function disposeBp3d() {
  const b = S.bp; if (!b) return;
  b.dead = true; cancelAnimationFrame(b.raf);
  b.scene.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => m.dispose());
  });
  b.gl.dispose(); if (b.gl.domElement.parentNode) b.gl.domElement.parentNode.removeChild(b.gl.domElement);
  S.bp = null;
}

/* ---------- blueprint panels ---------- */
function renderBlueprint() {
  const s = S.state, p = s.pumps[S.bpPump]; if (!p) return;
  const th = (S.schema && S.schema.thresholds) || { warn: 0.2, critical: 0.8 };
  const errTxt = Object.entries(p.errors_last_24h || {}).filter(([, v]) => v > 0).map(([k, v]) => k + ":" + v).join(", ") || "none";
  $("bp-title").textContent = p.pump_id + " | Line " + p.line;
  $("bp-meta").textContent = "Model " + p.model + " | Age " + p.age + "y | Status " + p.status + " | Load " + p.load_multiplier.toFixed(1) + "x | Errors 24h: " + errTxt;
  $("bp-chips").innerHTML = COMPS.map((c) => '<button class="chip' + (c === S.bpComp ? " active" : "") + ((p.component_scores || {})[c] >= 0.2 && p.tier !== "good" ? " flagged" : "") + '" data-comp="' + c + '">' +
    c + "<br>" + (((p.component_scores || {})[c] || 0) * 100).toFixed(0) + "%</button>").join("");
  const docKey = p.failure_mode === "overdrive_pressure" ? "overdrive_pressure" : S.bpComp;
  const specs = p.specs || {}, sp = specs[docKey] || specs[S.bpComp];
  const fdoc = typeof p.failure_doc === "object" && p.failure_doc ? (p.failure_doc[docKey] || p.failure_doc[S.bpComp] || "") : (p.failure_doc || "");
  $("bp-failure-doc").innerHTML = "<b>Mode: " + esc(p.failure_mode || "nominal") + "</b> | Action: " + esc(p.recommended_action || "none") +
    (p.recommended_comp ? " (" + esc(p.recommended_comp) + ")" : "") + "<br>Spec (" + esc(docKey) + "): " + esc(typeof sp === "object" ? JSON.stringify(sp) : sp || "n/a") +
    "<br>Doc: " + esc(fdoc);
  const sel = $("bp-comp-select"); if (sel.value !== S.bpComp) sel.value = S.bpComp;
  const rep = p.status === "replacing";
  $("btn-replace").disabled = rep || s.status !== "running";
  $("bp-replace-status").textContent = rep ? "Replacing " + p.replace_comp + ": " + p.replace_ticks_left + " ticks left (offline; throttle or reroute if temp climbs)" : "";
  const prob = p.failure_probability_24h || 0;
  const arc = $("bp-arc");
  arc.setAttribute("pathLength", "100"); arc.setAttribute("stroke", TIER_COLORS[p.tier] || "#66b2f2");
  arc.setAttribute("stroke-dasharray", (prob * 100).toFixed(1) + " 100");
  $("bp-pct").textContent = (prob * 100).toFixed(1) + "%";
  const tb = $("bp-tier-badge"); tb.textContent = p.tier; tb.className = "badge tier-" + p.tier;
  const ticks = $("bp-ticks");
  if (ticks && !ticks.dataset.done) {
    const pt = (v, r) => { const a = Math.PI * (1 - v); return [100 + r * Math.cos(a), 100 - r * Math.sin(a)]; };
    ticks.innerHTML = [["warn", th.warn], ["crit", th.critical]].map(([k, v]) => {
      const [x1, y1] = pt(v, 69), [x2, y2] = pt(v, 91), [tx, ty] = pt(v, 104);
      return '<line class="tick" x1="' + x1.toFixed(1) + '" y1="' + y1.toFixed(1) + '" x2="' + x2.toFixed(1) + '" y2="' + y2.toFixed(1) + '"/>' +
        '<text class="tick-label ' + k + '" x="' + tx.toFixed(1) + '" y="' + ty.toFixed(1) + '" text-anchor="middle">' + Math.round(v * 100) + "%</text>";
    }).join("");
    ticks.dataset.done = "1";
  }
  const w = $("bp-warnings"); w.hidden = !(p.warnings && p.warnings.length); w.innerHTML = (p.warnings || []).map((x) => "<div>" + esc(x) + "</div>").join("");
  $("bp-trends").innerHTML = SENSORS.map((k) => trend(k, p.readings || [])).join("");
  $("bp-reasons").innerHTML = (p.reasons || []).map((r) => "<li>" + esc(r) + "</li>").join("");
  const mx = Math.max(0.001, ...(p.contributions || []).map((c) => Math.abs(c.shap)));
  $("bp-bars").innerHTML = (p.contributions || []).map((c) => '<div class="shap-row"><span>' + esc(featLabel(c.feature)) + " = " + esc(Number(c.value).toFixed(2)) +
    '</span><span class="bar ' + (c.shap >= 0 ? "raises" : "lowers") + '" style="width:' + (Math.abs(c.shap) / mx * 100) + '%"></span><span>' + (c.shap >= 0 ? "+" : "") + Number(c.shap).toFixed(3) + "</span></div>").join("");
  paintParts();
}
function trend(k, rd) {
  const st = (S.schema && S.schema.stats && S.schema.stats[k]) || { mean: 0, std: 1, unit: "" };
  const vals = rd.map((r) => +r[k]); if (!vals.length) return "";
  const lo = Math.min(...vals), hi = Math.max(...vals), a = st.mean - 2 * st.std, z = st.mean + 2 * st.std;
  const mn = Math.min(lo, a), mxv = Math.max(hi, z), span = mxv - mn || 1, W = 240, H = 60;
  const y = (v) => (H - ((v - mn) / span) * H).toFixed(1), x = (i) => (vals.length > 1 ? (i / (vals.length - 1)) * W : 0).toFixed(1);
  const pts = vals.map((v, i) => x(i) + "," + y(v)).join(" ");
  return '<div><div class="trend-meta">' + esc(k) + ": " + vals[vals.length - 1].toFixed(1) + " " + esc(st.unit) + " (min " + lo.toFixed(1) + ", max " + hi.toFixed(1) + ")</div>" +
    '<svg viewBox="0 0 ' + W + " " + H + '" preserveAspectRatio="none"><rect class="band" x="0" y="' + y(z) + '" width="' + W + '" height="' + Math.max(1, y(a) - y(z)) + '"/><polyline class="line" points="' + pts + '"/></svg></div>';
}

/* ---------- debrief ---------- */
function openDebrief(s) {
  const t = s.totals;
  $("debrief-title").textContent = s.status === "survived" ? "Shift survived" : "Shift failed" + (s.cause ? ": " + s.cause : "");
  const rows = [["Prevented failures", t.prevented_failures], ["Breakdowns", t.breakdowns], ["False alarms", t.false_alarms], ["Wrong-part swaps", t.wrong_part_swaps],
    ["Actual cost", "$" + t.actual_cost], ["Baseline cost", "$" + t.baseline_cost], ["Net saved", "$" + t.net_saved], ["Max temp", t.max_temp_c + "\u00b0C"]];
  $("debrief-stats").innerHTML = rows.map((r) => "<dt>" + esc(r[0]) + "</dt><dd>" + esc(r[1]) + "</dd>").join("");
  $("debrief-modal").hidden = false;
}

/* ---------- controls ---------- */
function stopPlay() { clearInterval(S.timer); S.timer = null; $("btn-play").textContent = "Start Shift"; }
async function step(force) { const s = await api("/sim/step", "POST", { force: !!force }); if (s) applyState(s); }
async function act(path, body) { const s = await api(path, "POST", body); if (s && s.pumps) applyState(s); else await loadState(); }
function bind() {
  const opts = COMPS.map((c) => '<option value="' + c + '">' + esc(COMP_LABELS[c]) + "</option>").join("");
  $("bp-comp-select").innerHTML = opts;
  $("inject-comp").innerHTML = opts;
  $("btn-play").onclick = () => {
    if (S.timer) return stopPlay();
    if (!S.state || S.state.frozen || S.state.status !== "running") return;
    S.timer = setInterval(() => step(false), 2500); $("btn-play").textContent = "Pause";
  };
  $("btn-step").onclick = () => step(true);
  $("btn-freeze").onclick = () => act("/sim/freeze", { frozen: !(S.state && S.state.frozen) });
  $("btn-reset").onclick = async () => { stopPlay(); S.prevStatus = null; S.seen = {}; $("debrief-modal").hidden = true; if (S.bpPump) closeBlueprint(); await act("/sim/reset", {}); };
  document.querySelectorAll("[data-throttle]").forEach((b) => (b.onclick = () => act("/sim/throttle", { throttle_pct: +b.dataset.throttle })));
  $("btn-reroute-toggle").onclick = () => { $("reroute-panel").hidden = !$("reroute-panel").hidden; };
  document.querySelectorAll("[data-reroute]").forEach((b) => (b.onclick = () => act("/sim/reroute", { source_line: b.dataset.reroute || null })));
  $("alert-list").onclick = (e) => { const li = e.target.closest("[data-pump]"); if (li) openBlueprint(li.dataset.pump); };
  $("bp-close").onclick = closeBlueprint;
  $("bp-chips").onclick = (e) => { const c = e.target.closest(".chip"); if (!c) return; S.bpComp = c.dataset.comp; $("bp-comp-select").value = S.bpComp; renderBlueprint(); };
  $("bp-comp-select").onchange = (e) => { S.bpComp = e.target.value; renderBlueprint(); };
  $("btn-replace").onclick = () => act("/sim/machines/" + encodeURIComponent(S.bpPump) + "/replace", { comp: $("bp-comp-select").value });
  $("btn-inject").onclick = () => act("/sim/inject", { pump_id: S.bpPump, comp: $("inject-comp").value });
  $("btn-debrief-reset").onclick = () => $("btn-reset").onclick();
  $("btn-debrief-close").onclick = () => { $("debrief-modal").hidden = true; };
}

/* ---------- boot ---------- */
async function boot() {
  bind();
  const [schema, manifest] = await Promise.all([api("/schema"), api("/assets/manifest.json")]);
  S.schema = schema; S.manifest = manifest || {};
  initMap();
  await loadState();
}
document.addEventListener("DOMContentLoaded", boot);
})();
