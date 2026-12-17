/* NightShift: 3D restaurant wireframe map + on-demand blueprint inspector. Real GLBs only. */
(function () {
"use strict";
const T = window.THREE;
const V3 = (a) => new T.Vector3(a[0], a[1], a[2]);
const CENTER = [11.0, 0.6, -1.0];
const ANCHORS = {
  "PUMP-A1": [9.5, -0.8, -8.5], "PUMP-A2": [22.0, -0.8, -8.5], "PUMP-B1": [9.5, -0.8, 6.5], "PUMP-B2": [22.0, -0.8, 6.5],
  "TURB-1": [24.0, -0.8, -1.6], "TURB-2": [-2.0, -0.8, 5.0],
};
const PIPES = {
  coolA: [[4.9,-0.5,-3.9],[7.0,-0.5,-8.5],[9.5,-0.5,-8.5],[22.0,-0.5,-8.5],[26.5,-0.5,-8.5]],
  coolB: [[4.9,-0.5,1.8],[7.0,-0.5,6.5],[9.5,-0.5,6.5],[22.0,-0.5,6.5],[26.5,-0.5,6.5]],
  coolX: [[15.8,-0.5,-8.5],[15.8,-0.5,6.5]],
  airA: [[26.5,1.6,-1.6],[24.0,1.6,-1.6],[15.5,1.6,-1.6],[6.5,1.6,-1.6]],
  airB: [[-4.5,0.4,5.0],[-2.0,0.4,5.0],[3.5,0.4,5.0],[3.5,-0.4,1.9]],
  airX: [[24.0,1.6,-1.6],[24.0,1.6,5.0],[3.5,0.4,5.0]],
};
const CALM = { coolA: 0x4ea1d3, coolB: 0x4ea1d3, coolX: 0x4ea1d3, airA: 0x3b8ea5, airB: 0x3b8ea5, airX: 0x3b8ea5 };
const HOT = { cool: 0xffbe3b, air: 0x74f7ff };
const TIER = { good: 0x4fa36a, warning: 0xf0b338, critical: 0xff5c52, busy: 0x66b2f2, dead: 0xff3b30 };

function loadGLB(url) {
  return new Promise((ok, bad) => new T.GLTFLoader().load(url, ok, undefined, () => bad(new Error("failed: " + url))));
}
function disposeMat(m) {
  if (!m) return;
  if (Array.isArray(m)) { m.forEach(disposeMat); return; }
  ["map", "normalMap", "roughnessMap", "metalnessMap", "emissiveMap", "aoMap", "alphaMap", "bumpMap"].forEach((k) => { if (m[k]) { m[k].dispose(); m[k] = null; } });
  m.dispose();
}
function stripRoot(root) {
  root.traverse((o) => { if (o.isMesh && o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach(disposeMat); });
}
function meshesOf(root) { const out = []; root.updateMatrixWorld(true); root.traverse((o) => { if (o.isMesh) out.push(o); }); return out; }
function disposeScene(scene) {
  scene.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach(disposeMat);
  });
}

/* shared wireframe template from a GLB: edge geometries + matrices, normalised to `size` metres */
function wireTemplate(root, size) {
  const meshes = meshesOf(root);
  const box = new T.Box3().setFromObject(root), ctr = box.getCenter(new T.Vector3()), dim = box.getSize(new T.Vector3());
  const parts = meshes.map((m) => ({ geo: new T.EdgesGeometry(m.geometry, 24), matrix: m.matrixWorld.clone() }));
  stripRoot(root);
  const s = size / (Math.max(dim.x, dim.y, dim.z) || 1);
  return { parts, scale: s, offset: new T.Vector3(-ctr.x * s, -box.min.y * s, -ctr.z * s) };
}
function wireInstance(tpl, id, kind) {
  const g = new T.Group(), inner = new T.Group(), mat = new T.LineBasicMaterial({ color: TIER.good });
  inner.scale.setScalar(tpl.scale); inner.position.copy(tpl.offset);
  tpl.parts.forEach((p) => { const l = new T.LineSegments(p.geo, mat); l.matrixAutoUpdate = false; l.matrix.copy(p.matrix); inner.add(l); });
  g.add(inner); g.userData = { id, kind, mat }; g.position.copy(V3(ANCHORS[id]));
  return g;
}

/* ---------------------------------------------------------------- NightMap */
function create(host, manifest, cb) {
  cb = cb || {}; manifest = manifest || {};
  if (!T || !T.GLTFLoader || !host) {
    if (cb.onReady) cb.onReady("3D viewer unavailable");
    return { update() {}, zoomTo(id, done) { if (done) done(); }, resetView(done) { if (done) done(); }, start() {}, stop() {}, destroy() {} };
  }
  const r = new T.WebGLRenderer({ antialias: true }); r.setClearColor(0x050d1a, 1); r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  host.appendChild(r.domElement);
  r.domElement.style.cssText = "position:absolute;left:0;top:0;width:100%;height:100%;display:block";
  const scene = new T.Scene(), cam = new T.PerspectiveCamera(45, 1, 0.1, 400), machines = [], pipes = {};
  const c = V3(CENTER), view = { yaw: 0.6, el: (31 * Math.PI) / 180, radius: 44 };
  let tween = null, mode = "overview", focusPos = null, raf = 0, drag = null, moved = 0, sim = null, alive = true;
  const overviewPos = () => new T.Vector3(c.x + Math.sin(view.yaw) * Math.cos(view.el) * view.radius, c.y + Math.sin(view.el) * view.radius, c.z + Math.cos(view.yaw) * Math.cos(view.el) * view.radius);
  const camTarget = c.clone(); cam.position.copy(overviewPos());

  Object.keys(PIPES).forEach((k) => {
    const pts = PIPES[k].map(V3), mk = (lift, op) => {
      const l = new T.Line(new T.BufferGeometry().setFromPoints(pts.map((p) => p.clone().add(new T.Vector3(0, lift, 0)))), new T.LineBasicMaterial({ color: CALM[k], transparent: true, opacity: op }));
      scene.add(l); return l;
    };
    const lens = [0]; for (let i = 1; i < pts.length; i++) lens.push(lens[i - 1] + pts[i].distanceTo(pts[i - 1]));
    const n = Math.max(6, Math.round(lens[lens.length - 1] / 2.2));
    const beads = new T.Points(new T.BufferGeometry().setAttribute("position", new T.BufferAttribute(new Float32Array(n * 3), 3)),
      new T.PointsMaterial({ color: CALM[k], size: 0.55, transparent: true, opacity: 0.5, depthWrite: false }));
    beads.frustumCulled = false; scene.add(beads);
    pipes[k] = { pts, lens, n, line: mk(0, 0.8), glow: mk(0.12, 0.3), beads, mode: "calm", color: CALM[k], phase: Math.random() };
  });
  const at = (p, d) => { // point at distance d along pipe
    let i = 1; while (i < p.lens.length - 1 && p.lens[i] < d) i++;
    const f = (d - p.lens[i - 1]) / ((p.lens[i] - p.lens[i - 1]) || 1);
    return p.pts[i - 1].clone().lerp(p.pts[i], Math.min(1, Math.max(0, f)));
  };

  const jobs = [];
  jobs.push(loadGLB(manifest.map || "/pizzaria.glb").then((gl) => {
    const root = gl.scene, box = new T.Box3(), sz = new T.Vector3(), ctr = new T.Vector3();
    const kept = meshesOf(root).filter((m) => {
      if (/SKYBOX|CUBEMAP/i.test(m.name || "")) return false;
      box.setFromObject(m); box.getSize(sz); box.getCenter(ctr);
      const big = Math.max(sz.x, sz.y, sz.z);
      return big >= 1.5 && big <= 55 && ctr.x >= -12 && ctr.x <= 36 && ctr.y >= -3 && ctr.y <= 6 && ctr.z >= -18 && ctr.z <= 16;
    });
    kept.forEach((m) => {
      const fill = new T.Mesh(m.geometry, new T.MeshBasicMaterial({ color: 0x061836, transparent: true, opacity: 0.16, depthWrite: false, side: T.DoubleSide }));
      const edges = new T.LineSegments(new T.EdgesGeometry(m.geometry, 26), new T.LineBasicMaterial({ color: 0x2868a8, transparent: true, opacity: 0.55 }));
      [fill, edges].forEach((o) => { o.matrixAutoUpdate = false; o.matrix.copy(m.matrixWorld); scene.add(o); });
    });
    stripRoot(root);
  }).catch(() => null));
  const addMachines = (url, size, ids, kind) => loadGLB(url).then((gl) => {
    const tpl = wireTemplate(gl.scene, size);
    ids.forEach((id) => { const g = wireInstance(tpl, id, kind); scene.add(g); machines.push(g); });
  }).catch(() => null);
  jobs.push(addMachines(manifest.pump || "/machine.glb", 3.2, ["PUMP-A1", "PUMP-A2", "PUMP-B1", "PUMP-B2"], "pump"));
  jobs.push(addMachines(manifest.turbine || "/turbine.glb", 3.4, ["TURB-1", "TURB-2"], "turbine"));
  Promise.all(jobs).then(() => { if (sim) update(sim); if (cb.onReady) cb.onReady("ready"); });

  function setPipe(k, modeName, color) { const p = pipes[k]; p.mode = modeName; p.color = color; }
  function update(s) {
    sim = s || sim; if (!sim) return;
    const rr = sim.reroute_source_line, ar = sim.air_reroute_source;
    setPipe("coolA", rr === "B" ? "hot" : "calm", rr === "B" ? HOT.cool : CALM.coolA);
    setPipe("coolB", rr === "A" ? "hot" : "calm", rr === "A" ? HOT.cool : CALM.coolB);
    setPipe("coolX", rr ? "hot" : "dim", rr ? HOT.cool : CALM.coolX);
    setPipe("airA", ar === "B" ? "hot" : "calm", ar === "B" ? HOT.air : CALM.airA);
    setPipe("airB", ar === "A" ? "hot" : "calm", ar === "A" ? HOT.air : CALM.airB);
    setPipe("airX", ar ? "hot" : "dim", ar ? HOT.air : CALM.airX);
    machines.forEach((g) => {
      const m = (g.userData.kind === "pump" ? sim.pumps : sim.turbines || {})[g.userData.id]; if (!m) return;
      let col = TIER[m.tier] || TIER.good;
      if (m.status === "replacing" || m.status === "overhauling") col = TIER.busy;
      if (m.status === "failed" || m.status === "stalled") col = TIER.dead;
      g.userData.mat.color.setHex(col);
    });
  }

  function size() {
    const w = host.clientWidth, h = host.clientHeight;
    if (w && h && (r.domElement.width !== Math.floor(w * r.getPixelRatio()) || r.domElement.height !== Math.floor(h * r.getPixelRatio()))) {
      r.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix();
    }
  }
  const ease = (t) => 1 - Math.pow(1 - t, 3);
  function go(pos, tgt, done, nextMode) {
    tween = { t0: performance.now(), p0: cam.position.clone(), g0: camTarget.clone(), p1: pos, g1: tgt, done, nextMode };
  }
  function frame(now) {
    if (!alive) return;
    raf = requestAnimationFrame(frame); size();
    if (tween) {
      const k = Math.min(1, (now - tween.t0) / 520), e = ease(k);
      cam.position.lerpVectors(tween.p0, tween.p1, e); camTarget.lerpVectors(tween.g0, tween.g1, e);
      if (k >= 1) { const t = tween; tween = null; mode = t.nextMode; if (t.done) t.done(); }
    } else if (mode === "overview") cam.position.copy(overviewPos());
    cam.lookAt(camTarget);
    const time = now / 1000;
    Object.keys(pipes).forEach((k) => {
      const p = pipes[k], hot = p.mode === "hot", dim = p.mode === "dim", pulse = hot ? 0.75 + 0.25 * Math.sin(time * 6) : 1;
      p.line.material.color.setHex(p.color); p.glow.material.color.setHex(p.color); p.beads.material.color.setHex(p.color);
      p.line.material.opacity = dim ? 0.2 : hot ? 1 : 0.8;
      p.glow.material.opacity = dim ? 0 : hot ? 0.6 * pulse : 0.25;
      p.beads.visible = !dim; p.beads.material.opacity = hot ? 1 : 0.5;
      const total = p.lens[p.lens.length - 1], arr = p.beads.geometry.attributes.position.array, speed = hot ? 0.18 : 0.06;
      for (let i = 0; i < p.n; i++) {
        const v = at(p, ((i / p.n + time * speed + p.phase) % 1) * total); arr[i * 3] = v.x; arr[i * 3 + 1] = v.y + 0.12; arr[i * 3 + 2] = v.z;
      }
      p.beads.geometry.attributes.position.needsUpdate = true;
    });
    r.render(scene, cam);
    if (cb.onProject) {
      const out = {}, v = new T.Vector3();
      Object.keys(ANCHORS).forEach((id) => {
        v.copy(V3(ANCHORS[id])).add(new T.Vector3(0, 3.6, 0)).project(cam);
        out[id] = { x: ((v.x + 1) / 2) * host.clientWidth, y: ((1 - v.y) / 2) * host.clientHeight, visible: v.z < 1 && Math.abs(v.x) <= 1.1 && Math.abs(v.y) <= 1.1 };
      });
      cb.onProject(out);
    }
  }

  const el = r.domElement, ray = new T.Raycaster(); ray.params.Line.threshold = 0.5;
  el.addEventListener("pointerdown", (e) => { drag = e.clientX; moved = 0; el.setPointerCapture(e.pointerId); });
  el.addEventListener("pointermove", (e) => { if (drag == null) return; const dx = e.clientX - drag; moved += Math.abs(dx); drag = e.clientX; if (mode === "overview" && !tween) view.yaw -= dx * 0.006; });
  el.addEventListener("pointerup", (e) => {
    drag = null; if (moved >= 5) return;
    const b = el.getBoundingClientRect();
    ray.setFromCamera(new T.Vector2(((e.clientX - b.left) / b.width) * 2 - 1, -((e.clientY - b.top) / b.height) * 2 + 1), cam);
    const hit = ray.intersectObjects(machines, true)[0]; if (!hit) return;
    let o = hit.object; while (o && !o.userData.id) o = o.parent;
    if (o && cb.onSelect) cb.onSelect(o.userData.kind, o.userData.id);
  });
  el.addEventListener("wheel", (e) => { e.preventDefault(); if (mode !== "overview" || tween) return; view.radius = Math.min(62, Math.max(22, view.radius + e.deltaY * 0.03)); }, { passive: false });

  return {
    update,
    zoomTo(id, done) { if (!ANCHORS[id]) { if (done) done(); return; } const a = V3(ANCHORS[id]); go(a.clone().add(new T.Vector3(4.5, 4.5, 5.5)), a, done, "focus"); },
    resetView(done) { go(overviewPos(), c.clone(), done, "overview"); },
    start() { if (!raf) { alive = true; raf = requestAnimationFrame(frame); } },
    stop() { if (raf) cancelAnimationFrame(raf); raf = 0; },
    destroy() { alive = false; this.stop(); disposeScene(scene); r.dispose(); if (el.parentNode) el.parentNode.removeChild(el); },
  };
}

/* ------------------------------------------------------------- Blueprint3D */
const PUMP_RULES = [["comp1", /Electrique|CableEle/], ["comp2", /FAN|B04|Bumbe_Bumbe/], ["comp3", /Tu_0|pipes/], ["comp4", /Fix|V1/]];
const TURB_MAP = { 1: "intake", 5: "intake", 6: "intake", 7: "intake", 4: "core", 2: "exhaust", 0: "cooling_pipes", 3: "cooling_pipes", 8: "cooling_pipes" };
let cur = null;

function mount(host, msgEl, manifest, kind, onReady) {
  dispose(); manifest = manifest || {};
  const say = (t) => { if (msgEl) { msgEl.hidden = !t; msgEl.textContent = t || ""; } };
  if (!T || !T.GLTFLoader || !host) { say("3D viewer unavailable: Three.js loader missing."); return; }
  say("Loading 3D model...");
  const w0 = host.clientWidth || 480, h0 = host.clientHeight || 320;
  const gl = new T.WebGLRenderer({ antialias: true, alpha: true }); gl.setClearColor(0x000000, 0);
  gl.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2)); gl.setSize(w0, h0);
  host.appendChild(gl.domElement);
  const scene = new T.Scene(), cam = new T.PerspectiveCamera(40, w0 / h0, 0.1, 5000), pivot = new T.Group();
  scene.add(new T.AmbientLight(0xffffff, 0.85)); const dl = new T.DirectionalLight(0xffffff, 0.8); dl.position.set(3, 5, 4); scene.add(dl); scene.add(pivot);
  const b = { gl, scene, pivot, parts: {}, raf: 0, dead: false, drag: null, w: w0, h: h0 };
  cur = b;
  const el = gl.domElement;
  el.addEventListener("pointerdown", (e) => { b.drag = [e.clientX, e.clientY]; el.setPointerCapture(e.pointerId); });
  el.addEventListener("pointermove", (e) => { if (!b.drag) return; pivot.rotation.y += (e.clientX - b.drag[0]) * 0.01; pivot.rotation.x += (e.clientY - b.drag[1]) * 0.005; b.drag = [e.clientX, e.clientY]; });
  el.addEventListener("pointerup", () => { b.drag = null; });
  const styleMesh = (key, m) => {
    disposeMat(m.material);
    m.material = new T.MeshStandardMaterial({ color: 0x14488f, transparent: true, opacity: 0.78 });
    m.add(new T.LineSegments(new T.EdgesGeometry(m.geometry, 24), new T.LineBasicMaterial({ color: 0x9bd2ff })));
    if (key) (b.parts[key] = b.parts[key] || []).push(m);
  };
  const url = kind === "turbine" ? manifest.turbine || "/turbine.glb" : manifest.pump || "/machine.glb";
  loadGLB(url).then((g) => {
    if (b.dead) return;
    const root = g.scene, meshes = meshesOf(root);
    meshes.forEach((m, i) => {
      if (kind === "turbine") { styleMesh(TURB_MAP[i] || null, m); return; }
      if (!/B02/.test(m.name || "")) {
        const hit = PUMP_RULES.find((rule) => rule[1].test(m.name || ""));
        styleMesh(hit ? hit[0] : null, m);
        return;
      }
      const origGeo = m.geometry, nonIdx = origGeo.index ? origGeo.toNonIndexed() : origGeo, pos = nonIdx.attributes.position;
      const pick = { comp2: [], comp3: [], comp4: [] }, v = new T.Vector3();
      for (let j = 0; j < pos.count; j += 3) {
        let z = 0; for (let k = 0; k < 3; k++) z += v.fromBufferAttribute(pos, j + k).applyMatrix4(m.matrixWorld).z / 3;
        pick[z > 0 ? "comp2" : z < -243 ? "comp3" : "comp4"].push(j, j + 1, j + 2);
      }
      Object.entries(pick).forEach(([c, index]) => {
        if (!index.length) return;
        const piece = m.clone(); piece.geometry = nonIdx.clone(); piece.geometry.setIndex(index); piece.material = null;
        m.parent.add(piece); styleMesh(c, piece);
      });
      disposeMat(m.material);
      if (nonIdx !== origGeo) nonIdx.dispose();
      origGeo.dispose();
      m.parent.remove(m);
    });
    const box = new T.Box3().setFromObject(root), size = box.getSize(new T.Vector3()), ctr = box.getCenter(new T.Vector3());
    root.position.sub(ctr); pivot.add(root);
    const d = Math.max(size.x, size.y, size.z) || 1;
    cam.position.set(d * 1.4, d * 0.9, d * 1.6); cam.lookAt(0, 0, 0); cam.far = d * 20; cam.updateProjectionMatrix();
    say(""); if (onReady) onReady();
  }).catch(() => { if (!b.dead) say("Could not load 3D model (" + url + ")."); });
  const loop = () => {
    if (b.dead) return;
    b.raf = requestAnimationFrame(loop);
    const cw = host.clientWidth, ch = host.clientHeight;
    if (cw && ch && (cw !== b.w || ch !== b.h)) { b.w = cw; b.h = ch; gl.setSize(cw, ch); cam.aspect = cw / ch; cam.updateProjectionMatrix(); }
    gl.render(scene, cam);
  };
  loop();
}
function paint(activeKey, flaggedKeys, tier) {
  if (!cur) return;
  const flagCol = tier === "critical" ? 0xff5c52 : 0xf0b338;
  Object.keys(cur.parts).forEach((k) => cur.parts[k].forEach((m) => {
    let col = 0;
    if ((flaggedKeys || []).indexOf(k) >= 0 && tier && tier !== "good") col = flagCol;
    if (k === activeKey) col = 0x74f7ff;
    m.material.emissive.setHex(col); m.material.emissiveIntensity = col ? 0.6 : 0;
  }));
}
function dispose() {
  const b = cur; if (!b) return;
  cur = null; b.dead = true; cancelAnimationFrame(b.raf);
  disposeScene(b.scene); b.gl.dispose();
  if (b.gl.domElement.parentNode) b.gl.domElement.parentNode.removeChild(b.gl.domElement);
}

window.NightMap = { create };
window.Blueprint3D = { mount, paint, dispose };
})();
