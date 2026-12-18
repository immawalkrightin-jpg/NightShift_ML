/* NightShift UI controller. All 3D rendering lives in map3d.js (NightMap, Blueprint3D). */
(function () {
"use strict";
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const COMPS = ["comp1", "comp2", "comp3", "comp4"];
const COMP_NAMES = { comp1: "Terminal box", comp2: "Motor & fan", comp3: "Pump casing", comp4: "Coupling" };
const SUBS = ["intake", "core", "exhaust", "cooling_pipes"];
const PUMPS = ["PUMP-A1", "PUMP-A2", "PUMP-B1", "PUMP-B2"], TURBS = ["TURB-1", "TURB-2"];
const PSENS = ["volt", "rotate", "pressure", "vibration"], TSENS = ["s2", "s3", "s4", "s11"];
const TIER_COLORS = { good: "#4fa36a", warning: "#e0a030", critical: "#e05a4f" };
const S = { s: null, schema: null, cSchema: null, manifest: {}, map: null, bp: null, seen: {}, timer: null, prevStatus: null, zooming: false, pins: {}, errTimer: null };

/* ---------- api ---------- */
async function api(path, method, body) {
  try {
    const opt = { method: method || "GET", headers: {} };
    if (body !== undefined) { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
    const r = await fetch(path, opt);
    if (!r.ok) { let m = r.status + ""; try { const j = await r.json(); m = j.detail || j.error || m; } catch (e) { /* ignore */ } throw new Error(m); }
    return await r.json();
  } catch (e) { showError(e.message || String(e)); return null; }
}
function showError(msg) {
  const b = $("error-bar"); b.textContent = msg; b.hidden = false;
  clearTimeout(S.errTimer); S.errTimer = setTimeout(() => { b.hidden = true; }, 5000);
}
async function act(path, body) { const s = await api(path, "POST", body === undefined ? {} : body); if (s && s.pumps) applyState(s); return s; }

/* ---------- state ---------- */
function applyState(s) {
  const prev = S.prevStatus;
  S.s = s;
  renderTop(s); renderRail(s); renderMap(s);
  if (S.map) S.map.update(s);
  if (S.bp) renderBlueprint();
  if ((s.frozen || s.status !== "running") && S.timer) stopPlay();
  const secHandled = prev === "running" && s.status === "failed" && s.cause === "security_breach" && window.NightSecurity && window.NightSecurity.onBreach;
  if (window.NightSecurity && window.NightSecurity.onState) window.NightSecurity.onState(s, prev);
  if (secHandled) window.NightSecurity.onBreach(s, () => openDebrief(s));
  else if (prev === "running" && (s.status === "survived" || s.status === "failed")) openDebrief(s);
  S.prevStatus = s.status;
}
function renderTop(s) {
  $("clock").textContent = s.clock + " / 06:00";
  $("tick-badge").textContent = "Tick " + s.tick + "/" + s.n_ticks;
  $("temp-val").textContent = Number(s.room_temp_c).toFixed(1) + " C";
  $("temp-bar").style.width = clamp(((s.room_temp_c - 18) / 42) * 100, 0, 100) + "%";
  $("temp-bar").classList.toggle("hot", !!s.thermal_warning);
  $("cool-val").textContent = Math.round(s.cooling_pct) + "%";
  $("o2-val").textContent = Number(s.oxygen_pct).toFixed(1) + "%";
  $("o2-bar").style.width = clamp(s.oxygen_pct, 0, 100) + "%";
  $("o2-bar").classList.toggle("low", !!s.oxygen_warning);
  $("vent-val").textContent = Math.round(s.ventilation_pct) + "%";
  $("hypoxia-veil").style.opacity = s.oxygen_pct < 65 ? Math.min(0.85, ((65 - s.oxygen_pct) / 45) * 0.85) : 0;
  $("prod-val").textContent = Math.round(s.production_score);
  $("saved-val").textContent = "Net saved: $" + Math.round(s.totals.net_saved);
  $("btn-freeze").classList.toggle("active", !!s.frozen);
}
function renderRail(s) {
  const on = (sel, key, val) => document.querySelectorAll(sel).forEach((b) => b.classList.toggle("active", key(b) === val));
  on("[data-throttle]", (b) => +b.dataset.throttle, s.throttle_pct);
  on("[data-reroute]", (b) => b.dataset.reroute || null, s.reroute_source_line || null);
  on("[data-air-reroute]", (b) => b.dataset.airReroute || null, s.air_reroute_source || null);
  const rr = s.reroute_source_line, ar = s.air_reroute_source;
  $("reroute-status").textContent = rr ? "Coolant from line " + rr + " is diverted. Receiving line runs at 2.0x." : "Rerouting doubles load on the receiving line.";
  $("air-reroute-status").textContent = ar ? "Air from duct " + ar + " is diverted. Backup turbine wears at 2.0x." : "Air reroute doubles wear rate on the backup turbine.";
  const parts = [];
  if (rr) parts.push("Coolant reroute active: line " + rr + " diverted");
  if (ar) parts.push("Air reroute active: duct " + ar + " diverted");
  $("reroute-banner").hidden = !parts.length; $("reroute-banner").textContent = parts.join(" | ");
  const items = [];
  PUMPS.forEach((id) => { const p = s.pumps[id]; if (p && p.tier !== "good") items.push(["pump", id, p.tier, id + " | " + p.tier + " | " + Math.round(p.failure_probability_24h * 100) + "%"]); });
  TURBS.forEach((id) => { const t = (s.turbines || {})[id]; if (t && t.tier !== "good") items.push(["turbine", id, t.tier, id + " | " + t.tier + " | " + Math.round(t.predicted_rul) + "c RUL"]); });
  $("alert-list").innerHTML = items.length ? items.map((i) => '<li class="alert-item tier-' + esc(i[2]) + '" data-kind="' + i[0] + '" data-id="' + esc(i[1]) + '" style="cursor:pointer">' + esc(i[3]) + "</li>").join("")
    : '<li class="alert-item tier-good">No active alerts</li>';
  $("event-log").innerHTML = s.event_log.slice().reverse().slice(0, 40).map((e) => "<li>" + esc([e.clock, e.action, e.pump_id, e.comp].filter(Boolean).join(" ")) + "</li>").join("");
}

/* ---------- map pins ---------- */
function machineOf(kind, id) { return kind === "pump" ? S.s.pumps[id] : (S.s.turbines || {})[id]; }
function renderMap(s) {
  const box = $("map-nodes"), cells = [];
  PUMPS.concat(TURBS).forEach((id) => {
    const kind = id.indexOf("PUMP") === 0 ? "pump" : "turbine", m = machineOf(kind, id); if (!m) return;
    let b = S.pins[id];
    if (!b) {
      b = document.createElement("button"); b.type = "button"; b.dataset.kind = kind; b.dataset.id = id;
      b.addEventListener("click", () => selectMachine(kind, id)); box.appendChild(b); S.pins[id] = b;
    }
    const rep = m.status === "replacing" || m.status === "overhauling", dead = m.status === "failed" || m.status === "stalled";
    b.className = "map-node map-pin tier-" + m.tier + (rep ? " state-replacing" : "") + (dead ? " state-failed" : "") + (m.tier !== "good" && S.seen[id] !== m.tier ? " ping" : "");
    const tag = { replacing: "REP", failed: "FAIL", overhauling: "OVH", stalled: "STALL" }[m.status] || "";
    const val = kind === "pump" ? Math.round(m.failure_probability_24h * 100) + "%" : Math.round(m.predicted_rul) + "c";
    b.innerHTML = esc(id) + " " + esc(val) + (m.load_multiplier > 1 ? ' <span class="overdrive">2.0x</span>' : "") + (tag ? " " + tag : "");
    const bad = kind === "pump" ? m.baseline_failed : m.baseline_stalled;
    const btick = kind === "pump" ? m.baseline_failure_tick : m.baseline_stall_tick;
    const blab = bad ? (kind === "pump" ? "failed" : "stalled") + (btick != null ? " T" + btick : "") : "ok";
    cells.push('<div class="base-cell' + (bad ? " base-failed" : m.counterfactual_branched && !dead ? " base-saved" : "") + '">' + esc(id) + ": " + esc(blab) + "</div>");
  });
  $("baseline-strip").innerHTML = cells.join("");
}
function onProject(pos) {
  Object.keys(pos).forEach((id) => {
    const b = S.pins[id]; if (!b) return;
    b.style.left = pos[id].x + "px"; b.style.top = pos[id].y + "px"; b.style.display = pos[id].visible ? "" : "none";
  });
}

/* ---------- navigation ---------- */
function selectMachine(kind, id) {
  if (!S.s || !machineOf(kind, id)) return;
  if (!$("map-view").hidden) {
    if (S.zooming || !S.map) return;
    S.zooming = true;
    S.map.zoomTo(id, () => { S.zooming = false; openBlueprint(kind, id); });
  } else openBlueprint(kind, id);
}
function openBlueprint(kind, id) {
  const m = machineOf(kind, id); if (!m) return;
  let part;
  if (kind === "pump") part = m.recommended_comp || COMPS.find((c) => m.tier !== "good" && (m.component_scores[c] || 0) >= 0.2) || "comp1";
  else part = m.primary_subsystem || "core";
  S.bp = { kind, id, part, tk: null }; S.seen[id] = m.tier;
  $("map-view").hidden = true; $("blueprint-view").hidden = false;
  if (S.map) S.map.stop();
  renderMap(S.s); renderBlueprint();
  if (window.Blueprint3D) window.Blueprint3D.mount($("bp-3d"), $("bp-3d-msg"), S.manifest, kind, paintBlueprint);
}
function closeBlueprint() {
  if (window.Blueprint3D) window.Blueprint3D.dispose();
  S.bp = null;
  $("blueprint-view").hidden = true; $("map-view").hidden = false;
  if (S.map) { S.map.start(); S.map.resetView(); }
}

/* ---------- blueprint ---------- */
function featLabel(f, turb) {
  const st = (S.cSchema && S.cSchema.stats) || {};
  let m;
  if (turb) {
    if (f === "cycle") return "Operating cycles";
    if (f.indexOf("setting") === 0) return "Operating setting";
    if ((m = /^(s\d+)(?:_(mean|std|delta)_(\d+))?$/.exec(f))) {
      const lab = st[m[1]] ? st[m[1]].label : m[1];
      return m[2] ? m[3] + "c " + m[2] + " " + lab : lab;
    }
    return f.replace(/_/g, " ");
  }
  if ((m = /^(volt|rotate|pressure|vibration)_(mean|sd|std)_(\d+)h$/.exec(f))) return m[3] + "h " + (m[2] === "mean" ? "avg " : "std ") + m[1];
  if ((m = /^days_since_(comp\d)$/.exec(f))) return "Days since " + m[1] + " swap";
  if ((m = /^error(\d)$/.exec(f))) return "Recent error" + m[1] + " (24h)";
  if ((m = /^model_(\d+)$/.exec(f))) return "Machine model " + m[1];
  return f.replace(/_/g, " ");
}
function trend(label, unit, vals, mean, std) {
  if (!vals.length) return "";
  const lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals), a = mean - 2 * std, z = mean + 2 * std;
  const mn = Math.min(lo, a), mx = Math.max(hi, z), span = mx - mn || 1, W = 240, H = 40;
  const y = (v) => (H - ((v - mn) / span) * H).toFixed(1), x = (i) => (vals.length > 1 ? (i / (vals.length - 1)) * W : 0).toFixed(1);
  return '<div><div class="trend-meta">' + esc(label) + ": " + vals[vals.length - 1].toFixed(1) + " " + esc(unit) + " (min " + lo.toFixed(1) + ", max " + hi.toFixed(1) + ")</div>" +
    '<svg viewBox="0 0 ' + W + " " + H + '" preserveAspectRatio="none"><rect class="band" x="0" y="' + y(z) + '" width="' + W + '" height="' + Math.max(1, y(a) - y(z)) + '"></rect>' +
    '<polyline class="line" points="' + vals.map((v, i) => x(i) + "," + y(v)).join(" ") + '"></polyline></svg></div>';
}
function ticksSvg(fw, fc, lw, lc) {
  const pt = (f, r) => [100 + r * Math.cos(Math.PI * (1 - f)), 100 - r * Math.sin(Math.PI * (1 - f))];
  return [["warn", fw, lw], ["crit", fc, lc]].map((k) => {
    const a = pt(k[1], 71), b = pt(k[1], 89), c = pt(k[1], 99);
    return '<line class="tick" x1="' + a[0].toFixed(1) + '" y1="' + a[1].toFixed(1) + '" x2="' + b[0].toFixed(1) + '" y2="' + b[1].toFixed(1) + '"></line>' +
      '<text class="tick-label ' + k[0] + '" x="' + c[0].toFixed(1) + '" y="' + Math.max(10, c[1]).toFixed(1) + '" text-anchor="middle">' + esc(k[2]) + "</text>";
  }).join("");
}
function renderBlueprint() {
  const bp = S.bp, s = S.s, turb = bp.kind === "turbine", m = machineOf(bp.kind, bp.id); if (!m) return;
  const keys = turb ? SUBS : COMPS, scoreOf = (k) => ((turb ? m.subsystem_scores : m.component_scores) || {})[k] || 0, minFlag = turb ? 0.35 : 0.2;
  const flagged = keys.filter((k) => m.tier !== "good" && scoreOf(k) >= minFlag);
  $("bp-title").textContent = bp.id + (turb ? " | " + m.room : " | Line " + m.line);
  const errTxt = !turb ? (Object.entries(m.errors_last_24h || {}).filter((e) => e[1] > 0).map((e) => e[0] + ":" + e[1]).join(", ") || "none") : "";
  $("bp-meta").textContent = turb
    ? "Engine #" + m.engine_id + " | Air line " + m.air_line + " | Status " + m.status + " | Load " + Number(m.load_multiplier || 1).toFixed(1) + "x"
    : "Model " + m.model + " | Age " + m.age + "y | Status " + m.status + " | Load " + Number(m.load_multiplier || 1).toFixed(1) + "x | Errors 24h: " + errTxt;
  $("bp-pump-actions").hidden = turb; $("bp-turbine-actions").hidden = !turb; $("inject-comp").hidden = turb;
  $("bp-gauge-caption").textContent = turb ? "Predicted RUL (Cycles)" : "24h Failure Risk";
  $("bp-chips").innerHTML = keys.map((k) => '<button type="button" class="chip' + (k === bp.part ? " active" : "") + (flagged.indexOf(k) >= 0 ? " flagged" : "") + '" data-part="' + k + '">' +
    esc(k) + "<br>" + Math.round(scoreOf(k) * 100) + "%</button>").join("");
  const docKey = m.failure_mode === (turb ? "air_overdrive" : "overdrive_pressure") ? m.failure_mode : bp.part;
  let sp = (m.specs || {})[docKey]; if (sp && typeof sp === "object") sp = (sp.name || docKey) + ": " + (sp.notes || "");
  $("bp-failure-doc").innerHTML = "<b>" + esc(m.failure_mode) + "</b> | Action: " + esc(m.recommended_action) + (m.recommended_comp ? " (" + esc(m.recommended_comp) + ")" : "") +
    "<br>" + esc(sp || "") + "<br>" + esc((m.failure_doc || {})[docKey] || "");
  const th = turb ? S.cSchema : null, cap = turb ? (S.cSchema ? S.cSchema.rul_cap : m.rul_cap) : 1, pct = turb ? clamp((m.predicted_rul / cap) * 100, 0, 100) : clamp(m.failure_probability_24h * 100, 0, 100);
  const wv = turb ? (th ? th.thresholds.warn_rul : 35) : S.schema.thresholds.warn, cv = turb ? (th ? th.thresholds.critical_rul : 15) : S.schema.thresholds.critical;
  const fw = turb ? wv / cap : wv, fc = turb ? cv / cap : cv;
  const arc = $("bp-arc");
  arc.setAttribute("stroke", TIER_COLORS[m.tier] || "#66b2f2");
  arc.setAttribute("stroke-dasharray", pct.toFixed(1) + " 100");
  $("bp-pct").textContent = turb ? Math.round(m.predicted_rul) + "c" : (pct).toFixed(1) + "%";
  if (bp.tk !== bp.kind) { $("bp-ticks").innerHTML = ticksSvg(fw, fc, turb ? Math.round(wv) + "c" : Math.round(wv * 100) + "%", turb ? Math.round(cv) + "c" : Math.round(cv * 100) + "%"); bp.tk = bp.kind; }
  const tb = $("bp-tier-badge"); tb.textContent = m.tier; tb.className = "badge tier-" + m.tier;
  const w = $("bp-warnings"); w.hidden = !(m.warnings && m.warnings.length); w.innerHTML = (m.warnings || []).map((x) => "<div>" + esc(x) + "</div>").join("");
  if (turb) {
    const st = (S.cSchema && S.cSchema.stats) || {}, rc = m.recent_cycles || [];
    $("bp-trends").innerHTML = TSENS.map((k) => st[k] ? trend(st[k].label, "", rc.map((r) => +r[k]), st[k].mean, st[k].std) : "").join("");
  } else {
    const st = (S.schema && S.schema.stats) || {}, rd = m.readings || [];
    $("bp-trends").innerHTML = PSENS.map((k) => st[k] ? trend(k, st[k].unit, rd.map((r) => +r[k]), st[k].mean, st[k].std) : "").join("");
  }
  $("bp-reasons").innerHTML = (m.reasons || []).map((r) => "<li>" + esc(r) + "</li>").join("");
  const mx = Math.max(0.001, ...(m.contributions || []).map((c) => Math.abs(c.shap)));
  $("bp-bars").innerHTML = (m.contributions || []).map((c) => {
    const raises = turb ? c.shap < 0 : c.shap >= 0;
    return '<div class="shap-row"><span>' + esc(featLabel(c.feature, turb)) + " = " + Number(c.value).toFixed(2) + '</span><span class="bar ' + (raises ? "raises" : "lowers") +
      '" style="width:' + (Math.abs(c.shap) / mx) * 100 + '%"></span><span>' + (c.shap >= 0 ? "+" : "") + Number(c.shap).toFixed(3) + "</span></div>";
  }).join("");
  if (turb) {
    const ovh = m.status === "overhauling", b = $("btn-overhaul");
    b.disabled = ovh || s.status !== "running";
    b.textContent = m.status === "stalled" ? "Emergency Overhaul (7 ticks, $2000)" : "Overhaul Turbine (5 ticks, $600)";
    $("bp-overhaul-status").textContent = ovh ? "Overhauling: " + m.overhaul_ticks_left + " ticks left" : "";
  } else {
    const rep = m.status === "replacing";
    if ($("bp-comp-select").value !== bp.part) $("bp-comp-select").value = bp.part;
    $("btn-replace").disabled = rep || s.status !== "running";
    $("bp-replace-status").textContent = rep ? "Replacing " + m.replace_comp + ": " + m.replace_ticks_left + " ticks left" : "";
  }
  paintBlueprint();
}
function paintBlueprint() {
  const bp = S.bp; if (!bp) return;
  const m = machineOf(bp.kind, bp.id); if (!m) return;
  const turb = bp.kind === "turbine", sc = (turb ? m.subsystem_scores : m.component_scores) || {};
  const flagged = Object.keys(sc).filter((k) => m.tier !== "good" && sc[k] >= (turb ? 0.35 : 0.2));
  if (window.Blueprint3D) window.Blueprint3D.paint(bp.part, flagged, m.tier);
}

/* ---------- debrief + playback ---------- */
function openDebrief(s) {
  const t = s.totals || {};
  const survived = s.status === "survived";
  const curN = Number((s.security && s.security.night) || 1);
  const modal = $("debrief-modal");
  const rows = [["Prevented failures", t.prevented_failures], ["Breakdowns", t.breakdowns], ["Wrong-part swaps", t.wrong_part_swaps], ["Prevented stalls", t.prevented_stalls],
    ["Turbine stalls", t.turbine_stalls], ["Door blocks", t.door_blocks || 0], ["Min power", Number(t.min_power_pct == null ? 100 : t.min_power_pct).toFixed(1) + "%"],
    ["Min oxygen", Number(t.min_oxygen_pct).toFixed(1) + "%"], ["Max temp", t.max_temp_c + " C"],
    ["Actual cost", "$" + t.actual_cost], ["Baseline cost", "$" + t.baseline_cost], ["Net saved", "$" + t.net_saved]];
  $("debrief-stats").innerHTML = rows.map((r) => "<dt>" + esc(r[0]) + "</dt><dd>" + esc(r[1]) + "</dd>").join("");
  if ($("debrief-log-wrap")) $("debrief-log-wrap").hidden = true;
  if ($("end-sixam")) $("end-sixam").hidden = !survived;
  if ($("end-gameover")) $("end-gameover").hidden = survived;
  if (survived) {
    $("debrief-title").textContent = "06:00 AM: Shift Survived";
    if ($("end-sub")) $("end-sub").textContent = curN >= 4 ? "ALL 4 NIGHTS COMPLETE" : "NIGHT " + curN + " COMPLETE";
    if ($("end-summary-line")) {
      const saved = (t.prevented_failures || 0) + (t.prevented_stalls || 0);
      const minPwr = Math.round(t.min_power_pct == null ? 100 : t.min_power_pct);
      $("end-summary-line").textContent = (t.door_blocks || 0) + " BLOCKS | " + saved + " PREVENTED | " + minPwr + "% MIN PWR | $" + (t.net_saved || 0) + " SAVED";
    }
    if ($("btn-debrief-reset")) $("btn-debrief-reset").textContent = curN >= 4 ? "Play Night 4 Again" : "Replay Night " + curN;
  } else {
    const bu = s.security && s.security.breach_unit;
    const bName = bu && s.security.units && s.security.units[bu] ? s.security.units[bu].name : "";
    $("debrief-title").textContent = bName ? "BREACH: " + bName : (s.cause ? s.cause.replace(/_/g, " ") : "Shift Failed");
    if ($("btn-debrief-reset")) $("btn-debrief-reset").textContent = "Retry Night " + curN;
  }
  const nextBtn = $("btn-debrief-next");
  if (nextBtn) {
    const canNext = survived && curN < 4;
    nextBtn.hidden = !canNext;
    if (canNext) nextBtn.textContent = "Proceed to Night " + (curN + 1);
  }
  modal.classList.remove("rolling", "is-fail");
  modal.hidden = false;
  void modal.offsetWidth;
  modal.classList.add(survived ? "rolling" : "is-fail");
  if (window.NightAudio) {
    if (survived && window.NightAudio.playSixAmChime) window.NightAudio.playSixAmChime();
    else if (!survived && window.NightAudio.playGameOverStatic) window.NightAudio.playGameOverStatic();
  }
}
function stopPlay() { clearInterval(S.timer); S.timer = null; $("btn-play").textContent = "Start Shift"; }
function startPlay() {
  if (S.timer || !S.s || S.s.frozen || S.s.status !== "running") return;
  S.timer = setInterval(() => step(false), 3500); $("btn-play").textContent = "Pause";
}
async function step(force) { await act("/sim/step", { force: !!force }); }

function bind() {
  const opts = COMPS.map((c) => '<option value="' + c + '">' + c + ": " + COMP_NAMES[c] + "</option>").join("");
  $("bp-comp-select").innerHTML = opts; $("inject-comp").innerHTML = opts;
  $("btn-play").onclick = () => {
    if (S.timer) return stopPlay();
    startPlay();
  };
  $("btn-step").onclick = () => step(true);
  $("btn-freeze").onclick = () => act("/sim/freeze", { frozen: !(S.s && S.s.frozen) });
  $("btn-reset").onclick = async () => {
    stopPlay(); S.seen = {}; S.prevStatus = null; $("debrief-modal").hidden = true;
    if (S.bp) closeBlueprint();
    await act("/sim/reset", {});
  };
  document.querySelectorAll("[data-throttle]").forEach((b) => (b.onclick = () => act("/sim/throttle", { throttle_pct: +b.dataset.throttle })));
  $("btn-reroute-toggle").onclick = () => { $("reroute-panel").hidden = !$("reroute-panel").hidden; };
  document.querySelectorAll("[data-reroute]").forEach((b) => (b.onclick = () => act("/sim/reroute", { source_line: b.dataset.reroute || null })));
  document.querySelectorAll("[data-air-reroute]").forEach((b) => (b.onclick = () => act("/sim/air-reroute", { source_line: b.dataset.airReroute || null })));
  $("alert-list").onclick = (e) => { const li = e.target.closest("[data-id]"); if (li) selectMachine(li.dataset.kind, li.dataset.id); };
  $("bp-close").onclick = closeBlueprint;
  $("bp-chips").onclick = (e) => { const c = e.target.closest(".chip"); if (c && S.bp) { S.bp.part = c.dataset.part; renderBlueprint(); } };
  $("bp-comp-select").onchange = (e) => { if (S.bp && S.bp.kind === "pump") { S.bp.part = e.target.value; renderBlueprint(); } };
  $("btn-replace").onclick = () => S.bp && act("/sim/machines/" + encodeURIComponent(S.bp.id) + "/replace", { comp: $("bp-comp-select").value });
  $("btn-overhaul").onclick = () => S.bp && act("/sim/turbines/" + encodeURIComponent(S.bp.id) + "/overhaul", {});
  $("btn-inject").onclick = () => {
    if (!S.bp) return;
    if (S.bp.kind === "turbine") act("/sim/turbines/" + encodeURIComponent(S.bp.id) + "/inject", {});
    else act("/sim/inject", { pump_id: S.bp.id, comp: $("inject-comp").value });
  };
  $("btn-debrief-reset").onclick = async () => { await $("btn-reset").onclick(); startPlay(); };
  $("btn-debrief-close").onclick = () => { $("debrief-modal").hidden = true; };
}

/* ---------- boot ---------- */
async function boot() {
  bind();
  const r = await Promise.all([api("/schema"), api("/cmapss/schema"), api("/assets/manifest.json"), api("/sim/state")]);
  S.schema = r[0] || { thresholds: { warn: 0.3, critical: 0.6 }, stats: {} }; S.cSchema = r[1]; S.manifest = r[2] || {};
  if (window.NightMap) {
    S.map = window.NightMap.create($("wireframe-canvas"), S.manifest, {
      onSelect: selectMachine, onProject,
      onReady: (msg) => { if (!msg || msg === "ready") $("map-loading").hidden = true; else $("map-loading").textContent = msg; },
    });
    if ($("terminal-shell") && !$("terminal-shell").hidden) S.map.start();
  } else $("map-loading").textContent = "3D map module missing";
  window.NightShift = {
    api, act, applyState, openDebrief, startPlay, stopPlay,
    getState: () => S.s,
    getManifest: () => S.manifest,
    setTerminalActive(active) {
      if (!active && S.bp) closeBlueprint();
      if (S.map) { if (active && !S.bp) S.map.start(); else S.map.stop(); }
    },
  };
  if (window.NightSecurity && window.NightSecurity.init) window.NightSecurity.init(S.manifest);
  if (r[3]) applyState(r[3]);
}
document.addEventListener("DOMContentLoaded", boot);
})();
