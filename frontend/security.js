/* NightShift ML: security office, CCTV, audio scanner and live mic. 3D lives in Security3D. */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const pct = (p) => Math.round((p <= 1 ? p * 100 : p) || 0) + "%";

  const DOORS = {
    left: { tag: "[Q] LEFT", spots: ["LEFT_DOOR"], pan: -0.65 },
    vent: { tag: "[V] VENTS", spots: ["FRONT_VENT", "SIDE_VENT"], pan: 0 },
    right: { tag: "[E] RIGHT", spots: ["RIGHT_DOOR"], pan: 0.65 }
  };
  const PAN_LIMIT = 1.05;

  let S3D = null;
  let state = null;
  let view = "office";
  let camLayer = "floor";
  let panHint = 0;
  let rendering = false;
  let jumping = false;
  let scanKey = "";
  let mic = null;

  const sec = () => (state && state.security) || null;
  const units = (s) => Object.values((s && s.units) || {});
  const atEntry = (u, side) =>
    DOORS[side].spots.includes(u.location) || Boolean(u.at_door && u.door === side);

  function flaggedMachines() {
    const groups = [state && state.pumps, state && state.turbines, state && state.machines];
    return groups.flatMap((g) => Object.values(g || {}))
      .filter((m) => m && m.tier && m.tier !== "good");
  }

  function act(path, body) {
    return Promise.resolve(window.NightShift.act(path, body))
      .catch((err) => console.warn("Security action failed:", path, err));
  }

  /* views */
  function applyViewUI(next) {
    view = next;
    document.querySelectorAll("[data-view]").forEach((b) =>
      b.classList.toggle("active", b.dataset.view === next));
    $("security-stage").hidden = next === "terminal";
    $("terminal-shell").hidden = next !== "terminal";
    $("term-topbar").hidden = next !== "terminal";
    document.body.classList.toggle("game-lock", next !== "terminal");
    $("office-hud").hidden = next !== "office";
    $("cctv-hud").hidden = next !== "cctv";
    $("crt-overlay").hidden = next !== "cctv";
    $("sec-viewport").classList.toggle("cctv-mode", next === "cctv");
    if (next !== "cctv") $("scan-audio").pause();
    if (S3D) {
      S3D.setView(next);
      const wanted = next !== "terminal";
      if (wanted !== rendering) {
        rendering = wanted;
        if (wanted) S3D.start(); else S3D.stop();
      }
    }
    window.NightShift.setTerminalActive(next === "terminal");
    updateAudioBanner();
    if (state && sec()) renderFnafHud(state, sec());
  }

  function switchView(next) {
    if (jumping || !["office", "cctv", "terminal"].includes(next)) return;
    applyViewUI(next);
    act("/sim/security/view", { view: next });
  }

  function pan(delta) {
    const target = clamp(panHint + delta, -PAN_LIMIT, PAN_LIMIT);
    if (S3D) S3D.panBy(target - panHint);
    panHint = target;
  }

  function toggleDoor(side) {
    const s = sec();
    if (!s || s.power_outage || jumping) return;
    act("/sim/security/door", { side, closed: !s[side + "_door_closed"] });
  }

  function onAlertClick() {
    if (flaggedMachines().length) return switchView("terminal");
    const side = Object.keys(DOORS).find((k) => units(sec()).some((u) => atEntry(u, k)));
    if (side) pan(DOORS[side].pan - panHint);
  }

  /* cameras and scanner */
  function updateAudioBanner() {
    const s = sec();
    const cam = s && s.cameras && s.cameras[s.active_cam];
    $("audio-only-banner").hidden = !(view === "cctv" && cam && cam.audio_only);
  }

  function setCamLayer(layer, autoPick) {
    if (layer !== "floor" && layer !== "vent") return;
    camLayer = layer;
    document.querySelectorAll("[data-cam-layer]").forEach((b) =>
      b.classList.toggle("active", b.dataset.camLayer === layer));
    $("floor-map-svg").hidden = layer !== "floor";
    $("vent-map-svg").hidden = layer !== "vent";
    const s = sec();
    if (!s) return;
    if (autoPick) {
      const cur = s.cameras && s.cameras[s.active_cam];
      if (!cur || (cur.layer || "floor") !== layer) {
        const first = Object.keys(s.cameras || {}).sort().find((id) => ((s.cameras[id].layer || "floor") === layer));
        if (first) selectCamera(first);
      }
    }
    renderCameras(s);
  }

  function selectCamera(camId) {
    if (S3D) S3D.setCamera(camId);
    act("/sim/security/camera", { cam_id: camId });
  }

  function renderCameras(s) {
    const grid = $("cam-grid");
    Object.keys(s.cameras || {}).sort().forEach((id) => {
      const cam = s.cameras[id];
      let btn = grid.querySelector('[data-cam="' + id + '"]');
      if (!btn) {
        btn = document.createElement("button");
        btn.type = "button";
        btn.className = "cam-btn";
        btn.dataset.cam = id;
        btn.addEventListener("click", () => selectCamera(id));
        grid.appendChild(btn);
      }
      btn.textContent = id.replace("VENT_", "VNT ").replace("_", " ");
      btn.hidden = (cam.layer || "floor") !== camLayer;
      btn.title = cam.name || id;
      if (Array.isArray(cam.map_xy) && cam.map_xy.length === 2) {
        btn.style.left = (cam.map_xy[0] * 100).toFixed(1) + "%";
        btn.style.top = (cam.map_xy[1] * 100).toFixed(1) + "%";
      }
      btn.classList.toggle("active", id === s.active_cam);
    });
    const active = s.cameras && s.cameras[s.active_cam];
    if (active) $("cctv-cam-label").textContent = s.active_cam.replace("_", " ") + "  " + active.name;
  }

  function drawMel(grid) {
    if (!grid) return;
    const cv = $("mel-canvas");
    cv.hidden = false;
    const g = cv.getContext("2d");
    g.clearRect(0, 0, cv.width, cv.height);
    const ch = cv.height / grid.length;
    grid.forEach((row, r) => row.forEach((value, c) => {
      const v = clamp(Math.round(value), 0, 255);
      g.fillStyle = "rgb(" + v + "," + v + "," + v + ")";
      g.fillRect(c * 4, (grid.length - 1 - r) * ch, 4, Math.ceil(ch));
    }));
  }

  const keyOf = (scan) => [scan.cam_id, scan.clip_id, scan.threat_probability].join("|");

  function renderScan(scan, play) {
    scanKey = keyOf(scan);
    const out = $("scan-result");
    out.className = "note tier-" + scan.tier;
    out.textContent = (scan.top_cue || scan.predicted_group).replace(/_/g, " ") + " | THREAT " + pct(scan.threat_probability);
    $("scan-reasons").replaceChildren(...(scan.reasons || []).map((reason) => {
      const li = document.createElement("li");
      li.textContent = typeof reason === "string" ? reason : reason.text || JSON.stringify(reason);
      return li;
    }));
    drawMel(scan.preview_mel);
    const audio = $("scan-audio");
    if (!scan.clip_url) return;
    if (audio.getAttribute("src") !== scan.clip_url) audio.src = scan.clip_url;
    audio.hidden = false;
    if (play) audio.play().catch(() => {});
  }

  function clearScan() {
    scanKey = "";
    $("scan-result").className = "note";
    $("scan-result").textContent = "AUDIO IDLE";
    $("scan-reasons").replaceChildren();
    $("mel-canvas").hidden = true;
    $("mel-canvas").getContext("2d").clearRect(0, 0, 192, 64);
    $("scan-audio").pause();
    $("scan-audio").removeAttribute("src");
    $("scan-audio").hidden = true;
  }

  async function scanActiveCamera() {
    const s = sec();
    if (!s) return;
    const btn = $("btn-scan-audio");
    btn.disabled = true;
    $("scan-result").textContent = "Scanning " + s.active_cam + "...";
    try {
      const res = await window.NightShift.api("/sim/security/scan", "POST", { cam_id: s.active_cam });
      if (!res || !res.scan) throw new Error("audio scan failed");
      renderScan(res.scan, view === "cctv");
      window.NightShift.applyState(res.state);
    } catch (err) {
      $("scan-result").textContent = "Scan failed: " + err.message;
    } finally {
      btn.disabled = false;
    }
  }

  /* live mic (opt-in) */
  function encodeWav(samples, rate) {
    const data = new DataView(new ArrayBuffer(44 + samples.length * 2));
    const text = (at, str) => [...str].forEach((ch, i) => data.setUint8(at + i, ch.charCodeAt(0)));
    text(0, "RIFF");
    data.setUint32(4, 36 + samples.length * 2, true);
    text(8, "WAVEfmt ");
    data.setUint32(16, 16, true);
    data.setUint16(20, 1, true);
    data.setUint16(22, 1, true);
    data.setUint32(24, rate, true);
    data.setUint32(28, rate * 2, true);
    data.setUint16(32, 2, true);
    data.setUint16(34, 16, true);
    text(36, "data");
    data.setUint32(40, samples.length * 2, true);
    samples.forEach((x, i) => data.setInt16(44 + i * 2, clamp(x, -1, 1) * 32767, true));
    return new Blob([data], { type: "audio/wav" });
  }

  function stopMic(message) {
    if (!mic) return;
    const old = mic;
    mic = null;
    if (old.node) { old.node.onaudioprocess = null; old.node.disconnect(); }
    if (old.mute) old.mute.disconnect();
    if (old.source) old.source.disconnect();
    if (old.stream) old.stream.getTracks().forEach((t) => t.stop());
    if (old.ctx) old.ctx.close().catch(() => {});
    $("btn-mic-toggle").classList.remove("active");
    $("btn-mic-toggle").textContent = "MIC: OFF";
    $("mic-status").textContent = message || "MIC OFF";
    $("mic-status").hidden = !message;
  }

  async function sendChunk(session, samples) {
    session.busy = true;
    try {
      const res = await fetch("/sim/security/mic", {
        method: "POST",
        headers: { "Content-Type": "audio/wav" },
        body: encodeWav(samples, session.ctx.sampleRate)
      });
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      if (mic !== session) return;
      const m = data.mic;
      $("mic-status").textContent = m.is_silent ? "Silent" :
        "DETECTED: " + (m.top_cue || m.predicted_group) + " (" + pct(m.threat_probability) + ")" +
        (m.lured_unit ? " - LURED " + m.lured_unit + "!" : "");
      if (!m.is_silent) {
        drawMel(m.preview_mel);
        window.NightShift.applyState(data.state);
      }
    } catch (err) {
      if (mic === session) $("mic-status").textContent = "Mic analysis failed: " + err.message;
    } finally {
      session.busy = false;
    }
  }

  async function toggleMic() {
    if (mic) return stopMic();
    const now = window.NightShift.getState();
    if (now && now.status !== "running") {
      $("mic-status").textContent = "Start the shift before enabling the mic.";
      return;
    }
    const session = mic = { busy: false };
    $("btn-mic-toggle").classList.add("active");
    $("btn-mic-toggle").textContent = "MIC: ON";
    $("mic-status").hidden = false;
    $("mic-status").textContent = "MIC STARTING...";
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (mic !== session) return stream.getTracks().forEach((t) => t.stop());
      session.stream = stream;
      session.ctx = new (window.AudioContext || window.webkitAudioContext)();
      session.source = session.ctx.createMediaStreamSource(stream);
      session.node = session.ctx.createScriptProcessor(4096, 1, 1);
      let chunks = [];
      let length = 0;
      session.node.onaudioprocess = (event) => {
        if (session.busy) return;
        chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
        length += 4096;
        if (length < session.ctx.sampleRate * 2.5) return;
        const samples = new Float32Array(length);
        chunks.forEach((chunk, i) => samples.set(chunk, i * 4096));
        chunks = [];
        length = 0;
        sendChunk(session, samples);
      };
      session.mute = session.ctx.createGain();
      session.mute.gain.value = 0;
      session.source.connect(session.node);
      session.node.connect(session.mute);
      session.mute.connect(session.ctx.destination);
      $("mic-status").textContent = "Listening...";
    } catch (err) {
      if (mic === session) stopMic("Mic unavailable: " + err.message);
    }
  }

  /* state */
  function renderFnafHud(s, next) {
    if (!s || !next) return;
    const hh = parseInt(String(s.clock || "00:00").split(":")[0], 10) || 0;
    $("fnaf-hour").textContent = (hh === 0 ? "12" : String(hh)) + " AM";
    const live = $("btn-play") && $("btn-play").textContent === "Pause";
    const runTag = s.status !== "running" ? String(s.status).toUpperCase() : s.frozen ? "HOLD" : live ? "LIVE" : "PAUSED";
    $("fnaf-sub").textContent = "NIGHT 4 | " + (s.clock || "00:00") + " | " + runTag;

    $("hud-power").textContent = Math.round(next.power_pct) + "%";
    $("hud-power").className = (next.power_pct <= 20 || next.power_outage) ? "crit" : next.power_pct <= 40 ? "warn" : "";
    const bars = clamp(1 + (next.left_door_closed ? 1 : 0) + (next.right_door_closed ? 1 : 0) + (next.vent_door_closed ? 1 : 0) + (view === "cctv" ? 1 : 0), 1, 4);
    $("hud-usage").replaceChildren(...[0, 1, 2, 3].map((i) => {
      const cell = document.createElement("i");
      if (i < bars) cell.className = i < 2 ? "on-1" : i === 2 ? "on-2" : "on-3";
      return cell;
    }));

    $("hud-temp").textContent = Number(s.room_temp_c).toFixed(1) + " C";
    $("hud-temp").className = s.room_temp_c >= 48 ? "crit" : s.thermal_warning ? "warn" : "";
    $("hud-o2").textContent = Math.round(s.oxygen_pct) + "%";
    $("hud-o2").className = s.oxygen_pct <= 35 ? "crit" : s.oxygen_warning ? "warn" : "";

    const pills = [];
    const pill = (cls, text) => {
      const el = document.createElement("span");
      el.className = "door-pill " + cls;
      el.textContent = text;
      pills.push(el);
    };
    if (next.power_outage) pill("alert", "POWER OUT");
    else {
      Object.entries(DOORS).forEach(([side, door]) => {
        const closed = Boolean(next[side + "_door_closed"]);
        const danger = units(next).some((u) => atEntry(u, side));
        if (!closed && !danger) return;
        pill((closed ? "closed" : "") + (danger ? " alert" : ""), door.tag + (danger && closed ? " SEALED" : danger ? " ALERT" : " CLOSED"));
      });
    }
    $("hud-doors").replaceChildren(...pills);
  }

  function setMenuOpen(open) {
    $("tutorial-modal").hidden = !open;
    if (open && state) {
      $("btn-tut-start").textContent = ($("btn-play").textContent === "Pause" || state.tick > 0) ? "Resume Shift" : "Begin Shift";
      $("btn-tut-freeze").classList.toggle("active", Boolean(state.frozen));
    }
  }

  function onState(s) {
    const next = s && s.security;
    if (!next) return;
    state = s;
    if (mic && s.status !== "running") stopMic();

    $("power-val").textContent = Math.round(next.power_pct) + "%";
    $("power-bar").style.width = clamp(next.power_pct, 0, 100) + "%";
    $("power-bar").classList.toggle("low", next.power_pct <= 25 || Boolean(next.power_outage));

    renderFnafHud(s, next);

    const alerts = units(next).filter((u) => u.at_door).map((u) => {
      const where = String(u.location || u.door).replace(/_/g, " ").toUpperCase();
      return "DOORWAY ALERT: " + u.name + " at " + where;
    });
    const flagged = flaggedMachines().length;
    if (flagged) alerts.push("TERMINAL ALERT: " + flagged + (flagged === 1 ? " machine" : " machines") + " flagged");
    if (next.power_outage) alerts.unshift("POWER OUTAGE: DOORS UNLOCKED");
    $("office-alert-strip").textContent = alerts.join(" | ");
    $("office-alert-strip").hidden = alerts.length === 0;

    if (s.tick === 0 && next.active_cam && next.cameras && next.cameras[next.active_cam]) {
      const wantLayer = next.cameras[next.active_cam].layer || "floor";
      if (wantLayer !== camLayer) setCamLayer(wantLayer, false);
    }
    renderCameras(next);
    updateAudioBanner();
    if (S3D) {
      S3D.update(next);
      S3D.setCamera(next.active_cam);
    }
    if (next.last_scan) {
      if (keyOf(next.last_scan) !== scanKey) renderScan(next.last_scan, false);
    } else if (scanKey) {
      clearScan();
    }
  }

  function onBreach(s, onDone) {
    stopMic();
    jumping = true;
    applyViewUI("office");
    $("office-hud").hidden = true;
    $("fnaf-hud").hidden = true;
    $("tutorial-modal").hidden = true;
    const done = () => {
      jumping = false;
      $("office-hud").hidden = false;
      $("fnaf-hud").hidden = false;
      if (onDone) onDone();
    };
    if (!S3D) return done();
    S3D.playJumpscare((s && s.security && s.security.breach_unit) || "UNIT-01", done);
  }

  /* setup */
  function onKey(e) {
    if (e.ctrlKey || e.metaKey || e.altKey || /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName)) return;
    const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    if (key === "h") {
      if (!jumping) setMenuOpen($("tutorial-modal").hidden);
      e.preventDefault();
      return;
    }
    if (!$("tutorial-modal").hidden) {
      if (key === "Escape" || key === "Enter") {
        setMenuOpen(false);
        e.preventDefault();
      } else if (key === " ") {
        setMenuOpen(false);
        $("btn-play").click();
        e.preventDefault();
      }
      return;
    }
    if (key === " ") {
      $("btn-play").click();
      e.preventDefault();
      return;
    }
    const views = { 1: "office", 2: "cctv", 3: "terminal" };
    if (views[key]) return switchView(views[key]);
    if (key === "Escape" && view !== "office") return switchView("office");
    if (view === "cctv" && key === "Tab" && !jumping) {
      setCamLayer(camLayer === "floor" ? "vent" : "floor", true);
      e.preventDefault();
      return;
    }
    if (view !== "office" || jumping) return;
    if (key === "a" || key === "ArrowLeft") pan(-0.45);
    else if (key === "d" || key === "ArrowRight") pan(0.45);
    else if (!e.repeat && key === "q") toggleDoor("left");
    else if (!e.repeat && key === "v") toggleDoor("vent");
    else if (!e.repeat && key === "e") toggleDoor("right");
    else return;
    e.preventDefault();
  }

  function init(manifest) {
    if (S3D) return;
    if (window.Security3D) {
      S3D = window.Security3D.create($("security-canvas"), manifest || {}, {
        onSelectScreen: (screen) => switchView(screen),
        onReady: (msg) => {
          if (!msg || msg === "ready") $("sec-loading").hidden = true;
          else $("sec-loading").textContent = msg;
        }
      });
    } else $("sec-loading").textContent = "3D security module missing";
    const on = (id, fn) => $(id).addEventListener("click", fn);
    document.querySelectorAll("[data-view]").forEach((b) =>
      b.addEventListener("click", () => switchView(b.dataset.view)));
    on("btn-cctv-back", () => switchView("office"));
    on("btn-term-back", () => switchView("office"));
    on("btn-scan-audio", scanActiveCamera);
    on("btn-mic-toggle", toggleMic);
    on("btn-inject-unit", () => act("/sim/security/inject", { unit_id: $("inject-unit").value }));
    on("office-alert-strip", onAlertClick);
    on("btn-help", () => setMenuOpen($("tutorial-modal").hidden));
    on("btn-tut-start", () => {
      setMenuOpen(false);
      if (state && state.status === "running" && !state.frozen && $("btn-play").textContent !== "Pause") $("btn-play").click();
    });
    on("btn-tut-step", () => $("btn-step").click());
    on("btn-tut-freeze", () => $("btn-freeze").click());
    on("btn-tut-reset", () => {
      setMenuOpen(false);
      $("btn-reset").click();
    });
    on("btn-play", () => {
      setTimeout(() => { if (state) renderFnafHud(state, sec()); }, 0);
    });
    document.querySelectorAll("[data-cam-layer]").forEach((b) =>
      b.addEventListener("click", () => setCamLayer(b.dataset.camLayer, true)));
    document.addEventListener("keydown", onKey);
    applyViewUI(view);
    const current = window.NightShift.getState();
    if (current) onState(current);
  }

  window.NightSecurity = { init, onState, onBreach };
})();
