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
  let view = "title";
  let assetsReady = false;
  let titleNight = clamp(Number((() => { try { return localStorage.getItem("nightshift_night"); } catch (e) { return null; } })()) || 1, 1, 4);
  let bootDotTimer = 0;
  let camLayer = "floor";
  let callPlayedShift = "";
  let prevDoorAlerts = new Set();
  let prevFoxySlams = 0;
  let prevRampage = false;
  let panicAlert = false;
  const audio = () => window.NightAudio || null;

  function saveNight(n) { try { localStorage.setItem("nightshift_night", String(n)); } catch (e) {} }
  function syncTitleNight() {
    if ($("title-night-label")) $("title-night-label").textContent = "Night " + titleNight;
    if ($("btn-title-cont")) $("btn-title-cont").textContent = "Play Night " + titleNight;
    saveNight(titleNight);
    if (S3D && S3D.setTitleNight) S3D.setTitleNight(titleNight);
  }
  function unlockTitleAudio() {
    const a = audio();
    if (!a || view !== "title") return;
    if (a.setMusicMode) a.setMusicMode("title");
    a.start();
  }

  function cycleShader() {
    if (!S3D || !S3D.getShader || !S3D.setShader) return;
    const cur = S3D.getShader();
    const next = S3D.setShader(cur.index + 1);
    if ($("btn-tut-shader")) $("btn-tut-shader").textContent = "Shader: " + next.name;
    if (audio() && audio().playMenuTick) audio().playMenuTick();
  }

  function clearCallUI() {
    panicAlert = false;
    $("btn-mute-call").hidden = true;
    $("phone-sub").hidden = true;
    $("phone-sub").classList.remove("urgent");
    $("phone-sub").textContent = "";
    if (state && state.status === "running") onState(state);
  }
  function startNightCall(night) {
    const a = audio();
    if (!a) return;
    a.start();
    callPlayedShift = (state && state.shift_id) || ("n" + night);
    $("btn-mute-call").hidden = false;
    a.playPhoneCall(night, {
      onLine(text, urgent) {
        const el = $("phone-sub");
        el.textContent = text;
        el.classList.toggle("urgent", Boolean(urgent));
        el.hidden = false;
      },
      onEnd: clearCallUI,
      onPanicStart() {
        panicAlert = true;
        const strip = $("office-alert-strip");
        strip.textContent = "LEFT HALL: RAPID FOOTSTEPS! PRESS Q TO SLAM LEFT DOOR!";
        strip.hidden = false;
      },
      onFoxySlam() {
        panicAlert = false;
        if (S3D && S3D.shake) S3D.shake(0.65);
        if (state && state.status === "running") onState(state);
      }
    });
  }
  function toggleAudioMute() {
    const a = audio();
    if (!a) return;
    const m = a.toggleMute();
    $("btn-audio-mute").textContent = m ? "[M] SFX: OFF" : "[M] SFX: ON";
    if ($("btn-tut-sfx")) $("btn-tut-sfx").textContent = m ? "Audio & Music: OFF" : "Audio & Music: ON";
  }
  let panHint = 0;
  let rendering = false;
  let jumping = false;
  let scanKey = "";
  let mic = null;
  let webcam = null;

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
    if ($("title-screen")) $("title-screen").hidden = next !== "title";
    if ($("fnaf-hud")) $("fnaf-hud").hidden = next === "title" || next === "terminal";
    $("security-stage").hidden = next === "terminal";
    $("terminal-shell").hidden = next !== "terminal";
    $("term-topbar").hidden = next !== "terminal";
    document.body.classList.toggle("game-lock", next !== "terminal");
    $("office-hud").hidden = next !== "office";
    $("cctv-hud").hidden = next !== "cctv";
    $("crt-overlay").hidden = next !== "cctv";
    $("sec-viewport").classList.toggle("cctv-mode", next === "cctv");
    if (next !== "cctv") $("scan-audio").pause();
    if (next === "title" && audio() && audio().setMusicMode) audio().setMusicMode("title");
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
    if (jumping || !["title", "office", "cctv", "terminal"].includes(next)) return;
    applyViewUI(next);
    if (next !== "title") act("/sim/security/view", { view: next });
  }

  function pan(delta) {
    const target = clamp(panHint + delta, -PAN_LIMIT, PAN_LIMIT);
    if (S3D) S3D.panBy(target - panHint);
    panHint = target;
  }

  function toggleDoor(side) {
    const s = sec();
    if (!s || s.power_outage || jumping) return;
    const want = !s[side + "_door_closed"];
    if (audio()) {
      audio().start();
      audio().playDoor(want);
      if (side === "left" && want) audio().notifyLeftDoorClosed();
    }
    act("/sim/security/door", { side, closed: want });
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
    if (audio()) { audio().start(); audio().playCamSwitch(); }
    if (S3D) S3D.setCamera(camId);
    act("/sim/security/camera", { cam_id: camId });
  }

  function renderDefenseBtn(s) {
    const btn = $("btn-cam-defense");
    const cam = s && s.cameras && s.cameras[s.active_cam];
    if (!btn || !cam) return;
    if (cam.layer === "vent") {
      const canSnare = ["VENT_02", "VENT_03", "VENT_04"].includes(s.active_cam);
      const armed = s.vent_snare === s.active_cam;
      btn.disabled = !canSnare || Boolean(s.power_outage);
      btn.classList.toggle("active", armed);
      btn.textContent = !canSnare ? "NO SNARE SLOT" : armed ? "SNARE ACTIVE (CLEAR)" : "SET VENT SNARE";
    } else {
      const cd = Number(s.pulse_cooldown || 0);
      btn.classList.remove("active");
      btn.disabled = Boolean(s.power_outage) || cd > 0;
      btn.textContent = cd > 0 ? "PULSE RECHARGING (" + cd + ")" : "SONIC PULSE (-1% PWR)";
    }
  }

  async function onDefenseClick() {
    const s = sec();
    if (!s) return;
    const cam = s.cameras && s.cameras[s.active_cam];
    if (!cam) return;
    if (audio()) audio().start();
    if (cam.layer === "vent") {
      if (!["VENT_02", "VENT_03", "VENT_04"].includes(s.active_cam)) return;
      const nextSnare = s.vent_snare === s.active_cam ? null : s.active_cam;
      if (audio()) audio().playSnare();
      await act("/sim/security/snare", { cam_id: nextSnare });
    } else {
      if (audio()) audio().playPulse();
      const res = await window.NightShift.api("/sim/security/pulse", "POST", { cam_id: s.active_cam });
      if (res && res.state) {
        const hits = (res.pulse && res.pulse.repelled) || [];
        $("scan-result").textContent = hits.length ? "PULSE REPELLED: " + hits.join(", ") : "PULSE FIRED: ROOM CLEAR";
        window.NightShift.applyState(res.state);
      }
    }
  }

  async function launchNight(n) {
    if (!assetsReady) return;
    titleNight = clamp(Number(n) || 1, 1, 4);
    syncTitleNight();
    prevRampage = false;
    if (audio()) { if (audio().setMusicMode) audio().setMusicMode("game"); audio().start(); audio().muteCall(); }
    clearCallUI();
    if (window.NightShift.stopPlay) window.NightShift.stopPlay();
    callPlayedShift = "";
    const res = await act("/sim/security/night", { night: titleNight });
    if (!res) return;
    setMenuOpen(false);
    applyViewUI("office");
    act("/sim/security/view", { view: "office" });
    if (window.NightShift.startPlay) window.NightShift.startPlay();
    if (state && sec()) renderFnafHud(state, sec());
    startNightCall(titleNight);
  }
  const selectNight = launchNight;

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
      btn.textContent = id.replace("VENT_", "VNT ").replace("_", " ") + (id === s.vent_snare ? " *" : "");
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

  function syncWebcamUI(label, tier) {
    if ($("btn-webcam-toggle")) {
      $("btn-webcam-toggle").classList.toggle("active", Boolean(webcam));
      $("btn-webcam-toggle").textContent = webcam ? "[C] CAM: ON" : "[C] CAM: OFF";
    }
    if ($("btn-tut-webcam")) $("btn-tut-webcam").textContent = webcam ? "Webcam Emotion: ON" : "Webcam Emotion: OFF";
    if ($("hud-emotion")) $("hud-emotion").hidden = !webcam;
    if ($("hud-emo-val") && label) {
      $("hud-emo-val").textContent = label;
      $("hud-emo-val").className = "tier-" + (tier || "good");
    }
  }

  function stopWebcam(note) {
    if (webcam) {
      clearInterval(webcam.timer);
      if (webcam.stream) webcam.stream.getTracks().forEach((t) => t.stop());
      if ($("webcam-video")) $("webcam-video").srcObject = null;
      webcam = null;
    }
    syncWebcamUI("OFF", "good");
    if (note && $("hud-emotion") && $("hud-emo-val")) {
      $("hud-emotion").hidden = false;
      $("hud-emo-val").textContent = note;
      $("hud-emo-val").className = "tier-warning";
      setTimeout(() => {
        if (!webcam && $("hud-emotion")) $("hud-emotion").hidden = true;
      }, 3500);
    }
  }

  async function captureEmotionFrame(session) {
    if (webcam !== session || session.busy || !state || state.status !== "running" || view === "title" || jumping) return;
    const video = $("webcam-video");
    const canvas = $("webcam-canvas");
    if (!video || !canvas || video.readyState < 2 || !video.videoWidth) return;
    session.busy = true;
    try {
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const side = Math.min(vw, vh);
      canvas.width = 224;
      canvas.height = 224;
      canvas.getContext("2d").drawImage(video, (vw - side) / 2, (vh - side) / 2, side, side, 0, 0, 224, 224);
      const dataUrl = canvas.toDataURL("image/jpeg", 0.72);
      const res = await fetch("/sim/security/emotion", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_b64: dataUrl, require_face: true })
      });
      if (webcam !== session) return;
      if (res.status === 503) {
        stopWebcam("MODEL NOT TRAINED");
        return;
      }
      if (!res.ok) return;
      const body = await res.json();
      const emo = body && body.emotion;
      if (emo) {
        const mod = Number(emo.smoothed_modifier || emo.emotion_modifier || 1).toFixed(2) + "x";
        const label = emo.face_detected
          ? (String(emo.emotion || "neutral").toUpperCase() + " " + Math.round((emo.confidence || 0) * 100) + "% (" + mod + ")")
          : ("NO FACE (" + mod + ")");
        syncWebcamUI(label, emo.tier || "good");
      }
      if (body && body.state) window.NightShift.applyState(body.state);
    } catch (err) {
    } finally {
      session.busy = false;
    }
  }

  async function toggleWebcam() {
    if (webcam) {
      stopWebcam();
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      stopWebcam("UNAVAILABLE");
      return;
    }
    const session = { stream: null, timer: 0, busy: false };
    webcam = session;
    syncWebcamUI("STARTING...", "good");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240, facingMode: "user" }, audio: false });
      if (webcam !== session) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      session.stream = stream;
      $("webcam-video").srcObject = stream;
      await $("webcam-video").play();
      syncWebcamUI("SCANNING...", "good");
      session.timer = setInterval(() => captureEmotionFrame(session), 2000);
      setTimeout(() => captureEmotionFrame(session), 600);
    } catch (err) {
      if (webcam === session) stopWebcam("CAM DENIED");
    }
  }

  /* state */
  function renderFnafHud(s, next) {
    if (!s || !next) return;
    const hh = parseInt(String(s.clock || "00:00").split(":")[0], 10) || 0;
    $("fnaf-hour").textContent = (hh === 0 ? "12" : String(hh)) + " AM";
    const live = $("btn-play") && $("btn-play").textContent === "Pause";
    const runTag = s.status !== "running" ? String(s.status).toUpperCase() : s.frozen ? "HOLD" : live ? "LIVE" : "PAUSED";
    $("fnaf-sub").textContent = "NIGHT " + (next.night || 1) + " | " + (s.clock || "00:00") + " | " + runTag;
    document.querySelectorAll("[data-night]").forEach((b) =>
      b.classList.toggle("active", Number(b.dataset.night) === Number(next.night || 1)));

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
    if (open) {
      if ($("controls-panel")) $("controls-panel").hidden = true;
      const onTitle = view === "title";
      $("btn-tut-start").textContent = onTitle ? "Close" : "Resume Shift";
      if ($("btn-tut-restart")) $("btn-tut-restart").hidden = onTitle;
      if ($("btn-tut-title")) $("btn-tut-title").hidden = onTitle;
      if ($("btn-tut-sfx")) $("btn-tut-sfx").textContent = (audio() && audio().isMuted()) ? "Audio & Music: OFF" : "Audio & Music: ON";
      if ($("btn-tut-shader")) $("btn-tut-shader").textContent = "Shader: " + (S3D && S3D.getShader ? S3D.getShader().name : "VHS 1993");
      if ($("btn-tut-webcam")) $("btn-tut-webcam").textContent = webcam ? "Webcam Emotion: ON" : "Webcam Emotion: OFF";
      if (state && $("btn-tut-freeze")) $("btn-tut-freeze").classList.toggle("active", Boolean(state.frozen));
    }
  }

  function onState(s) {
    const next = s && s.security;
    if (!next) return;
    state = s;
    if (mic && s.status !== "running") stopMic();
    if (webcam && s.status !== "running") stopWebcam();
    if (s.status === "survived") {
      const nxt = Math.min(4, Number(next.night || 1) + 1);
      if (nxt > titleNight) {
        titleNight = nxt;
        syncTitleNight();
      }
    }

    $("power-val").textContent = Math.round(next.power_pct) + "%";
    $("power-bar").style.width = clamp(next.power_pct, 0, 100) + "%";
    $("power-bar").classList.toggle("low", next.power_pct <= 25 || Boolean(next.power_outage));

    renderFnafHud(s, next);

    const alerts = units(next).filter((u) => u.at_door).map((u) => {
      const where = String(u.location || u.door).replace(/_/g, " ").toUpperCase();
      return "DOORWAY ALERT: " + u.name + " at " + where;
    });
    if (next.chica_kitchen_heat) alerts.push("KITCHEN AUDIO ALERT: Chica tampering with coolant lines (+heat)");
    const flagged = flaggedMachines().length;
    if (flagged) alerts.push("TERMINAL ALERT: " + flagged + (flagged === 1 ? " machine" : " machines") + " flagged");
    if (next.power_outage) alerts.unshift("POWER OUTAGE: DOORS UNLOCKED");
    if (panicAlert) alerts.unshift("LEFT HALL: RAPID FOOTSTEPS! PRESS Q TO SLAM LEFT DOOR!");
    if (next.foxy_rampage) alerts.unshift("04:00 AM RAMPAGE: NIGHTMARE FOXY RUSHING BOTH DOORS!");
    $("office-alert-strip").textContent = alerts.join(" | ");
    $("office-alert-strip").hidden = alerts.length === 0;

    if (s.tick === 0) {
      prevFoxySlams = Number(next.foxy_slams || 0);
      prevRampage = false;
      if (view !== "title" && audio() && audio().setMusicMode) audio().setMusicMode("game");
      if (next.active_cam && next.cameras && next.cameras[next.active_cam]) {
        const wantLayer = next.cameras[next.active_cam].layer || "floor";
        if (wantLayer !== camLayer) setCamLayer(wantLayer, false);
      }
    }
    renderCameras(next);
    renderDefenseBtn(next);
    updateAudioBanner();

    const nowAlerts = new Set(units(next).filter((u) => u.at_door).map((u) => u.unit_id));
    units(next).forEach((u) => {
      if (u.at_door && !prevDoorAlerts.has(u.unit_id) && audio()) audio().playKnock(u.door);
    });
    prevDoorAlerts = nowAlerts;
    const foxy = next.units && next.units["UNIT-06"];
    if (Number(next.night) === 4 && foxy && foxy.phase !== "inactive" && (foxy.phase === "walking" || foxy.location !== "CAM_05")) {
      if (audio() && audio().notifyFoxySprint) audio().notifyFoxySprint();
    }
    const slams = Number(next.foxy_slams || 0);
    if (slams > prevFoxySlams) {
      if (audio()) {
        audio().playDoorSlamBang(next.foxy_slam_side || "left");
        if (audio().notifyFoxySlam) audio().notifyFoxySlam();
      }
      if (S3D && S3D.shake) S3D.shake(0.55);
    }
    prevFoxySlams = slams;
    const rampaging = Boolean(next.foxy_rampage);
    if (rampaging && !prevRampage && s.status === "running") {
      prevRampage = true;
      if (audio()) {
        audio().start();
        if (audio().setMusicMode) audio().setMusicMode("rampage");
        if (audio().playRampageAlert) {
          audio().playRampageAlert((text, urgent) => {
            const el = $("phone-sub");
            if (!el) return;
            if (!text) {
              el.hidden = true;
              el.classList.remove("urgent");
              el.textContent = "";
            } else {
              el.textContent = text;
              el.classList.toggle("urgent", Boolean(urgent));
              el.hidden = false;
            }
          });
        }
      }
      if (S3D && S3D.shake) S3D.shake(0.85);
    } else if (!rampaging && prevRampage) {
      prevRampage = false;
      if (view !== "title" && audio() && audio().setMusicMode) audio().setMusicMode("game");
    }
    const tLvl = clamp((nowAlerts.size ? 0.7 : 0) + (next.power_pct < 35 ? 0.45 : 0) + (Number(next.noise_aggression || 0) * 0.2), 0, 1);
    if (audio()) audio().setTension(tLvl);
    if (s.status !== "running" && audio()) {
      audio().muteCall();
      prevRampage = false;
      if (audio().setMusicMode) audio().setMusicMode(view === "title" ? "title" : "game");
    }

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
    stopWebcam();
    if (audio()) audio().muteCall();
    prevRampage = false;
    if (audio() && audio().setMusicMode) audio().setMusicMode("game");
    clearCallUI();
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
    if (!assetsReady) return;
    if (e.ctrlKey || e.metaKey || e.altKey || /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName)) return;
    const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    if (!jumping && key === "g") { cycleShader(); e.preventDefault(); return; }
    if (view === "title") {
      unlockTitleAudio();
      if (key === "Escape" && !$("tutorial-modal").hidden) {
        setMenuOpen(false);
        e.preventDefault();
      }
      return;
    }
    if (key === "h") {
      if (!jumping) setMenuOpen($("tutorial-modal").hidden);
      e.preventDefault();
      return;
    }
    if (!jumping && key === "m") {
      toggleAudioMute();
      e.preventDefault();
      return;
    }
    if (!jumping && key === "c") {
      toggleWebcam();
      e.preventDefault();
      return;
    }
    if (!$("tutorial-modal").hidden) {
      if (key === "Escape" || key === "Enter") {
        setMenuOpen(false);
        e.preventDefault();
      } else if (key === " ") {
        $("btn-tut-start").click();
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
    let dotN = 0;
    clearInterval(bootDotTimer);
    bootDotTimer = setInterval(() => {
      dotN = (dotN + 1) % 4;
      if ($("boot-dots")) $("boot-dots").textContent = ".".repeat(dotN);
    }, 420);
    if (window.Security3D) {
      S3D = window.Security3D.create($("security-canvas"), manifest || {}, {
        onSelectScreen: (screen) => switchView(screen),
        onProgress: () => {},
        onReady: (msg) => {
          clearInterval(bootDotTimer);
          bootDotTimer = 0;
          if (!msg || msg === "ready") $("sec-loading").hidden = true;
          else $("sec-loading").textContent = msg;
          assetsReady = true;
          if ($("boot-screen")) $("boot-screen").hidden = true;
          applyViewUI("title");
          syncTitleNight();
          unlockTitleAudio();
        }
      });
    } else {
      clearInterval(bootDotTimer);
      bootDotTimer = 0;
      $("sec-loading").textContent = "3D security module missing";
      assetsReady = true;
      if ($("boot-screen")) $("boot-screen").hidden = true;
      applyViewUI("title");
      syncTitleNight();
      unlockTitleAudio();
    }
    const on = (id, fn) => { const el = $(id); if (el) el.addEventListener("click", fn); };
    document.querySelectorAll("[data-view]").forEach((b) =>
      b.addEventListener("click", () => switchView(b.dataset.view)));
    on("btn-cctv-back", () => switchView("office"));
    on("btn-term-back", () => switchView("office"));
    on("btn-scan-audio", scanActiveCamera);
    on("btn-mic-toggle", toggleMic);
    on("btn-webcam-toggle", toggleWebcam);
    on("btn-tut-webcam", toggleWebcam);
    on("btn-inject-unit", () => act("/sim/security/inject", { unit_id: $("inject-unit").value }));
    on("office-alert-strip", onAlertClick);
    on("btn-help", () => setMenuOpen($("tutorial-modal").hidden));
    on("btn-mute-call", () => {
      if (audio()) audio().muteCall();
      clearCallUI();
    });
    on("btn-audio-mute", toggleAudioMute);
    on("btn-cam-defense", onDefenseClick);
    document.querySelectorAll("[data-night]").forEach((b) =>
      b.addEventListener("click", () => selectNight(b.dataset.night)));
    const tick = () => { if (audio() && audio().playMenuTick) audio().playMenuTick(); };
    syncTitleNight();
    on("btn-tut-shader", cycleShader);
    on("btn-debrief-next", () => {
      if ($("debrief-modal")) {
        $("debrief-modal").hidden = true;
        $("debrief-modal").classList.remove("rolling", "is-fail");
      }
      launchNight(Math.min(4, Number((sec() && sec().night) || titleNight) + 1));
    });
    on("btn-title-new", () => launchNight(1));
    on("btn-title-cont", () => launchNight(titleNight));
    on("title-night-label", () => launchNight(titleNight));
    on("btn-night-prev", () => {
      titleNight = titleNight <= 1 ? 4 : titleNight - 1;
      syncTitleNight();
      unlockTitleAudio();
      tick();
    });
    on("btn-night-next", () => {
      titleNight = titleNight >= 4 ? 1 : titleNight + 1;
      syncTitleNight();
      unlockTitleAudio();
      tick();
    });
    on("btn-title-opt", () => setMenuOpen(true));
    on("btn-tut-restart", () => launchNight((sec() && sec().night) || titleNight));
    on("btn-tut-sfx", toggleAudioMute);
    on("btn-tut-controls-toggle", () => {
      if ($("controls-panel")) $("controls-panel").hidden = !$("controls-panel").hidden;
    });
    on("btn-tut-title", () => {
      stopWebcam();
      stopMic();
      if (window.NightShift.stopPlay) window.NightShift.stopPlay();
      if (audio()) audio().muteCall();
      clearCallUI();
      setMenuOpen(false);
      prevRampage = false;
      applyViewUI("title");
      syncTitleNight();
    });
    document.querySelectorAll(".fnaf-menu-btn").forEach((b) =>
      b.addEventListener("mouseenter", tick));
    on("btn-reset", () => {
      callPlayedShift = "";
      prevRampage = false;
      if (audio()) audio().muteCall();
      if (audio() && audio().setMusicMode) audio().setMusicMode("game");
    });
    on("btn-debrief-reset", () => {
      callPlayedShift = "";
      prevRampage = false;
      if (audio() && audio().setMusicMode) audio().setMusicMode("game");
      setTimeout(() => {
        if (state && state.status === "running" && view !== "title" && callPlayedShift !== state.shift_id) {
          startNightCall((sec() && sec().night) || 1);
        }
      }, 350);
    });
    on("btn-debrief-title", () => {
      if ($("debrief-modal")) {
        $("debrief-modal").hidden = true;
        $("debrief-modal").classList.remove("rolling", "is-fail");
      }
      stopWebcam();
      stopMic();
      if (window.NightShift.stopPlay) window.NightShift.stopPlay();
      if (audio()) audio().muteCall();
      clearCallUI();
      prevRampage = false;
      applyViewUI("title");
      syncTitleNight();
      unlockTitleAudio();
    });
    on("btn-debrief-log-toggle", () => {
      if ($("debrief-log-wrap")) $("debrief-log-wrap").hidden = !$("debrief-log-wrap").hidden;
      tick();
    });
    on("btn-tut-start", () => {
      if (!assetsReady) return;
      setMenuOpen(false);
      if (view === "title") return;
      if (audio()) audio().start();
      if (window.NightShift.startPlay) window.NightShift.startPlay();
      else if (state && state.status === "running" && !state.frozen && $("btn-play").textContent !== "Pause") $("btn-play").click();
      if (state && sec()) renderFnafHud(state, sec());
      if (state && sec() && callPlayedShift !== state.shift_id) startNightCall(sec().night || 1);
    });
    on("btn-tut-step", () => $("btn-step").click());
    on("btn-tut-freeze", () => $("btn-freeze").click());
    on("btn-tut-reset", () => {
      setMenuOpen(false);
      if (audio()) audio().muteCall();
      callPlayedShift = "";
      prevRampage = false;
      if (audio() && audio().setMusicMode) audio().setMusicMode("game");
      $("btn-reset").click();
    });
    on("btn-play", () => {
      setTimeout(() => {
        if (!state || !sec()) return;
        renderFnafHud(state, sec());
        if (view !== "title" && state.status === "running" && $("btn-play").textContent === "Pause" && callPlayedShift !== state.shift_id) {
          startNightCall(sec().night || 1);
        }
      }, 0);
    });
    document.querySelectorAll("[data-cam-layer]").forEach((b) =>
      b.addEventListener("click", () => setCamLayer(b.dataset.camLayer, true)));
    document.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", unlockTitleAudio);
    document.addEventListener("pointermove", unlockTitleAudio, { once: true });
    applyViewUI(view);
    const current = window.NightShift.getState();
    if (current) onState(current);
  }

  window.NightSecurity = { init, onState, onBreach };
})();
