/* NightShift audio_fx.js : procedural WebAudio horror OST, studio SFX clips and neural Phone Guy calls. */
(function () {
  "use strict";

  var BASE = "/assets/voice/";
  var ctx = null, master = null, noiseBuf = null;
  var muted = false, started = false, tension = 0, panic = false;
  var drone = null, panicNodes = null, panicTimer = null, panicCount = 0;
  var airGain = null, musicMode = "game";
  var titleTimer = null, titleStep = 0, titlePad = null;
  var rampageTimer = null, rampageStep = 0, rampagePad = null, rampageSrc = null;
  var callActive = false, callId = 0, callTimers = [], callCbs = {}, hiss = null;
  var panicArmed = false, leftClosed = false, foxySprinting = false, foxySlammed = false, onSprintCb = null, onSlamCb = null;
  var buffers = {}, loading = {}, phoneBus = null, callSrc = null;

  var SCRIPTS = {
    1: [
      { clip: "n1_0.mp3", text: "Uh, hello? Welcome to... hold on, let me read the card here. Welcome to Fazbear Industrial Thermal Operations, Shift One. Management accepts zero liability for sudden servo actuation after midnight. Yeah, legal makes me read that part." },
      { clip: "n1_1.mp3", text: "Anyway, your left monitor runs the security cameras, and the right one runs the coolant pumps and oxygen turbines. Do not let the room hit sixty degrees, or they literally take melted cabling out of your paycheck. Happened to the last guy. Well... mostly the cabling part." },
      { clip: "n1_2.mp3", text: "Oh, and Freddy and Bonnie tend to wander off the stage at night. Nothing to panic about, just... if you hear footsteps close in either hallway, shut the steel blast doors with Q or E, and watch that backup battery until six A.M." },
      { clip: "n1_3.mp3", text: "You will be fine. Probably. Thank you for choosing Fazbear Industrial." }
    ],
    2: [
      { clip: "n2_0.mp3", text: "Hey, welcome back to Shift Two! Honestly, glad to see the chair is not empty tonight. Congratulations on retaining all major limbs, as the handbook says." },
      { clip: "n2_1.mp3", text: "Quick heads up for tonight: Chica likes wandering into the kitchen, and management cut the kitchen camera budget last summer, so you are stuck using the audio threat scanner in there." },
      { clip: "n2_2.mp3", text: "Problem is, the main coolant pipes run right behind that kitchen wall, so if she stays in there banging around, room temp climbs fast. You are cleared to fire the hallway sonic pulse from the floor cams. Legal calls it humane acoustic deterrence. Hang in there." }
    ],
    3: [
      { clip: "n3_0.mp3", text: "Hello? Shift Three! Halfway through the week. Uh, tonight's training tape is supposed to cover Air Duct Containment, so flip your camera map to the Vents layer with Tab." },
      { clip: "n3_1.mp3", text: "Mangle does not even bother with the hallways anymore, she crawls straight through the overhead metal ducts from the backroom. Drop your movable vent snare on nodes two through four to bounce her back around." },
      { clip: "n3_2.mp3", text: "And uh... if you see a dark bear slumped over in Prize Corner? That is Lefty. Keep the room cool and stay quiet on the mic, because once that thing wakes up, it uses both the halls and the vents. Alright... stay quiet." }
    ]
  };
  var N4_INTRO = { clip: "n4_intro.mp3", text: "Hey, hello! Welcome to Shift Four. Peak thermal load tonight on the pumps and turbines, and per the corporate memo, Pirate Cove unit Foxy remains permanently decommissioned and completely offline." };
  var N4_PANIC = { clip: "n4_panic.mp3", text: "WARNING. CONTAINMENT BREACH IN PIRATE COVE. HIGH-VELOCITY MOTION DETECTED IN LEFT CORRIDOR. DROP MONITOR. SEAL LEFT BLAST DOOR IMMEDIATELY. PRESS Q." };
  var N4_RELIEF = [
    { clip: "n4_relief_0.mp3", text: "Impact confirmed on left blast door. Two percent backup power lost. Containment breach temporarily deflected." },
    { clip: "n4_relief_1.mp3", text: "Uh... okay, yeah, definitely not decommissioned. Once Foxy hits a closed door he stops pausing and tries both hallways, and around four A.M. he usually goes completely berserk." },
    { clip: "n4_relief_2.mp3", text: "Just keep your eyes on both doors until six A.M., alright? Good luck, technician." }
  ];
  var N4_RAMPAGE = { clip: "n4_rampage.mp3", text: "CRITICAL ALERT. ZERO FOUR HUNDRED HOURS. UNIT FOXY ENTERING UNCONTAINED DUAL-CORRIDOR RAMPAGE MODE. MAINTAIN BLAST DOOR READINESS." };
  var N4_FAIL = [
    { clip: "n4_fail_0.mp3", text: "Critical breach on left blast door. Containment failed." },
    { clip: "n4_fail_1.mp3", text: "Emergency protocol active. Seal doors immediately." }
  ];

  /* ---------- core helpers ---------- */
  function ensure() {
    if (!ctx) {
      var AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return false;
      ctx = new AC();
      preloadSfx();
      master = ctx.createGain();
      master.gain.value = muted ? 0 : 0.85;
      master.connect(ctx.destination);
      noiseBuf = ctx.createBuffer(1, ctx.sampleRate * 2, ctx.sampleRate);
      var d = noiseBuf.getChannelData(0);
      for (var i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    }
    if (ctx.state === "suspended" && ctx.resume) ctx.resume();
    return true;
  }
  function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
  function panNode(pan) {
    if (!ctx.createStereoPanner) return master;
    var p = ctx.createStereoPanner();
    p.pan.value = clamp(pan || 0, -0.95, 0.95);
    p.connect(master);
    return p;
  }
  function tone(type, f0, f1, dur, vol, dest, t0, lp) {
    var t = t0 == null ? ctx.currentTime : t0;
    var o = ctx.createOscillator(), g = ctx.createGain(), n = o;
    o.type = type;
    o.frequency.setValueAtTime(f0, t);
    if (f1 && f1 !== f0) o.frequency.exponentialRampToValueAtTime(f1, t + dur);
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(Math.max(vol, 0.0002), t + 0.008);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    if (lp) {
      var f = ctx.createBiquadFilter();
      f.type = "lowpass"; f.frequency.setValueAtTime(lp, t);
      o.connect(f); n = f;
    }
    n.connect(g); g.connect(dest || master);
    o.start(t); o.stop(t + dur + 0.05);
  }
  function noise(dur, vol, ftype, freq, q, dest, t0) {
    var t = t0 == null ? ctx.currentTime : t0;
    var s = ctx.createBufferSource(), f = ctx.createBiquadFilter(), g = ctx.createGain();
    s.buffer = noiseBuf;
    f.type = ftype; f.frequency.value = freq; f.Q.value = q || 1;
    g.gain.setValueAtTime(Math.max(vol, 0.0002), t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    s.connect(f); f.connect(g); g.connect(dest || master);
    s.start(t, Math.random() * Math.max(0, 1.9 - dur), dur + 0.05);
  }
  function loopNoise() {
    var s = ctx.createBufferSource();
    s.buffer = noiseBuf; s.loop = true;
    return s;
  }
  function stomp(vol, dest) {
    tone("sine", 92, 30, 0.13, vol, dest);
    noise(0.04, vol * 0.5, "bandpass", 950, 2, dest);
  }
  function distCurve(k) {
    var c = new Float32Array(256);
    for (var i = 0; i < 256; i++) { var x = i / 128 - 1; c[i] = Math.tanh(x * (k || 6)); }
    return c;
  }

  /* ---------- asset loader & cache ---------- */
  function loadClip(name) {
    if (buffers[name]) return Promise.resolve(buffers[name]);
    if (loading[name]) return loading[name];
    if (!ctx || !window.fetch) return Promise.resolve(null);
    loading[name] = fetch(BASE + name).then(function (r) {
      if (!r.ok) throw new Error("http " + r.status);
      return r.arrayBuffer();
    }).then(function (ab) {
      return new Promise(function (resolve, reject) {
        var p = ctx.decodeAudioData(ab, resolve, reject);
        if (p && p.catch) p.catch(reject);
      });
    }).then(function (buf) {
      buffers[name] = buf;
      delete loading[name];
      return buf;
    }).catch(function () {
      delete loading[name];
      return null;
    });
    return loading[name];
  }
  function preloadSfx() {
    ["door_close.wav", "door_open.wav", "foxy_bang.wav", "door_knock.wav", "jumpscare.wav", "six_am_chime.wav", "six_am_cheer.wav", "cheer_0.mp3", "cheer_1.mp3", "cheer_2.mp3"].forEach(function (n) {
      loadClip(n);
    });
  }
  function playBuf(name, vol, pan) {
    if (!ctx) return false;
    var buf = buffers[name];
    if (!buf) { loadClip(name); return false; }
    var s = ctx.createBufferSource(), g = ctx.createGain();
    s.buffer = buf;
    g.gain.value = vol;
    s.connect(g);
    g.connect(pan == null ? master : panNode(pan));
    s.start();
    return true;
  }

  /* ---------- 1993 analog landline telephone filter ---------- */
  function getPhoneBus() {
    if (phoneBus) return phoneBus;
    var input = ctx.createGain(), out = ctx.createGain();
    var hp1 = ctx.createBiquadFilter(), hp2 = ctx.createBiquadFilter();
    var lp1 = ctx.createBiquadFilter(), lp2 = ctx.createBiquadFilter();
    var pk = ctx.createBiquadFilter(), ws = ctx.createWaveShaper(), curve = new Float32Array(1024);
    var comp = ctx.createDynamicsCompressor();
    input.gain.value = 1.35;
    hp1.type = "highpass"; hp1.frequency.value = 330; hp1.Q.value = 1.0;
    hp2.type = "highpass"; hp2.frequency.value = 330; hp2.Q.value = 0.8;
    lp1.type = "lowpass"; lp1.frequency.value = 2400; lp1.Q.value = 1.1;
    lp2.type = "lowpass"; lp2.frequency.value = 2400; lp2.Q.value = 0.8;
    pk.type = "peaking"; pk.frequency.value = 1150; pk.Q.value = 1.6; pk.gain.value = 7.5;
    for (var i = 0; i < curve.length; i++) curve[i] = Math.tanh((i / 512 - 1) * 3.4);
    ws.curve = curve;
    comp.threshold.value = -18; comp.knee.value = 12; comp.ratio.value = 8;
    comp.attack.value = 0.004; comp.release.value = 0.12;
    out.gain.value = 1.08;
    input.connect(hp1); hp1.connect(hp2); hp2.connect(lp1); lp1.connect(lp2); lp2.connect(pk);
    pk.connect(ws); ws.connect(comp); comp.connect(out); out.connect(master);
    var wow = ctx.createOscillator(), wowGain = ctx.createGain();
    wow.type = "sine"; wow.frequency.value = 0.42; wowGain.gain.value = 70;
    wow.connect(wowGain); wowGain.connect(pk.frequency);
    wow.start();
    phoneBus = input;
    return phoneBus;
  }

  /* ---------- mute ---------- */
  function toggleMute() {
    muted = !muted;
    if (ctx && master) master.gain.setTargetAtTime(muted ? 0 : 0.85, ctx.currentTime, 0.02);
    return muted;
  }
  function isMuted() { return muted; }

  /* ---------- OST ---------- */
  function start() {
    if (!ensure() || started) return;
    started = true;
    var dg = ctx.createGain(); dg.gain.value = 0.07;
    var lp = ctx.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 140;
    var o1 = ctx.createOscillator(), o2 = ctx.createOscillator();
    o1.type = "sine"; o1.frequency.value = 41;
    o2.type = "sawtooth"; o2.frequency.value = 42.2;
    o1.connect(lp); o2.connect(lp); lp.connect(dg); dg.connect(master);
    o1.start(); o2.start();
    drone = dg;

    var air = loopNoise(), bp = ctx.createBiquadFilter(), ag = ctx.createGain();
    bp.type = "bandpass"; bp.frequency.value = 300; bp.Q.value = 3.5;
    ag.gain.value = 0.06;
    airGain = ag;
    var lfo = ctx.createOscillator(), lg = ctx.createGain();
    lfo.frequency.value = 0.12; lg.gain.value = 120;
    lfo.connect(lg); lg.connect(bp.frequency);
    air.connect(bp); bp.connect(ag); ag.connect(master);
    air.start(); lfo.start();

    setInterval(function () {
      if (muted || panic || !ctx || musicMode !== "game") return;
      var t = ctx.currentTime;
      tone("sine", 74, 50, 1.6, 0.05, master, t, 400);
      tone("triangle", 187, 181, 2.2, 0.018, master, t + 0.05);
    }, 12000);

    setInterval(function () {
      if (!ctx || muted || tension < 0.25 || musicMode !== "game") return;
      var t = ctx.currentTime, v = clamp(tension, 0, 1) * 0.5;
      tone("sine", 55, 40, 0.14, v, master, t);
      tone("sine", 55, 40, 0.16, v * 0.8, master, t + 0.18);
    }, 750);

    applyMusicMode();
  }

  function stopTitleTheme() {
    if (titleTimer) { clearInterval(titleTimer); titleTimer = null; }
    if (titlePad && ctx) {
      var pd = titlePad; titlePad = null;
      try {
        pd.g.gain.setTargetAtTime(0, ctx.currentTime, 0.1);
        pd.o1.stop(ctx.currentTime + 0.8);
        pd.o2.stop(ctx.currentTime + 0.8);
      } catch (e) {}
    }
    titlePad = null;
  }
  function startTitleTheme() {
    if (!ctx || titleTimer) return;
    var o1 = ctx.createOscillator(), o2 = ctx.createOscillator();
    var lp = ctx.createBiquadFilter(), g = ctx.createGain();
    o1.type = "sine"; o1.frequency.value = 65.41;
    o2.type = "triangle"; o2.frequency.value = 98.0;
    lp.type = "lowpass"; lp.frequency.value = 260;
    g.gain.value = 0.055;
    o1.connect(lp); o2.connect(lp); lp.connect(g); g.connect(master);
    o1.start(); o2.start();
    titlePad = { o1: o1, o2: o2, g: g };
    var notes = [261.63, 311.13, 392.00, 369.99, 261.63, 233.08, 246.94, 196.00];
    function playTitleNote() {
      if (muted || !ctx) return;
      var t = ctx.currentTime;
      var f = notes[titleStep++ % notes.length];
      var p = panNode(Math.sin(titleStep * 0.7) * 0.35);
      tone("triangle", f, f * 0.996, 1.05, 0.075, p, t, 2200);
      tone("sine", f * 2.004, f * 2.0, 0.72, 0.028, p, t);
      if (titleStep % 4 === 1) tone("sine", 130.81, 128.0, 1.4, 0.055, master, t);
    }
    playTitleNote();
    titleTimer = setInterval(playTitleNote, 580);
  }
  function stopRampageTheme() {
    if (rampageTimer) { clearInterval(rampageTimer); rampageTimer = null; }
    if (rampagePad && ctx) {
      var pd = rampagePad; rampagePad = null;
      try {
        pd.g.gain.setTargetAtTime(0, ctx.currentTime, 0.1);
        pd.o1.stop(ctx.currentTime + 0.8);
        pd.o2.stop(ctx.currentTime + 0.8);
        pd.o3.stop(ctx.currentTime + 0.8);
      } catch (e) {}
    }
    rampagePad = null;
  }
  function startRampageTheme() {
    if (!ctx || rampageTimer) return;
    var o1 = ctx.createOscillator(), o2 = ctx.createOscillator(), o3 = ctx.createOscillator();
    var ws = ctx.createWaveShaper(), lp = ctx.createBiquadFilter(), g = ctx.createGain();
    o1.type = "sawtooth"; o1.frequency.value = 55;
    o2.type = "sawtooth"; o2.frequency.value = 58.27;
    o3.type = "sawtooth"; o3.frequency.value = 110.8;
    ws.curve = distCurve(3.5);
    lp.type = "lowpass"; lp.frequency.value = 460;
    g.gain.value = 0.085;
    o1.connect(ws); o2.connect(ws); o3.connect(ws);
    ws.connect(lp); lp.connect(g); g.connect(master);
    o1.start(); o2.start(); o3.start();
    rampagePad = { o1: o1, o2: o2, o3: o3, g: g };
    var rBus = ctx.createWaveShaper(); rBus.curve = distCurve(3.2);
    var rLp = ctx.createBiquadFilter(); rLp.type = "lowpass"; rLp.frequency.value = 2600;
    var rOut = ctx.createGain(); rOut.gain.value = 0.92;
    rBus.connect(rLp); rLp.connect(rOut); rOut.connect(master);
    var bass = [55, 55, 65.41, 110, 73.42, 55, 58.27, 103.83];
    var lead = [440, 0, 466.16, 0, 523.25, 466.16, 440, 622.25];
    function playRampageStep() {
      if (muted || !ctx) return;
      var s = rampageStep++, t = ctx.currentTime;
      tone("sawtooth", bass[s % 8], bass[s % 8] * 0.97, 0.14, 0.22, rBus, t, 520);
      noise(0.03, (s % 2 === 0 ? 0.08 : 0.05), "highpass", 4200, 1.2, master, t);
      if (s % 4 === 0) tone("sine", 132, 34, 0.16, 0.30, master, t);
      if (s % 8 === 0) {
        tone("triangle", 277.18, 270, 0.42, 0.085, rBus, t);
        tone("triangle", 392, 384, 0.36, 0.075, rBus, t);
        noise(0.18, 0.24, "bandpass", 920, 1.4, master, t);
      }
      if (s % 4 === 2) {
        noise(0.11, 0.22, "bandpass", 1600, 1.8, master, t);
        tone("triangle", 195, 95, 0.07, 0.14, rBus, t);
      }
      if (lead[s % 8] > 0) tone("sawtooth", lead[s % 8], lead[s % 8] * 0.99, 0.12, 0.08, rBus, t, 2100);
      if (s % 8 === 4) {
        tone("sawtooth", 880, 868, 0.18, 0.055, rBus, t, 2400);
        tone("sawtooth", 932.33, 920, 0.18, 0.055, rBus, t, 2400);
      }
      if (s % 16 === 12) tone("sawtooth", 420, 780, 0.65, 0.068, master, t, 1450);
    }
    playRampageStep();
    rampageTimer = setInterval(playRampageStep, 185);
  }
  function applyMusicMode() {
    if (!ctx || !started) return;
    var now = ctx.currentTime;
    if (musicMode === "title") {
      stopRampageTheme();
      if (drone) drone.gain.setTargetAtTime(0.0001, now, 0.08);
      if (airGain) airGain.gain.setTargetAtTime(0.0001, now, 0.08);
      startTitleTheme();
    } else if (musicMode === "rampage") {
      stopTitleTheme();
      if (drone) drone.gain.setTargetAtTime(0.015, now, 0.08);
      if (airGain) airGain.gain.setTargetAtTime(0.02, now, 0.08);
      startRampageTheme();
    } else {
      stopTitleTheme(); stopRampageTheme();
      if (drone) drone.gain.setTargetAtTime(panic ? 0.01 : 0.07, now, 0.15);
      if (airGain) airGain.gain.setTargetAtTime(0.06, now, 0.15);
    }
  }
  function setMusicMode(mode) {
    musicMode = (mode === "title" || mode === "rampage") ? mode : "game";
    if (started && ctx) applyMusicMode();
  }
  function setTension(level) { tension = clamp(+level || 0, 0, 1); }
  function klaxonPulse() {
    if (!ctx) return;
    var t = ctx.currentTime;
    tone("sawtooth", 520, 495, 0.28, 0.085, master, t, 1250);
    tone("sawtooth", 390, 372, 0.34, 0.085, master, t + 0.34, 1050);
  }
  function setPanic(on) {
    on = !!on;
    if (on === panic) return;
    panic = on;
    if (!ensure()) return;
    if (on) {
      var bp = ctx.createBiquadFilter(), g = ctx.createGain();
      bp.type = "bandpass"; bp.frequency.value = 900; bp.Q.value = 1;
      g.gain.value = 0.07;
      var a = ctx.createOscillator(), b = ctx.createOscillator();
      a.type = b.type = "sawtooth"; a.frequency.value = 233; b.frequency.value = 247;
      a.connect(bp); b.connect(bp); bp.connect(g); g.connect(master);
      a.start(); b.start();
      panicNodes = { a: a, b: b, g: g };
      if (drone) drone.gain.setTargetAtTime(0.01, ctx.currentTime, 0.02);
      klaxonPulse();
      panicTimer = setInterval(klaxonPulse, 1250);
    } else {
      if (panicTimer) { clearInterval(panicTimer); panicTimer = null; }
      if (panicNodes) {
        var pn = panicNodes; panicNodes = null;
        pn.g.gain.setTargetAtTime(0, ctx.currentTime, 0.03);
        try { pn.a.stop(ctx.currentTime + 0.2); pn.b.stop(ctx.currentTime + 0.2); } catch (e) {}
      }
      if (drone) drone.gain.setTargetAtTime(musicMode === "game" ? 0.07 : musicMode === "rampage" ? 0.015 : 0.0001, ctx.currentTime, 0.3);
    }
  }

  /* ---------- SFX ---------- */
  function playStep(unitKey, inVent, dist, pan) {
    if (!ensure()) return;
    var v = clamp(1 - (dist || 4) / 28, 0.08, 0.85), d = panNode(pan);
    if (inVent) {
      tone("triangle", 360, 340, 0.07, v * 0.6, d);
      tone("triangle", 590, 560, 0.07, v * 0.45, d);
      noise(0.085, v * 0.4, "bandpass", 1700, 6, d);
    } else {
      stomp(v, d);
    }
  }
  function playDoor(closed) {
    if (!ensure()) return;
    if (playBuf(closed ? "door_close.wav" : "door_open.wav", closed ? 0.88 : 0.72, null)) return;
    noise(0.18, 0.35, "bandpass", 2200, 1.8);
    tone("square", 620, 480, 0.06, 0.25, master, null, 1800);
  }
  function playDoorSlamBang(side) {
    if (!ensure()) return;
    var pan = side === "right" ? 0.82 : -0.82;
    if (playBuf("foxy_bang.wav", 1.0, pan)) return;
    var d = panNode(pan), t = ctx.currentTime;
    [[0, 148, 900], [0.17, 231, 1850], [0.4, 376, 2800]].forEach(function (h) {
      tone("triangle", h[1], h[1] * 0.96, 0.5, 0.7, d, t + h[0]);
      noise(0.35, 0.55, "bandpass", h[2], 1.5, d, t + h[0]);
    });
  }
  function playKnock(side) {
    if (!ensure()) return;
    var pan = side === "left" ? -0.75 : side === "right" ? 0.75 : 0;
    if (playBuf("door_knock.wav", 0.88, pan)) return;
    var d = panNode(pan), t = ctx.currentTime;
    [0, 0.24].forEach(function (off) {
      tone("sine", 150, 70, 0.13, 0.5, d, t + off, 500);
      noise(0.08, 0.25, "lowpass", 400, 1, d, t + off);
    });
  }
  function playActivate() {
    if (!ensure()) return;
    var t = ctx.currentTime;
    tone("sawtooth", 130, 430, 0.75, 0.2, master, t, 900);
    noise(0.03, 0.4, "highpass", 2500, 1, master, t + 0.78);
    tone("square", 1800, 1500, 0.03, 0.15, master, t + 0.78);
  }
  function playPulse() { if (ensure()) tone("sine", 880, 210, 0.28, 0.4); }
  function playSnare() {
    if (!ensure()) return;
    tone("square", 1100, 900, 0.09, 0.25, master, null, 3000);
    tone("square", 420, 380, 0.09, 0.25, master, null, 2000);
  }
  function playCamSwitch() {
    if (!ensure()) return;
    noise(0.035, 0.35, "highpass", 1800, 1);
    tone("square", 1200, 1200, 0.03, 0.12);
  }
  function playMenuTick() {
    if (!ensure()) return;
    noise(0.02, 0.16, "bandpass", 2400, 3);
    tone("square", 720, 520, 0.028, 0.09, master, null, 2000);
  }
  function playScare() {
    if (!ensure()) return;
    if (playBuf("jumpscare.wav", 1.15, null)) return;
    var t = ctx.currentTime, ws = ctx.createWaveShaper(), g = ctx.createGain();
    ws.curve = distCurve(8);
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(0.95, t + 0.03);
    g.gain.exponentialRampToValueAtTime(0.0001, t + 1.25);
    ws.connect(g); g.connect(master);
    [[680, 510], [1040, 760], [145, 46]].forEach(function (f) {
      var o = ctx.createOscillator();
      o.type = "sawtooth";
      o.frequency.setValueAtTime(f[0], t);
      o.frequency.exponentialRampToValueAtTime(f[1], t + 1.25);
      o.connect(ws); o.start(t); o.stop(t + 1.3);
    });
    noise(1.2, 0.85, "bandpass", 2100, 1.0);
  }

  /* ---------- Phone Guy ---------- */
  function later(fn, ms, id) {
    var h = setTimeout(function () { if (id === callId && callActive) fn(); }, ms);
    callTimers.push(h);
  }
  function stopHiss() {
    if (hiss && ctx) {
      try { hiss.g.gain.setTargetAtTime(0, ctx.currentTime, 0.03); hiss.s.stop(ctx.currentTime + 0.2); } catch (e) {}
    }
    hiss = null;
  }
  function stopCall(fire) {
    var was = callActive, cbs = callCbs;
    callActive = false; callId++;
    callTimers.forEach(clearTimeout); callTimers = [];
    if (callSrc) {
      try { callSrc.onended = null; callSrc.stop(); } catch (e) {}
      callSrc = null;
    }
    panicArmed = false; leftClosed = false; foxySprinting = false; foxySlammed = false; onSprintCb = null; onSlamCb = null;
    setPanic(false); stopHiss();
    if (phoneBus && ctx) phoneBus.gain.setTargetAtTime(1.35, ctx.currentTime, 0.03);
    if (was && fire && cbs && cbs.onEnd) cbs.onEnd();
  }
  function muteCall() { stopCall(true); }
  function notifyLeftDoorClosed() {
    if (!callActive || !panicArmed) return;
    leftClosed = true;
  }
  function notifyFoxySprint() {
    if (!callActive || foxySprinting) return;
    foxySprinting = true;
    if (onSprintCb) { var fn = onSprintCb; onSprintCb = null; fn(); }
  }
  function notifyFoxySlam() {
    if (!callActive || foxySlammed) return;
    foxySlammed = true;
    if (onSlamCb) { var fn = onSlamCb; onSlamCb = null; fn(); }
  }
  function isCallActive() { return callActive; }

  function say(item, urgent, id, next) {
    if (id !== callId || !callActive) return;
    if (callCbs.onLine) callCbs.onLine(item.text, !!urgent);
    var done = false;
    function fin() {
      if (done) return; done = true;
      later(next, 250, id);
    }
    loadClip(item.clip).then(function (buf) {
      if (id !== callId || !callActive) return;
      if (buf) {
        var bus = getPhoneBus();
        bus.gain.setTargetAtTime(urgent ? 2.45 : 1.35, ctx.currentTime, 0.02);
        callSrc = ctx.createBufferSource();
        callSrc.buffer = buf;
        callSrc.connect(bus);
        callSrc.onended = fin;
        callSrc.start();
        later(fin, Math.ceil(buf.duration * 1000) + 1200, id);
      } else {
        later(fin, item.text.split(/\s+/).length * 290, id);
      }
    });
  }
  function sayAll(lines, urgent, id, done) {
    (function step(i) {
      if (i >= lines.length) return done();
      say(lines[i], urgent, id, function () { step(i + 1); });
    })(0);
  }
  function playTapeInsert(t) {
    tone("triangle", 125, 58, 0.09, 0.28, master, t);
    noise(0.035, 0.28, "bandpass", 2300, 2.2, master, t + 0.02);
    tone("sawtooth", 90, 145, 0.35, 0.06, master, t + 0.14, 480);
    noise(0.04, 0.22, "highpass", 2400, 1.2, master, t + 0.92);
    tone("sine", 980, 980, 0.14, 0.14, master, t + 0.96);
  }
  function playTapeSnap() {
    var t = ctx.currentTime;
    tone("sawtooth", 920, 110, 0.26, 0.26, master, t, 2200);
    noise(0.24, 0.42, "bandpass", 1900, 1.0, master, t);
  }
  function foxySequence(id) {
    var resolved = false, panicStarted = false;
    function resolveRelief() {
      if (resolved || id !== callId || !callActive) return;
      resolved = true;
      onSlamCb = null; panicArmed = false;
      if (callCbs.onFoxySlam) callCbs.onFoxySlam();
      setPanic(false);
      later(function () { sayAll(N4_RELIEF, false, id, muteCall); }, 850, id);
    }
    function startPanic() {
      if (panicStarted || id !== callId || !callActive) return;
      panicStarted = true;
      onSprintCb = null;
      if (callSrc) {
        try { callSrc.onended = null; callSrc.stop(); } catch (e) {}
        callSrc = null;
      }
      playTapeSnap();
      setPanic(true);
      panicArmed = true; leftClosed = false;
      if (callCbs.onPanicStart) callCbs.onPanicStart();
      say(N4_PANIC, true, id, function () {
        if (foxySlammed) return resolveRelief();
        onSlamCb = resolveRelief;
      });
    }
    if (foxySprinting) return startPanic();
    onSprintCb = startPanic;
    say(N4_INTRO, false, id, function () {
      if (foxySprinting) startPanic();
    });
  }
  function playPhoneCall(night, callbacks) {
    stopCall(false);
    if (!ensure()) return;
    callCbs = callbacks || {};
    callActive = true;
    var id = ++callId, t = ctx.currentTime;
    var clips = +night === 4 ? [N4_INTRO, N4_PANIC, N4_RAMPAGE].concat(N4_RELIEF, N4_FAIL) : (SCRIPTS[night] || SCRIPTS[1]);
    clips.forEach(function (item) { loadClip(item.clip); });
    playTapeInsert(t);
    later(function () {
      var s = loopNoise(), hp = ctx.createBiquadFilter(), g = ctx.createGain();
      hp.type = "bandpass"; hp.frequency.value = 1600; hp.Q.value = 1.2; g.gain.value = 0.032;
      s.connect(hp); hp.connect(g); g.connect(master); s.start();
      hiss = { s: s, g: g };
      if (+night === 4) foxySequence(id);
      else sayAll(SCRIPTS[night] || SCRIPTS[1], false, id, muteCall);
    }, 1250, id);
  }
  function playRampageAlert(onLine) {
    if (!ensure()) return;
    if (rampageSrc) {
      try { rampageSrc.onended = null; rampageSrc.stop(); } catch (e) {}
      rampageSrc = null;
    }
    playTapeSnap();
    if (typeof onLine === "function") onLine(N4_RAMPAGE.text, true);
    var cleared = false;
    function clearCaption() {
      if (cleared) return; cleared = true;
      if (typeof onLine === "function") onLine("", false);
    }
    loadClip(N4_RAMPAGE.clip).then(function (buf) {
      if (buf && ctx) {
        var bus = getPhoneBus();
        bus.gain.setTargetAtTime(2.45, ctx.currentTime, 0.02);
        var src = ctx.createBufferSource();
        src.buffer = buf;
        src.connect(bus);
        src.onended = clearCaption;
        rampageSrc = src;
        src.start();
        setTimeout(clearCaption, Math.ceil(buf.duration * 1000) + 600);
      } else {
        setTimeout(clearCaption, 5200);
      }
    });
  }
  function playSixAmChime() {
    if (!ensure()) return;
    stopCall(false); stopTitleTheme(); stopRampageTheme();
    if (drone) drone.gain.setTargetAtTime(0.0001, ctx.currentTime, 0.08);
    if (airGain) airGain.gain.setTargetAtTime(0.0001, ctx.currentTime, 0.08);
    var t = ctx.currentTime + 0.06;
    loadClip("six_am_chime.wav").then(function (buf) {
      if (!ctx) return;
      if (buf) {
        var s = ctx.createBufferSource(), g = ctx.createGain();
        s.buffer = buf; g.gain.value = 0.96;
        s.connect(g); g.connect(master);
        s.start(Math.max(ctx.currentTime + 0.01, t));
      } else {
        var notes = [[0.14, 440.0], [0.84, 349.23], [1.54, 392.0], [2.24, 261.63], [3.32, 261.63], [4.02, 392.0], [4.72, 440.0], [5.42, 349.23]];
        notes.forEach(function (n) {
          tone("triangle", n[1], n[1] * 0.998, 1.5, 0.18, master, t + n[0], 2200);
          tone("sine", n[1] * 2.0, n[1] * 1.996, 0.95, 0.07, master, t + n[0]);
        });
      }
    });
    loadClip("six_am_cheer.wav").then(function (buf) {
      if (!buf || !ctx) return;
      var s = ctx.createBufferSource(), g = ctx.createGain();
      s.buffer = buf; g.gain.value = 0.88;
      s.connect(g); g.connect(master);
      s.start(Math.max(ctx.currentTime + 0.02, t + 2.52));
    });
    var cheerFilter = ctx.createBiquadFilter();
    cheerFilter.type = "bandpass"; cheerFilter.frequency.value = 2100; cheerFilter.Q.value = 0.45;
    var cheerGain = ctx.createGain(); cheerGain.gain.value = 0.72;
    cheerFilter.connect(cheerGain); cheerGain.connect(master);
    var layers = [
      { clip: "cheer_0.mp3", delay: 2.56, rate: 1.14, pan: -0.50, vol: 0.68 },
      { clip: "cheer_1.mp3", delay: 2.64, rate: 1.20, pan: 0.48, vol: 0.64 },
      { clip: "cheer_2.mp3", delay: 2.74, rate: 1.10, pan: -0.15, vol: 0.62 },
      { clip: "cheer_0.mp3", delay: 2.86, rate: 1.26, pan: 0.62, vol: 0.50 },
      { clip: "cheer_1.mp3", delay: 2.98, rate: 1.06, pan: -0.62, vol: 0.46 }
    ];
    layers.forEach(function (L) {
      loadClip(L.clip).then(function (buf) {
        if (!buf || !ctx) return;
        var s = ctx.createBufferSource(), g = ctx.createGain();
        s.buffer = buf;
        s.playbackRate.value = L.rate;
        g.gain.value = L.vol;
        var dest = ctx.createStereoPanner ? (function () { var p = ctx.createStereoPanner(); p.pan.value = L.pan; p.connect(cheerFilter); return p; })() : cheerFilter;
        s.connect(g); g.connect(dest);
        s.start(Math.max(ctx.currentTime + 0.02, t + L.delay));
      });
    });
  }
  function playGameOverStatic() {
    if (!ensure()) return;
    stopCall(false); stopTitleTheme(); stopRampageTheme();
    if (drone) drone.gain.setTargetAtTime(0.0001, ctx.currentTime, 0.08);
    if (airGain) airGain.gain.setTargetAtTime(0.0001, ctx.currentTime, 0.08);
    var t = ctx.currentTime;
    noise(0.55, 0.36, "bandpass", 1900, 0.8, master, t);
    tone("sine", 95, 42, 1.1, 0.18, master, t + 0.15, 300);
  }

  window.NightAudio = {
    start: start, toggleMute: toggleMute, isMuted: isMuted,
    setTension: setTension, setPanic: setPanic,
    playStep: playStep, playDoor: playDoor, playDoorSlamBang: playDoorSlamBang,
    playKnock: playKnock, playActivate: playActivate, playPulse: playPulse,
    playSnare: playSnare, playCamSwitch: playCamSwitch, playScare: playScare,
    playMenuTick: playMenuTick,
    playPhoneCall: playPhoneCall, muteCall: muteCall,
    setMusicMode: setMusicMode, playRampageAlert: playRampageAlert,
    playSixAmChime: playSixAmChime, playGameOverStatic: playGameOverStatic,
    notifyLeftDoorClosed: notifyLeftDoorClosed,
    notifyFoxySprint: notifyFoxySprint, notifyFoxySlam: notifyFoxySlam,
    isCallActive: isCallActive
  };
})();
