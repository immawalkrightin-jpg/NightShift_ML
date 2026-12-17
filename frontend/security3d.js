/* NightShift ML: real-asset 3D security viewer. Needs window.THREE + THREE.GLTFLoader. */
(function () {
  "use strict";

  const EYE = [-0.15, 0.55, -1.02];
  const DOORS = [
    { name: "door2_90", key: "left_door_closed", openOffset: 2.08 },
    { name: "door1_91", key: "right_door_closed", openOffset: 2.08 },
    { name: "vent_door1_92", key: "vent_door_closed", openOffset: 0.76 },
    { name: "vent_door2_89", key: "vent_door_closed", openOffset: 0.76 }
  ];
  const SPOTS = {
    LEFT_DOOR: [5.0, -0.8, -4.75],
    RIGHT_DOOR: [5.0, -0.8, 2.65],
    FRONT_VENT: [7.25, 1.45, -1.61],
    SIDE_VENT: [3.53, -0.79, 2.45]
  };
  const WARNINGS = { LEFT_DOOR: [4.97, 0.9, -3.7], RIGHT_DOOR: [4.97, 0.9, 1.6], FRONT_VENT: [6.3, 1.7, -1.6], SIDE_VENT: [3.53, 0.2, 1.6] };
  const SKY = ["Object_341", "Object_342", "Object_87"];
  const UNIT_SCALE = { unit1: 0.605, unit2: 1.300, unit3: 0.616, unit4: 1.380 };
  const VENT_MULT = { unit1: 0.36, unit2: 0.36, unit3: 0.36, unit4: 0.44 };

  const vec = (v, fallback) => {
    if (Array.isArray(v)) return new THREE.Vector3(v[0], v[1], v[2]);
    if (v && v.x !== undefined) return new THREE.Vector3(v.x, v.y, v.z);
    return new THREE.Vector3().fromArray(fallback || [0, 0, 0]);
  };
  const unitKey = (id) => "unit" + Number((String(id).match(/(\d+)\D*$/) || [])[1]);

  function stripRootTrack(clip) {
    const copy = clip.clone();
    copy.tracks = copy.tracks.filter((tr) => !/Transform_Bn/i.test(tr.name));
    return copy;
  }

  function disposeTree(root) {
    root.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      [].concat(o.material || []).forEach((m) => {
        Object.values(m).forEach((v) => { if (v && v.isTexture) v.dispose(); });
        m.dispose();
      });
      if (o.skeleton) o.skeleton.dispose();
    });
  }

  function makeScreen(screen, ledColor, z, yawOffset) {
    const canvas = document.createElement("canvas");
    canvas.width = 256;
    canvas.height = 192;
    const g = canvas.getContext("2d");
    g.fillStyle = "#080a0d";
    g.fillRect(0, 0, 256, 192);
    g.strokeStyle = "#1b2028";
    g.lineWidth = 10;
    g.strokeRect(5, 5, 246, 182);
    g.fillStyle = "rgba(255,255,255,0.03)";
    g.beginPath();
    g.moveTo(14, 14); g.lineTo(130, 14); g.lineTo(75, 178); g.lineTo(14, 178);
    g.closePath();
    g.fill();
    g.fillStyle = ledColor;
    g.fillRect(230, 172, 6, 4);
    const map = new THREE.CanvasTexture(canvas);
    if (THREE.sRGBEncoding !== undefined) map.encoding = THREE.sRGBEncoding;
    const mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(0.42, 0.27),
      new THREE.MeshBasicMaterial({ map: map, color: 0x909090, toneMapped: false })
    );
    mesh.position.set(0.88, 0.13, z);
    mesh.rotation.order = "YXZ";
    mesh.rotation.set(-0.18, -Math.PI / 2 + (yawOffset || 0), 0);
    mesh.userData.screen = screen;
    return mesh;
  }

  function create(hostEl, manifest, callbacks) {
    manifest = manifest || {};
    const cb = callbacks || {};
    const emit = (name, arg) => { if (cb[name]) cb[name](arg); };
    if (!window.THREE || !THREE.GLTFLoader || !hostEl) {
      emit("onReady", "3D viewer unavailable");
      return {
        update() {}, setView() {}, setCamera() {}, panBy() {},
        playJumpscare(id, done) { if (done) done(); },
        start() {}, stop() {}, destroy() {}
      };
    }

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    if ("outputEncoding" in renderer) renderer.outputEncoding = THREE.sRGBEncoding;
    const canvas = renderer.domElement;
    canvas.style.cssText = "display:block;width:100%;height:100%;touch-action:none";
    hostEl.appendChild(canvas);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(65, 16 / 9, 0.05, 120);
    const clock = new THREE.Clock();
    const eye = vec(EYE);
    const doors = [];
    const units = {};
    let secState = {}, mode = "office", camId = null, jump = null;
    let yaw = 0, targetYaw = 0, raf = 0, dead = false, width = 0, height = 0;

    scene.add(new THREE.AmbientLight(0x3a4d68, 0.65));
    scene.add(new THREE.HemisphereLight(0x4a6080, 0x10141c, 0.75));
    const addPoint = (color, power, range, pos) => {
      const light = new THREE.PointLight(color, power, range);
      if (pos) light.position.fromArray(pos);
      scene.add(light);
      return light;
    };
    const desk = addPoint(0xffd2a0, 2.0, 12, [0.75, 1.45, -1.02]);
    const frontLight = addPoint(0xcbd8e8, 1.4, 14, [4.8, 1.85, -1.0]);
    const torch = addPoint(0xe8eef4, 0, 26);
    const ventLight = addPoint(0xdbe3eb, 0, 8, [8.0, 1.92, -1.62]);
    const warnings = Object.entries(WARNINGS).map(([spot, pos]) => ({ spot: spot, light: addPoint(0xff3b30, 0, 5, pos) }));
    const screens = [
      makeScreen("cctv", "#3a7a4a", -1.30, 0.14),
      makeScreen("terminal", "#3a6ea8", -0.74, -0.14)
    ];
    screens.forEach((s) => scene.add(s));

    const loader = new THREE.GLTFLoader();
    const load = (url, onLoad) => new Promise((resolve, reject) => {
      loader.load(url, (gltf) => {
        if (dead) disposeTree(gltf.scene);
        else onLoad(gltf);
        resolve();
      }, undefined, reject);
    });

    const jobs = [load(manifest.map || "/pizzaria.glb", (gltf) => {
      const root = gltf.scene;
      scene.add(root);
      root.updateMatrixWorld(true);
      const size = new THREE.Vector3();
      root.traverse((o) => {
        if (!o.isMesh) return;
        new THREE.Box3().setFromObject(o).getSize(size);
        if (SKY.includes(o.name) || Math.max(size.x, size.y, size.z) > 55) o.visible = false;
      });
      SKY.forEach((n) => { const o = root.getObjectByName(n); if (o) o.visible = false; });
      DOORS.forEach((d) => {
        const node = root.getObjectByName(d.name);
        if (!node) return;
        const closedY = node.position.y;
        const openY = closedY + d.openOffset;
        node.position.y = openY;
        doors.push({ node: node, key: d.key, closedY: closedY, openY: openY });
      });
    })];

    [1, 2, 3, 4].forEach((n) => {
      const key = "unit" + n;
      jobs.push(load(manifest[key] || "/animatronic_" + n + ".glb", (gltf) => {
        const model = gltf.scene;
        model.updateMatrixWorld(true);
        model.scale.setScalar(UNIT_SCALE[key] || 1);
        model.position.set(0, 0, 0);
        model.traverse((o) => { if (o.isMesh) o.frustumCulled = false; });
        const pivot = new THREE.Group();
        pivot.add(model);
        pivot.visible = false;
        scene.add(pivot);
        const unit = {
          pivot: pivot, model: model, mixer: null, idle: null, walk: null, off: null, wake: null, wakeReverse: false, scare: null,
          pos: new THREE.Vector3(), goalPos: new THREE.Vector3(), goalYaw: 0, goalScale: 1,
          hasPos: false, curPhase: "", walking: false
        };
        const clips = gltf.animations || [];
        if (clips.length) {
          const find = (re) => clips.find((c) => re.test(c.name));
          const idleClip = find(/--idle$/i) || find(/idle/i) || find(/glimpse/i) || clips[0];
          const walkRaw = find(/--charge$/i) || find(/charge$/i);
          const offClip = find(/--shutdownfinalpose$/i) || find(/shutdownfinalpose/i);
          const wakeClip = find(/--shutdown$/i) || find(/--cpu.*revive/i) || find(/revive/i);
          const scareClip = find(/jumpscare(?!.*final)/i) || find(/jumpscare/i) || idleClip;
          unit.mixer = new THREE.AnimationMixer(model);
          unit.model = model;
          unit.idle = unit.mixer.clipAction(stripRootTrack(idleClip));
          unit.walk = walkRaw ? unit.mixer.clipAction(stripRootTrack(walkRaw)) : null;
          unit.off = offClip ? unit.mixer.clipAction(stripRootTrack(offClip)) : null;
          unit.wake = wakeClip ? unit.mixer.clipAction(stripRootTrack(wakeClip)) : null;
          unit.wakeReverse = Boolean(wakeClip && /shutdown/i.test(wakeClip.name));
          unit.scare = unit.mixer.clipAction(stripRootTrack(scareClip));
          unit.idle.play();
        }
        units[key] = unit;
        syncUnits();
      }));
    });

    Promise.allSettled(jobs).then((results) => {
      if (dead) return;
      const failed = results.filter((r) => r.status === "rejected").length;
      emit("onReady", failed ? "3D ready, " + failed + " model(s) failed to load" : "ready");
    });

    const unitList = () => {
      const raw = secState.units || secState.animatronics || [];
      return Array.isArray(raw) ? raw : Object.entries(raw).map(([id, u]) => Object.assign({ id: id }, u));
    };
    const activeCam = () => {
      const cams = secState.cameras || manifest.cameras || {};
      const id = camId || secState.active_cam || "CAM_01";
      return Array.isArray(cams) ? cams.find((c) => (c.cam_id || c.id) === id) : cams[id];
    };

    const aimYaw = (fromVec, toVec) => Math.atan2(toVec.x - fromVec.x, toVec.z - fromVec.z);

    function setUnitPhase(unit, phase) {
      if (!unit || !unit.mixer || unit.curPhase === phase) return;
      unit.curPhase = phase;
      unit.walking = phase === "walking";
      unit.mixer.stopAllAction();
      if (phase === "deactivated" && unit.off) {
        unit.off.reset().setLoop(THREE.LoopRepeat, Infinity);
        unit.off.timeScale = 1;
        unit.off.play();
      } else if (phase === "activating" && unit.wake) {
        unit.wake.reset();
        unit.wake.setLoop(THREE.LoopOnce, 1);
        unit.wake.clampWhenFinished = true;
        if (unit.wakeReverse) {
          unit.wake.timeScale = -1;
          unit.wake.time = unit.wake.getClip().duration;
        } else {
          unit.wake.timeScale = 1;
          unit.wake.time = 0;
        }
        unit.wake.play();
      } else if (phase === "walking" && unit.walk) {
        unit.walk.reset().setLoop(THREE.LoopRepeat, Infinity);
        unit.walk.timeScale = 0.55;
        unit.walk.play();
      } else {
        unit.idle.reset().setLoop(THREE.LoopRepeat, Infinity);
        unit.idle.timeScale = 1;
        unit.idle.play();
      }
    }

    function setGoal(unit, posVec, faceVec, scaleMult, phase, snap) {
      unit.goalPos.copy(posVec);
      unit.goalScale = scaleMult || 1;
      unit.goalYaw = aimYaw(posVec, faceVec);
      const far = !unit.hasPos || unit.pos.distanceTo(posVec) > 12;
      if (snap || far) {
        unit.pos.copy(posVec);
        unit.pivot.position.copy(posVec);
        unit.pivot.rotation.y = unit.goalYaw;
        unit.hasPos = true;
      }
      unit.pivot.scale.setScalar(unit.goalScale);
      unit.pivot.visible = true;
      setUnitPhase(unit, phase || "observing");
    }

    function syncUnits() {
      Object.values(units).forEach((u) => { u.pivot.visible = false; });
      if (jump) {
        const u = units[jump.key];
        if (u) {
          const spot = vec([1.15, -0.82, -1.02]);
          u.pos.copy(spot);
          u.goalPos.copy(spot);
          u.hasPos = true;
          u.goalYaw = aimYaw(spot, eye);
          u.pivot.position.copy(spot);
          u.pivot.rotation.y = u.goalYaw;
          u.pivot.scale.setScalar(1);
          u.goalScale = 1;
          u.pivot.visible = true;
        }
        return;
      }
      const list = unitList();
      if (mode === "office") {
        list.forEach((item) => {
          const key = unitKey(item.id || item.unit_id);
          const u = units[key];
          if (u && SPOTS[item.location]) setGoal(u, vec(SPOTS[item.location]), eye, item.in_vent ? (VENT_MULT[key] || 0.36) : 1, item.phase, true);
        });
        return;
      }
      const cam = activeCam();
      if (mode !== "cctv" || !cam || cam.audio_only) return;
      const isVent = cam.layer === "vent" || String(camId).indexOf("VENT_") === 0;
      const from = vec(cam.pos);
      const here = list.filter((item) =>
        item.location === camId
        || (item.phase === "walking" && (item.from_loc === camId || item.to_loc === camId))
        || (camId === "VENT_01" && item.location === "FRONT_VENT")
        || (camId === "VENT_05" && item.location === "SIDE_VENT")
      );
      here.forEach((item) => {
        const key = unitKey(item.id || item.unit_id);
        const u = units[key];
        if (!u) return;
        const p = item.world_pos ? vec(item.world_pos) : vec(cam.unit_spot, cam.look);
        const walking = item.phase === "walking" && item.target_pos;
        const face = walking ? vec(item.target_pos) : from;
        const sc = (isVent || item.in_vent) ? (VENT_MULT[key] || 0.36) : 1;
        setGoal(u, p, face, sc, item.phase, false);
      });
    }

    function endJumpscare() {
      const done = jump.done;
      const u = units[jump.key];
      jump = null;
      if (u) {
        u.curPhase = "";
        u.walking = false;
        if (u.model) u.model.position.y = 0;
        if (u.mixer) u.mixer.stopAllAction();
      }
      syncUnits();
      if (done) done();
    }

    function frame() {
      raf = requestAnimationFrame(frame);
      const dt = Math.min(clock.getDelta(), 0.05);
      const t = clock.elapsedTime;
      const w = hostEl.clientWidth, h = hostEl.clientHeight;
      if (!w || !h) return;
      if (w !== width || h !== height) {
        width = w;
        height = h;
        renderer.setSize(w, h, false);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
      }
      doors.forEach((d) => {
        const goal = secState[d.key] ? d.closedY : d.openY;
        d.node.position.y += (goal - d.node.position.y) * 0.18;
      });
      Object.values(units).forEach((u) => {
        if (!u.pivot.visible) return;
        if (u.mixer) u.mixer.update(dt);
        if (!jump && u.hasPos) {
          const alpha = Math.min(1, dt * 1.8);
          u.pos.lerp(u.goalPos, alpha);
          u.pivot.position.copy(u.pos);
          let dy = u.goalYaw - u.pivot.rotation.y;
          while (dy > Math.PI) dy -= Math.PI * 2;
          while (dy < -Math.PI) dy += Math.PI * 2;
          u.pivot.rotation.y += dy * Math.min(1, dt * 4.5);
          if (u.model) u.model.position.y = (u.walking && !u.walk) ? Math.abs(Math.sin(t * 5.5)) * 0.04 : 0;
        }
      });

      const occupied = unitList().map((item) => item.location);
      warnings.forEach((l) => {
        l.light.intensity = occupied.includes(l.spot) ? 1.8 * (0.55 + 0.45 * Math.sin(t * 8)) : 0;
      });
      desk.intensity = secState.power_outage ? 0.2 : 2.0;
      frontLight.intensity = secState.power_outage ? 0.15 : 1.4;
      screens.forEach((s) => { s.visible = mode === "office" && !jump; });

      const cam = mode === "cctv" ? activeCam() : null;
      if (mode === "cctv" && (!cam || cam.audio_only)) {
        renderer.setClearColor(0x03060a);
        renderer.clear();
        return;
      }
      renderer.setClearColor(0x05070b);
      if (cam) {
        const wantRatio = 0.55;
        if (renderer.getPixelRatio() !== wantRatio) { renderer.setPixelRatio(wantRatio); canvas.style.imageRendering = "pixelated"; width = 0; }
        if (camera.fov !== 74) { camera.fov = 74; camera.updateProjectionMatrix(); }
        const isVentCam = Boolean(cam && (cam.layer === "vent" || String(camId).indexOf("VENT_") === 0));
        const pos = vec(cam.pos);
        const sweep = isVentCam ? 0 : Math.sin(t * 0.45) * 0.10;
        const dir = vec(cam.look).sub(pos).applyAxisAngle(new THREE.Vector3(0, 1, 0), sweep);
        camera.position.copy(pos);
        camera.lookAt(dir.add(pos));
        torch.position.copy(pos);
        torch.intensity = isVentCam ? 2.6 : 3.2;
        if (isVentCam) {
          const ahead = vec(cam.look).sub(pos).normalize().multiplyScalar(1.5).add(pos);
          ventLight.position.copy(ahead);
          ventLight.distance = 16;
          ventLight.intensity = 2.6;
        } else {
          ventLight.intensity = 0;
        }
      } else {
        const wantRatio = Math.min(window.devicePixelRatio || 1, 2);
        if (renderer.getPixelRatio() !== wantRatio) { renderer.setPixelRatio(wantRatio); canvas.style.imageRendering = "auto"; width = 0; }
        if (camera.fov !== 65) { camera.fov = 65; camera.updateProjectionMatrix(); }
        torch.intensity = 0;
        ventLight.intensity = 0;
        yaw += (targetYaw - yaw) * 0.14;
        const pitch = Math.abs(yaw) < 0.35 ? -0.22 : -0.06;
        camera.position.copy(eye);
        camera.lookAt(eye.x + Math.cos(yaw) * 3, eye.y + pitch, eye.z + Math.sin(yaw) * 3);
      }
      if (jump) {
        const age = (performance.now() - jump.began) / 1000;
        const strobe = Math.floor(age * 16) % 2 === 0;
        warnings.forEach((l) => { l.light.intensity = strobe ? 3 : 0; });
        renderer.setClearColor(strobe ? 0x3a0505 : 0x000000);
        camera.position.x += (Math.random() - 0.5) * 0.08;
        camera.position.y += (Math.random() - 0.5) * 0.08;
        camera.position.z += (Math.random() - 0.5) * 0.08;
      }
      renderer.render(scene, camera);
      if (jump && performance.now() - jump.began >= 1400) endJumpscare();
    }

    function start() {
      if (dead || raf) return;
      clock.getDelta();
      frame();
    }
    function stop() {
      cancelAnimationFrame(raf);
      raf = 0;
    }
    function panBy(delta) {
      targetYaw = Math.max(-1.05, Math.min(1.05, targetYaw + (Number(delta) || 0)));
    }

    const ray = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let drag = null, hovered = null;
    function pick(e) {
      if (mode !== "office" || jump) return null;
      const r = canvas.getBoundingClientRect();
      pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2);
      ray.setFromCamera(pointer, camera);
      const hit = ray.intersectObjects(screens)[0];
      return hit ? hit.object : null;
    }
    function hover(mesh) {
      if (mesh === hovered) return;
      hovered = mesh;
      screens.forEach((s) => s.material.color.setHex(s === mesh ? 0xdfe6ee : 0x909090));
      canvas.style.cursor = mesh ? "pointer" : "default";
      emit("onHoverScreen", mesh ? mesh.userData.screen : null);
    }
    const handlers = {
      pointerdown(e) {
        drag = { x: e.clientX, y: e.clientY, last: e.clientX, moved: 0 };
        canvas.setPointerCapture(e.pointerId);
      },
      pointermove(e) {
        if (drag) {
          drag.moved = Math.max(drag.moved, Math.hypot(e.clientX - drag.x, e.clientY - drag.y));
          if (mode === "office" && !jump) panBy((drag.last - e.clientX) * 0.004);
          drag.last = e.clientX;
        }
        hover(pick(e));
      },
      pointerup(e) {
        const mesh = drag && drag.moved < 6 ? pick(e) : null;
        drag = null;
        if (mesh) emit("onSelectScreen", mesh.userData.screen);
      },
      pointercancel() { drag = null; hover(null); },
      pointerleave() { hover(null); }
    };
    Object.entries(handlers).forEach(([type, fn]) => canvas.addEventListener(type, fn));

    start();

    return {
      update(next) {
        secState = next || {};
        if (secState.active_cam && !camId) camId = secState.active_cam;
        syncUnits();
      },
      setView(view) {
        if (jump) return;
        mode = view;
        hover(null);
        syncUnits();
        if (view === "terminal") stop();
        else start();
      },
      setCamera(id) {
        camId = id;
        syncUnits();
      },
      panBy: panBy,
      playJumpscare(unitId, onDone) {
        if (dead) { if (onDone) onDone(); return; }
        if (jump) endJumpscare();
        mode = "office";
        yaw = targetYaw = 0;
        hover(null);
        jump = { key: unitKey(unitId), done: onDone, began: performance.now() };
        const u = units[jump.key];
        if (u) {
          u.curPhase = "jumpscare";
          u.walking = false;
          if (u.model) u.model.position.y = 0;
          if (u.mixer) {
            u.mixer.stopAllAction();
            u.scare.reset().play();
          }
        }
        syncUnits();
        start();
      },
      start: start,
      stop: stop,
      destroy() {
        if (dead) return;
        dead = true;
        stop();
        jump = null;
        Object.entries(handlers).forEach(([type, fn]) => canvas.removeEventListener(type, fn));
        Object.values(units).forEach((u) => { if (u.mixer) u.mixer.stopAllAction(); });
        disposeTree(scene);
        renderer.dispose();
        renderer.forceContextLoss();
        canvas.remove();
      }
    };
  }

  window.Security3D = { create: create };
})();
