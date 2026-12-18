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
    LEFT_DOOR: [5.05, -0.82, -5.45],
    RIGHT_DOOR: [5.05, -0.82, 3.35],
    FRONT_VENT: [7.75, 1.45, -1.61],
    SIDE_VENT: [3.53, -0.79, 3.00]
  };
  const DOOR_KEY = { LEFT_DOOR: "left_door_closed", RIGHT_DOOR: "right_door_closed", FRONT_VENT: "vent_door_closed", SIDE_VENT: "vent_door_closed" };
  const WARNINGS = { LEFT_DOOR: [4.97, 0.9, -3.7], RIGHT_DOOR: [4.97, 0.9, 1.6], FRONT_VENT: [6.3, 1.7, -1.6], SIDE_VENT: [3.53, 0.2, 1.6] };
  const SKY = ["Object_341", "Object_342", "Object_87"];
  const UNIT_SCALE = { unit1: 0.605, unit2: 1.300, unit3: 0.616, unit4: 1.380, unit5: 0.612, unit6: 0.780 };
  const VENT_MULT = { unit1: 0.36, unit2: 0.36, unit3: 0.36, unit4: 0.44, unit5: 0.36, unit6: 0.36 };
  const EYE_COLOR = { unit1: 0xfff2c8, unit2: 0xff4d6a, unit3: 0xffdb58, unit4: 0xffe680, unit5: 0xff9ec4, unit6: 0xff5500 };

  const vec = (v, fallback) => {
    if (Array.isArray(v)) return new THREE.Vector3(v[0], v[1], v[2]);
    if (v && v.x !== undefined) return new THREE.Vector3(v.x, v.y, v.z);
    return new THREE.Vector3().fromArray(fallback || [0, 0, 0]);
  };
  const unitKey = (id) => "unit" + Number((String(id).match(/(\d+)\D*$/) || [])[1]);

  function stripRootTrack(clip, isScare) {
    const copy = clip.clone();
    const hipScaleDiv = {};
    copy.tracks.forEach((tr) => {
      const m = tr.name.match(/^([^.]*(?:Root_Bn|Hip_Bn|Hips_jnt)[^.]*)\.scale$/i);
      if (m && tr.values.length > 1 && tr.values[1] > 1.2) hipScaleDiv[m[1]] = tr.values[1];
    });
    copy.tracks = copy.tracks.filter((tr) => !/Transform_Bn/i.test(tr.name) && !/(Root_Bn|Hip_Bn|Hips_jnt).*\.scale$/i.test(tr.name));
    let foxyRun = false;
    copy.tracks.forEach((tr) => {
      if (!isScare) {
        const pm = tr.name.match(/^(.+)\.position$/);
        if (pm && hipScaleDiv[pm[1]]) {
          tr.values = new Float32Array(tr.values);
          for (let i = 0; i < tr.values.length; i++) tr.values[i] /= hipScaleDiv[pm[1]];
        }
      }
      if (isScare && /Hip_Bn_02\.position$/i.test(tr.name) && tr.values.length > 1 && tr.values[1] < 0) {
        tr.values = new Float32Array(tr.values);
        for (let i = 0; i + 2 < tr.values.length; i += 3) tr.values[i + 1] += 1.65;
      }
      if (!/Hips_jnt.*\.position$/i.test(tr.name)) return;
      tr.values = new Float32Array(tr.values);
      if (isScare) {
        for (let i = 0; i + 2 < tr.values.length; i += 3) {
          tr.values[i + 1] += 1.60;
          tr.values[i + 2] += 0.85;
        }
      } else {
        let minZ = Infinity, maxZ = -Infinity;
        for (let i = 0; i + 2 < tr.values.length; i += 3) {
          minZ = Math.min(minZ, tr.values[i + 2]);
          maxZ = Math.max(maxZ, tr.values[i + 2]);
        }
        if (maxZ - minZ > 1.0) {
          foxyRun = true;
          const x0 = tr.values[0], y0 = tr.values[1], z0 = tr.values[2];
          for (let i = 0; i + 2 < tr.values.length; i += 3) {
            tr.values[i] = x0;
            tr.values[i + 1] = Math.min(tr.values[i + 1], y0 + 0.055);
            tr.values[i + 2] = z0;
          }
        }
      }
    });
    if (!isScare && foxyRun) {
      const q0 = new THREE.Quaternion(), qk = new THREE.Quaternion();
      copy.tracks.forEach((tr) => {
        if (!/Hips_jnt.*\.quaternion$/i.test(tr.name) || tr.values.length < 4) return;
        tr.values = new Float32Array(tr.values);
        q0.set(tr.values[0], tr.values[1], tr.values[2], tr.values[3]);
        for (let i = 0; i + 3 < tr.values.length; i += 4) {
          qk.set(tr.values[i], tr.values[i + 1], tr.values[i + 2], tr.values[i + 3]);
          qk.copy(q0).slerp(qk, 0.28).normalize();
          tr.values[i] = qk.x;
          tr.values[i + 1] = qk.y;
          tr.values[i + 2] = qk.z;
          tr.values[i + 3] = qk.w;
        }
      });
    }
    if (!isScare && /charge/i.test(clip.name || "")) {
      const q0 = new THREE.Quaternion(), qk = new THREE.Quaternion(), fixQ = new THREE.Quaternion();
      const e0 = new THREE.Euler();
      copy.tracks.forEach((tr) => {
        if (!/Hip_Bn.*\.quaternion$/i.test(tr.name) || tr.values.length < 4) return;
        q0.set(tr.values[0], tr.values[1], tr.values[2], tr.values[3]);
        e0.setFromQuaternion(q0, "YXZ");
        const fixX = e0.x > 0.24 ? -(e0.x - 0.16) : 0;
        const fixZ = Math.abs(e0.z) > 0.18 ? -e0.z * 0.65 : 0;
        if (!fixX && !fixZ) return;
        fixQ.setFromEuler(new THREE.Euler(fixX, 0, fixZ, "YXZ"));
        tr.values = new Float32Array(tr.values);
        for (let i = 0; i + 3 < tr.values.length; i += 4) {
          qk.set(tr.values[i], tr.values[i + 1], tr.values[i + 2], tr.values[i + 3]);
          qk.premultiply(fixQ).normalize();
          tr.values[i] = qk.x;
          tr.values[i + 1] = qk.y;
          tr.values[i + 2] = qk.z;
          tr.values[i + 3] = qk.w;
        }
      });
    }
    return copy;
  }

  function makeEyeTex() {
    const c = document.createElement("canvas");
    c.width = 64;
    c.height = 64;
    const g = c.getContext("2d");
    const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    grad.addColorStop(0, "rgba(255,255,255,1)");
    grad.addColorStop(0.18, "rgba(255,255,255,1)");
    grad.addColorStop(0.45, "rgba(255,255,255,0.55)");
    grad.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = grad;
    g.fillRect(0, 0, 64, 64);
    return new THREE.CanvasTexture(c);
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
        update() {}, setView() {}, setCamera() {}, panBy() {}, setTitleNight() {},
        playJumpscare(id, done) { if (done) done(); },
        start() {}, stop() {}, destroy() {}, shake() {},
        setShader() { return { index: 0, name: "VHS 1993" }; },
        getShader() { return { index: 0, name: "VHS 1993", names: ["VHS 1993", "EYE FOCUS", "NIGHT VISION", "BLOOD NOIR", "CRT CLEAN"] }; }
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
    let shakeUntil = 0;
    const rt = new THREE.WebGLRenderTarget(1, 1, { minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter });
    const focusArr = [new THREE.Vector3(0.5, 0.5, 0), new THREE.Vector3(0.5, 0.5, 0), new THREE.Vector3(0.5, 0.5, 0), new THREE.Vector3(0.5, 0.5, 0)];
    const postScene = new THREE.Scene();
    const postCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const SHADER_NAMES = ["VHS 1993", "EYE FOCUS", "NIGHT VISION", "BLOOD NOIR", "CRT CLEAN"];
    let shaderIdx = 0;
    const postMat = new THREE.ShaderMaterial({
      depthTest: false,
      depthWrite: false,
      uniforms: {
        tDiffuse: { value: rt.texture },
        uTexel: { value: new THREE.Vector2(1 / 800, 1 / 450) },
        uAspect: { value: 16 / 9 },
        uFocus: { value: focusArr },
        uTime: { value: 0 },
        uCctv: { value: 0 },
        uJump: { value: 0 },
        uStatic: { value: 0 },
        uShader: { value: 0 }
      },
      vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }",
      fragmentShader: [
        "varying vec2 vUv;",
        "uniform sampler2D tDiffuse;",
        "uniform vec2 uTexel;",
        "uniform float uAspect;",
        "uniform vec3 uFocus[4];",
        "uniform float uTime;",
        "uniform float uCctv;",
        "uniform float uJump;",
        "uniform float uStatic;",
        "uniform float uShader;",
        "float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }",
        "vec3 filmic(vec3 c) {",
        "  c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14);",
        "  return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));",
        "}",
        "void main() {",
        "  float minD = 1.0;",
        "  for (int i = 0; i < 4; i++) {",
        "    if (uFocus[i].z > 0.5) minD = min(minD, length((vUv - uFocus[i].xy) * vec2(uAspect, 1.0)));",
        "  }",
        "  float blurPx;",
        "  if (uJump > 0.5) blurPx = 0.0;",
        "  else if (minD < 0.99) blurPx = smoothstep(0.06, 0.34, minD) * (uCctv > 0.5 ? 2.5 : 2.2);",
        "  else blurPx = smoothstep(0.22, 0.72, length(vUv - 0.5)) * (uCctv > 0.5 ? 1.4 : 1.0);",
        "  vec3 sharp = texture2D(tDiffuse, vUv).rgb;",
        "  vec3 col = sharp;",
        "  float grain = 0.0;",
        "  float rad = length((vUv - 0.5) * vec2(1.22, 1.04));",
        "  float jf = uJump > 0.5 ? 0.0 : 1.0;",
        "  if (uShader < 0.5) {",
        "    float ca = (0.6 + 2.2 * length(vUv - 0.5)) * uTexel.x * jf;",
        "    float bar = smoothstep(0.025, 0.0, abs(vUv.y - fract(1.0 - uTime * 0.14))) * jf;",
        "    vec2 uv = vUv + vec2(bar * 0.008 * sin(uTime * 60.0), 0.0);",
        "    col = vec3(texture2D(tDiffuse, uv + vec2(ca, 0.0)).r, texture2D(tDiffuse, uv).g, texture2D(tDiffuse, uv - vec2(ca, 0.0)).b);",
        "    float lumv = max(col.r, max(col.g, col.b));",
        "    col = mix(col, col * 1.18, smoothstep(0.55, 0.92, lumv));",
        "    col = filmic(col * 1.12);",
        "    col *= 0.94 + 0.06 * sin(vUv.y * 520.0);",
        "    col *= 1.0 - smoothstep(0.34, 0.94, rad) * (uCctv > 0.5 ? 0.66 : 0.58);",
        "    grain = (hash(vUv * 500.0 + uTime * 37.0) - 0.5) * (uCctv > 0.5 ? 0.07 : 0.045);",
        "  } else if (uShader < 1.5) {",
        "    vec3 blurred = sharp;",
        "    blurred += texture2D(tDiffuse, vUv + vec2(1.0, 0.0) * blurPx * uTexel).rgb;",
        "    blurred += texture2D(tDiffuse, vUv + vec2(-1.0, 0.0) * blurPx * uTexel).rgb;",
        "    blurred += texture2D(tDiffuse, vUv + vec2(0.0, 1.0) * blurPx * uTexel).rgb;",
        "    blurred += texture2D(tDiffuse, vUv + vec2(0.0, -1.0) * blurPx * uTexel).rgb;",
        "    blurred += texture2D(tDiffuse, vUv + vec2(0.707, 0.707) * blurPx * uTexel).rgb;",
        "    blurred += texture2D(tDiffuse, vUv + vec2(-0.707, 0.707) * blurPx * uTexel).rgb;",
        "    blurred += texture2D(tDiffuse, vUv + vec2(0.707, -0.707) * blurPx * uTexel).rgb;",
        "    blurred += texture2D(tDiffuse, vUv + vec2(-0.707, -0.707) * blurPx * uTexel).rgb;",
        "    blurred /= 9.0;",
        "    float lum = max(sharp.r, max(sharp.g, sharp.b));",
        "    col = mix(blurred, sharp * 1.18, smoothstep(0.55, 0.92, lum));",
        "    col = filmic(col * 1.12);",
        "    col *= 1.0 - smoothstep(0.38, 0.96, rad) * (uCctv > 0.5 ? 0.54 : 0.44);",
        "    grain = (hash(vUv * 500.0 + uTime * 37.0) - 0.5) * (uCctv > 0.5 ? 0.055 : 0.025);",
        "  } else if (uShader < 2.5) {",
        "    col = filmic(sharp * 1.12);",
        "    float luma = dot(col, vec3(0.299, 0.587, 0.114));",
        "    col = vec3(0.10, 1.0, 0.30) * pow(luma, 0.82) * 1.45;",
        "    col *= 0.92 + 0.08 * sin(vUv.y * 600.0);",
        "    col *= 1.0 - smoothstep(0.34, 0.94, rad) * 0.62;",
        "    grain = (hash(vUv * 500.0 + uTime * 37.0) - 0.5) * 0.065;",
        "  } else if (uShader < 3.5) {",
        "    col = filmic(sharp * 1.12);",
        "    float luma = dot(col, vec3(0.299, 0.587, 0.114));",
        "    vec3 mono = vec3(pow(luma, 1.25));",
        "    float redMask = smoothstep(0.14, 0.38, col.r - max(col.g, col.b));",
        "    col = mix(mono, col, redMask);",
        "    col *= 1.0 - smoothstep(0.26, 0.90, rad) * 0.80;",
        "    grain = (hash(vUv * 500.0 + uTime * 37.0) - 0.5) * (uCctv > 0.5 ? 0.055 : 0.025);",
        "  } else {",
        "    col = filmic(sharp * 1.12);",
        "    col *= 1.0 - smoothstep(0.38, 0.96, rad) * 0.28;",
        "  }",
        "  if (uStatic > 0.01) {",
        "    float band = step(0.82, fract(sin(floor(vUv.y * 90.0) * 12.9898 + floor(uTime * 24.0) * 78.233) * 43758.5453));",
        "    float st = (fract(sin(dot(vUv * 420.0 + uTime * 91.0, vec2(12.9898, 78.233))) * 43758.5453)) * uStatic * (0.45 + 0.55 * band);",
        "    col = mix(col, vec3(st + 0.12), clamp(uStatic * 0.65, 0.0, 0.7));",
        "  }",
        "  gl_FragColor = vec4(clamp(col + grain, 0.0, 1.0), 1.0);",
        "}"
      ].join("\n")
    });
    const postQuad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), postMat);
    postScene.add(postQuad);
    let secState = {}, mode = "title", camId = null, jump = null;
    let titleState = { who: "unit1", twitching: false, nextFlip: 0, twitchYaw: 0, twitchRoll: 0 };
    const TITLE_HERO = { 1: "unit1", 2: "unit5", 3: "unit3", 4: "unit6" };
    const TITLE_POOL = ["unit1", "unit2", "unit3", "unit4", "unit5", "unit6"];
    let titleNight = 1;
    let mapRoot = null;
    let yaw = 0, targetYaw = 0, raf = 0, dead = false, width = 0, height = 0;
    const tmpA = new THREE.Vector3(), tmpB = new THREE.Vector3(), tmpC = new THREE.Vector3();
    const tmpQ1 = new THREE.Quaternion(), tmpQ2 = new THREE.Quaternion(), tmpQ3 = new THREE.Quaternion();

    scene.add(new THREE.AmbientLight(0x0a1018, 0.08));
    scene.add(new THREE.HemisphereLight(0x162234, 0x030406, 0.14));
    scene.fog = new THREE.FogExp2(0x020407, 0.062);
    const addPoint = (color, power, range, pos) => {
      const light = new THREE.PointLight(color, power, range);
      if (pos) light.position.fromArray(pos);
      scene.add(light);
      return light;
    };
    const desk = addPoint(0xffa95c, 1.55, 8.5, [0.75, 1.40, -1.02]);
    const frontLight = addPoint(0x5c7ea0, 0.38, 9.5, [4.8, 1.85, -1.0]);
    const torch = new THREE.SpotLight(0xdce8f4, 0, 24, 0.56, 0.72, 1.5);
    scene.add(torch);
    scene.add(torch.target);
    const ventLight = addPoint(0xdbe3eb, 0, 8, [8.0, 1.92, -1.62]);
    const warnings = Object.entries(WARNINGS).map(([spot, pos]) => ({ spot: spot, light: addPoint(0xff3b30, 0, 5, pos) }));
    const jumpLight = addPoint(0xffe0c8, 0, 8, [1.2, 1.35, -1.02]);
    const screens = [
      makeScreen("cctv", "#3a7a4a", -1.30, 0.14),
      makeScreen("terminal", "#3a6ea8", -0.74, -0.14)
    ];
    screens.forEach((s) => scene.add(s));

    const loader = new THREE.GLTFLoader();
    let loadedCount = 0;
    const totalJobs = 7;
    emit("onProgress", { done: 0, total: totalJobs });
    const load = (url, onLoad) => new Promise((resolve, reject) => {
      loader.load(url, (gltf) => {
        if (dead) disposeTree(gltf.scene);
        else onLoad(gltf);
        loadedCount++;
        emit("onProgress", { done: loadedCount, total: totalJobs });
        resolve();
      }, undefined, (err) => {
        loadedCount++;
        emit("onProgress", { done: loadedCount, total: totalJobs });
        reject(err);
      });
    });

    const jobs = [load(manifest.map || "/pizzaria.glb", (gltf) => {
      const root = gltf.scene;
      scene.add(root);
      mapRoot = root;
      root.updateMatrixWorld(true);
      const size = new THREE.Vector3();
      root.traverse((o) => {
        if (!o.isMesh) return;
        [].concat(o.material || []).forEach((m) => {
          if (m && m.emissiveIntensity !== undefined) m.emissiveIntensity = /exit/i.test(o.name) ? 0.35 : 0.05;
        });
        new THREE.Box3().setFromObject(o).getSize(size);
        if (SKY.includes(o.name) || Math.max(size.x, size.y, size.z) > 55) o.visible = false;
        if ([].concat(o.material || []).some((m) => m && (m.name === "CUSTOM_NIGHT_TEXTURESOMC_LINE3_5" || (m.transparent && m.opacity < 0.1)))) o.visible = false;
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

    [1, 2, 3, 4, 5, 6].forEach((n) => {
      const key = "unit" + n;
      jobs.push(load(manifest[key] || "/animatronic_" + n + ".glb", (gltf) => {
        const model = gltf.scene;
        model.updateMatrixWorld(true);
        model.scale.setScalar(UNIT_SCALE[key] || 1);
        model.position.set(0, 0, 0);
        let headBone = null;
        const eyeBones = [];
        model.traverse((o) => {
          if (o.isMesh) {
            o.frustumCulled = false;
            [].concat(o.material || []).forEach((m) => {
              if (m && m.name && /eye/i.test(m.name) && m.emissive) {
                m.emissive = new THREE.Color(EYE_COLOR[key]);
                m.emissiveIntensity = 0.06;
              }
            });
          }
          if (!headBone && /^(Head_Bn_|Head_jnt_)/i.test(o.name)) headBone = o;
          if (/^(L_Eye_Bn_|R_Eye_Bn_|L_Eye_jnt_|R_Eye_jnt_)/i.test(o.name) && !/end/i.test(o.name)) {
            if (key !== "unit3" || /^L_Eye_/i.test(o.name)) eyeBones.push(o);
          }
        });
        const eyeTex = makeEyeTex();
        const eyeSprites = eyeBones.map(() => {
          const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
            map: eyeTex,
            color: EYE_COLOR[key],
            blending: THREE.AdditiveBlending,
            depthWrite: false,
            depthTest: true,
            fog: false,
            toneMapped: false,
            transparent: true,
            opacity: 0.95
          }));
          sprite.visible = false;
          scene.add(sprite);
          return sprite;
        });
        const eyeLight = new THREE.PointLight(EYE_COLOR[key], 0, 2.2);
        scene.add(eyeLight);
        const pivot = new THREE.Group();
        pivot.add(model);
        pivot.visible = false;
        scene.add(pivot);
        const unit = {
          pivot: pivot, model: model, mixer: null, idle: null, walk: null, off: null, wake: null, wakeReverse: false, scare: null, twitch: null,
          pos: new THREE.Vector3(), goalPos: new THREE.Vector3(), goalYaw: 0, goalScale: 1,
          hasPos: false, curPhase: "", walking: false,
          key: key,
          walkRate: key === "unit6" ? 1.0 : key === "unit4" ? 0.58 : 0.28,
          stepHalf: 0.65,
          headBone: headBone,
          eyeBones: eyeBones,
          eyeSprites: eyeSprites,
          eyeLight: eyeLight,
          eyeTex: eyeTex,
          lastStepIdx: -1,
          pathQueue: [],
          edgeKey: "",
          edgeTo: "",
          liveSpeed: 1.10,
          atDoor: false,
          doorKey: "",
          inVent: false,
          moving: false,
          restPhase: "observing",
          restFace: new THREE.Vector3(),
          officeStepTimer: 0
        };
        const clips = gltf.animations || [];
        if (clips.length) {
          const find = (re) => clips.find((c) => re.test(c.name));
          const idleClip = find(/--idle$/i) || find(/hallway_idle_rig/i) || find(/idle/i) || find(/glimpse/i) || clips[0];
          const walkRaw = find(/--charge_old$/i) || find(/hallway_run/i) || find(/--charge$/i) || find(/charge/i) || find(/run/i);
          const offClip = find(/--shutdownfinalpose$/i) || find(/shutdownfinalpose/i);
          const wakeClip = find(/--shutdown$/i) || find(/--cpu.*revive/i) || find(/revive/i);
          const scareClip = find(/jumpscare(?!.*final)/i) || find(/jumpscare/i) || idleClip;
          const twitchClip = find(/--haywire$/i) || find(/--shocked$/i) || find(/--glimpse/i);
          unit.mixer = new THREE.AnimationMixer(model);
          unit.model = model;
          unit.idle = unit.mixer.clipAction(stripRootTrack(idleClip));
          unit.walk = walkRaw ? unit.mixer.clipAction(stripRootTrack(walkRaw)) : null;
          unit.stepHalf = key === "unit6" ? 0.36 : (walkRaw ? Math.max(0.14, walkRaw.duration / 2) : 0.65);
          unit.off = offClip ? unit.mixer.clipAction(stripRootTrack(offClip)) : null;
          unit.wake = wakeClip ? unit.mixer.clipAction(stripRootTrack(wakeClip)) : null;
          unit.wakeReverse = Boolean(wakeClip && /shutdown/i.test(wakeClip.name));
          unit.scare = unit.mixer.clipAction(stripRootTrack(scareClip, true));
          unit.twitch = twitchClip ? unit.mixer.clipAction(stripRootTrack(twitchClip)) : null;
          unit.idle.play();
        }
        units[key] = unit;
        syncTrackers();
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

    const isDoorShut = (doorKey) => {
      if (!doorKey || !secState[doorKey]) return false;
      const d = doors.find((x) => x.key === doorKey);
      return !d || d.node.position.y <= d.closedY + (d.openY - d.closedY) * 0.45;
    };

    function setUnitPhase(unit, phase) {
      if (!unit || !unit.mixer || unit.curPhase === phase) return;
      unit.curPhase = phase;
      unit.walking = phase === "walking";
      if (phase === "activating" && window.NightAudio && window.NightAudio.playActivate) window.NightAudio.playActivate();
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
        unit.walk.timeScale = unit.walkRate;
        unit.walk.play();
      } else {
        unit.idle.reset().setLoop(THREE.LoopRepeat, Infinity);
        unit.idle.timeScale = phase === "at_door" ? 0.65 : 0.22;
        unit.idle.play();
      }
    }

    function syncTrackers() {
      unitList().forEach((item) => {
        const u = units[unitKey(item.id || item.unit_id)];
        if (!u) return;
        if (item.phase === "inactive") {
          u.pathQueue = [];
          u.edgeKey = "";
          u.edgeTo = "";
          u.hasPos = false;
          u.moving = false;
          u.atDoor = false;
          return;
        }
        u.inVent = Boolean(item.in_vent);
        u.atDoor = Boolean(item.at_door || item.phase === "at_door");
        u.restPhase = item.phase || "observing";
        if (item.phase === "walking" && Array.isArray(item.walk_path) && item.walk_path.length >= 2) {
          const eKey = (item.from_loc || "") + "->" + (item.to_loc || "");
          if (u.edgeKey !== eKey) {
            const pts = item.walk_path.map((pt) => vec(pt));
            const segLens = [];
            let totalLen = 0;
            for (let i = 0; i < pts.length - 1; i++) {
              const l = pts[i].distanceTo(pts[i + 1]);
              segLens.push(l);
              totalLen += l;
            }
            u.edgeKey = eKey;
            u.edgeTo = item.to_loc || "";
            u.liveSpeed = Math.max(u.key === "unit6" ? 2.15 : 0.32, totalLen / (Math.max(1, item.walk_ticks || 3) * 3.5));
            const prog = Math.max(0, Math.min(1, Number(item.walk_progress) || 0));
            if (prog > 0.05 && totalLen > 0) {
              let remain = prog * totalLen;
              let idx = 0;
              while (idx < segLens.length - 1 && remain > segLens[idx]) {
                remain -= segLens[idx];
                idx++;
              }
              const f = segLens[idx] > 0 ? Math.min(1, remain / segLens[idx]) : 0;
              u.pos.lerpVectors(pts[idx], pts[idx + 1], f);
              u.pathQueue = pts.slice(idx + 1);
            } else {
              u.pos.copy(pts[0]);
              u.pathQueue = pts.slice(1);
            }
            u.hasPos = true;
            u.moving = u.pathQueue.length > 0;
            if (u.pathQueue.length) {
              if (Math.hypot(u.pathQueue[0].x - u.pos.x, u.pathQueue[0].z - u.pos.z) > 0.02) {
                u.goalYaw = aimYaw(u.pos, u.pathQueue[0]);
                u.pivot.rotation.y = u.goalYaw;
              }
            }
          }
        } else {
          const goal = item.world_pos ? vec(item.world_pos) : (SPOTS[item.location] ? vec(SPOTS[item.location]) : u.pos.clone());
          if (u.edgeTo === item.location && u.pathQueue.length > 0 && u.pos.distanceTo(goal) < 3.5) {
            u.pathQueue[u.pathQueue.length - 1] = goal.clone();
            u.edgeKey = "";
          } else {
            u.pos.copy(goal);
            u.goalPos.copy(goal);
            u.pathQueue = [];
            u.edgeKey = "";
            u.edgeTo = item.location || "";
            u.hasPos = true;
            u.moving = false;
            u.pivot.position.copy(goal);
          }
        }
      });
    }

    function syncUnits() {
      const prevVis = {};
      Object.entries(units).forEach(([k, u]) => {
        prevVis[k] = u.pivot.visible;
        u.pivot.visible = false;
        u.doorKey = "";
      });
      if (jump) {
        const u = units[jump.key];
        if (u) {
          const spot = vec([0, 0, 0]);
          u.pos.copy(spot);
          u.goalPos.copy(spot);
          u.hasPos = true;
          u.goalYaw = 0;
          u.pivot.position.copy(spot);
          u.pivot.rotation.y = u.goalYaw;
          u.pivot.scale.setScalar(1);
          u.goalScale = 1;
          u.pivot.visible = true;
        }
        return;
      }
      if (mode === "title") return;
      const list = unitList();
      if (mode === "office") {
        list.forEach((item) => {
          const key = unitKey(item.id || item.unit_id);
          const u = units[key];
          if (!u || item.phase === "inactive" || !SPOTS[item.location]) return;
          const dk = DOOR_KEY[item.location] || "";
          u.doorKey = dk;
          const spot = vec(SPOTS[item.location]);
          u.pos.copy(spot);
          u.pivot.position.copy(spot);
          u.restFace.copy(eye);
          u.goalYaw = aimYaw(spot, eye);
          u.pivot.rotation.y = u.goalYaw;
          u.pivot.scale.setScalar(item.in_vent ? (VENT_MULT[key] || 0.36) : 1);
          u.hasPos = true;
          u.moving = false;
          u.pathQueue = [];
          u.pivot.visible = !isDoorShut(dk);
          setUnitPhase(u, item.phase === "walking" ? "observing" : (item.phase || "at_door"));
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
        || (camId === "CAM_01" && item.location === "LEFT_DOOR")
        || (camId === "CAM_02" && item.location === "RIGHT_DOOR")
        || (camId === "VENT_01" && item.location === "FRONT_VENT")
        || (camId === "VENT_05" && item.location === "SIDE_VENT")
      );
      here.forEach((item) => {
        const key = unitKey(item.id || item.unit_id);
        const u = units[key];
        if (!u || item.phase === "inactive") return;
        if (!u.hasPos) {
          u.pos.copy(item.world_pos ? vec(item.world_pos) : vec(cam.unit_spot, cam.look));
          u.hasPos = true;
        }
        u.restFace.copy(from);
        u.pivot.scale.setScalar((isVent || item.in_vent) ? (VENT_MULT[key] || 0.36) : 1);
        u.pivot.position.copy(u.pos);
        if (!prevVis[key]) {
          if (!u.moving) u.goalYaw = aimYaw(u.pos, u.restFace);
          u.pivot.rotation.y = u.goalYaw;
        }
        u.pivot.visible = true;
        if (!u.moving) setUnitPhase(u, u.restPhase === "walking" ? "observing" : u.restPhase);
      });
    }

    function endJumpscare() {
      const done = jump.done;
      camera.near = 0.05;
      camera.updateProjectionMatrix();
      jumpLight.position.set(1.2, 1.35, -1.02);
      postMat.uniforms.uStatic.value = 0.0;
      if (mapRoot) mapRoot.visible = true;
      jumpLight.intensity = 0;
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
        const ratio = renderer.getPixelRatio();
        const rw = Math.max(1, Math.floor(w * ratio)), rh = Math.max(1, Math.floor(h * ratio));
        if (rt.width !== rw || rt.height !== rh) {
          rt.setSize(rw, rh);
          postMat.uniforms.uTexel.value.set(1 / rw, 1 / rh);
        }
      }
      postMat.uniforms.uAspect.value = w / h;
      doors.forEach((d) => {
        const goal = secState[d.key] ? d.closedY : d.openY;
        d.node.position.y += (goal - d.node.position.y) * 0.18;
      });
      if (jump) {
        const ju = units[jump.key];
        if (ju && ju.mixer && ju.pivot.visible) ju.mixer.update(dt);
      } else if (mode !== "title") {
        Object.values(units).forEach((u) => {
          if (u.hasPos && u.pathQueue.length) {
            const speed = u.liveSpeed || (u.inVent ? 0.90 : u.key === "unit6" ? 1.85 : 1.10);
            const nextPt = u.pathQueue[0];
            const dx = nextPt.x - u.pos.x, dy = nextPt.y - u.pos.y, dz = nextPt.z - u.pos.z;
            const d = Math.hypot(dx, dy, dz);
            if (d <= speed * dt + 0.04) {
              u.pos.copy(nextPt);
              u.pathQueue.shift();
            } else {
              const f = (speed * dt) / d;
              u.pos.set(u.pos.x + dx * f, u.pos.y + dy * f, u.pos.z + dz * f);
              if (Math.hypot(dx, dz) > 0.02) u.goalYaw = Math.atan2(dx, dz);
            }
            u.moving = u.pathQueue.length > 0;
            if (u.pivot.visible) u.pivot.position.copy(u.pos);
          } else if (u.hasPos) {
            u.moving = false;
          }
          if (mode === "office" && u.pivot.visible && u.doorKey && isDoorShut(u.doorKey)) u.pivot.visible = false;
          if (!u.pivot.visible) return;
          if (u.mixer) u.mixer.update(dt);
          if (u.hasPos) {
            if (u.moving) {
              setUnitPhase(u, "walking");
              const idx = u.walk ? Math.floor(u.walk.time / u.stepHalf) : Math.floor(t / 0.68);
              if (idx !== u.lastStepIdx) {
                u.lastStepIdx = idx;
                if (window.NightAudio && window.NightAudio.playStep) {
                  const dist = camera.position.distanceTo(u.pos);
                  const pan = Math.max(-0.9, Math.min(0.9, (u.pos.z - EYE[2]) / 6));
                  window.NightAudio.playStep(u.key, u.inVent, dist, pan);
                }
              }
            } else {
              u.lastStepIdx = -1;
              u.goalYaw = aimYaw(u.pos, u.restFace);
              setUnitPhase(u, u.restPhase === "walking" ? "observing" : u.restPhase);
            }
            let dyaw = u.goalYaw - u.pivot.rotation.y;
            while (dyaw > Math.PI) dyaw -= Math.PI * 2;
            while (dyaw < -Math.PI) dyaw += Math.PI * 2;
            u.pivot.rotation.y += dyaw * Math.min(1, dt * 7.5);
            if (u.model) u.model.position.y = (u.moving && !u.walk) ? Math.abs(Math.sin(t * 5.2)) * 0.04 : 0;
          }
        });
      }

      if (!jump && mode !== "title") {
        const seen = Object.values(units).filter((u) => u.pivot.visible && !u.inVent && !u.atDoor);
        for (let i = 0; i < seen.length; i++) {
          for (let j = i + 1; j < seen.length; j++) {
            const a = seen[i], b = seen[j];
            const sx = a.pivot.position.x - b.pivot.position.x;
            const sz = a.pivot.position.z - b.pivot.position.z;
            const dist = Math.hypot(sx, sz);
            if (dist >= 0.85) continue;
            const push = (0.85 - dist) * 0.5;
            const nx = dist < 0.01 ? 1 : sx / dist;
            const nz = dist < 0.01 ? 0 : sz / dist;
            a.pivot.position.x += nx * push;
            a.pivot.position.z += nz * push;
            b.pivot.position.x -= nx * push;
            b.pivot.position.z -= nz * push;
          }
        }
      }

      if (mode === "office" && !jump && window.NightAudio && window.NightAudio.playStep) {
        Object.values(units).forEach((u) => {
          if (!u.hasPos || !u.moving || u.pivot.visible) return;
          const dist = eye.distanceTo(u.pos);
          if (dist > 18) return;
          u.officeStepTimer += dt;
          if (u.officeStepTimer >= (u.key === "unit6" ? 0.28 : 0.72)) {
            u.officeStepTimer = 0;
            const pan = Math.max(-0.9, Math.min(0.9, (u.pos.z - EYE[2]) / 6));
            window.NightAudio.playStep(u.key, u.inVent, dist, pan);
          }
        });
      }

      const occupied = unitList().map((item) => item.location);
      warnings.forEach((l) => {
        l.light.intensity = occupied.includes(l.spot) ? 1.8 * (0.55 + 0.45 * Math.sin(t * 8)) : 0;
      });
      const flicker = 1.45 + 0.12 * Math.sin(t * 17) * Math.sin(t * 3.7);
      desk.intensity = secState.power_outage ? 0.08 : flicker;
      frontLight.intensity = secState.power_outage ? 0.0 : 0.38;
      screens.forEach((s) => { s.visible = mode === "office" && !jump; });

      const cam = mode === "cctv" ? activeCam() : null;
      if (mode === "cctv" && (!cam || cam.audio_only)) {
        renderer.setClearColor(0x03060a);
        renderer.setRenderTarget(null);
        renderer.clear();
        return;
      }
      renderer.setClearColor(0x05070b);
      if (!jump && mode === "title") {
        const titleRatio = Math.min(window.devicePixelRatio || 1, 2);
        if (renderer.getPixelRatio() !== titleRatio) { renderer.setPixelRatio(titleRatio); canvas.style.imageRendering = "auto"; width = 0; }
        if (mapRoot) mapRoot.visible = false;
        screens.forEach((s) => { s.visible = false; });
        Object.values(units).forEach((u) => { u.pivot.visible = false; });
        const heroKey = TITLE_HERO[titleNight] || "unit1";
        if (t >= titleState.nextFlip) {
          if (titleState.twitching) {
            titleState.who = units[heroKey] ? heroKey : "unit1";
            titleState.twitching = false;
            titleState.nextFlip = t + 2.0 + Math.random() * 2.2;
          } else {
            const loaded = TITLE_POOL.filter((k) => Boolean(units[k]));
            const others = loaded.filter((k) => k !== heroKey);
            const pickFrom = (others.length && Math.random() < 0.8) ? others : (loaded.length ? loaded : ["unit1"]);
            titleState.who = pickFrom[Math.floor(Math.random() * pickFrom.length)];
            titleState.twitching = true;
            titleState.twitchYaw = (Math.random() > 0.5 ? 1 : -1) * (0.16 + Math.random() * 0.16);
            titleState.twitchRoll = (Math.random() - 0.5) * 0.28;
            titleState.nextFlip = t + 0.22 + Math.random() * 0.16;
          }
        }
        const tu = units[titleState.who] || units[heroKey] || units.unit1;
        if (tu) {
          tu.pivot.position.set(0, 0, 0);
          tu.pivot.rotation.set(0, -0.24, 0);
          tu.pivot.scale.setScalar(1);
          tu.pivot.visible = true;
          const wantPhase = "title_idle";
          if (tu.mixer && tu.curPhase !== wantPhase) {
            tu.curPhase = wantPhase;
            tu.walking = false;
            tu.mixer.stopAllAction();
            const act = tu.idle;
            if (act) {
              act.reset().setLoop(THREE.LoopRepeat, Infinity);
              act.timeScale = 1;
              act.play();
            }
          }
          if (tu.mixer) tu.mixer.update(dt);
          if (titleState.twitching && tu.headBone) {
            tu.headBone.rotation.y += titleState.twitchYaw;
            tu.headBone.rotation.z += titleState.twitchRoll;
          }
          tu.pivot.updateMatrixWorld(true);
        }
        scene.fog.density = 0.0;
        desk.intensity = 0;
        frontLight.intensity = 0;
        torch.intensity = 0;
        ventLight.intensity = 0;
        warnings.forEach((l) => { l.light.intensity = 0; });
        renderer.setClearColor(0x000000);
        if (camera.fov !== 38) { camera.fov = 38; camera.updateProjectionMatrix(); }
        if (tu && tu.headBone) tu.headBone.getWorldPosition(tmpA);
        else tmpA.set(0, 1.52, 0);
        camera.position.set(tmpA.x - 0.44, tmpA.y + 0.02, tmpA.z + 1.62);
        camera.lookAt(tmpA.x - 0.34, tmpA.y - 0.03, tmpA.z);
        jumpLight.position.set(tmpA.x + 0.65, tmpA.y + 0.78, tmpA.z + 1.15);
        jumpLight.intensity = titleState.twitching ? 4.4 : 2.1 + 0.35 * Math.sin(t * 9) * Math.sin(t * 2.3);
        postMat.uniforms.uStatic.value = titleState.twitching ? 0.42 : 0.04;
      } else if (cam) {
        const wantRatio = 0.55;
        if (renderer.getPixelRatio() !== wantRatio) { renderer.setPixelRatio(wantRatio); canvas.style.imageRendering = "pixelated"; width = 0; }
        if (camera.fov !== 74) { camera.fov = 74; camera.updateProjectionMatrix(); }
        const isVentCam = Boolean(cam && (cam.layer === "vent" || String(camId).indexOf("VENT_") === 0));
        const pos = vec(cam.pos);
        const sweep = isVentCam ? 0 : Math.sin(t * 0.45) * 0.10;
        const dir = vec(cam.look).sub(pos).applyAxisAngle(new THREE.Vector3(0, 1, 0), sweep);
        camera.position.copy(pos);
        const lookPt = dir.add(pos);
        camera.lookAt(lookPt);
        scene.fog.density = 0.082;
        torch.position.copy(pos);
        torch.target.position.copy(lookPt);
        torch.target.updateMatrixWorld();
        torch.intensity = isVentCam ? 2.8 : 3.4;
        if (isVentCam) {
          const ahead = vec(cam.look).sub(pos).normalize().multiplyScalar(1.5).add(pos);
          ventLight.position.copy(ahead);
          ventLight.distance = 14;
          ventLight.intensity = 1.4;
        } else {
          ventLight.intensity = 0;
        }
      } else {
        const wantRatio = Math.min(window.devicePixelRatio || 1, 2);
        if (renderer.getPixelRatio() !== wantRatio) { renderer.setPixelRatio(wantRatio); canvas.style.imageRendering = "auto"; width = 0; }
        if (camera.fov !== 65) { camera.fov = 65; camera.updateProjectionMatrix(); }
        scene.fog.density = 0.062;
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
        if (mapRoot) mapRoot.visible = false;
        scene.fog.density = 0.0;
        desk.intensity = 0;
        frontLight.intensity = 0;
        torch.intensity = 0;
        ventLight.intensity = 0;
        warnings.forEach((l) => { l.light.intensity = 0; });
        renderer.setClearColor(0x000000);
        const ju = units[jump.key];
        if (ju) ju.pivot.updateMatrixWorld(true);
        if (ju && ju.headBone) ju.headBone.getWorldPosition(tmpA); else tmpA.set(0, 1.55, 0);
        if (camera.fov !== 52 || camera.near !== 0.04) { camera.fov = 52; camera.near = 0.04; camera.updateProjectionMatrix(); }
        camera.position.set(tmpA.x, tmpA.y + 0.03, tmpA.z + 0.64);
        camera.lookAt(tmpA.x, tmpA.y + 0.02, tmpA.z);
        camera.position.x += (Math.random() - 0.5) * 0.035;
        camera.position.y += (Math.random() - 0.5) * 0.035;
        camera.position.z += (Math.random() - 0.5) * 0.035;
        jumpLight.position.set(tmpA.x, tmpA.y + 0.45, tmpA.z + 0.75);
        jumpLight.intensity = strobe ? 4.8 : 1.0;
        postMat.uniforms.uStatic.value = strobe ? 0.18 : 0.0;
      } else if (mode !== "title") {
        if (mapRoot) mapRoot.visible = true;
        jumpLight.intensity = 0;
        if (camera.near !== 0.05) { camera.near = 0.05; camera.updateProjectionMatrix(); }
        jumpLight.position.set(1.2, 1.35, -1.02);
        postMat.uniforms.uStatic.value = cam ? 0.06 : 0.0;
        if (performance.now() < shakeUntil) {
          const amp = Math.min(1, (shakeUntil - performance.now()) / 400) * 0.038;
          camera.position.x += (Math.random() - 0.5) * amp;
          camera.position.y += (Math.random() - 0.5) * amp;
        }
      }
      focusArr.forEach((v) => v.set(0.5, 0.5, 0));
      let focusCount = 0;
      camera.updateMatrixWorld(true);
      Object.values(units).forEach((u) => {
        if (u.pivot.visible && !jump && u.headBone && u.eyeBones.length && (u.curPhase === "observing" || u.curPhase === "at_door") && !u.moving) {
          u.pivot.updateMatrixWorld(true);
          u.headBone.getWorldPosition(tmpA);
          tmpB.set(0, 0, 0);
          u.eyeBones.forEach((b) => { b.getWorldPosition(tmpC); tmpB.add(tmpC); });
          tmpB.multiplyScalar(1 / u.eyeBones.length);
          tmpB.sub(tmpA);
          if (tmpB.lengthSq() > 1e-6) {
            tmpB.normalize();
            tmpC.copy(camera.position).sub(tmpA).normalize();
            const ang = Math.acos(Math.max(-1, Math.min(1, tmpB.dot(tmpC))));
            if (ang > 0.01) {
              tmpQ1.setFromUnitVectors(tmpB, tmpC);
              if (ang > 0.62) {
                tmpQ2.identity().slerp(tmpQ1, 0.62 / ang);
                tmpQ1.copy(tmpQ2);
              }
              u.headBone.parent.getWorldQuaternion(tmpQ2);
              tmpQ3.copy(tmpQ2).invert().multiply(tmpQ1).multiply(tmpQ2);
              u.headBone.quaternion.premultiply(tmpQ3);
              u.pivot.updateMatrixWorld(true);
            }
          }
        }
        const eyesOn = u.pivot.visible && u.curPhase !== "deactivated" && u.eyeBones.length > 0;
        if (!eyesOn) {
          u.eyeSprites.forEach((s) => { s.visible = false; });
          u.eyeLight.intensity = 0;
          return;
        }
        u.pivot.updateMatrixWorld(true);
        tmpB.set(0, 0, 0);
        u.eyeBones.forEach((b) => { b.getWorldPosition(tmpA); tmpB.add(tmpA); });
        tmpB.multiplyScalar(1 / u.eyeBones.length);
        tmpC.copy(tmpB).project(camera);
        if (tmpC.z > -1 && tmpC.z < 1 && focusCount < 4) focusArr[focusCount++].set(tmpC.x * 0.5 + 0.5, tmpC.y * 0.5 + 0.5, 1.0);
        const spriteScale = (u.inVent ? 0.55 : 1.0) * (u.key === "unit6" ? 0.048 : 0.032);
        u.eyeBones.forEach((b, i) => {
          const s = u.eyeSprites[i];
          b.getWorldPosition(tmpA);
          tmpC.copy(camera.position).sub(tmpA).normalize();
          s.position.copy(tmpA).addScaledVector(tmpC, 0.055);
          s.scale.setScalar(spriteScale);
          s.visible = true;
          s.material.opacity = mode === "title" ? 0.30 : (u.curPhase === "activating" ? 0.35 + 0.6 * Math.abs(Math.sin(t * 22)) : 0.78);
        });
        tmpC.copy(camera.position).sub(tmpB).normalize();
        u.eyeLight.position.copy(tmpB).addScaledVector(tmpC, 0.18);
        u.eyeLight.intensity = mode === "title" ? 0.12 : (u.curPhase === "activating" ? 0.25 : 0.42);
      });
      postMat.uniforms.uTime.value = t;
      postMat.uniforms.uCctv.value = cam ? 1.0 : 0.0;
      postMat.uniforms.uJump.value = jump ? 1.0 : 0.0;
      renderer.setRenderTarget(rt);
      renderer.render(scene, camera);
      renderer.setRenderTarget(null);
      renderer.render(postScene, postCam);
      if (jump && performance.now() - jump.began >= 1450) endJumpscare();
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
        syncTrackers();
        syncUnits();
      },
      setView(view) {
        if (jump) return;
        const leavingTitle = mode === "title" && view !== "title";
        if (leavingTitle) {
          Object.values(units).forEach((u) => {
            u.curPhase = "";
            if (u.mixer) u.mixer.stopAllAction();
          });
          Object.values(units).forEach((u) => {
            u.edgeKey = "";
            u.edgeTo = "";
            u.pathQueue = [];
            u.hasPos = false;
          });
          camera.fov = 65;
          camera.near = 0.05;
          camera.updateProjectionMatrix();
          jumpLight.position.set(1.2, 1.35, -1.02);
          postMat.uniforms.uStatic.value = 0.0;
        }
        mode = view;
        hover(null);
        if (leavingTitle) syncTrackers();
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
        if (window.NightAudio && window.NightAudio.playScare) window.NightAudio.playScare();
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
      setTitleNight(n) {
        titleNight = Math.max(1, Math.min(4, Number(n) || 1));
        const hero = TITLE_HERO[titleNight] || "unit1";
        titleState.who = units[hero] ? hero : "unit1";
        titleState.twitching = true;
        titleState.twitchYaw = (Math.random() > 0.5 ? 1 : -1) * 0.14;
        titleState.twitchRoll = (Math.random() - 0.5) * 0.16;
        titleState.nextFlip = clock.elapsedTime + 0.18;
      },
      setShader(idx) {
        shaderIdx = ((Number(idx) || 0) % SHADER_NAMES.length + SHADER_NAMES.length) % SHADER_NAMES.length;
        postMat.uniforms.uShader.value = shaderIdx;
        return { index: shaderIdx, name: SHADER_NAMES[shaderIdx] };
      },
      getShader() { return { index: shaderIdx, name: SHADER_NAMES[shaderIdx], names: SHADER_NAMES.slice() }; },
      shake(sec) { shakeUntil = Math.max(shakeUntil, performance.now() + (Number(sec) || 0.45) * 1000); },
      start: start,
      stop: stop,
      destroy() {
        if (dead) return;
        dead = true;
        stop();
        jump = null;
        Object.entries(handlers).forEach(([type, fn]) => canvas.removeEventListener(type, fn));
        Object.values(units).forEach((u) => {
          if (u.mixer) u.mixer.stopAllAction();
          if (u.eyeTex) u.eyeTex.dispose();
          u.eyeSprites.forEach((s) => s.material.dispose());
        });
        disposeTree(scene);
        rt.dispose();
        postQuad.geometry.dispose();
        postMat.dispose();
        renderer.dispose();
        renderer.forceContextLoss();
        canvas.remove();
      }
    };
  }

  window.Security3D = { create: create };
})();
