(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const num = (n) => Math.round(n).toLocaleString('en-US');
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const ease = (u) => 1 - Math.pow(1 - clamp(u, 0, 1), 3);
  const clip = (s, n) => (s.length > n ? s.slice(0, n).replace(/\s+\S*$/, '') + '…' : s);

  const EXAMPLES = [
    'date night, she loves jazz, we want great cocktails',
    'late-night po-boys near the French Quarter, not touristy',
    'quiet courtyard brunch for eight with vegan options',
    'best beignets that are not Café du Monde',
    'dive bar with live brass bands and cheap beer',
    'oysters and a cold beer, no reservation needed',
  ];
  const NOTE = {   // what each reading mode does; the benchmark's cost is added once it has loaded
    pruned: 'Reads the table of contents, then only the sections it points to.',
    full: 'Reads a card for every place, with no table of contents.',
  };
  const MONO = '"JetBrains Mono", Menlo, "DejaVu Sans Mono", Consolas, monospace';
  const MARK = '255,214,10';
  const STILL = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const STEP = 3; // tweens run this much slower in the step-by-step replay

  const canvas = $('#scene'), ctx = canvas.getContext('2d'), glc = $('#cloud');
  let W = 0, H = 0, DPR = 1, Z = 1, F = 1200, cityR = 10, colW = 440, stackB = 235;
  const dots = [], byId = new Map(), total = { places: 0, reviews: 0 }, era = { y0: 2005, ny: 18 };
  let sections = [], areas = [], health = null, mode = 'pruned', source = null, run = null, last = null, timers = [];
  let skew = 0, hold = null;   // the scene runs on its own clock, so a saved run can be jumped forward and held (see seek)
  const clock = () => hold ?? performance.now() + skew;

  // ---------------------------------------------------------------- camera
  // The city is a ground plane in kilometres (x east, z north, y up). The camera looks at a target on the ground.
  const cam = { tx: 0, tz: 0, D: 60, pitch: 1, yaw: 0, sway: 0.5, cx: 0, cy: 0 };
  const goal = { tx: 0, tz: 0, D: 60, pitch: 1 };
  const cb = {};
  const A = { x: 0, y: 0, k: 0, ok: false }, B = { x: 0, y: 0, k: 0, ok: false }, C = { x: 0, y: 0, k: 0, ok: false }, E = { x: 0, y: 0, k: 0, ok: false };
  function basis() {
    const sy = Math.sin(cam.yaw), cy = Math.cos(cam.yaw), sp = Math.sin(cam.pitch), cp = Math.cos(cam.pitch);
    cb.px = cam.tx - cam.D * sy * cp; cb.py = cam.D * sp; cb.pz = cam.tz - cam.D * cy * cp;
    cb.rx = cy; cb.rz = -sy; cb.ux = sy * sp; cb.uy = cp; cb.uz = cy * sp; cb.fx = sy * cp; cb.fy = -sp; cb.fz = cy * cp;
  }
  function proj(x, y, z, o) {
    const vx = x - cb.px, vy = y - cb.py, vz = z - cb.pz, zc = vx * cb.fx + vy * cb.fy + vz * cb.fz;
    if (zc < 0.05) { o.ok = false; return o; }
    o.k = F / zc; o.x = cam.cx + (vx * cb.rx + vz * cb.rz) * o.k; o.y = cam.cy - (vx * cb.ux + vy * cb.uy + vz * cb.uz) * o.k; o.ok = true;
    return o;
  }
  function box() {
    const s = document.body.className;
    if (s === 'idle') return { x0: Math.min(W * 0.46, 720 * Z), x1: W, y0: 30, y1: H - 30 };
    return { x0: 0, x1: s === 'done' ? W - colW - 48 * Z : W, y0: stackB, y1: H - 110 * Z };
  }
  function frame(ds, fill, minR, q = 0.9) {
    const b = box(), mid = (a) => a.sort((p, r) => p - r)[a.length >> 1];
    const x = mid(ds.map((d) => d.x)), z = mid(ds.map((d) => d.z));
    const r = ds.map((d) => Math.hypot(d.x - x, d.z - z)).sort((p, s) => p - s);
    goal.tx = x; goal.tz = z;
    goal.D = F * Math.max(r[ds.length <= 8 ? r.length - 1 : Math.floor(q * (r.length - 1))], minR) / (fill * Math.min(b.x1 - b.x0, b.y1 - b.y0));
  }
  function overview() { const b = box(); goal.tx = 0; goal.tz = 0; goal.D = F * cityR / (0.5 * Math.min(b.x1 - b.x0, b.y1 - b.y0)); }
  function layout() {
    const b = box(), idle = document.body.className === 'idle';
    $('#caption').style.left = `${(b.x0 + b.x1) / 2}px`;
    $('#funnel').hidden = idle; $('#col').hidden = idle;
    grow();
    stackB = 3.3 * 13 * Z + $('#stack').offsetHeight + 22 * Z;   // the map starts below the filter table
  }
  function grow() {   // the question wraps instead of being cut off
    const q = $('#q');
    q.classList.toggle('long', q.value.length > 64);
    q.style.height = 'auto'; q.style.height = `${q.scrollHeight}px`;
  }
  function resize() {
    DPR = Math.min(window.devicePixelRatio || 1, 2); W = window.innerWidth; H = window.innerHeight;
    Z = clamp(Math.min(W / 1440, H / 860), 0.8, 1.5);
    document.documentElement.style.fontSize = `${13 * Z}px`;
    for (const c of [canvas, glc]) { c.width = Math.round(W * DPR); c.height = Math.round(H * DPR); }
    F = 1.5 * H; colW = 440 * Z;
    if (!run) overview();
    layout();
  }
  function world() {
    const mid = (a) => a.slice().sort((p, q) => p - q)[a.length >> 1];
    const lat0 = mid(dots.map((d) => d.lat)), lon0 = mid(dots.map((d) => d.lon)), k = Math.cos((lat0 * Math.PI) / 180);
    for (const d of dots) { d.x = (d.lon - lon0) * k * 111.32; d.z = (d.lat - lat0) * 110.57; }
    cityR = dots.map((d) => Math.hypot(d.x, d.z)).sort((p, q) => p - q)[Math.floor(0.74 * dots.length)];
    const g = new Map();
    for (const d of dots) { const a = g.get(d.area) || { name: d.area.toLowerCase(), x: 0, z: 0, n: 0 }; a.x += d.x; a.z += d.z; a.n += 1; g.set(d.area, a); }
    areas = [...g.values()].filter((a) => a.n >= 40).map((a) => ({ name: a.name, x: a.x / a.n, z: a.z / a.n }));
    for (const s of sections) {
      const xs = s.dots.map((d) => d.x).sort((p, q) => p - q), zs = s.dots.map((d) => d.z).sort((p, q) => p - q);
      const q = (a, f) => a[Math.floor(f * (a.length - 1))] ?? 0;
      s.x0 = q(xs, 0.05) - 0.12; s.x1 = q(xs, 0.95) + 0.12; s.z0 = q(zs, 0.05) - 0.12; s.z1 = q(zs, 0.95) + 0.12;
    }
  }

  // ---------------------------------------------------------------- the review cloud
  // Every review is one point, drawn by the GPU. A place's reviews form a column above it: height is the year written.
  // Per-place state (brightness, lift, share of points read, winner tint) lives in a one-row texture updated each frame.
  const gl = glc.getContext('webgl2', { alpha: false, antialias: false });
  const ST = new Float32Array(4096 * 4);
  let cloud = null;
  const VS = `#version 300 es
    precision highp float;
    layout(location = 0) in vec4 a;
    uniform sampler2D uS;
    uniform vec3 uP, uR, uU, uF;
    uniform vec2 uC, uV;
    uniform float uFoc, uH, uDpr, uGain;
    out vec3 vC;
    void main() {
      vec4 s = texelFetch(uS, ivec2(int(a.w), 0), 0);
      vec3 p = vec3(a.x, s.g + a.y * uH, a.z) - uP;
      float zc = dot(p, uF);
      if (zc < 0.05 || s.r < 0.004) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 1.0; vC = vec3(0.0); return; }
      float k = uFoc / zc;
      vec2 px = uC + vec2(dot(p, uR), -dot(p, uU)) * k;
      gl_Position = vec4(px.x / uV.x * 2.0 - 1.0, 1.0 - px.y / uV.y * 2.0, 0.0, 1.0);
      float read = float(s.b > fract(a.w) + 0.002);
      float sz = clamp(k / 75.0, 1.0, 3.0);
      gl_PointSize = uDpr * (sz + read * 1.4);
      vC = mix(vec3(0.82, 0.89, 1.0), vec3(1.0, 0.84, 0.04), max(s.a, read)) * (s.r * uGain / pow(sz, 1.25) + read * 0.9);
    }`;
  const FS = `#version 300 es
    precision mediump float;
    in vec3 vC; out vec4 o;
    void main() { o = vec4(vC, 1.0); }`;
  function cloudInit(counts) {
    if (!gl) return;
    try {
      const n = counts.reduce((s, c) => s + c.reduce((p, v) => p + v, 0), 0), buf = new Float32Array(n * 4);
      let o = 0;
      dots.forEach((d, i) => {
        const c = counts[i];
        for (let j = 0; j < c.length; j++) for (let k = 0; k < c[j]; k++) {
          const r = d.R * Math.sqrt(Math.random()), a = Math.random() * 6.2832;
          buf[o++] = d.x + r * Math.cos(a); buf[o++] = (j + Math.random()) / c.length; buf[o++] = d.z + r * Math.sin(a); buf[o++] = i + Math.random() * 0.98;
        }
      });
      const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
      const pr = gl.createProgram();
      gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(pr);
      if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(pr));
      gl.useProgram(pr);
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, buf, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 0, 0);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 4096, 1, 0, gl.RGBA, gl.FLOAT, ST);
      for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
      const u = {};
      for (const k of ['uS', 'uP', 'uR', 'uU', 'uF', 'uC', 'uV', 'uFoc', 'uH', 'uDpr', 'uGain']) u[k] = gl.getUniformLocation(pr, k);
      gl.uniform1i(u.uS, 0); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); gl.clearColor(0, 0, 0, 1);
      cloud = { n, u };
    } catch (err) { console.error('review cloud disabled:', err); cloud = null; }
  }
  function cloudDraw(Hs) {
    if (!cloud) return;
    const u = cloud.u;
    gl.viewport(0, 0, glc.width, glc.height); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 4096, 1, gl.RGBA, gl.FLOAT, ST);
    gl.uniform3f(u.uP, cb.px, cb.py, cb.pz); gl.uniform3f(u.uR, cb.rx, 0, cb.rz); gl.uniform3f(u.uU, cb.ux, cb.uy, cb.uz); gl.uniform3f(u.uF, cb.fx, cb.fy, cb.fz);
    gl.uniform2f(u.uC, cam.cx, cam.cy); gl.uniform2f(u.uV, W, H);
    gl.uniform1f(u.uFoc, F); gl.uniform1f(u.uH, Hs); gl.uniform1f(u.uDpr, DPR); gl.uniform1f(u.uGain, 0.44 * clamp(F / cam.D / 110, 0.42, 1));
    gl.drawArrays(gl.POINTS, 0, cloud.n);
  }

  // ---------------------------------------------------------------- drawing
  function text(str, x, y, o = {}) {
    ctx.font = `${o.w || 400} ${(o.s || 11) * Z}px ${MONO}`; ctx.textAlign = o.align || 'left'; ctx.textBaseline = 'middle';
    if (!o.plain) { ctx.lineWidth = 3; ctx.lineJoin = 'round'; ctx.strokeStyle = 'rgba(0,0,0,.85)'; ctx.strokeText(str, x, y); ctx.lineWidth = 1; }
    ctx.fillStyle = o.c || `rgba(255,255,255,${o.a ?? 1})`; ctx.fillText(str, x, y);
  }
  function pic(d, id = d.photo) {
    if (!id || (d.img && d.img.pid === id)) return;
    const im = new Image(); im.pid = id; im.onload = () => { im.ok = true; }; im.src = `/photos/${id}.jpg`; d.img = im;
  }
  function reveal(d) {
    d.revAt = 0; d.p = d.revP;
    if (run.short) { if (!d.fin) { d.ta = 0.1 + 0.3 * d.p; d.tcb = 0.03 + 0.3 * d.p; } return; }
    d.ta = 0.15 + 0.85 * d.p; d.tcb = 0.05 + 1.35 * d.p;   // a no goes dark, a yes flares
    if (d.p >= 0.5 && d.photo) { pic(d); d.tis = 9 * Z; }
  }
  const DB = Array.from({ length: 10 }, () => []);

  function loop(t) { requestAnimationFrame(loop); draw(hold ?? t + skew); }
  function draw(t) {
    const dt = clamp(t - (draw.t || t), 0, 60); draw.t = t;
    const st = document.body.className, idle = st === 'idle', slow = run ? run.slow : 1, b = box();
    const kc = 1 - Math.exp(-dt / 380), kp = 1 - Math.exp(-dt / 800), kf = 1 - Math.exp(-dt / (110 * slow)), ks = 1 - Math.exp(-dt / (170 * slow));
    cam.tx += (goal.tx - cam.tx) * kc; cam.tz += (goal.tz - cam.tz) * kc; cam.D += (goal.D - cam.D) * kc; cam.pitch += (goal.pitch - cam.pitch) * kp;
    cam.cx += ((b.x0 + b.x1) / 2 - cam.cx) * kc; cam.cy += ((b.y0 + b.y1) / 2 + (st === 'done' && run ? (run.planes.length ? 0.155 : 0.02) * H : 0) - cam.cy) * kc;   // leave room above for the photos
    cam.sway += ((idle ? 0.5 : 0.24) - cam.sway) * kp;
    cam.yaw = STILL ? 0 : cam.sway * Math.sin(t * 0.00011);
    basis();
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0); ctx.clearRect(0, 0, W, H); ctx.lineWidth = 1;
    const Hs = 0.085 * cam.D;   // how tall a column of reviews stands, in km: constant on screen at any zoom

    // neighbourhood names, so the points read as a city
    for (const a of areas) {
      proj(a.x, 0, a.z, A);
      if (!A.ok || A.x < b.x0 + 30 || A.x > b.x1 - 30 || A.y < 24 || A.y > H - 30) continue;
      if (!idle && ((A.y < stackB + 14 * Z && A.x < 800 * Z) || (A.y < 150 * Z && A.x > W - colW - 90))) continue;
      const lb = run && run.lbox;
      if (lb && A.x > lb[0] - 50 * Z && A.x < lb[2] + 50 * Z && A.y > lb[1] && A.y < lb[3]) continue;
      text(a.name, A.x, A.y + 13 * Z, { a: idle ? 0.5 : 0.3, align: 'center' });
    }

    // sections of the table of contents: an opened one lifts off the ground as a sheet and is read there
    for (const s of sections) {
      s.a += (s.ta - s.a) * kf; s.y += (s.ty - s.y) * ks;
      let a = s.a;
      if (s.flash) { const u = (t - s.flash) / (520 * slow); if (u < 1) a += (1 - u) * (s.open ? 0.3 : 0.1); else s.flash = 0; }
      if (a > 0.012) {
        if (s.y > 0.004) {   // four faint lines down to where the sheet came from
          ctx.strokeStyle = `rgba(255,255,255,${(a * 0.28).toFixed(3)})`; ctx.beginPath();
          for (const [x, z] of [[s.x0, s.z0], [s.x1, s.z0], [s.x1, s.z1], [s.x0, s.z1]]) { proj(x, 0, z, A); proj(x, s.y, z, B); ctx.moveTo(A.x, A.y); ctx.lineTo(B.x, B.y); }
          ctx.stroke();
        }
        proj(s.x0, s.y, s.z0, A); proj(s.x1, s.y, s.z0, B); proj(s.x1, s.y, s.z1, C); proj(s.x0, s.y, s.z1, E);
        if (A.ok && B.ok && C.ok && E.ok) {
          ctx.strokeStyle = `rgba(255,255,255,${a.toFixed(3)})`;
          ctx.beginPath(); ctx.moveTo(A.x, A.y); ctx.lineTo(B.x, B.y); ctx.lineTo(C.x, C.y); ctx.lineTo(E.x, E.y); ctx.closePath(); ctx.stroke();
          s.lx = E.x; s.ly = E.y;
        }
      }
      if (s.sweep) {
        const u = (t - s.sweep.t0) / s.sweep.dur;
        if (u >= 1) s.sweep = null;
        else {   // the reading frame: one call passing over the section
          const z = s.z0 + (s.z1 - s.z0) * u;
          proj(s.x0, s.y, z, A); proj(s.x1, s.y, z, B); proj(s.x1, s.y + Hs, z, C); proj(s.x0, s.y + Hs, z, E);
          if (A.ok && B.ok && C.ok && E.ok) {
            ctx.beginPath(); ctx.moveTo(A.x, A.y); ctx.lineTo(B.x, B.y); ctx.lineTo(C.x, C.y); ctx.lineTo(E.x, E.y); ctx.closePath();
            ctx.fillStyle = `rgba(${MARK},.06)`; ctx.fill(); ctx.strokeStyle = `rgba(${MARK},.95)`; ctx.stroke();
          }
        }
      }
    }

    // places: a small mark on the ground under each column of reviews; photos ride at the top of the column
    for (const q of DB) q.length = 0;
    const pics = [], stems = [];
    for (let i = 0; i < dots.length; i++) {
      const d = dots[i];
      if (d.revAt && t >= d.revAt) reveal(d);
      d.a += (d.ta - d.a) * kf; d.cb += (d.tcb - d.cb) * kf; d.rd += (d.trd - d.rd) * ks; d.is += (d.tis - d.is) * ks;
      const by = d.sec.y;
      proj(d.x, by, d.z, A);
      const veil = idle && A.ok ? clamp((A.x - b.x0 + 70 * Z) / (260 * Z), 0.03, 1) : 1;   // keep the city off the question while idle
      const o = i * 4; ST[o] = d.cb * veil * (d.g + (1 - d.g) * clamp((d.cb - 0.7) / 0.5, 0, 1)); ST[o + 1] = by; ST[o + 2] = d.rd; ST[o + 3] = d.win;
      d.on = A.ok && A.x > -40 && A.x < W + 40 && A.y > -40 && A.y < H + 80;
      if (!d.on) continue;
      d.sx = A.x; d.sy = A.y; d.ux = A.x; d.uy = A.y; d.k = A.k;
      const sz = clamp(0.9 + A.k / 260, 1.2, 2.6);
      DB[Math.min(9, (d.a * veil * 10) | 0)].push(A.x - sz / 2, A.y - sz / 2, sz);
      const shown = d.is > 0.7 && d.img && d.img.ok && veil > 0.6;
      if (shown || d.fin) { proj(d.x, by + 1.04 * Hs, d.z, B); d.ux = B.x; d.uy = B.y; if (d.fin && (d.rank || !run.top.length)) stems.push(d); }
      if (shown) pics.push(d);
      d.ay = shown ? d.uy - 7 * Z - d.is / 2 : d.uy;
    }
    cloudDraw(Hs);
    if (stems.length) {
      ctx.strokeStyle = 'rgba(255,255,255,.22)'; ctx.beginPath();
      for (const d of stems) { ctx.moveTo(d.sx, d.sy); ctx.lineTo(d.ux, d.uy); }
      ctx.stroke();
    }
    DB.forEach((q, i) => {
      if (!q.length) return;
      ctx.fillStyle = `rgba(255,255,255,${((i + 0.6) / 10).toFixed(2)})`;
      for (let j = 0; j < q.length; j += 3) ctx.fillRect(q[j], q[j + 1], q[j + 2], q[j + 2]);
    });

    // head to head: the contenders meet in one call
    if (run && run.tent) {
      const u = (t - run.tent.t0) / run.tent.dur;
      if (u > 1.7) run.tent = null;
      else {
        const grow = ease(u / 0.5), fade = u < 1 ? 1 : 1 - (u - 1) / 0.7, n = run.contenders.length || 1;
        let x = 0, z = 0, top = 1e-4;
        for (const d of run.contenders) { x += d.x; z += d.z; top = Math.max(top, d.share); }
        proj(x / n, 0.2 * cam.D, z / n, A);
        if (A.ok) {
          for (const d of run.contenders) {
            if (!d.on) continue;
            const ex = d.ux + (A.x - d.ux) * grow, ey = d.uy + (A.y - d.uy) * grow;
            ctx.strokeStyle = `rgba(255,255,255,${(fade * (0.2 + 0.8 * d.share / top)).toFixed(3)})`;
            ctx.beginPath(); ctx.moveTo(d.ux, d.uy); ctx.lineTo(ex, ey); ctx.stroke();
            if (grow < 1) { ctx.fillStyle = '#fff'; ctx.fillRect(ex - 2, ey - 2, 4, 4); }
          }
          if (grow >= 1) {
            ctx.strokeStyle = `rgba(255,255,255,${fade.toFixed(3)})`; ctx.strokeRect(A.x - 4.5, A.y - 4.5, 9, 9);
            text(`${run.tent.n} places, one call`, A.x + 12, A.y, { a: fade });
          }
        }
      }
    }

    // photos, far ones first; under each: how well the reviews support it (white) and its share of the vote (yellow)
    pics.sort((p, q) => p.sy - q.sy);
    for (const d of pics) {
      const s = d.is, x = d.ux - s / 2, y = d.uy - s - 7 * Z, im = d.img, m = Math.min(im.naturalWidth, im.naturalHeight);
      ctx.drawImage(im, (im.naturalWidth - m) / 2, (im.naturalHeight - m) / 2, m, m, x, y, s, s);
      if (s < 12 * Z) continue;
      const hot = d.flash && t - d.flash < 380 * slow;
      ctx.strokeStyle = hot ? `rgb(${MARK})` : 'rgba(255,255,255,.9)'; ctx.strokeRect(x + 0.5, y + 0.5, s - 1, s - 1);
      if (d.fit != null) { ctx.fillStyle = 'rgba(255,255,255,.28)'; ctx.fillRect(x, y + s + 2, s, 2); ctx.fillStyle = '#fff'; ctx.fillRect(x, y + s + 2, s * d.fit, 2); }
      if (d.share > 0 && run && run.top.length) { ctx.fillStyle = `rgb(${MARK})`; ctx.fillRect(x, y + s + 5, s * Math.min(1, d.share / run.topShare), 2); }
    }

    if (run) { winner(t, Hs, slow); labels(b); }
    scale(b);
    if (run) $('#ms').textContent = num(run.frozen ?? (run.slow > 1 ? run.lastT : t - run.t0));
  }

  // the winner: a bracket on its column, the years up its side, and its photos standing in an arc behind it
  function winner(t, Hs, slow) {
    const w = run.winner;
    if (!w) return;
    const by = w.sec.y;
    proj(w.x, by + 1.04 * Hs, w.z, A);
    if (!A.ok) return;
    const wx = A.x, wy = A.y, g = 6 * Z;
    ctx.strokeStyle = `rgb(${MARK})`; ctx.beginPath();
    for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) { ctx.moveTo(wx + sx * g, wy + sy * g * 0.4); ctx.lineTo(wx + sx * g, wy + sy * g); ctx.lineTo(wx + sx * g * 0.4, wy + sy * g); }
    ctx.stroke();
    const off = w.R * w.k + 9 * Z;
    for (const yr of [2005, 2010, 2015, 2020]) {
      proj(w.x, by + ((yr - era.y0) / era.ny) * Hs, w.z, B);
      if (!B.ok) continue;
      ctx.strokeStyle = 'rgba(255,255,255,.5)'; ctx.beginPath(); ctx.moveTo(B.x - off, B.y); ctx.lineTo(B.x - off - 5 * Z, B.y); ctx.stroke();
      text(String(yr), B.x - off - 9 * Z, B.y, { a: 0.5, s: 9, align: 'right' });
    }
    for (const pl of run.planes) {
      const u = ease((t - pl.born) / (760 * slow)), im = pl.img;
      if (u <= 0 || !im.ok) continue;
      const cx = w.x + (pl.x - w.x) * u, cy = (by + 1.04 * Hs) * (1 - u) + pl.y * u, cz = w.z + (pl.z - w.z) * u;
      const hw = (pl.w * u) / 2, hh = (pl.h * u) / 2, tx = Math.cos(pl.turn), tz = Math.sin(pl.turn);
      proj(cx - tx * hw, cy + hh, cz - tz * hw, A); proj(cx + tx * hw, cy + hh, cz + tz * hw, B); proj(cx - tx * hw, cy - hh, cz - tz * hw, C);
      if (!A.ok || !B.ok || !C.ok) continue;
      const brx = B.x + C.x - A.x, bry = B.y + C.y - A.y;
      ctx.strokeStyle = 'rgba(255,255,255,.4)'; ctx.beginPath(); ctx.moveTo((C.x + brx) / 2, (C.y + bry) / 2); ctx.lineTo(wx, wy - g); ctx.stroke();
      const iw = im.naturalWidth, ih = im.naturalHeight, r = pl.w / pl.h, sw = iw / ih > r ? ih * r : iw, sh = iw / ih > r ? ih : iw / r;
      ctx.save(); ctx.transform(B.x - A.x, B.y - A.y, C.x - A.x, C.y - A.y, A.x, A.y);
      ctx.drawImage(im, (iw - sw) / 2, (ih - sh) / 2, sw, sh, 0, 0, 1, 1); ctx.restore();
      ctx.strokeStyle = 'rgba(255,255,255,.9)'; ctx.beginPath(); ctx.moveTo(A.x, A.y); ctx.lineTo(B.x, B.y); ctx.lineTo(brx, bry); ctx.lineTo(C.x, C.y); ctx.closePath(); ctx.stroke();
      if (u > 0.9) text(pl.label, C.x, C.y + 11 * Z, { a: 0.7 });
    }
  }

  function labels(b) {
    // the sections the table of contents rated highest
    let prev = -1e9;
    for (const s of run.secLabels.filter((x) => x.lx != null).sort((p, q) => p.ly - q.ly)) {
      const y = Math.max(s.ly - 9 * Z, prev + 14 * Z, b.y0); prev = y;
      text(`${s.short}  ${s.p.toFixed(2)}`, clamp(s.lx, 10 * Z, b.x1 - 230 * Z), y, { a: clamp(s.a * 2.2, 0, 1) });
    }
    // the final five: their names in one column beside the group, each tied to its place by a line
    const its = run.top.filter((d) => d.on);
    if (!its.length) { run.lbox = null; return; }
    const half = (d) => (d.is > 0.7 ? d.is / 2 : 7 * Z);
    const maxR = Math.max(...its.map((d) => d.ux + half(d))), minL = Math.min(...its.map((d) => d.ux - half(d)));
    const right = maxR + 330 * Z < b.x1, sg = right ? 1 : -1, x = right ? maxR + 36 * Z : minL - 36 * Z;
    its.sort((p, q) => p.ay - q.ay);
    let off = 0; prev = -1e9;
    const ys = its.map((d) => { const y = Math.max(d.ay, prev + 22 * Z); prev = y + (d.rank === 1 ? 15 * Z : 0); off += y - d.ay; return y; });
    off /= its.length;
    its.forEach((d, i) => {
      const y = ys[i] - off, win = d.rank === 1, o = { align: right ? 'left' : 'right' };
      ctx.strokeStyle = win ? `rgba(${MARK},.85)` : 'rgba(255,255,255,.5)';
      ctx.beginPath(); ctx.moveTo(d.ux + sg * (half(d) + 3), d.ay); ctx.lineTo(x - sg * 8 * Z, y); ctx.stroke();
      ctx.fillStyle = win ? `rgb(${MARK})` : '#fff'; ctx.fillRect(x - sg * 8 * Z - 1.5, y - 1.5, 3, 3);
      text(`${d.rank}  ${clip(d.name, 30)}${d.share ? `  ${Math.round(d.share * 100)}%` : ''}`, x, y, { ...o, s: win ? 13 : 11, w: 800, c: win ? `rgb(${MARK})` : '#fff' });
      if (win) text(`${num(d.n)} reviews   ${Math.abs(d.lat).toFixed(4)} N  ${Math.abs(d.lon).toFixed(4)} W`, x, y + 15 * Z, { ...o, a: 0.6, s: 9 });
    });
    run.lbox = [right ? x - 12 : x - 320 * Z, ys[0] - off - 16 * Z, right ? x + 320 * Z : x + 12, prev - off + 16 * Z];
  }

  function scale(b) {
    const ppk = F / cam.D, km = [0.1, 0.2, 0.5, 1, 2, 5, 10].filter((v) => v * ppk <= 150 * Z).pop() || 0.1;
    const x1 = b.x1 - 30 * Z, y = H - 24 * Z, x0 = x1 - km * ppk;
    ctx.strokeStyle = 'rgba(255,255,255,.55)';
    ctx.beginPath(); ctx.moveTo(x0, y - 4); ctx.lineTo(x0, y); ctx.lineTo(x1, y); ctx.lineTo(x1, y - 4); ctx.stroke();
    text(`${km} km`, x1, y - 12 * Z, { a: 0.55, align: 'right', plain: true });
    const nx = -Math.sin(cam.yaw), ny = -Math.cos(cam.yaw) * Math.sin(cam.pitch), ox = x0 - 30 * Z, oy = y - 2;
    ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ox + nx * 18 * Z, oy + ny * 18 * Z); ctx.stroke();
    text('N', ox + nx * 27 * Z, oy + ny * 27 * Z, { a: 0.55, align: 'center', plain: true });
  }

  // ---------------------------------------------------------------- the readout
  const many = (n, one, more) => `${num(n)} ${n === 1 ? one : more}`;
  function say(s) { $('#caption').textContent = s; }
  // one row of the filter: what the step did, how many places and reviews are left after it, and when
  function row(k, what, places, reviews, ms, state) {
    const r = $(`#funnel [data-k="${k}"]`);
    if (!r) return;
    if (what != null) r.querySelector('.w').textContent = what;
    if (places != null) { r.querySelector('.p').textContent = num(places); r.style.setProperty('--w', `${(100 * Math.log(places + 1)) / Math.log(total.places + 1)}%`); }
    if (reviews != null) r.querySelector('.r').textContent = num(reviews);
    if (ms != null) r.querySelector('.t').textContent = `${num(ms)} ms`;
    if (state) r.className = `row ${state}${k === 'write' ? ' last' : ''}`;
  }
  const reviewsOf = (ds) => ds.reduce((s, d) => s + d.n, 0);
  function meters(tokIn, tokOut, usd) {
    $('#st-calls').textContent = num(run.calls); $('#st-q').textContent = num(run.questions);
    if (tokIn != null) $('#st-in').textContent = tokIn >= 1000 ? `${Math.round(tokIn / 1000)}K` : tokIn;
    if (tokOut != null) $('#st-out').textContent = num(tokOut);
    if (usd != null) $('#st-usd').textContent = `$${usd.toFixed(3)}`;
  }
  function funnel() {
    const steps = [['toc', 'contents'], ['scan', 'place cards'], ['verify', 'reviews'], ['clash', 'head to head']].filter((s) => run.mode === 'pruned' || s[0] !== 'toc');
    const cells = '<span class="num p"></span><span class="num r"></span><span class="num t"></span>';
    const line = (k, name, n) => `<div class="row" data-k="${k}"><span class="n">${n}</span><span class="k">${name}</span><span class="w"></span>${cells}</div>`;
    $('#funnel').innerHTML = `<div class="head"><span></span><span></span><span>bar: places left, on a log scale</span><span class="num">places left</span><span class="num">reviews left</span><span class="num">elapsed</span></div>`
      + `<div class="row" data-k="all"><span class="n"></span><span class="k wide">every place in ${esc(health.metro)}</span>${cells}</div>`
      + `<div class="who"><b>decision model</b> ${esc(health.decision_model)} answers each yes-or-no question with a probability. It generates no text.</div>`
      + steps.map(([k, name], i) => line(k, name, String(i + 1).padStart(2, '0'))).join('')
      + `<div class="who"><b>language model</b> ${esc(health.gen_model)} writes the answer once the ranking is final.</div>`
      + line('write', 'answer', String(steps.length + 1).padStart(2, '0'));
    row('all', null, total.places, total.reviews, null, 'ok');
  }

  // ---------------------------------------------------------------- run lifecycle
  function start(query, replay) {
    hold = null;
    if (source) { source.close(); source = null; }
    timers.forEach(clearTimeout); timers = [];
    run = {
      query, mode: replay ? replay.mode : mode, events: [], t0: clock(), slow: replay ? STEP : 1, frozen: null, lastT: 0,
      calls: 0, questions: 0, judged: 0, toScan: 0, sentences: 0, verified: 0, answer: '', short: false, sawScan: false, sawVerify: false,
      finalists: [], contenders: [], top: [], planes: [], secLabels: [], tent: null, winner: null, topShare: 1,
    };
    document.body.className = 'running';
    for (const d of dots) { d.p = -1; d.ta = 0.4; d.tcb = 0.62; d.trd = 0; d.win = 0; d.tis = 0; d.fin = false; d.rank = 0; d.fit = null; d.share = 0; d.revAt = 0; d.flash = 0; }
    for (const s of sections) { s.p = null; s.open = run.mode === 'full'; s.ta = s.open ? 0.12 : 0; s.ty = 0; s.flash = 0; s.sweep = null; }
    overview(); goal.pitch = 0.84;
    $('#q').value = query; $('#q').blur();
    $('#sheet').innerHTML = ''; $('#heard').textContent = ''; $('#replay').hidden = true; $('#clock-label').textContent = 'elapsed';
    $('#mode-note').textContent = replay ? 'Step-by-step replay of the last run. The times are the ones measured live.' : NOTE[run.mode];
    $('#st-in').textContent = '0'; $('#st-out').textContent = '0'; $('#st-usd').textContent = '$0';
    funnel(); meters(); layout(); say('');
    if (replay) schedule(replay.events);
    else {
      source = new EventSource(`/api/ask?q=${encodeURIComponent(query)}&mode=${run.mode}`);
      source.onmessage = (m) => {
        const e = JSON.parse(m.data);
        onEvent(e);
        if (e.type === 'done' || e.type === 'error') { source.close(); source = null; }
      };
      source.onerror = () => { if (source) { source.close(); source = null; fail('Lost the connection to the local server.'); } };
    }
  }
  function fail(msg) { say(msg); document.body.className = 'done'; layout(); if (run.frozen == null) run.frozen = run.lastT; }

  // Step-by-step replay: the same events in the same order, spaced so each step can be read.
  function schedule(evs) {
    const fire = (e, ms) => timers.push(setTimeout(() => onEvent(e), ms));
    const group = { route: 0, toc: 0, scan: 1, shortlist: 1, verify: 2, clash: 2, result: 2 }, weight = { route: 3, toc: 5, shortlist: 6, clash: 9, result: 9 };
    const D = [3400, 5600, 6800, 3800], groups = [[], [], [], []];
    for (const e of evs) { if (e.type === 'start') fire(e, 0); else groups[group[e.type] ?? 3].push(e); }
    let p = 0;
    groups.forEach((g, i) => {
      if (i === 3) p += 3000;
      const lead = i === 3 ? 0 : D[i] * 0.3, sum = g.reduce((s, e) => s + (weight[e.type] || 1), 0) || 1;
      let acc = 0;
      for (const e of g) { acc += weight[e.type] || 1; fire(e, p + lead + ((D[i] - lead) * acc) / sum); }
      p += D[i];
    });
  }

  // Jump a saved run straight to the end of one step: ?replay=pruned&q=jazz&stop=toc. For stills, and for checking the
  // page where animation is throttled. Each step is played out on the scene's clock before the next begins.
  function settle(ms) { const t = clock(); for (let i = 1; i <= ms / 16; i++) draw(t + i * 16); skew += ms; }
  function seek(rec, stop) {
    const order = ['start', 'route', 'toc', 'scan', 'shortlist', 'verify', 'clash', 'result', 'answer', 'done'], end = order.indexOf(stop);
    start(rec.query, { mode: rec.mode, events: [] });
    let prev = '';
    for (const e of rec.events) {
      if (order.indexOf(e.type) > end) break;
      if (e.type === 'route') { onEvent(e); continue; }   // arrives in the middle of the scans when the whole city is read
      if (prev && e.type !== prev) settle(prev === 'scan' ? 1300 : 700);
      prev = e.type; onEvent(e);
    }
    settle({ scan: 450, clash: 1500 }[stop] || 3400);
    hold = clock();
  }

  // ---------------------------------------------------------------- events
  function onEvent(e) {
    if (!run) return;
    run.events.push(e);
    if (e.t != null && run.frozen == null) run.lastT = e.t;
    const now = clock(), pruned = run.mode === 'pruned', nsec = sections.length;
    switch (e.type) {
      case 'start': {
        run.calls = pruned ? 5 : 1; run.questions = 18 + (pruned ? nsec : 0); run.toScan = pruned ? 0 : dots.length;
        if (pruned) row('toc', `reading ${nsec} lines, one per section`, null, null, null, 'on');
        else row('scan', `reading all ${num(dots.length)} cards`, null, null, null, 'on');
        say(pruned ? `First the decision model reads a table of contents: ${nsec} lines, one for each kind of place in each part of town.`
          : `No table of contents this time. The decision model reads a short card for every one of the ${num(dots.length)} places.`);
        if (e.simulated) { const w = $('#funnel .who'); w.classList.add('sim'); w.innerHTML = `<b>simulated run</b> No model was called. ${esc(e.sim_reason)}`; }
        break;
      }
      case 'route': {
        const on = e.aspects.filter((a) => e.picked.includes(a.id)).slice(0, 6);
        $('#heard').innerHTML = on.length ? `It takes the question to be about ${on.map((a) => `<b>${esc(a.label.toLowerCase())}</b> ${a.p.toFixed(2)}`).join('   ')}` : '';
        break;
      }
      case 'toc': {
        const opened = new Set(e.opened), rescue = new Set(e.rescue), live = [], n = e.opened.length;
        for (const [k, p] of e.sections) { const s = sections[k]; if (!s) continue; s.p = p; s.open = opened.has(k); s.ta = s.open ? 0.5 : 0; s.flash = now; }
        for (const d of dots) { const on = opened.has(d.shard) || rescue.has(d.id); d.ta = on ? 0.72 : 0.1; d.tcb = on ? 1.05 : 0.06; if (on) live.push(d); }
        run.toScan = live.length;
        const openDots = dots.filter((d) => opened.has(d.shard));
        if (openDots.length) frame(openDots, 0.4, 1.2, 0.8);
        goal.pitch = 0.74;
        const kinds = [...new Set(sections.filter((s) => s.open).map((s) => s.kind))], gap = Math.min(0.045, 0.13 / kinds.length) * goal.D;
        for (const s of sections) s.ty = s.open ? (kinds.indexOf(s.kind) + 1) * gap : 0;   // one level per kind of place
        run.secLabels = sections.filter((s) => s.open).sort((p, q) => q.p - p.p).slice(0, 6);
        row('toc', `opened ${n} of ${nsec} sections${rescue.size ? `, plus ${many(rescue.size, 'place', 'places')} found by keyword` : ''}`, live.length, reviewsOf(live), e.t, 'ok');
        row('scan', `reading ${many(live.length, 'card', 'cards')}`, null, null, null, 'on');
        say(`${many(n, 'section is', 'sections are')} worth opening. ${n === 1 ? 'It holds' : 'They hold'} ${many(e.places_opened, 'place', 'places')}. The other ${nsec - n} stay shut, and their reviews go dark.`);
        break;
      }
      case 'scan': {
        run.calls += 1; run.questions += e.scores.length; run.judged += e.scores.length;
        const s = sections[e.shard], dur = (s ? 300 : 160) * run.slow;
        if (s) { s.sweep = { t0: now, dur }; s.ta = Math.max(s.ta, 0.34); }
        for (const [id, p] of e.scores) {
          const d = byId.get(id); if (!d) continue;
          d.revAt = now + dur * (s ? clamp((d.z - s.z0) / (s.z1 - s.z0 || 1), 0, 1) : Math.random()); d.revP = p;
        }
        row('scan', `read ${num(run.judged)} of ${num(Math.max(run.toScan, run.judged))} cards`);
        if (!run.sawScan) {
          run.sawScan = true;
          say(pruned ? 'Next it reads a short card for each place in those sections and answers one question: is this a match? Each yellow frame is one call.'
            : 'For each card it answers one question: is this a match? Each yellow frame is one call, and they all run at once.');
        }
        break;
      }
      case 'shortlist': {
        run.short = true;
        const k = e.ids.length, a = e.above_half;
        run.finalists = e.ids.map((id) => byId.get(id)).filter(Boolean);
        for (const d of run.finalists) { d.fin = true; d.revAt = 0; d.p = e.places[d.id].scan; d.ta = 1; d.tcb = 1.4; d.tis = 22 * Z; pic(d); }
        for (const d of dots) if (!d.fin) { d.tis = 0; d.ta *= 0.55; d.tcb = Math.min(d.tcb, 0.04 + 0.3 * Math.max(d.p, 0)); }
        for (const s of sections) { s.ta = s.open && pruned ? 0.08 : 0; s.ty = 0; }
        run.secLabels = [];
        frame(run.finalists, 0.4, 0.7, 0.72); goal.pitch = 0.7;
        row('scan', `read ${many(e.scanned, 'card', 'cards')}, kept the best ${k}`, k, reviewsOf(run.finalists), e.t, 'ok');
        row('verify', `reading what reviewers wrote about those ${k}`, null, null, null, 'on');
        row('clash', 'comparing the strongest side by side', null, null, null, 'on');
        say(`${a ? `${many(a, 'place looks', 'places look')} like a match` : 'No place is a clear match'}. The ${a ? 'best' : 'closest'} ${k} go on, and now their reviews get read.`);
        break;
      }
      case 'verify': {
        run.calls += 1; run.questions += 1 + Object.keys(e.aspects).length + e.sentences; run.sentences += e.sentences; run.verified += 1;
        const d = byId.get(e.id);
        if (d) { d.fit = e.fit; d.tis = (12 + 26 * e.fit) * Z; d.flash = now; d.tcb = 0.4 + 1.1 * e.fit; d.trd = clamp(e.sentences / Math.max(d.n, 1), 0, 1); }
        row('verify', `judged ${many(run.sentences, 'review sentence', 'review sentences')}, ${run.verified} of ${run.finalists.length} places done`);
        if (!run.sawVerify) { run.sawVerify = true; say('For each of them it reads what reviewers wrote on the topics in the question and judges every sentence: does this back the request? What it reads turns yellow.'); }
        break;
      }
      case 'clash': {
        run.calls += 1; run.questions += 1;
        run.contenders = []; run.nContend = e.contenders; run.topShare = Math.max(...e.ranking.map((r) => r.p), 1e-4);
        for (const r of e.ranking) { const d = byId.get(r.id); if (!d) continue; d.share = r.p; run.contenders.push(d); }
        run.tent = { t0: now, dur: 620 * run.slow, n: e.contenders };
        row('verify', `judged ${many(run.sentences, 'review sentence', 'review sentences')} from ${run.finalists.length} places`, run.finalists.length, reviewsOf(run.finalists), e.t, 'ok');
        row('clash', `comparing the top ${e.contenders} in one call`);
        say(`The strongest ${e.contenders} are compared side by side in a single call. The model has one vote to split among them.`);
        break;
      }
      case 'result': {
        run.frozen = e.t; run.result = e;
        document.body.className = 'done';
        run.top = [];
        e.places.forEach((p, i) => {
          const d = byId.get(p.id); if (!d) return;
          d.rank = i + 1; d.share = p.clash; d.fit = p.fit; d.ta = 1; d.tcb = 1.5; d.tis = i ? 30 * Z : 0; d.win = i ? 0 : 1;
          if (i && p.photos && p.photos[0]) pic(d, p.photos[0].id);
          run.top.push(d);
        });
        run.topShare = Math.max(...run.top.map((d) => d.share), 1e-4);
        for (const d of dots) if (!d.rank) { d.tis = 0; d.ta = d.fin ? 0.45 : Math.max(Math.min(d.ta, 0.3), 0.16); d.tcb = d.fin ? 0.25 : 0.05; d.trd = d.fin ? d.trd : 0; }
        for (const s of sections) s.ta = 0;
        run.winner = run.top[0]; run.weak = e.places[0].fit < 0.5;
        if (e.meter) { run.calls = e.meter.decision_calls; run.questions = e.meter.questions; meters(e.meter.decision_tokens, 0, e.meter.usd_decisions); }
        row('verify', null, null, null, e.t, 'ok');
        row('clash', `compared the top ${run.nContend || run.contenders.length} in one call, ranked the best ${e.places.length}`, e.places.length, reviewsOf(run.top), e.t, 'ok');
        row('write', `${health.gen_model} is writing`, null, null, null, 'on');
        $('#clock-label').textContent = 'from question to ranked answer';
        sheet(e); layout();
        if (run.top.length) { frame(run.top, 0.25, 0.45); goal.pitch = 0.6; hang(e.places[0], now); }
        say(run.weak ? 'Nothing in the city clearly matches this. The closest place is shown, but its reviews only partly back the request.'
          : `Ranked in ${num(e.t)} ms from ${num(run.calls)} calls and ${num(run.questions)} yes-or-no answers. Nothing has been written yet.`);
        break;
      }
      case 'answer': {
        const a = $('#sheet .written'); if (!a) break;
        if (!run.answer) { a.className = 'written'; say('Last step: a language model writes the answer from the reviews that held up.'); }
        run.answer += e.delta;
        a.innerHTML = esc(run.answer) + '<span class="caret"></span>';
        break;
      }
      case 'answer_error': { const a = $('#sheet .written'); if (a) { a.className = 'written wait'; a.textContent = `The answer could not be written: ${e.message}`; } break; }
      case 'done': {
        $('#sheet .caret')?.remove();
        const m = e.meter;
        run.calls = m.decision_calls; run.questions = m.questions;
        meters(m.decision_tokens + m.gen_in, m.gen_out + m.gen_thought, m.usd);
        row('write', m.gen_out ? `wrote ${num(m.gen_out)} tokens after ${num(m.gen_thought)} of thinking` : 'no answer was written', 1, run.winner ? run.winner.n : null, m.gen_out ? e.timings.total_ms : null, 'ok');
        if (run.slow === 1) last = { query: run.query, mode: run.mode, events: run.events.slice() };
        $('#replay').hidden = !last;
        break;
      }
      case 'error': fail(e.message); break;
    }
    if (e.type !== 'done' && e.type !== 'result') meters();
  }

  // place the winner's photos in world space, sized relative to where the camera will settle
  function hang(w, now) {
    const b = box(), D = goal.D, sc = Math.min(1, (b.x1 - b.x0 - 60) / (0.89 * H)), ph = (w.photos || []).slice(0, 4), n = ph.length;
    run.planes = ph.map((p, i) => {
      const o = i - (n - 1) / 2, im = new Image();
      im.onload = () => { im.ok = true; }; im.src = `/photos/${p.id}.jpg`;
      return {
        img: im, x: goal.tx + o * 0.16 * D * sc, y: 0.135 * D, z: goal.tz + 0.2 * D, w: 0.143 * D * sc, h: 0.107 * D * sc, turn: -o * 0.24,
        born: now + (260 + i * 110) * run.slow, label: `photo ${i + 1}  ${clip(p.caption || p.label || '', 22)}`,
      };
    });
  }

  function sheet(e) {
    const [w, ...rest] = e.places, d = byId.get(w.id), sec = d ? sections[d.shard] : null;
    const meta = [w.area, w.price ? '$'.repeat(w.price) : null, `${w.stars} stars`, `${num(w.n_reviews)} reviews`, w.cats.slice(0, 2).join(' and ')].filter(Boolean).map(esc).join(', ');
    const path = [
      sec && sec.p != null ? ['contents', sec.p.toFixed(2)] : null,
      ['place card', w.scan.toFixed(2)], ['reviews', w.overall.toFixed(2)], ['head to head', `${Math.round(w.clash * 100)}%`],
    ].filter(Boolean).map(([k, v]) => `<div><span>${k}</span><b>${v}</b></div>`).join('');
    const ev = e.aspects.map((a) => {
      const led = w.ledger[a.id], v = w.aspects[a.id] ?? 0;
      return `<div class="t" style="--w:${Math.round(v * 100)}%"><span class="k">${esc(a.label.toLowerCase())}</span><span>${led ? `${many(led.n, 'review', 'reviews')}, ${num(led.pos)} positive` : 'no review mentions it'}</span><b>${v.toFixed(2)}</b></div>`;
    }).join('');
    const also = rest.map((p, i) => `<tr><td class="n">${i + 2}</td><td class="k">${esc(clip(p.name, 30))}</td><td>${esc(clip(p.area, 20))}</td><td class="v">${Math.round(p.clash * 100)}%</td></tr>`).join('');
    $('#sheet').innerHTML = `<div class="rank">${run.weak ? `no clear match among ${num(total.places)} places. the closest is` : `best match of ${num(total.places)} places`}</div>
      <h2><i>1</i>${esc(w.name)}</h2><div class="meta">${meta}</div>
      <h3>answer</h3><div class="written wait">${esc(health.gen_model)} is writing</div>
      <h3>${run.weak ? 'what its reviews do show' : 'why it ranks first'}</h3><p class="finding">${esc(w.finding)}</p>
      <h3>how the model scored it at each step</h3><div class="path">${path}</div>
      <h3>what its ${many(w.n_reviews, 'review says', 'reviews say')} on each topic in the question</h3>
      <div class="ev"><div class="t h"><span>topic</span><span>mentioned in</span><b>support</b></div>${ev}</div>
      ${also ? `<h3>runners-up, with their share of the vote</h3><table class="also">${also}</table>` : ''}`;
    $('#col').scrollTop = 0;
  }

  // the benchmark, on the front page: this method beside ordinary search on the same questions
  function bench(b) {
    const NAME = { hybrid: 'keyword and vector search', 'hybrid+rerank': 'keyword and vector search, reranked', 'ours-pruned': 'this page, contents first', 'ours-full': 'this page, whole city' };
    const rows = (b.systems || []).filter((x) => NAME[x.id]);
    if (!b.n || !rows.length) return;
    const us = (id) => rows.find((x) => x.id === id);
    if (us('ours-pruned') && us('ours-full')) {
      NOTE.pruned += ` ${us('ours-pruned').cents.toFixed(1)}¢ a question in the benchmark.`;
      NOTE.full += ` Same quality in the benchmark, at ${us('ours-full').cents.toFixed(1)}¢ a question.`;
      if (!run) $('#mode-note').textContent = NOTE[mode];
    }
    const cents = (c) => (c < 0.005 ? '0¢' : `${c < 0.1 ? c.toFixed(2) : c.toFixed(1)}¢`);
    $('#bench').innerHTML = `<caption>Measured on ${b.n} test questions. Each system's top ${b.k} results were graded blind by ${esc(b.judge)}.</caption>
      <tr><th></th><th>result quality, 0 to 1</th><th>median time</th><th>cost per question</th></tr>`
      + rows.map((x) => `<tr${x.id.startsWith('ours') ? ' class="us"' : ''}><td>${NAME[x.id]}</td><td>${x.ndcg.toFixed(2)}</td><td>${num(x.ms)} ms</td><td>${cents(x.cents)}</td></tr>`).join('');
  }

  // ---------------------------------------------------------------- boot
  async function boot() {
    $('#examples').innerHTML = EXAMPLES.map((q) => `<li><button type="button">${esc(q)}</button></li>`).join('');
    $('#examples').addEventListener('click', (ev) => { if (ev.target.tagName === 'BUTTON') start(ev.target.textContent); });
    $('#ask').addEventListener('submit', (ev) => { ev.preventDefault(); const q = $('#q').value.trim().replace(/\s+/g, ' '); if (q.length > 1) start(q); else $('#q').focus(); });
    $('#q').addEventListener('keydown', (ev) => { if (ev.key === 'Enter' && !ev.shiftKey) { ev.preventDefault(); $('#ask').requestSubmit(); } });
    $('#q').addEventListener('input', grow);
    $('#modes').addEventListener('click', (ev) => {
      const btn = ev.target.closest('button'); if (!btn) return;
      mode = btn.dataset.mode;
      for (const x of $('#modes').children) x.classList.toggle('on', x === btn);
      $('#mode-note').textContent = NOTE[mode];
    });
    $('#mode-note').textContent = NOTE[mode];
    $('#replay').addEventListener('click', () => last && start(last.query, last));
    document.addEventListener('keydown', (ev) => { if (ev.key === 'r' && last && document.activeElement !== $('#q') && !ev.metaKey && !ev.ctrlKey) start(last.query, last); });
    window.addEventListener('resize', resize);
    const [lay, h] = await Promise.all([fetch('/api/places').then((r) => r.json()), fetch('/api/health').then((r) => r.json())]);
    health = h; era.y0 = lay.cloud.y0; era.ny = lay.cloud.ny;
    sections = lay.sections.map((s) => ({ ...s, short: `${s.label.split(/,| and /)[0].toLowerCase()}, ${s.areas.split(',')[0].toLowerCase()}`, dots: [], p: null, open: false, a: 0, ta: 0, y: 0, ty: 0, flash: 0, sweep: null }));
    lay.places.forEach(([id, name, lat, lon, shard, area, photo], i) => {
      const n = lay.cloud.counts[i].reduce((s, v) => s + v, 0);
      const d = { id, name, lat, lon, shard, area, photo, n, R: 0.02 + 0.0018 * Math.sqrt(n), g: 1 / Math.sqrt(1 + n / 700), sec: sections[shard] || { y: 0 }, x: 0, z: 0, k: 1,
        a: 0, ta: 0.5, cb: 0, tcb: 0.55, rd: 0, trd: 0, win: 0, is: 0, tis: 0, p: -1, fit: null, share: 0, rank: 0, fin: false, revAt: 0, flash: 0 };
      dots.push(d); byId.set(id, d);
      if (sections[shard]) sections[shard].dots.push(d);
    });
    total.places = dots.length; total.reviews = reviewsOf(dots);
    world(); resize(); cloudInit(lay.cloud.counts);
    Object.assign(cam, goal); const b = box(); cam.cx = (b.x0 + b.x1) / 2; cam.cy = (b.y0 + b.y1) / 2;
    // a sample of the photos in the data, shown where they were taken
    const withPhoto = dots.filter((d) => d.photo && Math.hypot(d.x, d.z) < cityR);
    for (let i = 0; i < 70 && withPhoto.length; i++) { const d = withPhoto.splice(Math.floor(Math.random() * withPhoto.length), 1)[0]; pic(d); d.tis = 10 * Z; }
    $('#metro').textContent = h.metro.toLowerCase();
    $('#tot-p').textContent = num(total.places); $('#tot-r').textContent = num(total.reviews);
    $('#yr0').textContent = era.y0; $('#yr1').textContent = era.y0 + era.ny - 1;
    requestAnimationFrame(loop);
    fetch('/api/bench').then((r) => r.json()).then(bench).catch(() => {});
    const params = new URLSearchParams(location.search), q = params.get('q');
    if (params.has('replay')) {
      const r = await fetch(`/api/last?mode=${encodeURIComponent(params.get('replay') || '')}&q=${encodeURIComponent(q || '')}`).then((x) => x.json());
      if (r.events.length) { last = r; if (params.has('stop')) seek(r, params.get('stop')); else start(r.query, r); }
    } else if (q) start(q);
    else $('#q').focus();
  }
  boot();
})();
