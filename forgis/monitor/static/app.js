// three.js (CDN) is imported dynamically in the 3D section below: a static import that
// fails (offline, CDN down) would stop this whole module, STOP button included.
const $ = id => document.getElementById(id);
const KEY = new URLSearchParams(location.search).get('key');
const withKey = u => KEY ? u + (u.includes('?') ? '&' : '?') + 'key=' + KEY : u;
const post = (u, body) => fetch(withKey(u), {
  method: 'POST',
  headers: { 'X-Monitor': '1', 'Content-Type': 'application/json' },
  body: JSON.stringify(body || {}),
  keepalive: true,
});
const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : (+v).toFixed(d);

/* ---------- messages (never alert(): a modal dialog blocks STOP in this tab) ---------- */
let msgTimer;
function say(text, bad) {
  const m = $('msg');
  m.textContent = text; m.classList.remove('hidden');
  m.style.background = bad ? '' : '#264d26';
  clearTimeout(msgTimer);
  if (!bad) msgTimer = setTimeout(() => m.classList.add('hidden'), 5000);
}

/* ---------- STOP: always available, also Space/Esc ---------- */
// A browser opens at most 6 connections per host and each tab holds 3 (SSE + 2 MJPEG):
// with two tabs open a STOP waits in the browser for a free one. So: no answer within
// 0.5 s -> say so and close this tab's streams, which lets the queued STOP out.
function freeConnections() {
  for (const c of ['cam1', 'cam2']) { $('img-' + c).removeAttribute('src'); camPaused[c] = true; }
  document.querySelectorAll('.cam button[data-cam]').forEach(b => b.textContent = 'resume');
  es.close();
}
function stop() {
  const slow = setTimeout(() => {
    say('STOP NOT CONFIRMED: use the emergency stop. (Closed this tab\'s streams to get it through.)', true);
    freeConnections();
  }, 500);
  post('/api/stop')
    .then(r => r.json().then(j => {
      clearTimeout(slow);
      if (r.ok && j.ok && j.results.latch) say('STOP sent: ' + j.results.stop + ' - but a bench on this computer did NOT get it (' + j.results.latch + '): Ctrl-C it', true);
      else if (r.ok && j.ok) say('STOP sent: ' + j.results.stop, false);
      else say('STOP FAILED: ' + JSON.stringify(j.results || j.error) + ': use the emergency stop', true);
    }))
    .catch(e => { clearTimeout(slow); say('STOP FAILED (' + e + '): use the emergency stop', true); })
    .finally(() => { if (es.readyState === EventSource.CLOSED) openEvents(); });
}
$('stop').onclick = stop;
addEventListener('keydown', e => {
  if (e.code === 'Space' || e.code === 'Escape') { e.preventDefault(); if (!e.repeat) stop(); }
});
// Space on a focused button clicks it on keyup in some browsers: never a motion button
addEventListener('keyup', e => { if (e.code === 'Space') e.preventDefault(); });

/* ---------- camera pause ---------- */
const camPaused = { cam1: false, cam2: false };
document.querySelectorAll('.cam button[data-cam]').forEach(b => b.onclick = () => {
  const cam = b.dataset.cam;
  camPaused[cam] = !camPaused[cam];
  const img = $('img-' + cam);
  if (camPaused[cam]) { img.removeAttribute('src'); b.textContent = 'resume'; }
  else { img.src = withKey('/cam/' + cam + '.mjpg'); b.textContent = 'pause'; }
});
let globalPause = false;
$('campause').onclick = () => {
  globalPause = !globalPause;
  post('/api/cameras', { paused: globalPause });
  $('campause').textContent = globalPause ? 'resume cameras' : 'pause cameras';
};
if (KEY) for (const c of ['cam1', 'cam2']) $('img-' + c).src = withKey('/cam/' + c + '.mjpg');

/* ---------- motion actions ---------- */
const CONFIRM = {
  go_home: 'The ARM will move to home: lift to z 0.25 m then joint move at 0.1 rad/s',
  gripper_open: 'The GRIPPER fingers will open',
  gripper_close: 'The GRIPPER fingers will close',
  freedrive_on: 'The ARM will go limp (freedrive ON)',
  freedrive_off: 'Freedrive OFF: the arm will hold position again',
  recover: 'The ARM will recover from protective stop',
};
document.querySelectorAll('#motion-panel button').forEach(b => b.onclick = () => {
  const yes = confirm(CONFIRM[b.dataset.act] + '\n\nSomeone must be at the emergency stop.');
  b.blur();   // focus left on a motion button + Space (STOP) must never click it
  if (yes)
    post('/api/action', { action: b.dataset.act, confirm: true })
      .then(r => r.json()).then(r => { if (!r.ok) say('Refused: ' + r.error, true); })
      .catch(e => say('Action request failed: ' + e, true));
});

/* ---------- sparklines ---------- */
function spark(series, w = 90, h = 22, color = '#6cf') {
  const vals = series.filter(v => v !== null && v !== undefined);
  if (!vals.length) return '';
  const lo = Math.min(...vals), hi = Math.max(...vals), span = (hi - lo) || 1;
  const pts = series.map((v, i) => v == null ? null :
    `${(i / (series.length - 1) * w).toFixed(1)},${(h - 2 - (v - lo) / span * (h - 4)).toFixed(1)}`)
    .filter(Boolean).join(' ');
  return `<svg class="spark" width="${w}" height="${h}"><polyline points="${pts}" fill="none" stroke="${color}" stroke-width="1"/></svg>`;
}
const hist = { temp: [[], [], [], [], [], []], cur: [[], [], [], [], [], []] };
function pushHistory(h) {
  for (const e of h) for (let i = 0; i < 6; i++) {
    hist.temp[i].push(e.temp && e.temp[i]); hist.cur[i].push(e.cur && e.cur[i]);
    if (hist.temp[i].length > 300) { hist.temp[i].shift(); hist.cur[i].shift(); }
  }
}
let lastHistT = 0;
function appendHistoryPoint(joints) {
  for (let i = 0; i < 6; i++) {
    hist.temp[i].push(joints[i].temp); hist.cur[i].push(joints[i].current);
    if (hist.temp[i].length > 300) { hist.temp[i].shift(); hist.cur[i].shift(); }
  }
}

/* ---------- joint table ---------- */
function bar(j) {
  const lo = j.lim_lo ?? -360, hi = j.lim_hi ?? 360, span = hi - lo || 1;
  const p = Math.max(0, Math.min(100, (j.deg - lo) / span * 100));
  const t = j.target_deg == null ? null : Math.max(0, Math.min(100, (j.target_deg - lo) / span * 100));
  return `<div class="barwrap"><div class="barlim"></div>` +
    (t === null ? '' : `<div class="bart" style="left:${t}%"></div>`) +
    `<div class="barp" style="left:${p}%"></div></div>`;
}
function renderJoints(joints) {
  const tb = document.querySelector('#joints tbody');
  tb.innerHTML = joints.map((j, i) => `<tr>
    <td>${j.name}</td><td>${fmt(j.deg)}</td><td class="bar">${bar(j)}</td>
    <td>${fmt(j.target_deg)}</td><td>${fmt(j.vel, 2)}</td>
    <td>${fmt(j.current, 2)}</td>
    <td class="temp-${j.temp_level}">${fmt(j.temp, 0)}</td>
    <td>${spark(hist.temp[i], 90, 20, '#fc6')}</td>
    <td>${spark(hist.cur[i], 90, 20, '#6cf')}</td></tr>`).join('');
}

/* ---------- snapshot -> UI ---------- */
let snap;
function render(s) {
  snap = s;
  const st = s.state || {}, d = s.derived || {};
  const mode = st.mode || (s.reachable ? '?' : '—');
  $('mode').textContent = mode.toUpperCase();
  $('mode').classList.toggle('bad', mode === 'protective_stop');
  $('moving').textContent = st.moving ? 'YES' : 'no';
  $('speed').textContent = fmt((st.speed_scaling ?? 0) * 100, 0) + '%';
  const stale = s.staleness || {};
  $('age').textContent = fmt(stale.stale_s, 2) + ' s';
  $('age').style.color = stale.stale ? '#f66' : '';
  $('banner').classList.toggle('hidden', s.reachable);
  if (!s.reachable) $('banner').textContent = 'CELL UNREACHABLE: ' + (s.unreachable_reason || '');

  if (d.joints) {
    if (performance.now() - lastHistT > 900) { appendHistoryPoint(d.joints); lastHistT = performance.now(); }
    renderJoints(d.joints);
  }
  $('volts').textContent = typeof d.voltages === 'string' ? d.voltages
    : Object.entries(d.voltages || {}).map(([k, v]) => `${k}=${fmt(v, 2)}V`).join(' ');
  if (d.tcp) $('tcp').textContent =
    `x ${fmt(d.tcp.mm[0])}  y ${fmt(d.tcp.mm[1])}  z ${fmt(d.tcp.mm[2])} mm\n` +
    `roll ${fmt(d.tcp.rpy_deg[0])}  pitch ${fmt(d.tcp.rpy_deg[1])}  yaw ${fmt(d.tcp.rpy_deg[2])} deg`;
  if (d.wrench) $('wrench').textContent = 'wrench ' + d.wrench.map(v => fmt(v, 1)).join(' ') + '  (N, N·m)';
  if (d.fk_error && d.fk_error.mm !== undefined)
    $('fk').textContent = `FK vs reported TCP: ${d.fk_error.mm.toFixed(1)} mm / ${d.fk_error.deg.toFixed(2)}°`;
  const io = v => typeof v === 'number' ? (v >>> 0).toString(2).padStart(8, '0')
    : (v || []).map(x => x ? 1 : 0).join('');
  $('din').textContent = io(d.digital_in);
  $('dout').textContent = io(d.digital_out);
  const g = s.gripper;
  $('grip').textContent = g ? `${fmt(g.width * 1000)} mm  busy=${!!g.busy}  grip=${!!g.grip_detected}`
    : (s.gripper_error || '—');
  $('motion').textContent = s.motion.busy ? 'busy' :
    (s.motion.last ? `${s.motion.last.action}: ${s.motion.last.ok ? 'ok' : 'FAILED ' + s.motion.last.error}` : 'idle');

  for (const c of ['cam1', 'cam2']) {
    const m = (s.cameras || {})[c] || {};
    $(c + 'age').textContent = m.error ? 'ERR' :
      (m.age_s == null ? 'no frame' : fmt(m.age_s, 1) + ' s');
  }

  const mp = $('motion-panel');
  mp.classList.toggle('hidden', !s.allow_motion);
  mp.querySelectorAll('button').forEach(b => {
    const a = b.dataset.act;
    let ok = s.allow_motion && !s.motion.busy && !st.moving;
    if (['go_home', 'gripper_open', 'gripper_close', 'freedrive_on'].includes(a)) ok &&= mode === 'ready';
    if (a === 'freedrive_off') ok = s.allow_motion && mode === 'freedrive';
    if (a === 'recover') ok = s.allow_motion && mode === 'protective_stop' && !s.motion.busy;
    b.disabled = !ok;
  });

  update3D(d);
}

/* ---------- SSE ---------- */
let es;
function openEvents() {
  es = new EventSource(withKey('/events'));
  es.addEventListener('init', e => {
    const d = JSON.parse(e.data);
    pushHistory(d.history || []);
    render(d.snapshot);
  });
  es.addEventListener('snapshot', e => render(JSON.parse(e.data)));
  // lost the server: the numbers on screen are frozen, say so; no motion from stale data
  es.onerror = () => {
    $('banner').textContent = 'NO LIVE DATA from the monitor server: values frozen';
    $('banner').classList.remove('hidden');
    document.querySelectorAll('#motion-panel button').forEach(b => b.disabled = true);
  };
}
openEvents();

/* ---------- 3D ---------- */
let lastFrames = null, lastTarget = null, lastWidth = 0, dirty3d = false;
let THREE, OrbitControls;
try {
  [THREE, { OrbitControls }] = await Promise.all([
    import('three'), import('three/addons/controls/OrbitControls.js')]);
} catch (e) {
  $('view3d').textContent = '3D view unavailable (three.js not loaded): ' + e;
  throw e;   // only the 3D view stops; STOP, SSE and cameras are already wired up
}
const div = $('view3d');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(div.clientWidth, div.clientHeight);
div.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0a0a0a);
const camera = new THREE.PerspectiveCamera(50, div.clientWidth / div.clientHeight, 0.01, 50);
camera.up.set(0, 0, 1);                     // z-up base frame
camera.position.set(1.2, -1.2, 1.0);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.3, 0.3);
scene.add(new THREE.AmbientLight(0xffffff, 0.7));
const dl = new THREE.DirectionalLight(0xffffff, 1.2); dl.position.set(1, -1, 2); scene.add(dl);
const grid = new THREE.GridHelper(2, 20, 0x335533, 0x223322);  // xy grid in z-up
grid.rotation.x = Math.PI / 2; scene.add(grid);
const table = new THREE.Mesh(new THREE.PlaneGeometry(2, 2),
  new THREE.MeshStandardMaterial({ color: 0x28323a, transparent: true, opacity: 0.35 }));
table.position.z = 0.0035; scene.add(table);

const matArm = new THREE.MeshStandardMaterial({ color: 0x7f9dbf });
const matJoint = new THREE.MeshStandardMaterial({ color: 0x5a708a });
const matGhost = new THREE.MeshStandardMaterial({ color: 0x888888, transparent: true, opacity: 0.25 });
const matBody = new THREE.MeshStandardMaterial({ color: 0x2a2a2a });
const matFing = new THREE.MeshStandardMaterial({ color: 0x8c9299, transparent: true, opacity: 0.7 });

function decompose(f) {
  const m = new THREE.Matrix4().fromArray(f).transpose();  // numpy row-major -> three
  const p = new THREE.Vector3(), q = new THREE.Quaternion(), s = new THREE.Vector3();
  m.decompose(p, q, s); return { p, q };
}
function cyl(a, b, r, mat) {
  const d = b.clone().sub(a), len = d.length();
  const g = new THREE.CylinderGeometry(r, r, Math.max(len, 1e-4), 16);
  const mesh = new THREE.Mesh(g, mat);
  mesh.position.copy(a).addScaledVector(d, 0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize());
  return mesh;
}
const armGroup = new THREE.Group(), ghostGroup = new THREE.Group();
const gripGroup = new THREE.Group();   // in tool0 frame
const TCP_Z = 0.240;   // tool.yaml, fk.py TCP_FROM_TOOL0_M: flange face to the closed fingertips' ends
const tcpMark = new THREE.Mesh(new THREE.SphereGeometry(0.008, 12, 8), new THREE.MeshBasicMaterial({ color: 0xff4040 }));
tcpMark.userData.mark = 'tcp';
scene.add(armGroup, ghostGroup, gripGroup, tcpMark);
gripGroup.visible = tcpMark.visible = false;   // until the first frames arrive: not at the base origin
{ // 2F-140: coupling at z 0.011, body d.085 h.115, closed fingertips at TCP_Z, close along x
  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.0425, 0.0425, 0.115, 20), matBody);
  body.rotation.x = Math.PI / 2; body.position.z = 0.011 + 0.115 / 2; gripGroup.add(body);
  gripGroup.userData.fingers = [];
  for (const side of [-1, 1]) {
    const f = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.045, 0.117), matFing);
    f.position.set(0, 0, TCP_Z - 0.117 / 2);
    gripGroup.add(f); gripGroup.userData.fingers.push({ mesh: f, side });
  }
}
// The frames are ur_description's link frames, each on its joint's axis: shoulder-lift and elbow in the plane through
// the base axis, wrist 1 d4 = 0.174 m out of it along the elbow axis. The UR12e's links are not on the lines between
// them: the upper arm sits 0.1762 m out along the shoulder-lift axis, the forearm 0.0393 m out along the elbow axis,
// and the wrist-1 housing runs from the forearm 0.135 m along its own axis to the wrist_1 origin (ur_description
// config/ur12e/visual_parameters.yaml, as sim/assets/make_urdf.py; its meshes put the tube centres within 4 mm of
// these). Straight lines between the origins put the upper arm on the base axis and skew the forearm (16.5 deg).
const UPPER_ARM_Z = 0.1762, FOREARM_Z = 0.0393, WRIST1_Z = -0.135;
const alongZ = (p, f, dz) => p.clone().add(new THREE.Vector3(0, 0, dz).applyQuaternion(f.q));   // p + dz * f's z axis
// frames [base, shoulder, upper_arm, forearm, wrist_1, wrist_2, wrist_3, tool0, tcp] -> [from, to, radius, kind]
function armBodies(fr) {
  const [base, sh, ua, fa, w1, w2, w3] = fr;
  const ua0 = alongZ(ua.p, ua, UPPER_ARM_Z), ua1 = alongZ(fa.p, ua, UPPER_ARM_Z);
  const fa0 = alongZ(fa.p, fa, FOREARM_Z), fa1 = alongZ(w1.p, w1, WRIST1_Z);
  return [
    [base.p, sh.p, 0.075, 'base'],   // base and shoulder-pan housing
    [ua.p, ua0, 0.07, 'joint'],      // shoulder-lift housing, along its axis
    [ua0, ua1, 0.055, 'link'],       // upper arm
    [ua1, fa.p, 0.06, 'joint'],      // elbow housing, along its axis
    [fa0, fa1, 0.045, 'link'],       // forearm
    [fa1, w1.p, 0.045, 'joint'],     // wrist-1 housing, along its axis
    [w1.p, w2.p, 0.045, 'joint'],    // wrist 2
    [w2.p, w3.p, 0.045, 'joint'],    // wrist 3, to the flange (tool0)
  ];
}
function rebuild(group, frames, ghost) {
  for (const c of group.children) c.geometry.dispose();   // else GPU buffers leak at 10 Hz
  group.clear();
  for (const [a, b, r, kind] of armBodies(frames)) {
    const mat = ghost ? matGhost : kind === 'link' ? matArm : matJoint;
    if (a.distanceTo(b) > 1e-4) group.add(cyl(a, b, r, mat));
    if (kind === 'link') continue;
    for (const p of kind === 'base' ? [b] : [a, b]) {   // round the housings' ends
      const j = new THREE.Mesh(new THREE.SphereGeometry(r, 16, 12), mat);
      j.position.copy(p); group.add(j);
    }
  }
}
function update3D(d) {
  if (!d.frames_actual) return;
  lastFrames = d.frames_actual; lastTarget = d.frames_target;
  lastWidth = snap && snap.gripper ? snap.gripper.width : lastWidth;
  dirty3d = true;
}
function animate() {
  requestAnimationFrame(animate);
  if (lastFrames && dirty3d) {
    dirty3d = false;
    const frames = lastFrames.map(decompose);
    rebuild(armGroup, frames, false);
    const t0 = frames[7];
    gripGroup.position.copy(t0.p); gripGroup.quaternion.copy(t0.q);
    tcpMark.position.copy(frames[8].p);
    gripGroup.visible = tcpMark.visible = true;
    const gap = Math.max(0, Math.min(0.14, (lastWidth - 0.0148) / (0.1384 - 0.0148) * 0.14));
    for (const { mesh, side } of gripGroup.userData.fingers) mesh.position.x = side * (gap / 2 + 0.02);
    if (lastTarget) {
      const tf = lastTarget.map(decompose);
      const same = tf[8].p.distanceTo(frames[8].p) < 1e-3;
      ghostGroup.visible = !same;
      if (!same) rebuild(ghostGroup, tf, true);
    } else ghostGroup.visible = false;
  }
  controls.update(); renderer.render(scene, camera);
}
animate();
addEventListener('resize', () => {
  camera.aspect = div.clientWidth / div.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(div.clientWidth, div.clientHeight);
});
