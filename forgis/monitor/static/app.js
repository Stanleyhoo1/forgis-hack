// three.js (CDN) is imported dynamically in the 3D section below: a static import that
// fails (offline, CDN down) would stop this whole module, STOP button included.
const $ = id => document.getElementById(id);
const KEY = new URLSearchParams(location.search).get('key');
const withKey = u => KEY ? u + (u.includes('?') ? '&' : '?') + 'key=' + KEY : u;
const VIEWER = Math.random().toString(36).slice(2) + Date.now().toString(36);
const post = (u, body) => fetch(withKey(u), {
  method: 'POST',
  headers: { 'X-Monitor': '1', 'X-Monitor-Tab': VIEWER, 'Content-Type': 'application/json' },
  body: JSON.stringify(body || {}),
  keepalive: true,
});
const clog = (level, msg) => post('/api/log', { level, msg }).catch(() => {});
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

let es;
const camPaused = { cam1: false, cam2: false };
const camState = { cam1: { etag: null, url: null }, cam2: { etag: null, url: null } };
let camPollOn = true;    // set false by the STOP safety net, true again after it
let snap;

/* ---------- STOP: always available, also Space/Esc ---------- */
// each tab holds ONE long-lived connection (the SSE): a browser opens at most 6
// per host, so the STOP POST is never queued behind this tab's own streams.
// Still: no answer within 0.5 s -> say so, close the SSE and stop camera polling
// in this tab to get the STOP through; reopen when it settles.
function freeConnections() {
  camPollOn = false;
  if (es) es.close();
}
function stop(trigger) {
  cancelConfirm('cancel');
  const t0 = performance.now();
  const slow = setTimeout(() => {
    say('STOP NOT CONFIRMED: use the emergency stop. (Closed this tab\'s streams to get it through.)', true);
    clog('error', 'STOP NOT CONFIRMED after 0.5 s');
    freeConnections();
  }, 500);
  post('/api/stop', { trigger: trigger || 'button' })
    .then(r => r.json().then(j => {
      clearTimeout(slow);
      const ms = Math.round(performance.now() - t0);
      clog('info', 'STOP round trip ' + ms + ' ms');
      if (r.ok && j.ok && j.results.latch) {
        clog('error', 'STOP latch failed: ' + j.results.latch);
        say('STOP sent: ' + j.results.stop + ' - but a bench on this computer did NOT get it (' + j.results.latch + '): Ctrl-C it', true);
      } else if (r.ok && j.ok) say('STOP sent: ' + j.results.stop, false);
      else say('STOP FAILED: ' + JSON.stringify(j.results || j.error) + ': use the emergency stop', true);
    }))
    .catch(e => { clearTimeout(slow); say('STOP FAILED (' + e + '): use the emergency stop', true); })
    .finally(() => {
      if (es.readyState === EventSource.CLOSED) { camPollOn = true; openEvents(); }
    });
}
$('stop').onclick = () => stop('button');
addEventListener('keydown', e => {
  if (e.code !== 'Space' && e.code !== 'Escape') return;
  const inSearch = e.target === $('logsearch');
  if (inSearch && e.code === 'Space') return;               // types a space
  e.preventDefault();                                        // Space never scrolls/opens a select
  if (e.repeat) return;
  if (inSearch) {                                            // Esc in the search box
    e.target.value = ''; e.target.blur(); renderLogs(); return;
  }
  stop(e.code === 'Space' ? 'Space' : 'Escape');
});
// Space on a focused button clicks it on keyup in some browsers: never a motion button
addEventListener('keyup', e => { if (e.code === 'Space') e.preventDefault(); });

/* ---------- cameras: short polls, one per cam period ---------- */
document.querySelectorAll('.cam button[data-cam]').forEach(b => b.onclick = () => {
  const cam = b.dataset.cam;
  camPaused[cam] = !camPaused[cam];
  if (camPaused[cam]) { $('img-' + cam).removeAttribute('src'); b.textContent = 'resume'; }
  else b.textContent = 'pause';
});
let globalPause = false;
let cam2Overlay = false;
const overlayCb = $('cam2-overlay');
if (overlayCb) {
  overlayCb.onchange = () => {
    cam2Overlay = !!overlayCb.checked;
    camState.cam2.etag = null;
  };
}
$('campause').onclick = () => {
  globalPause = !globalPause;
  post('/api/cameras', { paused: globalPause });
  $('campause').textContent = globalPause ? 'resume cameras' : 'pause cameras';
};
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function camLoop(c) {
  const st = camState[c];
  while (true) {
    const fps = (snap && snap.cam_fps) || 1;
    await sleep(Math.max(200, 1000 / fps));
    const pausedByServer = snap && snap.cameras && snap.cameras[c] && snap.cameras[c].paused;
    if (!camPollOn || camPaused[c] || pausedByServer || document.hidden) continue;
    try {
      const ctl = new AbortController();
      const to = setTimeout(() => ctl.abort(), 3000);
      const ov = (c === 'cam2' && cam2Overlay) ? '&overlay=detect' : '';
      const r = await fetch(withKey('/api/cam/' + c + '.jpg?v=' + VIEWER + ov), {
        headers: st.etag ? { 'If-None-Match': st.etag } : {},
        signal: ctl.signal,
      });
      clearTimeout(to);
      if (r.status === 200) {
        const blob = await r.blob();
        const old = st.url;
        st.url = URL.createObjectURL(blob);
        st.etag = r.headers.get('ETag');
        $('img-' + c).src = st.url;
        if (old) URL.revokeObjectURL(old);
      }   // 204 (no frame yet) / 304 (same frame): nothing to do
    } catch (e) { /* aborted or offline: try again next period */ }
  }
}
camLoop('cam1'); camLoop('cam2');

/* ---------- motion actions: in-page two-step confirm, never modal ---------- */
const STOP_BENCH_WARN = ' — Stop the bench / any active script first!';
const INACTIVE_RUNNER_STATES = new Set(['idle', 'done', 'stopped', 'error']);
const FALSY_ACTIVE_STRINGS = new Set(['false', '0', 'no', 'off', 'inactive', 'idle', 'done', 'stopped', 'error']);
function parseActiveFlag(val) {
  if (val === null || val === undefined) return null;
  if (typeof val === 'boolean') return val;
  if (typeof val === 'number') return (Number.isFinite(val) && val === 0) ? false : true;
  if (typeof val === 'string') {
    const s = val.trim().toLowerCase();
    if (!s) return null;
    return !FALSY_ACTIVE_STRINGS.has(s);
  }
  return !!val;
}
function externalRunnerActive(rs) {
  if (!rs || !rs.present) return null;
  if (rs.parse_error || rs.error) return 'unreadable run_status.json (' + (rs.parse_error || rs.error) + ')';
  if (rs.stale) return null;
  const rd = rs.data;
  if (!rd || typeof rd !== 'object') return 'invalid run_status.json';
  const runner = rd.runner || 'external runner';
  const act = parseActiveFlag(rd.active);
  if (act === true) return runner;
  if (act === false) return null;
  const st = String(rd.stage ?? rd.state ?? '').trim().toLowerCase();
  if (!st) return runner;
  return !INACTIVE_RUNNER_STATES.has(st) ? runner : null;
}
const CONFIRM = {
  go_home: 'The ARM will move to home: lift to transit z then joint move at 0.1 rad/s' + STOP_BENCH_WARN,
  goto_pose: p => `The ARM will move to pose '${p}': lift to transit z then joint move at 0.1 rad/s` + STOP_BENCH_WARN,
  gripper_open: 'The GRIPPER fingers will open' + STOP_BENCH_WARN,
  gripper_close: 'The GRIPPER fingers will close' + STOP_BENCH_WARN,
  freedrive_on: 'The ARM will go limp (freedrive ON)' + STOP_BENCH_WARN,
  freedrive_off: 'Freedrive OFF: the arm will hold position again',
  recover: 'The ARM will recover from protective stop' + STOP_BENCH_WARN,
};
let pending = null;   // {act, pose, timer}
function cancelConfirm(why) {
  if (!pending) return;
  const act = pending.pose ? `${pending.act}(${pending.pose})` : pending.act;
  clearInterval(pending.timer);
  pending = null;
  $('confirm-row').classList.add('hidden');
  if (why === 'expired') clog('info', 'confirm expired: ' + act);
  else if (why) clog('info', 'confirm cancelled: ' + act);
}
function showConfirm(act, pose) {
  cancelConfirm();
  const msg = typeof CONFIRM[act] === 'function' ? CONFIRM[act](pose) : CONFIRM[act];
  $('confirm-go').textContent = 'Confirm: ' + msg;
  $('confirm-row').classList.remove('hidden');
  const deadline = performance.now() + 5000;
  pending = { act, pose: pose || null, timer: setInterval(() => {
    const left = deadline - performance.now();
    if (left <= 0) cancelConfirm('expired');
    else $('confirm-count').textContent = (left / 1000).toFixed(1) + ' s';
  }, 100) };
  $('confirm-count').textContent = '5.0 s';
}
function whyNot(act) {
  const st = (snap && snap.state) || {};
  const mode = st.mode, moving = st.moving;
  if (!snap || !snap.allow_motion) return 'motion is disabled';
  if (snap.motion && snap.motion.busy) return 'another action is running';
  if (!['freedrive_off', 'recover'].includes(act)) {
    const ext = externalRunnerActive(snap.run_status);
    if (ext) return `external runner '${ext}' is active — stop the bench / any active script first`;
  }
  if (['go_home', 'goto_pose', 'gripper_open', 'gripper_close', 'freedrive_on'].includes(act)) {
    if (moving) return 'the arm is moving';
    if (mode !== 'ready') return `the arm is '${mode}', not 'ready'`;
  } else if (act === 'freedrive_off' && mode !== 'freedrive') {
    return `the arm is '${mode}', not 'freedrive'`;
  } else if (act === 'recover' && mode !== 'protective_stop') {
    return `the arm is '${mode}', not 'protective_stop'`;
  }
  return null;
}
document.querySelectorAll('#motion-panel button[data-act]').forEach(b => b.onclick = e => {
  if (e.detail === 0) return;   // a keyboard 'click' (Space/Enter) never starts motion
  b.blur();
  const act = b.dataset.act;
  const pose = act === 'goto_pose' ? ($('pose-select') && $('pose-select').value) : null;
  if (act === 'goto_pose' && !pose) { say('Refused: no pose selected', true); return; }
  showConfirm(act, pose);
});
$('confirm-cancel').onclick = e => { if (e.detail === 0) return; e.target.blur(); cancelConfirm('cancel'); };
$('confirm-go').onclick = e => {
  if (e.detail === 0) return;
  e.target.blur();
  if (!pending) return;
  const { act, pose } = pending;
  cancelConfirm();
  const bad = whyNot(act);   // render() may have disabled it since the first click
  if (bad) { say('Refused: ' + bad, true); return; }
  const body = { action: act, confirm: true };
  if (pose) body.pose = pose;
  post('/api/action', body)
    .then(r => r.json()).then(r => { if (!r.ok) say('Refused: ' + r.error, true); })
    .catch(e => say('Action request failed: ' + e, true));
};

/* ---------- run controls: cooperative pause-after-cycle & abort (STOP) ---------- */
if ($('run-pause')) {
  $('run-pause').onclick = e => {
    if (e.detail === 0) return;
    e.target.blur();
    const cur = !!(snap && snap.pause_after_cycle && snap.pause_after_cycle.paused);
    post('/api/run/pause', { paused: !cur })
      .then(r => r.json())
      .then(j => {
        if (!j.ok) say('Pause toggle failed: ' + j.error, true);
        else say(j.paused ? 'Pause-after-cycle armed' : 'Pause-after-cycle cleared', false);
      })
      .catch(err => say('Pause request failed: ' + err, true));
  };
}
if ($('run-abort')) {
  $('run-abort').onclick = e => {
    e.target.blur();
    stop('button');
  };
}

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
  $('motion').textContent = (s.motion.busy ? 'busy' :
    (s.motion.last ? `${s.motion.last.action}${s.motion.last.pose ? '(' + s.motion.last.pose + ')' : ''}: ${s.motion.last.ok ? 'ok' : 'FAILED ' + s.motion.last.error}` : 'idle'))
    + (s.last_stop ? ` | last STOP (${s.last_stop.reason}): ${s.last_stop.results?.stop ?? ''}` : '');

  const rs = s.run_status || {};
  const advEl = $('run-advisory');
  if ($('run-status')) {
    const parseErr = rs.parse_error || rs.error;
    const staleS = rs.stale_s ?? rs.age_s;
    if (!rs.present) {
      $('run-status').textContent = 'Run status unknown (no runner reporting)';
      $('run-stale').classList.add('hidden');
      if (advEl) {
        advEl.textContent = 'Run-status interlock is advisory until a runner writes ~/.forgis/run_status.json with a <10 s heartbeat.';
        advEl.classList.remove('hidden');
      }
    } else if (parseErr) {
      $('run-status').textContent = 'Run status unknown (unreadable/corrupt — motion blocked: ' + parseErr + ')';
      $('run-stale').textContent = 'CORRUPT';
      $('run-stale').classList.remove('hidden');
      if (advEl) {
        advEl.textContent = 'Fail-closed: fix or remove ~/.forgis/run_status.json and stop any active script first.';
        advEl.classList.remove('hidden');
      }
    } else if (rs.stale) {
      $('run-status').textContent = 'Run status unknown (no runner reporting; stale ' + fmt(staleS, 1) + 's)';
      $('run-stale').textContent = 'STALE';
      $('run-stale').classList.remove('hidden');
      if (advEl) {
        advEl.textContent = 'Run-status interlock is advisory until a runner writes ~/.forgis/run_status.json with a <10 s heartbeat.';
        advEl.classList.remove('hidden');
      }
    } else {
      const rd = rs.data || {};
      const parts = [];
      if (rd.runner) parts.push(rd.runner);
      if (rd.stage) parts.push('stage=' + rd.stage);
      else if (rd.state) parts.push('state=' + rd.state);
      if (rd.cycle != null) parts.push('cycle=' + rd.cycle);
      if (rd.kit_progress) parts.push('kit=' + (typeof rd.kit_progress === 'string' ? rd.kit_progress : JSON.stringify(rd.kit_progress)));
      if (rd.active_block) parts.push('block=' + rd.active_block);
      if (rd.last_verdict) parts.push('verdict=' + rd.last_verdict);
      if (staleS != null) parts.push('age=' + fmt(staleS, 1) + 's');
      $('run-status').textContent = parts.join(' | ') || 'active';
      $('run-stale').classList.add('hidden');
      if (advEl) {
        advEl.textContent = 'Live runner heartbeat (<10 s): interlock active.';
        advEl.classList.remove('hidden');
      }
    }
  }
  const pbtn = $('run-pause');
  if (pbtn) {
    const pinfo = s.pause_after_cycle || {};
    const paused = !!pinfo.paused;
    const supported = !!pinfo.supported;
    if (!supported && !paused) {
      pbtn.disabled = true;
      pbtn.textContent = 'Pause after cycle (not wired to any runner yet)';
      pbtn.classList.remove('active-pause');
    } else if (!supported && paused) {
      pbtn.disabled = false;
      pbtn.textContent = 'Clear stale pause latch';
      pbtn.classList.add('active-pause');
    } else {
      pbtn.disabled = false;
      pbtn.textContent = paused ? 'Resume (clear pause)' : 'Pause after cycle';
      pbtn.classList.toggle('active-pause', paused);
    }
  }

  for (const c of ['cam1', 'cam2']) {
    const m = (s.cameras || {})[c] || {};
    const src = m.source === 'frame_server' ? ' [fs]' : '';
    $(c + 'age').textContent = m.error ? 'ERR' :
      (m.age_s == null ? 'no frame' : fmt(m.age_s, 1) + ' s' + src);
  }

  const extActive = !!externalRunnerActive(s.run_status);
  const mp = $('motion-panel');
  mp.classList.toggle('hidden', !s.allow_motion);
  const psel = $('pose-select');
  if (psel && Array.isArray(s.poses) && s.poses.length) {
    const curOpts = Array.from(psel.options).map(o => o.value).join(',');
    if (curOpts !== s.poses.join(',')) {
      const prev = psel.value;
      psel.textContent = '';
      for (const p of s.poses) {
        const o = document.createElement('option');
        o.value = p; o.textContent = p;
        psel.appendChild(o);
      }
      if (s.poses.includes(prev)) psel.value = prev;
    }
    psel.disabled = !(s.allow_motion && !s.motion.busy && !st.moving && mode === 'ready' && !extActive);
  }
  mp.querySelectorAll('button[data-act]').forEach(b => {
    const a = b.dataset.act;
    let ok = s.allow_motion && !s.motion.busy && !st.moving && !extActive;
    if (['go_home', 'goto_pose', 'gripper_open', 'gripper_close', 'freedrive_on'].includes(a)) ok &&= mode === 'ready';
    if (a === 'freedrive_off') ok = s.allow_motion && mode === 'freedrive';
    if (a === 'recover') ok = s.allow_motion && mode === 'protective_stop' && !s.motion.busy;
    b.disabled = !ok;
  });

  update3D(d);
}

/* ---------- logs drawer ---------- */
const LOG_MAX = 1000;
let logBuf = [];            // entries by id
let newSinceScroll = 0;     // appended while auto-scroll is paused
const logRow = e => `${e.t.slice(11)} ${e.level.toUpperCase().padEnd(5)} ${e.source.padEnd(7)} ${e.msg}`;
function logVisible(e) {
  const lv = $('loglevel').value, src = $('logsource').value, q = $('logsearch').value.toLowerCase();
  if (lv === 'warn' && e.level === 'info') return false;
  if (lv === 'error' && e.level !== 'error') return false;
  if (src !== 'all' && e.source !== src) return false;
  return !q || logRow(e).toLowerCase().includes(q);
}
function renderLogs() {
  const list = $('loglist');
  list.textContent = '';
  for (const e of logBuf) {
    if (!logVisible(e)) continue;
    const d = document.createElement('div');
    d.className = 'logrow ' + e.level;
    d.textContent = logRow(e);      // textContent only: a msg can contain anything
    list.appendChild(d);
  }
  scrollLog();
}
function stickLog() {
  const l = $('loglist');
  return l.scrollHeight - l.scrollTop - l.clientHeight < 30;
}
function scrollLog(force) {
  const l = $('loglist');
  if (force || stickLog()) { l.scrollTop = l.scrollHeight; newSinceScroll = 0; updateJump(); }
}
function updateJump() {
  const j = $('logjump');
  if (stickLog()) { j.classList.add('hidden'); newSinceScroll = 0; }
  else { j.classList.remove('hidden'); j.textContent = 'jump to latest' + (newSinceScroll ? ` (${newSinceScroll} new)` : ''); }
}
function resetLogs(entries) {
  logBuf = entries.slice(-LOG_MAX);
  renderLogs();
}
function appendLogs(entries) {
  let added = 0, badge = 0;
  for (const e of entries) {
    if (logBuf.length && e.id <= logBuf[logBuf.length - 1].id) continue;   // dedupe on reconnect
    logBuf.push(e);
    added++;
    if (e.level !== 'info') badge++;
  }
  if (logBuf.length > LOG_MAX) logBuf.splice(0, logBuf.length - LOG_MAX);
  if (!added) return;
  if (!stickLog()) newSinceScroll += added;
  renderLogs();
  updateJump();
  if ($('logdrawer').classList.contains('hidden') && badge) {
    const b = $('logbadge');
    b.classList.remove('hidden');
    b.textContent = (+b.textContent || 0) + badge;
  }
}
$('logs-toggle').onclick = () => {
  const d = $('logdrawer');
  const open = d.classList.toggle('hidden');
  if (!open) { $('logbadge').classList.add('hidden'); $('logbadge').textContent = '0'; scrollLog(true); }
};
$('loglist').addEventListener('scroll', updateJump);
$('logjump').onclick = () => scrollLog(true);
for (const id of ['loglevel', 'logsource', 'logsearch']) $(id).addEventListener('input', renderLogs);
$('logdl').onclick = () => {
  const txt = logBuf.filter(logVisible).map(logRow).join('\n') + '\n';
  const a = document.createElement('a');
  const d = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  a.href = URL.createObjectURL(new Blob([txt], { type: 'text/plain' }));
  a.download = `cell_monitor_${d}.log`;
  a.click();
  URL.revokeObjectURL(a.href);
};
$('logcopy').onclick = () => {
  const txt = logBuf.filter(logVisible).map(logRow).join('\n');
  if (navigator.clipboard) { navigator.clipboard.writeText(txt).catch(() => {}); return; }
  const ta = document.createElement('textarea');   // http (LAN) isn't a secure context
  ta.value = txt; ta.style.position = 'fixed'; ta.style.opacity = '0';
  document.body.appendChild(ta); ta.select();
  try { document.execCommand('copy'); } catch (e) {}
  ta.remove();
};

/* ---------- SSE ---------- */
function openEvents() {
  es = new EventSource(withKey('/events?v=' + VIEWER));
  es.addEventListener('init', e => {
    const d = JSON.parse(e.data);
    pushHistory(d.history || []);
    render(d.snapshot);
    resetLogs(d.logs || []);
  });
  es.addEventListener('snapshot', e => render(JSON.parse(e.data)));
  es.addEventListener('logs', e => appendLogs(JSON.parse(e.data)));
  // lost the server: the numbers on screen are frozen, say so; no motion from stale data
  es.onerror = () => {
    $('banner').textContent = 'NO LIVE DATA from the monitor server: values frozen';
    $('banner').classList.remove('hidden');
    document.querySelectorAll('#motion-panel button, #motion-panel select').forEach(b => b.disabled = true);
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
