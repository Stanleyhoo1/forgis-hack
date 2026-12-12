"""Zero-dependency Operator Dashboard web server (Python stdlib ThreadingHTTPServer, PLAN.md §2.2 item 10).

Provides:
  - Giant red E-STOP button (pinned header + Space / Esc hotkey) calling cell.servo_stop() + cell.stop()
  - Per-stage LEARNED / SCRIPTED badges and live toggle (/api/stage_modes)
  - Live instruction editor & presets (echoes parsed kit + warns on beige supply)
  - 10-minute demo countdown + tries/successes + recovery counter
  - Pipeline Status panel reading scripts/pipeline.sh's pipeline_status.json
  - Dual camera preview (cam2 wrist + cam1 fixed rotated 180 deg upright)
  - Per-block inspection cards (crop thumbnail, colour, face, anomaly score vs tau, outline OK, Cosmos Reason explanation, bin)
  - Scrollable block decision log
"""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from forgis.orchestrator import KittingOrchestrator

DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>UR12e_2 Switchgear Kitting — Operator Console</title>
<style>
  :root {
    --bg: #0c1017; --panel: #151b26; --panel-2: #1c2433; --border: #2a3447;
    --text: #e6edf7; --muted: #8b9bb4; --green: #22c55e; --red: #ef4444;
    --amber: #f59e0b; --blue: #3b82f6; --cyan: #06b6d4; --purple: #a855f7;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
         background: var(--bg); color: var(--text); }
  header {
    position: sticky; top: 0; z-index: 20; display: flex; align-items: center; gap: 10px;
    padding: 10px 18px; background: #101622; border-bottom: 1px solid var(--border); flex-wrap: wrap;
  }
  .brand { font-weight: 800; font-size: 16px; letter-spacing: .3px; }
  .brand span { color: var(--cyan); }
  .pill { padding: 4px 10px; border-radius: 999px; font-size: 11px; font-weight: 700;
          background: var(--panel-2); border: 1px solid var(--border); text-transform: uppercase; }
  .pill.running { background: rgba(34,197,94,.16); color: #86efac; border-color: #166534; }
  .pill.stopped { background: rgba(239,68,68,.18); color: #fca5a5; border-color: #991b1b; }
  .pill.complete { background: rgba(6,182,212,.18); color: #67e8f9; border-color: #155e75; }
  .pill.learned { background: rgba(168,85,247,.2); color: #d8b4fe; border-color: #7e22ce; cursor: pointer; }
  .pill.scripted { background: rgba(59,130,246,.16); color: #93c5fd; border-color: #1d4ed8; cursor: pointer; }
  .spacer { flex: 1; }
  .timer { font-variant-numeric: tabular-nums; font-size: 19px; font-weight: 800;
           background: var(--panel); padding: 6px 12px; border-radius: 8px; border: 1px solid var(--border); }
  #estopBtn {
    background: linear-gradient(180deg, #ef4444, #b91c1c); color: #fff; border: 2px solid #fca5a5;
    border-radius: 10px; padding: 10px 26px; font-size: 18px; font-weight: 900; letter-spacing: 1px;
    cursor: pointer; box-shadow: 0 0 20px rgba(239,68,68,.45);
  }
  #estopBtn:hover { filter: brightness(1.08); }
  #estopBtn:active { transform: scale(.98); }
  main { display: grid; grid-template-columns: 390px 1fr; gap: 14px; padding: 14px 18px; max-width: 1720px; margin: 0 auto; }
  @media (max-width: 1024px) { main { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px; margin-bottom: 14px; }
  .card h2 { margin: 0 0 10px; font-size: 12px; text-transform: uppercase; letter-spacing: .8px; color: var(--muted); }
  .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  input[type=text] {
    flex: 1; min-width: 160px; background: var(--bg); color: var(--text);
    border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; font-size: 14px;
  }
  button.btn {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 13px; font-size: 13px; font-weight: 700; cursor: pointer;
  }
  button.btn:hover { background: #263145; }
  button.primary { background: #16a34a; border-color: #22c55e; color: #fff; }
  button.primary:hover { background: #15803d; }
  button.warn { background: #b45309; border-color: #f59e0b; color: #fff; }
  .presets { margin-top: 8px; display: flex; gap: 6px; flex-wrap: wrap; }
  .presets button { font-size: 11px; padding: 4px 8px; }
  .parsed-echo { margin-top: 7px; font-size: 12px; color: #93c5fd; }
  .warn-box { margin-top: 8px; padding: 8px 10px; border-radius: 8px; font-size: 12px;
              background: rgba(245,158,11,.14); border: 1px solid #92400e; color: #fde68a; display: none; }
  .colors { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 10px; }
  .swatch { background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; padding: 10px; text-align: center; }
  .dot { display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 5px; vertical-align: -1px; }
  .dot.blue { background: #3b82f6; } .dot.black { background: #111827; border: 1px solid #9ca3af; } .dot.beige { background: #d6c5a3; }
  .big-num { font-size: 24px; font-weight: 800; font-variant-numeric: tabular-nums; margin-top: 4px; }
  .bar-wrap { height: 10px; background: var(--bg); border-radius: 999px; overflow: hidden; margin-top: 10px; border: 1px solid var(--border); }
  .bar { height: 100%; background: linear-gradient(90deg, #22c55e, #06b6d4); width: 0%; transition: width .25s; }
  .kv { display: grid; grid-template-columns: 120px 1fr; gap: 5px 8px; font-size: 12.5px; }
  .kv .k { color: var(--muted); }
  .prompt-box { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px;
                font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: #93c5fd; min-height: 36px; }
  .cams { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }
  @media (max-width: 720px) { .cams { grid-template-columns: 1fr; } }
  .cam-box { background: #070a0f; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
  .cam-head { display: flex; justify-content: space-between; padding: 6px 10px; font-size: 12px; color: var(--muted); background: var(--panel-2); }
  .cam-box img { width: 100%; aspect-ratio: 4/3; object-fit: contain; display: block; background: #070a0f; }
  .block-cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 10px; margin-bottom: 12px; max-height: 280px; overflow-y: auto; }
  .bcard { background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; font-size: 11.5px; }
  .bcard img { width: 100%; height: 96px; object-fit: cover; display: block; background: #070a0f; }
  .bcard-body { padding: 7px 9px; }
  .bcard-title { display: flex; justify-content: space-between; align-items: center; font-weight: 700; margin-bottom: 4px; }
  .bcard-meta { color: var(--muted); font-size: 11px; line-height: 1.35; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 6px 7px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-size: 11px; text-transform: uppercase; }
  .tag { display: inline-block; padding: 2px 7px; border-radius: 6px; font-weight: 700; font-size: 10.5px; text-transform: uppercase; }
  .tag.kit { background: rgba(34,197,94,.18); color: #86efac; }
  .tag.reject { background: rgba(239,68,68,.2); color: #fca5a5; }
  .tag.skip { background: rgba(148,163,184,.2); color: #cbd5e1; }
  .tag.flip { background: rgba(245,158,11,.2); color: #fde68a; }
  .tag.ok { color: #86efac; } .tag.bad { color: #fca5a5; }
  .log-wrap { max-height: 220px; overflow-y: auto; }
  .toast { font-size: 12px; color: var(--amber); margin-top: 6px; min-height: 16px; }
</style>
</head>
<body>
<header>
  <div class="brand">FORGIS × NVIDIA <span>UR12e_2 Kitting Console</span></div>
  <div id="stagePill" class="pill">IDLE</div>
  <div id="s1Badge" class="pill scripted" onclick="toggleStage(1)" title="Click to toggle Stage 1 learned/scripted">S1: SCRIPTED</div>
  <div id="s2Badge" class="pill scripted" onclick="toggleStage(2)" title="Click to toggle Stage 2 learned/scripted">S2: SCRIPTED</div>
  <div id="modePill" class="pill">CELL: --</div>
  <div class="spacer"></div>
  <div class="timer" title="10-minute demo clock">DEMO <span id="demoClock">10:00</span></div>
  <button class="btn" onclick="post('/api/demo_timer', {reset: true})">Reset Clock</button>
  <button id="estopBtn" onclick="triggerEstop()" title="Shortcut: Space or Esc">E-STOP</button>
</header>

<main>
  <section>
    <div class="card">
      <h2>Controls</h2>
      <div class="row">
        <button class="btn primary" onclick="post('/api/start')">Start Run</button>
        <button class="btn warn" onclick="post('/api/stop')">Soft Stop</button>
        <button class="btn" onclick="post('/api/home')">Go Home</button>
        <button class="btn" onclick="post('/api/reset')">Reset / Clear E-STOP</button>
        <button id="confirmRecBtn" class="btn warn" style="display:none;" onclick="post('/api/confirm_recovery')">Confirm Recovery</button>
      </div>
      <div id="statusMsg" class="toast"></div>
    </div>

    <div class="card">
      <h2>Kitting Instruction</h2>
      <div class="row">
        <input id="instrInput" type="text" value="2 blue, 2 black, 1 beige" placeholder="e.g. 2 blue, 2 black, 1 beige" />
        <button class="btn" onclick="setInstruction()">Apply</button>
      </div>
      <div class="presets">
        <button class="btn" onclick="applyPreset('2 blue, 2 black, 1 beige')">2B 2K 1Be</button>
        <button class="btn" onclick="applyPreset('3 blue, 2 black')">3B 2K</button>
        <button class="btn" onclick="applyPreset('3 blue, 1 black, 1 beige')">3B 1K 1Be</button>
        <button class="btn" onclick="applyPreset('1 blue, 3 black, 1 beige')">1B 3K 1Be</button>
      </div>
      <div id="parsedEcho" class="parsed-echo">Parsed: --</div>
      <div id="warnBox" class="warn-box"></div>
    </div>

    <div class="card">
      <h2>Kit Progress (<span id="kitTotal">0 / 5</span>)</h2>
      <div class="bar-wrap"><div id="kitBar" class="bar"></div></div>
      <div class="colors">
        <div class="swatch"><div><span class="dot blue"></span>Blue</div><div id="cBlue" class="big-num">0/0</div></div>
        <div class="swatch"><div><span class="dot black"></span>Black</div><div id="cBlack" class="big-num">0/0</div></div>
        <div class="swatch"><div><span class="dot beige"></span>Beige</div><div id="cBeige" class="big-num">0/0</div></div>
      </div>
      <div class="kv" style="margin-top:12px;">
        <div class="k">Rejected / Skipped</div><div id="statRejSkip">0 / 0</div>
        <div class="k">Flips / Misses</div><div id="statFlipMiss">0 / 0</div>
        <div class="k">Recoveries</div><div id="statRec">0</div>
        <div class="k">Tries / Pass</div><div id="statTries">0 / 0</div>
      </div>
    </div>

    <div class="card">
      <h2>Active Policy &amp; Robot Telemetry</h2>
      <div style="font-size:11px;color:var(--muted);margin-bottom:4px;">Active Prompt (<span id="stageSource">--</span>)</div>
      <div id="promptBox" class="prompt-box">—</div>
      <div class="kv" style="margin-top:10px;">
        <div class="k">Gripper</div><div id="telGrip">-- mm</div>
        <div class="k">TCP (m)</div><div id="telTcp">--</div>
        <div class="k">Joints (deg)</div><div id="telJoints">--</div>
      </div>
    </div>

    <div class="card">
      <h2>NVIDIA Pipeline Status (pipeline_status.json)</h2>
      <div id="pipeBody" class="kv">
        <div class="k">Status</div><div>No pipeline_status.json loaded</div>
      </div>
    </div>
  </section>

  <section>
    <div class="card">
      <h2>Live Cameras (cam2 Wrist + cam1 Overview Upright)</h2>
      <div class="cams">
        <div class="cam-box">
          <div class="cam-head"><span>cam2 — Wrist / Inspection</span><span id="inspectMeta">live</span></div>
          <img id="cam2Img" src="/api/camera/cam2.jpg" alt="cam2 wrist camera" />
        </div>
        <div class="cam-box">
          <div class="cam-head"><span>cam1 — Fixed Overview (180° corrected)</span><span>live</span></div>
          <img id="cam1Img" src="/api/camera/cam1.jpg" alt="cam1 fixed camera" />
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Inspected Block Cards &amp; Decision Log</h2>
      <div id="blockCards" class="block-cards"></div>
      <div class="log-wrap">
        <table>
          <thead>
            <tr><th>#</th><th>Time</th><th>Colour</th><th>Face</th><th>Anomaly</th><th>Outline</th><th>Verdict</th><th>Bin</th><th>Grasp</th></tr>
          </thead>
          <tbody id="logBody">
            <tr><td colspan="9" style="color:var(--muted);">No blocks inspected yet.</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<script>
let curModes = {stage1_mode: 'scripted', stage2_mode: 'scripted'};

async function post(url, body = {}) {
  const res = await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) document.getElementById('statusMsg').textContent = data.error || 'Error';
  await refreshState();
  return data;
}
function triggerEstop() { post('/api/estop'); }
function applyPreset(txt) { document.getElementById('instrInput').value = txt; setInstruction(); }
function setInstruction() { post('/api/instruction', {instruction: document.getElementById('instrInput').value}); }
function toggleStage(n) {
  if (n === 1) {
    post('/api/stage_modes', {stage1_mode: curModes.stage1_mode === 'learned' ? 'scripted' : 'learned'});
  } else {
    post('/api/stage_modes', {stage2_mode: curModes.stage2_mode === 'learned' ? 'scripted' : 'learned'});
  }
}

document.addEventListener('keydown', (e) => {
  if (document.activeElement && document.activeElement.tagName === 'INPUT') return;
  if (e.code === 'Space' || e.code === 'Escape') { e.preventDefault(); triggerEstop(); }
});

function fmtClock(sec) {
  const s = Math.max(0, Math.floor(sec));
  return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');
}
function esc(s) { return String(s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

async function refreshState() {
  try {
    const res = await fetch('/api/state');
    const st = await res.json();
    curModes.stage1_mode = st.stage1_mode;
    curModes.stage2_mode = st.stage2_mode;

    const pill = document.getElementById('stagePill');
    pill.textContent = st.stage.replace(/_/g, ' ');
    pill.className = 'pill ' + (st.running ? 'running' : (st.stage === 'complete' ? 'complete' : (st.estopped || st.stage === 'error' ? 'stopped' : '')));

    const s1b = document.getElementById('s1Badge');
    s1b.textContent = 'S1: ' + st.stage1_mode.toUpperCase();
    s1b.className = 'pill ' + st.stage1_mode;
    const s2b = document.getElementById('s2Badge');
    s2b.textContent = 'S2: ' + st.stage2_mode.toUpperCase();
    s2b.className = 'pill ' + st.stage2_mode;

    document.getElementById('modePill').textContent = 'CELL: ' + st.telemetry.mode;
    document.getElementById('demoClock').textContent = fmtClock(st.demo_remaining_s);
    document.getElementById('statusMsg').textContent = st.status_message || '';
    document.getElementById('confirmRecBtn').style.display = st.awaiting_recovery_confirm ? 'inline-block' : 'none';
    document.getElementById('promptBox').textContent = st.active_prompt || '—';
    document.getElementById('stageSource').textContent = st.active_stage_source || 'idle';

    const kit = st.kit;
    document.getElementById('parsedEcho').textContent = 'Parsed: ' + kit.instruction.canonical + ' (' + kit.instruction.total + ' blocks)';
    document.getElementById('kitTotal').textContent = `${kit.placed_total} / ${kit.target_total}`;
    const pct = kit.target_total ? Math.min(100, (kit.placed_total / kit.target_total) * 100) : 0;
    document.getElementById('kitBar').style.width = pct + '%';
    document.getElementById('cBlue').textContent = `${kit.placed.blue}/${kit.instruction.counts.blue}`;
    document.getElementById('cBlack').textContent = `${kit.placed.black}/${kit.instruction.counts.black}`;
    document.getElementById('cBeige').textContent = `${kit.placed.beige}/${kit.instruction.counts.beige}`;
    document.getElementById('statRejSkip').textContent = `${kit.rejected} / ${kit.skipped}`;
    document.getElementById('statFlipMiss').textContent = `${kit.flipped || 0} / ${kit.missed_grasps}`;
    document.getElementById('statRec').textContent = st.recoveries || 0;
    document.getElementById('statTries').textContent = `${kit.tries} / ${kit.successful_tries}`;

    const wb = document.getElementById('warnBox');
    if (kit.instruction.warnings && kit.instruction.warnings.length) {
      wb.style.display = 'block';
      wb.textContent = '⚠ ' + kit.instruction.warnings.join(' ');
    } else {
      wb.style.display = 'none';
    }

    const t = st.telemetry;
    document.getElementById('telGrip').textContent = t.gripper_width_mm == null ? '-- mm' : `${t.gripper_width_mm.toFixed(1)} mm`;
    document.getElementById('telTcp').textContent = t.tcp_pose.slice(0, 3).map(v => v.toFixed(3)).join(', ');
    document.getElementById('telJoints').textContent = t.joints_deg.map(v => v.toFixed(1)).join(', ');

    // Pipeline status panel (matches scripts/pipeline.sh pipeline_status.json)
    const ps = st.pipeline_status;
    const pb = document.getElementById('pipeBody');
    if (!ps) {
      pb.innerHTML = '<div class="k">Status</div><div style="color:var(--muted);">No pipeline_status.json yet</div>';
    } else {
      const fl = ps.flora || {};
      const flStr = fl.flora_scored != null ? `${fl.flora_scored} scored / ${fl.flora_dropped ?? 0} dropped (${fl.flora_agreement ?? '--'})` : '--';
      pb.innerHTML = `
        <div class="k">State</div><div>${esc(ps.state)} (step ${esc(ps.step)}: ${esc(ps.step_name)})</div>
        <div class="k">Episodes</div><div>${esc(ps.episodes ?? '--')}</div>
        <div class="k">Flora</div><div>${esc(flStr)}</div>
        <div class="k">Eval MSE/MAE</div><div>${esc(ps.eval_mse ?? '--')} / ${esc(ps.eval_mae ?? '--')}</div>
        <div class="k">Checkpoint</div><div style="word-break:break-all;">${esc(ps.checkpoint ?? '--')}</div>
        <div class="k">Served</div><div>${esc(ps.served ?? '--')} (${esc(ps.updated ?? '')})</div>`;
    }

    // Block cards + table
    const cardsEl = document.getElementById('blockCards');
    const tbody = document.getElementById('logBody');
    if (!kit.history.length) {
      cardsEl.innerHTML = '';
      tbody.innerHTML = '<tr><td colspan="9" style="color:var(--muted);">No blocks inspected yet.</td></tr>';
    } else {
      const rev = [...kit.history].reverse();
      cardsEl.innerHTML = rev.slice(0, 8).map(ev => {
        const v = ev.verdict || {};
        const sc = v.anomaly_score != null ? `${v.anomaly_score.toFixed(2)} / τ=${v.anomaly_threshold ?? '--'}` : '--';
        const imgTag = ev.has_crop ? `<img src="/api/block_crop/${ev.seq}.jpg" alt="block #${ev.seq}" />` : '';
        return `<div class="bcard">${imgTag}<div class="bcard-body">
          <div class="bcard-title"><span>#${ev.seq} <span class="dot ${esc(v.color)}"></span>${esc(v.color || '?')} (${esc(v.face)})</span><span class="tag ${esc(ev.decision)}">${esc(ev.decision)}</span></div>
          <div class="bcard-meta">Score: ${esc(sc)} | Outline: ${v.outline_ok ? 'OK' : 'FAIL'} | Conf: ${Math.round((v.confidence || 0)*100)}%</div>
          <div class="bcard-meta">${esc(ev.reason)}</div>
          ${v.explanation ? `<div class="bcard-meta" style="color:#93c5fd;margin-top:3px;">${esc(v.explanation)}</div>` : ''}
        </div></div>`;
      }).join('');

      tbody.innerHTML = rev.map(ev => {
        const ts = new Date(ev.timestamp * 1000).toLocaleTimeString();
        const v = ev.verdict || {};
        const anom = v.anomaly_score != null ? `${v.anomaly_score.toFixed(2)}/${v.anomaly_threshold ?? '-'}` : '—';
        const gText = ev.grasp_ok === null ? '—' : (ev.grasp_ok ? 'OK' : 'MISS');
        const gCls = ev.grasp_ok === false ? 'bad' : 'ok';
        return `<tr>
          <td>${ev.seq}</td>
          <td>${ts}</td>
          <td><span class="dot ${esc(v.color)}"></span>${esc(v.color || '?')}</td>
          <td>${esc(v.face || '?')}</td>
          <td>${esc(anom)}</td>
          <td><span class="tag ${v.outline_ok ? 'ok' : 'bad'}">${v.outline_ok ? 'OK' : 'FAIL'}</span></td>
          <td><span class="tag ${v.intact ? 'ok' : 'bad'}">${v.intact ? 'INTACT' : 'DEFECT'}</span></td>
          <td><span class="tag ${esc(ev.decision)}">${esc(ev.decision)}</span></td>
          <td><span class="tag ${gCls}">${gText}</span></td>
        </tr>`;
      }).join('');
    }
  } catch (err) {
    console.error(err);
  }
}

function refreshCameras() {
  const ts = Date.now();
  document.getElementById('cam2Img').src = '/api/camera/cam2.jpg?t=' + ts;
  document.getElementById('cam1Img').src = '/api/camera/cam1.jpg?t=' + ts;
}

refreshState();
setInterval(refreshState, 600);
setInterval(refreshCameras, 1200);
</script>
</body>
</html>
"""


def make_handler(orchestrator: KittingOrchestrator) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_jpeg(self, data: bytes | None) -> None:
            if not data:
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/state":
                self._send_json(orchestrator.snapshot())
                return

            if path.startswith("/api/camera/") and path.endswith(".jpg"):
                cam = path[len("/api/camera/") : -len(".jpg")]
                if cam not in ("cam1", "cam2", "last_inspect"):
                    self._send_json({"error": f"unknown camera {cam!r}"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_jpeg(orchestrator.latest_frame(cam))
                return

            if path.startswith("/api/block_crop/") and path.endswith(".jpg"):
                raw_seq = path[len("/api/block_crop/") : -len(".jpg")]
                try:
                    seq = int(raw_seq)
                except ValueError:
                    self._send_json({"error": "invalid block seq"}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_jpeg(orchestrator.block_crop(seq))
                return

            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                body = self._read_json()
            except json.JSONDecodeError:
                self._send_json({"error": "invalid JSON body"}, HTTPStatus.BAD_REQUEST)
                return

            try:
                if path == "/api/instruction":
                    res = orchestrator.set_instruction(str(body.get("instruction", "")))
                    self._send_json({"ok": True, "instruction": res})
                elif path == "/api/stage_modes":
                    res = orchestrator.set_stage_modes(body.get("stage1_mode"), body.get("stage2_mode"))
                    self._send_json({"ok": True, **res})
                elif path == "/api/start":
                    started = orchestrator.start()
                    self._send_json({"ok": started, "stage": orchestrator.snapshot()["stage"]})
                elif path == "/api/stop":
                    msg = orchestrator.stop()
                    self._send_json({"ok": True, "message": msg})
                elif path == "/api/estop":
                    msg = orchestrator.emergency_stop()
                    self._send_json({"ok": True, "message": msg})
                elif path == "/api/home":
                    msg = orchestrator.go_home()
                    self._send_json({"ok": True, "message": msg})
                elif path == "/api/reset":
                    orchestrator.reset()
                    self._send_json({"ok": True})
                elif path == "/api/confirm_recovery":
                    ok = orchestrator.confirm_recovery()
                    self._send_json({"ok": ok})
                elif path == "/api/demo_timer":
                    started_at = orchestrator.start_demo_timer(reset=bool(body.get("reset", False)))
                    self._send_json({"ok": True, "started_at": started_at})
                else:
                    self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except (ValueError, RuntimeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def start_server(
    orchestrator: KittingOrchestrator, host: str = "127.0.0.1", port: int = 8080
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    server = ThreadingHTTPServer((host, port), make_handler(orchestrator))
    thread = threading.Thread(target=server.serve_forever, name="operator-ui-http", daemon=True)
    thread.start()
    return server, thread
