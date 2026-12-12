"""Zero-dependency Operator Dashboard web server (Python stdlib ThreadingHTTPServer) for Challenge 3.

Provides:
  - Giant red E-STOP button (pinned header + Space / Esc hotkey) calling cell.servo_stop() + cell.stop()
  - Live instruction editor & presets (supports mid-demo judge instructions)
  - 10-minute demo countdown + tries/successes counter
  - Real-time Stage 1 / Inspect / Stage 2 pipeline status & active GR00T language prompt
  - Dual camera preview (cam2 wrist + cam1 fixed rotated 180 deg upright) + last inspected block card
  - Scrollable block decision log (colour, verdict, defect reason, confidence, bin, grasp check)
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
    --amber: #f59e0b; --blue: #3b82f6; --cyan: #06b6d4;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
         background: var(--bg); color: var(--text); }
  header {
    position: sticky; top: 0; z-index: 20; display: flex; align-items: center; gap: 14px;
    padding: 10px 18px; background: #101622; border-bottom: 1px solid var(--border); flex-wrap: wrap;
  }
  .brand { font-weight: 800; font-size: 17px; letter-spacing: .3px; }
  .brand span { color: var(--cyan); }
  .pill { padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700;
          background: var(--panel-2); border: 1px solid var(--border); text-transform: uppercase; }
  .pill.running { background: rgba(34,197,94,.16); color: #86efac; border-color: #166534; }
  .pill.stopped { background: rgba(239,68,68,.18); color: #fca5a5; border-color: #991b1b; }
  .pill.complete { background: rgba(6,182,212,.18); color: #67e8f9; border-color: #155e75; }
  .spacer { flex: 1; }
  .timer { font-variant-numeric: tabular-nums; font-size: 20px; font-weight: 800;
           background: var(--panel); padding: 6px 12px; border-radius: 8px; border: 1px solid var(--border); }
  #estopBtn {
    background: linear-gradient(180deg, #ef4444, #b91c1c); color: #fff; border: 2px solid #fca5a5;
    border-radius: 10px; padding: 10px 26px; font-size: 18px; font-weight: 900; letter-spacing: 1px;
    cursor: pointer; box-shadow: 0 0 20px rgba(239,68,68,.45);
  }
  #estopBtn:hover { filter: brightness(1.08); }
  #estopBtn:active { transform: scale(.98); }
  main { display: grid; grid-template-columns: 380px 1fr; gap: 14px; padding: 14px 18px; max-width: 1680px; margin: 0 auto; }
  @media (max-width: 1024px) { main { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px; margin-bottom: 14px; }
  .card h2 { margin: 0 0 10px; font-size: 13px; text-transform: uppercase; letter-spacing: .8px; color: var(--muted); }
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
  .warn-box { margin-top: 8px; padding: 8px 10px; border-radius: 8px; font-size: 12px;
              background: rgba(245,158,11,.14); border: 1px solid #92400e; color: #fde68a; display: none; }
  .colors { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 10px; }
  .swatch { background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; padding: 10px; text-align: center; }
  .dot { display: inline-block; width: 12px; height: 12px; border-radius: 50%; margin-right: 5px; vertical-align: -1px; }
  .dot.blue { background: #3b82f6; } .dot.black { background: #111827; border: 1px solid #9ca3af; } .dot.beige { background: #d6c5a3; }
  .big-num { font-size: 24px; font-weight: 800; font-variant-numeric: tabular-nums; margin-top: 4px; }
  .bar-wrap { height: 10px; background: var(--bg); border-radius: 999px; overflow: hidden; margin-top: 10px; border: 1px solid var(--border); }
  .bar { height: 100%; background: linear-gradient(90deg, #22c55e, #06b6d4); width: 0%; transition: width .25s; }
  .kv { display: grid; grid-template-columns: 110px 1fr; gap: 5px 8px; font-size: 13px; }
  .kv .k { color: var(--muted); }
  .prompt-box { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px;
                font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: #93c5fd; min-height: 36px; }
  .cams { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }
  @media (max-width: 720px) { .cams { grid-template-columns: 1fr; } }
  .cam-box { background: #070a0f; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
  .cam-head { display: flex; justify-content: space-between; padding: 6px 10px; font-size: 12px; color: var(--muted); background: var(--panel-2); }
  .cam-box img { width: 100%; aspect-ratio: 4/3; object-fit: contain; display: block; background: #070a0f; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-size: 11px; text-transform: uppercase; }
  .tag { display: inline-block; padding: 2px 7px; border-radius: 6px; font-weight: 700; font-size: 11px; text-transform: uppercase; }
  .tag.kit { background: rgba(34,197,94,.18); color: #86efac; }
  .tag.reject { background: rgba(239,68,68,.2); color: #fca5a5; }
  .tag.skip { background: rgba(148,163,184,.2); color: #cbd5e1; }
  .tag.ok { color: #86efac; } .tag.bad { color: #fca5a5; }
  .log-wrap { max-height: 280px; overflow-y: auto; }
  .toast { font-size: 12px; color: var(--amber); margin-top: 6px; min-height: 16px; }
</style>
</head>
<body>
<header>
  <div class="brand">FORGIS × NVIDIA <span>UR12e_2 Kitting Console</span></div>
  <div id="stagePill" class="pill">IDLE</div>
  <div id="modePill" class="pill">MODE: --</div>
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
        <button class="btn" onclick="post('/api/reset')">Reset Kit</button>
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
        <div class="k">Rejected</div><div id="statRejected">0</div>
        <div class="k">Skipped</div><div id="statSkipped">0</div>
        <div class="k">Missed grasps</div><div id="statMissed">0</div>
        <div class="k">Tries / Pass</div><div id="statTries">0 / 0</div>
      </div>
    </div>

    <div class="card">
      <h2>Active Policy &amp; Robot Telemetry</h2>
      <div style="font-size:11px;color:var(--muted);margin-bottom:4px;">GR00T Language Prompt</div>
      <div id="promptBox" class="prompt-box">—</div>
      <div class="kv" style="margin-top:10px;">
        <div class="k">Gripper</div><div id="telGrip">-- mm</div>
        <div class="k">TCP (m)</div><div id="telTcp">--</div>
        <div class="k">Joints (deg)</div><div id="telJoints">--</div>
        <div class="k">Last Verdict</div><div id="lastVerdict">--</div>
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
      <h2>Block Decision Log</h2>
      <div class="log-wrap">
        <table>
          <thead>
            <tr><th>#</th><th>Time</th><th>Colour</th><th>Verdict</th><th>Conf</th><th>Reason</th><th>Bin</th><th>Grasp</th></tr>
          </thead>
          <tbody id="logBody">
            <tr><td colspan="8" style="color:var(--muted);">No blocks inspected yet.</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<script>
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

document.addEventListener('keydown', (e) => {
  if (document.activeElement && document.activeElement.tagName === 'INPUT') return;
  if (e.code === 'Space' || e.code === 'Escape') { e.preventDefault(); triggerEstop(); }
});

function fmtClock(sec) {
  const s = Math.max(0, Math.floor(sec));
  return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');
}

async function refreshState() {
  try {
    const res = await fetch('/api/state');
    const st = await res.json();
    const pill = document.getElementById('stagePill');
    pill.textContent = st.stage.replace(/_/g, ' ');
    pill.className = 'pill ' + (st.running ? 'running' : (st.stage === 'complete' ? 'complete' : (st.estopped || st.stage === 'error' ? 'stopped' : '')));
    document.getElementById('modePill').textContent = 'CELL: ' + st.telemetry.mode;
    document.getElementById('demoClock').textContent = fmtClock(st.demo_remaining_s);
    document.getElementById('statusMsg').textContent = st.status_message || '';
    document.getElementById('promptBox').textContent = st.active_prompt || '—';

    const kit = st.kit;
    document.getElementById('kitTotal').textContent = `${kit.placed_total} / ${kit.target_total}`;
    const pct = kit.target_total ? Math.min(100, (kit.placed_total / kit.target_total) * 100) : 0;
    document.getElementById('kitBar').style.width = pct + '%';
    document.getElementById('cBlue').textContent = `${kit.placed.blue}/${kit.instruction.counts.blue}`;
    document.getElementById('cBlack').textContent = `${kit.placed.black}/${kit.instruction.counts.black}`;
    document.getElementById('cBeige').textContent = `${kit.placed.beige}/${kit.instruction.counts.beige}`;
    document.getElementById('statRejected').textContent = kit.rejected;
    document.getElementById('statSkipped').textContent = kit.skipped;
    document.getElementById('statMissed').textContent = kit.missed_grasps;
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

    if (st.last_verdict) {
      const lv = st.last_verdict;
      document.getElementById('lastVerdict').textContent =
        `${lv.color || '?'} | ${lv.intact ? 'INTACT' : 'DEFECT'} (${Math.round(lv.confidence * 100)}%) ${lv.defect_reason || ''}`;
    } else {
      document.getElementById('lastVerdict').textContent = '--';
    }

    const tbody = document.getElementById('logBody');
    if (!kit.history.length) {
      tbody.innerHTML = '<tr><td colspan="8" style="color:var(--muted);">No blocks inspected yet.</td></tr>';
    } else {
      tbody.innerHTML = [...kit.history].reverse().map(ev => {
        const ts = new Date(ev.timestamp * 1000).toLocaleTimeString();
        const v = ev.verdict || {};
        const vText = v.intact ? 'INTACT' : 'DEFECT';
        const gText = ev.grasp_ok === null ? '—' : (ev.grasp_ok ? 'OK' : 'MISS');
        const gCls = ev.grasp_ok === false ? 'bad' : 'ok';
        return `<tr>
          <td>${ev.seq}</td>
          <td>${ts}</td>
          <td><span class="dot ${v.color || ''}"></span>${v.color || '?'}</td>
          <td><span class="tag ${v.intact ? 'ok' : 'bad'}">${vText}</span></td>
          <td>${Math.round((v.confidence || 0) * 100)}%</td>
          <td>${(ev.reason || '').replace(/</g, '&lt;')}</td>
          <td><span class="tag ${ev.decision}">${ev.decision}</span></td>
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
            return  # keep terminal clean during live runs

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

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
                frame = orchestrator.latest_frame(cam)
                if not frame:
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.end_headers()
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(frame)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(frame)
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
    """Start the Operator UI server in a background daemon thread and return (server, thread)."""
    server = ThreadingHTTPServer((host, port), make_handler(orchestrator))
    thread = threading.Thread(target=server.serve_forever, name="operator-ui-http", daemon=True)
    thread.start()
    return server, thread
