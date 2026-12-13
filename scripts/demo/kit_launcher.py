#!/usr/bin/env python
"""Kit launcher: a tiny local web page that STARTS the kit bench with fixed, known-good presets (no free-form args).

    /mnt/c/Users/stanl/Desktop/Projects/forgis-hack/venv/bin/python ~/forgis-bench/kit_launcher.py   # http://127.0.0.1:8095

- Binds 127.0.0.1 only. Start is a POST with a preset NAME; the command lines live here, nothing else can be run.
- Refuses to start while any kit bench process is running, or unless the arm reports mode 'ready' with jogging off.
- The run is a detached process writing a timestamped log (~/forgis-bench/logs/ui_<preset>_<time>.log): closing or
  killing this page never touches a running bench.
- STOP is NOT here: the cell monitor (http://127.0.0.1:8090, its STOP button / Space / Esc) or the e-stop. Someone must
  be at the e-stop for every run.
"""
from __future__ import annotations

import html
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

D = Path.home() / "forgis-bench"
REPO = Path("/mnt/c/Users/stanl/Desktop/Projects/forgis-hack")
PRESETS = {
    "demo": {"label": "Demo run (tested setup)", "cmd": [str(D / "run_kit.sh"), "--repeat", "0", "--fast",
                                                         "--fast-speed", "0.15"],
             "about": "run_kit.sh: pinned bench c66828e, --fast 0.15 m/s, long grip 25 N, until the bin is empty"},
    "candidate": {"label": "Candidate run (bench-final)", "cmd": [str(D / "run_kit_candidate.sh"), "--repeat", "0",
                                                                  "--fast", "--fast-speed", "0.15", "--cam1"],
                  "about": "run_kit_candidate.sh: claude/bench-final (stall fixes, low claw turn, cam1 pass-only for "
                           "blue), --fast 0.15, 25 N; only once ~/forgis-bench/CANDIDATE_OK exists (after the go/no-go)",
                  "needs": D / "CANDIDATE_OK"},
    "tuned": {"label": "Candidate TUNED (test)", "cmd": [str(D / "run_kit_candidate.sh"), "--repeat", "0", "--fast",
                                                          "--fast-speed", "0.15", "--cam1", "--fast-inbin", "0.06",
                                                          "--air-margin", "0.008"],
              "about": "the candidate + --fast-inbin 0.06 (non-contact in-bin legs 0.06 m/s) + --air-margin 0.008 "
                       "(wall air 8 mm): the 15:50 measurement run; only once ~/forgis-bench/TUNED_OK exists",
              "needs": D / "TUNED_OK"},
}
STATE = {"preset": None, "log": None, "started": None, "proc": None, "msg": ""}
LOCK = threading.Lock()


def bench_running() -> bool:
    r = subprocess.run(["pgrep", "-f", r"python[0-9.]* -u scripts/pickrim_bench\.py --mode"], capture_output=True,
                       text=True)
    return bool(r.stdout.strip())


def arm_state() -> tuple[bool, str]:
    code = ("import sys; sys.path.insert(0, %r)\n"
            "from forgis.cell import connect\n"
            "c = connect(timeout_s=5.0); s = c.state(); j = c.jog_status() if hasattr(c, 'jog_status') else {}\n"
            "print(s.get('mode'), bool((j or {}).get('on')))\n") % str(REPO)
    try:
        r = subprocess.run([str(REPO / "venv" / "bin" / "python"), "-c", code], capture_output=True, text=True,
                           timeout=25, cwd=str(REPO))
    except subprocess.TimeoutExpired:
        return False, "the cell didn't answer (timeout)"
    out = (r.stdout.strip().splitlines() or [""])[-1].split()
    if len(out) != 2:
        return False, "couldn't read the arm state"
    mode, jog = out[0], out[1] == "True"
    if mode != "ready":
        return False, f"arm mode is '{mode}', not 'ready'"
    if jog:
        return False, "gamepad jogging is on"
    return True, "ready"


def start(name: str) -> str:
    p = PRESETS.get(name)
    if p is None:
        return "unknown preset"
    if p.get("needs") is not None and not Path(p["needs"]).exists():
        return f"{p['label']}: not enabled yet ({p['needs']} doesn't exist: the go/no-go hasn't passed)"
    with LOCK:
        if STATE["proc"] is not None and STATE["proc"].poll() is None:
            return "a run started from this page is still going"
        if bench_running():
            return "a kit bench run is already going (started elsewhere)"
        ok, why = arm_state()
        if not ok:
            return f"not started: {why}"
        (D / "logs").mkdir(parents=True, exist_ok=True)
        log = D / "logs" / f"ui_{name}_{time.strftime('%H%M%S')}.log"
        cmd = " ".join(f"'{a}'" for a in p["cmd"])
        shell = (f"{{ echo 'launcher preset {name}: '{cmd}; {cmd}; }} 2>&1 | while IFS= read -r l; do printf '%s %s\\n' "
                 f"\"$(date +%T)\" \"$l\"; done > '{log}'; "
                 f"echo \"$(date +%T) exit\" >> '{log}'")
        STATE.update(preset=name, log=log, started=time.strftime("%H:%M:%S"),
                     proc=subprocess.Popen(["bash", "-c", shell], start_new_session=True,
                                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                           stderr=subprocess.DEVNULL))
        return f"started {p['label']} at {STATE['started']}"


def _stats(lines: list[str]) -> dict:
    """What the run has done so far, from its log lines (each starts with HH:MM:SS)."""
    st = {"kit": 0, "reject": 0, "flip": 0, "nudge": 0, "cycle": 0, "last": "", "state": "", "elapsed": ""}
    for ln in lines:
        body = ln[9:] if len(ln) > 9 else ln
        if "KIT done" in body:
            st["kit"] += 1
        elif "REJECT done" in body:
            st["reject"] += 1
        elif "rim flip (a later cycle" in body:
            st["flip"] += 1
        elif "nudge: press" in body:
            st["nudge"] += 1
        elif "===== kit cycle" in body:
            try:
                st["cycle"] = int(body.split("kit cycle")[1].split()[0])
            except (IndexError, ValueError):
                pass
        if "INSPECTION:" in body:
            st["last"] = body.split("INSPECTION:")[1].split("(")[0].strip() + " -> " + body.rsplit("->", 1)[-1].strip()
        if "DONE: the bin is empty" in body:
            st["state"] = "done"
        elif "HALT" in body or "RUN ABORTED" in body:
            st["state"] = "halted"
        elif "stopping:" in body:
            st["state"] = "stopped"
    if lines:
        try:
            t0, t1 = lines[0][:8], lines[-1][:8]
            h0, m0, s0 = map(int, t0.split(":"))
            h1, m1, s1 = map(int, t1.split(":"))
            d = (h1 * 3600 + m1 * 60 + s1) - (h0 * 3600 + m0 * 60 + s0)
            st["elapsed"] = f"{d // 60}:{d % 60:02d}"
        except ValueError:
            pass
    return st


def status() -> dict:
    running = STATE["proc"] is not None and STATE["proc"].poll() is None
    lines, tail = [], []
    logp = STATE["log"]
    if not running:  # show the newest run log, whoever started it (the terminal runs log there too)
        logs = sorted((D / "logs").glob("*.log"), key=lambda q: q.stat().st_mtime)
        logs = [q for q in logs if q.name not in ("launcher.log", "monitor.log")]
        if logs and (logp is None or logs[-1].stat().st_mtime > Path(logp).stat().st_mtime):
            logp = logs[-1]
    if logp and Path(logp).exists():
        lines = [ln for ln in Path(logp).read_text(errors="replace").splitlines() if "Warning" not in ln]
        tail = lines[-60:]
    return {"running": running or bench_running(), "ours": running, "preset": STATE["preset"],
            "label": PRESETS.get(STATE["preset"] or "", {}).get("label", ""), "started": STATE["started"],
            "log": str(logp or ""), "tail": tail, "msg": STATE["msg"], "stats": _stats(lines),
            "candidate_ok": Path(PRESETS["candidate"]["needs"]).exists(),
            "tuned_ok": Path(PRESETS["tuned"]["needs"]).exists()}


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Kit launcher</title>
<style>
:root{--bg:#0e1116;--panel:#161b22;--line:#262d36;--txt:#e6edf3;--mut:#8b949e;--ok:#3fb950;--warn:#d29922;
--bad:#f85149;--acc:#58a6ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font:15px/1.45 system-ui,-apple-system,
"Segoe UI",Roboto,sans-serif}
header{display:flex;align-items:center;gap:16px;padding:14px 24px;border-bottom:1px solid var(--line);
background:var(--panel);position:sticky;top:0}
h1{font-size:20px;margin:0;font-weight:650;letter-spacing:.2px}h1 span{color:var(--mut);font-weight:400}
.pill{padding:5px 12px;border-radius:999px;font-weight:700;font-size:13px;letter-spacing:.5px}
.idle{background:#12321b;color:var(--ok)}.run{background:#3a2c0b;color:var(--warn)}.halt{background:#3d1214;color:var(--bad)}
.stop{margin-left:auto;background:var(--bad);color:#fff;text-decoration:none;font-weight:800;padding:10px 18px;
border-radius:8px;letter-spacing:.5px}.stop small{display:block;font-weight:500;font-size:11px;opacity:.85}
main{max-width:1200px;margin:0 auto;padding:20px 24px;display:grid;gap:18px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px 18px}
.card h2{font-size:16px;margin:0 0 6px}.card p{margin:0 0 12px;color:var(--mut);font-size:13px}
button{font:inherit;font-weight:650;padding:10px 20px;border-radius:8px;border:0;background:var(--ok);color:#06210d;
cursor:pointer}button:hover{filter:brightness(1.1)}button:disabled{background:#2a3038;color:#6e7681;cursor:not-allowed}
.why{font-size:12px;color:var(--warn);margin-left:10px}
.tiles{display:grid;grid-template-columns:repeat(6,1fr);gap:10px}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.tile b{display:block;font-size:26px;font-variant-numeric:tabular-nums}.tile span{color:var(--mut);font-size:12px}
.k b{color:var(--ok)}.r b{color:var(--bad)}.f b{color:var(--warn)}
.last{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 14px;color:var(--mut)}
.last b{color:var(--txt)}#msg{color:var(--warn);min-height:1.2em}
pre{margin:0;background:#0a0d12;border:1px solid var(--line);border-radius:10px;padding:12px 14px;height:48vh;
overflow:auto;font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color:#c9d1d9}
.lk{color:var(--ok)}.lr{color:var(--bad)}.lf{color:var(--warn)}.lh{color:#fff;background:#5a1d1d}.lc{color:var(--acc)}
footer{color:var(--mut);font-size:12px;padding:0 24px 20px;max-width:1200px;margin:0 auto}
</style></head><body>
<header><h1>Kit launcher <span>&middot; switchgear kitting cell</span></h1><span id="pill" class="pill idle">IDLE</span>
<a class="stop" href="http://127.0.0.1:8090" target="_blank">STOP &#8599;<small>cell monitor (Space / Esc)</small></a></header>
<main>
<div class="cards">__CARDS__</div>
<div id="msg"></div>
<div class="tiles">
<div class="tile k"><b id="t-kit">0</b><span>kitted (good)</span></div>
<div class="tile r"><b id="t-reject">0</b><span>rejected (defect)</span></div>
<div class="tile f"><b id="t-flip">0</b><span>rim flips</span></div>
<div class="tile"><b id="t-nudge">0</b><span>nudges</span></div>
<div class="tile"><b id="t-cycle">0</b><span>cycle</span></div>
<div class="tile"><b id="t-elapsed">0:00</b><span>elapsed</span></div>
</div>
<div class="last">Last inspection: <b id="last">&mdash;</b></div>
<pre id="log">No run started from this page yet.</pre>
</main>
<footer>Starts only fixed presets, only when the arm is <i>ready</i>, jogging is off and no other bench run is going.
Someone must be at the e-stop for every run. Log: <span id="logpath"></span></footer>
<script>
const esc=s=>s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function cls(l){if(/HALT|RUN ABORTED|STUCK/.test(l))return'lh';if(/KIT done|-> KIT/.test(l))return'lk';
 if(/REJECT done|-> REJECT/.test(l))return'lr';if(/FLIP|rim flip|nudge/.test(l))return'lf';if(/kit cycle|took/.test(l))return'lc';return''}
async function go(p){document.querySelectorAll('button').forEach(b=>b.disabled=true);
 document.getElementById('msg').textContent='checking the arm and starting...';
 const r=await fetch('/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({preset:p})});
 document.getElementById('msg').textContent=(await r.json()).msg;poll();}
async function poll(){let j;try{j=await (await fetch('/status')).json()}catch(e){return}
 const pill=document.getElementById('pill'),s=j.stats||{};
 if(j.running){pill.className='pill run';pill.textContent=j.ours?('RUNNING · '+j.label):'RUNNING (started elsewhere)'}
 else if(s.state=='halted'){pill.className='pill halt';pill.textContent='HALTED'}
 else{pill.className='pill idle';pill.textContent=s.state=='done'?'DONE · bin empty':'IDLE'}
 for(const k of['kit','reject','flip','nudge','cycle','elapsed'])document.getElementById('t-'+k).textContent=s[k]??0;
 document.getElementById('last').textContent=s.last||'—';
 document.querySelectorAll('button').forEach(b=>{const c=(b.dataset.p=='candidate'&&!j.candidate_ok)||(b.dataset.p=='tuned'&&!j.tuned_ok);
  b.disabled=j.running||c;const w=document.getElementById('why-'+b.dataset.p);
  w.textContent=j.running?'a run is going':(c?'enabled after the go/no-go':'')});
 document.getElementById('logpath').textContent=j.log||'—';
 if(j.tail.length){const el=document.getElementById('log'),atEnd=el.scrollTop+el.clientHeight>=el.scrollHeight-20;
  el.innerHTML=j.tail.map(l=>'<span class="'+cls(l)+'">'+esc(l)+'</span>').join('\\n');if(atEnd)el.scrollTop=el.scrollHeight}}
setInterval(poll,2000);poll();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/":
            cards = "".join(f'<div class="card"><h2>{html.escape(v["label"])}</h2><p>{html.escape(v["about"])}</p>'
                            f'<button data-p="{k}" onclick="go(\'{k}\')">Start</button>'
                            f'<span class="why" id="why-{k}"></span></div>' for k, v in PRESETS.items())
            return self._send(200, PAGE.replace("__CARDS__", cards), "text/html; charset=utf-8")
        if self.path == "/status":
            return self._send(200, json.dumps(status()))
        self._send(404, "{}")

    def do_POST(self):
        if self.path != "/start":
            return self._send(404, "{}")
        try:
            n = int(self.headers.get("Content-Length") or 0)
            name = str(json.loads(self.rfile.read(n) or b"{}").get("preset", ""))
        except (ValueError, json.JSONDecodeError):
            name = ""
        STATE["msg"] = start(name)
        print(time.strftime("%H:%M:%S"), "start", name, "->", STATE["msg"], flush=True)
        self._send(200, json.dumps({"msg": STATE["msg"]}))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8095
    print(f"kit launcher: http://127.0.0.1:{port}/ (localhost only)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
