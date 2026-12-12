"""Read-only presenter view for judges and spectators (PLAN.md §8), served by forgis/ui.py at GET /present.

Made for a projector or second screen at 1920x1080 while the operator console (/) stays on the operator's laptop. It
has no robot controls: it only polls the endpoints the console already uses (/api/state, /api/camera/<cam>.jpg,
/api/block_crop/<seq>.jpg) and shows, in plain language:
  - what the robot is doing now, which stage is learned (GR00T N1.7) or scripted, and the prompt it runs;
  - the instruction, the kit tray filling slot by slot (with each block's crop) and the reject bin;
  - the latest inspection: crop, colour, face, anomaly score against its threshold, outline, reason, explanation;
  - the NVIDIA pipeline (robot data -> Flora -> Cosmos Transfer -> Isaac Sim -> GR00T N1.7 -> deployed) with the
    numbers from scripts/pipeline.sh's pipeline_status.json;
  - a scoreboard per instruction, mirroring the judges' sheet (tries, successful tries, best kit, rejects), kept in
    the browser's localStorage so it survives instruction changes.
"""

PRESENT_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Switchgear kitting · presenter view</title>
<style>
  :root {
    --bg: #0c1017; --panel: #151b26; --panel-2: #1c2433; --border: #2a3447;
    --text: #e6edf7; --muted: #8b9bb4; --green: #22c55e; --red: #ef4444;
    --amber: #f59e0b; --blue: #3b82f6; --cyan: #06b6d4; --purple: #a855f7;
    --c-blue: #2563eb; --c-black: #111318; --c-beige: #e8dcc0;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body { margin: 0; background: var(--bg); color: var(--text); overflow: hidden;
         font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  /* laid out on a fixed 1920x1080 canvas and scaled to fit any screen (projector 720p, 1080p, 4K) */
  .app { width: 1920px; height: 1080px; position: absolute; left: 0; top: 0; transform-origin: 0 0;
         display: grid; gap: 14px; padding: 14px 18px; grid-template-rows: auto auto minmax(0, 1fr) auto; }

  /* header */
  header { display: flex; align-items: center; gap: 18px; }
  .brand { line-height: 1.15; }
  .brand b { font-size: 22px; letter-spacing: .4px; }
  .brand div { color: var(--muted); font-size: 14px; }
  .instr { flex: 1; display: flex; justify-content: center; gap: 10px; flex-wrap: wrap; }
  .chip { display: flex; align-items: center; gap: 10px; padding: 8px 16px; border-radius: 999px;
          background: var(--panel); border: 1px solid var(--border); font-size: 24px; font-weight: 800; }
  .chip .n { font-variant-numeric: tabular-nums; }
  .chip.done { border-color: #166534; background: rgba(34,197,94,.12); }
  .badges { display: flex; flex-direction: column; gap: 6px; }
  .badge { padding: 4px 12px; border-radius: 8px; font-size: 13px; font-weight: 800; border: 1px solid var(--border);
           text-transform: uppercase; letter-spacing: .5px; white-space: nowrap; }
  .badge.learned { background: rgba(168,85,247,.2); color: #d8b4fe; border-color: #7e22ce; }
  .badge.scripted { background: rgba(59,130,246,.16); color: #93c5fd; border-color: #1d4ed8; }

  /* now banner */
  .now { display: flex; align-items: center; gap: 16px; padding: 12px 18px; border-radius: 12px;
         background: var(--panel); border: 1px solid var(--border); border-left: 8px solid var(--muted); }
  .now.running { border-left-color: var(--green); } .now.complete { border-left-color: var(--cyan); }
  .now.recovering { border-left-color: var(--amber); } .now.stopped, .now.error { border-left-color: var(--red); }
  .now.estop { background: #450a0a; border-color: var(--red); }
  .now .what { font-size: 30px; font-weight: 800; }
  .now .sub { color: var(--muted); font-size: 16px; margin-top: 2px; }
  .now .prompt { margin-left: auto; max-width: 46%; font-size: 17px; color: #c4b5fd; text-align: right; }
  .now .prompt span { color: var(--muted); font-size: 13px; display: block; text-transform: uppercase;
                      letter-spacing: .6px; }

  /* main grid */
  main { display: grid; gap: 14px; min-height: 0;
         grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr) minmax(0, 1fr); }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px;
          min-height: 0; display: flex; flex-direction: column; }
  .card h2 { margin: 0 0 10px; font-size: 13px; text-transform: uppercase; letter-spacing: .9px;
             color: var(--muted); display: flex; justify-content: space-between; }
  .cams { display: grid; gap: 10px; grid-template-rows: minmax(0, 1fr) auto; min-height: 0; flex: 1; }
  .cam { position: relative; background: #000; border-radius: 10px; overflow: hidden; min-height: 0; }
  .cam img { width: 100%; height: 100%; object-fit: contain; display: block; }
  .cam .label { position: absolute; left: 8px; bottom: 8px; background: rgba(0,0,0,.65); padding: 3px 9px;
                border-radius: 6px; font-size: 13px; font-weight: 700; }
  .cam-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; height: 210px; }

  /* kit tray */
  .slots { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; }
  .slot { aspect-ratio: 3 / 4; border-radius: 10px; border: 2px dashed var(--border); position: relative;
          display: flex; align-items: flex-end; justify-content: center; overflow: hidden; background: var(--panel-2); }
  .slot.filled { border-style: solid; }
  .slot img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; opacity: .9; }
  .slot .tag { position: relative; z-index: 1; width: 100%; text-align: center; font-size: 14px; font-weight: 800;
               padding: 4px 0; background: rgba(0,0,0,.6); }
  .slot.need .tag { background: transparent; color: var(--muted); font-weight: 700; }
  .swatch { display: inline-block; width: 14px; height: 14px; border-radius: 4px; vertical-align: -2px;
            border: 1px solid rgba(255,255,255,.35); }
  .blue { background: var(--c-blue); } .black { background: var(--c-black); } .beige { background: var(--c-beige); }
  .slot.blue-b { border-color: var(--c-blue); } .slot.black-b { border-color: #6b7280; }
  .slot.beige-b { border-color: var(--c-beige); }
  .stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 12px; }
  .stat { background: var(--panel-2); border-radius: 10px; padding: 8px; text-align: center; }
  .stat b { display: block; font-size: 28px; font-variant-numeric: tabular-nums; }
  .stat span { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .5px; }
  .rejects { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; overflow: hidden; }
  .rej { width: 124px; background: var(--panel-2); border-radius: 8px; overflow: hidden; border: 1px solid #7f1d1d; }
  .rej img { width: 100%; height: 84px; object-fit: cover; display: block; }
  .rej div { font-size: 12px; line-height: 1.25; padding: 4px 6px; color: #fca5a5; overflow: hidden;
             display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; }
  .empty { color: var(--muted); font-size: 14px; }

  /* latest decision */
  .decision { display: grid; grid-template-columns: 44% 1fr; gap: 12px; min-height: 0; }
  .decision .crop { background: #000; border-radius: 10px; overflow: hidden; aspect-ratio: 1; }
  .decision .crop img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .verdict { font-size: 30px; font-weight: 900; padding: 6px 12px; border-radius: 10px; display: inline-block; }
  .verdict.kit { background: rgba(34,197,94,.18); color: #86efac; }
  .verdict.reject { background: rgba(239,68,68,.2); color: #fca5a5; }
  .verdict.skip, .verdict.other { background: var(--panel-2); color: var(--muted); }
  .facts { margin-top: 10px; display: grid; grid-template-columns: auto 1fr; gap: 4px 12px; font-size: 16px; }
  .facts .k { color: var(--muted); }
  .gauge { position: relative; height: 12px; border-radius: 6px; background: var(--panel-2); margin-top: 6px; }
  .gauge .fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 6px; }
  .gauge .mark { position: absolute; left: 50%; top: -4px; bottom: -4px; width: 2px; background: var(--text); }
  .reason { margin-top: 12px; font-size: 18px; line-height: 1.35; }
  .explain { margin-top: 8px; font-size: 16px; color: #93c5fd; font-style: italic; }

  /* bottom: pipeline + scoreboard */
  .bottom { display: grid; gap: 14px; grid-template-columns: minmax(0, 2.1fr) minmax(0, 1fr); }
  .flow { display: flex; align-items: stretch; gap: 0; }
  .node { flex: 1; background: var(--panel-2); border: 2px solid var(--border); border-radius: 10px;
          padding: 8px 10px; min-width: 0; }
  .node b { display: block; font-size: 16px; }
  .node .d { color: var(--muted); font-size: 12px; margin-top: 2px; }
  .node .m { font-size: 14px; margin-top: 6px; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
  .node.active { border-color: var(--green); box-shadow: 0 0 14px rgba(34,197,94,.35); }
  .node.done { border-color: #166534; }
  .node.failed { border-color: var(--red); }
  .node.off { opacity: .45; }
  .arrow { align-self: center; color: var(--muted); font-size: 22px; padding: 0 6px; }
  .pipe-foot { color: var(--muted); font-size: 13px; margin-top: 8px; }
  table { width: 100%; border-collapse: collapse; font-size: 15px; }
  th { text-align: left; color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase;
       letter-spacing: .5px; padding: 0 6px 6px; }
  td { padding: 5px 6px; border-top: 1px solid var(--border); font-variant-numeric: tabular-nums; }
  tr.current td { background: rgba(6,182,212,.08); }
  .ok { color: #86efac; } .bad { color: #fca5a5; }
  .clear { background: none; border: none; color: var(--muted); font-size: 11px; cursor: pointer; padding: 0; }
  .note { color: var(--muted); font-size: 11px; margin-top: 6px; }
  .offline { position: fixed; right: 18px; bottom: 14px; background: #7f1d1d; padding: 6px 12px; border-radius: 8px;
             font-weight: 700; display: none; }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand"><b>SWITCHGEAR KITTING</b><div>UR12e_2 · Forgis × NVIDIA Physical AI Hackathon</div></div>
    <div class="instr" id="instr"></div>
    <div class="badges"><div id="s1" class="badge">Stage 1</div><div id="s2" class="badge">Stage 2</div></div>
  </header>

  <section id="now" class="now">
    <div><div id="what" class="what">Connecting…</div><div id="sub" class="sub"></div></div>
    <div id="prompt" class="prompt"></div>
  </section>

  <main>
    <div class="card">
      <h2><span>Live cameras</span><span id="camNote">wrist · overview · what GR00T sees</span></h2>
      <div class="cams">
        <div class="cam"><img id="cam2" alt="wrist camera" /><div class="label">Wrist camera (cam2)</div></div>
        <div class="cam-row">
          <div class="cam"><img id="cam1" alt="overview camera" /><div class="label">Overview (cam1)</div></div>
          <div class="cam"><img id="cam1p" alt="cam1 as GR00T sees it" /><div class="label">GR00T's view (cam1, cropped)</div></div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2><span>Kit tray</span><span id="kitCount">0 / 5</span></h2>
      <div id="slots" class="slots"></div>
      <div class="stats">
        <div class="stat"><b id="stRej">0</b><span>Rejected</span></div>
        <div class="stat"><b id="stSkip">0</b><span>Skipped</span></div>
        <div class="stat"><b id="stTries">0</b><span>Tries</span></div>
        <div class="stat"><b id="stOk">0</b><span>Successful</span></div>
      </div>
      <h2 style="margin-top:14px;"><span>Reject bin</span><span id="rejCount"></span></h2>
      <div id="rejects" class="rejects"><div class="empty">Nothing rejected yet.</div></div>
    </div>

    <div class="card">
      <h2><span>Latest inspection</span><span id="decSeq"></span></h2>
      <div id="decision"><div class="empty">No block inspected yet.</div></div>
    </div>
  </main>

  <div class="bottom">
    <div class="card">
      <h2><span>NVIDIA pipeline behind the policy</span><span id="pipeState">waiting for the first run</span></h2>
      <div id="flow" class="flow"></div>
      <div id="pipeFoot" class="pipe-foot"></div>
    </div>
    <div class="card">
      <h2><span>Scoreboard (judges' sheet)</span><button class="clear" onclick="clearBoard()">clear</button></h2>
      <table><thead><tr><th>Instruction</th><th>Kit</th><th>Rejected</th><th>Tries</th><th>Successful</th></tr></thead>
        <tbody id="board"></tbody></table>
      <div class="note">The robot's own counts. The judges decide colour and defects.</div>
    </div>
  </div>
</div>
<div id="offline" class="offline">No connection to the operator console</div>

<script>
const COLORS = ['blue', 'black', 'beige'];
const NODES = [
  {key: 'data', title: 'Robot data', desc: 'every cycle recorded on the cell, converted to LeRobot', steps: [1, 2]},
  {key: 'flora', title: 'Flora', desc: 'Rewarder filters failures, Captioner annotates', steps: [3]},
  {key: 'transfer', title: 'Cosmos Transfer', desc: 'new lighting and surfaces for the same demos', steps: [4]},
  {key: 'sim', title: 'Isaac Sim', desc: 'synthetic stage-1 episodes from the CAD twin', steps: [5]},
  {key: 'groot', title: 'GR00T N1.7', desc: 'post-trained on RTX 6000 Pro, held-out eval', steps: [6, 7]},
  {key: 'deploy', title: 'Deployed', desc: 'served to the cell, stage by stage', steps: [8, 9]},
];
const BOARD_KEY = 'forgis-present-scoreboard';
let lastCropSeq = null, currentInstr = '';

const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const num = v => (typeof v === 'number' && isFinite(v)) ? v : null;
const tail = p => String(p || '').split('/').filter(Boolean).pop() || '';

function stageText(st) {
  const a = st.last_action || {}, kit = st.kit || {};
  const learned = m => m === 'learned' ? 'GR00T N1.7 drives the arm' : 'scripted motion';
  if (st.estopped || st.estop_latched) return ['EMERGENCY STOP', 'The arm is stopped. The operator resets when it is safe.', 'estop'];
  switch (st.stage) {
    case 'idle': return ['Ready', 'Waiting for the operator to start a run.', ''];
    case 'homing': return ['Moving to the home pose', 'From home the wrist camera sees all three bins.', 'running'];
    case 'stage1_approach': return ['Stage 1 · Approaching a block', learned(st.stage1_mode) + ': hover over the target and hold still.', 'running'];
    case 'inspecting': return ['Inspecting the block', 'Colour, which face is up, anomaly score and outline, decided outside the VLA. When unsure: reject.', 'running'];
    case 'stage2_place': {
      const to = a.decision === 'kit' ? 'kit tray' : (a.decision === 'reject' ? 'reject bin' : 'bin');
      return [`Stage 2 · ${a.color ? a.color[0].toUpperCase() + a.color.slice(1) + ' block' : 'Block'} → ${to}`, learned(st.stage2_mode) + ': grasp, check the grip, place.', 'running'];
    }
    case 'flipping': return ['Flipping the block', 'Scarce colour with the closed side up: drop it on the pad to see the open side.', 'running'];
    case 'verifying': return ['Checking the kit', `${kit.placed_total ?? 0} of ${kit.target_total ?? 5} placed.`, 'running'];
    case 'recovering': return ['Recovering', st.status_message || 'A step failed; the robot is getting back to a safe state.', 'recovering'];
    case 'complete': return [`Kit complete · ${kit.placed_total ?? 0} / ${kit.target_total ?? 5}`, st.status_message || '', 'complete'];
    case 'stopped': return ['Stopped', st.status_message || 'Stopped by the operator.', 'stopped'];
    case 'error': return ['Error', st.status_message || '', 'error'];
    default: return [String(st.stage || '').replace(/_/g, ' '), st.status_message || '', st.running ? 'running' : ''];
  }
}

function renderHeader(st) {
  const kit = st.kit || {}, ins = kit.instruction || {}, counts = ins.counts || {}, placed = kit.placed || {};
  $('instr').innerHTML = COLORS.filter(c => counts[c]).map(c =>
    `<div class="chip ${(placed[c] || 0) >= counts[c] ? 'done' : ''}"><span class="swatch ${c}"></span>
     <span class="n">${placed[c] || 0} / ${counts[c]}</span> ${c}</div>`).join('') ||
    `<div class="chip">${esc(ins.canonical || 'no instruction')}</div>`;
  for (const [id, mode, n] of [['s1', st.stage1_mode, 1], ['s2', st.stage2_mode, 2]]) {
    $(id).className = 'badge ' + (mode === 'learned' ? 'learned' : 'scripted');
    $(id).textContent = `Stage ${n} · ` + (mode === 'learned' ? 'GR00T N1.7' : 'scripted');
  }
}

function renderNow(st) {
  const [what, sub, cls] = stageText(st);
  $('now').className = 'now ' + cls;
  $('what').textContent = what;
  $('sub').textContent = sub;
  $('prompt').innerHTML = st.active_prompt
    ? `<span>${st.active_stage_source === 'learned' ? 'Prompt to GR00T N1.7' : 'Task'}</span>“${esc(st.active_prompt)}”` : '';
}

function renderKit(st) {
  const kit = st.kit || {}, hist = kit.history || [], target = kit.target_total || 5;
  const placed = hist.filter(e => e.decision === 'kit' && e.placed_ok !== false).slice(0, target);
  const need = [];
  for (const c of COLORS) for (let i = 0; i < ((kit.remaining || {})[c] || 0); i++) need.push(c);
  let html = '';
  for (let i = 0; i < target; i++) {
    const e = placed[i];
    if (e) {
      const c = (e.verdict || {}).color || '';
      html += `<div class="slot filled ${c}-b">${e.has_crop ? `<img src="/api/block_crop/${e.seq}.jpg" alt="" />` : ''}
               <div class="tag"><span class="swatch ${c}"></span> ${esc(c)} #${e.seq}</div></div>`;
    } else {
      const c = need.shift();
      html += `<div class="slot need"><div class="tag">${c ? `<span class="swatch ${c}"></span> ${c}` : 'empty'}</div></div>`;
    }
  }
  $('slots').innerHTML = html;
  $('kitCount').textContent = `${kit.placed_total ?? 0} / ${target}`;
  $('stRej').textContent = kit.rejected ?? 0;
  $('stSkip').textContent = kit.skipped ?? 0;
  $('stTries').textContent = kit.tries ?? 0;
  $('stOk').textContent = kit.successful_tries ?? 0;
  const rej = hist.filter(e => e.decision === 'reject');
  $('rejCount').textContent = rej.length ? rej.length + ' block' + (rej.length > 1 ? 's' : '') : '';
  $('rejects').innerHTML = rej.length ? rej.slice(-7).reverse().map(e => {
    const v = e.verdict || {};
    return `<div class="rej" title="${esc(e.reason)}">${e.has_crop ? `<img src="/api/block_crop/${e.seq}.jpg" alt="" />` : ''}
            <div>#${e.seq} ${esc(v.defect_reason || e.reason || 'rejected')}</div></div>`;
  }).join('') : '<div class="empty">Nothing rejected yet.</div>';
}

function renderDecision(st) {
  const hist = (st.kit || {}).history || [];
  const e = hist[hist.length - 1];
  if (!e) { $('decision').innerHTML = '<div class="empty">No block inspected yet.</div>'; $('decSeq').textContent = ''; return; }
  if (e.seq === lastCropSeq && $('decision').dataset.sig === JSON.stringify(e)) return;
  lastCropSeq = e.seq; $('decision').dataset.sig = JSON.stringify(e);
  const v = e.verdict || {}, d = e.decision || '';
  const label = {kit: 'KIT TRAY', reject: 'REJECT BIN', skip: 'SKIPPED'}[d] || d.toUpperCase().replace(/_/g, ' ');
  const s = num(v.anomaly_score), t = num(v.anomaly_threshold);
  let gauge = '—';
  if (s !== null && t) {
    const r = s / t, w = Math.min(r / 2, 1) * 100;
    gauge = `${s.toFixed(2)} <span style="color:var(--muted)">vs threshold ${t.toFixed(2)}</span>
      <div class="gauge"><div class="fill" style="width:${w}%;background:${r < 1 ? 'var(--green)' : 'var(--red)'}"></div><div class="mark"></div></div>`;
  }
  $('decSeq').textContent = `block #${e.seq}`;
  $('decision').innerHTML = `<div class="decision">
      <div class="crop">${e.has_crop ? `<img src="/api/block_crop/${e.seq}.jpg" alt="block #${e.seq}" />` : ''}</div>
      <div>
        <div class="verdict ${['kit', 'reject', 'skip'].includes(d) ? d : 'other'}">${esc(label)}</div>
        <div class="facts">
          <div class="k">Colour</div><div><span class="swatch ${esc(v.color)}"></span> ${esc(v.color || '?')}</div>
          <div class="k">Face up</div><div>${esc(v.face || '?')}</div>
          <div class="k">Verdict</div><div class="${v.intact ? 'ok' : 'bad'}">${v.intact ? 'intact' : 'defective'} · ${Math.round((v.confidence || 0) * 100)}%</div>
          <div class="k">Outline</div><div class="${v.outline_ok ? 'ok' : 'bad'}">${v.outline_ok ? 'matches CAD' : 'does not match'}</div>
          <div class="k">Anomaly</div><div>${gauge}</div>
          ${e.grasp_note ? `<div class="k">Grasp</div><div>${esc(e.grasp_note)}</div>` : ''}
        </div>
      </div>
    </div>
    <div class="reason">${esc(e.reason || '')}${v.defect_reason ? ` · <span class="bad">${esc(v.defect_reason)}</span>` : ''}</div>
    ${v.explanation ? `<div class="explain">“${esc(v.explanation)}”${v.source ? ` <span style="color:var(--muted);font-style:normal">(${esc(v.source)})</span>` : ''}</div>` : ''}`;
}

function renderPipeline(st) {
  const ps = st.pipeline_status;
  const step = ps ? Number(ps.step) : null, failed = ps ? Number(ps.failed_step) : null;
  const state = ps ? String(ps.state || '') : '';
  const ds = ps && ps.datasets ? String(ps.datasets).split(':').filter(Boolean) : [];
  const fl = (ps && ps.flora) || {};
  const metric = {
    data: ps && ps.episodes != null ? `${ps.episodes} episodes` : '—',
    flora: fl.flora_scored != null ? `${fl.flora_scored} scored · ${fl.flora_dropped ?? 0} dropped` : '—',
    transfer: ds.some(p => /transfer/i.test(p)) ? 'in training data' : (ps ? 'not in this run' : '—'),
    sim: ds.some(p => /sim/i.test(p)) ? 'in training data' : (ps ? 'not in this run' : '—'),
    groot: ps && ps.eval_mse != null ? `eval MSE ${Number(ps.eval_mse).toPrecision(3)}` : (ps && ps.checkpoint ? tail(ps.checkpoint) : '—'),
    deploy: ps && ps.served ? tail(ps.served) : '—',
  };
  const off = {transfer: ps && !ds.some(p => /transfer/i.test(p)) && step > 4, sim: ps && !ds.some(p => /sim/i.test(p)) && step > 5};
  $('flow').innerHTML = NODES.map((n, i) => {
    let cls = '';
    if (ps) {
      const first = n.steps[0], last = n.steps[n.steps.length - 1];
      if (state === 'failed' && n.steps.includes(failed)) cls = 'failed';
      else if (state === 'done' || step > last) cls = 'done';
      else if (n.steps.includes(step)) cls = state === 'running' ? 'active' : 'done';
      if (off[n.key]) cls = 'off';
    }
    return (i ? '<div class="arrow">→</div>' : '') +
      `<div class="node ${cls}"><b>${n.title}</b><div class="d">${n.desc}</div><div class="m">${esc(metric[n.key])}</div></div>`;
  }).join('');
  $('pipeState').textContent = ps ? `${state}${ps.step_name ? ' · step ' + ps.step + ' ' + ps.step_name : ''}` : 'waiting for the first run';
  $('pipeFoot').textContent = ps && ps.updated ? `pipeline_status.json updated ${ps.updated}` :
    'One command, scripts/pipeline.sh, runs every step from new recordings to a served checkpoint.';
}

function loadBoard() { try { return JSON.parse(localStorage.getItem(BOARD_KEY)) || {}; } catch (e) { return {}; } }
function clearBoard() { localStorage.removeItem(BOARD_KEY); renderBoard({}); }
function renderBoard(board) {
  const rows = Object.entries(board);
  $('board').innerHTML = rows.length ? rows.map(([k, r]) => `<tr class="${k === currentInstr ? 'current' : ''}">
      <td>${esc(k)}</td><td class="${r.best >= r.target ? 'ok' : ''}">${r.best} / ${r.target}</td>
      <td>${r.rejected}</td><td>${r.tries}</td><td class="${r.ok ? 'ok' : ''}">${r.ok}</td></tr>`).join('')
    : '<tr><td colspan="5" class="empty">No tries yet.</td></tr>';
}
function updateBoard(st) {
  const kit = st.kit || {}, key = (kit.instruction || {}).canonical;
  if (!key) return;
  currentInstr = key;
  const board = loadBoard(), r = board[key] || {best: 0, target: kit.target_total || 5, rejected: 0, tries: 0, ok: 0};
  r.target = kit.target_total || r.target;
  r.best = Math.max(r.best, kit.placed_total || 0);
  r.rejected = Math.max(r.rejected, kit.rejected || 0);
  r.tries = Math.max(r.tries, kit.tries || 0);
  r.ok = Math.max(r.ok, kit.successful_tries || 0);
  board[key] = r;
  localStorage.setItem(BOARD_KEY, JSON.stringify(board));
  renderBoard(board);
}

async function poll() {
  try {
    const st = await (await fetch('/api/state', {cache: 'no-store'})).json();
    $('offline').style.display = 'none';
    renderHeader(st); renderNow(st); renderKit(st); renderDecision(st); renderPipeline(st); updateBoard(st);
  } catch (err) {
    $('offline').style.display = 'block';
  }
}
function cams() {
  const t = Date.now();
  $('cam2').src = '/api/camera/cam2.jpg?t=' + t;
  $('cam1').src = '/api/camera/cam1.jpg?t=' + t;
  $('cam1p').src = '/api/camera/cam1_policy.jpg?t=' + t;
}
function fit() {
  const app = document.querySelector('.app'), k = Math.min(innerWidth / 1920, innerHeight / 1080);
  app.style.transform = `scale(${k})`;
  app.style.left = Math.max(0, (innerWidth - 1920 * k) / 2) + 'px';
  app.style.top = Math.max(0, (innerHeight - 1080 * k) / 2) + 'px';
}
addEventListener('resize', fit); fit();
renderBoard(loadBoard());
poll(); cams();
setInterval(poll, 700);
setInterval(cams, 1200);
</script>
</body>
</html>
"""
