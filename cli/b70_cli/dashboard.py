"""Built-in live Web Dashboard UI served at GET /ui by b70d (zero external dependencies)."""
from __future__ import annotations

DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>b70d — Live Arc Pro B70 Dashboard</title>
<style>
  :root { --paper:#f6f1e5; --surface:#fff; --ink:#14120e; --muted:#4a463f; --spot:#0f62e8; --ok:#0b7a3e; --warn:#b45309; --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; --sans:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--paper); color:var(--ink); font:14px/1.45 var(--sans); }
  header { background:var(--ink); color:var(--paper); border-bottom:3px solid var(--spot); padding:14px 22px; display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; }
  header h1 { margin:0; font:900 18px/1 var(--mono); letter-spacing:.03em; text-transform:uppercase; }
  header .meta { font:12px var(--mono); opacity:.85; }
  main { max-width:1280px; margin:0 auto; padding:18px 20px 40px; display:grid; gap:18px; }
  .grid-2 { display:grid; grid-template-columns:repeat(auto-fit, minmax(360px, 1fr)); gap:18px; }
  .panel { border:2px solid var(--ink); background:var(--surface); padding:16px 18px; }
  .panel h2 { margin:0 0 12px; font:900 13px/1.1 var(--mono); text-transform:uppercase; letter-spacing:.06em; display:flex; justify-content:space-between; align-items:center; }
  .badge { display:inline-block; padding:3px 7px; border:1.5px solid var(--ink); font:700 10px/1 var(--mono); text-transform:uppercase; }
  .badge.blue { background:var(--spot); border-color:var(--spot); color:#fff; }
  .badge.ok { background:var(--ok); border-color:var(--ok); color:#fff; }
  .badge.busy { background:var(--warn); border-color:var(--warn); color:#fff; }
  table { width:100%; border-collapse:collapse; font:12.5px/1.4 var(--mono); }
  th, td { border:1px solid #d6d0c2; padding:6px 8px; text-align:left; }
  thead th { background:var(--paper); font-weight:700; text-transform:uppercase; font-size:10.5px; }
  .slot-card { border:2px solid var(--ink); background:var(--paper); padding:11px 13px; margin-bottom:10px; }
  .slot-head { display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; }
  .slot-meta { font:11.5px/1.5 var(--mono); color:var(--muted); margin-top:4px; }
  .form-row { display:grid; grid-template-columns:repeat(auto-fit, minmax(130px, 1fr)); gap:8px; margin-bottom:10px; }
  label { display:flex; flex-direction:column; gap:3px; font:700 10.5px var(--mono); text-transform:uppercase; color:var(--muted); }
  select, input, textarea { font:13px var(--mono); padding:7px 8px; border:2px solid var(--ink); background:#fff; color:var(--ink); }
  button { font:700 11.5px/1 var(--mono); text-transform:uppercase; padding:9px 13px; border:2px solid var(--ink); background:var(--ink); color:var(--paper); cursor:pointer; }
  button:hover { background:var(--spot); border-color:var(--spot); color:#fff; }
  button.ghost { background:transparent; color:var(--ink); }
  button.ghost:hover { background:var(--ink); color:var(--paper); }
  button.sm { padding:5px 8px; font-size:10px; }
  .kpi-row { display:grid; grid-template-columns:repeat(auto-fit, minmax(125px, 1fr)); gap:8px; margin-bottom:12px; }
  .kpi { border:2px solid var(--ink); background:var(--paper); padding:8px 10px; }
  .kpi b { display:block; font:900 20px/1.1 var(--mono); }
  .kpi span { font:700 10px var(--mono); text-transform:uppercase; color:var(--muted); }
  #chat-out { border:2px solid var(--ink); background:#14120e; color:#f6f1e5; padding:12px; min-height:140px; max-height:320px; overflow-y:auto; white-space:pre-wrap; font:12.5px/1.5 var(--mono); margin-top:10px; }
  .status-line { font:12px var(--mono); color:var(--muted); margin-top:6px; min-height:18px; }
  details, fieldset { margin:12px 0; padding:8px 10px; border:1px solid #d6d0c2; }
  summary, legend { font-weight:700; }
  summary { cursor:pointer; }
  details > .form-row { margin-top:10px; }
  fieldset:disabled input { color:var(--muted); background:var(--paper); }
  .capabilities { display:flex; flex-wrap:wrap; gap:5px; margin:8px 0; }
  .capabilities .badge { text-transform:none; }
  input, select, fieldset { min-width:0; }
  [hidden] { display:none !important; }
  @media (max-width:480px) { .grid-2 { grid-template-columns:minmax(0,1fr); } }
</style>
</head>
<body>
<header>
  <h1>&#9646;&#9646;&#9646; b70d Live Dashboard</h1>
  <div class="meta" id="hdr-meta">Connecting to /admin/stats SSE...</div>
</header>
<main>
  <div class="grid-2">
    <section class="panel">
      <h2>Loaded Model Slots <span class="badge blue" id="slot-count">0 active</span></h2>
      <div id="slots-box"><p style="color:var(--muted);margin:0;">No models loaded yet.</p></div>
      <div class="kpi-row" style="margin-top:12px;">
        <div class="kpi"><b id="k-tps">—</b><span>Last Decode tok/s</span></div>
        <div class="kpi"><b id="k-ttft">—</b><span>Last TTFT</span></div>
        <div class="kpi"><b id="k-reqs">0</b><span>Requests (Active/Tot)</span></div>
        <div class="kpi"><b id="k-toks">0</b><span>Output Tokens</span></div>
      </div>
    </section>

    <section class="panel">
      <h2>Load / Switch Model</h2>
      <form id="launch-form">
      <div class="form-row">
        <label style="grid-column:1 / -1;">Model
          <select id="f-model"></select>
        </label>
        <label>Quality
          <select id="f-quality">
            <option value="lossless" selected>lossless (FP16 KV, bit-exact)</option>
            <option value="balanced">balanced (Q8_0 KV, near-lossless)</option>
            <option value="speed">speed (max throughput, opt-in)</option>
          </select>
        </label>
        <label>Profile
          <select id="f-profile">
            <option value="single" selected>single</option>
            <option value="concurrent">concurrent</option>
            <option value="long-ctx">long-ctx</option>
          </select>
        </label>
        <label>Cards (optional)
          <input id="f-cards" placeholder="auto (e.g. 5 or 0,1)">
        </label>
        <label>Alias (optional)
          <input id="f-slot" placeholder="e.g. fast">
        </label>
      </div>
      <details>
        <summary>Engine settings (launch-time)</summary>
        <p class="status-line" id="launch-note">Applied by Load / Switch, which restarts the slot's worker (refused while it still has requests in flight). Nothing here changes a running engine in place; a setting the selected backend cannot honor is rejected with an error instead of being ignored.</p>
        <div class="form-row">
          <label>KV precision
            <select id="f-kv"><option value="">Quality preset</option><option>f16</option><option>q8_0</option></select>
          </label>
          <label>Context (tokens)<input id="f-ctx" type="number" min="1" placeholder="Profile default"></label>
          <label>Batch slots<input id="f-slots" type="number" min="1" max="32" placeholder="Profile default"></label>
          <label>GPU P2P
            <select id="f-p2p"><option value="">Engine default</option><option>auto</option><option>off</option></select>
          </label>
          <label>Tool dialect
            <select id="f-tool_dialect">
              <option>auto</option><option>chatml_qwen</option><option>gemma4</option><option>inkling2</option>
              <option>lfm3</option><option>mistral_deepseek</option><option>generic_json</option><option>off</option>
            </select>
          </label>
          <label>Host cache (MB)<input id="f-host_cache_mb" type="number" min="0" placeholder="Engine default"></label>
          <label>Drafter
            <select id="f-drafter"><option value="auto">Model default</option><option value="off">Off</option>
              <option value="dflash">DFlash</option><option value="mtp">MTP</option></select>
          </label>
          <label data-drafter="dflash" hidden>DFlash path<input id="f-dflash" placeholder="Drafter directory or GGUF" disabled required></label>
          <label data-drafter="dflash" hidden>DFlash depth<input id="f-dflash_spec" type="number" min="1" max="7" placeholder="7" disabled></label>
          <label data-drafter="mtp" hidden>MTP depth<input id="f-mtp" type="number" min="1" max="7" value="1" disabled required></label>
          <label data-drafter="mtp" hidden>MTP weights<input id="f-mtp_weights" placeholder="Optional path on host" disabled></label>
        </div>
      </details>
      <div style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:10px;font:12px var(--mono);">
        <label style="flex-direction:row;align-items:center;gap:6px;"><input type="checkbox" id="f-keep"> Keep existing slots (multi-card)</label>
        <label style="flex-direction:row;align-items:center;gap:6px;"><input type="checkbox" id="f-ctxk"> Enable ctxkeeper (+ctx)</label>
      </div>
      <div id="ctxkeeper-options" class="form-row" hidden>
        <label>ctxkeeper budget (tokens)<input id="f-ctxkeeper_budget" type="number" min="1" placeholder="24576" disabled></label>
        <label>ctxkeeper recipe<select id="f-ctxkeeper_recipe" disabled><option>agent</option><option>qwen</option></select></label>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button id="btn-load" type="submit">Load / Switch</button>
        <button id="btn-unload-all" type="button" class="ghost">Unload All</button>
      </div>
      </form>
      <div class="status-line" id="load-status"></div>
    </section>
  </div>

  <section class="panel">
    <h2>Intel Arc Pro B70 Telemetry <span class="badge" id="gpu-summary">0 GPUs</span></h2>
    <div style="overflow-x:auto;">
      <table>
        <thead><tr><th>Card</th><th>PCI Slot</th><th>State</th><th>Pkg &deg;C</th><th>VRAM &deg;C</th><th>Power</th><th>Clock</th><th>Owner</th></tr></thead>
        <tbody id="gpu-rows"></tbody>
      </table>
    </div>
  </section>

  <div class="grid-2">
    <section class="panel">
      <h2>Quick Chat Test (/v1/chat/completions)</h2>
      <form id="chat-form">
      <div class="form-row">
        <label>Target Model
          <input id="c-model" list="chat-targets" placeholder="Active model"><datalist id="chat-targets"></datalist>
        </label>
        <label>Max Tokens
          <input id="c-max" type="number" min="1" value="192" required>
        </label>
      </div>
      <strong>Engine capabilities</strong> <span class="status-line">(reported by /health; change via Load / Switch)</span>
      <div class="capabilities" id="engine-capabilities" aria-live="polite">Waiting for engine health.</div>
      <div id="sampling-help" title="Load a model to check sampling support.">
        <fieldset id="sampling-controls" disabled aria-describedby="sampling-status">
          <legend>Sampling (per request, no reload)</legend>
          <div class="form-row">
            <label>Temperature<input id="c-temperature" name="temperature" type="number" min="0" step="any" value="0"></label>
            <label>Top P<input id="c-top_p" name="top_p" type="number" min="0" max="1" step="any" placeholder="1"></label>
            <label>Min P<input id="c-min_p" name="min_p" type="number" min="0" max="1" step="any" placeholder="0"></label>
            <label>Repetition penalty<input id="c-repetition_penalty" name="repetition_penalty" type="number" min="0" step="any" placeholder="1"></label>
            <label>Seed<input id="c-seed" name="seed" type="number" min="0" max="9007199254740991" placeholder="Random"></label>
          </div>
          <span class="status-line" id="sampling-status">Waiting for engine health.</span>
        </fieldset>
      </div>
      <textarea id="c-prompt" rows="2" style="width:100%;" placeholder="Ask anything...">Write a one-sentence summary of Intel Arc Pro B70.</textarea>
      <div style="display:flex;gap:10px;align-items:center;margin-top:8px;flex-wrap:wrap;">
        <button id="btn-chat" type="submit">Send Prompt</button>
        <label style="flex-direction:row;align-items:center;gap:6px;"><input type="checkbox" id="c-plusctx"> Route via +ctx (ctxkeeper)</label>
        <span class="status-line" id="chat-status" style="margin:0;"></span>
      </div>
      </form>
      <div id="chat-out">Ready.</div>
    </section>

    <section class="panel">
      <h2>Recent Requests</h2>
      <table>
        <thead><tr><th>Time</th><th>Model</th><th>Toks</th><th>tok/s</th><th>TTFT</th><th>Status</th></tr></thead>
        <tbody id="req-rows"><tr><td colspan="6" style="color:var(--muted);">No requests yet.</td></tr></tbody>
      </table>
    </section>
  </div>
</main>
<script>
const $ = id => document.getElementById(id);
let activeSlot = '';
let slotRevision = '';
let healthKey = null;
let healthRequest;
let nextHealthCheck = 0;

function specLabel(health) {
  const kind = health?.observed_spec_kind || health?.spec;
  if (!kind || kind === 'none') return 'off';
  const depth = health.observed_spec_depth ?? (kind === 'mtp' ? health.mtp : health.dflash_spec);
  return kind + (depth ? ' ×' + depth : '') + (health.mtp_adaptive ? ' adaptive' : '')
    + (health.draft ? ' (' + health.draft + ')' : '');
}

function showEngineHealth(health, status) {
  const caps = health?.capabilities || {};
  const badges = $('engine-capabilities');
  badges.replaceChildren();
  const fields = [
    ['Sampling', caps.sampling], ['Vision', caps.vision], ['Host cache', caps.host_cache],
    ['G2', caps.g2], ['Tool dialect', health?.tool_dialect ?? caps.tool_dialect],
    ['Context', health?.max_context ?? health?.ctx ?? caps.ctx], ['Slots', health?.slots ?? caps.slots],
    ['KV', health?.kv ?? caps.kv], ['Mode', health?.mode ?? caps.mode], ['P2P', health?.p2p ?? caps.p2p],
    ['Spec', health && specLabel(health)], ['TP', health?.tp], ['Replicas', health?.replicas],
    ['Arch', health?.arch], ['Engine', health?.version],
  ];
  if (health) {
    for (const [label, value] of fields) {
      const el = document.createElement('span');
      el.className = value === true ? 'badge ok' : 'badge';
      const display = typeof value === 'boolean' ? (value ? 'on' : 'off') : (value ?? 'unknown');
      el.textContent = label + ' · ' + display;
      badges.appendChild(el);
    }
  } else {
    badges.textContent = status;
  }
  const enabled = caps.sampling === true;
  const legacySampler = [false, 0, '0'].includes(caps.sampling);
  const hint = enabled ? 'Temperature 0 uses greedy decoding.'
    : status || (legacySampler ? 'Legacy engine (sampling=0). Chat uses greedy decoding.'
                               : 'This engine has not advertised sampling support.');
  $('sampling-controls').disabled = !enabled;
  $('sampling-help').title = hint;
  $('sampling-status').textContent = hint;
}

async function refreshEngineHealth() {
  const target = $('c-model').value.trim().replace(/\+ctx$/, '');
  const key = JSON.stringify([slotRevision, target]);
  if (healthKey === key && (healthRequest || Date.now() < nextHealthCheck)) return;
  if (healthKey !== key) {
    if (healthRequest) healthRequest.abort();
    healthRequest = undefined;
    healthKey = key;
    showEngineHealth(null, activeSlot ? 'Checking engine health…' : 'Load a model to see its capabilities.');
  }
  if (!activeSlot) return;
  const request = new AbortController();
  healthRequest = request;
  try {
    const r = await fetch(target ? '/health?model=' + encodeURIComponent(target) : '/health',
                          {signal:request.signal, cache:'no-store'});
    if (!r.ok) throw Error('HTTP ' + r.status);
    const h = await r.json();
    if (healthRequest !== request) return;
    if (h.status === 'idle') showEngineHealth(null, 'Load a model to see its capabilities.');
    else showEngineHealth(h, '');
  } catch (error) {
    if (healthRequest === request) showEngineHealth(null, 'Engine health unavailable (' + error.message + ').');
  } finally {
    if (healthRequest === request) {
      healthRequest = undefined;
      nextHealthCheck = Date.now() + 5000;
    }
  }
}

$('c-model').addEventListener('input', refreshEngineHealth);

async function loadCatalog() {
  try {
    const r = await fetch('/admin/catalog');
    const data = await r.json();
    const sel = $('f-model');
    sel.replaceChildren();
    for (const m of (data.models || [])) {
      const opt = document.createElement('option');
      opt.value = m.id;
      opt.textContent = `[T${m.tier}${m.installed ? ' OK' : ' DL'}] ${m.id} (${m.engine})`;
      sel.appendChild(opt);
    }
  } catch (_) {}
}

function element(tag, text, className) {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (className) el.className = className;
  return el;
}

function tableRow(values) {
  const row = document.createElement('tr');
  for (const value of values) {
    const cell = row.insertCell();
    cell.append(value);
  }
  return row;
}

function render(st) {
  const d = st.daemon || {};
  $('hdr-meta').textContent = `pid=${d.pid || '?'} · :${d.port || '?'} · uptime=${d.uptime_s || 0}s · auto_switch=${d.auto_switch}`;
  const slots = st.slots || (st.active ? [st.active] : []);
  const primary = st.active || slots[0];
  activeSlot = primary?.slot || primary?.model || '';
  const revision = JSON.stringify([activeSlot, slots.map(s => [s.slot, s.model, s.pid])]);
  if (revision !== slotRevision) {
    slotRevision = revision;
    $('c-model').placeholder = activeSlot || 'Active model';
    const targets = [...new Set(slots.flatMap(s => [s.slot, s.model]).filter(Boolean))];
    $('chat-targets').replaceChildren(...targets.map(name => new Option(name, name)));
  }
  refreshEngineHealth();
  $('slot-count').textContent = `${slots.length} active`;
  const box = $('slots-box');
  if (!slots.length) {
    box.textContent = 'Idle — load a model to get started.';
  } else {
    box.replaceChildren(...slots.map(s => {
      const name = s.slot || s.model;
      const card = element('div', '', 'slot-card');
      const head = element('div', '', 'slot-head');
      const title = element('strong', name + ' ');
      title.append(element('span', `T${s.tier} ${s.backend}`, 'badge ok'));
      const unload = element('button', 'Unload', 'sm ghost');
      unload.addEventListener('click', () => unloadSlot(name));
      head.append(title, unload);
      card.append(head, element('div', `${s.topology} · ctx=${s.ctx} · c=${s.concurrency} · pid=${s.pid} · in_flight=${s.in_flight || 0}`, 'slot-meta'),
                  element('div', 'Fidelity · ' + s.fidelity_badge, 'slot-meta'));
      if (s.ctxkeeper_url) card.append(element('div', `ctxkeeper · ${s.ctxkeeper_url}/v1 (${name}+ctx)`, 'slot-meta'));
      return card;
    }));
  }

  const m = st.metrics || {};
  $('k-tps').textContent = m.last_decode_tps != null ? `${m.last_decode_tps.toFixed(1)}` : '—';
  $('k-ttft').textContent = m.last_ttft_ms != null ? `${m.last_ttft_ms.toFixed(0)}ms` : '—';
  $('k-reqs').textContent = `${m.requests_active || 0} / ${m.requests_total || 0}`;
  $('k-toks').textContent = `${m.tokens_completion_total || 0}`;

  const gpus = (st.hardware || {}).gpus || [];
  const free = gpus.filter(g => g.is_b70 && !g.busy).length;
  $('gpu-summary').textContent = `${gpus.length} GPUs (${free} free)`;
  $('gpu-rows').replaceChildren(...gpus.map(g => tableRow([
    `[${g.index}]`, g.pci_slot,
    element('span', g.busy ? 'BUSY' : 'FREE', g.busy ? 'badge busy' : 'badge ok'),
    g.pkg_temp_c?.toFixed(1) ?? '—', g.vram_temp_c?.toFixed(1) ?? '—',
    g.power_w != null ? g.power_w.toFixed(1) + 'W' : '—',
    g.act_freq_mhz != null ? g.act_freq_mhz + 'MHz' : '—', (g.owner || '').slice(0, 36)
  ])));

  const rec = m.recent || [];
  if (rec.length) {
    $('req-rows').replaceChildren(...rec.map(r => tableRow([
      r.ts, r.model + (r.ctxkeeper ? ' [+ctx]' : ''), r.completion_tokens,
      r.tok_s?.toFixed(1) ?? '—', r.ttft_ms != null ? r.ttft_ms.toFixed(0) + 'ms' : '—', r.status
    ])));
  }
}

async function submitUnload(payload, pending, success) {
  const status = $('load-status');
  status.textContent = pending;
  try {
    const r = await fetch('/admin/models/unload', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload) });
    if (!r.ok) {
      const data = await r.json().catch(() => null);
      status.textContent = `Error: ${data?.error || 'HTTP ' + r.status}`;
      return;
    }
    status.textContent = success;
  } catch (e) {
    status.textContent = `Error: ${e}`;
  }
}

function unloadSlot(slot) {
  return submitUnload({slot}, `Unloading ${slot}...`, `Unloaded ${slot}.`);
}

$('f-ctxk').addEventListener('change', () => {
  const enabled = $('f-ctxk').checked;
  $('ctxkeeper-options').hidden = !enabled;
  $('f-ctxkeeper_budget').disabled = !enabled;
  $('f-ctxkeeper_recipe').disabled = !enabled;
});

$('f-drafter').addEventListener('change', () => {
  for (const row of document.querySelectorAll('[data-drafter]')) {
    const enabled = row.dataset.drafter === $('f-drafter').value;
    row.hidden = !enabled;
    row.querySelector('input').disabled = !enabled;
  }
});

$('f-quality').addEventListener('change', () => { $('f-kv').value = ''; });
$('f-kv').addEventListener('change', () => {
  if ($('f-kv').value === 'f16') $('f-quality').value = 'lossless';
  if ($('f-kv').value === 'q8_0' && $('f-quality').value === 'lossless') $('f-quality').value = 'balanced';
});

$('launch-form').addEventListener('submit', async event => {
  event.preventDefault();
  const cardsRaw = $('f-cards').value.trim();
  const payload = {
    model: $('f-model').value,
    quality: $('f-quality').value,
    profile: $('f-profile').value,
    keep_existing: $('f-keep').checked,
    ctxkeeper: $('f-ctxk').checked,
  };
  const drafter = $('f-drafter').value;
  if (drafter !== 'auto') payload.use_drafter = drafter !== 'off';
  for (const field of ['kv', 'p2p', 'tool_dialect', 'ctx', 'slots', 'host_cache_mb', 'dflash', 'dflash_spec',
                       'mtp', 'mtp_weights', 'ctxkeeper_budget', 'ctxkeeper_recipe']) {
    const input = $('f-' + field);
    if (!input.disabled && input.value.trim() !== '') {
      payload[field] = input.type === 'number' ? input.valueAsNumber : input.value.trim();
    }
  }
  if (payload.profile === 'concurrent' && payload.ctx !== undefined) payload.ctx_per_session = payload.ctx;
  if (cardsRaw) payload.cards = cardsRaw.split(',').map(x => parseInt(x.trim(), 10)).filter(n => !isNaN(n));
  if ($('f-slot').value.trim()) payload.slot = $('f-slot').value.trim();
  $('load-status').textContent = `Loading ${payload.model}...`;
  try {
    const r = await fetch('/admin/models/load', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload) });
    const d = await r.json();
    $('load-status').textContent = r.ok ? `Loaded ${payload.model}.` : `Error: ${d.error || r.status}`;
  } catch (e) { $('load-status').textContent = `Error: ${e}`; }
});

$('btn-unload-all').addEventListener('click', () =>
  submitUnload({all:true}, 'Unloading all...', 'All slots unloaded.')
);

$('chat-form').addEventListener('submit', async event => {
  event.preventDefault();
  const baseModel = $('c-model').value.trim() || activeSlot;
  if (!baseModel) { $('chat-status').textContent = 'Select a model first.'; return; }
  const model = $('c-plusctx').checked && !baseModel.endsWith('+ctx') ? `${baseModel}+ctx` : baseModel;
  const payload = {model, messages:[{role:'user', content:$('c-prompt').value}],
                   max_tokens:$('c-max').valueAsNumber, stream:true};
  if (!$('sampling-controls').disabled) {
    for (const input of $('sampling-controls').querySelectorAll('input')) {
      if (input.value !== '') payload[input.name] = input.valueAsNumber;
    }
  }
  $('chat-out').textContent = '';
  $('chat-status').textContent = `Streaming from ${model}...`;
  const t0 = performance.now();
  try {
    const r = await fetch('/v1/chat/completions', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify(payload),
    });
    if (!r.ok) { $('chat-out').textContent = await r.text(); $('chat-status').textContent = `HTTP ${r.status}`; return; }
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = '', chunks = 0, completed = false;
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream:true});
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data:')) continue;
        const p = line.slice(5).trim();
        if (p === '[DONE]') { completed = true; continue; }
        try {
          const ev = JSON.parse(p);
          if (ev?.error) {
            const message = ev.error.message || String(ev.error);
            $('chat-status').textContent = `Error: ${message}`;
            try { await reader.cancel(); } catch (_) {}
            return;
          }
          const d = (ev.choices && ev.choices[0] && ev.choices[0].delta) || {};
          const txt = d.content || d.reasoning_content || '';
          if (txt) { chunks++; $('chat-out').textContent += txt; }
        } catch (_) {}
      }
    }
    const dt = (performance.now() - t0) / 1000;
    $('chat-status').textContent = completed
      ? `Done: ${chunks} chunks in ${dt.toFixed(2)}s`
      : 'Incomplete: connection closed before the response finished.';
  } catch (e) { $('chat-status').textContent = `Error: ${e}`; }
});

loadCatalog();
const es = new EventSource('/admin/stats?stream=1');
es.onmessage = e => { try { render(JSON.parse(e.data)); } catch (_) {} };
es.onerror = () => {
  $('hdr-meta').textContent = 'Reconnecting to /admin/stats...';
  if (healthRequest) healthRequest.abort();
  healthRequest = undefined;
  healthKey = null;
  showEngineHealth(null, 'Waiting for the daemon to reconnect.');
};
</script>
</body>
</html>
"""
