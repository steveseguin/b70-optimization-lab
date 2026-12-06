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
      <div style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:10px;font:12px var(--mono);">
        <label style="flex-direction:row;align-items:center;gap:6px;"><input type="checkbox" id="f-keep"> Keep existing slots (multi-card)</label>
        <label style="flex-direction:row;align-items:center;gap:6px;"><input type="checkbox" id="f-ctxk"> Enable ctxkeeper (+ctx)</label>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button id="btn-load" type="button">Load / Switch</button>
        <button id="btn-unload-all" type="button" class="ghost">Unload All</button>
      </div>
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
      <div class="form-row">
        <label>Target Model
          <input id="c-model" placeholder="auto active model">
        </label>
        <label>Max Tokens
          <input id="c-max" type="number" value="192">
        </label>
      </div>
      <textarea id="c-prompt" rows="2" style="width:100%;" placeholder="Ask anything...">Write a one-sentence summary of Intel Arc Pro B70.</textarea>
      <div style="display:flex;gap:10px;align-items:center;margin-top:8px;flex-wrap:wrap;">
        <button id="btn-chat" type="button">Send Prompt</button>
        <label style="flex-direction:row;align-items:center;gap:6px;"><input type="checkbox" id="c-plusctx"> Route via +ctx (ctxkeeper)</label>
        <span class="status-line" id="chat-status" style="margin:0;"></span>
      </div>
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

async function loadCatalog() {
  try {
    const r = await fetch('/admin/catalog');
    const data = await r.json();
    const sel = $('f-model');
    sel.innerHTML = '';
    for (const m of (data.models || [])) {
      const opt = document.createElement('option');
      opt.value = m.id;
      opt.textContent = `[T${m.tier}${m.installed ? ' OK' : ' DL'}] ${m.id} (${m.engine})`;
      sel.appendChild(opt);
    }
  } catch (_) {}
}

function render(st) {
  const d = st.daemon || {};
  $('hdr-meta').textContent = `pid=${d.pid || '?'} · :${d.port || '?'} · uptime=${d.uptime_s || 0}s · auto_switch=${d.auto_switch}`;
  const slots = st.slots || (st.active ? [st.active] : []);
  $('slot-count').textContent = `${slots.length} active`;
  const box = $('slots-box');
  if (!slots.length) {
    box.innerHTML = '<p style="color:var(--muted);margin:0;">Idle — load a model on the right.</p>';
  } else {
    box.innerHTML = slots.map(s => `
      <div class="slot-card">
        <div class="slot-head">
          <strong>${s.slot || s.model} <span class="badge ok">T${s.tier} ${s.backend}</span></strong>
          <button class="sm ghost" onclick="unloadSlot('${s.slot || s.model}')">Unload</button>
        </div>
        <div class="slot-meta">${s.topology} · ctx=${s.ctx} · c=${s.concurrency} · pid=${s.pid} · in_flight=${s.in_flight || 0}</div>
        <div class="slot-meta"><strong>Fidelity:</strong> [${s.fidelity_badge}]</div>
        ${s.ctxkeeper_url ? `<div class="slot-meta"><strong>ctxkeeper:</strong> ${s.ctxkeeper_url}/v1 (inline: <code>${s.model}+ctx</code>)</div>` : ''}
      </div>`).join('');
    if (!$('c-model').value && slots[0]) $('c-model').placeholder = slots[0].model;
  }

  const m = st.metrics || {};
  $('k-tps').textContent = m.last_decode_tps != null ? `${m.last_decode_tps.toFixed(1)}` : '—';
  $('k-ttft').textContent = m.last_ttft_ms != null ? `${m.last_ttft_ms.toFixed(0)}ms` : '—';
  $('k-reqs').textContent = `${m.requests_active || 0} / ${m.requests_total || 0}`;
  $('k-toks').textContent = `${m.tokens_completion_total || 0}`;

  const gpus = (st.hardware || {}).gpus || [];
  const free = gpus.filter(g => g.is_b70 && !g.busy).length;
  $('gpu-summary').textContent = `${gpus.length} GPUs (${free} free)`;
  $('gpu-rows').innerHTML = gpus.map(g => `
    <tr>
      <td>[${g.index}]</td>
      <td>${g.pci_slot}</td>
      <td><span class="badge ${g.busy ? 'busy' : 'ok'}">${g.busy ? 'BUSY' : 'FREE'}</span></td>
      <td>${g.pkg_temp_c != null ? g.pkg_temp_c.toFixed(1) : '—'}</td>
      <td>${g.vram_temp_c != null ? g.vram_temp_c.toFixed(1) : '—'}</td>
      <td>${g.power_w != null ? g.power_w.toFixed(1) + 'W' : '—'}</td>
      <td>${g.act_freq_mhz != null ? g.act_freq_mhz + 'MHz' : '—'}</td>
      <td>${(g.owner || '').slice(0, 36)}</td>
    </tr>`).join('');

  const rec = m.recent || [];
  if (rec.length) {
    $('req-rows').innerHTML = rec.map(r => `
      <tr>
        <td>${r.ts}</td>
        <td>${r.model}${r.ctxkeeper ? ' <strong>[+ctx]</strong>' : ''}</td>
        <td>${r.completion_tokens}</td>
        <td>${r.tok_s != null ? r.tok_s.toFixed(1) : '—'}</td>
        <td>${r.ttft_ms != null ? r.ttft_ms.toFixed(0) + 'ms' : '—'}</td>
        <td>${r.status}</td>
      </tr>`).join('');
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

$('btn-load').addEventListener('click', async () => {
  const cardsRaw = $('f-cards').value.trim();
  const payload = {
    model: $('f-model').value,
    quality: $('f-quality').value,
    profile: $('f-profile').value,
    keep_existing: $('f-keep').checked,
    ctxkeeper: $('f-ctxk').checked,
  };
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

$('btn-chat').addEventListener('click', async () => {
  const baseModel = $('c-model').value.trim() || $('c-model').placeholder || 'inkling-2-mini';
  const model = $('c-plusctx').checked ? `${baseModel}+ctx` : baseModel;
  $('chat-out').textContent = '';
  $('chat-status').textContent = `Streaming from ${model}...`;
  const t0 = performance.now();
  try {
    const r = await fetch('/v1/chat/completions', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({model, messages:[{role:'user', content:$('c-prompt').value}], max_tokens:parseInt($('c-max').value,10)||192, temperature:0, stream:true}),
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
es.onerror = () => { $('hdr-meta').textContent = 'Reconnecting to /admin/stats...'; };
</script>
</body>
</html>
"""
