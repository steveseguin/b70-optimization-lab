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
  header a { color:inherit; font:700 12px var(--mono); text-underline-offset:4px; }
  .hdr-auth { display:flex; flex-direction:row; align-items:center; gap:6px; font:700 11px var(--mono); text-transform:uppercase; color:var(--paper); }
  .hdr-auth input { width:150px; padding:4px 7px; border:1.5px solid var(--paper); background:#1f1c17; color:var(--paper); font:12px var(--mono); }
  .hdr-auth input::placeholder { color:#b9b2a4; }
  #btn-auth-apply { border-color:var(--paper); color:var(--paper); background:transparent; }
  #btn-auth-apply:hover { background:var(--spot); border-color:var(--spot); color:#fff; }
  main { max-width:1280px; margin:0 auto; padding:18px 20px 40px; display:grid; gap:18px; }
  .grid-2 { display:grid; grid-template-columns:repeat(auto-fit, minmax(360px, 1fr)); gap:18px; }
  .panel { min-width:0; border:2px solid var(--ink); background:var(--surface); padding:16px 18px; }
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
  button:disabled { opacity:.55; cursor:wait; }
  .kpi-row { display:grid; grid-template-columns:repeat(auto-fit, minmax(125px, 1fr)); gap:8px; margin-bottom:12px; }
  .kpi { border:2px solid var(--ink); background:var(--paper); padding:8px 10px; }
  .kpi b { display:block; font:900 20px/1.1 var(--mono); }
  .kpi span { font:700 10px var(--mono); text-transform:uppercase; color:var(--muted); }
  #chat-out, #export-code, .past-answer { background:var(--ink); color:var(--paper); padding:14px;
    font:13px/1.55 var(--mono); overflow:auto; }
  #chat-out, .past-answer { min-height:140px; max-height:360px; white-space:pre-wrap; overflow-wrap:anywhere; }
  .status-line { font:12px var(--mono); color:var(--muted); margin-top:6px; min-height:18px; }
  details, fieldset { margin:12px 0; padding:8px 10px; border:1px solid #d6d0c2; }
  summary, legend { font-weight:700; }
  summary { cursor:pointer; }
  details > .form-row { margin-top:10px; }
  fieldset:disabled input { color:var(--muted); background:var(--paper); }
  .capabilities { display:flex; flex-wrap:wrap; gap:5px; margin:8px 0; }
  .capabilities .badge { text-transform:none; }
  .modalities, .mm-actions, #mm-chip { display:flex; align-items:center; gap:6px; flex-wrap:wrap; }
  .modalities { width:100%; margin-bottom:4px; }
  .modalities .badge { border-radius:20px; padding:5px 9px; font-size:11px; }
  .modalities .badge:not(.ok) { background:var(--paper); color:var(--muted); border-color:#d6d0c2; }
  #mm-dropzone { position:relative; align-items:center; text-align:center; border:2px dashed #a29c8e;
    background:var(--paper); padding:14px 8px; cursor:pointer; font-size:12px; text-transform:none; }
  #mm-dropzone:hover, #mm-dropzone:focus-within, #mm-dropzone.drag { border-color:var(--spot); background:#eef5ff; }
  #mm-dropzone span { font-weight:400; font-size:11px; }
  #mm-file { position:absolute; width:1px; height:1px; padding:0; border:0; opacity:0; }
  #mm-chip { margin-top:8px; font:12px var(--mono); }
  #mm-name { overflow:hidden; white-space:nowrap; text-overflow:ellipsis; flex:1; min-width:80px; }
  #mm-preview > * { display:block; margin:8px auto 0; max-width:100%; max-height:150px; }
  #mm-preview audio { height:36px; width:100%; }
  input, select, fieldset, label, textarea { min-width:0; }
  textarea { resize:vertical; line-height:1.5; }
  :focus-visible { outline:3px solid var(--spot); outline-offset:2px; }
  #playground { scroll-margin:16px; }
  #playground h2, .toolbar, .metrics { display:flex; align-items:center; flex-wrap:wrap; gap:8px; }
  #playground h2 { padding-bottom:12px; border-bottom:2px solid var(--ink); }
  #chat-form { display:grid; grid-template-columns:minmax(0, 4fr) minmax(0, 5fr); gap:20px; }
  #chat-form > div { min-width:0; }
  #chat-form textarea { width:100%; }
  #chat-form fieldset { margin:10px 0; }
  #chat-form .status-line, #export-status { overflow-wrap:anywhere; }
  #schema-panel { margin-top:12px; }
  #c-schema { white-space:pre; resize:vertical; tab-size:2; }
  .badge.bad, #btn-stop { background:#af2424; border-color:#af2424; color:white; }
  [aria-invalid="true"] { border-color:#af2424; }
  .error { color:#af2424; }
  .valid { color:var(--ok); }
  .toolbar { margin-top:10px; }
  .toolbar strong { margin-right:auto; }
  .toolbar label { flex-direction:row; align-items:center; }
  #btn-chat { background:var(--spot); border-color:var(--spot); color:white; }
  #btn-chat:hover, #btn-stop:hover { background:var(--ink); border-color:var(--ink); }
  kbd { font:11px var(--mono); margin-left:5px; opacity:.9; text-transform:none; }
  .reply { border-top:1px solid #d6d0c2; margin-top:8px; }
  .metrics { gap:5px; margin:9px 0; }
  .metrics span { background:var(--paper); border:1px solid #d6d0c2; padding:4px 7px;
    font:600 11.5px/1.3 var(--mono); font-variant-numeric:tabular-nums; }
  #turns summary { overflow-wrap:anywhere; font:12px/1.5 var(--mono); }
  #turns details { margin-bottom:0; }
  #export-dialog { width:min(800px,94vw); max-height:92vh; border:2px solid var(--ink);
    padding:18px; color:var(--ink); box-shadow:6px 6px var(--spot); }
  #export-dialog::backdrop { background:rgba(20,18,14,.65); }
  #export-dialog h2 { margin:0 auto 0 0; }
  #export-dialog select { width:100%; }
  #export-code { display:block; width:100%; height:clamp(160px,48vh,540px); margin:12px 0; }
  #export-status { flex:1; margin:0; min-width:140px; }
  @media (max-width:850px) { #chat-form { grid-template-columns:minmax(0,1fr); gap:4px; } }
  [hidden] { display:none !important; }
  @media (max-width:480px) {
    .grid-2 { grid-template-columns:minmax(0,1fr); }
    main { padding:12px 8px; }
    .panel { padding:12px; }
  }
</style>
</head>
<body>
<header>
  <h1>&#9646;&#9646;&#9646; b70d Live Dashboard</h1>
  <a href="#playground">Jump to playground ↓</a>
  <div class="hdr-auth">
    <label class="hdr-auth" for="api-token">API Key
      <input id="api-token" type="password" autocomplete="off" spellcheck="false" placeholder="Bearer (if set)">
    </label>
    <button id="btn-auth-apply" type="button" class="sm ghost">Apply</button>
  </div>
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
          <select id="f-model" required></select>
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
          <label>Batch slots<input id="f-slots" type="number" min="1" max="64" placeholder="Profile default"></label>
          <label>GPU P2P
            <select id="f-p2p"><option value="">Engine default</option><option>auto</option><option>off</option></select>
          </label>
          <label>Tool dialect
            <select id="f-tool_dialect">
              <option>auto</option><option>chatml_qwen</option><option>gemma4</option><option>inkling2</option>
              <option>lfm3</option><option>muse_atem</option><option>mistral_deepseek</option><option>deepseek_dsml</option><option>generic_json</option><option>off</option>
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
      <fieldset>
        <legend>Multimodal</legend>
        <div class="form-row">
          <label>Native vision
            <select id="f-use_vision">
              <option value="auto">Auto · mmproj</option><option value="on">On</option><option value="off">Off</option>
            </select>
          </label>
          <label>Vision helper<input id="f-vision_helper" placeholder="Model ID or URL"></label>
          <label>Audio helper<input id="f-audio_helper" placeholder="asr or URL"></label>
        </div>
        <div class="mm-actions">
          <label style="flex-direction:row;align-items:center;">Helper mode
            <select id="f-vision_helper_mode" disabled>
              <option value="auto">Auto</option><option value="ocr">OCR</option>
              <option value="ui">UI</option><option value="describe">Describe</option>
            </select>
          </label>
          <label style="flex-direction:row;align-items:center;"><input type="checkbox" id="f-video_audio" disabled> Transcribe video soundtrack</label>
        </div>
        <p class="status-line">Presets load the selected model immediately. OCR uses a spare card.</p>
        <div class="mm-actions">
          <button type="button" class="sm ghost" id="btn-ocr">Enable OCR Helper (qwen3.5-4b)</button>
          <button type="button" class="sm ghost" id="btn-asr">Enable ASR Mic (asr)</button>
        </div>
      </fieldset>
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
      <div class="status-line" id="load-status" role="status"></div>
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

    <section class="panel" id="playground">
      <h2>Quick Chat Test (/v1/chat/completions)
        <button type="button" id="btn-export" class="ghost" aria-haspopup="dialog">Export as Code</button>
      </h2>
      <form id="chat-form">
      <div>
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
      <fieldset id="structured-output">
        <legend>Structured Output / JSON Mode</legend>
        <label>Response format
          <select id="c-response-format">
            <option value="text" selected>Text</option>
            <option value="json_object">JSON Object</option>
            <option value="json_schema">Strict JSON Schema</option>
          </select>
        </label>
        <div class="status-line" id="format-note" hidden>Requires a worker that supports structured output. Ask for JSON in your prompt. The reply badge checks JSON syntax only.</div>
        <div id="schema-panel" hidden>
          <div class="form-row">
            <label>Starter schema
              <select id="c-schema-preset">
                <option value="entity_extraction">Entity Extraction</option>
                <option value="classification">Classification</option>
                <option value="ui_action">UI Action</option>
                <option value="" disabled>Custom</option>
              </select>
            </label>
            <label>Schema name
              <input id="c-schema-name" pattern="[A-Za-z0-9_\-]{1,64}" maxlength="64" required disabled
                     title="Use 1–64 letters, numbers, underscores or hyphens.">
            </label>
          </div>
          <label>JSON schema
            <textarea id="c-schema" rows="10" spellcheck="false" aria-describedby="schema-status" required disabled></textarea>
          </label>
          <div class="status-line" id="schema-status" role="status"></div>
        </div>
      </fieldset>
      </div>

      <div>
      <label>System prompt (optional)
        <textarea id="c-system" rows="2" placeholder="Set the assistant’s role or instructions…"></textarea>
      </label>
      <fieldset id="mm-attachment">
        <legend>Multimodal Quick-Test</legend>
        <label id="mm-dropzone" for="mm-file">
          Drop an image, video or audio file here, or click to browse
          <span>PNG · JPEG · WebP · SVG · MP4 · WebM · WAV · MP3 · OGG &nbsp; / &nbsp; 32 MiB max</span>
          <input id="mm-file" type="file" accept="image/png,image/jpeg,image/webp,image/svg+xml,video/mp4,video/webm,audio/wav,audio/x-wav,audio/mpeg,audio/mp3,audio/ogg,audio/webm,.mp3,.webm">
        </label>
        <div id="mm-chip" hidden>
          <span class="badge blue" id="mm-kind"></span>
          <span id="mm-name" aria-live="polite"></span>
          <select id="mm-webm" aria-label="WebM content" hidden>
            <option value="video/webm">Video</option><option value="audio/webm">Audio</option>
          </select>
          <button id="mm-remove" type="button" class="sm ghost">Remove</button>
        </div>
        <div id="mm-preview"></div>
        <div class="mm-actions" id="mm-audio" hidden>
          <button id="mm-transcribe" type="button" class="sm">Transcribe Audio</button>
          <span class="status-line">Uses the active slot</span>
        </div>
        <div id="mm-error" role="alert" hidden></div>
      </fieldset>
      <label>Prompt
        <textarea id="c-prompt" rows="3" aria-label="Prompt" placeholder="Ask anything...">Write a one-sentence summary of Intel Arc Pro B70.</textarea>
      </label>
      <div class="toolbar">
        <button id="btn-chat" type="submit" aria-keyshortcuts="Control+Enter Meta+Enter">Send Prompt <kbd>Ctrl+Enter</kbd></button>
        <button id="btn-stop" type="button" aria-keyshortcuts="Escape" hidden>Stop <kbd>Esc</kbd></button>
        <label><input type="checkbox" id="c-plusctx"> Route via +ctx (ctxkeeper)</label>
      </div>
      <div class="status-line" id="chat-status" role="status"></div>
      <div class="reply">
        <div class="toolbar">
          <strong id="reply-label">Assistant</strong>
          <span id="json-badge" class="badge" role="status" hidden></span>
          <button id="btn-copy-response" type="button" class="sm ghost" disabled>Copy response</button>
        </div>
        <div id="chat-metrics" class="metrics" aria-label="Turn telemetry">
          <span id="chat-ttft" title="Time to first content or reasoning token">TTFT — ms</span>
          <span id="chat-tps" title="Decode speed from worker timings or browser arrival times">Decode — tok/s</span>
          <span id="chat-prompt-tokens">Prompt — tokens</span>
          <span id="chat-output-tokens">Output — tokens</span>
          <span id="chat-cache" hidden></span>
        </div>
        <div id="chat-out" tabindex="0">Ready.</div>
      </div>
      <div id="turns" hidden>
        <div class="toolbar"><strong>Previous replies</strong>
          <button id="btn-clear" type="button" class="sm ghost">Clear history</button>
        </div>
        <div class="status-line">Last five on this page. Each prompt starts a fresh request.</div>
        <div id="turn-list"></div>
      </div>
      </div>
      </form>
    </section>

    <section class="panel">
      <h2>Recent Requests</h2>
      <div style="overflow-x:auto;">
      <table>
        <thead><tr><th>Time</th><th>Model</th><th>Toks</th><th>tok/s</th><th>TTFT</th><th>Status</th></tr></thead>
        <tbody id="req-rows"><tr><td colspan="6" style="color:var(--muted);">No requests yet.</td></tr></tbody>
      </table>
      </div>
    </section>
</main>
<dialog id="export-dialog" aria-labelledby="export-title">
  <div class="toolbar">
    <h2 id="export-title">Export as Code</h2>
    <button type="button" class="sm ghost" id="btn-close-export">Close <kbd>Esc</kbd></button>
  </div>
  <label style="margin-top:14px;">Client
    <select id="export-format" autofocus>
      <option value="curl">curl · /v1/chat/completions</option>
      <option value="python">OpenAI Python SDK</option>
      <option value="ollama">Ollama · /api/chat</option>
      <option value="anthropic">Anthropic · /v1/messages</option>
    </select>
  </label>
  <textarea id="export-code" aria-label="Generated code" readonly wrap="off" spellcheck="false"></textarea>
  <div class="toolbar">
    <span class="status-line" id="export-status" role="status"></span>
    <button type="button" id="btn-copy-code" disabled>Copy code</button>
  </div>
</dialog>
<script>
const $ = id => document.getElementById(id);
let activeSlot = '';
let slotRevision = '';
let healthKey = null;
let healthRequest;
let nextHealthCheck = 0;
let apiToken = '';
let pollTimer;
let statsStream;

function authHeaders(extra = {}) {
  return apiToken ? {...extra, Authorization:'Bearer ' + apiToken} : {...extra};
}

function apiFetch(url, options = {}) {
  return fetch(url, {...options, headers:authHeaders(options.headers || {})});
}

function formatLoraSummary(lora) {
  if (!lora) return '';
  if (Array.isArray(lora)) {
    return lora.map(item => typeof item === 'string' ? item : (item?.path || item?.name || JSON.stringify(item))).filter(Boolean).join(', ');
  }
  if (typeof lora === 'string') return lora;
  if (typeof lora === 'number') return lora > 0 ? String(lora) : '';
  return '';
}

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
  // Earlier bundles expose helper status at the top level of /health.
  const modalities = [
    ['Vision', caps.vision], ['Video', caps.video ?? health?.native_video],
    ['Audio', caps.audio_helper ?? health?.audio_helper],
    ['Vision Helper', caps.vision_helper ?? health?.vision_helper],
  ];
  const fields = [
    ['Sampling', caps.sampling], ['Host cache', caps.host_cache],
    ['G2', caps.g2], ['Tool dialect', health?.tool_dialect ?? caps.tool_dialect],
    ['Context', health?.max_context ?? health?.ctx ?? caps.ctx], ['Slots', health?.slots ?? caps.slots],
    ['KV', health?.kv ?? caps.kv], ['Mode', health?.mode ?? caps.mode], ['P2P', health?.p2p ?? caps.p2p],
    ['Spec', health && specLabel(health)], ['TP', health?.tp], ['Replicas', health?.replicas],
    ['Arch', health?.arch], ['Engine', health?.version],
  ];
  if (health) {
    const pills = element('div', null, 'modalities');
    for (const [label, value] of modalities) {
      const on = [true, 1, '1'].includes(value);
      const state = value == null ? 'unknown' : on ? 'on' : 'off';
      pills.append(element('span', label + ' · ' + state, on ? 'badge ok' : 'badge'));
    }
    badges.append(pills);
    for (const [label, value] of fields) {
      const display = typeof value === 'boolean' ? (value ? 'on' : 'off') : (value ?? 'unknown');
      badges.append(element('span', label + ' · ' + display, value === true ? 'badge ok' : 'badge'));
    }
    const reps = Array.isArray(health.replica_status) ? health.replica_status : [];
    const sumMetric = key => {
      if (health[key] != null) return health[key];
      const hasRep = reps.some(r => r && r[key] != null);
      return hasRep ? reps.reduce((acc, r) => acc + (Number(r?.[key]) || 0), 0) : null;
    };
    const wcbOn = health.wide_wcb !== undefined ? health.wide_wcb
      : (reps.some(r => r && 'wide_wcb' in r) ? reps.some(r => Boolean(r.wide_wcb)) : undefined);
    const wcbSteps = sumMetric('wide_wcb_steps');
    const wcbSlots = sumMetric('wide_wcb_slots');
    const wcbTokens = sumMetric('wide_wcb_tokens');
    if (wcbOn !== undefined || wcbSteps != null || wcbSlots != null || wcbTokens != null) {
      const parts = [wcbOn ? 'on' : (wcbOn === false ? 'off' : 'reported')];
      if (wcbSteps != null) parts.push(`steps=${wcbSteps}`);
      if (wcbSlots != null) parts.push(`slots=${wcbSlots}`);
      if (wcbTokens != null) parts.push(`toks=${wcbTokens}`);
      badges.append(element('span', 'wide_wcb · ' + parts.join(' '), wcbOn ? 'badge ok' : 'badge'));
    }
    const wmtpOn = health.wide_mtp !== undefined ? health.wide_mtp
      : (reps.some(r => r && 'wide_mtp' in r) ? reps.some(r => Boolean(r.wide_mtp)) : undefined);
    const wmtpSteps = sumMetric('wide_mtp_steps');
    const wmtpRows = sumMetric('wide_mtp_rows');
    const wmtpTokens = sumMetric('wide_mtp_tokens');
    if (wmtpOn !== undefined || wmtpSteps != null || wmtpRows != null || wmtpTokens != null) {
      const parts = [wmtpOn ? 'on' : (wmtpOn === false ? 'off' : 'reported')];
      if (wmtpSteps != null) parts.push(`steps=${wmtpSteps}`);
      if (wmtpRows != null) parts.push(`rows=${wmtpRows}`);
      if (wmtpTokens != null) parts.push(`toks=${wmtpTokens}`);
      badges.append(element('span', 'wide_mtp · ' + parts.join(' '), wmtpOn ? 'badge ok' : 'badge'));
    }
    const loraText = formatLoraSummary(health.lora ?? health.lora_adapters);
    if (loraText) {
      badges.append(element('span', 'LoRA · ' + loraText, 'badge blue'));
    }
  } else {
    badges.textContent = status;
  }
  const enabled = caps.sampling === true;
  const legacySampler = [false, 0, '0'].includes(caps.sampling);
  const hint = enabled ? 'Temperature 0 uses greedy decoding.'
    : status || (legacySampler ? 'Legacy engine (sampling=0). Chat uses greedy decoding.'
                               : 'This engine has not advertised sampling support.');
  if ($('sampling-controls').disabled !== !enabled) {
    $('sampling-controls').disabled = !enabled;
    refreshExport();
  }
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
    const r = await apiFetch(target ? '/health?model=' + encodeURIComponent(target) : '/health',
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
    const r = await apiFetch('/admin/catalog');
    if (r && r.status === 401) {
      markAuthRequired('API key required — enter Bearer token above.');
      return;
    }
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
    refreshExport();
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
      const slotLora = formatLoraSummary(s.lora ?? s.lora_adapters);
      if (slotLora) title.append(' ', element('span', 'LoRA', 'badge blue'));
      if (s.wide_wcb) title.append(' ', element('span', 'wide_wcb', 'badge ok'));
      if (s.wide_mtp) title.append(' ', element('span', 'wide_mtp', 'badge ok'));
      const unload = element('button', 'Unload', 'sm ghost');
      unload.addEventListener('click', () => unloadSlot(name));
      head.append(title, unload);
      card.append(head, element('div', `${s.topology} · ctx=${s.ctx} · c=${s.concurrency} · pid=${s.pid} · in_flight=${s.in_flight || 0}`, 'slot-meta'),
                  element('div', 'Fidelity · ' + s.fidelity_badge, 'slot-meta'));
      if (slotLora) card.append(element('div', 'LoRA · ' + slotLora, 'slot-meta'));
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
  const free = gpus.filter(g => (g.is_supported_arc || g.is_b70) && !g.busy).length;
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
    const r = await apiFetch('/admin/models/unload', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload) });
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

function syncHelpers() {
  const mode = $('f-vision_helper_mode');
  mode.disabled = !$('f-vision_helper').value.trim();
  if (mode.disabled) mode.value = 'auto';
  const checkbox = $('f-video_audio');
  checkbox.disabled = !$('f-audio_helper').value.trim();
  if (checkbox.disabled) checkbox.checked = false;
}
$('f-vision_helper').addEventListener('input', syncHelpers);
$('f-audio_helper').addEventListener('input', syncHelpers);
$('btn-ocr').addEventListener('click', () => {
  $('f-use_vision').value = 'auto';
  $('f-vision_helper').value = 'qwen3.5-4b';
  $('f-vision_helper_mode').value = 'ocr';
  syncHelpers();
  $('launch-form').requestSubmit();
});
$('btn-asr').addEventListener('click', () => {
  $('f-audio_helper').value = 'asr';
  syncHelpers();
  $('launch-form').requestSubmit();
});

$('launch-form').addEventListener('submit', async event => {
  event.preventDefault();
  if ($('btn-load').disabled) return;
  const vision = $('f-use_vision').value;
  const cardsRaw = $('f-cards').value.trim();
  const payload = {
    model: $('f-model').value,
    quality: $('f-quality').value,
    profile: $('f-profile').value,
    keep_existing: $('f-keep').checked,
    ctxkeeper: $('f-ctxk').checked,
    use_vision: vision === 'auto' ? 'auto' : vision === 'on',
    video_audio: $('f-video_audio').checked,
  };
  const drafter = $('f-drafter').value;
  if (drafter !== 'auto') payload.use_drafter = drafter !== 'off';
  for (const field of ['kv', 'p2p', 'tool_dialect', 'ctx', 'slots', 'host_cache_mb', 'dflash', 'dflash_spec',
                       'mtp', 'mtp_weights', 'ctxkeeper_budget', 'ctxkeeper_recipe',
                       'vision_helper', 'vision_helper_mode', 'audio_helper']) {
    const input = $('f-' + field);
    if (!input.disabled && input.value.trim() !== '') {
      payload[field] = input.type === 'number' ? input.valueAsNumber : input.value.trim();
    }
  }
  if (payload.profile === 'concurrent' && payload.ctx !== undefined) payload.ctx_per_session = payload.ctx;
  if (cardsRaw) {
    const tokens = cardsRaw.split(',').map(token => token.trim());
    const cards = tokens.map(Number);
    if (!tokens.every(token => /^\d+$/.test(token)) || !cards.every(Number.isSafeInteger)
        || new Set(cards).size !== cards.length) {
      $('load-status').textContent = 'Invalid card list. Enter distinct non-negative integers separated by commas (e.g. 0,1), or leave blank for auto.';
      return;
    }
    payload.cards = cards;
  }
  if ($('f-slot').value.trim()) payload.slot = $('f-slot').value.trim();
  $('load-status').textContent = `Loading ${payload.model}...`;
  const actions = $('launch-form').querySelectorAll('button');
  for (const button of actions) button.disabled = true;
  try {
    const r = await apiFetch('/v1/admin/load', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload) });
    const d = await r.json();
    $('load-status').textContent = r.ok ? `Loaded ${payload.model}.` : `Error: ${d.error?.message || d.error || r.status}`;
  } catch (e) { $('load-status').textContent = `Error: ${e}`; }
  finally { for (const button of actions) button.disabled = false; }
});

$('btn-unload-all').addEventListener('click', () =>
  submitUnload({all:true}, 'Unloading all...', 'All slots unloaded.')
);

const mediaTypes = {
  png:'image/png', jpg:'image/jpeg', jpeg:'image/jpeg', webp:'image/webp', svg:'image/svg+xml',
  mp4:'video/mp4', webm:'video/webm', wav:'audio/wav', mp3:'audio/mpeg', ogg:'audio/ogg',
};
let attachment = null;
const dropzone = $('mm-dropzone');
const textExample = $('c-prompt').defaultValue;

function setAttachment(file, override) {
  if (attachment) URL.revokeObjectURL(attachment.url);
  attachment = null;
  $('mm-file').value = '';
  $('mm-preview').replaceChildren();
  $('mm-chip').hidden = $('mm-audio').hidden = $('mm-error').hidden = true;
  // Updating the default leaves any prompt the user has typed alone.
  $('c-prompt').defaultValue = textExample;
  if (!file) return;

  const ext = file.name.split('.').pop().toLowerCase();
  const mime = file.type.toLowerCase().split(';')[0];
  const canonical = mime === 'audio/x-wav' ? 'audio/wav' : mime === 'audio/mp3' ? 'audio/mpeg' : mime;
  // File pickers often label audio-only WebM as video. Let the user override it.
  const type = override || (canonical === 'audio/webm' || Object.values(mediaTypes).includes(canonical)
    ? canonical : Object.hasOwn(mediaTypes, ext) && mediaTypes[ext]);
  if (!type || !file.size || file.size > 32 * 1024 * 1024) {
    $('mm-error').textContent = 'Choose a supported, non-empty file up to 32 MiB.';
    $('mm-error').hidden = false;
    return;
  }
  const kind = type.split('/')[0];
  $('c-prompt').defaultValue = kind === 'audio' ? 'Transcribe this recording.' : `Describe this ${kind}.`;
  const blob = file.slice(0, file.size, type);
  const url = URL.createObjectURL(blob);
  attachment = {file, blob, kind, type, url};
  $('mm-chip').hidden = false;
  $('mm-kind').textContent = kind;
  $('mm-name').textContent = file.name;
  $('mm-webm').hidden = !type.endsWith('/webm');
  $('mm-webm').value = type;
  $('mm-audio').hidden = kind !== 'audio';
  const preview = element(kind === 'image' ? 'img' : kind);
  if (kind === 'image') preview.alt = file.name;
  else {
    preview.controls = true;
    preview.preload = 'metadata';
  }
  preview.src = url;
  $('mm-preview').append(preview);
}

$('mm-file').addEventListener('change', event => setAttachment(event.target.files[0]));
$('mm-webm').addEventListener('change', event => setAttachment(attachment.file, event.target.value));
$('mm-remove').addEventListener('click', () => { setAttachment(null); refreshExport(); });
dropzone.addEventListener('dragover', event => {
  event.preventDefault();
  dropzone.classList.add('drag');
});
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag'));
dropzone.addEventListener('drop', event => {
  event.preventDefault();
  dropzone.classList.remove('drag');
  if (!$('mm-attachment').disabled) {
    setAttachment(event.dataTransfer.files[0]);
    refreshExport();
  }
});

async function mediaPart({blob, kind, type}) {
  if (type === 'image/svg+xml') {
    // Rasterize through an image element. The worker accepts PNG, and SVG markup stays out of the page.
    const image = $('mm-preview').firstElementChild;
    await image.decode();
    const canvas = document.createElement('canvas');
    const scale = Math.min(1, 1920 / Math.max(image.naturalWidth, image.naturalHeight));
    canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    return {type:'image_url', image_url:{url:canvas.toDataURL('image/png')}};
  }
  const url = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
  if (kind === 'audio') {
    const format = type === 'audio/mpeg' ? 'mp3' : type.split('/')[1];
    return {type:'input_audio', input_audio:{data:url.split(',')[1], format}};
  }
  return kind === 'video' ? {type:'video_url', video_url:{url}} : {type:'image_url', image_url:{url}};
}

// Keep the strict presets closed at every object level.
function objectSchema(properties) {
  return {type:'object', properties, required:Object.keys(properties), additionalProperties:false};
}
const schemaPresets = {
  entity_extraction: objectSchema({
    entities:{type:'array', items:objectSchema({name:{type:'string'}, type:{type:'string'}})},
  }),
  classification: objectSchema({
    label:{type:'string', enum:['positive', 'neutral', 'negative']},
    reason:{type:'string'},
  }),
  ui_action: objectSchema({
    action:{type:'string', enum:['click', 'type', 'scroll']},
    target:{type:'string'}, value:{type:'string'},
  }),
};

function validateSchema() {
  const editor = $('c-schema');
  const status = $('schema-status');
  let schema, error = '';
  try {
    schema = JSON.parse(editor.value);
    if (!schema || typeof schema !== 'object' || Array.isArray(schema)) {
      error = 'Enter a JSON object for the schema.';
    }
  } catch (e) {
    error = 'Invalid JSON — ' + e.message;
  }
  editor.setCustomValidity(error);
  editor.setAttribute('aria-invalid', String(!!error));
  status.className = 'status-line ' + (error ? 'error' : 'valid');
  status.textContent = error || 'Valid JSON · The worker checks schema support.';
  return error ? null : schema;
}

function applyPreset() {
  const name = $('c-schema-preset').value;
  $('c-schema-name').value = name;
  $('c-schema').value = JSON.stringify(schemaPresets[name], null, 2);
  validateSchema();
}

function syncFormat() {
  const mode = $('c-response-format').value;
  const strict = mode === 'json_schema';
  $('format-note').hidden = !strict && mode !== 'json_object';
  $('schema-panel').hidden = $('c-schema').disabled = $('c-schema-name').disabled = !strict;
  if (strict) validateSchema();
}

$('c-schema-preset').addEventListener('change', applyPreset);
$('c-schema').addEventListener('input', () => {
  $('c-schema-preset').value = '';
  validateSchema();
});
$('c-response-format').addEventListener('change', syncFormat);
applyPreset();
syncFormat();

// Snapshot the same request for both streaming and export, before any async media reads.
function chatPayload() {
  const baseModel = $('c-model').value.trim() || activeSlot;
  if (!baseModel) throw Error('Select a model first.');
  const model = $('c-plusctx').checked && !baseModel.endsWith('+ctx') ? `${baseModel}+ctx` : baseModel;
  const messages = [];
  const system = $('c-system').value;
  if (system.trim()) messages.push({role:'system', content:system});
  messages.push({role:'user', content:$('c-prompt').value});
  const payload = {model, messages, max_tokens:$('c-max').valueAsNumber,
                   stream:true, stream_options:{include_usage:true}};
  if (!$('sampling-controls').disabled) {
    for (const input of $('sampling-controls').querySelectorAll('input')) {
      if (input.value !== '') payload[input.name] = input.valueAsNumber;
    }
  }
  const mode = $('c-response-format').value;
  if (mode === 'json_object') payload.response_format = {type:'json_object'};
  if (mode === 'json_schema') {
    const name = $('c-schema-name').value;
    const schema = validateSchema();
    if (!schema) throw Error($('schema-status').textContent);
    if (!/^[A-Za-z0-9_-]{1,64}$/.test(name)) throw Error('Enter a valid schema name.');
    payload.response_format = {type:'json_schema', json_schema:{name, strict:true, schema}};
  }
  return payload;
}

async function addMedia(payload, media) {
  const user = payload.messages.at(-1);
  user.content = [await mediaPart(media), {type:'text', text:user.content}];
}

function pythonSnippet(payload, origin) {
  // Only the SDK's standard parameters can be passed directly to create().
  const {min_p, repetition_penalty, ...params} = payload;
  if (min_p != null || repetition_penalty != null) params.extra_body = {min_p, repetition_penalty};
  const json = JSON.stringify(params, null, 2).replaceAll("'", "\\u0027");
  return `import json
import os
from openai import OpenAI

client = OpenAI(base_url=${JSON.stringify(origin + '/v1')}, api_key=os.getenv("B70_API_KEY") or "local")
params = json.loads(r'''${json}''')
for chunk in client.chat.completions.create(**params):
    if chunk.choices:
        delta = chunk.choices[0].delta
        print((getattr(delta, "reasoning_content", None) or "") + (delta.content or ""), end="", flush=True)
print()`;
}

function exportSnippet(payload, format, origin) {
  if (format === 'python') return pythonSnippet(payload, origin);
  const {model, messages, max_tokens, stream, response_format, temperature, top_p} = payload;
  const user = messages.at(-1);
  const parts = Array.isArray(user.content) ? user.content : null;
  const url = parts?.[0].image_url?.url;
  const schema = response_format?.json_schema?.schema;
  let path = '/v1/chat/completions', body = payload;
  const headers = ['Content-Type: application/json'];
  if (format === 'ollama') {
    path = '/api/chat';
    const options = {num_predict:max_tokens, temperature, top_p, seed:payload.seed,
                     min_p:payload.min_p, repeat_penalty:payload.repetition_penalty};
    // b70d also passes OpenAI audio/video parts through its Ollama adapter.
    const converted = url ? [...messages.slice(0, -1),
      {role:'user', content:parts[1].text, images:[url.split(',')[1]]}] : messages;
    body = {model, messages:converted, options, stream};
    if (response_format) body.format = schema ?? 'json';
  } else if (format === 'anthropic') {
    path = '/v1/messages';
    headers.push('anthropic-version: 2023-06-01');
    if (parts && !url) throw Error('Anthropic Messages accepts images only. Choose curl or Python to include audio or video.');
    const system = messages.find(m => m.role === 'system')?.content;
    const content = url ? [
      {type:'image', source:{type:'base64', media_type:url.slice(5, url.indexOf(';')), data:url.split(',')[1]}},
      parts[1],
    ] : user.content;
    body = {model, system, messages:[{role:'user', content}], max_tokens, temperature, top_p, stream};
    if (response_format) body.output_config = {format:{type:'json_schema', schema:schema ?? {type:'object'}}};
  }
  // A quoted heredoc preserves shell metacharacters and keeps large media out of argv.
  return [`curl -sS -N '${origin}${path}'`, ...headers.map(h => `-H '${h}'`),
          "--data-binary @- <<'B70_JSON'"].join(' \\\n  ') + '\n' + JSON.stringify(body, null, 2) + '\nB70_JSON';
}

async function copyText(button, text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (_) {
    // LAN dashboards over plain HTTP may lack the asynchronous Clipboard API.
    const field = element('textarea');
    field.value = text;
    field.style.position = 'fixed';
    field.style.opacity = '0';
    button.parentElement.append(field);
    field.select();
    let copied = false;
    try { copied = document.execCommand('copy'); } catch (_) {}
    field.remove();
    button.focus();
    if (!copied) {
      button.textContent = 'Copy failed';
      return;
    }
  }
  button.textContent = 'Copied';
}

let exportRevision = 0;
async function refreshExport() {
  if (!$('export-dialog').open) return;
  const revision = ++exportRevision;
  const format = $('export-format').value;
  const copy = $('btn-copy-code'), status = $('export-status');
  copy.disabled = true;
  copy.textContent = 'Copy code';
  $('export-code').value = '';
  status.className = 'status-line';
  status.textContent = 'Preparing code…';
  try {
    const payload = chatPayload();
    if (!$('chat-form').checkValidity()) throw Error('Check the highlighted request fields before exporting.');
    if (attachment) await addMedia(payload, attachment);
    if (revision !== exportRevision) return;
    $('export-code').value = exportSnippet(payload, format, location.origin);
    const notes = [];
    if (attachment) notes.push('Includes the attached file as base64.');
    if (format === 'anthropic' && [payload.min_p, payload.repetition_penalty, payload.seed].some(v => v != null)) {
      notes.push('Anthropic omits min P, repetition penalty and seed.');
    }
    if (payload.response_format) notes.push('Requires structured output support on the worker.');
    status.textContent = notes.join(' ') || 'Uses the current b70d address and request settings.';
    copy.disabled = false;
  } catch (e) {
    if (revision !== exportRevision) return;
    status.className = 'status-line error';
    status.textContent = e.message;
  }
}

$('btn-export').addEventListener('click', () => {
  $('export-dialog').showModal();
  refreshExport();
});
$('btn-close-export').addEventListener('click', () => $('export-dialog').close());
$('export-dialog').addEventListener('close', () => {
  ++exportRevision;
  $('export-code').value = '';
});
$('export-format').addEventListener('change', refreshExport);
$('chat-form').addEventListener('input', refreshExport);
$('chat-form').addEventListener('change', refreshExport);
$('btn-copy-code').addEventListener('click', () => copyText($('btn-copy-code'), $('export-code').value));

let currentTurn;

function recordEvent(turn, ev, now) {
  const delta = ev.choices?.[0]?.delta || {};
  const text = (delta.reasoning_content || '') + (delta.content || '');
  if (text) {
    turn.first ??= now;
    turn.last = now;
    turn.chunks++;
    // Reasoning stays visible but isn't part of the JSON document or copied answer.
    turn.answer += delta.content || '';
  }
  const usage = ev.usage || {};
  const timing = ev.timings || ev.metrics || {};
  turn.promptTokens = usage.prompt_tokens ?? timing.prompt_n ?? turn.promptTokens;
  turn.outputTokens = usage.completion_tokens ?? timing.predicted_n ?? turn.outputTokens;
  turn.cache = ev.cache_restored ?? usage.cache_restored ?? timing.cache_restored
    ?? usage.prompt_tokens_details?.cached_tokens ?? turn.cache;
  turn.ttft = ev.ttft_ms ?? timing.ttft_ms ?? usage.ttft_ms ?? turn.ttft;
  turn.tps = ev.decode_tps ?? timing.decode_tps ?? timing.answer_tok_per_s
    ?? timing.predicted_per_second ?? usage.decode_tps ?? turn.tps;
  return text;
}

function metricLabels(turn) {
  const ttft = turn.ttft ?? (turn.first - turn.start);
  const elapsed = turn.last - turn.first;
  // A stream event can carry several tokens. Never report chunk counts as tokens.
  let speed = '— tok/s';
  if (Number.isFinite(turn.tps)) {
    speed = turn.tps.toFixed(1) + ' tok/s';
  } else if (elapsed > 0 && turn.outputTokens > 1) {
    speed = '≈' + (1000 * (turn.outputTokens - 1) / elapsed).toFixed(1) + ' tok/s';
  } else if (elapsed > 0 && turn.outputTokens == null) {
    speed = (1000 * (turn.chunks - 1) / elapsed).toFixed(1) + ' chunks/s';
  }
  const output = turn.outputTokens != null ? turn.outputTokens + ' tokens'
    : turn.chunks ? turn.chunks + (turn.chunks === 1 ? ' chunk' : ' chunks') : '— tokens';
  return {
    'chat-ttft': 'TTFT ' + (Number.isFinite(ttft) ? ttft.toFixed(0) : '—') + ' ms',
    'chat-tps': 'Decode ' + speed,
    'chat-prompt-tokens': 'Prompt ' + (turn.promptTokens ?? '—') + ' tokens',
    'chat-output-tokens': 'Output ' + output,
    'chat-cache': turn.cache == null ? '' : 'Prefix cache restored · ' + turn.cache,
  };
}

function showMetrics(turn) {
  for (const [id, label] of Object.entries(metricLabels(turn))) {
    if ($(id).textContent !== label) $(id).textContent = label;
  }
  $('chat-cache').hidden = turn.cache == null;
}

function showJSONBadge(answer) {
  const badge = $('json-badge');
  try {
    JSON.parse(answer);
    badge.className = 'badge ok';
    badge.textContent = 'Valid JSON';
  } catch (_) {
    badge.className = 'badge bad';
    badge.textContent = 'Invalid JSON';
  }
  badge.hidden = false;
}

// Keep a bounded display history only. No media, request payloads or replayed prompts.
function archiveReply(turn) {
  if (!turn?.complete || !turn.answer) return;
  const entry = element('details');
  entry.append(element('summary', turn.title));
  const bar = element('div', null, 'toolbar');
  const copy = element('button', 'Copy response', 'sm ghost');
  copy.type = 'button';
  copy.addEventListener('click', () => copyText(copy, turn.answer));
  bar.append(copy);
  if (!$('json-badge').hidden) bar.append(element('span', $('json-badge').textContent, $('json-badge').className));
  const metrics = element('div', null, 'metrics');
  if (!turn.transcribing) {
    for (const label of Object.values(metricLabels(turn))) {
      if (label) metrics.append(element('span', label));
    }
  }
  entry.append(bar, metrics, element('div', turn.answer, 'past-answer'));
  const list = $('turn-list');
  list.prepend(entry);
  if (list.childElementCount > 5) list.lastElementChild.remove();
  $('turns').hidden = false;
}

function beginReply(title, transcribing = false) {
  archiveReply(currentTurn);
  currentTurn = {title, transcribing, answer:'', chunks:0};
  $('reply-label').textContent = transcribing ? 'Transcription' : 'Assistant';
  $('chat-out').textContent = '';
  $('json-badge').hidden = true;
  $('json-badge').textContent = '';
  $('btn-copy-response').textContent = 'Copy response';
  $('btn-copy-response').disabled = true;
  $('chat-metrics').hidden = transcribing;
  showMetrics(currentTurn);
  return currentTurn;
}

$('btn-copy-response').addEventListener('click', () => copyText($('btn-copy-response'), currentTurn.answer));
$('btn-clear').addEventListener('click', () => {
  $('turn-list').replaceChildren();
  $('turns').hidden = true;
});

let chatRequest;
function stopChat() {
  if (!chatRequest) return;
  chatRequest.abort();
  chatRequest = undefined;
  setChatBusy(false);
  $('chat-status').textContent = 'Stopped.';
}
$('btn-stop').addEventListener('click', stopChat);
document.addEventListener('keydown', event => {
  if (event.isComposing || event.repeat || $('export-dialog').open) return;
  if (event.key === 'Escape' && chatRequest) {
    event.preventDefault();
    stopChat();
  } else if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)
             && $('chat-form').contains(event.target) && !$('btn-chat').disabled) {
    event.preventDefault();
    $('chat-form').requestSubmit();
  }
});

function setChatBusy(busy) {
  $('mm-attachment').disabled = $('btn-chat').disabled = busy;
  $('btn-stop').hidden = !busy;
}

$('mm-transcribe').addEventListener('click', async () => {
  if (!activeSlot) { $('chat-status').textContent = 'Load a model first.'; return; }
  const form = new FormData();
  form.append('file', attachment.blob, attachment.file.name);
  form.append('model', activeSlot);
  const turn = beginReply(activeSlot + ' · ' + attachment.file.name, true);
  const request = chatRequest = new AbortController();
  setChatBusy(true);
  $('chat-status').textContent = `Transcribing on ${activeSlot}…`;
  try {
    const r = await apiFetch('/v1/audio/transcriptions', {method:'POST', body:form, signal:request.signal});
    if (r.status === 404) throw Error('This worker lacks the transcription endpoint. Try Send Prompt with an audio helper.');
    const data = await r.json();
    if (request.signal.aborted) return;
    if (!r.ok || typeof data.text !== 'string') throw Error(data.error?.message || data.error || 'HTTP ' + r.status);
    turn.complete = true;
    turn.answer = data.text;
    $('btn-copy-response').disabled = !turn.answer;
    $('chat-out').textContent = data.text;
    $('chat-status').textContent = 'Transcription complete.';
  } catch (e) {
    if (!request.signal.aborted) $('chat-status').textContent = `Error: ${e.message}`;
  } finally {
    if (chatRequest === request) {
      chatRequest = undefined;
      setChatBusy(false);
    }
  }
});

async function streamReply(reader, signal, turn) {
  const dec = new TextDecoder();
  const out = $('chat-out');
  let buf = '';
  while (true) {
    const {done, value} = await reader.read();
    if (signal.aborted) return;
    const now = performance.now();
    buf += done ? dec.decode() + '\n' : dec.decode(value, {stream:true});
    const lines = buf.split('\n');
    buf = lines.pop();
    let text = '', error;
    for (const line of lines) {
      if (!line.startsWith('data:')) continue;
      const p = line.slice(5).trim();
      if (!p) continue;
      if (p === '[DONE]') { turn.complete = true; break; }
      const ev = JSON.parse(p);
      if (ev.error) { error = ev.error.message || String(ev.error); break; }
      text += recordEvent(turn, ev, now);
    }
    if (text) {
      const following = out.scrollTop + out.clientHeight >= out.scrollHeight - 12;
      out.append(text);
      if (following) out.scrollTop = out.scrollHeight;
      $('btn-copy-response').disabled = !turn.answer;
    }
    showMetrics(turn);
    if (error) throw Error(error);
    if (done || turn.complete) return;
  }
}

$('chat-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (chatRequest && currentTurn.transcribing) return;
  let payload;
  try { payload = chatPayload(); }
  catch (e) { $('chat-status').textContent = e.message; return; }
  // Only the newest submission may update the transcript or release the controls.
  if (chatRequest) chatRequest.abort();
  const request = chatRequest = new AbortController();
  const {signal} = request;
  const turn = beginReply(payload.model + ' · ' + $('c-prompt').value.slice(0, 80));
  $('chat-status').textContent = `Streaming from ${payload.model}...`;
  setChatBusy(true);
  try {
    if (attachment) {
      await addMedia(payload, attachment);
      if (signal.aborted) return;
    }
    turn.start = performance.now();
    const r = await apiFetch('/v1/chat/completions', {
      method:'POST',
      signal,
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify(payload),
    });
    if (signal.aborted) return;
    if (!r.ok) {
      const message = await r.text();
      if (signal.aborted) return;
      $('chat-out').textContent = message;
      $('chat-status').textContent = `HTTP ${r.status}`;
      return;
    }
    const reader = r.body.getReader();
    try { await streamReply(reader, signal, turn); }
    finally { reader.cancel().catch(() => {}); }
    if (signal.aborted) return;
    const dt = (performance.now() - turn.start) / 1000;
    $('chat-status').textContent = turn.complete
      ? `Done: ${turn.chunks} chunks in ${dt.toFixed(2)}s`
      : 'Incomplete: connection closed before the response finished.';
    if (turn.complete && payload.response_format) showJSONBadge(turn.answer);
  } catch (e) {
    if (!signal.aborted) $('chat-status').textContent = `Error: ${e.message}`;
  } finally {
    if (chatRequest === request) {
      chatRequest = undefined;
      setChatBusy(false);
    }
  }
});

function stopStatsTransport() {
  if (statsStream && typeof statsStream.close === 'function') statsStream.close();
  statsStream = undefined;
  if (pollTimer != null && typeof clearTimeout === 'function') clearTimeout(pollTimer);
  pollTimer = undefined;
}

function markAuthRequired(message) {
  stopStatsTransport();
  $('hdr-meta').textContent = message;
  if (healthRequest) healthRequest.abort();
  healthRequest = undefined;
  healthKey = null;
}

async function pollStats() {
  pollTimer = undefined;
  if (!apiToken) return;
  try {
    const r = await apiFetch('/admin/stats', {cache:'no-store'});
    if (r && r.status === 401) {
      markAuthRequired('Invalid API key — check Bearer token above.');
      return;
    }
    if (r && r.ok) render(await r.json());
  } catch (_) {
    $('hdr-meta').textContent = 'Reconnecting to /admin/stats...';
  }
  if (apiToken && typeof setTimeout === 'function') {
    pollTimer = setTimeout(pollStats, 1500);
  }
}

function connectStats() {
  stopStatsTransport();
  if (apiToken) {
    pollStats();
    return;
  }
  statsStream = new EventSource('/admin/stats?stream=1');
  statsStream.onmessage = e => { try { render(JSON.parse(e.data)); } catch (_) {} };
  statsStream.onerror = () => {
    const cur = statsStream;
    $('hdr-meta').textContent = 'Reconnecting to /admin/stats...';
    if (healthRequest) healthRequest.abort();
    healthRequest = undefined;
    healthKey = null;
    showEngineHealth(null, 'Waiting for the daemon to reconnect.');
    apiFetch('/admin/stats', {cache:'no-store'}).then(r => {
      if (statsStream === cur && r && r.status === 401) {
        markAuthRequired('API key required — enter Bearer token above.');
      }
    }).catch(() => {});
  };
}

function applyApiToken() {
  apiToken = $('api-token').value.trim();
  loadCatalog();
  connectStats();
}

$('btn-auth-apply').addEventListener('click', applyApiToken);
$('api-token').addEventListener('keydown', event => {
  if (event.key === 'Enter') {
    event.preventDefault();
    applyApiToken();
  }
});

loadCatalog();
connectStats();
</script>
</body>
</html>
"""
