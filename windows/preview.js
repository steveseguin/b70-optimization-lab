// Screenshots are local. With scripting disabled the image and library link still work.
(() => {
  const byId = id => document.getElementById(id);
  const switcher = byId('switcher');
  const chat = byId('screen').alt;
  switcher.hidden = false;
  switcher.addEventListener('click', event => {
    const view = event.target.dataset.view;
    if (!view) return;
    for (const button of switcher.children) {
      button.setAttribute('aria-pressed', String(button.dataset.view === view));
    }
    const file = view + '.png';
    byId('screen').src = file;
    byId('screen').alt = view === 'chat' ? chat : 'Model library with Intel GPU details and local GGUF files';
    byId('enlarge').href = byId('full').href = file;
    byId('enlarge').setAttribute('aria-label', 'Open the ' + event.target.textContent + ' screenshot at full size');
  });

  // A preview isn't returned by GitHub's /latest endpoint. Enable only the tested
  // tag and assets. Never use a private draft URL or an arbitrary URL from JSON.
  const repo = 'steveseguin/arcane-desktop';
  const tag = 'v0.2.0-preview.1';
  const release = 'https://github.com/' + repo + '/releases/';
  const files = {
    engine: 'Arcane-Setup-x64-xe-lpg-0.1.0.exe',
    desktop: 'ArcaneDesktop-Setup-x64-0.2.0.exe',
    portable: 'ArcaneDesktop.exe',
    checksums: 'SHA256SUMS.txt'
  };

  function pending() {
    byId('release-status').textContent = 'The 0.2.0 preview installers are not public yet.';
    byId('release-note').textContent = 'To try it now, follow the engine and Desktop build guides below.';
    byId('release-link').href = 'https://github.com/' + repo + '#build';
    byId('release-link').textContent = 'Build Desktop ↗';
  }

  async function checkRelease() {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 5500);
    try {
      const result = await fetch('https://api.github.com/repos/' + repo + '/releases/tags/' + tag, {
        credentials: 'omit', referrerPolicy: 'no-referrer', signal: controller.signal
      });
      if (result.status === 404) return pending();
      if (!result.ok) return;
      const data = await result.json();
      if (data.draft !== false || data.tag_name !== tag || !Array.isArray(data.assets)) return pending();
      const complete = Object.values(files).every(name => data.assets.some(asset =>
        asset.name === name && asset.state === 'uploaded' && asset.size > 0));
      if (!complete) return;
      for (const [id, name] of Object.entries(files)) {
        byId(id).href = release + 'download/' + tag + '/' + name;
        byId(id).hidden = false;
      }
      byId('files').hidden = false;
      byId('primary-action').textContent = 'Download for Windows ↓';
      byId('release-status').textContent = 'Windows x64 · Desktop 0.2.0 and Xe-LPG engine 0.1.0';
      byId('release-note').textContent = 'These preview files are unsigned. Check their SHA-256 values before installing.';
      byId('release-link').href = release + 'tag/' + tag;
      byId('release-link').textContent = 'Release notes ↗';
    } catch {
      // Offline, rate-limited and blocked requests leave the normal releases link in place.
    } finally {
      clearTimeout(timeout);
    }
  }

  if (window.fetch && window.AbortController) checkRelease();
})();
