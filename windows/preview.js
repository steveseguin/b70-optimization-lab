// Screenshots are local. With scripting disabled the image and library link still work.
(() => {
  const byId = id => document.getElementById(id);
  const switcher = byId('switcher');
  const descriptions = {
    gallery: byId('screen').alt,
    chat: 'A Qwen3 reply with reasoning folded in Arcane Desktop',
    studio: 'Local browser speech demo with voice selection, streamed audio and WAV download',
    library: 'Model library with Intel GPU details and local GGUF files'
  };
  switcher.hidden = false;
  switcher.addEventListener('click', event => {
    const view = event.target.dataset.view;
    if (!view) return;
    for (const button of switcher.children) {
      button.setAttribute('aria-pressed', String(button.dataset.view === view));
    }
    const file = view + '.png';
    byId('screen').src = file;
    byId('screen').alt = descriptions[view];
    byId('enlarge').href = byId('full').href = file;
    byId('enlarge').setAttribute('aria-label', 'Open the ' + event.target.textContent + ' screenshot at full size');
  });
})();
