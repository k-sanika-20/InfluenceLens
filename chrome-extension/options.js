const DEFAULTS = {
  apiKey: '',
  backendUrl: 'http://localhost:5000',
  maxComments: 100,
};

function load() {
  chrome.storage.sync.get(DEFAULTS, (settings) => {
    document.getElementById('apiKey').value = settings.apiKey;
    document.getElementById('backendUrl').value = settings.backendUrl;
    document.getElementById('maxComments').value = settings.maxComments;
  });
}

function save() {
  const settings = {
    apiKey: document.getElementById('apiKey').value.trim(),
    backendUrl: document.getElementById('backendUrl').value.trim().replace(/\/$/, ''),
    maxComments: parseInt(document.getElementById('maxComments').value, 10) || DEFAULTS.maxComments,
  };
  chrome.storage.sync.set(settings, () => {
    const status = document.getElementById('status');
    status.textContent = 'Saved.';
    setTimeout(() => { status.textContent = ''; }, 1500);
  });
}

document.addEventListener('DOMContentLoaded', load);
document.getElementById('save').addEventListener('click', save);
