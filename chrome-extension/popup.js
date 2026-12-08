const DEFAULTS = {
  apiKey: '',
  backendUrl: 'http://localhost:5000',
  maxComments: 100,
};

const states = ['notYoutube', 'notConfigured', 'idle', 'loading', 'error', 'results'];
function showState(name) {
  states.forEach((s) => document.getElementById(s).classList.toggle('hidden', s !== name));
}

function setLoadingText(text) {
  document.getElementById('loadingText').textContent = text;
}

function extractVideoId(url) {
  try {
    const u = new URL(url);
    if (u.hostname === 'youtu.be') return u.pathname.slice(1);
    if (u.hostname.endsWith('youtube.com')) {
      if (u.pathname === '/watch') return u.searchParams.get('v');
      if (u.pathname.startsWith('/shorts/')) return u.pathname.split('/')[2];
    }
  } catch (e) { /* ignore */ }
  return null;
}

async function getActiveTab() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab;
}

async function getSettings() {
  return new Promise((resolve) => chrome.storage.sync.get(DEFAULTS, resolve));
}

async function fetchComments(videoId, apiKey, maxComments) {
  const comments = [];
  let pageToken = '';
  while (comments.length < maxComments) {
    const url = new URL('https://www.googleapis.com/youtube/v3/commentThreads');
    url.searchParams.set('part', 'snippet');
    url.searchParams.set('videoId', videoId);
    url.searchParams.set('maxResults', '100');
    url.searchParams.set('order', 'relevance');
    url.searchParams.set('key', apiKey);
    if (pageToken) url.searchParams.set('pageToken', pageToken);

    const res = await fetch(url.toString());
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.error?.message || `YouTube API error (${res.status})`);
    }
    const data = await res.json();
    for (const item of data.items || []) {
      const top = item.snippet.topLevelComment.snippet;
      comments.push({ text: top.textOriginal, timestamp: top.publishedAt });
      if (comments.length >= maxComments) break;
    }
    pageToken = data.nextPageToken;
    if (!pageToken) break;
  }
  return comments;
}

async function postJson(backendUrl, path, body) {
  const res = await fetch(`${backendUrl}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const errBody = await res.json().catch(() => ({}));
    throw new Error(errBody.error || `Backend error (${res.status}) on ${path}`);
  }
  return res.json();
}

async function postForImage(backendUrl, path, body) {
  const res = await fetch(`${backendUrl}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const errBody = await res.json().catch(() => ({}));
    throw new Error(errBody.error || `Backend error (${res.status}) on ${path}`);
  }
  const blob = await res.blob();
  return URL.createObjectURL(blob);
}

function renderResults(predictions) {
  const counts = { '1': 0, '0': 0, '-1': 0 };
  predictions.forEach((p) => { counts[p.sentiment] = (counts[p.sentiment] || 0) + 1; });
  const total = predictions.length || 1;

  document.getElementById('totalComments').textContent = predictions.length;
  document.getElementById('pctPositive').textContent = `${Math.round((counts['1'] / total) * 100)}%`;
  document.getElementById('pctNeutral').textContent = `${Math.round((counts['0'] / total) * 100)}%`;
  document.getElementById('pctNegative').textContent = `${Math.round((counts['-1'] / total) * 100)}%`;

  const list = document.getElementById('commentList');
  list.innerHTML = '';
  predictions.slice(0, 30).forEach((p) => {
    const li = document.createElement('li');
    li.className = `sentiment-${p.sentiment}`;
    const label = { '1': 'Positive', '0': 'Neutral', '-1': 'Negative' }[p.sentiment] || p.sentiment;
    li.innerHTML = `<strong>${label}</strong> &mdash; ${escapeHtml(p.comment).slice(0, 180)}`;
    list.appendChild(li);
  });

  return counts;
}

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

function setupTabs() {
  document.querySelectorAll('.tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab').forEach((b) => b.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add('active');
    });
  });
}

async function analyze() {
  showState('loading');
  try {
    const tab = await getActiveTab();
    const videoId = extractVideoId(tab.url);
    const settings = await getSettings();

    setLoadingText('Fetching comments…');
    const comments = await fetchComments(videoId, settings.apiKey, settings.maxComments);
    if (comments.length === 0) {
      throw new Error('No comments found for this video.');
    }

    setLoadingText('Analyzing sentiment…');
    const predictions = await postJson(settings.backendUrl, '/predict_with_timestamps', { comments });

    setLoadingText('Building visuals…');
    const counts = renderResults(predictions);

    const [chartUrl, wordcloudUrl, trendUrl] = await Promise.all([
      postForImage(settings.backendUrl, '/generate_chart', { sentiment_counts: counts }),
      postForImage(settings.backendUrl, '/generate_wordcloud', { comments: comments.map((c) => c.text) }),
      postForImage(settings.backendUrl, '/generate_trend_graph', {
        sentiment_data: predictions.map((p) => ({ timestamp: p.timestamp, sentiment: p.sentiment })),
      }),
    ]);

    document.getElementById('chartImg').src = chartUrl;
    document.getElementById('wordcloudImg').src = wordcloudUrl;
    document.getElementById('trendImg').src = trendUrl;

    showState('results');
  } catch (err) {
    document.getElementById('errorText').textContent = err.message || String(err);
    showState('error');
  }
}

async function init() {
  setupTabs();

  document.getElementById('settingsBtn').addEventListener('click', () => chrome.runtime.openOptionsPage());
  document.getElementById('openSettingsBtn').addEventListener('click', () => chrome.runtime.openOptionsPage());
  document.getElementById('analyzeBtn').addEventListener('click', analyze);
  document.getElementById('reanalyzeBtn').addEventListener('click', analyze);
  document.getElementById('retryBtn').addEventListener('click', analyze);

  const tab = await getActiveTab();
  const videoId = tab && tab.url ? extractVideoId(tab.url) : null;

  if (!videoId) {
    showState('notYoutube');
    return;
  }

  const settings = await getSettings();
  if (!settings.apiKey || !settings.backendUrl) {
    showState('notConfigured');
    return;
  }

  document.getElementById('videoTitle').textContent = tab.title || '';
  showState('idle');
}

document.addEventListener('DOMContentLoaded', init);
