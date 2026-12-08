# InfluenceLens Chrome Extension

Analyzes sentiment across a YouTube video's comments using the InfluenceLens
Flask API ([../flask_app](../flask_app)), and shows a sentiment breakdown
chart, a word cloud, a sentiment-over-time trend graph, and the top comments
labeled by sentiment.

## Load it (unpacked, for development)

1. Go to `chrome://extensions`.
2. Turn on **Developer mode** (top right).
3. Click **Load unpacked** and select this `chrome-extension/` folder.

## Configure it

Click the extension icon, then the gear icon (or right-click the icon →
**Options**):

1. **YouTube Data API Key** — create one for free:
   - Go to the [Google Cloud Console](https://console.cloud.google.com/apis/credentials).
   - Create a project (or use an existing one).
   - Enable the **YouTube Data API v3** (APIs & Services → Library).
   - Create an API key (APIs & Services → Credentials → Create Credentials → API key).
   - Paste it into the extension's settings. It's stored only in your browser
     (`chrome.storage.sync`) — never sent anywhere but Google's API and your
     own backend.
2. **Backend API URL** — where the Flask API is running:
   - Local dev: `http://localhost:5000`
   - Once deployed (see [../DEPLOYMENT.md](../DEPLOYMENT.md)): your public URL.
   - If you change this to a non-localhost URL, also add it to
     `host_permissions` in [manifest.json](manifest.json) and reload the
     extension.

## Use it

Open any YouTube video, click the extension icon, and hit **Analyze
Comments**. It fetches up to your configured comment limit via the YouTube
Data API, sends them to the backend for sentiment prediction, and renders
the results.

## Notes

- The YouTube Data API has a free daily quota; fetching more comments per
  video uses more quota.
- This calls the public YouTube Data API directly from the browser — your
  API key is visible to anyone who inspects the extension's network
  requests from their own browser (normal for a client-side API key with
  usage restricted to that API).
