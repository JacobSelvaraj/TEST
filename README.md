## Market Observability Dashboard

Python/Streamlit application delivering a real-time, multi-asset observability surface that fuses index technicals, volatility regimes, macro factors, options flow, crypto momentum, social sentiment, and correlation stress tests.

### Features
- Live Polygon.io aggregates for `SPX`, `QQQ`, `DJI`, `VIX` plus 50/200 day redline overlays and Golden/Death cross detection.
- Macro panel with FRED `DGS10` (10Y yield) and `M2SL` (money supply) YoY visualisations.
- Unusual SPX options flow detector (10x volume / $50M notional) with stacked call/put volume and rolling put/call ratio.
- BTC/USD analytics via CoinGecko including 14-day RSI, ROC, and alerting on RSI extremes.
- X/Twitter semantic sentiment ingest (pluggable endpoint) with live gauge, 7-day trend, keyword cloud, and curated posts feed.
- Rolling 30-day correlation engine across indices, vol, macro, options, crypto, and sentiment with click-through drill-down and Δ-correlation alerts.
- Alert ticker with Slack/email hooks for Golden Cross, VIX spike/crush, sentiment extremes, yield shocks, and unusual options prints.
- SQLite-backed caching (10 minute TTL) and deterministic mock-mode fallback for offline demos.
- Export utilities for PNG/PDF charts and CSV datasets; status bar summarises freshness and API health.

### Requirements
- Python 3.10+
- System packages for `kaleido` (Plotly static exports) and `wordcloud` (Pillow/Freetype). On Debian/Ubuntu:
  ```bash
  sudo apt-get update && sudo apt-get install -y build-essential libfreetype6-dev
  ```

### Installation
```bash
git clone <repo-url>
cd <repo-dir>
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Configuration
Create a `.env` file at the project root or supply credentials via the Streamlit sidebar overrides:
```bash
POLYGON_API_KEY=pk_your_polygon_key
FRED_API_KEY=your_fred_key
X_SEMANTIC_URL=https://your-semantic-search-endpoint
X_SEMANTIC_TOKEN=your_secret_token
SLACK_WEBHOOK_URL=https://hooks.slack.com/services/...
ALERT_EMAIL=alerts@example.com   # placeholder; email sending currently logged
```

### Running Locally
```bash
streamlit run app.py
```

Sidebar controls support custom date ranges (default 90 days), refresh cadence, API overrides, alert toggles, and mock data mode. Auto-refresh defaults to 10 minutes and uses cached API responses when within TTL to respect rate limits.

### Deployment
- **Streamlit Community Cloud:** push the repo, set the app entry point to `app.py`, and configure environment variables under “Secrets”.
- **Docker (optional):**
  ```bash
  docker build -t market-observability .
  docker run -p 8501:8501 --env-file .env market-observability
  ```
  Example `Dockerfile`:
  ```Dockerfile
  FROM python:3.11-slim
  WORKDIR /app
  COPY requirements.txt .
  RUN pip install --no-cache-dir -r requirements.txt
  COPY . .
  CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
  ```

### Extensibility Notes
- Extend `fetch_data()` with additional data providers by adding new fetch helpers and merging into the returned dictionary; ensure new series are merged into `build_correlation_matrix`.
- Adjust signal thresholds in `detect_signals()` and `find_unusual_options()` to tailor alert sensitivity.
- Implement SMTP or transactional email delivery inside `send_alerts()` for production email routing; Slack alerts already use Incoming Webhooks.
- To attach alternative social sentiment pipelines, implement `x_semantic_search()` against your provider and map the response schema to `analyze_x_sentiment()`.

### Testing & Observability
- Mock mode (`Sidebar → Use mock data`) enables deterministic testing without hitting external APIs.
- Review the status bar for refresh time, data age, and API credential presence.
- Logs and API failure warnings render inline; consider wrapping the app in a process supervisor for production deployments.
