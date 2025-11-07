"""
Streamlit application for a real-time Market Observability Dashboard.

This app ingests multi-asset market data, macro indicators, options activity,
crypto metrics, and social sentiment to deliver actionable intelligence with
live alerts, interactive visualisations, and a rolling correlation engine.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import textwrap
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv
from plotly.subplots import make_subplots
from streamlit_plotly_events import plotly_events
from streamlit_autorefresh import st_autorefresh
from wordcloud import STOPWORDS, WordCloud


# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

load_dotenv()

CACHE_DB_PATH = Path("cache.db")
CACHE_TTL_SECONDS = 600  # 10 minutes
POLYGON_API_KEY = os.getenv("POLYGON_API_KEY")
FRED_API_KEY = os.getenv("FRED_API_KEY")
X_SEMANTIC_URL = os.getenv("X_SEMANTIC_URL")
X_SEMANTIC_TOKEN = os.getenv("X_SEMANTIC_TOKEN")
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL")
ALERT_EMAIL = os.getenv("ALERT_EMAIL")


st.set_page_config(
    page_title="Market Observability Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------------------------
# Utility classes & helpers
# ------------------------------------------------------------------------------


class CacheManager:
    """Simple SQLite-backed cache with TTL."""

    def __init__(self, db_path: Path, ttl_seconds: int) -> None:
        self.db_path = db_path
        self.ttl_seconds = ttl_seconds
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache (
                    cache_key TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT payload, created_at FROM cache WHERE cache_key = ?", (key,)
            )
            row = cursor.fetchone()
            if not row:
                return None
            payload, created_at = row
            if time.time() - created_at > self.ttl_seconds:
                conn.execute("DELETE FROM cache WHERE cache_key = ?", (key,))
                conn.commit()
                return None
            return json.loads(payload)

    def set(self, key: str, payload: Dict[str, Any]) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO cache (cache_key, payload, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload = excluded.payload,
                    created_at = excluded.created_at
                """,
                (key, json.dumps(payload), time.time()),
            )
            conn.commit()


cache_manager = CacheManager(CACHE_DB_PATH, CACHE_TTL_SECONDS)


def cache_key(endpoint: str, params: Dict[str, Any]) -> str:
    digest_source = endpoint + json.dumps(params, sort_keys=True)
    return hashlib.sha256(digest_source.encode("utf-8")).hexdigest()


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def load_mock_data(start: datetime, end: datetime) -> Dict[str, Any]:
    """Generate deterministic mock data covering the supplied window."""
    rng = pd.date_range(start, end, freq="B")
    np.random.seed(42)

    def random_walk(base: float) -> pd.Series:
        steps = np.random.normal(0, 1, len(rng))
        return pd.Series(base + np.cumsum(steps), index=rng)

    indices = {}
    for ticker, base in {"SPX": 4400, "QQQ": 360, "DJI": 34500, "VIX": 18}.items():
        close = random_walk(base)
        high = close + np.random.uniform(0.5, 2.0, len(close))
        low = close - np.random.uniform(0.5, 2.0, len(close))
        open_ = close.shift(1).fillna(close.iloc[0])
        volume = np.random.randint(5_000_000, 50_000_000, len(close))
        df = pd.DataFrame(
            {
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
            },
            index=rng,
        )
        indices[ticker] = df

    macro = {
        "10Y_Yield": random_walk(4.0).clip(lower=0),
        "M2": random_walk(21_000),
    }

    options_df = pd.DataFrame(
        {
            "call_volume": np.random.randint(100_000, 400_000, len(rng)),
            "put_volume": np.random.randint(80_000, 300_000, len(rng)),
        },
        index=rng,
    )
    options_df["notional"] = (options_df["call_volume"] + options_df["put_volume"]) * 100
    options_df["put_call_ratio"] = (
        options_df["put_volume"] / options_df["call_volume"]
    ).replace([np.inf, -np.inf], np.nan)

    btc_price = random_walk(40_000).abs()
    btc_df = pd.DataFrame(
        {
            "price": btc_price,
        },
        index=rng,
    )

    posts = [
        {
            "id": f"mock-{i}",
            "created_at": (end - timedelta(hours=i * 3)).isoformat(),
            "text": f"Mock sentiment post {i} about markets and volatility.",
            "sentiment": np.random.uniform(20, 80),
            "author": f"user_{i}",
        }
        for i in range(1, 21)
    ]

    return {
        "indices": indices,
        "macro": macro,
        "options": options_df,
        "crypto": btc_df,
        "x_posts": posts,
        "fetched_at": datetime.utcnow(),
    }


# ------------------------------------------------------------------------------
# Data Fetching Functions
# ------------------------------------------------------------------------------


def request_with_cache(
    endpoint: str, params: Dict[str, Any], headers: Optional[Dict[str, str]] = None
) -> Optional[Dict[str, Any]]:
    key = cache_key(endpoint, params)
    cached = cache_manager.get(key)
    if cached:
        return cached

    try:
        response = requests.get(endpoint, params=params, headers=headers, timeout=15)
        response.raise_for_status()
        payload = response.json()
        cache_manager.set(key, payload)
        return payload
    except requests.RequestException as exc:
        st.warning(f"API request failed for {endpoint}: {exc}")
        return None


def fetch_polygon_aggregates(
    ticker: str, start: datetime, end: datetime
) -> Optional[pd.DataFrame]:
    if not POLYGON_API_KEY:
        return None
    endpoint = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/day/{start:%Y-%m-%d}/{end:%Y-%m-%d}"
    params = {"adjusted": "true", "sort": "asc", "limit": 50000, "apiKey": POLYGON_API_KEY}
    payload = request_with_cache(endpoint, params)
    if not payload or not payload.get("results"):
        return None

    df = pd.DataFrame(payload["results"])
    df["t"] = df["t"].apply(lambda ts: datetime.utcfromtimestamp(ts / 1000).date())
    df = df.rename(
        columns={
            "o": "open",
            "h": "high",
            "l": "low",
            "c": "close",
            "v": "volume",
        }
    )
    df = df.set_index(pd.to_datetime(df["t"]))
    df = df[["open", "high", "low", "close", "volume"]]
    df.index.name = "date"
    return df.sort_index()


def fetch_polygon_options_flow(
    underlying: str, start: datetime, end: datetime
) -> Optional[pd.DataFrame]:
    if not POLYGON_API_KEY:
        return None

    endpoint = "https://api.polygon.io/v3/reference/options/summaries"
    params = {
        "underlying_ticker": underlying,
        "limit": 1000,
        "order": "asc",
        "sort": "day",
        "apiKey": POLYGON_API_KEY,
        "from": start.strftime("%Y-%m-%d"),
        "to": end.strftime("%Y-%m-%d"),
    }
    payload = request_with_cache(endpoint, params)
    if not payload or not payload.get("results"):
        return None

    records = []
    for item in payload["results"]:
        day = item.get("day")
        call_vol = item.get("call_volume", 0)
        put_vol = item.get("put_volume", 0)
        notional = item.get("total_notional", 0)
        records.append(
            {
                "date": pd.to_datetime(day),
                "call_volume": call_vol,
                "put_volume": put_vol,
                "notional": notional,
                "put_call_ratio": safe_float(put_vol) / safe_float(call_vol)
                if call_vol
                else np.nan,
            }
        )
    df = pd.DataFrame(records).set_index("date").sort_index()
    return df


def fetch_fred_series(series_id: str, start: datetime, end: datetime) -> Optional[pd.Series]:
    if not FRED_API_KEY:
        return None
    endpoint = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "observation_start": start.strftime("%Y-%m-%d"),
        "observation_end": end.strftime("%Y-%m-%d"),
    }
    payload = request_with_cache(endpoint, params)
    if not payload or not payload.get("observations"):
        return None
    data = {}
    for obs in payload["observations"]:
        value = safe_float(obs.get("value"))
        date = pd.to_datetime(obs.get("date"))
        data[date] = value
    series = pd.Series(data).sort_index()
    return series


def fetch_coingecko_btc(days: int = 120) -> Optional[pd.DataFrame]:
    endpoint = "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"
    params = {"vs_currency": "usd", "days": days, "interval": "daily"}
    payload = request_with_cache(endpoint, params)
    if not payload or "prices" not in payload:
        return None
    prices = payload["prices"]
    df = pd.DataFrame(prices, columns=["timestamp", "price"])
    df["date"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df.set_index("date")[["price"]]
    return df


def x_semantic_search(query: str, limit: int, from_date: str) -> List[Dict[str, Any]]:
    """
    Attempt to fetch semantic search results from X (Twitter).
    Falls back to mock data if credentials are unavailable or request fails.
    """
    if not X_SEMANTIC_URL or not X_SEMANTIC_TOKEN:
        return []
    try:
        response = requests.post(
            X_SEMANTIC_URL,
            headers={
                "Authorization": f"Bearer {X_SEMANTIC_TOKEN}",
                "Content-Type": "application/json",
            },
            json={
                "query": query,
                "limit": limit,
                "from_date": from_date,
            },
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("results", [])
    except requests.RequestException as exc:
        st.warning(f"X semantic search failed: {exc}")
        return []


# ------------------------------------------------------------------------------
# Feature calculations
# ------------------------------------------------------------------------------


def calculate_mas(series: pd.Series, windows: Iterable[int]) -> pd.DataFrame:
    ma_df = pd.DataFrame(index=series.index)
    for window in windows:
        ma_df[f"SMA_{window}"] = series.rolling(window=window, min_periods=window // 2).mean()
    return ma_df


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    down = -delta.clip(upper=0).ewm(alpha=1 / period, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def detect_cross_signal(sma_short: pd.Series, sma_long: pd.Series) -> Optional[str]:
    if len(sma_short.dropna()) < 2 or len(sma_long.dropna()) < 2:
        return None
    current = sma_short.iloc[-1] - sma_long.iloc[-1]
    prev = sma_short.iloc[-2] - sma_long.iloc[-2]
    if current > 0 and prev <= 0:
        return "golden"
    if current < 0 and prev >= 0:
        return "death"
    return None


def detect_signals(data: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    alerts: List[str] = []
    diagnostics: Dict[str, Any] = {}

    indices: Dict[str, pd.DataFrame] = data["indices"]
    vix_df = indices.get("VIX")

    for ticker in ["SPX", "QQQ", "DJI"]:
        price_df = indices.get(ticker)
        if price_df is None or len(price_df) < 200:
            continue
        mas = calculate_mas(price_df["close"], [50, 200])
        signal = detect_cross_signal(mas["SMA_50"], mas["SMA_200"])
        diagnostics[f"{ticker}_mas"] = mas
        if signal == "golden":
            alerts.append(f"{ticker}: Golden Cross (50d > 200d)")
        elif signal == "death":
            alerts.append(f"{ticker}: Death Cross (50d < 200d)")

    if vix_df is not None and len(vix_df) >= 50:
        vix_mas = calculate_mas(vix_df["close"], [20, 50, 30])
        diagnostics["VIX_mas"] = vix_mas
        signal = detect_cross_signal(vix_mas["SMA_20"], vix_mas["SMA_50"])
        if signal == "golden":
            alerts.append("VIX: Golden Cross (20d > 50d)")
        elif signal == "death":
            alerts.append("VIX: Death Cross (20d < 50d)")

        latest_vix = vix_df["close"].iloc[-1]
        mean_30 = vix_df["close"].rolling(30).mean().iloc[-1]
        std_30 = vix_df["close"].rolling(30).std().iloc[-1]
        if latest_vix > 30 and std_30 and latest_vix > mean_30 + 2 * std_30:
            alerts.append(f"VIX Spike: {latest_vix:.1f}")
        if len(vix_df) >= 2:
            prev = vix_df["close"].iloc[-2]
            if prev and (prev - latest_vix) / prev >= 0.2:
                alerts.append("VIX Crush: >20% daily drop")

    options_df: pd.DataFrame = data.get("options")
    if options_df is not None and len(options_df) >= 7:
        alerts.extend(find_unusual_options(options_df)["alerts"])

    yield_series: pd.Series = data.get("macro", {}).get("10Y_Yield")
    if yield_series is not None and len(yield_series.dropna()) >= 21:
        ma21 = yield_series.rolling(21).mean().iloc[-1]
        latest = yield_series.iloc[-1]
        if ma21 and abs((latest - ma21) / ma21) >= 0.05:
            alerts.append(f"Yield Shock: 10Y @ {latest:.2f} (vs 21d {ma21:.2f})")

    crypto_df = data.get("crypto")
    if crypto_df is not None and len(crypto_df) >= 15:
        rsi = compute_rsi(crypto_df["price"], period=14)
        diagnostics["BTC_RSI"] = rsi
        latest_rsi = rsi.iloc[-1]
        if latest_rsi >= 75:
            alerts.append(f"BTC RSI Extreme: {latest_rsi:.1f} (overbought)")
        elif latest_rsi <= 25:
            alerts.append(f"BTC RSI Extreme: {latest_rsi:.1f} (oversold)")

    sentiment_summary = analyze_x_sentiment(data.get("x_posts", []))
    diagnostics["sentiment"] = sentiment_summary
    if sentiment_summary["gauge"] >= 75:
        alerts.append("X Sentiment Extreme: Bullish > 75")
    elif sentiment_summary["gauge"] <= 25:
        alerts.append("X Sentiment Extreme: Bearish < 25")

    return alerts, diagnostics


def analyze_x_sentiment(posts: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not posts:
        fallback_wc = WordCloud(width=600, height=300, background_color="white").generate(
            "markets sentiment neutral observation volatility liquidity risk hedging"
        )
        return {
            "gauge": 50,
            "trend": pd.Series(dtype=float),
            "word_cloud": fallback_wc,
            "top_keywords": [],
            "top_posts": [],
        }

    df = pd.DataFrame(posts)
    if "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"])
    else:
        df["created_at"] = pd.Timestamp.utcnow()

    df["sentiment"] = df.get("sentiment", pd.Series([50] * len(df)))
    df["tokens"] = (
        df["text"]
        .astype(str)
        .str.lower()
        .str.replace(r"http\S+", "", regex=True)
        .str.replace(r"[^a-z0-9\s]", "", regex=True)
    )
    words = " ".join(df["tokens"])
    stopwords = set(STOPWORDS)
    wc = WordCloud(width=600, height=300, background_color="white", stopwords=stopwords)
    if words.strip():
        wc.generate(words)
    else:
        wc.generate("markets volatility sentiment risk hedging bullish bearish options fear greed")

    df["day"] = df["created_at"].dt.date
    trend = df.groupby("day")["sentiment"].mean()
    bullish = (df["sentiment"] > 60).sum()
    bearish = (df["sentiment"] < 40).sum()
    neutral = len(df) - bullish - bearish
    gauge = ((bullish - bearish) / max(len(df), 1) * 50) + 50
    tokens = [token for token in words.split() if token and len(token) > 2]
    if tokens:
        keywords = (
            pd.Series(tokens)
            .value_counts()
            .drop(labels=list(stopwords), errors="ignore")
            .head(20)
            .index.tolist()
        )
    else:
        keywords = []
    top_posts = (
        df.sort_values("sentiment", ascending=False)
        .head(5)[["author", "text", "sentiment", "created_at"]]
        .to_dict(orient="records")
    )

    return {
        "gauge": float(np.clip(gauge, 0, 100)),
        "trend": trend,
        "word_cloud": wc,
        "top_keywords": keywords,
        "top_posts": top_posts,
        "distribution": {"bullish": bullish, "bearish": bearish, "neutral": neutral},
    }


def find_unusual_options(options_df: pd.DataFrame) -> Dict[str, Any]:
    df = options_df.copy()
    df["call_avg_7"] = df["call_volume"].rolling(7).mean()
    df["put_avg_7"] = df["put_volume"].rolling(7).mean()
    df["volume_ratio"] = df["call_volume"] / df["call_avg_7"]
    df["notional_flag"] = df["notional"] > 50_000_000
    alerts = []
    latest = df.iloc[-1]
    call_ratio = latest["volume_ratio"]
    if pd.notna(call_ratio) and call_ratio > 10:
        alerts.append("Unusual Options: Call volume > 10x 7d avg")
    put_avg = latest["put_avg_7"] if pd.notna(latest["put_avg_7"]) and latest["put_avg_7"] > 0 else 1
    if latest["put_volume"] / put_avg > 10:
        alerts.append("Unusual Options: Put volume > 10x 7d avg")
    if latest["notional_flag"]:
        alerts.append("Unusual Options: Notional > $50M")

    top_days = df.sort_values("notional", ascending=False).head(5)
    return {"alerts": alerts, "top": top_days}


def build_correlation_matrix(
    data: Dict[str, Any], sentiment_summary: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    indices: Dict[str, pd.DataFrame] = data["indices"]
    options_df: pd.DataFrame = data["options"]
    macro = data["macro"]
    btc_df: pd.DataFrame = data["crypto"]
    sentiment_summary = sentiment_summary or analyze_x_sentiment(data.get("x_posts", []))

    price_series: List[pd.Series] = []
    for ticker in ["SPX", "QQQ", "DJI", "VIX"]:
        df = indices.get(ticker)
        if df is not None and not df.empty:
            price_series.append(df["close"].rename(ticker))
    combined = pd.concat(price_series, axis=1) if price_series else pd.DataFrame()

    if macro.get("10Y_Yield") is not None:
        ten_year = macro["10Y_Yield"].rename("10Y_Yield")
        combined = ten_year.to_frame() if combined.empty else combined.join(ten_year, how="outer")

    if macro.get("M2") is not None:
        m2 = macro["M2"].rename("M2")
        m2 = m2.resample("B").ffill()
        m2_yoy = (m2.pct_change(252) * 100).rename("M2_YoY")
        combined = m2_yoy.to_frame() if combined.empty else combined.join(m2_yoy, how="outer")

    if options_df is not None and not options_df.empty:
        options_aligned = options_df[["call_volume", "put_volume"]].rename(
            columns={"call_volume": "SPX_Call_Vol", "put_volume": "SPX_Put_Vol"}
        )
        combined = options_aligned if combined.empty else combined.join(options_aligned, how="outer")

    if btc_df is not None and not btc_df.empty:
        btc_rsi = compute_rsi(btc_df["price"]).rename("BTC_RSI")
        combined = btc_rsi.to_frame() if combined.empty else combined.join(btc_rsi, how="outer")

    sentiment_trend = sentiment_summary.get("trend", pd.Series(dtype=float))
    if not sentiment_trend.empty:
        sentiment_trend.index = pd.to_datetime(sentiment_trend.index)
        sentiment_aligned = sentiment_trend.rename("X_Sentiment")
        if combined.empty:
            combined = sentiment_aligned.to_frame()
        else:
            sentiment_aligned = sentiment_aligned.reindex(combined.index, method="ffill")
            combined = combined.join(sentiment_aligned, how="outer")
    else:
        combined["X_Sentiment"] = 50

    combined = combined.sort_index().ffill().dropna(how="all")
    returns = combined.pct_change().dropna(how="all")

    latest_corr = returns.tail(30).corr() if len(returns) >= 30 else pd.DataFrame()
    rolling_pairs: Dict[Tuple[str, str], pd.Series] = {}
    columns = list(returns.columns)
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            pair = (columns[i], columns[j])
            rolling_pairs[pair] = returns[columns[i]].rolling(30).corr(returns[columns[j]])

    delta_corr_alerts = []
    if len(returns) >= 31:
        current_window = returns.iloc[-30:]
        previous_window = returns.iloc[-31:-1]
        current_corr = current_window.corr()
        previous_corr = previous_window.corr()
        delta_matrix = current_corr - previous_corr
        for i in range(len(columns)):
            for j in range(i + 1, len(columns)):
                value = delta_matrix.iloc[i, j]
                if pd.notna(value) and abs(value) >= 0.3:
                    delta_corr_alerts.append(
                        f"{columns[i]} ↔ {columns[j]} correlation moved by {value:+.2f} "
                        f"(to {current_corr.iloc[i, j]:+.2f})"
                    )

    return {
        "returns": returns,
        "latest_corr": latest_corr,
        "rolling_pairs": rolling_pairs,
        "alerts": delta_corr_alerts,
    }


def plot_redline_chart(ticker: str, df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name=ticker,
        )
    )
    colors = {7: "#f1c40f", 21: "#e67e22", 30: "#e74c3c"}
    for window, color in colors.items():
        ma = df["close"].rolling(window).mean()
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=ma,
                mode="lines",
                name=f"{window}d SMA",
                line=dict(color=color, width=2),
            )
        )
    fig.update_layout(
        title=f"{ticker} Price with Redline MAs",
        xaxis_title="Date",
        yaxis_title="Price",
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        height=500,
    )
    return fig


def plot_vix_panel(vix_df: pd.DataFrame, diagnostics: Dict[str, Any]) -> go.Figure:
    mas = diagnostics.get("VIX_mas")
    fig = make_subplots(rows=1, cols=1, shared_xaxes=True)
    fig.add_trace(go.Scatter(x=vix_df.index, y=vix_df["close"], mode="lines", name="VIX"))
    if mas is not None:
        for window, color in [(20, "#f1c40f"), (50, "#e74c3c")]:
            fig.add_trace(
                go.Scatter(
                    x=vix_df.index,
                    y=mas[f"SMA_{window}"],
                    mode="lines",
                    name=f"{window}d SMA",
                    line=dict(color=color, width=2),
                )
            )
        diff_sign = np.sign(mas["SMA_20"] - mas["SMA_50"])
        crosses = diff_sign.diff()
        golden_idx = crosses[crosses > 0].dropna().index
        death_idx = crosses[crosses < 0].dropna().index
        if len(golden_idx):
            fig.add_trace(
                go.Scatter(
                    x=golden_idx,
                    y=vix_df.loc[golden_idx, "close"],
                    mode="markers",
                    marker=dict(size=12, color="#27ae60", symbol="triangle-up"),
                    name="Golden Cross",
                )
            )
        if len(death_idx):
            fig.add_trace(
                go.Scatter(
                    x=death_idx,
                    y=vix_df.loc[death_idx, "close"],
                    mode="markers",
                    marker=dict(size=12, color="#c0392b", symbol="triangle-down"),
                    name="Death Cross",
                )
            )
    fig.add_trace(
        go.Bar(
            x=vix_df.index,
            y=vix_df["volume"],
            name="Volume",
            opacity=0.3,
            marker_color="#3498db",
            yaxis="y2",
        )
    )
    fig.update_layout(
        title="VIX Volatility Panel",
        template="plotly_dark",
        yaxis=dict(title="Index Level"),
        yaxis2=dict(title="Volume", overlaying="y", side="right"),
        shapes=[
            dict(
                type="rect",
                xref="paper",
                yref="y",
                x0=0,
                x1=1,
                y0=0,
                y1=15,
                fillcolor="green",
                opacity=0.08,
                layer="below",
                line_width=0,
            ),
            dict(
                type="rect",
                xref="paper",
                yref="y",
                x0=0,
                x1=1,
                y0=15,
                y1=25,
                fillcolor="yellow",
                opacity=0.08,
                layer="below",
                line_width=0,
            ),
            dict(
                type="rect",
                xref="paper",
                yref="y",
                x0=0,
                x1=1,
                y0=25,
                y1=max(vix_df["close"].max() * 1.1, 50),
                fillcolor="red",
                opacity=0.08,
                layer="below",
                line_width=0,
            ),
        ],
        height=500,
    )
    return fig


def plot_macro_panel(macro: Dict[str, pd.Series]) -> go.Figure:
    ten_year = macro.get("10Y_Yield")
    m2 = macro.get("M2")
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.12,
        subplot_titles=("10Y Yield vs 30d MA", "M2 YoY %"),
    )
    if ten_year is not None:
        ma30 = ten_year.rolling(30).mean()
        fig.add_trace(
            go.Scatter(x=ten_year.index, y=ten_year, name="10Y Yield", mode="lines"),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=ma30.index,
                y=ma30,
                name="30d MA",
                mode="lines",
                line=dict(color="#e74c3c"),
            ),
            row=1,
            col=1,
        )
    if m2 is not None:
        m2_yoy = m2.pct_change(12) * 100
        fig.add_trace(
            go.Bar(x=m2_yoy.index, y=m2_yoy, name="M2 YoY %", marker_color="#3498db"),
            row=2,
            col=1,
        )
    fig.update_layout(template="plotly_dark", height=600)
    return fig


def plot_options_flow(options_df: pd.DataFrame) -> Tuple[go.Figure, go.Figure]:
    fig_volume = go.Figure()
    fig_volume.add_trace(
        go.Bar(
            x=options_df.index,
            y=options_df["call_volume"],
            name="Call Volume",
            marker_color="#27ae60",
        )
    )
    fig_volume.add_trace(
        go.Bar(
            x=options_df.index,
            y=options_df["put_volume"],
            name="Put Volume",
            marker_color="#c0392b",
        )
    )
    fig_volume.update_layout(
        barmode="stack",
        template="plotly_dark",
        title="SPX Options Volume",
        height=400,
    )

    fig_ratio = go.Figure()
    fig_ratio.add_trace(
        go.Scatter(
            x=options_df.index,
            y=options_df["put_call_ratio"].rolling(7, min_periods=1).mean(),
            mode="lines",
            name="Put/Call Ratio (7d SMA)",
            line=dict(color="#f1c40f"),
        )
    )
    fig_ratio.update_layout(template="plotly_dark", title="Put/Call Ratio (7d SMA)", height=300)
    return fig_volume, fig_ratio


def plot_crypto_panel(crypto_df: pd.DataFrame) -> go.Figure:
    rsi = compute_rsi(crypto_df["price"])
    roc = crypto_df["price"].pct_change(14) * 100
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, subplot_titles=("BTC/USD", "RSI & ROC")
    )
    fig.add_trace(
        go.Scatter(x=crypto_df.index, y=crypto_df["price"], mode="lines", name="BTC/USD"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=rsi.index,
            y=rsi,
            mode="lines",
            name="RSI (14)",
            line=dict(color="#e74c3c"),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=roc.index,
            y=roc,
            name="14d ROC %",
            marker_color="#3498db",
            opacity=0.6,
        ),
        row=2,
        col=1,
    )
    fig.update_layout(template="plotly_dark", height=600)
    return fig


def plot_sentiment_gauge(sentiment_summary: Dict[str, Any]) -> go.Figure:
    gauge_value = sentiment_summary["gauge"]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=gauge_value,
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#f1c40f"},
                "steps": [
                    {"range": [0, 25], "color": "#c0392b"},
                    {"range": [25, 75], "color": "#2c3e50"},
                    {"range": [75, 100], "color": "#27ae60"},
                ],
            },
            title={"text": "X Sentiment Gauge"},
        )
    )
    fig.update_layout(height=300, template="plotly_dark")
    return fig


def export_chart(fig: go.Figure, fmt: str = "png") -> bytes:
    return fig.to_image(format=fmt, engine="kaleido")


def export_dataframe(df: pd.DataFrame, filename: str) -> bytes:
    return df.to_csv(index=True).encode("utf-8")


def send_alerts(alerts: List[str]) -> None:
    if not alerts:
        return
    joined = "\n".join(alerts)
    if SLACK_WEBHOOK_URL:
        try:
            requests.post(SLACK_WEBHOOK_URL, json={"text": joined}, timeout=10)
        except requests.RequestException:
            st.warning("Failed to send Slack alert.")
    if ALERT_EMAIL:
        st.info(f"Email alerts not implemented. Would send to {ALERT_EMAIL}:\n{joined}")


# ------------------------------------------------------------------------------
# Data Orchestration
# ------------------------------------------------------------------------------


def fetch_data(start: datetime, end: datetime, use_mock: bool = False) -> Tuple[Dict[str, Any], bool]:
    """Fetch all data sources; fallback to mock if necessary."""
    if use_mock:
        return load_mock_data(start, end), True

    indices: Dict[str, pd.DataFrame] = {}
    mock_fallback = False
    for ticker in ["SPX", "QQQ", "DJI", "VIX"]:
        polygon_ticker = {"SPX": "I:SPX", "QQQ": "I:QQQ", "DJI": "I:DJI", "VIX": "I:VIX"}[ticker]
        df = fetch_polygon_aggregates(polygon_ticker, start, end)
        if df is None or df.empty:
            mock_fallback = True
            break
        indices[ticker] = df

    options_df = fetch_polygon_options_flow("SPX", start, end)
    ten_year = fetch_fred_series("DGS10", start, end)
    m2 = fetch_fred_series("M2SL", start - timedelta(days=365), end)
    btc_df = fetch_coingecko_btc(days=(end - start).days + 30)
    x_posts = x_semantic_search(
        "market sentiment OR bullish OR bearish OR VIX OR fear OR greed OR options",
        limit=20,
        from_date="7d",
    )

    if (
        mock_fallback
        or options_df is None
        or ten_year is None
        or m2 is None
        or btc_df is None
        or not x_posts
    ):
        return load_mock_data(start, end), True

    macro = {"10Y_Yield": ten_year, "M2": m2}
    return {
        "indices": indices,
        "macro": macro,
        "options": options_df,
        "crypto": btc_df,
        "x_posts": x_posts,
        "fetched_at": datetime.utcnow(),
    }, False


# ------------------------------------------------------------------------------
# Streamlit Layout
# ------------------------------------------------------------------------------


def render_overview_tab(alerts: List[str], data_age: timedelta, diagnostics: Dict[str, Any]) -> None:
    st.subheader("Alert Ticker")
    if alerts:
        ticker_text = " | ".join(alerts)
        st.success(ticker_text)
    else:
        st.info("No active alerts.")

    st.subheader("Summary Metrics")
    cols = st.columns(4)
    indices = diagnostics.get("indices_snapshot", {})
    for col, (ticker, value) in zip(cols, indices.items()):
        with col:
            st.metric(ticker, f"{value['close']:.2f}", f"{value['pct_change']:.2%}")

    age_minutes = max(data_age.total_seconds() / 60, 0)
    st.caption(f"Data age: {age_minutes:.1f} minutes")


def render_indices_tab(indices: Dict[str, pd.DataFrame]) -> None:
    for ticker in ["SPX", "QQQ", "DJI"]:
        df = indices.get(ticker)
        if df is not None:
            st.plotly_chart(plot_redline_chart(ticker, df), use_container_width=True)


def render_vix_tab(indices: Dict[str, pd.DataFrame], diagnostics: Dict[str, Any]) -> None:
    vix_df = indices.get("VIX")
    if vix_df is not None:
        st.plotly_chart(plot_vix_panel(vix_df, diagnostics), use_container_width=True)


def render_options_tab(options_df: pd.DataFrame, unusual: Dict[str, Any]) -> None:
    fig_volume, fig_ratio = plot_options_flow(options_df)
    st.plotly_chart(fig_volume, use_container_width=True)
    st.plotly_chart(fig_ratio, use_container_width=True)
    st.subheader("Top Unusual Trades")
    table = unusual["top"][["call_volume", "put_volume", "notional", "put_call_ratio"]]
    st.dataframe(table.style.format({"notional": "${:,.0f}"}))


def render_macro_crypto_tab(macro: Dict[str, pd.Series], crypto_df: pd.DataFrame) -> None:
    st.plotly_chart(plot_macro_panel(macro), use_container_width=True)
    st.plotly_chart(plot_crypto_panel(crypto_df), use_container_width=True)


def render_sentiment_tab(sentiment_summary: Dict[str, Any]) -> None:
    left, right = st.columns([1, 1])
    with left:
        st.plotly_chart(plot_sentiment_gauge(sentiment_summary), use_container_width=True)
        st.subheader("7-day Trend")
        trend_df = sentiment_summary["trend"]
        if not trend_df.empty:
            st.line_chart(trend_df)
        else:
            st.info("No sentiment trend data available.")
        st.subheader("Top Keywords")
        keywords = sentiment_summary["top_keywords"]
        if keywords:
            st.write(", ".join(keywords))
        else:
            st.write("No keywords identified in the current window.")
    with right:
        st.subheader("Word Cloud")
        wc = sentiment_summary["word_cloud"]
        st.image(wc.to_array(), caption="Market Sentiment Keywords", use_column_width=True)
        st.subheader("Top Posts")
        for post in sentiment_summary["top_posts"]:
            st.markdown(
                textwrap.dedent(
                    f"""
                    **{post.get('author', 'anonymous')}** — {post['created_at']}  
                    Sentiment: {post['sentiment']:.1f}  
                    {post['text']}
                    """
                )
            )


def render_correlation_tab(correlation_data: Dict[str, Any]) -> None:
    latest_corr = correlation_data["latest_corr"]
    st.subheader("Rolling 30-day Correlation Heatmap")
    if latest_corr.empty:
        st.info("Not enough data to compute correlations. Extend the date range.")
    else:
        fig = px.imshow(
            latest_corr,
            x=latest_corr.columns,
            y=latest_corr.index,
            color_continuous_scale="RdBu",
            zmin=-1,
            zmax=1,
            aspect="auto",
            title="Latest 30-day Pearson Correlations",
        )
        fig.update_layout(template="plotly_dark", height=600)
        selected = plotly_events(
            fig,
            click_event=True,
            hover_event=False,
            select_event=False,
            key="corr_heatmap",
        )

        if selected:
            point = selected[0]
            x_asset = str(point.get("x"))
            y_asset = str(point.get("y"))
            if x_asset != y_asset:
                st.subheader(f"Rolling Correlation: {y_asset} vs {x_asset}")
                pair_key = (y_asset, x_asset)
                rolling_pairs = correlation_data["rolling_pairs"]
                if pair_key not in rolling_pairs:
                    pair_key = (x_asset, y_asset)
                series = rolling_pairs.get(pair_key)
                if series is not None:
                    st.line_chart(series.dropna())
                else:
                    st.info("No rolling correlation history available for selected pair.")

    if correlation_data["alerts"]:
        st.warning("\n".join(correlation_data["alerts"]))


def render_export_section(
    indices: Dict[str, pd.DataFrame],
    options_df: pd.DataFrame,
    correlation_data: Dict[str, Any],
) -> None:
    st.subheader("Export Data & Charts")
    export_col1, export_col2, export_col3 = st.columns(3)
    with export_col1:
        ticker = st.selectbox("Chart to export", list(indices.keys()))
        fig = plot_redline_chart(ticker, indices[ticker])
        try:
            png = export_chart(fig, "png")
            st.download_button(
                label=f"Download {ticker} chart (PNG)",
                data=png,
                file_name=f"{ticker}_chart.png",
                mime="image/png",
            )
            pdf = export_chart(fig, "pdf")
            st.download_button(
                label=f"Download {ticker} chart (PDF)",
                data=pdf,
                file_name=f"{ticker}_chart.pdf",
                mime="application/pdf",
            )
        except ValueError:
            st.warning("Install 'kaleido' to enable chart exports.")
    with export_col2:
        csv = export_dataframe(options_df, "options_flow.csv")
        st.download_button(
            label="Download Options Data (CSV)",
            data=csv,
            file_name="options_flow.csv",
            mime="text/csv",
        )
    with export_col3:
        corr_csv = export_dataframe(correlation_data["latest_corr"], "correlations.csv")
        st.download_button(
            label="Copy Correlation Matrix (CSV)",
            data=corr_csv,
            file_name="correlation_matrix.csv",
            mime="text/csv",
        )


def main() -> None:
    st.title("Market Observability Dashboard")
    st.caption("Real-time multi-asset insight with technical, macro, options, crypto, and sentiment analytics.")

    # Sidebar Controls
    st.sidebar.header("Controls")
    end_date = st.sidebar.date_input("End Date", value=datetime.utcnow().date())
    start_date = st.sidebar.date_input(
        "Start Date",
        value=(datetime.utcnow() - timedelta(days=90)).date(),
    )
    refresh_interval = st.sidebar.slider("Refresh interval (minutes)", min_value=5, max_value=60, value=10)
    auto_refresh = st.sidebar.checkbox("Auto-refresh", value=True)
    alerts_enabled = st.sidebar.checkbox("Alerts On/Off", value=True)
    force_mock = st.sidebar.checkbox("Use mock data", value=False)
    st.sidebar.markdown("### API Keys")
    polygon_override = st.sidebar.text_input(
        "Polygon.io API Key", value=POLYGON_API_KEY or "", type="password"
    ).strip()
    fred_override = st.sidebar.text_input(
        "FRED API Key", value=FRED_API_KEY or "", type="password"
    ).strip()
    x_url_override = st.sidebar.text_input(
        "X Semantic API URL", value=X_SEMANTIC_URL or ""
    ).strip()
    x_token_override = st.sidebar.text_input(
        "X Semantic Token", value=X_SEMANTIC_TOKEN or "", type="password"
    ).strip()

    if polygon_override:
        globals()["POLYGON_API_KEY"] = polygon_override
    if fred_override:
        globals()["FRED_API_KEY"] = fred_override
    if x_url_override:
        globals()["X_SEMANTIC_URL"] = x_url_override
    if x_token_override:
        globals()["X_SEMANTIC_TOKEN"] = x_token_override

    if auto_refresh:
        st_autorefresh(interval=refresh_interval * 60 * 1000, key="dashboard_autorefresh")

    with st.spinner("Fetching data..."):
        data, used_mock = fetch_data(
            start=datetime.combine(start_date, datetime.min.time()),
            end=datetime.combine(end_date, datetime.min.time()),
            use_mock=force_mock,
        )

    fetched_at = data.get("fetched_at", datetime.utcnow())
    data_age = datetime.utcnow() - fetched_at

    alerts, diagnostics = detect_signals(data)
    correlation_data = build_correlation_matrix(data, diagnostics.get("sentiment"))
    alerts.extend(correlation_data["alerts"])

    if alerts and alerts_enabled:
        send_alerts(alerts)

    indices_snapshot = {}
    for ticker, df in data["indices"].items():
        if df is not None and not df.empty:
            latest = df.iloc[-1]
            prev = df.iloc[-2] if len(df) >= 2 else latest
            indices_snapshot[ticker] = {
                "close": latest["close"],
                "pct_change": (latest["close"] - prev["close"]) / prev["close"] if prev["close"] else 0,
            }
    diagnostics["indices_snapshot"] = indices_snapshot

    tabs = st.tabs(
        [
            "Overview",
            "Indices & Redlines",
            "VIX Volatility",
            "Options Flow",
            "Macro & Crypto",
            "X Sentiment",
            "Correlation Engine",
        ]
    )

    with tabs[0]:
        render_overview_tab(alerts, data_age, diagnostics)
    with tabs[1]:
        render_indices_tab(data["indices"])
    with tabs[2]:
        render_vix_tab(data["indices"], diagnostics)
    with tabs[3]:
        unusual = find_unusual_options(data["options"])
        render_options_tab(data["options"], unusual)
    with tabs[4]:
        render_macro_crypto_tab(data["macro"], data["crypto"])
    with tabs[5]:
        render_sentiment_tab(diagnostics["sentiment"])
    with tabs[6]:
        render_correlation_tab(correlation_data)

    render_export_section(data["indices"], data["options"], correlation_data)

    st.markdown("---")
    age_minutes = max(data_age.total_seconds() / 60, 0)
    st.caption(
        f"Last refresh: {fetched_at.isoformat()} | Data age: {age_minutes:.1f}m | "
        f"Data source health: {'Mock' if used_mock else 'Live'} | "
        f"Polygon {'OK' if POLYGON_API_KEY else 'Missing'} | FRED {'OK' if FRED_API_KEY else 'Missing'}"
    )


if __name__ == "__main__":
    main()
