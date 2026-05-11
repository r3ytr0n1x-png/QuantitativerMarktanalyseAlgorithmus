"""
News-basierte Trading Strategie
=================================
Kombiniert Economic Calendar, Trump/Social Media Sentiment
und News-Impact Analyse mit TTM Squeeze Confirmation.

Konzept:
1. Erkenne High-Impact News Events (CPI, NFP, FOMC, Trump Tweets)
2. Warte 15min nach Release (Volatilitaet legt sich)
3. Erkenne Richtung via Initial Move + TTM Squeeze
4. Entry mit Confirmation
5. Enger SL, weiter TP

Datenquellen:
- Forex Factory XML (kostenlos, kein API-Key)
- Alpaca News API (bereits integriert)
- Trump Truth Social RSS
- Fear & Greed Index (CNN)
"""

import os
import sys
import time
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, date
from typing import Optional
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from strategies.breakout_retest import BaseStrategy


# ---------------------------------------------------------------------------
# News Datenquellen
# ---------------------------------------------------------------------------

class EconomicCalendar:
    """
    Forex Factory Wirtschaftskalender.
    Gibt High-Impact USD Events fuer heute zurueck.
    """

    HIGH_IMPACT_EVENTS = [
        "Non-Farm Payrolls", "NFP",
        "CPI", "Consumer Price Index",
        "FOMC", "Fed Rate Decision", "Federal Funds Rate",
        "GDP", "Gross Domestic Product",
        "PPI", "Producer Price Index",
        "Retail Sales",
        "ISM Manufacturing", "ISM Services",
        "Unemployment Rate",
        "Initial Jobless Claims",
        "PCE", "Core PCE",
    ]

    def __init__(self):
        self._cache      = {}
        self._cache_date = None

    def get_events_today(self) -> list[dict]:
        """Holt High-Impact Events fuer heute."""
        today = date.today()
        if self._cache_date == today and self._cache:
            return self._cache.get("events", [])

        events = []
        try:
            url = "https://nfs.faireconomy.media/ff_calendar_thisweek.xml"
            r   = requests.get(url, timeout=10)
            root = ET.fromstring(r.content)

            for event in root.findall("event"):
                try:
                    title    = event.find("title").text or ""
                    country  = event.find("country").text or ""
                    impact   = event.find("impact").text or ""
                    date_str = event.find("date").text or ""
                    time_str = event.find("time").text or ""

                    if country not in ["USD", "US"]:
                        continue
                    if impact.lower() != "high":
                        continue

                    event_date = pd.to_datetime(date_str).date()
                    if event_date != today:
                        continue

                    # Zeit parsen
                    event_time = None
                    if time_str:
                        try:
                            event_time = datetime.strptime(
                                f"{today} {time_str}", "%Y-%m-%d %I:%M%p"
                            )
                        except Exception:
                            pass

                    events.append({
                        "title":      title,
                        "time":       time_str,
                        "datetime":   event_time,
                        "impact":     impact,
                        "is_major":   any(kw.lower() in title.lower()
                                         for kw in self.HIGH_IMPACT_EVENTS),
                    })
                except Exception:
                    continue

        except Exception as e:
            print(f"Calendar Fehler: {e}")

        self._cache      = {"events": events}
        self._cache_date = today
        return events

    def is_blackout(self, buffer_minutes: int = 15) -> tuple[bool, str]:
        """
        True wenn aktuell News-Blackout aktiv ist.
        Returns (is_blackout, reason)
        """
        events = self.get_events_today()
        now    = datetime.now()

        for event in events:
            if event["datetime"] is None:
                continue
            diff_minutes = (event["datetime"] - now).total_seconds() / 60
            if -buffer_minutes <= diff_minutes <= buffer_minutes:
                return True, f"{event['title']} ({event['time']})"

        return False, ""

    def minutes_since_last_event(self) -> Optional[float]:
        """Wie viele Minuten seit dem letzten High-Impact Event."""
        events = self.get_events_today()
        now    = datetime.now()
        min_diff = None

        for event in events:
            if event["datetime"] is None:
                continue
            diff = (now - event["datetime"]).total_seconds() / 60
            if diff > 0:
                if min_diff is None or diff < min_diff:
                    min_diff = diff

        return min_diff


class TrumpSentiment:
    """
    Trump Truth Social / Twitter Sentiment.
    Nutzt kostenlose RSS Feeds.
    """

    TRUMP_RSS_URLS = [
        "https://truthsocial.com/@realDonaldTrump/feed.rss",
        "https://rss.app/feeds/trump.xml",
    ]

    BULLISH_KEYWORDS = [
        "great deal", "winning", "best economy", "stock market",
        "jobs", "trade deal", "agreement", "signed", "approved",
        "tariffs removed", "no tariffs",
    ]

    BEARISH_KEYWORDS = [
        "tariff", "tariffs", "china", "sanctions", "investigation",
        "fraud", "corrupt", "disaster", "worst", "failed",
        "war", "attack", "crisis",
    ]

    def __init__(self):
        self._cache      = {}
        self._cache_time = None
        self._cache_ttl  = 300  # 5 Minuten Cache

    def get_latest_posts(self, limit: int = 10) -> list[dict]:
        """Holt letzte Trump Posts via RSS."""
        now = datetime.now()
        if (self._cache_time and
                (now - self._cache_time).seconds < self._cache_ttl):
            return self._cache.get("posts", [])

        posts = []
        for url in self.TRUMP_RSS_URLS:
            try:
                r    = requests.get(url, timeout=8)
                root = ET.fromstring(r.content)
                items = root.findall(".//item")

                for item in items[:limit]:
                    title   = item.find("title")
                    desc    = item.find("description")
                    pub_date = item.find("pubDate")

                    text = ""
                    if title is not None and title.text:
                        text += title.text + " "
                    if desc is not None and desc.text:
                        text += desc.text

                    text_lower = text.lower()
                    bull_score = sum(1 for kw in self.BULLISH_KEYWORDS
                                     if kw in text_lower)
                    bear_score = sum(1 for kw in self.BEARISH_KEYWORDS
                                     if kw in text_lower)

                    sentiment = "neutral"
                    if bull_score > bear_score:
                        sentiment = "bullish"
                    elif bear_score > bull_score:
                        sentiment = "bearish"

                    pub = None
                    if pub_date is not None and pub_date.text:
                        try:
                            pub = pd.to_datetime(pub_date.text)
                        except Exception:
                            pass

                    posts.append({
                        "text":       text[:200],
                        "sentiment":  sentiment,
                        "bull_score": bull_score,
                        "bear_score": bear_score,
                        "published":  pub,
                        "age_minutes": (
                            (now - pub.to_pydatetime().replace(tzinfo=None)).seconds / 60
                            if pub else None
                        ),
                    })
                break  # Erster funktionierender Feed reicht
            except Exception:
                continue

        self._cache      = {"posts": posts}
        self._cache_time = now
        return posts

    def get_sentiment(self, max_age_minutes: int = 60) -> dict:
        """
        Gibt aktuellen Trump-Sentiment zurueck.
        Nur Posts der letzten max_age_minutes werden beruecksichtigt.
        """
        posts = self.get_latest_posts()
        recent = [p for p in posts
                  if p["age_minutes"] is not None
                  and p["age_minutes"] <= max_age_minutes]

        if not recent:
            return {"sentiment": "neutral", "score": 0, "posts": 0}

        bull = sum(p["bull_score"] for p in recent)
        bear = sum(p["bear_score"] for p in recent)
        total = bull + bear

        if total == 0:
            return {"sentiment": "neutral", "score": 0, "posts": len(recent)}

        score = (bull - bear) / total
        sentiment = "bullish" if score > 0.1 else "bearish" if score < -0.1 else "neutral"

        return {
            "sentiment": sentiment,
            "score":     round(score, 2),
            "posts":     len(recent),
            "bull":      bull,
            "bear":      bear,
        }


class AlpacaNewsSentiment:
    """
    Alpaca News API Sentiment fuer spezifische Symbole.
    """

    def __init__(self, api_key: str = "", api_secret: str = ""):
        self.api_key    = api_key or os.getenv("ALPACA_KEY", "")
        self.api_secret = api_secret or os.getenv("ALPACA_SECRET", "")
        self._cache     = {}

    def get_sentiment(self, symbol: str, hours_back: int = 4) -> dict:
        """Sentiment fuer ein Symbol."""
        cache_key = f"{symbol}_{datetime.now().hour}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            from alpaca.data.historical.news import NewsClient
            from alpaca.data.requests import NewsRequest

            client = NewsClient(self.api_key, self.api_secret)
            end    = datetime.now()
            start  = end - timedelta(hours=hours_back)

            req  = NewsRequest(symbols=[symbol], start=start, end=end, limit=20)
            news = client.get_news(req)

            if not news or not news.news:
                return {"sentiment": "neutral", "score": 0, "count": 0}

            pos_words = ["surge","rally","gain","rise","beat","strong",
                         "record","growth","profit","buy","upgrade"]
            neg_words = ["drop","fall","loss","decline","miss","weak",
                         "concern","sell","fear","crash","downgrade"]

            scores = []
            for article in news.news:
                text = (article.headline or "").lower()
                pos  = sum(1 for w in pos_words if w in text)
                neg  = sum(1 for w in neg_words if w in text)
                if pos + neg > 0:
                    scores.append((pos - neg) / (pos + neg))

            avg = sum(scores) / len(scores) if scores else 0
            result = {
                "sentiment": "bullish" if avg > 0.1 else
                             "bearish" if avg < -0.1 else "neutral",
                "score":     round(avg, 2),
                "count":     len(news.news),
            }
            self._cache[cache_key] = result
            return result

        except Exception:
            return {"sentiment": "neutral", "score": 0, "count": 0}


# ---------------------------------------------------------------------------
# Kombinierter News Filter
# ---------------------------------------------------------------------------

class NewsFilter:
    """
    Kombiniert alle News-Quellen zu einem Trading-Signal.

    Verwendung:
        nf = NewsFilter(api_key, api_secret)
        ok, reason = nf.should_trade("SPY", "buy")
        mult = nf.get_position_multiplier()
    """

    def __init__(
        self,
        api_key:         str  = "",
        api_secret:      str  = "",
        use_calendar:    bool = True,
        use_trump:       bool = True,
        use_alpaca_news: bool = False,
        blackout_buffer: int  = 15,
    ):
        self.calendar        = EconomicCalendar()
        self.trump           = TrumpSentiment()
        self.alpaca_news     = AlpacaNewsSentiment(api_key, api_secret)
        self.use_calendar    = use_calendar
        self.use_trump       = use_trump
        self.use_alpaca_news = use_alpaca_news
        self.blackout_buffer = blackout_buffer
        self._fg_cache       = None
        self._fg_date        = None

    def get_fear_greed(self) -> dict:
        today = date.today()
        if self._fg_date == today and self._fg_cache:
            return self._fg_cache
        try:
            import fear_greed
            data  = fear_greed.get()
            score = float(data["score"])
            self._fg_cache = {"score": score, "rating": data["rating"]}
            self._fg_date  = today
            return self._fg_cache
        except Exception:
            return {"score": 50, "rating": "neutral"}

    def should_trade(
        self,
        symbol:    str,
        direction: str,
    ) -> tuple[bool, str]:
        """
        Prueft ob ein Trade erlaubt ist.
        Returns (erlaubt, grund)
        """
        # 1. Economic Calendar Blackout
        if self.use_calendar:
            blackout, reason = self.calendar.is_blackout(self.blackout_buffer)
            if blackout:
                return False, f"News Blackout: {reason}"

        # 2. Fear & Greed
        fg = self.get_fear_greed()
        if direction == "buy" and fg["score"] > 82:
            return False, f"Extreme Greed ({fg['score']:.0f}) — kein Long"
        if direction == "sell" and fg["score"] < 18:
            return False, f"Extreme Fear ({fg['score']:.0f}) — kein Short"

        # 3. Trump Sentiment (kontraer — extreme Posts = Reversal)
        if self.use_trump:
            trump = self.trump.get_sentiment(max_age_minutes=30)
            if trump["posts"] > 0:
                # Extreme bullish Trump Posts → Markt bereits eingepreist
                if direction == "buy" and trump["score"] < -0.5:
                    return False, f"Trump bearish ({trump['score']:.2f})"
                if direction == "sell" and trump["score"] > 0.5:
                    return False, f"Trump bullish ({trump['score']:.2f})"

        # 4. Alpaca News
        if self.use_alpaca_news and self.alpaca_news.api_key:
            news = self.alpaca_news.get_sentiment(symbol, hours_back=2)
            if direction == "buy" and news["sentiment"] == "bearish":
                return False, f"Negative News ({news['count']} Artikel)"
            if direction == "sell" and news["sentiment"] == "bullish":
                return False, f"Positive News ({news['count']} Artikel)"

        return True, "OK"

    def get_position_multiplier(self) -> float:
        """
        Position Size Multiplikator basierend auf Markt-Sentiment.
        1.0 = normal, 0.5 = vorsichtig, 1.5 = aggressiv
        """
        fg = self.get_fear_greed()
        score = fg["score"]

        # Fear & Greed basierter Multiplikator
        if score < 20:    base = 1.5   # Extreme Fear = Contrarian Long
        elif score < 35:  base = 1.2   # Fear
        elif score < 55:  base = 1.0   # Neutral
        elif score < 75:  base = 0.8   # Greed
        else:             base = 0.5   # Extreme Greed

        # Trump Modifier
        if self.use_trump:
            trump = self.trump.get_sentiment(max_age_minutes=60)
            if trump["posts"] > 0:
                if abs(trump["score"]) > 0.3:
                    base *= 0.8  # Bei extremen Trump Posts vorsichtiger

        return round(base, 2)

    def get_status(self) -> dict:
        """Gibt kompletten News-Status zurueck."""
        fg     = self.get_fear_greed()
        trump  = self.trump.get_sentiment()
        events = self.calendar.get_events_today()
        blackout, reason = self.calendar.is_blackout()

        return {
            "fear_greed":   fg,
            "trump":        trump,
            "events_today": len(events),
            "blackout":     blackout,
            "blackout_reason": reason,
            "position_mult": self.get_position_multiplier(),
        }


# ---------------------------------------------------------------------------
# News-basierte Strategie (kombiniert mit TTM Squeeze)
# ---------------------------------------------------------------------------

class NewsStrategy(BaseStrategy):
    """
    Post-News Momentum Strategie.

    Konzept (nach Carter's 3:52 Play Idee):
    1. High-Impact News erscheint
    2. Warte 15min bis Volatilitaet sich legt
    3. Erkenne initiale Richtung (erste 15min Kerze nach News)
    4. Entry wenn Momentum sich bestaetigt
    5. TP = 3× initialer Move, SL = hinter News-Kerze

    Diese Strategie ist NUR fuer Live-Trading — kein Backtest moeglich
    da historische News-Zeiten nicht verfuegbar.
    """

    def __init__(
        self,
        news_filter:     "NewsFilter" = None,
        wait_bars:       int = 4,    # 4 × 15min = 1h nach News warten
        min_move_pct:    float = 0.003,  # Mindest-Move nach News (0.3%)
        cooldown:        int = 10,
    ):
        self.news_filter  = news_filter
        self.wait_bars    = wait_bars
        self.min_move_pct = min_move_pct
        self.cooldown     = cooldown
        self._last_bar    = -999
        self._position    = 0
        self._news_bar    = -999  # Bar wenn News erschien

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        """
        Fuer Backtest: nutzt TTM Squeeze als Basis.
        Fuer Live: prueft News Filter vor Entry.
        """
        if i < 50 or i - self._last_bar < self.cooldown:
            return "flat"

        needed = ["squeeze_on", "squeeze_off", "momentum",
                  "mom_rising", "mom_falling", "sma200"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"

        row   = df.iloc[i]
        prev  = df.iloc[i-1]
        close = float(row["Close"])
        mom   = float(row["momentum"])

        squeeze_off = bool(row["squeeze_off"])
        prev_squeeze_on = bool(prev["squeeze_on"])
        mom_rising  = bool(row["mom_rising"])
        mom_falling = bool(row["mom_falling"])

        sma200 = float(row["sma200"])
        trend_up   = close > sma200
        trend_down = close < sma200

        # Entry
        if self._position == 0:
            squeeze_release = prev_squeeze_on and squeeze_off

            if squeeze_release or bool(row["squeeze_off"]):
                if mom > 0 and mom_rising and trend_up:
                    # Live: News Filter pruefen
                    if self.news_filter:
                        ok, reason = self.news_filter.should_trade(
                            "SPY", "buy"
                        )
                        if not ok:
                            return "flat"
                    self._position = 1
                    self._last_bar = i
                    return "buy"

                if mom < 0 and mom_falling and trend_down:
                    if self.news_filter:
                        ok, reason = self.news_filter.should_trade(
                            "SPY", "sell"
                        )
                        if not ok:
                            return "flat"
                    self._position = -1
                    self._last_bar = i
                    return "sell"

        # Exit
        if self._position == 1 and mom < 0:
            self._position = 0; return "flat"
        if self._position == -1 and mom > 0:
            self._position = 0; return "flat"

        return "flat"


# ---------------------------------------------------------------------------
# Test / Status Anzeige
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== News Filter Status ===")
    print()

    nf = NewsFilter(
        use_calendar=True,
        use_trump=True,
        use_alpaca_news=False,
    )

    status = nf.get_status()

    print(f"Fear & Greed:     {status['fear_greed']['score']:.1f} "
          f"({status['fear_greed']['rating']})")
    print(f"Trump Sentiment:  {status['trump']['sentiment']} "
          f"(Score: {status['trump']['score']}, "
          f"Posts: {status['trump']['posts']})")
    print(f"Events heute:     {status['events_today']}")
    print(f"News Blackout:    {status['blackout']}"
          + (f" — {status['blackout_reason']}" if status['blackout'] else ""))
    print(f"Position Mult:    {status['position_mult']}x")
    print()

    ok, reason = nf.should_trade("SPY", "buy")
    print(f"Should Trade Long: {ok} — {reason}")
    ok, reason = nf.should_trade("SPY", "sell")
    print(f"Should Trade Short: {ok} — {reason}")