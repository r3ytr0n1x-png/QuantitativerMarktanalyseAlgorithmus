"""
News Filter für den Trading Bot
================================
1. Fear & Greed Index (CNN) — täglicher Markt-Sentiment
2. Alpaca News Sentiment — Symbol-spezifische News
3. Wirtschaftskalender — High-Impact Events vermeiden
"""

import sys
import requests
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, '.')


# ---------------------------------------------------------------------------
# 1. Fear & Greed Index
# ---------------------------------------------------------------------------

def get_fear_greed() -> dict:
    try:
        import fear_greed
        data = fear_greed.get()
        score  = float(data["score"])
        rating = data["rating"]
        return {
            "score":      score,
            "rating":     rating,
            "long_bias":  score < 55,
            "short_bias": score > 75,
            "no_trade":   False,
        }
    except Exception as e:
        print(f"Fear&Greed Fehler: {e}")
        return {"score": 50, "rating": "neutral", "long_bias": True,
                "short_bias": False, "no_trade": False}


# ---------------------------------------------------------------------------
# 2. Alpaca News Sentiment
# ---------------------------------------------------------------------------

def get_alpaca_news_sentiment(
    symbol: str,
    api_key: str,
    api_secret: str,
    hours_back: int = 24,
) -> dict:
    """
    Holt News von Alpaca und berechnet Sentiment-Score.
    Positiv = Long Bias verstärken
    Negativ = Position size reduzieren
    """
    try:
        from alpaca.data.historical.news import NewsClient
        from alpaca.data.requests import NewsRequest

        client = NewsClient(api_key=api_key, api_secret=api_secret)

        # Symbol anpassen (NQ -> QQQ etc.)
        alpaca_symbol = {
            "NQ": "QQQ", "GC": "GLD", "ES": "SPY",
        }.get(symbol, symbol)

        end   = datetime.now()
        start = end - timedelta(hours=hours_back)

        req  = NewsRequest(
            symbols=[alpaca_symbol],
            start=start,
            end=end,
            limit=20,
        )
        news = client.get_news(req)

        if not news or not news.news:
            return {"score": 0, "count": 0, "bias": "neutral"}

        # Einfaches Keyword-Sentiment
        positive_words = [
            "surge", "rally", "gain", "up", "rise", "beat", "strong",
            "record", "high", "growth", "profit", "positive", "buy"
        ]
        negative_words = [
            "drop", "fall", "loss", "down", "decline", "miss", "weak",
            "low", "concern", "sell", "fear", "crash", "risk"
        ]

        scores = []
        for article in news.news:
            text = (article.headline or "").lower()
            pos = sum(1 for w in positive_words if w in text)
            neg = sum(1 for w in negative_words if w in text)
            if pos + neg > 0:
                scores.append((pos - neg) / (pos + neg))

        avg_score = sum(scores) / len(scores) if scores else 0

        return {
            "score":  avg_score,
            "count":  len(news.news),
            "bias":   "bullish" if avg_score > 0.1 else
                      "bearish" if avg_score < -0.1 else "neutral",
        }

    except Exception as e:
        return {"score": 0, "count": 0, "bias": "neutral"}


# ---------------------------------------------------------------------------
# 3. Wirtschaftskalender — High-Impact Events
# ---------------------------------------------------------------------------

def get_high_impact_today() -> list:
    """
    Gibt Liste von High-Impact Events heute zurück.
    Quelle: Forex Factory RSS (kostenlos, kein API-Key)
    
    Bei High-Impact Events: kein neuer Trade 30min vorher/nachher
    """
    try:
        import xml.etree.ElementTree as ET

        url = "https://nfs.faireconomy.media/ff_calendar_thisweek.xml"
        r   = requests.get(url, timeout=10)
        root = ET.fromstring(r.content)

        today  = datetime.now().date()
        events = []

        for event in root.findall("event"):
            try:
                title    = event.find("title").text or ""
                country  = event.find("country").text or ""
                impact   = event.find("impact").text or ""
                date_str = event.find("date").text or ""
                time_str = event.find("time").text or ""

                if impact.lower() != "high":
                    continue
                if country not in ["USD", "US"]:
                    continue

                event_date = pd.to_datetime(date_str).date()
                if event_date != today:
                    continue

                events.append({
                    "title":   title,
                    "time":    time_str,
                    "impact":  impact,
                    "country": country,
                })
            except Exception:
                continue

        return events

    except Exception as e:
        return []


def is_news_blackout(buffer_minutes: int = 30) -> bool:
    """
    True wenn aktuell ein High-Impact Event stattfindet
    oder in den nächsten buffer_minutes stattfinden wird.
    """
    events = get_high_impact_today()
    if not events:
        return False

    now = datetime.now()
    for event in events:
        try:
            time_str = event["time"]
            if not time_str:
                continue
            event_time = datetime.strptime(
                f"{now.date()} {time_str}", "%Y-%m-%d %I:%M%p"
            )
            diff = abs((event_time - now).total_seconds() / 60)
            if diff <= buffer_minutes:
                return True
        except Exception:
            continue

    return False


# ---------------------------------------------------------------------------
# Kombinierter News-Filter fuer den Bot
# ---------------------------------------------------------------------------

class NewsFilter:
    """
    Kombiniert alle News-Quellen zu einem einfachen Signal.
    
    Verwendung in run_alpaca.py:
        nf = NewsFilter(api_key, api_secret)
        if nf.should_trade("QQQ", "buy"):
            alpaca.place_market_order(...)
    """

    def __init__(
        self,
        api_key:    str = "",
        api_secret: str = "",
        use_fear_greed: bool = True,
        use_news:       bool = True,
        use_calendar:   bool = True,
    ):
        self.api_key    = api_key
        self.api_secret = api_secret
        self.use_fear_greed = use_fear_greed
        self.use_news       = use_news
        self.use_calendar   = use_calendar
        self._fg_cache  = None
        self._fg_date   = None

    def get_fear_greed_cached(self) -> dict:
        """Fear & Greed einmal pro Tag abrufen."""
        today = datetime.now().date()
        if self._fg_date != today:
            self._fg_cache = get_fear_greed()
            self._fg_date  = today
        return self._fg_cache

    def should_trade(self, symbol: str, direction: str) -> tuple[bool, str]:
        """
        Returns: (should_trade, reason)
        
        Beispiel:
            ok, reason = nf.should_trade("QQQ", "buy")
            if ok:
                place_order(...)
            else:
                print(f"Kein Trade: {reason}")
        """
        # 1. Wirtschaftskalender
        if self.use_calendar and is_news_blackout():
            return False, "High-Impact Event in 30min"

        # 2. Fear & Greed
        if self.use_fear_greed:
            fg = self.get_fear_greed_cached()
            if direction == "buy" and fg["score"] > 80:
                return False, f"Extreme Greed ({fg['score']:.0f}) — kein Long"
            if direction == "sell" and fg["score"] < 20:
                return False, f"Extreme Fear ({fg['score']:.0f}) — kein Short"

        # 3. News Sentiment
        if self.use_news and self.api_key:
            sentiment = get_alpaca_news_sentiment(
                symbol, self.api_key, self.api_secret
            )
            if direction == "buy" and sentiment["bias"] == "bearish":
                return False, f"Negative News ({sentiment['count']} Artikel)"
            if direction == "sell" and sentiment["bias"] == "bullish":
                return False, f"Positive News ({sentiment['count']} Artikel)"

        return True, "OK"

    def get_position_size_multiplier(self, symbol: str) -> float:
        """
        Gibt Multiplikator fuer Position Size zurueck.
        1.0 = normal
        0.5 = halbiere Position (schlechtes Sentiment)
        1.5 = vergroessere Position (gutes Sentiment)
        """
        fg = self.get_fear_greed_cached()
        score = fg["score"]

        if score < 25:    return 1.5   # Extreme Fear = aggressiv Long
        elif score < 45:  return 1.2   # Fear = etwas aggressiver
        elif score < 55:  return 1.0   # Neutral
        elif score < 75:  return 0.8   # Greed = vorsichtiger
        else:             return 0.5   # Extreme Greed = sehr vorsichtig


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== News Filter Test ===")
    print()

    # Fear & Greed
    print("1. Fear & Greed Index:")
    fg = get_fear_greed()
    print(f"   Score:  {fg['score']:.1f}")
    print(f"   Rating: {fg['rating']}")
    print(f"   Long Bias:  {fg['long_bias']}")
    print(f"   Short Bias: {fg['short_bias']}")
    print()

    # Wirtschaftskalender
    print("2. High-Impact Events heute:")
    events = get_high_impact_today()
    if events:
        for e in events:
            print(f"   {e['time']:>8}  {e['title']}")
    else:
        print("   Keine High-Impact Events heute")
    print()

    # News Blackout
    print(f"3. News Blackout aktiv: {is_news_blackout()}")
    print()

    # Position Size
    nf = NewsFilter()
    mult = nf.get_position_size_multiplier("QQQ")
    print(f"4. Position Size Multiplikator: {mult}x")
    print()

    # Should Trade Test
    ok, reason = nf.should_trade("QQQ", "buy")
    print(f"5. Should Trade QQQ Long: {ok} — {reason}")