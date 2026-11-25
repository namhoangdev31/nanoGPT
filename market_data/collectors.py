"""
Market Data Collectors for nanoX.
Supports:
1. Crypto: Spot & USDT-M Perpetual Futures (Binance API) - OHLCV, Funding Rates, Open Interest, 24h Ticker.
2. Stocks & Index Futures: Global (US, VN) & Commodities via Yahoo Finance API - OHLCV, Quote statistics.
"""

import json
import time
import urllib.request
import urllib.error
from typing import List, Dict, Any, Optional

def _http_get_json(url: str, timeout: int = 15) -> Any:
    """Helper to perform HTTP GET request with custom headers and return JSON."""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read().decode('utf-8')
            return json.loads(data)
    except urllib.error.HTTPError as e:
        error_body = e.read().decode('utf-8') if e.fp else ''
        raise RuntimeError(f"HTTP Error {e.code} for {url}: {error_body}")
    except Exception as e:
        raise RuntimeError(f"Network error accessing {url}: {str(e)}")


class CryptoCollector:
    """Collector for Cryptocurrency Spot and Perpetual Futures market data."""

    SPOT_BASE_URL = "https://api.binance.com"
    FUTURES_BASE_URL = "https://fapi.binance.com"

    @classmethod
    def get_klines(
        cls,
        symbol: str = "BTCUSDT",
        interval: str = "1h",
        limit: int = 500,
        is_futures: bool = False,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fetch OHLCV candlestick data.
        Intervals: 1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 8h, 12h, 1d, 3d, 1w
        """
        base_url = cls.FUTURES_BASE_URL if is_futures else cls.SPOT_BASE_URL
        endpoint = "/fapi/v1/klines" if is_futures else "/api/v3/klines"
        url = f"{base_url}{endpoint}?symbol={symbol.upper()}&interval={interval}&limit={min(limit, 1500)}"
        
        if start_time is not None:
            url += f"&startTime={start_time}"
        if end_time is not None:
            url += f"&endTime={end_time}"

        raw_data = _http_get_json(url)
        candles = []
        for item in raw_data:
            candles.append({
                "timestamp": int(item[0]),
                "open": float(item[1]),
                "high": float(item[2]),
                "low": float(item[3]),
                "close": float(item[4]),
                "volume": float(item[5]),
                "close_time": int(item[6]),
                "quote_asset_volume": float(item[7]),
                "number_of_trades": int(item[8]),
                "taker_buy_base_asset_volume": float(item[9]),
                "taker_buy_quote_asset_volume": float(item[10]),
            })
        return candles

    @classmethod
    def get_funding_rate(cls, symbol: str = "BTCUSDT", limit: int = 100) -> List[Dict[str, Any]]:
        """Fetch historical funding rate for perpetual futures."""
        url = f"{cls.FUTURES_BASE_URL}/fapi/v1/fundingRate?symbol={symbol.upper()}&limit={limit}"
        raw_data = _http_get_json(url)
        results = []
        for item in raw_data:
            results.append({
                "symbol": item["symbol"],
                "funding_time": int(item["fundingTime"]),
                "funding_rate": float(item["fundingRate"]),
                "mark_price": float(item.get("markPrice", 0.0)),
            })
        return results

    @classmethod
    def get_open_interest(cls, symbol: str = "BTCUSDT") -> Dict[str, Any]:
        """Fetch current open interest for perpetual futures."""
        url = f"{cls.FUTURES_BASE_URL}/fapi/v1/openInterest?symbol={symbol.upper()}"
        data = _http_get_json(url)
        return {
            "symbol": data["symbol"],
            "open_interest": float(data["openInterest"]),
            "timestamp": int(data["time"]),
        }

    @classmethod
    def get_24h_stats(cls, symbol: str = "BTCUSDT", is_futures: bool = False) -> Dict[str, Any]:
        """Fetch 24h price ticker statistics."""
        base_url = cls.FUTURES_BASE_URL if is_futures else cls.SPOT_BASE_URL
        endpoint = "/fapi/v1/ticker/24hr" if is_futures else "/api/v3/ticker/24hr"
        url = f"{base_url}{endpoint}?symbol={symbol.upper()}"
        data = _http_get_json(url)
        return {
            "symbol": data["symbol"],
            "price_change": float(data["priceChange"]),
            "price_change_percent": float(data["priceChangePercent"]),
            "last_price": float(data["lastPrice"]),
            "high_price": float(data["highPrice"]),
            "low_price": float(data["lowPrice"]),
            "volume": float(data["volume"]),
            "quote_volume": float(data["quoteVolume"]),
        }


class StockCollector:
    """Collector for Stocks, ETFs, and Financial Index Futures via Yahoo Finance API."""

    BASE_URL = "https://query1.finance.yahoo.com/v8/finance/chart"

    @classmethod
    def get_history(
        cls,
        symbol: str = "AAPL",
        range_period: str = "1y",
        interval: str = "1d",
    ) -> List[Dict[str, Any]]:
        """
        Fetch historical stock data.
        range_period: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max
        interval: 1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo
        Examples of symbols:
          - US Stocks: AAPL, TSLA, NVDA, MSFT
          - ETFs: SPY, QQQ, VOO
          - VN Stocks: HPG.VN, VCB.VN, FPT.VN, SSI.VN
          - Commodities/Futures: GC=F (Gold), CL=F (Oil), ES=F (S&P 500 Futures), NQ=F (Nasdaq Futures)
        """
        url = f"{cls.BASE_URL}/{symbol.upper()}?range={range_period}&interval={interval}"
        data = _http_get_json(url)
        
        result = data.get("chart", {}).get("result", [])
        if not result:
            raise ValueError(f"No market data found for symbol {symbol}")
            
        chart = result[0]
        meta = chart.get("meta", {})
        timestamps = chart.get("timestamp", [])
        quote = chart.get("indicators", {}).get("quote", [{}])[0]
        
        opens = quote.get("open", [])
        highs = quote.get("high", [])
        lows = quote.get("low", [])
        closes = quote.get("close", [])
        volumes = quote.get("volume", [])

        candles = []
        for i in range(len(timestamps)):
            # Skip invalid/null data points
            if None in (opens[i], highs[i], lows[i], closes[i]):
                continue
            candles.append({
                "timestamp": int(timestamps[i]) * 1000,
                "open": float(opens[i]),
                "high": float(highs[i]),
                "low": float(lows[i]),
                "close": float(closes[i]),
                "volume": float(volumes[i] if volumes[i] is not None else 0),
                "currency": meta.get("currency", "USD"),
            })
        return candles

    @classmethod
    def get_quote(cls, symbol: str = "AAPL") -> Dict[str, Any]:
        """Fetch current summary quote for a stock/futures symbol."""
        candles = cls.get_history(symbol=symbol, range_period="5d", interval="1d")
        if not candles:
            raise ValueError(f"Could not retrieve quote for {symbol}")
        last_candle = candles[-1]
        prev_candle = candles[-2] if len(candles) > 1 else last_candle
        
        price_change = last_candle["close"] - prev_candle["close"]
        price_change_percent = (price_change / prev_candle["close"]) * 100.0 if prev_candle["close"] != 0 else 0.0

        return {
            "symbol": symbol.upper(),
            "last_price": last_candle["close"],
            "prev_close": prev_candle["close"],
            "price_change": price_change,
            "price_change_percent": price_change_percent,
            "high_price": last_candle["high"],
            "low_price": last_candle["low"],
            "volume": last_candle["volume"],
            "currency": last_candle.get("currency", "USD"),
            "timestamp": last_candle["timestamp"],
        }
