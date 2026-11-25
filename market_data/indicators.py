"""
Technical Indicators Engine for nanoX Market Data.
Pure Python & NumPy implementation of key quantitative & technical features:
- Trend: SMA, EMA, MACD, Moving Average Crossovers
- Momentum: RSI, Stochastic Oscillator
- Volatility: Bollinger Bands, ATR, Rolling Standard Deviation
- Volume: Volume Moving Average, Volume Ratio, VWAP
- Labels: Future Forward Returns, Directional Labels (BUY, HOLD, SELL)
"""

import math
from typing import List, Dict, Any, Tuple

def compute_sma(values: List[float], period: int) -> List[float]:
    """Compute Simple Moving Average."""
    n = len(values)
    sma = [0.0] * n
    if n < period:
        return [values[-1] if values else 0.0] * n
    
    current_sum = sum(values[:period])
    sma[period - 1] = current_sum / period
    for i in range(period, n):
        current_sum += values[i] - values[i - period]
        sma[i] = current_sum / period
    
    # Backfill earlier values
    for i in range(period - 1):
        sma[i] = sma[period - 1]
    return sma

def compute_ema(values: List[float], period: int) -> List[float]:
    """Compute Exponential Moving Average."""
    n = len(values)
    if n == 0:
        return []
    ema = [0.0] * n
    multiplier = 2.0 / (period + 1)
    
    # Initialize with SMA of first period or first element
    if n < period:
        seed = sum(values) / n
        ema[0] = seed
        for i in range(1, n):
            ema[i] = (values[i] - ema[i-1]) * multiplier + ema[i-1]
        return ema
        
    seed = sum(values[:period]) / period
    ema[period - 1] = seed
    for i in range(period):
        ema[i] = seed
        
    for i in range(period, n):
        ema[i] = (values[i] - ema[i - 1]) * multiplier + ema[i - 1]
    return ema

def compute_rsi(closes: List[float], period: int = 14) -> List[float]:
    """Compute Relative Strength Index (Wilder's RSI)."""
    n = len(closes)
    rsi = [50.0] * n
    if n <= period:
        return rsi

    gains = [0.0] * n
    losses = [0.0] * n
    for i in range(1, n):
        diff = closes[i] - closes[i - 1]
        if diff > 0:
            gains[i] = diff
        else:
            losses[i] = -diff

    avg_gain = sum(gains[1:period + 1]) / period
    avg_loss = sum(losses[1:period + 1]) / period

    if avg_loss == 0:
        rsi[period] = 100.0
    else:
        rs = avg_gain / avg_loss
        rsi[period] = 100.0 - (100.0 / (1.0 + rs))

    for i in range(period + 1, n):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0:
            rsi[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi[i] = 100.0 - (100.0 / (1.0 + rs))

    for i in range(period):
        rsi[i] = rsi[period]
    return rsi

def compute_macd(
    closes: List[float],
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
) -> Tuple[List[float], List[float], List[float]]:
    """Compute MACD line, Signal line, and MACD Histogram."""
    n = len(closes)
    if n == 0:
        return [], [], []

    ema_fast = compute_ema(closes, fast_period)
    ema_slow = compute_ema(closes, slow_period)
    macd_line = [f - s for f, s in zip(ema_fast, ema_slow)]
    signal_line = compute_ema(macd_line, signal_period)
    histogram = [m - s for m, s in zip(macd_line, signal_line)]
    return macd_line, signal_line, histogram

def compute_bollinger_bands(
    closes: List[float],
    period: int = 20,
    num_std: float = 2.0,
) -> Tuple[List[float], List[float], List[float], List[float]]:
    """Compute Bollinger Bands: Upper, Middle, Lower, and Bandwidth."""
    n = len(closes)
    middle = compute_sma(closes, period)
    upper = [0.0] * n
    lower = [0.0] * n
    bandwidth = [0.0] * n

    for i in range(n):
        start = max(0, i - period + 1)
        window = closes[start:i + 1]
        m = middle[i]
        variance = sum((x - m) ** 2 for x in window) / len(window)
        std = math.sqrt(variance)
        upper[i] = m + num_std * std
        lower[i] = m - num_std * std
        bandwidth[i] = ((upper[i] - lower[i]) / m * 100.0) if m != 0 else 0.0

    return upper, middle, lower, bandwidth

def compute_atr(highs: List[float], lows: List[float], closes: List[float], period: int = 14) -> List[float]:
    """Compute Average True Range (ATR)."""
    n = len(closes)
    if n == 0:
        return []
    tr = [0.0] * n
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        hl = highs[i] - lows[i]
        hc = abs(highs[i] - closes[i - 1])
        lc = abs(lows[i] - closes[i - 1])
        tr[i] = max(hl, hc, lc)

    atr = compute_ema(tr, period)
    return atr

def compute_stochastic(
    highs: List[float],
    lows: List[float],
    closes: List[float],
    k_period: int = 14,
    d_period: int = 3,
) -> Tuple[List[float], List[float]]:
    """Compute Stochastic Oscillator (%K and %D)."""
    n = len(closes)
    k = [50.0] * n
    for i in range(n):
        start = max(0, i - k_period + 1)
        h_max = max(highs[start:i + 1])
        l_min = min(lows[start:i + 1])
        rng = h_max - l_min
        if rng > 0:
            k[i] = ((closes[i] - l_min) / rng) * 100.0
        else:
            k[i] = 50.0
    d = compute_sma(k, d_period)
    return k, d

def compute_all_indicators(candles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Enrich raw candles list with full suite of technical indicators."""
    n = len(candles)
    if n == 0:
        return []

    closes = [c["close"] for c in candles]
    highs = [c["high"] for c in candles]
    lows = [c["low"] for c in candles]
    volumes = [c["volume"] for c in candles]

    # Trend
    ema7 = compute_ema(closes, 7)
    ema25 = compute_ema(closes, 25)
    ema99 = compute_ema(closes, 99)
    macd, macd_signal, macd_hist = compute_macd(closes)

    # Momentum
    rsi14 = compute_rsi(closes, 14)
    stoch_k, stoch_d = compute_stochastic(highs, lows, closes)

    # Volatility
    bb_upper, bb_mid, bb_lower, bb_width = compute_bollinger_bands(closes)
    atr14 = compute_atr(highs, lows, closes)

    # Volume
    vol_sma20 = compute_sma(volumes, 20)

    # Enrich candles
    enriched = []
    for i in range(n):
        c = dict(candles[i])
        close_p = closes[i]
        c["ema7"] = round(ema7[i], 4)
        c["ema25"] = round(ema25[i], 4)
        c["ema99"] = round(ema99[i], 4)
        c["rsi14"] = round(rsi14[i], 2)
        c["macd"] = round(macd[i], 4)
        c["macd_signal"] = round(macd_signal[i], 4)
        c["macd_hist"] = round(macd_hist[i], 4)
        c["bb_upper"] = round(bb_upper[i], 4)
        c["bb_mid"] = round(bb_mid[i], 4)
        c["bb_lower"] = round(bb_lower[i], 4)
        c["bb_width"] = round(bb_width[i], 2)
        c["atr14"] = round(atr14[i], 4)
        c["stoch_k"] = round(stoch_k[i], 2)
        c["stoch_d"] = round(stoch_d[i], 2)
        c["vol_ratio"] = round(volumes[i] / (vol_sma20[i] + 1e-8), 2)
        
        # 1-bar log return
        if i > 0 and closes[i-1] > 0:
            c["return_1"] = round((close_p - closes[i-1]) / closes[i-1] * 100.0, 3)
        else:
            c["return_1"] = 0.0

        enriched.append(c)

    return enriched

def generate_forward_labels(
    candles: List[Dict[str, Any]],
    horizon: int = 5,
    buy_threshold: float = 1.0,
    sell_threshold: float = -1.0,
) -> List[Dict[str, Any]]:
    """
    Generate target labels for training:
    - target_return: % return after `horizon` bars.
    - target_action: 'BUY' (1), 'HOLD' (0), 'SELL' (2) based on thresholds.
    """
    n = len(candles)
    for i in range(n):
        if i + horizon < n:
            curr_c = candles[i]["close"]
            future_c = candles[i + horizon]["close"]
            ret = ((future_c - curr_c) / curr_c) * 100.0
            candles[i]["target_return"] = round(ret, 3)
            if ret >= buy_threshold:
                candles[i]["target_action"] = "BUY"
                candles[i]["target_label"] = 1
            elif ret <= sell_threshold:
                candles[i]["target_action"] = "SELL"
                candles[i]["target_label"] = 2
            else:
                candles[i]["target_action"] = "HOLD"
                candles[i]["target_label"] = 0
        else:
            candles[i]["target_return"] = 0.0
            candles[i]["target_action"] = "HOLD"
            candles[i]["target_label"] = 0
    return candles
