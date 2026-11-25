"""
Market Analysis and Trading Decision Engine for nanoX.
Combines quantitative multi-factor signals (Trend, Momentum, Volatility, Volume, Futures Sentiment)
to produce explainable market regime analysis and actionable trading plans.
"""

from typing import Dict, Any, List, Optional
from market_data.indicators import compute_all_indicators

class MarketAnalyzer:
    """Quantitative & Algorithmic Market Analyzer."""

    @staticmethod
    def analyze_asset(
        candles: List[Dict[str, Any]],
        symbol: str = "BTCUSDT",
        is_futures: bool = False,
        funding_rate: Optional[float] = None,
        open_interest: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Perform comprehensive technical and regime analysis on candle data."""
        if len(candles) < 15:
            raise ValueError(f"Insufficient candle history ({len(candles)}) for analysis (minimum 15 candles required).")

        enriched = compute_all_indicators(candles)
        last = enriched[-1]
        prev = enriched[-2]

        close = last["close"]
        ema7 = last["ema7"]
        ema25 = last["ema25"]
        ema99 = last["ema99"]
        rsi = last["rsi14"]
        macd_hist = last["macd_hist"]
        prev_macd_hist = prev["macd_hist"]
        bb_width = last["bb_width"]
        atr = last["atr14"]
        vol_ratio = last["vol_ratio"]

        score = 0
        factors = []

        # 1. Trend Analysis (Weight: 35%)
        trend_state = "NEUTRAL"
        if ema7 > ema25 > ema99 and close > ema7:
            score += 35
            trend_state = "STRONG_BULLISH"
            factors.append("Cấu trúc xu hướng tăng mạnh: Giá > EMA7 > EMA25 > EMA99.")
        elif ema7 > ema25:
            score += 20
            trend_state = "BULLISH"
            factors.append("Xu hướng ngắn hạn tăng: EMA7 nằm trên EMA25.")
        elif ema7 < ema25 < ema99 and close < ema7:
            score -= 35
            trend_state = "STRONG_BEARISH"
            factors.append("Cấu trúc xu hướng giảm mạnh: Giá < EMA7 < EMA25 < EMA99.")
        elif ema7 < ema25:
            score -= 20
            trend_state = "BEARISH"
            factors.append("Xu hướng ngắn hạn giảm: EMA7 nằm dưới EMA25.")
        else:
            factors.append("Thị trường đi ngang / dao động tích lũy (Sideway).")

        # 2. Momentum & Oscillator (Weight: 30%)
        momentum_state = "NEUTRAL"
        if rsi < 30:
            score += 20
            momentum_state = "OVERSOLD"
            factors.append(f"RSI({rsi:.1f}) vùng quá bán (Oversold), tiềm năng phục hồi.")
        elif rsi > 70:
            score -= 20
            momentum_state = "OVERBOUGHT"
            factors.append(f"RSI({rsi:.1f}) vùng quá mua (Overbought), rủi ro điều chỉnh.")
        elif 50 <= rsi <= 65:
            score += 10
            momentum_state = "BULLISH_MOMENTUM"
            factors.append(f"RSI({rsi:.1f}) duy trì động lượng tăng lành mạnh.")
        elif 35 <= rsi < 50:
            score -= 10
            momentum_state = "BEARISH_MOMENTUM"
            factors.append(f"RSI({rsi:.1f}) động lượng suy yếu dưới mức cân bằng 50.")

        # MACD Histogram change
        if macd_hist > 0 and macd_hist > prev_macd_hist:
            score += 10
            factors.append("MACD Histogram dương và đang mở rộng gia tăng đà tăng.")
        elif macd_hist < 0 and macd_hist < prev_macd_hist:
            score -= 10
            factors.append("MACD Histogram âm và tiếp tục dốc xuống gia tăng đà giảm.")
        elif macd_hist > 0 and macd_hist <= prev_macd_hist:
            factors.append("MACD Histogram dương nhưng đang co hẹp (đà tăng chậm lại).")
        elif macd_hist < 0 and macd_hist >= prev_macd_hist:
            factors.append("MACD Histogram âm nhưng bắt đầu co hẹp (áp lực bán suy giảm).")

        # 3. Volatility & Volume (Weight: 20%)
        vol_state = "NORMAL"
        if bb_width < 4.0:
            vol_state = "SQUEEZE"
            factors.append(f"Dải Bollinger Bands thu hẹp mạnh (Bandwidth={bb_width:.1f}%), cảnh báo sắp có biến động giá bùng nổ.")
        elif bb_width > 12.0:
            vol_state = "HIGH_EXPANSION"
            factors.append(f"Dải Bollinger Bands mở rộng lớn (Bandwidth={bb_width:.1f}%), biến động thị trường đang ở mức cao.")

        if vol_ratio >= 1.8:
            factors.append(f"Khối lượng giao dịch đột biến gấp {vol_ratio:.1f}x so với trung bình 20 phiên.")
        elif vol_ratio < 0.6:
            factors.append(f"Khối lượng giao dịch thấp ({vol_ratio:.1f}x trung bình), thanh khoản trầm lắng.")

        # 4. Futures Metrics (Weight: 15%)
        futures_notes = []
        if is_futures and funding_rate is not None:
            annual_rate = funding_rate * 3 * 365 * 100.0
            if funding_rate > 0.0003:  # > 0.03% per 8h
                score -= 15
                futures_notes.append(f"Funding rate rất cao ({funding_rate*100:.3f}% / 8h, quy năm ~{annual_rate:.1f}%): Phe Long đang quá đông, rủi ro Long Squeeze.")
            elif funding_rate < -0.0001:
                score += 15
                futures_notes.append(f"Funding rate âm ({funding_rate*100:.3f}% / 8h): Phe Short chiếm ưu thế, tiềm năng Short Squeeze.")
            else:
                futures_notes.append(f"Funding rate cân bằng ({funding_rate*100:.4f}% / 8h).")

        if is_futures and open_interest is not None:
            futures_notes.append(f"Open Interest hiện tại: {open_interest:,.0f} contracts.")

        # Determine Final Action & Confidence
        # score is between -100 and +100
        score = max(-100, min(100, score))
        confidence = abs(score)

        if score >= 40:
            action = "STRONG BUY"
        elif score >= 15:
            action = "BUY"
        elif score <= -40:
            action = "STRONG SELL"
        elif score <= -15:
            action = "SELL"
        else:
            action = "HOLD / QUAN SÁT"

        # Trade Plan Calculation (Based on ATR for optimal Risk/Reward)
        entry_price = close
        if action in ("BUY", "STRONG BUY"):
            stop_loss = round(entry_price - 1.5 * atr, 4)
            take_profit_1 = round(entry_price + 1.5 * atr, 4)
            take_profit_2 = round(entry_price + 3.0 * atr, 4)
            risk_pct = round(((entry_price - stop_loss) / entry_price) * 100.0, 2)
            reward_pct = round(((take_profit_2 - entry_price) / entry_price) * 100.0, 2)
        elif action in ("SELL", "STRONG SELL"):
            stop_loss = round(entry_price + 1.5 * atr, 4)
            take_profit_1 = round(entry_price - 1.5 * atr, 4)
            take_profit_2 = round(entry_price - 3.0 * atr, 4)
            risk_pct = round(((stop_loss - entry_price) / entry_price) * 100.0, 2)
            reward_pct = round(((entry_price - take_profit_2) / entry_price) * 100.0, 2)
        else:
            stop_loss = round(entry_price - 1.5 * atr, 4)
            take_profit_1 = round(entry_price + 1.5 * atr, 4)
            take_profit_2 = round(entry_price + 3.0 * atr, 4)
            risk_pct = round(1.5 * atr / entry_price * 100.0, 2)
            reward_pct = round(3.0 * atr / entry_price * 100.0, 2)

        return {
            "symbol": symbol.upper(),
            "close_price": close,
            "score": score,
            "action": action,
            "confidence": f"{confidence}%",
            "trend_regime": trend_state,
            "momentum_regime": momentum_state,
            "volatility_regime": vol_state,
            "indicators": {
                "rsi14": rsi,
                "ema7": ema7,
                "ema25": ema25,
                "ema99": ema99,
                "macd_hist": macd_hist,
                "atr14": atr,
                "bb_width": bb_width,
                "vol_ratio": vol_ratio,
            },
            "factors": factors,
            "futures_notes": futures_notes,
            "trading_plan": {
                "entry_price": entry_price,
                "stop_loss": stop_loss,
                "take_profit_1": take_profit_1,
                "take_profit_2": take_profit_2,
                "risk_percent": f"-{risk_pct}%",
                "target_reward_percent": f"+{reward_pct}%",
                "risk_reward_ratio": "1 : 2.0",
            }
        }
