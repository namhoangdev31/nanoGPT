#!/usr/bin/env python3
"""
nanoX Market Terminal & Analysis Tool.
CLI for real-time market data collection, multi-factor quantitative analysis,
and actionable trading setup generation for Crypto, Stocks, and Futures.

Usage examples:
  python analyze.py --symbol BTCUSDT --market crypto --futures
  python analyze.py --symbol ETHUSDT --interval 15m --futures
  python analyze.py --symbol AAPL --market stock
  python analyze.py --symbol HPG.VN --market stock
  python analyze.py --symbol GC=F --market stock   # Gold Futures
"""

import sys
import argparse
from typing import Dict, Any

from market_data import CryptoCollector, StockCollector, MarketAnalyzer

# ANSI Color Codes
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"

def format_action(action: str) -> str:
    if "BUY" in action:
        return f"{GREEN}{BOLD}{action}{RESET}"
    elif "SELL" in action:
        return f"{RED}{BOLD}{action}{RESET}"
    return f"{YELLOW}{BOLD}{action}{RESET}"

def print_dashboard(analysis: Dict[str, Any], quote_info: Dict[str, Any]):
    symbol = analysis["symbol"]
    action = analysis["action"]
    confidence = analysis["confidence"]
    plan = analysis["trading_plan"]
    ind = analysis["indicators"]

    price_change_pct = quote_info.get("price_change_percent", 0.0)
    change_color = GREEN if price_change_pct >= 0 else RED
    change_str = f"{change_color}{price_change_pct:+.2f}%{RESET}"

    currency = quote_info.get("currency", "USD")

    print("\n" + "=" * 68)
    print(f" {CYAN}{BOLD}nanoX QUANT FINANCIAL TERMINAL{RESET} | Symbol: {BOLD}{symbol}{RESET}")
    print("=" * 68)

    print(f" Giá hiện tại: {BOLD}{analysis['close_price']:,.4f}{RESET} {currency} ({change_str})")
    print(f" Trạng thái xu hướng : {BOLD}{analysis['trend_regime']}{RESET}")
    print(f" Động lượng (RSI)    : {BOLD}{analysis['momentum_regime']}{RESET} (RSI14 = {ind['rsi14']:.2f})")
    print(f" Biến động (BB)      : {BOLD}{analysis['volatility_regime']}{RESET} (Độ rộng BB = {ind['bb_width']:.2f}%)")

    print("\n" + "-" * 68)
    print(f" {BOLD}KẾT QUẢ ĐỊNH HƯỚNG & TÍN HIỆU GIAO DỊCH:{RESET}")
    print(f" -> Khuyến nghị hành động : {format_action(action)}")
    print(f" -> Độ tin cậy thuật toán: {BOLD}{confidence}{RESET} (Điểm tổng hợp: {analysis['score']}/100)")
    print("-" * 68)

    print(f"\n {BOLD}KẾ HOẠCH QUẢN TRỊ RỦI RO & VÀO LỆNH (DỰA TRÊN ATR):{RESET}")
    print(f"  • Điểm vào (Entry)        : {plan['entry_price']:,.4f} {currency}")
    print(f"  • Cắt lỗ (Stop Loss)      : {RED}{plan['stop_loss']:,.4f} ({plan['risk_percent']}){RESET}")
    print(f"  • Chốt lời 1 (TP 1)       : {GREEN}{plan['take_profit_1']:,.4f}{RESET}")
    print(f"  • Chốt lời 2 (TP 2)       : {GREEN}{plan['take_profit_2']:,.4f} ({plan['target_reward_percent']}){RESET}")
    print(f"  • Tỷ lệ Lợi nhuận/Rủi ro  : {BOLD}{plan['risk_reward_ratio']}{RESET}")

    print(f"\n {BOLD}CHỈ SỐ KỸ THUẬT CHI TIẾT:{RESET}")
    print(f"  EMA7: {ind['ema7']:,.4f} | EMA25: {ind['ema25']:,.4f} | EMA99: {ind['ema99']:,.4f}")
    print(f"  MACD Hist: {ind['macd_hist']:+.4f} | ATR(14): {ind['atr14']:,.4f} | Vol Ratio: {ind['vol_ratio']:.2f}x")

    if analysis["futures_notes"]:
        print(f"\n {BOLD}THÔNG TIN HỢP ĐỒNG TƯƠNG LAI (FUTURES SENTIMENT):{RESET}")
        for note in analysis["futures_notes"]:
            print(f"  * {note}")

    if analysis["factors"]:
        print(f"\n {BOLD}CÁC YẾU TỐ LUẬN ĐIỂM THỊ TRƯỜNG:{RESET}")
        for f in analysis["factors"]:
            print(f"  ✓ {f}")

    print("=" * 68 + "\n")

def main():
    parser = argparse.ArgumentParser(description="nanoX Financial Market Scanner & Analyzer")
    parser.add_argument("--symbol", type=str, default="BTCUSDT", help="Ticker symbol (e.g. BTCUSDT, ETHUSDT, AAPL, HPG.VN, GC=F)")
    parser.add_argument("--market", type=str, choices=["crypto", "stock"], default="crypto", help="Market type: crypto or stock")
    parser.add_argument("--interval", type=str, default="1h", help="Interval: 15m, 1h, 4h, 1d (for crypto) or 1h, 1d (for stock)")
    parser.add_argument("--futures", action="store_true", help="Use Perpetual Futures endpoint for crypto")
    parser.add_argument("--limit", type=int, default=150, help="Number of candles to fetch")

    args = parser.parse_args()
    symbol = args.symbol.upper()

    print(f"Đang thu thập dữ liệu thị trường cho {BOLD}{symbol}{RESET}...")

    quote_info = {}
    if args.market == "crypto":
        candles = CryptoCollector.get_klines(
            symbol=symbol,
            interval=args.interval,
            limit=args.limit,
            is_futures=args.futures,
        )
        stats = CryptoCollector.get_24h_stats(symbol=symbol, is_futures=args.futures)
        quote_info = {
            "price_change_percent": stats["price_change_percent"],
            "currency": "USDT",
        }

        fr = None
        oi = None
        if args.futures:
            try:
                fr_list = CryptoCollector.get_funding_rate(symbol=symbol, limit=1)
                fr = fr_list[0]["funding_rate"] if fr_list else None
            except Exception:
                pass
            try:
                oi_data = CryptoCollector.get_open_interest(symbol=symbol)
                oi = oi_data.get("open_interest")
            except Exception:
                pass

        analysis = MarketAnalyzer.analyze_asset(
            candles=candles,
            symbol=symbol,
            is_futures=args.futures,
            funding_rate=fr,
            open_interest=oi,
        )
    else:
        # Stock market
        range_period = "6mo" if args.interval in ("1d", "1wk") else "1mo"
        candles = StockCollector.get_history(
            symbol=symbol,
            range_period=range_period,
            interval=args.interval,
        )
        quote = StockCollector.get_quote(symbol=symbol)
        quote_info = {
            "price_change_percent": quote["price_change_percent"],
            "currency": quote.get("currency", "USD"),
        }
        analysis = MarketAnalyzer.analyze_asset(
            candles=candles,
            symbol=symbol,
            is_futures=False,
        )

    print_dashboard(analysis, quote_info)

if __name__ == "__main__":
    main()
