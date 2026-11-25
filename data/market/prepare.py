"""
Prepare Financial Market Datasets for nanoX.
Collects historical market data for Crypto Futures, Stocks, and Index Futures,
computes quantitative technical indicators, generates future-looking trade targets,
and encodes the financial sequence into binary train.bin / val.bin and meta.pkl.

Usage:
  python data/market/prepare.py --symbols BTCUSDT,ETHUSDT,SOLUSDT --market crypto --interval 1h --limit 1000
  python data/market/prepare.py --symbols AAPL,NVDA,SPY,HPG.VN --market stock --interval 1d
"""

import os
import sys
import pickle
import argparse
import numpy as np
from typing import List, Dict, Any

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from market_data.collectors import CryptoCollector, StockCollector
from market_data.indicators import compute_all_indicators, generate_forward_labels

def format_candle_to_token_str(c: Dict[str, Any], symbol: str, interval: str) -> str:
    """Format single candle and indicator readings into structured financial language token string."""
    ret1 = c.get("return_1", 0.0)
    rsi = c.get("rsi14", 50.0)
    macd_h = c.get("macd_hist", 0.0)
    bb_w = c.get("bb_width", 0.0)
    vol_r = c.get("vol_ratio", 1.0)
    action = c.get("target_action", "HOLD")
    ret_target = c.get("target_return", 0.0)

    # Simplified trend tag
    ema7 = c.get("ema7", 0.0)
    ema25 = c.get("ema25", 0.0)
    trend = "UP" if ema7 > ema25 else ("DOWN" if ema7 < ema25 else "FLAT")

    # Quantized token representation
    token_str = (
        f"<|bar|> SYM:{symbol} TF:{interval} "
        f"RET:{ret1:+.2f}% RSI:{rsi:.1f} MACD:{macd_h:+.2f} "
        f"BB:{bb_w:.1f}% VOL:{vol_r:.1f}x TR:{trend} | "
        f"SIGNAL:{action}({ret_target:+.2f}%) <|/bar|>\n"
    )
    return token_str

def prepare_market_data(
    symbols: List[str],
    market: str = "crypto",
    interval: str = "1h",
    limit: int = 1000,
    output_dir: str = os.path.dirname(__file__),
):
    print(f"Bắt đầu thu thập và chuẩn bị dữ liệu thị trường [{market.upper()}]...")
    full_text = []

    for sym in symbols:
        sym = sym.strip().upper()
        if not sym:
            continue
        print(f" -> Thu thập dữ liệu cho: {sym} (Interval: {interval})...")
        try:
            if market == "crypto":
                candles = CryptoCollector.get_klines(
                    symbol=sym,
                    interval=interval,
                    limit=limit,
                    is_futures=True,
                )
            else:
                candles = StockCollector.get_history(
                    symbol=sym,
                    range_period="2y" if interval in ("1d", "1wk") else "3mo",
                    interval=interval,
                )

            if len(candles) < 20:
                print(f"    [Cảnh báo] Bỏ qua {sym} do dữ liệu quá ngắn ({len(candles)} nến).")
                continue

            # Compute indicators & forward targets (horizon=5 bars ahead)
            enriched = compute_all_indicators(candles)
            labeled = generate_forward_labels(enriched, horizon=5, buy_threshold=1.0, sell_threshold=-1.0)

            for c in labeled:
                full_text.append(format_candle_to_token_str(c, sym, interval))

            print(f"    ✓ Đã xử lý {len(labeled)} nến cho {sym}.")
        except Exception as e:
            print(f"    [Lỗi] Không thể tải {sym}: {e}")

    dataset_str = "".join(full_text)
    total_chars = len(dataset_str)
    print(f"\nTổng dung lượng văn bản tài chính thu thập: {total_chars:,} ký tự.")

    if total_chars == 0:
        raise RuntimeError("Không thu thập được dữ liệu nào. Vui lòng kiểm tra lại kết nối hoặc danh sách mã.")

    # Character-level / Subword Vocab builder (Zero dependencies)
    chars = sorted(list(set(dataset_str)))
    vocab_size = len(chars)
    print(f"Bộ từ vựng (Vocab size): {vocab_size} ký tự độc nhất.")

    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    def encode(s):
        return [stoi[c] for c in s]

    # Split 90% train, 10% validation
    n = len(dataset_str)
    train_str = dataset_str[:int(n * 0.9)]
    val_str = dataset_str[int(n * 0.9):]

    train_ids = np.array(encode(train_str), dtype=np.uint16)
    val_ids = np.array(encode(val_str), dtype=np.uint16)

    print(f"Train dataset: {len(train_ids):,} tokens.")
    print(f"Val dataset  : {len(val_ids):,} tokens.")

    # Save binary files
    train_file = os.path.join(output_dir, "train.bin")
    val_file = os.path.join(output_dir, "val.bin")
    meta_file = os.path.join(output_dir, "meta.pkl")

    train_ids.tofile(train_file)
    val_ids.tofile(val_file)

    meta = {
        "vocab_size": vocab_size,
        "itos": itos,
        "stoi": stoi,
        "market": market,
        "symbols": symbols,
        "interval": interval,
    }
    with open(meta_file, "wb") as f:
        pickle.dump(meta, f)

    print(f"✓ Đã lưu thành công:")
    print(f"  - {train_file}")
    print(f"  - {val_file}")
    print(f"  - {meta_file}")

def main():
    parser = argparse.ArgumentParser(description="nanoX Financial Market Dataset Preparer")
    parser.add_argument("--symbols", type=str, default="BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT", help="Comma-separated symbols")
    parser.add_argument("--market", type=str, choices=["crypto", "stock"], default="crypto", help="crypto or stock")
    parser.add_argument("--interval", type=str, default="1h", help="Interval (15m, 1h, 4h, 1d)")
    parser.add_argument("--limit", type=int, default=1000, help="Number of candles per symbol")
    args = parser.parse_args()

    symbol_list = [s.strip() for s in args.symbols.split(",") if s.strip()]
    prepare_market_data(
        symbols=symbol_list,
        market=args.market,
        interval=args.interval,
        limit=args.limit,
    )

if __name__ == "__main__":
    main()
