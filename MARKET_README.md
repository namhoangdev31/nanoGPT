# nanoX Financial & Quant Intelligence Module

Phân hệ mở rộng của **nanoX** dành riêng cho phân tích định lượng, thu thập dữ liệu và huấn luyện mô hình dự đoán xu hướng cho thị trường **Crypto, Cổ phiếu (Stock) và Hợp đồng tương lai (Futures)**.

---

## 1. Kiến Trúc & Luồng Dữ Liệu

```
           [Nguồn Dữ Liệu Thị Trường]
    (Binance Spot / Futures, Yahoo Finance, VNStock)
                       │
                       ▼
           [market_data/collectors.py]
  (Thu thập OHLCV, Funding Rate, Open Interest, 24h Ticker)
                       │
                       ▼
           [market_data/indicators.py]
  (Tính toán RSI, MACD, Bollinger Bands, ATR, Stoch, Volume Ratio)
        ┌──────────────┴──────────────┐
        ▼                             ▼
[market_data/analyzer.py]    [data/market/prepare.py]
(Phân tích đa nhân tố &      (Token hóa chuỗi tài chính sang
 sinh kế hoạch giao dịch)      train.bin / val.bin / meta.pkl)
        │                             │
        ▼                             ▼
[analyze.py - CLI Terminal]   [train.py - Core Engine]
(Giao diện dòng lệnh live)    (Huấn luyện Transformer)
                                      │
                                      ▼
                             [sample.py / Checkpoint]
                             (Dự đoán tín hiệu giao dịch)
```

---

## 2. Các Thành Phần Chính

| Thành phần | Đường dẫn | Chức năng |
| :--- | :--- | :--- |
| **Collector** | [market_data/collectors.py](file:///home/lkct-lee-park/var/nanoX/market_data/collectors.py) | Thu thập dữ liệu Crypto (Binance Spot & Perpetual Futures) và Cổ phiếu (Mỹ, VN, Hàng hóa, Chỉ số). |
| **Indicators** | [market_data/indicators.py](file:///home/lkct-lee-park/var/nanoX/market_data/indicators.py) | Động cơ tính toán chỉ số kỹ thuật thuần NumPy (Trend, Momentum, Volatility, Volume, Forward Return). |
| **Analyzer** | [market_data/analyzer.py](file:///home/lkct-lee-park/var/nanoX/market_data/analyzer.py) | Phân tích chế độ thị trường (Regime), tâm lý phái sinh (Futures Sentiment) và sinh kế hoạch giao dịch (Entry, SL, TP). |
| **Terminal Tool** | [analyze.py](file:///home/lkct-lee-park/var/nanoX/analyze.py) | Công cụ dòng lệnh CLI hiển thị bảng điều khiển tài chính thời gian thực. |
| **Data Preparer** | [data/market/prepare.py](file:///home/lkct-lee-park/var/nanoX/data/market/prepare.py) | Tự động tải dữ liệu theo rổ tài sản, gắn nhãn tương lai và đóng gói thành file nhị phân `train.bin`, `val.bin`. |
| **Training Configs** | [config/train_market_futures.py](file:///home/lkct-lee-park/var/nanoX/config/train_market_futures.py) | Cấu hình siêu tham số huấn luyện mô hình tài chính với nanoX. |

---

## 3. Hướng Dẫn Sử Dụng Nhanh

### 3.1. Phân Tích Thị Trường Trực Tiếp (CLI Terminal)
Sử dụng công cụ `analyze.py` để quét và phân tích xu hướng thị trường ngay lập tức mà không cần cài đặt thêm phần mềm phức tạp:

```bash
# 1. Phân tích Crypto Perpetual Futures (Bitcoin, khung 1 giờ kèm Funding Rate & Open Interest)
python analyze.py --symbol BTCUSDT --market crypto --futures --interval 1h

# 2. Phân tích Crypto Ethereum khung 15 phút
python analyze.py --symbol ETHUSDT --market crypto --futures --interval 15m

# 3. Phân tích Cổ phiếu Mỹ (Nvidia, Apple, Tesla)
python analyze.py --symbol NVDA --market stock
python analyze.py --symbol AAPL --market stock

# 4. Phân tích Cổ phiếu Việt Nam (Hòa Phát, Vietcombank, FPT)
python analyze.py --symbol HPG.VN --market stock
python analyze.py --symbol VCB.VN --market stock

# 5. Phân tích Hợp đồng tương lai Vàng thế giới (Gold Futures)
python analyze.py --symbol GC=F --market stock
```

### 3.2. Chuẩn Bị Bộ Dữ Liệu Huấn Luyện (Data Preparation)
Thu thập dữ liệu lịch sử và đóng gói thành định dạng bộ nhớ ánh xạ (`np.memmap`) siêu tốc độ của nanoX:

```bash
# Chuẩn bị dữ liệu cho rổ Crypto Futures (BTC, ETH, SOL, BNB khung 1h, 1000 nến mỗi mã):
python data/market/prepare.py --symbols BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT --market crypto --interval 1h --limit 1000

# Hoặc chuẩn bị dữ liệu cổ phiếu:
python data/market/prepare.py --symbols AAPL,NVDA,SPY,HPG.VN --market stock --interval 1d
```
Quá trình này sẽ tạo ra:
- `data/market/train.bin`: Dữ liệu huấn luyện dạng nhị phân uint16.
- `data/market/val.bin`: Dữ liệu kiểm thử.
- `data/market/meta.pkl`: Bảng từ điển và siêu dữ liệu thị trường.

### 3.3. Huấn Luyện Mô Hình nanoX Trên Dữ Liệu Thị Trường
Khi môi trường có GPU (hoặc trên CPU):

```bash
# Huấn luyện trên GPU:
python train.py config/train_market_futures.py

# Huấn luyện trên CPU (nếu GPU đang bận):
python train.py config/train_market_futures.py --device=cpu --compile=False
```

### 3.4. Sinh Dự Đoán Tín Hiệu Giao Dịch
```bash
python sample.py --out_dir=out-market-futures --start="<|bar|> SYM:BTCUSDT TF:1h"
```
Mô hình sẽ tự động suy luận tiếp chuỗi trạng thái thị trường và sinh ra nhãn hành động `SIGNAL:BUY` / `SELL` / `HOLD` kèm theo tỷ lệ lợi nhuận kỳ vọng.

---

## 4. Quản Trị Rủi Ro & Cơ Chế Định Vị Lệnh

Mọi tín hiệu giao dịch đều được tích hợp công thức quản trị vốn và tỷ lệ Lợi nhuận / Rủi ro ($R:R = 1:2.0$) dựa trên độ biến động thực tế (Average True Range - ATR):
* **Lệnh Mua (BUY / Long):**
  $$\text{Stop Loss} = \text{Entry} - 1.5 \times \text{ATR}_{14}$$
  $$\text{Take Profit 1} = \text{Entry} + 1.5 \times \text{ATR}_{14}$$
  $$\text{Take Profit 2} = \text{Entry} + 3.0 \times \text{ATR}_{14}$$
* **Lệnh Bán (SELL / Short):**
  $$\text{Stop Loss} = \text{Entry} + 1.5 \times \text{ATR}_{14}$$
  $$\text{Take Profit 1} = \text{Entry} - 1.5 \times \text{ATR}_{14}$$
  $$\text{Take Profit 2} = \text{Entry} - 3.0 \times \text{ATR}_{14}$$
