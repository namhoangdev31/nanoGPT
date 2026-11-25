# 🦀 Model E.V. — 100% Pure Rust AI Architecture

> **E.V.** là hệ thống mạng nơ-ron Transformer **~1.015 Tỷ tham số (1B Parameters)** được xây dựng và triển khai **hoàn toàn 100% bằng ngôn ngữ Rust**, phục vụ làm **Trợ lý Lập trình & Đồng hành Công việc (Coding & Personal Co-Pilot)**.
> 
> *Không runtime Python, không dependencies C++ LibTorch cồng kềnh — toàn bộ pipeline từ tiền xử lý dữ liệu, tokenize, huấn luyện đến suy luận đều chạy trên nền tảng Rust và Candle.*

---

## 📁 Cấu trúc dự án (Pure Rust)

```
.
├── Cargo.toml              # Quản lý dependencies (Candle, tiktoken-rs, clap, anyhow)
├── data/
│   └── ev/
│       ├── ev_dataset.txt  # Bộ dữ liệu mẫu: Coding, SQL, Git, Linux, Docker, Debugging
│       ├── train.bin       # Tập token huấn luyện nhị phân
│       └── val.bin         # Tập token kiểm thử nhị phân
├── out-ev/
│   ├── config.json         # Cấu hình siêu tham số của Model E.V. 1B
│   └── model.safetensors   # Trọng số SafeTensors nạp zero-copy
└── src/
    ├── lib.rs              # Thư viện core exports
    ├── model.rs            # Kiến trúc Transformer Model E.V. 1B thuần Rust (Candle)
    ├── tokenizer.rs        # BPE Tokenizer Model E.V. thuần Rust (tiktoken-rs)
    ├── main.rs             # CLI tương tác thời gian thực với E.V.
    └── bin/
        ├── prepare.rs      # Tiền xử lý & mã hóa dữ liệu thành binary tokens
        ├── train.rs        # Engine huấn luyện Transformer + AdamW bằng Rust
        └── bench.rs        # Công cụ đo benchmark tốc độ & độ trễ
```

---

## ⚡ Thông số kỹ thuật Model E.V. 1B

* **Kiến trúc:** Decoder-only Transformer (Causal Self-Attention)
* **Số lớp (Layers):** `24`
* **Số đầu chú ý (Attention Heads):** `16`
* **Độ rộng ẩn (Hidden Dimension):** `1792`
* **Độ dài ngữ cảnh (Context Window):** `256` tokens
* **Từ vựng (Vocab):** `50,257` tokens (Model E.V. BPE)
* **Tổng số tham số:** **`1,014,988,800` (~1.015B parameters)**
* **Định dạng trọng số:** `SafeTensors` (BF16 / FP32)
* **Dung lượng file thực thi:** Chỉ **~8.0 MB**!

---

## 🚀 Hướng dẫn sử dụng nhanh

### 1. Biên dịch toàn bộ dự án
```bash
cargo build --release
```

### 2. Tiền xử lý dữ liệu huấn luyện (Data Preparation)
Thêm các đoạn code hoặc dữ liệu hội thoại vào `data/ev/ev_dataset.txt`, sau đó chạy:
```bash
cargo run --release --bin prepare
```

### 3. Huấn luyện Model E.V. bằng Rust (Training Engine)
Chạy engine huấn luyện trực tiếp bằng Rust (hỗ trợ AdamW optimizer và tự động lưu `model.safetensors`):
```bash
# Huấn luyện 500 bước:
cargo run --release --bin train -- --iters 500 --lr 0.0003
```

### 4. Trò chuyện & Hỏi đáp Code với E.V. (CLI Chat)

* **Mở phiên chat tương tác:**
  ```bash
  cargo run --release
  # hoặc chạy trực tiếp binary:
  ./target/release/ev
  ```

* **Hỏi nhanh một lệnh Linux hoặc câu hỏi kỹ thuật:**
  ```bash
  ./target/release/ev "Làm sao để tìm và kill tiến trình đang chiếm port 8080 trên Linux?"
  ```

### 5. Đo benchmark tốc độ suy luận
```bash
cargo run --release --bin bench -- --tokens 50
```
