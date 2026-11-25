use anyhow::{Context, Result};
use ev::EVTokenizer;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

fn main() -> Result<()> {
    println!("[*] Động cơ chuẩn bị dữ liệu Model E.V. (Pure Rust, Qwen2.5 Tokenizer)");
    let tokenizer = EVTokenizer::new()?;

    let raw_dir = Path::new("data/raw");
    let stream_dir = Path::new("data/stream");
    if !raw_dir.exists() {
        fs::create_dir_all(raw_dir)?;
    }
    if !stream_dir.exists() {
        fs::create_dir_all(stream_dir)?;
    }

    let mut combined_text = String::new();
    let entries = fs::read_dir(raw_dir).context("Failed to read data/raw directory")?;

    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
            if ext == "txt" || ext == "jsonl" {
                println!("    -> Đọc tệp: {:?}", path.file_name().unwrap());
                let content = fs::read_to_string(&path)
                    .with_context(|| format!("Failed to read file: {:?}", path))?;
                combined_text.push_str(&content);
                combined_text.push_str("\n\n");
            }
        }
    }

    if combined_text.trim().is_empty() {
        println!("[i] Thư mục data/raw trống. Hệ thống đang dùng luồng cào tự động trực tuyến vào data/stream/stream.bin");
        return Ok(());
    }

    println!("[*] Đang mã hóa BPE Model E.V. (vocab {})...", tokenizer.vocab_size());
    let tokens = tokenizer.encode(&combined_text);
    let total_tokens = tokens.len();
    println!("    Tổng số token chuẩn bị: {}", total_tokens);

    let stream_path = stream_dir.join("stream.bin");
    write_tokens_binary(&stream_path, &tokens)?;

    println!("[✓] Đã tạo thành công dữ liệu nhị phân (u32 LE Binary Tokens):");
    println!("    -> Stream Output: {:?} ({} tokens)", stream_path, tokens.len());

    Ok(())
}

fn write_tokens_binary(path: &Path, tokens: &[u32]) -> Result<()> {
    let mut file = File::create(path).with_context(|| format!("Failed to create {:?}", path))?;
    for &tok in tokens {
        file.write_all(&tok.to_le_bytes())?;
    }
    file.flush()?;
    Ok(())
}
