use anyhow::Result;
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use clap::Parser;
use ev::{
    load_config, EVTokenizer, EVTransformer, DEFAULT_CONFIG_PATH, DEFAULT_PRETRAINED_PATH,
};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(author, version, about = "Model E.V. — Pure Rust Performance Benchmark")]
struct BenchArgs {
    /// Number of tokens to generate for benchmark
    #[arg(long, default_value_t = 100)]
    tokens: usize,

    /// Path to model weights
    #[arg(long, default_value = "out-ev/model.safetensors")]
    weights: PathBuf,

    /// Force running on CPU
    #[arg(long)]
    cpu: bool,
}

fn main() -> Result<()> {
    let args = BenchArgs::parse();
    let device = if args.cpu {
        Device::Cpu
    } else {
        #[cfg(feature = "cuda")]
        {
            if candle_core::utils::cuda_is_available() {
                Device::new_cuda(0)?
            } else {
                Device::Cpu
            }
        }
        #[cfg(not(feature = "cuda"))]
        Device::Cpu
    };

    println!("=================================================================");
    println!("  Model E.V. — Pure Rust Benchmark Suite");
    println!("  Thiết bị: {:?}", device);
    println!("=================================================================\n");

    let weights_path = if args.weights.exists() {
        args.weights.clone()
    } else {
        PathBuf::from(DEFAULT_PRETRAINED_PATH)
    };

    let candidate_cfg = weights_path
        .parent()
        .unwrap_or(std::path::Path::new(""))
        .join("config.json");
    let config_path = if candidate_cfg.exists() {
        candidate_cfg
    } else {
        PathBuf::from(DEFAULT_CONFIG_PATH)
    };
    let config = load_config(&config_path)?;
    println!(
        "[*] Kích thước Model E.V.: {} lớp, {} heads, {} hidden (Gemma-3-1B)",
        config.num_hidden_layers, config.num_attention_heads, config.hidden_size
    );

    println!("[*] Nạp trọng số từ: {:?}", weights_path);
    let vb =
        unsafe { VarBuilder::from_mmaped_safetensors(&[&weights_path], DType::BF16, &device)? };
    let mut model = EVTransformer::new(vb, &config)?;

    let candidate_tok = weights_path
        .parent()
        .unwrap_or(std::path::Path::new(""))
        .join("tokenizer.json");
    let tokenizer = if candidate_tok.exists() {
        EVTokenizer::from_file(&candidate_tok)?
    } else {
        EVTokenizer::new()?
    };
    let prompt = "fn quick_sort(arr: &mut [i32]) {";
    let input_tokens = tokenizer.encode(prompt);

    println!("[*] Đang đo tốc độ sinh {} tokens (KV cache)...", args.tokens);
    model.clear_kv_cache();
    let start = Instant::now();
    let mut seqlen_offset = 0usize;
    let mut last_tok = 0u32;

    for step in 0..args.tokens {
        let next_tok = if step == 0 {
            let tok = model.generate_next_token(&input_tokens, seqlen_offset, 0.2, 40, &device)?;
            seqlen_offset += input_tokens.len();
            tok
        } else {
            let tok = model.generate_next_token(&[last_tok], seqlen_offset, 0.2, 40, &device)?;
            seqlen_offset += 1;
            tok
        };
        last_tok = next_tok;
    }

    let elapsed = start.elapsed().as_secs_f64();
    let tok_per_sec = args.tokens as f64 / elapsed;

    println!("\n[✓] Kết quả Benchmark:");
    println!("    -> Thời gian tổng: {:.2} giây", elapsed);
    println!("    -> Tốc độ sinh:    {:.2} tokens / giây", tok_per_sec);
    println!(
        "    -> Độ trễ / token: {:.2} ms",
        (elapsed / args.tokens as f64) * 1000.0
    );

    Ok(())
}
