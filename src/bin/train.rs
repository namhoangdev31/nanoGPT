use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, SGD, VarBuilder, VarMap};
use clap::Parser;
use ev::{
    load_config, EVTransformer, LoraConfig, DEFAULT_CONFIG_PATH, DEFAULT_PRETRAINED_PATH,
    DEFAULT_TOKENIZER_PATH,
};
use rand::Rng;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

enum Opt {
    AdamW(AdamW),
    Sgd(SGD),
}

impl Opt {
    fn backward_step(&mut self, loss: &Tensor) -> candle_core::Result<()> {
        match self {
            Opt::AdamW(opt) => opt.backward_step(loss),
            Opt::Sgd(opt) => opt.backward_step(loss),
        }
    }
}

#[derive(Parser, Debug)]
#[command(author, version, about = "Model E.V. — Pure Rust Multi-LoRA Fine-Tuning Engine")]
struct TrainArgs {
    /// Number of training iterations (when not --continuous)
    #[arg(long, default_value_t = 100)]
    iters: usize,

    /// Adapter to train: academic, rust, python, web, or auto (rotates all)
    #[arg(long, default_value = "auto")]
    adapter: String,

    /// LoRA rank
    #[arg(long, default_value_t = 16)]
    lora_rank: usize,

    /// LoRA alpha
    #[arg(long, default_value_t = 32.0)]
    lora_alpha: f64,

    /// Batch size
    #[arg(long, default_value_t = 1)]
    batch_size: usize,

    /// Context sequence length per sample
    #[arg(long, default_value_t = 1024)]
    ctx_len: usize,

    /// Learning rate (2e-4 recommended for LoRA)
    #[arg(long, default_value_t = 2e-4)]
    lr: f64,

    /// Optimizer: adamw or sgd
    #[arg(long, default_value = "adamw")]
    optimizer: String,

    /// Output directory for trained adapters and metadata
    #[arg(long, default_value = "out-ev")]
    out_dir: PathBuf,

    /// Frozen pretrained base model path
    #[arg(long, default_value = DEFAULT_PRETRAINED_PATH)]
    pretrained: PathBuf,

    /// Config path
    #[arg(long, default_value = DEFAULT_CONFIG_PATH)]
    config: PathBuf,

    /// Force running on CPU
    #[arg(long)]
    cpu: bool,

    /// Run continuous 24/7 automated Multi-LoRA training
    #[arg(long)]
    continuous: bool,

    /// Checkpoint save & adapter rotation interval in iterations
    #[arg(long, default_value_t = 50)]
    save_interval: usize,

    /// Stream directory containing academic.bin, rust.bin, python.bin, web.bin
    #[arg(long, default_value = "data/stream")]
    stream_dir: PathBuf,
}

fn load_binary_tokens(path: &Path) -> Result<Vec<u32>> {
    let mut file =
        File::open(path).with_context(|| format!("Cannot open binary tokens at {:?}", path))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;

    let mut tokens = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        let val = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        tokens.push(val);
    }
    Ok(tokens)
}

fn get_batch(
    tokens: &[u32],
    batch_size: usize,
    ctx_len: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let mut rng = rand::rng();
    let eff_ctx = ctx_len.min(tokens.len().saturating_sub(2)).max(16);
    let max_start = tokens.len().saturating_sub(eff_ctx + 1);
    if max_start == 0 {
        anyhow::bail!("Dataset too small ({} tokens)", tokens.len());
    }

    let mut x_batch = Vec::with_capacity(batch_size * eff_ctx);
    let mut y_batch = Vec::with_capacity(batch_size * eff_ctx);

    for _ in 0..batch_size {
        let start = rng.random_range(0..max_start);
        x_batch.extend_from_slice(&tokens[start..start + eff_ctx]);
        y_batch.extend_from_slice(&tokens[start + 1..start + eff_ctx + 1]);
    }

    let x = Tensor::from_vec(x_batch, (batch_size, eff_ctx), device)?;
    let y = Tensor::from_vec(y_batch, (batch_size, eff_ctx), device)?;
    Ok((x, y))
}

fn select_device(force_cpu: bool) -> Result<Device> {
    if force_cpu {
        return Ok(Device::Cpu);
    }
    #[cfg(feature = "cuda")]
    {
        if candle_core::utils::cuda_is_available() {
            return Device::new_cuda(0).context("Failed to init CUDA device");
        }
    }
    Ok(Device::Cpu)
}

fn resolve_tokens_for_adapter(stream_dir: &Path, adapter: &str) -> Vec<u32> {
    let specific = stream_dir.join(format!("{}.bin", adapter));
    if specific.exists() {
        if let Ok(toks) = load_binary_tokens(&specific) {
            if toks.len() >= 64 {
                return toks;
            }
        }
    }
    let fallback = stream_dir.join("stream.bin");
    load_binary_tokens(&fallback).unwrap_or_default()
}

fn train_adapter_cycle(
    adapter_name: &str,
    args: &TrainArgs,
    config: &ev::Config,
    base_vb: VarBuilder,
    device: &Device,
    steps: usize,
) -> Result<()> {
    let train_tokens = resolve_tokens_for_adapter(&args.stream_dir, adapter_name);
    if train_tokens.len() < 64 {
        println!(
            "[i] Adapter '{}' chưa đủ dữ liệu ({} tokens), tạm bỏ qua chu kỳ này.",
            adapter_name,
            train_tokens.len()
        );
        return Ok(());
    }

    let adapters_dir = args.out_dir.join("adapters");
    fs::create_dir_all(&adapters_dir)?;
    let save_path = adapters_dir.join(format!("{}.safetensors", adapter_name));

    let lora_cfg = LoraConfig {
        rank: args.lora_rank,
        alpha: args.lora_alpha,
    };

    let mut varmap = VarMap::new();
    let lora_vb = VarBuilder::from_varmap(&varmap, DType::BF16, device);
    let mut model = EVTransformer::new_with_lora(
        base_vb,
        config,
        &[(1.0, lora_vb, lora_cfg)],
    )?;

    if save_path.exists() {
        if let Err(e) = varmap.load(&save_path) {
            println!("[!] Lỗi nạp adapter {:?}: {e}, khởi tạo lại.", save_path);
        } else {
            println!("[✓] Nạp lại adapter '{}' từ {:?}", adapter_name, save_path);
        }
    } else {
        println!(
            "[*] Khởi tạo LoRA adapter mới '{}' (rank={}, alpha={})",
            adapter_name, args.lora_rank, args.lora_alpha
        );
    }

    let trainable_params: usize = varmap
        .all_vars()
        .iter()
        .map(|v| v.as_tensor().elem_count())
        .sum();
    println!(
        "[*] Adapter '{}' | Tokens: {} | Trainable LoRA params: {:.2}M (~{:.1} MB BF16) | Ctx: {}",
        adapter_name,
        train_tokens.len(),
        trainable_params as f64 / 1e6,
        (trainable_params * 2) as f64 / (1024.0 * 1024.0),
        args.ctx_len.min(train_tokens.len().saturating_sub(2))
    );

    let mut opt = if args.optimizer.to_lowercase() == "adamw" {
        let params = ParamsAdamW {
            lr: args.lr,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.01,
        };
        Opt::AdamW(AdamW::new(varmap.all_vars(), params)?)
    } else {
        Opt::Sgd(SGD::new(varmap.all_vars(), args.lr)?)
    };

    let start = Instant::now();
    for iter in 1..=steps {
        let (x, y) = get_batch(&train_tokens, args.batch_size, args.ctx_len, device)?;
        let logits = model.forward(&x)?;

        let (b, t, v) = logits.dims3()?;
        let logits = logits.reshape((b * t, v))?.to_dtype(DType::F32)?;
        let targets = y.reshape((b * t,))?;
        let loss = candle_nn::loss::cross_entropy(&logits, &targets)?;

        opt.backward_step(&loss)?;

        if iter % 5 == 0 || iter == steps {
            let loss_val = loss.to_scalar::<f32>()?;
            let ips = iter as f64 / start.elapsed().as_secs_f64();
            println!(
                "  [LoRA:{:<8} | {:>3}/{}] Loss: {:.4} | Tốc độ: {:.2} iter/s",
                adapter_name, iter, steps, loss_val, ips
            );
        }
    }

    varmap.save(&save_path)?;
    println!(
        "  [💾] Đã lưu LoRA adapter '{}' -> {:?}",
        adapter_name, save_path
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = TrainArgs::parse();
    let device = select_device(args.cpu)?;
    println!("=================================================================");
    println!("  Model E.V. — Multi-LoRA Training Engine (Frozen Gemma-3-1B)");
    println!("  Thiết bị: {:?}", device);
    println!("=================================================================\n");

    let config = load_config(&args.config)?;
    fs::create_dir_all(&args.out_dir)?;

    let dst_cfg = args.out_dir.join("config.json");
    if !dst_cfg.exists() && args.config.exists() {
        let _ = fs::copy(&args.config, &dst_cfg);
    }
    let dst_tok = args.out_dir.join("tokenizer.json");
    let src_tok = Path::new(DEFAULT_TOKENIZER_PATH);
    if !dst_tok.exists() && src_tok.exists() {
        let _ = fs::copy(src_tok, &dst_tok);
    }

    if !args.pretrained.exists() {
        anyhow::bail!("Không tìm thấy pretrained base tại {:?}", args.pretrained);
    }

    println!(
        "[*] Đóng băng trọng số gốc từ: {:?}",
        args.pretrained
    );
    let base_vb =
        unsafe { VarBuilder::from_mmaped_safetensors(&[&args.pretrained], DType::BF16, &device)? };

    let all_adapters = ["academic", "rust", "python", "web"];
    let mut cycle = 0usize;

    loop {
        cycle += 1;
        if args.adapter.eq_ignore_ascii_case("auto") {
            let name = all_adapters[(cycle - 1) % all_adapters.len()];
            println!("\n[*] [Cycle {}] Huấn luyện chuyên ngành: '{}'", cycle, name);
            let steps = if args.continuous {
                args.save_interval
            } else {
                args.iters
            };
            train_adapter_cycle(name, &args, &config, base_vb.clone(), &device, steps)?;
            if !args.continuous && cycle >= all_adapters.len() {
                break;
            }
        } else {
            let steps = if args.continuous {
                args.save_interval
            } else {
                args.iters
            };
            train_adapter_cycle(&args.adapter, &args, &config, base_vb.clone(), &device, steps)?;
            if !args.continuous {
                break;
            }
        }
    }

    Ok(())
}
