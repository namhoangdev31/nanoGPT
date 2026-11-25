use anyhow::{Context, Result};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use clap::Parser;
use ev::{
    agent::{extract_tool_call, LocalRagIndex},
    load_config, EVTokenizer, EVTransformer, LoraConfig, DEFAULT_CONFIG_PATH,
    DEFAULT_PRETRAINED_PATH, END_OF_TURN_TOKEN, EOS_TOKEN,
};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

const BASE_SYSTEM_INSTRUCTION: &str = "You are E.V., an offline AI programming and academic research assistant powered by Pure Rust Candle (Gemma 3 1B + Multi-LoRA + Agentic Tools).";

const AGENT_TOOL_INSTRUCTIONS: &str = "\nIf the [Local Workspace Context (RAG)] already answers the question, answer directly and concisely.\nOnly if you need more info from the codebase, output a single line:\nTOOL: read_file <path>\nTOOL: search_code <pattern>\nTOOL: list_files <dir>\nTOOL: run_check <cmd>";

#[derive(Parser, Debug)]
#[command(author, version, about = "E.V. — Multi-LoRA + Agentic Coding Assistant in Pure Rust")]
struct Args {
    /// Optional single query to ask E.V.
    query: Vec<String>,

    /// Path to frozen base weights or fine-tuned SafeTensors
    #[arg(long, default_value = "out-ev/model.safetensors")]
    weights: PathBuf,

    /// Multi-LoRA adapters: 'auto', 'none', or comma-separated 'rust:0.7,academic:0.3'
    #[arg(long, default_value = "auto")]
    adapter: String,

    /// Directory containing LoRA adapter safetensors
    #[arg(long, default_value = "out-ev/adapters")]
    adapters_dir: PathBuf,

    /// LoRA rank (must match trained adapters)
    #[arg(long, default_value_t = 16)]
    lora_rank: usize,

    /// LoRA alpha (must match trained adapters)
    #[arg(long, default_value_t = 32.0)]
    lora_alpha: f64,

    /// Disable agentic tool-use & local RAG
    #[arg(long)]
    no_agent: bool,

    /// Force running on CPU
    #[arg(long)]
    cpu: bool,

    /// Sampling temperature
    #[arg(long, default_value_t = 0.2)]
    temperature: f64,

    /// Top-K sampling
    #[arg(long, default_value_t = 40)]
    top_k: usize,

    /// Maximum new tokens to generate per turn
    #[arg(long, default_value_t = 300)]
    max_tokens: usize,
}

fn select_device(force_cpu: bool) -> Result<Device> {
    if force_cpu {
        return Ok(Device::Cpu);
    }
    #[cfg(feature = "cuda")]
    {
        if candle_core::utils::cuda_is_available() {
            return Device::new_cuda(0).context("Failed to initialize CUDA device");
        }
    }
    Ok(Device::Cpu)
}

fn route_adapters(spec: &str, query_hint: &str, adapters_dir: &Path) -> Vec<(String, f64, PathBuf)> {
    if spec.eq_ignore_ascii_case("none") || !adapters_dir.exists() {
        return Vec::new();
    }

    let mut chosen = Vec::new();
    if spec.eq_ignore_ascii_case("auto") {
        let q = query_hint.to_lowercase();
        let mut candidates: Vec<(&str, f64)> = Vec::new();
        if q.contains("rust") || q.contains("cargo") || q.contains(".rs") || q.contains("candle") {
            candidates.push(("rust", 0.8));
        }
        if q.contains("python") || q.contains(".py") || q.contains("pytorch") || q.contains("pip") {
            candidates.push(("python", 0.8));
        }
        if q.contains("ts") || q.contains("js") || q.contains("go") || q.contains("c++") || q.contains("docker") || q.contains("sql") {
            candidates.push(("web", 0.8));
        }
        if q.contains("paper") || q.contains("arxiv") || q.contains("attention") || q.contains("algorithm") || q.contains("nghiên cứu") || q.contains("học thuật") {
            candidates.push(("academic", 0.7));
        }
        if candidates.is_empty() {
            candidates.push(("rust", 0.5));
            candidates.push(("academic", 0.5));
        }
        for (name, w) in candidates {
            let p = adapters_dir.join(format!("{}.safetensors", name));
            if p.exists() {
                chosen.push((name.to_string(), w, p));
            }
        }
    } else {
        for part in spec.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let (name, w) = if let Some((n, ws)) = part.split_once(':') {
                (n.trim(), ws.trim().parse::<f64>().unwrap_or(1.0))
            } else {
                (part, 1.0)
            };
            let p = adapters_dir.join(format!("{}.safetensors", name));
            if p.exists() {
                chosen.push((name.to_string(), w, p));
            }
        }
    }
    chosen
}

fn main() -> Result<()> {
    let args = Args::parse();
    let device = select_device(args.cpu)?;
    println!(
        "[*] Khởi tạo động cơ E.V. (Gemma-3-1B + Multi-LoRA + Agentic) trên: {:?}",
        device
    );

    let weights_path = if args.weights.exists() {
        args.weights.clone()
    } else {
        let fallback = PathBuf::from(DEFAULT_PRETRAINED_PATH);
        if fallback.exists() {
            fallback
        } else {
            anyhow::bail!("Không tìm thấy weights tại {:?} hay {:?}", args.weights, fallback);
        }
    };

    let candidate_tok = weights_path
        .parent()
        .unwrap_or(Path::new(""))
        .join("tokenizer.json");
    let tokenizer = if candidate_tok.exists() {
        EVTokenizer::from_file(&candidate_tok)?
    } else {
        EVTokenizer::new()?
    };

    let candidate_cfg = weights_path
        .parent()
        .unwrap_or(Path::new(""))
        .join("config.json");
    let config_path = if candidate_cfg.exists() {
        candidate_cfg
    } else {
        PathBuf::from(DEFAULT_CONFIG_PATH)
    };
    let config = load_config(&config_path)?;

    let query_hint = args.query.join(" ");
    let active_adapters = route_adapters(&args.adapter, &query_hint, &args.adapters_dir);
    if active_adapters.is_empty() {
        println!("[*] Chế độ: Base Gemma-3-1B (chưa nạp LoRA adapter)");
    } else {
        let desc: Vec<String> = active_adapters
            .iter()
            .map(|(n, w, _)| format!("{}:{:.1}", n, w))
            .collect();
        println!("[*] Đang trộn Multi-LoRA: [{}]", desc.join(", "));
    }

    let base_vb =
        unsafe { VarBuilder::from_mmaped_safetensors(&[&weights_path], DType::BF16, &device)? };

    let lora_cfg = LoraConfig {
        rank: args.lora_rank,
        alpha: args.lora_alpha,
    };
    let mut lora_vbs = Vec::new();
    for (_, w, path) in &active_adapters {
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], DType::BF16, &device)? };
        lora_vbs.push((*w, vb, lora_cfg.clone()));
    }

    let mut model = EVTransformer::new_with_lora(base_vb, &config, &lora_vbs)?;

    let rag_index = if !args.no_agent {
        let idx = LocalRagIndex::build(Path::new("."));
        println!("[*] Local RAG & Agentic Tools: sẵn sàng ({} code chunks)", idx.chunk_count());
        Some(idx)
    } else {
        None
    };

    let mut history = String::from("<bos>");
    let mut is_first_turn = true;

    if !args.query.is_empty() {
        println!("\nYou: {}", query_hint);
        run_agent_turn(
            &mut model,
            &tokenizer,
            &mut history,
            &mut is_first_turn,
            &query_hint,
            rag_index.as_ref(),
            args.max_tokens,
            args.temperature,
            args.top_k,
            &device,
        )?;
        println!();
        return Ok(());
    }

    println!("=================================================================");
    println!("  E.V. — Multi-LoRA + Agentic Coding & Academic Assistant");
    println!("  Gõ 'exit' để thoát. Gõ 'clear' để đặt lại bộ nhớ.");
    println!("=================================================================\n");

    let stdin = io::stdin();
    loop {
        print!("You: ");
        io::stdout().flush()?;

        let mut input = String::new();
        if stdin.read_line(&mut input)? == 0 {
            break;
        }
        let input = input.trim();
        if input.is_empty() {
            continue;
        }
        if input.eq_ignore_ascii_case("exit") || input.eq_ignore_ascii_case("quit") {
            println!("E.V.: Tạm biệt. Chúc bạn code hiệu quả!");
            break;
        }
        if input.eq_ignore_ascii_case("clear") {
            history = String::from("<bos>");
            is_first_turn = true;
            println!("[*] Đã đặt lại ngữ cảnh hội thoại.\n");
            continue;
        }

        run_agent_turn(
            &mut model,
            &tokenizer,
            &mut history,
            &mut is_first_turn,
            input,
            rag_index.as_ref(),
            args.max_tokens,
            args.temperature,
            args.top_k,
            &device,
        )?;
        println!("\n");
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_agent_turn(
    model: &mut EVTransformer,
    tokenizer: &EVTokenizer,
    history: &mut String,
    is_first_turn: &mut bool,
    user_msg: &str,
    rag: Option<&LocalRagIndex>,
    max_tokens: usize,
    temp: f64,
    top_k: usize,
    device: &Device,
) -> Result<()> {
    let mut enriched_user = String::new();
    if *is_first_turn {
        *is_first_turn = false;
        enriched_user.push_str(BASE_SYSTEM_INSTRUCTION);
        if rag.is_some() {
            enriched_user.push_str(AGENT_TOOL_INSTRUCTIONS);
        }
        enriched_user.push_str("\n\n");
    }

    if let Some(index) = rag {
        let hits = index.search(user_msg, 2);
        if !hits.is_empty() {
            enriched_user.push_str("[Local Workspace Context (RAG)]:\n");
            for chunk in hits {
                enriched_user.push_str(&format!(
                    "--- {} (L{}-{}) ---\n{}\n",
                    chunk.path, chunk.start_line, chunk.end_line, chunk.content
                ));
            }
            enriched_user.push('\n');
        }
    }

    enriched_user.push_str(user_msg.trim());
    let mut pending_input = enriched_user;

    for loop_step in 0..4 {
        print!("E.V.: ");
        io::stdout().flush()?;

        let turn = format!(
            "<start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n",
            pending_input
        );
        let prompt = format!("{}{}", history, turn);
        let reply = generate_once(model, tokenizer, &prompt, max_tokens, temp, top_k, device)?;
        history.push_str(&format!("{}{}<end_of_turn>\n", turn, reply));

        if rag.is_some() {
            if let Some((tool_name, tool_out)) = extract_tool_call(&reply) {
                println!("\n[🔧 Tool '{}']\n{}\n", tool_name, tool_out);
                pending_input = format!("<tool_result>\n{}\n</tool_result>", tool_out);
                if loop_step < 3 {
                    continue;
                }
            }
        }
        break;
    }

    Ok(())
}

fn generate_once(
    model: &mut EVTransformer,
    tokenizer: &EVTokenizer,
    prompt: &str,
    max_tokens: usize,
    temp: f64,
    top_k: usize,
    device: &Device,
) -> Result<String> {
    let prompt_tokens = tokenizer.encode(prompt);
    model.clear_kv_cache();
    let mut seqlen_offset = 0usize;
    let mut generated_tokens = Vec::new();
    let mut prev_decoded_len = 0usize;

    for step in 0..max_tokens {
        let input_slice: &[u32] = if step == 0 {
            &prompt_tokens
        } else {
            &generated_tokens[generated_tokens.len() - 1..]
        };

        let next_token =
            model.generate_next_token(input_slice, seqlen_offset, temp, top_k, device)?;
        seqlen_offset += input_slice.len();

        if next_token == END_OF_TURN_TOKEN || next_token == EOS_TOKEN {
            break;
        }

        generated_tokens.push(next_token);

        if let Ok(full_text) = tokenizer.decode(&generated_tokens) {
            if full_text.len() > prev_decoded_len {
                let delta = &full_text[prev_decoded_len..];
                if !delta.contains('\u{FFFD}') {
                    print!("{}", delta);
                    io::stdout().flush()?;
                    prev_decoded_len = full_text.len();
                }
            }
        }
    }

    Ok(tokenizer.decode(&generated_tokens)?.trim().to_string())
}
