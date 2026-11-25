use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use std::fs::File;
use std::path::Path;

use crate::gemma3_model;
use crate::lora::LoraConfig;

pub const DEFAULT_CONFIG_PATH: &str = "pretrained/gemma-3-1b-it/config.json";
pub const DEFAULT_PRETRAINED_PATH: &str = "pretrained/gemma-3-1b-it/model.safetensors";

pub type Config = gemma3_model::Config;

pub fn load_config(path: &Path) -> Result<Config> {
    let file = File::open(path).with_context(|| format!("Cannot open config at {:?}", path))?;
    let cfg: Config = serde_json::from_reader(file)
        .with_context(|| format!("Failed to parse Gemma3 config from {:?}", path))?;
    Ok(cfg)
}

pub struct EVTransformer {
    inner: gemma3_model::Model,
    pub config: Config,
}

impl EVTransformer {
    pub fn new(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let inner = gemma3_model::Model::new(false, cfg, vb)?;
        Ok(Self {
            inner,
            config: cfg.clone(),
        })
    }

    pub fn new_with_lora(
        base_vb: VarBuilder,
        cfg: &Config,
        lora_vbs: &[(f64, VarBuilder, LoraConfig)],
    ) -> Result<Self> {
        let inner = gemma3_model::Model::new_with_lora(false, cfg, base_vb, lora_vbs)?;
        Ok(Self {
            inner,
            config: cfg.clone(),
        })
    }

    /// Full sequence forward pass for training (clears KV cache first).
    /// Returns logits of shape `(batch, seq_len, vocab_size)`.
    pub fn forward(&mut self, input_ids: &Tensor) -> Result<Tensor> {
        self.inner.clear_kv_cache();
        Ok(self.inner.forward_all(input_ids)?)
    }

    pub fn clear_kv_cache(&mut self) {
        self.inner.clear_kv_cache();
    }

    /// Incremental decoding step using KV cache.
    pub fn generate_next_token(
        &mut self,
        tokens: &[u32],
        seqlen_offset: usize,
        temp: f64,
        top_k: usize,
        device: &Device,
    ) -> Result<u32> {
        let input_tensor = Tensor::new(tokens, device)?.unsqueeze(0)?;
        let logits = self.inner.forward(&input_tensor, seqlen_offset)?;
        let logits = logits.squeeze(0)?.squeeze(0)?;

        let next_token = sample_top_k(&logits, temp, top_k)?;
        Ok(next_token as u32)
    }
}

fn sample_top_k(logits: &Tensor, temp: f64, top_k: usize) -> Result<usize> {
    use rand::Rng;

    let logits_f32 = logits.to_dtype(DType::F32)?;
    let probs_vec = logits_f32.to_vec1::<f32>()?;

    if temp <= 0.0 {
        let best = probs_vec
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        return Ok(best);
    }

    let scaled: Vec<f32> = probs_vec.iter().map(|&v| v / (temp as f32)).collect();
    let mut indexed: Vec<(usize, f32)> = scaled.into_iter().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let k = top_k.min(indexed.len()).max(1);
    indexed.truncate(k);

    let max_logit = indexed[0].1;
    let mut exp_sum = 0.0f32;
    for item in &mut indexed {
        item.1 = (item.1 - max_logit).exp();
        exp_sum += item.1;
    }
    for item in &mut indexed {
        item.1 /= exp_sum;
    }

    let mut rng = rand::rng();
    let r: f32 = rng.random();
    let mut cum = 0.0;
    for (idx, p) in &indexed {
        cum += p;
        if r <= cum {
            return Ok(*idx);
        }
    }
    Ok(indexed[0].0)
}
