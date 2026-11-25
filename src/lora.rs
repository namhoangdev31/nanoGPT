use candle_core::{Module, Result, Tensor};
use candle_nn::{linear_b, Init, Linear, VarBuilder};

#[derive(Debug, Clone)]
pub struct LoraConfig {
    pub rank: usize,
    pub alpha: f64,
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            rank: 16,
            alpha: 32.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LoraAdapter {
    pub a: Linear,
    pub b: Linear,
    pub scale: f64,
}

#[derive(Debug, Clone)]
pub struct LoraLinear {
    base: Linear,
    adapters: Vec<(f64, LoraAdapter)>,
}

impl LoraLinear {
    /// Create a plain frozen linear layer without LoRA adapters.
    pub fn new_base(
        in_dim: usize,
        out_dim: usize,
        bias: bool,
        base_vb: VarBuilder,
    ) -> Result<Self> {
        let base = linear_b(in_dim, out_dim, bias, base_vb)?;
        Ok(Self {
            base,
            adapters: Vec::new(),
        })
    }

    /// Create a frozen base linear layer attached with one or more LoRA adapters.
    /// `lora_vbs`: slice of `(mix_weight, VarBuilder, LoraConfig)`.
    /// When training, pass 1 entry backed by a `VarMap` `VarBuilder`.
    /// When inferring with Multi-LoRA, pass N entries backed by mmaped adapter safetensors.
    pub fn new_with_lora(
        in_dim: usize,
        out_dim: usize,
        bias: bool,
        base_vb: VarBuilder,
        lora_vbs: &[(f64, VarBuilder, LoraConfig)],
    ) -> Result<Self> {
        let base = linear_b(in_dim, out_dim, bias, base_vb)?;
        let mut adapters = Vec::with_capacity(lora_vbs.len());

        for (mix_weight, vb, cfg) in lora_vbs {
            let stdev = 1.0 / (cfg.rank as f64).sqrt();
            let a_w = vb.get_with_hints(
                (cfg.rank, in_dim),
                "lora_a.weight",
                Init::Randn { mean: 0.0, stdev },
            )?;
            let b_w = vb.get_with_hints(
                (out_dim, cfg.rank),
                "lora_b.weight",
                Init::Const(0.0),
            )?;
            let a = Linear::new(a_w, None);
            let b = Linear::new(b_w, None);
            let scale = cfg.alpha / (cfg.rank as f64);
            adapters.push((*mix_weight, LoraAdapter { a, b, scale }));
        }

        Ok(Self { base, adapters })
    }
}

impl Module for LoraLinear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut out = self.base.forward(x)?;
        for (mix, ad) in &self.adapters {
            if *mix != 0.0 {
                let delta = x.apply(&ad.a)?.apply(&ad.b)?;
                let scaled = (delta * (ad.scale * mix))?;
                out = (out + scaled)?;
            }
        }
        Ok(out)
    }
}
