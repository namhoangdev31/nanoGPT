use anyhow::Result;
use std::path::Path;
use tokenizers::Tokenizer;

pub const DEFAULT_TOKENIZER_PATH: &str = "pretrained/gemma-3-1b-it/tokenizer.json";
pub const PAD_TOKEN: u32 = 0;
pub const EOS_TOKEN: u32 = 1;
pub const BOS_TOKEN: u32 = 2;
pub const START_OF_TURN_TOKEN: u32 = 105;
pub const END_OF_TURN_TOKEN: u32 = 106;

pub struct EVTokenizer {
    inner: Tokenizer,
}

impl EVTokenizer {
    pub fn new() -> Result<Self> {
        Self::from_file(Path::new(DEFAULT_TOKENIZER_PATH))
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let inner = Tokenizer::from_file(path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer from {:?}: {e}", path))?;
        Ok(Self { inner })
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.inner
            .encode(text, false)
            .map(|enc| enc.get_ids().to_vec())
            .unwrap_or_default()
    }

    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        self.inner
            .decode(tokens, false)
            .map_err(|e| anyhow::anyhow!("Failed to decode tokens: {e}"))
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }
}
