//! # ferron-models
//!
//! Ready-made architectures built from `ferron-nn` layers, with loaders for
//! pretrained weights in the safetensors format.
//!
//! - [`gpt2`]: OpenAI's GPT-2 (Radford et al., 2019), compatible with the
//!   Hugging Face `openai-community/gpt2*` checkpoints.

pub mod gpt2;

pub use gpt2::{Gpt2, Gpt2Config, KvCache, MemoryConfig, Sampling};
