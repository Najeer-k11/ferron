//! GPT-2: a decoder-only Transformer language model.
//!
//! ```text
//! x = wte[ids] + wpe[0..T]
//! repeat n_layer times:
//!     x = x + c_proj(attention(c_attn(ln_1(x))))     causal, n_head heads
//!     x = x + c_proj(gelu(c_fc(ln_2(x))))
//! logits = ln_f(x) · wteᵀ                             output tied to input embedding
//! ```
//!
//! Optionally one block's MLP is replaced by a [`ProductKeyMemory`] (see
//! [`MemoryConfig`]): `x = x + memory(ln_2(x))`, a large table of which each
//! token reads a few rows. Its tensors are named `h.{l}.mem.*`. Its query
//! batch norm makes it the one layer that differs between training and
//! evaluation mode: models start in evaluation mode, so call
//! [`Module::train`] before training and [`Module::eval`] before scoring
//! or generating.
//!
//! Parameter names match the Hugging Face checkpoints (`h.0.attn.c_attn.weight`,
//! …), whose `Conv1D` weights are stored `[in, out]` — the same layout as
//! Ferron's [`Linear`], so no transposes are needed when loading.
//!
//! ```no_run
//! use ferron_models::{Gpt2, Sampling};
//! use ferron_tensor::{Rng, safetensors::SafeTensors};
//!
//! let model = Gpt2::from_safetensors(&SafeTensors::read("data/gpt2/model.safetensors")?)?;
//! let prompt = [15496, 11, 314, 1101, 257, 3303, 2746, 11]; // "Hello, I'm a language model,"
//! let next = model.generate(&prompt, 20, Sampling::Greedy, &mut Rng::new(0));
//! # Ok::<(), std::io::Error>(())
//! ```

use std::collections::HashSet;
use std::io;

use ferron_autograd::{Var, no_grad};
use ferron_nn::{
    LayerNorm, Linear, Module, ProductKeyMemory, attention, flat_matmul, packed_attention,
};
use ferron_tensor::quant::fake_quantize;
use ferron_tensor::safetensors::{Dtype, SafeTensors};
use ferron_tensor::{Rng, Tensor};

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Model hyperparameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gpt2Config {
    pub vocab_size: usize,
    /// Maximum sequence length (rows of the position embedding).
    pub n_positions: usize,
    /// Embedding width.
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    /// A product-key memory in place of one block's MLP, or `None` for
    /// the plain GPT-2 architecture.
    pub memory: Option<MemoryConfig>,
}

/// Shape of a [`ProductKeyMemory`] that replaces the MLP of block
/// [`layer`](Self::layer).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryConfig {
    /// The block (counted from 0) whose MLP is replaced.
    pub layer: usize,
    /// Sub-keys per query half; the memory has `keys²` slots.
    pub keys: usize,
    /// Width of each query half.
    pub key_dim: usize,
    /// Slots each token reads, per head.
    pub top_k: usize,
    /// Heads: each has its own query and sub-keys; all read the same
    /// values, and their reads are added up.
    pub heads: usize,
}

impl MemoryConfig {
    /// Default `top_k` when a checkpoint does not record one.
    pub const DEFAULT_TOP_K: usize = 32;
}

/// Checkpoint metadata key holding [`MemoryConfig::top_k`], the one memory
/// setting the tensor shapes do not show.
const TOP_K_KEY: &str = "memory_top_k";

impl Gpt2Config {
    /// GPT-2 small (124M parameters).
    pub fn small() -> Self {
        Self {
            vocab_size: 50257,
            n_positions: 1024,
            n_embd: 768,
            n_layer: 12,
            n_head: 12,
            memory: None,
        }
    }

    /// Infers the configuration from checkpoint tensor shapes. The head
    /// count is not stored in the weights; every released GPT-2 size uses
    /// 64-dimensional heads, so `n_head = n_embd / 64`. A memory layer is
    /// found by its `h.{l}.mem.keys1` tensor; its `top_k` comes from the
    /// `memory_top_k` metadata entry (default
    /// [`MemoryConfig::DEFAULT_TOP_K`]).
    pub fn from_safetensors(file: &SafeTensors) -> io::Result<Self> {
        let prefix = checkpoint_prefix(file);
        let shape = |name: &str| {
            file.info(&format!("{prefix}{name}"))
                .map(|i| i.shape.clone())
                .ok_or_else(|| invalid(format!("checkpoint has no {prefix}{name}")))
        };
        let wte = shape("wte.weight")?;
        let wpe = shape("wpe.weight")?;
        if wte.len() != 2 || wpe.len() != 2 || wte[1] != wpe[1] {
            return Err(invalid(format!(
                "unexpected embedding shapes {wte:?} and {wpe:?}"
            )));
        }
        let n_layer = (0..)
            .take_while(|i| file.info(&format!("{prefix}h.{i}.ln_1.weight")).is_some())
            .count();
        let n_embd = wte[1];
        if n_embd % 64 != 0 {
            return Err(invalid(format!(
                "n_embd {n_embd} is not a multiple of the 64-wide heads"
            )));
        }
        let mut memory = None;
        for layer in 0..n_layer {
            let Some(keys) = file.info(&format!("{prefix}h.{layer}.mem.keys1")) else {
                continue;
            };
            if memory.is_some() {
                return Err(invalid("checkpoint has more than one memory layer"));
            }
            let &[heads, keys, key_dim] = keys.shape.as_slice() else {
                return Err(invalid(format!(
                    "h.{layer}.mem.keys1 must be [heads, keys, key_dim], got {:?}",
                    keys.shape
                )));
            };
            let top_k = match file.metadata_value(TOP_K_KEY) {
                Some(v) => v
                    .parse()
                    .map_err(|_| invalid(format!("bad {TOP_K_KEY} {v:?}")))?,
                None => MemoryConfig::DEFAULT_TOP_K.min(keys),
            };
            memory = Some(MemoryConfig {
                layer,
                keys,
                key_dim,
                top_k,
                heads,
            });
        }
        Ok(Self {
            vocab_size: wte[0],
            n_positions: wpe[0],
            n_embd,
            n_layer,
            n_head: n_embd / 64,
            memory,
        })
    }
}

/// `"transformer."` for checkpoints saved from `GPT2LMHeadModel` with the
/// prefix, `""` for the bare `GPT2Model` naming.
fn checkpoint_prefix(file: &SafeTensors) -> &'static str {
    if file.info("transformer.wte.weight").is_some() {
        "transformer."
    } else {
        ""
    }
}

/// How [`Gpt2::generate`] picks each next token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sampling {
    /// Always the most likely token.
    Greedy,
    /// Sample from the `k` most likely tokens after dividing logits by
    /// `temperature`.
    TopK { k: usize, temperature: f32 },
}

struct Block {
    ln_1: LayerNorm,
    c_attn: Linear,
    attn_proj: Linear,
    ln_2: LayerNorm,
    ffn: FeedForward,
}

/// The second half of a block, applied to `ln_2(x)`.
enum FeedForward {
    Mlp { c_fc: Linear, c_proj: Linear },
    Memory(ProductKeyMemory),
}

impl FeedForward {
    fn forward(&self, x: &Var) -> Var {
        match self {
            Self::Mlp { c_fc, c_proj } => c_proj.forward(&c_fc.forward_gelu(x)),
            Self::Memory(m) => m.forward(x),
        }
    }
}

/// Memory tensors are lookup tables (keys, values: one row per entry) or
/// the query projection.
fn is_memory_table(name: &str) -> bool {
    name.contains(".mem.keys") || name.ends_with(".mem.values")
}

/// A GPT-2 language model.
pub struct Gpt2 {
    config: Gpt2Config,
    wte: Var,
    wpe: Var,
    blocks: Vec<Block>,
    ln_f: LayerNorm,
}

type Init<'a> = dyn FnMut(&str, &[usize]) -> io::Result<Tensor> + 'a;

fn load_linear(init: &mut Init, name: &str, inputs: usize, outputs: usize) -> io::Result<Linear> {
    let w = init(&format!("{name}.weight"), &[inputs, outputs])?;
    let b = init(&format!("{name}.bias"), &[outputs])?;
    Ok(Linear::from_tensors(w, Some(b)))
}

/// GPT-2's layer norms use ε = 1e-5, Ferron's `LayerNorm` default.
fn load_layer_norm(init: &mut Init, name: &str, dim: usize) -> io::Result<LayerNorm> {
    let ln = LayerNorm::new(dim);
    ln.gamma.set_value(init(&format!("{name}.weight"), &[dim])?);
    ln.beta.set_value(init(&format!("{name}.bias"), &[dim])?);
    Ok(ln)
}

impl Gpt2 {
    /// A randomly initialized model, following GPT-2's scheme: weights from
    /// N(0, 0.02²), residual projections scaled by 1/√(2·n_layer), zero
    /// biases, unit layer-norm scales. A memory's keys and values are drawn
    /// from N(0, 1/width) as in the product-key memory paper, so that
    /// scores of the normalized query start with unit variance.
    pub fn new(config: Gpt2Config, rng: &mut Rng) -> Self {
        let proj_std = 0.02 / (2.0 * config.n_layer as f32).sqrt();
        Self::build(config, |name, shape| {
            Ok(if is_memory_table(name) {
                let width = *shape.last().expect("memory tables have dimensions");
                Tensor::randn(shape, 0.0, 1.0 / (width as f32).sqrt(), rng)
            } else if name.ends_with(".bias") || name.ends_with(".running_mean") {
                Tensor::zeros(shape)
            } else if name.contains("ln_") || name.contains(".bn_q.") {
                Tensor::ones(shape)
            } else if name.ends_with("c_proj.weight") {
                Tensor::randn(shape, 0.0, proj_std, rng)
            } else {
                Tensor::randn(shape, 0.0, 0.02, rng)
            })
        })
        .expect("random initialization cannot fail")
    }

    /// Loads a pretrained checkpoint (e.g. Hugging Face's
    /// `model.safetensors`), inferring the configuration from it. Every
    /// parameter must be present with the right shape; the causal-mask
    /// buffers (`attn.bias`, `attn.masked_bias`) and a tied `lm_head.weight`
    /// are ignored, and any other tensor is reported as unexpected.
    pub fn from_safetensors(file: &SafeTensors) -> io::Result<Self> {
        let config = Gpt2Config::from_safetensors(file)?;
        let prefix = checkpoint_prefix(file);
        let mut used = HashSet::new();
        let model = Self::build(config, |name, shape| {
            let full = format!("{prefix}{name}");
            let t = file.tensor(&full)?;
            if t.shape() != shape {
                return Err(invalid(format!(
                    "{full}: expected shape {shape:?}, checkpoint has {:?}",
                    t.shape()
                )));
            }
            used.insert(full);
            Ok(t)
        })?;
        let ignorable = |n: &str| {
            n.ends_with(".attn.bias") || n.ends_with(".attn.masked_bias") || n == "lm_head.weight"
        };
        if let Some(extra) = file.names().find(|n| !used.contains(*n) && !ignorable(n)) {
            return Err(invalid(format!(
                "unexpected tensor {extra:?} in GPT-2 checkpoint"
            )));
        }
        Ok(model)
    }

    /// Builds the model, asking `init` for each parameter by its checkpoint
    /// name and shape.
    fn build(
        config: Gpt2Config,
        mut init: impl FnMut(&str, &[usize]) -> io::Result<Tensor>,
    ) -> io::Result<Self> {
        let Gpt2Config {
            vocab_size: v,
            n_positions: p,
            n_embd: d,
            ..
        } = config;
        assert!(
            config.n_head > 0 && d % config.n_head == 0,
            "n_embd {d} must be divisible by n_head {}",
            config.n_head
        );
        if let Some(m) = config.memory {
            assert!(
                m.layer < config.n_layer,
                "memory layer {} is beyond the {} blocks",
                m.layer,
                config.n_layer
            );
        }
        let init = &mut init;
        let mut blocks = Vec::with_capacity(config.n_layer);
        for l in 0..config.n_layer {
            let h = format!("h.{l}");
            let ln_1 = load_layer_norm(init, &format!("{h}.ln_1"), d)?;
            let c_attn = load_linear(init, &format!("{h}.attn.c_attn"), d, 3 * d)?;
            let attn_proj = load_linear(init, &format!("{h}.attn.c_proj"), d, d)?;
            let ln_2 = load_layer_norm(init, &format!("{h}.ln_2"), d)?;
            let ffn = match config.memory {
                Some(m) if m.layer == l => {
                    let mem = format!("{h}.mem");
                    let q = m.heads * 2 * m.key_dim;
                    let key_shape = [m.heads, m.keys, m.key_dim];
                    let memory = ProductKeyMemory::from_tensors(
                        init(&format!("{mem}.query.weight"), &[d, q])?,
                        init(&format!("{mem}.keys1"), &key_shape)?,
                        init(&format!("{mem}.keys2"), &key_shape)?,
                        init(&format!("{mem}.values"), &[m.keys * m.keys, d])?,
                        m.top_k,
                    );
                    let bn = &memory.query_norm;
                    bn.gamma
                        .set_value(init(&format!("{mem}.bn_q.weight"), &[q])?);
                    bn.beta.set_value(init(&format!("{mem}.bn_q.bias"), &[q])?);
                    bn.set_running_stats(
                        init(&format!("{mem}.bn_q.running_mean"), &[q])?,
                        init(&format!("{mem}.bn_q.running_var"), &[q])?,
                    );
                    // Inference by default; `train()` switches to batch
                    // statistics.
                    memory.set_training(false);
                    FeedForward::Memory(memory)
                }
                _ => FeedForward::Mlp {
                    c_fc: load_linear(init, &format!("{h}.mlp.c_fc"), d, 4 * d)?,
                    c_proj: load_linear(init, &format!("{h}.mlp.c_proj"), 4 * d, d)?,
                },
            };
            blocks.push(Block {
                ln_1,
                c_attn,
                attn_proj,
                ln_2,
                ffn,
            });
        }
        let ln_f = load_layer_norm(init, "ln_f", d)?;
        Ok(Self {
            config,
            wte: Var::parameter(init("wte.weight", &[v, d])?),
            wpe: Var::parameter(init("wpe.weight", &[p, d])?),
            blocks,
            ln_f,
        })
    }

    pub fn config(&self) -> Gpt2Config {
        self.config
    }

    /// Every parameter with its checkpoint name, in a fixed order.
    pub fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut out = vec![
            ("wte.weight".to_string(), self.wte.clone()),
            ("wpe.weight".to_string(), self.wpe.clone()),
        ];
        let push_ln = |out: &mut Vec<(String, Var)>, name: &str, ln: &LayerNorm| {
            out.push((format!("{name}.weight"), ln.gamma.clone()));
            out.push((format!("{name}.bias"), ln.beta.clone()));
        };
        let push_linear = |out: &mut Vec<(String, Var)>, name: &str, l: &Linear| {
            out.push((format!("{name}.weight"), l.weight.clone()));
            out.push((
                format!("{name}.bias"),
                l.bias.clone().expect("GPT-2 layers have biases"),
            ));
        };
        for (l, b) in self.blocks.iter().enumerate() {
            let h = format!("h.{l}");
            push_ln(&mut out, &format!("{h}.ln_1"), &b.ln_1);
            push_linear(&mut out, &format!("{h}.attn.c_attn"), &b.c_attn);
            push_linear(&mut out, &format!("{h}.attn.c_proj"), &b.attn_proj);
            push_ln(&mut out, &format!("{h}.ln_2"), &b.ln_2);
            match &b.ffn {
                FeedForward::Mlp { c_fc, c_proj } => {
                    push_linear(&mut out, &format!("{h}.mlp.c_fc"), c_fc);
                    push_linear(&mut out, &format!("{h}.mlp.c_proj"), c_proj);
                }
                FeedForward::Memory(m) => {
                    out.push((format!("{h}.mem.query.weight"), m.query.weight.clone()));
                    let bn = &m.query_norm;
                    out.push((format!("{h}.mem.bn_q.weight"), bn.gamma.clone()));
                    out.push((format!("{h}.mem.bn_q.bias"), bn.beta.clone()));
                    out.push((format!("{h}.mem.keys1"), m.keys1.clone()));
                    out.push((format!("{h}.mem.keys2"), m.keys2.clone()));
                    out.push((format!("{h}.mem.values"), m.values.clone()));
                }
            }
        }
        push_ln(&mut out, "ln_f", &self.ln_f);
        out
    }

    /// Non-trainable state with its checkpoint name: a memory's running
    /// query statistics (`h.{l}.mem.bn_q.running_mean`, `running_var`).
    pub fn named_buffers(&self) -> Vec<(String, Var)> {
        let mut out = Vec::new();
        for (l, b) in self.blocks.iter().enumerate() {
            if let FeedForward::Memory(m) = &b.ffn {
                let [mean, var] = <[Var; 2]>::try_from(m.query_norm.buffers())
                    .unwrap_or_else(|_| unreachable!("batch norm has two buffers"));
                out.push((format!("h.{l}.mem.bn_q.running_mean"), mean));
                out.push((format!("h.{l}.mem.bn_q.running_var"), var));
            }
        }
        out
    }

    /// Everything a checkpoint stores: parameters, then buffers.
    pub fn named_state(&self) -> Vec<(String, Var)> {
        let mut out = self.named_parameters();
        out.extend(self.named_buffers());
        out
    }

    /// Saves the parameters as a safetensors file with Hugging Face names,
    /// loadable by [`from_safetensors`](Self::from_safetensors) (and by
    /// `transformers`, given a matching `config.json`).
    pub fn save_safetensors(&self, path: impl AsRef<std::path::Path>) -> io::Result<()> {
        self.save_safetensors_as(path, Dtype::F32)
    }

    /// Like [`save_safetensors`](Self::save_safetensors) with every
    /// parameter stored as `dtype`: `F32`, or `BF16` for a file half the
    /// size. Loading expands `BF16` back to `f32`.
    pub fn save_safetensors_as(
        &self,
        path: impl AsRef<std::path::Path>,
        dtype: Dtype,
    ) -> io::Result<()> {
        let named = self.named_state();
        let values: Vec<Tensor> = named.iter().map(|(_, v)| v.value().clone()).collect();
        let entries: Vec<(&str, &Tensor)> = named
            .iter()
            .zip(&values)
            .map(|((n, _), t)| (n.as_str(), t))
            .collect();
        let meta = self.checkpoint_metadata();
        let meta: Vec<(&str, &str)> = meta.iter().map(|(k, v)| (*k, v.as_str())).collect();
        ferron_tensor::safetensors::save_as(path, &entries, dtype, &meta)
    }

    /// Metadata a checkpoint of this model needs besides its tensors:
    /// `format = pt`, and the memory's `top_k` if it has one. Code that
    /// writes [`named_parameters`](Self::named_parameters) itself should
    /// store these too.
    pub fn checkpoint_metadata(&self) -> Vec<(&'static str, String)> {
        let mut meta = vec![("format", "pt".to_string())];
        if let Some(m) = self.config.memory {
            meta.push((TOP_K_KEY, m.top_k.to_string()));
        }
        meta
    }

    /// The memory layer, if the model has one.
    pub fn memory(&self) -> Option<&ProductKeyMemory> {
        self.blocks.iter().find_map(|b| match &b.ffn {
            FeedForward::Memory(m) => Some(m),
            FeedForward::Mlp { .. } => None,
        })
    }

    /// Rounds every weight matrix and embedding to `bits`-bit integers and
    /// back (see [`fake_quantize`]), to measure what storing them that way
    /// would cost in quality. Each output channel gets its own scale: a
    /// column of a linear layer's `[in, out]` weight, a row of an embedding
    /// (for the tied output layer, one row per vocabulary entry), a row of a
    /// memory's keys or values. Biases and layer norms, under 1% of the
    /// parameters, are left alone.
    ///
    /// The model still computes in `f32`, so this changes neither its
    /// memory use nor its speed. Returns the bytes the parameters would
    /// take if really stored that way, scales included.
    pub fn fake_quantize(&self, bits: u32) -> usize {
        let mut bytes = 0;
        for (name, p) in self.named_parameters() {
            let shape = p.shape();
            let numel: usize = shape.iter().product();
            if shape.len() < 2 {
                bytes += numel * 4;
                continue;
            }
            let by_row =
                matches!(name.as_str(), "wte.weight" | "wpe.weight") || is_memory_table(&name);
            // Rows of a lookup table, or columns (output channels) of a
            // matrix; [heads, keys, key_dim] sub-keys are rows of
            // key_dim values.
            let width = shape[shape.len() - 1];
            let flat = p.value().reshape(&[numel / width, width]);
            let axis = usize::from(!by_row);
            let channels = flat.shape()[axis];
            p.set_value(fake_quantize(&flat, axis, bits).reshape(&shape));
            bytes += (numel * bits as usize).div_ceil(8) + channels * 4;
        }
        bytes
    }

    /// Final hidden states `[batch, T, n_embd]` (after `ln_f`) for `ids`,
    /// which holds `batch` rows of `T` token ids.
    ///
    /// # Panics
    /// If `ids` does not split into `batch` rows, a row is longer than
    /// `n_positions`, or an id is outside the vocabulary.
    pub fn hidden_states(&self, ids: &[usize], batch: usize) -> Var {
        self.run(ids, batch, None)
    }

    /// An empty key/value cache for [`hidden_states_cached`](Self::hidden_states_cached).
    pub fn new_cache(&self) -> KvCache {
        KvCache {
            layers: vec![None; self.config.n_layer],
            len: 0,
            batch: 0,
        }
    }

    /// Like [`hidden_states`](Self::hidden_states) for `ids` that continue
    /// the sequence already in `cache` (positions `cache.len()..`): only the
    /// new tokens are processed, attending over the cached keys and values,
    /// and the cache is extended with them. Meant for inference — no
    /// gradient flows into cached positions.
    ///
    /// # Panics
    /// As for `hidden_states`, counting cached positions towards
    /// `n_positions`; or if `batch` differs from earlier calls.
    pub fn hidden_states_cached(&self, ids: &[usize], batch: usize, cache: &mut KvCache) -> Var {
        self.run(ids, batch, Some(cache))
    }

    fn run(&self, ids: &[usize], batch: usize, mut cache: Option<&mut KvCache>) -> Var {
        let cfg = self.config;
        assert!(
            batch > 0 && !ids.is_empty() && ids.len().is_multiple_of(batch),
            "{} ids do not split into {batch} non-empty rows",
            ids.len()
        );
        let t = ids.len() / batch;
        let past = match cache.as_deref() {
            Some(c) => {
                assert!(
                    c.len == 0 || c.batch == batch,
                    "cache holds batch {}, got {batch}",
                    c.batch
                );
                c.len
            }
            None => 0,
        };
        assert!(
            past + t <= cfg.n_positions,
            "sequence length {} exceeds n_positions {}",
            past + t,
            cfg.n_positions
        );
        let d = cfg.n_embd;
        let positions: Vec<usize> = (past..past + t).collect();
        let mut x = self
            .wte
            .select_rows(ids)
            .reshape(&[batch, t, d])
            .add(&self.wpe.select_rows(&positions));
        for (l, b) in self.blocks.iter().enumerate() {
            let layer_cache = cache.as_deref_mut().map(|c| &mut c.layers[l]);
            x = x.add(&self.attention(b, &b.ln_1.forward(&x), layer_cache));
            x = x.add(&b.ffn.forward(&b.ln_2.forward(&x)));
        }
        if let Some(c) = cache {
            c.len = past + t;
            c.batch = batch;
        }
        self.ln_f.forward(&x)
    }

    fn attention(&self, b: &Block, x: &Var, cache: Option<&mut Option<(Tensor, Tensor)>>) -> Var {
        let s = x.shape();
        let (n, t, d) = (s[0], s[1], s[2]);
        let heads = self.config.n_head;
        let qkv = b.c_attn.forward(x);
        if cache.is_none() {
            // Training and plain scoring: attention reads the packed
            // projection directly and writes the merged heads.
            return b.attn_proj.forward(&packed_attention(&qkv, heads, true));
        }
        let split = |i: usize| {
            qkv.narrow(-1, i * d, d)
                .reshape(&[n, t, heads, d / heads])
                .permute(&[0, 2, 1, 3])
        };
        let (q, mut k, mut v) = (split(0), split(1), split(2));
        if let Some(slot) = cache {
            // Keys and values are [n, heads, T, d/heads]; extend along T.
            let (k_all, v_all) = match slot.take() {
                Some((pk, pv)) => (
                    Tensor::concat(&[&pk, &k.value()], 2),
                    Tensor::concat(&[&pv, &v.value()], 2),
                ),
                None => (k.value().clone(), v.value().clone()),
            };
            k = Var::constant(k_all.clone());
            v = Var::constant(v_all.clone());
            *slot = Some((k_all, v_all));
        }
        // Causal over the cached and new positions: the queries are the
        // last t of them. Fused on a GPU; no mask tensor either way.
        let y = attention(&q, &k, &v, true);
        b.attn_proj
            .forward(&y.permute(&[0, 2, 1, 3]).reshape(&[n, t, d]))
    }

    /// Projects hidden states onto the vocabulary with the tied embedding:
    /// `[…, n_embd]` → `[…, vocab_size]`.
    pub fn lm_head(&self, hidden: &Var) -> Var {
        flat_matmul(hidden, &self.wte, true)
    }

    /// Next-token logits `[batch, T, vocab_size]` for every position.
    pub fn logits(&self, ids: &[usize], batch: usize) -> Var {
        self.lm_head(&self.hidden_states(ids, batch))
    }

    /// Continues `prompt` by `max_new_tokens` tokens, returning only the new
    /// tokens. Stops early once the model has seen `n_positions` tokens (its
    /// context limit). Uses a [`KvCache`] and runs without recording
    /// gradients.
    pub fn generate(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        sampling: Sampling,
        rng: &mut Rng,
    ) -> Vec<usize> {
        let mut tokens = Vec::new();
        self.generate_with(prompt, max_new_tokens, sampling, rng, |t| {
            tokens.push(t);
            true
        });
        tokens
    }

    /// Like [`generate`](Self::generate), but hands each new token to
    /// `on_token` as soon as it is chosen (for streaming output) and stops
    /// when `on_token` returns `false` (e.g. at an end-of-text token).
    pub fn generate_with(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        sampling: Sampling,
        rng: &mut Rng,
        mut on_token: impl FnMut(usize) -> bool,
    ) {
        assert!(
            !prompt.is_empty(),
            "generate needs at least one prompt token"
        );
        let mut cache = self.new_cache();
        no_grad(|| {
            // The prompt goes through in one pass, then one token per step.
            let mut feed = prompt.to_vec();
            for _ in 0..max_new_tokens {
                if cache.len() + feed.len() > self.config.n_positions {
                    break;
                }
                let h = self.hidden_states_cached(&feed, 1, &mut cache);
                let last = h.narrow(1, feed.len() - 1, 1);
                let logits = self.lm_head(&last).value().clone().into_vec();
                let token = pick(&logits, sampling, rng);
                if !on_token(token) {
                    break;
                }
                feed = vec![token];
            }
        });
    }
}

/// Cached attention keys and values for incremental decoding (see
/// [`Gpt2::hidden_states_cached`]).
#[derive(Clone)]
pub struct KvCache {
    /// Per layer: keys and values, each `[batch, heads, len, head_dim]`.
    layers: Vec<Option<(Tensor, Tensor)>>,
    len: usize,
    batch: usize,
}

impl KvCache {
    /// Number of cached positions.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Chooses a token from `logits` according to `sampling`.
fn pick(logits: &[f32], sampling: Sampling, rng: &mut Rng) -> usize {
    let argmax = || {
        logits
            .iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |best, (i, &v)| {
                if v > best.1 { (i, v) } else { best }
            })
            .0
    };
    match sampling {
        Sampling::Greedy => argmax(),
        Sampling::TopK { k, temperature } => {
            if k <= 1 || temperature <= 0.0 {
                return argmax();
            }
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            let k = k.min(idx.len());
            idx.select_nth_unstable_by(k - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
            idx.truncate(k);
            let max = idx
                .iter()
                .map(|&i| logits[i])
                .fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = idx
                .iter()
                .map(|&i| ((logits[i] - max) / temperature).exp())
                .collect();
            let total: f32 = weights.iter().sum();
            let mut r = rng.next_f32() * total;
            for (&i, &w) in idx.iter().zip(&weights) {
                if r < w {
                    return i;
                }
                r -= w;
            }
            *idx.last().expect("k >= 1")
        }
    }
}

impl Module for Gpt2 {
    /// `input` holds `[batch, T]` token ids (as floats); returns logits
    /// `[batch, T, vocab_size]`.
    fn forward(&self, input: &Var) -> Var {
        let shape = input.shape();
        assert_eq!(
            shape.len(),
            2,
            "GPT-2 input must be [batch, T], got {shape:?}"
        );
        let ids: Vec<usize> = input.value().data().iter().map(|&v| v as usize).collect();
        self.logits(&ids, shape[0])
    }

    fn parameters(&self) -> Vec<Var> {
        self.named_parameters()
            .into_iter()
            .map(|(_, v)| v)
            .collect()
    }

    fn buffers(&self) -> Vec<Var> {
        self.named_buffers().into_iter().map(|(_, v)| v).collect()
    }

    /// Only a memory layer behaves differently: its query batch norm uses
    /// batch statistics in training mode. Models start in evaluation mode.
    fn set_training(&self, training: bool) {
        if let Some(m) = self.memory() {
            m.set_training(training);
        }
    }
}
