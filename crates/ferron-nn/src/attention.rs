//! Attention (Vaswani et al., 2017) and a pre-norm Transformer block.

use ferron_autograd::Var;
use ferron_tensor::{Rng, Tensor};

use crate::{LayerNorm, Linear, Module, ReLU, Sequential};

/// Large negative value used for masked positions (finite, so fully masked
/// rows cannot produce NaN).
const MASKED: f32 = -1e9;

/// `softmax(Q·Kᵀ / √d + mask) · V` over the last two dimensions.
///
/// `q` is `[…, Tq, d]`, `k` and `v` are `[…, Tk, d]` / `[…, Tk, dv]`.
/// `mask` (additive, broadcast to `[…, Tq, Tk]`) holds 0 where attention is
/// allowed and a large negative number where it is not — see [`causal_mask`].
pub fn scaled_dot_product_attention(q: &Var, k: &Var, v: &Var, mask: Option<&Tensor>) -> Var {
    let d = *q.shape().last().expect("attention inputs need dimensions");
    let scores = q.matmul(&k.t()).mul_scalar(1.0 / (d as f32).sqrt());
    let scores = match mask {
        Some(m) => scores.add(&Var::constant(m.clone())),
        None => scores,
    };
    scores.softmax(-1).matmul(v)
}

/// Causal (or full) attention `softmax(Q·Kᵀ / √d)·V` as one operation,
/// for `q` `[…, Tq, d]` and `k`, `v` `[…, Tk, d]` (same leading dims).
///
/// With `causal`, the queries are the last `Tq` of the `Tk` positions
/// (all of them in training; the new ones when decoding with a key/value
/// cache) and each sees only its own and earlier positions — no mask
/// tensor needed. On a GPU this runs as fused kernels that never store the
/// `[Tq, Tk]` scores (see [`Tensor::attention`]); elsewhere it is the same
/// computation as [`scaled_dot_product_attention`] with a causal mask.
pub fn attention(q: &Var, k: &Var, v: &Var, causal: bool) -> Var {
    let d = *q.shape().last().expect("attention inputs need dimensions");
    let scale = 1.0 / (d as f32).sqrt();
    let (out, lse) = q.value().attention(&k.value(), &v.value(), scale, causal);
    Var::from_op(
        "attention",
        out,
        vec![q.clone(), k.clone(), v.clone()],
        move |g, p, out| {
            let (dq, dk, dv) = p[0].value().attention_backward(
                &p[1].value(),
                &p[2].value(),
                out,
                &lse,
                g,
                scale,
                causal,
            );
            vec![Some(dq), Some(dk), Some(dv)]
        },
    )
}

/// [`attention`] straight from a packed projection `qkv` `[n, t, 3·D]`
/// (Q, K, V side by side, each `heads` heads of `D / heads`), returning
/// the heads side by side, `[n, t, D]`. Saves the split and merge copies
/// (and their gradients): a GPU reads and writes the packed layout in
/// place (see [`Tensor::packed_attention`]).
pub fn packed_attention(qkv: &Var, heads: usize, causal: bool) -> Var {
    let d = qkv.shape()[2] / 3 / heads;
    let scale = 1.0 / (d as f32).sqrt();
    let (out, lse) = qkv.value().packed_attention(heads, scale, causal);
    Var::from_op(
        "packed_attention",
        out,
        vec![qkv.clone()],
        move |g, p, out| {
            vec![Some(p[0].value().packed_attention_backward(
                heads, out, &lse, g, scale, causal,
            ))]
        },
    )
}

/// A `[t, t]` additive mask that stops position `i` from attending to any
/// later position `j > i` (for autoregressive models).
pub fn causal_mask(t: usize) -> Tensor {
    let mut m = Tensor::zeros(&[t, t]);
    for i in 0..t {
        for j in i + 1..t {
            m.data_mut()[i * t + j] = MASKED;
        }
    }
    m
}

/// A `[batch, 1, 1, t]` additive mask that stops attention to padding:
/// `tokens` holds `batch` rows of `t` ids, and keys whose id is `pad` get a
/// large negative score. Broadcasts against `[batch, heads, Tq, t]` scores.
///
/// # Panics
/// If `tokens.len()` is not a multiple of `batch`.
pub fn padding_mask(tokens: &[usize], batch: usize, pad: usize) -> Tensor {
    assert!(
        batch > 0 && tokens.len().is_multiple_of(batch),
        "{} tokens do not split into {batch} rows",
        tokens.len()
    );
    let t = tokens.len() / batch;
    let data = tokens
        .iter()
        .map(|&id| if id == pad { MASKED } else { 0.0 })
        .collect();
    Tensor::new(data, &[batch, 1, 1, t])
}

/// Multi-head attention: projects queries, keys and values, attends in
/// `heads` subspaces in parallel, and projects the concatenation back.
pub struct MultiHeadAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    heads: usize,
    dim: usize,
}

impl MultiHeadAttention {
    /// Attention over `dim`-sized embeddings split across `heads` heads.
    ///
    /// # Panics
    /// If `dim` is not divisible by `heads`.
    pub fn new(dim: usize, heads: usize, rng: &mut Rng) -> Self {
        assert!(
            heads > 0 && dim.is_multiple_of(heads),
            "dim {dim} must be divisible by heads {heads}"
        );
        Self {
            q: Linear::new(dim, dim, rng),
            k: Linear::new(dim, dim, rng),
            v: Linear::new(dim, dim, rng),
            out: Linear::new(dim, dim, rng),
            heads,
            dim,
        }
    }

    /// `[N, T, dim]` → `[N, heads, T, dim/heads]`.
    fn split_heads(&self, x: &Var) -> Var {
        let s = x.shape();
        x.reshape(&[s[0], s[1], self.heads, self.dim / self.heads])
            .permute(&[0, 2, 1, 3])
    }

    /// Attends from `query` `[N, Tq, dim]` over `key`/`value` `[N, Tk, dim]`.
    pub fn attend(&self, query: &Var, key: &Var, value: &Var, mask: Option<&Tensor>) -> Var {
        let (n, tq) = (query.shape()[0], query.shape()[1]);
        let q = self.split_heads(&self.q.forward(query));
        let k = self.split_heads(&self.k.forward(key));
        let v = self.split_heads(&self.v.forward(value));
        let heads = scaled_dot_product_attention(&q, &k, &v, mask);
        let merged = heads.permute(&[0, 2, 1, 3]).reshape(&[n, tq, self.dim]);
        self.out.forward(&merged)
    }

    /// Self-attention with an optional mask.
    pub fn self_attend(&self, x: &Var, mask: Option<&Tensor>) -> Var {
        self.attend(x, x, x, mask)
    }
}

impl Module for MultiHeadAttention {
    /// Unmasked self-attention.
    fn forward(&self, input: &Var) -> Var {
        self.self_attend(input, None)
    }

    fn parameters(&self) -> Vec<Var> {
        [&self.q, &self.k, &self.v, &self.out]
            .iter()
            .flat_map(|l| l.parameters())
            .collect()
    }
}

/// A pre-norm Transformer block:
/// `x + Attn(LN(x))`, then `x + FFN(LN(x))` with a ReLU feed-forward layer.
pub struct TransformerBlock {
    attention: MultiHeadAttention,
    norm1: LayerNorm,
    norm2: LayerNorm,
    ffn: Sequential,
    causal: bool,
}

impl TransformerBlock {
    /// A block over `dim`-sized embeddings with a `hidden`-wide feed-forward
    /// layer.
    pub fn new(dim: usize, heads: usize, hidden: usize, rng: &mut Rng) -> Self {
        Self {
            attention: MultiHeadAttention::new(dim, heads, rng),
            norm1: LayerNorm::new(dim),
            norm2: LayerNorm::new(dim),
            ffn: Sequential::new()
                .add(Linear::new(dim, hidden, rng))
                .add(ReLU)
                .add(Linear::new(hidden, dim, rng)),
            causal: false,
        }
    }

    /// Masks future positions (for autoregressive / decoder-style models).
    pub fn causal(mut self) -> Self {
        self.causal = true;
        self
    }

    /// The block with an extra additive attention `mask` (e.g. a
    /// [`padding_mask`]), combined with the causal mask if the block is
    /// causal.
    pub fn forward_masked(&self, input: &Var, mask: Option<&Tensor>) -> Var {
        let mask = combine(self.causal.then(|| causal_for(input)), mask, input);
        let x = input.add(
            &self
                .attention
                .self_attend(&self.norm1.forward(input), mask.as_ref()),
        );
        x.add(&self.ffn.forward(&self.norm2.forward(&x)))
    }
}

/// The causal mask for `[N, T, dim]` input, placed with it.
fn causal_for(input: &Var) -> Tensor {
    causal_mask(input.shape()[1])
}

/// Sum of the optional additive masks, placed with `input`.
fn combine(a: Option<Tensor>, b: Option<&Tensor>, input: &Var) -> Option<Tensor> {
    let m = match (a, b) {
        (Some(a), Some(b)) => Some(a.add(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b.clone()),
        (None, None) => None,
    };
    m.map(|m| m.to_device_of(&input.value()))
}

impl Module for TransformerBlock {
    fn forward(&self, input: &Var) -> Var {
        self.forward_masked(input, None)
    }

    fn parameters(&self) -> Vec<Var> {
        let mut p = self.attention.parameters();
        p.extend(self.norm1.parameters());
        p.extend(self.norm2.parameters());
        p.extend(self.ffn.parameters());
        p
    }

    fn set_training(&self, training: bool) {
        self.ffn.set_training(training);
    }
}

/// A pre-norm Transformer decoder block for encoder–decoder models:
/// `x + SelfAttn(LN(x))` (causal), then `x + CrossAttn(LN(x), memory)`
/// over the encoder output, then `x + FFN(LN(x))`.
pub struct TransformerDecoderBlock {
    self_attention: MultiHeadAttention,
    cross_attention: MultiHeadAttention,
    norm1: LayerNorm,
    norm2: LayerNorm,
    norm3: LayerNorm,
    ffn: Sequential,
}

impl TransformerDecoderBlock {
    /// A block over `dim`-sized embeddings with a `hidden`-wide feed-forward
    /// layer.
    pub fn new(dim: usize, heads: usize, hidden: usize, rng: &mut Rng) -> Self {
        Self {
            self_attention: MultiHeadAttention::new(dim, heads, rng),
            cross_attention: MultiHeadAttention::new(dim, heads, rng),
            norm1: LayerNorm::new(dim),
            norm2: LayerNorm::new(dim),
            norm3: LayerNorm::new(dim),
            ffn: Sequential::new()
                .add(Linear::new(dim, hidden, rng))
                .add(ReLU)
                .add(Linear::new(hidden, dim, rng)),
        }
    }

    /// Decodes `input` `[N, T, dim]` attending to the encoder output
    /// `memory` `[N, S, dim]`; `memory_mask` (additive, e.g. a
    /// [`padding_mask`] of the source) hides memory positions.
    pub fn forward_with_memory(
        &self,
        input: &Var,
        memory: &Var,
        memory_mask: Option<&Tensor>,
    ) -> Var {
        let causal = combine(Some(causal_for(input)), None, input);
        let x = input.add(
            &self
                .self_attention
                .self_attend(&self.norm1.forward(input), causal.as_ref()),
        );
        let memory_mask = combine(None, memory_mask, input);
        let x = x.add(&self.cross_attention.attend(
            &self.norm2.forward(&x),
            memory,
            memory,
            memory_mask.as_ref(),
        ));
        x.add(&self.ffn.forward(&self.norm3.forward(&x)))
    }
}

impl Module for TransformerDecoderBlock {
    /// Decoder-only use, with no encoder: causal self-attention and the
    /// feed-forward layer (cross-attention is skipped). Use
    /// [`forward_with_memory`](Self::forward_with_memory) in an
    /// encoder–decoder model.
    fn forward(&self, input: &Var) -> Var {
        let causal = combine(Some(causal_for(input)), None, input);
        let x = input.add(
            &self
                .self_attention
                .self_attend(&self.norm1.forward(input), causal.as_ref()),
        );
        x.add(&self.ffn.forward(&self.norm3.forward(&x)))
    }

    fn parameters(&self) -> Vec<Var> {
        let mut p = self.self_attention.parameters();
        p.extend(self.cross_attention.parameters());
        p.extend(self.norm1.parameters());
        p.extend(self.norm2.parameters());
        p.extend(self.norm3.parameters());
        p.extend(self.ffn.parameters());
        p
    }

    fn set_training(&self, training: bool) {
        self.ffn.set_training(training);
    }
}
