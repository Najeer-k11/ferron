use std::cell::RefCell;

use ferron_autograd::Var;
use ferron_tensor::{Rng, Tensor};

use crate::{BatchNorm, Linear, Module};

/// Product-key memory (Lample et al., 2019): a large table of learned
/// value vectors, of which each input reads only the `top_k` whose keys
/// best match it, once per head.
///
/// ```text
/// for each head h (own query projection and sub-keys, shared values):
///     q      = norm(x · W_q)ₕ                  [2·key_dim], split into q₁, q₂
///     s₁, s₂ = q₁ · K₁ₕᵀ, q₂ · K₂ₕᵀ             one score per sub-key (keys of each)
///     slots  = top_k of s₁[i] + s₂[j]          over all keys² pairs (i, j), slot i·keys + j
///     readₕ  = Σ softmax(scores)ₘ · V[slotₘ]   V: [keys², dim]
/// out = Σₕ readₕ
/// ```
///
/// Heads look at the input in different ways, so together they read more
/// of the table than one head does.
///
/// The top `top_k` pairs always lie within the top `top_k` of `s₁` crossed
/// with the top `top_k` of `s₂`, so the search scores `2·keys` sub-keys
/// and `top_k²` candidates instead of all `keys²` slots — and the result
/// is the exact top `top_k`, not an approximation. Storage grows with
/// `keys²`, compute only with `keys`.
///
/// Choosing the slots is not differentiable; gradients flow through the
/// chosen slots' scores into the query and the selected keys, and into
/// the selected value rows (only those rows get a non-zero gradient).
///
/// The query is batch-normalized, as in the paper: each query dimension is
/// standardized across the inputs of a batch, which spreads the queries
/// over the key space. A per-input norm (layer norm) lets every input
/// point the same way and read the same few slots. Like any
/// [`BatchNorm`], the layer uses batch statistics in training mode (the
/// default) and running averages in evaluation mode — which inference
/// needs, as a single token has no batch statistics.
///
/// The layer counts how often each slot is read (see
/// [`slot_hits`](Self::slot_hits)): if training settles on a few slots,
/// most of the table is wasted.
pub struct ProductKeyMemory {
    /// Query projection for all heads, `[dim, heads·2·key_dim]` (head by
    /// head, each `[q₁ | q₂]`), no bias.
    pub query: Linear,
    /// Batch norm on the query, `heads·2·key_dim` features.
    pub query_norm: BatchNorm,
    /// Sub-keys for the first query half, `[heads, keys, key_dim]`.
    pub keys1: Var,
    /// Sub-keys for the second query half, `[heads, keys, key_dim]`.
    pub keys2: Var,
    /// The memory, `[keys², dim]`.
    pub values: Var,
    top_k: usize,
    hits: RefCell<Vec<u32>>,
}

impl ProductKeyMemory {
    /// A memory of `keys²` slots read by inputs of width `dim` through
    /// `heads` heads. Query and keys are drawn so that scores start with
    /// unit variance; values from N(0, 1/dim).
    ///
    /// # Panics
    /// As for [`from_tensors`](Self::from_tensors).
    pub fn new(
        dim: usize,
        key_dim: usize,
        keys: usize,
        top_k: usize,
        heads: usize,
        rng: &mut Rng,
    ) -> Self {
        let std = |fan_in: usize| 1.0 / (fan_in as f32).sqrt();
        Self::from_tensors(
            Tensor::randn(&[dim, heads * 2 * key_dim], 0.0, std(dim), rng),
            Tensor::randn(&[heads, keys, key_dim], 0.0, std(key_dim), rng),
            Tensor::randn(&[heads, keys, key_dim], 0.0, std(key_dim), rng),
            Tensor::randn(&[keys * keys, dim], 0.0, std(dim), rng),
            top_k,
        )
    }

    /// Builds the layer from explicit tensors: the query weight
    /// `[dim, heads·2·key_dim]`, both sub-key sets `[heads, keys, key_dim]`
    /// and the values `[keys², dim]`. The query norm starts as the identity (set
    /// [`query_norm`](Self::query_norm)'s parameters and running statistics
    /// to load saved ones).
    ///
    /// # Panics
    /// If the shapes do not fit together, or `top_k` is not in `1..=keys`.
    pub fn from_tensors(
        query: Tensor,
        keys1: Tensor,
        keys2: Tensor,
        values: Tensor,
        top_k: usize,
    ) -> Self {
        let (k1, k2, v, q) = (keys1.shape(), keys2.shape(), values.shape(), query.shape());
        assert!(
            k1.len() == 3 && k1 == k2 && k1.iter().all(|&n| n > 0),
            "sub-keys must be two [heads, keys, key_dim] tensors, got {k1:?} and {k2:?}"
        );
        let (heads, keys, key_dim) = (k1[0], k1[1], k1[2]);
        assert!(
            v.len() == 2 && v[0] == keys * keys,
            "values must be [keys² = {}, dim], got {v:?}",
            keys * keys
        );
        assert_eq!(
            q,
            [v[1], heads * 2 * key_dim],
            "query weight must be [dim, heads·2·key_dim]"
        );
        assert!(
            (1..=keys).contains(&top_k),
            "top_k {top_k} must be between 1 and keys ({keys})"
        );
        Self {
            query: Linear::from_tensors(query, None),
            query_norm: BatchNorm::new_1d(heads * 2 * key_dim),
            keys1: Var::parameter(keys1),
            keys2: Var::parameter(keys2),
            values: Var::parameter(values),
            top_k,
            hits: RefCell::new(vec![0; keys * keys]),
        }
    }

    /// Number of heads, each with its own query and sub-keys.
    pub fn heads(&self) -> usize {
        self.keys1.shape()[0]
    }

    /// Sub-keys per query half and head; the memory has `keys()²` slots.
    pub fn keys(&self) -> usize {
        self.keys1.shape()[1]
    }

    /// Width of each query half.
    pub fn key_dim(&self) -> usize {
        self.keys1.shape()[2]
    }

    /// Number of memory slots, `keys()²`.
    pub fn slots(&self) -> usize {
        self.values.shape()[0]
    }

    /// Slots read per input and head.
    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// How many times each slot was read since the layer was built or
    /// [`reset_slot_hits`](Self::reset_slot_hits) was last called.
    pub fn slot_hits(&self) -> Vec<u32> {
        self.hits.borrow().clone()
    }

    /// Fraction of slots read at least once since the last reset.
    pub fn usage(&self) -> f32 {
        let hits = self.hits.borrow();
        hits.iter().filter(|&&h| h > 0).count() as f32 / hits.len() as f32
    }

    /// Zeroes the read counts.
    pub fn reset_slot_hits(&self) {
        self.hits.borrow_mut().fill(0);
    }

    /// The slots `n` inputs read, given their normalized queries
    /// `[n, heads·2·key_dim]`. Entry `(r·heads + head)·top_k + m` of the
    /// three lists is input `r`'s `m`-th read in `head`: the slot, and its
    /// first- and second-half sub-keys as rows of the `[heads·keys, key_dim]`
    /// flattened key tables.
    fn select(&self, q: &Tensor, n: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let (heads, keys, h, k) = (self.heads(), self.keys(), self.key_dim(), self.top_k);
        // Every head's sub-key scores, stacked head by head into
        // [heads·n, keys], searched in one operation — on a GPU next to the
        // scores, so only the chosen slots come back.
        let (k1, k2) = (self.keys1.value(), self.keys2.value());
        let scores = |keys_t: &Tensor, offset: usize| {
            let per_head: Vec<Tensor> = (0..heads)
                .map(|hd| {
                    q.narrow(-1, hd * 2 * h + offset, h)
                        .matmul_nt(&keys_t.narrow(0, hd, 1).reshape(&[keys, h]))
                })
                .collect();
            let refs: Vec<&Tensor> = per_head.iter().collect();
            Tensor::concat(&refs, 0)
        };
        let found = scores(&k1, 0).product_key_top_k(&scores(&k2, h), k);
        let total = n * heads * k;
        let mut slots = Vec::with_capacity(total);
        let mut sub1 = Vec::with_capacity(total);
        let mut sub2 = Vec::with_capacity(total);
        let mut hits = self.hits.borrow_mut();
        for r in 0..n {
            for hd in 0..heads {
                for &slot in &found[(hd * n + r) * k..][..k] {
                    hits[slot] = hits[slot].saturating_add(1);
                    slots.push(slot);
                    sub1.push(hd * keys + slot / keys);
                    sub2.push(hd * keys + slot % keys);
                }
            }
        }
        (slots, sub1, sub2)
    }
}

impl Module for ProductKeyMemory {
    /// `[…, dim]` → `[…, dim]`, each position read independently (in
    /// evaluation mode; training mode normalizes queries over the batch).
    fn forward(&self, input: &Var) -> Var {
        let shape = input.shape();
        let dim = *shape.last().expect("memory input needs dimensions");
        let n: usize = shape[..shape.len() - 1].iter().product();
        let (heads, h, k) = (self.heads(), self.key_dim(), self.top_k);
        let x = input.reshape(&[n, dim]);
        let q = self.query_norm.forward(&self.query.forward(&x));
        let (slots, sub1, sub2) = self.select(&q.value(), n);

        // The chosen pairs' scores again, now through the graph, and the
        // weighted read of their values: straight from the tables, without
        // gathering the k rows per (input, head) first.
        let reads = n * heads * k;
        // The query as rows of key_dim: (input, head) r has its first half
        // at row 2r and its second at 2r + 1; read j belongs to r = j / k.
        let half1: Vec<usize> = (0..reads).map(|j| 2 * (j / k)).collect();
        let half2: Vec<usize> = half1.iter().map(|&r| r + 1).collect();
        let scores = key_scores(
            &q,
            [&self.keys1, &self.keys2],
            [half1, half2],
            [sub1, sub2],
            h,
        );
        let weights = scores
            .reshape(&[n * heads, k])
            .softmax(-1)
            .reshape(&[reads]);
        let input_of: Vec<usize> = (0..reads).map(|j| j / (heads * k)).collect();
        weighted_read(&weights, &self.values, slots, input_of, n).reshape(&shape)
    }

    fn parameters(&self) -> Vec<Var> {
        let mut p = self.query.parameters();
        p.extend(self.query_norm.parameters());
        p.extend([self.keys1.clone(), self.keys2.clone(), self.values.clone()]);
        p
    }

    fn buffers(&self) -> Vec<Var> {
        self.query_norm.buffers()
    }

    fn set_training(&self, training: bool) {
        self.query_norm.set_training(training);
    }
}

/// Scores of the chosen sub-key pairs, `[reads]`: for read `j`,
/// `q_rows[half1[j]] · K₁[sub1[j]] + q_rows[half2[j]] · K₂[sub2[j]]`, with
/// the query `q` seen as rows of `width` and both key tables as
/// `[heads·keys, width]`.
fn key_scores(
    q: &Var,
    keys: [&Var; 2],
    halves: [Vec<usize>; 2],
    subs: [Vec<usize>; 2],
    width: usize,
) -> Var {
    let rows = move |t: &Tensor| t.reshape(&[t.numel() / width, width]);
    let (q_rows, k1, k2) = (
        rows(&q.value()),
        rows(&keys[0].value()),
        rows(&keys[1].value()),
    );
    let value = q_rows
        .gather_dot(&halves[0], &k1, &subs[0])
        .add(&q_rows.gather_dot(&halves[1], &k2, &subs[1]));
    Var::from_op(
        "memory_key_scores",
        value,
        vec![q.clone(), keys[0].clone(), keys[1].clone()],
        move |g, p, _| {
            let q_rows = rows(&p[0].value());
            let q_count = q_rows.shape()[0];
            let tables = [rows(&p[1].value()), rows(&p[2].value())];
            // dq: each query half gathers its reads' keys, weighted by the
            // score gradient; dK: each key gathers the queries that read it.
            let dq = p[0].requires_grad().then(|| {
                let part = |t: usize| tables[t].scatter_weighted(&subs[t], g, &halves[t], q_count);
                part(0).add(&part(1)).reshape(&p[0].shape())
            });
            let dk = |t: usize| {
                p[t + 1].requires_grad().then(|| {
                    q_rows
                        .scatter_weighted(&halves[t], g, &subs[t], tables[t].shape()[0])
                        .reshape(&p[t + 1].shape())
                })
            };
            vec![dq, dk(0), dk(1)]
        },
    )
}

/// The weighted read `[inputs, dim]`: input `i` sums `weights[j] ·
/// values[slots[j]]` over the reads `j` with `input_of[j] = i`.
fn weighted_read(
    weights: &Var,
    values: &Var,
    slots: Vec<usize>,
    input_of: Vec<usize>,
    inputs: usize,
) -> Var {
    let value = values
        .value()
        .scatter_weighted(&slots, &weights.value(), &input_of, inputs);
    Var::from_op(
        "memory_read",
        value,
        vec![weights.clone(), values.clone()],
        move |g, p, _| {
            let (w, v) = (p[0].value(), p[1].value());
            // dw[j] = g[input_of[j]] · values[slots[j]]; each value row
            // gathers the output gradients of the inputs that read it.
            let dw = p[0]
                .requires_grad()
                .then(|| g.gather_dot(&input_of, &v, &slots));
            let dv = p[1]
                .requires_grad()
                .then(|| g.scatter_weighted(&input_of, &w, &slots, v.shape()[0]));
            vec![dw, dv]
        },
    )
}
