use std::cell::RefCell;

use ferron_autograd::Var;
use ferron_tensor::{Rng, Tensor};

use crate::{BatchNorm, Linear, Module};

/// Product-key memory (Lample et al., 2019): a large table of learned
/// value vectors, of which each input reads only the `top_k` whose keys
/// best match it.
///
/// ```text
/// q      = norm(x · W_q)                       [2·key_dim], split into q₁, q₂
/// s₁, s₂ = q₁ · K₁ᵀ, q₂ · K₂ᵀ                   one score per sub-key (keys of each)
/// slots  = top_k of s₁[i] + s₂[j]              over all keys² pairs (i, j), slot i·keys + j
/// out    = Σ softmax(scores)ₘ · V[slotₘ]       V: [keys², dim]
/// ```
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
    /// Query projection `[dim, 2·key_dim]`, no bias.
    pub query: Linear,
    /// Batch norm on the query, `[2·key_dim]` features.
    pub query_norm: BatchNorm,
    /// Sub-keys for the first query half, `[keys, key_dim]`.
    pub keys1: Var,
    /// Sub-keys for the second query half, `[keys, key_dim]`.
    pub keys2: Var,
    /// The memory, `[keys², dim]`.
    pub values: Var,
    top_k: usize,
    hits: RefCell<Vec<u32>>,
}

impl ProductKeyMemory {
    /// A memory of `keys²` slots read by inputs of width `dim`. Query and
    /// keys are drawn so that scores start with unit variance; values from
    /// N(0, 1/dim).
    ///
    /// # Panics
    /// As for [`from_tensors`](Self::from_tensors).
    pub fn new(dim: usize, key_dim: usize, keys: usize, top_k: usize, rng: &mut Rng) -> Self {
        let std = |fan_in: usize| 1.0 / (fan_in as f32).sqrt();
        Self::from_tensors(
            Tensor::randn(&[dim, 2 * key_dim], 0.0, std(dim), rng),
            Tensor::randn(&[keys, key_dim], 0.0, std(key_dim), rng),
            Tensor::randn(&[keys, key_dim], 0.0, std(key_dim), rng),
            Tensor::randn(&[keys * keys, dim], 0.0, std(dim), rng),
            top_k,
        )
    }

    /// Builds the layer from explicit tensors: the query weight
    /// `[dim, 2·key_dim]`, both sub-key sets `[keys, key_dim]` and the
    /// values `[keys², dim]`. The query norm starts as the identity (set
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
            k1.len() == 2 && k1 == k2,
            "sub-keys must be two [keys, key_dim] matrices, got {k1:?} and {k2:?}"
        );
        let (keys, key_dim) = (k1[0], k1[1]);
        assert!(
            v.len() == 2 && v[0] == keys * keys,
            "values must be [keys² = {}, dim], got {v:?}",
            keys * keys
        );
        assert_eq!(
            q,
            [v[1], 2 * key_dim],
            "query weight must be [dim, 2·key_dim]"
        );
        assert!(
            (1..=keys).contains(&top_k),
            "top_k {top_k} must be between 1 and keys ({keys})"
        );
        Self {
            query: Linear::from_tensors(query, None),
            query_norm: BatchNorm::new_1d(2 * key_dim),
            keys1: Var::parameter(keys1),
            keys2: Var::parameter(keys2),
            values: Var::parameter(values),
            top_k,
            hits: RefCell::new(vec![0; keys * keys]),
        }
    }

    /// Sub-keys per query half; the memory has `keys()²` slots.
    pub fn keys(&self) -> usize {
        self.keys1.shape()[0]
    }

    /// Width of each query half.
    pub fn key_dim(&self) -> usize {
        self.keys1.shape()[1]
    }

    /// Number of memory slots, `keys()²`.
    pub fn slots(&self) -> usize {
        self.values.shape()[0]
    }

    /// Slots read per input.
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

    /// The slots each of `n` queries reads: for query `r`, entries
    /// `r·top_k..(r+1)·top_k` of the three returned lists give the slot and
    /// its first- and second-half sub-key indices.
    fn select(&self, q1: &Tensor, q2: &Tensor, n: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let (keys, k) = (self.keys(), self.top_k);
        // Scores for every sub-key; on a GPU these are computed there and
        // downloaded, as the search itself runs on the CPU.
        let s1 = q1.matmul_nt(&self.keys1.value());
        let s2 = q2.matmul_nt(&self.keys2.value());
        let (s1, s2) = (s1.data(), s2.data());
        let mut slots = Vec::with_capacity(n * k);
        let mut sub1 = Vec::with_capacity(n * k);
        let mut sub2 = Vec::with_capacity(n * k);
        let mut candidates = Vec::with_capacity(k * k);
        let mut hits = self.hits.borrow_mut();
        for r in 0..n {
            let (row1, row2) = (&s1[r * keys..][..keys], &s2[r * keys..][..keys]);
            let best1 = top_k_indices(row1, k);
            let best2 = top_k_indices(row2, k);
            candidates.clear();
            for &i in &best1 {
                for &j in &best2 {
                    candidates.push((row1[i] + row2[j], i, j));
                }
            }
            let chosen = top_k_by(&mut candidates, k, |c| c.0);
            for &(_, i, j) in chosen {
                let slot = i * keys + j;
                hits[slot] = hits[slot].saturating_add(1);
                slots.push(slot);
                sub1.push(i);
                sub2.push(j);
            }
        }
        (slots, sub1, sub2)
    }
}

/// Indices of the `k` largest values (in no particular order); NaN counts
/// as smallest.
fn top_k_indices(values: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..values.len()).collect();
    top_k_by(&mut idx, k, |&i| values[i]).to_vec()
}

/// Reorders `items` so its first `k` hold the `k` largest by `score`, and
/// returns them. Ties are broken arbitrarily, but the same input always
/// gives the same result.
fn top_k_by<T>(items: &mut [T], k: usize, score: impl Fn(&T) -> f32) -> &[T] {
    let k = k.min(items.len());
    if k > 0 && k < items.len() {
        let key = |x: &T| {
            let s = score(x);
            if s.is_nan() { f32::NEG_INFINITY } else { s }
        };
        items.select_nth_unstable_by(k - 1, |a, b| key(b).total_cmp(&key(a)));
    }
    &items[..k]
}

impl Module for ProductKeyMemory {
    /// `[…, dim]` → `[…, dim]`, each position read independently.
    fn forward(&self, input: &Var) -> Var {
        let shape = input.shape();
        let dim = *shape.last().expect("memory input needs dimensions");
        let n: usize = shape[..shape.len() - 1].iter().product();
        let (h, k) = (self.key_dim(), self.top_k);
        let x = input.reshape(&[n, dim]);
        let q = self.query_norm.forward(&self.query.forward(&x));
        let (q1, q2) = (q.narrow(-1, 0, h), q.narrow(-1, h, h));
        let (slots, sub1, sub2) = self.select(&q1.value(), &q2.value(), n);

        // The chosen pairs' scores again, now through the graph: each
        // query's k selected sub-keys [n, k, h] times the query [n, h, 1].
        let score = |keys: &Var, sub: &[usize], q: &Var| {
            keys.select_rows(sub)
                .reshape(&[n, k, h])
                .matmul(&q.reshape(&[n, h, 1]))
                .reshape(&[n, k])
        };
        let weights = score(&self.keys1, &sub1, &q1)
            .add(&score(&self.keys2, &sub2, &q2))
            .softmax(-1);
        let read = self.values.select_rows(&slots).reshape(&[n, k, dim]);
        let out = weights.reshape(&[n, 1, k]).matmul(&read);
        out.reshape(&shape)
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
