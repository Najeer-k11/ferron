//! The search of a product-key memory as one operation.
//!
//! A product-key memory scores a query against two small sets of sub-keys
//! and needs the best pairs `(i, j)` by `s₁[i] + s₂[j]`. Done on the host,
//! every score is downloaded and the device waits for the search; as one
//! operation a backend runs it next to the scores and returns only the
//! chosen slots.

use crate::device::{DeviceOp, placement};
use crate::tensor::Tensor;

impl Tensor {
    /// For each row `r` of `self` and `other` (both `[rows, keys]`
    /// scores), the `k` best slots `i·keys + j` by `self[r, i] + other[r,
    /// j]`, best first: `rows·k` slot numbers, row by row.
    ///
    /// "Best" is a total order: a higher score, or for equal scores the
    /// lower index (NaN counts as −∞), so every backend gives the same
    /// answer. The search takes the `k` best `i` and the `k` best `j`; of
    /// the pairs they form, only those with `(a+1)·(b+1) ≤ k` (by rank `a`
    /// of `i` and `b` of `j`) can be among the `k` best, since every pair
    /// that ranks no lower in both scores is at least as good — about
    /// `k·ln k` candidates rather than `k²`. The result is the exact best
    /// `k` of all `keys²` pairs, up to ties between equal sums.
    ///
    /// # Panics
    /// If the shapes differ or are not 2-d, or `k` is not in `1..=keys`.
    pub fn product_key_top_k(&self, other: &Tensor, k: usize) -> Vec<usize> {
        assert!(
            self.ndim() == 2 && self.shape() == other.shape(),
            "product-key scores must be two [rows, keys] matrices, got {:?} and {:?}",
            self.shape(),
            other.shape()
        );
        let (rows, keys) = (self.shape()[0], self.shape()[1]);
        assert!(
            (1..=keys).contains(&k),
            "k {k} must be between 1 and keys ({keys})"
        );
        if rows > 0
            && let Some(out) = self.device_product_key_top_k(other, rows, keys, k)
        {
            // Slot numbers come back as f32, exact below 2^24.
            return out.data().iter().map(|&s| s as usize).collect();
        }
        let (s1, s2) = (self.data(), other.data());
        let mut out = Vec::with_capacity(rows * k);
        let mut candidates = Vec::new();
        for r in 0..rows {
            let (row1, row2) = (&s1[r * keys..][..keys], &s2[r * keys..][..keys]);
            let (best1, best2) = (best_indices(row1, k), best_indices(row2, k));
            candidates.clear();
            for (a, &i) in best1.iter().enumerate() {
                for &j in &best2[..k / (a + 1)] {
                    candidates.push((score(row1[i] + row2[j]), i * keys + j));
                }
            }
            sort_best_first(&mut candidates, k);
            out.extend(candidates[..k].iter().map(|&(_, slot)| slot));
        }
        out
    }

    fn device_product_key_top_k(
        &self,
        other: &Tensor,
        rows: usize,
        keys: usize,
        k: usize,
    ) -> Option<Tensor> {
        let backend = placement(&[self, other])?;
        let (s1, s2) = (self.buffer_on(&*backend)?, other.buffer_on(&*backend)?);
        let op = DeviceOp::ProductKeyTopK {
            s1: &s1,
            s2: &s2,
            rows,
            keys,
            k,
        };
        Tensor::run1(backend, &op, vec![rows, k])
    }
}

/// NaN ranks below everything.
fn score(v: f32) -> f32 {
    if v.is_nan() { f32::NEG_INFINITY } else { v }
}

/// Indices of the `k` best values, best first.
fn best_indices(values: &[f32], k: usize) -> Vec<usize> {
    let mut items: Vec<(f32, usize)> = values.iter().map(|&v| score(v)).zip(0..).collect();
    sort_best_first(&mut items, k);
    items[..k].iter().map(|&(_, i)| i).collect()
}

/// Puts the `k` best `(score, index)` items first, in order: higher score,
/// then lower index. Scores are never NaN, and −0 equals +0 (as for `>` on
/// a GPU), so this is a total order.
fn sort_best_first(items: &mut [(f32, usize)], k: usize) {
    let order = |a: &(f32, usize), b: &(f32, usize)| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    };
    if k < items.len() {
        items.select_nth_unstable_by(k - 1, order);
    }
    items[..k].sort_unstable_by(order);
}
