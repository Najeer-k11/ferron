//! The product-key search against scoring every pair.

use ferron_tensor::{Rng, Tensor};

/// All keys² pairs of each row, sorted by the documented order.
fn brute_force(s1: &Tensor, s2: &Tensor, k: usize) -> Vec<usize> {
    let (rows, keys) = (s1.shape()[0], s1.shape()[1]);
    let mut out = Vec::new();
    for r in 0..rows {
        let mut all: Vec<(f32, usize)> = (0..keys * keys)
            .map(|slot| {
                let v = s1.data()[r * keys + slot / keys] + s2.data()[r * keys + slot % keys];
                (if v.is_nan() { f32::NEG_INFINITY } else { v }, slot)
            })
            .collect();
        all.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        out.extend(all[..k].iter().map(|&(_, s)| s));
    }
    out
}

#[test]
fn finds_the_exact_best_pairs() {
    for (seed, &(rows, keys, k)) in [(1, 1, 1), (4, 5, 5), (9, 7, 3), (6, 16, 8), (3, 40, 32)]
        .iter()
        .enumerate()
    {
        let mut rng = Rng::new(seed as u64);
        let s1 = Tensor::randn(&[rows, keys], 0.0, 1.0, &mut rng);
        let s2 = Tensor::randn(&[rows, keys], 0.0, 1.0, &mut rng);
        let got = s1.product_key_top_k(&s2, k);
        assert_eq!(got, brute_force(&s1, &s2, k), "{rows}×{keys}, k {k}");
    }
}

#[test]
fn nan_scores_rank_last() {
    let s1 = Tensor::new(vec![f32::NAN, 1.0, 0.0], &[1, 3]);
    let s2 = Tensor::new(vec![0.5, f32::NAN, 0.0], &[1, 3]);
    // Best: (1,0) = 1.5, (1,2) = 1.0, (2,0) = 0.5, (2,2) = 0.0.
    assert_eq!(s1.product_key_top_k(&s2, 3), [3, 5, 6]);
}

#[test]
fn ties_go_to_the_lower_slot() {
    let s1 = Tensor::new(vec![1.0, 1.0], &[1, 2]);
    let s2 = Tensor::new(vec![0.0, 0.0], &[1, 2]);
    assert_eq!(s1.product_key_top_k(&s2, 2), [0, 1]);
}

#[test]
#[should_panic(expected = "between 1 and keys")]
fn rejects_k_above_keys() {
    let s = Tensor::zeros(&[1, 3]);
    s.product_key_top_k(&s, 4);
}
