//! Product-key memory: the fast search against brute force, gradients,
//! and the slot-usage counts.

use ferron_autograd::{Var, gradcheck, no_grad};
use ferron_nn::{Module, ProductKeyMemory};
use ferron_tensor::{Rng, Tensor};

const DIM: usize = 5;
const KEY_DIM: usize = 4;
const KEYS: usize = 6;
const TOP_K: usize = 3;
const HEADS: usize = 2;

fn memory(seed: u64) -> ProductKeyMemory {
    memory_with(seed, HEADS)
}

fn memory_with(seed: u64, heads: usize) -> ProductKeyMemory {
    let m = ProductKeyMemory::new(DIM, KEY_DIM, KEYS, TOP_K, heads, &mut Rng::new(seed));
    // A non-trivial query norm, so its parameters matter.
    let mut rng = Rng::new(seed + 100);
    m.query_norm
        .gamma
        .set_value(Tensor::randn(&[heads * 2 * KEY_DIM], 1.0, 0.3, &mut rng));
    m.query_norm
        .beta
        .set_value(Tensor::randn(&[heads * 2 * KEY_DIM], 0.0, 0.3, &mut rng));
    m
}

/// The memory read computed the slow way: in each head, score all KEYS²
/// slots, sort, take the best TOP_K; add up the heads.
fn brute_force(m: &ProductKeyMemory, x: &Tensor) -> Tensor {
    let n = x.numel() / DIM;
    let heads = m.heads();
    let q = no_grad(|| {
        m.query_norm
            .forward(&m.query.forward(&Var::constant(x.reshape(&[n, DIM]))))
            .value()
            .clone()
    });
    let (k1, k2, v) = (m.keys1.value(), m.keys2.value(), m.values.value());
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let key =
        |t: &Tensor, hd: usize, i: usize| t.data()[(hd * KEYS + i) * KEY_DIM..][..KEY_DIM].to_vec();
    let mut out = vec![0.0; n * DIM];
    for r in 0..n {
        for hd in 0..heads {
            let qh = &q.data()[(r * heads + hd) * 2 * KEY_DIM..][..2 * KEY_DIM];
            let mut scored: Vec<(f32, usize)> = (0..KEYS * KEYS)
                .map(|slot| {
                    let (i, j) = (slot / KEYS, slot % KEYS);
                    let s1 = dot(&qh[..KEY_DIM], &key(&k1, hd, i));
                    let s2 = dot(&qh[KEY_DIM..], &key(&k2, hd, j));
                    (s1 + s2, slot)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            let best = &scored[..TOP_K];
            let max = best[0].0;
            let z: f32 = best.iter().map(|(s, _)| (s - max).exp()).sum();
            for c in 0..DIM {
                out[r * DIM + c] += best
                    .iter()
                    .map(|&(s, slot)| (s - max).exp() / z * v.data()[slot * DIM + c])
                    .sum::<f32>();
            }
        }
    }
    Tensor::new(out, x.shape())
}

#[test]
fn product_key_search_equals_brute_force() {
    for (seed, heads) in (0..6).zip([1, 2, 3].into_iter().cycle()) {
        let m = memory_with(seed, heads);
        let x = Tensor::randn(&[2, 4, DIM], 0.0, 1.0, &mut Rng::new(seed + 50));
        let fast = m.forward(&Var::constant(x.clone())).value().clone();
        let slow = brute_force(&m, &x);
        assert_eq!(fast.shape(), [2, 4, DIM]);
        for (a, b) in fast.data().iter().zip(slow.data()) {
            assert!(
                (a - b).abs() < 1e-5,
                "seed {seed}, {heads} heads: {a} vs {b}"
            );
        }
    }
}

#[test]
fn gradients_match_finite_differences() {
    // Which slots are read is piecewise constant: a finite difference that
    // nudges a score across the top-k boundary sees a jump, not the
    // gradient. Such crossings are rare with a small step, while a wrong
    // gradient would fail on every seed, so a few failures are allowed.
    let check = |seed: u64| {
        let m = memory(seed);
        let mut rng = Rng::new(seed + 8);
        let x = Tensor::randn(&[3, DIM], 0.0, 1.0, &mut rng);
        let project = Tensor::randn(&[3, DIM], 0.0, 1.0, &mut rng);
        let inputs = [
            x,
            m.query.weight.value().clone(),
            m.query_norm.gamma.value().clone(),
            m.query_norm.beta.value().clone(),
            m.keys1.value().clone(),
            m.keys2.value().clone(),
            m.values.value().clone(),
        ];
        gradcheck(
            |v| {
                // The same memory, reading its parameters from the inputs.
                let mut m = memory(seed);
                m.query.weight = v[1].clone();
                m.query_norm.gamma = v[2].clone();
                m.query_norm.beta = v[3].clone();
                m.keys1 = v[4].clone();
                m.keys2 = v[5].clone();
                m.values = v[6].clone();
                m.forward(&v[0]).mul(&Var::constant(project.clone())).sum()
            },
            &inputs,
            3e-3,
            3e-2,
        )
    };
    let failures: Vec<String> = (0..10).filter_map(|s| check(s).err()).collect();
    assert!(failures.len() <= 2, "{failures:#?}");
}

#[test]
fn only_the_read_slots_get_value_gradients() {
    let m = memory(3);
    let x = Tensor::randn(&[2, DIM], 0.0, 1.0, &mut Rng::new(4));
    m.forward(&Var::constant(x)).sum().backward();
    let g = m.values.grad().expect("values get a gradient");
    let touched = (0..KEYS * KEYS)
        .filter(|&s| g.data()[s * DIM..][..DIM].iter().any(|&v| v != 0.0))
        .count();
    let hits = m.slot_hits();
    let read = hits.iter().filter(|&&h| h > 0).count();
    assert_eq!(touched, read);
    assert!(read > 0 && read <= 2 * HEADS * TOP_K);
}

#[test]
fn counts_slot_reads() {
    let m = memory(5);
    assert_eq!(m.slots(), KEYS * KEYS);
    assert_eq!(m.usage(), 0.0);
    let x = Tensor::randn(&[10, DIM], 0.0, 1.0, &mut Rng::new(6));
    no_grad(|| m.forward(&Var::constant(x)));
    let hits = m.slot_hits();
    assert_eq!(hits.iter().sum::<u32>() as usize, 10 * HEADS * TOP_K);
    let used = hits.iter().filter(|&&h| h > 0).count();
    assert_eq!(m.usage(), used as f32 / (KEYS * KEYS) as f32);
    m.reset_slot_hits();
    assert!(m.slot_hits().iter().all(|&h| h == 0));
}

#[test]
fn reading_every_sub_key_still_works() {
    // top_k = keys: the first stage keeps every sub-key.
    let m = ProductKeyMemory::new(DIM, KEY_DIM, 3, 3, HEADS, &mut Rng::new(1));
    let y = m.forward(&Var::constant(Tensor::ones(&[2, DIM])));
    assert_eq!(y.shape(), vec![2, DIM]);
    assert_eq!(m.parameters().len(), 6);
}

#[test]
fn evaluation_mode_reads_each_input_on_its_own() {
    let m = memory(11);
    let x = Tensor::randn(&[6, DIM], 0.5, 2.0, &mut Rng::new(12));
    // Training mode: batch statistics, which also update the running ones.
    for _ in 0..20 {
        no_grad(|| m.forward(&Var::constant(x.clone())));
    }
    let mean = m.query_norm.running_mean();
    assert!(mean.data().iter().any(|&v| v.abs() > 1e-3));
    m.eval();
    let all = no_grad(|| m.forward(&Var::constant(x.clone())).value().clone());
    for r in 0..6 {
        let one = Tensor::new(x.data()[r * DIM..][..DIM].to_vec(), &[1, DIM]);
        let y = no_grad(|| m.forward(&Var::constant(one)).value().clone());
        for (a, b) in y.data().iter().zip(&all.data()[r * DIM..][..DIM]) {
            assert!((a - b).abs() < 1e-6, "row {r}: {a} vs {b}");
        }
    }
    // Evaluation leaves the running statistics alone.
    assert_eq!(m.query_norm.running_mean(), mean);
}

#[test]
#[should_panic(expected = "top_k")]
fn rejects_top_k_above_keys() {
    ProductKeyMemory::new(DIM, KEY_DIM, 3, 4, 1, &mut Rng::new(1));
}
