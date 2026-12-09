//! The matmul optimization ladder: the same `C = A · B` written several
//! ways, from the textbook triple loop up to Ferron's real kernel, each
//! timed in GFLOP/s.
//!
//! cargo run --release --example matmul_ladder [-- --sizes 256,512,1024]
//!
//! Every rung is single-threaded except the last, so the differences come
//! from how each version uses the memory hierarchy and SIMD units.

use std::time::Instant;

use ferron::prelude::*;

/// Rung 1: the textbook i-j-p loop. The inner loop walks down a *column*
/// of `B`, jumping `n` floats each step, so nearly every load misses the
/// cache, and the single running sum can't be vectorized.
fn naive(a: &[f32], b: &[f32], c: &mut [f32], n: usize) {
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for p in 0..n {
                s += a[i * n + p] * b[p * n + j];
            }
            c[i * n + j] = s;
        }
    }
}

/// Rung 2: swap the two inner loops (i-p-j). Now the inner loop walks
/// along a *row* of `B` and a row of `C`: contiguous memory, so the cache
/// lines are fully used and the compiler can vectorize it.
fn reordered(a: &[f32], b: &[f32], c: &mut [f32], n: usize) {
    c.fill(0.0);
    for i in 0..n {
        let c_row = &mut c[i * n..(i + 1) * n];
        for p in 0..n {
            let aip = a[i * n + p];
            for (cj, &bj) in c_row.iter_mut().zip(&b[p * n..(p + 1) * n]) {
                *cj += aip * bj;
            }
        }
    }
}

/// Rung 3: rung 2 inside `T × T` blocks, so the piece of `B` being reused
/// (T rows × T columns) stays in the L1/L2 cache instead of streaming the
/// whole of `B` from RAM for every row of `A`.
fn tiled(a: &[f32], b: &[f32], c: &mut [f32], n: usize) {
    const T: usize = 64;
    c.fill(0.0);
    for i0 in (0..n).step_by(T) {
        for p0 in (0..n).step_by(T) {
            for j0 in (0..n).step_by(T) {
                let (j1, p1) = ((j0 + T).min(n), (p0 + T).min(n));
                for i in i0..(i0 + T).min(n) {
                    let c_row = &mut c[i * n + j0..i * n + j1];
                    for p in p0..p1 {
                        let aip = a[i * n + p];
                        for (cj, &bj) in c_row.iter_mut().zip(&b[p * n + j0..p * n + j1]) {
                            *cj += aip * bj;
                        }
                    }
                }
            }
        }
    }
}

/// Times `f` for about half a second and returns GFLOP/s.
fn gflops(n: usize, mut f: impl FnMut()) -> f64 {
    f(); // warm up caches and the CPU clock
    let start = Instant::now();
    let mut reps = 0;
    while reps == 0 || start.elapsed().as_secs_f64() < 0.5 {
        f();
        reps += 1;
    }
    let secs = start.elapsed().as_secs_f64() / reps as f64;
    2.0 * (n * n * n) as f64 / secs / 1e9
}

fn check(name: &str, got: &[f32], want: &[f32]) {
    let ok = got
        .iter()
        .zip(want)
        .all(|(x, y)| (x - y).abs() <= 1e-3 * (1.0 + y.abs()));
    assert!(ok, "{name} gives a different answer than Ferron's matmul");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let sizes: Vec<usize> = match args.iter().position(|a| a == "--sizes") {
        Some(i) => args[i + 1]
            .split(',')
            .map(|s| s.parse().expect("--sizes 256,512"))
            .collect(),
        None => vec![256, 512, 1024],
    };
    let all_threads = ferron::tensor::num_threads();
    let mut rng = Rng::new(0);

    println!(
        "{:<34}{}",
        "GFLOP/s  (n×n @ n×n)",
        sizes.iter().map(|n| format!("{n:>9}")).collect::<String>()
    );
    let mut rows: Vec<(String, Vec<f64>)> = Vec::new();
    for &n in &sizes {
        let a = Tensor::randn(&[n, n], 0.0, 1.0, &mut rng);
        let b = Tensor::randn(&[n, n], 0.0, 1.0, &mut rng);
        let want = a.matmul(&b);
        let (ad, bd) = (a.data(), b.data());
        let mut c = vec![0.0f32; n * n];

        let mut results = Vec::new();
        type Rung = fn(&[f32], &[f32], &mut [f32], usize);
        let rungs: [(&str, Rung); 3] = [
            ("1. naive i-j-p loop", naive),
            ("2. loops reordered (i-p-j)", reordered),
            ("3. + cache tiling (64×64)", tiled),
        ];
        for (name, f) in rungs {
            results.push((name.to_string(), gflops(n, || f(ad, bd, &mut c, n))));
            check(name, &c, want.data());
        }

        ferron::tensor::set_num_threads(1);
        let r = gflops(n, || {
            std::hint::black_box(a.matmul(&b));
        });
        results.push(("4. Ferron kernel, 1 thread".into(), r));

        ferron::tensor::set_num_threads(all_threads);
        let r = gflops(n, || {
            std::hint::black_box(a.matmul(&b));
        });
        results.push((format!("5. Ferron kernel, {all_threads} threads"), r));

        for (name, r) in results {
            match rows.iter_mut().find(|(row, _)| *row == name) {
                Some((_, v)) => v.push(r),
                None => rows.push((name, vec![r])),
            }
        }
    }
    for (name, v) in rows {
        println!(
            "{name:<34}{}",
            v.iter().map(|r| format!("{r:>9.1}")).collect::<String>()
        );
    }
}
