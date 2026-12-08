//! Matrix multiplication throughput in GFLOP/s.
//!
//! cargo run --release --example bench_matmul

use std::time::Instant;

use ferron::prelude::*;

fn bench(label: &str, a: &Tensor, b: &Tensor, flops: f64) {
    // warm up, then time enough repetitions for ~0.5 s
    let _ = a.matmul(b);
    let start = Instant::now();
    let mut reps = 0;
    while start.elapsed().as_secs_f64() < 0.5 {
        std::hint::black_box(a.matmul(b));
        reps += 1;
    }
    let secs = start.elapsed().as_secs_f64() / reps as f64;
    println!(
        "{label:<28} {:>8.2} ms  {:>7.2} GFLOP/s",
        secs * 1e3,
        flops / secs / 1e9
    );
}

fn main() {
    // `--threads N` limits parallelism (1 = single-threaded).
    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--threads") {
        ferron::tensor::set_num_threads(args[i + 1].parse().expect("--threads N"));
    }
    println!("threads: {}", ferron::tensor::num_threads());
    let mut rng = Rng::new(0);
    for n in [64, 128, 256, 512, 1024] {
        let a = Tensor::randn(&[n, n], 0.0, 1.0, &mut rng);
        let b = Tensor::randn(&[n, n], 0.0, 1.0, &mut rng);
        bench(
            &format!("{n}×{n} @ {n}×{n}"),
            &a,
            &b,
            2.0 * (n * n * n) as f64,
        );
    }
    // the shape of the MNIST CNN's second convolution, batch 64
    let w = Tensor::randn(&[16, 72], 0.0, 1.0, &mut rng);
    let cols = Tensor::randn(&[64, 72, 196], 0.0, 1.0, &mut rng);
    bench(
        "conv: [16,72] @ [64,72,196]",
        &w,
        &cols,
        2.0 * (64 * 16 * 72 * 196) as f64,
    );
}
