//! GPU matrix-multiply throughput on the shapes that dominate training a
//! small GPT (width 384, 6 heads, 1024-token context, 16k vocabulary,
//! batch 2), forward and backward, including transposed operands.
//!
//! cargo run --release --example bench_gemm_shapes [-- --bf16]
//!
//! `--bf16` runs the products on the BF16 tensor cores
//! (`Device::set_matmul_precision`).

use std::time::Instant;

use ferron::cuda::{Device, MatmulPrecision};
use ferron::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Device::new(0)?;
    if std::env::args().any(|a| a == "--bf16") {
        assert!(
            gpu.set_matmul_precision(MatmulPrecision::Bf16),
            "this GPU has no BF16 tensor cores"
        );
    }
    let mut rng = Rng::new(0);
    let mut rand = |shape: &[usize]| Tensor::randn(shape, 0.0, 1.0, &mut rng).to_device(&gpu);
    // (label, A shape, B shape, how): "nn" = A·B, "nt" = A·Bᵀ, "tn" = Aᵀ·B.
    let cases: &[(&str, &[usize], &[usize], &str)] = &[
        ("MLP up      x·W", &[2048, 384], &[384, 1536], "nn"),
        ("MLP down    h·W", &[2048, 1536], &[1536, 384], "nn"),
        ("MLP grad W  xᵀ·g", &[2048, 384], &[2048, 1536], "tn"),
        ("MLP grad x  g·Wᵀ", &[2048, 1536], &[384, 1536], "nt"),
        ("QKV         x·W", &[2048, 384], &[384, 1152], "nn"),
        ("logits      h·Eᵀ", &[2048, 384], &[16384, 384], "nt"),
        ("logits grad g·E", &[2048, 16384], &[16384, 384], "nn"),
        ("embed grad  gᵀ·h", &[2048, 16384], &[2048, 384], "tn"),
        ("attn scores q·kᵀ", &[12, 1024, 64], &[12, 1024, 64], "nt"),
        ("attn values p·v", &[12, 1024, 1024], &[12, 1024, 64], "nn"),
        ("attn grad   pᵀ·g", &[12, 1024, 1024], &[12, 1024, 64], "tn"),
    ];
    println!("{gpu:?}, {:?} matmul\n", gpu.matmul_precision());
    let (mut total_flops, mut total_secs) = (0.0, 0.0);
    for (label, sa, sb, how) in cases {
        let (a, b) = (rand(sa), rand(sb));
        let run = || match *how {
            "nn" => a.matmul(&b),
            "nt" => a.matmul_nt(&b),
            _ => a.matmul_tn(&b),
        };
        let c = run();
        gpu.synchronize()?;
        assert!(c.is_on_device());
        let s = c.shape();
        let (m, n) = (s[s.len() - 2], s[s.len() - 1]);
        let k = if *how == "tn" {
            sa[sa.len() - 2]
        } else {
            sa[sa.len() - 1]
        };
        let batch: usize = s[..s.len() - 2].iter().product();
        let flops = 2.0 * (batch * m * n * k) as f64;
        let start = Instant::now();
        let mut reps = 0;
        while start.elapsed().as_secs_f64() < 0.3 || reps < 5 {
            std::hint::black_box(run());
            reps += 1;
        }
        gpu.synchronize()?;
        let secs = start.elapsed().as_secs_f64() / reps as f64;
        total_flops += flops;
        total_secs += secs;
        println!(
            "{label:<18} {batch:>2}×[{m}×{k}·{k}×{n}]  {:>7.3} ms  {:>6.0} GFLOP/s",
            secs * 1e3,
            flops / secs / 1e9
        );
    }
    println!(
        "\nall shapes: {:.2} ms, {:.0} GFLOP/s",
        total_secs * 1e3,
        total_flops / total_secs / 1e9
    );
    Ok(())
}
