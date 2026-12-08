//! GPU vs CPU matrix multiplication.
//!
//! cargo run --release --example bench_gpu
//!
//! "GPU kernel" keeps both operands resident in GPU memory; "GPU + copies"
//! is what `enable_matmul_offload` pays per call, including the PCIe
//! transfers to and from host memory.

use std::time::Instant;

use ferron::cuda::{Device, GpuTensor};
use ferron::prelude::*;

/// Mean seconds per call of `f`, after a warm-up, over ~0.5 s.
fn time(mut f: impl FnMut()) -> f64 {
    f();
    let start = Instant::now();
    let mut reps = 0;
    while start.elapsed().as_secs_f64() < 0.5 || reps < 3 {
        f();
        reps += 1;
    }
    start.elapsed().as_secs_f64() / reps as f64
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = match Device::new(0) {
        Ok(d) => d,
        Err(e) => {
            println!("no GPU available: {e}");
            return Ok(());
        }
    };
    let ((dmaj, dmin), (rmaj, rmin)) = Device::versions()?;
    println!(
        "{gpu:?}, {} SMs — driver API {dmaj}.{dmin}, NVRTC {rmaj}.{rmin}; CPU threads: {}\n",
        gpu.multiprocessors(),
        ferron::tensor::num_threads()
    );
    println!(
        "{:<12} {:>16} {:>16} {:>16}",
        "size", "CPU", "GPU kernel", "GPU + copies"
    );

    let mut rng = Rng::new(0);
    for n in [128, 256, 512, 1024, 2048, 4096] {
        let a = Tensor::randn(&[n, n], 0.0, 1.0, &mut rng);
        let b = Tensor::randn(&[n, n], 0.0, 1.0, &mut rng);
        let gflops = |secs: f64| 2.0 * (n as f64).powi(3) / secs / 1e9;

        let cpu = if n <= 2048 {
            format!(
                "{:>9.1} GFLOP/s",
                gflops(time(|| {
                    std::hint::black_box(a.matmul(&b));
                }))
            )
        } else {
            format!("{:>16}", "(skipped)")
        };

        let (ga, gb) = (
            GpuTensor::from_tensor(&gpu, &a)?,
            GpuTensor::from_tensor(&gpu, &b)?,
        );
        let kernel = time(|| {
            let c = ga.matmul(&gb).expect("matmul");
            gpu.synchronize().expect("sync");
            drop(c);
        });
        let with_copies = time(|| {
            let ga = GpuTensor::from_tensor(&gpu, &a).expect("upload");
            let gb = GpuTensor::from_tensor(&gpu, &b).expect("upload");
            std::hint::black_box(ga.matmul(&gb).and_then(|c| c.to_tensor()).expect("matmul"));
        });

        // Spot-check one entry against the CPU.
        let c = ga.matmul(&gb)?.to_tensor()?;
        let want: f32 = (0..n).map(|p| a.at(&[n - 1, p]) * b.at(&[p, 0])).sum();
        assert!((c.at(&[n - 1, 0]) - want).abs() < 1e-2 * (1.0 + want.abs()));

        println!(
            "{:<12} {cpu} {:>9.1} GFLOP/s {:>9.1} GFLOP/s",
            format!("{n}×{n}"),
            gflops(kernel),
            gflops(with_copies)
        );
    }

    // The shapes that dominate training the MNIST CNN (batch 64): thin
    // products and batches of small ones. Ordinary tensors on the device.
    println!(
        "\n{:<34} {:>10} {:>14}",
        "MNIST CNN shapes (batch 64)", "time", "throughput"
    );
    let shapes: [(&str, &[usize], &[usize]); 7] = [
        ("conv1 weight grad", &[64, 8, 784], &[64, 784, 9]),
        ("linear forward", &[64, 784], &[784, 10]),
        ("conv2 forward", &[16, 72], &[64, 72, 196]),
        ("conv2 weight grad", &[64, 16, 196], &[64, 196, 72]),
        ("conv1 forward", &[8, 9], &[64, 9, 784]),
        ("conv2 input grad", &[72, 16], &[64, 16, 196]),
        ("linear weight grad", &[784, 64], &[64, 10]),
    ];
    for (label, sa, sb) in shapes {
        let a = Tensor::randn(sa, 0.0, 1.0, &mut rng).to_device(&gpu);
        let b = Tensor::randn(sb, 0.0, 1.0, &mut rng).to_device(&gpu);
        let c = a.matmul(&b);
        let (m, k, n) = (sa[sa.len() - 2], sa[sa.len() - 1], sb[sb.len() - 1]);
        let batch = c.numel() / (m * n);
        let secs = time(|| {
            std::hint::black_box(a.matmul(&b));
            gpu.synchronize().expect("sync");
        });
        let shape = format!("{label} {batch}×[{m}×{k}·{k}×{n}]");
        println!(
            "{shape:<34} {:>7.1} µs {:>7.1} GFLOP/s",
            secs * 1e6,
            2.0 * (batch * m * k * n) as f64 / secs / 1e9
        );
        assert!(c.allclose(&a.to_host().matmul(&b.to_host()), 1e-3));
    }
    Ok(())
}
