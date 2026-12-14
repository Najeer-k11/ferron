//! Measures where a training micro-step spends its time: wall time, CPU
//! time of the whole process, and host↔device copies.
//!
//! cargo run --release -p coder --example step_profile [-- --preset small --steps 8 --bf16]
//!
//! CPU time well above wall time means CPU threads are busy alongside the
//! GPU (host-side tensor work); many uploads mean data is being rebuilt on
//! the host every step.

use std::time::Instant;

use coder::{DEFAULT_DATA_DIR, DataPaths, preset};
use ferron_cuda::Device;
use ferron_models::Gpt2;
use ferron_nn::{Module, loss};
use ferron_tensor::Rng;
use ferron_tensor::device::transfers;
use storyteller::{Args, Batcher, load_tokenizer, read_tokens};

/// User + system CPU seconds used by this process so far.
fn cpu_seconds() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    // Fields after the command name (which is in parentheses).
    let rest = stat.rsplit_once(')').map_or("", |(_, r)| r);
    let f: Vec<&str> = rest.split_whitespace().collect();
    let ticks = |i: usize| f.get(i).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
    // utime and stime are fields 14 and 15 (1-based), i.e. 11 and 12 here.
    (ticks(11) + ticks(12)) / 100.0
}

fn main() {
    let args = Args::from_env();
    let paths = DataPaths::new(DEFAULT_DATA_DIR);
    let steps: usize = args.parse("--steps", 8);
    let batch: usize = args.parse("--batch", 2);
    let seq: usize = args.parse("--seq", 1024);
    let tok = load_tokenizer(&paths.tokenizer).expect("run prepare first");
    let (_, tokens) = read_tokens(DataPaths::bin(&paths.public_txt[1])).expect("token file");
    let data = Batcher::new(tokens);
    let config = preset(
        &args.value("--preset").unwrap_or("small".into()),
        tok.vocab_size(),
    )
    .expect("preset");
    let model = Gpt2::new(config, &mut Rng::new(0));
    let gpu = Device::new(0).expect("a CUDA GPU");
    if args.flag("--bf16") {
        assert!(gpu.set_matmul_precision(ferron_cuda::MatmulPrecision::Bf16));
    }
    model.to_device(&gpu);
    let params = model.parameters();

    let mut rng = Rng::new(1);
    let mut micro_step = || {
        let (x, y) = data.sample(batch, seq, &mut rng);
        let logits = model
            .logits(&x, batch)
            .reshape(&[batch * seq, config.vocab_size]);
        let l = loss::cross_entropy(&logits, &y);
        l.backward();
        for p in &params {
            p.zero_grad();
        }
        l.value().item() // waits for the GPU
    };
    micro_step(); // warm-up: kernel compilation, memory pools

    let (t0, c0, x0) = (Instant::now(), cpu_seconds(), transfers());
    for _ in 0..steps {
        micro_step();
    }
    let wall = t0.elapsed().as_secs_f64();
    let cpu = cpu_seconds() - c0;
    let x = transfers();
    println!(
        "{steps} micro-steps of {batch}×{seq}: {:.1} ms each, {:.0} tok/s; \
         CPU {:.2}s for {:.2}s wall ({:.1} cores busy); per step {} uploads, {} downloads",
        wall * 1e3 / steps as f64,
        (steps * batch * seq) as f64 / wall,
        cpu,
        wall,
        cpu / wall,
        (x.uploads - x0.uploads) / steps,
        (x.downloads - x0.downloads) / steps,
    );
}
