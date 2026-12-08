//! Text generation with pretrained GPT-2 small, from scratch: Ferron's own
//! safetensors reader, BPE tokenizer and Transformer.
//!
//! scripts/download_gpt2.sh   # once, ~550 MB into data/gpt2
//! cargo run --release --example gpt2 -- "The meaning of life is"
//!
//! Options: --tokens N (default 40), --top-k K (default: greedy),
//! --temperature T (default 1.0), --seed S, --gpu.

use std::io::Write;
use std::time::Instant;

use ferron::Rng;
use ferron::models::{Gpt2, Sampling};
use ferron::nn::Module;
use ferron::tensor::safetensors::SafeTensors;
use ferron::text::BpeTokenizer;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut prompt = String::from("Hello, I'm a language model,");
    let (mut tokens, mut top_k, mut temperature, mut seed, mut gpu) = (40, 0, 1.0, 0, false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--tokens" => tokens = value()?.parse()?,
            "--top-k" => top_k = value()?.parse()?,
            "--temperature" => temperature = value()?.parse()?,
            "--seed" => seed = value()?.parse()?,
            "--gpu" => gpu = true,
            _ if a.starts_with("--") => return Err(format!("unknown option {a}").into()),
            _ => prompt = a,
        }
    }

    let dir = "data/gpt2";
    let start = Instant::now();
    let tokenizer = BpeTokenizer::gpt2(dir)?;
    let model = Gpt2::from_safetensors(&SafeTensors::read(format!("{dir}/model.safetensors"))?)?;
    let device;
    if gpu {
        device = ferron::cuda::Device::new(0)?;
        model.to_device(&device);
    }
    eprintln!(
        "loaded GPT-2 ({:.0}M parameters) in {:.2?}{}",
        model.num_parameters() as f64 / 1e6,
        start.elapsed(),
        if gpu { ", on the GPU" } else { "" }
    );

    let ids: Vec<usize> = tokenizer
        .encode(&prompt)
        .into_iter()
        .map(|t| t as usize)
        .collect();
    let sampling = if top_k > 1 {
        Sampling::TopK {
            k: top_k,
            temperature,
        }
    } else {
        Sampling::Greedy
    };
    print!("{prompt}");
    std::io::stdout().flush()?;
    let start = Instant::now();
    let new = model.generate(&ids, tokens, sampling, &mut Rng::new(seed));
    let elapsed = start.elapsed();
    let new_u32: Vec<u32> = new.iter().map(|&t| t as u32).collect();
    println!("{}", tokenizer.decode(&new_u32));
    eprintln!(
        "\n{} tokens in {elapsed:.2?} ({:.1} tokens/s)",
        new.len(),
        new.len() as f64 / elapsed.as_secs_f64()
    );
    Ok(())
}
