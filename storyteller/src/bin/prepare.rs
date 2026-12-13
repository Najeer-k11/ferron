//! Learns a BPE vocabulary from TinyStories-Instruct and encodes the
//! dataset into token files for `train`.
//!
//! cargo run --release -p storyteller --bin prepare [-- --vocab 4096 --sample-mb 300]
//!
//! Needs `./scripts/download_tinystories.sh` first. Writes `tokenizer/`,
//! `train.bin` and `valid.bin` into the data directory; steps whose output
//! already exists are skipped (delete it to redo).

use std::time::Instant;

use ferron_text::train::train;
use storyteller::{
    Args, DEFAULT_DATA_DIR, DataPaths, EOT, count_words, encode_parallel, eot_id, exit_with,
    load_tokenizer, write_tokens,
};

fn main() {
    let args = Args::from_env();
    let data_dir = args
        .value("--data")
        .unwrap_or_else(|| DEFAULT_DATA_DIR.into());
    let vocab_size: usize = args.parse("--vocab", 4096);
    let sample_mb: usize = args.parse("--sample-mb", 300);
    let paths = DataPaths::new(&data_dir);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    if vocab_size > u16::MAX as usize + 1 {
        exit_with("--vocab must fit in 16-bit token ids (at most 65536)");
    }
    for p in [&paths.train_txt, &paths.valid_txt] {
        if !p.exists() {
            exit_with(&format!(
                "{} is missing: run ./scripts/download_tinystories.sh",
                p.display()
            ));
        }
    }

    // 1. Learn the vocabulary from the first `sample_mb` of the training text.
    if paths.tokenizer.join("vocab.json").exists() {
        println!("tokenizer: have {}", paths.tokenizer.display());
    } else {
        let start = Instant::now();
        let text = read_text(&paths.train_txt);
        let mut end = (sample_mb << 20).min(text.len());
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        let sample = &text[..end];
        let counts = count_words(sample, threads);
        println!(
            "tokenizer: {} distinct words in {:.0} MB, learning {vocab_size} tokens…",
            counts.len(),
            sample.len() as f64 / 1e6
        );
        let tok = train(&counts, vocab_size, &[EOT]);
        tok.save(&paths.tokenizer).expect("write tokenizer");
        let probe = "Once upon a time, there was a little girl named Lily.";
        let ids = tok.encode(probe);
        let shown: Vec<String> = ids
            .iter()
            .map(|&i| tok.decode(&[i]).replace(' ', "·"))
            .collect();
        println!(
            "tokenizer: {} tokens, {} merges, saved in {:.1}s\n  example: {} chars → {} tokens: {}",
            tok.vocab_size(),
            tok.num_merges(),
            start.elapsed().as_secs_f64(),
            probe.len(),
            ids.len(),
            shown.join(" | ")
        );
    }
    let tok = load_tokenizer(&paths.tokenizer).unwrap_or_else(|e| exit_with(&e.to_string()));

    // 2. Encode both splits.
    for (name, txt, bin) in [
        ("valid", &paths.valid_txt, &paths.valid_bin),
        ("train", &paths.train_txt, &paths.train_bin),
    ] {
        if bin.exists() {
            println!("{name}: have {}", bin.display());
            continue;
        }
        let start = Instant::now();
        let text = read_text(txt);
        let tokens = encode_parallel(&tok, &text, threads);
        write_tokens(bin, tok.vocab_size(), &tokens).expect("write tokens");
        let eot = eot_id(&tok) as u16;
        let examples = tokens.iter().filter(|&&t| t == eot).count();
        println!(
            "{name}: {:.0} MB → {} tokens ({examples} examples, {:.2} chars/token) in {:.1}s",
            text.len() as f64 / 1e6,
            tokens.len(),
            text.len() as f64 / tokens.len() as f64,
            start.elapsed().as_secs_f64()
        );
    }
}

fn read_text(path: &std::path::Path) -> String {
    let bytes =
        std::fs::read(path).unwrap_or_else(|e| exit_with(&format!("{}: {e}", path.display())));
    match String::from_utf8(bytes) {
        Ok(s) => s,
        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
    }
}
