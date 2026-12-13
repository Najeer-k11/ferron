//! Learns a BPE vocabulary on code and encodes the corpora from `collect`.
//!
//! cargo run --release -p coder --bin prepare [-- --vocab 16384 --sample-mb 120]
//!
//! The vocabulary is learned from your training files plus the first
//! `--sample-mb` of the public ones. Writes `tokenizer/` and a `.bin`
//! token file next to each corpus; steps whose output already exists are
//! skipped (delete it to redo).

use std::time::Instant;

use coder::{DEFAULT_DATA_DIR, DEFAULT_VOCAB, DataPaths};
use ferron_text::train::train;
use storyteller::{
    Args, EOT, count_words, encode_parallel, eot_id, exit_with, load_tokenizer, write_tokens,
};

fn main() {
    let args = Args::from_env();
    let paths = DataPaths::new(
        args.value("--data")
            .unwrap_or_else(|| DEFAULT_DATA_DIR.into()),
    );
    let vocab_size: usize = args.parse("--vocab", DEFAULT_VOCAB);
    let sample_mb: usize = args.parse("--sample-mb", 120);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    if vocab_size > u16::MAX as usize + 1 {
        exit_with("--vocab must fit in 16-bit token ids (at most 65536)");
    }
    let corpora = [
        &paths.mine_txt[0],
        &paths.mine_txt[1],
        &paths.public_txt[1],
        &paths.public_txt[0],
    ];
    for p in corpora {
        if !p.exists() {
            exit_with(&format!(
                "{} is missing: run the collect binary first",
                p.display()
            ));
        }
    }

    // 1. The vocabulary.
    if paths.tokenizer.join("vocab.json").exists() {
        println!("tokenizer: have {}", paths.tokenizer.display());
    } else {
        let start = Instant::now();
        let mine = read_text(&paths.mine_txt[0]);
        let public = read_text(&paths.public_txt[0]);
        let mut end = (sample_mb << 20).min(public.len());
        while !public.is_char_boundary(end) {
            end -= 1;
        }
        let mut counts = count_words(&mine, threads);
        counts.merge(count_words(&public[..end], threads));
        println!(
            "tokenizer: {} distinct words in {:.0} MB, learning {vocab_size} tokens…",
            counts.len(),
            (mine.len() + end) as f64 / 1e6
        );
        let tok = train(&counts, vocab_size, &[EOT]);
        tok.save(&paths.tokenizer).expect("write tokenizer");
        let probe = "    return Padding(\n      padding: const EdgeInsets.all(16),";
        let ids = tok.encode(probe);
        let shown: Vec<String> = ids
            .iter()
            .map(|&i| tok.decode(&[i]).replace(' ', "·").replace('\n', "⏎"))
            .collect();
        println!(
            "tokenizer: {} tokens, saved in {:.1}s\n  example: {} chars → {} tokens: {}",
            tok.vocab_size(),
            start.elapsed().as_secs_f64(),
            probe.len(),
            ids.len(),
            shown.join(" | ")
        );
    }
    let tok = load_tokenizer(&paths.tokenizer).unwrap_or_else(|e| exit_with(&e.to_string()));

    // 2. Token files.
    for txt in corpora {
        let bin = DataPaths::bin(txt);
        if bin.exists() {
            println!("{}: have it", bin.display());
            continue;
        }
        let start = Instant::now();
        let text = read_text(txt);
        let tokens = encode_parallel(&tok, &text, threads);
        write_tokens(&bin, tok.vocab_size(), &tokens).expect("write tokens");
        let eot = eot_id(&tok) as u16;
        let files = tokens.iter().filter(|&&t| t == eot).count();
        println!(
            "{}: {:.1} MB → {:.2}M tokens ({files} files, {:.2} chars/token) in {:.1}s",
            bin.display(),
            text.len() as f64 / 1e6,
            tokens.len() as f64 / 1e6,
            text.len() as f64 / tokens.len() as f64,
            start.elapsed().as_secs_f64()
        );
    }
}

fn read_text(path: &std::path::Path) -> String {
    let bytes =
        std::fs::read(path).unwrap_or_else(|e| exit_with(&format!("{}: {e}", path.display())));
    String::from_utf8(bytes).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}
