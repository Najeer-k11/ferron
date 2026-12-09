//! Learns a BPE vocabulary from TinyStories-Instruct and encodes the
//! dataset into token files for `train`.
//!
//! cargo run --release -p storyteller --bin prepare [-- --vocab 4096 --sample-mb 300]
//!
//! Needs `./scripts/download_tinystories.sh` first. Writes `tokenizer/`,
//! `train.bin` and `valid.bin` into the data directory; steps whose output
//! already exists are skipped (delete it to redo).

use std::collections::HashMap;
use std::time::Instant;

use ferron_text::BpeTokenizer;
use ferron_text::pretokenize::pretokenize;
use ferron_text::train::{WordCounts, train};
use storyteller::{
    Args, DEFAULT_DATA_DIR, DataPaths, EOT, eot_id, exit_with, load_tokenizer, write_tokens,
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

/// Splits `text` into about `parts` pieces at end-of-text boundaries.
fn split_at_examples(text: &str, parts: usize) -> Vec<&str> {
    let mut pieces = Vec::with_capacity(parts);
    let mut rest = text;
    let target = text.len().div_ceil(parts.max(1));
    while rest.len() > target {
        let mut cut = target;
        while !rest.is_char_boundary(cut) {
            cut += 1;
        }
        match rest[cut..].find(EOT) {
            Some(at) => {
                let end = cut + at + EOT.len();
                pieces.push(&rest[..end]);
                rest = &rest[end..];
            }
            None => break,
        }
    }
    pieces.push(rest);
    pieces
}

/// The examples of `text`: the pieces between end-of-text markers, trimmed.
fn examples(text: &str) -> impl Iterator<Item = &str> {
    text.split(EOT).map(str::trim).filter(|e| !e.is_empty())
}

fn count_words(text: &str, threads: usize) -> WordCounts {
    let shards: Vec<WordCounts> = std::thread::scope(|s| {
        let handles: Vec<_> = split_at_examples(text, threads)
            .into_iter()
            .map(|piece| {
                s.spawn(move || {
                    let mut c = WordCounts::new();
                    for e in examples(piece) {
                        c.add_text(e);
                    }
                    c
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("counting thread"))
            .collect()
    });
    let mut total = WordCounts::new();
    for c in shards {
        total.merge(c);
    }
    total
}

/// Encodes every example followed by an end-of-text token, in parallel.
/// Each thread caches the ids of the words it has seen.
fn encode_parallel(tok: &BpeTokenizer, text: &str, threads: usize) -> Vec<u16> {
    let eot = eot_id(tok) as u16;
    let pieces = split_at_examples(text, threads * 4);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut results: Vec<(usize, Vec<u16>)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let (pieces, next) = (&pieces, &next);
                s.spawn(move || {
                    let mut cache: HashMap<&str, Vec<u16>> = HashMap::new();
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(piece) = pieces.get(i) else { break };
                        let mut out = Vec::with_capacity(piece.len() / 3);
                        for e in examples(piece) {
                            for word in pretokenize(e) {
                                let ids = cache.entry(word).or_insert_with(|| {
                                    tok.encode(word).into_iter().map(|t| t as u16).collect()
                                });
                                out.extend_from_slice(ids);
                            }
                            out.push(eot);
                        }
                        done.push((i, out));
                    }
                    done
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("encoding thread"))
            .collect()
    });
    results.sort_by_key(|(i, _)| *i);
    results.into_iter().flat_map(|(_, t)| t).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_parallel_encoding_matches_plain_encoding() {
        let story = "Words: cat, hat\nStory: \nTom's cat sat.  \"Hi!\" said Tom, 42 times.\n\n";
        let text: String = (0..50)
            .map(|i| format!("{story}{}{EOT}\n", "x".repeat(i % 7)))
            .collect();
        let mut counts = WordCounts::new();
        counts.add_text(&text.replace(EOT, ""));
        let tok = train(&counts, 300, &[EOT]);
        let eot = eot_id(&tok) as u16;
        let want: Vec<u16> = examples(&text)
            .flat_map(|e| tok.encode(e).into_iter().map(|t| t as u16).chain([eot]))
            .collect();
        for threads in [1, 3, 8] {
            assert_eq!(encode_parallel(&tok, &text, threads), want);
        }
        assert_eq!(split_at_examples(&text, 7).concat(), text);
    }
}
