//! Reads a JSON array of strings on stdin and prints each one's GPT-2 token
//! ids (space-separated, one line per string). Used by
//! scripts/check_tokenizer_tiktoken.py to compare against tiktoken.
//!
//! Usage: cargo run --release -p ferron-text --example bpe_encode [data/gpt2] < strings.json

use std::io::{Read, Write};

use ferron_tensor::json::Json;
use ferron_text::BpeTokenizer;

fn main() -> std::io::Result<()> {
    let dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "data/gpt2".into());
    let tok = BpeTokenizer::gpt2(&dir)?;
    let mut input = Vec::new();
    std::io::stdin().read_to_end(&mut input)?;
    let strings = Json::parse(&input).map_err(std::io::Error::other)?;
    let strings = strings.as_array().expect("a JSON array of strings");
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let start = std::time::Instant::now();
    let mut total = 0;
    for s in strings {
        let ids = tok.encode(s.as_str().expect("strings only"));
        total += ids.len();
        let line: Vec<String> = ids.iter().map(u32::to_string).collect();
        writeln!(out, "{}", line.join(" "))?;
    }
    eprintln!(
        "encoded {} strings, {total} tokens in {:.2?}",
        strings.len(),
        start.elapsed()
    );
    Ok(())
}
