//! Smaller weights: writes them as BF16, or measures what integer weights
//! would cost in quality.
//!
//! cargo run --release -p coder --bin quantize -- --save-bf16 OUT.safetensors
//! cargo run --release -p coder --bin quantize -- --compare
//!     [--bits 8] [--cases 500] [--batches 16] [--cpu]
//!     [--weights PATH] [--data data/dart]
//!
//! `--save-bf16` stores every parameter in 16 bits, half the file size.
//! `serve` and `complete` load the result with `--weights`; it is expanded
//! to FP32 in memory, so only the file gets smaller.
//!
//! `--compare` runs the original weights, BF16 weights and weights rounded
//! to `--bits`-bit integers (a comma-separated list) on your held-out files:
//!
//! - *loss*: the "my code loss" that training reports, on the same windows;
//! - *exact*: how often the rest of a line is predicted exactly, from
//!   `--cases` random cursor positions, the same ones for every row;
//! - *gained* / *lost*: positions that became right or wrong compared with
//!   the original weights;
//! - *same text*: how often the suggestion is identical to the original's.
//!
//! Integer weights are simulated (see `Gpt2::fake_quantize`): the rounding
//! is real, but the arithmetic stays FP32, with FP32 activations.
//!
//! The temperature guard of `train` applies (`--max-gpu-temp`,
//! `--max-cpu-temp`).

use std::path::Path;

use coder::{
    CompleteOptions, Completer, DEFAULT_DATA_DIR, DEFAULT_WEIGHTS, DataPaths, held_out_loss,
};
use ferron_cuda::Device;
use ferron_models::Gpt2;
use ferron_nn::Module;
use ferron_tensor::Rng;
use ferron_tensor::safetensors::{Dtype, SafeTensors, encode_as};
use storyteller::{Args, Batcher, ThermalGuard, examples, exit_with, load_tokenizer, read_tokens};

/// The windows `train` evaluates on: 2 rows of 1024 tokens per batch.
const BATCH: usize = 2;
const SEQ: usize = 1024;

fn main() {
    let args = Args::from_env();
    let weights = args.value("--weights").unwrap_or_else(|| {
        DEFAULT_WEIGHTS
            .iter()
            .find(|p| Path::new(p).exists())
            .unwrap_or_else(|| exit_with("no trained weights found; train first or pass --weights"))
            .to_string()
    });
    let file =
        SafeTensors::read(&weights).unwrap_or_else(|e| exit_with(&format!("{weights}: {e}")));
    let out = args.value("--save-bf16");
    let compare_flag = args.flag("--compare");
    if out.is_none() && !compare_flag {
        exit_with("pass --save-bf16 OUT.safetensors, --compare, or both");
    }
    if let Some(out) = out {
        save_bf16(&file, &weights, &out);
    }
    if compare_flag {
        compare(&args, &file, &weights);
    }
}

fn load(file: &SafeTensors) -> Gpt2 {
    Gpt2::from_safetensors(file).unwrap_or_else(|e| exit_with(&e.to_string()))
}

fn save_bf16(file: &SafeTensors, weights: &str, out: &str) {
    if Path::new(out).exists() {
        exit_with(&format!("{out} already exists"));
    }
    load(file)
        .save_safetensors_as(out, Dtype::BF16)
        .unwrap_or_else(|e| exit_with(&format!("{out}: {e}")));
    let mb = |p: &str| std::fs::metadata(p).map_or(f64::NAN, |m| m.len() as f64 / 1e6);
    println!(
        "{weights} ({:.1} MB) → {out} ({:.1} MB, BF16)",
        mb(weights),
        mb(out)
    );
}

/// A cursor position in a held-out file.
#[derive(Debug, PartialEq)]
struct Case<'a> {
    path: &'a str,
    before: &'a str,
    /// The rest of the line, without trailing blanks.
    rest: &'a str,
}

/// `count` random cursor positions in `corpus`: a random line with at least
/// four characters of code, then a random place inside it with something
/// on both sides. The same corpus and count always give the same cases.
fn cursor_cases(corpus: &str, count: usize) -> Vec<Case<'_>> {
    // Every eligible line: its file, and the byte range of its code.
    let mut files = Vec::new();
    let mut lines = Vec::new();
    for example in examples(corpus) {
        let Some((path, source)) = example
            .strip_prefix("// file: ")
            .and_then(|e| e.split_once('\n'))
        else {
            continue;
        };
        let mut start = 0;
        for line in source.split_inclusive('\n') {
            let code = line.trim();
            if code.chars().count() >= 4 {
                let from = start + (line.len() - line.trim_start().len());
                lines.push((files.len(), from, from + code.len()));
            }
            start += line.len();
        }
        files.push((path, source));
    }
    if lines.is_empty() {
        return Vec::new();
    }
    let mut rng = Rng::new(0xc0de);
    (0..count)
        .map(|_| {
            let (f, from, to) = lines[rng.below(lines.len())];
            let (path, source) = files[f];
            let inside: Vec<usize> = source[from..to]
                .char_indices()
                .skip(1)
                .map(|c| c.0)
                .collect();
            let cursor = from + inside[rng.below(inside.len())];
            Case {
                path,
                before: &source[..cursor],
                rest: &source[cursor..to],
            }
        })
        .collect()
}

fn compare(args: &Args, file: &SafeTensors, weights: &str) {
    let paths = DataPaths::new(
        args.value("--data")
            .unwrap_or_else(|| DEFAULT_DATA_DIR.into()),
    );
    let bits: Vec<u32> = args
        .value("--bits")
        .unwrap_or_else(|| "8".into())
        .split(',')
        .map(|b| match b.trim().parse() {
            Ok(b) if (2..=16).contains(&b) => b,
            _ => exit_with("--bits takes numbers from 2 to 16, separated by commas"),
        })
        .collect();
    let tok = load_tokenizer(&paths.tokenizer).unwrap_or_else(|e| exit_with(&e.to_string()));
    let (vocab, tokens) = read_tokens(DataPaths::bin(&paths.mine_txt[1]))
        .unwrap_or_else(|e| exit_with(&e.to_string()));
    let original = load(file);
    let model_vocab = original.config().vocab_size;
    if vocab != model_vocab || tok.vocab_size() != model_vocab {
        exit_with("the weights, tokenizer and token files have different vocabularies");
    }
    let batches = Batcher::new(tokens).fixed_batches(args.parse("--batches", 16), BATCH, SEQ);
    let corpus = std::fs::read_to_string(&paths.mine_txt[1])
        .unwrap_or_else(|e| exit_with(&format!("{}: {e}", paths.mine_txt[1].display())));
    let cases = cursor_cases(&corpus, args.parse("--cases", 500));
    let completer = Completer::new(tok);
    let mut thermal = ThermalGuard::new(
        args.parse("--max-gpu-temp", 70.0),
        args.parse("--max-cpu-temp", 85.0),
    );
    let device = (!args.flag("--cpu")).then(|| {
        Device::new(0)
            .unwrap_or_else(|e| exit_with(&format!("no CUDA GPU ({e}); pass --cpu to use the CPU")))
    });

    println!(
        "{weights} on {}: {} held-out windows of {SEQ} tokens, {} cursor positions",
        device.as_ref().map_or("the CPU", |d| d.name()),
        batches.len() * BATCH,
        cases.len()
    );
    println!("temperature guard: {}", thermal.describe());
    println!(
        "{:<8} {:>8} {:>8} {:>8} {:>7} {:>6} {:>10}",
        "weights", "MB", "loss", "exact", "gained", "lost", "same text"
    );

    let params = original.num_parameters();
    let mut variants = vec![("FP32".to_string(), original, params * 4)];
    let bf16 = {
        // Through the real writer and reader, not a simulation.
        let named = load(file).named_parameters();
        let values: Vec<_> = named.iter().map(|(_, v)| v.value().clone()).collect();
        let entries: Vec<_> = named
            .iter()
            .zip(&values)
            .map(|((n, _), t)| (n.as_str(), t))
            .collect();
        encode_as(&entries, Dtype::BF16, &[])
            .and_then(SafeTensors::from_bytes)
            .unwrap_or_else(|e| exit_with(&e.to_string()))
    };
    variants.push(("BF16".into(), load(&bf16), params * 2));
    for b in bits {
        let m = load(file);
        let bytes = m.fake_quantize(b);
        variants.push((format!("INT{b}"), m, bytes));
    }

    let mut baseline: Option<Vec<String>> = None;
    for (name, model, bytes) in &variants {
        if let Some(d) = &device {
            model.to_device(d);
        }
        let mut loss = 0.0;
        for b in &batches {
            loss += held_out_loss(model, std::slice::from_ref(b), BATCH, SEQ);
            thermal.cool_down();
        }
        loss /= batches.len() as f32;
        let texts: Vec<String> = cases
            .iter()
            .map(|c| {
                thermal.cool_down();
                let done = completer.complete(model, c.path, c.before, CompleteOptions::default());
                done.text.trim_end().to_string()
            })
            .collect();

        let base = baseline.as_ref().unwrap_or(&texts);
        let (mut exact, mut gained, mut lost, mut same) = (0, 0, 0, 0);
        for ((text, base), case) in texts.iter().zip(base).zip(&cases) {
            let (now, before) = (text == case.rest, base == case.rest);
            exact += usize::from(now);
            gained += usize::from(now && !before);
            lost += usize::from(before && !now);
            same += usize::from(text == base);
        }
        let percent = |n: usize| 100.0 * n as f64 / cases.len() as f64;
        println!(
            "{name:<8} {:>8.1} {loss:>8.4} {:>7.1}% {gained:>7} {lost:>6} {:>9.1}%",
            *bytes as f64 / 1e6,
            percent(exact),
            percent(same)
        );
        baseline.get_or_insert(texts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_cases_split_lines_of_held_out_files() {
        let corpus = "// file: a/x.dart\nimport 'é.dart';\n\n  }\n  return héllo;  \n\
                      <|endoftext|>\n// file: b/y.dart\nfinal a = 1;\n<|endoftext|>\n";
        let cases = cursor_cases(corpus, 200);
        assert_eq!(cases.len(), 200);
        assert_eq!(cases, cursor_cases(corpus, 200));
        let mut seen = std::collections::HashSet::new();
        for c in &cases {
            let start = c.before.rfind('\n').map_or(0, |i| i + 1);
            let line = format!("{}{}", &c.before[start..], c.rest);
            assert!(!c.before[start..].trim().is_empty() && !c.rest.is_empty());
            match line.as_str() {
                "import 'é.dart';" => assert_eq!((c.path, start), ("a/x.dart", 0)),
                "  return héllo;" => assert!(c.path == "a/x.dart" && start > 0),
                "final a = 1;" => assert_eq!((c.path, start), ("b/y.dart", 0)),
                other => panic!("unexpected line {other:?}"),
            }
            seen.insert(line);
        }
        assert_eq!(seen.len(), 3);
        assert!(cursor_cases("", 5).is_empty());
    }
}
