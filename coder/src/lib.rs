//! # coder
//!
//! A small code-completion GPT trained from scratch with Ferron, for Dart
//! and Flutter. It completes the current line from the code before the
//! cursor, runs locally, and serves an editor over HTTP.
//!
//! The pipeline is binaries sharing this library:
//!
//! 1. `collect` gathers Dart sources (the Flutter SDK, the pub cache and
//!    your own projects), drops generated and duplicate files, and writes
//!    text corpora with one file per example.
//! 2. `prepare` learns a BPE vocabulary on code and encodes the corpora.
//! 3. `train` pretrains on the public code, then fine-tunes on yours.
//! 4. `quantize` writes half-size BF16 weights, and measures what integer
//!    weights would cost in quality.
//! 5. `complete` completes a prefix from the command line; `serve` answers
//!    an editor extension on `127.0.0.1`.
//!
//! Every training example is a file laid out by [`format_file`]: a
//! `// file: <path>` header line, then the source. Completion prompts use
//! the same layout, so the model knows which file it is in.

pub mod corpus;
pub mod server;

use std::path::{Path, PathBuf};

use ferron_autograd::no_grad;
use ferron_models::{Gpt2, Gpt2Config};
use ferron_nn::loss;
use ferron_tensor::Tensor;
use ferron_text::BpeTokenizer;
use storyteller::EOT;

/// Where `collect` and `prepare` put their outputs.
pub const DEFAULT_DATA_DIR: &str = "data/dart";

/// The vocabulary size `prepare` learns by default.
pub const DEFAULT_VOCAB: usize = 16384;

/// Files of a prepared data directory.
pub struct DataPaths {
    pub dir: PathBuf,
    /// Public code (Flutter SDK, pub cache): pretraining.
    pub public_txt: [PathBuf; 2],
    /// Your own projects: fine-tuning and the evaluation that matters.
    pub mine_txt: [PathBuf; 2],
    pub tokenizer: PathBuf,
}

impl DataPaths {
    pub fn new(dir: impl AsRef<Path>) -> Self {
        let dir = dir.as_ref();
        Self {
            dir: dir.to_path_buf(),
            public_txt: [dir.join("public-train.txt"), dir.join("public-valid.txt")],
            mine_txt: [dir.join("mine-train.txt"), dir.join("mine-valid.txt")],
            tokenizer: dir.join("tokenizer"),
        }
    }

    /// The token file `prepare` writes for a text corpus.
    pub fn bin(txt: &Path) -> PathBuf {
        txt.with_extension("bin")
    }
}

/// The text of one training example: a header naming the file, then the
/// source with Windows line endings normalized.
pub fn format_file(path: &str, source: &str) -> String {
    format!("{}{}", header(path), source.replace("\r\n", "\n"))
}

/// The header line [`format_file`] puts before a file's source.
pub fn header(path: &str) -> String {
    format!("// file: {path}\n")
}

/// Model sizes. All use 64-wide attention heads and a 1024-token context
/// (about 100 lines of Dart).
pub fn preset(name: &str, vocab_size: usize) -> Option<Gpt2Config> {
    let (n_embd, n_layer) = match name {
        "tiny" => (128, 2),  // ~2.5M parameters: a quick pipeline check
        "small" => (384, 6), // ~17M
        "base" => (512, 8),  // ~34M
        _ => return None,
    };
    Some(Gpt2Config {
        vocab_size,
        n_positions: 1024,
        n_embd,
        n_layer,
        n_head: n_embd / 64,
        memory: None,
    })
}

pub const PRESETS: &str = "tiny, small, base";

// ---------------------------------------------------------------------------
// Completion
// ---------------------------------------------------------------------------

/// How much to complete.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompleteOptions {
    /// At most this many new tokens.
    pub max_tokens: usize,
    /// Stop after this many lines of new code (a line ends at a newline
    /// once it has some non-blank text).
    pub max_lines: usize,
}

impl Default for CompleteOptions {
    fn default() -> Self {
        Self {
            max_tokens: 64,
            max_lines: 1,
        }
    }
}

/// A suggested completion.
#[derive(Debug, Clone, PartialEq)]
pub struct Completion {
    /// Text to insert at the cursor.
    pub text: String,
    /// Mean log-probability of the chosen tokens (≤ 0; closer to 0 is
    /// more confident). `f32::NEG_INFINITY` if nothing was generated.
    pub mean_logprob: f32,
    /// Tokens generated.
    pub tokens: usize,
}

/// Completes code with a model (passed to each call, so a model being
/// trained can be sampled too).
pub struct Completer {
    pub tok: BpeTokenizer,
    eot: usize,
    /// The bytes of every token, for token healing.
    token_bytes: Vec<Vec<u8>>,
}

impl Completer {
    pub fn new(tok: BpeTokenizer) -> Self {
        let eot = storyteller::eot_id(&tok) as usize;
        let token_bytes = (0..tok.vocab_size() as u32)
            .map(|i| {
                if i as usize == eot {
                    Vec::new()
                } else {
                    tok.decode_bytes(&[i])
                }
            })
            .collect();
        Self {
            tok,
            eot,
            token_bytes,
        }
    }

    /// Completes the code `before` the cursor in the file at `path`.
    ///
    /// Uses greedy decoding with *token healing*: the prompt usually ends
    /// mid-word (`setSt|`), where the tokenizer splits differently than
    /// in training (`setState` is one token, `setSt` two). So the last
    /// token is taken back and the first new token must start with its
    /// text, letting the model pick the natural token (`setState`).
    pub fn complete(
        &self,
        model: &Gpt2,
        path: &str,
        before: &str,
        opts: CompleteOptions,
    ) -> Completion {
        let g = self.generate(model, path, before, opts);
        let new = g.out.get(g.healed.len()..).unwrap_or(&[]);
        Completion {
            text: cut_lines(&String::from_utf8_lossy(new), opts.max_lines),
            mean_logprob: if g.tokens == 0 {
                f32::NEG_INFINITY
            } else {
                g.logprob / g.tokens as f32
            },
            tokens: g.tokens,
        }
    }

    /// The decoding loop behind [`complete`](Self::complete).
    fn generate(&self, model: &Gpt2, path: &str, before: &str, opts: CompleteOptions) -> Generated {
        let max_ctx = model.config().n_positions;
        let head = self.encode(&header(path));
        let mut body = self.encode(&before.replace("\r\n", "\n"));

        // Token healing: hold back the last token of the prompt.
        let healed: Vec<u8> = match body.pop() {
            Some(t) => self.token_bytes[t].clone(),
            None => Vec::new(),
        };
        // Keep the header and the most recent code that fits.
        let room = max_ctx.saturating_sub(head.len() + opts.max_tokens).max(1);
        if body.len() > room {
            body.drain(..body.len() - room);
        }
        let mut prompt = head;
        prompt.extend(body);
        if prompt.is_empty() {
            return Generated {
                healed,
                out: Vec::new(),
                logprob: 0.0,
                tokens: 0,
            };
        }

        let mut out: Vec<u8> = Vec::new(); // generated bytes, healed part included
        let mut logprob = 0.0f32;
        let mut count = 0usize;
        let mut cache = model.new_cache();
        no_grad(|| {
            let mut feed = prompt;
            for _ in 0..opts.max_tokens {
                if cache.len() + feed.len() > max_ctx {
                    break;
                }
                let h = model.hidden_states_cached(&feed, 1, &mut cache);
                let last = h.narrow(1, feed.len() - 1, 1);
                let logits = model.lm_head(&last).value().clone().into_vec();
                // Until the held-back text is reproduced, only tokens
                // consistent with it are allowed.
                let pending = &healed[out.len().min(healed.len())..];
                let allowed = |t: usize| {
                    let b = &self.token_bytes[t];
                    !b.is_empty() && (b.starts_with(pending) || pending.starts_with(b))
                };
                let Some((token, lp)) = best_token(&logits, |t| pending.is_empty() || allowed(t))
                else {
                    break;
                };
                if token == self.eot {
                    break;
                }
                out.extend_from_slice(&self.token_bytes[token]);
                logprob += lp;
                count += 1;
                if out.len() > healed.len() && lines_done(&out[healed.len()..], opts.max_lines) {
                    break;
                }
                feed = vec![token];
            }
        });

        Generated {
            healed,
            out,
            logprob,
            tokens: count,
        }
    }

    fn encode(&self, text: &str) -> Vec<usize> {
        self.tok
            .encode(text)
            .into_iter()
            .map(|t| t as usize)
            .collect()
    }
}

/// Raw output of the decoding loop.
struct Generated {
    /// The held-back text the output must start with.
    healed: Vec<u8>,
    /// Every generated byte, the re-produced held-back text included.
    out: Vec<u8>,
    logprob: f32,
    tokens: usize,
}

/// The most likely token among those `allowed`, with its log-probability
/// under the full distribution.
fn best_token(logits: &[f32], allowed: impl Fn(usize) -> bool) -> Option<(usize, f32)> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_z = max + logits.iter().map(|&l| (l - max).exp()).sum::<f32>().ln();
    let mut best: Option<(usize, f32)> = None;
    for (i, &l) in logits.iter().enumerate() {
        if allowed(i) && best.is_none_or(|(_, b)| l > b) {
            best = Some((i, l));
        }
    }
    best.map(|(i, l)| (i, l - log_z))
}

/// Whether `text` already holds `lines` finished lines of code: newlines
/// count only after some non-blank text, so a completion may start by
/// moving to the next line.
fn lines_done(text: &[u8], lines: usize) -> bool {
    let mut done = 0;
    let mut content = false;
    for &b in text {
        if b == b'\n' {
            if content {
                done += 1;
                content = false;
                if done >= lines {
                    return true;
                }
            }
        } else if !b.is_ascii_whitespace() {
            content = true;
        }
    }
    false
}

/// `text` up to the end of its `lines`-th line of code (see [`lines_done`]),
/// without the final newline.
fn cut_lines(text: &str, lines: usize) -> String {
    let mut done = 0;
    let mut content = false;
    for (i, c) in text.char_indices() {
        if c == '\n' {
            if content {
                done += 1;
                content = false;
                if done >= lines {
                    return text[..i].to_string();
                }
            }
        } else if !c.is_whitespace() {
            content = true;
        }
    }
    text.trim_end_matches([' ', '\t']).to_string()
}

/// Mean cross-entropy over `(inputs, targets)` batches of `batch` rows of
/// `seq` tokens, without gradients.
pub fn held_out_loss(
    model: &Gpt2,
    batches: &[(Vec<usize>, Vec<usize>)],
    batch: usize,
    seq: usize,
) -> f32 {
    no_grad(|| {
        let v = model.config().vocab_size;
        let mut total = None::<Tensor>;
        for (x, y) in batches {
            let logits = model.logits(x, batch).reshape(&[batch * seq, v]);
            let l = loss::cross_entropy(&logits, y).value().clone();
            total = Some(match total {
                Some(t) => t.add(&l),
                None => l,
            });
        }
        total.map_or(f32::NAN, |t| t.item()) / batches.len() as f32
    })
}

// ---------------------------------------------------------------------------
// Loading a trained model
// ---------------------------------------------------------------------------

/// Where trained weights are looked for, best first: the fine-tuned
/// model, then the pretrained one, then the latest pretraining checkpoint.
pub const DEFAULT_WEIGHTS: [&str; 3] = [
    "runs/coder-small-mine/best.safetensors",
    "runs/coder-small/best.safetensors",
    "runs/coder-small/model.safetensors",
];

/// A trained model ready to complete code.
pub struct Engine {
    pub model: Gpt2,
    pub completer: Completer,
    /// The weights file and where the model runs, for messages.
    pub description: String,
    /// Keeps the GPU alive while the model lives there.
    _device: Option<ferron_cuda::Device>,
}

impl Engine {
    /// Loads `weights` (or the first of [`DEFAULT_WEIGHTS`] that exists)
    /// and the tokenizer from `data_dir`, on the GPU when `gpu`.
    pub fn load(weights: Option<&str>, data_dir: &str, gpu: bool) -> Result<Self, String> {
        let weights = match weights {
            Some(w) => w.to_string(),
            None => DEFAULT_WEIGHTS
                .iter()
                .find(|p| Path::new(p).exists())
                .ok_or_else(|| {
                    format!(
                        "no trained weights found (looked for {}); train first or pass --weights",
                        DEFAULT_WEIGHTS.join(", ")
                    )
                })?
                .to_string(),
        };
        let file = ferron_tensor::safetensors::SafeTensors::read(&weights)
            .map_err(|e| format!("{weights}: {e}"))?;
        let model = Gpt2::from_safetensors(&file).map_err(|e| format!("{weights}: {e}"))?;
        let paths = DataPaths::new(data_dir);
        let tok = load_tokenizer(&paths.tokenizer)
            .map_err(|e| format!("{}: {e}", paths.tokenizer.display()))?;
        if tok.vocab_size() != model.config().vocab_size {
            return Err(format!(
                "{weights} has a {}-token vocabulary but the tokenizer in {data_dir} has {}",
                model.config().vocab_size,
                tok.vocab_size()
            ));
        }
        let device = if gpu {
            let d = ferron_cuda::Device::new(0).map_err(|e| format!("no CUDA GPU: {e}"))?;
            ferron_nn::Module::to_device(&model, &d);
            Some(d)
        } else {
            None
        };
        let params: usize = ferron_nn::Module::parameters(&model)
            .iter()
            .map(|p| p.value().numel())
            .sum();
        Ok(Self {
            model,
            completer: Completer::new(tok),
            description: format!(
                "{weights} ({:.1}M parameters, {})",
                params as f64 / 1e6,
                if gpu { "GPU" } else { "CPU" }
            ),
            _device: device,
        })
    }

    /// Completes the code `before` the cursor in the file at `path`.
    pub fn complete(&self, path: &str, before: &str, opts: CompleteOptions) -> Completion {
        self.completer.complete(&self.model, path, before, opts)
    }
}

/// Loads a tokenizer saved by `prepare`, with the end-of-text token.
pub fn load_tokenizer(dir: impl AsRef<Path>) -> std::io::Result<BpeTokenizer> {
    storyteller::load_tokenizer(dir)
}

/// The text that separates examples in corpus files.
pub const SEPARATOR: &str = EOT;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_cutting_allows_a_leading_newline() {
        assert!(!lines_done(b"\n    ", 1));
        assert!(lines_done(b"\n    return x;\n", 1));
        assert!(lines_done(b"x;\n", 1));
        assert!(!lines_done(b"x;\ny;", 2));
        assert_eq!(cut_lines("\n    return x;\n  }", 1), "\n    return x;");
        assert_eq!(cut_lines("ate(() {});\n", 1), "ate(() {});");
        assert_eq!(cut_lines("a\nb\nc", 2), "a\nb");
        assert_eq!(cut_lines("abc  ", 1), "abc");
    }

    #[test]
    fn best_token_respects_the_filter_and_normalizes() {
        let logits = [1.0f32, 3.0, 2.0];
        let (t, lp) = best_token(&logits, |_| true).unwrap();
        assert_eq!(t, 1);
        let z: f32 = logits.iter().map(|l| l.exp()).sum();
        assert!((lp - (3.0f32.exp() / z).ln()).abs() < 1e-5);
        assert_eq!(best_token(&logits, |i| i != 1).unwrap().0, 2);
        assert!(best_token(&logits, |_| false).is_none());
    }

    #[test]
    fn presets_use_64_wide_heads() {
        for name in ["tiny", "small", "base"] {
            let c = preset(name, DEFAULT_VOCAB).unwrap();
            assert_eq!(c.n_embd / c.n_head, 64);
        }
        assert!(preset("huge", DEFAULT_VOCAB).is_none());
    }

    #[test]
    fn healing_completes_a_partial_word() {
        // A tokenizer where `setState` is one token, and a model that
        // has learned nothing: healing must still only offer tokens that
        // continue the partial word.
        use ferron_tensor::Rng;
        let mut counts = ferron_text::train::WordCounts::new();
        for _ in 0..50 {
            counts.add_text("setState(() {});\n  setState(() {});\n");
        }
        let tok = ferron_text::train::train(&counts, 300, &[EOT]);
        let model = Gpt2::new(
            Gpt2Config {
                vocab_size: tok.vocab_size(),
                n_positions: 64,
                n_embd: 16,
                n_layer: 1,
                n_head: 1,
                memory: None,
            },
            &mut Rng::new(0),
        );
        let c = Completer::new(tok);
        let opts = CompleteOptions {
            max_tokens: 4,
            max_lines: 1,
        };
        for before in ["  setSt", "  setState(() {", "  set"] {
            let g = c.generate(&model, "a.dart", before, opts);
            assert!(!g.healed.is_empty());
            assert!(g.tokens > 0);
            // The output re-produces the held-back text before anything else.
            let n = g.healed.len().min(g.out.len());
            assert_eq!(g.out[..n], g.healed[..n], "{before:?}");
        }
    }
}
