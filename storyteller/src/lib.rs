//! # storyteller
//!
//! A small GPT trained from scratch with Ferron on TinyStories-Instruct
//! (Eldan & Li, 2023): text in, text out. Given instructions (words to use,
//! story features, a summary) it writes a story; given a story it writes a
//! summary.
//!
//! The pipeline is binaries sharing this library:
//!
//! 1. `prepare` learns a BPE vocabulary and encodes the dataset into
//!    compact token files.
//! 2. `train` trains the model on the GPU, checkpointing as it goes, and
//!    resumes from the last checkpoint when restarted.
//!
//! Planned: `generate`, turning instructions into stories (or stories into
//! summaries) with a trained checkpoint; [`Request`] and [`encode_prompt`]
//! already build its prompts.

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use ferron_models::{Gpt2, Gpt2Config};
use ferron_optim::Adam;
use ferron_tensor::safetensors::SafeTensors;
use ferron_tensor::{Rng, Tensor};
use ferron_text::BpeTokenizer;
use ferron_text::pretokenize::pretokenize;
use ferron_text::train::WordCounts;

/// Separates training examples; one token in the vocabulary.
pub const EOT: &str = "<|endoftext|>";

/// Where `prepare` puts its outputs and the other binaries look for them.
pub const DEFAULT_DATA_DIR: &str = "data/tinystories";

/// Paths of the prepared dataset inside a data directory.
pub struct DataPaths {
    pub train_txt: PathBuf,
    pub valid_txt: PathBuf,
    pub tokenizer: PathBuf,
    pub train_bin: PathBuf,
    pub valid_bin: PathBuf,
}

impl DataPaths {
    pub fn new(dir: impl AsRef<Path>) -> Self {
        let dir = dir.as_ref();
        Self {
            train_txt: dir.join("TinyStories-Instruct-train.txt"),
            valid_txt: dir.join("TinyStories-Instruct-valid.txt"),
            tokenizer: dir.join("tokenizer"),
            train_bin: dir.join("train.bin"),
            valid_bin: dir.join("valid.bin"),
        }
    }
}

/// Loads the tokenizer written by `prepare`, with [`EOT`] registered.
pub fn load_tokenizer(dir: impl AsRef<Path>) -> io::Result<BpeTokenizer> {
    let dir = dir.as_ref();
    let mut tok = BpeTokenizer::from_files(dir.join("vocab.json"), dir.join("merges.txt"))
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", dir.display())))?;
    tok.add_special_token(EOT)?;
    Ok(tok)
}

/// The id of [`EOT`].
pub fn eot_id(tok: &BpeTokenizer) -> u32 {
    tok.token_to_id(EOT).expect("tokenizer has <|endoftext|>")
}

// ---------------------------------------------------------------------------
// Token files: an 24-byte header, then little-endian u16 token ids.
// ---------------------------------------------------------------------------

const MAGIC: &[u8; 8] = b"FERRTOK1";

/// Writes `tokens` (all below 65536) to a token file.
pub fn write_tokens(path: impl AsRef<Path>, vocab_size: usize, tokens: &[u16]) -> io::Result<()> {
    let mut out = io::BufWriter::new(std::fs::File::create(path)?);
    out.write_all(MAGIC)?;
    out.write_all(&(vocab_size as u32).to_le_bytes())?;
    out.write_all(&0u32.to_le_bytes())?;
    out.write_all(&(tokens.len() as u64).to_le_bytes())?;
    for chunk in tokens.chunks(1 << 16) {
        let bytes: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
        out.write_all(&bytes)?;
    }
    out.flush()
}

/// Reads a token file, returning `(vocab_size, tokens)`.
pub fn read_tokens(path: impl AsRef<Path>) -> io::Result<(usize, Vec<u16>)> {
    let path = path.as_ref();
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?
        .read_to_end(&mut bytes)?;
    let bad = |msg: &str| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: {msg}", path.display()),
        )
    };
    if bytes.len() < 24 || &bytes[..8] != MAGIC {
        return Err(bad("not a Ferron token file"));
    }
    let vocab = u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes")) as usize;
    let count = u64::from_le_bytes(bytes[16..24].try_into().expect("8 bytes")) as usize;
    if bytes.len() != 24 + 2 * count {
        return Err(bad("length does not match the header"));
    }
    let tokens = bytes[24..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| u16::from_le_bytes(b))
        .collect();
    Ok((vocab, tokens))
}

// ---------------------------------------------------------------------------
// Corpus encoding: text files of examples separated by [`EOT`]
// ---------------------------------------------------------------------------

/// Splits `text` into about `parts` pieces at end-of-text boundaries.
pub fn split_at_examples(text: &str, parts: usize) -> Vec<&str> {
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
pub fn examples(text: &str) -> impl Iterator<Item = &str> {
    text.split(EOT).map(str::trim).filter(|e| !e.is_empty())
}

pub fn count_words(text: &str, threads: usize) -> WordCounts {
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
pub fn encode_parallel(tok: &BpeTokenizer, text: &str, threads: usize) -> Vec<u16> {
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

/// Draws training windows from a token stream.
pub struct Batcher {
    tokens: Vec<u16>,
}

impl Batcher {
    pub fn new(tokens: Vec<u16>) -> Self {
        Self { tokens }
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// `batch` windows of `seq + 1` consecutive tokens at random offsets,
    /// returned as `(inputs, targets)`, each `batch · seq` ids, with the
    /// targets shifted one position ahead of the inputs. Windows may span
    /// several examples, separated by end-of-text tokens, as in GPT-2.
    pub fn sample(&self, batch: usize, seq: usize, rng: &mut Rng) -> (Vec<usize>, Vec<usize>) {
        assert!(
            self.tokens.len() > seq + 1,
            "token stream shorter than one window"
        );
        let mut inputs = Vec::with_capacity(batch * seq);
        let mut targets = Vec::with_capacity(batch * seq);
        for _ in 0..batch {
            let start = rng.below(self.tokens.len() - seq - 1);
            let w = &self.tokens[start..start + seq + 1];
            inputs.extend(w[..seq].iter().map(|&t| t as usize));
            targets.extend(w[1..].iter().map(|&t| t as usize));
        }
        (inputs, targets)
    }

    /// Deterministic windows for evaluation: `count` evenly spaced batches.
    pub fn fixed_batches(
        &self,
        count: usize,
        batch: usize,
        seq: usize,
    ) -> Vec<(Vec<usize>, Vec<usize>)> {
        let mut rng = Rng::new(0x5eed);
        (0..count)
            .map(|_| self.sample(batch, seq, &mut rng))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Model sizes
// ---------------------------------------------------------------------------

/// Model sizes. All use 64-wide attention heads (so the head count can be
/// recovered from checkpoint shapes, as for GPT-2) and a 512-token context,
/// which holds a full TinyStories example.
pub fn preset(name: &str, vocab_size: usize) -> Option<Gpt2Config> {
    let (n_embd, n_layer) = match name {
        "tiny" => (128, 2),  // ~1M parameters: a quick pipeline check
        "small" => (384, 6), // ~12M
        "base" => (512, 8),  // ~27M
        _ => return None,
    };
    Some(Gpt2Config {
        vocab_size,
        n_positions: 512,
        n_embd,
        n_layer,
        n_head: n_embd / 64,
        memory: None,
    })
}

pub const PRESETS: &str = "tiny, small, base";

// ---------------------------------------------------------------------------
// Prompts: the dataset's own format
// ---------------------------------------------------------------------------

/// What to ask the model for.
#[derive(Debug, Clone, Default)]
pub struct Request {
    /// Words the story must use, e.g. `"dragon, cake, brave"`.
    pub words: Option<String>,
    /// Story features, e.g. `"Dialogue, Twist"`.
    pub features: Option<String>,
    /// A one-sentence summary of the story to write.
    pub summary: Option<String>,
    /// A sentence the story must contain.
    pub sentence: Option<String>,
    /// A story to summarize instead (the other direction).
    pub story: Option<String>,
}

impl Request {
    /// The prompt text, laid out exactly like the training examples: the
    /// given fields, then `Story:` for a story, or the story and then
    /// `Summary:` for a summary.
    pub fn prompt(&self) -> String {
        let mut p = String::new();
        if let Some(story) = &self.story {
            p.push_str(&format!("Story: \n{}\nSummary:", story.trim()));
            return p;
        }
        let fields = [
            ("Words", &self.words),
            ("Random sentence", &self.sentence),
            ("Features", &self.features),
            ("Summary", &self.summary),
        ];
        for (name, value) in fields {
            if let Some(v) = value {
                p.push_str(&format!("{name}: {}\n", v.trim()));
            }
        }
        p.push_str("Story: \n");
        p
    }
}

/// Encodes a prompt the way it would be tokenized inside a training
/// example. Tokenizing text that ends mid-example can split the last
/// characters differently (GPT-2's pre-tokenizer treats trailing whitespace
/// specially), so encode it followed by a letter and drop that letter.
pub fn encode_prompt(tok: &BpeTokenizer, prompt: &str) -> Vec<usize> {
    let mut ids = tok.encode(&format!("{prompt}X"));
    let x = tok.encode("X");
    if ids.ends_with(&x) {
        ids.truncate(ids.len() - x.len());
    } else {
        ids = tok.encode(prompt);
    }
    ids.into_iter().map(|i| i as usize).collect()
}

// ---------------------------------------------------------------------------
// Checkpoints
// ---------------------------------------------------------------------------

/// Training progress stored with a checkpoint.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Progress {
    /// Optimizer steps completed.
    pub step: usize,
    /// Training tokens consumed.
    pub tokens: u64,
    /// Best validation loss so far (`f32::INFINITY` before the first).
    pub best_val: f32,
    /// Wall-clock training seconds so far, across resumes.
    pub seconds: f64,
}

/// A run directory: `model.safetensors` (weights only, loadable by
/// [`Gpt2::from_safetensors`]), `optimizer.safetensors` (moments and
/// progress), the loss history and samples.
pub struct RunDir {
    pub dir: PathBuf,
}

impl RunDir {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn model_path(&self) -> PathBuf {
        self.dir.join("model.safetensors")
    }

    pub fn optimizer_path(&self) -> PathBuf {
        self.dir.join("optimizer.safetensors")
    }

    pub fn has_checkpoint(&self) -> bool {
        self.model_path().exists() && self.optimizer_path().exists()
    }

    /// Saves the model, both optimizers and the progress. Each file is
    /// written to a temporary name and renamed into place, so an
    /// interruption never leaves a half-written file; both files carry the
    /// step, so a pair from different steps is detected on load.
    pub fn save(
        &self,
        model: &Gpt2,
        settings: &[(&str, String)],
        optimizers: &[(&str, &Adam)],
        progress: &Progress,
    ) -> io::Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let step = progress.step.to_string();
        let mut meta: Vec<(String, String)> = vec![
            ("step".into(), step.clone()),
            ("tokens".into(), progress.tokens.to_string()),
            ("best_val".into(), progress.best_val.to_string()),
            ("seconds".into(), progress.seconds.to_string()),
        ];
        meta.extend(settings.iter().map(|(k, v)| (k.to_string(), v.clone())));

        // Optimizer moments, moved to host memory.
        let mut names = Vec::new();
        let mut tensors = Vec::new();
        for (group, opt) in optimizers {
            let (t, state) = opt.state();
            meta.push((format!("{group}.t"), t.to_string()));
            for (i, moments) in state.iter().enumerate() {
                for (j, m) in moments.iter().enumerate() {
                    names.push(format!("{group}.{i}.{}", ["m", "v"][j]));
                    tensors.push(m.to_host());
                }
            }
        }
        let entries: Vec<(&str, &Tensor)> =
            names.iter().map(String::as_str).zip(&tensors).collect();
        let meta_refs: Vec<(&str, &str)> =
            meta.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        write_atomic(&self.optimizer_path(), |p| {
            ferron_tensor::safetensors::save(p, &entries, &meta_refs)
        })?;

        let params = model.named_state();
        let values: Vec<Tensor> = params.iter().map(|(_, v)| v.value().to_host()).collect();
        let entries: Vec<(&str, &Tensor)> = params
            .iter()
            .map(|(n, _)| n.as_str())
            .zip(&values)
            .collect();
        let mut model_meta = model.checkpoint_metadata();
        model_meta.push(("step", step));
        let model_meta: Vec<(&str, &str)> =
            model_meta.iter().map(|(k, v)| (*k, v.as_str())).collect();
        write_atomic(&self.model_path(), |p| {
            ferron_tensor::safetensors::save(p, &entries, &model_meta)
        })
    }

    /// Loads the model weights.
    pub fn load_model(&self) -> io::Result<Gpt2> {
        let file = SafeTensors::read(self.model_path())?;
        Gpt2::from_safetensors(&file)
    }

    /// Loads the saved settings and progress, and restores the optimizers'
    /// state (by group name; the optimizers must manage the same parameters
    /// as when saved).
    pub fn load_training_state(
        &self,
        optimizers: &mut [(&str, &mut Adam)],
    ) -> io::Result<(Vec<(String, String)>, Progress)> {
        let bad = |msg: String| io::Error::new(io::ErrorKind::InvalidData, msg);
        let file = SafeTensors::read(self.optimizer_path())?;
        let model_step = SafeTensors::read(self.model_path())?
            .metadata_value("step")
            .map(str::to_owned);
        let get = |k: &str| {
            file.metadata_value(k)
                .ok_or_else(|| bad(format!("checkpoint has no {k:?}")))
        };
        let step: usize = get("step")?.parse().map_err(|_| bad("bad step".into()))?;
        if model_step.as_deref() != Some(get("step")?) {
            return Err(bad(format!(
                "model.safetensors (step {model_step:?}) and optimizer.safetensors (step {step}) \
                 are from different saves"
            )));
        }
        let progress = Progress {
            step,
            tokens: get("tokens")?
                .parse()
                .map_err(|_| bad("bad tokens".into()))?,
            best_val: get("best_val")?
                .parse()
                .map_err(|_| bad("bad best_val".into()))?,
            seconds: get("seconds")?
                .parse()
                .map_err(|_| bad("bad seconds".into()))?,
        };
        for (group, opt) in optimizers.iter_mut() {
            let t: u64 = get(&format!("{group}.t"))?
                .parse()
                .map_err(|_| bad("bad step count".into()))?;
            let (_, current) = opt.state();
            let mut state = Vec::with_capacity(current.len());
            for i in 0..current.len() {
                let m = format!("{group}.{i}.m");
                if file.info(&m).is_some() {
                    state.push(vec![
                        file.tensor(&m)?,
                        file.tensor(&format!("{group}.{i}.v"))?,
                    ]);
                } else {
                    state.push(Vec::new());
                }
            }
            opt.load_state(t, state);
        }
        let settings = file
            .metadata()
            .iter()
            .filter(|(k, _)| {
                !["step", "tokens", "best_val", "seconds"].contains(&k.as_str())
                    && !k.ends_with(".t")
            })
            .cloned()
            .collect();
        Ok((settings, progress))
    }
}

fn write_atomic(path: &Path, write: impl FnOnce(&Path) -> io::Result<()>) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    write(&tmp)?;
    std::fs::rename(&tmp, path)
}

// ---------------------------------------------------------------------------
// Temperature guard
// ---------------------------------------------------------------------------

/// Pauses training while the GPU or CPU runs hotter than a limit, so long
/// runs on a laptop stay at a comfortable temperature instead of at the
/// hardware's own (much higher) throttling point.
///
/// The GPU temperature comes from `nvidia-smi`, the CPU package
/// temperature from Linux's `coretemp` (Intel) or `k10temp` (AMD) sensor.
/// A sensor that cannot be read is ignored.
pub struct ThermalGuard {
    max_gpu: f32,
    max_cpu: f32,
    cpu_sensor: Option<PathBuf>,
    last_check: std::time::Instant,
    /// Total time spent paused.
    pub paused: std::time::Duration,
}

/// How far below the limit a sensor must cool before training resumes.
const COOL_MARGIN: f32 = 5.0;
const CHECK_EVERY: std::time::Duration = std::time::Duration::from_secs(5);

impl ThermalGuard {
    /// A guard with limits in °C (`f32::INFINITY` disables one).
    pub fn new(max_gpu: f32, max_cpu: f32) -> Self {
        Self {
            max_gpu,
            max_cpu,
            cpu_sensor: find_cpu_sensor(),
            last_check: std::time::Instant::now(),
            paused: std::time::Duration::ZERO,
        }
    }

    /// Current `(gpu, cpu)` temperatures in °C, where readable.
    pub fn read(&self) -> (Option<f32>, Option<f32>) {
        let cpu = self.cpu_sensor.as_ref().and_then(|p| {
            let milli: f32 = std::fs::read_to_string(p).ok()?.trim().parse().ok()?;
            Some(milli / 1000.0)
        });
        (gpu_temperature(), cpu)
    }

    /// A one-line description of the limits and sensors.
    pub fn describe(&self) -> String {
        let (gpu, cpu) = self.read();
        let show = |t: Option<f32>, max: f32| match t {
            Some(t) if max.is_finite() => format!("{t:.0} °C now, pause at {max:.0} °C"),
            Some(t) => format!("{t:.0} °C now, no limit"),
            None => "no sensor".into(),
        };
        format!(
            "GPU {}; CPU {}",
            show(gpu, self.max_gpu),
            show(cpu, self.max_cpu)
        )
    }

    /// Checks the temperatures (at most every few seconds) and, if either
    /// is over its limit, sleeps until both are `COOL_MARGIN` below their
    /// limits. Returns how long it paused.
    pub fn cool_down(&mut self) -> std::time::Duration {
        if self.last_check.elapsed() < CHECK_EVERY {
            return std::time::Duration::ZERO;
        }
        self.last_check = std::time::Instant::now();
        let over = |t: Option<f32>, max: f32, margin: f32| t.is_some_and(|t| t >= max - margin);
        let (gpu, cpu) = self.read();
        if !over(gpu, self.max_gpu, 0.0) && !over(cpu, self.max_cpu, 0.0) {
            return std::time::Duration::ZERO;
        }
        let start = std::time::Instant::now();
        let fmt = |t: Option<f32>| t.map_or("?".into(), |t| format!("{t:.0} °C"));
        println!(
            "  cooling down: GPU {}, CPU {} (limits {:.0} / {:.0} °C)…",
            fmt(gpu),
            fmt(cpu),
            self.max_gpu,
            self.max_cpu
        );
        loop {
            std::thread::sleep(CHECK_EVERY);
            let (gpu, cpu) = self.read();
            if !over(gpu, self.max_gpu, COOL_MARGIN) && !over(cpu, self.max_cpu, COOL_MARGIN) {
                let waited = start.elapsed();
                println!(
                    "  resumed after {:.0}s: GPU {}, CPU {}",
                    waited.as_secs_f64(),
                    fmt(gpu),
                    fmt(cpu)
                );
                self.paused += waited;
                self.last_check = std::time::Instant::now();
                return waited;
            }
        }
    }
}

fn gpu_temperature() -> Option<f32> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=temperature.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    String::from_utf8(out.stdout)
        .ok()?
        .lines()
        .next()?
        .trim()
        .parse()
        .ok()
}

/// The CPU package temperature input under `/sys/class/hwmon` (the hwmon
/// numbering changes between boots, so look it up by driver name).
fn find_cpu_sensor() -> Option<PathBuf> {
    for entry in std::fs::read_dir("/sys/class/hwmon").ok()?.flatten() {
        let dir = entry.path();
        let name = std::fs::read_to_string(dir.join("name")).unwrap_or_default();
        if matches!(name.trim(), "coretemp" | "k10temp") && dir.join("temp1_input").exists() {
            return Some(dir.join("temp1_input"));
        }
    }
    None
}

/// Reads `--name value` style arguments.
pub struct Args {
    args: Vec<String>,
}

impl Args {
    pub fn from_env() -> Self {
        Self {
            args: std::env::args().skip(1).collect(),
        }
    }

    /// True if `--flag` is present.
    pub fn flag(&self, name: &str) -> bool {
        self.args.iter().any(|a| a == name)
    }

    /// The value after `--name`, if present.
    pub fn value(&self, name: &str) -> Option<String> {
        let i = self.args.iter().position(|a| a == name)?;
        Some(
            self.args
                .get(i + 1)
                .unwrap_or_else(|| exit_with(&format!("{name} needs a value")))
                .clone(),
        )
    }

    /// The value after `--name` parsed as `T`, or `default`.
    pub fn parse<T: std::str::FromStr>(&self, name: &str, default: T) -> T {
        match self.value(name) {
            Some(v) => v
                .parse()
                .unwrap_or_else(|_| exit_with(&format!("{name}: cannot parse {v:?}"))),
            None => default,
        }
    }
}

/// Prints `msg` and exits with status 1.
pub fn exit_with(msg: &str) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_files_round_trip() {
        let path = std::env::temp_dir().join(format!("storyteller-tok-{}.bin", std::process::id()));
        let tokens: Vec<u16> = (0..70_000u32).map(|i| (i * 7 % 4096) as u16).collect();
        write_tokens(&path, 4096, &tokens).unwrap();
        let (vocab, back) = read_tokens(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!((vocab, back), (4096, tokens));
    }

    #[test]
    fn batches_shift_targets_by_one() {
        let b = Batcher::new((0..100).collect());
        let (x, y) = b.sample(3, 10, &mut Rng::new(1));
        assert_eq!((x.len(), y.len()), (30, 30));
        for (xi, yi) in x.iter().zip(&y) {
            assert_eq!(xi + 1, *yi);
        }
    }

    #[test]
    fn prompts_follow_the_dataset_layout() {
        let r = Request {
            words: Some("cake, brave".into()),
            features: Some("Dialogue".into()),
            ..Default::default()
        };
        assert_eq!(
            r.prompt(),
            "Words: cake, brave\nFeatures: Dialogue\nStory: \n"
        );
        let s = Request {
            story: Some("Tom ran. ".into()),
            ..Default::default()
        };
        assert_eq!(s.prompt(), "Story: \nTom ran.\nSummary:");
    }

    #[test]
    fn presets_use_64_wide_heads() {
        for name in ["tiny", "small", "base"] {
            let c = preset(name, 4096).unwrap();
            assert_eq!(c.n_embd / c.n_head, 64);
        }
        assert!(preset("huge", 4096).is_none());
    }

    #[test]
    fn cached_parallel_encoding_matches_plain_encoding() {
        let story = "Words: cat, hat\nStory: \nTom's cat sat.  \"Hi!\" said Tom, 42 times.\n\n";
        let text: String = (0..50)
            .map(|i| format!("{story}{}{EOT}\n", "x".repeat(i % 7)))
            .collect();
        let mut counts = WordCounts::new();
        counts.add_text(&text.replace(EOT, ""));
        let tok = ferron_text::train::train(&counts, 300, &[EOT]);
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
