//! Trains the code-completion GPT on the GPU, in two stages.
//!
//! cargo run --release -p coder --bin train -- --stage pretrain --preset small
//! cargo run --release -p coder --bin train -- --stage finetune --preset small
//!
//! `pretrain` learns Dart from the public corpus (Flutter SDK, pub cache);
//! `finetune` continues from the pretrained weights (`--init`, by default
//! the pretraining run's `best.safetensors`) on your own projects. Both
//! measure the loss on your held-out files ("my code loss"), which is what
//! completion quality in your editor depends on, and keep the weights with
//! the best such loss in `best.safetensors`.
//!
//! Progress is checkpointed into the run directory (default
//! `runs/coder-<preset>`, or `runs/coder-<preset>-mine` for fine-tuning)
//! every `--save-every` steps. Running the same command again resumes from
//! the last checkpoint with the saved settings (pass `--steps` to extend a
//! finished run). To stop cleanly at any time, create a file named `STOP`
//! in the run directory. `--minutes N` stops (and saves) after N minutes.
//!
//! `--bf16` computes matrix products on the BF16 tensor cores (FP32
//! weights, optimizer state and accumulation): about 1.4× faster per step.
//!
//! `--memory-layer L` replaces block L's MLP with a product-key memory
//! (`ferron_nn::ProductKeyMemory`): `--memory-keys K` (default 256) gives
//! K² slots, each token reads `--memory-topk` (32) of them through
//! `--memory-key-dim`-wide (128) query halves, in each of `--memory-heads`
//! (1) heads. The memory's keys and values
//! train without weight decay, at `--memory-lr-mult` (1) times the learning
//! rate. Such runs live in `runs/coder-<preset>-mem` (and `-mem-mine`), so
//! they never touch the plain model's runs; pass the flag again to resume
//! or fine-tune them. Evaluations report the share of slots read.
//!
//! A temperature guard pauses training whenever the GPU reaches
//! `--max-gpu-temp` (default 70 °C) or the CPU `--max-cpu-temp` (85 °C),
//! until both have cooled 5 °C below their limits.
//!
//! The run directory also gets `history.csv`, `loss.svg` and `samples.txt`
//! (completions of a fixed snippet at each evaluation).

use std::io::Write as _;
use std::time::Instant;

use coder::{
    CompleteOptions, Completer, DEFAULT_DATA_DIR, DataPaths, PRESETS, held_out_loss, preset,
};
use ferron_autograd::Var;
use ferron_cuda::Device;
use ferron_models::{Gpt2, MemoryConfig};
use ferron_nn::{Module, loss};
use ferron_optim::schedule::{CosineAnnealing, LrSchedule, Warmup};
use ferron_optim::{Adam, Optimizer, clip_grad_norm_tensor};
use ferron_plot::{History, LineChart, Theme};
use ferron_tensor::safetensors::SafeTensors;
use ferron_tensor::{Rng, Tensor};
use storyteller::{
    Args, Batcher, Progress, RunDir, ThermalGuard, exit_with, load_tokenizer, read_tokens,
};

/// Hyperparameters, saved with every checkpoint and restored on resume.
#[derive(Debug, Clone)]
struct Settings {
    /// `pretrain` or `finetune`.
    stage: String,
    preset: String,
    batch: usize,
    accum: usize,
    seq: usize,
    steps: usize,
    lr: f32,
    warmup: usize,
    weight_decay: f32,
    clip: f32,
    seed: u64,
    /// Learning-rate factor for the memory's keys and values.
    memory_lr_mult: f32,
}

impl Settings {
    fn from_args(args: &Args) -> Self {
        let stage = args.value("--stage").unwrap_or_else(|| "pretrain".into());
        let finetune = match stage.as_str() {
            "pretrain" => false,
            "finetune" => true,
            _ => exit_with("--stage must be pretrain or finetune"),
        };
        Self {
            stage,
            preset: args.value("--preset").unwrap_or_else(|| "small".into()),
            // 2 × 1024 tokens per pass fits a 8 GB GPU (4 × 1024 does not);
            // accumulating 16 passes gives 32k tokens per step.
            batch: args.parse("--batch", 2),
            accum: args.parse("--accum", 16),
            seq: args.parse("--seq", 1024),
            steps: args.parse("--steps", if finetune { 400 } else { 5_000 }),
            lr: args.parse("--lr", if finetune { 2e-4 } else { 1e-3 }),
            warmup: args.parse("--warmup", if finetune { 20 } else { 200 }),
            weight_decay: args.parse("--weight-decay", 0.1),
            clip: args.parse("--clip", 1.0),
            seed: args.parse("--seed", 1),
            memory_lr_mult: args.parse("--memory-lr-mult", 1.0),
        }
    }

    fn to_pairs(&self) -> Vec<(&'static str, String)> {
        vec![
            ("stage", self.stage.clone()),
            ("preset", self.preset.clone()),
            ("batch", self.batch.to_string()),
            ("accum", self.accum.to_string()),
            ("seq", self.seq.to_string()),
            ("steps", self.steps.to_string()),
            ("lr", self.lr.to_string()),
            ("warmup", self.warmup.to_string()),
            ("weight_decay", self.weight_decay.to_string()),
            ("clip", self.clip.to_string()),
            ("seed", self.seed.to_string()),
            ("memory_lr_mult", self.memory_lr_mult.to_string()),
        ]
    }

    fn from_pairs(pairs: &[(String, String)]) -> Self {
        let get = |k: &str| {
            pairs
                .iter()
                .find(|(key, _)| key == k)
                .map(|(_, v)| v.as_str())
                .unwrap_or_else(|| exit_with(&format!("checkpoint is missing setting {k:?}")))
        };
        let num = |k: &str| {
            get(k)
                .parse::<f64>()
                .unwrap_or_else(|_| exit_with(&format!("bad {k}")))
        };
        Self {
            stage: get("stage").to_string(),
            preset: get("preset").to_string(),
            batch: num("batch") as usize,
            accum: num("accum") as usize,
            seq: num("seq") as usize,
            steps: num("steps") as usize,
            lr: num("lr") as f32,
            warmup: num("warmup") as usize,
            weight_decay: num("weight_decay") as f32,
            clip: num("clip") as f32,
            seed: num("seed") as u64,
            // Checkpoints from before memory layers do not have it.
            memory_lr_mult: pairs
                .iter()
                .find(|(k, _)| k == "memory_lr_mult")
                .and_then(|(_, v)| v.parse().ok())
                .unwrap_or(1.0),
        }
    }

    fn tokens_per_step(&self) -> usize {
        self.batch * self.accum * self.seq
    }
}

fn main() {
    let args = Args::from_env();
    let paths = DataPaths::new(
        args.value("--data")
            .unwrap_or_else(|| DEFAULT_DATA_DIR.into()),
    );
    let mut settings = Settings::from_args(&args);
    let finetune = settings.stage == "finetune";
    let memory_layer: Option<usize> = args.value("--memory-layer").map(|v| {
        v.parse()
            .unwrap_or_else(|_| exit_with("--memory-layer takes a block number"))
    });
    let pretrain_dir = format!(
        "runs/coder-{}{}",
        settings.preset,
        if memory_layer.is_some() { "-mem" } else { "" }
    );
    let run = RunDir::new(args.value("--run").unwrap_or_else(|| {
        if finetune {
            format!("{pretrain_dir}-mine")
        } else {
            pretrain_dir.clone()
        }
    }));
    let best_path = run.dir.join("best.safetensors");
    let eval_every: usize = args.parse("--eval-every", 500);
    let save_every: usize = args.parse("--save-every", 500);
    let log_every: usize = args.parse("--log-every", 20);
    let minutes: f64 = args.parse("--minutes", f64::INFINITY);
    let mut thermal = ThermalGuard::new(
        args.parse("--max-gpu-temp", 70.0),
        args.parse("--max-cpu-temp", 85.0),
    );

    let tok = load_tokenizer(&paths.tokenizer)
        .unwrap_or_else(|e| exit_with(&format!("{e} (run the prepare binary first)")));
    let load = |p: &std::path::Path| {
        let (vocab, tokens) = read_tokens(p).unwrap_or_else(|e| exit_with(&e.to_string()));
        if vocab != tok.vocab_size() {
            exit_with(&format!(
                "{} was encoded with another tokenizer",
                p.display()
            ));
        }
        Batcher::new(tokens)
    };
    let corpus = if finetune {
        &paths.mine_txt
    } else {
        &paths.public_txt
    };
    let train = load(&DataPaths::bin(&corpus[0]));
    let valid = load(&DataPaths::bin(&corpus[1]));
    let mine_valid = load(&DataPaths::bin(&paths.mine_txt[1]));
    let completer = Completer::new(tok);

    // Model: resumed from the checkpoint, or freshly initialized.
    let resuming = run.has_checkpoint();
    let model = if resuming {
        run.load_model()
            .unwrap_or_else(|e| exit_with(&e.to_string()))
    } else if finetune {
        let init = args
            .value("--init")
            .unwrap_or_else(|| format!("{pretrain_dir}/best.safetensors"));
        let file = SafeTensors::read(&init).unwrap_or_else(|e| {
            exit_with(&format!("{init}: {e} (pretrain first, or pass --init)"))
        });
        let m = Gpt2::from_safetensors(&file).unwrap_or_else(|e| exit_with(&e.to_string()));
        println!("fine-tuning from {init}");
        m
    } else {
        let mut config = preset(&settings.preset, completer.tok.vocab_size())
            .unwrap_or_else(|| exit_with(&format!("unknown --preset; choose one of {PRESETS}")));
        config.memory = memory_config(&args, memory_layer, config.n_layer);
        Gpt2::new(config, &mut Rng::new(settings.seed))
    };
    // Resuming or fine-tuning takes the layout from the weights; it must be
    // the one the flags ask for.
    if resuming || finetune {
        let cfg = model.config();
        let has = cfg.memory;
        let ok = match memory_layer {
            None => has.is_none(),
            Some(_) if finetune => has.is_some(),
            Some(l) => has == memory_config(&args, Some(l), cfg.n_layer),
        };
        if !ok {
            exit_with(&format!(
                "the weights have memory {has:?}, which the --memory-* flags do not match"
            ));
        }
    }
    let device = if args.flag("--cpu") {
        None
    } else {
        Some(Device::new(0).unwrap_or_else(|e| {
            exit_with(&format!(
                "no CUDA GPU ({e}); pass --cpu to train on the CPU"
            ))
        }))
    };
    if let Some(d) = &device {
        if args.flag("--bf16") && !d.set_matmul_precision(ferron_cuda::MatmulPrecision::Bf16) {
            exit_with("--bf16: this GPU has no BF16 tensor cores");
        }
        model.to_device(d);
    }

    // AdamW: weight decay on matrices (incl. embeddings), not on biases or
    // layer-norm parameters. A memory's keys and values get their own
    // group without decay: every row would shrink each step, also the many
    // that no token read.
    let params = model.parameters();
    let (table, rest): (Vec<_>, Vec<_>) = model
        .named_parameters()
        .into_iter()
        .partition(|(n, _)| n.contains(".mem.keys") || n.ends_with(".mem.values"));
    let (decay, no_decay): (Vec<Var>, Vec<Var>) = rest
        .into_iter()
        .map(|(_, p)| p)
        .partition(|p| p.shape().len() >= 2);
    let make = |ps: Vec<Var>, wd: f32| Adam::new(ps, settings.lr).betas(0.9, 0.95).weight_decay(wd);
    let mut opt_decay = make(decay, settings.weight_decay);
    let mut opt_plain = make(no_decay, 0.0);
    let mut opt_memory =
        (!table.is_empty()).then(|| make(table.into_iter().map(|(_, p)| p).collect(), 0.0));

    let mut progress = Progress {
        best_val: f32::INFINITY,
        ..Default::default()
    };
    if resuming {
        let mut groups: Vec<(&str, &mut Adam)> =
            vec![("decay", &mut opt_decay), ("plain", &mut opt_plain)];
        if let Some(o) = opt_memory.as_mut() {
            groups.push(("memory", o));
        }
        let (saved, p) = run.load_training_state(&mut groups).unwrap_or_else(|e| {
            exit_with(&format!("cannot resume from {}: {e}", run.dir.display()))
        });
        let steps_override = args.value("--steps").map(|_| settings.steps);
        settings = Settings::from_pairs(&saved);
        if let Some(s) = steps_override {
            settings.steps = s;
        }
        progress = p;
        // Learning rates are set from the schedule every step.
        opt_decay.set_lr(settings.lr);
        opt_plain.set_lr(settings.lr);
        if let Some(o) = opt_memory.as_mut() {
            o.set_lr(settings.lr * settings.memory_lr_mult);
        }
    }
    let history_path = run.dir.join("history.csv");
    let mut history = std::fs::read_to_string(&history_path)
        .ok()
        .and_then(|t| History::from_csv(&t).ok())
        .unwrap_or_default();

    let cfg = model.config();
    println!(
        "{} {} of the coder: {:.1}M parameters ({} layers, width {}, {} heads), vocab {}, context {}",
        if resuming { "resuming" } else { "new" },
        settings.stage,
        model.num_parameters() as f64 / 1e6,
        cfg.n_layer,
        cfg.n_embd,
        cfg.n_head,
        cfg.vocab_size,
        cfg.n_positions,
    );
    if let (Some(m), Some(mc)) = (model.memory(), cfg.memory) {
        println!(
            "memory in block {}: {} slots ({:.1}M parameters), {} heads reading {} per token, \
             learning rate ×{}",
            mc.layer,
            m.slots(),
            m.parameters()
                .iter()
                .map(|p| p.value().numel())
                .sum::<usize>() as f64
                / 1e6,
            m.heads(),
            m.top_k(),
            settings.memory_lr_mult
        );
    }
    println!(
        "data: {:.1}M training tokens, {:.2}M validation; {} tokens/step ({}×{} ×{} accumulated); \
         {} steps = {:.2} epochs",
        train.len() as f64 / 1e6,
        valid.len() as f64 / 1e6,
        settings.tokens_per_step(),
        settings.batch,
        settings.seq,
        settings.accum,
        settings.steps,
        (settings.steps * settings.tokens_per_step()) as f64 / train.len() as f64
    );
    println!(
        "on {}; run directory {}{}",
        device
            .as_ref()
            .map_or("the CPU".to_string(), |d| d.name().to_string()),
        run.dir.display(),
        if resuming {
            format!(", from step {}", progress.step)
        } else {
            String::new()
        }
    );
    if let Some(d) = &device {
        println!("matrix products: {:?}", d.matmul_precision());
    }
    println!("temperature guard: {}", thermal.describe());
    std::fs::create_dir_all(&run.dir).expect("create run directory");

    let schedule = Warmup::new(
        settings.warmup,
        CosineAnnealing::new(
            settings.lr,
            settings.lr * 0.1,
            settings.steps.saturating_sub(settings.warmup).max(1),
        ),
    );
    let val_batches = valid.fixed_batches(16, settings.batch, settings.seq);
    let mine_batches = mine_valid.fixed_batches(16, settings.batch, settings.seq);
    let stop_file = run.dir.join("STOP");
    let session = Instant::now();
    let seconds_before = progress.seconds;
    let mut window = (Instant::now(), progress.step, None::<Tensor>);

    let save = |progress: &Progress, groups: &[(&str, &Adam)], history: &History| {
        run.save(&model, &settings.to_pairs(), groups, progress)
            .unwrap_or_else(|e| exit_with(&format!("saving checkpoint: {e}")));
        history.save_csv(&history_path).expect("write history");
        if history.get("train loss").is_some() {
            loss_chart(history)
                .save_svg(run.dir.join("loss.svg"), Theme::Light)
                .expect("write chart");
        }
    };

    // Training mode: a memory's query norm uses batch statistics (and
    // updates its running ones). Evaluation switches to the running ones.
    model.train();
    while progress.step < settings.steps {
        let step = progress.step;
        let lr = schedule.lr(step);
        opt_decay.set_lr(lr);
        opt_plain.set_lr(lr);
        if let Some(o) = opt_memory.as_mut() {
            o.set_lr(lr * settings.memory_lr_mult);
        }

        // A fresh generator per step: resuming replays the same batches.
        let mut rng =
            Rng::new(settings.seed ^ (step as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut step_loss: Option<Tensor> = None;
        for _ in 0..settings.accum {
            let (x, y) = train.sample(settings.batch, settings.seq, &mut rng);
            let logits = model
                .logits(&x, settings.batch)
                .reshape(&[settings.batch * settings.seq, cfg.vocab_size]);
            let l = loss::cross_entropy(&logits, &y).mul_scalar(1.0 / settings.accum as f32);
            l.backward();
            let v = l.value().clone();
            step_loss = Some(match step_loss {
                Some(s) => s.add(&v),
                None => v,
            });
        }
        let _norm = clip_grad_norm_tensor(&params, settings.clip);
        opt_decay.step();
        opt_plain.step();
        opt_decay.zero_grad();
        opt_plain.zero_grad();
        if let Some(o) = opt_memory.as_mut() {
            o.step();
            o.zero_grad();
        }
        progress.step += 1;
        progress.tokens += settings.tokens_per_step() as u64;
        // Losses stay on the GPU and are summed there; reading one every
        // step would make the CPU wait for the GPU each time.
        let step_loss = step_loss.expect("accum ≥ 1");
        window.2 = Some(match window.2.take() {
            Some(s) => s.add(&step_loss),
            None => step_loss,
        });

        let done = progress.step;
        if done.is_multiple_of(log_every) || done == settings.steps {
            let steps_in_window = done - window.1;
            let train_loss =
                window.2.take().map_or(f32::NAN, |s| s.item()) / steps_in_window as f32;
            let secs = window.0.elapsed().as_secs_f64();
            let tok_per_s = (steps_in_window * settings.tokens_per_step()) as f64 / secs;
            progress.seconds = seconds_before + session.elapsed().as_secs_f64();
            let eta = (settings.steps - done) as f64 * secs / steps_in_window as f64;
            println!(
                "step {done:>6}/{}  loss {train_loss:.4}  lr {lr:.2e}  {:.0} tok/s  \
                 {:.2}B tokens  elapsed {}  eta {}",
                settings.steps,
                tok_per_s,
                progress.tokens as f64 / 1e9,
                hms(progress.seconds),
                hms(eta),
            );
            history.log("train loss", done, train_loss);
            history.log("tokens/s", done, tok_per_s);
            history.log("learning rate", done, lr);
            window = (Instant::now(), done, None);
        }

        if done.is_multiple_of(eval_every) || done == settings.steps {
            let t = Instant::now();
            model.eval();
            if let Some(m) = model.memory() {
                m.reset_slot_hits();
            }
            let val = held_out_loss(&model, &val_batches, settings.batch, settings.seq);
            if let Some(m) = model.memory() {
                println!(
                    "  memory: {:.1}% of slots read on the validation batches",
                    100.0 * m.usage()
                );
            }
            let mine = if finetune {
                val
            } else {
                held_out_loss(&model, &mine_batches, settings.batch, settings.seq)
            };
            history.log("validation loss", done, val);
            if !finetune {
                history.log("my code loss", done, mine);
            }
            let improved = mine < progress.best_val;
            progress.best_val = progress.best_val.min(mine);
            if improved {
                model
                    .save_safetensors(&best_path)
                    .unwrap_or_else(|e| exit_with(&format!("saving best weights: {e}")));
            }
            let sample = sample(&model, &completer);
            println!(
                "  validation loss {val:.4}; my code loss {mine:.4}{}  (perplexity {:.2})",
                if improved { " (best, saved)" } else { "" },
                mine.exp()
            );
            println!("  sample: {}", sample.replace('\n', "\n          "));
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(run.dir.join("samples.txt"))
                .expect("open samples.txt");
            writeln!(f, "=== step {done}, my code loss {mine:.4} ===\n{sample}\n")
                .expect("write sample");
            model.train();
            // Evaluation time is not training time.
            window.0 += t.elapsed();
        }

        // Pauses count toward elapsed time and the ETA, so both stay honest.
        thermal.cool_down();

        let stop_requested = stop_file.exists();
        let out_of_time = session.elapsed().as_secs_f64() > minutes * 60.0;
        if done.is_multiple_of(save_every)
            || done == settings.steps
            || stop_requested
            || out_of_time
        {
            progress.seconds = seconds_before + session.elapsed().as_secs_f64();
            let t = Instant::now();
            let mut groups = vec![("decay", &opt_decay), ("plain", &opt_plain)];
            if let Some(o) = &opt_memory {
                groups.push(("memory", o));
            }
            save(&progress, &groups, &history);
            println!(
                "  checkpoint saved at step {done} ({:.1}s)",
                t.elapsed().as_secs_f64()
            );
            window.0 += t.elapsed();
        }
        if stop_requested || out_of_time {
            if stop_requested {
                let _ = std::fs::remove_file(&stop_file);
            }
            println!(
                "stopped at step {done} ({}); run the same command again to resume",
                if stop_requested {
                    "STOP file"
                } else {
                    "--minutes reached"
                }
            );
            return;
        }
    }
    println!(
        "finished {} steps in {}; best my code loss {:.4} (weights in {}); paused {} to cool down",
        settings.steps,
        hms(progress.seconds),
        progress.best_val,
        best_path.display(),
        hms(thermal.paused.as_secs_f64())
    );
}

/// The memory layout the `--memory-*` flags ask for, if `--memory-layer`
/// was given.
fn memory_config(args: &Args, layer: Option<usize>, n_layer: usize) -> Option<MemoryConfig> {
    let layer = layer?;
    let m = MemoryConfig {
        layer,
        keys: args.parse("--memory-keys", 256),
        key_dim: args.parse("--memory-key-dim", 128),
        top_k: args.parse("--memory-topk", 32),
        heads: args.parse("--memory-heads", 1),
    };
    if layer >= n_layer {
        exit_with(&format!(
            "--memory-layer {layer}: the model has blocks 0..{n_layer}"
        ));
    }
    if m.key_dim == 0 || m.heads == 0 || !(1..=m.keys).contains(&m.top_k) {
        exit_with(
            "--memory-topk must be between 1 and --memory-keys, --memory-key-dim and --memory-heads above 0",
        );
    }
    Some(m)
}

/// A fixed Flutter snippet and the model's (greedy) continuation of it.
fn sample(model: &Gpt2, completer: &Completer) -> String {
    const SNIPPET: &str = "import 'package:flutter/material.dart';\n\n\
class CounterPage extends StatefulWidget {\n  const CounterPage({super.key});\n\n  @override\n  \
State<CounterPage> createState() => _CounterPageState();\n}\n\n\
class _CounterPageState extends State<CounterPage> {\n  int _count = 0;\n\n  \
void _increment() {\n    setSt";
    let c = completer.complete(
        model,
        "example/lib/counter.dart",
        SNIPPET,
        CompleteOptions {
            max_tokens: 80,
            max_lines: 6,
        },
    );
    format!("…    setSt⟨{}⟩", c.text)
}

/// Training and validation loss, for the metrics logged so far.
fn loss_chart(history: &History) -> LineChart {
    let metrics: Vec<&str> = ["train loss", "validation loss", "my code loss"]
        .into_iter()
        .filter(|m| history.get(m).is_some())
        .collect();
    history
        .chart("Coder training", &metrics)
        .x_label("step")
        .y_label("cross-entropy (nats/token)")
}

fn hms(secs: f64) -> String {
    if !secs.is_finite() {
        return "?".into();
    }
    let s = secs as u64;
    format!("{}h{:02}m{:02}s", s / 3600, s / 60 % 60, s % 60)
}
