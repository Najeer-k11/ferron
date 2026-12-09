//! Trains the storyteller GPT from scratch on the GPU.
//!
//! cargo run --release -p storyteller --bin train -- --preset base --steps 20000
//!
//! Progress is checkpointed into the run directory (default `runs/base`,
//! named after the preset) every `--save-every` steps. Running the same
//! command again resumes from the last checkpoint with the saved settings
//! (pass `--steps` to extend a finished run). To stop cleanly at any time,
//! create a file named `STOP` in the run directory: training saves and
//! exits at the next step. `--minutes N` stops (and saves) after N minutes.
//!
//! A temperature guard pauses training whenever the GPU reaches
//! `--max-gpu-temp` (default 70 °C) or the CPU `--max-cpu-temp` (85 °C),
//! until both have cooled 5 °C below their limits.
//!
//! The run directory also gets `history.csv`, `loss.svg` (training and
//! validation loss) and `samples.txt` (a story generated at each
//! evaluation, to watch the model learn).

use std::fmt::Write as _;
use std::io::Write as _;
use std::time::Instant;

use ferron_autograd::{Var, no_grad};
use ferron_cuda::Device;
use ferron_models::{Gpt2, Sampling};
use ferron_nn::{Module, loss};
use ferron_optim::schedule::{CosineAnnealing, LrSchedule, Warmup};
use ferron_optim::{Adam, Optimizer, clip_grad_norm_tensor};
use ferron_plot::{History, LineChart, Theme};
use ferron_tensor::{Rng, Tensor};
use ferron_text::BpeTokenizer;
use storyteller::{
    Args, Batcher, DEFAULT_DATA_DIR, DataPaths, PRESETS, Progress, Request, RunDir, ThermalGuard,
    encode_prompt, eot_id, exit_with, load_tokenizer, preset, read_tokens,
};

/// Hyperparameters, saved with every checkpoint and restored on resume.
#[derive(Debug, Clone)]
struct Settings {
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
}

impl Settings {
    fn from_args(args: &Args) -> Self {
        Self {
            preset: args.value("--preset").unwrap_or_else(|| "base".into()),
            batch: args.parse("--batch", 4),
            accum: args.parse("--accum", 8),
            seq: args.parse("--seq", 512),
            steps: args.parse("--steps", 20_000),
            lr: args.parse("--lr", 1e-3),
            warmup: args.parse("--warmup", 500),
            weight_decay: args.parse("--weight-decay", 0.1),
            clip: args.parse("--clip", 1.0),
            seed: args.parse("--seed", 1),
        }
    }

    fn to_pairs(&self) -> Vec<(&'static str, String)> {
        vec![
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
    let run = RunDir::new(
        args.value("--run")
            .unwrap_or_else(|| format!("runs/{}", settings.preset)),
    );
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
    let train = load(&paths.train_bin);
    let valid = load(&paths.valid_bin);

    // Model: resumed from the checkpoint, or freshly initialized.
    let resuming = run.has_checkpoint();
    let model = if resuming {
        run.load_model()
            .unwrap_or_else(|e| exit_with(&e.to_string()))
    } else {
        let config = preset(&settings.preset, tok.vocab_size())
            .unwrap_or_else(|| exit_with(&format!("unknown --preset; choose one of {PRESETS}")));
        Gpt2::new(config, &mut Rng::new(settings.seed))
    };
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
        model.to_device(d);
    }

    // AdamW: weight decay on matrices (incl. embeddings), not on biases or
    // layer-norm parameters.
    let params = model.parameters();
    let (decay, no_decay): (Vec<Var>, Vec<Var>) =
        params.iter().cloned().partition(|p| p.shape().len() >= 2);
    let make = |ps: Vec<Var>, wd: f32| Adam::new(ps, settings.lr).betas(0.9, 0.95).weight_decay(wd);
    let mut opt_decay = make(decay, settings.weight_decay);
    let mut opt_plain = make(no_decay, 0.0);

    let mut progress = Progress {
        best_val: f32::INFINITY,
        ..Default::default()
    };
    if resuming {
        let (saved, p) = run
            .load_training_state(&mut [("decay", &mut opt_decay), ("plain", &mut opt_plain)])
            .unwrap_or_else(|e| {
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
    }
    let history_path = run.dir.join("history.csv");
    let mut history = std::fs::read_to_string(&history_path)
        .ok()
        .and_then(|t| History::from_csv(&t).ok())
        .unwrap_or_default();

    let cfg = model.config();
    println!(
        "{} storyteller: {:.1}M parameters ({} layers, width {}, {} heads), vocab {}, context {}",
        if resuming { "resuming" } else { "new" },
        model.num_parameters() as f64 / 1e6,
        cfg.n_layer,
        cfg.n_embd,
        cfg.n_head,
        cfg.vocab_size,
        cfg.n_positions,
    );
    println!(
        "data: {:.0}M training tokens, {:.1}M validation; {} tokens/step ({}×{} ×{} accumulated); \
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
    let stop_file = run.dir.join("STOP");
    let session = Instant::now();
    let seconds_before = progress.seconds;
    let mut window = (Instant::now(), progress.step, None::<Tensor>);

    let save = |progress: &Progress, opt_decay: &Adam, opt_plain: &Adam, history: &History| {
        run.save(
            &model,
            &settings.to_pairs(),
            &[("decay", opt_decay), ("plain", opt_plain)],
            progress,
        )
        .unwrap_or_else(|e| exit_with(&format!("saving checkpoint: {e}")));
        history.save_csv(&history_path).expect("write history");
        if history.get("train loss").is_some() {
            loss_chart(history)
                .save_svg(run.dir.join("loss.svg"), Theme::Light)
                .expect("write chart");
        }
    };

    while progress.step < settings.steps {
        let step = progress.step;
        let lr = schedule.lr(step);
        opt_decay.set_lr(lr);
        opt_plain.set_lr(lr);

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
            let val = evaluate(&model, &val_batches, settings.batch, settings.seq);
            history.log("validation loss", done, val);
            let improved = val < progress.best_val;
            progress.best_val = progress.best_val.min(val);
            let story = sample(&model, &tok, done as u64);
            println!(
                "  validation loss {val:.4}{}  (perplexity {:.1})",
                if improved { " (best)" } else { "" },
                val.exp()
            );
            println!("  sample: {}", story.replace('\n', "\n          "));
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(run.dir.join("samples.txt"))
                .expect("open samples.txt");
            writeln!(
                f,
                "=== step {done}, validation loss {val:.4} ===\n{story}\n"
            )
            .expect("write sample");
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
            save(&progress, &opt_decay, &opt_plain, &history);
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
        "finished {} steps in {}; best validation loss {:.4}; paused {} to cool down",
        settings.steps,
        hms(progress.seconds),
        progress.best_val,
        hms(thermal.paused.as_secs_f64())
    );
}

/// Mean cross-entropy over fixed validation batches, without gradients.
fn evaluate(model: &Gpt2, batches: &[(Vec<usize>, Vec<usize>)], batch: usize, seq: usize) -> f32 {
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

/// A story for a fixed request, to watch the model improve.
fn sample(model: &Gpt2, tok: &BpeTokenizer, seed: u64) -> String {
    let request = Request {
        words: Some("dog, ball, happy".into()),
        features: Some("Dialogue".into()),
        ..Default::default()
    };
    let prompt = request.prompt();
    let ids = encode_prompt(tok, &prompt);
    let eot = eot_id(tok) as usize;
    let mut out = Vec::new();
    model.generate_with(
        &ids,
        300,
        Sampling::TopK {
            k: 40,
            temperature: 0.8,
        },
        &mut Rng::new(seed),
        |t| {
            if t == eot {
                return false;
            }
            out.push(t as u32);
            true
        },
    );
    let mut text = prompt.replace('\n', " | ");
    let _ = write!(text, "{}", tok.decode(&out));
    text
}

/// Training and validation loss, for the metrics logged so far.
fn loss_chart(history: &History) -> LineChart {
    let metrics: Vec<&str> = ["train loss", "validation loss"]
        .into_iter()
        .filter(|m| history.get(m).is_some())
        .collect();
    history
        .chart("Storyteller training", &metrics)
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
