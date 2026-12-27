//! GPT-2 architecture tests on a tiny random model (always run).

use ferron_autograd::no_grad;
use ferron_models::{Gpt2, Gpt2Config, MemoryConfig, Sampling};
use ferron_nn::Module;
use ferron_tensor::safetensors::{Dtype, SafeTensors, bf16_to_f32, f32_to_bf16};
use ferron_tensor::{Rng, Tensor};

fn tiny() -> Gpt2 {
    tiny_with(None)
}

/// `tiny` with a 64-slot, two-head memory in place of the second block's
/// MLP.
fn tiny_memory() -> Gpt2 {
    tiny_with(Some(MemoryConfig {
        layer: 1,
        keys: 8,
        key_dim: 16,
        top_k: 4,
        heads: 2,
    }))
}

fn tiny_with(memory: Option<MemoryConfig>) -> Gpt2 {
    let config = Gpt2Config {
        vocab_size: 97,
        n_positions: 16,
        n_embd: 128,
        n_layer: 2,
        n_head: 2,
        memory,
    };
    // Large-ish weights so the layers actually mix information.
    let model = Gpt2::new(config, &mut Rng::new(1));
    for (_, p) in model.named_parameters() {
        let t = p.value().clone();
        p.set_value(&t + &Tensor::randn(t.shape(), 0.0, 0.1, &mut Rng::new(t.numel() as u64)));
    }
    model
}

fn assert_close(a: &Tensor, b: &Tensor, tol: f32) {
    assert_eq!(a.shape(), b.shape());
    for (x, y) in a.data().iter().zip(b.data()) {
        assert!((x - y).abs() <= tol * (1.0 + y.abs()), "{x} vs {y}");
    }
}

#[test]
fn shapes_and_parameter_count() {
    let model = tiny();
    let logits = model.logits(&[1, 2, 3, 4, 5, 6], 2);
    assert_eq!(logits.shape(), [2, 3, 97]);
    // 2 embeddings + per layer (2 LN + 4 linear) × 2 tensors + final LN.
    assert_eq!(model.named_parameters().len(), 2 + 2 * 12 + 2);
    let d = 128;
    let per_layer =
        4 * d + (d * 3 * d + 3 * d) + (d * d + d) + (d * 4 * d + 4 * d) + (4 * d * d + d);
    assert_eq!(
        model.num_parameters(),
        97 * d + 16 * d + 2 * per_layer + 2 * d
    );
}

#[test]
fn attention_is_causal() {
    let model = tiny();
    let a = model.logits(&[5, 6, 7, 8], 1).value().clone();
    let b = model.logits(&[5, 6, 7, 90], 1).value().clone();
    // Changing the last token leaves earlier positions untouched...
    for i in 0..3 * 97 {
        assert_eq!(a.data()[i], b.data()[i]);
    }
    // ...and does change the last one.
    assert_ne!(a.data()[3 * 97..], b.data()[3 * 97..]);
}

#[test]
fn batch_rows_are_independent() {
    let model = tiny();
    let both = model.logits(&[1, 2, 3, 40, 50, 60], 2).value().clone();
    let first = model.logits(&[1, 2, 3], 1).value().clone();
    let second = model.logits(&[40, 50, 60], 1).value().clone();
    assert_close(&both, &Tensor::concat(&[&first, &second], 0), 1e-5);
}

#[test]
fn memory_replaces_one_mlp() {
    let model = tiny_memory();
    let names: Vec<String> = model
        .named_parameters()
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert!(names.iter().any(|n| n == "h.0.mlp.c_fc.weight"));
    assert!(!names.iter().any(|n| n.starts_with("h.1.mlp")));
    for n in [
        "query.weight",
        "bn_q.weight",
        "bn_q.bias",
        "keys1",
        "keys2",
        "values",
    ] {
        assert!(names.contains(&format!("h.1.mem.{n}")), "{n}");
    }
    let buffers: Vec<String> = model.named_buffers().into_iter().map(|(n, _)| n).collect();
    assert_eq!(
        buffers,
        ["h.1.mem.bn_q.running_mean", "h.1.mem.bn_q.running_var"]
    );
    assert!(tiny().named_buffers().is_empty());
    let d = 128;
    let mlp = (d * 4 * d + 4 * d) + (4 * d * d + d);
    // Query [d, 2 heads · 2 · 16] and its norm, sub-keys 2 × [2, 8, 16],
    // values [64, d].
    let memory = d * 64 + 2 * 64 + 2 * 2 * 8 * 16 + 64 * d;
    assert_eq!(
        model.num_parameters(),
        tiny().num_parameters() - mlp + memory
    );

    let m = model.memory().expect("has a memory");
    assert_eq!((m.slots(), m.top_k(), m.heads()), (64, 4, 2));
    assert!(tiny().memory().is_none());
    m.reset_slot_hits();
    let logits = model.logits(&[1, 2, 3, 4, 5, 6], 2);
    assert_eq!(logits.shape(), [2, 3, 97]);
    assert_eq!(m.slot_hits().iter().sum::<u32>(), 6 * 2 * 4);
}

#[test]
fn memory_models_save_reload_and_cache() {
    let model = tiny_memory();
    // A few training-mode passes move the running statistics away from
    // their initial values, so saving them is actually tested.
    model.train();
    for i in 0..3 {
        no_grad(|| model.logits(&[i, 9, 2, 7, 1, 30, 5, 8], 2));
    }
    model.eval();
    let stats = model.memory().unwrap().query_norm.running_mean();
    assert!(stats.data().iter().any(|&v| v != 0.0));
    let path = std::env::temp_dir().join(format!("ferron_pkm_{}.safetensors", std::process::id()));
    model.save_safetensors(&path).unwrap();
    let file = SafeTensors::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    // top_k (4, not the default) comes back from the metadata.
    assert_eq!(Gpt2Config::from_safetensors(&file).unwrap(), model.config());
    let reloaded = Gpt2::from_safetensors(&file).unwrap();
    for ((n1, a), (n2, b)) in reloaded.named_state().iter().zip(model.named_state()) {
        assert_eq!(n1, &n2);
        assert_eq!(*a.value(), *b.value(), "{n1}");
    }
    let ids = [4, 8, 15, 16, 23, 42];
    assert_eq!(
        *reloaded.logits(&ids, 1).value(),
        *model.logits(&ids, 1).value()
    );

    // Incremental decoding gives the same hidden states (in evaluation
    // mode: a single token has no batch statistics).
    let full = no_grad(|| model.hidden_states(&ids, 1).value().clone());
    let mut cache = model.new_cache();
    let a = no_grad(|| {
        model
            .hidden_states_cached(&ids[..4], 1, &mut cache)
            .value()
            .clone()
    });
    let b = no_grad(|| {
        model
            .hidden_states_cached(&ids[4..], 1, &mut cache)
            .value()
            .clone()
    });
    assert_close(&Tensor::concat(&[&a, &b], 1), &full, 1e-5);
}

#[test]
fn save_and_reload_through_safetensors() {
    let model = tiny();
    let path = std::env::temp_dir().join(format!("ferron_gpt2_{}.safetensors", std::process::id()));
    model.save_safetensors(&path).unwrap();
    let file = SafeTensors::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let config = Gpt2Config::from_safetensors(&file).unwrap();
    assert_eq!(config, model.config());
    let reloaded = Gpt2::from_safetensors(&file).unwrap();
    for ((n1, p1), (n2, p2)) in reloaded
        .named_parameters()
        .iter()
        .zip(model.named_parameters())
    {
        assert_eq!(n1, &n2);
        assert_eq!(*p1.value(), *p2.value(), "{n1}");
    }
    let ids = [4, 8, 15, 16, 23, 42];
    assert_eq!(
        *reloaded.logits(&ids, 1).value(),
        *model.logits(&ids, 1).value()
    );
}

#[test]
fn bf16_checkpoints_load_with_only_rounding_error() {
    let model = tiny();
    let path = std::env::temp_dir().join(format!("ferron_bf16_{}.safetensors", std::process::id()));
    model.save_safetensors_as(&path, Dtype::BF16).unwrap();
    let file = SafeTensors::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(file.infos().iter().all(|i| i.dtype == Dtype::BF16));
    let reloaded = Gpt2::from_safetensors(&file).unwrap();
    // The rounding is the only difference: each parameter is the nearest
    // BF16 value, within a relative 2^-8.
    for ((name, r), (_, p)) in reloaded
        .named_parameters()
        .iter()
        .zip(model.named_parameters())
    {
        for (&r, &p) in r.value().data().iter().zip(p.value().data()) {
            assert_eq!(r, bf16_to_f32(f32_to_bf16(p)), "{name}");
            assert!((r - p).abs() <= p.abs() * 2f32.powi(-8), "{name}");
        }
    }
    let ids = [4, 8, 15, 16, 23, 42];
    let (a, b) = (reloaded.logits(&ids, 1), model.logits(&ids, 1));
    let (a, b) = (a.value(), b.value());
    let rms = |v: &mut dyn Iterator<Item = f32>| v.map(|x| x * x).sum::<f32>().sqrt();
    let diff = rms(&mut a.data().iter().zip(b.data()).map(|(x, y)| x - y));
    let relative = diff / rms(&mut b.data().iter().copied());
    println!("relative logit error {relative}");
    assert!(relative > 0.0 && relative < 0.02, "{relative}");
}

#[test]
fn fake_quantization_rounds_matrices_per_output_channel() {
    check_fake_quantization(tiny);
    check_fake_quantization(tiny_memory);
}

fn check_fake_quantization(make: fn() -> Gpt2) {
    let (model, original) = (make(), make());
    let bytes = model.fake_quantize(8);
    let mut expected_bytes = 0;
    for ((name, q), (_, p)) in model
        .named_parameters()
        .iter()
        .zip(original.named_parameters())
    {
        let (q, p) = (q.value(), p.value());
        if p.shape().len() < 2 {
            assert_eq!(*q, *p, "{name}");
            expected_bytes += 4 * p.numel();
            continue;
        }
        assert_ne!(*q, *p, "{name}");
        // [heads, keys, key_dim] sub-keys are rows of key_dim values.
        let cols = p.shape()[p.shape().len() - 1];
        let rows = p.numel() / cols;
        // Lookup tables: one channel per entry.
        let by_row = name.starts_with("wte")
            || name.starts_with("wpe")
            || name.contains(".mem.keys")
            || name.ends_with(".mem.values");
        let channels = if by_row { rows } else { cols };
        expected_bytes += p.numel() + 4 * channels;
        for ch in 0..channels {
            let index = |i: usize| if by_row { ch * cols + i } else { i * cols + ch };
            let n = p.numel() / channels;
            let max = (0..n).fold(0.0f32, |m, i| m.max(p.data()[index(i)].abs()));
            for i in (0..n).map(index) {
                let err = (q.data()[i] - p.data()[i]).abs();
                assert!(err <= max / 127.0 * 0.5001, "{name}[{i}]: off by {err}");
            }
        }
    }
    assert_eq!(bytes, expected_bytes);
}

#[test]
fn rejects_mismatched_checkpoints() {
    let model = tiny();
    let named = model.named_parameters();
    let values: Vec<Tensor> = named.iter().map(|(_, v)| v.value().clone()).collect();
    let mut entries: Vec<(&str, &Tensor)> = named
        .iter()
        .zip(&values)
        .map(|((n, _), t)| (n.as_str(), t))
        .collect();
    let extra = Tensor::zeros(&[3]);

    let mut missing = entries.clone();
    missing.retain(|(n, _)| *n != "h.1.mlp.c_fc.bias");
    let err = Gpt2::from_safetensors(
        &SafeTensors::from_bytes(ferron_tensor::safetensors::encode(&missing, &[]).unwrap())
            .unwrap(),
    );
    assert!(err.is_err());

    entries.push(("h.0.attn.surprise", &extra));
    let err = Gpt2::from_safetensors(
        &SafeTensors::from_bytes(ferron_tensor::safetensors::encode(&entries, &[]).unwrap())
            .unwrap(),
    );
    assert!(err.err().unwrap().to_string().contains("unexpected tensor"));

    // The causal-mask buffer that Hugging Face checkpoints carry is ignored.
    entries.pop();
    entries.push(("h.0.attn.bias", &extra));
    assert!(
        Gpt2::from_safetensors(
            &SafeTensors::from_bytes(ferron_tensor::safetensors::encode(&entries, &[]).unwrap(),)
                .unwrap()
        )
        .is_ok()
    );
}

#[test]
fn gradients_flow_and_training_reduces_loss() {
    check_training(tiny());
    check_training(tiny_memory());
}

fn check_training(model: Gpt2) {
    use ferron_nn::loss;
    model.train();
    let ids = [3, 1, 4, 1, 5, 9, 2, 6];
    let step = |lr: f32| {
        model.zero_grad();
        let logits = model.logits(&ids[..7], 1).reshape(&[7, 97]);
        let l = loss::cross_entropy(&logits, &ids[1..]);
        l.backward();
        for p in model.parameters() {
            let g = p.grad().expect("every parameter gets a gradient");
            let v = p.value().clone();
            p.set_value(&v - &g.mul_scalar(lr));
        }
        l.item()
    };
    let first = step(0.05);
    let mut last = first;
    for _ in 0..10 {
        last = step(0.05);
    }
    assert!(last < first * 0.7, "loss {first} -> {last}");
}

#[test]
fn generation_is_deterministic_and_bounded() {
    let model = tiny();
    let greedy = model.generate(&[1, 2], 5, Sampling::Greedy, &mut Rng::new(0));
    assert_eq!(greedy.len(), 5);
    // Greedy equals the argmax of a full forward pass at every step.
    let mut tokens = vec![1, 2];
    for &g in &greedy {
        let logits = no_grad(|| model.logits(&tokens, 1).value().clone());
        let last = &logits.data()[(tokens.len() - 1) * 97..];
        let argmax = (0..97)
            .max_by(|&a, &b| last[a].total_cmp(&last[b]))
            .unwrap();
        assert_eq!(g, argmax);
        tokens.push(g);
    }
    let sample = |seed| {
        model.generate(
            &[1],
            6,
            Sampling::TopK {
                k: 5,
                temperature: 1.0,
            },
            &mut Rng::new(seed),
        )
    };
    assert_eq!(sample(7), sample(7));
    assert!(sample(7).iter().all(|&t| t < 97));
    // Context limit: the model never sees more than n_positions (16)
    // tokens, so after a 14-token prompt it can predict 3 more.
    let limited = model.generate(&[1; 14], 10, Sampling::Greedy, &mut Rng::new(0));
    assert_eq!(limited.len(), 3);
    assert!(
        model
            .generate(&[1; 17], 10, Sampling::Greedy, &mut Rng::new(0))
            .is_empty()
    );
}

#[test]
fn kv_cache_matches_full_forward() {
    let model = tiny();
    let ids = [7, 3, 9, 27, 81, 2, 60, 5, 11, 44];
    let batch2: Vec<usize> = ids.iter().chain(ids.iter().rev()).copied().collect();
    let full = no_grad(|| model.hidden_states(&batch2, 2).value().clone());
    // Feed the two rows in chunks of 4, 1, 3 and 2 positions.
    let mut cache = model.new_cache();
    let mut pieces = Vec::new();
    let mut at = 0;
    for chunk in [4, 1, 3, 2] {
        let rows: Vec<usize> = [&batch2[..10], &batch2[10..]]
            .iter()
            .flat_map(|r| r[at..at + chunk].iter().copied())
            .collect();
        let h = no_grad(|| {
            model
                .hidden_states_cached(&rows, 2, &mut cache)
                .value()
                .clone()
        });
        pieces.push(h);
        at += chunk;
        assert_eq!(cache.len(), at);
    }
    let refs: Vec<&Tensor> = pieces.iter().collect();
    assert_close(&Tensor::concat(&refs, 1), &full, 1e-5);
}
