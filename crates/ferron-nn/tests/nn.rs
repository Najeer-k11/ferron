use ferron_autograd::{Var, gradcheck};
use ferron_nn::{Linear, Module, ReLU, Sequential, Tanh, loss, metrics};
use ferron_tensor::{Rng, Tensor};

#[test]
fn linear_maps_shapes_and_exposes_parameters() {
    let mut rng = Rng::new(1);
    let layer = Linear::new(4, 3, &mut rng);
    let y = layer.forward(&Var::constant(Tensor::ones(&[5, 4])));
    assert_eq!(y.shape(), vec![5, 3]);
    assert_eq!(layer.parameters().len(), 2);
    assert_eq!(Linear::without_bias(4, 3, &mut rng).parameters().len(), 1);

    // works on batched (3-d) inputs too
    let y = layer.forward(&Var::constant(Tensor::ones(&[2, 5, 4])));
    assert_eq!(y.shape(), vec![2, 5, 3]);
}

#[test]
fn sequential_collects_every_parameter() {
    let mut rng = Rng::new(2);
    let model = Sequential::new()
        .add(Linear::new(2, 8, &mut rng))
        .add(Tanh)
        .add(Linear::new(8, 1, &mut rng));
    assert_eq!(model.len(), 3);
    assert_eq!(model.parameters().len(), 4);
    assert_eq!(model.num_parameters(), 2 * 8 + 8 + 8 + 1);

    let loss = model.forward(&Var::constant(Tensor::ones(&[3, 2]))).sum();
    loss.backward();
    assert!(model.parameters().iter().all(|p| p.grad().is_some()));
    model.zero_grad();
    assert!(model.parameters().iter().all(|p| p.grad().is_none()));
}

#[test]
fn cross_entropy_of_uniform_logits_is_ln_classes() {
    let logits = Var::parameter(Tensor::zeros(&[4, 5]));
    let l = loss::cross_entropy(&logits, &[0, 1, 2, 3]);
    assert!((l.item() - 5f32.ln()).abs() < 1e-5);
}

#[test]
fn losses_have_correct_gradients() {
    let mut rng = Rng::new(3);
    let logits = Tensor::randn(&[4, 3], 0., 1., &mut rng);
    gradcheck(
        |v| loss::cross_entropy(&v[0], &[2, 0, 1, 1]),
        &[logits],
        1e-2,
        2e-2,
    )
    .unwrap();

    let target = Tensor::randn(&[3, 2], 0., 1., &mut rng);
    let pred = Tensor::randn(&[3, 2], 0., 1., &mut rng);
    gradcheck(
        |v| loss::mse_loss(&v[0], &Var::constant(target.clone())),
        &[pred],
        1e-2,
        2e-2,
    )
    .unwrap();

    let probs = Tensor::rand(&[6], 0.2, 0.8, &mut rng);
    let labels = Tensor::vector(&[0., 1., 1., 0., 1., 0.]);
    gradcheck(
        |v| loss::binary_cross_entropy(&v[0], &Var::constant(labels.clone())),
        &[probs],
        1e-3,
        2e-2,
    )
    .unwrap();
}

#[test]
fn metrics() {
    let scores = Tensor::from_slice(&[0.1, 0.9, 0.8, 0.2, 0.3, 0.7], &[3, 2]);
    assert!((metrics::accuracy(&scores, &[1, 0, 0]) - 2.0 / 3.0).abs() < 1e-6);
    let probs = Tensor::vector(&[0.9, 0.2, 0.6]);
    assert_eq!(
        metrics::binary_accuracy(&probs, &Tensor::vector(&[1., 0., 0.])),
        2.0 / 3.0
    );
}

#[test]
fn relu_module_matches_op() {
    let x = Var::constant(Tensor::vector(&[-1.0, 2.0]));
    assert_eq!(ReLU.forward(&x).value().data(), &[0.0, 2.0]);
}

mod modes_and_norms {
    use ferron_autograd::{Var, gradcheck};
    use ferron_nn::{BatchNorm, Dropout, LayerNorm, Linear, Module, ReLU, Sequential};
    use ferron_tensor::{Rng, Tensor};

    #[test]
    fn dropout_scales_in_training_and_is_identity_in_eval() {
        let mut rng = Rng::new(5);
        let drop = Dropout::new(0.25, &mut rng);
        let x = Var::constant(Tensor::ones(&[100, 100]));
        let y = drop.forward(&x).value().clone();
        let zeros = y.data().iter().filter(|&&v| v == 0.0).count() as f32 / 1e4;
        assert!((zeros - 0.25).abs() < 0.02, "dropped fraction {zeros}");
        assert!(
            y.data()
                .iter()
                .all(|&v| v == 0.0 || (v - 1.0 / 0.75).abs() < 1e-6)
        );
        assert!((y.mean_all() - 1.0).abs() < 0.03, "expectation preserved");

        drop.eval();
        assert_eq!(*drop.forward(&x).value(), *x.value());
    }

    #[test]
    fn sequential_propagates_mode() {
        let mut rng = Rng::new(6);
        let model = Sequential::new()
            .add(Linear::new(4, 4, &mut rng))
            .add(Dropout::new(0.5, &mut rng))
            .add(ReLU);
        let x = Var::constant(Tensor::ones(&[2, 4]));
        model.eval();
        let a = model.forward(&x).value().clone();
        let b = model.forward(&x).value().clone();
        assert_eq!(a, b, "evaluation is deterministic");
    }

    #[test]
    fn batchnorm_normalizes_and_tracks_running_stats() {
        let mut rng = Rng::new(7);
        let bn = BatchNorm::new_1d(3);
        let x = Tensor::randn(&[256, 3], 5.0, 2.0, &mut rng);
        let y = bn.forward(&Var::constant(x.clone())).value().clone();
        let mean = y.mean_axis(0, false);
        let var = y.mul(&y).mean_axis(0, false);
        assert!(mean.allclose(&Tensor::zeros(&[3]), 1e-4));
        assert!(var.allclose(&Tensor::ones(&[3]), 1e-3));
        // one update with momentum 0.1 from (0, 1)
        assert!(
            bn.running_mean()
                .allclose(&x.mean_axis(0, false).mul_scalar(0.1), 1e-4)
        );
        assert_eq!(bn.buffers().len(), 2);

        // eval mode uses running stats, so a single sample works
        bn.eval();
        let one = bn.forward(&Var::constant(x.select_rows(&[0])));
        assert_eq!(one.shape(), vec![1, 3]);
    }

    #[test]
    fn batchnorm_2d_normalizes_per_channel() {
        let mut rng = Rng::new(8);
        let bn = BatchNorm::new_2d(2);
        let x = Tensor::randn(&[4, 2, 5, 5], -3.0, 4.0, &mut rng);
        let y = bn.forward(&Var::constant(x)).value().clone();
        let per_channel = y.permute(&[1, 0, 2, 3]).reshape(&[2, 100]);
        assert!(
            per_channel
                .mean_axis(1, false)
                .allclose(&Tensor::zeros(&[2]), 1e-4)
        );
    }

    #[test]
    fn normalization_gradients() {
        let mut rng = Rng::new(9);
        let w = Tensor::randn(&[6, 4], 0., 1., &mut rng);
        let project = move |y: Var| y.mul(&Var::constant(w.clone())).sum();

        let bn = BatchNorm::new_1d(4);
        let x = Tensor::randn(&[6, 4], 1.0, 2.0, &mut rng);
        gradcheck(
            |v| project(bn.forward(&v[0])),
            std::slice::from_ref(&x),
            1e-2,
            3e-2,
        )
        .unwrap();

        let ln = LayerNorm::new(4);
        gradcheck(|v| project(ln.forward(&v[0])), &[x], 1e-2, 3e-2).unwrap();

        let bn2 = BatchNorm::new_2d(2);
        let x2 = Tensor::randn(&[3, 2, 2, 2], 0.0, 1.0, &mut rng);
        let w2 = Tensor::randn(&[3, 2, 2, 2], 0., 1., &mut rng);
        gradcheck(
            |v| bn2.forward(&v[0]).mul(&Var::constant(w2.clone())).sum(),
            &[x2],
            1e-2,
            3e-2,
        )
        .unwrap();
    }

    #[test]
    fn layernorm_normalizes_last_axis() {
        let x = Var::constant(Tensor::from_slice(&[1., 2., 3., 10., 20., 30.], &[2, 3]));
        let y = LayerNorm::new(3).forward(&x).value().clone();
        assert!(y.mean_axis(-1, false).allclose(&Tensor::zeros(&[2]), 1e-5));
        assert!(y.narrow(0, 0, 1).allclose(&y.narrow(0, 1, 1), 1e-4));
    }
}

mod sequences {
    use ferron_autograd::{Var, gradcheck};
    use ferron_nn::{
        Embedding, Lstm, Module, MultiHeadAttention, Rnn, TransformerBlock,
        TransformerDecoderBlock, causal_mask, loss, padding_mask, scaled_dot_product_attention,
    };
    use ferron_tensor::{Rng, Tensor};

    fn project(y: &Var, seed: u64) -> Var {
        let w = Tensor::randn(&y.shape(), 0., 1., &mut Rng::new(seed));
        y.mul(&Var::constant(w)).sum()
    }

    #[test]
    fn embedding_lookup() {
        let mut rng = Rng::new(1);
        let emb = Embedding::new(10, 4, &mut rng);
        let ids = Var::constant(Tensor::from_slice(&[1., 7., 7., 0., 3., 9.], &[2, 3]));
        let y = emb.forward(&ids);
        assert_eq!(y.shape(), vec![2, 3, 4]);
        project(&y, 2).backward();
        let g = emb.weight.grad().unwrap();
        // rows never looked up get no gradient
        assert!(
            g.select_rows(&[2, 4, 5, 6, 8])
                .data()
                .iter()
                .all(|&v| v == 0.0)
        );
    }

    #[test]
    fn recurrent_shapes_and_gradients() {
        let mut rng = Rng::new(3);
        let x = Tensor::randn(&[2, 4, 3], 0., 1., &mut rng);

        let rnn = Rnn::new(3, 5, &mut rng);
        let (out, h) = rnn.forward_sequence(&Var::constant(x.clone()), None);
        assert_eq!((out.shape(), h.shape()), (vec![2, 4, 5], vec![2, 5]));
        gradcheck(
            |v| project(&rnn.forward(&v[0]), 4),
            std::slice::from_ref(&x),
            1e-2,
            2e-2,
        )
        .unwrap();

        let lstm = Lstm::new(3, 5, &mut rng);
        let (out, (h, c)) = lstm.forward_sequence(&Var::constant(x.clone()), None);
        assert_eq!(out.shape(), vec![2, 4, 5]);
        assert_eq!((h.shape(), c.shape()), (vec![2, 5], vec![2, 5]));
        gradcheck(|v| project(&lstm.forward(&v[0]), 5), &[x], 1e-2, 2e-2).unwrap();
    }

    #[test]
    fn attention_gradients() {
        let mut rng = Rng::new(6);
        let q = Tensor::randn(&[2, 3, 4], 0., 1., &mut rng);
        let k = Tensor::randn(&[2, 5, 4], 0., 1., &mut rng);
        let v = Tensor::randn(&[2, 5, 2], 0., 1., &mut rng);
        gradcheck(
            |a| project(&scaled_dot_product_attention(&a[0], &a[1], &a[2], None), 7),
            &[q, k, v],
            1e-2,
            2e-2,
        )
        .unwrap();

        let mha = MultiHeadAttention::new(8, 2, &mut rng);
        let x = Tensor::randn(&[2, 3, 8], 0., 1., &mut rng);
        gradcheck(
            |a| project(&mha.forward(&a[0]), 8),
            std::slice::from_ref(&x),
            1e-2,
            3e-2,
        )
        .unwrap();

        let block = TransformerBlock::new(8, 2, 16, &mut rng).causal();
        gradcheck(|a| project(&block.forward(&a[0]), 9), &[x], 1e-2, 3e-2).unwrap();
    }

    #[test]
    fn causal_attention_ignores_the_future() {
        let mut rng = Rng::new(10);
        let block = TransformerBlock::new(8, 2, 16, &mut rng).causal();
        let x = Tensor::randn(&[1, 5, 8], 0., 1., &mut rng);
        let mut changed = x.clone();
        for v in &mut changed.data_mut()[4 * 8..] {
            *v += 10.0; // perturb only the last position
        }
        let a = block.forward(&Var::constant(x)).value().narrow(1, 0, 4);
        let b = block
            .forward(&Var::constant(changed))
            .value()
            .narrow(1, 0, 4);
        assert!(
            a.allclose(&b, 1e-5),
            "earlier positions must not see later ones"
        );
        assert_eq!(causal_mask(3).at(&[0, 2]), -1e9);
        assert_eq!(causal_mask(3).at(&[2, 0]), 0.0);
    }

    /// Adds `delta` to every feature of position `t` of `[N, T, F]` input.
    fn perturb(x: &Tensor, t: usize, delta: f32) -> Tensor {
        let (steps, f) = (x.shape()[1], x.shape()[2]);
        let mut y = x.clone();
        for (i, v) in y.data_mut().iter_mut().enumerate() {
            if (i / f) % steps == t {
                *v += delta;
            }
        }
        y
    }

    #[test]
    fn decoder_block_gradients_and_masks() {
        // f32 finite differences are unreliable when a step crosses a ReLU
        // kink in the feed-forward layer (the existing encoder block fails
        // gradcheck for ~1 in 4 random seeds that way); this seed's points
        // stay clear of kinks.
        let mut rng = Rng::new(12);
        let block = TransformerDecoderBlock::new(8, 2, 16, &mut rng);
        let x = Tensor::randn(&[2, 3, 8], 0., 1., &mut rng);
        let memory = Tensor::randn(&[2, 4, 8], 0., 1., &mut rng);
        // Source position 3 of the second sequence is padding.
        let mask = padding_mask(&[1, 2, 3, 4, 5, 6, 7, 0], 2, 0);
        assert_eq!(mask.shape(), &[2, 1, 1, 4]);
        assert_eq!(
            (mask.at(&[1, 0, 0, 3]), mask.at(&[0, 0, 0, 3])),
            (-1e9, 0.0)
        );
        gradcheck(
            |a| project(&block.forward_with_memory(&a[0], &a[1], Some(&mask)), 12),
            &[x.clone(), memory.clone()],
            1e-2,
            3e-2,
        )
        .unwrap();

        let run = |x: &Tensor, m: &Tensor| {
            block
                .forward_with_memory(
                    &Var::constant(x.clone()),
                    &Var::constant(m.clone()),
                    Some(&mask),
                )
                .value()
                .clone()
        };
        let base = run(&x, &memory);
        // Causal: changing the last target position leaves earlier ones alone.
        let later = run(&perturb(&x, 2, 10.0), &memory);
        assert!(base.narrow(1, 0, 2).allclose(&later.narrow(1, 0, 2), 1e-5));
        // Padding: the masked source position cannot affect sequence 1 ...
        let padded = run(&x, &perturb(&memory, 3, 10.0));
        assert!(base.narrow(0, 1, 1).allclose(&padded.narrow(0, 1, 1), 1e-5));
        // ... while sequence 0, where that position is real, does change.
        assert!(!base.narrow(0, 0, 1).allclose(&padded.narrow(0, 0, 1), 1e-3));
    }

    #[test]
    fn padding_mask_hides_keys_in_encoder_blocks() {
        let mut rng = Rng::new(12);
        let block = TransformerBlock::new(8, 2, 16, &mut rng);
        let x = Tensor::randn(&[1, 4, 8], 0., 1., &mut rng);
        let mask = padding_mask(&[5, 6, 0, 0], 1, 0);
        let run = |x: &Tensor| {
            block
                .forward_masked(&Var::constant(x.clone()), Some(&mask))
                .value()
                .clone()
        };
        let (a, b) = (run(&x), run(&perturb(&x, 3, 10.0)));
        // Real positions 0 and 1 never attend to the padding at 2 and 3.
        assert!(a.narrow(1, 0, 2).allclose(&b.narrow(1, 0, 2), 1e-5));
    }

    #[test]
    fn cross_entropy_ignoring_skips_padding_targets() {
        let mut rng = Rng::new(13);
        let logits = Tensor::randn(&[4, 5], 0., 1., &mut rng);
        let full = loss::cross_entropy_ignoring(&Var::constant(logits.clone()), &[1, 0, 3, 0], 0);
        let kept = loss::cross_entropy(&Var::constant(logits.select_rows(&[0, 2])), &[1, 3]);
        assert!((full.item() - kept.item()).abs() < 1e-6);
        gradcheck(
            |a| loss::cross_entropy_ignoring(&a[0], &[1, 0, 3, 0], 0),
            &[logits],
            1e-2,
            1e-2,
        )
        .unwrap();
    }
}

mod serialization {
    use ferron_autograd::Var;
    use ferron_nn::{BatchNorm, Linear, Module, ReLU, Sequential, serialize};
    use ferron_tensor::{Rng, Tensor};

    fn model(seed: u64) -> Sequential {
        let mut rng = Rng::new(seed);
        Sequential::new()
            .add(Linear::new(3, 4, &mut rng))
            .add(BatchNorm::new_1d(4))
            .add(ReLU)
            .add(Linear::new(4, 2, &mut rng))
    }

    #[test]
    fn save_and_load_restores_outputs_including_buffers() {
        let path = std::env::temp_dir().join(format!("ferron-test-{}.ferron", std::process::id()));
        let original = model(1);
        // a training pass changes the BatchNorm running statistics
        let x = Tensor::randn(&[16, 3], 2.0, 3.0, &mut Rng::new(9));
        original.forward(&Var::constant(x.clone()));
        original.eval();
        serialize::save(&original, &path).unwrap();

        let restored = model(2);
        restored.eval();
        let probe = Var::constant(x);
        assert_ne!(
            *original.forward(&probe).value(),
            *restored.forward(&probe).value()
        );
        serialize::load(&restored, &path).unwrap();
        assert_eq!(
            *original.forward(&probe).value(),
            *restored.forward(&probe).value()
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn mismatched_architecture_is_rejected_without_changes() {
        let a = model(1);
        let b = Linear::new(3, 5, &mut Rng::new(3));
        let before = serialize::state_dict(&b);
        assert!(serialize::load_state_dict(&b, serialize::state_dict(&a)).is_err());
        let wrong_shape = vec![Tensor::zeros(&[3, 4]), Tensor::zeros(&[5])];
        assert!(serialize::load_state_dict(&b, wrong_shape).is_err());
        assert_eq!(serialize::state_dict(&b), before);
    }
}
