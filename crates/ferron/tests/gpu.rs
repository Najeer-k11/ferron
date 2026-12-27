//! Ordinary tensors, autograd, layers and optimizers on the GPU, checked
//! against the CPU.
//!
//! Without CUDA every test passes vacuously; set `FERRON_REQUIRE_GPU=1` to
//! make an unusable GPU a failure instead.

use std::sync::OnceLock;

use ferron::cuda::{Device, MatmulPrecision};
use ferron::nn::padding_mask;
use ferron::prelude::*;
use ferron::tensor::Window2d;
use ferron::tensor::device::{StepRule, transfers};

fn gpu() -> Option<&'static Device> {
    static DEVICE: OnceLock<Option<Device>> = OnceLock::new();
    DEVICE
        .get_or_init(|| match Device::new(0) {
            Ok(d) => Some(d),
            Err(e) if std::env::var_os("FERRON_REQUIRE_GPU").is_some() => {
                panic!("FERRON_REQUIRE_GPU is set but the GPU is unusable: {e}")
            }
            Err(e) => {
                eprintln!("skipping GPU tests: {e}");
                None
            }
        })
        .as_ref()
}

fn randn(shape: &[usize], seed: u64) -> Tensor {
    Tensor::randn(shape, 0.0, 1.0, &mut Rng::new(seed))
}

#[track_caller]
fn assert_close(got: &Tensor, want: &Tensor, tol: f32, what: &str) {
    assert_eq!(got.shape(), want.shape(), "{what}: shape");
    for (i, (a, b)) in got.data().iter().zip(want.data()).enumerate() {
        let ok = (a - b).abs() <= tol * (1.0 + b.abs()) || (a.is_nan() && b.is_nan());
        assert!(
            ok,
            "{what}: element {i} is {a} on the GPU but {b} on the CPU"
        );
    }
}

/// Runs `f` on CPU inputs and on the same inputs moved to the GPU; the GPU
/// result must match and (if `stays`) still live on the device.
#[track_caller]
fn check(
    dev: &Device,
    what: &str,
    inputs: &[&Tensor],
    stays: bool,
    f: impl Fn(&[Tensor]) -> Tensor,
) {
    let cpu_in: Vec<Tensor> = inputs.iter().map(|t| (*t).clone()).collect();
    let gpu_in: Vec<Tensor> = inputs.iter().map(|t| t.to_device(dev)).collect();
    let want = f(&cpu_in);
    let got = f(&gpu_in);
    if stays {
        assert!(got.is_on_device(), "{what}: result left the GPU");
    }
    assert_close(&got, &want, 1e-4, what);
}

// ---------------------------------------------------------------------------
// Tensor operations
// ---------------------------------------------------------------------------

#[test]
fn placement_round_trips() {
    let Some(dev) = gpu() else { return };
    let t = randn(&[3, 4], 1);
    let g = t.to_device(dev);
    assert!(g.is_on_device() && !t.is_on_device());
    assert_eq!(
        g.device().unwrap().name(),
        format!("cuda:0 ({})", dev.name())
    );
    assert_eq!(g, t);
    assert_eq!(g.to_host(), t);
    assert!(!g.to_host().is_on_device());
    // Reshape and clone share the device buffer: no traffic at all.
    let before = transfers();
    let r = g.reshape(&[4, 3]).clone();
    assert!(r.is_on_device());
    assert_eq!(transfers(), before);
    // data_mut brings a tensor home.
    let mut h = g.clone();
    h.data_mut()[0] = 42.0;
    assert!(!h.is_on_device());
    assert_eq!(g.data()[0], t.data()[0]);
}

#[test]
fn elementwise_ops_broadcast_like_the_cpu() {
    let Some(dev) = gpu() else { return };
    let shapes: [(&[usize], &[usize]); 6] = [
        (&[3, 4], &[3, 4]),
        (&[2, 3, 4], &[4]),
        (&[2, 1, 4], &[3, 1]),
        (&[5], &[]),
        (&[2, 3, 1, 5], &[1, 3, 4, 1]),
        (&[1, 1], &[7, 6]),
    ];
    for (i, (sa, sb)) in shapes.iter().enumerate() {
        let a = randn(sa, i as u64);
        let b = Tensor::rand(sb, 0.5, 2.0, &mut Rng::new(100 + i as u64));
        let what = |op: &str| format!("{op} {sa:?} {sb:?}");
        check(dev, &what("add"), &[&a, &b], true, |t| t[0].add(&t[1]));
        check(dev, &what("sub"), &[&a, &b], true, |t| t[0].sub(&t[1]));
        check(dev, &what("mul"), &[&a, &b], true, |t| t[0].mul(&t[1]));
        check(dev, &what("div"), &[&a, &b], true, |t| t[0].div(&t[1]));
        check(dev, &what("relu_backward"), &[&a, &b], true, |t| {
            t[0].relu_backward(&t[1].add_scalar(-1.0))
        });
        check(dev, &what("sigmoid_backward"), &[&a, &b], true, |t| {
            t[0].sigmoid_backward(&t[1])
        });
        check(dev, &what("tanh_backward"), &[&a, &b], true, |t| {
            t[0].tanh_backward(&t[1])
        });
        check(dev, &what("gelu_backward"), &[&a, &b], true, |t| {
            t[0].gelu_backward(&t[1])
        });
    }
    // Eight dims that cannot merge exceed the kernels' rank: CPU fallback,
    // still correct.
    let a = randn(&[2, 1, 2, 1, 2, 1, 2, 1], 7);
    let b = randn(&[1, 2, 1, 2, 1, 2, 1, 2], 8);
    check(dev, "rank-8 broadcast", &[&a, &b], false, |t| {
        t[0].add(&t[1])
    });
}

#[test]
fn unary_and_scalar_ops_match_the_cpu() {
    let Some(dev) = gpu() else { return };
    let x = randn(&[7, 9], 2);
    let p = Tensor::rand(&[7, 9], 0.1, 3.0, &mut Rng::new(3));
    type Case<'a> = (&'a str, &'a Tensor, fn(&Tensor) -> Tensor);
    let cases: Vec<Case> = vec![
        ("neg", &x, |t| t.neg()),
        ("exp", &x, |t| t.exp()),
        ("ln", &p, |t| t.ln()),
        ("sqrt", &p, |t| t.sqrt()),
        ("abs", &x, |t| t.abs()),
        ("relu", &x, |t| t.relu()),
        ("sigmoid", &x, |t| t.sigmoid()),
        ("tanh", &x, |t| t.tanh()),
        ("gelu", &x, |t| t.gelu()),
        ("powf", &p, |t| t.powf(1.7)),
        ("add_scalar", &x, |t| t.add_scalar(-0.25)),
        ("mul_scalar", &x, |t| t.mul_scalar(3.5)),
        ("clamp", &x, |t| t.clamp(-0.5, 0.75)),
        ("t + s", &x, |t| t + 2.0),
        ("s - t", &x, |t| 2.0 - t),
        ("t * s", &x, |t| t * 0.5),
        ("s / t", &p, |t| 3.0 / t),
        ("zeros_like", &x, Tensor::zeros_like),
        ("full_like", &x, |t| Tensor::full_like(t, 1.5)),
    ];
    for (what, input, f) in cases {
        check(dev, what, &[input], true, |t| f(&t[0]));
    }
}

#[test]
fn reductions_match_the_cpu() {
    let Some(dev) = gpu() else { return };
    let x = randn(&[4, 5, 300], 4);
    for axis in [0isize, 1, -1] {
        for keep in [false, true] {
            let w = format!("axis {axis} keepdim {keep}");
            check(dev, &format!("sum {w}"), &[&x], true, |t| {
                t[0].sum_axis(axis, keep)
            });
            check(dev, &format!("mean {w}"), &[&x], true, |t| {
                t[0].mean_axis(axis, keep)
            });
            check(dev, &format!("max {w}"), &[&x], true, |t| {
                t[0].max_axis(axis, keep)
            });
            check(dev, &format!("min {w}"), &[&x], true, |t| {
                t[0].min_axis(axis, keep)
            });
        }
        check(dev, &format!("softmax {axis}"), &[&x], true, |t| {
            t[0].softmax(axis)
        });
        check(dev, &format!("log_softmax {axis}"), &[&x], true, |t| {
            t[0].log_softmax(axis)
        });
    }
    for target in [&[5, 300][..], &[4, 1, 300], &[1, 5, 1], &[300], &[1], &[]] {
        check(dev, &format!("sum_to_shape {target:?}"), &[&x], true, |t| {
            t[0].sum_to_shape(target)
        });
    }
    let g = x.to_device(dev);
    assert!((g.sum_all() - x.sum_all()).abs() < 1e-2);
    assert_eq!(g.max_all(), x.max_all());
    assert_eq!(g.min_all(), x.min_all());
    assert_eq!(g.argmax_axis(-1), x.argmax_axis(-1));
}

#[test]
fn shape_ops_match_the_cpu() {
    let Some(dev) = gpu() else { return };
    let x = randn(&[2, 3, 4, 5], 5);
    check(dev, "permute", &[&x], true, |t| t[0].permute(&[2, 0, 3, 1]));
    check(dev, "t", &[&x], true, |t| t[0].t());
    check(dev, "t 2d", &[&randn(&[33, 70], 6)], true, |t| t[0].t());
    check(dev, "broadcast_to", &[&randn(&[3, 1, 5], 9)], true, |t| {
        t[0].broadcast_to(&[2, 3, 4, 5])
    });
    check(dev, "unsqueeze", &[&x], true, |t| t[0].unsqueeze(1));
    for axis in [0isize, 1, 2, -1] {
        check(dev, &format!("narrow {axis}"), &[&x], true, |t| {
            t[0].narrow(axis, 1, 1)
        });
        check(dev, &format!("pad {axis}"), &[&x], true, |t| {
            t[0].pad_axis(axis, 2, 1)
        });
    }
    let y = randn(&[2, 1, 4, 5], 10);
    check(dev, "concat", &[&x, &y], true, |t| {
        Tensor::concat(&[&t[0], &t[1], &t[0]], 1)
    });
    check(dev, "stack", &[&x, &x], true, |t| {
        Tensor::stack(&[&t[0], &t[1]], 2)
    });
    // Mixed placement: the host operand is uploaded, the result stays on the GPU.
    let mixed = x.to_device(dev).add(&y);
    assert!(mixed.is_on_device());
    assert_close(&mixed, &x.add(&y), 1e-6, "mixed add");
}

#[test]
fn matmul_matches_the_cpu_including_batches() {
    let Some(dev) = gpu() else { return };
    let cases: [(&[usize], &[usize]); 6] = [
        (&[1, 1], &[1, 1]),
        (&[65, 17], &[17, 129]),
        (&[3, 20, 30], &[3, 30, 10]),
        (&[4, 20, 30], &[30, 10]),
        (&[20, 30], &[4, 30, 10]),
        (&[2, 1, 6, 7], &[1, 3, 7, 5]), // broadcast batch: per-pair launches
    ];
    for (i, (sa, sb)) in cases.iter().enumerate() {
        let (a, b) = (randn(sa, 20 + i as u64), randn(sb, 40 + i as u64));
        check(
            dev,
            &format!("matmul {sa:?} @ {sb:?}"),
            &[&a, &b],
            true,
            |t| t[0].matmul(&t[1]),
        );
    }
    check(
        dev,
        "k = 0",
        &[&Tensor::zeros(&[3, 0]), &Tensor::zeros(&[0, 2])],
        true,
        |t| t[0].matmul(&t[1]),
    );
}

#[test]
fn row_gather_and_scatter_match_the_cpu() {
    let Some(dev) = gpu() else { return };
    let table = randn(&[7, 3, 2], 80);
    // Repeated and unused rows; the scatter must sum repeats.
    let idx = [4, 0, 4, 6, 4, 1];
    check(dev, "select_rows", &[&table], true, |t| {
        t[0].select_rows(&idx)
    });
    let rows = randn(&[6, 3, 2], 81);
    check(dev, "index_add_rows", &[&rows], true, |t| {
        t[0].index_add_rows(&idx, 7)
    });
    check(dev, "empty select", &[&table], true, |t| {
        t[0].select_rows(&[])
    });
    // A few indices into many one-element rows (how cross-entropy gathers
    // one log-probability per position): work must follow the indices.
    let picks = [99_999, 3, 50_000, 3, 0, 77_777];
    let values = randn(&[picks.len(), 1], 82);
    check(dev, "sparse index_add_rows", &[&values], true, |t| {
        t[0].index_add_rows(&picks, 100_000)
    });
}

#[test]
fn cross_entropy_and_its_gradient_match_the_cpu() {
    let Some(dev) = gpu() else { return };
    let logits = randn(&[6, 50], 83);
    let targets = [3, 0, 49, 3, 17, 8];
    let run = |x: Tensor| {
        let v = Var::parameter(x);
        let l = loss::cross_entropy(&v, &targets);
        l.backward();
        (l.value().clone(), v.grad().expect("gradient"))
    };
    let (l_cpu, g_cpu) = run(logits.clone());
    let (l_gpu, g_gpu) = run(logits.to_device(dev));
    assert!(l_gpu.is_on_device() && g_gpu.is_on_device());
    assert_close(&l_gpu, &l_cpu, 1e-5, "loss");
    assert_close(&g_gpu, &g_cpu, 1e-5, "gradient");
    let ignoring = |x: Tensor| {
        let v = Var::parameter(x);
        loss::cross_entropy_ignoring(&v, &targets, 3).value().item()
    };
    let (a, b) = (ignoring(logits.clone()), ignoring(logits.to_device(dev)));
    assert!((a - b).abs() < 1e-5, "{a} vs {b}");
}

#[test]
fn fused_log_softmax_matches_the_cpu() {
    let Some(dev) = gpu() else { return };
    // Last axis (a block per row, including rows longer than the block)
    // and a middle axis (a thread per lane).
    for (shape, axis) in [
        (vec![64, 10], -1),
        (vec![3, 1000], -1),
        (vec![2, 7, 5], 1),
        (vec![4, 3, 6], 0),
    ] {
        let (x, g) = (randn(&shape, 70), randn(&shape, 71));
        let what = format!("{shape:?} axis {axis}");
        check(dev, &format!("log_softmax {what}"), &[&x], true, |t| {
            t[0].log_softmax(axis)
        });
        check(dev, &format!("softmax {what}"), &[&x], true, |t| {
            t[0].softmax(axis)
        });
        check(
            dev,
            &format!("log_softmax backward {what}"),
            &[&g, &x],
            true,
            |t| t[0].log_softmax_backward(&t[1].log_softmax(axis), axis),
        );
    }
}

#[test]
fn every_gemm_tile_and_split_matches_the_cpu() {
    let Some(dev) = gpu() else { return };
    let mut seed = 1000;
    // m and n pick 16-, 32-, 64- and 128-wide tiles (200 and 260 leave
    // partial edge tiles; 128 next to a narrow edge falls back to 64);
    // k = 700 forces split-K
    // whenever the output has few tiles, k = 9 never splits. Each product
    // runs plain, with A stored transposed and with B stored transposed;
    // batches are shared-B (one strided launch) and cross-broadcast
    // ([2, 1] × [3]: one launch per pair).
    let stored = |t: bool, r: usize, c: usize| if t { [c, r] } else { [r, c] };
    for m in [5, 30, 70, 200] {
        for n in [7, 33, 100, 260] {
            for k in [9, 700] {
                for batch in [&[][..], &[3], &[2, 1]] {
                    for (ta, tb) in [(false, false), (true, false), (false, true)] {
                        seed += 2;
                        let mut sa = batch.to_vec();
                        sa.extend(stored(ta, m, k));
                        let mut sb = if batch == [2, 1] { vec![3] } else { vec![] };
                        sb.extend(stored(tb, k, n));
                        let (a, b) = (randn(&sa, seed), randn(&sb, seed + 1));
                        let what = format!(
                            "{sa:?}{} @ {sb:?}{}",
                            ["", "ᵀ"][ta as usize],
                            ["", "ᵀ"][tb as usize]
                        );
                        check(dev, &what, &[&a, &b], true, |t| match (ta, tb) {
                            (false, false) => t[0].matmul(&t[1]),
                            (true, false) => t[0].matmul_tn(&t[1]),
                            _ => t[0].matmul_nt(&t[1]),
                        });
                    }
                }
            }
        }
    }
}

#[test]
fn convolution_and_pooling_kernels_match_the_cpu() {
    let Some(dev) = gpu() else { return };
    let x = randn(&[2, 3, 9, 8], 11);
    for win in [
        Window2d::square(3, 1, 1),
        Window2d::square(3, 2, 0),
        Window2d::new((2, 3), (2, 1), (1, 0)),
    ] {
        check(dev, &format!("im2col {win:?}"), &[&x], true, |t| {
            t[0].im2col(win)
        });
        let cols = x.im2col(win);
        check(dev, &format!("col2im {win:?}"), &[&cols], true, |t| {
            t[0].col2im(x.shape(), win)
        });
    }
    for win in [
        Window2d::square(2, 2, 0),
        Window2d::square(3, 2, 1),
        Window2d::square(3, 1, 1),
    ] {
        check(dev, &format!("max_pool2d {win:?}"), &[&x], true, |t| {
            t[0].max_pool2d(win).0
        });
        let (pooled, winners) = x.max_pool2d(win);
        let g = randn(pooled.shape(), 12);
        let want = g.max_pool2d_backward(&x, &winners, win);
        let (gd, xd) = (g.to_device(dev), x.to_device(dev));
        let (_, none) = xd.max_pool2d(win);
        let got = gd.max_pool2d_backward(&xd, &none, win);
        assert!(got.is_on_device());
        assert_close(&got, &want, 1e-5, &format!("max_pool2d_backward {win:?}"));
    }
}

#[test]
fn fused_optimizer_steps_match_the_cpu() {
    let Some(dev) = gpu() else { return };
    let rules = [
        StepRule::Sgd {
            lr: 0.1,
            momentum: 0.0,
            weight_decay: 0.01,
        },
        StepRule::Sgd {
            lr: 0.1,
            momentum: 0.9,
            weight_decay: 0.01,
        },
        StepRule::Adam {
            lr: 1e-2,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            bias_correction1: 0.19,
            bias_correction2: 0.002,
        },
        StepRule::RmsProp {
            lr: 1e-2,
            alpha: 0.99,
            eps: 1e-8,
            momentum: 0.5,
            weight_decay: 0.0,
        },
    ];
    for rule in rules {
        let (mut w, g) = (randn(&[50, 7], 13), randn(&[50, 7], 14));
        let mut state: Vec<Tensor> = (0..rule.state_len())
            .map(|i| randn(&[50, 7], 15 + i as u64).abs())
            .collect();
        let mut wd = w.to_device(dev);
        let mut sd: Vec<Tensor> = state.iter().map(|s| s.to_device(dev)).collect();
        for _ in 0..3 {
            w.apply_step(rule, &g, &mut state);
            wd.apply_step(rule, &g.to_device(dev), &mut sd);
        }
        assert!(wd.is_on_device() && sd.iter().all(Tensor::is_on_device));
        assert_close(&wd, &w, 1e-4, &format!("{rule:?} param"));
        for (a, b) in sd.iter().zip(&state) {
            assert_close(a, b, 1e-4, &format!("{rule:?} state"));
        }
    }
}

#[test]
fn ops_without_kernels_fall_back_correctly() {
    let Some(dev) = gpu() else { return };
    let x = randn(&[6, 4], 16);
    check(dev, "map", &[&x], false, |t| t[0].map(|v| v * v + 1.0));
    check(dev, "select_rows", &[&x], false, |t| {
        t[0].select_rows(&[5, 0, 5, 2])
    });
    check(dev, "index_add_rows", &[&randn(&[4, 4], 17)], false, |t| {
        t[0].index_add_rows(&[5, 0, 5, 2], 6)
    });
    check(dev, "matmul with a mapped operand", &[&x], true, |t| {
        t[0].map(f32::cos).matmul(&t[0].t())
    });
}

#[test]
fn kernels_run_without_host_traffic() {
    let Some(dev) = gpu() else { return };
    let (x, w, b) = (randn(&[64, 32], 18), randn(&[32, 16], 19), randn(&[16], 20));
    let (x, w, b) = (x.to_device(dev), w.to_device(dev), b.to_device(dev));
    let before = transfers();
    let y = x
        .matmul(&w)
        .add(&b)
        .relu()
        .softmax(-1)
        .sum_to_shape(&[16])
        .unsqueeze(0)
        .t();
    assert_eq!(transfers(), before, "a chain of device ops moved data");
    assert!(y.is_on_device());
}

#[test]
fn gradient_clipping_stays_on_the_device() {
    let Some(dev) = gpu() else { return };
    // Same gradients on both sides; one set large enough to be clipped.
    let make = |on_gpu: bool, scale: f32| {
        [(&[4, 3][..], 90), (&[3][..], 91)]
            .iter()
            .map(|&(shape, seed)| {
                let p = Var::parameter(randn(shape, seed));
                let g = randn(shape, seed + 10).mul_scalar(scale);
                *p.grad_mut() = Some(if on_gpu { g.to_device(dev) } else { g });
                p
            })
            .collect::<Vec<Var>>()
    };
    for scale in [0.01, 10.0] {
        let (cpu, gpu_params) = (make(false, scale), make(true, scale));
        let want = ferron::optim::clip_grad_norm_tensor(&cpu, 1.0).unwrap();
        let before = transfers();
        let got = ferron::optim::clip_grad_norm_tensor(&gpu_params, 1.0).unwrap();
        assert_eq!(transfers(), before, "clipping moved data (scale {scale})");
        assert!(got.is_on_device());
        assert_close(&got, &want, 1e-4, "norm");
        for (c, g) in cpu.iter().zip(&gpu_params) {
            let (gc, gg) = (c.grad().unwrap(), g.grad().unwrap());
            assert!(gg.is_on_device());
            assert_close(&gg, &gc, 1e-4, &format!("clipped gradient, scale {scale}"));
        }
    }
}

// ---------------------------------------------------------------------------
// Autograd: identical models on CPU and GPU produce the same gradients
// ---------------------------------------------------------------------------

/// Builds the same model twice (same seed), moves one to the GPU, runs
/// `loss` on both and compares the loss and every parameter's gradient.
fn check_model<M: Module>(
    what: &str,
    make: impl Fn(&mut Rng) -> M,
    input: Tensor,
    loss: impl Fn(&M, &Var) -> Var,
) {
    let Some(dev) = gpu() else { return };
    let (cpu, gpu_model) = (make(&mut Rng::new(7)), make(&mut Rng::new(7)));
    gpu_model.to_device(dev);
    assert!(gpu_model.state().iter().all(|p| p.value().is_on_device()));

    let l_cpu = loss(&cpu, &Var::constant(input.clone()));
    let l_gpu = loss(&gpu_model, &Var::constant(input.to_device(dev)));
    assert!(l_gpu.value().is_on_device(), "{what}: loss left the GPU");
    let (a, b) = (l_gpu.item(), l_cpu.item());
    assert!(
        (a - b).abs() <= 1e-4 * (1.0 + b.abs()),
        "{what}: loss {a} vs {b}"
    );

    l_cpu.backward();
    l_gpu.backward();
    for (i, (pc, pg)) in cpu
        .parameters()
        .iter()
        .zip(gpu_model.parameters())
        .enumerate()
    {
        let (gc, gg) = (pc.grad().expect("cpu grad"), pg.grad().expect("gpu grad"));
        assert!(gg.is_on_device(), "{what}: gradient {i} left the GPU");
        assert_close(
            &gg,
            &gc,
            2e-3,
            &format!("{what}: gradient of parameter {i}"),
        );
    }
}

#[test]
fn mlp_gradients_match() {
    let labels = [0, 3, 1, 4, 2, 2, 0, 1];
    check_model(
        "mlp",
        |rng| {
            Sequential::new()
                .add(Linear::new(20, 32, rng))
                .add(ReLU)
                .add(Linear::new(32, 32, rng))
                .add(Tanh)
                .add(Linear::new(32, 5, rng))
        },
        randn(&[8, 20], 30),
        |m, x| loss::cross_entropy(&m.forward(x), &labels),
    );
}

#[test]
fn cnn_gradients_match() {
    let labels = [2, 0, 1, 2];
    check_model(
        "cnn",
        |rng| {
            Sequential::new()
                .add(Conv2d::new(2, 4, 3, rng).padding(1))
                .add(BatchNorm::new_2d(4))
                .add(ReLU)
                .add(MaxPool2d::new(2))
                .add(Conv2d::new(4, 6, 3, rng).stride(2))
                .add(Sigmoid)
                .add(AvgPool2d::new(1))
                .add(Flatten)
                .add(Linear::new(6 * 2 * 2, 3, rng))
        },
        randn(&[4, 2, 10, 10], 31),
        |m, x| loss::cross_entropy(&m.forward(x), &labels),
    );
}

#[test]
fn lstm_gradients_match() {
    check_model(
        "lstm",
        |rng| Lstm::new(3, 8, rng),
        randn(&[4, 6, 3], 32),
        |m, x| m.forward(x).powf(2.0).mean(),
    );
}

#[test]
fn transformer_gradients_match() {
    check_model(
        "transformer",
        |rng| {
            Sequential::new()
                .add(TransformerBlock::new(16, 4, 32, rng).causal())
                .add(LayerNorm::new(16))
        },
        randn(&[2, 5, 16], 33),
        // Exercises sqrt, mul, add_scalar and mean on top of the block.
        |m, x| {
            let y = m.forward(x);
            y.mul(&y).add_scalar(1.0).sqrt().mean()
        },
    );
}

/// An encoder–decoder pair for the parity test: embeddings, a padded
/// source, cross-attention and a padding-aware loss.
struct Seq2Seq {
    embed: Embedding,
    encoder: TransformerBlock,
    decoder: TransformerDecoderBlock,
    head: Linear,
}

impl Module for Seq2Seq {
    /// `input` is `[N, S + T]` ids: the source then the target prefix.
    fn forward(&self, input: &Var) -> Var {
        let ids: Vec<usize> = input.value().data().iter().map(|&v| v as usize).collect();
        let (n, s, t) = (input.shape()[0], 4, input.shape()[1] - 4);
        let src: Vec<usize> = ids.chunks(s + t).flat_map(|r| r[..s].to_vec()).collect();
        let tgt: Vec<usize> = ids.chunks(s + t).flat_map(|r| r[s..].to_vec()).collect();
        let mask = padding_mask(&src, n, 0);
        let memory = self
            .encoder
            .forward_masked(&self.embed.lookup(&src).reshape(&[n, s, 8]), Some(&mask));
        let y = self.decoder.forward_with_memory(
            &self.embed.lookup(&tgt).reshape(&[n, t, 8]),
            &memory,
            Some(&mask),
        );
        self.head.forward(&y).reshape(&[n * t, 6])
    }

    fn parameters(&self) -> Vec<Var> {
        let mut p = self.embed.parameters();
        p.extend(self.encoder.parameters());
        p.extend(self.decoder.parameters());
        p.extend(self.head.parameters());
        p
    }
}

#[test]
fn encoder_decoder_gradients_match() {
    // Ids stay on the host (embeddings read them); the model is on the GPU.
    let ids = Tensor::new(
        vec![
            1., 2., 3., 0., 5., 4., 3., //
            4., 4., 0., 0., 5., 1., 2.,
        ],
        &[2, 7],
    );
    check_model(
        "encoder-decoder",
        |rng| Seq2Seq {
            embed: Embedding::new(6, 8, rng),
            encoder: TransformerBlock::new(8, 2, 16, rng),
            decoder: TransformerDecoderBlock::new(8, 2, 16, rng),
            head: Linear::new(8, 6, rng),
        },
        ids,
        |m, x| loss::cross_entropy_ignoring(&m.forward(x), &[4, 3, 0, 1, 2, 0], 0),
    );
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

#[test]
fn trains_on_the_gpu_without_leaving_it() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::new(3);
    // Two Gaussian blobs.
    let n = 256;
    let mut xs = Vec::with_capacity(n * 2);
    let mut labels = Vec::with_capacity(n);
    for i in 0..n {
        let c = i % 2;
        let centre = if c == 0 { -1.0 } else { 1.0 };
        xs.push(centre + 0.6 * rng.normal());
        xs.push(-centre + 0.6 * rng.normal());
        labels.push(c);
    }
    let x = Var::constant(Tensor::new(xs, &[n, 2]).to_device(dev));

    let model = Sequential::new()
        .add(Linear::new(2, 16, &mut rng))
        .add(ReLU)
        .add(Linear::new(16, 2, &mut rng));
    model.to_device(dev);
    let mut opt = Adam::new(model.parameters(), 0.05);

    let first = loss::cross_entropy(&model.forward(&x), &labels).item();
    let mut step_traffic = None;
    for step in 0..100 {
        let before = transfers();
        opt.zero_grad();
        let l = loss::cross_entropy(&model.forward(&x), &labels);
        l.backward();
        opt.step();
        if step == 5 {
            let after = transfers();
            step_traffic = Some((
                after.uploads - before.uploads,
                after.downloads - before.downloads,
            ));
        }
    }
    let last = loss::cross_entropy(&model.forward(&x), &labels).item();
    assert!(last < first * 0.3, "loss went from {first} to {last}");
    assert!(model.parameters().iter().all(|p| p.value().is_on_device()));

    // One upload per step (the one-hot targets); nothing comes back.
    let (up, down) = step_traffic.unwrap();
    assert_eq!(down, 0, "a training step downloaded data");
    assert!(up <= 1, "a training step uploaded {up} tensors");
}

#[test]
fn fused_attention_matches_the_cpu() {
    let Some(dev) = gpu() else { return };
    // (batch·heads, tq, tk, head size, causal): tiles that do not divide
    // the lengths, a key/value-cache offset (tq < tk), single-token
    // decoding, head sizes below, between and at the kernel sizes.
    let cases = [
        (3, 70, 70, 64, true),
        (2, 33, 33, 16, true),
        (2, 5, 77, 40, true),
        (4, 1, 130, 64, true),
        (2, 45, 61, 64, false),
        (1, 130, 130, 32, true),
    ];
    for (i, &(bh, tq, tk, d, causal)) in cases.iter().enumerate() {
        let seed = 900 + 10 * i as u64;
        let (q, k, v) = (
            randn(&[bh, tq, d], seed),
            randn(&[bh, tk, d], seed + 1),
            randn(&[bh, tk, d], seed + 2),
        );
        let grad = randn(&[bh, tq, d], seed + 3);
        let scale = 1.0 / (d as f32).sqrt();
        let what = format!("attention bh {bh} tq {tq} tk {tk} d {d} causal {causal}");
        let (out, lse) = q.attention(&k, &v, scale, causal);
        let (gq, gk, gv) = (q.to_device(dev), k.to_device(dev), v.to_device(dev));
        let (g_out, g_lse) = gq.attention(&gk, &gv, scale, causal);
        assert!(g_out.is_on_device() && g_lse.is_on_device(), "{what}");
        assert_close(&g_out, &out, 1e-4, &format!("{what}: output"));
        assert_close(&g_lse, &lse, 1e-4, &format!("{what}: log-sum-exp"));

        let want = q.attention_backward(&k, &v, &out, &lse, &grad, scale, causal);
        let got = gq.attention_backward(
            &gk,
            &gv,
            &g_out,
            &g_lse,
            &grad.to_device(dev),
            scale,
            causal,
        );
        for (name, g, w) in [
            ("dq", &got.0, &want.0),
            ("dk", &got.1, &want.1),
            ("dv", &got.2, &want.2),
        ] {
            assert!(g.is_on_device(), "{what}: {name} left the GPU");
            assert_close(g, w, 1e-3, &format!("{what}: {name}"));
        }
    }
}

/// `x` rounded to the nearest bfloat16 (ties to even), as the GPU does.
fn round_bf16(x: f32) -> f32 {
    let u = x.to_bits();
    f32::from_bits(u.wrapping_add(0x7fff + ((u >> 16) & 1)) & 0xffff_0000)
}

#[test]
fn bf16_tensor_core_matmul_matches_rounded_inputs() {
    if gpu().is_none() {
        return;
    }
    // A separate handle: the precision setting is per device, and the
    // other tests (sharing `gpu()`) expect FP32.
    let dev = Device::new(0).expect("GPU");
    assert!(dev.set_matmul_precision(MatmulPrecision::Bf16));
    let stored = |t: bool, r: usize, c: usize| if t { [c, r] } else { [r, c] };
    let mut seed = 5000;
    // 64- and 128-wide tiles with partial edges; k = 700 forces split-K on
    // the small outputs; batches; plain and transposed operands. (m, n
    // below 48 would stay in FP32 and are covered elsewhere.)
    for (m, n) in [(64, 64), (200, 70), (70, 260), (300, 300)] {
        for k in [40, 700] {
            for batch in [&[][..], &[3]] {
                for (ta, tb) in [(false, false), (true, false), (false, true)] {
                    seed += 2;
                    let mut sa = batch.to_vec();
                    sa.extend(stored(ta, m, k));
                    let mut sb = batch.to_vec();
                    sb.extend(stored(tb, k, n));
                    let (a, b) = (randn(&sa, seed), randn(&sb, seed + 1));
                    let mul = |a: &Tensor, b: &Tensor| match (ta, tb) {
                        (false, false) => a.matmul(b),
                        (true, false) => a.matmul_tn(b),
                        _ => a.matmul_nt(b),
                    };
                    let rounded = |t: &Tensor| {
                        Tensor::new(t.data().iter().map(|&x| round_bf16(x)).collect(), t.shape())
                    };
                    let want = mul(&rounded(&a), &rounded(&b));
                    let got = mul(&a.to_device(&dev), &b.to_device(&dev));
                    let what = format!(
                        "bf16 {sa:?}{} @ {sb:?}{}",
                        ["", "ᵀ"][ta as usize],
                        ["", "ᵀ"][tb as usize]
                    );
                    assert!(got.is_on_device(), "{what}");
                    // Same rounded inputs: only the FP32 summation order differs.
                    assert_close(&got, &want, 1e-4 * (k as f32).sqrt(), &what);
                    // And it really ran in bfloat16: unrounded FP32 differs.
                    let exact = mul(&a, &b);
                    let diff = got
                        .data()
                        .iter()
                        .zip(exact.data())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    assert!(diff > 1e-3, "{what}: no bf16 rounding visible ({diff})");
                }
            }
        }
    }
    // Back to FP32: exact again.
    assert!(dev.set_matmul_precision(MatmulPrecision::Fp32));
    let (a, b) = (randn(&[100, 90], 1), randn(&[90, 80], 2));
    assert_close(
        &a.to_device(&dev).matmul(&b.to_device(&dev)),
        &a.matmul(&b),
        1e-4,
        "fp32 again",
    );
}

/// Largest |got − want| relative to the largest |want|.
fn relative_error(got: &Tensor, want: &Tensor) -> f32 {
    assert_eq!(got.shape(), want.shape());
    let scale = want
        .data()
        .iter()
        .fold(0.0f32, |m, x| m.max(x.abs()))
        .max(1e-6);
    got.data()
        .iter()
        .zip(want.data())
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()))
        / scale
}

#[test]
fn bf16_tensor_core_attention_is_close_to_fp32() {
    if gpu().is_none() {
        return;
    }
    let dev = Device::new(0).expect("GPU");
    assert!(dev.set_matmul_precision(MatmulPrecision::Bf16));
    // Head size 64 (the tensor-core kernels): ragged lengths, a cache
    // offset, single-token decoding, several key blocks, causal or not.
    for (i, &(bh, tq, tk, causal)) in [
        (3, 70, 70, true),
        (2, 5, 77, true),
        (4, 1, 130, true),
        (2, 45, 61, false),
        (1, 200, 200, true),
    ]
    .iter()
    .enumerate()
    {
        let seed = 7000 + 10 * i as u64;
        let (q, k, v) = (
            randn(&[bh, tq, 64], seed),
            randn(&[bh, tk, 64], seed + 1),
            randn(&[bh, tk, 64], seed + 2),
        );
        let grad = randn(&[bh, tq, 64], seed + 3);
        let what = format!("bf16 attention bh {bh} tq {tq} tk {tk} causal {causal}");
        let (out, lse) = q.attention(&k, &v, 0.125, causal);
        let (gq, gk, gv) = (q.to_device(&dev), k.to_device(&dev), v.to_device(&dev));
        let (g_out, g_lse) = gq.attention(&gk, &gv, 0.125, causal);
        let want = q.attention_backward(&k, &v, &out, &lse, &grad, 0.125, causal);
        let got = gq.attention_backward(
            &gk,
            &gv,
            &g_out,
            &g_lse,
            &grad.to_device(&dev),
            0.125,
            causal,
        );
        for (name, g, w, tol) in [
            ("output", &g_out, &out, 2e-2),
            ("log-sum-exp", &g_lse, &lse, 1e-2),
            ("dq", &got.0, &want.0, 3e-2),
            ("dk", &got.1, &want.1, 3e-2),
            ("dv", &got.2, &want.2, 3e-2),
        ] {
            assert!(g.is_on_device(), "{what}: {name} left the GPU");
            let e = relative_error(g, w);
            assert!(e < tol, "{what}: {name} relative error {e}");
            // Rounding to bfloat16 must be visible: these are not the FP32 kernels.
            if name != "log-sum-exp" {
                assert!(e > 1e-5, "{what}: {name} matches FP32 exactly ({e})");
            }
        }
    }
}

#[test]
fn fused_layer_norm_matches_the_cpu() {
    let Some(dev) = gpu() else { return };
    // Ragged widths (narrower and wider than a warp) and row counts that
    // leave partial blocks of 8 rows and partial gradient chunks of 64.
    for (i, &(rows, dim)) in [(1, 5), (13, 33), (130, 384), (2048, 384), (70, 1000)]
        .iter()
        .enumerate()
    {
        let seed = 9000 + 10 * i as u64;
        let x = randn(&[rows, dim], seed).mul_scalar(3.0).add_scalar(1.5);
        let (g, b) = (randn(&[dim], seed + 1), randn(&[dim], seed + 2));
        let dy = randn(&[rows, dim], seed + 3);
        let what = format!("layer norm {rows}×{dim}");
        let (y, mean, rstd) = x.layer_norm(&g, &b, 1e-5);
        let on = |t: &Tensor| t.to_device(dev);
        let (gy, gmean, grstd) = on(&x).layer_norm(&on(&g), &on(&b), 1e-5);
        assert!(gy.is_on_device(), "{what}");
        assert_close(&gy, &y, 1e-4, &what);
        assert_close(&gmean, &mean, 1e-4, &what);
        assert_close(&grstd, &rstd, 1e-4, &what);
        let want = x.layer_norm_backward(&g, &mean, &rstd, &dy);
        let got = on(&x).layer_norm_backward(&on(&g), &gmean, &grstd, &on(&dy));
        assert!(got.0.is_on_device() && got.1.is_on_device(), "{what}");
        assert_close(&got.0, &want.0, 1e-4, &format!("{what} dx"));
        let tol = 1e-5 * rows as f32 + 1e-4;
        assert_close(&got.1, &want.1, tol, &format!("{what} dγ"));
        assert_close(&got.2, &want.2, tol, &format!("{what} dβ"));
    }
}

#[test]
fn fused_bias_gelu_matches_the_cpu() {
    let Some(dev) = gpu() else { return };
    for (i, &(rows, dim)) in [(1, 5), (13, 33), (2048, 1536)].iter().enumerate() {
        let seed = 9500 + 10 * i as u64;
        let x = randn(&[rows, dim], seed).mul_scalar(2.0);
        let (b, dy) = (randn(&[dim], seed + 1), randn(&[rows, dim], seed + 2));
        let what = format!("bias gelu {rows}×{dim}");
        let on = |t: &Tensor| t.to_device(dev);
        let y = on(&x).bias_gelu(&on(&b));
        assert!(y.is_on_device(), "{what}");
        assert_close(&y, &x.bias_gelu(&b), 1e-5, &what);
        let (want_dx, want_db) = x.bias_gelu_backward(&b, &dy);
        let (dx, db) = on(&x).bias_gelu_backward(&on(&b), &on(&dy));
        assert!(dx.is_on_device() && db.is_on_device(), "{what}");
        assert_close(&dx, &want_dx, 1e-5, &format!("{what} dx"));
        assert_close(
            &db,
            &want_db,
            1e-5 * rows as f32 + 1e-4,
            &format!("{what} db"),
        );
    }
}

#[test]
fn packed_attention_matches_the_cpu_in_fp32_and_bf16() {
    if gpu().is_none() {
        return;
    }
    // Its own handle, so BF16 does not leak into the other tests.
    let dev = Device::new(0).expect("GPU");
    for precision in [MatmulPrecision::Fp32, MatmulPrecision::Bf16] {
        assert!(dev.set_matmul_precision(precision));
        // Head sizes 64 (tensor cores under BF16) and 32, ragged lengths.
        for (i, &(n, t, heads, d, causal)) in [
            (2, 70, 3, 64, true),
            (1, 130, 2, 64, false),
            (2, 45, 4, 32, true),
            (1, 1, 6, 64, true),
        ]
        .iter()
        .enumerate()
        {
            let seed = 11_000 + 10 * i as u64;
            let qkv = randn(&[n, t, 3 * heads * d], seed);
            let grad = randn(&[n, t, heads * d], seed + 1);
            let scale = 1.0 / (d as f32).sqrt();
            let what = format!("{precision:?} packed n {n} t {t} heads {heads} d {d}");
            let (out, lse) = qkv.packed_attention(heads, scale, causal);
            let want = qkv.packed_attention_backward(heads, &out, &lse, &grad, scale, causal);
            let g = qkv.to_device(&dev);
            let (g_out, g_lse) = g.packed_attention(heads, scale, causal);
            let got = g.packed_attention_backward(
                heads,
                &g_out,
                &g_lse,
                &grad.to_device(&dev),
                scale,
                causal,
            );
            assert!(g_out.is_on_device() && got.is_on_device(), "{what}");
            let bf16 = precision == MatmulPrecision::Bf16 && d == 64;
            let tol = if bf16 { 3e-2 } else { 1e-4 };
            for (name, a, b) in [
                ("out", &g_out, &out),
                ("lse", &g_lse, &lse),
                ("dqkv", &got, &want),
            ] {
                let e = relative_error(a, b);
                assert!(e < tol, "{what}: {name} relative error {e}");
            }
        }
    }
}

#[test]
fn product_key_search_matches_the_cpu_exactly() {
    let Some(dev) = gpu() else { return };
    let cases = [
        (1, 1, 1),
        (3, 5, 5),
        (37, 7, 3),
        (10, 300, 17),
        (2048, 256, 32),
        (50, 1024, 64),
    ];
    for (i, &(rows, keys, k)) in cases.iter().enumerate() {
        let seed = 9500 + 10 * i as u64;
        let mut s1 = randn(&[rows, keys], seed);
        let s2 = randn(&[rows, keys], seed + 1);
        // Some NaNs, which rank last.
        s1.data_mut()[0] = f32::NAN;
        let want = s1.product_key_top_k(&s2, k);
        let got = s1.to_device(dev).product_key_top_k(&s2.to_device(dev), k);
        assert_eq!(got, want, "{rows}×{keys}, k {k}");
    }
    // Small integers: many equal sums, decided by the slot number.
    let mut rng = Rng::new(9600);
    let ints = |rng: &mut Rng| {
        let t = Tensor::randn(&[64, 32], 0.0, 2.0, rng);
        Tensor::new(t.data().iter().map(|v| v.round()).collect(), &[64, 32])
    };
    let (s1, s2) = (ints(&mut rng), ints(&mut rng));
    let want = s1.product_key_top_k(&s2, 16);
    assert_eq!(
        s1.to_device(dev).product_key_top_k(&s2.to_device(dev), 16),
        want
    );
    // Beyond the kernel's tables (keys > 1024) the CPU takes over.
    let (s1, s2) = (randn(&[2, 1100], 9700), randn(&[2, 1100], 9701));
    let want = s1.product_key_top_k(&s2, 8);
    assert_eq!(
        s1.to_device(dev).product_key_top_k(&s2.to_device(dev), 8),
        want
    );
}

#[test]
fn product_key_memory_trains_the_same_on_the_gpu() {
    let Some(dev) = gpu() else { return };
    use ferron::nn::ProductKeyMemory;
    let make = || ProductKeyMemory::new(48, 16, 32, 8, 4, &mut Rng::new(9800));
    let x = randn(&[2, 50, 48], 9801);
    let w = randn(&[2, 50, 48], 9802);
    let run = |m: &ProductKeyMemory, x: &Tensor, w: &Tensor| {
        let y = m.forward(&Var::constant(x.clone()));
        y.mul(&Var::constant(w.clone())).sum().backward();
        (y.value().to_host(), m.slot_hits())
    };
    let cpu = make();
    let (want, want_hits) = run(&cpu, &x, &w);
    let gpu_m = make();
    gpu_m.to_device(dev);
    let (got, got_hits) = run(&gpu_m, &x.to_device(dev), &w.to_device(dev));
    // Same slots read (the scores agree far beyond any near-tie here)...
    assert_eq!(got_hits, want_hits);
    // ...hence the same output and gradients.
    assert_close(&got, &want, 1e-4, "memory output");
    for (a, b) in gpu_m.parameters().iter().zip(cpu.parameters()) {
        let (ga, gb) = (a.grad().unwrap().to_host(), b.grad().unwrap());
        assert_close(&ga, &gb, 1e-3, "memory gradient");
    }
}

#[test]
fn row_operations_by_index_match_the_cpu() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::new(9900);
    let mut pick = |n: usize, rows: usize| -> Vec<usize> {
        (0..n)
            .map(|_| (rng.next_u64() % rows as u64) as usize)
            .collect()
    };
    // Widths below, at and above a warp; skewed and sparse destinations.
    for &(rows_a, rows_b, width, n) in &[(1, 1, 1, 1), (40, 9, 31, 300), (500, 1024, 128, 20000)] {
        let what = format!("{rows_a}/{rows_b} rows of {width}, {n} entries");
        let a = randn(&[rows_a, width], 9901);
        let b = randn(&[rows_b, width], 9902);
        let (ai, bi) = (pick(n, rows_a), pick(n, rows_b));
        let want = a.gather_dot(&ai, &b, &bi);
        let got = a.to_device(dev).gather_dot(&ai, &b.to_device(dev), &bi);
        assert!(got.is_on_device(), "{what}");
        assert_close(&got, &want, 1e-4, &format!("gather_dot {what}"));

        let w = randn(&[n], 9903);
        for rows in [rows_b, 100_000] {
            let dest = pick(n, rows);
            let want = a.scatter_weighted(&ai, &w, &dest, rows);
            let got = a
                .to_device(dev)
                .scatter_weighted(&ai, &w.to_device(dev), &dest, rows);
            assert!(got.is_on_device(), "{what}");
            assert_close(
                &got,
                &want,
                1e-4,
                &format!("scatter_weighted {what} into {rows}"),
            );
        }
    }
}
