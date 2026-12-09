use ferron_autograd::Var;
use ferron_optim::{Adam, Optimizer, Sgd};
use ferron_tensor::Tensor;

/// Minimizes `Σ (w − target)²` and returns the final parameter values.
fn minimize(make: impl FnOnce(Vec<Var>) -> Box<dyn Optimizer>, steps: usize) -> Vec<f32> {
    let target = Var::constant(Tensor::vector(&[3.0, -1.0, 0.5]));
    let w = Var::parameter(Tensor::zeros(&[3]));
    let mut opt = make(vec![w.clone()]);
    for _ in 0..steps {
        opt.zero_grad();
        let d = w.sub(&target);
        d.mul(&d).sum().backward();
        opt.step();
    }
    w.value().data().to_vec()
}

fn assert_near(got: &[f32], want: &[f32], tol: f32) {
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < tol, "got {got:?}, want {want:?}");
    }
}

#[test]
fn sgd_converges() {
    let w = minimize(|p| Box::new(Sgd::new(p, 0.1)), 100);
    assert_near(&w, &[3.0, -1.0, 0.5], 1e-4);
}

#[test]
fn sgd_with_momentum_converges() {
    let w = minimize(|p| Box::new(Sgd::new(p, 0.05).momentum(0.9)), 300);
    assert_near(&w, &[3.0, -1.0, 0.5], 1e-3);
}

#[test]
fn adam_converges() {
    let w = minimize(|p| Box::new(Adam::new(p, 0.1)), 500);
    assert_near(&w, &[3.0, -1.0, 0.5], 1e-2);
}

#[test]
fn weight_decay_shrinks_toward_zero() {
    let plain = minimize(|p| Box::new(Sgd::new(p, 0.1)), 200);
    let decayed = minimize(|p| Box::new(Sgd::new(p, 0.1).weight_decay(0.5)), 200);
    assert!(decayed[0].abs() < plain[0].abs());
}

#[test]
fn learning_rate_is_adjustable() {
    let mut opt = Adam::new(vec![], 0.1);
    opt.set_lr(0.01);
    assert_eq!(opt.lr(), 0.01);
}

#[test]
fn rmsprop_converges() {
    use ferron_optim::RmsProp;
    let w = minimize(|p| Box::new(RmsProp::new(p, 0.01)), 1500);
    assert_near(&w, &[3.0, -1.0, 0.5], 2e-2);
    let w = minimize(|p| Box::new(RmsProp::new(p, 0.005).momentum(0.9)), 1500);
    assert_near(&w, &[3.0, -1.0, 0.5], 2e-2);
}

#[test]
fn gradient_clipping() {
    use ferron_optim::{clip_grad_norm, clip_grad_value};
    let a = Var::parameter(Tensor::vector(&[3.0]));
    let b = Var::parameter(Tensor::vector(&[4.0]));
    let unused = Var::parameter(Tensor::vector(&[1.0]));
    let params = [a.clone(), b.clone(), unused];

    (&(&a * &a) + &(&b * &b)).sum().mul_scalar(0.5).backward(); // grads = (3, 4), norm 5
    let norm = clip_grad_norm(&params, 1.0);
    assert!((norm - 5.0).abs() < 1e-5);
    assert!((a.grad().unwrap().item() - 0.6).abs() < 1e-4);
    assert!((b.grad().unwrap().item() - 0.8).abs() < 1e-4);
    // already within the limit: unchanged
    assert!((clip_grad_norm(&params, 10.0) - 1.0).abs() < 1e-4);

    clip_grad_value(&params, 0.7);
    assert_eq!(b.grad().unwrap().item(), 0.7);
    assert!((a.grad().unwrap().item() - 0.6).abs() < 1e-4);
}

#[test]
fn schedules() {
    use ferron_optim::schedule::{
        CosineAnnealing, ExponentialDecay, LrSchedule, StepDecay, Warmup,
    };
    let close = |a: f32, b: f32| (a - b).abs() < 1e-7;

    let s = StepDecay::new(0.1, 10, 0.5);
    assert!(
        close(s.lr(0), 0.1)
            && close(s.lr(9), 0.1)
            && close(s.lr(10), 0.05)
            && close(s.lr(25), 0.025)
    );

    let e = ExponentialDecay::new(1.0, 0.9);
    assert!(close(e.lr(2), 0.81));

    let c = CosineAnnealing::new(1.0, 0.0, 100);
    assert!(
        close(c.lr(0), 1.0)
            && close(c.lr(50), 0.5)
            && close(c.lr(100), 0.0)
            && close(c.lr(500), 0.0)
    );

    let w = Warmup::new(4, StepDecay::new(0.4, 100, 0.1));
    assert!(close(w.lr(0), 0.1) && close(w.lr(3), 0.4) && close(w.lr(4), 0.4));

    let mut opt = Adam::new(vec![], 1.0);
    c.apply(&mut opt, 50);
    assert!(close(opt.lr(), 0.5));
}

#[test]
fn adam_resumes_exactly_from_saved_state() {
    // Loss Σ (w − 3)² over two parameters, one of which starts with no grad.
    let run = |steps: usize, resume_at: Option<usize>| -> Vec<f32> {
        let w = Var::parameter(Tensor::from_slice(&[0.0, 1.0, -2.0], &[3]));
        let mut opt = Adam::new(vec![w.clone()], 0.1).weight_decay(0.01);
        for i in 0..steps {
            if Some(i) == resume_at {
                // Save, rebuild the optimizer from scratch, restore.
                let (t, state) = opt.state();
                let state = state.to_vec();
                opt = Adam::new(vec![w.clone()], 0.1).weight_decay(0.01);
                opt.load_state(t, state);
            }
            opt.zero_grad();
            let d = w.add_scalar(-3.0);
            let loss = d.mul(&d).sum();
            loss.backward();
            opt.step();
        }
        w.value().data().to_vec()
    };
    assert_eq!(run(20, None), run(20, Some(7)));
}
