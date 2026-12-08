//! Every differentiable op is verified against finite differences.

use ferron_autograd::{Var, gradcheck, no_grad};
use ferron_tensor::{Rng, Tensor};

const EPS: f32 = 1e-2;
const TOL: f32 = 2e-2;

fn randn(shape: &[usize], seed: u64) -> Tensor {
    Tensor::randn(shape, 0.0, 1.0, &mut Rng::new(seed))
}

fn positive(shape: &[usize], seed: u64) -> Tensor {
    Tensor::rand(shape, 0.5, 2.0, &mut Rng::new(seed))
}

/// Contracts an output with fixed random weights, so that every output
/// element contributes a distinct amount to the checked scalar (a plain sum
/// would make e.g. the softmax gradient trivially zero).
fn project(out: &Var) -> Var {
    let w = randn(&out.shape(), 999);
    out.mul(&Var::constant(w)).sum()
}

fn check(inputs: &[Tensor], f: impl Fn(&[Var]) -> Var) {
    gradcheck(|v| project(&f(v)), inputs, EPS, TOL).unwrap();
}

#[test]
fn add_sub_mul_div_with_broadcasting() {
    let inputs = [randn(&[3, 4], 1), randn(&[4], 2)];
    check(&inputs, |v| v[0].add(&v[1]));
    check(&inputs, |v| v[0].sub(&v[1]));
    check(&inputs, |v| v[0].mul(&v[1]));
    check(&[randn(&[3, 4], 1), positive(&[3, 1], 2)], |v| {
        v[0].div(&v[1])
    });
}

#[test]
fn scalar_ops_and_operators() {
    let x = [randn(&[2, 3], 3)];
    check(&x, |v| &(&v[0] * 3.0) + 1.5);
    check(&x, |v| &(2.0 - &v[0]) / 4.0);
    check(&x, |v| -&v[0]);
    check(&[positive(&[2, 3], 4)], |v| 1.0 / &v[0]);
}

#[test]
fn matmul_plain_and_batched() {
    check(&[randn(&[3, 4], 5), randn(&[4, 2], 6)], |v| {
        v[0].matmul(&v[1])
    });
    // batch of matrices times one shared matrix: rhs grad sums over the batch
    check(&[randn(&[2, 3, 4], 7), randn(&[4, 5], 8)], |v| {
        v[0].matmul(&v[1])
    });
    check(&[randn(&[2, 3, 4], 9), randn(&[2, 4, 2], 10)], |v| {
        v[0].matmul(&v[1])
    });
    check(&[randn(&[2, 3, 4], 14), randn(&[5, 4], 15)], |v| {
        v[0].matmul_nt(&v[1])
    });
    check(&[randn(&[2, 3, 4], 16), randn(&[2, 5, 4], 17)], |v| {
        v[0].matmul_nt(&v[1])
    });
}

#[test]
fn elementwise_math() {
    let x = [randn(&[3, 3], 11)];
    check(&x, |v| v[0].exp());
    check(&x, |v| v[0].sigmoid());
    check(&x, |v| v[0].tanh());
    check(&x, |v| v[0].gelu());
    check(&[randn(&[4, 4], 13).mul_scalar(4.0)], |v| v[0].gelu());
    let p = [positive(&[3, 3], 12)];
    check(&p, |v| v[0].ln());
    check(&p, |v| v[0].sqrt());
    check(&p, |v| v[0].powf(2.5));
}

#[test]
fn relu_away_from_the_kink() {
    let x = randn(&[4, 4], 13).map(|v| if v.abs() < 0.1 { v.signum() * 0.5 } else { v });
    check(&[x], |v| v[0].relu());
}

#[test]
fn reductions() {
    let x = [randn(&[2, 3, 4], 14)];
    check(&x, |v| v[0].sum());
    check(&x, |v| v[0].mean());
    check(&x, |v| v[0].sum_axis(1, false));
    check(&x, |v| v[0].sum_axis(-1, true));
    check(&x, |v| v[0].mean_axis(0, false));
}

#[test]
fn softmax_family() {
    let x = [randn(&[3, 5], 15)];
    check(&x, |v| v[0].softmax(-1));
    check(&x, |v| v[0].log_softmax(-1));
    check(&x, |v| v[0].log_softmax(0));
}

#[test]
fn shape_ops() {
    let x = [randn(&[2, 3, 4], 16)];
    check(&x, |v| v[0].reshape(&[6, 4]));
    check(&x, |v| v[0].permute(&[2, 0, 1]));
    check(&x, |v| v[0].t());
    check(&[randn(&[5, 3], 17)], |v| v[0].select_rows(&[4, 0, 4, 2]));
}

#[test]
fn two_layer_network_end_to_end() {
    let inputs = [
        randn(&[8, 3], 20), // x
        randn(&[3, 6], 21), // w1
        randn(&[6], 22),    // b1
        randn(&[6, 4], 23), // w2
    ];
    check(&inputs, |v| {
        let h = v[0].matmul(&v[1]).add(&v[2]).tanh();
        h.matmul(&v[3]).log_softmax(-1)
    });
}

#[test]
fn reused_values_accumulate_gradients() {
    let x = Var::parameter(Tensor::vector(&[3.0]));
    let y = &(&x * &x) + &x; // y = x² + x, dy/dx = 2x + 1
    y.sum().backward();
    assert_eq!(x.grad().unwrap().data(), &[7.0]);
}

#[test]
fn leaf_gradients_accumulate_across_backward_calls() {
    let x = Var::parameter(Tensor::vector(&[2.0]));
    let y = (&x * 5.0).sum();
    y.backward();
    y.backward();
    assert_eq!(x.grad().unwrap().data(), &[10.0]);
    x.zero_grad();
    assert!(x.grad().is_none());
}

#[test]
fn no_grad_and_detach_cut_the_graph() {
    let x = Var::parameter(Tensor::vector(&[1.0, 2.0]));
    let y = no_grad(|| &x * 2.0);
    assert!(!y.requires_grad());
    assert!(!x.detach().requires_grad());
    assert!((&x * 2.0).requires_grad());
}

#[test]
fn deep_graphs_do_not_overflow_the_stack() {
    let x = Var::parameter(Tensor::scalar(1.0));
    let mut y = x.clone();
    for _ in 0..100_000 {
        y = &y + 0.0;
    }
    y.backward();
    assert_eq!(x.grad().unwrap().item(), 1.0);
}

#[test]
fn convolution_and_pooling() {
    use ferron_tensor::Window2d;
    let inputs = [
        randn(&[2, 2, 5, 5], 30),
        randn(&[3, 2, 3, 3], 31),
        randn(&[3], 32),
    ];
    check(&inputs, |v| v[0].conv2d(&v[1], Some(&v[2]), (1, 1), (1, 1)));
    check(&inputs, |v| v[0].conv2d(&v[1], Some(&v[2]), (2, 2), (0, 0)));
    // distinct values so the max in each window is unambiguous
    let mut rng = Rng::new(33);
    let mut distinct = Tensor::arange(2 * 2 * 4 * 4)
        .reshape(&[2, 2, 4, 4])
        .mul_scalar(0.1);
    rng.shuffle(distinct.data_mut());
    check(&[distinct], |v| v[0].max_pool2d(Window2d::square(2, 2, 0)));
    check(&[randn(&[1, 2, 5, 5], 34)], |v| {
        v[0].avg_pool2d(Window2d::square(3, 2, 1))
    });
}

#[test]
fn narrow_concat_stack() {
    let x = [randn(&[2, 5, 3], 40)];
    check(&x, |v| v[0].narrow(1, 1, 3));
    let parts = [randn(&[2, 1, 3], 41), randn(&[2, 4, 3], 42)];
    check(&parts, |v| Var::concat(&[v[0].clone(), v[1].clone()], 1));
    let same = [randn(&[2, 3], 43), randn(&[2, 3], 44)];
    check(&same, |v| {
        Var::stack(&[v[0].clone(), v[1].clone(), v[0].clone()], 0)
    });
}
