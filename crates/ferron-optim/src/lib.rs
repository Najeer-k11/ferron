//! # ferron-optim
//!
//! Gradient-based optimizers. Each holds shared handles to the parameters it
//! updates; call [`Optimizer::zero_grad`], run `loss.backward()`, then
//! [`Optimizer::step`].

use ferron_autograd::Var;

pub mod clip;
mod rmsprop;
pub mod schedule;

pub use clip::{clip_grad_norm, clip_grad_norm_tensor, clip_grad_value};
pub use rmsprop::RmsProp;

use ferron_tensor::{StepRule, Tensor};

/// Applies `rule` to one parameter, creating its state (zeros, on the
/// parameter's device) on first use. Parameters without a gradient are
/// skipped.
pub(crate) fn step_param(p: &Var, rule: StepRule, state: &mut Vec<Tensor>) {
    let grad = p.grad_ref();
    let Some(g) = grad.as_ref() else { return };
    let mut value = p.value_mut();
    if state.len() != rule.state_len() {
        *state = (0..rule.state_len())
            .map(|_| Tensor::zeros_like(&value))
            .collect();
    }
    value.apply_step(rule, g, state);
}

/// Updates parameters from their accumulated gradients.
pub trait Optimizer {
    /// Applies one update to every parameter that has a gradient.
    fn step(&mut self);

    /// Clears the gradients of all managed parameters.
    fn zero_grad(&self);

    /// Current learning rate.
    fn lr(&self) -> f32;

    /// Changes the learning rate (e.g. for a schedule).
    fn set_lr(&mut self, lr: f32);
}

/// Stochastic gradient descent with optional momentum and L2 weight decay.
///
/// `v ← μ·v + (g + λ·w)`, `w ← w − η·v` (plain SGD when `μ = 0`).
pub struct Sgd {
    params: Vec<Var>,
    lr: f32,
    momentum: f32,
    weight_decay: f32,
    velocity: Vec<Vec<Tensor>>,
}

impl Sgd {
    /// Plain SGD with learning rate `lr`.
    pub fn new(params: Vec<Var>, lr: f32) -> Self {
        let velocity = (0..params.len()).map(|_| Vec::new()).collect();
        Self {
            params,
            lr,
            momentum: 0.0,
            weight_decay: 0.0,
            velocity,
        }
    }

    /// Sets the momentum factor `μ` (typically 0.9).
    pub fn momentum(mut self, momentum: f32) -> Self {
        self.momentum = momentum;
        self
    }

    /// Sets the L2 penalty `λ`.
    pub fn weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }
}

impl Optimizer for Sgd {
    fn step(&mut self) {
        let rule = StepRule::Sgd {
            lr: self.lr,
            momentum: self.momentum,
            weight_decay: self.weight_decay,
        };
        for (p, state) in self.params.iter().zip(&mut self.velocity) {
            step_param(p, rule, state);
        }
    }

    fn zero_grad(&self) {
        self.params.iter().for_each(Var::zero_grad);
    }

    fn lr(&self) -> f32 {
        self.lr
    }

    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}

/// Adam (Kingma & Ba, 2015) with bias correction and optional *decoupled*
/// weight decay (i.e. AdamW, Loshchilov & Hutter, 2019).
pub struct Adam {
    params: Vec<Var>,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    t: i32,
    state: Vec<Vec<Tensor>>,
}

impl Adam {
    /// Adam with the standard defaults `β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e-8`.
    pub fn new(params: Vec<Var>, lr: f32) -> Self {
        let n = params.len();
        Self {
            params,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            t: 0,
            state: (0..n).map(|_| Vec::new()).collect(),
        }
    }

    /// Sets the moment decay rates.
    pub fn betas(mut self, beta1: f32, beta2: f32) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    /// Sets the denominator epsilon.
    pub fn eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }

    /// Sets decoupled weight decay (AdamW).
    pub fn weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }
}

impl Optimizer for Adam {
    fn step(&mut self) {
        self.t += 1;
        let rule = StepRule::Adam {
            lr: self.lr,
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            weight_decay: self.weight_decay,
            bias_correction1: 1.0 - self.beta1.powi(self.t),
            bias_correction2: 1.0 - self.beta2.powi(self.t),
        };
        for (p, state) in self.params.iter().zip(&mut self.state) {
            step_param(p, rule, state);
        }
    }

    fn zero_grad(&self) {
        self.params.iter().for_each(Var::zero_grad);
    }

    fn lr(&self) -> f32 {
        self.lr
    }

    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}
