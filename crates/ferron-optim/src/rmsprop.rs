use ferron_autograd::Var;

use ferron_tensor::{StepRule, Tensor};

use crate::{Optimizer, step_param};

/// RMSprop (Hinton, 2012): divides each step by a running RMS of recent
/// gradients, with optional momentum and L2 weight decay.
///
/// `s ← α·s + (1 − α)·g²`, `b ← μ·b + g / (√s + ε)`, `w ← w − η·b`.
pub struct RmsProp {
    params: Vec<Var>,
    lr: f32,
    alpha: f32,
    eps: f32,
    momentum: f32,
    weight_decay: f32,
    state: Vec<Vec<Tensor>>,
}

impl RmsProp {
    /// RMSprop with `α = 0.99`, `ε = 1e-8`, no momentum.
    pub fn new(params: Vec<Var>, lr: f32) -> Self {
        let n = params.len();
        Self {
            params,
            lr,
            alpha: 0.99,
            eps: 1e-8,
            momentum: 0.0,
            weight_decay: 0.0,
            state: (0..n).map(|_| Vec::new()).collect(),
        }
    }

    /// Decay rate `α` of the squared-gradient average.
    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    /// Denominator epsilon.
    pub fn eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }

    /// Momentum factor `μ`.
    pub fn momentum(mut self, momentum: f32) -> Self {
        self.momentum = momentum;
        self
    }

    /// L2 penalty added to the gradient.
    pub fn weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }
}

impl Optimizer for RmsProp {
    fn step(&mut self) {
        let rule = StepRule::RmsProp {
            lr: self.lr,
            alpha: self.alpha,
            eps: self.eps,
            momentum: self.momentum,
            weight_decay: self.weight_decay,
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
