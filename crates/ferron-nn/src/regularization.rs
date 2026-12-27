//! Layers whose behaviour depends on training vs. evaluation mode, and
//! normalization layers.

use std::cell::{Cell, RefCell};

use ferron_autograd::Var;
use ferron_tensor::{Rng, Tensor};

use crate::Module;

/// Randomly zeroes a fraction `p` of activations during training and scales
/// the survivors by `1 / (1 − p)` ("inverted dropout"), so evaluation needs
/// no rescaling. Acts as the identity in evaluation mode.
pub struct Dropout {
    p: f32,
    training: Cell<bool>,
    rng: RefCell<Rng>,
}

impl Dropout {
    /// Dropout with drop probability `p ∈ [0, 1)`; draws its own seed from `rng`.
    pub fn new(p: f32, rng: &mut Rng) -> Self {
        assert!(
            (0.0..1.0).contains(&p),
            "dropout probability must be in [0, 1)"
        );
        Self {
            p,
            training: Cell::new(true),
            rng: RefCell::new(Rng::new(rng.next_u64())),
        }
    }
}

impl Module for Dropout {
    fn forward(&self, input: &Var) -> Var {
        if !self.training.get() || self.p == 0.0 {
            return input.clone();
        }
        let scale = 1.0 / (1.0 - self.p);
        let mut rng = self.rng.borrow_mut();
        let shape = input.shape();
        let mask: Vec<f32> = (0..shape.iter().product())
            .map(|_| if rng.next_f32() < self.p { 0.0 } else { scale })
            .collect();
        let mask = Tensor::new(mask, &shape).to_device_of(&input.value());
        input.mul(&Var::constant(mask))
    }

    fn set_training(&self, training: bool) {
        self.training.set(training);
    }
}

/// Mean over several axes, keeping them as size-1 dimensions.
fn mean_over(x: &Var, axes: &[isize]) -> Var {
    axes.iter()
        .fold(x.clone(), |acc, &a| acc.mean_axis(a, true))
}

/// Batch normalization (Ioffe & Szegedy, 2015).
///
/// Training mode normalizes with the statistics of the current batch and
/// updates exponential running averages; evaluation mode uses the running
/// averages. Then applies a learned per-feature scale `γ` and shift `β`.
///
/// * [`BatchNorm::new_1d`] — inputs `[N, F]`, statistics over the batch.
/// * [`BatchNorm::new_2d`] — inputs `[N, C, H, W]`, statistics over batch
///   and spatial positions, per channel.
pub struct BatchNorm {
    /// Scale `γ`, `[F]`.
    pub gamma: Var,
    /// Shift `β`, `[F]`.
    pub beta: Var,
    running_mean: Var,
    running_var: Var,
    momentum: f32,
    eps: f32,
    spatial: bool,
    training: Cell<bool>,
}

impl BatchNorm {
    fn with_layout(features: usize, spatial: bool) -> Self {
        Self {
            gamma: Var::parameter(Tensor::ones(&[features])),
            beta: Var::parameter(Tensor::zeros(&[features])),
            running_mean: Var::constant(Tensor::zeros(&[features])),
            running_var: Var::constant(Tensor::ones(&[features])),
            momentum: 0.1,
            eps: 1e-5,
            spatial,
            training: Cell::new(true),
        }
    }

    /// Batch norm for `[N, features]` inputs.
    pub fn new_1d(features: usize) -> Self {
        Self::with_layout(features, false)
    }

    /// Batch norm for `[N, channels, H, W]` inputs.
    pub fn new_2d(channels: usize) -> Self {
        Self::with_layout(channels, true)
    }

    /// Weight of the newest batch in the running averages (default 0.1).
    pub fn momentum(mut self, momentum: f32) -> Self {
        self.momentum = momentum;
        self
    }

    /// The running mean.
    pub fn running_mean(&self) -> Tensor {
        self.running_mean.value().clone()
    }

    /// The running (unbiased) variance.
    pub fn running_var(&self) -> Tensor {
        self.running_var.value().clone()
    }

    /// Replaces the running mean and variance (e.g. when loading saved
    /// weights).
    ///
    /// # Panics
    /// If either is not `[features]`.
    pub fn set_running_stats(&self, mean: Tensor, var: Tensor) {
        let f = self.gamma.value().numel();
        assert!(
            mean.shape() == [f] && var.shape() == [f],
            "running statistics must be [{f}], got {:?} and {:?}",
            mean.shape(),
            var.shape()
        );
        self.running_mean.set_value(mean);
        self.running_var.set_value(var);
    }

    /// Whether the layer is in training mode (batch statistics).
    pub fn is_training(&self) -> bool {
        self.training.get()
    }

    fn update_running(stat: &Var, batch: &Tensor, momentum: f32) {
        // Tensor ops, so statistics stay on whatever device they live on.
        let batch = batch.reshape(stat.value().shape());
        let updated = stat
            .value()
            .mul_scalar(1.0 - momentum)
            .add(&batch.mul_scalar(momentum));
        stat.set_value(updated);
    }
}

impl Module for BatchNorm {
    fn forward(&self, input: &Var) -> Var {
        let shape = input.shape();
        let f = self.gamma.value().numel();
        let (axes, param_shape): (&[isize], Vec<usize>) = if self.spatial {
            assert!(
                shape.len() == 4 && shape[1] == f,
                "BatchNorm2d({f}) expects [N, {f}, H, W], got {shape:?}"
            );
            (&[0, 2, 3], vec![1, f, 1, 1])
        } else {
            assert!(
                shape.len() == 2 && shape[1] == f,
                "BatchNorm1d({f}) expects [N, {f}], got {shape:?}"
            );
            (&[0], vec![1, f])
        };

        let (centered, var) = if self.training.get() {
            let mean = mean_over(input, axes);
            let centered = input.sub(&mean);
            let var = mean_over(&centered.mul(&centered), axes);

            let n = shape.iter().product::<usize>() / f;
            let unbiased = n as f32 / (n.max(2) - 1) as f32;
            Self::update_running(&self.running_mean, &mean.value(), self.momentum);
            Self::update_running(
                &self.running_var,
                &var.value().mul_scalar(unbiased),
                self.momentum,
            );
            (centered, var)
        } else {
            let mean = Var::constant(self.running_mean.value().reshape(&param_shape));
            let var = Var::constant(self.running_var.value().reshape(&param_shape));
            (input.sub(&mean), var)
        };

        let normalized = centered.div(&var.add_scalar(self.eps).sqrt());
        normalized
            .mul(&self.gamma.reshape(&param_shape))
            .add(&self.beta.reshape(&param_shape))
    }

    fn parameters(&self) -> Vec<Var> {
        vec![self.gamma.clone(), self.beta.clone()]
    }

    fn buffers(&self) -> Vec<Var> {
        vec![self.running_mean.clone(), self.running_var.clone()]
    }

    fn set_training(&self, training: bool) {
        self.training.set(training);
    }
}

/// Layer normalization (Ba et al., 2016): normalizes each sample over its
/// last dimension, then applies a learned scale and shift. Behaves the same
/// in training and evaluation — the standard choice for transformers.
pub struct LayerNorm {
    /// Scale `γ`, `[D]`.
    pub gamma: Var,
    /// Shift `β`, `[D]`.
    pub beta: Var,
    eps: f32,
}

impl LayerNorm {
    /// Layer norm over a last dimension of size `dim`.
    pub fn new(dim: usize) -> Self {
        Self {
            gamma: Var::parameter(Tensor::ones(&[dim])),
            beta: Var::parameter(Tensor::zeros(&[dim])),
            eps: 1e-5,
        }
    }
}

impl Module for LayerNorm {
    /// One fused operation each way (a single kernel per direction on a
    /// GPU; see [`Tensor::layer_norm`]).
    fn forward(&self, input: &Var) -> Var {
        let (out, mean, rstd) =
            input
                .value()
                .layer_norm(&self.gamma.value(), &self.beta.value(), self.eps);
        Var::from_op(
            "layer_norm",
            out,
            vec![input.clone(), self.gamma.clone(), self.beta.clone()],
            move |g, p, _| {
                let (dx, dg, db) = p[0]
                    .value()
                    .layer_norm_backward(&p[1].value(), &mean, &rstd, g);
                vec![Some(dx), Some(dg), Some(db)]
            },
        )
    }

    fn parameters(&self) -> Vec<Var> {
        vec![self.gamma.clone(), self.beta.clone()]
    }
}
