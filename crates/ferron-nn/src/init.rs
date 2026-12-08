//! Weight initialization schemes.

use ferron_tensor::{Rng, Tensor};

/// Uniform values in `[-bound, bound)`.
pub fn uniform(shape: &[usize], bound: f32, rng: &mut Rng) -> Tensor {
    Tensor::rand(shape, -bound, bound, rng)
}

/// Glorot/Xavier uniform: keeps activation variance stable for tanh/sigmoid
/// networks. `bound = √(6 / (fan_in + fan_out))`.
pub fn xavier_uniform(shape: &[usize], fan_in: usize, fan_out: usize, rng: &mut Rng) -> Tensor {
    uniform(shape, (6.0 / (fan_in + fan_out) as f32).sqrt(), rng)
}

/// He/Kaiming uniform for ReLU networks. `bound = √(6 / fan_in)`.
pub fn kaiming_uniform(shape: &[usize], fan_in: usize, rng: &mut Rng) -> Tensor {
    uniform(shape, (6.0 / fan_in as f32).sqrt(), rng)
}

/// He/Kaiming normal for ReLU networks. `std = √(2 / fan_in)`.
pub fn kaiming_normal(shape: &[usize], fan_in: usize, rng: &mut Rng) -> Tensor {
    Tensor::randn(shape, 0.0, (2.0 / fan_in as f32).sqrt(), rng)
}
