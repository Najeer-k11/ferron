//! Learning-rate schedules.
//!
//! A schedule is a pure function from a step (or epoch) counter to a
//! learning rate, so it is trivial to test and to resume:
//!
//! ```
//! use ferron_optim::schedule::{CosineAnnealing, LrSchedule, Warmup};
//! use ferron_optim::{Adam, Optimizer};
//!
//! let schedule = Warmup::new(5, CosineAnnealing::new(1e-3, 1e-5, 100));
//! let mut opt = Adam::new(vec![], 1e-3);
//! for step in 0..=105 { // 5 warm-up steps + 100 cosine steps
//!     schedule.apply(&mut opt, step);
//!     // forward, backward, opt.step() …
//! }
//! assert!((opt.lr() - 1e-5).abs() < 1e-9);
//! ```

use std::f32::consts::PI;

use crate::Optimizer;

/// Maps a step counter to a learning rate.
pub trait LrSchedule {
    /// Learning rate at `step` (0-based).
    fn lr(&self, step: usize) -> f32;

    /// Sets the optimizer's learning rate for `step`.
    fn apply(&self, opt: &mut dyn Optimizer, step: usize) {
        opt.set_lr(self.lr(step));
    }
}

/// Multiplies the rate by `gamma` every `step_size` steps.
#[derive(Clone, Copy, Debug)]
pub struct StepDecay {
    base: f32,
    step_size: usize,
    gamma: f32,
}

impl StepDecay {
    /// `base · gamma^⌊step / step_size⌋`.
    pub fn new(base: f32, step_size: usize, gamma: f32) -> Self {
        assert!(step_size > 0, "step_size must be positive");
        Self {
            base,
            step_size,
            gamma,
        }
    }
}

impl LrSchedule for StepDecay {
    fn lr(&self, step: usize) -> f32 {
        self.base * self.gamma.powi((step / self.step_size) as i32)
    }
}

/// Multiplies the rate by `gamma` every step.
#[derive(Clone, Copy, Debug)]
pub struct ExponentialDecay {
    base: f32,
    gamma: f32,
}

impl ExponentialDecay {
    /// `base · gamma^step`.
    pub fn new(base: f32, gamma: f32) -> Self {
        Self { base, gamma }
    }
}

impl LrSchedule for ExponentialDecay {
    fn lr(&self, step: usize) -> f32 {
        self.base * self.gamma.powi(step as i32)
    }
}

/// Half-cosine decay from `base` to `min` over `total` steps, then `min`
/// (Loshchilov & Hutter, 2017).
#[derive(Clone, Copy, Debug)]
pub struct CosineAnnealing {
    base: f32,
    min: f32,
    total: usize,
}

impl CosineAnnealing {
    /// Decays from `base` to `min` over `total` steps.
    pub fn new(base: f32, min: f32, total: usize) -> Self {
        assert!(total > 0, "total must be positive");
        Self { base, min, total }
    }
}

impl LrSchedule for CosineAnnealing {
    fn lr(&self, step: usize) -> f32 {
        let t = step.min(self.total) as f32 / self.total as f32;
        self.min + 0.5 * (self.base - self.min) * (1.0 + (PI * t).cos())
    }
}

/// Linear warm-up from near zero to the inner schedule's starting rate over
/// `steps` steps, then the inner schedule (shifted to start after warm-up).
#[derive(Clone, Copy, Debug)]
pub struct Warmup<S> {
    steps: usize,
    inner: S,
}

impl<S: LrSchedule> Warmup<S> {
    /// Warm up for `steps` steps before following `inner`.
    pub fn new(steps: usize, inner: S) -> Self {
        Self { steps, inner }
    }
}

impl<S: LrSchedule> LrSchedule for Warmup<S> {
    fn lr(&self, step: usize) -> f32 {
        if step < self.steps {
            self.inner.lr(0) * (step + 1) as f32 / self.steps as f32
        } else {
            self.inner.lr(step - self.steps)
        }
    }
}
