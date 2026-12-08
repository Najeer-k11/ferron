//! Common preprocessing steps.

use ferron_tensor::{Rng, Tensor};

/// Randomly splits `0..n` into `(train, test)` index sets, with
/// `round(n · test_fraction)` test samples.
pub fn train_test_split(n: usize, test_fraction: f32, rng: &mut Rng) -> (Vec<usize>, Vec<usize>) {
    assert!(
        (0.0..=1.0).contains(&test_fraction),
        "test_fraction must be in [0, 1]"
    );
    let mut order = rng.permutation(n);
    let n_test = (n as f32 * test_fraction).round() as usize;
    let train = order.split_off(n_test);
    (train, order)
}

/// One-hot encodes class ids: `[N]` → `[N, classes]`.
pub fn one_hot(labels: &[usize], classes: usize) -> Tensor {
    let mut t = Tensor::zeros(&[labels.len(), classes]);
    for (i, &l) in labels.iter().enumerate() {
        assert!(l < classes, "label {l} out of range for {classes} classes");
        t.data_mut()[i * classes + l] = 1.0;
    }
    t
}

/// Standardizes features to zero mean and unit variance, using statistics
/// computed over the sample (first) axis of the training data.
#[derive(Clone, Debug)]
pub struct StandardScaler {
    /// Per-feature mean.
    pub mean: Tensor,
    /// Per-feature standard deviation (constant features get 1).
    pub std: Tensor,
}

impl StandardScaler {
    /// Learns the mean and standard deviation of `x` (`[N, …]`).
    pub fn fit(x: &Tensor) -> Self {
        let mean = x.mean_axis(0, false);
        let centered = x.sub(&mean);
        let var = centered.mul(&centered).mean_axis(0, false);
        let std = var.map(|v| if v > 1e-12 { v.sqrt() } else { 1.0 });
        Self { mean, std }
    }

    /// `(x − mean) / std`.
    pub fn transform(&self, x: &Tensor) -> Tensor {
        x.sub(&self.mean).div(&self.std)
    }

    /// `x · std + mean`.
    pub fn inverse_transform(&self, x: &Tensor) -> Tensor {
        x.mul(&self.std).add(&self.mean)
    }

    /// Fits on `x` and returns the scaler with the transformed data.
    pub fn fit_transform(x: &Tensor) -> (Self, Tensor) {
        let s = Self::fit(x);
        let t = s.transform(x);
        (s, t)
    }
}
