use ferron_tensor::{Tensor, linalg};

use crate::dims;

/// Principal component analysis via eigen-decomposition of the covariance
/// matrix.
#[derive(Clone, Debug)]
pub struct Pca {
    n_components: usize,
    mean: Option<Tensor>,
    components: Option<Tensor>,
    explained_variance: Option<Tensor>,
    total_variance: f32,
}

impl Pca {
    /// Keeps the top `n_components` directions of variance.
    pub fn new(n_components: usize) -> Self {
        assert!(n_components > 0, "n_components must be positive");
        Self {
            n_components,
            mean: None,
            components: None,
            explained_variance: None,
            total_variance: 0.0,
        }
    }

    /// Learns the components from `x` (`[n, d]`).
    pub fn fit(mut self, x: &Tensor) -> Self {
        let (n, d) = dims(x, "Pca");
        assert!(n >= 2, "PCA needs at least 2 samples");
        assert!(
            self.n_components <= d,
            "n_components {} exceeds {d} features",
            self.n_components
        );
        let mean = x.mean_axis(0, false);
        let xc = x.sub(&mean);
        let cov = xc.t().matmul(&xc).mul_scalar(1.0 / (n - 1) as f32);
        let (values, vectors) = linalg::eigh(&cov);
        let k = self.n_components;
        self.total_variance = values.data().iter().map(|v| v.max(0.0)).sum();
        self.explained_variance = Some(values.narrow(0, 0, k).map(|v| v.max(0.0)));
        // eigenvectors are columns; store components as rows: [k, d]
        self.components = Some(vectors.narrow(1, 0, k).t());
        self.mean = Some(mean);
        self
    }

    /// Principal axes as rows, `[k, d]` (unit length, orthogonal).
    pub fn components(&self) -> &Tensor {
        self.components.as_ref().expect("model is not fitted")
    }

    /// Variance along each kept component.
    pub fn explained_variance(&self) -> &Tensor {
        self.explained_variance
            .as_ref()
            .expect("model is not fitted")
    }

    /// Fraction of total variance captured by each kept component.
    pub fn explained_variance_ratio(&self) -> Tensor {
        self.explained_variance()
            .mul_scalar(1.0 / self.total_variance.max(f32::MIN_POSITIVE))
    }

    /// Projects `x` onto the components: `[n, d]` → `[n, k]`.
    pub fn transform(&self, x: &Tensor) -> Tensor {
        let mean = self.mean.as_ref().expect("model is not fitted");
        x.sub(mean).matmul(&self.components().t())
    }

    /// Maps projected data back to feature space: `[n, k]` → `[n, d]`.
    pub fn inverse_transform(&self, z: &Tensor) -> Tensor {
        let mean = self.mean.as_ref().expect("model is not fitted");
        z.matmul(self.components()).add(mean)
    }
}
