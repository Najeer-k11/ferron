//! # ferron-ml
//!
//! Classical machine learning on `ferron-tensor`, from scratch:
//!
//! | Model | Task |
//! |---|---|
//! | [`LinearRegression`] | least squares / ridge regression (closed form) |
//! | [`LogisticRegression`] | multinomial classification (gradient descent) |
//! | [`KMeans`] | clustering (k-means++ initialization) |
//! | [`Pca`] | dimensionality reduction (eigen-decomposition) |
//! | [`DecisionTreeClassifier`], [`DecisionTreeRegressor`] | CART trees |
//! | [`KNeighborsClassifier`] | k-nearest-neighbour voting |
//!
//! Inputs are `[samples, features]` tensors; class labels are `&[usize]`.

mod kmeans;
mod knn;
mod linear;
pub mod metrics;
mod pca;
mod tree;

pub use kmeans::KMeans;
pub use knn::KNeighborsClassifier;
pub use linear::{LinearRegression, LogisticRegression};
pub use pca::Pca;
pub use tree::{DecisionTreeClassifier, DecisionTreeRegressor};

use ferron_tensor::Tensor;

/// Asserts `x` is `[samples, features]` and returns both sizes.
pub(crate) fn dims(x: &Tensor, what: &str) -> (usize, usize) {
    assert_eq!(
        x.ndim(),
        2,
        "{what} expects a [samples, features] matrix, got shape {:?}",
        x.shape()
    );
    (x.shape()[0], x.shape()[1])
}

/// Squared Euclidean distances between every row of `a` (`[n, d]`) and
/// every row of `b` (`[m, d]`), as `[n, m]`, via `‖a‖² − 2a·b + ‖b‖²`.
pub(crate) fn squared_distances(a: &Tensor, b: &Tensor) -> Tensor {
    let a2 = a.mul(a).sum_axis(1, true); // [n, 1]
    let b2 = b.mul(b).sum_axis(1, false); // [m]
    a2.add(&b2)
        .sub(&a.matmul(&b.t()).mul_scalar(2.0))
        .map(|d| d.max(0.0))
}
