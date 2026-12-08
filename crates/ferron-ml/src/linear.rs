use ferron_tensor::{Tensor, linalg};

use crate::dims;

/// Ordinary least squares, or ridge regression when `alpha > 0`, solved in
/// closed form: `(XᵀX + αI) w = Xᵀy` on centered data, so the intercept is
/// never penalized.
///
/// ```
/// use ferron_ml::LinearRegression;
/// use ferron_tensor::Tensor;
///
/// let x = Tensor::from_slice(&[0., 1., 2., 3.], &[4, 1]);
/// let y = Tensor::vector(&[1., 3., 5., 7.]); // y = 2x + 1
/// let model = LinearRegression::new().fit(&x, &y);
/// assert!((model.coef().item() - 2.0).abs() < 1e-4);
/// assert!((model.intercept().item() - 1.0).abs() < 1e-4);
/// ```
#[derive(Clone, Debug)]
pub struct LinearRegression {
    alpha: f32,
    coef: Option<Tensor>,
    intercept: Option<Tensor>,
}

impl Default for LinearRegression {
    fn default() -> Self {
        Self::new()
    }
}

impl LinearRegression {
    /// Unregularized least squares.
    pub fn new() -> Self {
        Self {
            alpha: 0.0,
            coef: None,
            intercept: None,
        }
    }

    /// Ridge regression with L2 penalty `alpha`.
    pub fn ridge(alpha: f32) -> Self {
        assert!(alpha >= 0.0, "alpha must be non-negative");
        Self {
            alpha,
            ..Self::new()
        }
    }

    /// Fits `x` (`[n, d]`) to targets `y` (`[n]`, or `[n, k]` for several
    /// outputs at once).
    ///
    /// # Panics
    /// If `XᵀX` is singular and `alpha` is 0 (use [`ridge`](Self::ridge)).
    pub fn fit(mut self, x: &Tensor, y: &Tensor) -> Self {
        let (n, d) = dims(x, "LinearRegression");
        assert_eq!(y.shape()[0], n, "x and y have different sample counts");
        let x_mean = x.mean_axis(0, false);
        let y_mean = y.mean_axis(0, false);
        let xc = x.sub(&x_mean);
        let yc = y.sub(&y_mean);

        let gram = xc
            .t()
            .matmul(&xc)
            .add(&Tensor::eye(d).mul_scalar(self.alpha));
        let rhs = if y.ndim() == 1 {
            xc.t().matmul(&yc.unsqueeze(1)).squeeze(1)
        } else {
            xc.t().matmul(&yc)
        };
        let coef = linalg::solve(&gram, &rhs)
            .expect("XᵀX is singular (collinear features); use LinearRegression::ridge");
        let fitted_mean = if y.ndim() == 1 {
            Tensor::scalar(x_mean.dot(&coef))
        } else {
            x_mean.unsqueeze(0).matmul(&coef).squeeze(0)
        };
        self.intercept = Some(y_mean.sub(&fitted_mean));
        self.coef = Some(coef);
        self
    }

    /// Learned weights, `[d]` (or `[d, k]`).
    pub fn coef(&self) -> &Tensor {
        self.coef.as_ref().expect("model is not fitted")
    }

    /// Learned intercept (scalar, or `[k]`).
    pub fn intercept(&self) -> &Tensor {
        self.intercept.as_ref().expect("model is not fitted")
    }

    /// Predictions for `x`.
    pub fn predict(&self, x: &Tensor) -> Tensor {
        let coef = self.coef();
        let y = if coef.ndim() == 1 {
            x.matmul(&coef.unsqueeze(1)).squeeze(1)
        } else {
            x.matmul(coef)
        };
        y.add(self.intercept())
    }

    /// Coefficient of determination R² on `(x, y)`.
    pub fn score(&self, x: &Tensor, y: &Tensor) -> f32 {
        crate::metrics::r2_score(&self.predict(x), y)
    }
}

/// Multinomial logistic (softmax) regression trained by full-batch gradient
/// descent with optional L2 regularization. Works best on standardized
/// features (see `ferron_data::StandardScaler`).
#[derive(Clone, Debug)]
pub struct LogisticRegression {
    lr: f32,
    epochs: usize,
    l2: f32,
    weights: Option<Tensor>,
    bias: Option<Tensor>,
}

impl Default for LogisticRegression {
    fn default() -> Self {
        Self::new()
    }
}

impl LogisticRegression {
    /// Learning rate 0.5, 300 epochs, no regularization.
    pub fn new() -> Self {
        Self {
            lr: 0.5,
            epochs: 300,
            l2: 0.0,
            weights: None,
            bias: None,
        }
    }

    /// Gradient-descent step size.
    pub fn learning_rate(mut self, lr: f32) -> Self {
        self.lr = lr;
        self
    }

    /// Number of full passes over the data.
    pub fn epochs(mut self, epochs: usize) -> Self {
        self.epochs = epochs;
        self
    }

    /// L2 penalty on the weights.
    pub fn l2(mut self, l2: f32) -> Self {
        self.l2 = l2;
        self
    }

    /// Fits on `x` (`[n, d]`) with class labels `0..classes`.
    pub fn fit(mut self, x: &Tensor, labels: &[usize]) -> Self {
        let (n, d) = dims(x, "LogisticRegression");
        assert_eq!(labels.len(), n, "x and labels have different sample counts");
        let classes = labels.iter().max().map_or(1, |&m| m + 1).max(2);
        let mut onehot = Tensor::zeros(&[n, classes]);
        for (i, &l) in labels.iter().enumerate() {
            onehot.set(&[i, l], 1.0);
        }
        let mut w = Tensor::zeros(&[d, classes]);
        let mut b = Tensor::zeros(&[classes]);
        let xt = x.t();
        for _ in 0..self.epochs {
            let probs = x.matmul(&w).add(&b).softmax(-1);
            let err = probs.sub(&onehot).mul_scalar(1.0 / n as f32); // [n, c]
            let grad_w = xt.matmul(&err).add(&w.mul_scalar(self.l2));
            let grad_b = err.sum_axis(0, false);
            w = w.sub(&grad_w.mul_scalar(self.lr));
            b = b.sub(&grad_b.mul_scalar(self.lr));
        }
        self.weights = Some(w);
        self.bias = Some(b);
        self
    }

    /// Class probabilities, `[n, classes]`.
    pub fn predict_proba(&self, x: &Tensor) -> Tensor {
        let w = self.weights.as_ref().expect("model is not fitted");
        let b = self.bias.as_ref().expect("model is not fitted");
        x.matmul(w).add(b).softmax(-1)
    }

    /// Most likely class per sample.
    pub fn predict(&self, x: &Tensor) -> Vec<usize> {
        self.predict_proba(x).argmax_axis(-1)
    }
}
