use ferron_autograd::Var;
use ferron_tensor::{Rng, Tensor, Window2d};

use crate::{Module, init};

/// 2-d convolution over NCHW inputs.
///
/// ```
/// use ferron_nn::{Conv2d, Module};
/// use ferron_autograd::Var;
/// use ferron_tensor::{Rng, Tensor};
///
/// let conv = Conv2d::new(3, 8, 3, &mut Rng::new(0)).padding(1);
/// let y = conv.forward(&Var::constant(Tensor::zeros(&[2, 3, 32, 32])));
/// assert_eq!(y.shape(), vec![2, 8, 32, 32]);
/// ```
pub struct Conv2d {
    /// Kernel weights, `[out_channels, in_channels, kh, kw]`.
    pub weight: Var,
    /// Optional bias, `[out_channels]`.
    pub bias: Option<Var>,
    stride: (usize, usize),
    padding: (usize, usize),
}

impl Conv2d {
    /// A square `kernel × kernel` convolution with stride 1, no padding,
    /// He-initialized weights and zero bias.
    pub fn new(in_channels: usize, out_channels: usize, kernel: usize, rng: &mut Rng) -> Self {
        let fan_in = in_channels * kernel * kernel;
        let weight =
            init::kaiming_uniform(&[out_channels, in_channels, kernel, kernel], fan_in, rng);
        Self {
            weight: Var::parameter(weight),
            bias: Some(Var::parameter(Tensor::zeros(&[out_channels]))),
            stride: (1, 1),
            padding: (0, 0),
        }
    }

    /// Sets the same stride in both directions.
    pub fn stride(mut self, stride: usize) -> Self {
        self.stride = (stride, stride);
        self
    }

    /// Sets the same zero padding in both directions
    /// (`padding = kernel / 2` keeps the spatial size at stride 1).
    pub fn padding(mut self, padding: usize) -> Self {
        self.padding = (padding, padding);
        self
    }

    /// Removes the bias term.
    pub fn without_bias(mut self) -> Self {
        self.bias = None;
        self
    }
}

impl Module for Conv2d {
    fn forward(&self, input: &Var) -> Var {
        input.conv2d(&self.weight, self.bias.as_ref(), self.stride, self.padding)
    }

    fn parameters(&self) -> Vec<Var> {
        std::iter::once(self.weight.clone())
            .chain(self.bias.clone())
            .collect()
    }
}

/// Max pooling over NCHW inputs.
#[derive(Debug, Clone, Copy)]
pub struct MaxPool2d(Window2d);

impl MaxPool2d {
    /// Non-overlapping `kernel × kernel` pooling (stride = kernel).
    pub fn new(kernel: usize) -> Self {
        Self(Window2d::square(kernel, kernel, 0))
    }

    /// Pooling with an explicit window.
    pub fn with_window(window: Window2d) -> Self {
        Self(window)
    }
}

impl Module for MaxPool2d {
    fn forward(&self, input: &Var) -> Var {
        input.max_pool2d(self.0)
    }
}

/// Average pooling over NCHW inputs.
#[derive(Debug, Clone, Copy)]
pub struct AvgPool2d(Window2d);

impl AvgPool2d {
    /// Non-overlapping `kernel × kernel` pooling (stride = kernel).
    pub fn new(kernel: usize) -> Self {
        Self(Window2d::square(kernel, kernel, 0))
    }

    /// Pooling with an explicit window.
    pub fn with_window(window: Window2d) -> Self {
        Self(window)
    }
}

impl Module for AvgPool2d {
    fn forward(&self, input: &Var) -> Var {
        input.avg_pool2d(self.0)
    }
}

/// Flattens everything but the batch dimension: `[N, …]` → `[N, ∏…]`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Flatten;

impl Module for Flatten {
    fn forward(&self, input: &Var) -> Var {
        let shape = input.shape();
        let n = shape.first().copied().unwrap_or(1);
        input.reshape(&[n, shape.iter().skip(1).product()])
    }
}
