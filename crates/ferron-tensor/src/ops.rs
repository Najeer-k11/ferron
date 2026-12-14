//! Element-wise arithmetic and math functions, with broadcasting.

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::device::{BinaryOp, DeviceOp, UnaryOp, placement};
use crate::shape::{broadcast_shape, broadcast_strides, for_each_run2, numel};
use crate::storage;
use crate::tensor::Tensor;

impl Tensor {
    /// Applies `f` to every element.
    pub fn map(&self, f: impl Fn(f32) -> f32) -> Tensor {
        Tensor {
            data: storage::collect(self.numel(), self.data().iter().map(|&x| f(x))),
            shape: self.shape.clone(),
            device: None,
        }
    }

    /// Combines two tensors element-wise with broadcasting.
    ///
    /// # Panics
    /// If the shapes cannot be broadcast together.
    pub fn zip_with(&self, other: &Tensor, f: impl Fn(f32, f32) -> f32) -> Tensor {
        if self.shape == other.shape {
            return Tensor {
                data: storage::collect(
                    self.numel(),
                    self.data().iter().zip(other.data()).map(|(&a, &b)| f(a, b)),
                ),
                shape: self.shape.clone(),
                device: None,
            };
        }
        let shape = broadcast_shape(&self.shape, &other.shape).unwrap_or_else(|| {
            panic!(
                "shapes {:?} and {:?} cannot be broadcast together",
                self.shape, other.shape
            )
        });
        let sa = broadcast_strides(&self.shape, &shape);
        let sb = broadcast_strides(&other.shape, &shape);
        let mut data = storage::with_capacity(numel(&shape));
        let (x, y) = (self.data(), other.data());
        for_each_run2(&shape, &sa, &sb, |r| match (r.step_a, r.step_b) {
            (1, 1) => data.extend(
                x[r.a..r.a + r.len]
                    .iter()
                    .zip(&y[r.b..r.b + r.len])
                    .map(|(&p, &q)| f(p, q)),
            ),
            (1, 0) => {
                let q = y[r.b];
                data.extend(x[r.a..r.a + r.len].iter().map(|&p| f(p, q)));
            }
            (0, 1) => {
                let p = x[r.a];
                data.extend(y[r.b..r.b + r.len].iter().map(|&q| f(p, q)));
            }
            (sa, sb) => data.extend((0..r.len).map(|j| f(x[r.a + j * sa], y[r.b + j * sb]))),
        });
        Tensor {
            data,
            shape,
            device: None,
        }
    }

    /// Element-wise sum (broadcasting).
    pub fn add(&self, other: &Tensor) -> Tensor {
        self.device_binary(other, BinaryOp::Add)
            .unwrap_or_else(|| self.zip_with(other, |a, b| a + b))
    }

    /// Element-wise difference (broadcasting).
    pub fn sub(&self, other: &Tensor) -> Tensor {
        self.device_binary(other, BinaryOp::Sub)
            .unwrap_or_else(|| self.zip_with(other, |a, b| a - b))
    }

    /// Element-wise product (broadcasting).
    pub fn mul(&self, other: &Tensor) -> Tensor {
        self.device_binary(other, BinaryOp::Mul)
            .unwrap_or_else(|| self.zip_with(other, |a, b| a * b))
    }

    /// Element-wise quotient (broadcasting).
    pub fn div(&self, other: &Tensor) -> Tensor {
        self.device_binary(other, BinaryOp::Div)
            .unwrap_or_else(|| self.zip_with(other, |a, b| a / b))
    }

    /// Adds a scalar to every element.
    pub fn add_scalar(&self, s: f32) -> Tensor {
        self.device_unary(UnaryOp::AddScalar(s))
            .unwrap_or_else(|| self.map(|x| x + s))
    }

    /// Multiplies every element by a scalar.
    pub fn mul_scalar(&self, s: f32) -> Tensor {
        self.device_unary(UnaryOp::MulScalar(s))
            .unwrap_or_else(|| self.map(|x| x * s))
    }

    /// Negation.
    pub fn neg(&self) -> Tensor {
        self.device_unary(UnaryOp::Neg)
            .unwrap_or_else(|| self.map(|x| -x))
    }

    /// Raises every element to the power `p`.
    pub fn powf(&self, p: f32) -> Tensor {
        self.device_unary(UnaryOp::Powf(p))
            .unwrap_or_else(|| self.map(|x| x.powf(p)))
    }

    /// `e^x`.
    pub fn exp(&self) -> Tensor {
        self.device_unary(UnaryOp::Exp)
            .unwrap_or_else(|| self.map(f32::exp))
    }

    /// Natural logarithm.
    pub fn ln(&self) -> Tensor {
        self.device_unary(UnaryOp::Ln)
            .unwrap_or_else(|| self.map(f32::ln))
    }

    /// Square root.
    pub fn sqrt(&self) -> Tensor {
        self.device_unary(UnaryOp::Sqrt)
            .unwrap_or_else(|| self.map(f32::sqrt))
    }

    /// Absolute value.
    pub fn abs(&self) -> Tensor {
        self.device_unary(UnaryOp::Abs)
            .unwrap_or_else(|| self.map(f32::abs))
    }

    /// Clamps every element into `[low, high]`.
    pub fn clamp(&self, low: f32, high: f32) -> Tensor {
        self.device_unary(UnaryOp::Clamp(low, high))
            .unwrap_or_else(|| self.map(|x| x.clamp(low, high)))
    }

    /// `max(x, 0)`.
    pub fn relu(&self) -> Tensor {
        self.device_unary(UnaryOp::Relu)
            .unwrap_or_else(|| self.map(|x| x.max(0.0)))
    }

    /// Logistic sigmoid `1 / (1 + e^-x)`, computed without overflow.
    pub fn sigmoid(&self) -> Tensor {
        self.device_unary(UnaryOp::Sigmoid)
            .unwrap_or_else(|| self.map(sigmoid))
    }

    /// Hyperbolic tangent.
    pub fn tanh(&self) -> Tensor {
        self.device_unary(UnaryOp::Tanh)
            .unwrap_or_else(|| self.map(f32::tanh))
    }

    /// Gaussian error linear unit, tanh approximation (as in GPT-2):
    /// `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`.
    pub fn gelu(&self) -> Tensor {
        self.device_unary(UnaryOp::Gelu)
            .unwrap_or_else(|| self.map(gelu))
    }
}

impl Tensor {
    /// Backward of ReLU: `self` (the upstream gradient) where `input > 0`,
    /// else 0.
    pub fn relu_backward(&self, input: &Tensor) -> Tensor {
        self.device_binary(input, BinaryOp::ReluBackward)
            .unwrap_or_else(|| self.zip_with(input, |g, x| if x > 0.0 { g } else { 0.0 }))
    }

    /// Backward of sigmoid given its output `s`: `self · s · (1 − s)`.
    pub fn sigmoid_backward(&self, output: &Tensor) -> Tensor {
        self.device_binary(output, BinaryOp::SigmoidBackward)
            .unwrap_or_else(|| self.zip_with(output, |g, s| g * s * (1.0 - s)))
    }

    /// Backward of tanh given its output `t`: `self · (1 − t²)`.
    pub fn tanh_backward(&self, output: &Tensor) -> Tensor {
        self.device_binary(output, BinaryOp::TanhBackward)
            .unwrap_or_else(|| self.zip_with(output, |g, t| g * (1.0 - t * t)))
    }

    /// Backward of [`gelu`](Tensor::gelu) given its input `x`: `self · gelu′(x)`.
    pub fn gelu_backward(&self, input: &Tensor) -> Tensor {
        self.device_binary(input, BinaryOp::GeluBackward)
            .unwrap_or_else(|| self.zip_with(input, |g, x| g * gelu_grad(x)))
    }
}

impl Tensor {
    /// `gelu(self + bias)` with `bias` (the size of the last dimension)
    /// broadcast over the rows: a linear layer's bias add and GELU as one
    /// pass over the activations.
    ///
    /// # Panics
    /// If `self` has no dimensions or `bias` is not `[last dimension]`.
    pub fn bias_gelu(&self, bias: &Tensor) -> Tensor {
        let (rows, dim) = bias_geometry(self, bias);
        self.device_bias_gelu(bias, None, rows, dim)
            .unwrap_or_else(|| {
                let b = bias.data();
                let x = self.data();
                let out = (0..rows * dim).map(|i| gelu(x[i] + b[i % dim])).collect();
                Tensor::new(out, self.shape())
            })
    }

    /// Gradients `(dx, dbias)` of [`bias_gelu`](Self::bias_gelu) at input
    /// `self`, given the output gradient `grad`.
    pub fn bias_gelu_backward(&self, bias: &Tensor, grad: &Tensor) -> (Tensor, Tensor) {
        let (rows, dim) = bias_geometry(self, bias);
        assert_eq!(
            grad.shape(),
            self.shape(),
            "bias_gelu_backward: gradient shape"
        );
        let dx = self
            .device_bias_gelu(bias, Some(grad), rows, dim)
            .unwrap_or_else(|| {
                let (x, b, g) = (self.data(), bias.data(), grad.data());
                let out = (0..rows * dim)
                    .map(|i| g[i] * gelu_grad(x[i] + b[i % dim]))
                    .collect();
                Tensor::new(out, self.shape())
            });
        let db = dx.sum_to_shape(&[dim]);
        (dx, db)
    }

    fn device_bias_gelu(
        &self,
        bias: &Tensor,
        grad: Option<&Tensor>,
        rows: usize,
        dim: usize,
    ) -> Option<Tensor> {
        if rows * dim == 0 {
            return None;
        }
        let mut all = vec![self, bias];
        all.extend(grad);
        let backend = placement(&all)?;
        let (x, b) = (self.buffer_on(&*backend)?, bias.buffer_on(&*backend)?);
        let g = match grad {
            Some(g) => Some(g.buffer_on(&*backend)?),
            None => None,
        };
        let op = DeviceOp::BiasGelu {
            x: &x,
            bias: &b,
            grad: g.as_ref(),
            rows,
            dim,
        };
        Tensor::run1(backend, &op, self.shape().to_vec())
    }
}

fn bias_geometry(x: &Tensor, bias: &Tensor) -> (usize, usize) {
    let dim = *x
        .shape()
        .last()
        .expect("bias_gelu needs at least one dimension");
    assert_eq!(bias.shape(), [dim], "bias_gelu: bias must be [{dim}]");
    (x.numel() / dim.max(1), dim)
}

/// √(2/π), for the tanh approximation of GELU.
const GELU_C: f32 = 0.797_884_6;
const GELU_A: f32 = 0.044_715;

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (GELU_C * (x + GELU_A * x * x * x)).tanh())
}

fn gelu_grad(x: f32) -> f32 {
    let t = (GELU_C * (x + GELU_A * x * x * x)).tanh();
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_C * (1.0 + 3.0 * GELU_A * x * x)
}

/// Overflow-safe logistic sigmoid.
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

// Operators are implemented for references only (`&a + &b`), so tensors are
// never moved by accident and method calls always resolve to the inherent
// methods above.
macro_rules! impl_binary_op {
    ($Trait:ident, $method:ident, $op:tt) => {
        impl $Trait<&Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                Tensor::$method(self, rhs)
            }
        }

        impl $Trait<f32> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: f32) -> Tensor {
                if self.is_on_device() {
                    Tensor::$method(self, &Tensor::full_like(self, rhs))
                } else {
                    self.map(|x| x $op rhs)
                }
            }
        }

        impl $Trait<&Tensor> for f32 {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                if rhs.is_on_device() {
                    Tensor::$method(&Tensor::full_like(rhs, self), rhs)
                } else {
                    rhs.map(|x| self $op x)
                }
            }
        }
    };
}

impl_binary_op!(Add, add, +);
impl_binary_op!(Sub, sub, -);
impl_binary_op!(Mul, mul, *);
impl_binary_op!(Div, div, /);

impl Neg for &Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        Tensor::neg(self)
    }
}

#[cfg(test)]
mod bias_gelu_tests {
    use crate::{Rng, Tensor};

    #[test]
    fn fused_bias_gelu_matches_its_parts_and_finite_differences() {
        let mut rng = Rng::new(5);
        let x = Tensor::randn(&[2, 3, 4], 0.0, 2.0, &mut rng);
        let b = Tensor::randn(&[4], 0.0, 1.0, &mut rng);
        let g = Tensor::randn(&[2, 3, 4], 0.0, 1.0, &mut rng);
        let y = x.bias_gelu(&b);
        let z = x.add(&b);
        for (a, w) in y.data().iter().zip(z.gelu().data()) {
            assert!((a - w).abs() < 1e-6);
        }
        let (dx, db) = x.bias_gelu_backward(&b, &g);
        let want_dx = g.gelu_backward(&z);
        for (a, w) in dx.data().iter().zip(want_dx.data()) {
            assert!((a - w).abs() < 1e-6);
        }
        // d/dbᵢ Σ g ∘ gelu(x + b), numerically.
        let loss = |b: &Tensor| -> f64 {
            let y = x.bias_gelu(b);
            y.data()
                .iter()
                .zip(g.data())
                .map(|(a, w)| f64::from(a * w))
                .sum()
        };
        for i in 0..4 {
            let bump = |d: f32| {
                let mut v = b.data().to_vec();
                v[i] += d;
                loss(&Tensor::new(v, &[4]))
            };
            let numeric = (bump(1e-2) - bump(-1e-2)) / 2e-2;
            let a = f64::from(db.data()[i]);
            assert!(
                (a - numeric).abs() < 3e-3 * (1.0 + numeric.abs()),
                "db[{i}]: {a} vs {numeric}"
            );
        }
    }
}
