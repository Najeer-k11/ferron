//! Differentiable operations on [`Var`]. Each op computes its forward value
//! with `ferron-tensor` and records the matching backward rule.

use std::ops::{Add, Div, Mul, Neg, Sub};

use ferron_tensor::{Tensor, normalize_axis};

use crate::Var;

/// Computes a parent's gradient only if that parent actually needs one.
fn grad_if(v: &Var, f: impl FnOnce() -> Tensor) -> Option<Tensor> {
    v.requires_grad().then(f)
}

impl Var {
    /// Records a one-input op whose gradient is `grad(upstream, input, output)`.
    pub(crate) fn unary(
        &self,
        op: &'static str,
        value: Tensor,
        grad: impl Fn(&Tensor, &Tensor, &Tensor) -> Tensor + 'static,
    ) -> Var {
        Var::from_op(op, value, vec![self.clone()], move |g, p, out| {
            vec![Some(grad(g, &p[0].value(), out))]
        })
    }

    // ----- binary arithmetic (broadcasting) -------------------------------

    /// Element-wise sum with broadcasting.
    pub fn add(&self, rhs: &Var) -> Var {
        let value = self.value().add(&rhs.value());
        Var::from_op("add", value, vec![self.clone(), rhs.clone()], |g, p, _| {
            vec![
                grad_if(&p[0], || g.sum_to_shape(p[0].value().shape())),
                grad_if(&p[1], || g.sum_to_shape(p[1].value().shape())),
            ]
        })
    }

    /// Element-wise difference with broadcasting.
    pub fn sub(&self, rhs: &Var) -> Var {
        let value = self.value().sub(&rhs.value());
        Var::from_op("sub", value, vec![self.clone(), rhs.clone()], |g, p, _| {
            vec![
                grad_if(&p[0], || g.sum_to_shape(p[0].value().shape())),
                grad_if(&p[1], || g.neg().sum_to_shape(p[1].value().shape())),
            ]
        })
    }

    /// Element-wise product with broadcasting.
    pub fn mul(&self, rhs: &Var) -> Var {
        let value = self.value().mul(&rhs.value());
        Var::from_op("mul", value, vec![self.clone(), rhs.clone()], |g, p, _| {
            let (a, b) = (p[0].value(), p[1].value());
            vec![
                grad_if(&p[0], || g.mul(&b).sum_to_shape(a.shape())),
                grad_if(&p[1], || g.mul(&a).sum_to_shape(b.shape())),
            ]
        })
    }

    /// Element-wise quotient with broadcasting.
    pub fn div(&self, rhs: &Var) -> Var {
        let value = self.value().div(&rhs.value());
        Var::from_op("div", value, vec![self.clone(), rhs.clone()], |g, p, _| {
            let (a, b) = (p[0].value(), p[1].value());
            vec![
                // d(a/b)/da = 1/b
                grad_if(&p[0], || g.div(&b).sum_to_shape(a.shape())),
                // d(a/b)/db = -a/b²
                grad_if(&p[1], || {
                    g.mul(&a).div(&b.mul(&b)).neg().sum_to_shape(b.shape())
                }),
            ]
        })
    }

    /// Matrix product over the last two dimensions (batch dims broadcast).
    pub fn matmul(&self, rhs: &Var) -> Var {
        let value = self.value().matmul(&rhs.value());
        Var::from_op(
            "matmul",
            value,
            vec![self.clone(), rhs.clone()],
            |g, p, _| {
                let (a, b) = (p[0].value(), p[1].value());
                vec![
                    // dL/dA = dL/dC · Bᵀ ; dL/dB = Aᵀ · dL/dC (summed over
                    // broadcast batches). The transposed forms let a device
                    // read the operands in place instead of copying them.
                    grad_if(&p[0], || g.matmul_nt(&b).sum_to_shape(a.shape())),
                    grad_if(&p[1], || a.matmul_tn(g).sum_to_shape(b.shape())),
                ]
            },
        )
    }

    /// `self · rhsᵀ` over the last two dimensions: `[…, m, k] @ […, n, k]ᵀ`
    /// → `[…, m, n]`. Same as `self.matmul(&rhs.t())`, but a device reads
    /// `rhs` in place instead of materializing the transpose (useful for
    /// tied embedding / output weights).
    pub fn matmul_nt(&self, rhs: &Var) -> Var {
        let value = self.value().matmul_nt(&rhs.value());
        Var::from_op(
            "matmul_nt",
            value,
            vec![self.clone(), rhs.clone()],
            |g, p, _| {
                let (a, b) = (p[0].value(), p[1].value());
                vec![
                    // C = A·Bᵀ: dL/dA = dL/dC · B ; dL/dB = dL/dCᵀ · A.
                    grad_if(&p[0], || g.matmul(&b).sum_to_shape(a.shape())),
                    grad_if(&p[1], || g.matmul_tn(&a).sum_to_shape(b.shape())),
                ]
            },
        )
    }

    // ----- scalar and unary math ------------------------------------------

    /// Adds a constant.
    pub fn add_scalar(&self, s: f32) -> Var {
        self.unary("add_scalar", self.value().add_scalar(s), |g, _, _| {
            g.clone()
        })
    }

    /// Multiplies by a constant.
    pub fn mul_scalar(&self, s: f32) -> Var {
        self.unary("mul_scalar", self.value().mul_scalar(s), move |g, _, _| {
            g.mul_scalar(s)
        })
    }

    /// Negation.
    pub fn neg(&self) -> Var {
        self.unary("neg", self.value().neg(), |g, _, _| g.neg())
    }

    /// Raises to a constant power.
    pub fn powf(&self, e: f32) -> Var {
        self.unary("powf", self.value().powf(e), move |g, x, _| {
            g.mul(&x.powf(e - 1.0).mul_scalar(e))
        })
    }

    /// `e^x`.
    pub fn exp(&self) -> Var {
        self.unary("exp", self.value().exp(), |g, _, out| g.mul(out))
    }

    /// Natural logarithm.
    pub fn ln(&self) -> Var {
        self.unary("ln", self.value().ln(), |g, x, _| g.div(x))
    }

    /// Square root.
    pub fn sqrt(&self) -> Var {
        self.unary("sqrt", self.value().sqrt(), |g, _, out| {
            g.div(out).mul_scalar(0.5)
        })
    }

    /// Rectified linear unit `max(x, 0)`.
    pub fn relu(&self) -> Var {
        self.unary("relu", self.value().relu(), |g, x, _| g.relu_backward(x))
    }

    /// Logistic sigmoid.
    pub fn sigmoid(&self) -> Var {
        self.unary("sigmoid", self.value().sigmoid(), |g, _, s| {
            g.sigmoid_backward(s)
        })
    }

    /// Hyperbolic tangent.
    pub fn tanh(&self) -> Var {
        self.unary("tanh", self.value().tanh(), |g, _, t| g.tanh_backward(t))
    }

    /// GELU, tanh approximation (see [`Tensor::gelu`]).
    pub fn gelu(&self) -> Var {
        self.unary("gelu", self.value().gelu(), |g, x, _| g.gelu_backward(x))
    }

    // ----- reductions -----------------------------------------------------

    /// Sum of all elements (scalar output).
    pub fn sum(&self) -> Var {
        // `sum_to_shape(&[])` keeps the result where the input lives.
        let value = self.value().sum_to_shape(&[]);
        self.unary("sum", value, |g, x, _| g.broadcast_to(x.shape()))
    }

    /// Mean of all elements (scalar output).
    pub fn mean(&self) -> Var {
        let x = self.value();
        let value = x.sum_to_shape(&[]).mul_scalar(1.0 / x.numel() as f32);
        drop(x);
        self.unary("mean", value, |g, x, _| {
            g.broadcast_to(x.shape()).mul_scalar(1.0 / x.numel() as f32)
        })
    }

    /// Sum along `axis` (negative counts from the end).
    pub fn sum_axis(&self, axis: isize, keepdim: bool) -> Var {
        let ax = normalize_axis(axis, self.value().ndim());
        let value = self.value().sum_axis(axis, keepdim);
        self.unary("sum_axis", value, move |g, x, _| {
            let g = if keepdim { g.clone() } else { g.unsqueeze(ax) };
            g.broadcast_to(x.shape())
        })
    }

    /// Mean along `axis`.
    pub fn mean_axis(&self, axis: isize, keepdim: bool) -> Var {
        let n = self.value().shape()[normalize_axis(axis, self.value().ndim())];
        self.sum_axis(axis, keepdim).mul_scalar(1.0 / n as f32)
    }

    /// Softmax along `axis`.
    pub fn softmax(&self, axis: isize) -> Var {
        let value = self.value().softmax(axis);
        self.unary("softmax", value, move |g, _, s| {
            // dL/dx = s ⊙ (g − Σ(g ⊙ s))
            let gs = g.mul(s).sum_axis(axis, true);
            s.mul(&g.sub(&gs))
        })
    }

    /// Log-softmax along `axis` (numerically stable; pair with NLL loss).
    pub fn log_softmax(&self, axis: isize) -> Var {
        let value = self.value().log_softmax(axis);
        self.unary("log_softmax", value, move |g, _, out| {
            // dL/dx = g − softmax ⊙ Σg (one fused kernel on a device)
            g.log_softmax_backward(out, axis)
        })
    }

    // ----- shape ----------------------------------------------------------

    /// Same values, new shape.
    pub fn reshape(&self, shape: &[usize]) -> Var {
        let value = self.value().reshape(shape);
        self.unary("reshape", value, |g, x, _| g.reshape(x.shape()))
    }

    /// Reorders dimensions.
    pub fn permute(&self, axes: &[usize]) -> Var {
        let value = self.value().permute(axes);
        let mut inverse = vec![0; axes.len()];
        for (i, &a) in axes.iter().enumerate() {
            inverse[a] = i;
        }
        self.unary("permute", value, move |g, _, _| g.permute(&inverse))
    }

    /// Swaps the last two dimensions.
    pub fn t(&self) -> Var {
        self.unary("t", self.value().t(), |g, _, _| g.t())
    }

    /// Gathers rows (axis 0) by index — the core of embedding lookups.
    /// Gradients scatter-add back, so repeated indices accumulate.
    pub fn select_rows(&self, indices: &[usize]) -> Var {
        let value = self.value().select_rows(indices);
        let indices = indices.to_vec();
        self.unary("select_rows", value, move |g, x, _| {
            g.index_add_rows(&indices, x.shape()[0])
        })
    }
}

// Operators on references: `&a + &b`, `&a * 2.0`, `1.0 - &a`, `-&a`.
macro_rules! impl_var_op {
    ($Trait:ident, $method:ident, |$v:ident, $s:ident| $scalar:expr, |$s2:ident, $v2:ident| $rscalar:expr) => {
        impl $Trait<&Var> for &Var {
            type Output = Var;
            fn $method(self, rhs: &Var) -> Var {
                Var::$method(self, rhs)
            }
        }

        impl $Trait<f32> for &Var {
            type Output = Var;
            fn $method(self, $s: f32) -> Var {
                let $v = self;
                $scalar
            }
        }

        impl $Trait<&Var> for f32 {
            type Output = Var;
            fn $method(self, $v2: &Var) -> Var {
                let $s2 = self;
                $rscalar
            }
        }
    };
}

impl_var_op!(Add, add, |v, s| v.add_scalar(s), |s, v| v.add_scalar(s));
impl_var_op!(Sub, sub, |v, s| v.add_scalar(-s), |s, v| v
    .neg()
    .add_scalar(s));
impl_var_op!(Mul, mul, |v, s| v.mul_scalar(s), |s, v| v.mul_scalar(s));
impl_var_op!(Div, div, |v, s| v.mul_scalar(1.0 / s), |s, v| v
    .powf(-1.0)
    .mul_scalar(s));

impl Neg for &Var {
    type Output = Var;
    fn neg(self) -> Var {
        Var::neg(self)
    }
}
