//! # ferron-autograd
//!
//! Reverse-mode automatic differentiation over [`ferron_tensor::Tensor`].
//!
//! Every operation on a [`Var`] records its inputs and a backward closure,
//! building a computation graph on the fly (define-by-run). Calling
//! [`Var::backward`] walks that graph in reverse topological order and
//! accumulates gradients into every value that requires them.
//!
//! ```
//! use ferron_autograd::Var;
//! use ferron_tensor::Tensor;
//!
//! let x = Var::parameter(Tensor::vector(&[1.0, 2.0, 3.0]));
//! let y = (&x * &x).sum(); // y = Σ x²
//! y.backward();
//! assert_eq!(x.grad().unwrap().data(), &[2.0, 4.0, 6.0]); // dy/dx = 2x
//! ```

pub mod check;
mod nn_ops;
mod ops;
mod var;

pub use check::gradcheck;
pub use var::{BackwardFn, Var, is_grad_enabled, no_grad};
