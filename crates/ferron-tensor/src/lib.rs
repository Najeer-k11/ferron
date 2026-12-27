//! # ferron-tensor
//!
//! N-dimensional, row-major `f32` tensors with NumPy-style broadcasting,
//! axis reductions and (batched) matrix multiplication — written from
//! scratch with zero dependencies.
//!
//! ```
//! use ferron_tensor::Tensor;
//!
//! let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
//! let b = Tensor::vector(&[10.0, 20.0]);
//! let c = &a + &b; // broadcasts [2] across each row of [2, 2]
//! assert_eq!(c.data(), &[11.0, 22.0, 13.0, 24.0]);
//! ```

mod accel;
mod attention;
mod conv;
pub mod device;
mod display;
mod gather;
mod gemm;
pub mod io;
mod join;
pub mod json;
pub mod linalg;
mod norm;
mod ops;
mod parallel;
pub mod quant;
mod rng;
pub mod safetensors;
mod shape;
mod step;
mod storage;
mod tensor;
mod topk;

pub use accel::{MatmulAccelerator, set_matmul_accelerator};
pub use conv::{Window2d, conv_output_size};
pub use device::{Backend, BinaryOp, DeviceBuffer, DeviceOp, ReduceOp, StepRule, UnaryOp};
pub use parallel::{num_threads, set_num_threads};
pub use rng::Rng;
pub use shape::{broadcast_shape, normalize_axis, numel, strides};
pub use storage::release_pooled_memory;
pub use tensor::Tensor;
