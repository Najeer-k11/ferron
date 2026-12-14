//! # ferron-cuda
//!
//! A CUDA GPU backend for Ferron, built the same way as the rest of the
//! stack: no external crates. It binds the CUDA driver API and NVRTC by hand
//! (loaded at runtime with `dlopen`, so nothing is needed at build time),
//! ships its own kernels as CUDA C source, and compiles them for the exact
//! GPU on first use.
//!
//! Two ways to use it:
//!
//! * [`GpuTensor`] — explicit device tensors. Keep weights and activations
//!   on the GPU and chain kernels (matmul, element-wise ops, softmax,
//!   fused cross-entropy) without copying back to the host.
//! * [`enable_matmul_offload`] — transparent: every large
//!   `Tensor::matmul` anywhere in Ferron runs on the GPU.
//!
//! ```no_run
//! use ferron_cuda::{Device, GpuTensor};
//! use ferron_tensor::Tensor;
//!
//! let gpu = Device::new(0)?;
//! let a = GpuTensor::from_tensor(&gpu, &Tensor::ones(&[512, 256]))?;
//! let b = GpuTensor::from_tensor(&gpu, &Tensor::ones(&[256, 128]))?;
//! let c = a.matmul(&b)?.relu()?.to_tensor()?;
//! assert_eq!(c.at(&[0, 0]), 256.0);
//! # Ok::<(), ferron_cuda::CudaError>(())
//! ```
//!
//! ## Safety
//!
//! `unsafe` is denied crate-wide and allowed only in the private `sys`
//! module, the FFI boundary. Everything public is safe Rust.

#![deny(unsafe_code)]

mod backend;
mod device;
mod gemm;
mod gpu_tensor;
mod kernels;
mod offload;
#[allow(unsafe_code)]
mod sys;

pub use device::{Device, MatmulPrecision, Version};
pub use gpu_tensor::GpuTensor;
pub use offload::{disable_matmul_offload, enable_matmul_offload};

use std::fmt;

/// Errors from the CUDA backend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaError {
    /// The driver, NVRTC or a GPU could not be found. Fall back to the CPU.
    Unavailable(String),
    /// A driver API call failed.
    Driver {
        /// Which driver function failed.
        call: &'static str,
        /// The `CUresult` code.
        code: i32,
        /// The driver's description.
        message: String,
    },
    /// NVRTC failed to compile the kernels (contains the compiler log).
    Compile(String),
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CudaError::Unavailable(why) => write!(f, "CUDA unavailable: {why}"),
            CudaError::Driver {
                call,
                code,
                message,
            } => write!(f, "{call} failed with error {code}: {message}"),
            CudaError::Compile(log) => write!(f, "kernel compilation failed:\n{log}"),
        }
    }
}

impl std::error::Error for CudaError {}
