//! Transparent GPU offload for [`ferron_tensor::Tensor::matmul`].
//!
//! Once enabled, every sufficiently large matrix product anywhere in Ferron
//! — autograd, layers, classical models — runs on the GPU: operands are
//! copied over, multiplied by the `sgemm` kernel and copied back. The copies
//! cross PCIe, so this pays off only for large products; `min_work`
//! (multiply-adds) sets the cut-off.

use std::sync::Arc;

use ferron_tensor::{MatmulAccelerator, set_matmul_accelerator};

use crate::device::Device;
use crate::{CudaError, GpuTensor};

struct Offload {
    device: Device,
    min_work: usize,
}

impl Offload {
    fn run(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        (m, k, n): (usize, usize, usize),
    ) -> Result<(), CudaError> {
        let a = GpuTensor::from_slice(&self.device, a, &[m, k])?;
        let b = GpuTensor::from_slice(&self.device, b, &[k, n])?;
        a.matmul(&b)?.copy_into(c)
    }
}

impl MatmulAccelerator for Offload {
    fn matmul(&self, a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) -> bool {
        let fits = [m, k, n].iter().all(|&d| d <= i32::MAX as usize);
        m * k * n >= self.min_work && fits && self.run(a, b, c, (m, k, n)).is_ok()
    }
}

/// Routes every `Tensor::matmul` of at least `min_work` multiply-adds
/// (`m·k·n`) through `device`. Smaller products, and any product the GPU
/// fails on, run on the CPU as before.
pub fn enable_matmul_offload(device: &Device, min_work: usize) {
    set_matmul_accelerator(Some(Arc::new(Offload {
        device: device.clone(),
        min_work,
    })));
}

/// Restores CPU-only matrix multiplication.
pub fn disable_matmul_offload() {
    set_matmul_accelerator(None);
}
