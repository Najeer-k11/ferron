//! A pluggable hook that lets another crate (e.g. `ferron-cuda`) take over
//! matrix multiplication without `ferron-tensor` depending on it.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};

/// Computes `c = a · b` for row-major `a: [m, k]`, `b: [k, n]`, `c: [m, n]`.
///
/// Return `false` to decline (e.g. the product is too small to be worth
/// offloading, or the device failed); the CPU kernel then runs instead, so
/// an accelerator never has to handle every case.
pub trait MatmulAccelerator: Send + Sync {
    /// Multiplies into `c` (which is zero-filled) and returns `true`, or
    /// returns `false` leaving the CPU to do it.
    fn matmul(&self, a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) -> bool;
}

type Slot = RwLock<Option<Arc<dyn MatmulAccelerator>>>;

static ACCELERATOR: Slot = RwLock::new(None);
/// Lets the common no-accelerator case skip the lock entirely.
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Installs (or, with `None`, removes) the process-wide matmul accelerator
/// consulted by [`Tensor::matmul`](crate::Tensor::matmul).
pub fn set_matmul_accelerator(accelerator: Option<Arc<dyn MatmulAccelerator>>) {
    let mut slot = ACCELERATOR.write().unwrap_or_else(|e| e.into_inner());
    INSTALLED.store(accelerator.is_some(), Ordering::Release);
    *slot = accelerator;
}

/// The installed accelerator, if any.
pub(crate) fn matmul_accelerator() -> Option<Arc<dyn MatmulAccelerator>> {
    if !INSTALLED.load(Ordering::Acquire) {
        return None;
    }
    ACCELERATOR
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}
