//! Buffer recycling for tensor storage.
//!
//! A training step allocates and frees the same large buffers over and
//! over. The system allocator typically hands big blocks straight to and
//! from the OS (`mmap`/`munmap`), so every step pays page faults to get
//! freshly zeroed memory — measured at ~40% of a small CNN's step time.
//!
//! Instead, dropped tensors return large buffers to a per-thread pool keyed
//! by capacity, and new tensors of the same size reuse them. Safe Rust, no
//! custom global allocator.

use std::cell::RefCell;
use std::collections::HashMap;

/// Buffers smaller than this (in elements) go back to the normal allocator.
const MIN_POOLED: usize = 16 * 1024;
/// Upper bound on memory parked in each thread's pool.
const MAX_POOLED_BYTES: usize = 512 << 20;

#[derive(Default)]
struct Pool {
    free: HashMap<usize, Vec<Vec<f32>>>,
    bytes: usize,
}

thread_local! {
    static POOL: RefCell<Pool> = RefCell::new(Pool::default());
}

/// An empty buffer with room for exactly `capacity` elements.
pub(crate) fn with_capacity(capacity: usize) -> Vec<f32> {
    if capacity >= MIN_POOLED {
        let reused = POOL
            .try_with(|p| {
                let mut p = p.borrow_mut();
                let v = p.free.get_mut(&capacity)?.pop()?;
                p.bytes -= capacity * 4;
                Some(v)
            })
            .ok()
            .flatten();
        if let Some(v) = reused {
            return v;
        }
    }
    Vec::with_capacity(capacity)
}

/// A buffer of `n` zeros.
pub(crate) fn zeros(n: usize) -> Vec<f32> {
    let mut v = with_capacity(n);
    v.resize(n, 0.0);
    v
}

/// A buffer filled from an iterator that yields exactly `n` items.
pub(crate) fn collect(n: usize, items: impl Iterator<Item = f32>) -> Vec<f32> {
    let mut v = with_capacity(n);
    v.extend(items);
    debug_assert_eq!(v.len(), n);
    v
}

/// A pooled copy of `src`.
pub(crate) fn copy(src: &[f32]) -> Vec<f32> {
    let mut v = with_capacity(src.len());
    v.extend_from_slice(src);
    v
}

/// Takes ownership of a buffer that is no longer needed.
pub(crate) fn recycle(mut v: Vec<f32>) {
    let capacity = v.capacity();
    if capacity < MIN_POOLED {
        return;
    }
    // During thread teardown the pool may already be gone; then just free.
    let _ = POOL.try_with(|p| {
        let mut p = p.borrow_mut();
        if p.bytes + capacity * 4 <= MAX_POOLED_BYTES {
            v.clear();
            p.bytes += capacity * 4;
            p.free
                .entry(capacity)
                .or_default()
                .push(std::mem::take(&mut v));
        }
    });
}

/// Releases every buffer held by the current thread's pool back to the
/// system allocator (e.g. after training, before a memory-hungry phase).
pub fn release_pooled_memory() {
    let _ = POOL.try_with(|p| *p.borrow_mut() = Pool::default());
}
