//! Minimal data parallelism on `std::thread::scope` — no thread-pool crate.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// 0 means "use all available hardware threads".
static NUM_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Sets how many threads heavy kernels may use (`0` = the default: the
/// `FERRON_NUM_THREADS` environment variable if set, else all available
/// hardware threads; `1` = run everything on the calling thread).
pub fn set_num_threads(n: usize) {
    NUM_THREADS.store(n, Ordering::Relaxed);
}

/// The number of threads heavy kernels will use.
pub fn num_threads() -> usize {
    match NUM_THREADS.load(Ordering::Relaxed) {
        // Querying the OS is slow on Linux (it reads cgroup files), so cache it.
        0 => {
            static DEFAULT: OnceLock<usize> = OnceLock::new();
            *DEFAULT.get_or_init(|| {
                std::env::var("FERRON_NUM_THREADS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .filter(|&n| n > 0)
                    .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
            })
        }
        n => n,
    }
}

/// Splits `out` into `parts` contiguous groups of whole `unit`-sized blocks
/// and runs `f(first_unit_index, group)` on each in parallel.
pub(crate) fn for_each_block_group<T: Send>(
    out: &mut [T],
    unit: usize,
    parts: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let units = out.len().checked_div(unit).unwrap_or(0);
    let parts = parts.min(units).max(1);
    if parts == 1 {
        f(0, out);
        return;
    }
    let per = units.div_ceil(parts);
    std::thread::scope(|s| {
        for (i, group) in out.chunks_mut(per * unit).enumerate() {
            let f = &f;
            s.spawn(move || f(i * per, group));
        }
    });
}

/// Minimum elements each thread should produce in per-item kernels;
/// spawning an OS thread costs tens of microseconds, so smaller shares lose.
const ELEMENTS_PER_THREAD: usize = 1 << 17;

/// How many threads to use for `work` units when each thread should get at
/// least `min_per_thread` of them.
pub(crate) fn threads_for(work: usize, min_per_thread: usize) -> usize {
    num_threads().min(work / min_per_thread.max(1)).max(1)
}

/// Runs `f(item_index, item_output)` for each `unit`-sized item of `out`,
/// spreading items across threads when the total is large enough.
pub(crate) fn for_each_item<T: Send>(
    out: &mut [T],
    unit: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    if unit == 0 {
        return;
    }
    let parts = threads_for(out.len(), ELEMENTS_PER_THREAD);
    for_each_block_group(out, unit, parts, |first, group| {
        for (i, item) in group.chunks_mut(unit).enumerate() {
            f(first + i, item);
        }
    });
}
