//! Single-precision matrix multiplication, `C += A · B` (row-major).
//!
//! Structure follows the classic GotoBLAS/BLIS design, in safe Rust:
//!
//! * **Cache blocking** — the shared dimension is processed in `KC`-deep
//!   slices, and `B`'s slice is *packed* into contiguous `KC × NR` column
//!   panels that stay hot in L1/L2 while many rows of `A` stream past.
//! * **Register tiling** — a micro-kernel computes an `MR × NR` block of `C`
//!   entirely in local accumulators (`[[f32; NR]; MR]`), which the compiler
//!   keeps in SIMD registers and vectorizes; each loaded value of `B` is
//!   reused `MR` times and each value of `A` `NR` times.
//! * **Threads** — large products split the rows of `C` across threads.
//!
//! Ragged edges (rows not divisible by `MR`, columns by `NR`) fall back to
//! a simple vectorizable loop.

use crate::parallel::{for_each_block_group, threads_for};

const MR: usize = 4;
const NR: usize = 8;
const KC: usize = 256;
const MC: usize = 64;

/// Minimum multiply-adds per thread; below this a thread's spawn cost
/// outweighs its share of the work.
pub(crate) const WORK_PER_THREAD: usize = 1 << 20;

/// Elements of `b` per thread in [`gemm_nt_dots`], which is bound by
/// streaming `b` from memory rather than by arithmetic.
const B_ELEMENTS_PER_THREAD: usize = 1 << 16;

/// `c += a @ b` for `a: m×k`, `b: k×n`, `c: m×n`, using threads when the
/// problem is large enough.
pub(crate) fn gemm(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    let threads = threads_for(m * k * n, WORK_PER_THREAD).min(m.div_ceil(MR));
    if threads <= 1 {
        return gemm_serial(a, b, c, m, k, n);
    }
    // Split rows into groups that are multiples of MR (except the last).
    let row_blocks = m.div_ceil(MR);
    let blocks_per = row_blocks.div_ceil(threads);
    for_each_block_group(c, n * MR * blocks_per, threads, |first, c_rows| {
        let row0 = first * MR * blocks_per;
        let rows = c_rows.len() / n;
        gemm_serial(&a[row0 * k..(row0 + rows) * k], b, c_rows, rows, k, n);
    });
}

/// `c += a @ bᵀ` for `a: m×k`, `b: n×k`, `c: m×n`, as dot products of
/// contiguous rows — no transposed copy of `b`, which is read once. Meant
/// for small `m` (e.g. projecting a few hidden states onto a large tied
/// embedding matrix); threads split the rows of `b`.
pub(crate) fn gemm_nt_dots(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    let threads =
        threads_for(m * k * n, WORK_PER_THREAD).max(threads_for(n * k, B_ELEMENTS_PER_THREAD));
    let mut scratch = vec![0.0f32; n * m];
    for_each_block_group(&mut scratch, m.max(1), threads, |j0, cols| {
        for (jj, col) in cols.chunks_mut(m.max(1)).enumerate() {
            let brow = &b[(j0 + jj) * k..(j0 + jj + 1) * k];
            for (i, v) in col.iter_mut().enumerate() {
                *v = dot(&a[i * k..(i + 1) * k], brow);
            }
        }
    });
    for j in 0..n {
        for i in 0..m {
            c[i * n + j] += scratch[j * m + i];
        }
    }
}

/// Dot product with independent partial sums (vectorizes).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    const L: usize = 16;
    let mut acc = [0.0f32; L];
    let (ac, ar) = a.as_chunks::<L>();
    let (bc, br) = b.as_chunks::<L>();
    for (x, y) in ac.iter().zip(bc) {
        for l in 0..L {
            acc[l] += x[l] * y[l];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ar.iter().zip(br) {
        s += x * y;
    }
    s
}

/// Single-threaded `c += a @ b`.
pub(crate) fn gemm_serial(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    let m_main = m - m % MR;
    let panels = n / NR;
    let n_main = panels * NR;

    if m_main > 0 && panels > 0 {
        let mut packed = vec![0.0f32; panels * KC.min(k) * NR];
        for k0 in (0..k).step_by(KC) {
            let kc = KC.min(k - k0);
            pack_b(b, &mut packed, k0, kc, n, panels);
            for i_block in (0..m_main).step_by(MC) {
                let i_end = (i_block + MC).min(m_main);
                for jp in 0..panels {
                    let panel = &packed[jp * kc * NR..(jp + 1) * kc * NR];
                    for i0 in (i_block..i_end).step_by(MR) {
                        micro_kernel(a, panel, c, i0, k0, kc, jp * NR, k, n);
                    }
                }
            }
        }
    }

    // Right edge: columns not covered by full panels, for the tiled rows.
    if n_main < n {
        edge(a, b, c, 0..m_main, n_main..n, k, n);
    }
    // Bottom edge: leftover rows, all columns.
    if m_main < m {
        edge(a, b, c, m_main..m, 0..n, k, n);
    }
}

/// Copies rows `k0..k0+kc` of `B` into column panels: panel `jp` holds the
/// `kc × NR` block starting at column `jp·NR`, row-major and contiguous.
fn pack_b(b: &[f32], packed: &mut [f32], k0: usize, kc: usize, n: usize, panels: usize) {
    for jp in 0..panels {
        let dst = &mut packed[jp * kc * NR..(jp + 1) * kc * NR];
        for (p, row) in dst.as_chunks_mut::<NR>().0.iter_mut().enumerate() {
            let src = (k0 + p) * n + jp * NR;
            row.copy_from_slice(&b[src..src + NR]);
        }
    }
}

/// `C[i0..i0+MR, j0..j0+NR] += A[i0..i0+MR, k0..k0+kc] · panel`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn micro_kernel(
    a: &[f32],
    panel: &[f32],
    c: &mut [f32],
    i0: usize,
    k0: usize,
    kc: usize,
    j0: usize,
    k: usize,
    n: usize,
) {
    let rows: [&[f32]; MR] = std::array::from_fn(|r| &a[(i0 + r) * k + k0..(i0 + r) * k + k0 + kc]);
    let mut acc = [[0.0f32; NR]; MR];
    for (p, bp) in panel.as_chunks::<NR>().0.iter().enumerate() {
        for r in 0..MR {
            let ar = rows[r][p];
            for j in 0..NR {
                acc[r][j] += ar * bp[j];
            }
        }
    }
    for (r, acc_row) in acc.iter().enumerate() {
        let dst = &mut c[(i0 + r) * n + j0..(i0 + r) * n + j0 + NR];
        for (d, v) in dst.iter_mut().zip(acc_row) {
            *d += v;
        }
    }
}

/// Plain i-p-j loop over a sub-rectangle of `C`.
fn edge(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    k: usize,
    n: usize,
) {
    for i in rows {
        let c_row = &mut c[i * n + cols.start..i * n + cols.end];
        for p in 0..k {
            let aip = a[i * k + p];
            let b_row = &b[p * n + cols.start..p * n + cols.end];
            for (cj, &bj) in c_row.iter_mut().zip(b_row) {
                *cj += aip * bj;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut c = vec![0.0; m * n];
        edge(a, b, &mut c, 0..m, 0..n, k, n);
        c
    }

    #[test]
    fn matches_reference_on_ragged_shapes() {
        let mut rng = crate::Rng::new(0);
        for &(m, k, n) in &[
            (1, 1, 1),
            (4, 8, 8),
            (5, 3, 9),
            (13, 300, 17),
            (64, 257, 40),
            (130, 70, 129),
        ] {
            let a: Vec<f32> = (0..m * k).map(|_| rng.normal()).collect();
            let b: Vec<f32> = (0..k * n).map(|_| rng.normal()).collect();
            let want = reference(&a, &b, m, k, n);
            for threaded in [false, true] {
                let mut c = vec![0.0; m * n];
                if threaded {
                    gemm(&a, &b, &mut c, m, k, n);
                } else {
                    gemm_serial(&a, &b, &mut c, m, k, n);
                }
                for (x, y) in c.iter().zip(&want) {
                    assert!(
                        (x - y).abs() < 1e-3 * (1.0 + y.abs()),
                        "{m}×{k}×{n}: {x} vs {y}"
                    );
                }
            }
        }
    }

    #[test]
    fn large_threaded_product_matches_serial() {
        let mut rng = crate::Rng::new(1);
        let (m, k, n) = (203, 190, 150); // above the parallel threshold, ragged
        let a: Vec<f32> = (0..m * k).map(|_| rng.normal()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.normal()).collect();
        let mut serial = vec![0.0; m * n];
        let mut threaded = vec![0.0; m * n];
        gemm_serial(&a, &b, &mut serial, m, k, n);
        gemm(&a, &b, &mut threaded, m, k, n);
        assert_eq!(serial, threaded);
    }
}
