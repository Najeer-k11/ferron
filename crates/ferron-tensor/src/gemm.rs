//! Single-precision matrix multiplication, `C += A · B` (row-major).
//!
//! Structure follows the classic GotoBLAS/BLIS design, in safe Rust:
//!
//! * **Cache blocking** — the shared dimension is processed in `KC`-deep
//!   slices, and `B`'s slice is *packed* into contiguous `KC × NR` column
//!   panels that stay hot in L1/L2 while many rows of `A` stream past.
//! * **Packing** — each `MC × KC` block of `A` is likewise copied into
//!   `KC × MR` row panels, so the micro-kernel reads both operands as
//!   contiguous fixed-size chunks (no strides, no bounds checks).
//! * **Register tiling** — a micro-kernel computes an `MR × NR` block of `C`
//!   entirely in local accumulators (`[[f32; NR]; MR]`), which the compiler
//!   keeps in SIMD registers and vectorizes; each loaded value of `B` is
//!   reused `MR` times and each value of `A` `NR` times. On CPU targets
//!   with FMA the update is an explicit fused multiply-add.
//! * **Threads** — large products pack `B` once, shared by all threads,
//!   and cut `C` into many tiles that threads take from a queue, so
//!   faster cores do more of the work.
//!
//! Ragged edges (rows not divisible by `MR`, columns by `NR`) fall back to
//! a simple vectorizable loop.

use std::sync::Mutex;

use crate::parallel::{for_each_block_group, threads_for};

// Micro-kernel tile (`MR × NR` accumulators held in registers). With AVX2
// and FMA, 6×16 = 12 eight-wide accumulators: enough independent FMAs in
// flight to cover their latency on both FMA units, and with the two `B`
// vectors and one broadcast it fills 15 of the 16 vector registers. With
// the default x86-64 target (4-wide SSE2, no FMA) a larger tile spills
// registers and 4×8 is fastest.
#[cfg(all(target_feature = "avx2", target_feature = "fma"))]
const MR: usize = 6;
#[cfg(all(target_feature = "avx2", target_feature = "fma"))]
const NR: usize = 16;
#[cfg(not(all(target_feature = "avx2", target_feature = "fma")))]
const MR: usize = 4;
#[cfg(not(all(target_feature = "avx2", target_feature = "fma")))]
const NR: usize = 8;
const KC: usize = 256;
/// Multiply-adds from which threaded products use shared packing and a
/// work queue ([`gemm`]) rather than a plain row split; below it the extra
/// round of thread spawns costs more than the better balance gains.
const SHARED_PACKING_WORK: usize = 1 << 26;

/// Narrowest column group (in `NR`-wide panels) of a threaded work item.
const MIN_GROUP_PANELS: usize = 4;
// Rows of `A` per cache block; must be a multiple of `MR`.
const MC: usize = 16 * MR;

/// Minimum multiply-adds per thread; below this a thread's spawn cost
/// outweighs its share of the work.
pub(crate) const WORK_PER_THREAD: usize = 1 << 20;

/// Elements of `b` per thread in [`gemm_nt_dots`], which is bound by
/// streaming `b` from memory rather than by arithmetic.
const B_ELEMENTS_PER_THREAD: usize = 1 << 16;

/// `c += a @ b` for `a: m×k`, `b: k×n`, `c: m×n`, using threads when the
/// problem is large enough.
pub(crate) fn gemm(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    let threads = threads_for(m * k * n, WORK_PER_THREAD);
    let (m_main, panels) = (m - m % MR, n / NR);
    if threads <= 1 || m_main == 0 || panels == 0 || k == 0 {
        return gemm_serial(a, b, c, m, k, n);
    }
    if m * k * n < SHARED_PACKING_WORK {
        return gemm_row_split(a, b, c, m, k, n, threads);
    }
    let n_main = panels * NR;

    // 1. Pack all of `B` once; every thread then reads it, shared. Slice
    //    `s` holds rows `s·KC..` as `panels` column panels of `kc × NR`.
    //    The copy is split across threads by individual panels, so it is
    //    parallel even when `k` fits in a single slice.
    let mut packed_b = vec![0.0f32; k * n_main];
    let mut jobs: Vec<(usize, usize, &mut [f32])> = Vec::new();
    for (s, slice) in packed_b.chunks_mut(KC * n_main).enumerate() {
        let kc = slice.len() / n_main;
        for (jp, panel) in slice.chunks_mut(kc * NR).enumerate() {
            jobs.push((s * KC, jp, panel));
        }
    }
    for_each_block_group(&mut jobs, 1, threads, |_, group| {
        for (k0, jp, panel) in group.iter_mut() {
            pack_b_panel(b, panel, *k0, *jp, n);
        }
    });

    // 2. Cut the tiled part of `C` into work items, `MC` rows × a group of
    //    whole panels, at least a few per thread. Threads pull items from a
    //    shared queue, so faster cores (P-cores vs E-cores, or cores at a
    //    higher clock) simply do more of them instead of everyone waiting
    //    on the slowest. The last column group also owns the right edge.
    let row_blocks = m_main.div_ceil(MC);
    // Column groups narrower than `MIN_GROUP_PANELS` would make each item
    // re-pack its block of `A` for too little work.
    let max_groups = panels.div_ceil(MIN_GROUP_PANELS);
    let panels_per = panels.div_ceil((4 * threads).div_ceil(row_blocks).clamp(1, max_groups));
    let col_groups = panels.div_ceil(panels_per);
    let mut items: Vec<Vec<&mut [f32]>> =
        (0..row_blocks * col_groups).map(|_| Vec::new()).collect();
    for (i, row) in c[..m_main * n].chunks_mut(n).enumerate() {
        let mut rest = row;
        for g in 0..col_groups {
            let width = if g + 1 == col_groups {
                rest.len()
            } else {
                panels_per * NR
            };
            let (part, tail) = std::mem::take(&mut rest).split_at_mut(width);
            items[(i / MC) * col_groups + g].push(part);
            rest = tail;
        }
    }
    let queue = Mutex::new(items.into_iter().enumerate());
    std::thread::scope(|s| {
        for _ in 0..threads.min(row_blocks * col_groups) {
            s.spawn(|| {
                let mut packed_a = vec![0.0f32; MC * KC.min(k)];
                loop {
                    let Some((item, mut rows)) = queue.lock().expect("gemm queue").next() else {
                        break;
                    };
                    let (i0, g) = ((item / col_groups) * MC, item % col_groups);
                    let jp0 = g * panels_per;
                    for k0 in (0..k).step_by(KC) {
                        let kc = KC.min(k - k0);
                        pack_a(a, &mut packed_a, i0, rows.len(), k0, kc, k);
                        let slice = &packed_b[k0 * n_main..][..kc * n_main];
                        for jp in jp0..(jp0 + panels_per).min(panels) {
                            let b_panel = &slice[jp * kc * NR..][..kc * NR];
                            for ip in 0..rows.len() / MR {
                                let a_panel = &packed_a[ip * kc * MR..][..kc * MR];
                                let tile = micro_tile(a_panel, b_panel);
                                for (row, tile_row) in rows[ip * MR..].iter_mut().zip(&tile) {
                                    add_row(&mut row[(jp - jp0) * NR..][..NR], tile_row);
                                }
                            }
                        }
                    }
                    if g + 1 == col_groups && n_main < n {
                        for (r, row) in rows.iter_mut().enumerate() {
                            edge_row(a, b, &mut row[n_main - jp0 * NR..], i0 + r, n_main, k, n);
                        }
                    }
                }
            });
        }
    });
    // Bottom edge: the fewer than `MR` leftover rows.
    if m_main < m {
        edge(a, b, c, m_main..m, 0..n, k, n);
    }
}

/// Threaded `c += a @ b` for medium sizes: each thread runs the serial
/// kernel on its own contiguous share of the rows. One round of thread
/// spawns, which matters when the whole product takes only tens of
/// microseconds, at the price of every thread packing all of `B` and of
/// waiting for the slowest thread.
fn gemm_row_split(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    threads: usize,
) {
    let row_blocks = m.div_ceil(MR);
    let blocks_per = row_blocks.div_ceil(threads.min(row_blocks));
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
        let mut packed_b = vec![0.0f32; panels * KC.min(k) * NR];
        let mut packed_a = vec![0.0f32; MC.min(m_main) * KC.min(k)];
        for k0 in (0..k).step_by(KC) {
            let kc = KC.min(k - k0);
            pack_b(b, &mut packed_b, k0, kc, n, panels);
            for i_block in (0..m_main).step_by(MC) {
                let rows = MC.min(m_main - i_block);
                pack_a(a, &mut packed_a, i_block, rows, k0, kc, k);
                for jp in 0..panels {
                    let b_panel = &packed_b[jp * kc * NR..(jp + 1) * kc * NR];
                    for ip in 0..rows / MR {
                        let a_panel = &packed_a[ip * kc * MR..(ip + 1) * kc * MR];
                        let tile = micro_tile(a_panel, b_panel);
                        let i0 = i_block + ip * MR;
                        for (r, tile_row) in tile.iter().enumerate() {
                            add_row(&mut c[(i0 + r) * n + jp * NR..][..NR], tile_row);
                        }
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

/// Copies rows `k0..k0 + panel.len() / NR` of `B`, columns `jp·NR..` into
/// one contiguous `kc × NR` panel.
fn pack_b_panel(b: &[f32], panel: &mut [f32], k0: usize, jp: usize, n: usize) {
    for (p, row) in panel.as_chunks_mut::<NR>().0.iter_mut().enumerate() {
        row.copy_from_slice(&b[(k0 + p) * n + jp * NR..][..NR]);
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

/// Copies rows `i0..i0+rows` (a multiple of `MR`), columns `k0..k0+kc`
/// of `A` into row panels: panel `ip` holds the `MR` rows starting at
/// `i0 + ip·MR`, column by column (`kc × MR`, contiguous), which is the
/// order the micro-kernel consumes them in.
fn pack_a(a: &[f32], packed: &mut [f32], i0: usize, rows: usize, k0: usize, kc: usize, k: usize) {
    for ip in 0..rows / MR {
        let dst = &mut packed[ip * kc * MR..(ip + 1) * kc * MR];
        for r in 0..MR {
            let src = &a[(i0 + ip * MR + r) * k + k0..][..kc];
            for (col, &v) in dst.as_chunks_mut::<MR>().0.iter_mut().zip(src) {
                col[r] = v;
            }
        }
    }
}

/// The `MR × NR` product `a_panel · b_panel` of two packed panels
/// (`kc × MR` and `kc × NR`). The accumulator block lives in SIMD
/// registers for the whole `kc` loop; both inputs are read as fixed-size
/// chunks, so the loop has no index arithmetic or bounds checks.
#[inline(always)]
fn micro_tile(a_panel: &[f32], b_panel: &[f32]) -> [[f32; NR]; MR] {
    let mut acc = [[0.0f32; NR]; MR];
    for (ap, bp) in a_panel
        .as_chunks::<MR>()
        .0
        .iter()
        .zip(b_panel.as_chunks::<NR>().0)
    {
        for r in 0..MR {
            for j in 0..NR {
                acc[r][j] = fma(ap[r], bp[j], acc[r][j]);
            }
        }
    }
    acc
}

#[inline(always)]
fn add_row(dst: &mut [f32], src: &[f32; NR]) {
    for (d, v) in dst.iter_mut().zip(src) {
        *d += v;
    }
}

/// `a · b + c`. Rust never fuses a multiply and an add on its own (that
/// would change the rounding), so the fused instruction must be asked for
/// with `mul_add` — but only when the build targets a CPU that has it, as
/// `mul_add` otherwise becomes a slow software routine.
#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(target_feature = "fma") {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// `c_part += A[i, :] · B[:, j0..j0 + c_part.len()]` by a plain loop.
fn edge_row(a: &[f32], b: &[f32], c_part: &mut [f32], i: usize, j0: usize, k: usize, n: usize) {
    for p in 0..k {
        let aip = a[i * k + p];
        let b_row = &b[p * n + j0..][..c_part.len()];
        for (cj, &bj) in c_part.iter_mut().zip(b_row) {
            *cj += aip * bj;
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
        edge_row(
            a,
            b,
            &mut c[i * n + cols.start..i * n + cols.end],
            i,
            cols.start,
            k,
            n,
        );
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
    fn shared_packing_path_matches_serial_on_ragged_shapes() {
        let mut rng = crate::Rng::new(2);
        // Above SHARED_PACKING_WORK, with leftover rows and columns, a `k`
        // spanning several KC slices, and enough work items to queue.
        for &(m, k, n) in &[(419, 600, 301), (1001, 70, 1100)] {
            assert!(m * k * n >= SHARED_PACKING_WORK);
            let a: Vec<f32> = (0..m * k).map(|_| rng.normal()).collect();
            let b: Vec<f32> = (0..k * n).map(|_| rng.normal()).collect();
            let mut serial = vec![0.5; m * n];
            let mut threaded = vec![0.5; m * n];
            gemm_serial(&a, &b, &mut serial, m, k, n);
            crate::parallel::set_num_threads(4);
            gemm(&a, &b, &mut threaded, m, k, n);
            crate::parallel::set_num_threads(0);
            assert_eq!(serial, threaded, "{m}×{k}×{n}");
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
