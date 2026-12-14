//! Shape-adaptive SGEMM: picks a tile shape and a split-K factor per call
//! so that thin products (common in backward passes) still fill the GPU.

use crate::CudaError;
use crate::device::{Buffer, Device};
use crate::sys::{Arg, DevicePtr};

/// K-slice staged through shared memory per iteration (`TK` in the kernel).
const TK: usize = 16;
/// Smallest K range worth giving its own block when splitting.
const MIN_K_CHUNK: usize = 32;
/// Blocks per SM to aim for, so the scheduler can hide memory latency.
const BLOCKS_PER_SM: usize = 4;
/// CUDA's limit on `gridDim.y` / `gridDim.z`.
const MAX_GRID_YZ: usize = 65535;

/// A batch of strided matrices in device memory: element `(r, c)` of matrix
/// `z` is at `addr + 4·(z·batch + r·row + c·col)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Operand {
    pub addr: DevicePtr,
    pub row: usize,
    pub col: usize,
    pub batch: usize,
}

/// How one GEMM is launched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Tile rows (16, 32, 64 or 128).
    pub bm: usize,
    /// Tile columns (16, 32, 64 or 128).
    pub bn: usize,
    /// Blocks sharing each output tile, each over `k_chunk` of K.
    pub splits: usize,
    pub k_chunk: usize,
    /// Run on the BF16 tensor cores (`bgemm_*`) instead of FP32 (`sgemm_*`).
    pub tensor_cores: bool,
}

/// The largest tile edge that a dimension of `d` fills reasonably.
fn tile(d: usize) -> usize {
    match d {
        96.. => 128,
        48.. => 64,
        24.. => 32,
        _ => 16,
    }
}

/// Chooses tiles to match the output shape, then splits K across blocks
/// when there are too few output tiles to occupy `sms` multiprocessors.
///
/// Tiles with a 128 edge use the wide kernel (8×8 or 8×4 outputs per
/// thread), whose other edge must be at least 64. Two of its blocks fit on
/// a multiprocessor, against `BLOCKS_PER_SM` of the small-tile kernel.
///
/// With `bf16` (tensor cores allowed), outputs at least 48 on each side
/// use the tensor-core kernel with 64- or 128-wide tiles; smaller products
/// stay in FP32, where they cost little anyway.
pub(crate) fn plan(m: usize, n: usize, k: usize, batch: usize, sms: usize, bf16: bool) -> Plan {
    let (mut bm, mut bn) = (tile(m), tile(n));
    let tensor_cores = bf16 && bm >= 64 && bn >= 64;
    if bm == 128 && bn < 64 {
        bm = 64;
    }
    if bn == 128 && bm < 64 {
        bn = 64;
    }
    let per_sm = if bm.max(bn) == 128 || tensor_cores {
        2
    } else {
        BLOCKS_PER_SM
    };
    let blocks = batch * m.div_ceil(bm) * n.div_ceil(bn);
    let target = per_sm * sms.max(1);
    let splits = if blocks >= target {
        1
    } else {
        target.div_ceil(blocks).min(k / MIN_K_CHUNK).max(1)
    };
    let k_chunk = k.div_ceil(splits).div_ceil(TK) * TK;
    Plan {
        bm,
        bn,
        splits: k.div_ceil(k_chunk.max(1)).max(1),
        k_chunk,
        tensor_cores,
    }
}

fn int(v: usize) -> Option<Arg> {
    i32::try_from(v).ok().map(Arg::I32)
}

impl Device {
    /// `C[z] = A[z] · B[z]` for `z < batch`, with `A[z]: [m, k]`,
    /// `B[z]: [k, n]` and `C` contiguous `[batch, m, n]` at `c`.
    ///
    /// Returns `Ok(false)` without launching anything if a size exceeds
    /// what the kernels index with 32-bit integers.
    pub(crate) fn gemm(
        &self,
        a: Operand,
        b: Operand,
        c: DevicePtr,
        (m, n, k): (usize, usize, usize),
        batch: usize,
    ) -> Result<bool, CudaError> {
        if batch == 0 || m * n == 0 {
            return Ok(true);
        }
        if k == 0 {
            self.bind()?.zero(c, batch * m * n)?;
            return Ok(true);
        }
        let bf16 = self.matmul_precision() == crate::MatmulPrecision::Bf16;
        let p = plan(m, n, k, batch, self.multiprocessors().max(1) as usize, bf16);
        let grid_y = m.div_ceil(p.bm);
        let fits = [
            m, n, k, a.row, a.col, a.batch, b.row, b.col, b.batch, p.k_chunk,
        ]
        .iter()
        .all(|&v| i32::try_from(v).is_ok())
            && grid_y <= MAX_GRID_YZ
            && u32::try_from(n.div_ceil(p.bn)).is_ok()
            && p.splits <= MAX_GRID_YZ;
        if !fits {
            return Ok(false);
        }
        let family = if p.tensor_cores { "bgemm" } else { "sgemm" };
        let kernel = format!("{family}_{}x{}", p.bm, p.bn);
        let per_launch = (MAX_GRID_YZ / p.splits).max(1);
        let addr = |base: DevicePtr, elems: usize| base + 4 * elems as u64;
        for first in (0..batch).step_by(per_launch) {
            let count = (batch - first).min(per_launch);
            let out = addr(c, first * m * n);
            // With one split the kernel writes C directly; otherwise each
            // split writes a partial slab, summed below.
            let workspace = if p.splits > 1 {
                Some(Buffer::alloc(self, count * p.splits * m * n)?)
            } else {
                None
            };
            let target = workspace.as_ref().map_or(Arg::Ptr(out), Buffer::arg);
            let args = [
                Arg::I32(m as i32),
                Arg::I32(n as i32),
                Arg::I32(k as i32),
                Arg::Ptr(addr(a.addr, first * a.batch)),
                Arg::I32(a.row as i32),
                Arg::I32(a.col as i32),
                Arg::Ptr(addr(b.addr, first * b.batch)),
                Arg::I32(b.row as i32),
                Arg::I32(b.col as i32),
                target,
                Arg::I32(a.batch as i32),
                Arg::I32(b.batch as i32),
                Arg::I32(p.splits as i32),
                Arg::I32(p.k_chunk as i32),
            ];
            let grid = (
                n.div_ceil(p.bn) as u32,
                grid_y as u32,
                (count * p.splits) as u32,
            );
            self.launch(&kernel, grid, (256, 1, 1), &args)?;
            if let Some(ws) = &workspace {
                // Sum the splits: [count, splits, m·n] → [count, m·n].
                let (Some(outer), Some(len), Some(inner)) = (int(count), int(p.splits), int(m * n))
                else {
                    return Ok(false);
                };
                let args = [Arg::I32(0), outer, len, inner, ws.arg(), Arg::Ptr(out)];
                self.launch_1d("reduce_strided", count * m * n, &args)?;
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_fit_the_shape() {
        // Big square products: the widest tiles, no splitting.
        assert_eq!(
            plan(1024, 1024, 1024, 1, 24, false),
            Plan {
                bm: 128,
                bn: 128,
                splits: 1,
                k_chunk: 1024,
                tensor_cores: false,
            }
        );
        // A 128 edge needs at least 64 on the other side.
        assert_eq!(
            (
                plan(1024, 40, 64, 1, 24, false).bm,
                plan(1024, 40, 64, 1, 24, false).bn
            ),
            (64, 32)
        );
        assert_eq!(
            (
                plan(1024, 64, 64, 12, 24, false).bm,
                plan(1024, 64, 64, 12, 24, false).bn
            ),
            (128, 64)
        );
        // Thin output with a long K: small tiles and many K splits.
        let p = plan(64, 10, 784, 1, 24, false);
        assert_eq!((p.bm, p.bn), (64, 16));
        assert!(p.splits >= 16, "{p:?}");
        assert!(p.splits * p.k_chunk >= 784 && (p.splits - 1) * p.k_chunk < 784);
        assert_eq!(p.k_chunk % TK, 0);
        // Wide, short products: rectangular tiles.
        assert_eq!(
            (
                plan(8, 784, 9, 64, 24, false).bm,
                plan(8, 784, 9, 64, 24, false).bn
            ),
            (16, 64)
        );
        // Tensor cores only for outputs at least 48 wide on both sides.
        assert!(plan(1024, 1024, 1024, 1, 24, true).tensor_cores);
        assert!(plan(64, 48, 64, 1, 24, true).tensor_cores);
        assert!(!plan(1024, 40, 64, 1, 24, true).tensor_cores);
        // K too short to split.
        assert_eq!(plan(10, 10, 20, 1, 24, false).splits, 1);
    }
}
