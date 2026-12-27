//! [`Backend`] for [`Device`]: lets ordinary `ferron_tensor::Tensor`s (and
//! so autograd, layers and optimizers) live and compute on the GPU.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ferron_tensor::Window2d;
use ferron_tensor::device::{
    Backend, BinaryOp, DeviceBuffer, DeviceOp, ReduceOp, StepRule, UnaryOp,
};

use crate::CudaError;
use crate::device::{Buffer, Device};
use crate::gemm::Operand;
use crate::sys::Arg;

/// Why an op did not run on the GPU.
enum Fail {
    /// Shape or size outside what the kernels handle: use the CPU quietly.
    Unsupported,
    /// The driver reported an error: use the CPU, but say so once.
    Cuda(CudaError),
}

/// Where the attention kernels find their operands (see `ATTN_LAYOUT` in
/// kernels.cu): batch strides of Q, K and O, row strides of the inputs and
/// the output, for blocks of `heads` heads.
#[derive(Clone, Copy)]
struct AttnLayout {
    packed: bool,
    heads: usize,
    q_bs: usize,
    k_bs: usize,
    rs: usize,
    o_bs: usize,
    o_rs: usize,
}

impl AttnLayout {
    /// Separate `[bh, tq, d]` / `[bh, tk, d]` tensors.
    fn contiguous(tq: usize, tk: usize, d: usize) -> Self {
        Self {
            packed: false,
            heads: 1,
            q_bs: tq * d,
            k_bs: tk * d,
            rs: d,
            o_bs: tq * d,
            o_rs: d,
        }
    }

    /// One `[n, t, 3·heads·d]` projection (Q, K, V side by side, heads
    /// within each), output `[n, t, heads·d]`.
    fn packed(t: usize, heads: usize, d: usize) -> Self {
        let width = heads * d;
        Self {
            packed: true,
            heads,
            q_bs: t * 3 * width,
            k_bs: t * 3 * width,
            rs: 3 * width,
            o_bs: t * width,
            o_rs: width,
        }
    }

    /// Floats spanned by Q (the whole packed projection), K and O.
    fn q_len(&self, bh: usize) -> usize {
        bh / self.heads * self.q_bs
    }

    fn k_len(&self, bh: usize) -> usize {
        bh / self.heads * self.k_bs
    }

    fn o_len(&self, bh: usize) -> usize {
        bh / self.heads * self.o_bs
    }

    fn args(&self) -> Result<[Arg; 6]> {
        Ok([
            int(self.heads)?,
            int(self.q_bs)?,
            int(self.k_bs)?,
            int(self.rs)?,
            int(self.o_bs)?,
            int(self.o_rs)?,
        ])
    }
}

/// Rows per partial sum in the layer-norm parameter gradients (as
/// `LN_CHUNK` in kernels.cu).
const LN_CHUNK: usize = 64;
impl From<CudaError> for Fail {
    fn from(e: CudaError) -> Fail {
        Fail::Cuda(e)
    }
}

type Result<T> = std::result::Result<T, Fail>;

/// The largest rank the strided kernels accept (after coalescing).
const MAX_RANK: usize = 6;

fn int(v: usize) -> Result<Arg> {
    i32::try_from(v)
        .map(Arg::I32)
        .map_err(|_| Fail::Unsupported)
}

fn f(v: f32) -> Arg {
    Arg::F32(v)
}

impl Backend for Device {
    fn id(&self) -> usize {
        self.id()
    }

    fn name(&self) -> String {
        format!("cuda:{} ({})", self.ordinal(), Device::name(self))
    }

    fn shared(&self) -> Arc<dyn Backend> {
        Arc::new(self.clone())
    }

    fn upload(&self, data: &[f32]) -> Option<DeviceBuffer> {
        Buffer::upload(self, data)
            .ok()
            .map(|b| Arc::new(b) as DeviceBuffer)
    }

    fn download(&self, buffer: &DeviceBuffer, dst: &mut [f32]) {
        let buffer = self
            .buffer(buffer)
            .unwrap_or_else(|_| panic!("buffer does not belong to {self:?}"));
        buffer
            .download(dst)
            .unwrap_or_else(|e| panic!("reading a tensor from {self:?} failed: {e}"));
    }

    fn run(&self, op: &DeviceOp<'_>) -> Option<Vec<DeviceBuffer>> {
        match self.execute(op) {
            Ok(out) => Some(
                out.into_iter()
                    .map(|b| Arc::new(b) as DeviceBuffer)
                    .collect(),
            ),
            Err(Fail::Unsupported) => None,
            Err(Fail::Cuda(e)) => {
                static WARNED: AtomicBool = AtomicBool::new(false);
                if !WARNED.swap(true, Ordering::Relaxed) {
                    eprintln!("ferron-cuda: {e}; running the operation on the CPU instead");
                }
                None
            }
        }
    }
}

impl Device {
    /// The [`Buffer`] behind a tensor's device buffer, if it is ours.
    fn buffer<'a>(&self, b: &'a DeviceBuffer) -> Result<&'a Buffer> {
        match (**b).downcast_ref::<Buffer>() {
            Some(buf) if buf.device().same_as(self) => Ok(buf),
            _ => Err(Fail::Unsupported),
        }
    }

    fn execute(&self, op: &DeviceOp<'_>) -> Result<Vec<Buffer>> {
        let out = match *op {
            DeviceOp::Fill { len, value } => {
                let out = Buffer::alloc(self, len)?;
                self.launch_n("fill", len, &[int(len)?, f(value), out.arg()])?;
                out
            }
            DeviceOp::Gather {
                src,
                offset,
                dims,
                strides,
            } => self.gather(self.buffer(src)?, offset, dims, strides)?,
            DeviceOp::Unary { op, src, len } => self.unary(op, self.buffer(src)?, len)?,
            DeviceOp::Binary {
                op,
                a,
                b,
                dims,
                a_strides,
                b_strides,
            } => {
                let (a, b) = (self.buffer(a)?, self.buffer(b)?);
                self.binary(op, a, b, dims, a_strides, b_strides)?
            }
            DeviceOp::Reduce {
                op,
                src,
                outer,
                len,
                inner,
            } => self.reduce(op, self.buffer(src)?, outer, len, inner)?,
            DeviceOp::SelectRows { src, indices, row } => {
                self.select_rows(self.buffer(src)?, indices, row)?
            }
            DeviceOp::IndexAddRows {
                src,
                indices,
                rows,
                row,
            } => self.index_add_rows(self.buffer(src)?, indices, rows, row)?,
            DeviceOp::LogSoftmax {
                src,
                outer,
                len,
                inner,
            } => self.log_softmax(0, self.buffer(src)?, None, (outer, len, inner))?,
            DeviceOp::LogSoftmaxBackward {
                grad,
                out,
                outer,
                len,
                inner,
            } => self.log_softmax(
                1,
                self.buffer(grad)?,
                Some(self.buffer(out)?),
                (outer, len, inner),
            )?,
            DeviceOp::Matmul {
                a,
                b,
                pairs,
                m,
                k,
                n,
                transpose_a,
                transpose_b,
            } => self.matmul(
                self.buffer(a)?,
                self.buffer(b)?,
                pairs,
                (m, k, n),
                (transpose_a, transpose_b),
            )?,
            DeviceOp::Concat { parts, outer } => {
                let total: usize = parts.iter().map(|p| p.1).sum();
                let out = Buffer::alloc(self, outer * total)?;
                let mut col = 0;
                for &(part, width) in parts {
                    let src = self.buffer(part)?;
                    let args = [
                        int(outer)?,
                        int(width)?,
                        src.arg(),
                        int(width)?,
                        out.arg(),
                        int(total)?,
                        int(col)?,
                    ];
                    self.launch_n("copy_block", outer * width, &args)?;
                    col += width;
                }
                out
            }
            DeviceOp::Pad {
                src,
                outer,
                width,
                before,
                after,
            } => {
                let src = self.buffer(src)?;
                let total = before + width + after;
                let out = Buffer::alloc(self, outer * total)?;
                let args = [
                    int(outer)?,
                    int(width)?,
                    int(before)?,
                    int(total)?,
                    src.arg(),
                    out.arg(),
                ];
                self.launch_n("pad_rows", outer * total, &args)?;
                out
            }
            DeviceOp::Im2col { src, nchw, window } => {
                let (oh, ow) = window.output_hw(nchw[2], nchw[3]);
                let (kh, kw) = window.kernel;
                let len = nchw[0] * nchw[1] * kh * kw * oh * ow;
                self.window_op("im2col", self.buffer(src)?, nchw, window, len, len)?
            }
            DeviceOp::Col2im { src, nchw, window } => {
                let len = nchw.iter().product();
                self.window_op("col2im", self.buffer(src)?, nchw, window, len, len)?
            }
            DeviceOp::MaxPool2d { src, nchw, window } => {
                let (oh, ow) = window.output_hw(nchw[2], nchw[3]);
                let len = nchw[0] * nchw[1] * oh * ow;
                self.window_op("max_pool2d", self.buffer(src)?, nchw, window, len, len)?
            }
            DeviceOp::MaxPool2dBackward {
                src,
                grad,
                nchw,
                window,
            } => {
                let (src, grad) = (self.buffer(src)?, self.buffer(grad)?);
                let (oh, ow) = window.output_hw(nchw[2], nchw[3]);
                let pooled = nchw[0] * nchw[1] * oh * ow;
                let out = Buffer::zeros(self, nchw.iter().product())?;
                let mut args = window_args(nchw, window)?;
                args.extend([src.arg(), grad.arg(), out.arg()]);
                self.launch_n("max_pool2d_backward", pooled, &args)?;
                out
            }
            DeviceOp::Step {
                rule,
                param,
                grad,
                state,
                len,
            } => {
                let state = state
                    .iter()
                    .map(|s| self.buffer(s))
                    .collect::<Result<Vec<_>>>()?;
                return self.step(rule, self.buffer(param)?, self.buffer(grad)?, &state, len);
            }
            DeviceOp::Attention {
                q,
                k,
                v,
                bh,
                tq,
                tk,
                d,
                scale,
                causal,
            } => {
                let geometry = (bh, tq, tk, d, scale, causal);
                let inputs = [
                    self.buffer(q)?.arg(),
                    self.buffer(k)?.arg(),
                    self.buffer(v)?.arg(),
                ];
                return self.attention(geometry, AttnLayout::contiguous(tq, tk, d), inputs, None);
            }
            DeviceOp::AttentionBackward {
                q,
                k,
                v,
                out,
                lse,
                grad,
                bh,
                tq,
                tk,
                d,
                scale,
                causal,
            } => {
                let geometry = (bh, tq, tk, d, scale, causal);
                let inputs = [
                    self.buffer(q)?.arg(),
                    self.buffer(k)?.arg(),
                    self.buffer(v)?.arg(),
                ];
                let saved = [self.buffer(out)?, self.buffer(lse)?, self.buffer(grad)?];
                return self.attention(
                    geometry,
                    AttnLayout::contiguous(tq, tk, d),
                    inputs,
                    Some(saved),
                );
            }
            DeviceOp::PackedAttention {
                qkv,
                n,
                t,
                heads,
                d,
                scale,
                causal,
            } => {
                let qkv = self.buffer(qkv)?;
                let width = heads * d;
                let inputs = [
                    qkv.arg(),
                    Arg::Ptr(qkv.addr(width)),
                    Arg::Ptr(qkv.addr(2 * width)),
                ];
                let geometry = (n * heads, t, t, d, scale, causal);
                return self.attention(geometry, AttnLayout::packed(t, heads, d), inputs, None);
            }
            DeviceOp::PackedAttentionBackward {
                qkv,
                out,
                lse,
                grad,
                n,
                t,
                heads,
                d,
                scale,
                causal,
            } => {
                let qkv = self.buffer(qkv)?;
                let width = heads * d;
                let inputs = [
                    qkv.arg(),
                    Arg::Ptr(qkv.addr(width)),
                    Arg::Ptr(qkv.addr(2 * width)),
                ];
                let saved = [self.buffer(out)?, self.buffer(lse)?, self.buffer(grad)?];
                let geometry = (n * heads, t, t, d, scale, causal);
                return self.attention(
                    geometry,
                    AttnLayout::packed(t, heads, d),
                    inputs,
                    Some(saved),
                );
            }
            DeviceOp::BiasGelu {
                x,
                bias,
                grad,
                rows,
                dim,
            } => {
                let n = rows * dim;
                let out = Buffer::alloc(self, n)?;
                let grad = match grad {
                    Some(g) => Some(self.buffer(g)?),
                    None => None,
                };
                let args = [
                    int(n)?,
                    int(dim)?,
                    self.buffer(x)?.arg(),
                    self.buffer(bias)?.arg(),
                    grad.map_or(Arg::Ptr(0), |g| g.arg()),
                    out.arg(),
                ];
                self.launch_n("bias_gelu", n, &args)?;
                return Ok(vec![out]);
            }
            DeviceOp::LayerNorm {
                x,
                gamma,
                beta,
                rows,
                dim,
                eps,
            } => {
                let (y, mean, rstd) = (
                    Buffer::alloc(self, rows * dim)?,
                    Buffer::alloc(self, rows)?,
                    Buffer::alloc(self, rows)?,
                );
                let args = [
                    int(rows)?,
                    int(dim)?,
                    f(eps),
                    self.buffer(x)?.arg(),
                    self.buffer(gamma)?.arg(),
                    self.buffer(beta)?.arg(),
                    y.arg(),
                    mean.arg(),
                    rstd.arg(),
                ];
                int(rows * dim)?;
                let blocks = u32::try_from(rows.div_ceil(8)).map_err(|_| Fail::Unsupported)?;
                self.launch("layer_norm_fwd", (blocks, 1, 1), (256, 1, 1), &args)?;
                return Ok(vec![y, mean, rstd]);
            }
            DeviceOp::LayerNormBackward {
                x,
                gamma,
                mean,
                rstd,
                grad,
                rows,
                dim,
            } => {
                int(rows * dim)?;
                let (x, mean, rstd, grad) = (
                    self.buffer(x)?,
                    self.buffer(mean)?,
                    self.buffer(rstd)?,
                    self.buffer(grad)?,
                );
                let dx = Buffer::alloc(self, rows * dim)?;
                let blocks = u32::try_from(rows.div_ceil(8)).map_err(|_| Fail::Unsupported)?;
                let args = [
                    int(rows)?,
                    int(dim)?,
                    x.arg(),
                    self.buffer(gamma)?.arg(),
                    mean.arg(),
                    rstd.arg(),
                    grad.arg(),
                    dx.arg(),
                ];
                self.launch("layer_norm_bwd_dx", (blocks, 1, 1), (256, 1, 1), &args)?;
                // dγ, dβ: per-chunk partial sums, then a fixed-order sum.
                let chunks = rows.div_ceil(LN_CHUNK);
                let (pg, pb) = (
                    Buffer::alloc(self, chunks * dim)?,
                    Buffer::alloc(self, chunks * dim)?,
                );
                let grid = (
                    u32::try_from(dim.div_ceil(32)).map_err(|_| Fail::Unsupported)?,
                    u32::try_from(chunks)
                        .ok()
                        .filter(|&c| c <= 65535)
                        .ok_or(Fail::Unsupported)?,
                    1,
                );
                let args = [
                    int(rows)?,
                    int(dim)?,
                    x.arg(),
                    mean.arg(),
                    rstd.arg(),
                    grad.arg(),
                    pg.arg(),
                    pb.arg(),
                ];
                self.launch("layer_norm_bwd_params", grid, (256, 1, 1), &args)?;
                let dg = self.reduce(ReduceOp::Sum, &pg, 1, chunks, dim)?;
                let db = self.reduce(ReduceOp::Sum, &pb, 1, chunks, dim)?;
                return Ok(vec![dx, dg, db]);
            }
            DeviceOp::GatherDot {
                a,
                b,
                a_rows,
                b_rows,
                width,
            } => {
                let n = a_rows.len();
                let (a, b) = (self.buffer(a)?, self.buffer(b)?);
                let out = Buffer::alloc(self, n)?;
                let ai =
                    Buffer::upload_i32(self, a_rows.iter().copied())?.ok_or(Fail::Unsupported)?;
                let bi =
                    Buffer::upload_i32(self, b_rows.iter().copied())?.ok_or(Fail::Unsupported)?;
                let blocks = u32::try_from(n.div_ceil(8)).map_err(|_| Fail::Unsupported)?;
                let args = [
                    int(n)?,
                    int(width)?,
                    ai.arg(),
                    bi.arg(),
                    a.arg(),
                    b.arg(),
                    out.arg(),
                ];
                self.launch("gather_dot", (blocks, 1, 1), (256, 1, 1), &args)?;
                out
            }
            DeviceOp::ScatterWeighted {
                src,
                weights,
                src_rows,
                dest_rows,
                rows,
                width,
            } => {
                let (x, w) = (self.buffer(src)?, self.buffer(weights)?);
                let out = Buffer::zeros(self, rows * width)?;
                let (order, dests, offsets) = group_by_destination(dest_rows, rows);
                let touched = dests.len();
                if touched > 0 && width > 0 {
                    let upload = |v: &[usize]| {
                        Buffer::upload_i32(self, v.iter().copied())?.ok_or(Fail::Unsupported)
                    };
                    let (dests, offsets) = (upload(&dests)?, upload(&offsets)?);
                    let (order, src_idx) = (upload(&order)?, upload(src_rows)?);
                    let args = [
                        int(touched)?,
                        int(width)?,
                        dests.arg(),
                        offsets.arg(),
                        order.arg(),
                        src_idx.arg(),
                        w.arg(),
                        x.arg(),
                        out.arg(),
                    ];
                    self.launch_n("scatter_weighted", touched * width, &args)?;
                }
                out
            }
            DeviceOp::ProductKeyTopK {
                s1,
                s2,
                rows,
                keys,
                k,
            } => {
                // The kernel's shared-memory tables (PK_MAX_* in kernels.cu);
                // slot numbers must also be exact in f32.
                if keys > 1024 || k > 64 || k == 0 || k > keys || keys * keys > 1 << 24 {
                    return Err(Fail::Unsupported);
                }
                let (s1, s2) = (self.buffer(s1)?, self.buffer(s2)?);
                int(rows * keys)?;
                let out = Buffer::alloc(self, rows * k)?;
                let blocks = u32::try_from(rows).map_err(|_| Fail::Unsupported)?;
                let args = [
                    int(rows)?,
                    int(keys)?,
                    int(k)?,
                    s1.arg(),
                    s2.arg(),
                    out.arg(),
                ];
                if rows > 0 {
                    self.launch("product_key_topk", (blocks, 1, 1), (256, 1, 1), &args)?;
                }
                out
            }
            _ => return Err(Fail::Unsupported),
        };
        Ok(vec![out])
    }

    /// Fused attention over `geometry` = (batch·heads, tq, tk, head size,
    /// scale, causal) with Q, K, V at `inputs` laid out as `layout` says:
    /// forward gives `[O, L]`; given `[O, L, dO]`, backward gives `[dQ, dK,
    /// dV]` (contiguous) or the single packed `[dQKV]`. Head sizes up to 64
    /// only; larger ones decline and run as separate operations.
    #[allow(clippy::type_complexity)]
    fn attention(
        &self,
        (bh, tq, tk, d, scale, causal): (usize, usize, usize, usize, f32, bool),
        layout: AttnLayout,
        [q, k, v]: [Arg; 3],
        backward: Option<[&Buffer; 3]>,
    ) -> Result<Vec<Buffer>> {
        // Head size 64 with BF16 precision: the tensor-core kernels (64-row
        // blocks of 128 threads); otherwise the FP32 kernels.
        let tensor_cores = d == 64 && self.matmul_precision() == crate::MatmulPrecision::Bf16;
        let dm = match d {
            1..=32 => 32,
            33..=64 => 64,
            _ => return Err(Fail::Unsupported),
        };
        let (suffix, threads, fwd_rows, bwd_rows) = if tensor_cores {
            ("tc".to_string(), 128, 64, 64)
        } else {
            (dm.to_string(), 256, 64, 32)
        };
        let blocks =
            |n: usize, tile: usize| u32::try_from(n.div_ceil(tile)).map_err(|_| Fail::Unsupported);
        let heads = u32::try_from(bh)
            .ok()
            .filter(|&h| h as usize <= 65535)
            .ok_or(Fail::Unsupported)?;
        // Every index the kernels form must fit in 32 bits.
        int(layout.q_len(bh))?;
        int(layout.k_len(bh))?;
        int(layout.o_len(bh))?;
        let mut head = vec![
            int(tq)?,
            int(tk)?,
            int(d)?,
            f(scale),
            int(usize::from(causal))?,
        ];
        head.extend(layout.args()?);
        match backward {
            None => {
                let out = Buffer::alloc(self, layout.o_len(bh))?;
                let lse = Buffer::alloc(self, bh * tq)?;
                let mut args = head.clone();
                args.extend([q, k, v, out.arg(), lse.arg()]);
                self.launch(
                    &format!("attn_fwd_{suffix}"),
                    (blocks(tq, fwd_rows)?, heads, 1),
                    (threads, 1, 1),
                    &args,
                )?;
                Ok(vec![out, lse])
            }
            Some([out, lse, grad]) => {
                let delta = Buffer::alloc(self, bh * tq)?;
                let rows = [
                    int(bh * tq)?,
                    int(d)?,
                    int(tq)?,
                    int(layout.heads)?,
                    int(layout.o_bs)?,
                    int(layout.o_rs)?,
                    out.arg(),
                    grad.arg(),
                    delta.arg(),
                ];
                self.launch_n("attn_bwd_delta", bh * tq, &rows)?;
                let saved = [q, k, v, grad.arg(), lse.arg(), delta.arg()];
                // Gradients in the inputs' layout: one packed buffer, or three.
                let (grads, dq, dk, dv) = if layout.packed {
                    let dqkv = Buffer::alloc(self, layout.q_len(bh))?;
                    let width = layout.heads * d;
                    let (dq, dk, dv) = (
                        dqkv.arg(),
                        Arg::Ptr(dqkv.addr(width)),
                        Arg::Ptr(dqkv.addr(2 * width)),
                    );
                    (vec![dqkv], dq, dk, dv)
                } else {
                    let (dq, dk, dv) = (
                        Buffer::alloc(self, bh * tq * d)?,
                        Buffer::alloc(self, bh * tk * d)?,
                        Buffer::alloc(self, bh * tk * d)?,
                    );
                    let args = (dq.arg(), dk.arg(), dv.arg());
                    (vec![dq, dk, dv], args.0, args.1, args.2)
                };
                let mut args = head.clone();
                args.extend(saved.iter().copied());
                args.extend([dk, dv]);
                self.launch(
                    &format!("attn_bwd_kv_{suffix}"),
                    (blocks(tk, bwd_rows)?, heads, 1),
                    (threads, 1, 1),
                    &args,
                )?;
                let mut args = head;
                args.extend(saved);
                args.push(dq);
                self.launch(
                    &format!("attn_bwd_q_{suffix}"),
                    (blocks(tq, bwd_rows)?, heads, 1),
                    (threads, 1, 1),
                    &args,
                )?;
                Ok(grads)
            }
        }
    }

    /// One thread per element, in blocks of 256.
    fn launch_n(&self, kernel: &str, n: usize, args: &[Arg]) -> Result<()> {
        if n > 0 {
            self.launch_1d(kernel, n, args)?;
        }
        Ok(())
    }

    fn gather(
        &self,
        src: &Buffer,
        offset: usize,
        dims: &[usize],
        strides: &[usize],
    ) -> Result<Buffer> {
        if dims.len() > MAX_RANK {
            return Err(Fail::Unsupported);
        }
        let n: usize = dims.iter().product();
        let out = Buffer::alloc(self, n)?;
        let mut args = vec![
            int(n)?,
            int(dims.len())?,
            out.arg(),
            src.arg(),
            int(offset)?,
        ];
        args.extend(padded(dims, 1)?);
        args.extend(padded(strides, 0)?);
        self.launch_n("gather", n, &args)?;
        Ok(out)
    }

    fn unary(&self, op: UnaryOp, src: &Buffer, len: usize) -> Result<Buffer> {
        let (code, p, q) = match op {
            UnaryOp::Neg => (0, 0.0, 0.0),
            UnaryOp::Exp => (1, 0.0, 0.0),
            UnaryOp::Ln => (2, 0.0, 0.0),
            UnaryOp::Sqrt => (3, 0.0, 0.0),
            UnaryOp::Abs => (4, 0.0, 0.0),
            UnaryOp::Relu => (5, 0.0, 0.0),
            UnaryOp::Sigmoid => (6, 0.0, 0.0),
            UnaryOp::Tanh => (7, 0.0, 0.0),
            UnaryOp::Powf(e) => (8, e, 0.0),
            UnaryOp::AddScalar(s) => (9, s, 0.0),
            UnaryOp::MulScalar(s) => (10, s, 0.0),
            UnaryOp::Clamp(lo, hi) => (11, lo, hi),
            UnaryOp::Gelu => (12, 0.0, 0.0),
            _ => return Err(Fail::Unsupported),
        };
        let out = Buffer::alloc(self, len)?;
        let args = [Arg::I32(code), int(len)?, src.arg(), out.arg(), f(p), f(q)];
        self.launch_n("unary", len, &args)?;
        Ok(out)
    }

    fn binary(
        &self,
        op: BinaryOp,
        a: &Buffer,
        b: &Buffer,
        dims: &[usize],
        sa: &[usize],
        sb: &[usize],
    ) -> Result<Buffer> {
        let code = match op {
            BinaryOp::Add => 0,
            BinaryOp::Sub => 1,
            BinaryOp::Mul => 2,
            BinaryOp::Div => 3,
            BinaryOp::ReluBackward => 4,
            BinaryOp::SigmoidBackward => 5,
            BinaryOp::TanhBackward => 6,
            BinaryOp::GeluBackward => 7,
            _ => return Err(Fail::Unsupported),
        };
        if dims.len() > MAX_RANK {
            return Err(Fail::Unsupported);
        }
        let n: usize = dims.iter().product();
        let out = Buffer::alloc(self, n)?;
        let mut args = vec![
            Arg::I32(code),
            int(n)?,
            int(dims.len())?,
            a.arg(),
            b.arg(),
            out.arg(),
        ];
        args.extend(padded(dims, 1)?);
        args.extend(padded(sa, 0)?);
        args.extend(padded(sb, 0)?);
        self.launch_n("binary", n, &args)?;
        Ok(out)
    }

    fn reduce(
        &self,
        op: ReduceOp,
        src: &Buffer,
        outer: usize,
        len: usize,
        inner: usize,
    ) -> Result<Buffer> {
        let code = match op {
            ReduceOp::Sum => 0,
            ReduceOp::Max => 1,
            ReduceOp::Min => 2,
            _ => return Err(Fail::Unsupported),
        };
        let out = Buffer::alloc(self, outer * inner)?;
        if outer * inner == 0 {
            return Ok(out);
        }
        if inner == 1 {
            // A block per row, reducing in shared memory.
            let blocks = u32::try_from(outer).map_err(|_| Fail::Unsupported)?;
            let args = [Arg::I32(code), int(outer)?, int(len)?, src.arg(), out.arg()];
            self.launch("reduce_rows", (blocks, 1, 1), (256, 1, 1), &args)?;
        } else {
            let args = [
                Arg::I32(code),
                int(outer)?,
                int(len)?,
                int(inner)?,
                src.arg(),
                out.arg(),
            ];
            self.launch_n("reduce_strided", outer * inner, &args)?;
        }
        Ok(out)
    }

    fn select_rows(&self, src: &Buffer, indices: &[usize], row: usize) -> Result<Buffer> {
        let out = Buffer::alloc(self, indices.len() * row)?;
        if out.len() == 0 {
            return Ok(out);
        }
        let idx = Buffer::upload_i32(self, indices.iter().copied())?.ok_or(Fail::Unsupported)?;
        let args = [
            int(indices.len())?,
            int(row)?,
            idx.arg(),
            src.arg(),
            out.arg(),
        ];
        self.launch_n("select_rows", indices.len() * row, &args)?;
        Ok(out)
    }

    fn index_add_rows(
        &self,
        src: &Buffer,
        indices: &[usize],
        rows: usize,
        row: usize,
    ) -> Result<Buffer> {
        let out = Buffer::zeros(self, rows * row)?;
        if out.len() == 0 || indices.is_empty() {
            return Ok(out);
        }
        let (order, dests, offsets) = group_by_destination(indices, rows);
        let touched = dests.len();
        let dests = Buffer::upload_i32(self, dests)?.ok_or(Fail::Unsupported)?;
        let offsets = Buffer::upload_i32(self, offsets)?.ok_or(Fail::Unsupported)?;
        let order = Buffer::upload_i32(self, order)?.ok_or(Fail::Unsupported)?;
        let args = [
            int(touched)?,
            int(row)?,
            dests.arg(),
            offsets.arg(),
            order.arg(),
            src.arg(),
            out.arg(),
        ];
        self.launch_n("index_add_rows", touched * row, &args)?;
        Ok(out)
    }

    /// Mode 0: log-softmax of `x`; mode 1: its gradient, with `x` the
    /// upstream gradient and `y` the forward output.
    fn log_softmax(
        &self,
        mode: i32,
        x: &Buffer,
        y: Option<&Buffer>,
        (outer, len, inner): (usize, usize, usize),
    ) -> Result<Buffer> {
        let out = Buffer::alloc(self, outer * len * inner)?;
        if out.len() == 0 {
            return Ok(out);
        }
        let y = y.map_or(Arg::Ptr(0), Buffer::arg);
        if inner == 1 {
            let blocks = u32::try_from(outer).map_err(|_| Fail::Unsupported)?;
            let args = [
                Arg::I32(mode),
                int(outer)?,
                int(len)?,
                x.arg(),
                y,
                out.arg(),
            ];
            self.launch("log_softmax_rows", (blocks, 1, 1), (256, 1, 1), &args)?;
        } else {
            let args = [
                Arg::I32(mode),
                int(outer)?,
                int(len)?,
                int(inner)?,
                x.arg(),
                y,
                out.arg(),
            ];
            self.launch_n("log_softmax_lanes", outer * inner, &args)?;
        }
        Ok(out)
    }

    fn matmul(
        &self,
        a: &Buffer,
        b: &Buffer,
        pairs: &[(usize, usize)],
        (m, k, n): (usize, usize, usize),
        (ta, tb): (bool, bool),
    ) -> Result<Buffer> {
        let out = Buffer::alloc(self, pairs.len() * m * n)?;
        if pairs.is_empty() || m * n == 0 {
            return Ok(out);
        }
        if k == 0 {
            return Ok(Buffer::zeros(self, pairs.len() * m * n)?);
        }
        // Matrix `z` of a batch is usually at a fixed stride (0 when one
        // side is broadcast): then a single GEMM call covers the batch.
        let (a0, b0) = pairs[0];
        let (da, db) = match pairs.get(1) {
            Some(&(a1, b1)) => (a1.checked_sub(a0), b1.checked_sub(b0)),
            None => (Some(0), Some(0)),
        };
        let at = |base: usize, step: usize, z: usize| z.checked_mul(step)?.checked_add(base);
        let (da, db, affine) = match (da, db) {
            (Some(da), Some(db)) => {
                let fits = pairs
                    .iter()
                    .enumerate()
                    .all(|(z, &(i, j))| at(a0, da, z) == Some(i) && at(b0, db, z) == Some(j));
                (da, db, fits)
            }
            _ => (0, 0, false),
        };
        // Row-major blocks: A(r, c) = a[r·k + c], or a[c·m + r] when stored
        // transposed as [k, m]; likewise B(r, c) = b[r·n + c] or b[c·k + r].
        let (a_row, a_col) = if ta { (1, m) } else { (k, 1) };
        let (b_row, b_col) = if tb { (1, k) } else { (n, 1) };
        let operands = |ai: usize, bj: usize, (sa, sb): (usize, usize)| {
            (
                Operand {
                    addr: a.addr(ai * m * k),
                    row: a_row,
                    col: a_col,
                    batch: sa,
                },
                Operand {
                    addr: b.addr(bj * k * n),
                    row: b_row,
                    col: b_col,
                    batch: sb,
                },
            )
        };
        let done = if affine {
            let (oa, ob) = operands(a0, b0, (da * m * k, db * k * n));
            self.gemm(oa, ob, out.addr(0), (m, n, k), pairs.len())?
        } else {
            let mut all = true;
            for (z, &(ai, bj)) in pairs.iter().enumerate() {
                let (oa, ob) = operands(ai, bj, (0, 0));
                all &= self.gemm(oa, ob, out.addr(z * m * n), (m, n, k), 1)?;
            }
            all
        };
        if !done {
            return Err(Fail::Unsupported);
        }
        Ok(out)
    }

    fn window_op(
        &self,
        kernel: &str,
        src: &Buffer,
        nchw: [usize; 4],
        window: Window2d,
        out_len: usize,
        threads: usize,
    ) -> Result<Buffer> {
        let out = Buffer::alloc(self, out_len)?;
        let mut args = window_args(nchw, window)?;
        args.extend([src.arg(), out.arg()]);
        self.launch_n(kernel, threads, &args)?;
        Ok(out)
    }

    fn step(
        &self,
        rule: StepRule,
        param: &Buffer,
        grad: &Buffer,
        state: &[&Buffer],
        len: usize,
    ) -> Result<Vec<Buffer>> {
        let new = || Buffer::alloc(self, len);
        let null = Arg::Ptr(0);
        match (rule, state) {
            (
                StepRule::Sgd {
                    lr,
                    momentum,
                    weight_decay,
                },
                [],
            ) => {
                let w = new()?;
                let args = [
                    int(len)?,
                    f(lr),
                    f(momentum),
                    f(weight_decay),
                    Arg::I32(0),
                    param.arg(),
                    grad.arg(),
                    null,
                    w.arg(),
                    null,
                ];
                self.launch_n("sgd_step", len, &args)?;
                Ok(vec![w])
            }
            (
                StepRule::Sgd {
                    lr,
                    momentum,
                    weight_decay,
                },
                [vel],
            ) => {
                let (w, v) = (new()?, new()?);
                let args = [
                    int(len)?,
                    f(lr),
                    f(momentum),
                    f(weight_decay),
                    Arg::I32(1),
                    param.arg(),
                    grad.arg(),
                    vel.arg(),
                    w.arg(),
                    v.arg(),
                ];
                self.launch_n("sgd_step", len, &args)?;
                Ok(vec![w, v])
            }
            (
                StepRule::Adam {
                    lr,
                    beta1,
                    beta2,
                    eps,
                    weight_decay,
                    bias_correction1,
                    bias_correction2,
                },
                [m, v],
            ) => {
                let (w2, m2, v2) = (new()?, new()?, new()?);
                let args = [
                    int(len)?,
                    f(lr),
                    f(beta1),
                    f(beta2),
                    f(eps),
                    f(weight_decay),
                    f(bias_correction1),
                    f(bias_correction2),
                    param.arg(),
                    grad.arg(),
                    m.arg(),
                    v.arg(),
                    w2.arg(),
                    m2.arg(),
                    v2.arg(),
                ];
                self.launch_n("adam_step", len, &args)?;
                Ok(vec![w2, m2, v2])
            }
            (
                StepRule::RmsProp {
                    lr,
                    alpha,
                    eps,
                    momentum,
                    weight_decay,
                },
                [sq, buf],
            ) => {
                let (w2, sq2, buf2) = (new()?, new()?, new()?);
                let args = [
                    int(len)?,
                    f(lr),
                    f(alpha),
                    f(eps),
                    f(momentum),
                    f(weight_decay),
                    param.arg(),
                    grad.arg(),
                    sq.arg(),
                    buf.arg(),
                    w2.arg(),
                    sq2.arg(),
                    buf2.arg(),
                ];
                self.launch_n("rmsprop_step", len, &args)?;
                Ok(vec![w2, sq2, buf2])
            }
            _ => Err(Fail::Unsupported),
        }
    }
}

/// `n, c, h, w, kh, kw, sh, sw, ph, pw, oh, ow` as kernel arguments.
fn window_args(nchw: [usize; 4], window: Window2d) -> Result<Vec<Arg>> {
    let (oh, ow) = window.output_hw(nchw[2], nchw[3]);
    let all = [
        nchw[0],
        nchw[1],
        nchw[2],
        nchw[3],
        window.kernel.0,
        window.kernel.1,
        window.stride.0,
        window.stride.1,
        window.padding.0,
        window.padding.1,
        oh,
        ow,
    ];
    all.into_iter().map(int).collect()
}

/// `values` padded to [`MAX_RANK`] entries with `fill`, as kernel arguments.
fn padded(values: &[usize], fill: usize) -> Result<Vec<Arg>> {
    let mut v: Vec<usize> = values.to_vec();
    v.resize(MAX_RANK, fill);
    v.into_iter().map(int).collect()
}

/// Groups source rows by destination for `index_add_rows`: the source rows
/// in destination order (a stable order, so each destination sums its rows
/// in their original order, like the CPU), the touched destinations, and
/// where each one's rows start in that order (plus a final end).
///
/// Indices that are already sorted need one pass. Otherwise a counting
/// sort, linear in the indices and the output rows, when the
/// output is not much larger than the index list (embedding and memory
/// gradients); otherwise a comparison sort, which only pays for the
/// destinations actually touched. Both give the same result.
fn group_by_destination(indices: &[usize], rows: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let n = indices.len();
    let mut dests = Vec::new();
    let mut offsets = Vec::new();
    if indices.is_sorted() {
        // Already grouped (a weighted read's outputs): runs of equal
        // destinations, in order.
        for (j, &d) in indices.iter().enumerate() {
            if dests.last() != Some(&d) {
                dests.push(d);
                offsets.push(j);
            }
        }
        offsets.push(n);
        return ((0..n).collect(), dests, offsets);
    }
    if rows <= 4 * n + 4096 {
        // start[d]: where destination d's rows begin.
        let mut start = vec![0usize; rows + 1];
        for &d in indices {
            start[d + 1] += 1;
        }
        for d in 0..rows {
            if start[d + 1] > 0 {
                dests.push(d);
                offsets.push(start[d]);
            }
            start[d + 1] += start[d];
        }
        offsets.push(n);
        let mut order = vec![0; n];
        for (src_row, &d) in indices.iter().enumerate() {
            order[start[d]] = src_row;
            start[d] += 1;
        }
        return (order, dests, offsets);
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&src_row| indices[src_row]);
    for (j, &src_row) in order.iter().enumerate() {
        let d = indices[src_row];
        if dests.last() != Some(&d) {
            dests.push(d);
            offsets.push(j);
        }
    }
    offsets.push(n);
    (order, dests, offsets)
}

#[cfg(test)]
mod tests {
    use super::group_by_destination;

    #[test]
    fn both_groupings_agree() {
        let mut x: u64 = 7;
        let mut next = |m: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % m as u64) as usize
        };
        for (case, &(n, rows)) in [
            (0, 5),
            (1, 1),
            (10, 3),
            (1000, 64),
            (500, 100_000),
            (300, 4000),
            (1000, 64),
            (500, 100_000),
        ]
        .iter()
        .enumerate()
        {
            let mut indices: Vec<usize> = (0..n).map(|_| next(rows)).collect();
            if case >= 6 {
                indices.sort_unstable(); // the already-sorted path
            }
            let got = group_by_destination(&indices, rows);
            // The comparison-sort path, as a reference.
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by_key(|&r| indices[r]);
            assert_eq!(got.0, order, "{n} indices, {rows} rows");
            let mut dests: Vec<usize> = indices.clone();
            dests.sort_unstable();
            dests.dedup();
            assert_eq!(got.1, dests);
            assert_eq!(got.2.len(), dests.len() + 1);
            assert_eq!(got.2.last(), Some(&n));
            for (w, &d) in got.2.windows(2).zip(&got.1) {
                assert!(w[0] < w[1]);
                assert!(got.0[w[0]..w[1]].iter().all(|&r| indices[r] == d));
            }
        }
    }
}
