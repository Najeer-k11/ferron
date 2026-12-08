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
            _ => return Err(Fail::Unsupported),
        };
        Ok(vec![out])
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
        // Group the source rows by destination (a counting sort, stable so
        // each destination sums its rows in their original order).
        let mut offsets = vec![0usize; rows + 1];
        for &i in indices {
            offsets[i + 1] += 1;
        }
        for r in 0..rows {
            offsets[r + 1] += offsets[r];
        }
        let mut next = offsets.clone();
        let mut order = vec![0usize; indices.len()];
        for (src_row, &i) in indices.iter().enumerate() {
            order[next[i]] = src_row;
            next[i] += 1;
        }
        let offsets = Buffer::upload_i32(self, offsets)?.ok_or(Fail::Unsupported)?;
        let order = Buffer::upload_i32(self, order)?.ok_or(Fail::Unsupported)?;
        let args = [
            int(rows)?,
            int(row)?,
            offsets.arg(),
            order.arg(),
            src.arg(),
            out.arg(),
        ];
        self.launch_n("index_add_rows", rows * row, &args)?;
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
