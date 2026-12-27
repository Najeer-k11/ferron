//! Devices: tensors whose storage lives on an accelerator (e.g. a GPU).
//!
//! `ferron-tensor` knows nothing about any particular accelerator. A
//! backend crate (such as `ferron-cuda`) implements [`Backend`]; a tensor
//! moved there with [`Tensor::to_device`] keeps an opaque
//! [`DeviceBuffer`] instead of host memory.
//!
//! Operations dispatch on placement:
//!
//! * if any operand lives on a device, the op is offered to that backend as
//!   a [`DeviceOp`] (host operands are uploaded first) and the result stays
//!   on the device;
//! * if the backend has no kernel for it (it returns `None`), or nothing is
//!   on a device, the CPU implementation runs. Reading a device tensor's
//!   values downloads them once and caches the copy.
//!
//! So every operation works on every tensor — the backend only decides
//! which ones are fast. Device buffers are immutable and shared: `clone`
//! and `reshape` of a device tensor copy no data.

use std::any::Any;
use std::cell::Cell;
use std::fmt;
use std::sync::{Arc, OnceLock};

use crate::conv::Window2d;
use crate::shape::{broadcast_shape, broadcast_strides, coalesce2, numel, strides};
use crate::tensor::{MatmulGeometry, Tensor};

/// Device memory owned by a [`Backend`]; opaque to everything else.
pub type DeviceBuffer = Arc<dyn Any + Send + Sync>;

/// Element-wise functions of one tensor.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum UnaryOp {
    Neg,
    Exp,
    Ln,
    Sqrt,
    Abs,
    Relu,
    Sigmoid,
    Tanh,
    Powf(f32),
    AddScalar(f32),
    MulScalar(f32),
    Clamp(f32, f32),
    /// GELU, tanh approximation (see [`Tensor::gelu`](crate::Tensor::gelu)).
    Gelu,
}

/// Element-wise functions of two (broadcast) tensors `a ∘ b`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    /// `a` where `b > 0`, else 0 (ReLU gradient; `b` is the input).
    ReluBackward,
    /// `a · b · (1 − b)` (sigmoid gradient; `b` is the output).
    SigmoidBackward,
    /// `a · (1 − b²)` (tanh gradient; `b` is the output).
    TanhBackward,
    /// `a · gelu′(b)` (GELU gradient; `b` is the input).
    GeluBackward,
}

/// Reductions along one axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReduceOp {
    Sum,
    Max,
    Min,
}

/// One fused optimizer update (see [`Tensor::apply_step`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum StepRule {
    /// State: `[velocity]` if `momentum != 0`, else none.
    Sgd {
        lr: f32,
        momentum: f32,
        weight_decay: f32,
    },
    /// State: `[m, v]`. `bias_correction{1,2}` are `1 − βᵗ`.
    Adam {
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        bias_correction1: f32,
        bias_correction2: f32,
    },
    /// State: `[square_avg, momentum_buffer]`.
    RmsProp {
        lr: f32,
        alpha: f32,
        eps: f32,
        momentum: f32,
        weight_decay: f32,
    },
}

impl StepRule {
    /// How many state tensors the rule keeps per parameter.
    pub fn state_len(&self) -> usize {
        match self {
            StepRule::Sgd { momentum, .. } => usize::from(*momentum != 0.0),
            StepRule::Adam { .. } | StepRule::RmsProp { .. } => 2,
        }
    }
}

/// An operation offered to a [`Backend`]. Every variant produces new
/// buffers (inputs are never modified); shapes are given flattened, so a
/// backend only needs the sizes described on each variant.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum DeviceOp<'a> {
    /// `len` copies of `value`.
    Fill { len: usize, value: f32 },
    /// A strided gather into a contiguous output of shape `dims`:
    /// `out[i₀,…] = src[offset + Σ iⱼ·strides[j]]` (strides may be 0).
    Gather {
        src: &'a DeviceBuffer,
        offset: usize,
        dims: &'a [usize],
        strides: &'a [usize],
    },
    /// `out[i] = op(src[i])` for `i < len`.
    Unary {
        op: UnaryOp,
        src: &'a DeviceBuffer,
        len: usize,
    },
    /// `out[i₀,…] = a[Σ iⱼ·a_strides[j]] ∘ b[Σ iⱼ·b_strides[j]]`, output
    /// contiguous of shape `dims`.
    Binary {
        op: BinaryOp,
        a: &'a DeviceBuffer,
        b: &'a DeviceBuffer,
        dims: &'a [usize],
        a_strides: &'a [usize],
        b_strides: &'a [usize],
    },
    /// Reduces the middle axis of `src` viewed as `[outer, len, inner]`,
    /// giving `[outer, inner]`.
    Reduce {
        op: ReduceOp,
        src: &'a DeviceBuffer,
        outer: usize,
        len: usize,
        inner: usize,
    },
    /// Gathers rows: `out[r] = src[indices[r]]`, rows of `row` elements.
    /// Indices are already bounds-checked.
    SelectRows {
        src: &'a DeviceBuffer,
        indices: &'a [usize],
        row: usize,
    },
    /// Scatter-adds rows into `rows` zeroed rows:
    /// `out[indices[r]] += src[r]`, rows of `row` elements. Indices are
    /// already bounds-checked.
    IndexAddRows {
        src: &'a DeviceBuffer,
        indices: &'a [usize],
        rows: usize,
        row: usize,
    },
    /// Log-softmax along the middle axis of `src` viewed as
    /// `[outer, len, inner]`; same shape out.
    LogSoftmax {
        src: &'a DeviceBuffer,
        outer: usize,
        len: usize,
        inner: usize,
    },
    /// Gradient of [`LogSoftmax`](DeviceOp::LogSoftmax) along the same
    /// axis: `grad − exp(out) · Σ grad`, where `out` is the forward result.
    LogSoftmaxBackward {
        grad: &'a DeviceBuffer,
        out: &'a DeviceBuffer,
        outer: usize,
        len: usize,
        inner: usize,
    },
    /// For each `(i, j)` in `pairs`, multiplies matrix `i` of `a` by
    /// matrix `j` of `b`; outputs (`[m, n]` each) are stacked in order.
    /// `a` holds `[m, k]` blocks, or `[k, m]` blocks to be used transposed
    /// if `transpose_a`; likewise `b` holds `[k, n]` or (`transpose_b`)
    /// `[n, k]` blocks.
    Matmul {
        a: &'a DeviceBuffer,
        b: &'a DeviceBuffer,
        pairs: &'a [(usize, usize)],
        m: usize,
        k: usize,
        n: usize,
        transpose_a: bool,
        transpose_b: bool,
    },
    /// Joins `[outer, width]` blocks side by side: `parts` are
    /// `(buffer, width)`; the output is `[outer, Σ widths]`.
    Concat {
        parts: &'a [(&'a DeviceBuffer, usize)],
        outer: usize,
    },
    /// Pads each row of `[outer, width]` with zeros:
    /// `[outer, before + width + after]`.
    Pad {
        src: &'a DeviceBuffer,
        outer: usize,
        width: usize,
        before: usize,
        after: usize,
    },
    /// [`Tensor::im2col`] of an `[n, c, h, w]` input.
    Im2col {
        src: &'a DeviceBuffer,
        nchw: [usize; 4],
        window: Window2d,
    },
    /// [`Tensor::col2im`] back to an `[n, c, h, w]` image.
    Col2im {
        src: &'a DeviceBuffer,
        nchw: [usize; 4],
        window: Window2d,
    },
    /// Max-pooled values of an `[n, c, h, w]` input.
    MaxPool2d {
        src: &'a DeviceBuffer,
        nchw: [usize; 4],
        window: Window2d,
    },
    /// Routes `grad` (pooled shape) back to the winning inputs of `src`.
    MaxPool2dBackward {
        src: &'a DeviceBuffer,
        grad: &'a DeviceBuffer,
        nchw: [usize; 4],
        window: Window2d,
    },
    /// Scaled dot-product attention (see [`Tensor::attention`]): `q` holds
    /// `bh` blocks of `[tq, d]`, `k` and `v` blocks of `[tk, d]`. With
    /// `causal`, query `i` sees keys `j ≤ tk − tq + i`. Outputs the
    /// attention output (`bh·tq·d`) and each row's log-sum-exp of scaled
    /// scores (`bh·tq`).
    Attention {
        q: &'a DeviceBuffer,
        k: &'a DeviceBuffer,
        v: &'a DeviceBuffer,
        bh: usize,
        tq: usize,
        tk: usize,
        d: usize,
        scale: f32,
        causal: bool,
    },
    /// Gradients of [`Attention`](DeviceOp::Attention) given its output
    /// `out`, log-sum-exp `lse` and the output gradient `grad`. Outputs
    /// `dq`, `dk`, `dv` (shaped like `q`, `k`, `v`).
    AttentionBackward {
        q: &'a DeviceBuffer,
        k: &'a DeviceBuffer,
        v: &'a DeviceBuffer,
        out: &'a DeviceBuffer,
        lse: &'a DeviceBuffer,
        grad: &'a DeviceBuffer,
        bh: usize,
        tq: usize,
        tk: usize,
        d: usize,
        scale: f32,
        causal: bool,
    },
    /// Causal (or full) attention straight from a packed projection
    /// `qkv` `[n, t, 3·heads·d]` (Q, K, V side by side, heads within each;
    /// see [`Tensor::packed_attention`]). Outputs the heads side by side,
    /// `[n, t, heads·d]`, and the log-sum-exp `[n, heads, t]`.
    PackedAttention {
        qkv: &'a DeviceBuffer,
        n: usize,
        t: usize,
        heads: usize,
        d: usize,
        scale: f32,
        causal: bool,
    },
    /// Gradient of [`PackedAttention`](DeviceOp::PackedAttention) with
    /// respect to `qkv`, in its packed layout.
    PackedAttentionBackward {
        qkv: &'a DeviceBuffer,
        out: &'a DeviceBuffer,
        lse: &'a DeviceBuffer,
        grad: &'a DeviceBuffer,
        n: usize,
        t: usize,
        heads: usize,
        d: usize,
        scale: f32,
        causal: bool,
    },
    /// Layer norm of `rows` rows of `dim` (see [`Tensor::layer_norm`]).
    /// Outputs the normalized, scaled and shifted rows (`rows·dim`), and
    /// per row the mean and `1/√(var + eps)` (`rows` each).
    LayerNorm {
        x: &'a DeviceBuffer,
        gamma: &'a DeviceBuffer,
        beta: &'a DeviceBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    },
    /// Gradients of [`LayerNorm`](DeviceOp::LayerNorm) given the saved
    /// statistics and the output gradient: `dx` (`rows·dim`), `dγ` and
    /// `dβ` (`dim` each).
    LayerNormBackward {
        x: &'a DeviceBuffer,
        gamma: &'a DeviceBuffer,
        mean: &'a DeviceBuffer,
        rstd: &'a DeviceBuffer,
        grad: &'a DeviceBuffer,
        rows: usize,
        dim: usize,
    },
    /// `gelu(x + bias)` for `rows` rows of `dim`, the bias broadcast over
    /// rows (see [`Tensor::bias_gelu`]); with `grad`, its input gradient
    /// `grad · gelu′(x + bias)` instead. Outputs `rows·dim`.
    BiasGelu {
        x: &'a DeviceBuffer,
        bias: &'a DeviceBuffer,
        grad: Option<&'a DeviceBuffer>,
        rows: usize,
        dim: usize,
    },
    /// Dot products of indexed rows (see [`Tensor::gather_dot`]): `a` and
    /// `b` are matrices of `width` columns; outputs `a_rows.len()` values.
    /// Indices are already bounds-checked.
    GatherDot {
        a: &'a DeviceBuffer,
        b: &'a DeviceBuffer,
        a_rows: &'a [usize],
        b_rows: &'a [usize],
        width: usize,
    },
    /// Weighted rows grouped by destination (see
    /// [`Tensor::scatter_weighted`]): `out[dest_rows[j]] += weights[j] ·
    /// src[src_rows[j]]`, each destination summed in increasing `j`;
    /// outputs `rows·width`. Indices are already bounds-checked.
    ScatterWeighted {
        src: &'a DeviceBuffer,
        weights: &'a DeviceBuffer,
        src_rows: &'a [usize],
        dest_rows: &'a [usize],
        rows: usize,
        width: usize,
    },
    /// Product-key search (see [`Tensor::product_key_top_k`]): `s1` and
    /// `s2` hold `rows` rows of `keys` scores. Outputs, row by row, the `k`
    /// best slots `i·keys + j` as `f32` (`rows·k`), best first, in the
    /// exact order `product_key_top_k` defines.
    ProductKeyTopK {
        s1: &'a DeviceBuffer,
        s2: &'a DeviceBuffer,
        rows: usize,
        keys: usize,
        k: usize,
    },
    /// One optimizer update; outputs the new parameter followed by the new
    /// state buffers (`rule.state_len()` of them).
    Step {
        rule: StepRule,
        param: &'a DeviceBuffer,
        grad: &'a DeviceBuffer,
        state: &'a [&'a DeviceBuffer],
        len: usize,
    },
}

/// An accelerator that tensors can live on.
///
/// `run` returns `None` for anything the backend does not implement (or
/// fails to execute, e.g. out of memory); the CPU then does the work, so a
/// backend can start with a handful of kernels and grow.
pub trait Backend: Send + Sync + 'static {
    /// Identifies the device: equal ids mean the same memory space.
    fn id(&self) -> usize;
    /// Human-readable name.
    fn name(&self) -> String;
    /// A shared handle to this backend, stored in tensors placed on it.
    fn shared(&self) -> Arc<dyn Backend>;
    /// Copies host values to new device memory (`None` on failure).
    fn upload(&self, data: &[f32]) -> Option<DeviceBuffer>;
    /// Copies a buffer into `dst` (same length). Must not fail silently:
    /// panic if the data cannot be read.
    fn download(&self, buffer: &DeviceBuffer, dst: &mut [f32]);
    /// Executes `op`, returning its output buffer(s).
    fn run(&self, op: &DeviceOp<'_>) -> Option<Vec<DeviceBuffer>>;
}

/// Which sliding-window op [`Tensor::device_window`] runs.
#[derive(Clone, Copy)]
pub(crate) enum WindowOp {
    Im2col,
    Col2im,
    MaxPool2d,
}

/// Host↔device copies made by tensor operations on the current thread.
///
/// Useful to confirm that a workload really stays on the device: inside a
/// training step only the inputs should go up and (if you read it) the loss
/// should come down.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Transfers {
    /// Host → device copies.
    pub uploads: usize,
    /// Device → host copies.
    pub downloads: usize,
}

thread_local! {
    static TRANSFERS: Cell<Transfers> = const { Cell::new(Transfers { uploads: 0, downloads: 0 }) };
}

/// Transfers counted so far on this thread.
pub fn transfers() -> Transfers {
    TRANSFERS.with(Cell::get)
}

fn count(f: impl FnOnce(&mut Transfers)) {
    TRANSFERS.with(|t| {
        let mut v = t.get();
        f(&mut v);
        t.set(v);
    });
}

fn upload(backend: &dyn Backend, data: &[f32]) -> Option<DeviceBuffer> {
    count(|t| t.uploads += 1);
    backend.upload(data)
}

/// Where a device tensor's data lives.
pub(crate) struct OnDevice {
    pub(crate) backend: Arc<dyn Backend>,
    pub(crate) buffer: DeviceBuffer,
    /// Host copy, downloaded on first read.
    pub(crate) host: OnceLock<Vec<f32>>,
}

impl OnDevice {
    fn new(backend: Arc<dyn Backend>, buffer: DeviceBuffer) -> Box<OnDevice> {
        Box::new(OnDevice {
            backend,
            buffer,
            host: OnceLock::new(),
        })
    }

    pub(crate) fn host(&self, len: usize) -> &[f32] {
        self.host.get_or_init(|| {
            let mut v = vec![0.0; len];
            if len > 0 {
                count(|t| t.downloads += 1);
                self.backend.download(&self.buffer, &mut v);
            }
            v
        })
    }

    pub(crate) fn share(&self) -> Box<OnDevice> {
        OnDevice::new(self.backend.clone(), self.buffer.clone())
    }
}

impl fmt::Debug for OnDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.backend.name())
    }
}

fn same(a: &dyn Backend, b: &dyn Backend) -> bool {
    a.id() == b.id()
}

// ---------------------------------------------------------------------------
// Public placement API
// ---------------------------------------------------------------------------
impl Tensor {
    /// A copy of this tensor on `device` (no copy if it is already there).
    ///
    /// # Panics
    /// If the device cannot allocate or receive the data.
    pub fn to_device(&self, device: &dyn Backend) -> Tensor {
        if let Some(d) = &self.device
            && same(&*d.backend, device)
        {
            return self.clone();
        }
        let buffer = upload(device, self.data()).unwrap_or_else(|| {
            panic!(
                "could not move a {:?} tensor to {}",
                self.shape(),
                device.name()
            )
        });
        Tensor::from_device(device.shared(), buffer, self.shape().to_vec())
    }

    /// A copy of this tensor in host memory.
    pub fn to_host(&self) -> Tensor {
        Tensor::new(self.data().to_vec(), self.shape())
    }

    /// The device holding this tensor, or `None` for host memory.
    pub fn device(&self) -> Option<Arc<dyn Backend>> {
        self.device.as_ref().map(|d| d.backend.clone())
    }

    /// True if the data lives on a device.
    pub fn is_on_device(&self) -> bool {
        self.device.is_some()
    }

    /// A copy placed like `other`: on its device, or in host memory.
    ///
    /// Use it for constants (masks, targets) that meet device activations
    /// more than once, so they are uploaded once rather than per use.
    pub fn to_device_of(&self, other: &Tensor) -> Tensor {
        match other.device() {
            Some(d) => self.to_device(&*d),
            None if self.is_on_device() => self.to_host(),
            None => self.clone(),
        }
    }

    /// `value` everywhere in `shape`, placed like `other` (a device fill,
    /// no upload).
    pub fn full_on(shape: &[usize], value: f32, other: &Tensor) -> Tensor {
        Tensor::device_full_like(other, shape, value).unwrap_or_else(|| Tensor::full(shape, value))
    }

    /// The device buffer behind this tensor, if it lives on a device (for
    /// backend crates that want to operate on it directly).
    pub fn device_buffer(&self) -> Option<&DeviceBuffer> {
        self.device.as_ref().map(|d| &d.buffer)
    }

    /// Wraps a buffer produced by `backend` as a tensor of `shape`.
    pub fn from_device(
        backend: Arc<dyn Backend>,
        buffer: DeviceBuffer,
        shape: Vec<usize>,
    ) -> Tensor {
        Tensor::with_device(shape, OnDevice::new(backend, buffer))
    }
}

// ---------------------------------------------------------------------------
// Dispatch helpers used by the operations
// ---------------------------------------------------------------------------

/// The backend an operation on `operands` should run on: that of the first
/// operand living on a device.
pub(crate) fn placement(operands: &[&Tensor]) -> Option<Arc<dyn Backend>> {
    operands
        .iter()
        .find_map(|t| t.device.as_ref().map(|d| d.backend.clone()))
}

impl Tensor {
    /// This tensor's data as a buffer on `backend`, uploading if needed.
    pub(crate) fn buffer_on(&self, backend: &dyn Backend) -> Option<DeviceBuffer> {
        match &self.device {
            Some(d) if same(&*d.backend, backend) => Some(d.buffer.clone()),
            _ => upload(backend, self.data()),
        }
    }

    /// Runs a single-output op and wraps the result.
    pub(crate) fn run1(
        backend: Arc<dyn Backend>,
        op: &DeviceOp<'_>,
        shape: Vec<usize>,
    ) -> Option<Tensor> {
        let buffer = backend.run(op)?.into_iter().next()?;
        Some(Tensor::from_device(backend, buffer, shape))
    }

    /// Device fill with the placement of `like`.
    pub(crate) fn device_full_like(like: &Tensor, shape: &[usize], value: f32) -> Option<Tensor> {
        let backend = placement(&[like])?;
        let op = DeviceOp::Fill {
            len: numel(shape),
            value,
        };
        Tensor::run1(backend, &op, shape.to_vec())
    }

    pub(crate) fn device_unary(&self, op: UnaryOp) -> Option<Tensor> {
        let backend = placement(&[self])?;
        let src = self.buffer_on(&*backend)?;
        let op = DeviceOp::Unary {
            op,
            src: &src,
            len: self.numel(),
        };
        Tensor::run1(backend, &op, self.shape().to_vec())
    }

    pub(crate) fn device_binary(&self, other: &Tensor, op: BinaryOp) -> Option<Tensor> {
        let backend = placement(&[self, other])?;
        let shape = broadcast_shape(self.shape(), other.shape())?;
        let (dims, sa, sb) = collapse(
            &shape,
            &broadcast_strides(self.shape(), &shape),
            &broadcast_strides(other.shape(), &shape),
        );
        let (a, b) = (self.buffer_on(&*backend)?, other.buffer_on(&*backend)?);
        let op = DeviceOp::Binary {
            op,
            a: &a,
            b: &b,
            dims: &dims,
            a_strides: &sa,
            b_strides: &sb,
        };
        Tensor::run1(backend, &op, shape)
    }

    /// Strided gather of this tensor into a contiguous `out_shape`.
    pub(crate) fn device_gather(
        &self,
        offset: usize,
        out_shape: &[usize],
        src_strides: &[usize],
    ) -> Option<Tensor> {
        let backend = placement(&[self])?;
        let (dims, s, _) = collapse(out_shape, src_strides, &strides(out_shape));
        let src = self.buffer_on(&*backend)?;
        let op = DeviceOp::Gather {
            src: &src,
            offset,
            dims: &dims,
            strides: &s,
        };
        Tensor::run1(backend, &op, out_shape.to_vec())
    }

    pub(crate) fn device_reduce(
        &self,
        op: ReduceOp,
        (outer, len, inner): (usize, usize, usize),
        out_shape: Vec<usize>,
    ) -> Option<Tensor> {
        let backend = placement(&[self])?;
        let src = self.buffer_on(&*backend)?;
        let op = DeviceOp::Reduce {
            op,
            src: &src,
            outer,
            len,
            inner,
        };
        Tensor::run1(backend, &op, out_shape)
    }

    /// `select_rows` (`scatter_rows` = None) or `index_add_rows` into
    /// `scatter_rows` rows, on the device holding `self`.
    pub(crate) fn device_rows(
        &self,
        indices: &[usize],
        scatter_rows: Option<usize>,
        out_shape: Vec<usize>,
    ) -> Option<Tensor> {
        let backend = placement(&[self])?;
        let src = self.buffer_on(&*backend)?;
        let row = numel(&self.shape()[1..]);
        let op = match scatter_rows {
            None => DeviceOp::SelectRows {
                src: &src,
                indices,
                row,
            },
            Some(rows) => DeviceOp::IndexAddRows {
                src: &src,
                indices,
                rows,
                row,
            },
        };
        Tensor::run1(backend, &op, out_shape)
    }

    /// Log-softmax of `self` (`out` = None) or, given the forward output
    /// `out`, its gradient with `self` as the upstream gradient.
    pub(crate) fn device_log_softmax(
        &self,
        out: Option<&Tensor>,
        (outer, len, inner): (usize, usize, usize),
    ) -> Option<Tensor> {
        let backend = match out {
            Some(o) => placement(&[self, o])?,
            None => placement(&[self])?,
        };
        let src = self.buffer_on(&*backend)?;
        let fwd = match out {
            Some(o) => Some(o.buffer_on(&*backend)?),
            None => None,
        };
        let op = match &fwd {
            None => DeviceOp::LogSoftmax {
                src: &src,
                outer,
                len,
                inner,
            },
            Some(fwd) => DeviceOp::LogSoftmaxBackward {
                grad: &src,
                out: fwd,
                outer,
                len,
                inner,
            },
        };
        Tensor::run1(backend, &op, self.shape().to_vec())
    }

    pub(crate) fn device_matmul(
        &self,
        rhs: &Tensor,
        g: &MatmulGeometry,
        (transpose_a, transpose_b): (bool, bool),
    ) -> Option<Tensor> {
        let backend = placement(&[self, rhs])?;
        let (a, b) = (self.buffer_on(&*backend)?, rhs.buffer_on(&*backend)?);
        let op = DeviceOp::Matmul {
            a: &a,
            b: &b,
            pairs: &g.pairs,
            m: g.m,
            k: g.k,
            n: g.n,
            transpose_a,
            transpose_b,
        };
        Tensor::run1(backend, &op, g.shape.clone())
    }

    pub(crate) fn device_concat(
        tensors: &[&Tensor],
        widths: &[usize],
        outer: usize,
        out_shape: Vec<usize>,
    ) -> Option<Tensor> {
        let backend = placement(tensors)?;
        let buffers = tensors
            .iter()
            .map(|t| t.buffer_on(&*backend))
            .collect::<Option<Vec<_>>>()?;
        let parts: Vec<(&DeviceBuffer, usize)> =
            buffers.iter().zip(widths.iter().copied()).collect();
        let op = DeviceOp::Concat {
            parts: &parts,
            outer,
        };
        Tensor::run1(backend, &op, out_shape)
    }

    pub(crate) fn device_pad(
        &self,
        (outer, width, before, after): (usize, usize, usize, usize),
        out_shape: Vec<usize>,
    ) -> Option<Tensor> {
        let backend = placement(&[self])?;
        let src = self.buffer_on(&*backend)?;
        let op = DeviceOp::Pad {
            src: &src,
            outer,
            width,
            before,
            after,
        };
        Tensor::run1(backend, &op, out_shape)
    }

    /// Runs a sliding-window op over this NCHW tensor (or, for `Col2im`,
    /// these columns back into an `nchw` image).
    pub(crate) fn device_window(
        &self,
        kind: WindowOp,
        nchw: [usize; 4],
        window: Window2d,
        out_shape: Vec<usize>,
    ) -> Option<Tensor> {
        let backend = placement(&[self])?;
        let src = self.buffer_on(&*backend)?;
        let src = &src;
        let op = match kind {
            WindowOp::Im2col => DeviceOp::Im2col { src, nchw, window },
            WindowOp::Col2im => DeviceOp::Col2im { src, nchw, window },
            WindowOp::MaxPool2d => DeviceOp::MaxPool2d { src, nchw, window },
        };
        Tensor::run1(backend, &op, out_shape)
    }

    pub(crate) fn device_max_pool2d_backward(
        grad: &Tensor,
        input: &Tensor,
        nchw: [usize; 4],
        window: Window2d,
    ) -> Option<Tensor> {
        let backend = placement(&[input, grad])?;
        let (src, g) = (input.buffer_on(&*backend)?, grad.buffer_on(&*backend)?);
        let op = DeviceOp::MaxPool2dBackward {
            src: &src,
            grad: &g,
            nchw,
            window,
        };
        Tensor::run1(backend, &op, input.shape().to_vec())
    }

    /// Fused optimizer update on the device; replaces `param` and `state`.
    pub(crate) fn device_step(
        rule: StepRule,
        param: &mut Tensor,
        grad: &Tensor,
        state: &mut [Tensor],
    ) -> Option<()> {
        let backend = placement(&[param])?;
        let p = param.buffer_on(&*backend)?;
        let g = grad.buffer_on(&*backend)?;
        let s = state
            .iter()
            .map(|t| t.buffer_on(&*backend))
            .collect::<Option<Vec<_>>>()?;
        let s_refs: Vec<&DeviceBuffer> = s.iter().collect();
        let op = DeviceOp::Step {
            rule,
            param: &p,
            grad: &g,
            state: &s_refs,
            len: param.numel(),
        };
        let mut out = backend.run(&op)?.into_iter();
        if out.len() != 1 + state.len() {
            return None;
        }
        let shape = param.shape().to_vec();
        *param = Tensor::from_device(backend.clone(), out.next()?, shape.clone());
        for (t, buffer) in state.iter_mut().zip(out) {
            *t = Tensor::from_device(backend.clone(), buffer, shape.clone());
        }
        Some(())
    }
}

/// Merges dimensions that are contiguous in both stride sets (dropping
/// size-1 dimensions), so kernels see the smallest equivalent rank. A
/// single-element shape collapses to `[1]`.
fn collapse(shape: &[usize], sa: &[usize], sb: &[usize]) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let (s, a, b) = coalesce2(shape, sa, sb);
    if s.is_empty() {
        (vec![1], vec![0], vec![0])
    } else {
        (s, a, b)
    }
}
