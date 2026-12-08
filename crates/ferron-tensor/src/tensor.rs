use crate::device::{OnDevice, ReduceOp, placement};
use crate::gemm;
use crate::parallel::{for_each_block_group, threads_for};
use crate::rng::Rng;
use crate::shape::{
    broadcast_shape, broadcast_strides, for_each_offset2, for_each_run2, normalize_axis, numel,
    strides,
};
use crate::storage;

/// An n-dimensional array of `f32` values stored contiguously in row-major
/// order. A tensor with an empty shape is a scalar holding one value.
///
/// Every operation returns a new tensor; values are never modified behind
/// another tensor's back, which keeps the semantics simple and the autograd
/// layer easy to reason about.
///
/// A tensor lives in host memory or on a device (see [`crate::device`]);
/// operations run wherever their operands are.
pub struct Tensor {
    /// Host values (empty while the tensor lives on a device).
    pub(crate) data: Vec<f32>,
    pub(crate) shape: Vec<usize>,
    pub(crate) device: Option<Box<OnDevice>>,
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        match &self.device {
            // Device buffers are immutable, so clones share them.
            Some(d) => Tensor::with_device(self.shape.clone(), d.share()),
            None => Tensor {
                data: storage::copy(&self.data),
                shape: self.shape.clone(),
                device: None,
            },
        }
    }
}

/// Large buffers go back to the per-thread pool for reuse.
impl Drop for Tensor {
    fn drop(&mut self) {
        storage::recycle(std::mem::take(&mut self.data));
    }
}

/// Equal shapes and values, wherever the tensors live.
impl PartialEq for Tensor {
    fn eq(&self, other: &Tensor) -> bool {
        self.shape == other.shape && self.data() == other.data()
    }
}

impl Tensor {
    pub(crate) fn with_device(shape: Vec<usize>, device: Box<OnDevice>) -> Tensor {
        Tensor {
            data: Vec::new(),
            shape,
            device: Some(device),
        }
    }
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------
impl Tensor {
    /// Wraps `data` (row-major) in the given shape.
    ///
    /// # Panics
    /// If `data.len()` does not equal the number of elements in `shape`.
    pub fn new(data: Vec<f32>, shape: &[usize]) -> Self {
        let expected = numel(shape);
        assert_eq!(
            data.len(),
            expected,
            "Tensor::new: {} values cannot fill shape {:?} ({} elements)",
            data.len(),
            shape,
            expected
        );
        Self {
            data,
            shape: shape.to_vec(),
            device: None,
        }
    }

    /// Copies `data` into a tensor of the given shape.
    pub fn from_slice(data: &[f32], shape: &[usize]) -> Self {
        Self::new(data.to_vec(), shape)
    }

    /// A 1-d tensor holding `data`.
    pub fn vector(data: &[f32]) -> Self {
        Self::new(data.to_vec(), &[data.len()])
    }

    /// A 0-d (scalar) tensor.
    pub fn scalar(value: f32) -> Self {
        Self {
            data: vec![value],
            shape: vec![],
            device: None,
        }
    }

    /// A tensor of `shape` filled with `value`.
    pub fn full(shape: &[usize], value: f32) -> Self {
        Self {
            data: vec![value; numel(shape)],
            shape: shape.to_vec(),
            device: None,
        }
    }

    /// A tensor of zeros.
    pub fn zeros(shape: &[usize]) -> Self {
        Self::full(shape, 0.0)
    }

    /// A tensor of ones.
    pub fn ones(shape: &[usize]) -> Self {
        Self::full(shape, 1.0)
    }

    /// Zeros with the same shape (and placement) as `other`.
    pub fn zeros_like(other: &Tensor) -> Self {
        Self::full_like(other, 0.0)
    }

    /// Ones with the same shape (and placement) as `other`.
    pub fn ones_like(other: &Tensor) -> Self {
        Self::full_like(other, 1.0)
    }

    /// `value` everywhere, with the same shape (and placement) as `other`.
    pub fn full_like(other: &Tensor, value: f32) -> Self {
        Tensor::device_full_like(other, &other.shape, value)
            .unwrap_or_else(|| Self::full(&other.shape, value))
    }

    /// `[0, 1, …, n-1]` as a 1-d tensor.
    pub fn arange(n: usize) -> Self {
        Self::new((0..n).map(|i| i as f32).collect(), &[n])
    }

    /// `steps` evenly spaced values from `start` to `end` inclusive.
    pub fn linspace(start: f32, end: f32, steps: usize) -> Self {
        let data = match steps {
            0 => vec![],
            1 => vec![start],
            _ => {
                let step = (end - start) / (steps - 1) as f32;
                (0..steps).map(|i| start + step * i as f32).collect()
            }
        };
        Self::new(data, &[steps])
    }

    /// The `n × n` identity matrix.
    pub fn eye(n: usize) -> Self {
        let mut t = Self::zeros(&[n, n]);
        for i in 0..n {
            t.data[i * n + i] = 1.0;
        }
        t
    }

    /// Uniform random values in `[low, high)`.
    pub fn rand(shape: &[usize], low: f32, high: f32, rng: &mut Rng) -> Self {
        let data = (0..numel(shape)).map(|_| rng.uniform(low, high)).collect();
        Self::new(data, shape)
    }

    /// Normally distributed random values.
    pub fn randn(shape: &[usize], mean: f32, std: f32, rng: &mut Rng) -> Self {
        let data = (0..numel(shape))
            .map(|_| mean + std * rng.normal())
            .collect();
        Self::new(data, shape)
    }
}

// ---------------------------------------------------------------------------
// Inspection
// ---------------------------------------------------------------------------
impl Tensor {
    /// The dimensions of the tensor.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of dimensions (0 for a scalar).
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Total number of elements.
    pub fn numel(&self) -> usize {
        numel(&self.shape)
    }

    /// The underlying row-major values. For a device tensor this downloads
    /// the data on first access (and caches it).
    pub fn data(&self) -> &[f32] {
        match &self.device {
            Some(d) => d.host(self.numel()),
            None => &self.data,
        }
    }

    /// Mutable access to the underlying values (shape is fixed). A device
    /// tensor is first moved to host memory.
    pub fn data_mut(&mut self) -> &mut [f32] {
        self.make_host();
        &mut self.data
    }

    /// Consumes the tensor, returning its values.
    pub fn into_vec(mut self) -> Vec<f32> {
        self.make_host();
        std::mem::take(&mut self.data)
    }

    /// Brings a device tensor's data into host memory, in place.
    fn make_host(&mut self) {
        if let Some(d) = self.device.take() {
            d.host(self.numel());
            self.data = d.host.into_inner().unwrap_or_default();
        }
    }

    /// The single value of a one-element tensor.
    ///
    /// # Panics
    /// If the tensor does not hold exactly one element.
    pub fn item(&self) -> f32 {
        assert_eq!(
            self.numel(),
            1,
            "item() needs a single-element tensor, got shape {:?}",
            self.shape
        );
        self.data()[0]
    }

    /// The value at a multi-dimensional index.
    pub fn at(&self, index: &[usize]) -> f32 {
        self.data()[self.offset(index)]
    }

    /// Sets the value at a multi-dimensional index.
    pub fn set(&mut self, index: &[usize], value: f32) {
        let o = self.offset(index);
        self.data_mut()[o] = value;
    }

    fn offset(&self, index: &[usize]) -> usize {
        assert_eq!(
            index.len(),
            self.ndim(),
            "index {index:?} has wrong rank for shape {:?}",
            self.shape
        );
        index
            .iter()
            .zip(&self.shape)
            .zip(strides(&self.shape))
            .map(|((&i, &d), s)| {
                assert!(
                    i < d,
                    "index {index:?} out of bounds for shape {:?}",
                    self.shape
                );
                i * s
            })
            .sum()
    }

    /// True if both tensors have the same shape and all values are within `tol`.
    pub fn allclose(&self, other: &Tensor, tol: f32) -> bool {
        self.shape == other.shape
            && self
                .data
                .iter()
                .zip(other.data())
                .all(|(a, b)| (a - b).abs() <= tol)
    }
}

// ---------------------------------------------------------------------------
// Shape manipulation
// ---------------------------------------------------------------------------
impl Tensor {
    /// Same values, new shape.
    ///
    /// # Panics
    /// If the element counts differ.
    pub fn reshape(&self, shape: &[usize]) -> Tensor {
        assert_eq!(
            numel(shape),
            self.numel(),
            "cannot reshape {:?} into {:?}",
            self.shape,
            shape
        );
        if let Some(d) = &self.device {
            return Tensor::with_device(shape.to_vec(), d.share());
        }
        Tensor {
            data: storage::copy(self.data()),
            shape: shape.to_vec(),
            device: None,
        }
    }

    /// Flattens into a 1-d tensor.
    pub fn flatten(&self) -> Tensor {
        self.reshape(&[self.numel()])
    }

    /// Inserts a dimension of size 1 at `axis` (`0..=ndim`).
    pub fn unsqueeze(&self, axis: usize) -> Tensor {
        assert!(axis <= self.ndim(), "unsqueeze axis {axis} out of range");
        let mut shape = self.shape.clone();
        shape.insert(axis, 1);
        self.reshape(&shape)
    }

    /// Removes a dimension of size 1 at `axis`.
    pub fn squeeze(&self, axis: isize) -> Tensor {
        let ax = normalize_axis(axis, self.ndim());
        assert_eq!(
            self.shape[ax], 1,
            "cannot squeeze axis {ax} of size {}",
            self.shape[ax]
        );
        let mut shape = self.shape.clone();
        shape.remove(ax);
        self.reshape(&shape)
    }

    /// Reorders dimensions: output dimension `i` is input dimension `axes[i]`.
    pub fn permute(&self, axes: &[usize]) -> Tensor {
        let n = self.ndim();
        assert_eq!(axes.len(), n, "permute needs {n} axes, got {axes:?}");
        let mut seen = vec![false; n];
        for &a in axes {
            assert!(a < n && !seen[a], "invalid permutation {axes:?}");
            seen[a] = true;
        }
        let in_strides = strides(&self.shape);
        let out_shape: Vec<usize> = axes.iter().map(|&a| self.shape[a]).collect();
        let src_strides: Vec<usize> = axes.iter().map(|&a| in_strides[a]).collect();
        if let Some(t) = self.device_gather(0, &out_shape, &src_strides) {
            return t;
        }
        let mut data = storage::with_capacity(self.numel());
        let src = self.data();
        for_each_run2(&out_shape, &src_strides, &strides(&out_shape), |r| {
            if r.step_a == 1 {
                data.extend_from_slice(&src[r.a..r.a + r.len]);
            } else {
                data.extend((0..r.len).map(|j| src[r.a + j * r.step_a]));
            }
        });
        Tensor {
            data,
            shape: out_shape,
            device: None,
        }
    }

    /// Swaps the last two dimensions (matrix transpose, batched if ndim > 2).
    pub fn t(&self) -> Tensor {
        let n = self.ndim();
        assert!(
            n >= 2,
            "t() needs at least 2 dimensions, got shape {:?}",
            self.shape
        );
        let (rows, cols) = (self.shape[n - 2], self.shape[n - 1]);
        if self.is_on_device() {
            let mut shape = self.shape.clone();
            shape.swap(n - 2, n - 1);
            let mut src_strides = strides(&self.shape);
            src_strides.swap(n - 2, n - 1);
            if let Some(t) = self.device_gather(0, &shape, &src_strides) {
                return t;
            }
        }
        let mut data = storage::zeros(self.numel());
        if rows * cols > 0 {
            for (src, dst) in self
                .data
                .chunks(rows * cols)
                .zip(data.chunks_mut(rows * cols))
            {
                transpose_block(src, dst, rows, cols);
            }
        }
        let mut shape = self.shape.clone();
        shape.swap(n - 2, n - 1);
        Tensor {
            data,
            shape,
            device: None,
        }
    }

    /// Materializes this tensor broadcast to a larger `shape`.
    pub fn broadcast_to(&self, shape: &[usize]) -> Tensor {
        assert!(
            broadcast_shape(&self.shape, shape).as_deref() == Some(shape),
            "cannot broadcast {:?} to {:?}",
            self.shape,
            shape
        );
        let st = broadcast_strides(&self.shape, shape);
        if let Some(t) = self.device_gather(0, shape, &st) {
            return t;
        }
        let mut data = storage::with_capacity(numel(shape));
        let src = self.data();
        for_each_run2(shape, &st, &strides(shape), |r| match r.step_a {
            0 => data.extend(std::iter::repeat_n(src[r.a], r.len)),
            1 => data.extend_from_slice(&src[r.a..r.a + r.len]),
            step => data.extend((0..r.len).map(|j| src[r.a + j * step])),
        });
        Tensor {
            data,
            shape: shape.to_vec(),
            device: None,
        }
    }

    /// Sums over broadcast dimensions so the result has `shape` — the adjoint
    /// of [`broadcast_to`](Self::broadcast_to), used for gradients.
    pub fn sum_to_shape(&self, shape: &[usize]) -> Tensor {
        if self.shape == shape {
            return self.clone();
        }
        assert!(
            broadcast_shape(shape, &self.shape).as_deref() == Some(&self.shape[..]),
            "cannot sum {:?} down to {:?}",
            self.shape,
            shape
        );
        if self.is_on_device() {
            return self.sum_to_shape_by_axes(shape);
        }
        if numel(shape) == 1 {
            return Tensor::full(shape, self.sum_all());
        }
        let st = broadcast_strides(shape, &self.shape);
        let mut out = storage::zeros(numel(shape));
        let src = self.data();
        for_each_run2(&self.shape, &strides(&self.shape), &st, |r| {
            let run = (0..r.len).map(|j| src[r.a + j * r.step_a]);
            match r.step_b {
                0 => out[r.b] += run.sum::<f32>(),
                step => {
                    for (j, v) in run.enumerate() {
                        out[r.b + j * step] += v;
                    }
                }
            }
        });
        Tensor {
            data: out,
            shape: shape.to_vec(),
            device: None,
        }
    }

    /// `sum_to_shape` as a sequence of axis reductions (each a single
    /// device kernel), merging adjacent reduced axes.
    fn sum_to_shape_by_axes(&self, shape: &[usize]) -> Tensor {
        let lead = self.ndim() - shape.len();
        let mut t = if lead > 0 {
            let rest = &self.shape[lead..];
            let mut merged = vec![numel(&self.shape[..lead])];
            merged.extend_from_slice(rest);
            self.reshape(&merged).sum_axis(0, false)
        } else {
            self.clone()
        };
        // Now t has shape.len() dims; reduce runs of axes where the target is 1.
        let mut ax = 0;
        while ax < shape.len() {
            if shape[ax] != 1 || t.shape[ax] == 1 {
                ax += 1;
                continue;
            }
            let mut end = ax + 1;
            while end < shape.len() && shape[end] == 1 {
                end += 1;
            }
            let mut merged: Vec<usize> = t.shape[..ax].to_vec();
            merged.push(numel(&t.shape[ax..end]));
            merged.extend_from_slice(&t.shape[end..]);
            let mut reduced = t.shape.clone();
            reduced[ax..end].iter_mut().for_each(|d| *d = 1);
            t = t
                .reshape(&merged)
                .sum_axis(ax as isize, true)
                .reshape(&reduced);
            ax = end;
        }
        t.reshape(shape)
    }

    /// Scatter-adds rows back: row `r` of `self` is added to row
    /// `indices[r]` of a zero tensor with `rows` rows — the adjoint of
    /// [`select_rows`](Self::select_rows).
    pub fn index_add_rows(&self, indices: &[usize], rows: usize) -> Tensor {
        assert!(
            self.ndim() >= 1,
            "index_add_rows needs at least 1 dimension"
        );
        assert_eq!(self.shape[0], indices.len(), "one index per row expected");
        if let Some(&i) = indices.iter().find(|&&i| i >= rows) {
            panic!("row index {i} out of bounds for {rows} rows");
        }
        let mut shape = self.shape.clone();
        shape[0] = rows;
        if let Some(t) = self.device_rows(indices, Some(rows), shape.clone()) {
            return t;
        }
        let row = numel(&self.shape[1..]);
        let mut out = storage::zeros(rows * row);
        for (src, &i) in self.data().chunks(row.max(1)).zip(indices) {
            for (d, &v) in out[i * row..(i + 1) * row].iter_mut().zip(src) {
                *d += v;
            }
        }
        let result = Tensor::new(out, &shape);
        match self.device() {
            Some(d) => result.to_device(&*d),
            None => result,
        }
    }

    /// Gathers slices along axis 0 (rows) by index; indices may repeat.
    pub fn select_rows(&self, indices: &[usize]) -> Tensor {
        assert!(self.ndim() >= 1, "select_rows needs at least 1 dimension");
        let rows = self.shape[0];
        if let Some(&i) = indices.iter().find(|&&i| i >= rows) {
            panic!("row index {i} out of bounds for {rows} rows");
        }
        let mut shape = self.shape.clone();
        shape[0] = indices.len();
        if let Some(t) = self.device_rows(indices, None, shape.clone()) {
            return t;
        }
        let row_len = numel(&self.shape[1..]);
        let mut data = storage::with_capacity(indices.len() * row_len);
        for &i in indices {
            data.extend_from_slice(&self.data()[i * row_len..(i + 1) * row_len]);
        }
        Tensor {
            data,
            shape,
            device: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------
impl Tensor {
    /// Sum of all elements (accumulated in f64 for accuracy).
    pub fn sum_all(&self) -> f32 {
        if let Some(t) = self.device_reduce(ReduceOp::Sum, (1, self.numel(), 1), vec![]) {
            return t.item();
        }
        self.data().iter().map(|&x| x as f64).sum::<f64>() as f32
    }

    /// Mean of all elements.
    pub fn mean_all(&self) -> f32 {
        self.sum_all() / self.numel() as f32
    }

    /// Largest element (`-inf` if empty).
    pub fn max_all(&self) -> f32 {
        if self.numel() > 0
            && let Some(t) = self.device_reduce(ReduceOp::Max, (1, self.numel(), 1), vec![])
        {
            return t.item();
        }
        self.data()
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max)
    }

    /// Smallest element (`+inf` if empty).
    pub fn min_all(&self) -> f32 {
        if self.numel() > 0
            && let Some(t) = self.device_reduce(ReduceOp::Min, (1, self.numel(), 1), vec![])
        {
            return t.item();
        }
        self.data().iter().copied().fold(f32::INFINITY, f32::min)
    }

    /// Splits the shape around `axis` into (outer, axis length, inner) sizes.
    fn axis_parts(&self, axis: usize) -> (usize, usize, usize) {
        (
            numel(&self.shape[..axis]),
            self.shape[axis],
            numel(&self.shape[axis + 1..]),
        )
    }

    fn reduced_shape(&self, axis: usize, keepdim: bool) -> Vec<usize> {
        let mut s = self.shape.clone();
        if keepdim {
            s[axis] = 1;
        } else {
            s.remove(axis);
        }
        s
    }

    fn reduce_axis(
        &self,
        axis: isize,
        keepdim: bool,
        op: ReduceOp,
        init: f32,
        f: impl Fn(f32, f32) -> f32,
    ) -> Tensor {
        let ax = normalize_axis(axis, self.ndim());
        let (outer, dim, inner) = self.axis_parts(ax);
        if dim > 0
            && let Some(t) =
                self.device_reduce(op, (outer, dim, inner), self.reduced_shape(ax, keepdim))
        {
            return t;
        }
        let mut out = storage::with_capacity(outer * inner);
        out.resize(outer * inner, init);
        for o in 0..outer {
            let dst = &mut out[o * inner..(o + 1) * inner];
            for d in 0..dim {
                let base = (o * dim + d) * inner;
                for (y, &x) in dst.iter_mut().zip(&self.data()[base..base + inner]) {
                    *y = f(*y, x);
                }
            }
        }
        Tensor {
            data: out,
            shape: self.reduced_shape(ax, keepdim),
            device: None,
        }
    }

    /// Sum along `axis` (negative counts from the end).
    pub fn sum_axis(&self, axis: isize, keepdim: bool) -> Tensor {
        self.reduce_axis(axis, keepdim, ReduceOp::Sum, 0.0, |a, b| a + b)
    }

    /// Mean along `axis`.
    pub fn mean_axis(&self, axis: isize, keepdim: bool) -> Tensor {
        let n = self.shape[normalize_axis(axis, self.ndim())] as f32;
        self.sum_axis(axis, keepdim).mul_scalar(1.0 / n)
    }

    /// Maximum along `axis`.
    pub fn max_axis(&self, axis: isize, keepdim: bool) -> Tensor {
        self.reduce_axis(axis, keepdim, ReduceOp::Max, f32::NEG_INFINITY, f32::max)
    }

    /// Minimum along `axis`.
    pub fn min_axis(&self, axis: isize, keepdim: bool) -> Tensor {
        self.reduce_axis(axis, keepdim, ReduceOp::Min, f32::INFINITY, f32::min)
    }

    /// Index of the maximum along `axis`, in row-major order of the reduced
    /// shape. For a `[batch, classes]` tensor and `axis = -1` this is the
    /// predicted class per row.
    pub fn argmax_axis(&self, axis: isize) -> Vec<usize> {
        let ax = normalize_axis(axis, self.ndim());
        let (outer, dim, inner) = self.axis_parts(ax);
        let mut out = vec![0usize; outer * inner];
        for o in 0..outer {
            for i in 0..inner {
                let mut best = f32::NEG_INFINITY;
                for d in 0..dim {
                    let v = self.data()[(o * dim + d) * inner + i];
                    if v > best {
                        best = v;
                        out[o * inner + i] = d;
                    }
                }
            }
        }
        out
    }

    /// Index of the minimum along `axis` (first one on ties), in row-major
    /// order of the reduced shape.
    pub fn argmin_axis(&self, axis: isize) -> Vec<usize> {
        self.neg().argmax_axis(axis)
    }

    /// Numerically stable softmax along `axis`.
    pub fn softmax(&self, axis: isize) -> Tensor {
        if self.is_on_device() {
            // Two fused kernels instead of five primitives.
            return self.log_softmax(axis).exp();
        }
        let shifted = self.sub(&self.max_axis(axis, true));
        let e = shifted.exp();
        let s = e.sum_axis(axis, true);
        e.div(&s)
    }

    /// Numerically stable log-softmax along `axis`.
    pub fn log_softmax(&self, axis: isize) -> Tensor {
        let (outer, len, inner) = self.axis_parts(normalize_axis(axis, self.ndim()));
        if len > 0
            && let Some(t) = self.device_log_softmax(None, (outer, len, inner))
        {
            return t;
        }
        let shifted = self.sub(&self.max_axis(axis, true));
        let lse = shifted.exp().sum_axis(axis, true).ln();
        shifted.sub(&lse)
    }

    /// Gradient of [`log_softmax`](Self::log_softmax) along `axis`, with
    /// `self` the upstream gradient and `out` the forward result:
    /// `self − exp(out) · Σ self`.
    pub fn log_softmax_backward(&self, out: &Tensor, axis: isize) -> Tensor {
        assert_eq!(
            self.shape(),
            out.shape(),
            "log_softmax_backward: gradient and output shapes differ"
        );
        let (outer, len, inner) = self.axis_parts(normalize_axis(axis, self.ndim()));
        if len > 0
            && let Some(t) = self.device_log_softmax(Some(out), (outer, len, inner))
        {
            return t;
        }
        self.sub(&out.exp().mul(&self.sum_axis(axis, true)))
    }
}

// ---------------------------------------------------------------------------
// Linear algebra
// ---------------------------------------------------------------------------
impl Tensor {
    /// Matrix product over the last two dimensions: `[…, m, k] @ […, k, n]`
    /// → `[…, m, n]`. Leading (batch) dimensions broadcast, so a batch of
    /// matrices can be multiplied by a single shared matrix.
    pub fn matmul(&self, rhs: &Tensor) -> Tensor {
        let g = self.matmul_geometry(rhs, (false, false));
        if placement(&[self, rhs]).is_some()
            && let Some(t) = self.device_matmul(rhs, &g, (false, false))
        {
            return t;
        }
        let MatmulGeometry {
            pairs,
            m,
            k,
            n,
            shape,
        } = g;

        let mut out = storage::zeros(pairs.len() * m * n);
        let (a, b) = (self.data(), rhs.data());
        let one = |(ai, bj): (usize, usize), c: &mut [f32], serial: bool| {
            let (a, b) = (
                &a[ai * m * k..(ai + 1) * m * k],
                &b[bj * k * n..(bj + 1) * k * n],
            );
            if serial {
                gemm::gemm_serial(a, b, c, m, k, n);
            } else {
                gemm::gemm(a, b, c, m, k, n);
            }
        };
        let threads = threads_for(pairs.len() * m * k * n, gemm::WORK_PER_THREAD);
        if let Some(accel) = crate::accel::matmul_accelerator() {
            // An installed accelerator (e.g. a GPU) gets the first offer on
            // every matrix; anything it declines runs on the CPU.
            for (&(ai, bj), c) in pairs.iter().zip(out.chunks_mut((m * n).max(1))) {
                let (sa, sb) = (
                    &a[ai * m * k..(ai + 1) * m * k],
                    &b[bj * k * n..(bj + 1) * k * n],
                );
                if !accel.matmul(sa, sb, c, m, k, n) {
                    one((ai, bj), c, false);
                }
            }
        } else if pairs.len() > 1 && threads > 1 && m * n > 0 {
            // Many matrices: give each thread a contiguous run of them.
            for_each_block_group(&mut out, m * n, threads, |first, chunk| {
                for (i, c) in chunk.chunks_mut(m * n).enumerate() {
                    one(pairs[first + i], c, true);
                }
            });
        } else {
            for (&pair, c) in pairs.iter().zip(out.chunks_mut((m * n).max(1))) {
                one(pair, c, false);
            }
        }
        Tensor {
            data: out,
            shape,
            device: None,
        }
    }

    /// `selfᵀ · rhs` over the last two dimensions: `[…, k, m]ᵀ @ […, k, n]`
    /// → `[…, m, n]`, with batch dimensions broadcasting as in
    /// [`matmul`](Self::matmul). On a device the transpose is never
    /// materialized (the kernel reads `self` with swapped strides).
    pub fn matmul_tn(&self, rhs: &Tensor) -> Tensor {
        let g = self.matmul_geometry(rhs, (true, false));
        if placement(&[self, rhs]).is_some()
            && let Some(t) = self.device_matmul(rhs, &g, (true, false))
        {
            return t;
        }
        self.t().matmul(rhs)
    }

    /// `self · rhsᵀ` over the last two dimensions: `[…, m, k] @ […, n, k]ᵀ`
    /// → `[…, m, n]` (see [`matmul_tn`](Self::matmul_tn)).
    pub fn matmul_nt(&self, rhs: &Tensor) -> Tensor {
        let g = self.matmul_geometry(rhs, (false, true));
        if placement(&[self, rhs]).is_some()
            && let Some(t) = self.device_matmul(rhs, &g, (false, true))
        {
            return t;
        }
        // For few rows, dot products over contiguous rows beat transposing
        // `rhs` (which may be large, like a tied embedding) and running GEMM.
        if g.m <= NT_DOTS_MAX_ROWS && crate::accel::matmul_accelerator().is_none() {
            let MatmulGeometry {
                pairs,
                m,
                k,
                n,
                shape,
            } = g;
            let mut out = storage::zeros(pairs.len() * m * n);
            let (a, b) = (self.data(), rhs.data());
            for (&(ai, bj), c) in pairs.iter().zip(out.chunks_mut((m * n).max(1))) {
                gemm::gemm_nt_dots(
                    &a[ai * m * k..(ai + 1) * m * k],
                    &b[bj * n * k..(bj + 1) * n * k],
                    c,
                    m,
                    k,
                    n,
                );
            }
            return Tensor {
                data: out,
                shape,
                device: None,
            };
        }
        self.matmul(&rhs.t())
    }

    /// Validates a (possibly transposed) product and pairs up the operand
    /// matrices of every output matrix.
    fn matmul_geometry(&self, rhs: &Tensor, (ta, tb): (bool, bool)) -> MatmulGeometry {
        assert!(
            self.ndim() >= 2 && rhs.ndim() >= 2,
            "matmul needs tensors with at least 2 dimensions, got {:?} and {:?}",
            self.shape,
            rhs.shape
        );
        let (an, bn) = (self.ndim(), rhs.ndim());
        let (mut m, mut k) = (self.shape[an - 2], self.shape[an - 1]);
        let (mut k2, mut n) = (rhs.shape[bn - 2], rhs.shape[bn - 1]);
        if ta {
            std::mem::swap(&mut m, &mut k);
        }
        if tb {
            std::mem::swap(&mut k2, &mut n);
        }
        assert_eq!(
            k,
            k2,
            "matmul inner dimensions differ: {:?}{} @ {:?}{}",
            self.shape,
            if ta { "ᵀ" } else { "" },
            rhs.shape,
            if tb { "ᵀ" } else { "" }
        );
        let (a_batch, b_batch) = (&self.shape[..an - 2], &rhs.shape[..bn - 2]);
        let batch = broadcast_shape(a_batch, b_batch).unwrap_or_else(|| {
            panic!("matmul batch dimensions {a_batch:?} and {b_batch:?} do not broadcast")
        });
        // Strides measured in whole matrices.
        let a_bs = broadcast_strides(a_batch, &batch);
        let b_bs = broadcast_strides(b_batch, &batch);
        let mut pairs = Vec::with_capacity(numel(&batch));
        for_each_offset2(&batch, &a_bs, &b_bs, |ai, bj| pairs.push((ai, bj)));
        let mut shape = batch;
        shape.extend([m, n]);
        MatmulGeometry {
            pairs,
            m,
            k,
            n,
            shape,
        }
    }

    /// Dot product of two 1-d tensors.
    pub fn dot(&self, rhs: &Tensor) -> f32 {
        assert!(
            self.ndim() == 1 && self.shape == rhs.shape,
            "dot needs two 1-d tensors of equal length, got {:?} and {:?}",
            self.shape,
            rhs.shape
        );
        self.data().iter().zip(rhs.data()).map(|(a, b)| a * b).sum()
    }
}

/// The operand pairing and sizes of one (batched) matrix product.
/// Largest row count for which CPU `matmul_nt` uses dot products instead
/// of transposing `rhs`.
const NT_DOTS_MAX_ROWS: usize = 64;

pub(crate) struct MatmulGeometry {
    /// `(a matrix, b matrix)` for each output matrix, in order.
    pub(crate) pairs: Vec<(usize, usize)>,
    pub(crate) m: usize,
    pub(crate) k: usize,
    pub(crate) n: usize,
    /// Output shape.
    pub(crate) shape: Vec<usize>,
}

/// Cache-blocked transpose of one `rows × cols` matrix into `dst`.
fn transpose_block(src: &[f32], dst: &mut [f32], rows: usize, cols: usize) {
    const B: usize = 32;
    for i0 in (0..rows).step_by(B) {
        for j0 in (0..cols).step_by(B) {
            for i in i0..(i0 + B).min(rows) {
                for j in j0..(j0 + B).min(cols) {
                    dst[j * rows + i] = src[i * cols + j];
                }
            }
        }
    }
}
