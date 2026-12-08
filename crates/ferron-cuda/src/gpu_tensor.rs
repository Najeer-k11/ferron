use ferron_tensor::Tensor;

use crate::CudaError;
use crate::device::{Buffer, Device};
use crate::gemm::Operand;
use crate::sys::Arg;

/// A tensor stored in GPU memory.
///
/// Operations queue kernels asynchronously and return immediately; data is
/// only brought back by [`to_tensor`](GpuTensor::to_tensor). Shape errors
/// panic (they are programming errors, as with [`Tensor`]); driver failures
/// are returned as [`CudaError`].
pub struct GpuTensor {
    buf: Buffer,
    shape: Vec<usize>,
}

fn dim(v: usize) -> i32 {
    i32::try_from(v).expect("dimension too large for CUDA kernels (i32 indexing)")
}

fn i(v: i32) -> Arg {
    Arg::I32(v)
}

impl GpuTensor {
    /// Copies a host tensor to the device.
    pub fn from_tensor(device: &Device, t: &Tensor) -> Result<GpuTensor, CudaError> {
        Ok(GpuTensor {
            buf: Buffer::upload(device, t.data())?,
            shape: t.shape().to_vec(),
        })
    }

    /// Copies row-major host data with the given shape to the device.
    pub fn from_slice(
        device: &Device,
        data: &[f32],
        shape: &[usize],
    ) -> Result<GpuTensor, CudaError> {
        assert_eq!(
            shape.iter().product::<usize>(),
            data.len(),
            "{} values do not fill shape {shape:?}",
            data.len()
        );
        Ok(GpuTensor {
            buf: Buffer::upload(device, data)?,
            shape: shape.to_vec(),
        })
    }

    /// A tensor of zeros on the device.
    pub fn zeros(device: &Device, shape: &[usize]) -> Result<GpuTensor, CudaError> {
        Ok(GpuTensor {
            buf: Buffer::zeros(device, shape.iter().product())?,
            shape: shape.to_vec(),
        })
    }

    /// Copies the tensor back to host memory (waits for queued work).
    pub fn to_tensor(&self) -> Result<Tensor, CudaError> {
        let mut data = vec![0.0; self.numel()];
        self.copy_into(&mut data)?;
        Ok(Tensor::new(data, &self.shape))
    }

    /// Copies the data into a host slice of the same length.
    pub fn copy_into(&self, dst: &mut [f32]) -> Result<(), CudaError> {
        self.buf.download(dst)
    }

    /// The dimensions.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.buf.len()
    }

    /// The device holding the data.
    pub fn device(&self) -> &Device {
        self.buf.device()
    }

    /// A device-side copy.
    pub fn try_clone(&self) -> Result<GpuTensor, CudaError> {
        Ok(GpuTensor {
            buf: self.buf.duplicate()?,
            shape: self.shape.clone(),
        })
    }

    /// Same data, new shape (no copy).
    pub fn reshape(mut self, shape: &[usize]) -> GpuTensor {
        assert_eq!(
            shape.iter().product::<usize>(),
            self.numel(),
            "cannot reshape {:?} into {shape:?}",
            self.shape
        );
        self.shape = shape.to_vec();
        self
    }

    fn output(&self, shape: &[usize]) -> Result<GpuTensor, CudaError> {
        Ok(GpuTensor {
            buf: Buffer::alloc(self.device(), shape.iter().product())?,
            shape: shape.to_vec(),
        })
    }

    fn check_device(&self, other: &GpuTensor) {
        assert!(
            self.device().same_as(other.device()),
            "tensors live on different devices"
        );
    }

    fn matrix(&self, op: &str) -> (usize, usize) {
        assert_eq!(
            self.shape.len(),
            2,
            "{op} needs a 2-d tensor, got {:?}",
            self.shape
        );
        (self.shape[0], self.shape[1])
    }

    // ----- matrix multiplication -----------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        rhs: &GpuTensor,
        (m, n, k): (usize, usize, usize),
        (sam, sak): (usize, usize),
        (sbk, sbn): (usize, usize),
    ) -> Result<GpuTensor, CudaError> {
        self.check_device(rhs);
        if k == 0 {
            return GpuTensor::zeros(self.device(), &[m, n]);
        }
        let out = self.output(&[m, n])?;
        let a = Operand {
            addr: self.buf.addr(0),
            row: sam,
            col: sak,
            batch: 0,
        };
        let b = Operand {
            addr: rhs.buf.addr(0),
            row: sbk,
            col: sbn,
            batch: 0,
        };
        let launched = self.device().gemm(a, b, out.buf.addr(0), (m, n, k), 1)?;
        assert!(
            launched,
            "matmul of [{m}, {k}] by [{k}, {n}] is too large for 32-bit indexing"
        );
        Ok(out)
    }

    /// `self · rhs` for `[m, k] · [k, n]`.
    pub fn matmul(&self, rhs: &GpuTensor) -> Result<GpuTensor, CudaError> {
        let (m, k) = self.matrix("matmul");
        let (k2, n) = rhs.matrix("matmul");
        assert_eq!(
            k, k2,
            "matmul inner dimensions differ: {:?} @ {:?}",
            self.shape, rhs.shape
        );
        self.gemm(rhs, (m, n, k), (k, 1), (n, 1))
    }

    /// `selfᵀ · rhs` for `[k, m]ᵀ · [k, n]`, without materializing the transpose.
    pub fn matmul_tn(&self, rhs: &GpuTensor) -> Result<GpuTensor, CudaError> {
        let (k, m) = self.matrix("matmul_tn");
        let (k2, n) = rhs.matrix("matmul_tn");
        assert_eq!(k, k2, "matmul_tn: {:?}ᵀ @ {:?}", self.shape, rhs.shape);
        self.gemm(rhs, (m, n, k), (1, m), (n, 1))
    }

    /// `self · rhsᵀ` for `[m, k] · [n, k]ᵀ`, without materializing the transpose.
    pub fn matmul_nt(&self, rhs: &GpuTensor) -> Result<GpuTensor, CudaError> {
        let (m, k) = self.matrix("matmul_nt");
        let (n, k2) = rhs.matrix("matmul_nt");
        assert_eq!(k, k2, "matmul_nt: {:?} @ {:?}ᵀ", self.shape, rhs.shape);
        self.gemm(rhs, (m, n, k), (k, 1), (1, k))
    }

    // ----- element-wise ---------------------------------------------------

    fn binary(&self, rhs: &GpuTensor, op: i32) -> Result<GpuTensor, CudaError> {
        self.check_device(rhs);
        assert_eq!(self.shape, rhs.shape, "element-wise ops need equal shapes");
        let out = self.output(&self.shape)?;
        let n = self.numel();
        if n > 0 {
            // The general broadcasting kernel at rank 1 with unit strides.
            let mut args = vec![
                i(op),
                i(dim(n)),
                i(1),
                self.buf.arg(),
                rhs.buf.arg(),
                out.buf.arg(),
            ];
            for set in [
                [dim(n), 1, 1, 1, 1, 1],
                [1, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 0],
            ] {
                args.extend(set.map(i));
            }
            self.device().launch_1d("binary", n, &args)?;
        }
        Ok(out)
    }

    /// Element-wise sum.
    pub fn add(&self, rhs: &GpuTensor) -> Result<GpuTensor, CudaError> {
        self.binary(rhs, 0)
    }

    /// Element-wise difference.
    pub fn sub(&self, rhs: &GpuTensor) -> Result<GpuTensor, CudaError> {
        self.binary(rhs, 1)
    }

    /// Element-wise product.
    pub fn mul(&self, rhs: &GpuTensor) -> Result<GpuTensor, CudaError> {
        self.binary(rhs, 2)
    }

    /// Element-wise quotient.
    pub fn div(&self, rhs: &GpuTensor) -> Result<GpuTensor, CudaError> {
        self.binary(rhs, 3)
    }

    /// Runs the `unary` kernel; op codes are listed in `kernels.cu`.
    fn unary(&self, op: i32, s: f32) -> Result<GpuTensor, CudaError> {
        let out = self.output(&self.shape)?;
        let n = self.numel();
        if n > 0 {
            self.device().launch_1d(
                "unary",
                n,
                &[
                    i(op),
                    i(dim(n)),
                    self.buf.arg(),
                    out.buf.arg(),
                    Arg::F32(s),
                    Arg::F32(0.0),
                ],
            )?;
        }
        Ok(out)
    }

    /// Multiplies by a scalar.
    pub fn scale(&self, s: f32) -> Result<GpuTensor, CudaError> {
        self.unary(10, s)
    }

    /// Adds a scalar.
    pub fn add_scalar(&self, s: f32) -> Result<GpuTensor, CudaError> {
        self.unary(9, s)
    }

    /// `max(x, 0)`.
    pub fn relu(&self) -> Result<GpuTensor, CudaError> {
        self.unary(5, 0.0)
    }

    /// Logistic sigmoid.
    pub fn sigmoid(&self) -> Result<GpuTensor, CudaError> {
        self.unary(6, 0.0)
    }

    /// Hyperbolic tangent.
    pub fn tanh(&self) -> Result<GpuTensor, CudaError> {
        self.unary(7, 0.0)
    }

    /// `e^x`.
    pub fn exp(&self) -> Result<GpuTensor, CudaError> {
        self.unary(1, 0.0)
    }

    /// Natural logarithm.
    pub fn ln(&self) -> Result<GpuTensor, CudaError> {
        self.unary(2, 0.0)
    }

    /// Treating `self` as the upstream gradient: passes it through where
    /// `x > 0` and zeroes it elsewhere (the ReLU backward rule).
    pub fn relu_backward(&self, x: &GpuTensor) -> Result<GpuTensor, CudaError> {
        self.check_device(x);
        assert_eq!(self.shape, x.shape, "relu_backward needs equal shapes");
        let out = self.output(&self.shape)?;
        let n = self.numel();
        if n > 0 {
            self.device().launch_1d(
                "relu_backward",
                n,
                &[i(dim(n)), self.buf.arg(), x.buf.arg(), out.buf.arg()],
            )?;
        }
        Ok(out)
    }

    /// Adds `row` (`[n]`) to every row of `self` (`[m, n]`).
    pub fn add_row(&self, row: &GpuTensor) -> Result<GpuTensor, CudaError> {
        self.check_device(row);
        let (m, n) = self.matrix("add_row");
        assert_eq!(row.shape, [n], "add_row needs a row of length {n}");
        let out = self.output(&self.shape)?;
        if m * n > 0 {
            self.device().launch_1d(
                "add_row",
                m * n,
                &[
                    i(dim(m)),
                    i(dim(n)),
                    self.buf.arg(),
                    row.buf.arg(),
                    out.buf.arg(),
                ],
            )?;
        }
        Ok(out)
    }

    /// In place: `self += alpha · x` (the SGD update).
    pub fn axpy(&mut self, alpha: f32, x: &GpuTensor) -> Result<(), CudaError> {
        self.check_device(x);
        assert_eq!(self.shape, x.shape, "axpy needs equal shapes");
        let n = self.numel();
        if n > 0 {
            self.device().launch_1d(
                "axpy",
                n,
                &[i(dim(n)), Arg::F32(alpha), x.buf.arg(), self.buf.arg()],
            )?;
        }
        Ok(())
    }

    // ----- reductions -----------------------------------------------------

    /// Column sums: `[m, n]` → `[n]`.
    pub fn sum_cols(&self) -> Result<GpuTensor, CudaError> {
        let (m, n) = self.matrix("sum_cols");
        let out = self.output(&[n])?;
        if n > 0 {
            self.device().launch_1d(
                "sum_cols",
                n,
                &[i(dim(m)), i(dim(n)), self.buf.arg(), out.buf.arg()],
            )?;
        }
        Ok(out)
    }

    /// Softmax of each row of a `[m, n]` matrix.
    pub fn softmax_rows(&self) -> Result<GpuTensor, CudaError> {
        let (m, n) = self.matrix("softmax_rows");
        let out = self.output(&self.shape)?;
        if m * n > 0 {
            let blocks = u32::try_from(m).expect("too many rows");
            self.device().launch(
                "softmax_rows",
                (blocks, 1, 1),
                (256, 1, 1),
                &[i(dim(m)), i(dim(n)), self.buf.arg(), out.buf.arg()],
            )?;
        }
        Ok(out)
    }

    /// Softmax cross-entropy of `self` (logits `[m, n]`) against class ids
    /// stored as floats in `labels` (`[m]`).
    ///
    /// Returns `(per-sample losses [m], gradient w.r.t. the logits of the
    /// mean loss [m, n])` — forward and backward in two kernel launches.
    pub fn cross_entropy(&self, labels: &GpuTensor) -> Result<(GpuTensor, GpuTensor), CudaError> {
        self.check_device(labels);
        let (m, n) = self.matrix("cross_entropy");
        assert_eq!(labels.shape, [m], "cross_entropy needs [m] labels");
        let probs = self.softmax_rows()?;
        let grad = self.output(&[m, n])?;
        let losses = self.output(&[m])?;
        if m * n > 0 {
            self.device().launch_1d(
                "xent_backward",
                m * n,
                &[
                    i(dim(m)),
                    i(dim(n)),
                    probs.buf.arg(),
                    labels.buf.arg(),
                    grad.buf.arg(),
                    losses.buf.arg(),
                ],
            )?;
        }
        Ok((losses, grad))
    }
}

impl std::fmt::Debug for GpuTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "GpuTensor(shape={:?}, device={})",
            self.shape,
            self.device().ordinal()
        )
    }
}
