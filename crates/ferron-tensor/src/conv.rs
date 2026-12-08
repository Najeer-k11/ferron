//! Sliding-window kernels for images in NCHW layout (`[batch, channels,
//! height, width]`): `im2col` / `col2im` (which turn convolution into one
//! big matrix multiply) and max pooling.

use crate::device::WindowOp;
use crate::parallel::{for_each_block_group, for_each_item, threads_for};
use crate::storage;
use crate::tensor::Tensor;

/// Output length of a sliding window: `(input + 2·padding − kernel) / stride + 1`.
///
/// # Panics
/// If `stride` is 0 or the kernel does not fit in the padded input.
pub fn conv_output_size(input: usize, kernel: usize, stride: usize, padding: usize) -> usize {
    assert!(stride > 0, "stride must be positive");
    assert!(
        input + 2 * padding >= kernel,
        "kernel {kernel} is larger than the padded input {}",
        input + 2 * padding
    );
    (input + 2 * padding - kernel) / stride + 1
}

/// Geometry of a 2-d sliding window: kernel size, stride and zero padding,
/// each as `(height, width)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window2d {
    /// Kernel `(height, width)`.
    pub kernel: (usize, usize),
    /// Step between windows `(vertical, horizontal)`.
    pub stride: (usize, usize),
    /// Implicit zero padding on each side `(vertical, horizontal)`.
    pub padding: (usize, usize),
}

impl Window2d {
    /// A window with explicit geometry.
    pub fn new(kernel: (usize, usize), stride: (usize, usize), padding: (usize, usize)) -> Self {
        Self {
            kernel,
            stride,
            padding,
        }
    }

    /// A square window with equal stride and padding in both directions.
    pub fn square(kernel: usize, stride: usize, padding: usize) -> Self {
        Self::new((kernel, kernel), (stride, stride), (padding, padding))
    }

    /// Output `(height, width)` for an input of `(h, w)`.
    pub fn output_hw(&self, h: usize, w: usize) -> (usize, usize) {
        (
            conv_output_size(h, self.kernel.0, self.stride.0, self.padding.0),
            conv_output_size(w, self.kernel.1, self.stride.1, self.padding.1),
        )
    }

    /// Input coordinate for output position `o` and kernel offset `k` along
    /// one axis, or `None` if it falls in the padding.
    fn source(o: usize, k: usize, stride: usize, pad: usize, len: usize) -> Option<usize> {
        (o * stride + k).checked_sub(pad).filter(|&i| i < len)
    }
}

fn nchw(t: &Tensor, op: &str) -> (usize, usize, usize, usize) {
    assert_eq!(
        t.ndim(),
        4,
        "{op} expects an NCHW tensor, got shape {:?}",
        t.shape()
    );
    let s = t.shape();
    (s[0], s[1], s[2], s[3])
}

/// A horizontal run of taps for one kernel offset `(ki, kj)` and output row:
/// `len` outputs starting at `out` (contiguous) read inputs starting at
/// `inp`, `step` apart (`step == 1` for stride 1, i.e. a plain slice).
#[derive(Clone, Copy)]
struct TapRun {
    ki: usize,
    kj: usize,
    out: usize,
    inp: usize,
    len: usize,
    step: usize,
}

/// Enumerates all in-bounds taps of a single `h × w` plane as runs. The
/// valid output columns for each kernel column are computed up front, so the
/// inner loops never test for padding.
fn for_each_tap_run(win: Window2d, h: usize, w: usize, mut f: impl FnMut(TapRun)) {
    let (kh, kw) = win.kernel;
    let (sh, sw) = win.stride;
    let (ph, pw) = win.padding;
    let (oh, ow) = win.output_hw(h, w);
    for ki in 0..kh {
        for kj in 0..kw {
            // Output columns x with 0 <= x·sw + kj − pw < w.
            let x_lo = pw.saturating_sub(kj).div_ceil(sw);
            let x_hi = if w + pw > kj {
                ((w + pw - kj - 1) / sw + 1).min(ow)
            } else {
                0
            };
            if x_lo >= x_hi {
                continue;
            }
            for y in 0..oh {
                let Some(iy) = Window2d::source(y, ki, sh, ph, h) else {
                    continue;
                };
                f(TapRun {
                    ki,
                    kj,
                    out: y * ow + x_lo,
                    inp: iy * w + x_lo * sw + kj - pw,
                    len: x_hi - x_lo,
                    step: sw,
                });
            }
        }
    }
}

impl Tensor {
    /// Unfolds every sliding window into a column:
    /// `[N, C, H, W]` → `[N, C·kh·kw, OH·OW]`.
    ///
    /// Row `(c·kh + i)·kw + j` holds input channel `c` at kernel offset
    /// `(i, j)` for every output position, so a convolution becomes
    /// `weight[O, C·kh·kw] @ cols`. Images are processed in parallel.
    pub fn im2col(&self, win: Window2d) -> Tensor {
        let (n, c, h, w) = nchw(self, "im2col");
        let (kh, kw) = win.kernel;
        let (oh, ow) = win.output_hw(h, w);
        let (rows, cols) = (c * kh * kw, oh * ow);
        if let Some(t) =
            self.device_window(WindowOp::Im2col, [n, c, h, w], win, vec![n, rows, cols])
        {
            return t;
        }
        let mut out = storage::zeros(n * rows * cols);
        for_each_item(&mut out, rows * cols, |b, dst| {
            for ch in 0..c {
                let img = &self.data()[(b * c + ch) * h * w..(b * c + ch + 1) * h * w];
                let plane = &mut dst[ch * kh * kw * cols..(ch + 1) * kh * kw * cols];
                for_each_tap_run(win, h, w, |r| {
                    let d = &mut plane[(r.ki * kw + r.kj) * cols + r.out..][..r.len];
                    if r.step == 1 {
                        d.copy_from_slice(&img[r.inp..r.inp + r.len]);
                    } else {
                        for (j, v) in d.iter_mut().enumerate() {
                            *v = img[r.inp + j * r.step];
                        }
                    }
                });
            }
        });
        Tensor::new(out, &[n, rows, cols])
    }

    /// Adjoint of [`im2col`](Self::im2col): folds columns back into an image
    /// of `input_shape`, summing where windows overlap.
    pub fn col2im(&self, input_shape: &[usize], win: Window2d) -> Tensor {
        assert_eq!(input_shape.len(), 4, "col2im needs an NCHW input shape");
        let (n, c, h, w) = (
            input_shape[0],
            input_shape[1],
            input_shape[2],
            input_shape[3],
        );
        let (kh, kw) = win.kernel;
        let (oh, ow) = win.output_hw(h, w);
        let (rows, cols) = (c * kh * kw, oh * ow);
        assert_eq!(
            self.shape(),
            &[n, rows, cols],
            "col2im: columns do not match the input geometry"
        );
        if let Some(t) =
            self.device_window(WindowOp::Col2im, [n, c, h, w], win, input_shape.to_vec())
        {
            return t;
        }
        let mut out = storage::zeros(n * c * h * w);
        for_each_item(&mut out, c * h * w, |b, image| {
            for ch in 0..c {
                let src = &self.data()
                    [(b * rows + ch * kh * kw) * cols..(b * rows + (ch + 1) * kh * kw) * cols];
                let img = &mut image[ch * h * w..(ch + 1) * h * w];
                for_each_tap_run(win, h, w, |r| {
                    let s = &src[(r.ki * kw + r.kj) * cols + r.out..][..r.len];
                    for (j, &v) in s.iter().enumerate() {
                        img[r.inp + j * r.step] += v;
                    }
                });
            }
        });
        Tensor::new(out, input_shape)
    }

    /// Max pooling over each window (padding acts as `-inf`).
    ///
    /// Returns the pooled `[N, C, OH, OW]` tensor and, for every output
    /// element, the flat index of the input element that won — exactly what
    /// the backward pass needs to route gradients. For a device tensor the
    /// winner list is empty: [`max_pool2d_backward`](Self::max_pool2d_backward)
    /// recomputes winners on the device instead.
    pub fn max_pool2d(&self, win: Window2d) -> (Tensor, Vec<usize>) {
        let (n, c, h, w) = nchw(self, "max_pool2d");
        let (kh, kw) = win.kernel;
        let (oh, ow) = win.output_hw(h, w);
        if let Some(t) =
            self.device_window(WindowOp::MaxPool2d, [n, c, h, w], win, vec![n, c, oh, ow])
        {
            return (t, Vec::new());
        }
        let mut arg = vec![0usize; n * c * oh * ow];
        // Work scales with the input, so size the thread count by it.
        let threads = threads_for(self.numel(), 1 << 17);
        let per_plane = oh * ow;
        for_each_block_group(&mut arg, per_plane, threads, |first, group| {
            for (p, winners) in group.chunks_mut(per_plane).enumerate() {
                let base = (first + p) * h * w;
                let img = &self.data()[base..base + h * w];
                for y in 0..oh {
                    for x in 0..ow {
                        let (mut best, mut best_i) = (f32::NEG_INFINITY, 0);
                        for ki in 0..kh {
                            let Some(iy) = Window2d::source(y, ki, win.stride.0, win.padding.0, h)
                            else {
                                continue;
                            };
                            for kj in 0..kw {
                                if let Some(ix) =
                                    Window2d::source(x, kj, win.stride.1, win.padding.1, w)
                                {
                                    let i = iy * w + ix;
                                    if img[i] > best {
                                        best = img[i];
                                        best_i = i;
                                    }
                                }
                            }
                        }
                        winners[y * ow + x] = base + best_i;
                    }
                }
            }
        });
        let out = storage::collect(arg.len(), arg.iter().map(|&i| self.data()[i]));
        (Tensor::new(out, &[n, c, oh, ow]), arg)
    }

    /// Gradient of [`max_pool2d`](Self::max_pool2d): `self` (shaped like the
    /// pooled output) is routed to the winning element of each window of
    /// `input`. `winners` is what the forward pass returned (it may be
    /// empty, in which case winners are recomputed).
    pub fn max_pool2d_backward(&self, input: &Tensor, winners: &[usize], win: Window2d) -> Tensor {
        let (n, c, h, w) = nchw(input, "max_pool2d_backward");
        if let Some(t) = Tensor::device_max_pool2d_backward(self, input, [n, c, h, w], win) {
            return t;
        }
        let recomputed;
        let winners = if winners.is_empty() && self.numel() > 0 {
            recomputed = input.to_host().max_pool2d(win).1;
            &recomputed
        } else {
            winners
        };
        let mut grad = storage::zeros(input.numel());
        for (&g, &i) in self.data().iter().zip(winners) {
            grad[i] += g;
        }
        Tensor::new(grad, input.shape())
    }
}
