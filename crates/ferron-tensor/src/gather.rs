//! Row operations by index, without materializing the gathered rows.
//!
//! A product-key memory reads `k` rows per input from tables of keys and
//! values. Gathering those rows into a `[inputs·k, width]` tensor and then
//! multiplying writes and reads the whole gathered block, and its gradient
//! scatters another such block back. These two operations do the same
//! work straight from the tables:
//!
//! - [`gather_dot`](Tensor::gather_dot): one dot product per index pair;
//! - [`scatter_weighted`](Tensor::scatter_weighted): weighted sums of
//!   rows, grouped by destination row.
//!
//! Between them they express a weighted read, its gradients, and the
//! scores that chose it.

use crate::device::{DeviceOp, placement};
use crate::tensor::Tensor;

impl Tensor {
    /// `out[i] = self[a[i]] · other[b[i]]`: dot products of rows of two
    /// matrices of equal width, one per index pair. Returns `[a.len()]`.
    ///
    /// # Panics
    /// If either is not 2-d, their widths differ, the index lists differ in
    /// length, or an index is out of bounds.
    pub fn gather_dot(&self, a: &[usize], other: &Tensor, b: &[usize]) -> Tensor {
        assert!(
            self.ndim() == 2 && other.ndim() == 2 && self.shape()[1] == other.shape()[1],
            "gather_dot needs two matrices of equal width, got {:?} and {:?}",
            self.shape(),
            other.shape()
        );
        assert_eq!(
            a.len(),
            b.len(),
            "gather_dot needs one index pair per output"
        );
        check_rows(a, self.shape()[0]);
        check_rows(b, other.shape()[0]);
        let width = self.shape()[1];
        let n = a.len();
        if n > 0
            && width > 0
            && let Some(backend) = placement(&[self, other])
            && let (Some(x), Some(y)) = (self.buffer_on(&*backend), other.buffer_on(&*backend))
        {
            let op = DeviceOp::GatherDot {
                a: &x,
                b: &y,
                a_rows: a,
                b_rows: b,
                width,
            };
            if let Some(t) = Tensor::run1(backend, &op, vec![n]) {
                return t;
            }
        }
        let (x, y) = (self.data(), other.data());
        let out = a
            .iter()
            .zip(b)
            .map(|(&i, &j)| {
                let (u, v) = (&x[i * width..][..width], &y[j * width..][..width]);
                u.iter().zip(v).map(|(p, q)| p * q).sum()
            })
            .collect();
        self.place_like(Tensor::new(out, &[n]), other)
    }

    /// `out[d] = Σ weights[j] · self[src[j]]` over every `j` with
    /// `dest[j] = d`, summed in increasing `j` (so every backend adds in
    /// the same order); `[rows, width]`, rows no `j` points at are zero.
    ///
    /// With `dest[j] = j / len` this is a weighted read of `len` rows per
    /// output; with `src` and `dest` swapped around, its gradient.
    ///
    /// # Panics
    /// If `self` is not 2-d, `weights` does not hold one value per index,
    /// the index lists differ in length, or an index is out of bounds.
    pub fn scatter_weighted(
        &self,
        src: &[usize],
        weights: &Tensor,
        dest: &[usize],
        rows: usize,
    ) -> Tensor {
        assert_eq!(self.ndim(), 2, "scatter_weighted reads rows of a matrix");
        assert!(
            src.len() == dest.len() && weights.numel() == src.len(),
            "scatter_weighted needs one source, weight and destination per entry \
             ({}, {}, {})",
            src.len(),
            weights.numel(),
            dest.len()
        );
        check_rows(src, self.shape()[0]);
        check_rows(dest, rows);
        let width = self.shape()[1];
        if rows * width > 0
            && let Some(backend) = placement(&[self, weights])
            && let (Some(x), Some(w)) = (self.buffer_on(&*backend), weights.buffer_on(&*backend))
        {
            let op = DeviceOp::ScatterWeighted {
                src: &x,
                weights: &w,
                src_rows: src,
                dest_rows: dest,
                rows,
                width,
            };
            if let Some(t) = Tensor::run1(backend, &op, vec![rows, width]) {
                return t;
            }
        }
        let (x, w) = (self.data(), weights.data());
        let mut out = vec![0.0; rows * width];
        for ((&s, &d), &c) in src.iter().zip(dest).zip(w) {
            let from = &x[s * width..][..width];
            for (o, &v) in out[d * width..][..width].iter_mut().zip(from) {
                *o += c * v;
            }
        }
        self.place_like(Tensor::new(out, &[rows, width]), weights)
    }

    /// `result` on the device of `self` or `other`, if either lives on one.
    fn place_like(&self, result: Tensor, other: &Tensor) -> Tensor {
        match placement(&[self, other]) {
            Some(d) => result.to_device(&*d),
            None => result,
        }
    }
}

fn check_rows(indices: &[usize], rows: usize) {
    if let Some(&i) = indices.iter().find(|&&i| i >= rows) {
        panic!("row index {i} out of bounds for {rows} rows");
    }
}
