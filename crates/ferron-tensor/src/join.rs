//! Slicing and joining along an axis.

use crate::shape::{normalize_axis, numel};
use crate::storage;
use crate::tensor::Tensor;

impl Tensor {
    /// The sub-tensor `start..start + len` along `axis`.
    pub fn narrow(&self, axis: isize, start: usize, len: usize) -> Tensor {
        let ax = normalize_axis(axis, self.ndim());
        let dim = self.shape[ax];
        assert!(
            start + len <= dim,
            "narrow {start}..{} out of range for axis {ax} of size {dim}",
            start + len
        );
        let outer = numel(&self.shape[..ax]);
        let inner = numel(&self.shape[ax + 1..]);
        let mut shape = self.shape.clone();
        shape[ax] = len;
        if let Some(t) = self.device_gather(start * inner, &[outer, len * inner], &[dim * inner, 1])
        {
            return t.reshape(&shape);
        }
        let mut data = storage::with_capacity(outer * len * inner);
        for o in 0..outer {
            let base = (o * dim + start) * inner;
            data.extend_from_slice(&self.data()[base..base + len * inner]);
        }
        Tensor {
            data,
            shape,
            device: None,
        }
    }

    /// Joins tensors along an existing `axis`; all other dimensions must match.
    pub fn concat(tensors: &[&Tensor], axis: isize) -> Tensor {
        let first = tensors.first().expect("concat needs at least one tensor");
        let ax = normalize_axis(axis, first.ndim());
        for t in tensors {
            let same_rank = t.ndim() == first.ndim();
            let compatible = same_rank
                && t.shape
                    .iter()
                    .zip(&first.shape)
                    .enumerate()
                    .all(|(i, (a, b))| i == ax || a == b);
            assert!(
                compatible,
                "concat: shape {:?} does not match {:?} outside axis {ax}",
                t.shape, first.shape
            );
        }
        let outer = numel(&first.shape[..ax]);
        let inner = numel(&first.shape[ax + 1..]);
        let total: usize = tensors.iter().map(|t| t.shape[ax]).sum();
        let mut shape = first.shape.clone();
        shape[ax] = total;
        let widths: Vec<usize> = tensors.iter().map(|t| t.shape[ax] * inner).collect();
        if let Some(t) = Tensor::device_concat(tensors, &widths, outer, shape.clone()) {
            return t;
        }
        let mut data = storage::with_capacity(outer * total * inner);
        for o in 0..outer {
            for t in tensors {
                let chunk = t.shape[ax] * inner;
                data.extend_from_slice(&t.data()[o * chunk..(o + 1) * chunk]);
            }
        }
        Tensor {
            data,
            shape,
            device: None,
        }
    }

    /// Pads `axis` with `before` zeros in front and `after` zeros behind —
    /// the adjoint of [`narrow`](Self::narrow).
    pub fn pad_axis(&self, axis: isize, before: usize, after: usize) -> Tensor {
        let ax = normalize_axis(axis, self.ndim());
        let dim = self.shape[ax];
        let outer = numel(&self.shape[..ax]);
        let inner = numel(&self.shape[ax + 1..]);
        let mut shape = self.shape.clone();
        shape[ax] = before + dim + after;
        let geometry = (outer, dim * inner, before * inner, after * inner);
        if let Some(t) = self.device_pad(geometry, shape.clone()) {
            return t;
        }
        let width = (before + dim + after) * inner;
        let mut data = storage::zeros(outer * width);
        for (o, chunk) in self
            .data()
            .chunks((dim * inner).max(1))
            .enumerate()
            .take(outer)
        {
            let base = o * width + before * inner;
            data[base..base + chunk.len()].copy_from_slice(chunk);
        }
        Tensor::new(data, &shape)
    }

    /// Stacks equally shaped tensors along a new `axis` (`0..=ndim`).
    pub fn stack(tensors: &[&Tensor], axis: usize) -> Tensor {
        let expanded: Vec<Tensor> = tensors.iter().map(|t| t.unsqueeze(axis)).collect();
        let refs: Vec<&Tensor> = expanded.iter().collect();
        Tensor::concat(&refs, axis as isize)
    }
}
