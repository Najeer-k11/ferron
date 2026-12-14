//! Layer normalization as one operation.
//!
//! Built from separate operations, layer norm takes a mean, a subtraction,
//! a square, another mean, a square root, a division, a scale and a shift
//! forward (and about twice that backward), each a pass over the
//! activations. As one operation a backend runs it as a single kernel per
//! direction, reading each row once.

use crate::device::{DeviceOp, placement};
use crate::tensor::Tensor;

impl Tensor {
    /// Layer norm over the last dimension: `(x − mean) / √(var + eps) · γ +
    /// β`, with the biased variance. `gamma` and `beta` have the size of
    /// the last dimension. Returns the output and, per row, the mean and
    /// `1/√(var + eps)` (shaped like `self` without its last dimension),
    /// which [`layer_norm_backward`](Self::layer_norm_backward) needs.
    ///
    /// # Panics
    /// If `self` has no dimensions or `gamma`/`beta` do not match its last.
    pub fn layer_norm(&self, gamma: &Tensor, beta: &Tensor, eps: f32) -> (Tensor, Tensor, Tensor) {
        let (rows, dim) = norm_geometry(self, gamma, beta);
        let stats_shape = &self.shape()[..self.ndim() - 1];
        if rows * dim > 0
            && let Some(mut t) = self.device_layer_norm(&[gamma, beta], None, rows, dim, eps)
        {
            let rstd = t.pop().expect("three outputs").reshape(stats_shape);
            let mean = t.pop().expect("three outputs").reshape(stats_shape);
            return (
                t.pop().expect("three outputs").reshape(self.shape()),
                mean,
                rstd,
            );
        }
        let (x, g, b) = (self.data(), gamma.data(), beta.data());
        let mut out = vec![0.0; rows * dim];
        let (mut mean, mut rstd) = (vec![0.0; rows], vec![0.0; rows]);
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let m = row.iter().sum::<f32>() / dim as f32;
            let var = row.iter().map(|v| (v - m) * (v - m)).sum::<f32>() / dim as f32;
            let s = 1.0 / (var + eps).sqrt();
            for (c, o) in out[r * dim..(r + 1) * dim].iter_mut().enumerate() {
                *o = (row[c] - m) * s * g[c] + b[c];
            }
            (mean[r], rstd[r]) = (m, s);
        }
        (
            Tensor::new(out, self.shape()),
            Tensor::new(mean, stats_shape),
            Tensor::new(rstd, stats_shape),
        )
    }

    /// Gradients `(dx, dγ, dβ)` of [`layer_norm`](Self::layer_norm) for
    /// input `self`, given `gamma`, the saved `mean` and `rstd`, and the
    /// output gradient `grad`.
    pub fn layer_norm_backward(
        &self,
        gamma: &Tensor,
        mean: &Tensor,
        rstd: &Tensor,
        grad: &Tensor,
    ) -> (Tensor, Tensor, Tensor) {
        let (rows, dim) = norm_geometry(self, gamma, gamma);
        assert_eq!(
            grad.shape(),
            self.shape(),
            "layer_norm_backward: gradient shape"
        );
        assert!(
            mean.numel() == rows && rstd.numel() == rows,
            "layer_norm_backward: statistics do not match the rows"
        );
        if rows * dim > 0
            && let Some(mut t) =
                self.device_layer_norm(&[gamma, mean, rstd, grad], Some(()), rows, dim, 0.0)
        {
            let db = t.pop().expect("three outputs");
            let dg = t.pop().expect("three outputs");
            return (
                t.pop().expect("three outputs").reshape(self.shape()),
                dg,
                db,
            );
        }
        let (x, g, m, s, dy) = (
            self.data(),
            gamma.data(),
            mean.data(),
            rstd.data(),
            grad.data(),
        );
        let mut dx = vec![0.0; rows * dim];
        let (mut dg, mut db) = (vec![0.0; dim], vec![0.0; dim]);
        for r in 0..rows {
            let (xr, gr) = (&x[r * dim..(r + 1) * dim], &dy[r * dim..(r + 1) * dim]);
            let xhat = |c: usize| (xr[c] - m[r]) * s[r];
            // dx = rstd · (ĝ − mean(ĝ) − x̂ · mean(ĝ · x̂)), with ĝ = dy · γ.
            let (mut sum, mut dot) = (0.0f32, 0.0f32);
            for c in 0..dim {
                let gh = gr[c] * g[c];
                sum += gh;
                dot += gh * xhat(c);
                dg[c] += gr[c] * xhat(c);
                db[c] += gr[c];
            }
            let (sum, dot) = (sum / dim as f32, dot / dim as f32);
            for (c, d) in dx[r * dim..(r + 1) * dim].iter_mut().enumerate() {
                *d = s[r] * (gr[c] * g[c] - sum - xhat(c) * dot);
            }
        }
        (
            Tensor::new(dx, self.shape()),
            Tensor::new(dg, &[dim]),
            Tensor::new(db, &[dim]),
        )
    }

    /// Offers layer norm to the device. Forward operands `[γ, β]` give
    /// `[out, mean, rstd]`; backward (`Some(())`) operands `[γ, mean,
    /// rstd, grad]` give `[dx, dγ, dβ]`.
    fn device_layer_norm(
        &self,
        others: &[&Tensor],
        backward: Option<()>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Option<Vec<Tensor>> {
        let mut all = vec![self];
        all.extend_from_slice(others);
        let backend = placement(&all)?;
        let bufs = all
            .iter()
            .map(|t| t.buffer_on(&*backend))
            .collect::<Option<Vec<_>>>()?;
        let (op, sizes) = match backward {
            None => (
                DeviceOp::LayerNorm {
                    x: &bufs[0],
                    gamma: &bufs[1],
                    beta: &bufs[2],
                    rows,
                    dim,
                    eps,
                },
                [rows * dim, rows, rows],
            ),
            Some(()) => (
                DeviceOp::LayerNormBackward {
                    x: &bufs[0],
                    gamma: &bufs[1],
                    mean: &bufs[2],
                    rstd: &bufs[3],
                    grad: &bufs[4],
                    rows,
                    dim,
                },
                [rows * dim, dim, dim],
            ),
        };
        let out = backend.run(&op)?;
        if out.len() != 3 {
            return None;
        }
        Some(
            out.into_iter()
                .zip(sizes)
                .map(|(b, n)| Tensor::from_device(backend.clone(), b, vec![n]))
                .collect(),
        )
    }
}

fn norm_geometry(x: &Tensor, gamma: &Tensor, beta: &Tensor) -> (usize, usize) {
    let dim = *x
        .shape()
        .last()
        .expect("layer_norm needs at least one dimension");
    assert!(
        gamma.shape() == [dim] && beta.shape() == [dim],
        "layer_norm: γ {:?} and β {:?} must be [{dim}]",
        gamma.shape(),
        beta.shape()
    );
    (x.numel() / dim.max(1), dim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;

    #[test]
    fn matches_the_definition_and_finite_differences() {
        let mut rng = Rng::new(3);
        let x = Tensor::randn(&[2, 3, 5], 0.5, 2.0, &mut rng);
        let g = Tensor::randn(&[5], 1.0, 0.3, &mut rng);
        let b = Tensor::randn(&[5], 0.0, 0.3, &mut rng);
        let (y, mean, rstd) = x.layer_norm(&g, &b, 1e-5);
        assert_eq!((mean.shape(), rstd.shape()), (&[2, 3][..], &[2, 3][..]));
        // Definition, row by row.
        for r in 0..6 {
            let row = &x.data()[r * 5..r * 5 + 5];
            let m = row.iter().sum::<f32>() / 5.0;
            let v = row.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / 5.0;
            for (c, &xc) in row.iter().enumerate() {
                let want = (xc - m) / (v + 1e-5).sqrt() * g.data()[c] + b.data()[c];
                assert!((y.data()[r * 5 + c] - want).abs() < 1e-5);
            }
        }
        // Gradients of Σ y ∘ w.
        let w = Tensor::randn(&[2, 3, 5], 0.0, 1.0, &mut rng);
        let loss = |x: &Tensor, g: &Tensor, b: &Tensor| -> f64 {
            let (y, _, _) = x.layer_norm(g, b, 1e-5);
            y.data()
                .iter()
                .zip(w.data())
                .map(|(a, b)| f64::from(a * b))
                .sum()
        };
        let (dx, dg, db) = x.layer_norm_backward(&g, &mean, &rstd, &w);
        let eps = 1e-2f32;
        for (which, analytic) in [(0, &dx), (1, &dg), (2, &db)] {
            for i in 0..analytic.numel() {
                let bump = |delta: f32| {
                    let mut ts = [x.clone(), g.clone(), b.clone()];
                    let mut data = ts[which].data().to_vec();
                    data[i] += delta;
                    ts[which] = Tensor::new(data, ts[which].shape());
                    loss(&ts[0], &ts[1], &ts[2])
                };
                let numeric = (bump(eps) - bump(-eps)) / (2.0 * f64::from(eps));
                let a = f64::from(analytic.data()[i]);
                assert!(
                    (a - numeric).abs() < 3e-3 * (1.0 + numeric.abs()),
                    "input {which} element {i}: {a} vs {numeric}"
                );
            }
        }
    }
}
