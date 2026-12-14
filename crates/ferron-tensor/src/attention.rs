//! Scaled dot-product attention as one operation.
//!
//! `softmax(q·kᵀ·scale + mask)·v` built from separate operations writes the
//! whole `[tq, tk]` score matrix to memory several times (scores, scaled,
//! masked, exponentiated, normalized) and keeps it for the backward pass.
//! As one operation, a backend can run it as a fused kernel that streams
//! over key blocks and never stores the scores ("flash attention"); the
//! backward pass recomputes them from the saved log-sum-exp of each row.
//!
//! Where no backend kernel applies (host tensors, or shapes the backend
//! declines) the same mathematics runs as ordinary tensor operations, so
//! host tensors keep the fast CPU matrix multiplication.

use crate::device::{DeviceOp, placement};
use crate::tensor::Tensor;

/// Score given to masked positions (`exp` of it is exactly 0).
const MASKED: f32 = -1e9;

/// Validated geometry of an attention call.
#[derive(Clone, Copy, Debug)]
struct Geometry {
    /// Product of the leading (batch, head) dimensions.
    bh: usize,
    tq: usize,
    tk: usize,
    d: usize,
}

fn geometry(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Geometry {
    let (sq, sk, sv) = (q.shape(), k.shape(), v.shape());
    assert!(
        sq.len() >= 2 && sk.len() == sq.len() && sv.len() == sq.len(),
        "attention: q {sq:?}, k {sk:?} and v {sv:?} must have the same rank ≥ 2"
    );
    let r = sq.len();
    assert!(
        sq[..r - 2] == sk[..r - 2] && sk[..r - 2] == sv[..r - 2],
        "attention: leading dimensions differ: q {sq:?}, k {sk:?}, v {sv:?}"
    );
    assert!(
        sk == sv && sq[r - 1] == sk[r - 1],
        "attention: k {sk:?} and v {sv:?} must match, with the head size of q {sq:?}"
    );
    let g = Geometry {
        bh: sq[..r - 2].iter().product(),
        tq: sq[r - 2],
        tk: sk[r - 2],
        d: sq[r - 1],
    };
    assert!(
        !causal || g.tk >= g.tq,
        "causal attention needs at least as many keys ({}) as queries ({})",
        g.tk,
        g.tq
    );
    g
}

/// The additive causal mask `[tq, tk]`: query `i` (absolute position
/// `tk − tq + i`, so queries are the last `tq` of the `tk` positions, as
/// with a key/value cache) sees keys `j ≤ tk − tq + i`.
fn causal_mask(tq: usize, tk: usize) -> Tensor {
    let offset = tk - tq;
    let mut m = Tensor::zeros(&[tq, tk]);
    let data = m.data_mut();
    for i in 0..tq {
        for x in &mut data[i * tk + offset + i + 1..(i + 1) * tk] {
            *x = MASKED;
        }
    }
    m
}

impl Tensor {
    /// Attention of queries `self` `[…, tq, d]` over keys `k` and values `v`
    /// `[…, tk, d]` (same leading dimensions): `softmax(q·kᵀ·scale)·v`,
    /// optionally causal (see below). Returns the output `[…, tq, d]` and
    /// the log-sum-exp of each row of scaled scores `[…, tq]`, which
    /// [`attention_backward`](Self::attention_backward) needs.
    ///
    /// With `causal`, queries are the last `tq` of `tk` positions (all of
    /// them in training; the new ones when decoding with a key/value
    /// cache), and each attends to its own and earlier positions.
    ///
    /// # Panics
    /// If the shapes do not fit together, or `causal` with `tk < tq`.
    pub fn attention(&self, k: &Tensor, v: &Tensor, scale: f32, causal: bool) -> (Tensor, Tensor) {
        let g = geometry(self, k, v, causal);
        let lse_shape = &self.shape()[..self.ndim() - 1];
        if g.bh * g.tq * g.d > 0
            && g.tk > 0
            && let Some(mut out) = self.device_attention(k, v, None, scale, causal, g)
        {
            let lse = out.pop().expect("two outputs").reshape(lse_shape);
            let o = out.pop().expect("two outputs").reshape(self.shape());
            return (o, lse);
        }
        let mut scores = self.matmul_nt(k).mul_scalar(scale);
        if causal {
            scores = scores.add(&causal_mask(g.tq, g.tk).to_device_of(&scores));
        }
        let lse = log_sum_exp(&scores);
        let p = scores.sub(&lse).exp();
        (p.matmul(v), lse.reshape(lse_shape))
    }

    /// Gradients `(dq, dk, dv)` of [`attention`](Self::attention), given
    /// the forward inputs (`self` = q), its output `out` and log-sum-exp
    /// `lse`, and the gradient `grad` of the output.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_backward(
        &self,
        k: &Tensor,
        v: &Tensor,
        out: &Tensor,
        lse: &Tensor,
        grad: &Tensor,
        scale: f32,
        causal: bool,
    ) -> (Tensor, Tensor, Tensor) {
        let g = geometry(self, k, v, causal);
        if g.bh * g.tq * g.tk * g.d > 0
            && let Some(mut d) =
                self.device_attention(k, v, Some((out, lse, grad)), scale, causal, g)
        {
            let dv = d.pop().expect("three outputs").reshape(v.shape());
            let dk = d.pop().expect("three outputs").reshape(k.shape());
            let dq = d.pop().expect("three outputs").reshape(self.shape());
            return (dq, dk, dv);
        }
        // Recompute the probabilities from the saved log-sum-exp.
        let mut scores = self.matmul_nt(k).mul_scalar(scale);
        if causal {
            scores = scores.add(&causal_mask(g.tq, g.tk).to_device_of(&scores));
        }
        let mut lse_shape = lse.shape().to_vec();
        lse_shape.push(1);
        let p = scores.sub(&lse.reshape(&lse_shape)).exp();
        let dv = p.matmul_tn(grad);
        let dp = grad.matmul_nt(v);
        // softmax backward: ds = p ∘ (dp − Σ dp∘p), and Σ dp∘p = Σ grad∘out.
        let delta = grad.mul(out).sum_axis(-1, true);
        let ds = p.mul(&dp.sub(&delta)).mul_scalar(scale);
        (ds.matmul(k), ds.matmul_tn(self), dv)
    }

    /// Offers attention (forward if `backward` is `None`) to the device
    /// holding the operands. Outputs: `[out, lse]` or `[dq, dk, dv]`.
    fn device_attention(
        &self,
        k: &Tensor,
        v: &Tensor,
        backward: Option<(&Tensor, &Tensor, &Tensor)>,
        scale: f32,
        causal: bool,
        g: Geometry,
    ) -> Option<Vec<Tensor>> {
        let backend = placement(&[self, k, v])?;
        let (q_buf, k_buf, v_buf) = (
            self.buffer_on(&*backend)?,
            k.buffer_on(&*backend)?,
            v.buffer_on(&*backend)?,
        );
        let (shapes, bufs) = match backward {
            None => {
                let op = DeviceOp::Attention {
                    q: &q_buf,
                    k: &k_buf,
                    v: &v_buf,
                    bh: g.bh,
                    tq: g.tq,
                    tk: g.tk,
                    d: g.d,
                    scale,
                    causal,
                };
                (
                    vec![vec![g.bh * g.tq * g.d], vec![g.bh * g.tq]],
                    backend.run(&op)?,
                )
            }
            Some((out, lse, grad)) => {
                let (o, l, dout) = (
                    out.buffer_on(&*backend)?,
                    lse.buffer_on(&*backend)?,
                    grad.buffer_on(&*backend)?,
                );
                let op = DeviceOp::AttentionBackward {
                    q: &q_buf,
                    k: &k_buf,
                    v: &v_buf,
                    out: &o,
                    lse: &l,
                    grad: &dout,
                    bh: g.bh,
                    tq: g.tq,
                    tk: g.tk,
                    d: g.d,
                    scale,
                    causal,
                };
                (
                    vec![
                        vec![g.bh * g.tq * g.d],
                        vec![g.bh * g.tk * g.d],
                        vec![g.bh * g.tk * g.d],
                    ],
                    backend.run(&op)?,
                )
            }
        };
        if bufs.len() != shapes.len() {
            return None;
        }
        Some(
            bufs.into_iter()
                .zip(shapes)
                .map(|(b, s)| Tensor::from_device(backend.clone(), b, s))
                .collect(),
        )
    }
}

/// `log Σ exp` over the last axis, keeping it (size 1), computed stably.
fn log_sum_exp(x: &Tensor) -> Tensor {
    let max = x.max_axis(-1, true);
    x.sub(&max).exp().sum_axis(-1, true).ln().add(&max)
}

/// `(n, t, width)` of a packed `[n, t, 3·heads·d]` projection.
fn packed_geometry(qkv: &Tensor, heads: usize) -> (usize, usize, usize) {
    let s = qkv.shape();
    assert!(
        s.len() == 3 && heads > 0 && s[2].is_multiple_of(3 * heads),
        "packed attention: qkv {s:?} must be [n, t, 3·heads·d] with {heads} heads"
    );
    (s[0], s[1], s[2] / 3)
}

impl Tensor {
    /// Attention straight from a packed projection `self` = `[n, t, 3·D]`
    /// holding Q, K and V side by side, each split into `heads` heads of
    /// `D / heads` (as GPT-style models compute them in one product).
    /// Returns the heads' outputs side by side, `[n, t, D]`, and the
    /// log-sum-exp `[n, heads, t]`. The same as splitting, permuting to
    /// `[n, heads, t, d]`, [`attention`](Self::attention) and merging back,
    /// but a backend can read and write the packed layout in place.
    pub fn packed_attention(&self, heads: usize, scale: f32, causal: bool) -> (Tensor, Tensor) {
        let (n, t, width) = packed_geometry(self, heads);
        if n * t * width > 0
            && let Some(mut out) = self.device_packed_attention(None, heads, scale, causal)
        {
            let lse = out.pop().expect("two outputs").reshape(&[n, heads, t]);
            return (out.pop().expect("two outputs").reshape(&[n, t, width]), lse);
        }
        let [q, k, v] = self.split_heads(heads);
        let (out, lse) = q.attention(&k, &v, scale, causal);
        (merge_heads(&out, n, t, width), lse.reshape(&[n, heads, t]))
    }

    /// Gradient of [`packed_attention`](Self::packed_attention) with
    /// respect to the packed projection `self`, given the saved `out` and
    /// `lse` and the output gradient `grad` (`[n, t, D]`).
    pub fn packed_attention_backward(
        &self,
        heads: usize,
        out: &Tensor,
        lse: &Tensor,
        grad: &Tensor,
        scale: f32,
        causal: bool,
    ) -> Tensor {
        let (n, t, width) = packed_geometry(self, heads);
        assert!(
            out.shape() == [n, t, width] && grad.shape() == [n, t, width],
            "packed attention backward: out {:?} / grad {:?} must be [{n}, {t}, {width}]",
            out.shape(),
            grad.shape()
        );
        if n * t * width > 0
            && let Some(mut g) =
                self.device_packed_attention(Some((out, lse, grad)), heads, scale, causal)
        {
            return g.pop().expect("one output").reshape(self.shape());
        }
        let [q, k, v] = self.split_heads(heads);
        let split = |x: &Tensor| {
            x.reshape(&[n, t, heads, width / heads])
                .permute(&[0, 2, 1, 3])
        };
        let lse = lse.reshape(&[n, heads, t]);
        let (dq, dk, dv) =
            q.attention_backward(&k, &v, &split(out), &lse, &split(grad), scale, causal);
        let merged = [dq, dk, dv].map(|g| merge_heads(&g, n, t, width));
        Tensor::concat(&[&merged[0], &merged[1], &merged[2]], -1)
    }

    /// Q, K, V of a packed projection as `[n, heads, t, d]` each.
    fn split_heads(&self, heads: usize) -> [Tensor; 3] {
        let (n, t, width) = packed_geometry(self, heads);
        [0, 1, 2].map(|i| {
            self.narrow(-1, i * width, width)
                .reshape(&[n, t, heads, width / heads])
                .permute(&[0, 2, 1, 3])
        })
    }

    /// Offers packed attention (forward, or backward given `(out, lse,
    /// grad)`) to the device.
    fn device_packed_attention(
        &self,
        backward: Option<(&Tensor, &Tensor, &Tensor)>,
        heads: usize,
        scale: f32,
        causal: bool,
    ) -> Option<Vec<Tensor>> {
        let (n, t, width) = packed_geometry(self, heads);
        let d = width / heads;
        let mut all = vec![self];
        if let Some((o, l, g)) = backward {
            all.extend([o, l, g]);
        }
        let backend = placement(&all)?;
        let bufs = all
            .iter()
            .map(|x| x.buffer_on(&*backend))
            .collect::<Option<Vec<_>>>()?;
        let (out, sizes) = match backward {
            None => (
                backend.run(&DeviceOp::PackedAttention {
                    qkv: &bufs[0],
                    n,
                    t,
                    heads,
                    d,
                    scale,
                    causal,
                })?,
                vec![n * t * width, n * heads * t],
            ),
            Some(_) => (
                backend.run(&DeviceOp::PackedAttentionBackward {
                    qkv: &bufs[0],
                    out: &bufs[1],
                    lse: &bufs[2],
                    grad: &bufs[3],
                    n,
                    t,
                    heads,
                    d,
                    scale,
                    causal,
                })?,
                vec![n * t * 3 * width],
            ),
        };
        if out.len() != sizes.len() {
            return None;
        }
        Some(
            out.into_iter()
                .zip(sizes)
                .map(|(b, len)| Tensor::from_device(backend.clone(), b, vec![len]))
                .collect(),
        )
    }
}

/// `[n, heads, t, d]` back to `[n, t, heads·d]`.
fn merge_heads(x: &Tensor, n: usize, t: usize, width: usize) -> Tensor {
    x.permute(&[0, 2, 1, 3]).reshape(&[n, t, width])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;

    fn randn(shape: &[usize], seed: u64) -> Tensor {
        Tensor::randn(shape, 0.0, 1.0, &mut Rng::new(seed))
    }

    /// Attention spelled out element by element, in f64.
    fn reference(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32, causal: bool) -> Vec<f64> {
        let g = geometry(q, k, v, causal);
        let (qd, kd, vd) = (q.data(), k.data(), v.data());
        let mut out = vec![0.0; g.bh * g.tq * g.d];
        for b in 0..g.bh {
            for i in 0..g.tq {
                let visible = if causal { g.tk - g.tq + i + 1 } else { g.tk };
                let s: Vec<f64> = (0..visible)
                    .map(|j| {
                        (0..g.d)
                            .map(|x| {
                                f64::from(qd[(b * g.tq + i) * g.d + x])
                                    * f64::from(kd[(b * g.tk + j) * g.d + x])
                            })
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect();
                let max = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = s.iter().map(|x| (x - max).exp()).sum();
                for (j, sj) in s.iter().enumerate() {
                    let p = (sj - max).exp() / z;
                    for x in 0..g.d {
                        out[(b * g.tq + i) * g.d + x] +=
                            p * f64::from(vd[(b * g.tk + j) * g.d + x]);
                    }
                }
            }
        }
        out
    }

    #[test]
    fn matches_the_definition_causal_and_not() {
        // tq < tk: queries are the last positions (as with a cache).
        for (tq, tk, causal) in [(5, 5, true), (3, 7, true), (4, 6, false)] {
            let q = randn(&[2, 3, tq, 4], 1);
            let k = randn(&[2, 3, tk, 4], 2);
            let v = randn(&[2, 3, tk, 4], 3);
            let (out, lse) = q.attention(&k, &v, 0.5, causal);
            assert_eq!(out.shape(), &[2, 3, tq, 4]);
            assert_eq!(lse.shape(), &[2, 3, tq]);
            let want = reference(&q, &k, &v, 0.5, causal);
            for (a, b) in out.data().iter().zip(&want) {
                assert!((f64::from(*a) - b).abs() < 1e-5, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn backward_matches_finite_differences() {
        let (tq, tk) = (3, 5);
        let q = randn(&[2, tq, 4], 4);
        let k = randn(&[2, tk, 4], 5);
        let v = randn(&[2, tk, 4], 6);
        let w = randn(&[2, tq, 4], 7); // loss = Σ out ∘ w
        let loss = |q: &Tensor, k: &Tensor, v: &Tensor| -> f64 {
            let (o, _) = q.attention(k, v, 0.7, true);
            o.data()
                .iter()
                .zip(w.data())
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum()
        };
        let (out, lse) = q.attention(&k, &v, 0.7, true);
        let (dq, dk, dv) = q.attention_backward(&k, &v, &out, &lse, &w, 0.7, true);
        let eps = 1e-2f32;
        for (which, analytic) in [(0, &dq), (1, &dk), (2, &dv)] {
            for idx in 0..analytic.numel() {
                let bump = |delta: f32| {
                    let mut ts = [q.clone(), k.clone(), v.clone()];
                    let mut data = ts[which].data().to_vec();
                    data[idx] += delta;
                    ts[which] = Tensor::new(data, ts[which].shape());
                    loss(&ts[0], &ts[1], &ts[2])
                };
                let numeric = (bump(eps) - bump(-eps)) / (2.0 * f64::from(eps));
                let a = f64::from(analytic.data()[idx]);
                assert!(
                    (a - numeric).abs() < 2e-3 * (1.0 + numeric.abs()),
                    "input {which} element {idx}: {a} vs {numeric}"
                );
            }
        }
    }

    #[test]
    fn packed_attention_matches_split_heads() {
        let mut rng = Rng::new(11);
        let (n, t, heads, d) = (2, 5, 3, 4);
        let qkv = Tensor::randn(&[n, t, 3 * heads * d], 0.0, 1.0, &mut rng);
        let grad = Tensor::randn(&[n, t, heads * d], 0.0, 1.0, &mut rng);
        let (out, lse) = qkv.packed_attention(heads, 0.5, true);
        let dqkv = qkv.packed_attention_backward(heads, &out, &lse, &grad, 0.5, true);
        // Reference: explicit split, attention, merge.
        let part = |i: usize| {
            qkv.narrow(-1, i * heads * d, heads * d)
                .reshape(&[n, t, heads, d])
                .permute(&[0, 2, 1, 3])
        };
        let (q, k, v) = (part(0), part(1), part(2));
        let (o, l) = q.attention(&k, &v, 0.5, true);
        let o = o.permute(&[0, 2, 1, 3]).reshape(&[n, t, heads * d]);
        assert_eq!(out.data(), o.data());
        assert_eq!(lse.data(), l.data());
        let g = grad.reshape(&[n, t, heads, d]).permute(&[0, 2, 1, 3]);
        let (dq, dk, dv) = q.attention_backward(
            &k,
            &v,
            &o.reshape(&[n, t, heads, d]).permute(&[0, 2, 1, 3]),
            &l,
            &g,
            0.5,
            true,
        );
        let m = |x: &Tensor| x.permute(&[0, 2, 1, 3]).reshape(&[n, t, heads * d]);
        let want = Tensor::concat(&[&m(&dq), &m(&dk), &m(&dv)], -1);
        assert_eq!(dqkv.shape(), qkv.shape());
        assert_eq!(dqkv.data(), want.data());
    }
}
