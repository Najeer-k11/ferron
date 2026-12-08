//! Differentiable building blocks for neural networks: convolution,
//! pooling, slicing and concatenation.

use ferron_tensor::{Tensor, Window2d, normalize_axis};

use crate::Var;

impl Var {
    /// Unfolds sliding windows into columns (`[N,C,H,W]` → `[N,C·kh·kw,L]`).
    pub fn im2col(&self, win: Window2d) -> Var {
        let input_shape = self.shape();
        let value = self.value().im2col(win);
        self.unary("im2col", value, move |g, _, _| g.col2im(&input_shape, win))
    }

    /// 2-d convolution (strictly, cross-correlation) of an NCHW input with
    /// `weight` of shape `[out_channels, in_channels, kh, kw]` and an
    /// optional `bias` of shape `[out_channels]`.
    pub fn conv2d(
        &self,
        weight: &Var,
        bias: Option<&Var>,
        stride: (usize, usize),
        padding: (usize, usize),
    ) -> Var {
        let (xs, ws) = (self.shape(), weight.shape());
        assert_eq!(xs.len(), 4, "conv2d input must be NCHW, got {xs:?}");
        assert_eq!(
            ws.len(),
            4,
            "conv2d weight must be [O, C, kh, kw], got {ws:?}"
        );
        assert_eq!(
            xs[1], ws[1],
            "conv2d: input has {} channels but weight expects {}",
            xs[1], ws[1]
        );
        let (o, c, kh, kw) = (ws[0], ws[1], ws[2], ws[3]);
        let win = Window2d::new((kh, kw), stride, padding);
        let (oh, ow) = win.output_hw(xs[2], xs[3]);

        // [O, C·kh·kw] @ [N, C·kh·kw, OH·OW] → [N, O, OH·OW]
        let out = weight
            .reshape(&[o, c * kh * kw])
            .matmul(&self.im2col(win))
            .reshape(&[xs[0], o, oh, ow]);
        match bias {
            Some(b) => out.add(&b.reshape(&[o, 1, 1])),
            None => out,
        }
    }

    /// Max pooling; gradients flow only to the winning input of each window.
    pub fn max_pool2d(&self, win: Window2d) -> Var {
        let (value, winners) = self.value().max_pool2d(win);
        self.unary("max_pool2d", value, move |g, x, _| {
            g.max_pool2d_backward(x, &winners, win)
        })
    }

    /// Average pooling (zero padding counts toward the average).
    pub fn avg_pool2d(&self, win: Window2d) -> Var {
        let s = self.shape();
        assert_eq!(s.len(), 4, "avg_pool2d input must be NCHW, got {s:?}");
        let (n, c) = (s[0], s[1]);
        let (oh, ow) = win.output_hw(s[2], s[3]);
        let k = win.kernel.0 * win.kernel.1;
        self.im2col(win)
            .reshape(&[n, c, k, oh * ow])
            .mean_axis(2, false)
            .reshape(&[n, c, oh, ow])
    }

    /// The slice `start..start + len` along `axis`.
    pub fn narrow(&self, axis: isize, start: usize, len: usize) -> Var {
        let ax = normalize_axis(axis, self.value().ndim());
        let value = self.value().narrow(axis, start, len);
        self.unary("narrow", value, move |g, x, _| {
            // Zero-pad the gradient back to the full extent of the axis.
            g.pad_axis(ax as isize, start, x.shape()[ax] - start - len)
        })
    }

    /// Joins `vars` along an existing `axis`.
    pub fn concat(vars: &[Var], axis: isize) -> Var {
        let values: Vec<Tensor> = vars.iter().map(|v| v.value().clone()).collect();
        let refs: Vec<&Tensor> = values.iter().collect();
        let value = Tensor::concat(&refs, axis);
        let sizes: Vec<usize> = {
            let ax = normalize_axis(axis, value.ndim());
            values.iter().map(|t| t.shape()[ax]).collect()
        };
        Var::from_op("concat", value, vars.to_vec(), move |g, parents, _| {
            let mut start = 0;
            parents
                .iter()
                .zip(&sizes)
                .map(|(p, &len)| {
                    let grad = p.requires_grad().then(|| g.narrow(axis, start, len));
                    start += len;
                    grad
                })
                .collect()
        })
    }

    /// Stacks equally shaped `vars` along a new `axis`.
    pub fn stack(vars: &[Var], axis: usize) -> Var {
        let expanded: Vec<Var> = vars
            .iter()
            .map(|v| {
                let mut shape = v.shape();
                shape.insert(axis, 1);
                v.reshape(&shape)
            })
            .collect();
        Var::concat(&expanded, axis as isize)
    }
}
