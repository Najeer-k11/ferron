use ferron_autograd::Var;
use ferron_tensor::{Rng, Tensor};

use crate::{Module, init};

/// Fully connected layer: `y = x · W + b`.
///
/// `W` has shape `[in_features, out_features]` (so no transpose is needed in
/// the forward pass) and `b` has shape `[out_features]`. Inputs of shape
/// `[…, in_features]` map to `[…, out_features]`.
pub struct Linear {
    /// Weight matrix, `[in_features, out_features]`.
    pub weight: Var,
    /// Optional bias, `[out_features]`.
    pub bias: Option<Var>,
}

impl Linear {
    /// He-initialized weights and zero bias.
    pub fn new(in_features: usize, out_features: usize, rng: &mut Rng) -> Self {
        let w = init::kaiming_uniform(&[in_features, out_features], in_features, rng);
        Self::from_tensors(w, Some(Tensor::zeros(&[out_features])))
    }

    /// He-initialized weights and no bias.
    pub fn without_bias(in_features: usize, out_features: usize, rng: &mut Rng) -> Self {
        let w = init::kaiming_uniform(&[in_features, out_features], in_features, rng);
        Self::from_tensors(w, None)
    }

    /// Builds the layer from explicit tensors.
    ///
    /// # Panics
    /// If `weight` is not 2-d or `bias` does not have shape `[out_features]`.
    pub fn from_tensors(weight: Tensor, bias: Option<Tensor>) -> Self {
        assert_eq!(
            weight.ndim(),
            2,
            "Linear weight must be 2-d, got {:?}",
            weight.shape()
        );
        if let Some(b) = &bias {
            assert_eq!(
                b.shape(),
                &[weight.shape()[1]],
                "Linear bias must have shape [out_features]"
            );
        }
        Self {
            weight: Var::parameter(weight),
            bias: bias.map(Var::parameter),
        }
    }

    /// Input width.
    pub fn in_features(&self) -> usize {
        self.weight.value().shape()[0]
    }

    /// Output width.
    pub fn out_features(&self) -> usize {
        self.weight.value().shape()[1]
    }
}

impl Linear {
    /// `gelu(self.forward(input))`, with the bias add fused into the GELU.
    pub fn forward_gelu(&self, input: &Var) -> Var {
        let y = flat_matmul(input, &self.weight, false);
        match &self.bias {
            Some(b) => crate::bias_gelu(&y, b),
            None => y.gelu(),
        }
    }
}

impl Module for Linear {
    fn forward(&self, input: &Var) -> Var {
        let y = flat_matmul(input, &self.weight, false);
        match &self.bias {
            Some(b) => y.add(b),
            None => y,
        }
    }

    fn parameters(&self) -> Vec<Var> {
        std::iter::once(self.weight.clone())
            .chain(self.bias.clone())
            .collect()
    }
}

/// `x · W` (or `x · Wᵀ` with `transposed`) for `x` `[…, k]` and a 2-d `W`,
/// with the leading dimensions of `x` flattened into one: a single matrix
/// product whose weight gradient is one product too, rather than one per
/// leading index followed by a sum.
pub fn flat_matmul(x: &Var, w: &Var, transposed: bool) -> Var {
    let shape = x.shape();
    let k = *shape.last().expect("matmul input needs dimensions");
    let flat = if shape.len() > 2 {
        x.reshape(&[shape[..shape.len() - 1].iter().product(), k])
    } else {
        x.clone()
    };
    let y = if transposed {
        flat.matmul_nt(w)
    } else {
        flat.matmul(w)
    };
    if shape.len() > 2 {
        let mut out = shape[..shape.len() - 1].to_vec();
        out.push(y.shape()[1]);
        y.reshape(&out)
    } else {
        y
    }
}
