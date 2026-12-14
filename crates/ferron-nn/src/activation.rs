use ferron_autograd::Var;

use crate::Module;

macro_rules! activation {
    ($(#[$doc:meta])* $name:ident, $method:ident) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, Default)]
        pub struct $name;

        impl Module for $name {
            fn forward(&self, input: &Var) -> Var {
                input.$method()
            }
        }
    };
}

activation!(
    /// Rectified linear unit, `max(x, 0)`.
    ReLU, relu
);
activation!(
    /// Logistic sigmoid, `1 / (1 + e^-x)`.
    Sigmoid, sigmoid
);
activation!(
    /// Hyperbolic tangent.
    Tanh, tanh
);
activation!(
    /// Gaussian error linear unit, tanh approximation (as in GPT-2 and BERT).
    GELU, gelu
);

/// `gelu(x + bias)`, the bias (the size of `x`'s last dimension) broadcast
/// over the rows: a linear layer's bias add and its GELU as one operation
/// each way (see [`Tensor::bias_gelu`](ferron_tensor::Tensor::bias_gelu)).
pub fn bias_gelu(x: &Var, bias: &Var) -> Var {
    let out = x.value().bias_gelu(&bias.value());
    Var::from_op(
        "bias_gelu",
        out,
        vec![x.clone(), bias.clone()],
        |g, p, _| {
            let (dx, db) = p[0].value().bias_gelu_backward(&p[1].value(), g);
            vec![Some(dx), Some(db)]
        },
    )
}
