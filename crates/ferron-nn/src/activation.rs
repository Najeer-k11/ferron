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
