//! # Ferron — machine intelligence, forged in Rust.
//!
//! Machine learning built from scratch: no BLAS, no `rand`, no external
//! crates — every tensor kernel, gradient rule and optimizer is written here.
//!
//! | Layer      | Crate             | What it gives you                                   |
//! |------------|-------------------|-----------------------------------------------------|
//! | [`tensor`] | `ferron-tensor`   | n-d `f32` tensors, broadcasting, matmul, PRNG       |
//! | [`autograd`]| `ferron-autograd`| reverse-mode autodiff, `no_grad`, gradient checking |
//! | [`nn`]     | `ferron-nn`       | layers (dense, conv, recurrent, attention), losses  |
//! | [`optim`]  | `ferron-optim`    | SGD, Adam/AdamW, RMSprop, LR schedules, clipping    |
//! | [`data`]   | `ferron-data`     | `Dataset`, `DataLoader`, IDX/MNIST & CSV readers    |
//! | [`ml`]     | `ferron-ml`       | linear models, k-means, PCA, trees, k-NN            |
//! | [`plot`]   | `ferron-plot`     | training history, line charts, heatmaps (SVG/HTML)  |
//! | [`text`]   | `ferron-text`     | byte-level BPE tokenizer (GPT-2 compatible)         |
//! | [`models`] | `ferron-models`   | GPT-2, loadable from pretrained safetensors         |
//!
//! ```
//! use ferron::prelude::*;
//!
//! let mut rng = Rng::new(0);
//! let model = Sequential::new()
//!     .add(Linear::new(2, 16, &mut rng))
//!     .add(ReLU)
//!     .add(Linear::new(16, 1, &mut rng));
//! let mut opt = Adam::new(model.parameters(), 1e-2);
//!
//! let x = Var::constant(Tensor::randn(&[32, 2], 0.0, 1.0, &mut rng));
//! let y = Var::constant(Tensor::zeros(&[32, 1]));
//!
//! opt.zero_grad();
//! let loss = loss::mse_loss(&model.forward(&x), &y);
//! loss.backward();
//! opt.step();
//! ```

pub use ferron_autograd as autograd;
pub use ferron_cuda as cuda;
pub use ferron_data as data;
pub use ferron_ml as ml;
pub use ferron_models as models;
pub use ferron_nn as nn;
pub use ferron_optim as optim;
pub use ferron_plot as plot;
pub use ferron_tensor as tensor;
pub use ferron_text as text;

pub use ferron_autograd::Var;
pub use ferron_tensor::{Rng, Tensor};

/// Everything needed for a typical training loop.
pub mod prelude {
    pub use ferron_autograd::{Var, no_grad};
    pub use ferron_data::{DataLoader, Dataset, TensorDataset, labels};
    pub use ferron_nn::{
        AvgPool2d, BatchNorm, Conv2d, Dropout, Embedding, Flatten, GELU, LayerNorm, Linear, Lstm,
        MaxPool2d, Module, MultiHeadAttention, ReLU, Rnn, Sequential, Sigmoid, Tanh,
        TransformerBlock, TransformerDecoderBlock, init, loss, metrics,
    };
    pub use ferron_optim::schedule::{CosineAnnealing, LrSchedule, StepDecay, Warmup};
    pub use ferron_optim::{Adam, Optimizer, RmsProp, Sgd, clip_grad_norm};
    pub use ferron_tensor::{Rng, Tensor};
}
