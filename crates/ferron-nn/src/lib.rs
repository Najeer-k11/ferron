//! # ferron-nn
//!
//! Neural network building blocks on top of `ferron-autograd`: the
//! [`Module`] trait, layers, activations, losses, initializers and metrics.

mod activation;
mod attention;
mod conv;
pub mod init;
mod linear;
pub mod loss;
mod memory;
pub mod metrics;
mod module;
mod recurrent;
mod regularization;
mod sequential;
pub mod serialize;

pub use activation::{GELU, ReLU, Sigmoid, Tanh, bias_gelu};
pub use attention::{
    MultiHeadAttention, TransformerBlock, TransformerDecoderBlock, attention, causal_mask,
    packed_attention, padding_mask, scaled_dot_product_attention,
};
pub use conv::{AvgPool2d, Conv2d, Flatten, MaxPool2d};
pub use linear::{Linear, flat_matmul};
pub use memory::ProductKeyMemory;
pub use module::Module;
pub use recurrent::{Embedding, Lstm, Rnn};
pub use regularization::{BatchNorm, Dropout, LayerNorm};
pub use sequential::Sequential;
