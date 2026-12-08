//! Saving and loading model state (parameters and buffers).
//!
//! ```no_run
//! use ferron_nn::{Linear, Module, serialize};
//! use ferron_tensor::Rng;
//!
//! let model = Linear::new(4, 2, &mut Rng::new(0));
//! serialize::save(&model, "model.ferron")?;
//!
//! let restored = Linear::new(4, 2, &mut Rng::new(1));
//! serialize::load(&restored, "model.ferron")?;
//! # Ok::<(), std::io::Error>(())
//! ```
//!
//! State is stored positionally (the order of [`Module::state`]), so load
//! into a model built with the same architecture.

use std::io;
use std::path::Path;

use ferron_tensor::{Tensor, io as tensor_io};

use crate::Module;

/// Copies of every state tensor, in [`Module::state`] order.
pub fn state_dict<M: Module + ?Sized>(module: &M) -> Vec<Tensor> {
    module.state().iter().map(|v| v.value().clone()).collect()
}

/// Restores state tensors, checking count and shapes first so a mismatch
/// leaves the model untouched.
pub fn load_state_dict<M: Module + ?Sized>(module: &M, state: Vec<Tensor>) -> io::Result<()> {
    let vars = module.state();
    if vars.len() != state.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "model has {} state tensors but the checkpoint has {}",
                vars.len(),
                state.len()
            ),
        ));
    }
    for (i, (v, t)) in vars.iter().zip(&state).enumerate() {
        if v.value().shape() != t.shape() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "state tensor {i}: model expects shape {:?}, checkpoint has {:?}",
                    v.value().shape(),
                    t.shape()
                ),
            ));
        }
    }
    for (v, t) in vars.iter().zip(state) {
        v.set_value(t);
    }
    Ok(())
}

/// Saves a module's parameters and buffers to `path`.
pub fn save<M: Module + ?Sized>(module: &M, path: impl AsRef<Path>) -> io::Result<()> {
    tensor_io::save_tensors(path, &state_dict(module))
}

/// Loads parameters and buffers saved by [`save`] into `module`.
pub fn load<M: Module + ?Sized>(module: &M, path: impl AsRef<Path>) -> io::Result<()> {
    load_state_dict(module, tensor_io::load_tensors(path)?)
}
