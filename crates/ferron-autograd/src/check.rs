//! Numerical gradient checking — verify any differentiable function
//! (including your own custom ops) against central finite differences.

use ferron_tensor::Tensor;

use crate::{Var, no_grad};

/// Compares autograd gradients of `f` with central finite differences.
///
/// `f` receives one [`Var`] per entry of `inputs`. If its output has more
/// than one element it is summed. An element fails when
/// `|analytic − numeric| > tol · (1 + |numeric|)`.
///
/// Returns a description of the first mismatch.
pub fn gradcheck<F>(f: F, inputs: &[Tensor], eps: f32, tol: f32) -> Result<(), String>
where
    F: Fn(&[Var]) -> Var,
{
    let scalar = |v: Var| if v.value().numel() == 1 { v } else { v.sum() };

    let vars: Vec<Var> = inputs.iter().cloned().map(Var::parameter).collect();
    let out = scalar(f(&vars));
    out.backward();

    let eval = |input: usize, element: usize, delta: f32| -> f32 {
        let perturbed: Vec<Var> = inputs
            .iter()
            .enumerate()
            .map(|(k, t)| {
                let mut t = t.clone();
                if k == input {
                    t.data_mut()[element] += delta;
                }
                Var::constant(t)
            })
            .collect();
        no_grad(|| f(&perturbed)).value().sum_all()
    };

    for (i, input) in inputs.iter().enumerate() {
        let analytic = vars[i]
            .grad()
            .unwrap_or_else(|| Tensor::zeros(input.shape()));
        for j in 0..input.numel() {
            let numeric = (eval(i, j, eps) - eval(i, j, -eps)) / (2.0 * eps);
            let a = analytic.data()[j];
            let err = (a - numeric).abs();
            if err.is_nan() || err > tol * (1.0 + numeric.abs()) {
                return Err(format!(
                    "input {i}, element {j}: autograd gives {a}, finite differences give {numeric}"
                ));
            }
        }
    }
    Ok(())
}
