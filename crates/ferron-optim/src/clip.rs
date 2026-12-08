//! Gradient clipping, applied after `backward()` and before `step()`.

use ferron_autograd::Var;
use ferron_tensor::Tensor;

/// Rescales all gradients together so their combined L2 norm is at most
/// `max_norm`. Returns the norm *before* clipping (useful for monitoring).
///
/// On a GPU the work stays on the device; reading the returned norm is the
/// one synchronization. Use [`clip_grad_norm_tensor`] to avoid even that.
pub fn clip_grad_norm(params: &[Var], max_norm: f32) -> f32 {
    clip_grad_norm_tensor(params, max_norm).map_or(0.0, |norm| norm.item())
}

/// [`clip_grad_norm`] returning the pre-clipping norm as a scalar tensor on
/// the gradients' device (`None` if no parameter has a gradient), so a
/// training loop on a GPU never waits for it.
pub fn clip_grad_norm_tensor(params: &[Var], max_norm: f32) -> Option<Tensor> {
    let mut total: Option<Tensor> = None;
    for p in params {
        if let Some(g) = p.grad_ref().as_ref() {
            let sq = g.mul(g).sum_to_shape(&[]);
            total = Some(match total {
                Some(t) => t.add(&sq),
                None => sq,
            });
        }
    }
    let norm = total?.sqrt();
    // scale = min(1, max_norm / (norm + ε)), computed where the norm lives;
    // multiplying by exactly 1 leaves unclipped gradients unchanged.
    let scale = Tensor::full_like(&norm, max_norm)
        .div(&norm.add_scalar(1e-6))
        .clamp(0.0, 1.0);
    for p in params {
        let mut grad = p.grad_mut();
        if let Some(g) = grad.as_mut() {
            *g = g.mul(&scale);
        }
    }
    Some(norm)
}

/// Clamps every gradient element into `[-clip, clip]`.
pub fn clip_grad_value(params: &[Var], clip: f32) {
    for p in params {
        let mut grad = p.grad_mut();
        if let Some(g) = grad.as_mut() {
            *g = g.clamp(-clip, clip);
        }
    }
}
