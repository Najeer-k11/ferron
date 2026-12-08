//! Loss functions. Each returns a scalar [`Var`] ready for `backward()`.

use ferron_autograd::Var;
use ferron_tensor::Tensor;

/// Mean squared error, `mean((pred − target)²)`.
pub fn mse_loss(pred: &Var, target: &Var) -> Var {
    let diff = pred.sub(target);
    diff.mul(&diff).mean()
}

/// Cross-entropy between raw `logits` of shape `[batch, classes]` and integer
/// class `targets`. Applies log-softmax internally, so do not put a softmax
/// layer at the end of the model.
///
/// # Panics
/// If `logits` is not 2-d, the batch sizes differ, or a target is out of range.
pub fn cross_entropy(logits: &Var, targets: &[usize]) -> Var {
    let shape = logits.shape();
    assert_eq!(
        shape.len(),
        2,
        "cross_entropy expects [batch, classes] logits, got {shape:?}"
    );
    let (n, c) = (shape[0], shape[1]);
    assert_eq!(
        targets.len(),
        n,
        "got {} targets for a batch of {n}",
        targets.len()
    );

    let mut one_hot = Tensor::zeros(&[n, c]);
    for (i, &t) in targets.iter().enumerate() {
        assert!(t < c, "target class {t} out of range for {c} classes");
        one_hot.data_mut()[i * c + t] = 1.0;
    }
    // Placed with the logits: uploaded once, then used forward and backward.
    let one_hot = one_hot.to_device_of(&logits.value());
    logits
        .log_softmax(-1)
        .mul(&Var::constant(one_hot))
        .sum()
        .mul_scalar(-1.0 / n as f32)
}

/// [`cross_entropy`] averaged only over the rows whose target is not
/// `ignore` (typically the padding id of variable-length sequences).
/// Returns 0 if every target is ignored.
///
/// # Panics
/// If `logits` is not 2-d, the batch sizes differ, or a kept target is out
/// of range.
pub fn cross_entropy_ignoring(logits: &Var, targets: &[usize], ignore: usize) -> Var {
    let shape = logits.shape();
    assert_eq!(
        shape.len(),
        2,
        "cross_entropy expects [batch, classes] logits, got {shape:?}"
    );
    let (n, c) = (shape[0], shape[1]);
    assert_eq!(
        targets.len(),
        n,
        "got {} targets for a batch of {n}",
        targets.len()
    );
    let mut one_hot = Tensor::zeros(&[n, c]);
    let mut kept = 0;
    for (i, &t) in targets.iter().enumerate() {
        if t == ignore {
            continue;
        }
        assert!(t < c, "target class {t} out of range for {c} classes");
        one_hot.data_mut()[i * c + t] = 1.0;
        kept += 1;
    }
    let one_hot = one_hot.to_device_of(&logits.value());
    logits
        .log_softmax(-1)
        .mul(&Var::constant(one_hot))
        .sum()
        .mul_scalar(-1.0 / kept.max(1) as f32)
}

/// Binary cross-entropy between probabilities in `(0, 1)` (e.g. a sigmoid
/// output) and 0/1 `targets` of the same shape.
pub fn binary_cross_entropy(probs: &Var, targets: &Var) -> Var {
    const EPS: f32 = 1e-7;
    let pos = targets.mul(&probs.add_scalar(EPS).ln());
    let neg = (1.0 - targets).mul(&(1.0 + EPS - probs).ln());
    pos.add(&neg).mean().neg()
}
