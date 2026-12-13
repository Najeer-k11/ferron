//! Loss functions. Each returns a scalar [`Var`] ready for `backward()`.

use ferron_autograd::Var;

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

    for &t in targets {
        assert!(t < c, "target class {t} out of range for {c} classes");
    }
    let picked: Vec<usize> = targets
        .iter()
        .enumerate()
        .map(|(i, &t)| i * c + t)
        .collect();
    sum_picked_log_probs(logits, &picked).mul_scalar(-1.0 / n as f32)
}

/// `Σ log_softmax(logits)[k]` over flat positions `k = row · classes +
/// target`. The targets' log-probabilities are gathered as one-element
/// rows, so nothing of the size of the logits is built on the host (a
/// one-hot matrix for a 16k vocabulary and 2k positions would be 134 MB per
/// batch) and on a GPU the work stays there; the gradient scatters back.
fn sum_picked_log_probs(logits: &Var, picked: &[usize]) -> Var {
    let shape = logits.shape();
    logits
        .log_softmax(-1)
        .reshape(&[shape[0] * shape[1], 1])
        .select_rows(picked)
        .sum()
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
    let mut picked = Vec::with_capacity(n);
    for (i, &t) in targets.iter().enumerate() {
        if t == ignore {
            continue;
        }
        assert!(t < c, "target class {t} out of range for {c} classes");
        picked.push(i * c + t);
    }
    if picked.is_empty() {
        // Zero, still connected to the graph (with zero gradients).
        return logits.sum().mul_scalar(0.0);
    }
    sum_picked_log_probs(logits, &picked).mul_scalar(-1.0 / picked.len() as f32)
}

/// Binary cross-entropy between probabilities in `(0, 1)` (e.g. a sigmoid
/// output) and 0/1 `targets` of the same shape.
pub fn binary_cross_entropy(probs: &Var, targets: &Var) -> Var {
    const EPS: f32 = 1e-7;
    let pos = targets.mul(&probs.add_scalar(EPS).ln());
    let neg = (1.0 - targets).mul(&(1.0 + EPS - probs).ln());
    pos.add(&neg).mean().neg()
}
