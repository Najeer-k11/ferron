//! Evaluation metrics.

use ferron_tensor::Tensor;

/// Fraction of rows whose highest-scoring class equals the target.
/// `scores` has shape `[batch, classes]` (logits or probabilities).
pub fn accuracy(scores: &Tensor, targets: &[usize]) -> f32 {
    let predicted = scores.argmax_axis(-1);
    assert_eq!(predicted.len(), targets.len(), "batch size mismatch");
    let correct = predicted
        .iter()
        .zip(targets)
        .filter(|(p, t)| p == t)
        .count();
    correct as f32 / targets.len() as f32
}

/// Fraction of binary predictions (`prob >= 0.5`) matching 0/1 targets.
pub fn binary_accuracy(probs: &Tensor, targets: &Tensor) -> f32 {
    assert_eq!(probs.shape(), targets.shape(), "shape mismatch");
    let correct = probs
        .data()
        .iter()
        .zip(targets.data())
        .filter(|&(&p, &t)| (p >= 0.5) == (t >= 0.5))
        .count();
    correct as f32 / probs.numel() as f32
}
