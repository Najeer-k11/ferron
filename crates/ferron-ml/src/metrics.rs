//! Evaluation metrics for classical models.

use ferron_tensor::Tensor;

/// Fraction of predictions equal to the true labels.
pub fn accuracy_score(predicted: &[usize], truth: &[usize]) -> f32 {
    assert_eq!(predicted.len(), truth.len(), "length mismatch");
    let correct = predicted.iter().zip(truth).filter(|(p, t)| p == t).count();
    correct as f32 / truth.len().max(1) as f32
}

/// `[classes, classes]` counts: row = true class, column = predicted class.
pub fn confusion_matrix(predicted: &[usize], truth: &[usize], classes: usize) -> Vec<Vec<usize>> {
    assert_eq!(predicted.len(), truth.len(), "length mismatch");
    let mut m = vec![vec![0; classes]; classes];
    for (&p, &t) in predicted.iter().zip(truth) {
        m[t][p] += 1;
    }
    m
}

/// Mean squared error.
pub fn mean_squared_error(predicted: &Tensor, truth: &Tensor) -> f32 {
    let d = predicted.sub(truth);
    d.mul(&d).mean_all()
}

/// Coefficient of determination: `1 − SS_res / SS_tot` (1 is perfect, 0
/// matches always predicting the mean).
pub fn r2_score(predicted: &Tensor, truth: &Tensor) -> f32 {
    let residual = predicted.sub(truth);
    let ss_res = residual.mul(&residual).sum_all();
    let centered = truth.sub(&truth.mean_axis(0, false));
    let ss_tot = centered.mul(&centered).sum_all();
    1.0 - ss_res / ss_tot.max(f32::MIN_POSITIVE)
}
