//! Dense linear algebra for small and medium matrices. Computations run in
//! `f64` internally for stability and return `f32` tensors.

use crate::tensor::Tensor;

fn square(a: &Tensor, op: &str) -> usize {
    assert!(
        a.ndim() == 2 && a.shape()[0] == a.shape()[1],
        "{op} needs a square matrix, got shape {:?}",
        a.shape()
    );
    a.shape()[0]
}

fn to_f64(t: &Tensor) -> Vec<f64> {
    t.data().iter().map(|&v| v as f64).collect()
}

fn to_tensor(v: &[f64], shape: &[usize]) -> Tensor {
    Tensor::new(v.iter().map(|&x| x as f32).collect(), shape)
}

/// Solves `A · X = B` by Gaussian elimination with partial pivoting.
///
/// `a` is `[n, n]`; `b` is `[n]` or `[n, k]` (several right-hand sides).
/// Returns `None` if `A` is singular (to working precision).
pub fn solve(a: &Tensor, b: &Tensor) -> Option<Tensor> {
    let n = square(a, "solve");
    assert!(
        (b.ndim() == 1 || b.ndim() == 2) && b.shape()[0] == n,
        "solve: right-hand side shape {:?} does not match {n}×{n}",
        b.shape()
    );
    let k = if b.ndim() == 1 { 1 } else { b.shape()[1] };
    let mut m = to_f64(a);
    let mut x = to_f64(b);
    let scale = m
        .iter()
        .fold(0.0f64, |acc, v| acc.max(v.abs()))
        .max(f64::MIN_POSITIVE);

    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| m[i * n + col].abs().total_cmp(&m[j * n + col].abs()))
            .expect("non-empty range");
        if m[pivot * n + col].abs() <= 1e-12 * scale {
            return None;
        }
        if pivot != col {
            for j in 0..n {
                m.swap(col * n + j, pivot * n + j);
            }
            for j in 0..k {
                x.swap(col * k + j, pivot * k + j);
            }
        }
        let diag = m[col * n + col];
        for row in col + 1..n {
            let factor = m[row * n + col] / diag;
            if factor == 0.0 {
                continue;
            }
            for j in col..n {
                m[row * n + j] -= factor * m[col * n + j];
            }
            for j in 0..k {
                x[row * k + j] -= factor * x[col * k + j];
            }
        }
    }
    // Back substitution.
    for col in (0..n).rev() {
        let diag = m[col * n + col];
        for j in 0..k {
            let mut v = x[col * k + j];
            for c in col + 1..n {
                v -= m[col * n + c] * x[c * k + j];
            }
            x[col * k + j] = v / diag;
        }
    }
    Some(to_tensor(&x, b.shape()))
}

/// The inverse of a square matrix, or `None` if it is singular.
pub fn inverse(a: &Tensor) -> Option<Tensor> {
    solve(a, &Tensor::eye(square(a, "inverse")))
}

/// Cholesky factor `L` (lower triangular, `A = L·Lᵀ`) of a symmetric
/// positive-definite matrix, or `None` if `A` is not positive definite.
pub fn cholesky(a: &Tensor) -> Option<Tensor> {
    let n = square(a, "cholesky");
    let m = to_f64(a);
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let dot: f64 = (0..j).map(|p| l[i * n + p] * l[j * n + p]).sum();
            if i == j {
                let d = m[i * n + i] - dot;
                if d <= 0.0 {
                    return None;
                }
                l[i * n + i] = d.sqrt();
            } else {
                l[i * n + j] = (m[i * n + j] - dot) / l[j * n + j];
            }
        }
    }
    Some(to_tensor(&l, &[n, n]))
}

/// Eigen-decomposition of a symmetric matrix by the cyclic Jacobi method.
///
/// Returns `(eigenvalues [n], eigenvectors [n, n])`, sorted by descending
/// eigenvalue; eigenvector `i` is **column** `i`. Only the matrix's
/// symmetric part is used.
pub fn eigh(a: &Tensor) -> (Tensor, Tensor) {
    let n = square(a, "eigh");
    let src = to_f64(a);
    // Symmetrize to be robust to round-off in the input.
    let mut m: Vec<f64> = (0..n * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            0.5 * (src[i * n + j] + src[j * n + i])
        })
        .collect();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let norm: f64 = m.iter().map(|x| x * x).sum::<f64>().max(f64::MIN_POSITIVE);
    for _sweep in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
            .map(|(i, j)| m[i * n + j] * m[i * n + j])
            .sum();
        if off <= 1e-24 * norm {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = m[p * n + q];
                if apq.abs() <= f64::MIN_POSITIVE {
                    continue;
                }
                // Rotation angle that zeroes m[p][q].
                let theta = (m[q * n + q] - m[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (kp, kq) = (m[k * n + p], m[k * n + q]);
                    m[k * n + p] = c * kp - s * kq;
                    m[k * n + q] = s * kp + c * kq;
                }
                for k in 0..n {
                    let (pk, qk) = (m[p * n + k], m[q * n + k]);
                    m[p * n + k] = c * pk - s * qk;
                    m[q * n + k] = s * pk + c * qk;
                }
                for k in 0..n {
                    let (kp, kq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * kp - s * kq;
                    v[k * n + q] = s * kp + c * kq;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| m[j * n + j].total_cmp(&m[i * n + i]));
    let values: Vec<f64> = order.iter().map(|&i| m[i * n + i]).collect();
    let mut vectors = vec![0.0f64; n * n];
    for (new, &old) in order.iter().enumerate() {
        for k in 0..n {
            vectors[k * n + new] = v[k * n + old];
        }
    }
    (to_tensor(&values, &[n]), to_tensor(&vectors, &[n, n]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;

    fn spd(n: usize, rng: &mut Rng) -> Tensor {
        let x = Tensor::randn(&[n, n], 0.0, 1.0, rng);
        x.matmul(&x.t()).add(&Tensor::eye(n).mul_scalar(n as f32))
    }

    #[test]
    fn solve_and_inverse() {
        let mut rng = Rng::new(0);
        let a = Tensor::randn(&[6, 6], 0.0, 1.0, &mut rng);
        let x = Tensor::randn(&[6, 2], 0.0, 1.0, &mut rng);
        let b = a.matmul(&x);
        assert!(solve(&a, &b).unwrap().allclose(&x, 1e-3));
        assert!(
            a.matmul(&inverse(&a).unwrap())
                .allclose(&Tensor::eye(6), 1e-4)
        );
        let singular = Tensor::from_slice(&[1., 2., 2., 4.], &[2, 2]);
        assert!(solve(&singular, &Tensor::vector(&[1., 1.])).is_none());
    }

    #[test]
    fn cholesky_reconstructs() {
        let mut rng = Rng::new(1);
        let a = spd(5, &mut rng);
        let l = cholesky(&a).unwrap();
        assert!(l.matmul(&l.t()).allclose(&a, 1e-3));
        assert_eq!(l.at(&[0, 4]), 0.0);
        assert!(cholesky(&Tensor::from_slice(&[1., 2., 2., 1.], &[2, 2])).is_none());
    }

    #[test]
    fn eigh_diagonalizes() {
        let mut rng = Rng::new(2);
        let a = spd(7, &mut rng);
        let (w, v) = eigh(&a);
        // A·V = V·diag(w), V orthonormal, eigenvalues descending
        assert!(a.matmul(&v).allclose(&v.mul(&w), 1e-3));
        assert!(v.t().matmul(&v).allclose(&Tensor::eye(7), 1e-4));
        assert!(w.data().windows(2).all(|p| p[0] >= p[1]));

        let (w, _) = eigh(&Tensor::from_slice(&[2., 1., 1., 2.], &[2, 2]));
        assert!(w.allclose(&Tensor::vector(&[3., 1.]), 1e-5));
    }
}
