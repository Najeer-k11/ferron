use ferron_tensor::{Rng, Tensor};

use crate::{dims, squared_distances};

/// k-means clustering (Lloyd's algorithm) with k-means++ seeding
/// (Arthur & Vassilvitskii, 2007).
#[derive(Clone, Debug)]
pub struct KMeans {
    k: usize,
    n_init: usize,
    max_iter: usize,
    tol: f32,
    centroids: Option<Tensor>,
    inertia: f32,
    iterations: usize,
}

impl KMeans {
    /// `k` clusters, best of 10 restarts, up to 300 iterations each.
    pub fn new(k: usize) -> Self {
        assert!(k > 0, "k must be positive");
        Self {
            k,
            n_init: 10,
            max_iter: 300,
            tol: 1e-6,
            centroids: None,
            inertia: f32::NAN,
            iterations: 0,
        }
    }

    /// Number of independent restarts; the lowest-inertia result is kept.
    /// Restarts guard against poor local minima.
    pub fn n_init(mut self, n_init: usize) -> Self {
        assert!(n_init > 0, "n_init must be positive");
        self.n_init = n_init;
        self
    }

    /// Iteration limit per restart.
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Stop once no centroid moves more than `tol` (squared distance).
    pub fn tol(mut self, tol: f32) -> Self {
        self.tol = tol;
        self
    }

    /// Clusters `x` (`[n, d]`), keeping the best of `n_init` restarts.
    pub fn fit(mut self, x: &Tensor, rng: &mut Rng) -> Self {
        let (n, _) = dims(x, "KMeans");
        assert!(n >= self.k, "need at least k = {} samples, got {n}", self.k);
        let mut best: Option<(f32, Tensor, usize)> = None;
        for _ in 0..self.n_init {
            let (centroids, iterations) = self.lloyd(x, self.init_plus_plus(x, rng));
            let inertia = squared_distances(x, &centroids)
                .min_axis(1, false)
                .sum_all();
            if best.as_ref().is_none_or(|(b, _, _)| inertia < *b) {
                best = Some((inertia, centroids, iterations));
            }
        }
        let (inertia, centroids, iterations) = best.expect("n_init >= 1");
        self.inertia = inertia;
        self.iterations = iterations;
        self.centroids = Some(centroids);
        self
    }

    /// Lloyd's iterations from initial `centroids`; returns the final
    /// centroids and the number of iterations run.
    fn lloyd(&self, x: &Tensor, mut centroids: Tensor) -> (Tensor, usize) {
        let d = x.shape()[1];
        let mut iterations = 0;
        for iter in 1..=self.max_iter {
            iterations = iter;
            let labels = squared_distances(x, &centroids).argmin_axis(-1);
            let mut sums = vec![0.0f64; self.k * d];
            let mut counts = vec![0usize; self.k];
            for (row, &c) in x.data().chunks(d).zip(&labels) {
                counts[c] += 1;
                for (s, &v) in sums[c * d..(c + 1) * d].iter_mut().zip(row) {
                    *s += v as f64;
                }
            }
            let mut next = centroids.clone();
            for c in 0..self.k {
                // An empty cluster keeps its previous centroid.
                if counts[c] > 0 {
                    for j in 0..d {
                        next.set(&[c, j], (sums[c * d + j] / counts[c] as f64) as f32);
                    }
                }
            }
            let shift = next
                .sub(&centroids)
                .map(|v| v * v)
                .sum_axis(1, false)
                .max_all();
            centroids = next;
            if shift <= self.tol {
                break;
            }
        }
        (centroids, iterations)
    }

    /// k-means++: each new centre is drawn with probability proportional to
    /// its squared distance from the nearest existing centre.
    fn init_plus_plus(&self, x: &Tensor, rng: &mut Rng) -> Tensor {
        let n = x.shape()[0];
        let mut chosen = vec![rng.below(n)];
        let mut nearest = squared_distances(x, &x.select_rows(&chosen)).into_vec();
        while chosen.len() < self.k {
            let total: f64 = nearest.iter().map(|&v| v as f64).sum();
            let next = if total <= 0.0 {
                rng.below(n) // all points coincide with centres
            } else {
                let mut target = rng.next_f64() * total;
                nearest
                    .iter()
                    .position(|&v| {
                        target -= v as f64;
                        target <= 0.0
                    })
                    .unwrap_or(n - 1)
            };
            chosen.push(next);
            let d = squared_distances(x, &x.select_rows(&[next]));
            for (m, &v) in nearest.iter_mut().zip(d.data()) {
                *m = m.min(v);
            }
        }
        x.select_rows(&chosen)
    }

    /// Cluster centres, `[k, d]`.
    pub fn centroids(&self) -> &Tensor {
        self.centroids.as_ref().expect("model is not fitted")
    }

    /// Sum of squared distances from each sample to its centre.
    pub fn inertia(&self) -> f32 {
        self.inertia
    }

    /// Lloyd iterations performed by the best restart.
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Index of the nearest centre for each row of `x`.
    pub fn predict(&self, x: &Tensor) -> Vec<usize> {
        squared_distances(x, self.centroids()).argmin_axis(-1)
    }
}
