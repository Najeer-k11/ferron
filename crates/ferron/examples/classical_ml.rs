//! Classical machine learning on synthetic data: regression, classification,
//! clustering and dimensionality reduction — no neural networks involved.
//!
//! cargo run --release --example classical_ml

use ferron::data::{StandardScaler, train_test_split};
use ferron::ml::metrics::{accuracy_score, r2_score};
use ferron::ml::{
    DecisionTreeClassifier, KMeans, KNeighborsClassifier, LinearRegression, LogisticRegression, Pca,
};
use ferron::prelude::*;

/// Two interleaved half-moons — a classic non-linear classification task.
fn moons(n: usize, noise: f32, rng: &mut Rng) -> (Tensor, Vec<usize>) {
    let mut xs = Vec::with_capacity(2 * n);
    let mut ys = Vec::with_capacity(n);
    for i in 0..n {
        let class = i % 2;
        let t = rng.uniform(0.0, std::f32::consts::PI);
        let (x, y) = if class == 0 {
            (t.cos(), t.sin())
        } else {
            (1.0 - t.cos(), 0.5 - t.sin())
        };
        xs.extend([x + noise * rng.normal(), y + noise * rng.normal()]);
        ys.push(class);
    }
    (Tensor::new(xs, &[n, 2]), ys)
}

fn split<T: Clone>(x: &Tensor, y: &[T], idx: &[usize]) -> (Tensor, Vec<T>) {
    (
        x.select_rows(idx),
        idx.iter().map(|&i| y[i].clone()).collect(),
    )
}

fn main() {
    let mut rng = Rng::new(42);

    println!("— regression: y = 3·x₀ − 2·x₁ + 0.5·x₂ + 1 + noise");
    let x = Tensor::randn(&[500, 3], 0.0, 1.0, &mut rng);
    let w = Tensor::from_slice(&[3.0, -2.0, 0.5], &[3, 1]);
    let y = x
        .matmul(&w)
        .squeeze(1)
        .add_scalar(1.0)
        .add(&Tensor::randn(&[500], 0.0, 0.3, &mut rng));
    let (train, test) = train_test_split(500, 0.2, &mut rng);
    let (xtr, xte) = (x.select_rows(&train), x.select_rows(&test));
    let (ytr, yte) = (y.select_rows(&train), y.select_rows(&test));
    let ols = LinearRegression::new().fit(&xtr, &ytr);
    println!(
        "  coefficients {:.3}  intercept {:.3}",
        ols.coef(),
        ols.intercept()
    );
    println!("  test R² = {:.4}", r2_score(&ols.predict(&xte), &yte));

    println!("\n— classification: two half-moons (non-linear boundary)");
    let (x, y) = moons(600, 0.15, &mut rng);
    let (train, test) = train_test_split(600, 0.25, &mut rng);
    let (xtr, ytr) = split(&x, &y, &train);
    let (xte, yte) = split(&x, &y, &test);
    let scaler = StandardScaler::fit(&xtr);
    let (xtr, xte) = (scaler.transform(&xtr), scaler.transform(&xte));

    let logistic = LogisticRegression::new().fit(&xtr, &ytr);
    let tree = DecisionTreeClassifier::new().max_depth(6).fit(&xtr, &ytr);
    let knn = KNeighborsClassifier::new(7).fit(&xtr, &ytr);
    println!(
        "  logistic regression  {:.1}%",
        100.0 * accuracy_score(&logistic.predict(&xte), &yte)
    );
    println!(
        "  decision tree (d≤6)  {:.1}%  (depth {})",
        100.0 * accuracy_score(&tree.predict(&xte), &yte),
        tree.depth()
    );
    println!(
        "  7-nearest neighbours {:.1}%",
        100.0 * accuracy_score(&knn.predict(&xte), &yte)
    );

    println!("\n— clustering: k-means on 4 Gaussian blobs");
    let centres = [(-4.0, -4.0), (4.0, -4.0), (-4.0, 4.0), (4.0, 4.0)];
    let mut pts = Vec::new();
    for &(cx, cy) in &centres {
        for _ in 0..100 {
            pts.extend([cx + rng.normal(), cy + rng.normal()]);
        }
    }
    let blobs = Tensor::new(pts, &[400, 2]);
    for k in 2..=6 {
        let km = KMeans::new(k).fit(&blobs, &mut rng);
        println!(
            "  k = {k}: inertia {:>8.1}  ({} iterations)",
            km.inertia(),
            km.iterations()
        );
    }
    println!("  (the elbow at k = 4 matches the 4 true clusters)");

    println!("\n— PCA: 10-d data that really lives on a 2-d plane");
    let latent = Tensor::randn(&[300, 2], 0.0, 1.0, &mut rng);
    let mixing = Tensor::randn(&[2, 10], 0.0, 1.0, &mut rng);
    let data = latent
        .matmul(&mixing)
        .add(&Tensor::randn(&[300, 10], 0.0, 0.05, &mut rng));
    let pca = Pca::new(4).fit(&data);
    println!(
        "  explained variance ratio of top 4 components: {:.4}",
        pca.explained_variance_ratio()
    );
}
