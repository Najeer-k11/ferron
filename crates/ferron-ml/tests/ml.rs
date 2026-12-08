use ferron_ml::metrics::{accuracy_score, confusion_matrix, mean_squared_error, r2_score};
use ferron_ml::{
    DecisionTreeClassifier, DecisionTreeRegressor, KMeans, KNeighborsClassifier, LinearRegression,
    LogisticRegression, Pca,
};
use ferron_tensor::{Rng, Tensor};

/// `per_class` Gaussian points around each centre; returns (x, labels).
fn blobs(
    centres: &[(f32, f32)],
    per_class: usize,
    spread: f32,
    rng: &mut Rng,
) -> (Tensor, Vec<usize>) {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (c, &(cx, cy)) in centres.iter().enumerate() {
        for _ in 0..per_class {
            xs.extend([cx + spread * rng.normal(), cy + spread * rng.normal()]);
            ys.push(c);
        }
    }
    (Tensor::new(xs, &[centres.len() * per_class, 2]), ys)
}

const CENTRES: [(f32, f32); 3] = [(-3.0, 0.0), (3.0, 0.0), (0.0, 4.0)];

#[test]
fn linear_regression_recovers_weights() {
    let mut rng = Rng::new(0);
    let x = Tensor::randn(&[200, 3], 0.0, 1.0, &mut rng);
    let w = Tensor::vector(&[2.0, -1.0, 0.5]);
    let noise = Tensor::randn(&[200], 0.0, 0.01, &mut rng);
    let y = x
        .matmul(&w.unsqueeze(1))
        .squeeze(1)
        .add_scalar(4.0)
        .add(&noise);

    let model = LinearRegression::new().fit(&x, &y);
    assert!(model.coef().allclose(&w, 1e-2));
    assert!((model.intercept().item() - 4.0).abs() < 1e-2);
    assert!(model.score(&x, &y) > 0.999);

    // ridge shrinks the weights
    let ridge = LinearRegression::ridge(500.0).fit(&x, &y);
    assert!(ridge.coef().abs().sum_all() < model.coef().abs().sum_all());

    // multi-output targets
    let y2 = Tensor::stack(&[&y, &y.mul_scalar(-1.0)], 1);
    let multi = LinearRegression::new().fit(&x, &y2);
    assert_eq!(multi.coef().shape(), &[3, 2]);
    assert!(multi.predict(&x).allclose(&y2, 0.05));
}

#[test]
fn logistic_regression_separates_blobs() {
    let mut rng = Rng::new(1);
    let (x, y) = blobs(&CENTRES, 60, 0.8, &mut rng);
    let model = LogisticRegression::new().fit(&x, &y);
    assert!(accuracy_score(&model.predict(&x), &y) > 0.97);
    let p = model.predict_proba(&x);
    assert!(p.sum_axis(-1, false).allclose(&Tensor::ones(&[180]), 1e-5));
}

#[test]
fn kmeans_finds_the_clusters() {
    let mut rng = Rng::new(2);
    let (x, truth) = blobs(&CENTRES, 50, 0.5, &mut rng);
    let km = KMeans::new(3).fit(&x, &mut rng);
    let found = km.predict(&x);
    // each true cluster maps onto a single found cluster
    for c in 0..3 {
        let ids: Vec<usize> = (0..150)
            .filter(|&i| truth[i] == c)
            .map(|i| found[i])
            .collect();
        assert!(ids.iter().all(|&id| id == ids[0]), "cluster {c} was split");
    }
    let mut centres: Vec<(i32, i32)> = km
        .centroids()
        .data()
        .chunks(2)
        .map(|c| (c[0].round() as i32, c[1].round() as i32))
        .collect();
    centres.sort();
    assert_eq!(centres, vec![(-3, 0), (0, 4), (3, 0)]);
    assert!(km.inertia() > 0.0);
}

#[test]
fn pca_finds_the_dominant_direction() {
    let mut rng = Rng::new(3);
    // points spread along (1, 1)/√2 with little noise
    let t = Tensor::randn(&[300, 1], 0.0, 3.0, &mut rng);
    let noise = Tensor::randn(&[300, 2], 0.0, 0.1, &mut rng);
    let x = t
        .matmul(&Tensor::from_slice(&[1.0, 1.0], &[1, 2]))
        .add(&noise)
        .add_scalar(5.0);

    let pca = Pca::new(1).fit(&x);
    let axis = pca.components().data().to_vec();
    let s = std::f32::consts::FRAC_1_SQRT_2;
    assert!((axis[0].abs() - s).abs() < 0.01 && (axis[1].abs() - s).abs() < 0.01);
    assert!(pca.explained_variance_ratio().item() > 0.99);

    let back = pca.inverse_transform(&pca.transform(&x));
    assert!(mean_squared_error(&back, &x) < 0.02);

    let full = Pca::new(2).fit(&x);
    assert!((full.explained_variance_ratio().sum_all() - 1.0).abs() < 1e-4);
}

#[test]
fn decision_tree_learns_nonlinear_boundaries() {
    let mut rng = Rng::new(4);
    // XOR-like quadrants: impossible for a linear model
    let x = Tensor::rand(&[400, 2], -1.0, 1.0, &mut rng);
    let y: Vec<usize> = x
        .data()
        .chunks(2)
        .map(|p| usize::from((p[0] > 0.0) != (p[1] > 0.0)))
        .collect();

    let tree = DecisionTreeClassifier::new().fit(&x, &y);
    assert_eq!(accuracy_score(&tree.predict(&x), &y), 1.0);
    let linear = LogisticRegression::new().fit(&x, &y);
    assert!(accuracy_score(&linear.predict(&x), &y) < 0.75);

    let stump = DecisionTreeClassifier::new().max_depth(1).fit(&x, &y);
    assert_eq!(stump.depth(), 1);
    let shallow = DecisionTreeClassifier::new()
        .min_samples_leaf(50)
        .fit(&x, &y);
    assert!(shallow.depth() < tree.depth());
}

#[test]
fn regression_tree_fits_a_step_function() {
    let x = Tensor::linspace(0.0, 1.0, 100).unsqueeze(1);
    let y = x.squeeze(1).map(|v| if v < 0.5 { 1.0 } else { 3.0 });
    let tree = DecisionTreeRegressor::new().fit(&x, &y);
    assert!(tree.predict(&x).allclose(&y, 1e-6));
    assert_eq!(tree.depth(), 1);
    assert!(r2_score(&tree.predict(&x), &y) > 0.999);
}

#[test]
fn knn_classifies_by_neighbourhood() {
    let mut rng = Rng::new(5);
    let (x, y) = blobs(&CENTRES, 40, 0.7, &mut rng);
    let (test_x, test_y) = blobs(&CENTRES, 20, 0.7, &mut rng);
    let knn = KNeighborsClassifier::new(5).fit(&x, &y);
    assert!(accuracy_score(&knn.predict(&test_x), &test_y) > 0.95);
    // k = 1 memorizes the training set
    let one = KNeighborsClassifier::new(1).fit(&x, &y);
    assert_eq!(accuracy_score(&one.predict(&x), &y), 1.0);
}

#[test]
fn metrics() {
    assert_eq!(
        confusion_matrix(&[0, 1, 1, 2], &[0, 1, 2, 2], 3),
        vec![vec![1, 0, 0], vec![0, 1, 0], vec![0, 1, 1]]
    );
    let y = Tensor::vector(&[1., 2., 3.]);
    assert_eq!(r2_score(&y, &y), 1.0);
    assert!(r2_score(&Tensor::full(&[3], 2.0), &y).abs() < 1e-6);
}
