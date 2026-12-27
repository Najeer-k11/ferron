//! Row operations by index against gathering the rows first.

use ferron_tensor::{Rng, Tensor};

#[test]
fn gather_dot_is_rowwise_dot_of_selected_rows() {
    let mut rng = Rng::new(1);
    let a = Tensor::randn(&[5, 7], 0.0, 1.0, &mut rng);
    let b = Tensor::randn(&[3, 7], 0.0, 1.0, &mut rng);
    let (ai, bi) = ([4, 0, 0, 2, 4, 1], [2, 2, 0, 1, 0, 1]);
    let got = a.gather_dot(&ai, &b, &bi);
    let want = a
        .select_rows(&ai)
        .mul(&b.select_rows(&bi))
        .sum_axis(1, false);
    assert_eq!(got.shape(), [6]);
    for (x, y) in got.data().iter().zip(want.data()) {
        assert!((x - y).abs() < 1e-5, "{x} vs {y}");
    }
    assert_eq!(a.gather_dot(&[], &b, &[]).shape(), [0]);
}

#[test]
fn scatter_weighted_sums_weighted_rows_per_destination() {
    let mut rng = Rng::new(2);
    let x = Tensor::randn(&[4, 3], 0.0, 1.0, &mut rng);
    let src = [3, 0, 3, 1, 2];
    let dest = [1, 1, 4, 0, 1];
    let w = Tensor::new(vec![0.5, -2.0, 1.5, 3.0, 0.25], &[5]);
    let got = x.scatter_weighted(&src, &w, &dest, 6);
    // The same through gathering, scaling and index_add_rows.
    let scaled = x.select_rows(&src).mul(&w.reshape(&[5, 1]));
    let want = scaled.index_add_rows(&dest, 6);
    assert_eq!(got.shape(), [6, 3]);
    for (a, b) in got.data().iter().zip(want.data()) {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }
    // Untouched destinations are zero.
    assert!(got.data()[2 * 3..4 * 3].iter().all(|&v| v == 0.0));
}

#[test]
#[should_panic(expected = "out of bounds")]
fn rejects_out_of_range_rows() {
    let x = Tensor::zeros(&[2, 2]);
    x.scatter_weighted(&[0], &Tensor::ones(&[1]), &[3], 3);
}
