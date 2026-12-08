use ferron_data::{
    DataLoader, Dataset, StandardScaler, TensorDataset, labels, one_hot, parse_csv, parse_idx,
    train_test_split,
};
use ferron_tensor::{Rng, Tensor};

fn dataset(n: usize) -> TensorDataset {
    TensorDataset::new(Tensor::arange(n * 2).reshape(&[n, 2]), Tensor::arange(n))
}

#[test]
fn loader_batches_cover_every_sample_once() {
    let data = dataset(10);
    let mut loader = DataLoader::new(&data, 3).shuffle(1);
    assert_eq!(loader.num_batches(), 4);
    for _epoch in 0..2 {
        let mut seen: Vec<usize> = loader.iter().flat_map(|(_, y)| labels(&y)).collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..10).collect::<Vec<_>>());
    }
    // inputs stay aligned with targets
    for (x, y) in loader.iter() {
        for (row, &t) in x.data().chunks(2).zip(y.data()) {
            assert_eq!(row, &[2.0 * t, 2.0 * t + 1.0]);
        }
    }
}

#[test]
fn shuffling_changes_order_between_epochs() {
    let data = dataset(50);
    let mut loader = DataLoader::new(&data, 50).shuffle(3);
    let a = loader.iter().next().unwrap().1;
    let b = loader.iter().next().unwrap().1;
    assert_ne!(a, b);
}

#[test]
fn drop_last_skips_partial_batch() {
    let data = dataset(10);
    let mut loader = DataLoader::new(&data, 4).drop_last(true);
    assert_eq!(loader.num_batches(), 2);
    assert_eq!(loader.iter().count(), 2);
    assert_eq!(data.subset(&[3, 1]).len(), 2);
}

#[test]
fn idx_parsing() {
    // 2×3 u8 matrix
    let bytes = [0, 0, 0x08, 2, 0, 0, 0, 2, 0, 0, 0, 3, 1, 2, 3, 4, 5, 255];
    let t = parse_idx(&bytes).unwrap();
    assert_eq!(t.shape(), &[2, 3]);
    assert_eq!(t.data(), &[1., 2., 3., 4., 5., 255.]);

    // big-endian i32 vector
    let bytes = [0, 0, 0x0C, 1, 0, 0, 0, 1, 0xFF, 0xFF, 0xFF, 0xFE];
    assert_eq!(parse_idx(&bytes).unwrap().data(), &[-2.0]);

    assert!(parse_idx(&[0x1f, 0x8b, 0, 0]).is_err()); // gzip
    assert!(parse_idx(&[0, 0, 0x08, 1, 0, 0, 0, 9, 1]).is_err()); // truncated
}

#[test]
fn csv_parsing() {
    let table = parse_csv("a, b, y\n1, 2, 0\n\n3.5, -4, 1\n", true).unwrap();
    assert_eq!(table.headers, vec!["a", "b", "y"]);
    assert_eq!(table.values.shape(), &[2, 3]);
    let (x, y) = table.split_target(table.column_index("y").unwrap());
    assert_eq!(x.data(), &[1., 2., 3.5, -4.]);
    assert_eq!(y.data(), &[0., 1.]);

    let headerless = parse_csv("1,2\n3,4", false).unwrap();
    assert_eq!(headerless.headers, vec!["col0", "col1"]);

    let err = parse_csv("a,b\n1,x", true).unwrap_err();
    assert!(err.to_string().contains("line 2"));
    assert!(parse_csv("1,2\n3", false).is_err());
}

#[test]
fn preprocessing() {
    let (train, test) = train_test_split(10, 0.3, &mut Rng::new(0));
    assert_eq!((train.len(), test.len()), (7, 3));
    let mut all: Vec<usize> = train.into_iter().chain(test).collect();
    all.sort_unstable();
    assert_eq!(all, (0..10).collect::<Vec<_>>());

    assert_eq!(one_hot(&[2, 0], 3).data(), &[0., 0., 1., 1., 0., 0.]);

    let x = Tensor::from_slice(&[1., 10., 3., 10., 5., 10.], &[3, 2]);
    let (scaler, z) = StandardScaler::fit_transform(&x);
    assert!(z.mean_axis(0, false).allclose(&Tensor::zeros(&[2]), 1e-6));
    assert!((z.at(&[0, 0]) + 1.2247).abs() < 1e-3);
    assert_eq!(z.at(&[0, 1]), 0.0); // constant column stays finite
    assert!(scaler.inverse_transform(&z).allclose(&x, 1e-5));
}
