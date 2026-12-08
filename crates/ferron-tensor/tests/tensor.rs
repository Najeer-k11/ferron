use ferron_tensor::{Rng, Tensor};

fn t(data: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_slice(data, shape)
}

#[test]
fn broadcasting_arithmetic() {
    let a = t(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    let row = Tensor::vector(&[10., 20., 30.]);
    assert_eq!((&a + &row).data(), &[11., 22., 33., 14., 25., 36.]);

    let col = t(&[1., 2.], &[2, 1]);
    let r = t(&[1., 10., 100.], &[1, 3]);
    let outer = &col * &r;
    assert_eq!(outer.shape(), &[2, 3]);
    assert_eq!(outer.data(), &[1., 10., 100., 2., 20., 200.]);

    assert_eq!((&a * 2.0).data(), &[2., 4., 6., 8., 10., 12.]);
    assert_eq!((1.0 - &Tensor::vector(&[0.25])).data(), &[0.75]);
}

#[test]
#[should_panic(expected = "cannot be broadcast")]
fn incompatible_shapes_panic() {
    let _ = &Tensor::zeros(&[2, 3]) + &Tensor::zeros(&[4]);
}

#[test]
fn sum_to_shape_is_adjoint_of_broadcast() {
    let g = Tensor::ones(&[4, 2, 3]);
    assert_eq!(g.sum_to_shape(&[3]).data(), &[8., 8., 8.]);
    assert_eq!(g.sum_to_shape(&[2, 1]).data(), &[12., 12.]);
    assert_eq!(g.sum_to_shape(&[]).item(), 24.0);

    let x = Tensor::vector(&[1., 2.]);
    assert_eq!(x.broadcast_to(&[3, 2]).data(), &[1., 2., 1., 2., 1., 2.]);
}

#[test]
fn matmul_2d() {
    let a = t(&[1., 2., 3., 4.], &[2, 2]);
    let b = t(&[5., 6., 7., 8.], &[2, 2]);
    assert_eq!(a.matmul(&b).data(), &[19., 22., 43., 50.]);
    assert_eq!(a.matmul(&Tensor::eye(2)), a);

    let r = t(&[1., 2., 3., 4., 5., 6.], &[2, 3]).matmul(&t(&[1., 0., 1., 1., 0., 1.], &[3, 2]));
    assert_eq!(r.shape(), &[2, 2]);
    assert_eq!(r.data(), &[3., 5., 9., 11.]);
}

#[test]
fn matmul_batched_with_broadcast() {
    let mut rng = Rng::new(0);
    let a = Tensor::randn(&[3, 2, 4], 0., 1., &mut rng);
    let b = Tensor::randn(&[4, 5], 0., 1., &mut rng);
    let c = a.matmul(&b);
    assert_eq!(c.shape(), &[3, 2, 5]);
    for i in 0..3 {
        let ai = a.select_rows(&[i]).reshape(&[2, 4]);
        let ci = c.select_rows(&[i]).reshape(&[2, 5]);
        assert!(ai.matmul(&b).allclose(&ci, 1e-5));
    }
}

#[test]
fn permute_and_transpose() {
    let a = t(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    let at = a.t();
    assert_eq!(at.shape(), &[3, 2]);
    assert_eq!(at.data(), &[1., 4., 2., 5., 3., 6.]);
    assert_eq!(at.t(), a);

    let x = Tensor::arange(24).reshape(&[2, 3, 4]);
    let p = x.permute(&[2, 0, 1]);
    assert_eq!(p.shape(), &[4, 2, 3]);
    assert_eq!(p.at(&[3, 1, 2]), x.at(&[1, 2, 3]));
}

#[test]
fn axis_reductions() {
    let a = t(&[1., 5., 3., 4., 2., 6.], &[2, 3]);
    assert_eq!(a.sum_axis(0, false).data(), &[5., 7., 9.]);
    let s = a.sum_axis(1, true);
    assert_eq!(s.shape(), &[2, 1]);
    assert_eq!(s.data(), &[9., 12.]);
    assert_eq!(a.max_axis(-1, false).data(), &[5., 6.]);
    assert_eq!(a.min_axis(0, false).data(), &[1., 2., 3.]);
    assert_eq!(a.mean_axis(-1, false).data(), &[3., 4.]);
    assert_eq!(a.argmax_axis(-1), vec![1, 2]);
    assert_eq!(a.argmax_axis(0), vec![1, 0, 1]);
    assert_eq!(a.sum_all(), 21.0);
}

#[test]
fn softmax_is_a_distribution() {
    let x = t(&[1., 2., 3., 1000., 1000., 1000.], &[2, 3]);
    let s = x.softmax(-1);
    for row in s.sum_axis(-1, false).data() {
        assert!((row - 1.0).abs() < 1e-6);
    }
    assert!(s.data().iter().all(|v| v.is_finite()));
    assert!(x.log_softmax(-1).allclose(&s.ln(), 1e-5));
}

#[test]
fn select_rows_gathers() {
    let x = Tensor::arange(6).reshape(&[3, 2]);
    assert_eq!(x.select_rows(&[2, 0, 2]).data(), &[4., 5., 0., 1., 4., 5.]);
}

#[test]
fn rng_is_reproducible_and_well_distributed() {
    let mut a = Rng::new(42);
    let mut b = Rng::new(42);
    assert!((0..100).all(|_| a.next_u64() == b.next_u64()));

    let mut rng = Rng::new(7);
    let n = Tensor::randn(&[50_000], 0., 1., &mut rng);
    let mean = n.mean_all();
    let var = n.map(|x| (x - mean) * (x - mean)).mean_all();
    assert!(mean.abs() < 0.02, "mean {mean}");
    assert!((var - 1.0).abs() < 0.03, "variance {var}");

    let u = Tensor::rand(&[10_000], -1., 1., &mut rng);
    assert!(u.min_all() >= -1.0 && u.max_all() < 1.0);

    let mut p = rng.permutation(100);
    p.sort_unstable();
    assert_eq!(p, (0..100).collect::<Vec<_>>());
}

#[test]
fn display_is_nested() {
    let x = t(&[1., 2., 3., 4.], &[2, 2]);
    assert_eq!(format!("{x:.1}"), "[[1.0, 2.0],\n [3.0, 4.0]]");
    assert_eq!(format!("{}", Tensor::scalar(0.5)), "0.5000");
}

/// Direct (slow) convolution used as the reference for im2col.
fn naive_conv(x: &Tensor, w: &Tensor, stride: usize, pad: usize) -> Tensor {
    let (n, c, h, wd) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    let (o, k) = (w.shape()[0], w.shape()[2]);
    let oh = (h + 2 * pad - k) / stride + 1;
    let ow = (wd + 2 * pad - k) / stride + 1;
    let mut out = Tensor::zeros(&[n, o, oh, ow]);
    for b in 0..n {
        for oc in 0..o {
            for y in 0..oh {
                for xx in 0..ow {
                    let mut acc = 0.0;
                    for ic in 0..c {
                        for i in 0..k {
                            for j in 0..k {
                                let iy = (y * stride + i) as isize - pad as isize;
                                let ix = (xx * stride + j) as isize - pad as isize;
                                if iy >= 0 && ix >= 0 && (iy as usize) < h && (ix as usize) < wd {
                                    acc += x.at(&[b, ic, iy as usize, ix as usize])
                                        * w.at(&[oc, ic, i, j]);
                                }
                            }
                        }
                    }
                    out.set(&[b, oc, y, xx], acc);
                }
            }
        }
    }
    out
}

#[test]
fn im2col_matmul_equals_direct_convolution() {
    use ferron_tensor::Window2d;
    let mut rng = Rng::new(11);
    for (stride, pad) in [(1, 0), (1, 1), (2, 1)] {
        let x = Tensor::randn(&[2, 3, 7, 6], 0., 1., &mut rng);
        let w = Tensor::randn(&[4, 3, 3, 3], 0., 1., &mut rng);
        let win = Window2d::square(3, stride, pad);
        let (oh, ow) = win.output_hw(7, 6);
        let fast = w
            .reshape(&[4, 27])
            .matmul(&x.im2col(win))
            .reshape(&[2, 4, oh, ow]);
        assert!(fast.allclose(&naive_conv(&x, &w, stride, pad), 1e-4));
    }
}

#[test]
fn col2im_is_the_adjoint_of_im2col() {
    use ferron_tensor::Window2d;
    // <im2col(x), y> == <x, col2im(y)> for all x, y
    let mut rng = Rng::new(12);
    let win = Window2d::square(3, 2, 1);
    let x = Tensor::randn(&[2, 2, 5, 5], 0., 1., &mut rng);
    let cols = x.im2col(win);
    let y = Tensor::randn(cols.shape(), 0., 1., &mut rng);
    let lhs = cols.flatten().dot(&y.flatten());
    let rhs = x.flatten().dot(&y.col2im(x.shape(), win).flatten());
    assert!((lhs - rhs).abs() < 1e-3, "{lhs} vs {rhs}");
}

#[test]
fn max_pool_picks_window_maxima() {
    use ferron_tensor::Window2d;
    let x = Tensor::arange(16).reshape(&[1, 1, 4, 4]);
    let (y, idx) = x.max_pool2d(Window2d::square(2, 2, 0));
    assert_eq!(y.data(), &[5., 7., 13., 15.]);
    assert_eq!(idx, vec![5, 7, 13, 15]);
}

#[test]
fn narrow_concat_stack() {
    let x = Tensor::arange(12).reshape(&[2, 3, 2]);
    let a = x.narrow(1, 0, 1);
    let b = x.narrow(1, 1, 2);
    assert_eq!(a.shape(), &[2, 1, 2]);
    assert_eq!(b.data(), &[2., 3., 4., 5., 8., 9., 10., 11.]);
    assert_eq!(Tensor::concat(&[&a, &b], 1), x);
    let s = Tensor::stack(&[&Tensor::vector(&[1., 2.]), &Tensor::vector(&[3., 4.])], 1);
    assert_eq!(s.shape(), &[2, 2]);
    assert_eq!(s.data(), &[1., 3., 2., 4.]);
}

#[test]
fn tensor_files_round_trip_and_reject_corruption() {
    use ferron_tensor::io::{decode_tensors, encode_tensors};
    let a = Tensor::arange(6).reshape(&[2, 3]);
    let b = Tensor::scalar(-1.5);
    let c = Tensor::zeros(&[0, 4]);
    let bytes = encode_tensors([&a, &b, &c]);
    assert_eq!(decode_tensors(&bytes).unwrap(), vec![a, b, c]);

    assert!(decode_tensors(&bytes[..bytes.len() - 1]).is_err()); // truncated
    assert!(decode_tensors(b"NOTFERRON").is_err()); // bad magic
    let mut extra = bytes.clone();
    extra.push(0);
    assert!(decode_tensors(&extra).is_err()); // trailing bytes

    // a header claiming an enormous tensor must fail cleanly, not allocate
    let mut huge = b"FERRON\0\x01".to_vec();
    huge.extend(1u32.to_le_bytes());
    huge.extend(2u32.to_le_bytes());
    huge.extend(u64::MAX.to_le_bytes());
    huge.extend(u64::MAX.to_le_bytes());
    assert!(decode_tensors(&huge).is_err());
}

#[test]
fn gelu_matches_reference_values() {
    // Reference: 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³))) in f64.
    let xs = [-6.0, -3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0, 6.0];
    let reference = |x: f64| {
        0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3))).tanh())
    };
    let y = Tensor::vector(&xs.map(|x| x as f32)).gelu();
    for (x, got) in xs.iter().zip(y.data()) {
        assert!(
            (f64::from(*got) - reference(*x)).abs() < 1e-6,
            "gelu({x}) = {got}"
        );
    }
    // Known value: gelu(1) ≈ 0.841192 for the tanh approximation.
    assert!((y.data()[6] - 0.841_192).abs() < 1e-5);
}

#[test]
fn matmul_nt_matches_explicit_transpose() {
    let mut rng = Rng::new(21);
    // Row counts on both sides of the dot-product threshold, odd inner
    // sizes, a large-n case that uses threads, and broadcast batches.
    for (a_shape, b_shape) in [
        (vec![1, 37], vec![5, 37]),
        (vec![3, 1, 768], vec![20000, 768]),
        (vec![64, 33], vec![70, 33]),
        (vec![65, 33], vec![70, 33]),
        (vec![2, 3, 17], vec![2, 9, 17]),
        (vec![4, 2, 5], vec![6, 5]),
        (vec![0, 4], vec![3, 4]),
    ] {
        let a = Tensor::randn(&a_shape, 0.0, 1.0, &mut rng);
        let b = Tensor::randn(&b_shape, 0.0, 1.0, &mut rng);
        let got = a.matmul_nt(&b);
        let want = a.matmul(&b.t());
        assert_eq!(got.shape(), want.shape());
        for (x, y) in got.data().iter().zip(want.data()) {
            assert!(
                (x - y).abs() <= 1e-4 * (1.0 + y.abs()),
                "{a_shape:?} @ {b_shape:?}ᵀ: {x} vs {y}"
            );
        }
    }
}
