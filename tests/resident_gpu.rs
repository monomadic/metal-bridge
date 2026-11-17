//! GPU checks for `resident` and `kernel::wavelet_blur` on inputs with exactly
//! representable results. Bit-identity against the Objective-C bridge they
//! replaced is recorded in `doc/metal-bridge-astra-validation.json`.
#![cfg(target_os = "macos")]

use metal_bridge::ops::Convolution;
use metal_bridge::{kernel, resident};

#[test]
fn resident_ops_on_exact_values() {
    let x = [1., 2., 3., -1., 0., 2.];
    let w = [1., 0., 0., 0., 1., 1., 2., -1., 0.5];
    let b = [0.5, -1., 0.];
    let expected = [1.5, 4., 1.5, -0.5, 1., -1.];
    let mut y = [0.; 6];
    resident::linear(&x, &w, &b, (2, 3, 3), &mut y).unwrap();
    assert_eq!(y, expected);
    // A registered weight is uploaded once and gives the same result.
    let weight = w.to_vec();
    // SAFETY: `weight` outlives the unregister call below and is not changed.
    unsafe { resident::register(&weight) };
    for _ in 0..2 {
        let mut y = [0.; 6];
        resident::linear(&x, &weight, &b, (2, 3, 3), &mut y).unwrap();
        assert_eq!(y, expected);
    }
    resident::unregister(&weight);

    // A 1x1 convolution is a per-pixel linear map.
    let geometry = Convolution {
        batch: 1,
        in_channels: 2,
        out_channels: 1,
        extent: &[2, 2],
        kernel: &[1, 1],
        stride: &[1, 1],
        padding: &[0, 0],
    };
    let mut y = [0.; 4];
    resident::convolution(
        &geometry,
        &[1., 2., 3., 4., 10., 20., 30., 40.],
        &[1., 0.5],
        &[1.],
        &mut y,
    )
    .unwrap();
    assert_eq!(y, [7., 13., 19., 25.]);

    // Two values per group normalize to ±1 (variance 1 with epsilon 0 is
    // not allowed, so pick values whose variance plus epsilon is exact).
    let mut y = [0.; 4];
    resident::group_norm(
        &[0., 2., 4., 8.],
        &[1., 1.],
        &[0., 0.],
        (1, 2, 2),
        2,
        0.0,
        false,
        &mut y,
    )
    .unwrap();
    assert_eq!(y, [-1., 1., -1., 1.]);

    // One key: attention returns its value for every query.
    let mut y = [0.; 4];
    resident::attention(
        &[1., 2., 3., 4.],
        &[0.5, 0.5],
        &[7., 9.],
        (1, 2, 1, 2, 2),
        &mut y,
    )
    .unwrap();
    assert_eq!(y, [7., 9., 7., 9.]);
}

#[test]
fn resident_rejects_bad_operands() {
    let mut y = [0.; 2];
    assert!(resident::linear(&[1.], &[1., 1.], &[0.], (1, 1, 1), &mut y).is_err());
    let mut y = [0.; 4];
    assert!(
        resident::attention(&[0.; 4], &[0.; 4], &[0.; 2], (1, 2, 2, 2, 1), &mut y[..2]).is_err()
    );
    assert!(resident::group_norm(
        &[0.; 4],
        &[1.; 2],
        &[0.; 2],
        (1, 2, 2),
        3,
        1e-5,
        false,
        &mut y
    )
    .is_err());
}

#[test]
fn wavelet_blur_keeps_constants_and_checks_planes() {
    let x = vec![3.0f32; 2 * 5 * 7];
    assert_eq!(kernel::wavelet_blur(&x, 5, 7, 4).unwrap(), x);
    assert!(kernel::wavelet_blur(&x, 4, 7, 1).is_err());
    assert!(kernel::wavelet_blur(&x, 0, 7, 1).is_err());
}
