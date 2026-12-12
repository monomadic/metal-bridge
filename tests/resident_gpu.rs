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

/// Run a graph of one input (plus optional extra feeds) built by `body`.
fn graph(
    key: &str,
    feeds: &[(&[f32], &[usize])],
    count: usize,
    body: impl Fn(
        &resident::build::Graph,
        &[&resident::build::Tensor],
    ) -> metal_bridge::Result<
        metal_bridge::sys::objc2::rc::Retained<resident::build::Tensor>,
    >,
) -> Vec<f32> {
    let mut output = vec![0.; count];
    resident::run(
        key,
        |g| {
            let inputs: Vec<_> = feeds
                .iter()
                .map(|(_, shape)| resident::build::placeholder(g, shape))
                .collect();
            let refs: Vec<&resident::build::Tensor> = inputs.iter().map(|t| &**t).collect();
            let result = body(g, &refs)?;
            Ok((inputs, vec![result]))
        },
        |_| {
            Ok(feeds
                .iter()
                .map(|&(values, shape)| resident::Feed { values, shape })
                .collect())
        },
        &mut output,
    )
    .unwrap();
    output
}

#[test]
fn shape_activation_and_transposed_convolution_builders() {
    use resident::build::*;
    let x: Vec<f32> = (1..=6).map(|v| v as f32).collect();
    let shape = [1usize, 1, 2, 3];
    // Reflection repeats neither edge: [3 2 | 1 2 3 | 2 1] per row.
    let padded = graph("test/pad", &[(&x, &shape)], 14, |g, t| {
        Ok(pad_reflect(g, t[0], &[0, 0, 0, 2]))
    });
    assert_eq!(
        padded,
        [3., 2., 1., 2., 3., 2., 1., 6., 5., 4., 5., 6., 5., 4.]
    );

    let signed = [-2., 0., 3., -0.5, 1., -7.];
    let rectified = graph("test/relu", &[(&signed, &shape)], 6, |g, t| {
        Ok(relu(g, t[0]))
    });
    assert_eq!(rectified, [0., 0., 3., 0., 1., 0.]);
    let squashed = graph("test/sigmoid", &[(&[0.; 6], &shape)], 6, |g, t| {
        Ok(sigmoid(g, t[0]))
    });
    assert_eq!(squashed, [0.5; 6]);

    // Stack on a new axis, then take the second entry back out; and join the
    // last column to the first along the width.
    let second = graph(
        "test/stack",
        &[(&x, &shape), (&signed, &shape)],
        6,
        |g, t| {
            let both = stack(g, &[t[0], t[1]], 2);
            Ok(reshape(g, &slice(g, &both, 2, 1, 1), &[1, 1, 2, 3]))
        },
    );
    assert_eq!(second, signed);
    let joined = graph("test/concat", &[(&x, &shape)], 4, |g, t| {
        Ok(concat(
            g,
            &[&slice(g, t[0], 3, 2, 1), &slice(g, t[0], 3, 0, 1)],
            3,
        ))
    });
    assert_eq!(joined, [3., 1., 6., 4.]);

    // PyTorch's ConvTranspose2d(kernel 3, stride 2, padding 1, output
    // padding 1) with a kernel of ones.
    let doubled = graph(
        "test/transpose",
        &[
            (&[1., 2., 3., 4.], &[1, 1, 2, 2]),
            (&[1.; 9], &[1, 1, 3, 3]),
        ],
        16,
        |g, t| convolution_transpose(g, t[0], t[1], [2, 2], [1, 1], &[1, 1, 4, 4]),
    );
    assert_eq!(
        doubled,
        [1., 3., 2., 2., 4., 10., 6., 6., 3., 7., 4., 4., 3., 7., 4., 4.]
    );
}

#[test]
fn arithmetic_reduction_and_zero_padding_builders() {
    use resident::build::*;
    let x = [1., 4., 9., 16., 25., 36.];
    let shape = [1usize, 2, 3];
    let halved = graph("test/arithmetic", &[(&x, &shape)], 6, |g, t| {
        // (sqrt(x) − 1) / 2
        let root = square_root(g, t[0]);
        Ok(divide(
            g,
            &subtract(g, &root, &scalar(g, 1.0)),
            &scalar(g, 2.0),
        ))
    });
    assert_eq!(halved, [0., 0.5, 1., 1.5, 2., 2.5]);
    let averaged = graph("test/mean", &[(&x, &shape)], 2, |g, t| {
        Ok(mean(g, t[0], &[2]))
    });
    assert_eq!(averaged, [14. / 3., 77. / 3.]);
    let flat = graph("test/tanh", &[(&[0.; 6], &shape)], 6, |g, t| {
        Ok(tanh(g, t[0]))
    });
    assert_eq!(flat, [0.; 6]);
    // One zero before each row and two after, nothing on the other axes.
    let padded = graph("test/pad-zero", &[(&x, &shape)], 12, |g, t| {
        Ok(pad_zero(g, t[0], &[0, 0, 1], &[0, 0, 2]))
    });
    assert_eq!(padded, [0., 1., 4., 9., 0., 0., 0., 16., 25., 36., 0., 0.]);
}

#[test]
fn half_weights_feed_a_single_precision_graph() {
    use resident::build::*;
    // Values a half holds exactly come back unchanged through the cast.
    let weight = [0.5f32, -1.25, 3.0, 1024.0];
    let x = [2.0f32, 2.0, 2.0, 2.0];
    let graph = metal_bridge::CachedGraph::build(|g| {
        let a = placeholder(g, &[4]);
        let w = placeholder_half(g, &[4]);
        let product = multiply(g, &a, &cast(g, &w, false));
        Ok((vec![a, w], vec![product]))
    })
    .unwrap();
    let feeds = [
        resident::feed(&x, &[4]).unwrap(),
        resident::feed_half(&weight, &[4]).unwrap(),
    ];
    let feeds: Vec<_> = feeds.iter().map(|f| &**f).collect();
    let result = resident::run_targets_core(&graph, &feeds, &[0]).unwrap();
    let mut bytes = [0u8; 16];
    metal_bridge::read_bytes(&result[0], metal_bridge::DataType::F32, &mut bytes).unwrap();
    let values: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(values, [1.0, -2.5, 6.0, 2048.0]);
}

#[test]
fn matmul_softmax_and_elementwise_builders() {
    use resident::build::*;
    // [1, 2, 3] @ [1, 3, 2] -> [1, 2, 2]
    let a = [1., 2., 3., 4., 5., 6.];
    let b = [1., 0., 0., 1., 1., 1.];
    let product = graph(
        "test/matmul",
        &[(&a, &[1usize, 2, 3]), (&b, &[1usize, 3, 2])],
        4,
        |g, t| Ok(matmul(g, t[0], t[1])),
    );
    assert_eq!(product, [4., 5., 10., 11.]);
    // softmax over the last axis of two rows; a uniform row stays uniform.
    let rows = [0., 0., 0., 0., 1000., 0.];
    let normalised = graph("test/softmax", &[(&rows, &[2usize, 3])], 6, |g, t| {
        Ok(softmax(g, t[0], 1))
    });
    assert_eq!(&normalised[..3], &[1. / 3., 1. / 3., 1. / 3.]);
    assert_eq!(&normalised[3..], &[0., 1., 0.]);
    // sin² + cos² = 1 and exp(-x) through negative; square of a negative.
    let x = [0., 0.5, -2., 3.];
    let unit = graph("test/sincos", &[(&x, &[4usize])], 4, |g, t| {
        Ok(add(g, &square(g, &sin(g, t[0])), &square(g, &cos(g, t[0]))))
    });
    for v in unit {
        assert!((v - 1.).abs() < 1e-6, "{v}");
    }
    let decayed = graph("test/exp-negative", &[(&x, &[4usize])], 4, |g, t| {
        Ok(exp(g, &negative(g, t[0])))
    });
    assert_eq!(decayed[0], 1.);
    assert!((decayed[2] - (2f32).exp()).abs() < 1e-5);
    let squared = graph("test/square", &[(&x, &[4usize])], 4, |g, t| {
        Ok(square(g, t[0]))
    });
    assert_eq!(squared, [0., 0.25, 4., 9.]);
}

#[test]
fn norm_and_dilated_convolution_builders() {
    use resident::build::*;
    let x = [1., 2., 3., 4.];
    // rsqrt of exact squares.
    let r = graph(
        "test/rsqrt",
        &[(&[4., 16., 64., 0.25], &[4usize])],
        4,
        |g, t| Ok(rsqrt(g, t[0])),
    );
    assert_eq!(r, [0.5, 0.25, 0.125, 2.0]);
    // Layer norm of one row through mean, variance and normalization:
    // mean 2.5, variance 1.25 → (x − 2.5) / sqrt(1.25).
    let ln = graph("test/layer-norm", &[(&x, &[1usize, 4])], 4, |g, t| {
        let m = mean(g, t[0], &[1]);
        let v = variance(g, t[0], &[1]);
        Ok(normalization(g, t[0], &m, &v, None, None, 0.0))
    });
    let want: Vec<f32> = x.iter().map(|v| (v - 2.5) / 1.25f32.sqrt()).collect();
    for (a, b) in ln.iter().zip(&want) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
    // 1-D convolution, kernel [1, 0, 1], dilation 2, pad 2: y[i] = x[i-2] + x[i+2]
    // on x = 1..=6 with zero padding → [3, 4, 6, 8, 3, 4].
    let seq = [1., 2., 3., 4., 5., 6.];
    let k = [1., 0., 1.];
    let y = graph(
        "test/conv-dilated",
        &[(&seq, &[1usize, 1, 1, 6]), (&k, &[1usize, 1, 1, 3])],
        6,
        |g, t| convolution_dilated(g, t[0], t[1], &[1], &[2], &[2]),
    );
    assert_eq!(y, [3., 4., 6., 8., 3., 4.]);
    // dilation 1 agrees with `convolution`.
    let a = graph(
        "test/conv-d1",
        &[(&seq, &[1usize, 1, 1, 6]), (&k, &[1usize, 1, 1, 3])],
        6,
        |g, t| convolution_dilated(g, t[0], t[1], &[1], &[1], &[1]),
    );
    let b = graph(
        "test/conv-plain",
        &[(&seq, &[1usize, 1, 1, 6]), (&k, &[1usize, 1, 1, 3])],
        6,
        |g, t| convolution(g, t[0], t[1], &[1], &[1]),
    );
    assert_eq!(a, b);
}

#[test]
fn real_fourier_transform_is_unitary_and_inverts() {
    use resident::build::*;
    let x: Vec<f32> = (0..24).map(|v| ((v * 7 % 11) as f32) - 3.0).collect();
    let shape = [1usize, 1, 4, 6];
    // The zero-frequency term is the sum over the unitary scale √24; the last
    // axis keeps 6 / 2 + 1 bins.
    let real = graph("test/fft", &[(&x, &shape)], 16, |g, t| {
        Ok(real_fft(g, t[0], &[2, 3])?.0)
    });
    let sum: f32 = x.iter().sum();
    assert!(
        (real[0] - sum / 24f32.sqrt()).abs() < 1e-5,
        "{} vs {}",
        real[0],
        sum
    );
    let back = graph("test/ifft", &[(&x, &shape)], 24, |g, t| {
        let (real, imaginary) = real_fft(g, t[0], &[2, 3])?;
        inverse_real_fft(g, &real, &imaginary, &[2, 3], false)
    });
    for (restored, original) in back.iter().zip(&x) {
        assert!(
            (restored - original).abs() < 1e-5,
            "{restored} vs {original}"
        );
    }
    // An odd last axis needs the odd flag to come back at its own length.
    let odd: Vec<f32> = x[..20].to_vec();
    let back = graph("test/ifft-odd", &[(&odd, &[1, 1, 4, 5])], 20, |g, t| {
        let (real, imaginary) = real_fft(g, t[0], &[2, 3])?;
        inverse_real_fft(g, &real, &imaginary, &[2, 3], true)
    });
    for (restored, original) in back.iter().zip(&odd) {
        assert!(
            (restored - original).abs() < 1e-5,
            "{restored} vs {original}"
        );
    }
}

#[test]
fn mismatched_feeds_are_rejected_before_the_run() {
    use metal_bridge::Error;
    let x = [1f32, 2., 3., 4.];
    // A shape larger than its slice would read past the device buffer.
    assert!(matches!(
        resident::feed(&x, &[2, 3]),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        resident::feed_half(&x, &[8]),
        Err(Error::InvalidShape(_))
    ));
    let build = |g: &resident::build::Graph| {
        let p = resident::build::placeholder(g, &[2, 2]);
        let y = resident::build::add(g, &p, &p);
        Ok((vec![p], vec![y]))
    };
    let mut output = [0f32; 4];
    // Slice and shape disagree.
    let short = resident::run(
        "test/feed-check",
        build,
        |_| {
            Ok(vec![resident::Feed {
                values: &x[..3],
                shape: &[2, 2],
            }])
        },
        &mut output,
    );
    assert!(matches!(short, Err(Error::InvalidShape(_))));
    // Feed agrees with its slice but not with the placeholder.
    let six = [0f32; 6];
    let wrong = resident::run(
        "test/feed-check",
        build,
        |_| {
            Ok(vec![resident::Feed {
                values: &six,
                shape: &[2, 3],
            }])
        },
        &mut output,
    );
    assert!(matches!(wrong, Err(Error::InvalidShape(_))));
    // Too few feeds.
    let missing = resident::run("test/feed-check", build, |_| Ok(vec![]), &mut output);
    assert!(matches!(missing, Err(Error::Graph(_))));
    // The matching feed still runs.
    resident::run(
        "test/feed-check",
        build,
        |_| {
            Ok(vec![resident::Feed {
                values: &x,
                shape: &[2, 2],
            }])
        },
        &mut output,
    )
    .unwrap();
    assert_eq!(output, [2., 4., 6., 8.]);
}

#[test]
fn float16_placeholders_are_fed_and_compiled_as_float16() {
    use resident::build::*;
    let half = [1f32, 2., 0.5, -3.];
    let single = [0.25f32, -1., 4., 8.];
    let build = |g: &Graph| {
        let h = placeholder_half(g, &[4]);
        let s = placeholder(g, &[4]);
        let y = add(g, &cast(g, &h, false), &s);
        Ok((vec![h, s], vec![y]))
    };
    let feeds = |_| {
        Ok(vec![
            resident::Feed {
                values: &half,
                shape: &[4],
            },
            resident::Feed {
                values: &single,
                shape: &[4],
            },
        ])
    };
    let expected = [1.25f32, 1., 4.5, 5.];
    let mut output = [0f32; 4];
    resident::run("test/half-run", build, feeds, &mut output).unwrap();
    assert_eq!(output, expected);
    resident::prepare("test/half-compiled", build).unwrap();
    let mut output = [0f32; 4];
    resident::run_compiled("test/half-compiled", build, feeds, &mut output).unwrap();
    assert_eq!(output, expected);
}
