//! GPU checks for `ops` and `kernel` on inputs with exactly representable
//! results. Bit-identity against the Objective-C bridges they replaced is
//! recorded in `doc/metal-bridge-seedvr2-validation.json`.
#![cfg(target_os = "macos")]

use metal_bridge::ops::{self, Convolution, Precision};
use metal_bridge::{kernel, random};

/// Tests marked with this compare against bit patterns recorded on one
/// specific GPU and macOS build. Other hardware (GitHub's virtualised
/// runners included) legitimately rounds `powr` and BF16 reductions
/// differently, so they run only when `METAL_BRIDGE_PARITY_HOST=1`.
fn parity_host() -> bool {
    std::env::var_os("METAL_BRIDGE_PARITY_HOST").is_some()
}

#[test]
fn linear_paths_agree_on_exact_inputs() {
    // Small integers keep every product and sum exact in BF16 and F32.
    let x = [1., 2., 3., -1., 0., 2.];
    let w = [1., 0., 0., 0., 1., 1., 2., -1., 0.5];
    let b = [0.5, -1., 0.];
    let expected = [1.5, 4., 1.5, -0.5, 1., -1.];
    assert_eq!(ops::linear_f32(&x, &w, &b, 2, 3, 3).unwrap(), expected);
    assert_eq!(ops::linear_bf16(&x, &w, &b, 2, 3, 3).unwrap(), expected);
    let layer = ops::Bf16Linear::new(&w, &b, 3, 3).unwrap();
    assert_eq!(layer.apply(&x, 2).unwrap(), expected);
    assert_eq!(layer.apply(&x[..3], 1).unwrap(), expected[..3]);
    let merged = ops::lora_merge_bf16(&[1., 2.], &[1., 2.], &[4.], 0.5, 2, 1, 1).unwrap();
    assert_eq!(merged, [3., 6.]);
}

#[test]
fn kernels_on_exact_values() {
    if !parity_host() {
        eprintln!("skipped: set METAL_BRIDGE_PARITY_HOST=1 on the recorded host");
        return;
    }
    assert_eq!(
        kernel::powr_abs(&[3., -2., 0.5], 2.0).unwrap(),
        [9., 4., 0.25]
    );
    assert_eq!(kernel::powr_abs_bf16(&[3., -2.], 2.0).unwrap(), [9., 4.]);
    assert_eq!(kernel::silu_precise(&[0.]).unwrap(), [0.]);
    assert_eq!(kernel::exp_half_precise(&[0.]).unwrap(), [1.]);
    assert!(kernel::silu_precise(&[]).unwrap().is_empty());
    // Zero angles leave pairs unchanged; the trailing value passes through.
    let x: Vec<f32> = (0..10).map(|i| i as f32).collect();
    assert_eq!(
        kernel::rope_interleaved(&x, &[0.; 2], 1, 2, 5, 2).unwrap(),
        x
    );
}

#[test]
fn convolution_and_norms_on_exact_values() {
    // A 1×1 convolution scales and offsets each channel.
    let c = Convolution {
        batch: 1,
        in_channels: 1,
        out_channels: 2,
        extent: &[1, 2, 2],
        kernel: &[1, 1, 1],
        stride: &[1, 1, 1],
        padding: &[0, 0, 0],
    };
    for precision in [Precision::F32, Precision::Bf16] {
        let y = ops::convolution(&c, &[1., 2., 3., 4.], &[2., -1.], &[1., 0.], precision).unwrap();
        assert_eq!(y, [3., 5., 7., 9., -1., -2., -3., -4.]);
    }
    // One group of [1, 3, 1, 3]: mean 2, population variance 1, so
    // (x - 2) * w + b per channel.
    let y = ops::group_norm_f32(&[1., 3., 1., 3.], &[1., 2.], &[0., 1.], 1, 2, 2, 1, 0.).unwrap();
    assert_eq!(y, [-1., 1., -1., 3.]);
    let y = ops::rms_norm_f32(&[3., 4., 1., 1.], Some(&[2., 1.]), &[2, 2], 0.).unwrap();
    let inv = 1.0 / 12.5f32.sqrt();
    assert_eq!(y, [3. * inv * 2., 4. * inv, 2., 1.]);
}

#[test]
fn attention_and_state_normal_are_deterministic() {
    let n = 2 * 9 * 16;
    let q: Vec<f32> = (0..n).map(|i| ((i * 7 % 13) as f32 - 6.) / 8.).collect();
    let first = ops::attention_bf16(&q, &q, &q, 2, 9, 16).unwrap();
    assert_eq!(ops::attention_bf16(&q, &q, &q, 2, 9, 16).unwrap(), first);
    let single = ops::attention_single_head(&q, &q, &q, 2, 9, 9, 16, 16, Precision::F32).unwrap();
    assert!(single.iter().all(|v| v.is_finite()));
    let state = random::state(32, 4);
    let f32_draw = random::normal_from_state(&state, &[3, 5], Precision::F32).unwrap();
    assert_eq!(
        random::normal_from_state(&state, &[3, 5], Precision::F32).unwrap(),
        f32_draw
    );
    let bf16_draw = random::normal_from_state(&state, &[3, 5], Precision::Bf16).unwrap();
    let seeded = random::normal_bf16_f32(32, 4, &[3, 5]).unwrap();
    assert_eq!(
        bf16_draw, seeded,
        "state and seed entry points draw the same stream"
    );
}

#[test]
fn cached_results_survive_concurrent_eviction() {
    // One thread repeats a cached linear while another builds enough distinct
    // graphs to empty the shared 256-entry cache twice. Results must be read
    // before their graph can be released.
    use std::sync::atomic::{AtomicBool, Ordering};
    let (m, n, k) = (512, 256, 256);
    let x: Vec<f32> = (0..m * k)
        .map(|i| ((i * 31 % 97) as f32 - 48.) / 16.)
        .collect();
    let w: Vec<f32> = (0..n * k)
        .map(|i| ((i * 17 % 89) as f32 - 44.) / 64.)
        .collect();
    let b = vec![0.25; n];
    let layer = ops::Bf16Linear::new(&w, &b, n, k).unwrap();
    let expected = layer.apply(&x, m).unwrap();
    let done = AtomicBool::new(false);
    let mut runs = 0;
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for width in 1..=600 {
                ops::silu_bf16(&vec![0.5; width], 1, width).unwrap();
            }
            done.store(true, Ordering::Relaxed);
        });
        while !done.load(Ordering::Relaxed) {
            assert_eq!(layer.apply(&x, m).unwrap(), expected, "run {runs}");
            runs += 1;
        }
    });
    assert!(runs > 0);
}

/// BF16 squares of one Wonder 3 key head (Super Focus, 1414x1414, block 0) whose
/// exact mean, 0.98242186, lies 1.4e-8 below the tie between BF16 0.98046875
/// and 0.984375. PyTorch-MPS reduced the whole `[7921, 20, 128]` key tensor
/// and rounded it down; a single row sums in another order and rounds up.
const TIE_SQUARES: [u16; 128] = [
    0x3c95, 0x33dc, 0x3ac3, 0x3c21, 0x3e5b, 0x3ecd, 0x3b95, 0x3bef, 0x3a1f, 0x3b54, 0x3f03, 0x3d36,
    0x3ced, 0x3c3b, 0x3e15, 0x3dea, 0x3903, 0x3f44, 0x4023, 0x3e19, 0x4069, 0x3d48, 0x39cd, 0x3e48,
    0x3df2, 0x3a72, 0x3cf8, 0x4216, 0x3c24, 0x3ce4, 0x3d3a, 0x3d13, 0x3861, 0x3a9b, 0x3d84, 0x3dc8,
    0x3ad5, 0x3b41, 0x38b0, 0x3a49, 0x361e, 0x3b5b, 0x3fc6, 0x413d, 0x3f0d, 0x4146, 0x3f30, 0x3821,
    0x3d18, 0x4084, 0x3cab, 0x414f, 0x3dc6, 0x3d46, 0x3c18, 0x3d10, 0x3a30, 0x3b84, 0x3c5b, 0x3d4b,
    0x3d78, 0x4086, 0x3c46, 0x3ba2, 0x4009, 0x408c, 0x3ea9, 0x4031, 0x3d9b, 0x3ddf, 0x3de7, 0x3e6a,
    0x3cfa, 0x3db4, 0x3c3b, 0x3d07, 0x3ca9, 0x3c9b, 0x3cab, 0x3bed, 0x3eb7, 0x3e46, 0x3c3f, 0x3b1b,
    0x4048, 0x3eb2, 0x3e58, 0x3e38, 0x3ca0, 0x3e8e, 0x3e2c, 0x3abc, 0x3e56, 0x40b4, 0x3eb9, 0x3b12,
    0x3b1e, 0x3c70, 0x3b88, 0x3aa9, 0x3c61, 0x3e07, 0x3d41, 0x4027, 0x3c70, 0x3cb0, 0x3bbc, 0x3b9e,
    0x3e69, 0x3f7a, 0x3d99, 0x3e82, 0x3eb4, 0x4056, 0x3cc3, 0x3cef, 0x3cad, 0x3ecb, 0x3b78, 0x3cf2,
    0x3912, 0x3d56, 0x3aef, 0x3df8, 0x3a69, 0x3d70, 0x3d01, 0x3b0c,
];

#[test]
fn bf16_mean_order_follows_the_reduced_shape() {
    if !parity_host() {
        eprintln!("skipped: set METAL_BRIDGE_PARITY_HOST=1 on the recorded host");
        return;
    }
    let row: Vec<f32> = TIE_SQUARES
        .iter()
        .map(|&b| f32::from_bits(u32::from(b) << 16))
        .collect();
    let mean_of = |rows: usize| {
        let values = row.repeat(rows);
        let means = ops::mean_bf16(&values, &[rows, 128]).unwrap();
        assert!(means.iter().all(|&m| m == means[0]));
        means[0]
    };
    assert_eq!(mean_of(1), 0.984375);
    assert_eq!(mean_of(600), 0.984375);
    assert_eq!(mean_of(640), 0.98046875);
    assert_eq!(mean_of(7921 * 20), 0.98046875);
    let three = ops::mean_bf16(&row.repeat(58 * 20), &[58, 20, 128]).unwrap();
    assert!(three.iter().all(|&m| m == 0.98046875));
}

#[test]
fn text_window_mean_matches_native_bf16_tie() {
    // Super Focus v3, shifted block 17, text token 3, head 16, channel 47.
    let windows: [u16; 49] = [
        0x3f34, 0xbe08, 0xbf23, 0xbf2f, 0xbf1a, 0xbf34, 0xbf5a, 0x3e91, 0x3dfc, 0xbe6e, 0xbe95,
        0xbea7, 0xbea2, 0xbe2f, 0x3e68, 0x3ed8, 0x3ebe, 0x3e89, 0x3e41, 0x3d13, 0x3e6c, 0x3518,
        0xbd32, 0x3d1a, 0xbcbe, 0xbd9b, 0xbe81, 0xbeba, 0xbf2b, 0xbef6, 0xbf02, 0xbf1c, 0xbe1a,
        0xbf28, 0xbf21, 0xbf46, 0xbf46, 0xbf1b, 0xbf25, 0xbe9d, 0xbf50, 0xbf34, 0xbd6e, 0xbe9d,
        0xbdf4, 0xbed4, 0xbe63, 0xbedf, 0xbdb0,
    ];
    let shape = [58, 49, 20, 128];
    let mut values = vec![0.; shape.iter().product()];
    for (window, bits) in windows.iter().enumerate() {
        let offset = ((3 * 49 + window) * 20 + 16) * 128 + 47;
        values[offset] = f32::from_bits(u32::from(*bits) << 16);
    }
    let means = ops::mean_bf16_axis(&values, &shape, 1).unwrap();
    assert_eq!(means.len(), 58 * 20 * 128);
    assert_eq!(means[(3 * 20 + 16) * 128 + 47], -0.26171875);
}
