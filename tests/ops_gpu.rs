//! GPU checks for `ops` and `kernel` on inputs with exactly representable
//! results. Bit-identity against the Objective-C bridges they replaced is
//! recorded in `doc/metal-bridge-seedvr2-validation.json`.
#![cfg(target_os = "macos")]

use metal_bridge::ops::{self, Convolution, Precision};
use metal_bridge::{kernel, random};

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
