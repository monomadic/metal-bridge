//! GPU checks that need a Metal device. They test structure and determinism;
//! bit-identity against PyTorch captures is `examples/normal_reference.rs`.
#![cfg(target_os = "macos")]

use metal_bridge::random::{normal_bf16, permutation};

#[test]
fn normal_is_deterministic_and_advances_per_call() {
    let shape = [2, 3, 5, 7];
    let first = normal_bf16(32, 0, &shape).unwrap();
    assert_eq!(first.len(), 210);
    // The second call reuses the cached graph and must reproduce the bits.
    assert_eq!(normal_bf16(32, 0, &shape).unwrap(), first);
    assert_ne!(normal_bf16(32, 1, &shape).unwrap(), first);
    assert_ne!(normal_bf16(33, 0, &shape).unwrap(), first);
    let values: Vec<f32> = first
        .iter()
        .map(|&b| metal_bridge::bf16::to_f32(b))
        .collect();
    assert!(values.iter().all(|v| v.is_finite()));
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    assert!(mean.abs() < 0.3, "mean {mean}");
}

#[test]
fn permutation_is_a_permutation() {
    let p = permutation(32, 2, 4099).unwrap();
    let mut seen = vec![false; p.len()];
    for &i in &p {
        assert!(!std::mem::replace(&mut seen[i as usize], true));
    }
    assert_eq!(permutation(32, 2, 4099).unwrap(), p);
    assert_ne!(permutation(32, 3, 4099).unwrap(), p);
}

#[test]
fn concurrent_calls_agree() {
    let expected = normal_bf16(7, 4, &[64, 64]).unwrap();
    let threads: Vec<_> = (0..4)
        .map(|_| std::thread::spawn(|| normal_bf16(7, 4, &[64, 64]).unwrap()))
        .collect();
    for t in threads {
        assert_eq!(t.join().unwrap(), expected);
    }
}
