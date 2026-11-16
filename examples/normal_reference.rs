//! Compare `random::normal_bf16` with captured PyTorch MPS draws.
//!
//! Usage: `normal_reference <dir> <seed> <d0,d1,..> <draws>`
//!
//! `<dir>/noise-<i>.f32` must hold draw `i` as little-endian F32 (BF16 values
//! widened), for `i` in `0..draws`. Prints one line per draw with the SHA-free
//! byte comparison and exits non-zero on any mismatch.
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 4 {
        eprintln!("usage: normal_reference <dir> <seed> <d0,d1,..> <draws>");
        return ExitCode::from(2);
    }
    let dir = std::path::Path::new(&args[0]);
    let seed: u64 = args[1].parse().expect("seed");
    let shape: Vec<usize> = args[2]
        .split(',')
        .map(|d| d.parse().expect("dim"))
        .collect();
    let draws: u64 = args[3].parse().expect("draws");
    let mut ok = true;
    for draw in 0..draws {
        let reference = std::fs::read(dir.join(format!("noise-{draw}.f32"))).expect("reference");
        let ours: Vec<u8> = metal_bridge::random::normal_bf16_f32(seed, draw, &shape)
            .expect("normal draw")
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let equal = ours == reference;
        let differing = ours
            .chunks(4)
            .zip(reference.chunks(4))
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "draw {draw}: {} elements, byte_equal={equal}, differing={differing}",
            ours.len() / 4
        );
        ok &= equal;
    }
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
