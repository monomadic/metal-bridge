//! The smallest possible metal-bridge program: one linear layer on the GPU,
//! then a whole-model graph built from the `resident::build` helpers.
//!
//! ```sh
//! cargo run --example hello_gpu
//! ```
//!
//! On a Mac this prints the results. Anywhere else it explains that the GPU
//! paths are macOS-only and exits cleanly, because the crate still compiles
//! there (that is what lets a cross-platform project depend on it).

use metal_bridge::{resident, Error};

fn main() {
    // y = x @ wᵀ + b   with x [2, 3], w [2, 3], b [2]  →  y [2, 2]
    let x = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let w = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0]; // picks column 0 and column 1
    let b = [10.0f32, 20.0];
    let mut y = [0.0f32; 4];

    match resident::linear(&x, &w, &b, (2, 2, 3), &mut y) {
        Ok(()) => println!("linear   -> {y:?}  (expected [11, 22, 14, 25])"),
        Err(Error::Unsupported) => {
            eprintln!("metal-bridge: GPU operations need macOS; the crate compiled, nothing ran.");
            return;
        }
        Err(e) => panic!("linear failed: {e}"),
    }

    // The same thing as a hand-assembled graph: placeholders in, one target out.
    // This is how a whole model is expressed — many builders, one graph, one run.
    #[cfg(target_os = "macos")]
    {
        use resident::build::*;
        let graph = metal_bridge::CachedGraph::build(|g| {
            let x = placeholder(g, &[2, 3]);
            let w = placeholder(g, &[2, 3]);
            let b = placeholder(g, &[2]);
            let y = linear(g, &x, &w, &b);
            Ok((vec![x, w, b], vec![y]))
        })
        .expect("build graph");

        let feeds = [
            resident::feed(&x, &[2, 3]).expect("feed x"),
            resident::feed(&w, &[2, 3]).expect("feed w"),
            resident::feed(&b, &[2]).expect("feed b"),
        ];
        let feeds: Vec<_> = feeds.iter().map(|f| &**f).collect();
        let out = resident::run_targets_core(&graph, &feeds, &[0]).expect("run graph");

        let mut bytes = [0u8; 16];
        metal_bridge::read_bytes(&out[0], metal_bridge::DataType::F32, &mut bytes).expect("read");
        let y2: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        println!("graph    -> {y2:?}");
        assert_eq!(
            y.to_vec(),
            y2,
            "the op and the hand-built graph must agree bit for bit"
        );
    }

    // Deterministic PyTorch-compatible noise, no GPU required for the counter itself.
    let key = metal_bridge::random::philox(0, 0);
    println!("philox   -> seed 0, offset 0 = {key:08x?}");
}
