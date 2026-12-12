//! Time what one graph run costs apart from its arithmetic: a scalar add on a
//! `ROWS`x`COLUMNS` BF16 device tensor, chained `DEPTH` times, as `DEPTH` graph
//! runs of one add each and as one graph run of `DEPTH` adds. The difference
//! over `DEPTH - 1` is the cost of a launch at that tensor size.
//! `cargo run --release -p metal-bridge --example launch_probe -- ROWS COLUMNS DEPTH`
//! With `conv CHANNELS HEIGHT WIDTH DEPTH` the chained step is a 3x3 convolution,
//! the VAE's unit of work, instead of an add. With `mean ROWS COLUMNS` it takes
//! the row means of a product inside the graph that computes the product and in
//! a graph of their own, and counts the means whose bits differ.
use metal_bridge::ops::chain::{self, build as b, Data, Feed};
use metal_bridge::sys::objc2_metal_performance_shaders_graph::{
    MPSGraphConvolution2DOpDescriptor, MPSGraphPaddingStyle, MPSGraphTensorNamedDataLayout,
};
use std::time::Instant;

fn best(run: &dyn Fn() -> Data) -> (f64, f64) {
    let mut times: Vec<f64> = (0..8)
        .map(|_| {
            let start = Instant::now();
            // The readback waits for the device, so queued work is counted.
            let value = run().download().unwrap()[0];
            std::hint::black_box(value);
            start.elapsed().as_secs_f64()
        })
        .collect();
    times.sort_by(f64::total_cmp);
    (times[0], times[times.len() / 2])
}
fn report(what: &str, depth: usize, separate: (f64, f64), fused: (f64, f64)) {
    println!(
        "{what}, depth {depth}: {depth} runs best {:.2} ms median {:.2} ms; 1 run best {:.2} ms median {:.2} ms; per boundary {:.3} ms",
        separate.0 * 1e3,
        separate.1 * 1e3,
        fused.0 * 1e3,
        fused.1 * 1e3,
        (separate.1 - fused.1) * 1e3 / (depth - 1) as f64
    );
}
fn convolutions(c: usize, h: usize, w: usize, depth: usize) {
    let x: Vec<f32> = (0..c * h * w)
        .map(|i| (i % 251) as f32 / 251. - 0.5)
        .collect();
    // Small kernels keep the chained values finite.
    let k: Vec<f32> = (0..c * c * 9)
        .map(|i| ((i * 2654435761) % 1009) as f32 / 1009. * 0.02 - 0.01)
        .collect();
    let x = Data::upload(&x, &[1, c, h, w]).unwrap();
    let k = Data::upload(&k, &[c, c, 3, 3]).unwrap();
    let chained = |steps: usize, x: &Data| {
        chain::run(
            &format!("probe.launch.conv:{c}:{h}:{w}:{steps}"),
            |g| {
                let inputs =
                    vec![b::placeholder(g, &[1, c, h, w]), b::placeholder(g, &[c, c, 3, 3])];
                let mut y = b::keep(g, &inputs[0]);
                for _ in 0..steps {
                    // SAFETY: a convolution of tensors of this graph in the NCHW
                    // and OIHW layouts.
                    let product = unsafe {
                        let d = MPSGraphConvolution2DOpDescriptor::descriptorWithStrideInX_strideInY_dilationRateInX_dilationRateInY_groups_paddingLeft_paddingRight_paddingTop_paddingBottom_paddingStyle_dataLayout_weightsLayout(
                            1, 1, 1, 1, 1, 1, 1, 1, 1,
                            MPSGraphPaddingStyle::Explicit,
                            MPSGraphTensorNamedDataLayout::NCHW,
                            MPSGraphTensorNamedDataLayout::OIHW,
                        )
                        .unwrap();
                        g.convolution2DWithSourceTensor_weightsTensor_descriptor_name(
                            &y, &inputs[1], &d, None,
                        )
                    };
                    y = b::narrow(g, &b::wide(g, &product));
                }
                Ok((inputs, vec![y]))
            },
            &[Feed::Data(x), Feed::Data(&k)],
            &[0],
        )
        .unwrap()
        .remove(0)
    };
    let separate = best(&|| (1..depth).fold(chained(1, &x), |y, _| chained(1, &y)));
    let fused = best(&|| chained(depth, &x));
    report(
        &format!("conv {c} channels {h}x{w}"),
        depth,
        separate,
        fused,
    );
}
fn means(rows: usize, columns: usize) {
    let mut differing = 0;
    let (mut together, mut apart) = (f64::MAX, f64::MAX);
    for seed in 0..4usize {
        let values: Vec<f32> = (0..rows * columns)
            .map(|i| (((i + seed * 7919) * 2654435761) % 4093) as f32 / 4093. * 6. - 3.)
            .collect();
        let x = Data::upload(&values, &[rows, columns]).unwrap();
        let run = |fused: bool, product: bool, x: &Data| {
            chain::run(
                &format!("probe.launch.mean:{rows}:{columns}:{fused}:{product}"),
                |g| {
                    let input = b::placeholder(g, &[rows, columns]);
                    let mut y = b::keep(g, &input);
                    if product {
                        y = b::narrow(g, &b::multiply(g, &b::wide(g, &y), &b::wide(g, &y)));
                    }
                    if fused || !product {
                        y = b::mean(g, &y, 1);
                    }
                    Ok((vec![input], vec![y]))
                },
                &[Feed::Data(x)],
                &[0],
            )
            .unwrap()
            .remove(0)
        };
        let (mut one, mut two) = (Vec::new(), Vec::new());
        for _ in 0..4 {
            let start = Instant::now();
            one = run(true, true, &x).download().unwrap();
            together = together.min(start.elapsed().as_secs_f64());
            let start = Instant::now();
            two = run(false, false, &run(false, true, &x)).download().unwrap();
            apart = apart.min(start.elapsed().as_secs_f64());
        }
        differing += one
            .iter()
            .zip(&two)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
    }
    println!(
        "mean {rows}x{columns}: {differing} of {} row means differ; one graph {:.2} ms, two graphs {:.2} ms",
        rows * 4,
        together * 1e3,
        apart * 1e3
    );
}
pub fn main() {
    let all: Vec<String> = std::env::args().skip(1).collect();
    if all.first().is_some_and(|a| a == "mean") {
        return means(all[1].parse().unwrap(), all[2].parse().unwrap());
    }
    if all.first().is_some_and(|a| a == "conv") {
        let n: Vec<usize> = all[1..].iter().map(|a| a.parse().unwrap()).collect();
        return convolutions(n[0], n[1], n[2], n[3]);
    }
    let args: Vec<usize> = all.iter().map(|a| a.parse().unwrap()).collect();
    let (rows, columns, depth) = (args[0], args[1], args[2]);
    let values: Vec<f32> = (0..rows * columns)
        .map(|i| (i % 251) as f32 / 251.)
        .collect();
    let x = Data::upload(&values, &[rows, columns]).unwrap();
    let chained = |adds: usize, x: &Data| {
        chain::run(
            &format!("probe.launch:{rows}:{columns}:{adds}"),
            |g| {
                let input = b::placeholder(g, &[rows, columns]);
                let mut y = b::keep(g, &input);
                for _ in 0..adds {
                    y = b::narrow(g, &b::add(g, &b::wide(g, &y), &b::scalar(g, 0.125)));
                }
                Ok((vec![input], vec![y]))
            },
            &[Feed::Data(x)],
            &[0],
        )
        .unwrap()
        .remove(0)
    };
    let separate = best(&|| (1..depth).fold(chained(1, &x), |y, _| chained(1, &y)));
    let fused = best(&|| chained(depth, &x));
    report(&format!("add {rows}x{columns}"), depth, separate, fused);
}
