//! Time one 3x3 convolution at a VAE shape with the product computed in
//! BF16, Float16 or Float32, each from the same BF16 device tensors.
use metal_bridge::ops::chain::{self, build as b, Data, Feed};
use metal_bridge::sys::objc2_metal_performance_shaders::MPSDataType;
use metal_bridge::sys::objc2_metal_performance_shaders_graph::{
    MPSGraphConvolution2DOpDescriptor, MPSGraphPaddingStyle, MPSGraphTensorNamedDataLayout,
};
use std::time::Instant;

pub fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().unwrap())
        .collect();
    let (c, h, w) = (args[0], args[1], args[2]);
    let fill = |count: usize, scale: f32| -> Vec<f32> {
        (0..count)
            .map(|i| ((i * 2654435761) % 1009) as f32 / 1009. * scale - scale / 2.)
            .collect()
    };
    let x = Data::upload(&fill(c * h * w, 4.), &[1, c, h, w]).unwrap();
    let k = Data::upload(&fill(c * c * 9, 0.05), &[c, c, 3, 3]).unwrap();
    let feeds = [Feed::Data(&x), Feed::Data(&k)];
    let mut reference: Option<Vec<f32>> = None;
    for (name, kind) in [
        ("bf16", None),
        ("f16", Some(MPSDataType::Float16)),
        ("f32", Some(MPSDataType::Float32)),
    ] {
        let mut times = Vec::new();
        let mut out = None;
        for _ in 0..6 {
            let start = Instant::now();
            let result = chain::run(
                &format!("probe.conv.{name}:{c}:{h}:{w}"),
                |g| {
                    let inputs =
                        vec![b::placeholder(g, &[1, c, h, w]), b::placeholder(g, &[c, c, 3, 3])];
                    // SAFETY: casts and a convolution of tensors of this graph
                    // in the NCHW and OIHW layouts.
                    let y = unsafe {
                        let cast = |t| match kind {
                            Some(kind) => g.castTensor_toType_name(t, kind, None),
                            None => b::keep(g, t),
                        };
                        let d = MPSGraphConvolution2DOpDescriptor::descriptorWithStrideInX_strideInY_dilationRateInX_dilationRateInY_groups_paddingLeft_paddingRight_paddingTop_paddingBottom_paddingStyle_dataLayout_weightsLayout(
                            1, 1, 1, 1, 1, 1, 1, 1, 1,
                            MPSGraphPaddingStyle::Explicit,
                            MPSGraphTensorNamedDataLayout::NCHW,
                            MPSGraphTensorNamedDataLayout::OIHW,
                        )
                        .unwrap();
                        g.convolution2DWithSourceTensor_weightsTensor_descriptor_name(
                            &cast(&inputs[0]),
                            &cast(&inputs[1]),
                            &d,
                            None,
                        )
                    };
                    let y = match kind {
                        Some(_) => b::narrow(g, &b::wide(g, &y)),
                        None => b::keep(g, &y),
                    };
                    Ok((inputs, vec![y]))
                },
                &feeds,
                &[0],
            )
            .unwrap();
            times.push(start.elapsed().as_secs_f64());
            out = Some(result);
        }
        let values = out.unwrap().remove(0).download().unwrap();
        let differ = reference.as_ref().map(|r| {
            let n = r
                .iter()
                .zip(&values)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let worst = r
                .iter()
                .zip(&values)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            (n, worst)
        });
        times.sort_by(f64::total_cmp);
        println!(
            "{name:5} best {:.4}s median {:.4}s vs bf16 {differ:?} of {}",
            times[0],
            times[times.len() / 2],
            values.len()
        );
        reference.get_or_insert(values);
    }
}
