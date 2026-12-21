//! GPU checks for `Executable` and `compute`: a graph and two kernels encoded
//! into one command buffer over caller-owned buffers, on exact values.
#![cfg(target_os = "macos")]

use metal_bridge::compute::{self, dispatch, Argument, Grid, Kernels, MathMode};
use metal_bridge::sys::objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};
use metal_bridge::sys::objc2_metal_performance_shaders::{MPSCommandBuffer, MPSDataType};
use metal_bridge::sys::objc2_metal_performance_shaders_graph::MPSGraph;
use metal_bridge::{shape_array, Binding, Context, DataType, Executable};

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void scale(device float* x [[buffer(0)]], constant float& k [[buffer(1)]],
                  constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) { x[i] = x[i] * k; }
}
kernel void index2d(device float* y [[buffer(0)]], constant uint& w [[buffer(1)]],
                    constant uint& h [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x < w && g.y < h) { y[g.y * w + g.x] += float(g.y * 100 + g.x); }
}
"#;

#[test]
fn graph_and_kernels_share_one_command_buffer() {
    let context = Context::shared().unwrap();
    // y = a + b and z = a * b, two targets; feeds compiled in the order (a, b).
    // SAFETY: plain MPSGraph construction on tensors of this graph.
    let (graph, a, b, y, z) = unsafe {
        let g = MPSGraph::new();
        let shape = shape_array(&[2, 3]);
        let a = g.placeholderWithShape_dataType_name(Some(&shape), MPSDataType::Float32, None);
        let b = g.placeholderWithShape_dataType_name(Some(&shape), MPSDataType::Float32, None);
        let y = g.additionWithPrimaryTensor_secondaryTensor_name(&a, &b, None);
        let z = g.multiplicationWithPrimaryTensor_secondaryTensor_name(&a, &b, None);
        (g, a, b, y, z)
    };
    let exe = Executable::compile(context, graph, &[a, b], DataType::F32, &[y, z]).unwrap();
    let kernels = Kernels::compile(
        context,
        SOURCE,
        &["scale", "index2d"],
        MathMode::SafePrecise,
    )
    .unwrap();
    // Every math mode compiles; the same request comes back from the cache.
    for mode in [MathMode::Default, MathMode::NoFastMath] {
        Kernels::compile(context, SOURCE, &["scale"], mode).unwrap();
    }
    Kernels::compile(
        context,
        SOURCE,
        &["scale", "index2d"],
        MathMode::SafePrecise,
    )
    .unwrap();
    assert!(kernels.get("missing").is_err());

    let av = [1., 2., 3., 4., 5., 6.];
    let bv = [0.5, -1., 2., 0., 1., -2.];
    let up = |v: &[f32]| compute::upload(context, v).unwrap();
    let (ab, bb) = (up(&av), up(&bv));
    let (yb, zb) = (up(&[0.; 6]), up(&[0.; 6]));
    assert!(compute::write(&yb, &[0f32; 7]).is_err());
    assert!(compute::read::<f32>(&yb, 7).is_err());
    assert!(compute::buffer(context, 0).is_err());
    let queue = context.queue();
    // SAFETY: wraps a fresh command buffer of a live queue.
    let cb = unsafe {
        MPSCommandBuffer::commandBufferWithCommandBuffer(&queue.commandBuffer().unwrap())
    };
    let shape: &[usize] = &[2, 3];
    exe.encode(
        &cb,
        &[Binding::f32(&ab, shape), Binding::f32(&bb, shape)],
        &[Binding::f32(&yb, shape), Binding::f32(&zb, shape)],
    )
    .unwrap();
    // A graph input that does not fit its buffer is refused before encoding.
    assert!(exe
        .encode(
            &cb,
            &[Binding::f32(&ab, &[4, 3]), Binding::f32(&bb, shape)],
            &[Binding::f32(&yb, shape), Binding::f32(&zb, shape)],
        )
        .is_err());
    // SAFETY: the wrapped command buffer, not yet committed.
    let encoder = unsafe { cb.commandBuffer() }
        .computeCommandEncoder()
        .unwrap();
    let (k, n, w, h) = (2f32, 6u32, 3u32, 2u32);
    dispatch(
        &encoder,
        kernels.get("scale").unwrap(),
        &[
            Argument::Buffer(0, &yb),
            Argument::Bytes(1, &k.to_le_bytes()),
            Argument::Bytes(2, &n.to_le_bytes()),
        ],
        Grid::Linear {
            threads: 6,
            group: Some(4),
        },
    )
    .unwrap();
    dispatch(
        &encoder,
        kernels.get("index2d").unwrap(),
        &[
            Argument::Buffer(0, &zb),
            Argument::Bytes(1, &w.to_le_bytes()),
            Argument::Bytes(2, &h.to_le_bytes()),
        ],
        Grid::Planar {
            width: 3,
            height: 2,
        },
    )
    .unwrap();
    encoder.endEncoding();
    cb.commit();
    // SAFETY: the last underlying command buffer, after commit.
    let raw = unsafe { cb.commandBuffer() };
    raw.waitUntilCompleted();
    let want_y: Vec<f32> = av.iter().zip(&bv).map(|(a, b)| (a + b) * 2.).collect();
    let want_z: Vec<f32> = av
        .iter()
        .zip(&bv)
        .enumerate()
        .map(|(i, (a, b))| a * b + ((i / 3) * 100 + i % 3) as f32)
        .collect();
    assert_eq!(compute::read::<f32>(&yb, 6).unwrap(), want_y);
    assert_eq!(compute::read::<f32>(&zb, 6).unwrap(), want_z);
}
