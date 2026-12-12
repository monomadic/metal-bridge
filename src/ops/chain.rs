//! BF16 graphs whose results stay on the device and feed later graphs.
//!
//! A port builds its own graph with [`build`], runs it with [`run`] and gets
//! [`Data`] back: tensor data that never visits host memory until
//! [`Data::download`]. The builders round the way PyTorch-MPS does when each
//! BF16 operation is a separate graph: arithmetic runs in Float32 and
//! [`build::narrow`] rounds it to BF16 behind a UInt16 reinterpretation,
//! which stops MPSGraph removing the rounding or merging BF16 steps.
use std::sync::{Arc, LazyLock, Mutex};

use objc2::rc::{autoreleasepool, Retained};
pub use objc2_metal_performance_shaders_graph::{MPSGraph as Graph, MPSGraphTensor as Tensor};

use super::{imp, Bf16Linear, Precision};
use crate::graph::lock;
use crate::{CachedGraph, Context, GraphCache, GraphIo, Result, TensorData};

static GRAPHS: LazyLock<GraphCache> = LazyLock::new(|| GraphCache::new(256));

/// A BF16 tensor held on the Metal device.
pub struct Data {
    shape: Vec<usize>,
    data: Retained<TensorData>,
    /// The graph whose run produced `data`, kept alive with it.
    _graph: Option<Arc<Mutex<CachedGraph>>>,
}

// SAFETY: the tensor data is immutable after creation and only read by graph
// runs and downloads; the graph is behind its mutex.
unsafe impl Send for Data {}
unsafe impl Sync for Data {}

impl Data {
    /// Narrow host values to BF16 into a device buffer.
    pub fn upload(values: &[f32], shape: &[usize]) -> Result<Self> {
        super::check_len("device tensor", values, shape)?;
        imp::require_macos_14()?;
        let context = Context::shared()?;
        autoreleasepool(|_| {
            Ok(Self {
                shape: shape.to_vec(),
                data: imp::bf16_buffer(context, values, shape)?,
                _graph: None,
            })
        })
    }

    /// Read the tensor back, widened to F32.
    pub fn download(&self) -> Result<Vec<f32>> {
        autoreleasepool(|_| imp::read(&self.data, self.shape.iter().product(), Precision::Bf16))
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
}

/// One graph input: a device tensor, or a resident layer's weight `[n, k]` or
/// bias `[n]`.
#[derive(Clone, Copy)]
pub enum Feed<'a> {
    Data(&'a Data),
    Weight(&'a Bf16Linear),
    Bias(&'a Bf16Linear),
}

impl Feed<'_> {
    /// The shape of the placeholder this feed needs.
    pub fn shape(&self) -> Vec<usize> {
        match self {
            Feed::Data(data) => data.shape.clone(),
            Feed::Weight(layer) => vec![layer.n, layer.k],
            Feed::Bias(layer) => vec![layer.n],
        }
    }

    fn tensor_data(&self) -> &TensorData {
        match self {
            Feed::Data(data) => &data.data,
            Feed::Weight(layer) => &layer.weight,
            Feed::Bias(layer) => &layer.bias,
        }
    }
}

/// Look up (or build) the graph cached under `key`, run it with `feeds` paired
/// in order with its inputs, and return the outputs listed in `targets`.
/// Every targeted output must be BF16.
pub fn run(
    key: &str,
    build: impl FnOnce(&Graph) -> Result<GraphIo>,
    feeds: &[Feed<'_>],
    targets: &[usize],
) -> Result<Vec<Data>> {
    imp::require_macos_14()?;
    let context = Context::shared()?;
    autoreleasepool(|_| {
        let entry = GRAPHS.get_or_build(key, build)?;
        let graph = lock(&entry);
        let data: Vec<&TensorData> = feeds.iter().map(Feed::tensor_data).collect();
        let results = graph.run_targets(context, &data, targets)?;
        Ok(results
            .into_iter()
            .zip(targets)
            .map(|(data, &target)| Data {
                shape: build::shape(&graph.outputs[target]),
                data,
                _graph: Some(Arc::clone(&entry)),
            })
            .collect())
    })
}

/// Sub-graph builders. Each makes exactly the MPSGraph calls listed.
pub mod build {
    use objc2::rc::Retained;
    use objc2_foundation::{NSArray, NSData};
    use objc2_metal_performance_shaders::MPSDataType;

    use super::{Graph, Tensor};
    use crate::{shape_array, DataType};

    /// A BF16 placeholder.
    pub fn placeholder(graph: &Graph, shape: &[usize]) -> Retained<Tensor> {
        // SAFETY: a static placeholder on a live graph.
        unsafe {
            graph.placeholderWithShape_dataType_name(
                Some(&shape_array(shape)),
                DataType::BF16.mps(),
                None,
            )
        }
    }

    /// A tensor's static shape.
    pub fn shape(tensor: &Tensor) -> Vec<usize> {
        // SAFETY: a plain getter on a graph tensor.
        unsafe { tensor.shape() }
            .map(|s| s.iter().map(|n| n.as_usize()).collect())
            .unwrap_or_default()
    }

    /// `castTensor:Float32`.
    pub fn wide(graph: &Graph, x: &Tensor) -> Retained<Tensor> {
        // SAFETY: a cast of a tensor of this graph.
        unsafe { graph.castTensor_toType_name(x, MPSDataType::Float32, None) }
    }

    /// A BF16 tensor reinterpreted as UInt16 and back, so MPSGraph keeps the
    /// BF16 value instead of folding the operations around it.
    pub fn keep(graph: &Graph, x: &Tensor) -> Retained<Tensor> {
        // SAFETY: both types are 16 bits wide.
        unsafe {
            let bits = graph.reinterpretCastTensor_toType_name(x, MPSDataType::UInt16, None);
            graph.reinterpretCastTensor_toType_name(&bits, DataType::BF16.mps(), None)
        }
    }

    /// `castTensor:BFloat16` then [`keep`]: round a Float32 result to BF16.
    pub fn narrow(graph: &Graph, x: &Tensor) -> Retained<Tensor> {
        // SAFETY: a cast of a tensor of this graph.
        let rounded = unsafe { graph.castTensor_toType_name(x, DataType::BF16.mps(), None) };
        keep(graph, &rounded)
    }

    /// A Float32 scalar constant.
    pub fn scalar(graph: &Graph, value: f32) -> Retained<Tensor> {
        // SAFETY: a scalar constant on a live graph.
        unsafe { graph.constantWithScalar_dataType(f64::from(value), MPSDataType::Float32) }
    }

    /// `additionWithPrimaryTensor:secondaryTensor:`.
    pub fn add(graph: &Graph, a: &Tensor, b: &Tensor) -> Retained<Tensor> {
        // SAFETY: tensors of this graph with broadcastable shapes.
        unsafe { graph.additionWithPrimaryTensor_secondaryTensor_name(a, b, None) }
    }

    /// `subtractionWithPrimaryTensor:secondaryTensor:`.
    pub fn subtract(graph: &Graph, a: &Tensor, b: &Tensor) -> Retained<Tensor> {
        // SAFETY: tensors of this graph with broadcastable shapes.
        unsafe { graph.subtractionWithPrimaryTensor_secondaryTensor_name(a, b, None) }
    }

    /// `multiplicationWithPrimaryTensor:secondaryTensor:`.
    pub fn multiply(graph: &Graph, a: &Tensor, b: &Tensor) -> Retained<Tensor> {
        // SAFETY: tensors of this graph with broadcastable shapes.
        unsafe { graph.multiplicationWithPrimaryTensor_secondaryTensor_name(a, b, None) }
    }

    /// `divisionWithPrimaryTensor:secondaryTensor:`.
    pub fn divide(graph: &Graph, a: &Tensor, b: &Tensor) -> Retained<Tensor> {
        // SAFETY: tensors of this graph with broadcastable shapes.
        unsafe { graph.divisionWithPrimaryTensor_secondaryTensor_name(a, b, None) }
    }

    /// `squareRootWithTensor:`.
    pub fn square_root(graph: &Graph, x: &Tensor) -> Retained<Tensor> {
        // SAFETY: a tensor of this graph.
        unsafe { graph.squareRootWithTensor_name(x, None) }
    }

    /// `meanOfTensor:axes:` over one axis, which stays with length 1.
    pub fn mean(graph: &Graph, x: &Tensor, axis: usize) -> Retained<Tensor> {
        // SAFETY: the caller keeps the axis in range.
        unsafe { graph.meanOfTensor_axes_name(x, &shape_array(&[axis]), None) }
    }

    /// `reshapeTensor:withShape:`.
    pub fn reshape(graph: &Graph, x: &Tensor, shape: &[usize]) -> Retained<Tensor> {
        // SAFETY: the caller keeps the element count.
        unsafe { graph.reshapeTensor_withShape_name(x, &shape_array(shape), None) }
    }

    /// `transposeTensor:dimension:withDimension:`.
    pub fn transpose(graph: &Graph, x: &Tensor, a: usize, b: usize) -> Retained<Tensor> {
        // SAFETY: the caller keeps both axes in range.
        unsafe { graph.transposeTensor_dimension_withDimension_name(x, a, b, None) }
    }

    /// `sliceTensor:dimension:start:length:`.
    pub fn slice(
        graph: &Graph,
        x: &Tensor,
        axis: usize,
        start: usize,
        length: usize,
    ) -> Retained<Tensor> {
        // SAFETY: the caller keeps the range inside the axis.
        unsafe {
            graph.sliceTensor_dimension_start_length_name(
                x,
                axis,
                start as isize,
                length as isize,
                None,
            )
        }
    }

    /// `concatTensors:dimension:`.
    pub fn concat(graph: &Graph, tensors: &[&Tensor], axis: usize) -> Retained<Tensor> {
        // SAFETY: tensors of this graph that agree on every other axis.
        unsafe {
            graph.concatTensors_dimension_name(&NSArray::from_slice(tensors), axis as isize, None)
        }
    }

    /// `stackTensors:axis:`: a new axis of length `tensors.len()` at `axis`.
    pub fn stack(graph: &Graph, tensors: &[&Tensor], axis: usize) -> Retained<Tensor> {
        // SAFETY: tensors of this graph with one shape.
        unsafe { graph.stackTensors_axis_name(&NSArray::from_slice(tensors), axis as isize, None) }
    }

    /// `gatherWithUpdatesTensor:indicesTensor:axis:batchDimensions:0` with
    /// constant Int32 `indices`: entries of `x` along `axis`, in that order.
    pub fn gather(graph: &Graph, x: &Tensor, indices: &[u32], axis: usize) -> Retained<Tensor> {
        let bytes: Vec<u8> = indices
            .iter()
            .flat_map(|&i| (i as i32).to_ne_bytes())
            .collect();
        // SAFETY: the constant copies `bytes`; the caller keeps the indices
        // inside the axis.
        unsafe {
            let index = graph.constantWithData_shape_dataType(
                &NSData::with_bytes(&bytes),
                &shape_array(&[indices.len()]),
                MPSDataType::Int32,
            );
            graph.gatherWithUpdatesTensor_indicesTensor_axis_batchDimensions_name(
                x, &index, axis, 0, None,
            )
        }
    }

    /// For each element of BF16 `x`, the entry of the one-dimensional BF16
    /// `table` at the element's magnitude bits (its bit pattern without the
    /// sign): a per-element function of `|x|` evaluated by lookup.
    /// `reinterpretCast:UInt16`, `bitwiseAND` with 0x7fff, `castTensor:Int32`,
    /// `gatherWithUpdatesTensor:indicesTensor:axis:0`.
    pub fn lookup_magnitude(graph: &Graph, table: &Tensor, x: &Tensor) -> Retained<Tensor> {
        // SAFETY: tensors of this graph; BF16 and UInt16 are both 16 bits
        // wide. The caller's table covers every magnitude `x` can hold.
        unsafe {
            let bits = graph.reinterpretCastTensor_toType_name(x, MPSDataType::UInt16, None);
            let mask = graph.constantWithScalar_dataType(f64::from(0x7fff), MPSDataType::UInt16);
            let magnitude =
                graph.bitwiseANDWithPrimaryTensor_secondaryTensor_name(&bits, &mask, None);
            let index = graph.castTensor_toType_name(&magnitude, MPSDataType::Int32, None);
            graph.gatherWithUpdatesTensor_indicesTensor_axis_batchDimensions_name(
                table, &index, 0, 0, None,
            )
        }
    }

    /// `x @ transpose(w, 0, 1) + b`, all BF16, as [`crate::ops::Bf16Linear`].
    pub fn linear(graph: &Graph, x: &Tensor, w: &Tensor, b: &Tensor) -> Retained<Tensor> {
        // SAFETY: tensors of this graph; `x [m, k]`, `w [n, k]`, `b [n]`.
        unsafe {
            let transpose = graph.transposeTensor_dimension_withDimension_name(w, 0, 1, None);
            let product = graph
                .matrixMultiplicationWithPrimaryTensor_secondaryTensor_name(x, &transpose, None);
            graph.additionWithPrimaryTensor_secondaryTensor_name(&product, b, None)
        }
    }

    /// BF16 SiLU as [`crate::ops::silu_bf16`]: `x * sigmoid(x)` in Float32,
    /// rounded to BF16.
    pub fn silu(graph: &Graph, x: &Tensor) -> Retained<Tensor> {
        let f = wide(graph, x);
        // SAFETY: a tensor of this graph.
        let s = unsafe { graph.sigmoidWithTensor_name(&f, None) };
        narrow(graph, &multiply(graph, &f, &s))
    }

    /// Scaled dot-product attention as [`crate::ops::attention_bf16`]:
    /// `q`, `k`, `v` are BF16 `[1, heads, tokens, dim]`.
    pub fn attention(
        graph: &Graph,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        dim: usize,
    ) -> Retained<Tensor> {
        let scale = (1.0 / (dim as f64).sqrt()) as f32;
        // SAFETY: tensors of this graph with compatible shapes.
        unsafe {
            let kt = graph.transposeTensor_dimension_withDimension_name(k, 2, 3, None);
            let scores =
                graph.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name(q, &kt, None);
            let scores = multiply(graph, &wide(graph, &scores), &scalar(graph, scale));
            let sm = graph.softMaxWithTensor_axis_name(&scores, 3, None);
            let product =
                graph.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name(&sm, v, None);
            graph.castTensor_toType_name(&product, DataType::BF16.mps(), None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{build as b, *};
    use crate::bf16;

    fn round(v: f32) -> f32 {
        bf16::to_f32(bf16::from_f32(v))
    }
    fn noise(count: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed | 1;
        (0..count)
            .map(|_| {
                let mut sum = 0f32;
                for _ in 0..4 {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    sum += (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                }
                round(sum * scale)
            })
            .collect()
    }
    fn differing(a: &[f32], b: &[f32]) -> usize {
        a.iter()
            .zip(b)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
            + a.len().abs_diff(b.len())
    }

    fn run_one(
        key: &str,
        feeds: &[&Data],
        build: impl Fn(&Graph, &[Retained<Tensor>]) -> Retained<Tensor>,
    ) -> Vec<f32> {
        let feeds: Vec<Feed<'_>> = feeds.iter().map(|data| Feed::Data(data)).collect();
        let shapes: Vec<Vec<usize>> = feeds.iter().map(Feed::shape).collect();
        let outputs = run(
            key,
            |g| {
                let inputs: Vec<_> = shapes
                    .iter()
                    .map(|shape| b::placeholder(g, shape))
                    .collect();
                let output = build(g, &inputs);
                Ok((inputs, vec![output]))
            },
            &feeds,
            &[0],
        )
        .unwrap();
        outputs[0].download().unwrap()
    }

    /// Each rounded step of an RMS normalization equals host arithmetic on
    /// the standalone device mean, and a mean fed by another graph's output
    /// equals one fed from the host.
    #[test]
    #[ignore = "needs a Metal device"]
    fn rounded_steps_equal_host_arithmetic() {
        for (rows, width) in [(384usize, 2560usize), (7680, 128), (58, 2560)] {
            let x = noise(rows * width, 7 + rows as u64, 1.7);
            let squares: Vec<f32> = x.iter().map(|v| round(v * v)).collect();
            let means = crate::ops::mean_bf16(&squares, &[rows, width]).unwrap();
            let host: Vec<f32> = x
                .chunks(width)
                .zip(&means)
                .flat_map(|(row, mean)| {
                    let root = round(round(mean + 1e-5).sqrt());
                    row.iter().map(move |v| round(v / root))
                })
                .collect();
            let data = Data::upload(&x, &[rows, width]).unwrap();
            let key = |name: &str| format!("test.{name}:{rows}:{width}");
            let squared = run(
                &key("square"),
                |g| {
                    let p = b::placeholder(g, &[rows, width]);
                    let f = b::wide(g, &p);
                    let square = b::narrow(g, &b::multiply(g, &f, &f));
                    Ok((vec![p], vec![square]))
                },
                &[Feed::Data(&data)],
                &[0],
            )
            .unwrap()
            .remove(0);
            assert_eq!(differing(&squared.download().unwrap(), &squares), 0);
            let mean = run(
                &key("mean"),
                |g| {
                    let p = b::placeholder(g, &[rows, width]);
                    let mean = b::mean(g, &p, 1);
                    Ok((vec![p], vec![mean]))
                },
                &[Feed::Data(&squared)],
                &[0],
            )
            .unwrap()
            .remove(0);
            assert_eq!(differing(&mean.download().unwrap(), &means), 0);
            let normalized = run_one(&key("rms"), &[&data, &mean], |g, inputs| {
                let shifted =
                    b::narrow(g, &b::add(g, &b::wide(g, &inputs[1]), &b::scalar(g, 1e-5)));
                let root = b::narrow(g, &b::square_root(g, &b::wide(g, &shifted)));
                b::narrow(
                    g,
                    &b::divide(g, &b::wide(g, &inputs[0]), &b::wide(g, &root)),
                )
            });
            assert_eq!(differing(&normalized, &host), 0, "{rows}x{width}");
        }
    }

    #[test]
    #[ignore = "needs a Metal device"]
    fn lookup_gather_and_products_equal_host() {
        let (rows, width) = (97usize, 256usize);
        let x = noise(rows * width, 3, 40.);
        let y = noise(rows * width, 5, 0.3);
        // A table indexed by magnitude bits, covering every finite magnitude.
        let table: Vec<f32> = (0..0x8000u32)
            .map(|i| round((i as f32).sqrt() - 90.))
            .collect();
        let (xd, yd, td) = (
            Data::upload(&x, &[rows, width]).unwrap(),
            Data::upload(&y, &[rows, width]).unwrap(),
            Data::upload(&table, &[0x8000]).unwrap(),
        );
        let looked = run_one("test.lookup", &[&xd, &td], |g, inputs| {
            b::keep(g, &b::lookup_magnitude(g, &inputs[1], &inputs[0]))
        });
        let expected: Vec<f32> = x
            .iter()
            .map(|v| table[(v.to_bits() >> 16 & 0x7fff) as usize])
            .collect();
        assert_eq!(differing(&looked, &expected), 0);
        // round(round(x * y) + y) and a rotation, each product exact in Float32.
        let chained = run_one("test.chained", &[&xd, &yd], |g, inputs| {
            let (x, y) = (b::wide(g, &inputs[0]), b::wide(g, &inputs[1]));
            let product = b::narrow(g, &b::multiply(g, &x, &y));
            b::narrow(g, &b::add(g, &b::wide(g, &product), &y))
        });
        let expected: Vec<f32> = x
            .iter()
            .zip(&y)
            .map(|(x, y)| round(round(x * y) + y))
            .collect();
        assert_eq!(differing(&chained, &expected), 0);
        let order: Vec<u32> = (0..rows as u32).rev().collect();
        let gathered = run_one("test.gather", &[&xd], |g, inputs| {
            b::gather(g, &inputs[0], &order, 0)
        });
        let expected: Vec<f32> = x.chunks(width).rev().flatten().copied().collect();
        assert_eq!(differing(&gathered, &expected), 0);
    }
}
