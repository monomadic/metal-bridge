//! F32 graph operations on shared Metal buffers, with weights kept resident.
//!
//! These reproduce the graphs, feeds and run path of a hand-written bridge
//! that ports with F32 host orchestration used (topaz-kit's Astra engine was
//! the first). Every operand is a shared `MTLBuffer` wrapped with
//! `initWithMTLBuffer:shape:dataType:`. A host slice that was passed to
//! [`register`] is uploaded once (`newBufferWithBytes:`) and the same buffer
//! is fed on every later call; any other slice is copied into a new buffer
//! (`newBufferWithLength:` then a memory copy) for each call. Graphs are
//! cached by operation and shape in one least-recently-used cache of 2048. Each run writes into a new shared output buffer through
//! `runWithMTLCommandQueue:feeds:targetOperations:resultsDictionary:` and the
//! result is copied into the caller's slice. One process-wide lock covers
//! graph lookup, building and running, so runs never overlap; feed copies
//! and result copies happen outside it.
//!
//! [`run`] and [`build`] let a port assemble a whole model graph (for example
//! a decoder) on the same cache, feed path and lock.

use crate::{Error, Result};

#[cfg(target_os = "macos")]
use crate::ops::Convolution;

/// Mark `values` as a weight that may be uploaded once and kept on the device.
///
/// # Safety
///
/// The caller keeps `values` alive, unchanged and at the same address until
/// it calls [`unregister`] with the same slice. Feeds are matched by address
/// and length, so a different slice that later occupies the same memory
/// would otherwise be fed stale data.
pub unsafe fn register(values: &[f32]) {
    #[cfg(target_os = "macos")]
    imp::register(values);
    #[cfg(not(target_os = "macos"))]
    let _ = values;
}

/// Undo [`register`] and free the device copy. Call before freeing `values`.
pub fn unregister(values: &[f32]) {
    #[cfg(target_os = "macos")]
    imp::unregister(values);
    #[cfg(not(target_os = "macos"))]
    let _ = values;
}

fn check(name: &str, values: &[f32], count: usize) -> Result<()> {
    if values.len() != count {
        return Err(Error::InvalidShape(format!(
            "{name}: {} values, expected {count}",
            values.len()
        )));
    }
    Ok(())
}

fn product(dims: &[usize]) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| Error::InvalidShape(format!("{dims:?} overflows")))
}

/// Reject a feed whose slice does not hold exactly `shape`'s element count.
/// The device buffer is sized from the slice, so a larger shape would let the
/// graph read past its end.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn check_feed(values: &[f32], shape: &[usize]) -> Result<()> {
    let count = product(shape)?;
    if values.len() != count {
        return Err(Error::InvalidShape(format!(
            "feed of {} values for shape {shape:?} ({count} elements)",
            values.len()
        )));
    }
    Ok(())
}

/// Reject feeds that do not pair one-to-one with `placeholders` or whose
/// shapes hold a different element count from their placeholder's.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn check_feeds(feeds: &[Feed<'_>], placeholders: &[Vec<usize>]) -> Result<()> {
    if feeds.len() != placeholders.len() {
        return Err(Error::Graph(format!(
            "{} feeds for {} placeholders",
            feeds.len(),
            placeholders.len()
        )));
    }
    for (index, (feed, placeholder)) in feeds.iter().zip(placeholders).enumerate() {
        let (fed, expected) = (product(feed.shape)?, product(placeholder)?);
        if fed != expected {
            return Err(Error::InvalidShape(format!(
                "feed {index} has shape {:?}, placeholder is {placeholder:?}",
                feed.shape
            )));
        }
    }
    Ok(())
}

/// `y = x @ wᵀ + b` with `x [rows, inner]`, `w [outputs, inner]`,
/// `b [outputs]` into `output [rows, outputs]`.
///
/// Cached graph: three F32 placeholders, `transposeTensor:0,1` of the
/// weight, `matrixMultiplication`, `addition`.
pub fn linear(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    (rows, outputs, inner): (usize, usize, usize),
    output: &mut [f32],
) -> Result<()> {
    check("linear input", input, product(&[rows, inner])?)?;
    check("linear weight", weight, product(&[outputs, inner])?)?;
    check("linear bias", bias, outputs)?;
    check("linear output", output, product(&[rows, outputs])?)?;
    #[cfg(target_os = "macos")]
    {
        imp::linear(input, weight, bias, (rows, outputs, inner), output)
    }
    #[cfg(not(target_os = "macos"))]
    Err(Error::Unsupported)
}

/// Fused scaled dot-product attention, `q [batches, queries, width]`,
/// `k [batches, keys, width]`, `v [batches, keys, value_width]` into
/// `output [batches, queries, value_width]`.
///
/// Cached graph: `scaledDotProductAttentionWithQueryTensor:keyTensor:
/// valueTensor:scale:` with scale `(float)(1 / sqrt((double)width))`, no
/// mask. This is MPSGraph's fused kernel, not PyTorch's staged math. The
/// kernel needs `value_width == width` (MPSGraph aborts otherwise, so a
/// mismatch is rejected here). Needs macOS 15.
pub fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    (batches, queries, keys, width, value_width): (usize, usize, usize, usize, usize),
    output: &mut [f32],
) -> Result<()> {
    if value_width != width {
        return Err(Error::InvalidShape(format!(
            "fused attention value width {value_width} differs from {width}"
        )));
    }
    check("attention query", q, product(&[batches, queries, width])?)?;
    check("attention key", k, product(&[batches, keys, width])?)?;
    check(
        "attention value",
        v,
        product(&[batches, keys, value_width])?,
    )?;
    check(
        "attention output",
        output,
        product(&[batches, queries, value_width])?,
    )?;
    #[cfg(target_os = "macos")]
    {
        imp::attention(
            q,
            k,
            v,
            (batches, queries, keys, width, value_width),
            output,
        )
    }
    #[cfg(not(target_os = "macos"))]
    Err(Error::Unsupported)
}

/// Dense F32 convolution with bias (groups 1, dilation 1, explicit symmetric
/// padding) into `output [batch, out, output_extent…]`.
///
/// Cached graph, the same calls as [`crate::ops::convolution`]: rank 3 uses
/// `convolution3D` NCDHW/OIDHW, ranks 1 and 2 `convolution2D` NCHW/OIHW (rank
/// 1 as height 1), then `addition` of a `[1, out, 1, …]` bias placeholder.
#[cfg(target_os = "macos")]
pub fn convolution(
    geometry: &Convolution<'_>,
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    output: &mut [f32],
) -> Result<()> {
    imp::convolution(geometry, input, weight, bias, output)
}

/// Group normalization of `input [batch, channels, spatial]` with weight and
/// bias `[channels]`, computed entirely in the graph.
///
/// Cached graph: placeholders `x`, `w [1, channels, 1]`, `b [1, channels,
/// 1]`, then the [`build::group_norm`] sub-graph. With `temporal` the
/// statistics span the batch (`transposeTensor:0,1` first), as a temporal
/// VAE's group norm over `[channels, frames, …]` does.
#[allow(clippy::too_many_arguments)]
pub fn group_norm(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    (batch, channels, spatial): (usize, usize, usize),
    groups: usize,
    epsilon: f32,
    temporal: bool,
    output: &mut [f32],
) -> Result<()> {
    let count = product(&[batch, channels, spatial])?;
    check("norm input", input, count)?;
    check("norm weight", weight, channels)?;
    check("norm bias", bias, channels)?;
    check("norm output", output, count)?;
    if groups == 0 || !channels.is_multiple_of(groups) {
        return Err(Error::InvalidShape(format!(
            "{channels} channels in {groups} groups"
        )));
    }
    #[cfg(target_os = "macos")]
    {
        imp::group_norm(
            input,
            weight,
            bias,
            (batch, channels, spatial),
            groups,
            epsilon,
            temporal,
            output,
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (epsilon, temporal);
        Err(Error::Unsupported)
    }
}

/// A host slice and the shape it is fed with.
#[derive(Clone, Copy, Debug)]
pub struct Feed<'a> {
    pub values: &'a [f32],
    pub shape: &'a [usize],
}

/// Look up (or build) the graph cached under `key`, then run it with `feeds`
/// paired in order with its inputs and write its first output into `output`.
///
/// `feeds` is called with the graph's input placeholders (useful when the
/// builder chose them, as a whole-model graph does) after the lookup and
/// before the run; feed buffers are created outside the run lock.
///
/// Each feed is checked against its placeholder and fed as Float32, or
/// narrowed with [`feed_half`] when the placeholder is Float16. The run uses
/// MPSGraph's default optimisation level, which may place float16 work on the
/// Neural Engine; for large float16 graphs prefer [`run_targets_core`].
#[cfg(target_os = "macos")]
pub fn run<'a>(
    key: &str,
    build: impl FnOnce(&build::Graph) -> Result<crate::GraphIo>,
    feeds: impl FnOnce(usize) -> Result<Vec<Feed<'a>>>,
    output: &mut [f32],
) -> Result<()> {
    imp::run(key, build, feeds, output)
}

/// One shared-buffer feed for `values` with `shape`: the resident buffer when
/// `values` is registered (uploaded on first use), otherwise a fresh copy.
///
/// For graphs a port runs itself with [`run_targets`], for example a chain of
/// segments whose intermediate results stay on the device as tensor data.
#[cfg(target_os = "macos")]
pub fn feed(values: &[f32], shape: &[usize]) -> Result<objc2::rc::Retained<crate::TensorData>> {
    imp::feed(crate::Context::shared()?, values, shape)
}

/// [`feed`] in float16: `values` narrowed with [`crate::f16::from_f32`] into
/// a `Float16` tensor of `shape`, for a placeholder made by
/// [`build::placeholder_half`]. A registered slice is narrowed and uploaded
/// once and stays resident (apart from its float32 copy, which is uploaded
/// only if [`feed`] asks for it); an unregistered one is narrowed per call.
#[cfg(target_os = "macos")]
pub fn feed_half(
    values: &[f32],
    shape: &[usize],
) -> Result<objc2::rc::Retained<crate::TensorData>> {
    imp::feed_half(crate::Context::shared()?, values, shape)
}

/// Run `graph` under the same lock as every other operation here, with
/// `runWithMTLCommandQueue:feeds:targetTensors:targetOperations:` (see
/// [`crate::CachedGraph::run_targets`]), and return the targeted results as
/// device-resident tensor data that can feed a later graph directly.
#[cfg(target_os = "macos")]
pub fn run_targets(
    graph: &crate::CachedGraph,
    feeds: &[&crate::TensorData],
    targets: &[usize],
) -> Result<Vec<objc2::rc::Retained<crate::TensorData>>> {
    imp::run_targets(graph, feeds, targets)
}

/// [`run_targets`] compiled with core optimisations only
/// ([`crate::CachedGraph::run_targets_with`]): no Neural Engine placement.
/// For graphs fed float16 data, which MPSGraph would otherwise place there.
#[cfg(target_os = "macos")]
pub fn run_targets_core(
    graph: &crate::CachedGraph,
    feeds: &[&crate::TensorData],
    targets: &[usize],
) -> Result<Vec<objc2::rc::Retained<crate::TensorData>>> {
    imp::run_targets_core(graph, feeds, targets)
}

/// Build (or look up) the graph cached under `key` and compile it into an
/// `MPSGraphExecutable` for its placeholders' shapes and data types (F32, or
/// F16 from [`build::placeholder_half`]), targeting its first output, without
/// running it.
///
/// Compilation uses `compileWithDevice:feeds:targetTensors:targetOperations:
/// compilationDescriptor:` then `specializeWithDevice:inputTypes:
/// compilationDescriptor:` (input types in the executable's `feedTensors`
/// order), both with `waitForCompilationCompletion = YES`, so the work is done
/// here and not deferred to the first run. It happens outside the run lock, so
/// several shapes can compile while another graph runs. Executables are kept
/// by key, with the graph they were compiled from, in a least-recently-used
/// cache of 2048.
#[cfg(target_os = "macos")]
pub fn prepare(
    key: &str,
    build: impl FnOnce(&build::Graph) -> Result<crate::GraphIo>,
) -> Result<()> {
    imp::compiled(key, build).map(|_| ())
}

/// Like [`run`], but through the executable [`prepare`] makes (compiling it
/// first if needed): inputs are passed in its `feedTensors` order with
/// `runWithMTLCommandQueue:inputsArray:resultsArray:executionDescriptor:`,
/// into a new shared output buffer, under the run lock.
#[cfg(target_os = "macos")]
pub fn run_compiled<'a>(
    key: &str,
    build: impl FnOnce(&build::Graph) -> Result<crate::GraphIo>,
    feeds: impl FnOnce(usize) -> Result<Vec<Feed<'a>>>,
    output: &mut [f32],
) -> Result<()> {
    imp::run_compiled(key, build, feeds, output)
}

/// Sub-graph builders shared by the operations above and by ports that build
/// a whole model graph with [`run`]. Each one makes exactly the MPSGraph
/// calls listed, in that order.
#[cfg(target_os = "macos")]
pub mod build {
    use objc2::rc::Retained;
    use objc2::Message;
    use objc2_foundation::NSArray;
    use objc2_metal_performance_shaders::MPSDataType;
    pub use objc2_metal_performance_shaders_graph::{MPSGraph as Graph, MPSGraphTensor as Tensor};
    use objc2_metal_performance_shaders_graph::{
        MPSGraphConvolution2DOpDescriptor, MPSGraphConvolution3DOpDescriptor,
        MPSGraphFFTDescriptor, MPSGraphFFTScalingMode, MPSGraphPaddingMode, MPSGraphPaddingStyle,
        MPSGraphTensorNamedDataLayout,
    };

    use crate::{shape_array, Error, Result};

    /// An F32 placeholder.
    pub fn placeholder(graph: &Graph, shape: &[usize]) -> Retained<Tensor> {
        // SAFETY: a static placeholder on a live graph.
        unsafe {
            graph.placeholderWithShape_dataType_name(
                Some(&shape_array(shape)),
                MPSDataType::Float32,
                None,
            )
        }
    }

    /// A `Float16` placeholder, fed by [`super::feed_half`].
    pub fn placeholder_half(graph: &Graph, shape: &[usize]) -> Retained<Tensor> {
        // SAFETY: a static placeholder on a live graph.
        unsafe {
            graph.placeholderWithShape_dataType_name(
                Some(&shape_array(shape)),
                MPSDataType::Float16,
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

    /// `reshapeTensor:withShape:`.
    pub fn reshape(graph: &Graph, tensor: &Tensor, shape: &[usize]) -> Retained<Tensor> {
        // SAFETY: the caller keeps the element count; tensor belongs to graph.
        unsafe { graph.reshapeTensor_withShape_name(tensor, &shape_array(shape), None) }
    }

    /// `transposeTensor:dimension:withDimension:`.
    pub fn transpose(graph: &Graph, tensor: &Tensor, a: usize, b: usize) -> Retained<Tensor> {
        // SAFETY: the dimensions are within the tensor's rank.
        unsafe { graph.transposeTensor_dimension_withDimension_name(tensor, a, b, None) }
    }

    /// `additionWithPrimaryTensor:secondaryTensor:`.
    pub fn add(graph: &Graph, a: &Tensor, b: &Tensor) -> Retained<Tensor> {
        // SAFETY: broadcast-compatible tensors of this graph.
        unsafe { graph.additionWithPrimaryTensor_secondaryTensor_name(a, b, None) }
    }

    /// `multiplicationWithPrimaryTensor:secondaryTensor:`.
    pub fn multiply(graph: &Graph, a: &Tensor, b: &Tensor) -> Retained<Tensor> {
        // SAFETY: broadcast-compatible tensors of this graph.
        unsafe { graph.multiplicationWithPrimaryTensor_secondaryTensor_name(a, b, None) }
    }

    /// `constantWithScalar:dataType:Float32`.
    pub fn scalar(graph: &Graph, value: f64) -> Retained<Tensor> {
        // SAFETY: a scalar constant on a live graph.
        unsafe { graph.constantWithScalar_dataType(value, MPSDataType::Float32) }
    }

    /// `y = x @ transpose(w, 0, 1) + b`: `transposeTensor:0,1`,
    /// `matrixMultiplication`, `addition`.
    pub fn linear(graph: &Graph, x: &Tensor, w: &Tensor, b: &Tensor) -> Retained<Tensor> {
        let transposed = transpose(graph, w, 0, 1);
        // SAFETY: shapes are compatible for a matrix product.
        let product = unsafe {
            graph.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name(x, &transposed, None)
        };
        add(graph, &product, b)
    }

    /// `scaledDotProductAttentionWithQueryTensor:keyTensor:valueTensor:scale:`
    /// with scale `(float)(1 / sqrt((double)width))`. Needs macOS 15.
    pub fn attention(
        graph: &Graph,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        width: usize,
    ) -> Result<Retained<Tensor>> {
        if !objc2::available!(macos = 15.0) {
            return Err(Error::OsTooOld("fused attention requires macOS 15"));
        }
        let scale = (1.0 / (width as f64).sqrt()) as f32;
        // SAFETY: tensors of this graph with matching batch and width.
        Ok(unsafe {
            graph.scaledDotProductAttentionWithQueryTensor_keyTensor_valueTensor_scale_name(
                q, k, v, scale, None,
            )
        })
    }

    /// Dense convolution without bias, groups 1, dilation 1, explicit
    /// symmetric padding; `stride` and `padding` outermost first.
    ///
    /// Rank 3: `convolution3D` with an NCDHW/OIDHW descriptor. Ranks 1 and 2:
    /// `convolution2D` NCHW/OIHW, rank 1 as height 1 with stride 1 and no
    /// vertical padding.
    pub fn convolution(
        graph: &Graph,
        x: &Tensor,
        w: &Tensor,
        stride: &[usize],
        pad: &[usize],
    ) -> Result<Retained<Tensor>> {
        let rank = stride.len();
        if !(1..=3).contains(&rank) || pad.len() != rank {
            return Err(Error::InvalidShape(format!(
                "convolution stride {stride:?} padding {pad:?}"
            )));
        }
        // SAFETY: descriptors take plain integers; the tensors belong to this
        // graph and match the named layouts.
        unsafe {
            if rank == 3 {
                let d = MPSGraphConvolution3DOpDescriptor::descriptorWithStrideInX_strideInY_strideInZ_dilationRateInX_dilationRateInY_dilationRateInZ_groups_paddingLeft_paddingRight_paddingTop_paddingBottom_paddingFront_paddingBack_paddingStyle_dataLayout_weightsLayout(
                    stride[2], stride[1], stride[0], 1, 1, 1, 1,
                    pad[2], pad[2], pad[1], pad[1], pad[0], pad[0],
                    MPSGraphPaddingStyle::Explicit,
                    MPSGraphTensorNamedDataLayout::NCDHW,
                    MPSGraphTensorNamedDataLayout::OIDHW,
                )
                .ok_or_else(|| Error::Graph("convolution 3D descriptor".into()))?;
                Ok(graph
                    .convolution3DWithSourceTensor_weightsTensor_descriptor_name(x, w, &d, None))
            } else {
                let (sy, py) = if rank == 1 {
                    (1, 0)
                } else {
                    (stride[0], pad[0])
                };
                let (sx, px) = (stride[rank - 1], pad[rank - 1]);
                let d = MPSGraphConvolution2DOpDescriptor::descriptorWithStrideInX_strideInY_dilationRateInX_dilationRateInY_groups_paddingLeft_paddingRight_paddingTop_paddingBottom_paddingStyle_dataLayout_weightsLayout(
                    sx, sy, 1, 1, 1, px, px, py, py,
                    MPSGraphPaddingStyle::Explicit,
                    MPSGraphTensorNamedDataLayout::NCHW,
                    MPSGraphTensorNamedDataLayout::OIHW,
                )
                .ok_or_else(|| Error::Graph("convolution 2D descriptor".into()))?;
                Ok(graph
                    .convolution2DWithSourceTensor_weightsTensor_descriptor_name(x, w, &d, None))
            }
        }
    }

    /// Group normalization of `x [batch, channels, spatial]` with `w` and `b`
    /// shaped `[1, channels, 1]`, returning `[batch, channels, spatial]`.
    ///
    /// With `temporal`, `transposeTensor:0,1` first so the statistics span the
    /// batch. Then `reshapeTensor` to `[outer, groups, inner]`, `meanOfTensor`
    /// and `varianceOfTensor` on axis 2, `subtraction` of the mean,
    /// `constantWithScalar:epsilon`, `addition` to the variance,
    /// `squareRoot`, `division`, the reshape (and transpose) back, then
    /// `multiplication` by `w` and `addition` of `b`.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm(
        graph: &Graph,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        (batch, channels, spatial): (usize, usize, usize),
        groups: usize,
        epsilon: f32,
        temporal: bool,
    ) -> Retained<Tensor> {
        let (mut outer, mut inner) = (batch, channels / groups * spatial);
        let mut values = x.retain();
        if temporal {
            values = transpose(graph, x, 0, 1);
            outer = 1;
            inner *= batch;
        }
        let values = reshape(graph, &values, &[outer, groups, inner]);
        let axes = shape_array(&[2]);
        // SAFETY: tensors of this graph; axis 2 exists.
        let normalized = unsafe {
            let mean = graph.meanOfTensor_axes_name(&values, &axes, None);
            let variance = graph.varianceOfTensor_axes_name(&values, &axes, None);
            let centered =
                graph.subtractionWithPrimaryTensor_secondaryTensor_name(&values, &mean, None);
            let eps = scalar(graph, f64::from(epsilon));
            let denominator = graph.squareRootWithTensor_name(&add(graph, &variance, &eps), None);
            graph.divisionWithPrimaryTensor_secondaryTensor_name(&centered, &denominator, None)
        };
        let normalized = if temporal {
            let n = reshape(graph, &normalized, &[channels, batch, spatial]);
            transpose(graph, &n, 0, 1)
        } else {
            reshape(graph, &normalized, &shape(x))
        };
        add(graph, &multiply(graph, &normalized, w), b)
    }

    /// `x / (1 + exp(-x))`: `constantWithScalar:1`, `negative`, `exponent`,
    /// `addition`, `division`.
    pub fn silu(graph: &Graph, x: &Tensor) -> Retained<Tensor> {
        let one = scalar(graph, 1.0);
        // SAFETY: tensors of this graph.
        unsafe {
            let negative = graph.negativeWithTensor_name(x, None);
            let exp = graph.exponentWithTensor_name(&negative, None);
            let denominator = add(graph, &one, &exp);
            graph.divisionWithPrimaryTensor_secondaryTensor_name(x, &denominator, None)
        }
    }

    /// `broadcastTensor:toShape:`.
    pub fn broadcast(graph: &Graph, tensor: &Tensor, shape: &[usize]) -> Retained<Tensor> {
        // SAFETY: the target shape is broadcast-compatible.
        unsafe { graph.broadcastTensor_toShape_name(tensor, &shape_array(shape), None) }
    }

    /// `reLUWithTensor:`.
    pub fn relu(graph: &Graph, x: &Tensor) -> Retained<Tensor> {
        // SAFETY: a tensor of this graph.
        unsafe { graph.reLUWithTensor_name(x, None) }
    }

    /// `sigmoidWithTensor:`.
    pub fn sigmoid(graph: &Graph, x: &Tensor) -> Retained<Tensor> {
        // SAFETY: a tensor of this graph.
        unsafe { graph.sigmoidWithTensor_name(x, None) }
    }

    /// `padTensor:withPaddingMode:Reflect` with the same amount before and
    /// after each axis; `pad` has one entry per axis of `x`. Each entry must
    /// be smaller than its axis, as reflection needs.
    pub fn pad_reflect(graph: &Graph, x: &Tensor, pad: &[usize]) -> Retained<Tensor> {
        let amounts = shape_array(pad);
        // SAFETY: one padding per axis of a tensor of this graph.
        unsafe {
            graph.padTensor_withPaddingMode_leftPadding_rightPadding_constantValue_name(
                x,
                MPSGraphPaddingMode::Reflect,
                &amounts,
                &amounts,
                0.0,
                None,
            )
        }
    }

    /// `castTensor:toType:` to `Float16` (`half`) or `Float32`: for a graph
    /// that keeps weights in half precision and computes in single, or the
    /// reverse. Run graphs fed float16 data with [`super::run_targets_core`].
    pub fn cast(graph: &Graph, x: &Tensor, half: bool) -> Retained<Tensor> {
        let to = if half {
            MPSDataType::Float16
        } else {
            MPSDataType::Float32
        };
        // SAFETY: a tensor of this graph.
        unsafe { graph.castTensor_toType_name(x, to, None) }
    }

    /// `matrixMultiplicationWithPrimaryTensor:secondaryTensor:` on the last
    /// two axes, batch axes broadcast. For `x @ wᵀ + b` use [`linear`].
    pub fn matmul(graph: &Graph, a: &Tensor, b: &Tensor) -> Retained<Tensor> {
        // SAFETY: shapes are compatible for a matrix product.
        unsafe { graph.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name(a, b, None) }
    }

    /// `softMaxWithTensor:axis:`: MPSGraph's fused softmax. PyTorch-MPS
    /// lowers `torch.softmax` to this same call, so staged attention that
    /// adds a bias to the scores before normalising (T5's relative position
    /// bias, a causal or padding mask) composes [`matmul`], [`add`] and this.
    pub fn softmax(graph: &Graph, x: &Tensor, axis: usize) -> Retained<Tensor> {
        // SAFETY: the axis exists on a tensor of this graph.
        unsafe { graph.softMaxWithTensor_axis_name(x, axis as isize, None) }
    }

    /// `negativeWithTensor:`.
    pub fn negative(graph: &Graph, x: &Tensor) -> Retained<Tensor> {
        // SAFETY: a tensor of this graph.
        unsafe { graph.negativeWithTensor_name(x, None) }
    }

    /// `exponentWithTensor:` (base e).
    pub fn exp(graph: &Graph, x: &Tensor) -> Retained<Tensor> {
        // SAFETY: a tensor of this graph.
        unsafe { graph.exponentWithTensor_name(x, None) }
    }

    /// `sinWithTensor:`.
    pub fn sin(graph: &Graph, x: &Tensor) -> Retained<Tensor> {
        // SAFETY: a tensor of this graph.
        unsafe { graph.sinWithTensor_name(x, None) }
    }

    /// `cosWithTensor:`.
    pub fn cos(graph: &Graph, x: &Tensor) -> Retained<Tensor> {
        // SAFETY: a tensor of this graph.
        unsafe { graph.cosWithTensor_name(x, None) }
    }

    /// `squareWithTensor:`. PyTorch lowers `x * x` and `x.pow(2)` with a
    /// literal exponent to this; a runtime exponent needs
    /// [`crate::kernel::powr_abs`].
    pub fn square(graph: &Graph, x: &Tensor) -> Retained<Tensor> {
        // SAFETY: a tensor of this graph.
        unsafe { graph.squareWithTensor_name(x, None) }
    }

    /// `reciprocalSquareRootWithTensor:`: what PyTorch-MPS emits for
    /// `torch.rsqrt` (T5's layer norm). Not interchangeable with
    /// `1 / sqrt(x)`, which [`group_norm`] uses because its reference did.
    pub fn rsqrt(graph: &Graph, x: &Tensor) -> Retained<Tensor> {
        // SAFETY: a tensor of this graph.
        unsafe { graph.reciprocalSquareRootWithTensor_name(x, None) }
    }

    /// `varianceOfTensor:axes:` (population variance, reduced axes kept
    /// with length one), the partner of [`mean`].
    pub fn variance(graph: &Graph, x: &Tensor, axes: &[usize]) -> Retained<Tensor> {
        // SAFETY: the axes exist on a tensor of this graph.
        unsafe { graph.varianceOfTensor_axes_name(x, &shape_array(axes), None) }
    }

    /// `normalizationWithTensor:meanTensor:varianceTensor:gammaTensor:
    /// betaTensor:epsilon:`: `(x − mean) / sqrt(variance + ε) · γ + β` as one
    /// MPSGraph op, which is how PyTorch-MPS lowers `F.layer_norm`. `gamma`
    /// and `beta` may be `None`; pass [`mean`] and [`variance`] over the
    /// normalised axes.
    #[allow(clippy::too_many_arguments)]
    pub fn normalization(
        graph: &Graph,
        x: &Tensor,
        mean: &Tensor,
        variance: &Tensor,
        gamma: Option<&Tensor>,
        beta: Option<&Tensor>,
        epsilon: f32,
    ) -> Retained<Tensor> {
        // SAFETY: tensors of this graph, broadcast-compatible with `x`.
        unsafe {
            graph.normalizationWithTensor_meanTensor_varianceTensor_gammaTensor_betaTensor_epsilon_name(
                x, mean, variance, gamma, beta, epsilon, None,
            )
        }
    }

    /// Dense convolution with dilation, rank 1 or 2, groups 1, explicit
    /// symmetric padding; `stride`, `pad` and `dilation` outermost first.
    /// Rank 1 runs as `convolution2D` NCHW/OIHW with height 1, like
    /// [`convolution`], which this generalises (`dilation` all 1 builds the
    /// same descriptor).
    pub fn convolution_dilated(
        graph: &Graph,
        x: &Tensor,
        w: &Tensor,
        stride: &[usize],
        pad: &[usize],
        dilation: &[usize],
    ) -> Result<Retained<Tensor>> {
        let rank = stride.len();
        if !(1..=2).contains(&rank) || pad.len() != rank || dilation.len() != rank {
            return Err(Error::InvalidShape(format!(
                "dilated convolution stride {stride:?} padding {pad:?} dilation {dilation:?}"
            )));
        }
        let (sy, py, dy) = if rank == 1 {
            (1, 0, 1)
        } else {
            (stride[0], pad[0], dilation[0])
        };
        let (sx, px, dx) = (stride[rank - 1], pad[rank - 1], dilation[rank - 1]);
        // SAFETY: descriptors take plain integers; the tensors belong to this
        // graph and match the named layouts.
        unsafe {
            let d = MPSGraphConvolution2DOpDescriptor::descriptorWithStrideInX_strideInY_dilationRateInX_dilationRateInY_groups_paddingLeft_paddingRight_paddingTop_paddingBottom_paddingStyle_dataLayout_weightsLayout(
                sx, sy, dx, dy, 1, px, px, py, py,
                MPSGraphPaddingStyle::Explicit,
                MPSGraphTensorNamedDataLayout::NCHW,
                MPSGraphTensorNamedDataLayout::OIHW,
            )
            .ok_or_else(|| Error::Graph("dilated convolution 2D descriptor".into()))?;
            Ok(graph.convolution2DWithSourceTensor_weightsTensor_descriptor_name(x, w, &d, None))
        }
    }

    /// `subtractionWithPrimaryTensor:secondaryTensor:`.
    pub fn subtract(graph: &Graph, a: &Tensor, b: &Tensor) -> Retained<Tensor> {
        // SAFETY: broadcast-compatible tensors of this graph.
        unsafe { graph.subtractionWithPrimaryTensor_secondaryTensor_name(a, b, None) }
    }

    /// `divisionWithPrimaryTensor:secondaryTensor:`.
    pub fn divide(graph: &Graph, a: &Tensor, b: &Tensor) -> Retained<Tensor> {
        // SAFETY: broadcast-compatible tensors of this graph.
        unsafe { graph.divisionWithPrimaryTensor_secondaryTensor_name(a, b, None) }
    }

    /// `squareRootWithTensor:`.
    pub fn square_root(graph: &Graph, x: &Tensor) -> Retained<Tensor> {
        // SAFETY: a tensor of this graph.
        unsafe { graph.squareRootWithTensor_name(x, None) }
    }

    /// `tanhWithTensor:`.
    pub fn tanh(graph: &Graph, x: &Tensor) -> Retained<Tensor> {
        // SAFETY: a tensor of this graph.
        unsafe { graph.tanhWithTensor_name(x, None) }
    }

    /// `meanOfTensor:axes:`; each reduced axis is kept with length one.
    pub fn mean(graph: &Graph, x: &Tensor, axes: &[usize]) -> Retained<Tensor> {
        // SAFETY: the axes exist on a tensor of this graph.
        unsafe { graph.meanOfTensor_axes_name(x, &shape_array(axes), None) }
    }

    /// `padTensor:withPaddingMode:Constant` with zeros: `before` and `after`
    /// have one entry per axis of `x`.
    ///
    /// For tensors of at most four dimensions: on five, MPSGraph (macOS 26.5)
    /// returns wrong values and the device may reject the command buffer.
    /// Join a broadcast zero block with [`concat()`] there.
    pub fn pad_zero(
        graph: &Graph,
        x: &Tensor,
        before: &[usize],
        after: &[usize],
    ) -> Retained<Tensor> {
        // SAFETY: one padding per axis of a tensor of this graph.
        unsafe {
            graph.padTensor_withPaddingMode_leftPadding_rightPadding_constantValue_name(
                x,
                MPSGraphPaddingMode::Constant,
                &shape_array(before),
                &shape_array(after),
                0.0,
                None,
            )
        }
    }

    /// `concatTensors:dimension:`.
    pub fn concat(graph: &Graph, tensors: &[&Tensor], axis: usize) -> Retained<Tensor> {
        let array = NSArray::from_slice(tensors);
        // SAFETY: tensors of this graph that agree on every other axis.
        unsafe { graph.concatTensors_dimension_name(&array, axis as isize, None) }
    }

    /// `stackTensors:axis:`: a new axis of length `tensors.len()` at `axis`.
    pub fn stack(graph: &Graph, tensors: &[&Tensor], axis: usize) -> Retained<Tensor> {
        let array = NSArray::from_slice(tensors);
        // SAFETY: tensors of this graph with one shape.
        unsafe { graph.stackTensors_axis_name(&array, axis as isize, None) }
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

    /// Transposed 2-D convolution without bias, groups 1, dilation 1, as
    /// PyTorch's `ConvTranspose2d`: `x [n, in, h, w]`, `w [in, out, kh, kw]`
    /// (PyTorch's own layout, which is OIHW of the forward convolution this
    /// is the transpose of), explicit symmetric `pad`, and the result shape
    /// `output [n, out, h', w']`, which carries any output padding.
    ///
    /// `convolutionTranspose2DWithSourceTensor:weightsTensor:outputShape:
    /// descriptor:` with an NCHW/OIHW descriptor.
    pub fn convolution_transpose(
        graph: &Graph,
        x: &Tensor,
        w: &Tensor,
        stride: [usize; 2],
        pad: [usize; 2],
        output: &[usize],
    ) -> Result<Retained<Tensor>> {
        // SAFETY: descriptors take plain integers; the tensors belong to this
        // graph and match the named layouts.
        unsafe {
            let d = MPSGraphConvolution2DOpDescriptor::descriptorWithStrideInX_strideInY_dilationRateInX_dilationRateInY_groups_paddingLeft_paddingRight_paddingTop_paddingBottom_paddingStyle_dataLayout_weightsLayout(
                stride[1], stride[0], 1, 1, 1, pad[1], pad[1], pad[0], pad[0],
                MPSGraphPaddingStyle::Explicit,
                MPSGraphTensorNamedDataLayout::NCHW,
                MPSGraphTensorNamedDataLayout::OIHW,
            )
            .ok_or_else(|| Error::Graph("transposed convolution descriptor".into()))?;
            Ok(graph
                .convolutionTranspose2DWithSourceTensor_weightsTensor_outputShape_descriptor_name(
                    x,
                    w,
                    &shape_array(output),
                    &d,
                    None,
                ))
        }
    }

    fn fft_descriptor(inverse: bool, odd: bool) -> Result<Retained<MPSGraphFFTDescriptor>> {
        if !objc2::available!(macos = 14.0) {
            return Err(Error::OsTooOld("Fourier transforms require macOS 14"));
        }
        // SAFETY: a fresh descriptor and plain setters.
        unsafe {
            let d = MPSGraphFFTDescriptor::descriptor()
                .ok_or_else(|| Error::Graph("Fourier transform descriptor".into()))?;
            d.setInverse(inverse);
            d.setScalingMode(MPSGraphFFTScalingMode::Unitary);
            d.setRoundToOddHermitean(odd);
            Ok(d)
        }
    }

    /// Real-input Fourier transform over `axes` with unitary scaling
    /// (`torch.fft.rfftn(norm="ortho")`), as its real and imaginary parts.
    /// The last axis in `axes` keeps `n / 2 + 1` entries. Needs macOS 14.
    ///
    /// `realToHermiteanFFTWithTensor:axes:descriptor:`, then
    /// `realPartOfTensor` and `imaginaryPartOfTensor`.
    pub fn real_fft(
        graph: &Graph,
        x: &Tensor,
        axes: &[usize],
    ) -> Result<(Retained<Tensor>, Retained<Tensor>)> {
        let d = fft_descriptor(false, false)?;
        // SAFETY: axes are within the tensor's last four dimensions.
        unsafe {
            let spectrum = graph.realToHermiteanFFTWithTensor_axes_descriptor_name(
                x,
                &shape_array(axes),
                &d,
                None,
            );
            Ok((
                graph.realPartOfTensor_name(&spectrum, None),
                graph.imaginaryPartOfTensor_name(&spectrum, None),
            ))
        }
    }

    /// The inverse of [`real_fft`] (`torch.fft.irfftn(norm="ortho")`): a real
    /// tensor from the half spectrum `real + i·imaginary`. `odd` says the
    /// restored last axis has odd length. Needs macOS 14.
    ///
    /// `complexTensorWithRealTensor:imaginaryTensor:`, then
    /// `HermiteanToRealFFTWithTensor:axes:descriptor:` (inverse, unitary).
    pub fn inverse_real_fft(
        graph: &Graph,
        real: &Tensor,
        imaginary: &Tensor,
        axes: &[usize],
        odd: bool,
    ) -> Result<Retained<Tensor>> {
        let d = fft_descriptor(true, odd)?;
        // SAFETY: two real tensors of one shape on this graph.
        unsafe {
            let spectrum =
                graph.complexTensorWithRealTensor_imaginaryTensor_name(real, imaginary, None);
            Ok(graph.HermiteanToRealFFTWithTensor_axes_descriptor_name(
                &spectrum,
                &shape_array(axes),
                &d,
                None,
            ))
        }
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use std::collections::{HashMap, HashSet};
    use std::ptr::NonNull;
    use std::sync::Arc;
    use std::sync::{LazyLock, Mutex, PoisonError};

    use objc2::rc::{autoreleasepool, Retained};
    use objc2::runtime::ProtocolObject;
    use objc2::AnyThread;
    use objc2_foundation::NSArray;
    use objc2_foundation::NSDictionary;
    use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};
    use objc2_metal_performance_shaders::MPSDataType;
    use objc2_metal_performance_shaders_graph::{
        MPSGraph, MPSGraphCompilationDescriptor, MPSGraphDevice, MPSGraphExecutable,
        MPSGraphShapedType, MPSGraphTensor, MPSGraphType,
    };

    use super::{build, Feed};
    use crate::graph::{lock, GraphIo};
    use crate::lru::Lru;
    use crate::ops::Convolution;
    use crate::{shape_array, Context, Error, GraphCache, Result, TensorData};

    type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

    struct Registry {
        registered: HashSet<(usize, usize)>,
        resident: HashMap<(usize, usize), Buffer>,
        /// Float16 copies of registered slices, made by `feed_half`.
        half: HashMap<(usize, usize), Buffer>,
    }
    struct Shared(Mutex<Registry>);
    // SAFETY: Metal buffers may be used from any thread; the map is behind a
    // mutex.
    unsafe impl Send for Shared {}
    unsafe impl Sync for Shared {}

    static REGISTRY: LazyLock<Shared> = LazyLock::new(|| {
        Shared(Mutex::new(Registry {
            registered: HashSet::new(),
            resident: HashMap::new(),
            half: HashMap::new(),
        }))
    });
    /// Graphs (and compiled executables) kept at once.
    const CAPACITY: usize = 2048;
    static GRAPHS: LazyLock<GraphCache> = LazyLock::new(|| GraphCache::new(CAPACITY));
    /// Held for graph lookup, building and running, so runs never overlap.
    static RUN: Mutex<()> = Mutex::new(());

    fn key(values: &[f32]) -> (usize, usize) {
        (values.as_ptr() as usize, values.len())
    }

    fn registry() -> std::sync::MutexGuard<'static, Registry> {
        REGISTRY.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn register(values: &[f32]) {
        if Context::shared().is_ok() {
            registry().registered.insert(key(values));
        }
    }

    pub(super) fn unregister(values: &[f32]) {
        if Context::shared().is_ok() {
            let mut r = registry();
            r.registered.remove(&key(values));
            r.resident.remove(&key(values));
            r.half.remove(&key(values));
        }
    }

    /// Byte copy split across eight threads from 8 MiB up; the bytes are the
    /// same either way.
    fn copy(dst: &mut [u8], src: &[u8]) {
        if src.len() < 8 << 20 {
            dst.copy_from_slice(src);
            return;
        }
        let step = src.len().div_ceil(8);
        std::thread::scope(|s| {
            for (d, c) in dst.chunks_mut(step).zip(src.chunks(step)) {
                s.spawn(move || d.copy_from_slice(c));
            }
        });
    }

    fn bytes(values: &[f32]) -> &[u8] {
        // SAFETY: u8 has no alignment or validity requirements; same memory.
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
    }

    /// The CPU view of a shared buffer of at least `length` bytes.
    ///
    /// # Safety
    ///
    /// No other view of the buffer, and no GPU work on it, may be live.
    #[allow(clippy::mut_from_ref)]
    unsafe fn contents(buffer: &Buffer, length: usize) -> &mut [u8] {
        // SAFETY: a shared buffer of at least `length` bytes, CPU-visible.
        unsafe { std::slice::from_raw_parts_mut(buffer.contents().as_ptr().cast(), length) }
    }

    fn new_buffer(context: &Context, length: usize) -> Result<Buffer> {
        context
            .device()
            .newBufferWithLength_options(length, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error::Allocation(format!("{length}-byte Metal buffer")))
    }

    /// A shared-buffer feed: the resident buffer for a registered slice
    /// (uploaded on first use), otherwise a fresh copy.
    pub(super) fn feed(
        context: &Context,
        values: &[f32],
        shape: &[usize],
    ) -> Result<Retained<TensorData>> {
        super::check_feed(values, shape)?;
        let length = values.len().max(1) * 4;
        let resident = {
            let mut r = registry();
            if r.registered.contains(&key(values)) {
                Some(match r.resident.get(&key(values)) {
                    Some(buffer) => buffer.clone(),
                    // An empty slice may dangle, so it gets a zeroed buffer
                    // of the minimum length instead of a read through it.
                    None if values.is_empty() => {
                        let buffer = new_buffer(context, length)?;
                        r.resident.insert(key(values), buffer.clone());
                        buffer
                    }
                    None => {
                        // SAFETY: the registered slice is non-empty and covers
                        // values.len() * 4 == length readable bytes; Metal
                        // copies them now.
                        let buffer = unsafe {
                            context.device().newBufferWithBytes_length_options(
                                NonNull::new_unchecked(values.as_ptr().cast_mut().cast()),
                                length,
                                MTLResourceOptions::StorageModeShared,
                            )
                        }
                        .ok_or_else(|| Error::Allocation(format!("{length}-byte Metal buffer")))?;
                        r.resident.insert(key(values), buffer.clone());
                        buffer
                    }
                })
            } else {
                None
            }
        };
        let buffer = match resident {
            Some(buffer) => buffer,
            None => {
                let buffer = new_buffer(context, length)?;
                let source = bytes(values);
                // SAFETY: the new buffer is not shared yet.
                copy(
                    unsafe { &mut contents(&buffer, length)[..source.len()] },
                    source,
                );
                buffer
            }
        };
        // SAFETY: buffer, shape and data type describe the same tensor.
        Ok(unsafe {
            TensorData::initWithMTLBuffer_shape_dataType(
                TensorData::alloc(),
                &buffer,
                &shape_array(shape),
                MPSDataType::Float32,
            )
        })
    }

    fn narrowed(context: &Context, values: &[f32]) -> Result<Buffer> {
        let length = values.len().max(1) * 2;
        let buffer = new_buffer(context, length)?;
        // SAFETY: the new buffer is not shared yet; any u16 slot is valid.
        let out = unsafe {
            std::slice::from_raw_parts_mut(buffer.contents().as_ptr().cast::<u16>(), values.len())
        };
        let step = values.len().div_ceil(8).max(1 << 20);
        std::thread::scope(|s| {
            for (o, v) in out.chunks_mut(step).zip(values.chunks(step)) {
                s.spawn(move || crate::f16::narrow_into(v, o));
            }
        });
        Ok(buffer)
    }

    pub(super) fn feed_half(
        context: &Context,
        values: &[f32],
        shape: &[usize],
    ) -> Result<Retained<TensorData>> {
        super::check_feed(values, shape)?;
        let registered = registry().registered.contains(&key(values));
        let cached = registered
            .then(|| registry().half.get(&key(values)).cloned())
            .flatten();
        let buffer = match cached {
            Some(buffer) => buffer,
            None => {
                let buffer = narrowed(context, values)?;
                if registered {
                    registry().half.insert(key(values), buffer.clone());
                }
                buffer
            }
        };
        // SAFETY: buffer, shape and data type describe the same tensor.
        Ok(unsafe {
            TensorData::initWithMTLBuffer_shape_dataType(
                TensorData::alloc(),
                &buffer,
                &shape_array(shape),
                MPSDataType::Float16,
            )
        })
    }

    type Entry = Arc<Mutex<crate::CachedGraph>>;
    /// An executable with the graph it was compiled from. They are kept
    /// together because the executable's feed tensors are that graph's
    /// placeholders: pairing it with a rebuilt graph would match no feed.
    type Compiled = (Entry, Retained<MPSGraphExecutable>);

    struct Executables(Mutex<Lru<Compiled>>);
    // SAFETY: an MPSGraphExecutable is immutable once compiled; runs are
    // serialised by RUN and the map is behind a mutex.
    unsafe impl Send for Executables {}
    unsafe impl Sync for Executables {}
    static EXECUTABLES: LazyLock<Executables> =
        LazyLock::new(|| Executables(Mutex::new(Lru::new(CAPACITY))));

    fn executables() -> std::sync::MutexGuard<'static, Lru<Compiled>> {
        EXECUTABLES.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A placeholder's static shape and whether it is Float16 (otherwise
    /// Float32, the only other type this module feeds).
    fn placeholder_type(tensor: &MPSGraphTensor) -> Result<(Vec<usize>, bool)> {
        // SAFETY: a plain getter on a graph tensor.
        match unsafe { tensor.dataType() } {
            MPSDataType::Float32 => Ok((build::shape(tensor), false)),
            MPSDataType::Float16 => Ok((build::shape(tensor), true)),
            other => Err(Error::Graph(format!(
                "placeholder type {} is neither Float32 nor Float16",
                other.0
            ))),
        }
    }

    /// Check `feeds` against the placeholders and make one tensor data per
    /// feed, narrowed to Float16 where the placeholder is Float16.
    fn feeds_for(
        context: &Context,
        placeholders: &[Retained<MPSGraphTensor>],
        feeds: &[Feed<'_>],
    ) -> Result<Vec<Retained<TensorData>>> {
        let types = placeholders
            .iter()
            .map(|t| placeholder_type(t))
            .collect::<Result<Vec<_>>>()?;
        let shapes: Vec<Vec<usize>> = types.iter().map(|(shape, _)| shape.clone()).collect();
        super::check_feeds(feeds, &shapes)?;
        feeds
            .iter()
            .zip(&types)
            .map(|(f, &(_, half))| {
                if half {
                    feed_half(context, f.values, f.shape)
                } else {
                    feed(context, f.values, f.shape)
                }
            })
            .collect()
    }

    pub(super) fn compiled(
        key: &str,
        build: impl FnOnce(&MPSGraph) -> Result<GraphIo>,
    ) -> Result<(Entry, Retained<MPSGraphExecutable>)> {
        let context = Context::shared()?;
        if let Some(compiled) = executables().get(key) {
            return Ok(compiled);
        }
        autoreleasepool(|_| {
            let entry = {
                let _run = RUN.lock().unwrap_or_else(PoisonError::into_inner);
                GRAPHS.get_or_build(key, build)?
            };
            let exe = {
                let graph = lock(&entry);
                let types: Vec<Retained<MPSGraphShapedType>> = graph
                    .inputs
                    .iter()
                    .map(|t| {
                        let half = placeholder_type(t)?.1;
                        let data_type = if half {
                            MPSDataType::Float16
                        } else {
                            MPSDataType::Float32
                        };
                        // SAFETY: a shaped type for a placeholder's static
                        // shape and data type.
                        Ok(unsafe {
                            MPSGraphShapedType::initWithShape_dataType(
                                MPSGraphShapedType::alloc(),
                                t.shape().as_deref(),
                                data_type,
                            )
                        })
                    })
                    .collect::<Result<_>>()?;
                let keys: Vec<&MPSGraphTensor> = graph.inputs.iter().map(|t| &**t).collect();
                let values: Vec<&MPSGraphShapedType> = types.iter().map(|t| &**t).collect();
                let feeds = NSDictionary::from_slices(&keys, &values);
                // SAFETY: a fresh descriptor; plain setter.
                let descriptor = unsafe {
                    let d = MPSGraphCompilationDescriptor::new();
                    d.setWaitForCompilationCompletion(true);
                    d
                };
                // SAFETY: wraps the context's live device.
                let device = unsafe { MPSGraphDevice::deviceWithMTLDevice(context.device()) };
                let targets = NSArray::from_retained_slice(&graph.outputs[..1]);
                // SAFETY: placeholders and target belong to this graph and
                // every placeholder has a shaped type.
                unsafe {
                    let exe = graph
                        .graph
                        .compileWithDevice_feeds_targetTensors_targetOperations_compilationDescriptor(
                            Some(&device),
                            &feeds,
                            &targets,
                            None,
                            Some(&descriptor),
                        );
                    let order = exe
                        .feedTensors()
                        .ok_or_else(|| Error::Graph("executable has no feed tensors".into()))?;
                    let ordered: Vec<Retained<MPSGraphType>> = order
                        .iter()
                        .map(|t| {
                            graph
                                .inputs
                                .iter()
                                .position(|p| std::ptr::eq(&**p, &*t))
                                .map(|i| Retained::into_super(types[i].clone()))
                                .ok_or_else(|| Error::Graph("unknown feed tensor".into()))
                        })
                        .collect::<Result<_>>()?;
                    exe.specializeWithDevice_inputTypes_compilationDescriptor(
                        Some(&device),
                        &NSArray::from_retained_slice(&ordered),
                        Some(&descriptor),
                    );
                    exe
                }
            };
            Ok(executables().insert(key, (entry, exe)))
        })
    }

    pub(super) fn run_compiled<'a>(
        key: &str,
        build: impl FnOnce(&MPSGraph) -> Result<GraphIo>,
        feeds: impl FnOnce(usize) -> Result<Vec<Feed<'a>>>,
        output: &mut [f32],
    ) -> Result<()> {
        let context = Context::shared()?;
        let (entry, exe) = compiled(key, build)?;
        autoreleasepool(|_| {
            let (inputs, result_shape) = {
                let graph = lock(&entry);
                (graph.inputs.clone(), build::shape(&graph.outputs[0]))
            };
            if result_shape.iter().product::<usize>() != output.len() {
                return Err(Error::InvalidShape(format!(
                    "graph result {result_shape:?} for {} values",
                    output.len()
                )));
            }
            let data = feeds_for(context, &inputs, &feeds(inputs.len())?)?;
            // SAFETY: a plain getter on a compiled executable.
            let order = unsafe { exe.feedTensors() }
                .ok_or_else(|| Error::Graph("executable has no feed tensors".into()))?;
            let ordered: Vec<Retained<TensorData>> = order
                .iter()
                .map(|t| {
                    inputs
                        .iter()
                        .position(|p| std::ptr::eq(&**p, &*t))
                        .map(|i| data[i].clone())
                        .ok_or_else(|| Error::Graph("unknown feed tensor".into()))
                })
                .collect::<Result<_>>()?;
            let length = output.len().max(1) * 4;
            let out = new_buffer(context, length)?;
            // SAFETY: buffer, shape and data type describe the same tensor.
            let result = unsafe {
                TensorData::initWithMTLBuffer_shape_dataType(
                    TensorData::alloc(),
                    &out,
                    &shape_array(&result_shape),
                    MPSDataType::Float32,
                )
            };
            {
                let _run = RUN.lock().unwrap_or_else(PoisonError::into_inner);
                // SAFETY: inputs follow the executable's feed order and match
                // the shapes it was specialised for.
                unsafe {
                    exe.runWithMTLCommandQueue_inputsArray_resultsArray_executionDescriptor(
                        context.queue(),
                        &NSArray::from_retained_slice(&ordered),
                        Some(&NSArray::from_retained_slice(&[result])),
                        None,
                    );
                }
            }
            let target = crate::tensor::f32_bytes_mut(output);
            let n = target.len();
            // SAFETY: the run has completed and nothing else holds `out`.
            copy(target, unsafe { &contents(&out, length)[..n] });
            Ok(())
        })
    }

    pub(super) fn run_targets(
        graph: &crate::CachedGraph,
        feeds: &[&TensorData],
        targets: &[usize],
    ) -> Result<Vec<Retained<TensorData>>> {
        let context = Context::shared()?;
        let _run = RUN.lock().unwrap_or_else(PoisonError::into_inner);
        graph.run_targets(context, feeds, targets)
    }

    pub(super) fn run_targets_core(
        graph: &crate::CachedGraph,
        feeds: &[&TensorData],
        targets: &[usize],
    ) -> Result<Vec<Retained<TensorData>>> {
        let context = Context::shared()?;
        let _run = RUN.lock().unwrap_or_else(PoisonError::into_inner);
        graph.run_targets_with(context, feeds, targets, true)
    }

    pub(super) fn run<'a>(
        key: &str,
        build: impl FnOnce(&MPSGraph) -> Result<GraphIo>,
        feeds: impl FnOnce(usize) -> Result<Vec<Feed<'a>>>,
        output: &mut [f32],
    ) -> Result<()> {
        let context = Context::shared()?;
        autoreleasepool(|_| {
            let entry = {
                let _run = RUN.lock().unwrap_or_else(PoisonError::into_inner);
                GRAPHS.get_or_build(key, build)?
            };
            let inputs = lock(&entry).inputs.clone();
            let feeds = feeds_for(context, &inputs, &feeds(inputs.len())?)?;
            execute(context, &entry, &feeds, output)
        })
    }

    /// Run a cached graph's first output into a new shared buffer, then copy
    /// it to `output` (which must hold exactly the result's element count).
    fn execute(
        context: &Context,
        entry: &Mutex<crate::CachedGraph>,
        feeds: &[Retained<TensorData>],
        output: &mut [f32],
    ) -> Result<()> {
        let length = output.len().max(1) * 4;
        let out = new_buffer(context, length)?;
        {
            let _run = RUN.lock().unwrap_or_else(PoisonError::into_inner);
            let graph = lock(entry);
            let result = &graph.outputs[0];
            let shape = build::shape(result);
            if shape.iter().product::<usize>() != output.len() {
                return Err(Error::InvalidShape(format!(
                    "graph result {shape:?} for {} values",
                    output.len()
                )));
            }
            if feeds.len() != graph.inputs.len() {
                return Err(Error::Graph(format!(
                    "{} feeds for {} placeholders",
                    feeds.len(),
                    graph.inputs.len()
                )));
            }
            // SAFETY: buffer, shape and data type describe the same tensor.
            let data = unsafe {
                TensorData::initWithMTLBuffer_shape_dataType(
                    TensorData::alloc(),
                    &out,
                    &shape_array(&shape),
                    MPSDataType::Float32,
                )
            };
            let keys: Vec<_> = graph.inputs.iter().map(|t| &**t).collect();
            let values: Vec<_> = feeds.iter().map(|d| &**d).collect();
            let feed_dictionary = NSDictionary::from_slices(&keys, &values);
            let results = NSDictionary::from_slices(&[&**result], &[&*data]);
            // SAFETY: placeholders and the result belong to this graph and
            // every feed was created for its placeholder's shape.
            unsafe {
                graph
                    .graph
                    .runWithMTLCommandQueue_feeds_targetOperations_resultsDictionary(
                        context.queue(),
                        &feed_dictionary,
                        None,
                        &results,
                    );
            }
        }
        let target = crate::tensor::f32_bytes_mut(output);
        let n = target.len();
        // SAFETY: the run that wrote `out` has completed and nothing else holds it.
        copy(target, unsafe { &contents(&out, length)[..n] });
        Ok(())
    }

    /// The common shape of the single-output operations: build the feeds,
    /// then look up (or build) the graph and run it.
    fn op(
        key: &str,
        operands: &[(&[f32], &[usize])],
        build: impl FnOnce(&MPSGraph) -> Result<GraphIo>,
        output: &mut [f32],
    ) -> Result<()> {
        let context = Context::shared()?;
        autoreleasepool(|_| {
            let feeds = operands
                .iter()
                .map(|(values, shape)| feed(context, values, shape))
                .collect::<Result<Vec<_>>>()?;
            let entry = {
                let _run = RUN.lock().unwrap_or_else(PoisonError::into_inner);
                GRAPHS.get_or_build(key, build)?
            };
            execute(context, &entry, &feeds, output)
        })
    }

    pub(super) fn linear(
        input: &[f32],
        weight: &[f32],
        bias: &[f32],
        (rows, outputs, inner): (usize, usize, usize),
        output: &mut [f32],
    ) -> Result<()> {
        let (xs, ws, bs) = ([rows, inner], [outputs, inner], [outputs]);
        op(
            &format!("linear:{rows}:{outputs}:{inner}"),
            &[(input, &xs), (weight, &ws), (bias, &bs)],
            |g| {
                let x = build::placeholder(g, &xs);
                let w = build::placeholder(g, &ws);
                let b = build::placeholder(g, &bs);
                let y = build::linear(g, &x, &w, &b);
                Ok((vec![x, w, b], vec![y]))
            },
            output,
        )
    }

    pub(super) fn attention(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        (batches, queries, keys, width, value_width): (usize, usize, usize, usize, usize),
        output: &mut [f32],
    ) -> Result<()> {
        if !objc2::available!(macos = 15.0) {
            return Err(Error::OsTooOld("fused attention requires macOS 15"));
        }
        let (qs, ks, vs) = (
            [batches, queries, width],
            [batches, keys, width],
            [batches, keys, value_width],
        );
        op(
            &format!("attention:{batches}:{queries}:{keys}:{width}:{value_width}"),
            &[(q, &qs), (k, &ks), (v, &vs)],
            |g| {
                let qt = build::placeholder(g, &qs);
                let kt = build::placeholder(g, &ks);
                let vt = build::placeholder(g, &vs);
                let y = build::attention(g, &qt, &kt, &vt, width)?;
                Ok((vec![qt, kt, vt], vec![y]))
            },
            output,
        )
    }

    pub(super) fn convolution(
        c: &Convolution<'_>,
        input: &[f32],
        weight: &[f32],
        bias: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        let [xs, ws, bs, ys] = c.shapes()?;
        super::check("convolution input", input, super::product(&xs)?)?;
        super::check("convolution weight", weight, super::product(&ws)?)?;
        super::check("convolution bias", bias, c.out_channels)?;
        super::check("convolution output", output, super::product(&ys)?)?;
        let (stride, pad) = (c.stride.to_vec(), c.padding.to_vec());
        op(
            &format!("conv:{xs:?}:{ws:?}:{stride:?}:{pad:?}"),
            &[(input, &xs), (weight, &ws), (bias, &bs)],
            |g| {
                let x = build::placeholder(g, &xs);
                let w = build::placeholder(g, &ws);
                let b = build::placeholder(g, &bs);
                let conv = build::convolution(g, &x, &w, &stride, &pad)?;
                let y = build::add(g, &conv, &b);
                Ok((vec![x, w, b], vec![y]))
            },
            output,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn group_norm(
        input: &[f32],
        weight: &[f32],
        bias: &[f32],
        (batch, channels, spatial): (usize, usize, usize),
        groups: usize,
        epsilon: f32,
        temporal: bool,
        output: &mut [f32],
    ) -> Result<()> {
        let (xs, ws) = ([batch, channels, spatial], [1, channels, 1]);
        op(
            &format!(
                "norm:{batch}:{channels}:{spatial}:{groups}:{:08x}:{temporal}",
                epsilon.to_bits()
            ),
            &[(input, &xs), (weight, &ws), (bias, &ws)],
            |g| {
                let x = build::placeholder(g, &xs);
                let w = build::placeholder(g, &ws);
                let b = build::placeholder(g, &ws);
                let y = build::group_norm(
                    g,
                    &x,
                    &w,
                    &b,
                    (batch, channels, spatial),
                    groups,
                    epsilon,
                    temporal,
                );
                Ok((vec![x, w, b], vec![y]))
            },
            output,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feeds_must_match_their_slices_and_placeholders() {
        let x = [0f32; 6];
        assert!(check_feed(&x, &[2, 3]).is_ok());
        assert!(check_feed(&x, &[2, 4]).is_err());
        assert!(check_feed(&x[..5], &[2, 3]).is_err());
        assert!(check_feed(&[], &[0]).is_ok());
        assert!(check_feed(&x, &[usize::MAX, 2]).is_err());

        let feed = Feed {
            values: &x,
            shape: &[3, 2],
        };
        // Only element counts are compared; layout is left to MPSGraph.
        assert!(check_feeds(&[feed], &[vec![2, 3]]).is_ok());
        assert!(check_feeds(&[feed], &[vec![2, 4]]).is_err());
        assert!(check_feeds(&[feed], &[]).is_err());
        assert!(check_feeds(&[feed, feed], &[vec![6]]).is_err());
    }
}
