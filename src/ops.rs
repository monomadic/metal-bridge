//! Neural-network graph operations matching PyTorch-MPS lowerings.
//!
//! Host data is F32. Operations marked BF16 narrow their inputs on the host
//! (round to nearest, ties to even; see [`crate::bf16`]), compute in MPSGraph,
//! and widen the BF16 result back to F32 exactly.
//!
//! Each function names its feed path. "Buffer feed" means a shared
//! `MTLBuffer` wrapped with `initWithMTLBuffer:shape:dataType:`; "data feed"
//! means an `NSData` wrapped with `initWithDevice:data:shape:dataType:`.
//! Results are read with `mpsndarray` then `readBytes:strideBytes:nil`.
//! Graphs marked cached are kept in a process-wide cache keyed by operation
//! and shape; the others are built for each call.

use crate::{Error, Result};

/// Largest element count of any operand.
pub const MAX_ELEMENTS: usize = i32::MAX as usize;

fn count(shape: &[usize]) -> Result<usize> {
    crate::element_count(shape, 5, MAX_ELEMENTS)
}

fn check_len(name: &str, values: &[f32], shape: &[usize]) -> Result<usize> {
    let n = count(shape)?;
    if values.len() != n {
        return Err(Error::InvalidShape(format!(
            "{name}: {} values for {shape:?}",
            values.len()
        )));
    }
    Ok(n)
}

/// Element type a precision-switched operation computes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Precision {
    F32,
    /// Inputs narrowed to BF16 on the host; output widened from BF16.
    Bf16,
}

/// A BF16 dense layer whose weight `[n, k]` and bias `[n]` stay on the device.
///
/// [`Bf16Linear::apply`] builds (cached) `y = x @ transpose(w, 0, 1) + b` from
/// BF16 placeholders `x [m, k]`, `w [n, k]`, `b [n]`: `transposeTensor:0,1`,
/// `matrixMultiplication`, `addition`. All three are buffer feeds; the
/// output stays BF16. Needs macOS 14.
pub struct Bf16Linear {
    n: usize,
    k: usize,
    #[cfg(target_os = "macos")]
    weight: objc2::rc::Retained<crate::TensorData>,
    #[cfg(target_os = "macos")]
    bias: objc2::rc::Retained<crate::TensorData>,
}

// SAFETY: the held tensor data are immutable after creation and only read by
// graph runs.
unsafe impl Send for Bf16Linear {}
unsafe impl Sync for Bf16Linear {}

impl Bf16Linear {
    /// Narrow and upload the weight and bias.
    pub fn new(weight: &[f32], bias: &[f32], n: usize, k: usize) -> Result<Self> {
        check_len("linear weight", weight, &[n, k])?;
        check_len("linear bias", bias, &[n])?;
        #[cfg(target_os = "macos")]
        {
            imp::require_macos_14()?;
            let context = crate::Context::shared()?;
            objc2::rc::autoreleasepool(|_| {
                Ok(Self {
                    n,
                    k,
                    weight: imp::bf16_buffer(context, weight, &[n, k])?,
                    bias: imp::bf16_buffer(context, bias, &[n])?,
                })
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (n, k);
            Err(Error::Unsupported)
        }
    }

    /// `[m, k]` → `[m, n]`.
    pub fn apply(&self, input: &[f32], m: usize) -> Result<Vec<f32>> {
        check_len("linear input", input, &[m, self.k])?;
        count(&[m, self.n])?;
        #[cfg(target_os = "macos")]
        {
            imp::linear_bf16(self, input, m)
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(Error::Unsupported)
        }
    }
}

/// One-shot BF16 linear: [`Bf16Linear::new`] then [`Bf16Linear::apply`].
/// Weight and bias are uploaded through buffer feeds on every call.
pub fn linear_bf16(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    Bf16Linear::new(weight, bias, n, k)?.apply(input, m)
}

/// F32 linear, `x [m, k] @ transpose(w [n, k], 0, 1) + b [n]` → `[m, n]`.
///
/// Uncached graph: F32 placeholders, `transposeTensor:0,1`,
/// `matrixMultiplication`, `addition`. Data feeds.
pub fn linear_f32(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    check_len("linear input", input, &[m, k])?;
    check_len("linear weight", weight, &[n, k])?;
    check_len("linear bias", bias, &[n])?;
    count(&[m, n])?;
    #[cfg(target_os = "macos")]
    {
        imp::linear_f32(input, weight, bias, m, n, k)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err(Error::Unsupported)
    }
}

/// Low-rank merge `bf16(base + (up @ down) * scale)`, widened to F32.
///
/// Uncached graph over F32 placeholders `base [n, k]`, `up [n, rank]`,
/// `down [rank, k]`: `matrixMultiplication(up, down)`, `multiplication` by an
/// F32 scalar constant, `addition` to base, `castTensor:BFloat16`. Data
/// feeds. PyTorch's LoRA merge first rounds the base to BF16; pass it already
/// rounded. Needs macOS 14.
pub fn lora_merge_bf16(
    base: &[f32],
    up: &[f32],
    down: &[f32],
    scale: f32,
    n: usize,
    k: usize,
    rank: usize,
) -> Result<Vec<f32>> {
    check_len("LoRA base", base, &[n, k])?;
    check_len("LoRA up", up, &[n, rank])?;
    check_len("LoRA down", down, &[rank, k])?;
    #[cfg(target_os = "macos")]
    {
        imp::lora_merge_bf16(base, up, down, scale, n, k, rank)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = scale;
        Err(Error::Unsupported)
    }
}

/// SiLU of BF16 values computed in F32: cached graph BF16 placeholder
/// `[rows, width]` → `castTensor:Float32` → `multiplication(f,
/// sigmoid(f))` → `castTensor:BFloat16`. Buffer feed. Needs macOS 14.
pub fn silu_bf16(input: &[f32], rows: usize, width: usize) -> Result<Vec<f32>> {
    check_len("SiLU input", input, &[rows, width])?;
    #[cfg(target_os = "macos")]
    {
        imp::silu_bf16(input, rows, width)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err(Error::Unsupported)
    }
}

/// Staged multi-head attention in PyTorch's math (non-fused) form.
///
/// Cached graph over BF16 placeholders `q`, `k`, `v` of shape
/// `[1, heads, tokens, dim]`: `transposeTensor(k, 2, 3)`,
/// `matrixMultiplication(q, kᵀ)`, `castTensor:Float32`, `multiplication` by
/// the scalar constant `(float)(1/sqrt(dim))` (`constantWithScalar:dataType:`),
/// `softMax` on axis 3, `matrixMultiplication` by `v`, `castTensor:BFloat16`.
/// The softmax is also cast to BF16 and targeted with the output, as PyTorch
/// keeps it; only the output is returned. Buffer feeds. No mask, dropout or
/// causal mode. Needs macOS 15.
pub fn attention_bf16(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    tokens: usize,
    dim: usize,
) -> Result<Vec<f32>> {
    let shape = [1, heads, tokens, dim];
    for (name, x) in [("q", q), ("k", k), ("v", v)] {
        check_len(name, x, &shape)?;
    }
    #[cfg(target_os = "macos")]
    {
        imp::attention_bf16(q, k, v, heads, tokens, dim)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err(Error::Unsupported)
    }
}

/// Single-head attention as PyTorch's math SDPA graph builds it.
///
/// Uncached graph over placeholders `q [batches, 1, queries, width]`,
/// `k [batches, 1, keys, width]`, `v [batches, 1, keys, value_width]` in the
/// given precision: `transposeTensor(k, 2, 3)`, `matrixMultiplication`; in F32
/// only, `addition` of a `[1]`-shaped `1e-20f` constant; `castTensor:Float32`;
/// `multiplication` by a `[1]`-shaped `(float)(1/sqrt(width))` constant;
/// `softMax` on axis 3; `matrixMultiplication` by `v`; cast to the precision.
/// Data feeds. Returns `[batches, queries, value_width]`.
#[allow(clippy::too_many_arguments)]
pub fn attention_single_head(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batches: usize,
    queries: usize,
    keys: usize,
    width: usize,
    value_width: usize,
    precision: Precision,
) -> Result<Vec<f32>> {
    check_len("q", q, &[batches, queries, width])?;
    check_len("k", k, &[batches, keys, width])?;
    check_len("v", v, &[batches, keys, value_width])?;
    count(&[batches, queries, value_width])?;
    #[cfg(target_os = "macos")]
    {
        imp::attention_single_head(
            q,
            k,
            v,
            batches,
            queries,
            keys,
            width,
            value_width,
            precision,
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = precision;
        Err(Error::Unsupported)
    }
}

/// Geometry of [`convolution`]: spatial rank 1–3, extents/kernel/stride/
/// padding listed outermost first (depth, height, width).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Convolution<'a> {
    pub batch: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub extent: &'a [usize],
    pub kernel: &'a [usize],
    pub stride: &'a [usize],
    /// Symmetric padding per axis.
    pub padding: &'a [usize],
}

impl Convolution<'_> {
    /// Output extents, outermost first.
    pub fn output_extent(&self) -> Result<Vec<usize>> {
        let rank = self.extent.len();
        if !(1..=3).contains(&rank)
            || [self.kernel.len(), self.stride.len(), self.padding.len()] != [rank; 3]
            || self.stride.contains(&0)
            || self.kernel.contains(&0)
        {
            return Err(Error::InvalidShape(format!(
                "convolution geometry {self:?}"
            )));
        }
        (0..rank)
            .map(|i| {
                let padded = self.padding[i]
                    .checked_mul(2)
                    .and_then(|p| p.checked_add(self.extent[i]))
                    .filter(|&p| p >= self.kernel[i])
                    .ok_or_else(|| Error::InvalidShape(format!("convolution axis {i}")))?;
                Ok((padded - self.kernel[i]) / self.stride[i] + 1)
            })
            .collect()
    }

    pub(crate) fn shapes(&self) -> Result<[Vec<usize>; 4]> {
        let out = self.output_extent()?;
        let mut x = vec![self.batch, self.in_channels];
        let mut w = vec![self.out_channels, self.in_channels];
        let mut b = vec![1, self.out_channels];
        let mut y = vec![self.batch, self.out_channels];
        if self.extent.len() == 1 {
            x.push(1);
            w.push(1);
            b.push(1);
            y.push(1);
        }
        x.extend_from_slice(self.extent);
        w.extend_from_slice(self.kernel);
        b.extend(std::iter::repeat_n(1, self.extent.len()));
        y.extend_from_slice(&out);
        Ok([x, w, b, y])
    }
}

/// Dense convolution with bias, groups 1, dilation 1, explicit symmetric
/// padding.
///
/// Uncached graph. Rank 3 uses `convolution3D` with an NCDHW/OIDHW
/// descriptor; ranks 1 and 2 use `convolution2D` NCHW/OIHW (rank 1 as height
/// 1, stride 1, no vertical padding). The bias placeholder has shape
/// `[1, out, 1, …]` and is added with `addition`. All tensors in the given
/// precision; data feeds. Input `[batch, in, extent…]`, weight
/// `[out, in, kernel…]`, bias `[out]`; returns `[batch, out, output_extent…]`.
pub fn convolution(
    geometry: &Convolution<'_>,
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    precision: Precision,
) -> Result<Vec<f32>> {
    let [x, w, b, y] = geometry.shapes()?;
    check_len("convolution input", input, &x)?;
    check_len("convolution weight", weight, &w)?;
    check_len("convolution bias", bias, &b)?;
    count(&y)?;
    #[cfg(target_os = "macos")]
    {
        imp::convolution(geometry, [&x, &w, &b, &y], input, weight, bias, precision)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = precision;
        Err(Error::Unsupported)
    }
}

/// F32 group normalization over `[batch, channels, spatial]` with affine
/// weight and bias `[channels]`.
///
/// Statistics: uncached graph over an F32 `[batch, groups, channels/groups,
/// spatial]` placeholder with `meanOfTensor` and `varianceOfTensor` on axes
/// 2 and 3, run twice with one target each (mean, then variance). Data feed.
/// Affine on the host, each step rounded separately:
/// `inv = 1/sqrt(var + eps)`, `((x - mean) * inv) * weight + bias`.
#[allow(clippy::too_many_arguments)]
pub fn group_norm_f32(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    batch: usize,
    channels: usize,
    spatial: usize,
    groups: usize,
    epsilon: f32,
) -> Result<Vec<f32>> {
    if groups == 0 || !channels.is_multiple_of(groups) {
        return Err(Error::InvalidShape(format!(
            "{channels} channels in {groups} groups"
        )));
    }
    check_len("norm input", input, &[batch, channels, spatial])?;
    check_len("norm weight", weight, &[channels])?;
    check_len("norm bias", bias, &[channels])?;
    #[cfg(target_os = "macos")]
    {
        let shape = [batch, groups, channels / groups, spatial];
        let (mean, variance) = imp::group_moments(input, &shape)?;
        let mut output = crate::tensor::try_zeroed::<f32>(input.len())?;
        let per_group = channels / groups;
        for b in 0..batch {
            for c in 0..channels {
                let group = b * groups + c / per_group;
                let inv = 1.0 / (variance[group] + epsilon).sqrt();
                let start = (b * channels + c) * spatial;
                for i in start..start + spatial {
                    let centered = input[i] - mean[group];
                    let normalized = centered * inv;
                    let affine = normalized * weight[c];
                    output[i] = affine + bias[c];
                }
            }
        }
        Ok(output)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = epsilon;
        Err(Error::Unsupported)
    }
}

/// `Tensor.mean(-1)` of a BF16 tensor as PyTorch-MPS reduces it.
///
/// Cached graph over a BF16 placeholder of `shape`: `meanOfTensor` on the
/// last axis, result kept BF16. Buffer feed. Returns one value per leading
/// index. MPSGraph picks its reduction by tensor size (a `[n, 128]` mean sums
/// in a different order from `n = 1160` up than at `n = 400`), so pass the
/// shape the reference reduces, not a slice of it: the order decides BF16 ties
/// that an exact host mean rounds the other way.
pub fn mean_bf16(values: &[f32], shape: &[usize]) -> Result<Vec<f32>> {
    mean_bf16_axis(values, shape, shape.len().saturating_sub(1))
}

/// Reduce BF16 values along a single axis in their native tensor layout.
pub fn mean_bf16_axis(values: &[f32], shape: &[usize], axis: usize) -> Result<Vec<f32>> {
    check_len("mean input", values, shape)?;
    if axis >= shape.len() {
        return Err(Error::InvalidShape(format!(
            "mean axis {axis} of {shape:?}"
        )));
    }
    #[cfg(target_os = "macos")]
    {
        imp::mean_bf16_axis(values, shape, axis)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err(Error::Unsupported)
    }
}

/// F32 RMS normalization staged as PyTorch-MPS runs it.
///
/// `shape` is the input shape; statistics reduce its last axis. Squares come
/// from [`crate::kernel::powr_abs`] with exponent 2. The mean is an uncached
/// graph: F32 placeholder of `shape`, `meanOfTensor` on the last axis, data
/// feed. On the host, `inv = 1/sqrt(mean + eps)` (square root then
/// reciprocal, never `rsqrt`), then `x * inv`, then `* weight` if given.
pub fn rms_norm_f32(
    input: &[f32],
    weight: Option<&[f32]>,
    shape: &[usize],
    epsilon: f32,
) -> Result<Vec<f32>> {
    check_len("RMS input", input, shape)?;
    let width = shape[shape.len() - 1];
    if let Some(weight) = weight {
        check_len("RMS weight", weight, &[width])?;
    }
    #[cfg(target_os = "macos")]
    {
        let squares = crate::kernel::powr_abs(input, 2.0)?;
        let means = imp::mean_last_axis(&squares, shape)?;
        let mut output = crate::tensor::try_zeroed::<f32>(input.len())?;
        for (row, (out, x)) in output
            .chunks_exact_mut(width)
            .zip(input.chunks_exact(width))
            .enumerate()
        {
            let inv = 1.0 / (means[row] + epsilon).sqrt();
            for c in 0..width {
                let normalized = x[c] * inv;
                out[c] = weight.map_or(normalized, |w| normalized * w[c]);
            }
        }
        Ok(output)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = epsilon;
        Err(Error::Unsupported)
    }
}

/// Geometry of a [`Conv2d`]: batch 1… `batch`, explicit symmetric padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv2dInput {
    pub batch: usize,
    pub height: usize,
    pub width: usize,
    /// `[y, x]`.
    pub stride: [usize; 2],
    /// `[y, x]`, applied on both sides.
    pub padding: [usize; 2],
}

/// A 2-D convolution (groups 1, dilation 1) whose weight `[out, in, kh, kw]`
/// and bias `[out]` stay on the device.
///
/// [`Conv2d::apply`] runs a cached graph: placeholders `x [batch, in, h, w]`,
/// `w [out, in, kh, kw]` and `b [1, out, 1, 1]` in the layer's precision,
/// `convolution2D` (NCHW/OIHW, explicit padding), `addition` of the bias.
/// Every operand is a buffer feed; the output stays in the layer's precision.
pub struct Conv2d {
    factors: Option<Box<(Conv2d, Conv2d, usize)>>,
    /// Temporal stride of a causal layer over frames in tile graphs.
    frames: Option<usize>,
    shape: [usize; 4],
    precision: Precision,
    #[cfg(target_os = "macos")]
    weight: objc2::rc::Retained<crate::TensorData>,
    #[cfg(target_os = "macos")]
    bias: objc2::rc::Retained<crate::TensorData>,
}

// SAFETY: the held tensor data are immutable after creation and only read by
// graph runs.
unsafe impl Send for Conv2d {}
unsafe impl Sync for Conv2d {}

impl Conv2d {
    /// Use a grouped convolution and pointwise mix in tile graphs only.
    /// Standalone convolutions retain the original dense weights.
    pub fn set_tile_factorization(
        &mut self,
        grouped: Self,
        mix: Self,
        groups: usize,
    ) -> Result<()> {
        let [out, input, kh, kw] = self.shape;
        if groups == 0
            || !input.is_multiple_of(groups)
            || !out.is_multiple_of(groups)
            || grouped.shape != [out, input / groups, kh, kw]
            || mix.shape != [out, out, 1, 1]
            || grouped.precision != self.precision
            || mix.precision != self.precision
        {
            return Err(Error::InvalidShape("tile factors".into()));
        }
        self.factors = Some(Box::new((grouped, mix, groups)));
        Ok(())
    }
    /// Make this layer causal over frames in [`tile_stream`] graphs. Its
    /// input channels are then three frames' channels, oldest first
    /// (`[out, 3 * in, kh, kw]`; with `groups`, three frames' channels per
    /// group): output frame `j` reads input frames `stride * j - 2 ..=
    /// stride * j`, counted from the first frame of the stream, which stands
    /// in for the two before it. `stride` is 1 or 2. On a factorized layer,
    /// set this on the grouped part before [`Conv2d::set_tile_factorization`]
    /// and build the layer with [`Conv2d::factorized`].
    pub fn set_tile_frames(&mut self, stride: usize) -> Result<()> {
        if !matches!(stride, 1 | 2) || !self.shape[1].is_multiple_of(3) || self.factors.is_some() {
            return Err(Error::InvalidShape("tile frames".into()));
        }
        self.frames = Some(stride);
        Ok(())
    }
    /// A layer that exists only as a grouped convolution and a pointwise
    /// mix, for tile graphs; it has no dense weight and cannot run alone.
    /// `grouped` is `[out, in / groups, kh, kw]`, or three times that many
    /// input channels after [`Conv2d::set_tile_frames`].
    pub fn factorized(grouped: Self, mix: Self, groups: usize) -> Result<Self> {
        let [out, per_group, kh, kw] = grouped.shape;
        let taps = if grouped.frames.is_some() { 3 } else { 1 };
        if groups == 0
            || !out.is_multiple_of(groups)
            || !per_group.is_multiple_of(taps)
            || mix.shape != [out, out, 1, 1]
            || mix.precision != grouped.precision
            || mix.frames.is_some()
            || grouped.factors.is_some()
            || mix.factors.is_some()
        {
            return Err(Error::InvalidShape("tile factors".into()));
        }
        Ok(Self {
            shape: [out, per_group / taps * groups, kh, kw],
            precision: grouped.precision,
            frames: None,
            #[cfg(target_os = "macos")]
            weight: grouped.weight.clone(),
            #[cfg(target_os = "macos")]
            bias: mix.bias.clone(),
            factors: Some(Box::new((grouped, mix, groups))),
        })
    }
    /// The layer that convolves the image: the grouped part of a factorized
    /// layer, else the layer itself.
    fn core(&self) -> &Self {
        self.factors.as_ref().map_or(self, |f| &f.0)
    }
    /// Input channels a tile graph gives this layer for one frame.
    fn tile_inputs(&self) -> usize {
        let core = self.core();
        let groups = self.factors.as_ref().map_or(1, |f| f.2);
        core.shape[1] * groups / if core.frames.is_some() { 3 } else { 1 }
    }
    /// A causal or factor-only layer runs in tile graphs only.
    fn standalone(&self) -> Result<()> {
        if self.frames.is_some() || self.factors.as_ref().is_some_and(|f| f.0.frames.is_some() || std::ptr::eq(&*f.0.weight, &*self.weight)) {
            return Err(Error::InvalidShape("tile-only convolution".into()));
        }
        Ok(())
    }
    /// Upload (narrowing for BF16) the weight `[out, in, kh, kw]` and bias.
    pub fn new(
        weight: &[f32],
        bias: &[f32],
        shape: [usize; 4],
        precision: Precision,
    ) -> Result<Self> {
        check_len("convolution weight", weight, &shape)?;
        check_len("convolution bias", bias, &[shape[0]])?;
        #[cfg(target_os = "macos")]
        {
            let context = crate::Context::shared()?;
            objc2::rc::autoreleasepool(|_| {
                Ok(Self {
                    shape,
                    precision,
                    factors: None,
                    frames: None,
                    weight: imp::buffer_feed(context, weight, &shape, precision)?,
                    bias: imp::buffer_feed(context, bias, &[1, shape[0], 1, 1], precision)?,
                })
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (shape, precision);
            Err(Error::Unsupported)
        }
    }

    /// Output `[height, width]` for an input geometry.
    pub fn output_extent(&self, input: &Conv2dInput) -> Result<[usize; 2]> {
        let [_, _, kh, kw] = self.shape;
        let mut out = [0; 2];
        for (i, (extent, kernel)) in [(input.height, kh), (input.width, kw)]
            .into_iter()
            .enumerate()
        {
            let padded = input.padding[i]
                .checked_mul(2)
                .and_then(|p| p.checked_add(extent))
                .filter(|&p| p >= kernel && input.stride[i] > 0)
                .ok_or_else(|| Error::InvalidShape(format!("convolution {input:?}")))?;
            out[i] = (padded - kernel) / input.stride[i] + 1;
        }
        Ok(out)
    }

    /// `[batch, in, h, w]` → `[batch, out, oh, ow]`.
    pub fn apply(&self, input: &[f32], geometry: &Conv2dInput) -> Result<Vec<f32>> {
        let [co, ci, _, _] = self.shape;
        let x = [geometry.batch, ci, geometry.height, geometry.width];
        check_len("convolution input", input, &x)?;
        let [oh, ow] = self.output_extent(geometry)?;
        count(&[geometry.batch, co, oh, ow])?;
        #[cfg(target_os = "macos")]
        {
            self.standalone()?;
            imp::conv2d(self, input, geometry, [oh, ow])
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(Error::Unsupported)
        }
    }

    /// [`Conv2d::apply`] for one BF16 image, also returning the statistics a
    /// following group normalization needs, from the same graph run: the
    /// convolution output is `reshapeTensor` to `[1, groups, rest]`, then
    /// `varianceOfTensor` on it and `meanOfTensor` on its `castTensor` to
    /// Float32, both over axis 2. Returns `(output, mean, variance)`.
    ///
    /// The statistics equal [`mean_f32_variance_bf16`] on the output, without
    /// feeding the output back to the device.
    pub fn apply_with_group_statistics(
        &self,
        input: &[f32],
        geometry: &Conv2dInput,
        groups: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let [co, ci, _, _] = self.shape;
        let x = [geometry.batch, ci, geometry.height, geometry.width];
        check_len("convolution input", input, &x)?;
        let [oh, ow] = self.output_extent(geometry)?;
        count(&[geometry.batch, co, oh, ow])?;
        if geometry.batch != 1
            || groups == 0
            || !co.is_multiple_of(groups)
            || self.precision != Precision::Bf16
        {
            return Err(Error::InvalidShape(format!(
                "{groups} statistics groups of {co} channels"
            )));
        }
        #[cfg(target_os = "macos")]
        {
            self.standalone()?;
            imp::conv2d_statistics(self, input, geometry, [oh, ow], groups)
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(Error::Unsupported)
        }
    }

    /// One graph run on a BF16 image that is already on the device, leaving
    /// its result there. In order, the graph applies:
    ///
    /// 1. `stage.norm`, when given: per channel `subtraction(x, mean)`,
    ///    `multiplication` by `rstd`, `multiplication` by `weight`,
    ///    `addition` of `bias` (each a `[1, c, 1, 1]` BF16 placeholder), every
    ///    step on `castTensor:Float32` operands and narrowed with
    ///    `castTensor:BFloat16` then a UInt16 `reinterpretCast` round trip
    ///    (MPSGraph removes a bare Float32 → BF16 → Float32 pair, merging
    ///    steps that must round separately); then SiLU as in [`silu_bf16`].
    /// 2. `stage.prepare`: `depthToSpace2D` with block size 2 in pixel-shuffle
    ///    order, or `padTensor` with one zero row and column after the image.
    /// 3. This convolution and its bias, as [`Conv2d::apply`].
    /// 4. `stage.residual`, when given: the residual input, through its own
    ///    1x1 convolution and bias if it has one, added in Float32 to the
    ///    convolution output (both first held to BF16 by the reinterpret
    ///    round trip) and narrowed to BF16 as in step 1.
    ///
    /// With `statistics_groups`, the output's group statistics are returned
    /// as in [`Conv2d::apply_with_group_statistics`]; otherwise both vectors
    /// are empty. Returns `(output, mean, variance)`.
    pub fn apply_stage(
        &self,
        input: &DeviceBf16,
        stage: &Stage<'_>,
    ) -> Result<(DeviceBf16, Vec<f32>, Vec<f32>)> {
        let [co, ci, _, _] = self.shape;
        let [batch, channels, height, width] = input.shape;
        let invalid = || Error::InvalidShape(format!("stage on {:?}", input.shape));
        if let Some(norm) = &stage.norm {
            for values in [norm.mean, norm.rstd, norm.weight, norm.bias] {
                check_len("channel normalization", values, &[channels])?;
            }
        }
        let prepared = match stage.prepare {
            Prepare::None => [channels, height, width],
            Prepare::PixelShuffle if channels.is_multiple_of(4) => {
                [channels / 4, height * 2, width * 2]
            }
            Prepare::PadBottomRight => [channels, height + 1, width + 1],
            Prepare::PixelShuffle | Prepare::PixelShuffleFrames => return Err(invalid()),
        };
        let geometry = Conv2dInput {
            batch: 1,
            height: prepared[1],
            width: prepared[2],
            stride: [stage.stride; 2],
            padding: [stage.padding; 2],
        };
        let [oh, ow] = self.output_extent(&geometry)?;
        count(&[1, co, oh, ow])?;
        let residual_fits = stage.residual.as_ref().is_none_or(|r| match r.shortcut {
            Some(shortcut) => {
                shortcut.precision == Precision::Bf16
                    && shortcut.shape[0] == co
                    && shortcut.shape[2..] == [1, 1]
                    && r.input.shape == [1, shortcut.shape[1], oh, ow]
            }
            None => r.input.shape == [1, co, oh, ow],
        });
        if batch != 1
            || prepared[0] != ci
            || self.precision != Precision::Bf16
            || !residual_fits
            || stage
                .statistics_groups
                .is_some_and(|g| g == 0 || !co.is_multiple_of(g))
        {
            return Err(invalid());
        }
        #[cfg(target_os = "macos")]
        {
            self.standalone()?;
            imp::conv2d_stage(self, input, stage, &geometry, [oh, ow])
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(Error::Unsupported)
        }
    }
}

/// One step of a [`tile_chain`] graph.
pub enum TileStep<'a> {
    /// `prepare`, then the convolution and its bias: [`Conv2d::apply_stage`]
    /// with no normalization and no residual.
    Conv {
        layer: &'a Conv2d,
        prepare: Prepare,
        stride: usize,
        padding: usize,
    },
    /// A residual block: group normalization (learned `weight`, `bias`), SiLU
    /// and `first`; the same with `weight2`, `bias2` around `second`; then
    /// the block's input added, through `shortcut` if it has one.
    Block {
        weight: &'a [f32],
        bias: &'a [f32],
        first: &'a Conv2d,
        weight2: &'a [f32],
        bias2: &'a [f32],
        second: &'a Conv2d,
        shortcut: Option<&'a Conv2d>,
    },
    /// Group normalization, SiLU and a convolution.
    Out {
        weight: &'a [f32],
        bias: &'a [f32],
        layer: &'a Conv2d,
    },
    /// Single-head self-attention over each frame's sites with its residual
    /// add: group normalization (learned `weight`, `bias`) without SiLU, the
    /// `query`, `key` and `value` projections, attention as
    /// [`attention_bf16`], `out`, and the step's input added.
    Attention {
        weight: &'a [f32],
        bias: &'a [f32],
        query: &'a Bf16Linear,
        key: &'a Bf16Linear,
        value: &'a Bf16Linear,
        out: &'a Bf16Linear,
    },
}

/// A run of VAE tile steps as one graph. Every normalization takes its group
/// statistics inside the graph.
pub struct TileChain<'a> {
    pub steps: &'a [TileStep<'a>],
    /// Normalization groups.
    pub groups: usize,
}

/// Run `chain` on `input` in one graph run. The values equal one
/// [`Conv2d::apply_stage`] run per convolution where the caller turns each
/// run's statistics into the next normalization's terms: the Float32 group
/// mean narrowed to BF16, and the reciprocal of the Float32 square root of
/// the BF16 group variance plus 1e-6 held to BF16, the quotient narrowed to
/// BF16.
pub fn tile_chain(input: &DeviceBf16, chain: &TileChain<'_>) -> Result<DeviceBf16> {
    tile_chain_with_groups(input, chain, None)
}
/// Optionally use a different group count up to and including a channel limit.
pub fn tile_chain_with_groups(
    input: &DeviceBf16,
    chain: &TileChain<'_>,
    narrow: Option<(usize, usize)>,
) -> Result<DeviceBf16> {
    let plan = tile_plan(input.shape, chain, narrow, true)?;
    if input.shape[0] != 1 || plan.output[0] != 1 || !plan.carried.is_empty() {
        return Err(Error::InvalidShape(format!(
            "tile chain over frames on {:?}",
            input.shape
        )));
    }
    #[cfg(target_os = "macos")]
    {
        imp::tile_chain(input, chain, &plan, narrow, None)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err(Error::Unsupported)
    }
}

/// The frames a stream's causal layers carry from one [`tile_stream`] call
/// to the next, on the device. A default state starts a stream.
#[derive(Default)]
pub struct TileState {
    carried: Vec<DeviceBf16>,
    started: bool,
}

impl TileState {
    /// Whether a call has run since the state was made.
    pub fn started(&self) -> bool {
        self.started
    }
}

/// [`tile_chain_with_groups`] on `[frames, channels, height, width]`, one
/// call per run of consecutive frames of a stream. Normalization statistics
/// and attention are per frame. A layer marked with
/// [`Conv2d::set_tile_frames`] reads three frames: the frames it needs from
/// before this call come from `state` (the stream's first frame, repeated,
/// on the first call) and the frames the next call needs are left there, so
/// calls on consecutive runs compute what one call on all the frames would.
/// The same chain must be used for every call on a state. On an error the
/// state is unchanged.
pub fn tile_stream(
    input: &DeviceBf16,
    chain: &TileChain<'_>,
    narrow: Option<(usize, usize)>,
    state: &mut TileState,
) -> Result<DeviceBf16> {
    let plan = tile_plan(input.shape, chain, narrow, !state.started)?;
    if state.started
        && (state.carried.len() != plan.carried.len()
            || state.carried.iter().zip(&plan.carried).any(|(a, b)| a.shape != *b))
    {
        return Err(Error::InvalidShape("tile stream state".into()));
    }
    #[cfg(target_os = "macos")]
    {
        imp::tile_chain(input, chain, &plan, narrow, Some(state))
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err(Error::Unsupported)
    }
}

/// A validated chain: its output shape and each causal layer's carried
/// frames `[frames, channels, height, width]`, in graph order.
struct TilePlan {
    output: [usize; 4],
    carried: Vec<[usize; 4]>,
    first: bool,
}

fn tile_plan(
    shape: [usize; 4],
    chain: &TileChain<'_>,
    narrow: Option<(usize, usize)>,
    first: bool,
) -> Result<TilePlan> {
    let [mut n, mut c, mut h, mut w] = shape;
    let invalid = |at: usize| Error::InvalidShape(format!("tile step {at} on {shape:?}"));
    if n == 0 || chain.groups == 0 || chain.steps.is_empty() {
        return Err(invalid(0));
    }
    let mut carried = Vec::new();
    let bf16 = |layer: &Conv2d| {
        layer.precision == Precision::Bf16
            && layer
                .factors
                .as_ref()
                .is_none_or(|f| f.0.precision == Precision::Bf16 && f.1.precision == Precision::Bf16)
    };
    let normalized = |c: usize, terms: [&[f32]; 2]| {
        let groups = narrow
            .filter(|&(limit, _)| c <= limit)
            .map_or(chain.groups, |(_, g)| g);
        groups != 0 && c.is_multiple_of(groups) && terms.iter().all(|t| t.len() == c)
    };
    // A layer on `frames` of `[c, h, w]`: its output frame count, noting what
    // a causal layer carries. `None` when the frames do not fit its stride.
    let mut site = |layer: &Conv2d, frames: usize, [c, h, w]: [usize; 3]| -> Option<usize> {
        if layer.tile_inputs() != c {
            return None;
        }
        let Some(stride) = layer.core().frames else {
            return Some(frames);
        };
        let keep = 3 - stride;
        let length = frames + if first { 2 } else { keep };
        if length < 3 || !(length - 3).is_multiple_of(stride) {
            return None;
        }
        carried.push([keep, c, h, w]);
        Some((length - 3) / stride + 1)
    };
    for (at, step) in chain.steps.iter().enumerate() {
        match *step {
            TileStep::Conv {
                layer,
                prepare,
                stride,
                padding,
            } => {
                let [pn, pc, ph, pw] = match prepare {
                    Prepare::None => [n, c, h, w],
                    Prepare::PixelShuffle if c.is_multiple_of(4) => [n, c / 4, h * 2, w * 2],
                    Prepare::PadBottomRight => [n, c, h + 1, w + 1],
                    Prepare::PixelShuffleFrames if c.is_multiple_of(8) => {
                        [2 * n - usize::from(first), c / 8, h * 2, w * 2]
                    }
                    Prepare::PixelShuffle | Prepare::PixelShuffleFrames => return Err(invalid(at)),
                };
                if !bf16(layer) {
                    return Err(invalid(at));
                }
                n = site(layer, pn, [pc, ph, pw]).ok_or_else(|| invalid(at))?;
                let geometry = Conv2dInput {
                    batch: n,
                    height: ph,
                    width: pw,
                    stride: [stride; 2],
                    padding: [padding; 2],
                };
                let [oh, ow] = layer.output_extent(&geometry)?;
                (c, h, w) = (layer.shape[0], oh, ow);
            }
            TileStep::Block {
                weight,
                bias,
                first: one,
                weight2,
                bias2,
                second,
                shortcut,
            } => {
                let co = one.shape[0];
                let shortcut_fits = match shortcut {
                    Some(shortcut) => {
                        bf16(shortcut)
                            && shortcut.shape == [co, c, 1, 1]
                            && shortcut.frames.is_none()
                            && shortcut.factors.is_none()
                    }
                    None => co == c,
                };
                if !normalized(c, [weight, bias])
                    || !normalized(co, [weight2, bias2])
                    || one.shape[2..] != [3, 3]
                    || second.shape[2..] != [3, 3]
                    || second.shape[0] != co
                    || !bf16(one)
                    || !bf16(second)
                    || !shortcut_fits
                    || site(one, n, [c, h, w]) != Some(n)
                    || site(second, n, [co, h, w]) != Some(n)
                {
                    return Err(invalid(at));
                }
                c = co;
            }
            TileStep::Out {
                weight,
                bias,
                layer,
            } => {
                if !normalized(c, [weight, bias])
                    || !bf16(layer)
                    || layer.shape[2..] != [3, 3]
                    || site(layer, n, [c, h, w]) != Some(n)
                {
                    return Err(invalid(at));
                }
                c = layer.shape[0];
            }
            TileStep::Attention {
                weight,
                bias,
                query,
                key,
                value,
                out,
            } => {
                if !normalized(c, [weight, bias])
                    || [query, key, value, out].iter().any(|l| l.n != c || l.k != c)
                    || h * w > 16384
                {
                    return Err(invalid(at));
                }
            }
        }
        count(&[n, c, h, w])?;
    }
    Ok(TilePlan {
        output: [n, c, h, w],
        carried,
        first,
    })
}

/// A BF16 `[1, channels, height, width]` image held on the Metal device
/// between graph runs, so a chain of stages never copies it to the host.
pub struct DeviceBf16 {
    shape: [usize; 4],
    #[cfg(target_os = "macos")]
    data: objc2::rc::Retained<crate::TensorData>,
    /// The graph whose run produced `data`, kept alive with it.
    #[cfg(target_os = "macos")]
    _graph: Option<std::sync::Arc<std::sync::Mutex<crate::CachedGraph>>>,
}

impl DeviceBf16 {
    /// `[1, channels, height, width]`.
    pub fn shape(&self) -> [usize; 4] {
        self.shape
    }

    /// Narrow host values to BF16 into a device buffer.
    pub fn upload(values: &[f32], shape: [usize; 4]) -> Result<Self> {
        check_len("device image", values, &shape)?;
        #[cfg(target_os = "macos")]
        {
            imp::upload(values, shape)
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(Error::Unsupported)
        }
    }

    /// Read the image back, widened to F32.
    pub fn download(&self) -> Result<Vec<f32>> {
        #[cfg(target_os = "macos")]
        {
            imp::download(self)
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(Error::Unsupported)
        }
    }
}

/// What [`Conv2d::apply_stage`] does to its input before the convolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prepare {
    None,
    /// PyTorch `pixel_shuffle(2)`: `[4c, h, w]` to `[c, 2h, 2w]`.
    PixelShuffle,
    /// One zero row below and one zero column right of the image.
    PadBottomRight,
    /// [`tile_stream`] only: `[n, 8c, h, w]` to `[2n, c, 2h, 2w]`. Channels
    /// are `(phase * c + channel) * 4 + dy * 2 + dx`: each frame becomes its
    /// two temporal phases, each a `pixel_shuffle(2)`. The first call of a
    /// stream drops the first frame's second phase.
    PixelShuffleFrames,
}

/// A residual input for [`Conv2d::apply_stage`], with the 1x1 convolution it
/// passes through first, if any.
pub struct Residual<'a> {
    pub input: &'a DeviceBf16,
    pub shortcut: Option<&'a Conv2d>,
}

/// One [`Conv2d::apply_stage`] graph around a convolution.
pub struct Stage<'a> {
    pub norm: Option<ChannelNorm<'a>>,
    pub prepare: Prepare,
    pub stride: usize,
    pub padding: usize,
    pub residual: Option<Residual<'a>>,
    pub statistics_groups: Option<usize>,
}

/// Per-channel normalization terms for [`Conv2d::apply_stage`]: the
/// group mean and reciprocal standard deviation expanded to channels, and the
/// learned weight and bias. Each has one value per input channel.
pub struct ChannelNorm<'a> {
    pub mean: &'a [f32],
    pub rstd: &'a [f32],
    pub weight: &'a [f32],
    pub bias: &'a [f32],
}

/// Mean and variance (population) of `input` over `axes`, from one cached
/// graph run that targets both: placeholder of `shape` in `precision`,
/// `meanOfTensor` and `varianceOfTensor` on the same axes. Buffer feed.
/// Returns the reduced values in row-major order of the kept axes.
pub fn moments(
    input: &[f32],
    shape: &[usize],
    axes: &[usize],
    precision: Precision,
) -> Result<(Vec<f32>, Vec<f32>)> {
    check_len("moments input", input, shape)?;
    if axes.is_empty() || axes.iter().any(|&a| a >= shape.len()) || !axes.is_sorted_by(|a, b| a < b)
    {
        return Err(Error::InvalidShape(format!("axes {axes:?} of {shape:?}")));
    }
    #[cfg(target_os = "macos")]
    {
        imp::moments(input, shape, axes, precision)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = precision;
        Err(Error::Unsupported)
    }
}

/// F32 mean and BF16 population variance of `input` over `axes` from one BF16
/// buffer feed and one cached graph run: placeholder of `shape` in BF16,
/// `varianceOfTensor` on it, and `meanOfTensor` on its `castTensor` to
/// Float32. Returns `(mean, variance)` in row-major order of the kept axes.
///
/// For BF16-representable input this equals the variance of
/// [`moments`] in BF16 and the mean of [`moments`] in F32 (the pair
/// PyTorch's MPS `var_mean` produces), with one upload instead of two. The
/// feed narrows to BF16, so other input changes the mean.
pub fn mean_f32_variance_bf16(
    input: &[f32],
    shape: &[usize],
    axes: &[usize],
) -> Result<(Vec<f32>, Vec<f32>)> {
    check_len("moments input", input, shape)?;
    if axes.is_empty() || axes.iter().any(|&a| a >= shape.len()) || !axes.is_sorted_by(|a, b| a < b)
    {
        return Err(Error::InvalidShape(format!("axes {axes:?} of {shape:?}")));
    }
    #[cfg(target_os = "macos")]
    {
        imp::mean_f32_variance_bf16(input, shape, axes)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err(Error::Unsupported)
    }
}

/// Average pooling of one `[height, width]` plane to `[out_height,
/// out_width]` when both extents divide exactly (PyTorch's adaptive average
/// pool reduces to this). Uncached graph: `[1, 1, h, w]` placeholder,
/// `avgPooling2D` with kernel = stride = `h/oh × w/ow`, explicit padding
/// style, NCHW, `includeZeroPadToAverage = NO`. Data feed.
pub fn avg_pool2d(
    input: &[f32],
    height: usize,
    width: usize,
    out_height: usize,
    out_width: usize,
    precision: Precision,
) -> Result<Vec<f32>> {
    check_len("pool input", input, &[height, width])?;
    if out_height == 0
        || out_width == 0
        || !height.is_multiple_of(out_height)
        || !width.is_multiple_of(out_width)
    {
        return Err(Error::InvalidShape(format!(
            "{height}x{width} does not pool evenly to {out_height}x{out_width}"
        )));
    }
    #[cfg(target_os = "macos")]
    {
        imp::avg_pool2d(input, height, width, out_height, out_width, precision)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = precision;
        Err(Error::Unsupported)
    }
}

#[cfg(target_os = "macos")]
pub mod chain;

#[cfg(target_os = "macos")]
mod imp {
    use std::sync::LazyLock;

    use objc2::rc::{autoreleasepool, Retained};
    use objc2_foundation::{NSArray, NSNumber};
    use objc2_metal_performance_shaders::MPSDataType;
    use objc2_metal_performance_shaders_graph::{
        MPSGraph, MPSGraphConvolution2DOpDescriptor, MPSGraphConvolution3DOpDescriptor,
        MPSGraphPaddingMode, MPSGraphPaddingStyle, MPSGraphPooling2DOpDescriptor, MPSGraphTensor,
        MPSGraphTensorNamedDataLayout,
    };

    use super::{
        Bf16Linear, Conv2d, Conv2dInput, Convolution, DeviceBf16, Precision, Prepare, Stage,
        TileChain, TilePlan, TileState, TileStep,
    };
    use crate::graph::{lock, CachedGraph};
    use crate::tensor::{f32_bytes, f32_bytes_mut, try_zeroed, u16_bytes, u16_bytes_mut};
    use crate::{
        bf16, read_bytes, shape_array, tensor_data_from_buffer, tensor_data_from_nsdata, Context,
        DataType, Error, GraphCache, Result, TensorData,
    };

    static GRAPHS: LazyLock<GraphCache> = LazyLock::new(|| GraphCache::new(256));

    pub(super) fn require_macos_14() -> Result<()> {
        if objc2::available!(macos = 14.0) {
            Ok(())
        } else {
            Err(Error::OsTooOld("BF16 MPSGraph operations require macOS 14"))
        }
    }

    impl Precision {
        fn data_type(self) -> DataType {
            match self {
                Precision::F32 => DataType::F32,
                Precision::Bf16 => DataType::BF16,
            }
        }
    }

    fn placeholder(
        graph: &MPSGraph,
        shape: &[usize],
        data_type: DataType,
    ) -> Retained<MPSGraphTensor> {
        // SAFETY: a static placeholder on a live graph.
        unsafe {
            graph.placeholderWithShape_dataType_name(
                Some(&shape_array(shape)),
                data_type.mps(),
                None,
            )
        }
    }

    fn axes(values: &[usize]) -> Retained<objc2_foundation::NSArray<NSNumber>> {
        shape_array(values)
    }

    /// Narrow host F32 to BF16 directly into a shared buffer (buffer feed).
    pub(super) fn bf16_buffer(
        context: &Context,
        values: &[f32],
        shape: &[usize],
    ) -> Result<Retained<TensorData>> {
        let _span = crate::profile::span("bridge.feed");
        tensor_data_from_buffer(context, DataType::BF16, shape, |bytes| {
            for (chunk, &v) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(values) {
                *chunk = bf16::from_f32(v).to_ne_bytes();
            }
        })
    }

    /// Data feed in the given precision (narrowing on the host for BF16).
    fn data_feed(
        context: &Context,
        values: &[f32],
        shape: &[usize],
        precision: Precision,
    ) -> Result<Retained<TensorData>> {
        match precision {
            Precision::F32 => {
                tensor_data_from_nsdata(context, DataType::F32, shape, f32_bytes(values))
            }
            Precision::Bf16 => {
                let mut bits = try_zeroed::<u16>(values.len())?;
                bf16::narrow_into(values, &mut bits);
                tensor_data_from_nsdata(context, DataType::BF16, shape, u16_bytes(&bits))
            }
        }
    }

    pub(super) fn read(data: &TensorData, count: usize, precision: Precision) -> Result<Vec<f32>> {
        let _span = crate::profile::span("bridge.read");
        let mut values = try_zeroed::<f32>(count)?;
        match precision {
            Precision::F32 => read_bytes(data, DataType::F32, f32_bytes_mut(&mut values))?,
            Precision::Bf16 => {
                let mut bits = try_zeroed::<u16>(count)?;
                read_bytes(data, DataType::BF16, u16_bytes_mut(&mut bits))?;
                bf16::widen_into(&bits, &mut values);
            }
        }
        Ok(values)
    }

    /// Run a cached graph and read its first output while the graph is still
    /// held. Another thread may evict the entry from the cache at any time;
    /// the results must not outlive the graph that produced them.
    fn run_cached(
        key: &str,
        feeds: &[&TensorData],
        build: impl FnOnce(&MPSGraph) -> Result<crate::graph::GraphIo>,
        count: usize,
        precision: Precision,
    ) -> Result<Vec<f32>> {
        let context = Context::shared()?;
        let entry = GRAPHS.get_or_build(key, build)?;
        let graph = lock(&entry);
        let results = graph.run(context, feeds)?;
        read(&results[0], count, precision)
    }

    pub(super) fn linear_bf16(layer: &Bf16Linear, input: &[f32], m: usize) -> Result<Vec<f32>> {
        let (n, k) = (layer.n, layer.k);
        let context = Context::shared()?;
        autoreleasepool(|_| {
            let x = bf16_buffer(context, input, &[m, k])?;
            let key = format!("linear.bf16:{m}:{n}:{k}");
            run_cached(
                &key,
                &[&x, &layer.weight, &layer.bias],
                |g| {
                    let xt = placeholder(g, &[m, k], DataType::BF16);
                    let wt = placeholder(g, &[n, k], DataType::BF16);
                    let bt = placeholder(g, &[n], DataType::BF16);
                    // SAFETY: tensors belong to this graph and shapes are compatible.
                    let y = unsafe {
                        let transpose =
                            g.transposeTensor_dimension_withDimension_name(&wt, 0, 1, None);
                        let product = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name(
                            &xt, &transpose, None,
                        );
                        g.additionWithPrimaryTensor_secondaryTensor_name(&product, &bt, None)
                    };
                    Ok((vec![xt, wt, bt], vec![y]))
                },
                m * n,
                Precision::Bf16,
            )
        })
    }

    pub(super) fn linear_f32(
        input: &[f32],
        weight: &[f32],
        bias: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let context = Context::shared()?;
        autoreleasepool(|_| {
            let graph = CachedGraph::build(|g| {
                let xt = placeholder(g, &[m, k], DataType::F32);
                let wt = placeholder(g, &[n, k], DataType::F32);
                let bt = placeholder(g, &[n], DataType::F32);
                // SAFETY: tensors belong to this graph and shapes are compatible.
                let y = unsafe {
                    let transpose = g.transposeTensor_dimension_withDimension_name(&wt, 0, 1, None);
                    let product = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name(
                        &xt, &transpose, None,
                    );
                    g.additionWithPrimaryTensor_secondaryTensor_name(&product, &bt, None)
                };
                Ok((vec![xt, wt, bt], vec![y]))
            })?;
            let feeds = [
                data_feed(context, input, &[m, k], Precision::F32)?,
                data_feed(context, weight, &[n, k], Precision::F32)?,
                data_feed(context, bias, &[n], Precision::F32)?,
            ];
            let results = graph.run(context, &[&feeds[0], &feeds[1], &feeds[2]])?;
            read(&results[0], m * n, Precision::F32)
        })
    }

    pub(super) fn lora_merge_bf16(
        base: &[f32],
        up: &[f32],
        down: &[f32],
        scale: f32,
        n: usize,
        k: usize,
        rank: usize,
    ) -> Result<Vec<f32>> {
        require_macos_14()?;
        let context = Context::shared()?;
        autoreleasepool(|_| {
            let feeds = [
                data_feed(context, base, &[n, k], Precision::F32)?,
                data_feed(context, up, &[n, rank], Precision::F32)?,
                data_feed(context, down, &[rank, k], Precision::F32)?,
            ];
            // Built per call, as the replaced bridge did:
            // a cached merge graph keeps its large F32 intermediates resident.
            let graph = CachedGraph::build(|g| {
                let b = placeholder(g, &[n, k], DataType::F32);
                let u = placeholder(g, &[n, rank], DataType::F32);
                let d = placeholder(g, &[rank, k], DataType::F32);
                // SAFETY: tensors belong to this graph and shapes are compatible.
                let y = unsafe {
                    let factor =
                        g.constantWithScalar_dataType(f64::from(scale), MPSDataType::Float32);
                    let delta =
                        g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name(&u, &d, None);
                    let delta = g.multiplicationWithPrimaryTensor_secondaryTensor_name(
                        &delta, &factor, None,
                    );
                    let sum = g.additionWithPrimaryTensor_secondaryTensor_name(&b, &delta, None);
                    g.castTensor_toType_name(&sum, MPSDataType::BFloat16, None)
                };
                Ok((vec![b, u, d], vec![y]))
            })?;
            let results = graph.run(context, &[&feeds[0], &feeds[1], &feeds[2]])?;
            read(&results[0], n * k, Precision::Bf16)
        })
    }

    pub(super) fn silu_bf16(input: &[f32], rows: usize, width: usize) -> Result<Vec<f32>> {
        require_macos_14()?;
        let context = Context::shared()?;
        autoreleasepool(|_| {
            let x = bf16_buffer(context, input, &[rows, width])?;
            let key = format!("silu.bf16:{rows}:{width}");
            run_cached(
                &key,
                &[&x],
                |g| {
                    let xt = placeholder(g, &[rows, width], DataType::BF16);
                    // SAFETY: tensors belong to this graph.
                    let y = unsafe {
                        let f = g.castTensor_toType_name(&xt, MPSDataType::Float32, None);
                        let s = g.sigmoidWithTensor_name(&f, None);
                        let p =
                            g.multiplicationWithPrimaryTensor_secondaryTensor_name(&f, &s, None);
                        g.castTensor_toType_name(&p, MPSDataType::BFloat16, None)
                    };
                    Ok((vec![xt], vec![y]))
                },
                rows * width,
                Precision::Bf16,
            )
        })
    }

    pub(super) fn attention_bf16(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        heads: usize,
        tokens: usize,
        dim: usize,
    ) -> Result<Vec<f32>> {
        if !objc2::available!(macos = 15.0) {
            return Err(Error::OsTooOld("staged BF16 attention requires macOS 15"));
        }
        let context = Context::shared()?;
        let shape = [1, heads, tokens, dim];
        autoreleasepool(|_| {
            let feeds = [
                bf16_buffer(context, q, &shape)?,
                bf16_buffer(context, k, &shape)?,
                bf16_buffer(context, v, &shape)?,
            ];
            let key = format!("attention.bf16:{tokens}:{heads}:{dim}");
            run_cached(
                &key,
                &[&feeds[0], &feeds[1], &feeds[2]],
                |g| {
                    let qt = placeholder(g, &shape, DataType::BF16);
                    let kt = placeholder(g, &shape, DataType::BF16);
                    let vt = placeholder(g, &shape, DataType::BF16);
                    let scale = f64::from((1.0 / (dim as f64).sqrt()) as f32);
                    // SAFETY: tensors belong to this graph and shapes are compatible.
                    let (out, probabilities) = unsafe {
                        let kt_t = g.transposeTensor_dimension_withDimension_name(&kt, 2, 3, None);
                        let scores = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name(
                            &qt, &kt_t, None,
                        );
                        let scores = g.castTensor_toType_name(&scores, MPSDataType::Float32, None);
                        let factor = g.constantWithScalar_dataType(scale, MPSDataType::Float32);
                        let scores = g.multiplicationWithPrimaryTensor_secondaryTensor_name(
                            &scores, &factor, None,
                        );
                        let sm = g.softMaxWithTensor_axis_name(&scores, 3, None);
                        let product = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name(
                            &sm, &vt, None,
                        );
                        (
                            g.castTensor_toType_name(&product, MPSDataType::BFloat16, None),
                            g.castTensor_toType_name(&sm, MPSDataType::BFloat16, None),
                        )
                    };
                    Ok((vec![qt, kt, vt], vec![out, probabilities]))
                },
                heads * tokens * dim,
                Precision::Bf16,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_single_head(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        batches: usize,
        queries: usize,
        keys: usize,
        width: usize,
        value_width: usize,
        precision: Precision,
    ) -> Result<Vec<f32>> {
        let context = Context::shared()?;
        let data_type = precision.data_type();
        let (qs, ks, vs) = (
            [batches, 1, queries, width],
            [batches, 1, keys, width],
            [batches, 1, keys, value_width],
        );
        autoreleasepool(|_| {
            let graph = CachedGraph::build(|g| {
                let qt = placeholder(g, &qs, data_type);
                let kt = placeholder(g, &ks, data_type);
                let vt = placeholder(g, &vs, data_type);
                let one = shape_array(&[1]);
                let scale = f64::from((1.0 / (width as f64).sqrt()) as f32);
                // SAFETY: tensors belong to this graph and shapes are compatible.
                let y = unsafe {
                    let kt_t = g.transposeTensor_dimension_withDimension_name(&kt, 2, 3, None);
                    let mut scores = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name(
                        &qt, &kt_t, None,
                    );
                    if precision == Precision::F32 {
                        let tiny = g.constantWithScalar_shape_dataType(
                            f64::from(1e-20f32),
                            &one,
                            MPSDataType::Float32,
                        );
                        scores =
                            g.additionWithPrimaryTensor_secondaryTensor_name(&scores, &tiny, None);
                    }
                    let scores = g.castTensor_toType_name(&scores, MPSDataType::Float32, None);
                    let factor =
                        g.constantWithScalar_shape_dataType(scale, &one, MPSDataType::Float32);
                    let scores = g.multiplicationWithPrimaryTensor_secondaryTensor_name(
                        &scores, &factor, None,
                    );
                    let probabilities = g.softMaxWithTensor_axis_name(&scores, 3, None);
                    let result = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name(
                        &probabilities,
                        &vt,
                        None,
                    );
                    g.castTensor_toType_name(&result, data_type.mps(), None)
                };
                Ok((vec![qt, kt, vt], vec![y]))
            })?;
            let feeds = [
                data_feed(context, q, &qs, precision)?,
                data_feed(context, k, &ks, precision)?,
                data_feed(context, v, &vs, precision)?,
            ];
            let results = graph.run(context, &[&feeds[0], &feeds[1], &feeds[2]])?;
            read(&results[0], batches * queries * value_width, precision)
        })
    }

    pub(super) fn convolution(
        c: &Convolution<'_>,
        [xs, ws, bs, ys]: [&[usize]; 4],
        input: &[f32],
        weight: &[f32],
        bias: &[f32],
        precision: Precision,
    ) -> Result<Vec<f32>> {
        let context = Context::shared()?;
        let data_type = precision.data_type();
        let rank = c.extent.len();
        let (stride, pad) = (c.stride, c.padding);
        autoreleasepool(|_| {
            let graph = CachedGraph::build(|g| {
                let xt = placeholder(g, xs, data_type);
                let wt = placeholder(g, ws, data_type);
                let bt = placeholder(g, bs, data_type);
                // SAFETY: descriptors take plain integers; tensors belong to
                // this graph and the layouts match the placeholder shapes.
                let y = unsafe {
                    let conv = if rank == 3 {
                        let d = MPSGraphConvolution3DOpDescriptor::descriptorWithStrideInX_strideInY_strideInZ_dilationRateInX_dilationRateInY_dilationRateInZ_groups_paddingLeft_paddingRight_paddingTop_paddingBottom_paddingFront_paddingBack_paddingStyle_dataLayout_weightsLayout(
                            stride[2], stride[1], stride[0], 1, 1, 1, 1,
                            pad[2], pad[2], pad[1], pad[1], pad[0], pad[0],
                            MPSGraphPaddingStyle::Explicit,
                            MPSGraphTensorNamedDataLayout::NCDHW,
                            MPSGraphTensorNamedDataLayout::OIDHW,
                        )
                        .ok_or_else(|| Error::Graph("convolution 3D descriptor".into()))?;
                        g.convolution3DWithSourceTensor_weightsTensor_descriptor_name(
                            &xt, &wt, &d, None,
                        )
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
                        g.convolution2DWithSourceTensor_weightsTensor_descriptor_name(
                            &xt, &wt, &d, None,
                        )
                    };
                    g.additionWithPrimaryTensor_secondaryTensor_name(&conv, &bt, None)
                };
                Ok((vec![xt, wt, bt], vec![y]))
            })?;
            // SAFETY: shape is a plain getter on a graph tensor.
            let actual: Option<Vec<usize>> = unsafe { graph.outputs[0].shape() }
                .map(|s| s.iter().map(|n| n.as_usize()).collect());
            if actual.as_deref() != Some(ys) {
                return Err(Error::Graph(format!(
                    "convolution result shape {actual:?}, expected {ys:?}"
                )));
            }
            let feeds = [
                data_feed(context, input, xs, precision)?,
                data_feed(context, weight, ws, precision)?,
                data_feed(context, bias, bs, precision)?,
            ];
            let results = graph.run(context, &[&feeds[0], &feeds[1], &feeds[2]])?;
            read(&results[0], ys.iter().product(), precision)
        })
    }

    /// Buffer feed in the given precision (narrowing on the host for BF16).
    pub(super) fn buffer_feed(
        context: &Context,
        values: &[f32],
        shape: &[usize],
        precision: Precision,
    ) -> Result<Retained<TensorData>> {
        match precision {
            Precision::Bf16 => bf16_buffer(context, values, shape),
            Precision::F32 => {
                let _span = crate::profile::span("bridge.feed");
                tensor_data_from_buffer(context, DataType::F32, shape, |bytes| {
                    bytes.copy_from_slice(f32_bytes(values))
                })
            }
        }
    }

    pub(super) fn conv2d(
        layer: &Conv2d,
        input: &[f32],
        geometry: &Conv2dInput,
        [oh, ow]: [usize; 2],
    ) -> Result<Vec<f32>> {
        let [co, ci, kh, kw] = layer.shape;
        let precision = layer.precision;
        let data_type = precision.data_type();
        let xs = [geometry.batch, ci, geometry.height, geometry.width];
        let ([sy, sx], [py, px]) = (geometry.stride, geometry.padding);
        let context = Context::shared()?;
        autoreleasepool(|_| {
            let x = buffer_feed(context, input, &xs, precision)?;
            let key = format!(
                "conv2d:{xs:?}:{:?}:{sy}:{sx}:{py}:{px}:{data_type:?}",
                layer.shape
            );
            run_cached(
                &key,
                &[&x, &layer.weight, &layer.bias],
                |g| {
                    let xt = placeholder(g, &xs, data_type);
                    let wt = placeholder(g, &[co, ci, kh, kw], data_type);
                    let bt = placeholder(g, &[1, co, 1, 1], data_type);
                    // SAFETY: the descriptor takes plain integers; tensors
                    // belong to this graph and match the NCHW/OIHW layouts.
                    let y = unsafe {
                        let d = MPSGraphConvolution2DOpDescriptor::descriptorWithStrideInX_strideInY_dilationRateInX_dilationRateInY_groups_paddingLeft_paddingRight_paddingTop_paddingBottom_paddingStyle_dataLayout_weightsLayout(
                            sx, sy, 1, 1, 1, px, px, py, py,
                            MPSGraphPaddingStyle::Explicit,
                            MPSGraphTensorNamedDataLayout::NCHW,
                            MPSGraphTensorNamedDataLayout::OIHW,
                        )
                        .ok_or_else(|| Error::Graph("convolution 2D descriptor".into()))?;
                        let conv = g.convolution2DWithSourceTensor_weightsTensor_descriptor_name(
                            &xt, &wt, &d, None,
                        );
                        g.additionWithPrimaryTensor_secondaryTensor_name(&conv, &bt, None)
                    };
                    Ok((vec![xt, wt, bt], vec![y]))
                },
                geometry.batch * co * oh * ow,
                precision,
            )
        })
    }

    pub(super) fn moments(
        input: &[f32],
        shape: &[usize],
        axes: &[usize],
        precision: Precision,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let data_type = precision.data_type();
        let kept: usize = (0..shape.len())
            .filter(|i| !axes.contains(i))
            .map(|i| shape[i])
            .product();
        let context = Context::shared()?;
        autoreleasepool(|_| {
            let x = buffer_feed(context, input, shape, precision)?;
            let key = format!("moments:{shape:?}:{axes:?}:{data_type:?}");
            let entry = GRAPHS.get_or_build(&key, |g| {
                let xt = placeholder(g, shape, data_type);
                let reduce = shape_array(axes);
                // SAFETY: tensors belong to this graph; axes are in range.
                let (mean, variance) = unsafe {
                    (
                        g.meanOfTensor_axes_name(&xt, &reduce, None),
                        g.varianceOfTensor_axes_name(&xt, &reduce, None),
                    )
                };
                Ok((vec![xt], vec![mean, variance]))
            })?;
            let graph = lock(&entry);
            let results = graph.run(context, &[&x])?;
            Ok((
                read(&results[0], kept, precision)?,
                read(&results[1], kept, precision)?,
            ))
        })
    }

    pub(super) fn conv2d_statistics(
        layer: &Conv2d,
        input: &[f32],
        geometry: &Conv2dInput,
        [oh, ow]: [usize; 2],
        groups: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let [co, ci, kh, kw] = layer.shape;
        let xs = [1, ci, geometry.height, geometry.width];
        let ([sy, sx], [py, px]) = (geometry.stride, geometry.padding);
        let grouped = [1, groups, co / groups * oh * ow];
        let context = Context::shared()?;
        autoreleasepool(|_| {
            let x = bf16_buffer(context, input, &xs)?;
            let key = format!(
                "conv2d.statistics:{xs:?}:{:?}:{sy}:{sx}:{py}:{px}:{groups}",
                layer.shape
            );
            let entry = GRAPHS.get_or_build(&key, |g| {
                let xt = placeholder(g, &xs, DataType::BF16);
                let wt = placeholder(g, &[co, ci, kh, kw], DataType::BF16);
                let bt = placeholder(g, &[1, co, 1, 1], DataType::BF16);
                let reduce = shape_array(&[2]);
                // SAFETY: the descriptor takes plain integers; tensors belong
                // to this graph, match the NCHW/OIHW layouts, and the reshape
                // keeps the element count.
                let (y, mean, variance) = unsafe {
                    let d = MPSGraphConvolution2DOpDescriptor::descriptorWithStrideInX_strideInY_dilationRateInX_dilationRateInY_groups_paddingLeft_paddingRight_paddingTop_paddingBottom_paddingStyle_dataLayout_weightsLayout(
                        sx, sy, 1, 1, 1, px, px, py, py,
                        MPSGraphPaddingStyle::Explicit,
                        MPSGraphTensorNamedDataLayout::NCHW,
                        MPSGraphTensorNamedDataLayout::OIHW,
                    )
                    .ok_or_else(|| Error::Graph("convolution 2D descriptor".into()))?;
                    let conv = g.convolution2DWithSourceTensor_weightsTensor_descriptor_name(
                        &xt, &wt, &d, None,
                    );
                    let y = g.additionWithPrimaryTensor_secondaryTensor_name(&conv, &bt, None);
                    let flat = g.reshapeTensor_withShape_name(&y, &shape_array(&grouped), None);
                    let wide = g.castTensor_toType_name(&flat, DataType::F32.mps(), None);
                    (
                        y,
                        g.meanOfTensor_axes_name(&wide, &reduce, None),
                        g.varianceOfTensor_axes_name(&flat, &reduce, None),
                    )
                };
                Ok((vec![xt, wt, bt], vec![y, mean, variance]))
            })?;
            let graph = lock(&entry);
            let results = graph.run(context, &[&x, &layer.weight, &layer.bias])?;
            Ok((
                read(&results[0], co * oh * ow, Precision::Bf16)?,
                read(&results[1], groups, Precision::F32)?,
                read(&results[2], groups, Precision::Bf16)?,
            ))
        })
    }

    pub(super) fn upload(values: &[f32], shape: [usize; 4]) -> Result<DeviceBf16> {
        let context = Context::shared()?;
        autoreleasepool(|_| {
            Ok(DeviceBf16 {
                shape,
                data: bf16_buffer(context, values, &shape)?,
                _graph: None,
            })
        })
    }

    pub(super) fn download(image: &DeviceBf16) -> Result<Vec<f32>> {
        autoreleasepool(|_| read(&image.data, image.shape.iter().product(), Precision::Bf16))
    }

    pub(super) fn conv2d_stage(
        layer: &Conv2d,
        input: &DeviceBf16,
        stage: &Stage<'_>,
        geometry: &Conv2dInput,
        [oh, ow]: [usize; 2],
    ) -> Result<(DeviceBf16, Vec<f32>, Vec<f32>)> {
        let [co, ci, kh, kw] = layer.shape;
        let xs = input.shape;
        let per_channel = [1, xs[1], 1, 1];
        let ([sy, sx], [py, px]) = (geometry.stride, geometry.padding);
        let (prepare, groups) = (stage.prepare, stage.statistics_groups);
        let residual = stage
            .residual
            .as_ref()
            .map(|r| (r.input.shape, r.shortcut.map(|c| c.shape)));
        let context = Context::shared()?;
        autoreleasepool(|_| {
            let terms = match &stage.norm {
                Some(norm) => [norm.mean, norm.rstd, norm.weight, norm.bias]
                    .into_iter()
                    .map(|values| bf16_buffer(context, values, &per_channel))
                    .collect::<Result<Vec<_>>>()?,
                None => Vec::new(),
            };
            let key = format!(
                "conv2d.stage:{xs:?}:{:?}:{sy}:{sx}:{py}:{px}:{}:{prepare:?}:{residual:?}:{groups:?}",
                layer.shape,
                terms.len()
            );
            let normalize = !terms.is_empty();
            let entry = GRAPHS.get_or_build(&key, |g| {
                let bf16 = DataType::BF16.mps();
                let xt = placeholder(g, &xs, DataType::BF16);
                let mut inputs = vec![xt.clone()];
                // SAFETY (every unsafe block below): the tensors belong to this
                // graph, operands broadcast per channel or have equal shapes,
                // descriptors take plain integers in the NCHW/OIHW layouts,
                // and each reshape or shuffle keeps the element count.
                let wide = |t: &MPSGraphTensor| unsafe {
                    g.castTensor_toType_name(t, DataType::F32.mps(), None)
                };
                // MPSGraph removes a Float32 → BF16 → Float32 cast pair and may
                // merge adjacent BF16 steps; a UInt16 reinterpretation keeps the
                // BF16 value.
                let keep = |t: &MPSGraphTensor| unsafe {
                    let bits = g.reinterpretCastTensor_toType_name(t, MPSDataType::UInt16, None);
                    g.reinterpretCastTensor_toType_name(&bits, bf16, None)
                };
                let narrow = |t: &MPSGraphTensor| {
                    let rounded = unsafe { g.castTensor_toType_name(t, bf16, None) };
                    keep(&rounded)
                };
                let convolve = |x: &MPSGraphTensor,
                                shape: [usize; 4],
                                stride: [usize; 2],
                                padding: [usize; 2],
                                inputs: &mut Vec<Retained<MPSGraphTensor>>|
                 -> Result<Retained<MPSGraphTensor>> {
                    let wt = placeholder(g, &shape, DataType::BF16);
                    let bt = placeholder(g, &[1, shape[0], 1, 1], DataType::BF16);
                    let y = unsafe {
                        let d = MPSGraphConvolution2DOpDescriptor::descriptorWithStrideInX_strideInY_dilationRateInX_dilationRateInY_groups_paddingLeft_paddingRight_paddingTop_paddingBottom_paddingStyle_dataLayout_weightsLayout(
                            stride[1], stride[0], 1, 1, 1, padding[1], padding[1], padding[0], padding[0],
                            MPSGraphPaddingStyle::Explicit,
                            MPSGraphTensorNamedDataLayout::NCHW,
                            MPSGraphTensorNamedDataLayout::OIHW,
                        )
                        .ok_or_else(|| Error::Graph("convolution 2D descriptor".into()))?;
                        let conv = g.convolution2DWithSourceTensor_weightsTensor_descriptor_name(
                            x, &wt, &d, None,
                        );
                        g.additionWithPrimaryTensor_secondaryTensor_name(&conv, &bt, None)
                    };
                    inputs.extend([wt, bt]);
                    Ok(y)
                };
                let mut current = xt;
                if normalize {
                    let [mt, rt, nwt, nbt] =
                        [(); 4].map(|_| placeholder(g, &per_channel, DataType::BF16));
                    let active = unsafe {
                        let centred = narrow(&g.subtractionWithPrimaryTensor_secondaryTensor_name(
                            &wide(&current),
                            &wide(&mt),
                            None,
                        ));
                        let scaled = narrow(&g.multiplicationWithPrimaryTensor_secondaryTensor_name(
                            &wide(&centred),
                            &wide(&rt),
                            None,
                        ));
                        let weighted =
                            narrow(&g.multiplicationWithPrimaryTensor_secondaryTensor_name(
                                &wide(&scaled),
                                &wide(&nwt),
                                None,
                            ));
                        let normalized = narrow(&g.additionWithPrimaryTensor_secondaryTensor_name(
                            &wide(&weighted),
                            &wide(&nbt),
                            None,
                        ));
                        let f = wide(&normalized);
                        let sigmoid = g.sigmoidWithTensor_name(&f, None);
                        let silu =
                            g.multiplicationWithPrimaryTensor_secondaryTensor_name(&f, &sigmoid, None);
                        g.castTensor_toType_name(&silu, bf16, None)
                    };
                    inputs.extend([mt, rt, nwt, nbt]);
                    current = active;
                }
                current = match prepare {
                    Prepare::None => current,
                    Prepare::PixelShuffle => unsafe {
                        g.depthToSpace2DTensor_widthAxis_heightAxis_depthAxis_blockSize_usePixelShuffleOrder_name(
                            &current, 3, 2, 1, 2, true, None,
                        )
                    },
                    Prepare::PixelShuffleFrames => {
                        return Err(Error::InvalidShape("frame shuffle in a stage".into()))
                    }
                    Prepare::PadBottomRight => unsafe {
                        g.padTensor_withPaddingMode_leftPadding_rightPadding_constantValue_name(
                            &current,
                            MPSGraphPaddingMode::Constant,
                            &shape_array(&[0, 0, 0, 0]),
                            &shape_array(&[0, 0, 1, 1]),
                            0.0,
                            None,
                        )
                    },
                };
                let mut y = convolve(&current, [co, ci, kh, kw], [sy, sx], [py, px], &mut inputs)?;
                if let Some((shape, shortcut)) = residual {
                    let rt = placeholder(g, &shape, DataType::BF16);
                    inputs.push(rt.clone());
                    let side = match shortcut {
                        Some(shape) => {
                            let projected = convolve(&rt, shape, [1; 2], [0; 2], &mut inputs)?;
                            keep(&projected)
                        }
                        None => rt,
                    };
                    let sum = unsafe {
                        g.additionWithPrimaryTensor_secondaryTensor_name(
                            &wide(&side),
                            &wide(&keep(&y)),
                            None,
                        )
                    };
                    y = narrow(&sum);
                }
                let mut outputs = vec![y];
                if let Some(groups) = groups {
                    let grouped = [1, groups, co / groups * oh * ow];
                    let reduce = shape_array(&[2]);
                    unsafe {
                        let flat = g.reshapeTensor_withShape_name(
                            &outputs[0],
                            &shape_array(&grouped),
                            None,
                        );
                        outputs.push(g.meanOfTensor_axes_name(&wide(&flat), &reduce, None));
                        outputs.push(g.varianceOfTensor_axes_name(&flat, &reduce, None));
                    }
                }
                Ok((inputs, outputs))
            })?;
            let mut feeds: Vec<&TensorData> = vec![&input.data];
            feeds.extend(terms.iter().map(|t| &**t));
            feeds.extend([&*layer.weight, &*layer.bias]);
            if let Some(r) = &stage.residual {
                feeds.push(&r.input.data);
                if let Some(shortcut) = r.shortcut {
                    feeds.extend([&*shortcut.weight, &*shortcut.bias]);
                }
            }
            let mut results = {
                let graph = lock(&entry);
                graph.run(context, &feeds)?
            };
            let (mean, variance) = match groups {
                Some(groups) => (
                    read(&results[1], groups, Precision::F32)?,
                    read(&results[2], groups, Precision::Bf16)?,
                ),
                None => (Vec::new(), Vec::new()),
            };
            let output = DeviceBf16 {
                shape: [1, co, oh, ow],
                data: results.swap_remove(0),
                _graph: Some(entry),
            };
            Ok((output, mean, variance))
        })
    }

    pub(super) fn tile_chain(
        input: &DeviceBf16,
        chain: &TileChain<'_>,
        plan: &TilePlan,
        group_override: Option<(usize, usize)>,
        state: Option<&mut TileState>,
    ) -> Result<DeviceBf16> {
        let xs = input.shape;
        let groups = chain.groups;
        let first = plan.first;
        let context = Context::shared()?;
        autoreleasepool(|_| {
            // Feeds in the order the builder makes its placeholders: the input,
            // the carried frames of a continuing stream, then each step's
            // normalization terms and layers.
            enum Item<'a> {
                Hosted(usize),
                Layer(&'a Conv2d),
                Linear(&'a Bf16Linear),
            }
            let mut hosted = Vec::new();
            let mut order: Vec<Item<'_>> = Vec::new();
            let mut term = |values: &[f32], order: &mut Vec<Item<'_>>| -> Result<()> {
                hosted.push(bf16_buffer(context, values, &[1, values.len(), 1, 1])?);
                order.push(Item::Hosted(hosted.len() - 1));
                Ok(())
            };
            let mut key = format!("conv2d.tile:{xs:?}:{groups}:{group_override:?}");
            if state.is_some() {
                key += if first { ":first" } else { ":next" };
            }
            for step in chain.steps {
                match *step {
                    TileStep::Conv {
                        layer,
                        prepare,
                        stride,
                        padding,
                    } => {
                        order.push(Item::Layer(layer));
                        key += &format!(":c{:?}{prepare:?}{stride}{padding}", layer.shape);
                    }
                    TileStep::Block {
                        weight,
                        bias,
                        first,
                        weight2,
                        bias2,
                        second,
                        shortcut,
                    } => {
                        term(weight, &mut order)?;
                        term(bias, &mut order)?;
                        order.push(Item::Layer(first));
                        term(weight2, &mut order)?;
                        term(bias2, &mut order)?;
                        order.push(Item::Layer(second));
                        order.extend(shortcut.map(Item::Layer));
                        key += &format!(":b{}{}", first.shape[0], shortcut.is_some());
                    }
                    TileStep::Out {
                        weight,
                        bias,
                        layer,
                    } => {
                        term(weight, &mut order)?;
                        term(bias, &mut order)?;
                        order.push(Item::Layer(layer));
                        key += &format!(":o{:?}", layer.shape);
                    }
                    TileStep::Attention {
                        weight,
                        bias,
                        query,
                        key: keys,
                        value,
                        out,
                    } => {
                        term(weight, &mut order)?;
                        term(bias, &mut order)?;
                        order.extend([query, keys, value, out].map(Item::Linear));
                        key += ":a";
                    }
                }
            }
            for item in &order {
                if let Item::Layer(layer) = item {
                    key += &format!(":g{}", layer.factors.as_ref().map_or(0, |f| f.2));
                    if let Some(stride) = layer.core().frames {
                        key += &format!("t{stride}");
                    }
                }
            }
            let entry = GRAPHS.get_or_build(&key, |g| {
                let bf16 = DataType::BF16.mps();
                // SAFETY (every unsafe block below): the tensors belong to this
                // graph, operands broadcast or have equal shapes, descriptors
                // take plain integers in the NCHW/OIHW layouts, and each
                // reshape, shuffle, slice or gather stays inside its tensor.
                let wide = |t: &MPSGraphTensor| unsafe {
                    g.castTensor_toType_name(t, DataType::F32.mps(), None)
                };
                // MPSGraph removes a Float32 → BF16 → Float32 cast pair and may
                // merge adjacent BF16 steps; a UInt16 reinterpretation keeps the
                // BF16 value, as a tensor crossing between graph runs would.
                let keep = |t: &MPSGraphTensor| unsafe {
                    let bits = g.reinterpretCastTensor_toType_name(t, MPSDataType::UInt16, None);
                    g.reinterpretCastTensor_toType_name(&bits, bf16, None)
                };
                let narrow = |t: &MPSGraphTensor| {
                    let rounded = unsafe { g.castTensor_toType_name(t, bf16, None) };
                    keep(&rounded)
                };
                let reshape = |t: &MPSGraphTensor, shape: &[usize]| unsafe {
                    g.reshapeTensor_withShape_name(t, &shape_array(shape), None)
                };
                let scalar = |value: f64| unsafe {
                    g.constantWithScalar_dataType(value, DataType::F32.mps())
                };
                let binary = |op: u8, a: &MPSGraphTensor, b: &MPSGraphTensor| unsafe {
                    match op {
                        b'-' => g.subtractionWithPrimaryTensor_secondaryTensor_name(a, b, None),
                        b'*' => g.multiplicationWithPrimaryTensor_secondaryTensor_name(a, b, None),
                        b'/' => g.divisionWithPrimaryTensor_secondaryTensor_name(a, b, None),
                        _ => g.additionWithPrimaryTensor_secondaryTensor_name(a, b, None),
                    }
                };
                let step = |op: u8, a: &MPSGraphTensor, b: &MPSGraphTensor| {
                    narrow(&binary(op, &wide(a), &wide(b)))
                };
                let frames_of = |t: &MPSGraphTensor, start: usize, length: usize| unsafe {
                    g.sliceTensor_dimension_start_length_name(
                        t,
                        0,
                        start as isize,
                        length as isize,
                        None,
                    )
                };
                let join = |parts: &[&MPSGraphTensor], axis: isize| unsafe {
                    g.concatTensors_dimension_name(&NSArray::from_slice(parts), axis, None)
                };
                let inputs = std::cell::RefCell::new(Vec::new());
                let feed = |shape: &[usize]| {
                    let t = placeholder(g, shape, DataType::BF16);
                    inputs.borrow_mut().push(t.clone());
                    t
                };
                let mut current = feed(&xs);
                // A continuing stream's carried frames, in causal-layer order.
                let carried_in: Vec<_> = if first {
                    Vec::new()
                } else {
                    plan.carried.iter().map(|shape| feed(shape)).collect()
                };
                let carried_out = std::cell::RefCell::new(Vec::new());
                let kernel_op = |x: &MPSGraphTensor,
                                shape: [usize; 4],
                                stride: usize,
                                padding: usize,
                                count: usize|
                 -> Result<Retained<MPSGraphTensor>> {
                    let (kernel, bias) = (feed(&shape), feed(&[1, shape[0], 1, 1]));
                    unsafe {
                        let d = MPSGraphConvolution2DOpDescriptor::descriptorWithStrideInX_strideInY_dilationRateInX_dilationRateInY_groups_paddingLeft_paddingRight_paddingTop_paddingBottom_paddingStyle_dataLayout_weightsLayout(
                            stride, stride, 1, 1, count, padding, padding, padding, padding,
                            MPSGraphPaddingStyle::Explicit,
                            MPSGraphTensorNamedDataLayout::NCHW,
                            MPSGraphTensorNamedDataLayout::OIHW,
                        )
                        .ok_or_else(|| Error::Graph("convolution 2D descriptor".into()))?;
                        let conv = g.convolution2DWithSourceTensor_weightsTensor_descriptor_name(
                            x, &kernel, &d, None,
                        );
                        Ok(g.additionWithPrimaryTensor_secondaryTensor_name(&conv, &bias, None))
                    }
                };
                // The convolving part of a layer on `[n, c, h, w]`. A causal
                // layer joins the frames before these to them, leaves the
                // frames the next call needs as an output, and convolves each
                // output frame's three input frames as one image of three
                // times the channels (per group, when grouped).
                let core_op = |x: &MPSGraphTensor,
                               core: &Conv2d,
                               [n, c, h, w]: [usize; 4],
                               stride: usize,
                               padding: usize,
                               count: usize|
                 -> Result<(Retained<MPSGraphTensor>, usize)> {
                    let Some(time) = core.frames else {
                        return Ok((kernel_op(x, core.shape, stride, padding, count)?, n));
                    };
                    let held = 3 - time;
                    let before = if first {
                        let head = frames_of(x, 0, 1);
                        join(&[&head, &head], 0)
                    } else {
                        let at = carried_out.borrow().len();
                        carried_in[at].clone()
                    };
                    let length = n + if first { 2 } else { held };
                    let all = join(&[&before, x], 0);
                    carried_out
                        .borrow_mut()
                        .push(keep(&frames_of(&all, length - held, held)));
                    let out = (length - 3) / time + 1;
                    let taps: Vec<_> = (0..3)
                        .map(|tap| {
                            if time == 1 {
                                frames_of(&all, tap, out)
                            } else {
                                let picked: Vec<i32> =
                                    (0..out).map(|j| (tap + time * j) as i32).collect();
                                // SAFETY: plain Int32 bytes; indices are below `length`.
                                unsafe {
                                    let bytes = std::slice::from_raw_parts(
                                        picked.as_ptr().cast::<u8>(),
                                        picked.len() * 4,
                                    );
                                    let index = g.constantWithData_shape_dataType(
                                        &objc2_foundation::NSData::with_bytes(bytes),
                                        &shape_array(&[out]),
                                        MPSDataType::Int32,
                                    );
                                    g.gatherWithUpdatesTensor_indicesTensor_axis_batchDimensions_name(
                                        &all, &index, 0, 0, None,
                                    )
                                }
                            }
                        })
                        .collect();
                    // [out, 3, c, h, w]; grouped layers want each group's three
                    // frames together: [out, count, 3, c / count, h, w].
                    let stacked = unsafe {
                        g.stackTensors_axis_name(
                            &NSArray::from_slice(&[&*taps[0], &*taps[1], &*taps[2]]),
                            1,
                            None,
                        )
                    };
                    let packed = if count == 1 {
                        stacked
                    } else {
                        let split = reshape(&stacked, &[out, 3, count, c / count, h, w]);
                        unsafe { g.transposeTensor_dimension_withDimension_name(&split, 1, 2, None) }
                    };
                    let image = reshape(&packed, &[out, 3 * c, h, w]);
                    Ok((kernel_op(&image, core.shape, stride, padding, count)?, out))
                };
                let mut layers = order.iter().filter_map(|item| match item {
                    Item::Layer(layer) => Some(*layer),
                    _ => None,
                });
                let mut convolve = |x: &MPSGraphTensor,
                                    dims: [usize; 4],
                                    stride: usize,
                                    padding: usize|
                 -> Result<(Retained<MPSGraphTensor>, usize)> {
                    let layer = layers.next().ok_or_else(|| Error::InvalidShape("tile feed".into()))?;
                    if let Some(parts) = layer.factors.as_ref() {
                        let (y, n) = core_op(x, &parts.0, dims, stride, padding, parts.2)?;
                        Ok((kernel_op(&y, parts.1.shape, 1, 0, 1)?, n))
                    } else {
                        core_op(x, layer, dims, stride, padding, 1)
                    }
                };
                // Group normalization of a kept BF16 [n, c, h, w] tensor per
                // frame, with the group mean (Float32 reduction) and variance
                // (BF16 reduction) taken here. Makes the learned weight and
                // bias placeholders; the result is Float32, to be narrowed.
                let normalize = |t: &MPSGraphTensor, [n, c, h, w]: [usize; 4]| {
                    let groups = group_override.filter(|&(limit, _)| c <= limit).map_or(groups, |(_, g)| g);
                    let flat = reshape(t, &[n, groups, c / groups * h * w]);
                    let reduce = shape_array(&[2]);
                    let (mean, variance) = unsafe {
                        (
                            g.meanOfTensor_axes_name(&wide(&flat), &reduce, None),
                            g.varianceOfTensor_axes_name(&flat, &reduce, None),
                        )
                    };
                    let mean = narrow(&mean);
                    let shifted = narrow(&binary(b'+', &wide(&keep(&variance)), &scalar(1e-6)));
                    let root = unsafe { g.squareRootWithTensor_name(&wide(&shifted), None) };
                    let rstd = narrow(&binary(b'/', &scalar(1.), &root));
                    let per_group = [n, groups, 1, 1, 1];
                    let grouped = reshape(t, &[n, groups, c / groups, h, w]);
                    let centred = step(b'-', &grouped, &reshape(&mean, &per_group));
                    let scaled = step(b'*', &centred, &reshape(&rstd, &per_group));
                    let scaled = reshape(&scaled, &[n, c, h, w]);
                    let (weight, bias) = (feed(&[1, c, 1, 1]), feed(&[1, c, 1, 1]));
                    wide(&step(b'+', &step(b'*', &scaled, &weight), &bias))
                };
                // [`normalize`] and SiLU.
                let activate = |t: &MPSGraphTensor, dims: [usize; 4]| {
                    let f = normalize(t, dims);
                    unsafe {
                        let sigmoid = g.sigmoidWithTensor_name(&f, None);
                        g.castTensor_toType_name(&binary(b'*', &f, &sigmoid), bf16, None)
                    }
                };
                let [mut n, mut c, mut h, mut w] = xs;
                for step_ in chain.steps {
                    match *step_ {
                        TileStep::Conv { layer, prepare, stride, padding } => {
                            let prepared = match prepare {
                                Prepare::None => current.clone(),
                                Prepare::PixelShuffle => unsafe {
                                    (c, h, w) = (c / 4, h * 2, w * 2);
                                    g.depthToSpace2DTensor_widthAxis_heightAxis_depthAxis_blockSize_usePixelShuffleOrder_name(
                                        &current, 3, 2, 1, 2, true, None,
                                    )
                                },
                                Prepare::PixelShuffleFrames => unsafe {
                                    let phases = reshape(&current, &[2 * n, c / 2, h, w]);
                                    let all = g.depthToSpace2DTensor_widthAxis_heightAxis_depthAxis_blockSize_usePixelShuffleOrder_name(
                                        &phases, 3, 2, 1, 2, true, None,
                                    );
                                    (c, h, w) = (c / 8, h * 2, w * 2);
                                    n *= 2;
                                    if first {
                                        n -= 1;
                                        let head = frames_of(&all, 0, 1);
                                        if n == 1 {
                                            head
                                        } else {
                                            join(&[&head, &frames_of(&all, 2, n - 1)], 0)
                                        }
                                    } else {
                                        all
                                    }
                                },
                                Prepare::PadBottomRight => unsafe {
                                    (h, w) = (h + 1, w + 1);
                                    g.padTensor_withPaddingMode_leftPadding_rightPadding_constantValue_name(
                                        &current,
                                        MPSGraphPaddingMode::Constant,
                                        &shape_array(&[0, 0, 0, 0]),
                                        &shape_array(&[0, 0, 1, 1]),
                                        0.0,
                                        None,
                                    )
                                },
                            };
                            let [_, _, kh, kw] = layer.shape;
                            let (y, frames) = convolve(&prepared, [n, c, h, w], stride, padding)?;
                            current = keep(&y);
                            n = frames;
                            (h, w) = ((h + 2 * padding - kh) / stride + 1, (w + 2 * padding - kw) / stride + 1);
                            c = layer.shape[0];
                        }
                        TileStep::Block { first: one, shortcut, .. } => {
                            let co = one.shape[0];
                            let active = activate(&current, [n, c, h, w]);
                            let inner = keep(&convolve(&active, [n, c, h, w], 1, 1)?.0);
                            let active = activate(&inner, [n, co, h, w]);
                            let y = keep(&convolve(&active, [n, co, h, w], 1, 1)?.0);
                            let side = match shortcut {
                                Some(_) => keep(&convolve(&current, [n, c, h, w], 1, 0)?.0),
                                None => current.clone(),
                            };
                            current = step(b'+', &side, &y);
                            c = co;
                        }
                        TileStep::Out { layer, .. } => {
                            let active = activate(&current, [n, c, h, w]);
                            current = keep(&convolve(&active, [n, c, h, w], 1, 1)?.0);
                            c = layer.shape[0];
                        }
                        TileStep::Attention { .. } => {
                            let sites = h * w;
                            let normal = narrow(&normalize(&current, [n, c, h, w]));
                            let tokens = unsafe {
                                g.transposeTensor_dimension_withDimension_name(
                                    &reshape(&normal, &[n, c, sites]),
                                    1,
                                    2,
                                    None,
                                )
                            };
                            let rows = reshape(&tokens, &[n * sites, c]);
                            let project = |x: &MPSGraphTensor| {
                                let (weight, bias) = (feed(&[c, c]), feed(&[c]));
                                keep(&super::chain::build::linear(g, x, &weight, &bias))
                            };
                            let heads = [n, 1, sites, c];
                            let q = reshape(&project(&rows), &heads);
                            let k = reshape(&project(&rows), &heads);
                            let v = reshape(&project(&rows), &heads);
                            let attended = keep(&super::chain::build::attention(g, &q, &k, &v, c));
                            let out = project(&reshape(&attended, &[n * sites, c]));
                            let image = unsafe {
                                g.transposeTensor_dimension_withDimension_name(
                                    &reshape(&out, &[n, sites, c]),
                                    1,
                                    2,
                                    None,
                                )
                            };
                            current = step(b'+', &current, &reshape(&image, &[n, c, h, w]));
                        }
                    }
                }
                let mut outputs = vec![current];
                outputs.extend(carried_out.into_inner());
                Ok((inputs.into_inner(), outputs))
            })?;
            let mut feeds: Vec<&TensorData> = vec![&input.data];
            if let Some(state) = state.as_deref().filter(|_| !first) {
                feeds.extend(state.carried.iter().map(|frames| &*frames.data));
            }
            for item in &order {
                match item {
                    Item::Hosted(index) => feeds.push(&hosted[*index]),
                    Item::Linear(layer) => feeds.extend([&*layer.weight, &*layer.bias]),
                    Item::Layer(layer) => {
                        if let Some(parts) = layer.factors.as_ref() {
                            feeds.extend([
                                &*parts.0.weight,
                                &*parts.0.bias,
                                &*parts.1.weight,
                                &*parts.1.bias,
                            ])
                        } else {
                            feeds.extend([&*layer.weight, &*layer.bias])
                        }
                    }
                }
            }
            let targets: Vec<usize> = (0..=plan.carried.len()).collect();
            let mut results = {
                let graph = lock(&entry);
                // Core optimizations only: at the default level these graphs
                // took about 7 s longer to compile for a 1080p frame's tile
                // shapes, for the same values and the same run time.
                graph.run_targets_with(context, &feeds, &targets, true)?
            };
            let carried: Vec<DeviceBf16> = results
                .drain(1..)
                .zip(&plan.carried)
                .map(|(data, &shape)| DeviceBf16 {
                    shape,
                    data,
                    _graph: Some(entry.clone()),
                })
                .collect();
            if let Some(state) = state {
                state.carried = carried;
                state.started = true;
            }
            Ok(DeviceBf16 {
                shape: plan.output,
                data: results.swap_remove(0),
                _graph: Some(entry),
            })
        })
    }

    pub(super) fn mean_f32_variance_bf16(
        input: &[f32],
        shape: &[usize],
        axes: &[usize],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let kept: usize = (0..shape.len())
            .filter(|i| !axes.contains(i))
            .map(|i| shape[i])
            .product();
        let context = Context::shared()?;
        autoreleasepool(|_| {
            let x = bf16_buffer(context, input, shape)?;
            let key = format!("moments.mixed:{shape:?}:{axes:?}");
            let entry = GRAPHS.get_or_build(&key, |g| {
                let xt = placeholder(g, shape, DataType::BF16);
                let reduce = shape_array(axes);
                // SAFETY: tensors belong to this graph; axes are in range.
                let (mean, variance) = unsafe {
                    let wide = g.castTensor_toType_name(&xt, DataType::F32.mps(), None);
                    (
                        g.meanOfTensor_axes_name(&wide, &reduce, None),
                        g.varianceOfTensor_axes_name(&xt, &reduce, None),
                    )
                };
                Ok((vec![xt], vec![mean, variance]))
            })?;
            let graph = lock(&entry);
            let results = graph.run(context, &[&x])?;
            Ok((
                read(&results[0], kept, Precision::F32)?,
                read(&results[1], kept, Precision::Bf16)?,
            ))
        })
    }

    pub(super) fn avg_pool2d(
        input: &[f32],
        h: usize,
        w: usize,
        oh: usize,
        ow: usize,
        precision: Precision,
    ) -> Result<Vec<f32>> {
        let context = Context::shared()?;
        let data_type = precision.data_type();
        autoreleasepool(|_| {
            let graph = CachedGraph::build(|g| {
                let x = placeholder(g, &[1, 1, h, w], data_type);
                // SAFETY: the descriptor takes plain integers; the tensor
                // belongs to this graph.
                let y = unsafe {
                    let d = MPSGraphPooling2DOpDescriptor::descriptorWithKernelWidth_kernelHeight_strideInX_strideInY_paddingStyle_dataLayout(
                        w / ow,
                        h / oh,
                        w / ow,
                        h / oh,
                        MPSGraphPaddingStyle::Explicit,
                        MPSGraphTensorNamedDataLayout::NCHW,
                    )
                    .ok_or_else(|| Error::Graph("pooling descriptor".into()))?;
                    d.setIncludeZeroPadToAverage(false);
                    g.avgPooling2DWithSourceTensor_descriptor_name(&x, &d, None)
                };
                Ok((vec![x], vec![y]))
            })?;
            let feed = data_feed(context, input, &[1, 1, h, w], precision)?;
            let results = graph.run(context, &[&feed])?;
            read(&results[0], oh * ow, precision)
        })
    }

    pub(super) fn group_moments(input: &[f32], shape: &[usize; 4]) -> Result<(Vec<f32>, Vec<f32>)> {
        let context = Context::shared()?;
        autoreleasepool(|_| {
            let graph = CachedGraph::build(|g| {
                let x = placeholder(g, shape, DataType::F32);
                let axes = axes(&[2, 3]);
                // SAFETY: tensors belong to this graph; axes are in range.
                let (mean, variance) = unsafe {
                    (
                        g.meanOfTensor_axes_name(&x, &axes, None),
                        g.varianceOfTensor_axes_name(&x, &axes, None),
                    )
                };
                Ok((vec![x], vec![mean, variance]))
            })?;
            let feed = data_feed(context, input, shape, Precision::F32)?;
            let groups = shape[0] * shape[1];
            let mean = graph.run_targets(context, &[&feed], &[0])?;
            let variance = graph.run_targets(context, &[&feed], &[1])?;
            Ok((
                read(&mean[0], groups, Precision::F32)?,
                read(&variance[0], groups, Precision::F32)?,
            ))
        })
    }

    pub(super) fn mean_bf16_axis(values: &[f32], shape: &[usize], axis: usize) -> Result<Vec<f32>> {
        let context = Context::shared()?;
        autoreleasepool(|_| {
            let x = bf16_buffer(context, values, shape)?;
            run_cached(
                &format!("mean.bf16:{shape:?}:{axis}"),
                &[&x],
                |g| {
                    let xt = placeholder(g, shape, DataType::BF16);
                    // SAFETY: the axis is in range for this placeholder.
                    let mean = unsafe { g.meanOfTensor_axes_name(&xt, &axes(&[axis]), None) };
                    Ok((vec![xt], vec![mean]))
                },
                values.len() / shape[axis],
                Precision::Bf16,
            )
        })
    }

    pub(super) fn mean_last_axis(values: &[f32], shape: &[usize]) -> Result<Vec<f32>> {
        let context = Context::shared()?;
        let last = shape.len() - 1;
        autoreleasepool(|_| {
            let graph = CachedGraph::build(|g| {
                let x = placeholder(g, shape, DataType::F32);
                // SAFETY: the axis is in range for this placeholder.
                let mean = unsafe { g.meanOfTensor_axes_name(&x, &axes(&[last]), None) };
                Ok((vec![x], vec![mean]))
            })?;
            let feed = data_feed(context, values, shape, Precision::F32)?;
            let results = graph.run(context, &[&feed])?;
            read(&results[0], shape[..last].iter().product(), Precision::F32)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic BF16-representable values in about `[-scale, scale]`.
    #[cfg(target_os = "macos")]
    fn noise(count: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let unit = (state >> 8) as f32 / (1u32 << 24) as f32 * 2. - 1.;
                crate::bf16::to_f32(crate::bf16::from_f32(unit * scale))
            })
            .collect()
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "needs a Metal device"]
    fn tile_factors_do_not_alias_dense_graphs() {
        let x = DeviceBf16::upload(&[1., 2., 3., 4.], [1, 2, 1, 2]).unwrap();
        let conv =
            |w: &[f32]| Conv2d::new(w, &[0.; 2], [2, w.len() / 2, 1, 1], Precision::Bf16).unwrap();
        let run = |layer: &Conv2d| {
            let steps = [TileStep::Conv {
                layer,
                prepare: Prepare::None,
                stride: 1,
                padding: 0,
            }];
            tile_chain(
                &x,
                &TileChain {
                    steps: &steps,
                    groups: 1,
                },
            )
            .unwrap()
            .download()
            .unwrap()
        };
        let dense = conv(&[1., 0., 0., 1.]);
        let mut split = conv(&[1., 0., 0., 1.]);
        assert!(split
            .set_tile_factorization(conv(&[1., 1.]), conv(&[1., 1.]), 0)
            .is_err());
        split
            .set_tile_factorization(conv(&[2., 3.]), conv(&[0., 1., 1., 0.]), 2)
            .unwrap();
        assert_eq!(run(&dense), [1., 2., 3., 4.]);
        assert_eq!(run(&split), [9., 12., 2., 4.]);
        assert_eq!(run(&dense), [1., 2., 3., 4.]);
    }

    /// A causal layer reads the two frames before each frame, the first
    /// frame standing in before the stream starts, and a stream continues
    /// across calls; the frame shuffle drops the first call's second phase.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "needs a Metal device"]
    fn tile_stream_taps_and_shuffle_are_exact() {
        let mut layer = Conv2d::new(&[1., 2., 4.], &[0.5], [1, 3, 1, 1], Precision::Bf16).unwrap();
        assert!(layer.set_tile_frames(3).is_err());
        layer.set_tile_frames(1).unwrap();
        assert!(layer.apply(&[0.; 3], &Conv2dInput { batch: 1, height: 1, width: 1, stride: [1; 2], padding: [0; 2] }).is_err());
        let steps = [TileStep::Conv { layer: &layer, prepare: Prepare::None, stride: 1, padding: 0 }];
        let chain = TileChain { steps: &steps, groups: 1 };
        let mut state = TileState::default();
        let run = |frames: &[f32], state: &mut TileState| {
            let x = DeviceBf16::upload(frames, [frames.len(), 1, 1, 1]).unwrap();
            tile_stream(&x, &chain, None, state).unwrap().download().unwrap()
        };
        assert_eq!(run(&[1., 2.], &mut state), [7.5, 11.5]);
        assert_eq!(run(&[3.], &mut state), [17.5]);
        assert_eq!(run(&[1., 2., 3.], &mut TileState::default()), [7.5, 11.5, 17.5]);
        // One frame without a stream is a plain tile chain's business.
        let x = DeviceBf16::upload(&[1.], [1, 1, 1, 1]).unwrap();
        assert!(tile_chain(&x, &chain).is_err());

        // Halving time: output j reads frames 2j-2..=2j.
        let mut half = Conv2d::new(&[1., 2., 4.], &[0.], [1, 3, 1, 1], Precision::Bf16).unwrap();
        half.set_tile_frames(2).unwrap();
        let steps = [TileStep::Conv { layer: &half, prepare: Prepare::None, stride: 1, padding: 0 }];
        let chain = TileChain { steps: &steps, groups: 1 };
        let mut state = TileState::default();
        let run = |frames: &[f32], state: &mut TileState| {
            let x = DeviceBf16::upload(frames, [frames.len(), 1, 1, 1]).unwrap();
            tile_stream(&x, &chain, None, state).map(|y| y.download().unwrap())
        };
        assert_eq!(run(&[1., 2., 3., 4., 5.], &mut state).unwrap(), [7., 17., 31.]);
        assert!(run(&[6.], &mut state).is_err(), "an odd run does not fit the stride");
        assert_eq!(run(&[6., 7.], &mut state).unwrap(), [45.]);

        // Frame shuffle: channel (phase * c + channel) * 4 + dy * 2 + dx.
        let pass = Conv2d::new(&[1.], &[0.], [1, 1, 1, 1], Precision::Bf16).unwrap();
        let steps = [TileStep::Conv { layer: &pass, prepare: Prepare::PixelShuffleFrames, stride: 1, padding: 0 }];
        let chain = TileChain { steps: &steps, groups: 1 };
        let mut state = TileState::default();
        let frames: Vec<f32> = (0..16).map(|v| v as f32).collect();
        let x = DeviceBf16::upload(&frames, [2, 8, 1, 1]).unwrap();
        let y = tile_stream(&x, &chain, None, &mut state).unwrap();
        assert_eq!(y.shape(), [3, 1, 2, 2]);
        assert_eq!(y.download().unwrap(), [0., 1., 2., 3., 8., 9., 10., 11., 12., 13., 14., 15.]);
        let y = tile_stream(&x, &chain, None, &mut state).unwrap();
        assert_eq!(y.shape(), [4, 1, 2, 2]);
        assert_eq!(y.download().unwrap(), frames);
    }

    /// A stream in two calls equals one call on all its frames, through
    /// causal dense and grouped layers, a residual block, attention, a
    /// time-halving layer and a frame shuffle.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "needs a Metal device"]
    fn tile_stream_equals_one_call() {
        let causal = |co: usize, ci: usize, k: usize, seed: u32, time: usize| {
            let mut layer = Conv2d::new(
                &noise(co * 3 * ci * k * k, seed, 0.2),
                &noise(co, seed + 1, 0.1),
                [co, 3 * ci, k, k],
                Precision::Bf16,
            )
            .unwrap();
            layer.set_tile_frames(time).unwrap();
            layer
        };
        let plain = |co: usize, ci: usize, k: usize, seed: u32| {
            Conv2d::new(&noise(co * ci * k * k, seed, 0.2), &noise(co, seed + 1, 0.1), [co, ci, k, k], Precision::Bf16).unwrap()
        };
        let linear = |seed: u32| Bf16Linear::new(&noise(64, seed, 0.3), &noise(8, seed + 1, 0.1), 8, 8).unwrap();
        let (stem, one, half, end) = (causal(8, 3, 3, 1, 1), causal(8, 8, 3, 3, 1), causal(8, 8, 3, 5, 2), causal(32, 8, 3, 7, 1));
        // Four groups of two channels, three frames each, then a mix.
        let mut grouped = Conv2d::new(&noise(8 * 6 * 9, 9, 0.2), &[0.; 8], [8, 6, 3, 3], Precision::Bf16).unwrap();
        grouped.set_tile_frames(1).unwrap();
        let two = Conv2d::factorized(grouped, plain(8, 8, 1, 11), 4).unwrap();
        let (up, last) = (plain(8, 4, 3, 13), causal(3, 8, 3, 15, 1));
        let (q, k, v, o) = (linear(17), linear(19), linear(21), linear(23));
        let terms: Vec<Vec<f32>> = (0..8).map(|i| noise(8, 30 + i, 0.5).iter().map(|v| v + 1.).collect()).collect();
        let steps = [
            TileStep::Conv { layer: &stem, prepare: Prepare::None, stride: 1, padding: 1 },
            TileStep::Block { weight: &terms[0], bias: &terms[1], first: &one, weight2: &terms[2], bias2: &terms[3], second: &two, shortcut: None },
            TileStep::Conv { layer: &half, prepare: Prepare::PadBottomRight, stride: 2, padding: 0 },
            TileStep::Attention { weight: &terms[4], bias: &terms[5], query: &q, key: &k, value: &v, out: &o },
            TileStep::Conv { layer: &end, prepare: Prepare::None, stride: 1, padding: 1 },
            TileStep::Conv { layer: &up, prepare: Prepare::PixelShuffleFrames, stride: 1, padding: 1 },
            TileStep::Out { weight: &terms[6], bias: &terms[7], layer: &last },
        ];
        let chain = TileChain { steps: &steps, groups: 4 };
        let frames = noise(9 * 3 * 8 * 8, 99, 2.);
        let run = |range: std::ops::Range<usize>, state: &mut TileState| {
            let x = DeviceBf16::upload(&frames[range.start * 192..range.end * 192], [range.len(), 3, 8, 8]).unwrap();
            let y = tile_stream(&x, &chain, Some((4, 2)), state).unwrap();
            (y.shape(), y.download().unwrap())
        };
        let (shape, whole) = run(0..9, &mut TileState::default());
        // Nine frames halve to five, which double to nine.
        assert_eq!(shape, [9, 3, 8, 8]);
        let mut state = TileState::default();
        let (shape, mut parts) = run(0..5, &mut state);
        assert_eq!(shape, [5, 3, 8, 8]);
        assert!(state.started());
        parts.extend(run(5..9, &mut state).1);
        assert!(whole.iter().any(|v| v.abs() > 0.01) && whole.iter().all(|v| v.is_finite()));
        // The two-call run evaluates the same sums on other frame batches;
        // MPSGraph's reductions may differ in the last BF16 place.
        let worst = whole.iter().zip(&parts).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let scale = whole.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(worst <= scale / 64., "worst {worst} of {scale}");
    }

    /// [`tile_chain`] against one [`Conv2d::apply_stage`] run per convolution
    /// with the statistics turned into terms on the host: a pixel-shuffle
    /// convolution, a residual block with and without a shortcut, then a
    /// normalized end convolution.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "needs a Metal device"]
    fn tile_chain_equals_stages() {
        let round = |v: f32| crate::bf16::to_f32(crate::bf16::from_f32(v));
        let conv = |ci: usize, co: usize, k: usize, seed| {
            Conv2d::new(
                &noise(co * ci * k * k, seed, 0.05),
                &noise(co, seed + 1, 0.1),
                [co, ci, k, k],
                Precision::Bf16,
            )
            .unwrap()
        };
        let terms = |statistics: &(Vec<f32>, Vec<f32>), c: usize| {
            let per = c / 32;
            let mean: Vec<f32> = (0..c).map(|ch| round(statistics.0[ch / per])).collect();
            let rstd: Vec<f32> = (0..c)
                .map(|ch| round(1. / round(statistics.1[ch / per] + 1e-6).sqrt()))
                .collect();
            (mean, rstd)
        };
        let (h, w) = (12usize, 20usize);
        let x = DeviceBf16::upload(&noise(256 * h * w, 1, 6.), [1, 256, h, w]).unwrap();
        let up = conv(64, 64, 3, 2);
        let blocks = [(64usize, 64usize), (64, 128)].map(|(ci, co)| {
            (
                [
                    noise(ci, 4, 2.),
                    noise(ci, 5, 1.),
                    noise(co, 6, 2.),
                    noise(co, 7, 1.),
                ],
                [conv(ci, co, 3, 8), conv(co, co, 3, 10)],
                (ci != co).then(|| conv(ci, co, 1, 12)),
            )
        });
        let (end_terms, end) = (
            [noise(128, 14, 2.), noise(128, 15, 1.)],
            conv(128, 3, 3, 16),
        );
        fn stage<'a>(
            norm: Option<ChannelNorm<'a>>,
            prepare: Prepare,
            residual: Option<Residual<'a>>,
            statistics: bool,
        ) -> Stage<'a> {
            Stage {
                norm,
                prepare,
                stride: 1,
                padding: 1,
                residual,
                statistics_groups: statistics.then_some(32),
            }
        }
        // One run per convolution, statistics through the host.
        let (mut y, mean, variance) = up
            .apply_stage(&x, &stage(None, Prepare::PixelShuffle, None, true))
            .unwrap();
        let mut statistics = (mean, variance);
        for (t, [first, second], shortcut) in &blocks {
            let (ci, co) = (first.shape[1], first.shape[0]);
            let (mean, rstd) = terms(&statistics, ci);
            let norm = ChannelNorm {
                mean: &mean,
                rstd: &rstd,
                weight: &t[0],
                bias: &t[1],
            };
            let (inner, m, v) = first
                .apply_stage(&y, &stage(Some(norm), Prepare::None, None, true))
                .unwrap();
            let (mean, rstd) = terms(&(m, v), co);
            let norm = ChannelNorm {
                mean: &mean,
                rstd: &rstd,
                weight: &t[2],
                bias: &t[3],
            };
            let residual = Residual {
                input: &y,
                shortcut: shortcut.as_ref(),
            };
            let (out, m, v) = second
                .apply_stage(
                    &inner,
                    &stage(Some(norm), Prepare::None, Some(residual), true),
                )
                .unwrap();
            (y, statistics) = (out, (m, v));
        }
        let (mean, rstd) = terms(&statistics, 128);
        let norm = ChannelNorm {
            mean: &mean,
            rstd: &rstd,
            weight: &end_terms[0],
            bias: &end_terms[1],
        };
        let staged = end
            .apply_stage(&y, &stage(Some(norm), Prepare::None, None, false))
            .unwrap()
            .0;
        // The same as one graph.
        let mut steps = vec![TileStep::Conv {
            layer: &up,
            prepare: Prepare::PixelShuffle,
            stride: 1,
            padding: 1,
        }];
        for (t, [first, second], shortcut) in &blocks {
            steps.push(TileStep::Block {
                weight: &t[0],
                bias: &t[1],
                first,
                weight2: &t[2],
                bias2: &t[3],
                second,
                shortcut: shortcut.as_ref(),
            });
        }
        steps.push(TileStep::Out {
            weight: &end_terms[0],
            bias: &end_terms[1],
            layer: &end,
        });
        let fused = tile_chain(
            &x,
            &TileChain {
                steps: &steps,
                groups: 32,
            },
        )
        .unwrap();
        assert_eq!(fused.shape(), staged.shape());
        let (a, b) = (fused.download().unwrap(), staged.download().unwrap());
        let differing = a
            .iter()
            .zip(&b)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(differing, 0, "of {} values", a.len());
    }

    /// A stage graph must equal the staged operations it replaces: host
    /// arithmetic with a BF16 rounding after every step, [`silu_bf16`] and
    /// [`Conv2d::apply`]. Each case isolates one part of the graph.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "needs a Metal device"]
    fn stage_equals_staged_operations() {
        let round = |v: f32| crate::bf16::to_f32(crate::bf16::from_f32(v));
        let (c, h, w) = (64usize, 24usize, 40usize);
        let x = noise(c * h * w, 1, 6.);
        let geometry = |height, width, stride, padding| Conv2dInput {
            batch: 1,
            height,
            width,
            stride: [stride; 2],
            padding: [padding; 2],
        };
        let conv = |ci: usize, co: usize, k: usize, seed| {
            Conv2d::new(
                &noise(co * ci * k * k, seed, 0.05),
                &noise(co, seed + 1, 0.1),
                [co, ci, k, k],
                Precision::Bf16,
            )
            .unwrap()
        };
        let identity_terms = (vec![0f32; c], vec![1f32; c], vec![1f32; c], vec![0f32; c]);
        let learned_terms: (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) = (
            noise(c, 2, 0.5),
            noise(c, 3, 1.)
                .iter()
                .map(|v| round(v.abs() + 0.5))
                .collect(),
            noise(c, 4, 2.),
            noise(c, 5, 1.),
        );
        let mut centre = vec![0f32; c * c * 9];
        for i in 0..c {
            centre[(i * c + i) * 9 + 4] = 1.;
        }
        let identity_conv =
            Conv2d::new(&centre, &vec![0.; c], [c, c, 3, 3], Precision::Bf16).unwrap();
        let learned_conv = conv(c, c, 3, 6);
        let device = DeviceBf16::upload(&x, [1, c, h, w]).unwrap();
        let mut failures = Vec::new();
        let mut check = |label: &str, fused: (DeviceBf16, Vec<f32>, Vec<f32>), staged: &[f32]| {
            let values = fused.0.download().unwrap();
            let differing = values
                .iter()
                .zip(staged)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let groups = [1, 32, staged.len() / 32];
            let statistics = mean_f32_variance_bf16(staged, &groups, &[2]).unwrap();
            if values.len() != staged.len() || differing != 0 || (fused.1, fused.2) != statistics {
                failures.push(format!(
                    "{label}: {differing} of {} values differ",
                    staged.len()
                ));
            }
        };
        let plain = |norm, prepare, stride, padding, residual| Stage {
            norm,
            prepare,
            stride,
            padding,
            residual,
            statistics_groups: Some(32),
        };
        for (label, terms, layer) in [
            ("SiLU alone", &identity_terms, &identity_conv),
            ("normalization and SiLU", &learned_terms, &identity_conv),
            ("SiLU and convolution", &identity_terms, &learned_conv),
            (
                "normalization, SiLU and convolution",
                &learned_terms,
                &learned_conv,
            ),
        ] {
            let (mean, rstd, weight, bias) = terms;
            let normalized: Vec<f32> = x
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let ch = i / (h * w);
                    round(round(round(round(v - mean[ch]) * rstd[ch]) * weight[ch]) + bias[ch])
                })
                .collect();
            let active = silu_bf16(&normalized, c, h * w).unwrap();
            let staged = layer.apply(&active, &geometry(h, w, 1, 1)).unwrap();
            let norm = ChannelNorm {
                mean,
                rstd,
                weight,
                bias,
            };
            let stage = plain(Some(norm), Prepare::None, 1, 1, None);
            check(label, layer.apply_stage(&device, &stage).unwrap(), &staged);
        }

        // Residual add, direct and through a 1x1 shortcut convolution.
        let through = learned_conv.apply(&x, &geometry(h, w, 1, 1)).unwrap();
        let side = noise(c * h * w, 8, 4.);
        let side_device = DeviceBf16::upload(&side, [1, c, h, w]).unwrap();
        let sum = |a: &[f32], b: &[f32]| -> Vec<f32> {
            a.iter().zip(b).map(|(a, b)| round(a + b)).collect()
        };
        let residual = Residual {
            input: &side_device,
            shortcut: None,
        };
        let stage = plain(None, Prepare::None, 1, 1, Some(residual));
        check(
            "residual add",
            learned_conv.apply_stage(&device, &stage).unwrap(),
            &sum(&side, &through),
        );
        let narrow_side = noise(32 * h * w, 9, 4.);
        let narrow_device = DeviceBf16::upload(&narrow_side, [1, 32, h, w]).unwrap();
        let shortcut = conv(32, c, 1, 10);
        let projected = shortcut.apply(&narrow_side, &geometry(h, w, 1, 0)).unwrap();
        let residual = Residual {
            input: &narrow_device,
            shortcut: Some(&shortcut),
        };
        let stage = plain(None, Prepare::None, 1, 1, Some(residual));
        check(
            "residual add through a shortcut convolution",
            learned_conv.apply_stage(&device, &stage).unwrap(),
            &sum(&projected, &through),
        );

        // Pixel shuffle, then a convolution on a quarter of the channels.
        let (q, wide_h, wide_w) = (c / 4, h * 2, w * 2);
        let mut shuffled = vec![0f32; c * h * w];
        for ch in 0..q {
            for y in 0..h {
                for col in 0..w {
                    for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        shuffled[(ch * wide_h + y * 2 + dy) * wide_w + col * 2 + dx] =
                            x[((ch * 4 + dy * 2 + dx) * h + y) * w + col];
                    }
                }
            }
        }
        let after_shuffle = conv(q, 32, 3, 12);
        let staged = after_shuffle
            .apply(&shuffled, &geometry(wide_h, wide_w, 1, 1))
            .unwrap();
        let stage = plain(None, Prepare::PixelShuffle, 1, 1, None);
        check(
            "pixel shuffle",
            after_shuffle.apply_stage(&device, &stage).unwrap(),
            &staged,
        );

        // One zero row and column after the image, then a stride-2 convolution.
        let mut padded = vec![0f32; c * (h + 1) * (w + 1)];
        for ch in 0..c {
            for y in 0..h {
                padded[(ch * (h + 1) + y) * (w + 1)..][..w]
                    .copy_from_slice(&x[(ch * h + y) * w..][..w]);
            }
        }
        let staged = learned_conv
            .apply(&padded, &geometry(h + 1, w + 1, 2, 0))
            .unwrap();
        let stage = plain(None, Prepare::PadBottomRight, 2, 0, None);
        check(
            "bottom-right padding",
            learned_conv.apply_stage(&device, &stage).unwrap(),
            &staged,
        );
        assert!(failures.is_empty(), "{failures:?}");
    }

    #[test]
    fn convolution_geometry() {
        let c = Convolution {
            batch: 1,
            in_channels: 3,
            out_channels: 8,
            extent: &[5, 32, 32],
            kernel: &[3, 3, 3],
            stride: &[1, 2, 2],
            padding: &[0, 1, 1],
        };
        assert_eq!(c.output_extent().unwrap(), vec![3, 16, 16]);
        let [x, w, b, y] = c.shapes().unwrap();
        assert_eq!(x, [1, 3, 5, 32, 32]);
        assert_eq!(w, [8, 3, 3, 3, 3]);
        assert_eq!(b, [1, 8, 1, 1, 1]);
        assert_eq!(y, [1, 8, 3, 16, 16]);
        let one = Convolution {
            extent: &[7],
            kernel: &[3],
            stride: &[1],
            padding: &[1],
            ..c
        };
        let [x, _, b, y] = one.shapes().unwrap();
        assert_eq!(
            (x, b, y),
            (vec![1, 3, 1, 7], vec![1, 8, 1, 1], vec![1, 8, 1, 7])
        );
        assert!(Convolution {
            kernel: &[40, 3, 3],
            ..c
        }
        .output_extent()
        .is_err());
        assert!(Convolution {
            stride: &[0, 1, 1],
            ..c
        }
        .output_extent()
        .is_err());
    }

    #[test]
    fn rejects_mismatched_lengths() {
        assert!(linear_f32(&[0.; 3], &[0.; 4], &[0.; 2], 2, 2, 2).is_err());
        assert!(group_norm_f32(&[0.; 8], &[0.; 4], &[0.; 4], 1, 4, 2, 3, 1e-6).is_err());
        assert!(rms_norm_f32(&[0.; 8], Some(&[0.; 3]), &[2, 4], 1e-5).is_err());
    }
}
