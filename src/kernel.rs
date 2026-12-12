//! Element-wise Metal compute kernels that reproduce PyTorch-MPS kernel
//! arithmetic where no MPSGraph op does.
//!
//! Every kernel is compiled from the Metal source shown in its function with
//! `MTLCompileOptions.fastMathEnabled = NO` and default language options, then
//! dispatched once on the context's command queue with
//! `dispatchThreads:threadsPerThreadgroup:` and waited on. Sources that use
//! `#pragma clang fp contract(off)` keep every multiply and add separately
//! rounded. Changing a source, a threadgroup width or the compile options
//! counts as a numerical change.
//!
//! Inputs and outputs are host F32 slices of equal length. Empty inputs return
//! empty outputs without touching Metal.

use crate::{Error, Result};

/// Largest element count a kernel accepts (the `uint` thread index range).
pub const MAX_ELEMENTS: usize = u32::MAX as usize;

fn check_count(count: usize) -> Result<()> {
    if count > MAX_ELEMENTS {
        return Err(Error::InvalidShape(format!(
            "{count} elements exceed {MAX_ELEMENTS}"
        )));
    }
    Ok(())
}

const HEADER: &str = "#include <metal_stdlib>\nusing namespace metal;\n";

/// `y[i] = powr(abs(x[i]), exponent)`, then rounded to the nearest BF16 (ties
/// to even, by integer arithmetic on the F32 bits) and returned widened.
///
/// The exponent is a runtime constant buffer, not a literal: MPSGraph and the
/// Metal compiler fold a literal square into `x*x`, which rounds differently
/// from PyTorch's scalar `pow` kernel. Threadgroups of 32.
pub fn powr_abs_bf16(input: &[f32], exponent: f32) -> Result<Vec<f32>> {
    const SOURCE: &str = "kernel void powr_abs_bf16(device const float *x [[buffer(0)]],device float *y [[buffer(1)]],constant float &exponent [[buffer(2)]],uint i [[thread_position_in_grid]]) {float p=powr(abs(x[i]),exponent);uint b=as_type<uint>(p);b+=0x7fff+((b>>16)&1);y[i]=as_type<float>(b&0xffff0000);}";
    check_count(input.len())?;
    imp::unary(
        &format!("{HEADER}{SOURCE}"),
        "powr_abs_bf16",
        input,
        Some(&exponent.to_ne_bytes()),
        input.len(),
        32,
    )
}

/// `y[i] = powr(abs(x[i]), exponent)` in F32, exponent as a runtime constant.
/// Threadgroups of 32.
pub fn powr_abs(input: &[f32], exponent: f32) -> Result<Vec<f32>> {
    const SOURCE: &str = "kernel void powr_abs(device const float*x[[buffer(0)]],device float*y[[buffer(1)]],constant float&e[[buffer(2)]],uint i[[thread_position_in_grid]]){y[i]=powr(abs(x[i]),e);}";
    check_count(input.len())?;
    imp::unary(
        &format!("{HEADER}{SOURCE}"),
        "powr_abs",
        input,
        Some(&exponent.to_ne_bytes()),
        input.len(),
        32,
    )
}

/// Precise F32 SiLU, `x / (1 + precise::exp(-x))`, with contraction off.
/// Threadgroups of 64 with a bounds check.
pub fn silu_precise(input: &[f32]) -> Result<Vec<f32>> {
    const SOURCE: &str = "#pragma clang fp contract(off)\nkernel void silu_precise(device const float*x[[buffer(0)]],device float*y[[buffer(1)]],constant uint&n[[buffer(2)]],uint i[[thread_position_in_grid]]){if(i<n)y[i]=x[i]/(1.f+precise::exp(-x[i]));}";
    check_count(input.len())?;
    imp::unary(
        &format!("{HEADER}{SOURCE}"),
        "silu_precise",
        input,
        Some(&(input.len() as u32).to_ne_bytes()),
        input.len(),
        64,
    )
}

/// Sinusoidal embedding of `input`, rounded to BF16 in the kernel (ties to
/// even) and returned widened.
///
/// Element `i` computes `angle = scale * exp((log_base * x[i]) / divisor)`
/// with the non-precise `exp`, then `sin(angle)` for `i < half` and
/// `cos(angle)` otherwise. The constants are compiled in as F32 literals.
/// With `log_base = -ln(10000)` (as F32), `divisor = half = 128` and
/// `scale = t`, this is a diffusion timestep embedding at time `t` for
/// frequency indices `x`. Default contraction, threadgroups of 32, no
/// bounds check.
pub fn sinusoidal_bf16(
    input: &[f32],
    log_base: f32,
    divisor: f32,
    scale: f32,
    half: u32,
) -> Result<Vec<f32>> {
    check_count(input.len())?;
    for value in [log_base, divisor, scale] {
        if !value.is_finite() {
            return Err(Error::InvalidShape(format!("non-finite constant {value}")));
        }
    }
    let source = format!(
        "{HEADER}kernel void sinusoidal_bf16(device const float*x [[buffer(0)]],device float*y [[buffer(1)]],uint i [[thread_position_in_grid]]){{float exponent=({}*x[i])/{};float angle={}*exp(exponent);float value=i<{half}?sin(angle):cos(angle);uint b=as_type<uint>(value);b+=0x7fff+((b>>16)&1);y[i]=as_type<float>(b&0xffff0000);}}",
        literal(log_base),
        literal(divisor),
        literal(scale),
    );
    imp::unary(&source, "sinusoidal_bf16", input, None, input.len(), 32)
}

/// A Metal F32 literal that parses to exactly `value`.
fn literal(value: f32) -> String {
    // `{:?}` prints the shortest decimal that round-trips to the same f32.
    let text = format!("{value:?}");
    if text.contains(['.', 'e', 'E']) {
        format!("{text}f")
    } else {
        format!("{text}.f")
    }
}

/// `precise::exp(0.5f * x)` in F32 (a standard deviation from a log
/// variance), with contraction off. Threadgroups of 64 with a bounds check.
pub fn exp_half_precise(input: &[f32]) -> Result<Vec<f32>> {
    const SOURCE: &str = "#pragma clang fp contract(off)\nkernel void exp_half_precise(device const float*x[[buffer(0)]],device float*y[[buffer(1)]],constant uint&n[[buffer(2)]],uint i[[thread_position_in_grid]]){if(i<n)y[i]=precise::exp(0.5f*x[i]);}";
    check_count(input.len())?;
    imp::unary(
        &format!("{HEADER}{SOURCE}"),
        "exp_half_precise",
        input,
        Some(&(input.len() as u32).to_ne_bytes()),
        input.len(),
        64,
    )
}

/// One à-trous level of a 3×3 binomial blur on each `[height, width]` plane of
/// `input` (planes are consecutive), sampling at `radius` pixels and clamping
/// at the edges: weights `(dy == 0 ? 2 : 1) * (dx == 0 ? 2 : 1) / 16`, summed
/// in the order dy, dx = -1, 0, 1 (a wavelet colour fix's blur). Threadgroups
/// of 64 with a bounds check; the constant at index 2 is the `uint4`
/// `(count, height, width, radius)`.
pub fn wavelet_blur(input: &[f32], height: usize, width: usize, radius: usize) -> Result<Vec<f32>> {
    const SOURCE: &str = "kernel void blur(device const float*x [[buffer(0)]],device float*y [[buffer(1)]],constant uint4&d [[buffer(2)]],uint i [[thread_position_in_grid]]){if(i>=d.x)return;uint plane=d.y*d.z;uint base=i/plane*plane;int row=(i%plane)/d.z,col=i%d.z;float sum=0.f;for(int dy=-1;dy<=1;dy++){int yy=clamp(row+dy*int(d.w),0,int(d.y)-1);for(int dx=-1;dx<=1;dx++){int xx=clamp(col+dx*int(d.w),0,int(d.z)-1);float coefficient=float((dy==0?2:1)*(dx==0?2:1))/16.f;sum+=x[base+yy*d.z+xx]*coefficient;}}y[i]=sum;}";
    check_count(input.len())?;
    if height
        .checked_mul(width)
        .is_none_or(|plane| plane == 0 || !input.len().is_multiple_of(plane))
    {
        return Err(Error::InvalidShape(format!(
            "{} values are not {height}x{width} planes",
            input.len()
        )));
    }
    let narrow =
        |v: usize| u32::try_from(v).map_err(|_| Error::InvalidShape(format!("{v} exceeds u32")));
    let dims = [
        narrow(input.len())?,
        narrow(height)?,
        narrow(width)?,
        narrow(radius)?,
    ];
    let constant: Vec<u8> = dims.iter().flat_map(|d| d.to_ne_bytes()).collect();
    imp::unary(
        &format!("{HEADER}{SOURCE}"),
        "blur",
        input,
        Some(&constant),
        input.len(),
        64,
    )
}

/// Rotary embedding on interleaved pairs in F32, with contraction off.
///
/// `input` is `[rows, heads, head_dim]`; `angles` is `[rows, pairs]` and is
/// shared by every head of a row. For pair `f` at `p = 2f`:
/// `y[p] = x[p]*cos - x[p+1]*sin` and `y[p+1] = x[p+1]*cos + x[p]*sin`, with
/// `precise::cos`/`precise::sin` and each product rounded separately. The
/// trailing `head_dim - 2*pairs` values of each head pass through unchanged.
/// One thread per (row, head, pair), threadgroups of 32.
pub fn rope_interleaved(
    input: &[f32],
    angles: &[f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    pairs: usize,
) -> Result<Vec<f32>> {
    let row_width = heads.checked_mul(head_dim);
    let threads = rows.checked_mul(heads).and_then(|n| n.checked_mul(pairs));
    let (Some(row_width), Some(threads)) = (row_width, threads) else {
        return Err(Error::InvalidShape("rotary shape overflows".into()));
    };
    if heads == 0
        || pairs == 0
        || pairs.checked_mul(2).is_none_or(|p| p > head_dim)
        || rows.checked_mul(row_width) != Some(input.len())
        || rows.checked_mul(pairs) != Some(angles.len())
    {
        return Err(Error::InvalidShape(format!(
            "rotary rows {rows} heads {heads} dim {head_dim} pairs {pairs} for {} values and {} angles",
            input.len(),
            angles.len()
        )));
    }
    check_count(input.len())?;
    check_count(threads)?;
    let last = pairs - 1;
    let tail = if 2 * pairs == head_dim {
        String::new()
    } else {
        format!(
            "if(f=={last}){{for(uint j={};j<{head_dim};j++)y[row*{row_width}+head*{head_dim}+j]=x[row*{row_width}+head*{head_dim}+j];}}",
            2 * pairs
        )
    };
    let source = format!(
        "{HEADER}#pragma clang fp contract(off)\nkernel void rope_interleaved(device const float*x[[buffer(0)]],device const float*a[[buffer(1)]],device float*y[[buffer(2)]],uint i[[thread_position_in_grid]]){{uint row=i/({heads}*{pairs});uint head=(i/{pairs})%{heads};uint f=i%{pairs};uint p=row*{row_width}+head*{head_dim}+f*2;float angle=a[row*{pairs}+f];float c=precise::cos(angle);float s=precise::sin(angle);float u=x[p]*c;float v=x[p+1]*s;float u2=x[p+1]*c;float v2=x[p]*s;y[p]=u-v;y[p+1]=u2+v2;{tail}}}"
    );
    imp::binary(&source, "rope_interleaved", input, angles, threads, 32)
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use crate::{Error, Result};

    pub(super) fn unary(
        _: &str,
        _: &str,
        input: &[f32],
        _: Option<&[u8]>,
        _: usize,
        _: usize,
    ) -> Result<Vec<f32>> {
        if input.is_empty() {
            return Ok(Vec::new());
        }
        Err(Error::Unsupported)
    }

    pub(super) fn binary(
        _: &str,
        _: &str,
        input: &[f32],
        _: &[f32],
        _: usize,
        _: usize,
    ) -> Result<Vec<f32>> {
        if input.is_empty() {
            return Ok(Vec::new());
        }
        Err(Error::Unsupported)
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use std::ptr::NonNull;
    use std::sync::{LazyLock, Mutex, PoisonError};

    use objc2::rc::{autoreleasepool, Retained};
    use objc2::runtime::ProtocolObject;
    use objc2_foundation::NSString;
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
        MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice,
        MTLLibrary, MTLResourceOptions, MTLSize,
    };

    use crate::lru::Lru;
    use crate::tensor::{f32_bytes, f32_bytes_mut, try_zeroed};
    use crate::{Context, Error, Result};

    type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

    /// Compiled pipelines kept at once. Kernels that compile constants or
    /// shapes into their source (`sinusoidal_bf16` per timestep,
    /// `rope_interleaved` per shape) would otherwise grow the cache forever.
    const PIPELINE_CAPACITY: usize = 256;

    struct Pipelines(Mutex<Lru<Pipeline>>);
    // SAFETY: compute pipeline states are immutable and documented as safe to
    // share between threads; the map itself is behind a mutex.
    unsafe impl Send for Pipelines {}
    unsafe impl Sync for Pipelines {}

    static PIPELINES: LazyLock<Pipelines> =
        LazyLock::new(|| Pipelines(Mutex::new(Lru::new(PIPELINE_CAPACITY))));

    fn pipelines() -> std::sync::MutexGuard<'static, Lru<Pipeline>> {
        PIPELINES.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The pipeline for `function` in `source`, compiled on first use. The
    /// cache lock is not held while compiling, so a miss never stalls kernels
    /// that are already cached; two threads missing on the same source both
    /// compile it and keep the first result.
    fn pipeline(context: &Context, source: &str, function: &str) -> Result<Pipeline> {
        let key = format!("{function}\n{source}");
        if let Some(found) = pipelines().get(&key) {
            return Ok(found);
        }
        let options = MTLCompileOptions::new();
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        let library = context
            .device()
            .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
            .map_err(|e| Error::Graph(format!("Metal compile: {e}")))?;
        let function = library
            .newFunctionWithName(&NSString::from_str(function))
            .ok_or_else(|| Error::Graph(format!("missing kernel {function}")))?;
        let state = context
            .device()
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| Error::Graph(format!("Metal pipeline: {e}")))?;
        Ok(pipelines().insert(&key, state))
    }

    type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

    fn input_buffer(context: &Context, values: &[f32]) -> Result<Buffer> {
        let bytes = f32_bytes(values);
        // SAFETY: the pointer covers `bytes.len()` readable bytes; Metal copies
        // them before returning.
        unsafe {
            context.device().newBufferWithBytes_length_options(
                NonNull::new_unchecked(bytes.as_ptr().cast_mut().cast()),
                bytes.len(),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or_else(|| Error::Allocation(format!("{}-byte Metal buffer", bytes.len())))
    }

    fn output_buffer(context: &Context, count: usize) -> Result<Buffer> {
        let length = count * 4;
        context
            .device()
            .newBufferWithLength_options(length, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error::Allocation(format!("{length}-byte Metal buffer")))
    }

    enum Argument<'a> {
        Buffer(&'a ProtocolObject<dyn MTLBuffer>),
        Bytes(&'a [u8]),
    }

    fn dispatch(
        context: &Context,
        source: &str,
        function: &str,
        arguments: &[Argument<'_>],
        threads: usize,
        group: usize,
    ) -> Result<()> {
        let state = pipeline(context, source, function)?;
        let command = context
            .queue()
            .commandBuffer()
            .ok_or_else(|| Error::Graph("no command buffer".into()))?;
        let encoder = command
            .computeCommandEncoder()
            .ok_or_else(|| Error::Graph("no compute encoder".into()))?;
        encoder.setComputePipelineState(&state);
        for (index, argument) in arguments.iter().enumerate() {
            // SAFETY: buffers outlive the synchronous dispatch; setBytes copies
            // the constant bytes immediately.
            unsafe {
                match argument {
                    Argument::Buffer(buffer) => {
                        encoder.setBuffer_offset_atIndex(Some(buffer), 0, index)
                    }
                    Argument::Bytes(bytes) => encoder.setBytes_length_atIndex(
                        NonNull::new_unchecked(bytes.as_ptr().cast_mut().cast()),
                        bytes.len(),
                        index,
                    ),
                }
            }
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.dispatchThreads_threadsPerThreadgroup(size(threads), size(group));
        encoder.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        if command.status() == MTLCommandBufferStatus::Error {
            return Err(Error::Graph("Metal command buffer failed".into()));
        }
        Ok(())
    }

    fn read(buffer: &ProtocolObject<dyn MTLBuffer>, count: usize) -> Result<Vec<f32>> {
        let mut values = try_zeroed::<f32>(count)?;
        // SAFETY: the shared buffer holds `count` F32 values written by a
        // completed command buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                buffer.contents().as_ptr().cast::<u8>(),
                f32_bytes_mut(&mut values).as_mut_ptr(),
                count * 4,
            );
        }
        Ok(values)
    }

    /// One input buffer, one output buffer of the same length, and an
    /// optional constant at index 2.
    pub(super) fn unary(
        source: &str,
        function: &str,
        input: &[f32],
        constant: Option<&[u8]>,
        threads: usize,
        group: usize,
    ) -> Result<Vec<f32>> {
        if input.is_empty() {
            return Ok(Vec::new());
        }
        let context = Context::shared()?;
        autoreleasepool(|_| {
            let x = input_buffer(context, input)?;
            let y = output_buffer(context, input.len())?;
            dispatch(
                context,
                source,
                function,
                &[Argument::Buffer(&x), Argument::Buffer(&y)]
                    .into_iter()
                    .chain(constant.map(Argument::Bytes))
                    .collect::<Vec<_>>(),
                threads,
                group,
            )?;
            read(&y, input.len())
        })
    }

    /// Two input buffers and one output the length of the first.
    pub(super) fn binary(
        source: &str,
        function: &str,
        input: &[f32],
        second: &[f32],
        threads: usize,
        group: usize,
    ) -> Result<Vec<f32>> {
        if input.is_empty() {
            return Ok(Vec::new());
        }
        let context = Context::shared()?;
        autoreleasepool(|_| {
            let x = input_buffer(context, input)?;
            let a = input_buffer(context, second)?;
            let y = output_buffer(context, input.len())?;
            dispatch(
                context,
                source,
                function,
                &[
                    Argument::Buffer(&x),
                    Argument::Buffer(&a),
                    Argument::Buffer(&y),
                ],
                threads,
                group,
            )?;
            read(&y, input.len())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literals_round_trip() {
        for value in [-9.210_340_5_f32, 128.0, 1000.0, 1e-20, 0.1] {
            let text = literal(value);
            let parsed: f32 = text.trim_end_matches('f').parse().unwrap();
            assert_eq!(parsed.to_bits(), value.to_bits(), "{text}");
        }
        assert_eq!(literal(128.0), "128.0f");
    }

    #[test]
    fn rope_rejects_bad_shapes() {
        assert!(rope_interleaved(&[0.; 8], &[0.; 2], 1, 2, 4, 3).is_err());
        assert!(rope_interleaved(&[0.; 8], &[0.; 3], 1, 2, 4, 2).is_err());
        assert!(rope_interleaved(&[0.; 7], &[0.; 2], 1, 2, 4, 2).is_err());
        assert!(rope_interleaved(&[], &[], 0, 2, 4, 0).is_err());
    }
}
