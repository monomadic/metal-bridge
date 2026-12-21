//! Compute kernels encoded into a caller's command buffer.
//!
//! `kernel` runs fixed kernels to completion one at a time. Ports that keep a
//! frame on the GPU write their own kernels and encode several of them (and
//! [`Executable`](crate::Executable)s) into one command buffer. This module
//! is that path: [`Kernels::compile`] builds a library from source with the
//! chosen [`MathMode`] and keeps the named pipelines, cached for the process
//! by source, functions and mode; [`dispatch`] binds buffers and bytes and
//! encodes one grid with `dispatchThreadgroups:threadsPerThreadgroup:`, the
//! last threadgroup in each direction rounded up (kernels bound-check).
//! [`buffer`](fn@buffer), [`upload`], [`write`](fn@write) and [`read`] move plain values in and
//! out of shared buffers.
use std::ptr::NonNull;
use std::sync::{LazyLock, Mutex, PoisonError};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice,
    MTLLibrary, MTLMathFloatingPointFunctions, MTLMathMode, MTLResourceOptions, MTLSize,
};

use crate::lru::Lru;
use crate::{Context, Error, Result};

pub type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// How the Metal compiler may treat floating point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MathMode {
    /// `MTLCompileOptions` as created: fast math on. Kernels compiled this
    /// way before keep their bits only if they stay on it.
    Default,
    /// `fastMathEnabled = NO`, what `kernel` uses.
    NoFastMath,
    /// `mathMode = MTLMathModeSafe` with precise math functions. Contraction
    /// can still happen; kernels that must match a CPU bit for bit add
    /// `#pragma METAL fp contract(off)` and `precise::divide`.
    SafePrecise,
}

/// Libraries compiled at once. Each holds every pipeline of one source.
const CAPACITY: usize = 64;

struct Cache(Mutex<Lru<Vec<Pipeline>>>);
// SAFETY: compute pipeline states are immutable and documented as safe to
// share between threads; the map itself is behind a mutex.
unsafe impl Send for Cache {}
unsafe impl Sync for Cache {}
static CACHE: LazyLock<Cache> = LazyLock::new(|| Cache(Mutex::new(Lru::new(CAPACITY))));

/// The compute pipelines of one Metal source, by function name.
#[derive(Clone)]
pub struct Kernels {
    names: Vec<String>,
    pipelines: Vec<Pipeline>,
}

impl Kernels {
    /// Compile `functions` from `source` with `mode`, or take them from the
    /// process cache. The cache lock is not held while compiling.
    pub fn compile(
        context: &Context,
        source: &str,
        functions: &[&str],
        mode: MathMode,
    ) -> Result<Self> {
        let key = format!("{mode:?}\n{}\n{source}", functions.join(","));
        let cache = || CACHE.0.lock().unwrap_or_else(PoisonError::into_inner);
        // The guard is dropped before a miss compiles and locks again.
        let cached = cache().get(&key);
        let pipelines = match cached {
            Some(found) => found,
            None => {
                let built = build(context.device(), source, functions, mode)?;
                cache().insert(&key, built)
            }
        };
        Ok(Self {
            names: functions.iter().map(|s| s.to_string()).collect(),
            pipelines,
        })
    }

    /// The pipeline for `function`, which must be one of those compiled.
    pub fn get(&self, function: &str) -> Result<&Pipeline> {
        self.names
            .iter()
            .position(|n| n == function)
            .map(|i| &self.pipelines[i])
            .ok_or_else(|| Error::Graph(format!("kernel {function} was not compiled")))
    }
}

fn build(
    device: &ProtocolObject<dyn MTLDevice>,
    source: &str,
    functions: &[&str],
    mode: MathMode,
) -> Result<Vec<Pipeline>> {
    let options = MTLCompileOptions::new();
    match mode {
        MathMode::Default => {}
        MathMode::NoFastMath => {
            #[allow(deprecated)]
            options.setFastMathEnabled(false);
        }
        MathMode::SafePrecise => {
            options.setMathMode(MTLMathMode::Safe);
            options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        }
    }
    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
        .map_err(|e| Error::Graph(format!("Metal compile: {e}")))?;
    functions
        .iter()
        .map(|name| {
            let function = library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| Error::Graph(format!("missing kernel {name}")))?;
            device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| Error::Graph(format!("Metal pipeline {name}: {e}")))
        })
        .collect()
}

pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

mod sealed {
    pub trait Sealed {}
}

/// Element types any bit pattern of which is a valid value, so they can be
/// copied to and from GPU memory.
pub trait Plain: Copy + sealed::Sealed {}
macro_rules! plain {
    ($($t:ty),*) => {$(
        impl sealed::Sealed for $t {}
        impl Plain for $t {}
    )*};
}
plain!(u8, u16, u32, u64, i8, i16, i32, i64, f32, f64);
impl<T: Plain, const N: usize> sealed::Sealed for [T; N] {}
impl<T: Plain, const N: usize> Plain for [T; N] {}

/// A shared-storage buffer of `bytes` bytes on the context's device.
pub fn buffer(context: &Context, bytes: usize) -> Result<Buffer> {
    if bytes == 0 {
        return Err(Error::InvalidShape("empty buffer".into()));
    }
    context
        .device()
        .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
        .ok_or_else(|| Error::Allocation(format!("Metal buffer of {bytes} bytes")))
}

/// A shared buffer holding a copy of `values`.
pub fn upload<T: Plain>(context: &Context, values: &[T]) -> Result<Buffer> {
    let buffer = buffer(context, std::mem::size_of_val(values))?;
    write(&buffer, values)?;
    Ok(buffer)
}

/// Copy `values` to the start of a shared `buffer` the GPU is not using.
pub fn write<T: Plain>(buffer: &ProtocolObject<dyn MTLBuffer>, values: &[T]) -> Result<()> {
    let bytes = std::mem::size_of_val(values);
    if bytes > buffer.length() {
        return Err(Error::InvalidShape(format!(
            "{bytes} bytes into a buffer of {}",
            buffer.length()
        )));
    }
    // SAFETY: the buffer is shared, at least `bytes` long (checked) and
    // suitably aligned for any plain type (Metal aligns allocations to pages).
    unsafe {
        std::ptr::copy_nonoverlapping(
            values.as_ptr(),
            buffer.contents().as_ptr().cast::<T>(),
            values.len(),
        )
    };
    Ok(())
}

/// The first `count` values of a shared `buffer` the GPU has finished with.
pub fn read<T: Plain>(buffer: &ProtocolObject<dyn MTLBuffer>, count: usize) -> Result<Vec<T>> {
    count
        .checked_mul(std::mem::size_of::<T>())
        .filter(|&b| b <= buffer.length())
        .ok_or_else(|| {
            Error::InvalidShape(format!(
                "{count} values from a buffer of {}",
                buffer.length()
            ))
        })?;

    // SAFETY: in bounds (checked), aligned as in `write`, and every bit
    // pattern is a valid `T`.
    Ok(unsafe {
        std::slice::from_raw_parts(buffer.contents().as_ptr().cast::<T>(), count).to_vec()
    })
}

/// A kernel argument at the given index.
pub enum Argument<'a> {
    Buffer(usize, &'a ProtocolObject<dyn MTLBuffer>),
    /// Copied into the command stream with `setBytes:length:atIndex:`.
    Bytes(usize, &'a [u8]),
}

/// The threads of one dispatch.
#[derive(Clone, Copy, Debug)]
pub enum Grid {
    /// `threads` in one dimension, in threadgroups of `group` (the
    /// pipeline's `threadExecutionWidth` when `None`). Kernels that reduce in
    /// threadgroup memory name their group size.
    Linear {
        threads: usize,
        group: Option<usize>,
    },
    /// `width` x `height`, in threadgroups `threadExecutionWidth` wide and
    /// up to 8 tall.
    Planar { width: usize, height: usize },
}

/// Bind `arguments` and encode `pipeline` over `grid` into `encoder`.
pub fn dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &Pipeline,
    arguments: &[Argument<'_>],
    grid: Grid,
) -> Result<()> {
    encoder.setComputePipelineState(pipeline);
    for argument in arguments {
        // SAFETY: the caller keeps buffers alive until the command buffer
        // completes; setBytes copies the bytes immediately.
        unsafe {
            match *argument {
                Argument::Buffer(index, buffer) => {
                    encoder.setBuffer_offset_atIndex(Some(buffer), 0, index)
                }
                Argument::Bytes(index, bytes) => {
                    let pointer = NonNull::new(bytes.as_ptr().cast_mut().cast())
                        .ok_or_else(|| Error::InvalidShape("empty kernel bytes".into()))?;
                    encoder.setBytes_length_atIndex(pointer, bytes.len(), index)
                }
            }
        }
    }
    let width = pipeline.threadExecutionWidth();
    let (threads, group) = match grid {
        Grid::Linear { threads, group } => ((threads, 1), (group.unwrap_or(width), 1)),
        Grid::Planar { width: w, height } => (
            (w, height),
            (
                width,
                (pipeline.maxTotalThreadsPerThreadgroup() / width).clamp(1, 8),
            ),
        ),
    };
    if threads.0 == 0 || threads.1 == 0 || group.0 == 0 {
        return Err(Error::InvalidShape(format!("empty grid {grid:?}")));
    }
    if group.0 * group.1 > pipeline.maxTotalThreadsPerThreadgroup() {
        return Err(Error::InvalidShape(format!(
            "threadgroup {group:?} exceeds the pipeline's {}",
            pipeline.maxTotalThreadsPerThreadgroup()
        )));
    }
    let size = |(width, height): (usize, usize)| MTLSize {
        width,
        height,
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(
        size((threads.0.div_ceil(group.0), threads.1.div_ceil(group.1))),
        size(group),
    );
    Ok(())
}
