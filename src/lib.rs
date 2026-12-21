//! MPSGraph operations that reproduce PyTorch-MPS graphs bit for bit.
//!
//! PyTorch's MPS backend lowers tensor operations to Apple's MPSGraph. A Rust
//! port matches it exactly only when it builds the *same* graph operations,
//! with the same data types, staging and feed layout. This crate holds the
//! shared pieces such ports need:
//!
//! * [`Context`]: the process-wide Metal device and command queue.
//! * [`GraphCache`] / [`CachedGraph`]: compiled graphs keyed by operation and
//!   shape, with serialised execution.
//! * [`Executable`]: a graph compiled for several targets that encodes into a
//!   caller's command buffer over buffers the caller owns.
//! * `compute`: cached compute pipelines from source with a chosen math mode,
//!   and a dispatch that encodes into a caller's encoder (1-D or 2-D grids).
//! * [`TensorData`] helpers: host bytes in and out of `MPSGraphTensorData`.
//! * [`bf16`]: F32 ↔ BF16 bit conversions with the rounding PyTorch uses.
//! * [`random`]: PyTorch's MPS Philox generator contract (normal draws and
//!   random-key permutations).
//! * [`ops`]: graph operations (linear, LoRA merge, SiLU, staged attention,
//!   convolution, group and RMS normalization).
//! * [`kernel`]: element-wise Metal kernels where PyTorch's arithmetic has no
//!   MPSGraph equivalent (BF16 power, precise SiLU and exponential, rotary,
//!   wavelet blur).
//! * [`profile`]: opt-in wall-time accounting for the feed, run and read steps.
//! * [`resident`]: F32 graphs on shared buffers with registered weights kept
//!   on the device, and sub-graph builders for whole-model graphs.
//!
//! Every operation here documents the exact MPSGraph calls it makes. Changing
//! any of them changes output bits, so consumers re-prove bit-identity before
//! switching to a new operation or version.
//!
//! On platforms other than macOS the crate builds, the pure helpers work and
//! every GPU operation returns [`Error::Unsupported`].
//!
//! Some items exist only on macOS because they expose Apple types: [`Context`],
//! [`GraphCache`], [`CachedGraph`], [`Executable`], `compute`, the
//! [`TensorData`] helpers, `sys`,
//! `ops::chain`, and `resident`'s graph-assembly API (`run`, `run_targets`,
//! `feed`, `build` and friends). Code that names them needs
//! `#[cfg(target_os = "macos")]`; the host-slice operations do not.

// The links above name macOS-only items, which rustdoc cannot resolve when
// documenting for another target. CI documents on macOS with warnings denied.
#![cfg_attr(not(target_os = "macos"), allow(rustdoc::broken_intra_doc_links))]

pub mod bf16;
pub mod f16;
pub mod kernel;
pub mod ops;
pub mod profile;
pub mod random;
pub mod resident;

mod lru;

#[cfg(target_os = "macos")]
pub mod compute;
#[cfg(target_os = "macos")]
mod device;
#[cfg(target_os = "macos")]
mod executable;
#[cfg(target_os = "macos")]
mod graph;
#[cfg(target_os = "macos")]
mod tensor;

#[cfg(target_os = "macos")]
pub use device::Context;
#[cfg(target_os = "macos")]
pub use executable::{Binding, Executable};
#[cfg(target_os = "macos")]
pub use graph::{CachedGraph, GraphCache, GraphIo};
#[cfg(target_os = "macos")]
pub use tensor::{
    read_bytes, shape_array, tensor_data_from_buffer, tensor_data_from_bytes,
    tensor_data_from_nsdata, TensorData,
};

/// Re-exported Apple bindings so consumers build graphs against the same
/// versions this crate links.
#[cfg(target_os = "macos")]
pub mod sys {
    pub use objc2;
    pub use objc2_foundation;
    pub use objc2_metal;
    pub use objc2_metal_performance_shaders;
    pub use objc2_metal_performance_shaders_graph;
}

use std::fmt;

/// Failure of a bridge operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Shape, element count or buffer length rejected before touching Metal.
    InvalidShape(String),
    /// The operation needs a newer OS (for example BF16 needs macOS 14).
    OsTooOld(&'static str),
    /// No Metal device or command queue.
    DeviceUnavailable,
    /// Building or running the graph did not produce the expected tensor.
    Graph(String),
    /// Host allocation failed.
    Allocation(String),
    /// GPU operations are only available on macOS.
    Unsupported,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidShape(message) => write!(f, "invalid shape: {message}"),
            Error::OsTooOld(message) => write!(f, "{message}"),
            Error::DeviceUnavailable => f.write_str("Metal device or command queue unavailable"),
            Error::Graph(message) => write!(f, "MPSGraph failed: {message}"),
            Error::Allocation(message) => write!(f, "allocation failed: {message}"),
            Error::Unsupported => f.write_str("MPSGraph operations require macOS"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// Element types the bridge moves between host memory and MPSGraph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DataType {
    F32,
    /// Stored on the host as raw `u16` bit patterns; see [`bf16`].
    BF16,
    I32,
}

impl DataType {
    /// Bytes per element.
    pub const fn size(self) -> usize {
        match self {
            DataType::F32 | DataType::I32 => 4,
            DataType::BF16 => 2,
        }
    }
}

/// Validate a shape and return its element count.
///
/// Rejects empty shapes, zero or oversized dimensions (more than `i32::MAX`,
/// which MPSGraph shapes cannot hold), overflow and counts above `max_count`.
pub fn element_count(shape: &[usize], max_rank: usize, max_count: usize) -> Result<usize> {
    if shape.is_empty() || shape.len() > max_rank {
        return Err(Error::InvalidShape(format!(
            "rank {} outside 1..={max_rank}",
            shape.len()
        )));
    }
    let mut product = 1usize;
    for &dimension in shape {
        if dimension == 0 || dimension > i32::MAX as usize {
            return Err(Error::InvalidShape(format!("dimension {dimension}")));
        }
        product = product
            .checked_mul(dimension)
            .filter(|&p| p <= max_count)
            .ok_or_else(|| {
                Error::InvalidShape(format!("{shape:?} exceeds {max_count} elements"))
            })?;
    }
    Ok(product)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn element_count_rejects_bad_shapes() {
        for shape in [
            &[][..],
            &[0][..],
            &[1, 1, 1, 1, 1][..],
            &[16_777_217][..],
            &[usize::MAX, 2][..],
            &[1 << 31][..],
        ] {
            assert!(element_count(shape, 4, 16_777_216).is_err(), "{shape:?}");
        }
        assert_eq!(element_count(&[3, 40, 40, 16], 4, 16_777_216), Ok(76_800));
    }
}
