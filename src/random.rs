//! PyTorch 2.10 MPS generator contract.
//!
//! PyTorch's MPS generator keeps a Philox4x32-10 (seed, offset) pair on the CPU.
//! Each random call derives a seven-word Int32 state tensor
//! `[1, philox(seed, offset)[0..4], seed_lo, seed_hi]`, feeds it to an MPSGraph
//! random op and advances the offset by one per call, independently of shape.
//! The `draw_index` arguments below are that per-call offset counted from
//! seeding. These functions hold no generator state of their own.
//!
//! Apple does not promise cross-OS stability of the MPSGraph random stream.
//! Record the OS build next to any reference checksum.

use crate::{Error, Result};

/// Largest element count the random ops accept.
pub const MAX_ELEMENTS: usize = 16_777_216;

/// Philox4x32-10 with key `seed` and counter `[offset_lo, offset_hi, 0, 0]`.
pub fn philox(seed: u64, offset: u64) -> [u32; 4] {
    let mut c = [offset as u32, (offset >> 32) as u32, 0, 0];
    let mut k = [seed as u32, (seed >> 32) as u32];
    for _ in 0..10 {
        let a = 0xD251_1F53u64 * u64::from(c[0]);
        let b = 0xCD9E_8D57u64 * u64::from(c[2]);
        c = [
            (b >> 32) as u32 ^ c[1] ^ k[0],
            b as u32,
            (a >> 32) as u32 ^ c[3] ^ k[1],
            a as u32,
        ];
        k[0] = k[0].wrapping_add(0x9E37_79B9);
        k[1] = k[1].wrapping_add(0xBB67_AE85);
    }
    c
}

/// The seven-word state tensor PyTorch feeds MPSGraph for one random call.
pub fn state(seed: u64, draw_index: u64) -> [u32; 7] {
    let p = philox(seed, draw_index);
    [1, p[0], p[1], p[2], p[3], seed as u32, (seed >> 32) as u32]
}

/// Standard normal BF16 draws, returned as raw BF16 bits in row-major order.
///
/// Graph: Int32 `[7]` placeholder → `randomTensorWithShape:descriptor:
/// stateTensor:` with a Normal/BFloat16 descriptor (mean 0, standard
/// deviation 1, default sampling). The state is fed as an `MPSNDArray`.
/// Rank 1–4, at most [`MAX_ELEMENTS`] elements, macOS 14 or later.
pub fn normal_bf16(seed: u64, draw_index: u64, shape: &[usize]) -> Result<Vec<u16>> {
    let count = crate::element_count(shape, 4, MAX_ELEMENTS)?;
    #[cfg(target_os = "macos")]
    {
        imp::normal_bf16(seed, draw_index, shape, count)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (seed, draw_index, count);
        Err(Error::Unsupported)
    }
}

/// [`normal_bf16`] widened losslessly to F32.
pub fn normal_bf16_f32(seed: u64, draw_index: u64, shape: &[usize]) -> Result<Vec<f32>> {
    let bits = normal_bf16(seed, draw_index, shape)?;
    Ok(bits.into_iter().map(crate::bf16::to_f32).collect())
}

/// Largest element count [`normal_from_state`] accepts.
pub const MAX_STATE_ELEMENTS: usize = 67_108_864;

/// Standard normal draws for an explicit seven-word state, returned widened
/// to F32 (BF16 draws widen losslessly).
///
/// Graph: Int32 `[7]` placeholder → `randomTensorWithShape:descriptor:
/// stateTensor:` with a Normal descriptor of the given precision (mean 0,
/// standard deviation 1). Unlike [`normal_bf16`], the state is an `NSData`
/// feed (`initWithDevice:data:shape:dataType:`). `shape` has rank 0–4; a
/// caller with more axes passes the flattened `[count]`, which draws the same
/// row-major stream. BF16 needs macOS 14.
pub fn normal_from_state(
    state: &[u32; 7],
    shape: &[usize],
    precision: crate::ops::Precision,
) -> Result<Vec<f32>> {
    if shape.len() > 4 {
        return Err(Error::InvalidShape(format!("rank {} above 4", shape.len())));
    }
    let count = if shape.is_empty() {
        1
    } else {
        crate::element_count(shape, 4, MAX_STATE_ELEMENTS)?
    };
    #[cfg(target_os = "macos")]
    {
        imp::normal_from_state(state, shape, count, precision)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (state, count, precision);
        Err(Error::Unsupported)
    }
}

/// PyTorch MPS `randperm`: argsort of uniform Int32 keys.
///
/// Graph: Int32 `[7]` placeholder → `randomTensorWithShape:descriptor:
/// stateTensor:` with a Uniform/Int32 descriptor over
/// `[i64::MIN, i64::MAX]` → `argSortWithTensor:axis:0`. Equal keys keep
/// Apple's argsort order. At most [`MAX_ELEMENTS`]; an empty request returns
/// an empty vector without touching Metal. macOS 14 or later.
pub fn permutation(seed: u64, draw_index: u64, count: usize) -> Result<Vec<u32>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if count > MAX_ELEMENTS {
        return Err(Error::InvalidShape(format!(
            "permutation of {count} exceeds {MAX_ELEMENTS}"
        )));
    }
    #[cfg(target_os = "macos")]
    {
        imp::permutation(seed, draw_index, count)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (seed, draw_index);
        Err(Error::Unsupported)
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use std::sync::LazyLock;

    use objc2::rc::{autoreleasepool, Retained};
    use objc2_foundation::NSInteger;
    use objc2_metal_performance_shaders::MPSDataType;
    use objc2_metal_performance_shaders_graph::{
        MPSGraph, MPSGraphRandomDistribution, MPSGraphRandomOpDescriptor, MPSGraphTensor,
    };

    use super::state;
    use crate::graph::{lock, GraphIo};
    use crate::ops::Precision;
    use crate::tensor::{f32_bytes_mut, try_zeroed};
    use crate::{
        read_bytes, shape_array, tensor_data_from_bytes, tensor_data_from_nsdata, Context,
        DataType, Error, GraphCache, Result,
    };

    static GRAPHS: LazyLock<GraphCache> = LazyLock::new(|| GraphCache::new(64));

    fn require_macos_14() -> Result<()> {
        if objc2::available!(macos = 14.0) {
            Ok(())
        } else {
            Err(Error::OsTooOld("MPSGraph BF16 random ops require macOS 14"))
        }
    }

    fn state_placeholder(graph: &MPSGraph) -> Retained<MPSGraphTensor> {
        // SAFETY: a static Int32 [7] placeholder on a live graph.
        unsafe {
            graph.placeholderWithShape_dataType_name(
                Some(&shape_array(&[7])),
                MPSDataType::Int32,
                None,
            )
        }
    }

    fn random_tensor(
        graph: &MPSGraph,
        shape: &[usize],
        descriptor: &MPSGraphRandomOpDescriptor,
        placeholder: &MPSGraphTensor,
    ) -> Result<Retained<MPSGraphTensor>> {
        // SAFETY: shape, descriptor and placeholder are valid for this graph.
        let tensors = unsafe {
            graph.randomTensorWithShape_descriptor_stateTensor_name(
                &shape_array(shape),
                descriptor,
                placeholder,
                None,
            )
        };
        tensors
            .firstObject()
            .ok_or_else(|| Error::Graph("random op returned no tensor".into()))
    }

    fn state_bytes(seed: u64, draw_index: u64) -> Vec<u8> {
        state(seed, draw_index)
            .iter()
            .flat_map(|w| w.to_ne_bytes())
            .collect()
    }

    fn run_state_graph(
        key: &str,
        seed: u64,
        draw_index: u64,
        data_type: DataType,
        output: &mut [u8],
        build: impl FnOnce(&MPSGraph) -> Result<GraphIo>,
    ) -> Result<()> {
        require_macos_14()?;
        let context = Context::shared()?;
        autoreleasepool(|_| {
            let entry = GRAPHS.get_or_build(key, build)?;
            let graph = lock(&entry);
            let feed = tensor_data_from_bytes(
                context,
                DataType::I32,
                &[7],
                &state_bytes(seed, draw_index),
            )?;
            let results = graph.run(context, &[&feed])?;
            read_bytes(&results[0], data_type, output)
        })
    }

    pub(super) fn normal_bf16(
        seed: u64,
        draw_index: u64,
        shape: &[usize],
        count: usize,
    ) -> Result<Vec<u16>> {
        let mut bits = try_zeroed::<u16>(count)?;
        let key = format!("random.normal.bf16:{shape:?}");
        run_state_graph(
            &key,
            seed,
            draw_index,
            DataType::BF16,
            bytemuck_u16(&mut bits),
            |graph| {
                let placeholder = state_placeholder(graph);
                // SAFETY: plain descriptor construction and property setters.
                let descriptor = unsafe {
                    let d = MPSGraphRandomOpDescriptor::descriptorWithDistribution_dataType(
                        MPSGraphRandomDistribution::Normal,
                        MPSDataType::BFloat16,
                    )
                    .ok_or_else(|| Error::Graph("normal BF16 descriptor".into()))?;
                    d.setMean(0.0);
                    d.setStandardDeviation(1.0);
                    d
                };
                let random = random_tensor(graph, shape, &descriptor, &placeholder)?;
                Ok((vec![placeholder], vec![random]))
            },
        )?;
        Ok(bits)
    }

    pub(super) fn normal_from_state(
        state: &[u32; 7],
        shape: &[usize],
        count: usize,
        precision: Precision,
    ) -> Result<Vec<f32>> {
        let data_type = match precision {
            Precision::F32 => DataType::F32,
            Precision::Bf16 => {
                require_macos_14()?;
                DataType::BF16
            }
        };
        let context = Context::shared()?;
        let key = format!("random.normal.state:{data_type:?}:{shape:?}");
        autoreleasepool(|_| {
            let entry = GRAPHS.get_or_build(&key, |graph| {
                let placeholder = state_placeholder(graph);
                // SAFETY: plain descriptor construction and property setters.
                let descriptor = unsafe {
                    let d = MPSGraphRandomOpDescriptor::descriptorWithDistribution_dataType(
                        MPSGraphRandomDistribution::Normal,
                        data_type.mps(),
                    )
                    .ok_or_else(|| Error::Graph("normal descriptor".into()))?;
                    d.setMean(0.0);
                    d.setStandardDeviation(1.0);
                    d
                };
                let random = random_tensor(graph, shape, &descriptor, &placeholder)?;
                Ok((vec![placeholder], vec![random]))
            })?;
            let graph = lock(&entry);
            let words: Vec<u8> = state.iter().flat_map(|w| w.to_ne_bytes()).collect();
            let feed = tensor_data_from_nsdata(context, DataType::I32, &[7], &words)?;
            let results = graph.run(context, &[&feed])?;
            let mut values = try_zeroed::<f32>(count)?;
            match data_type {
                DataType::BF16 => {
                    let mut bits = try_zeroed::<u16>(count)?;
                    read_bytes(&results[0], DataType::BF16, bytemuck_u16(&mut bits))?;
                    crate::bf16::widen_into(&bits, &mut values);
                }
                _ => read_bytes(&results[0], DataType::F32, f32_bytes_mut(&mut values))?,
            }
            Ok(values)
        })
    }

    pub(super) fn permutation(seed: u64, draw_index: u64, count: usize) -> Result<Vec<u32>> {
        let mut indices = try_zeroed::<u32>(count)?;
        let key = format!("random.permutation:{count}");
        run_state_graph(
            &key,
            seed,
            draw_index,
            DataType::I32,
            bytemuck_u32(&mut indices),
            |graph| {
                let placeholder = state_placeholder(graph);
                // SAFETY: plain descriptor construction and property setters.
                let descriptor = unsafe {
                    let d = MPSGraphRandomOpDescriptor::descriptorWithDistribution_dataType(
                        MPSGraphRandomDistribution::Uniform,
                        MPSDataType::Int32,
                    )
                    .ok_or_else(|| Error::Graph("uniform Int32 descriptor".into()))?;
                    d.setMinInteger(i64::MIN as NSInteger);
                    d.setMaxInteger(i64::MAX as NSInteger);
                    d
                };
                let keys = random_tensor(graph, &[count], &descriptor, &placeholder)?;
                // SAFETY: axis 0 of a rank-1 tensor on the same graph.
                let sorted = unsafe { graph.argSortWithTensor_axis_name(&keys, 0, None) };
                Ok((vec![placeholder], vec![sorted]))
            },
        )?;
        if indices.iter().any(|&i| i as usize >= count) {
            return Err(Error::Graph(
                "argsort returned an out-of-range index".into(),
            ));
        }
        Ok(indices)
    }

    fn bytemuck_u16(values: &mut [u16]) -> &mut [u8] {
        // SAFETY: u8 has no alignment or validity requirements; the length
        // covers exactly the same memory.
        unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), values.len() * 2) }
    }

    fn bytemuck_u32(values: &mut [u32]) -> &mut [u8] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), values.len() * 4) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unsupported_shapes() {
        for shape in [
            &[][..],
            &[0][..],
            &[1, 1, 1, 1, 1][..],
            &[16_777_217][..],
            &[usize::MAX, 2][..],
        ] {
            assert!(matches!(
                normal_bf16(32, 0, shape),
                Err(Error::InvalidShape(_))
            ));
        }
        assert_eq!(permutation(32, 0, 0), Ok(Vec::new()));
        assert!(permutation(32, 0, MAX_ELEMENTS + 1).is_err());
    }

    #[test]
    fn state_layout() {
        let s = state(0x1234_5678_9abc_def0, 3);
        assert_eq!(s[0], 1);
        assert_eq!(&s[1..5], &philox(0x1234_5678_9abc_def0, 3));
        assert_eq!((s[5], s[6]), (0x9abc_def0, 0x1234_5678));
    }

    #[test]
    fn philox_known_answer() {
        // Random123 Philox4x32-10 known-answer vector: counter and key zero.
        assert_eq!(
            philox(0, 0),
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
        );
    }
}
