use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::AnyThread;
use objc2_foundation::{NSArray, NSNumber};
use objc2_metal_performance_shaders::{MPSDataType, MPSNDArray, MPSNDArrayDescriptor};
pub use objc2_metal_performance_shaders_graph::MPSGraphTensorData as TensorData;

use crate::{Context, DataType, Error, Result};

impl DataType {
    pub(crate) fn mps(self) -> MPSDataType {
        match self {
            DataType::F32 => MPSDataType::Float32,
            DataType::BF16 => MPSDataType::BFloat16,
            DataType::I32 => MPSDataType::Int32,
        }
    }
}

/// An `MPSShape` (`NSArray<NSNumber>`) for a host shape.
pub fn shape_array(shape: &[usize]) -> Retained<NSArray<NSNumber>> {
    let numbers: Vec<Retained<NSNumber>> = shape.iter().map(|&d| NSNumber::new_usize(d)).collect();
    NSArray::from_retained_slice(&numbers)
}

fn byte_len(data_type: DataType, shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(data_type.size(), |n, &d| n.checked_mul(d))
        .ok_or_else(|| Error::InvalidShape(format!("{shape:?} overflows")))
}

/// Copy contiguous host bytes into a new `MPSNDArray` on the context's device
/// and wrap it as tensor data (`initWithMPSNDArray:`).
///
/// This is the feed path PyTorch-faithful random ops use: an `MPSNDArray`
/// written with `writeBytes:strideBytes:nil`.
pub fn tensor_data_from_bytes(
    context: &Context,
    data_type: DataType,
    shape: &[usize],
    bytes: &[u8],
) -> Result<Retained<TensorData>> {
    let expected = byte_len(data_type, shape)?;
    if bytes.len() != expected || bytes.is_empty() {
        return Err(Error::InvalidShape(format!(
            "{} bytes for {shape:?} {data_type:?}",
            bytes.len()
        )));
    }
    let shape = shape_array(shape);
    // SAFETY: the descriptor and array are created for a valid shape and data
    // type; writeBytes reads exactly `expected` contiguous bytes from `bytes`.
    unsafe {
        let descriptor =
            MPSNDArrayDescriptor::descriptorWithDataType_shape(data_type.mps(), &shape);
        let array = MPSNDArray::initWithDevice_descriptor(
            MPSNDArray::alloc(),
            context.device(),
            &descriptor,
        );
        array.writeBytes_strideBytes(
            NonNull::new_unchecked(bytes.as_ptr().cast_mut().cast()),
            std::ptr::null_mut(),
        );
        Ok(TensorData::initWithMPSNDArray(TensorData::alloc(), &array))
    }
}

/// Copy tensor data back to contiguous host bytes (`mpsndarray` then
/// `readBytes:strideBytes:nil`). `output` must be exactly the tensor's size.
pub fn read_bytes(data: &TensorData, data_type: DataType, output: &mut [u8]) -> Result<()> {
    // SAFETY: shape and dataType are plain getters on a live object.
    let (shape, actual_type) = unsafe { (data.shape(), data.dataType()) };
    if actual_type != data_type.mps() {
        return Err(Error::Graph(format!(
            "result type {:?} is not {data_type:?}",
            actual_type.0
        )));
    }
    let dims: Vec<usize> = shape.iter().map(|n| n.as_usize()).collect();
    let expected = byte_len(data_type, &dims)?;
    if output.len() != expected || output.is_empty() {
        return Err(Error::InvalidShape(format!(
            "{} byte buffer for {dims:?} {data_type:?}",
            output.len()
        )));
    }
    // SAFETY: output holds exactly the array's contiguous size.
    unsafe {
        data.mpsndarray().readBytes_strideBytes(
            NonNull::new_unchecked(output.as_mut_ptr().cast()),
            std::ptr::null_mut(),
        );
    }
    Ok(())
}
