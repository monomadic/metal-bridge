use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::AnyThread;
use objc2_foundation::{NSArray, NSData, NSNumber};
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};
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

/// Allocate a shared `MTLBuffer` of the tensor's size, let `fill` write its
/// contiguous bytes, and wrap it with `initWithMTLBuffer:shape:dataType:`.
///
/// The graph reads the buffer in place. This is the feed path of bridges that
/// narrow host F32 straight into device-visible memory.
pub fn tensor_data_from_buffer(
    context: &Context,
    data_type: DataType,
    shape: &[usize],
    fill: impl FnOnce(&mut [u8]),
) -> Result<Retained<TensorData>> {
    let length = byte_len(data_type, shape)?;
    if length == 0 {
        return Err(Error::InvalidShape(format!("empty {shape:?}")));
    }
    let buffer = context
        .device()
        .newBufferWithLength_options(length, MTLResourceOptions::StorageModeShared)
        .ok_or_else(|| Error::Allocation(format!("{length}-byte Metal buffer")))?;
    // SAFETY: a shared buffer's contents are CPU-visible and exactly `length`
    // bytes long; nothing else references the new buffer yet.
    let bytes =
        unsafe { std::slice::from_raw_parts_mut(buffer.contents().as_ptr().cast(), length) };
    fill(bytes);
    // SAFETY: buffer, shape and data type describe the same contiguous tensor.
    Ok(unsafe {
        TensorData::initWithMTLBuffer_shape_dataType(
            TensorData::alloc(),
            &buffer,
            &shape_array(shape),
            data_type.mps(),
        )
    })
}

/// Copy host bytes into an `NSData` and wrap it with
/// `initWithDevice:data:shape:dataType:` on the context's graph device.
pub fn tensor_data_from_nsdata(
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
    let data = NSData::with_bytes(bytes);
    // SAFETY: the data holds exactly the tensor's contiguous bytes.
    Ok(unsafe {
        TensorData::initWithDevice_data_shape_dataType(
            TensorData::alloc(),
            context.graph_device(),
            &data,
            &shape_array(shape),
            data_type.mps(),
        )
    })
}

/// View F32 values as bytes.
pub(crate) fn f32_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: u8 has no alignment or validity requirements; same memory.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

/// View F32 values as mutable bytes.
pub(crate) fn f32_bytes_mut(values: &mut [f32]) -> &mut [u8] {
    // SAFETY: any byte pattern is a valid f32; same memory.
    unsafe {
        std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), std::mem::size_of_val(values))
    }
}

/// View BF16 bits as bytes.
pub(crate) fn u16_bytes(values: &[u16]) -> &[u8] {
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

/// View BF16 bits as mutable bytes.
pub(crate) fn u16_bytes_mut(values: &mut [u16]) -> &mut [u8] {
    // SAFETY: any byte pattern is a valid u16; same memory.
    unsafe {
        std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), std::mem::size_of_val(values))
    }
}

/// A zeroed vector, reporting allocation failure instead of aborting.
pub(crate) fn try_zeroed<T: Clone + Default>(count: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|e| Error::Allocation(e.to_string()))?;
    values.resize(count, T::default());
    Ok(values)
}
