//! A compiled graph that encodes into a caller's command buffer.
//!
//! [`CachedGraph`](crate::CachedGraph) and `resident` run a graph to
//! completion on the context's queue. A port that mixes MPSGraph with its own
//! compute kernels wants the graph as one step of its own command buffer,
//! reading and writing buffers it already owns. [`Executable`] is that path:
//! `compileWithDevice:feeds:targetTensors:targetOperations:
//! compilationDescriptor:` for any number of targets, then
//! `encodeToCommandBuffer:inputsArray:resultsArray:executionDescriptor:` with
//! `initWithMTLBuffer:shape:dataType:` tensor data over the caller's buffers.
//! Feeds are passed in the order they were given at compilation; the
//! executable's own `feedTensors` order is resolved once here.
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::AnyThread;
use objc2_foundation::{NSArray, NSDictionary};
use objc2_metal::MTLBuffer;
use objc2_metal_performance_shaders::MPSCommandBuffer;
use objc2_metal_performance_shaders_graph::{
    MPSGraph, MPSGraphExecutable, MPSGraphShapedType, MPSGraphTensor, MPSGraphTensorData,
};

use crate::{shape_array, Context, DataType, Error, Result};

/// One buffer bound to a feed or a target, with the tensor's shape.
pub struct Binding<'a> {
    pub buffer: &'a ProtocolObject<dyn MTLBuffer>,
    pub shape: &'a [usize],
    pub data_type: DataType,
}

impl<'a> Binding<'a> {
    /// A float32 tensor of `shape` stored contiguously in `buffer`.
    pub fn f32(buffer: &'a ProtocolObject<dyn MTLBuffer>, shape: &'a [usize]) -> Self {
        Self {
            buffer,
            shape,
            data_type: DataType::F32,
        }
    }
}

/// A graph compiled for fixed feed shapes and an ordered list of targets.
pub struct Executable {
    executable: Retained<MPSGraphExecutable>,
    /// For each of the executable's feed tensors, the index of the feed as
    /// given to [`Executable::compile`].
    order: Vec<usize>,
    targets: usize,
    _graph: Retained<MPSGraph>,
}

impl Executable {
    /// Compile `graph` for `feeds` (placeholders with their static shapes and
    /// `data_type`) and `targets`, in that order, on the context's device.
    pub fn compile(
        context: &Context,
        graph: Retained<MPSGraph>,
        feeds: &[Retained<MPSGraphTensor>],
        data_type: DataType,
        targets: &[Retained<MPSGraphTensor>],
    ) -> Result<Self> {
        if targets.is_empty() {
            return Err(Error::Graph("an executable needs a target".into()));
        }
        let types: Vec<Retained<MPSGraphShapedType>> = feeds
            .iter()
            .map(|t| {
                // SAFETY: a shaped type for a placeholder's static shape.
                unsafe {
                    MPSGraphShapedType::initWithShape_dataType(
                        MPSGraphShapedType::alloc(),
                        t.shape().as_deref(),
                        data_type.mps(),
                    )
                }
            })
            .collect();
        let keys: Vec<&MPSGraphTensor> = feeds.iter().map(|t| &**t).collect();
        let values: Vec<&MPSGraphShapedType> = types.iter().map(|t| &**t).collect();
        // SAFETY: placeholders and targets belong to `graph` and every
        // placeholder has a shaped type.
        let executable = unsafe {
            graph.compileWithDevice_feeds_targetTensors_targetOperations_compilationDescriptor(
                Some(context.graph_device()),
                &NSDictionary::from_slices(&keys, &values),
                &NSArray::from_retained_slice(targets),
                None,
                None,
            )
        };
        // SAFETY: plain getters on a compiled executable.
        let (fed, produced) = unsafe { (executable.feedTensors(), executable.targetTensors()) };
        let order = fed
            .ok_or_else(|| Error::Graph("executable has no feed tensors".into()))?
            .iter()
            .map(|t| {
                feeds
                    .iter()
                    .position(|f| std::ptr::eq(&**f, &*t))
                    .ok_or_else(|| Error::Graph("unknown feed tensor".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let produced = produced.ok_or_else(|| Error::Graph("executable has no targets".into()))?;
        if produced.len() != targets.len()
            || produced
                .iter()
                .zip(targets)
                .any(|(t, want)| !std::ptr::eq(&*t, &**want))
        {
            return Err(Error::Graph("executable reordered its targets".into()));
        }
        Ok(Self {
            executable,
            order,
            targets: targets.len(),
            _graph: graph,
        })
    }

    /// Encode one run into `command_buffer`: `inputs` in the order of the
    /// feeds given to [`Executable::compile`], `outputs` in target order. The
    /// graph reads and writes the buffers in place; nothing is committed.
    pub fn encode(
        &self,
        command_buffer: &MPSCommandBuffer,
        inputs: &[Binding<'_>],
        outputs: &[Binding<'_>],
    ) -> Result<()> {
        if inputs.len() != self.order.len() || outputs.len() != self.targets {
            return Err(Error::Graph(format!(
                "{} inputs and {} outputs for {} feeds and {} targets",
                inputs.len(),
                outputs.len(),
                self.order.len(),
                self.targets
            )));
        }
        let data = |b: &Binding<'_>| -> Result<Retained<MPSGraphTensorData>> {
            let need = b
                .shape
                .iter()
                .try_fold(b.data_type.size(), |n, &d| n.checked_mul(d))
                .ok_or_else(|| Error::InvalidShape(format!("{:?} overflows", b.shape)))?;
            if b.buffer.length() < need {
                return Err(Error::InvalidShape(format!(
                    "{:?} needs {need} bytes, buffer has {}",
                    b.shape,
                    b.buffer.length()
                )));
            }
            // SAFETY: the buffer holds at least the tensor's bytes, checked
            // above; shape and data type describe its contiguous contents.
            Ok(unsafe {
                MPSGraphTensorData::initWithMTLBuffer_shape_dataType(
                    MPSGraphTensorData::alloc(),
                    b.buffer,
                    &shape_array(b.shape),
                    b.data_type.mps(),
                )
            })
        };
        let feeds = self
            .order
            .iter()
            .map(|&i| data(&inputs[i]))
            .collect::<Result<Vec<_>>>()?;
        let results = outputs.iter().map(data).collect::<Result<Vec<_>>>()?;
        // SAFETY: inputs follow the executable's feed order and results its
        // target order, each with the shape it was compiled for.
        unsafe {
            self.executable
                .encodeToCommandBuffer_inputsArray_resultsArray_executionDescriptor(
                    command_buffer,
                    &NSArray::from_retained_slice(&feeds),
                    Some(&NSArray::from_retained_slice(&results)),
                    None,
                );
        }
        Ok(())
    }
}
