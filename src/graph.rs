use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use objc2::rc::Retained;
use objc2_foundation::{NSArray, NSDictionary};
use objc2_metal_performance_shaders_graph::{MPSGraph, MPSGraphTensor, MPSGraphTensorData};

use crate::{Context, Error, Result};

/// A built graph with its ordered input placeholders and output tensors.
pub struct CachedGraph {
    pub graph: Retained<MPSGraph>,
    pub inputs: Vec<Retained<MPSGraphTensor>>,
    pub outputs: Vec<Retained<MPSGraphTensor>>,
}

// SAFETY: a CachedGraph is only reachable through a Mutex in GraphCache, so
// at most one thread touches the graph and its tensors at a time. MPSGraph
// objects are not tied to the thread that created them.
unsafe impl Send for CachedGraph {}

impl CachedGraph {
    /// Run the graph synchronously on the context's command queue with
    /// `runWithMTLCommandQueue:feeds:targetTensors:targetOperations:`.
    ///
    /// `feeds` pairs with [`CachedGraph::inputs`] in order. Returns one tensor
    /// data per entry in [`CachedGraph::outputs`].
    pub fn run(
        &self,
        context: &Context,
        feeds: &[&MPSGraphTensorData],
    ) -> Result<Vec<Retained<MPSGraphTensorData>>> {
        let all: Vec<usize> = (0..self.outputs.len()).collect();
        self.run_targets(context, feeds, &all)
    }

    /// Build a graph that is not cached, for operations whose source bridges
    /// built a fresh graph per call.
    pub fn build(build: impl FnOnce(&MPSGraph) -> Result<GraphIo>) -> Result<Self> {
        // SAFETY: MPSGraph's designated initializer takes no arguments.
        let graph = unsafe { MPSGraph::new() };
        let (inputs, outputs) = build(&graph)?;
        Ok(Self {
            graph,
            inputs,
            outputs,
        })
    }

    /// Like [`CachedGraph::run`], but targets only the listed outputs, in that
    /// order. MPSGraph compiles one executable per target set, so running a
    /// subset is a different execution from running every output.
    pub fn run_targets(
        &self,
        context: &Context,
        feeds: &[&MPSGraphTensorData],
        targets: &[usize],
    ) -> Result<Vec<Retained<MPSGraphTensorData>>> {
        self.run_targets_with(context, feeds, targets, false)
    }

    /// [`Self::run_targets`]; `core_only` compiles at
    /// `MPSGraphOptimizationLevel0` (core optimisations, no placement pass),
    /// so nothing is sent to the Neural Engine. At the default level MPSGraph
    /// may place float16 work there, and the 1080p Astra UNet with float16
    /// weights failed to compile for it and returned non-finite values.
    pub fn run_targets_with(
        &self,
        context: &Context,
        feeds: &[&MPSGraphTensorData],
        targets: &[usize],
        core_only: bool,
    ) -> Result<Vec<Retained<MPSGraphTensorData>>> {
        if targets.is_empty() || targets.iter().any(|&t| t >= self.outputs.len()) {
            return Err(Error::Graph(format!("invalid targets {targets:?}")));
        }
        let selected: Vec<Retained<MPSGraphTensor>> =
            targets.iter().map(|&t| self.outputs[t].clone()).collect();
        if feeds.len() != self.inputs.len() {
            return Err(Error::Graph(format!(
                "{} feeds for {} placeholders",
                feeds.len(),
                self.inputs.len()
            )));
        }
        let _span = crate::profile::span("bridge.run");
        let keys: Vec<&MPSGraphTensor> = self.inputs.iter().map(|t| &**t).collect();
        let feed_dictionary = NSDictionary::from_slices(&keys, feeds);
        let target_array = NSArray::from_retained_slice(&selected);
        let results = if core_only {
            use objc2_metal_performance_shaders_graph::{
                MPSGraphCompilationDescriptor, MPSGraphExecutionDescriptor, MPSGraphOptimization,
            };
            // SAFETY: placeholders and targets belong to this graph and every
            // feed was created for the placeholder it is paired with; the
            // descriptors are fresh objects, and the run waits for completion
            // like the synchronous call.
            unsafe {
                let compile = MPSGraphCompilationDescriptor::new();
                compile.setOptimizationLevel(MPSGraphOptimization::Level0);
                let exec = MPSGraphExecutionDescriptor::new();
                exec.setWaitUntilCompleted(true);
                exec.setCompilationDescriptor(Some(&compile));
                self.graph
                    .runAsyncWithMTLCommandQueue_feeds_targetTensors_targetOperations_executionDescriptor(
                        context.queue(),
                        &feed_dictionary,
                        &target_array,
                        None,
                        Some(&exec),
                    )
            }
        } else {
            // SAFETY: placeholders and targets belong to this graph and every
            // feed was created for the placeholder it is paired with.
            unsafe {
                self.graph
                    .runWithMTLCommandQueue_feeds_targetTensors_targetOperations(
                        context.queue(),
                        &feed_dictionary,
                        &target_array,
                        None,
                    )
            }
        };
        selected
            .iter()
            .map(|tensor| {
                results
                    .objectForKey(tensor)
                    .ok_or_else(|| Error::Graph("missing target tensor".into()))
            })
            .collect()
    }
}

type Entry = Arc<Mutex<CachedGraph>>;

/// Compiled graphs keyed by an operation and shape string.
///
/// Building an MPSGraph is costly; running a cached one is not. The cache
/// holds at most `capacity` graphs and empties itself when full, which keeps
/// memory bounded without per-entry bookkeeping.
pub struct GraphCache {
    capacity: usize,
    entries: Mutex<HashMap<String, Entry>>,
}

impl GraphCache {
    /// A cache for use in a `static LazyLock`.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: Mutex::new(HashMap::new()),
        }
    }

    /// Return the graph for `key`, building it with `build` on first use.
    ///
    /// `build` receives a fresh graph and returns its (inputs, outputs).
    pub fn get_or_build(
        &self,
        key: &str,
        build: impl FnOnce(&MPSGraph) -> Result<GraphIo>,
    ) -> Result<Entry> {
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(entry) = entries.get(key) {
            return Ok(Arc::clone(entry));
        }
        // SAFETY: MPSGraph's designated initializer takes no arguments.
        let graph = unsafe { MPSGraph::new() };
        let (inputs, outputs) = build(&graph)?;
        if entries.len() >= self.capacity {
            entries.clear();
        }
        let entry = Arc::new(Mutex::new(CachedGraph {
            graph,
            inputs,
            outputs,
        }));
        entries.insert(key.to_owned(), Arc::clone(&entry));
        Ok(entry)
    }
}

/// Inputs and outputs returned by a graph builder.
pub type GraphIo = (Vec<Retained<MPSGraphTensor>>, Vec<Retained<MPSGraphTensor>>);

/// Lock a cached graph for one run, ignoring poisoning (graphs hold no
/// Rust-side invariants a panic could break).
pub(crate) fn lock(entry: &Mutex<CachedGraph>) -> MutexGuard<'_, CachedGraph> {
    entry.lock().unwrap_or_else(PoisonError::into_inner)
}
