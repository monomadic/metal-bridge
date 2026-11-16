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
        if feeds.len() != self.inputs.len() {
            return Err(Error::Graph(format!(
                "{} feeds for {} placeholders",
                feeds.len(),
                self.inputs.len()
            )));
        }
        let keys: Vec<&MPSGraphTensor> = self.inputs.iter().map(|t| &**t).collect();
        let feed_dictionary = NSDictionary::from_slices(&keys, feeds);
        let targets = NSArray::from_retained_slice(&self.outputs);
        // SAFETY: placeholders and targets belong to this graph and every feed
        // was created for the placeholder it is paired with.
        let results = unsafe {
            self.graph
                .runWithMTLCommandQueue_feeds_targetTensors_targetOperations(
                    context.queue(),
                    &feed_dictionary,
                    &targets,
                    None,
                )
        };
        self.outputs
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
