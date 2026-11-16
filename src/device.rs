use std::sync::OnceLock;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice};
use objc2_metal_performance_shaders_graph::MPSGraphDevice;

use crate::{Error, Result};

// MTLCreateSystemDefaultDevice lives in Metal but needs CoreGraphics loaded.
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {}
#[link(name = "Metal", kind = "framework")]
extern "C" {}
#[link(name = "MetalPerformanceShaders", kind = "framework")]
extern "C" {}

/// The process-wide system Metal device and one command queue on it.
pub struct Context {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    graph_device: Retained<MPSGraphDevice>,
}

// SAFETY: Apple documents MTLDevice and MTLCommandQueue as thread-safe, and
// MPSGraphDevice is an immutable wrapper around the device; the context only
// hands out shared references to them.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    /// The shared context, created on first use.
    pub fn shared() -> Result<&'static Context> {
        static CONTEXT: OnceLock<Option<Context>> = OnceLock::new();
        CONTEXT
            .get_or_init(|| {
                let device = MTLCreateSystemDefaultDevice()?;
                let queue = device.newCommandQueue()?;
                // SAFETY: wraps a live Metal device.
                let graph_device = unsafe { MPSGraphDevice::deviceWithMTLDevice(&device) };
                Some(Context {
                    device,
                    queue,
                    graph_device,
                })
            })
            .as_ref()
            .ok_or(Error::DeviceUnavailable)
    }

    pub fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.device
    }

    pub fn queue(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.queue
    }

    /// `[MPSGraphDevice deviceWithMTLDevice:]` for [`Context::device`], used by
    /// the `initWithDevice:data:shape:dataType:` feed path.
    pub fn graph_device(&self) -> &MPSGraphDevice {
        &self.graph_device
    }
}
