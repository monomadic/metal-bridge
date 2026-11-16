use std::sync::OnceLock;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice};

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
}

// SAFETY: Apple documents MTLDevice and MTLCommandQueue as thread-safe; the
// context only hands out shared references to them.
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
                Some(Context { device, queue })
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
}
