use std::{
    collections::HashMap,
    sync::{Mutex, PoisonError},
};

use cubecl::{
    Device,
    device::{DeviceUnavailable, WgpuDeviceKind},
    prelude::Client,
};
use obor_core::Result;

use crate::error;

/// Selects a GPU and the way to reach it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuDevice {
    /// The first GPU that wgpu finds. Discrete GPUs come before integrated
    /// ones. Needs the `wgpu` feature.
    Wgpu,
    /// The NVIDIA GPU with this index. Needs the `cuda` feature.
    Cuda(usize),
}

impl Default for GpuDevice {
    /// [`GpuDevice::Wgpu`], unless only the `cuda` feature is enabled.
    fn default() -> Self {
        if cfg!(all(feature = "cuda", not(feature = "wgpu"))) {
            Self::Cuda(0)
        } else {
            Self::Wgpu
        }
    }
}

impl GpuDevice {
    /// Connects to the device. The connection is made once and then reused.
    pub(crate) fn client(&self) -> Result<Client> {
        static CLIENTS: Mutex<Option<HashMap<GpuDevice, Client>>> = Mutex::new(None);
        // A panic elsewhere cannot leave the map half changed.
        let mut clients = CLIENTS.lock().unwrap_or_else(PoisonError::into_inner);
        let clients = clients.get_or_insert_default();
        if let Some(client) = clients.get(self) {
            return Ok(client.clone());
        }
        let client = self
            .find()
            .map_err(|e| error(format!("{self:?} is not available: {e}")))?
            .client();
        clients.insert(*self, client.clone());
        Ok(client)
    }

    fn find(self) -> std::result::Result<Device, DeviceUnavailable> {
        match self {
            // The default device of wgpu may be a software renderer on the
            // CPU, so ask for each kind of real GPU instead.
            Self::Wgpu => Device::wgpu(WgpuDeviceKind::DiscreteGpu(0))
                .or_else(|_| Device::wgpu(WgpuDeviceKind::IntegratedGpu(0)))
                .or_else(|_| Device::wgpu(WgpuDeviceKind::VirtualGpu(0))),
            Self::Cuda(index) => Device::cuda(index),
        }
    }
}
