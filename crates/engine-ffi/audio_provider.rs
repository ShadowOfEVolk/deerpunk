//! Gamelib audio provider (`v1:audio:set_provider`) — the C ABI twin of the
//! engine's [`AudioBackend`](deerpunk_engine_client::AudioBackend) trait. Once
//! registered, every sound event the engine would hand to its default backend
//! goes to these callbacks instead.

use std::ffi::c_void;

/// Listener pose in world units (same frame as `TransformComponent`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AudioProviderListener {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
}

/// A looping sound the provider owns: `key` was given to `start_attached`,
/// `origin` is where the engine wants it now.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AudioProviderAttached {
    pub key: u64,
    pub origin: [f32; 3],
}

/// Named event parameter, e.g. `("surface", 1.0)`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AudioProviderParam {
    pub name: *const u8,
    pub name_len: usize,
    pub value: f32,
}

/// What the provider is initialised against.
#[repr(C)]
pub struct AudioProviderInit {
    /// Absolute gamedir path, UTF-8.
    pub gamedir: *const u8,
    pub gamedir_len: usize,
    /// Sample rate `mix` is pulled at (Hz).
    pub sample_rate: u32,
    /// Always 2: `mix` receives interleaved stereo.
    pub channels: u32,
}

/// 1 = ready.
pub type AudioProviderInitFn = extern "C" fn(*mut c_void, *const AudioProviderInit) -> u8;

/// Per-tick pose and loop refresh (client tick thread).
pub type AudioProviderUpdateFn = extern "C" fn(
    ctx: *mut c_void,
    listener: *const AudioProviderListener,
    attached: *const AudioProviderAttached,
    attached_len: usize,
    volume: f32,
);

pub type AudioProviderPlay2dFn = extern "C" fn(
    ctx: *mut c_void,
    event: *const u8,
    event_len: usize,
    volume: f32,
    params: *const AudioProviderParam,
    params_len: usize,
    instance_id: u32,
);

pub type AudioProviderPlay3dFn = extern "C" fn(
    ctx: *mut c_void,
    event: *const u8,
    event_len: usize,
    origin: *const f32, // [x, y, z]
    volume: f32,
    params: *const AudioProviderParam,
    params_len: usize,
);

pub type AudioProviderStartAttachedFn = extern "C" fn(
    ctx: *mut c_void,
    key: u64,
    event: *const u8,
    event_len: usize,
    origin: *const f32,
    volume: f32,
);

pub type AudioProviderKeyFn = extern "C" fn(*mut c_void, key: u64);

pub type AudioProviderInstanceIdFn = extern "C" fn(*mut c_void, instance_id: u32);

/// `mesh` points at a `deerpunk_engine_common::resource::mesh::Mesh`.
pub type AudioProviderWorldSceneFn = extern "C" fn(*mut c_void, mesh: *const c_void) -> u8;

/// Audio thread: add `frames` interleaved-stereo frames (L, R pairs) into `out`.
pub type AudioProviderMixFn = extern "C" fn(*mut c_void, out: *mut f32, frames: u32);

/// Writes up to `cap` bytes of a JSON array of
/// `{"path","bank","is_3d","oneshot","params":[..]}` objects, returns the full length.
pub type AudioProviderListEventsFn = extern "C" fn(*mut c_void, buf: *mut u8, cap: usize) -> usize;

pub type AudioProviderShutdownFn = extern "C" fn(*mut c_void);

/// The provider vtable a gamelib DLL registers through `v1:audio:set_provider`.
///
/// Thread contract: `init`, `update`, `play_*`, `stop_*`, `set_world_scene`,
/// `list_events` and `shutdown` run on the client tick (main) thread; `mix`
/// runs on the engine audio (SDL) thread, only after `init` returned 1 and
/// until `shutdown` (the engine detaches the mixer before calling `shutdown`).
/// Event strings are UTF-8 `(ptr, len)` and only valid during the call.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AudioProvider {
    pub ctx: *mut c_void,
    pub init: AudioProviderInitFn,
    pub update: AudioProviderUpdateFn,
    pub play_2d: AudioProviderPlay2dFn,
    pub play_3d: AudioProviderPlay3dFn,
    pub start_attached: AudioProviderStartAttachedFn,
    pub stop_attached: AudioProviderKeyFn,
    pub stop_instance: AudioProviderInstanceIdFn,
    pub set_world_scene: Option<AudioProviderWorldSceneFn>,
    pub mix: Option<AudioProviderMixFn>,
    pub list_events: Option<AudioProviderListEventsFn>,
    pub shutdown: AudioProviderShutdownFn,
}
