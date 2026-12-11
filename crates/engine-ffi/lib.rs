//! Raw FFI contract between the deerpunk host and gamelib DLLs.
//!
//! No engine logic, no Flecs, no serde — only `repr(C)` layouts and function pointers.

mod component;
mod gamelib_ui;
mod heap;
mod init;
pub mod lightgrid;
mod nuklear_host;

pub mod audio_provider;

pub use audio_provider::{
    AudioProvider, AudioProviderAttached, AudioProviderInit, AudioProviderListener,
    AudioProviderParam,
};
pub use component::{
    no_inspect_dump, no_prefab_apply, ComponentInspectDumpFn, ComponentRegisterDesc,
    PrefabComponentApplyFn,
};
pub use gamelib_ui::{
    GamelibUiBuildArgs, GamelibUiBuildFn, GamelibUiRenderArgs, GamelibUiRenderFn,
    GAMELIB_SURFACE_BGRA8, GAMELIB_SURFACE_BGRA8_SRGB, GAMELIB_SURFACE_RGBA8,
    GAMELIB_SURFACE_RGBA8_SRGB, GAMELIB_UI_API_VERSION,
};
pub use heap::{
    read_gamelib_heap_stats, GamelibHeapStats, GamelibHeapStatsFn, GAMELIB_HEAP_STATS_VERSION,
};
pub use init::{ClientInitData, GamelibInitData, ResolverFn, ServerInitData, GAMELIB_API_VERSION};
pub use nuklear_host::NuklearDrawHost;

pub type EntityId = u64;
pub type ComponentId = u64;

/// Ray hook a gamelib registers for `collide_world` particle affectors
/// (`v1:particles:set_world_collider`). `origin`/`dir` are `[f32; 3]` (dir
/// unit length). On a hit the implementor writes `point[3] + normal[3] + dist`
/// (7 floats) to `hit_out` and returns non-zero; zero means no hit.
/// `user_data` passes through verbatim and must stay alive for the session.
pub type ParticleRaycastFn = extern "C-unwind" fn(
    origin: *const f32,
    dir: *const f32,
    max_dist: f32,
    hit_out: *mut f32,
    user_data: *mut std::ffi::c_void,
) -> i32;
