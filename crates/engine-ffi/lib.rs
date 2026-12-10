//! Raw FFI contract between the deerpunk host and gamelib DLLs.
//!
//! No engine logic, no Flecs, no serde — only `repr(C)` layouts and function pointers.

mod component;
mod gamelib_ui;
mod heap;
mod init;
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
