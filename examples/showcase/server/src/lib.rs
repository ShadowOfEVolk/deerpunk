//! deerpunk showcase server — an honest empty map.
//!
//! The host drives the whole listen-server flow (see `engine-host`):
//! `start_listen_map` → this gamelib's `server_start_map` (sim thread) →
//! `server_activated` → host connects the local client → `finish_client_join`
//! → `server_player_connected` → join init bundle (prefab defs + snapshot +
//! `SVC::InitDone`) → client play phase. The gamelib only has to flip the
//! server on and spawn nothing.

use std::cell::Cell;

use deerpunk_engine_sdk::{install_engine, install_gamelib_logger, EngineApi};

thread_local! {
    static SERVER_API: Cell<Option<&'static EngineApi>> = const { Cell::new(None) };
    /// True between `server_start_map` and shutdown: the (empty) world is live.
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
}

/// Empty map start: drop everything, then flip the server on. The enable →
/// `server_activated` order mirrors the ohmyblock server (`gamelib_start_map`):
/// activation is what makes the host connect the local client in-process.
fn start_empty_map(api: &EngineApi) {
    api.net.set_server_enabled(false);
    api.world.clear();
    ACTIVE.set(true);
    api.net.set_server_enabled(true);
    api.net.server_activated();
    log::info!("[showcase-sv] empty map live (no terrain, nothing spawned)");
}

#[no_mangle]
pub extern "C" fn server_init(data: deerpunk_engine_ffi::ServerInitData) {
    let api = install_engine(data.ctx, data.resolver);
    let _ = install_gamelib_logger(api);
    SERVER_API.with(|c| c.set(Some(api)));
    log::info!("[showcase-sv] init OK");
}

/// Called on the server simulation thread (`StartMap` from the main thread).
/// Any world name is accepted — the showcase map is always empty.
#[no_mangle]
pub extern "C" fn server_start_map(world_ptr: *const u8, world_len: usize, _seed: i64) {
    let world = if world_ptr.is_null() || world_len == 0 {
        String::new()
    } else {
        unsafe {
            String::from_utf8_lossy(std::slice::from_raw_parts(world_ptr, world_len)).into_owned()
        }
    };
    log::info!("[showcase-sv] server_start_map '{world}'");
    match SERVER_API.with(|c| c.get()) {
        Some(api) => start_empty_map(api),
        None => log::info!("[showcase-sv] server_start_map: no engine api"),
    }
}

/// Engine join-init phases (0 = after prefab defs, 1 = after snapshot).
/// The engine itself sends the join bundle and `SVC::InitDone`; an empty map
/// has no extra game state to hand the client, so this stays empty.
#[no_mangle]
pub extern "C" fn server_join_init(_slot: u32, _phase: u32) {}

/// No pawn: the showcase client flies a free camera, so nothing to spawn.
#[no_mangle]
pub extern "C" fn server_player_connected(_slot: u32) {}

#[no_mangle]
pub extern "C" fn server_player_disconnected(_slot: u32) {}

#[no_mangle]
pub extern "C" fn server_frame(_delta_time: f32) {}

#[no_mangle]
pub extern "C" fn server_shutdown() {
    if let Some(api) = SERVER_API.with(|c| c.get()) {
        ACTIVE.set(false);
        api.net.set_server_enabled(false);
        api.world.clear();
    }
    log::info!("[showcase-sv] shutdown");
}
