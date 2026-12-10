pub use deerpunk_engine_ffi::{
    GamelibHeapStats, GamelibHeapStatsFn, ResolverFn, ServerInitData, GAMELIB_API_VERSION,
};
// Re-exported from `lib.rs` for gamelib loaders.

type ServerInitFn = unsafe extern "C" fn(ServerInitData);
type ServerFrameFn = unsafe extern "C" fn(f32);
type ServerShutdownFn = unsafe extern "C" fn();
type ServerPlayerConnectedFn = unsafe extern "C" fn(u32);
type ServerPlayerDisconnectedFn = unsafe extern "C" fn(u32);
type ServerJoinInitFn = unsafe extern "C" fn(u32, u32);
/// Main thread → server thread: load a listen-server world (`seed` = -1 for default).
type ServerStartMapFn = unsafe extern "C" fn(*const u8, usize, i64);

pub struct ServerDll {
    _lib: libloading::Library,
    init_fn: ServerInitFn,
    frame_fn: ServerFrameFn,
    shutdown_fn: ServerShutdownFn,
    player_connected_fn: Option<ServerPlayerConnectedFn>,
    player_disconnected_fn: Option<ServerPlayerDisconnectedFn>,
    join_init_fn: Option<ServerJoinInitFn>,
    start_map_fn: Option<ServerStartMapFn>,
    /// `deerpunk_gamelib_heap_stats`: the DLL's own heap counters (the engine
    /// allocator cannot see them). Absent in DLLs that predate the export.
    heap_stats_fn: Option<GamelibHeapStatsFn>,
}

impl ServerDll {
    pub fn load(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let lib = unsafe { libloading::Library::new(path) }?;

        // The DLL shares #[repr(C)] engine types with the host by raw memory;
        // a stale build silently corrupts the host heap instead of failing to
        // load. Refuse a mismatched fingerprint before any init runs.
        type AbiFn = unsafe extern "C" fn() -> u64;
        match unsafe { lib.get::<AbiFn>(b"deerpunk_gamelib_abi_fingerprint") } {
            Ok(abi) => {
                let dll_fingerprint = unsafe { abi() };
                if let Err(err) =
                    deerpunk_engine_api::version::check_gamelib_abi("server", dll_fingerprint)
                {
                    log::error!("[server] {err}");
                    return Err(err.into());
                }
            }
            Err(_) => {
                log::warn!(
                    "[server] DLL '{path}' has no deerpunk_gamelib_abi_fingerprint export \
                     (pre-fingerprint build); rebuild the gamelib to enable the ABI check"
                );
            }
        }

        let init_fn = unsafe { *lib.get::<ServerInitFn>(b"server_init")? };
        let frame_fn = unsafe { *lib.get::<ServerFrameFn>(b"server_frame")? };
        let shutdown_fn = unsafe { *lib.get::<ServerShutdownFn>(b"server_shutdown")? };
        let player_connected_fn = unsafe {
            lib.get::<ServerPlayerConnectedFn>(b"server_player_connected")
                .ok()
                .map(|s| *s)
        };
        let player_disconnected_fn = unsafe {
            lib.get::<ServerPlayerDisconnectedFn>(b"server_player_disconnected")
                .ok()
                .map(|s| *s)
        };
        let join_init_fn = unsafe {
            lib.get::<ServerJoinInitFn>(b"server_join_init")
                .ok()
                .map(|s| *s)
        };
        let start_map_fn = unsafe {
            lib.get::<ServerStartMapFn>(b"server_start_map")
                .ok()
                .map(|s| *s)
        };
        // Optional: an old DLL without the export still loads, just without
        // its heap in `memlist`.
        let heap_stats_fn = unsafe {
            lib.get::<GamelibHeapStatsFn>(b"deerpunk_gamelib_heap_stats")
                .ok()
                .map(|s| *s)
        };
        if heap_stats_fn.is_none() {
            log::debug!(
                "[server] DLL '{path}' has no deerpunk_gamelib_heap_stats export; \
                 its heap is absent from memlist"
            );
        }
        Ok(Self {
            _lib: lib,
            init_fn,
            frame_fn,
            shutdown_fn,
            player_connected_fn,
            player_disconnected_fn,
            join_init_fn,
            start_map_fn,
            heap_stats_fn,
        })
    }

    /// This DLL's own heap counters (plain atomics inside the DLL, safe to
    /// read from any thread), or `None` for a DLL built without the
    /// `deerpunk_gamelib_heap_stats` export.
    pub fn gamelib_heap_stats(&self) -> Option<GamelibHeapStats> {
        deerpunk_engine_ffi::read_gamelib_heap_stats(self.heap_stats_fn)
    }

    pub unsafe fn init(&self, ctx: *mut u8, resolver: ResolverFn) {
        let data = ServerInitData {
            version: GAMELIB_API_VERSION,
            ctx,
            resolver,
        };
        (self.init_fn)(data);
    }

    pub unsafe fn frame(&self, dt: f32) {
        (self.frame_fn)(dt);
    }

    pub unsafe fn shutdown(&self) {
        (self.shutdown_fn)();
    }

    pub unsafe fn player_connected(&self, slot: u32) {
        if let Some(f) = self.player_connected_fn {
            f(slot);
        } else {
            log::warn!("[server] server_player_connected not exported");
        }
    }

    pub unsafe fn join_init(&self, slot: u32, phase: u32) {
        if let Some(f) = self.join_init_fn {
            f(slot, phase);
        }
    }

    pub unsafe fn player_disconnected(&self, slot: u32) {
        if let Some(f) = self.player_disconnected_fn {
            f(slot);
        }
    }

    pub unsafe fn start_map(&self, world: &str, seed: i64) {
        if let Some(f) = self.start_map_fn {
            f(world.as_ptr(), world.len(), seed);
        } else {
            log::error!("[server] server_start_map not exported");
        }
    }
}
