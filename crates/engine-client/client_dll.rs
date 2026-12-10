//! Client gamelib DLL (`client_init` / `client_frame` / …).

pub use deerpunk_engine_ffi::{
    ClientInitData, GamelibHeapStats, GamelibHeapStatsFn, ResolverFn, GAMELIB_API_VERSION,
};

type ClientInitFn = unsafe extern "C" fn(ClientInitData);
type ClientFrameFn = unsafe extern "C" fn(f32);
type ClientPostFrameFn = unsafe extern "C" fn(f32);
type ClientPreRenderFn = unsafe extern "C" fn(f32);
type ClientGamelibUiBuildFn =
    unsafe extern "C" fn(*const deerpunk_engine_ffi::GamelibUiBuildArgs) -> i32;
type ClientGamelibUiRenderFn =
    unsafe extern "C" fn(*const deerpunk_engine_ffi::GamelibUiRenderArgs) -> i32;
type ClientShutdownFn = unsafe extern "C" fn();
type ClientSceneFlushedFn = unsafe extern "C" fn();
type ClientComposeSkyFn = unsafe extern "C" fn(*mut u8, *mut crate::scene::SkySceneCompose);

pub struct ClientDll {
    _lib: libloading::Library,
    init_fn: ClientInitFn,
    frame_fn: ClientFrameFn,
    post_frame_fn: Option<ClientPostFrameFn>,
    pre_render_fn: Option<ClientPreRenderFn>,
    gamelib_ui_build_fn: Option<ClientGamelibUiBuildFn>,
    gamelib_ui_render_fn: Option<ClientGamelibUiRenderFn>,
    scene_flushed_fn: Option<ClientSceneFlushedFn>,
    compose_sky_fn: Option<ClientComposeSkyFn>,
    shutdown_fn: ClientShutdownFn,
    /// `deerpunk_gamelib_heap_stats`: the DLL's own heap counters (the engine
    /// allocator cannot see them). Absent in DLLs that predate the export.
    heap_stats_fn: Option<GamelibHeapStatsFn>,
}

impl ClientDll {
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
                    deerpunk_engine_api::version::check_gamelib_abi("client", dll_fingerprint)
                {
                    log::error!("[client] {err}");
                    return Err(err.into());
                }
            }
            Err(_) => {
                log::warn!(
                    "[client] DLL '{path}' has no deerpunk_gamelib_abi_fingerprint export \
                     (pre-fingerprint build); rebuild the gamelib to enable the ABI check"
                );
            }
        }

        let init_fn = unsafe { *lib.get::<ClientInitFn>(b"client_init")? };
        let frame_fn = unsafe { *lib.get::<ClientFrameFn>(b"client_frame")? };
        let post_frame_fn = unsafe {
            lib.get::<ClientPostFrameFn>(b"client_post_frame")
                .ok()
                .map(|s| *s)
        };
        let pre_render_fn = unsafe {
            lib.get::<ClientPreRenderFn>(b"client_pre_render")
                .ok()
                .map(|s| *s)
        };
        let gamelib_ui_build_fn = unsafe {
            lib.get::<ClientGamelibUiBuildFn>(b"client_gamelib_ui_build")
                .ok()
                .map(|s| *s)
        };
        let gamelib_ui_render_fn = unsafe {
            lib.get::<ClientGamelibUiRenderFn>(b"client_gamelib_ui_render")
                .ok()
                .map(|s| *s)
        };
        let scene_flushed_fn = unsafe {
            lib.get::<ClientSceneFlushedFn>(b"client_scene_flushed")
                .ok()
                .map(|s| *s)
        };
        let compose_sky_fn = unsafe {
            lib.get::<ClientComposeSkyFn>(b"client_compose_sky")
                .ok()
                .map(|s| *s)
        };
        let shutdown_fn = unsafe { *lib.get::<ClientShutdownFn>(b"client_shutdown")? };
        // Optional: an old DLL without the export still loads, just without
        // its heap in `memlist`.
        let heap_stats_fn = unsafe {
            lib.get::<GamelibHeapStatsFn>(b"deerpunk_gamelib_heap_stats")
                .ok()
                .map(|s| *s)
        };
        if heap_stats_fn.is_none() {
            log::debug!(
                "[client] DLL '{path}' has no deerpunk_gamelib_heap_stats export; \
                 its heap is absent from memlist"
            );
        }
        Ok(Self {
            _lib: lib,
            init_fn,
            frame_fn,
            post_frame_fn,
            pre_render_fn,
            gamelib_ui_build_fn,
            gamelib_ui_render_fn,
            scene_flushed_fn,
            compose_sky_fn,
            shutdown_fn,
            heap_stats_fn,
        })
    }

    /// This DLL's own heap counters, or `None` for a DLL built without the
    /// `deerpunk_gamelib_heap_stats` export.
    pub fn gamelib_heap_stats(&self) -> Option<GamelibHeapStats> {
        deerpunk_engine_ffi::read_gamelib_heap_stats(self.heap_stats_fn)
    }

    pub unsafe fn init(&self, ctx: *mut u8, resolver: ResolverFn) {
        let data = ClientInitData {
            version: GAMELIB_API_VERSION,
            ctx,
            resolver,
        };
        (self.init_fn)(data);
    }

    pub unsafe fn frame(&self, dt: f32) {
        (self.frame_fn)(dt);
    }

    pub unsafe fn post_frame(&self, dt: f32) {
        if let Some(f) = self.post_frame_fn {
            f(dt);
        }
    }

    /// After server tick, immediately before scene extract / render (lighting, sky).
    pub unsafe fn pre_render(&self, dt: f32) {
        if let Some(f) = self.pre_render_fn {
            f(dt);
        }
    }

    pub unsafe fn gamelib_ui_build(&self, args: &deerpunk_engine_ffi::GamelibUiBuildArgs) -> i32 {
        if let Some(f) = self.gamelib_ui_build_fn {
            f(args)
        } else {
            0
        }
    }

    pub fn gamelib_ui_render_fn(&self) -> Option<ClientGamelibUiRenderFn> {
        self.gamelib_ui_render_fn
    }

    pub fn compose_sky_fn(&self) -> Option<ClientComposeSkyFn> {
        self.compose_sky_fn
    }

    pub unsafe fn scene_flushed(&self) {
        if let Some(f) = self.scene_flushed_fn {
            f();
        }
    }

    pub unsafe fn shutdown(&self) {
        (self.shutdown_fn)();
    }
}
