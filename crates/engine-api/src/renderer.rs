use crate::{optional_fn, resolve_fn_opt};

pub struct RendererApiResolved {
    ctx: *mut u8,
    // Client-only namespace: a dedicated host serves only the `load_texture`
    // stub, so every other method resolves lazily (`None`); `new` never fails.
    load_texture_fn: unsafe extern "C" fn(*mut u8, *const u8, usize) -> u32,
    upload_texture_raw_fn: Option<unsafe extern "C" fn(*mut u8, *const u8, usize, u32, u32) -> u32>,
    alloc_camera_texture_fn: Option<unsafe extern "C" fn(*mut u8, u32, u32) -> u32>,
    surface_aspect_fn: Option<unsafe extern "C" fn(*mut u8) -> f32>,
    set_scene_lighting_fn:
        Option<unsafe extern "C" fn(*mut u8, *const u8, usize, *const u8, usize) -> i32>,
    set_scene_fog_fn: Option<unsafe extern "C" fn(*mut u8, *const u8, usize) -> i32>,
    set_scene_fog_color_fn: Option<unsafe extern "C" fn(*mut u8, *const u8, usize) -> i32>,
    set_sky_palette_fn: Option<unsafe extern "C" fn(*mut u8, *const u8, usize) -> i32>,
    set_procedural_sky_fn: Option<unsafe extern "C" fn(*mut u8, i32) -> i32>,
    set_gamelib_sky_fn: Option<unsafe extern "C" fn(*mut u8, *const u8, usize) -> i32>,
    load_shader_fn:
        Option<unsafe extern "C" fn(*mut u8, *const u8, usize, *const u8, usize) -> u32>,
    shader_vertex_size_fn: Option<unsafe extern "C" fn(*mut u8, u32) -> u32>,
    reload_shaders_fn: Option<unsafe extern "C" fn(*mut u8) -> i32>,
    capture_request_fn: Option<unsafe extern "C" fn(*mut u8) -> i32>,
    capture_request_texture_fn: Option<unsafe extern "C" fn(*mut u8, u32) -> i32>,
    capture_take_fn:
        Option<unsafe extern "C" fn(*mut u8, *mut u8, usize, *mut u32, *mut u32) -> i32>,
}

impl RendererApiResolved {
    pub fn new(ctx: *mut u8, resolver: crate::Resolver) -> Self {
        Self {
            ctx,
            load_texture_fn: unsafe {
                crate::fn_from_erased(
                    resolve_fn_opt(resolver, "v1:renderer:load_texture")
                        .expect("v1:renderer:load_texture"),
                )
            },
            upload_texture_raw_fn: resolve_fn_opt(resolver, "v1:renderer:upload_texture_raw")
                .map(|ptr| unsafe { crate::fn_from_erased(ptr) }),
            alloc_camera_texture_fn: resolve_fn_opt(resolver, "v1:renderer:alloc_camera_texture")
                .map(|ptr| unsafe { crate::fn_from_erased(ptr) }),
            surface_aspect_fn: resolve_fn_opt(resolver, "v1:renderer:surface_aspect")
                .map(|ptr| unsafe { crate::fn_from_erased(ptr) }),
            set_scene_lighting_fn: resolve_fn_opt(resolver, "v1:renderer:set_scene_lighting")
                .map(|ptr| unsafe { crate::fn_from_erased(ptr) }),
            set_scene_fog_fn: resolve_fn_opt(resolver, "v1:renderer:set_scene_fog")
                .map(|ptr| unsafe { crate::fn_from_erased(ptr) }),
            set_scene_fog_color_fn: resolve_fn_opt(resolver, "v1:renderer:set_scene_fog_color")
                .map(|ptr| unsafe { crate::fn_from_erased(ptr) }),
            set_sky_palette_fn: resolve_fn_opt(resolver, "v1:renderer:set_sky_palette")
                .map(|ptr| unsafe { crate::fn_from_erased(ptr) }),
            set_procedural_sky_fn: resolve_fn_opt(resolver, "v1:renderer:set_procedural_sky")
                .map(|ptr| unsafe { crate::fn_from_erased(ptr) }),
            set_gamelib_sky_fn: resolve_fn_opt(resolver, "v1:renderer:set_gamelib_sky")
                .map(|ptr| unsafe { crate::fn_from_erased(ptr) }),
            load_shader_fn: resolve_fn_opt(resolver, "v1:renderer:load_shader")
                .map(|ptr| unsafe { crate::fn_from_erased(ptr) }),
            shader_vertex_size_fn: resolve_fn_opt(resolver, "v1:renderer:shader_vertex_size")
                .map(|ptr| unsafe { crate::fn_from_erased(ptr) }),
            reload_shaders_fn: resolve_fn_opt(resolver, "v1:renderer:reload_shaders")
                .map(|ptr| unsafe { crate::fn_from_erased(ptr) }),
            // Capture is a newer optional symbol: resolve without panicking so
            // older hosts keep working and both methods degrade to 0.
            capture_request_fn: crate::resolve_fn_opt(resolver, "v1:renderer:capture_request")
                .map(|ptr| unsafe { crate::fn_from_erased(ptr) }),
            capture_take_fn: crate::resolve_fn_opt(resolver, "v1:renderer:capture_take")
                .map(|ptr| unsafe { crate::fn_from_erased(ptr) }),
            capture_request_texture_fn: crate::resolve_fn_opt(
                resolver,
                "v1:renderer:capture_request_texture",
            )
            .map(|ptr| unsafe { crate::fn_from_erased(ptr) }),
        }
    }

    pub fn load_texture(&self, path: &str) -> u32 {
        let bytes = path.as_bytes();
        unsafe { (self.load_texture_fn)(self.ctx, bytes.as_ptr(), bytes.len()) }
    }

    /// Allocate a linear HDR camera output texture (one mip, 1–2048 pixels per side).
    /// Use the returned slot in a material as `slot:N`; the last referencing
    /// material releases it. Unclaimed slots are released when the client scene
    /// is flushed. Returns 0 if unavailable or allocation fails.
    pub fn alloc_camera_texture(&self, width: u32, height: u32) -> u32 {
        // SAFETY: The optional symbol is resolved with this v1 ABI signature.
        self.alloc_camera_texture_fn
            .map_or(0, |f| unsafe { f(self.ctx, width, height) })
    }

    /// Aspect ratio of the client drawable in physical pixels, or 0 if unavailable.
    pub fn surface_aspect(&self) -> f32 {
        // SAFETY: The optional symbol is resolved with this v1 ABI signature.
        self.surface_aspect_fn
            .map_or(0.0, |f| unsafe { f(self.ctx) })
    }

    /// Upload a raw RGBA texture (atlas built in memory). Returns MeshTexture slot (0 = failed).
    pub fn upload_texture_raw(&self, pixels: &[u8], w: u32, h: u32) -> u32 {
        unsafe {
            (optional_fn(
                &self.upload_texture_raw_fn,
                "v1:renderer:upload_texture_raw",
            ))(self.ctx, pixels.as_ptr(), pixels.len(), w, h)
        }
    }

    /// Set scene-level lighting (sun direction + ambient color).
    /// `sun_dir` = [x, y, z, intensity] (intensity 0 = sun off). Passed as raw bytes.
    /// `ambient` = [r, g, b, _]. Passed as raw bytes.
    /// Fullscreen procedural sky (`gamedir/shaders/sky.wgsl`). Not a camera material.
    pub fn set_procedural_sky(&self, enable: bool) -> i32 {
        unsafe {
            (optional_fn(
                &self.set_procedural_sky_fn,
                "v1:renderer:set_procedural_sky",
            ))(self.ctx, if enable { 1 } else { 0 })
        }
    }

    /// Hosek colors from gamelib: 156 bytes (39×f32 LE). Empty slice clears the payload.
    pub fn set_gamelib_sky(&self, bytes: &[u8]) -> i32 {
        unsafe {
            (optional_fn(&self.set_gamelib_sky_fn, "v1:renderer:set_gamelib_sky"))(
                self.ctx,
                bytes.as_ptr(),
                bytes.len(),
            )
        }
    }

    pub fn set_scene_lighting(&self, sun_dir: &[f32; 4], ambient: &[f32; 4]) -> i32 {
        // Cast f32 arrays to raw bytes (16 bytes each) without bytemuck dep.
        let sd_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(sun_dir.as_ptr() as *const u8, 16) };
        let am_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(ambient.as_ptr() as *const u8, 16) };
        unsafe {
            (optional_fn(
                &self.set_scene_lighting_fn,
                "v1:renderer:set_scene_lighting",
            ))(
                self.ctx,
                sd_bytes.as_ptr(),
                sd_bytes.len(),
                am_bytes.as_ptr(),
                am_bytes.len(),
            )
        }
    }

    /// Voxel distance fog (start, e-folding falloff) packed into `LightsUniform` padding.
    pub fn set_scene_fog(&self, start: f32, falloff: f32) -> i32 {
        let mut bytes = [0u8; 8];
        bytes[0..4].copy_from_slice(&start.to_le_bytes());
        bytes[4..8].copy_from_slice(&falloff.to_le_bytes());
        unsafe {
            (optional_fn(&self.set_scene_fog_fn, "v1:renderer:set_scene_fog"))(
                self.ctx,
                bytes.as_ptr(),
                bytes.len(),
            )
        }
    }

    /// Fog color, linear RGB (see `set_scene_fog` for the distance terms).
    pub fn set_scene_fog_color(&self, color: [f32; 3]) -> i32 {
        let mut bytes = [0u8; 12];
        for (i, c) in color.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&c.to_le_bytes());
        }
        unsafe {
            (optional_fn(
                &self.set_scene_fog_color_fn,
                "v1:renderer:set_scene_fog_color",
            ))(self.ctx, bytes.as_ptr(), bytes.len())
        }
    }

    /// Sky gradient palette (day_k + zenith rgb) — must match `game_shared_net::daytime`.
    pub fn set_sky_palette(&self, day_k: f32, zenith: &[f32; 3]) -> i32 {
        let mut bytes = [0u8; 16];
        bytes[0..4].copy_from_slice(&day_k.to_le_bytes());
        bytes[4..8].copy_from_slice(&zenith[0].to_le_bytes());
        bytes[8..12].copy_from_slice(&zenith[1].to_le_bytes());
        bytes[12..16].copy_from_slice(&zenith[2].to_le_bytes());
        unsafe {
            (optional_fn(&self.set_sky_palette_fn, "v1:renderer:set_sky_palette"))(
                self.ctx,
                bytes.as_ptr(),
                bytes.len(),
            )
        }
    }

    /// Load a `.wgsl` shader into the ShaderRegistry. Returns ShaderId (0 = failed).
    ///
    /// `path` — `file://` URI cache key (e.g. `"file://shaders/mesh.wgsl"`).
    /// `defines` — comma-joined preprocessor defines (e.g. `"ALPHA_MASK"` or `""`).
    /// `#@vertex` stride of a shader loaded by [`load_shader`]. `0` if the id is unknown.
    pub fn shader_vertex_size(&self, shader_id: u32) -> u32 {
        unsafe {
            (optional_fn(
                &self.shader_vertex_size_fn,
                "v1:renderer:shader_vertex_size",
            ))(self.ctx, shader_id)
        }
    }

    pub fn load_shader(&self, path: &str, defines: &str) -> u32 {
        let p = path.as_bytes();
        let d = defines.as_bytes();
        unsafe {
            (optional_fn(&self.load_shader_fn, "v1:renderer:load_shader"))(
                self.ctx,
                p.as_ptr(),
                p.len(),
                d.as_ptr(),
                d.len(),
            )
        }
    }

    /// Hot-reload WGSL from gamedir (sky, postfx, materials already in the registry).
    pub fn reload_shaders(&self) -> i32 {
        unsafe { (optional_fn(&self.reload_shaders_fn, "v1:renderer:reload_shaders"))(self.ctx) }
    }

    /// Queue a one-shot capture of the next rendered frame (clean scene, no UI).
    /// Returns 1 if queued, 0 if unavailable (symbol unresolved / no surface /
    /// already pending).
    pub fn capture_request(&self) -> i32 {
        match self.capture_request_fn {
            Some(f) => unsafe { f(self.ctx) },
            None => 0,
        }
    }

    /// Queue a one-shot capture of a `CameraTextureTarget` frame (keyed by the
    /// game-chosen `handle`). Returns 1 if queued, 0 if unavailable (symbol
    /// unresolved / no such target / already pending).
    pub fn capture_request_texture(&self, handle: u32) -> i32 {
        match self.capture_request_texture_fn {
            Some(f) => unsafe { f(self.ctx, handle) },
            None => 0,
        }
    }

    /// Take the captured RGBA8 frame (tightly packed, BGR(A) swizzled to RGBA,
    /// 256-aligned rows unpacked). 1 = written to `out` with dims in `w`/`h`,
    /// 0 = nothing ready yet, -1 = `out` too small (`w`/`h` get required dims).
    pub fn capture_take(&self, out: &mut [u8], w: &mut u32, h: &mut u32) -> i32 {
        match self.capture_take_fn {
            Some(f) => unsafe { f(self.ctx, out.as_mut_ptr(), out.len(), w, h) },
            None => 0,
        }
    }
}
