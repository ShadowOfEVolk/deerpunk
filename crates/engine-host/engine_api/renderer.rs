//! `v1:renderer:*` — renderer FFI methods, colocated with the renderer bridge.
//!
//! Existing methods (load_texture) are in engine_methoddb.rs (to be moved in TASK-009).
//! New methods are colocated here.

use deerpunk_engine_macro as methoddb;

#[cfg(feature = "client")]
use deerpunk_engine_renderer::COLOR_TEX_FORMAT;

#[cfg(feature = "client")]
#[methoddb::namespace(name = "v1:renderer", on_host, scope = ["server", "client"])]
impl crate::Host {
    /// Upload a raw RGBA texture (atlas built in memory by gamelib), stored
    /// as sRGB colour. Returns MeshTexture slot (0 = failed).
    #[methoddb::bind(name = "upload_texture_raw")]
    pub fn api_renderer_upload_texture_raw(&mut self, pixels: &[u8], w: u32, h: u32) -> u32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return 0;
        };
        ce.renderer_mut()
            .upload_texture(COLOR_TEX_FORMAT, pixels, w, h, None)
            .0
    }

    #[methoddb::bind(name = "alloc_camera_texture")]
    pub fn api_renderer_alloc_camera_texture(&mut self, width: u32, height: u32) -> u32 {
        self.client_engine.as_mut().map_or(0, |client| {
            client.renderer_mut().alloc_camera_texture(width, height)
        })
    }

    #[methoddb::bind(name = "surface_aspect")]
    pub fn api_renderer_surface_aspect(&self) -> f32 {
        self.client_engine.as_ref().map_or(0.0, |client| {
            let (width, height) = client.window_size();
            width as f32 / height.max(1) as f32
        })
    }

    /// Set scene-level lighting (sun direction + ambient color).
    /// sun_dir_bytes = 16 bytes (4×f32: x, y, z, intensity; intensity 0 = sun off).
    /// ambient_bytes = 16 bytes (4×f32: r, g, b, _).
    #[methoddb::bind(name = "set_scene_lighting")]
    pub fn api_renderer_set_scene_lighting(
        &mut self,
        sun_dir_bytes: &[u8],
        ambient_bytes: &[u8],
    ) -> i32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return -1;
        };
        if sun_dir_bytes.len() < 16 || ambient_bytes.len() < 16 {
            return -1;
        }
        let sd: [f32; 4] = unsafe { std::ptr::read(sun_dir_bytes.as_ptr() as *const [f32; 4]) };
        let am: [f32; 4] = unsafe { std::ptr::read(ambient_bytes.as_ptr() as *const [f32; 4]) };
        ce.renderer_mut().set_scene_lighting(sd, am);
        0
    }

    /// `bytes` = 8 bytes: fog_start (f32), fog_falloff (f32).
    #[methoddb::bind(name = "set_scene_fog")]
    pub fn api_renderer_set_scene_fog(&mut self, bytes: &[u8]) -> i32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return -1;
        };
        if bytes.len() < 8 {
            return -1;
        }
        let start = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let falloff = f32::from_le_bytes(bytes[4..8].try_into().unwrap());
        ce.renderer_mut().set_scene_fog(start, falloff);
        0
    }

    /// `bytes` = 12 bytes: fog color rgb (3×f32, linear).
    #[methoddb::bind(name = "set_scene_fog_color")]
    pub fn api_renderer_set_scene_fog_color(&mut self, bytes: &[u8]) -> i32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return -1;
        };
        if bytes.len() < 12 {
            return -1;
        }
        let color: [f32; 3] = [
            f32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            f32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            f32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        ];
        ce.renderer_mut().set_scene_fog_color(color);
        0
    }

    /// `bytes` = 16 bytes: day_k (f32), zenith rgb (3×f32).
    #[methoddb::bind(name = "set_sky_palette")]
    pub fn api_renderer_set_sky_palette(&mut self, bytes: &[u8]) -> i32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return -1;
        };
        if bytes.len() < 16 {
            return -1;
        }
        let day_k = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let zx = f32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let zy = f32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let zz = f32::from_le_bytes(bytes[12..16].try_into().unwrap());
        ce.renderer_mut().set_sky_palette(day_k, [zx, zy, zz]);
        0
    }

    /// Enable procedural sky pass (`gamedir/shaders/sky.wgsl`).
    #[methoddb::bind(name = "set_procedural_sky")]
    pub fn api_renderer_set_procedural_sky(&mut self, enable: i32) -> i32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return -1;
        };
        ce.set_procedural_sky(enable != 0);
        0
    }

    /// Gamelib sky colors (39×f32 LE). Fewer than 156 bytes clears the payload.
    #[methoddb::bind(name = "set_gamelib_sky")]
    pub fn api_renderer_set_gamelib_sky(&mut self, bytes: &[u8]) -> i32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return -1;
        };
        const NEED: usize = 39 * 4;
        if bytes.len() < NEED {
            ce.set_gamelib_sky(None);
            return 0;
        }
        let mut f = [0f32; 39];
        for i in 0..39 {
            f[i] = f32::from_le_bytes(bytes[i * 4..(i + 1) * 4].try_into().unwrap());
        }
        let mut params = [0f32; 32];
        params.copy_from_slice(&f[..32]);
        ce.set_gamelib_sky(Some(
            deerpunk_engine_client::client_engine::GamelibSkyPayload {
                params,
                horizon: [f[32], f[33], f[34]],
                zenith: [f[35], f[36], f[37]],
                sun_glow: f[38],
            },
        ));
        0
    }

    /// Load a `.wgsl` shader into the ShaderRegistry. Returns ShaderId (0 = failed).
    ///
    /// Hot-reload all WGSL from gamedir (built-in passes + material shaders already in the registry).
    #[methoddb::bind(name = "reload_shaders")]
    pub fn api_renderer_reload_shaders(&mut self) -> i32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return -1;
        };
        let dither = self
            .cvar
            .get_string("r_dither")
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
        match ce.reload_shaders(&self.resources, dither) {
            Ok(()) => 0,
            Err(e) => {
                log::error!("[renderer] reload_shaders: {e}");
                -1
            }
        }
    }

    /// `path` — `file://` URI used as cache key (e.g. `"file://shaders/mesh.wgsl"`).
    /// `defines` — comma-joined preprocessor defines (e.g. `"ALPHA_MASK"` or `""`).
    #[methoddb::bind(name = "load_shader")]
    pub fn api_renderer_load_shader(&mut self, path: &str, defines: &str) -> u32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return 0;
        };
        use deerpunk_engine_common::resource::ShaderSource;
        let handle = self.resources.load::<ShaderSource>(path);
        let source = match handle.try_get() {
            Some(s) => s.wgsl,
            None => {
                log::error!(
                    "[renderer] load_shader '{path}': not loaded (asset={:?})",
                    handle.id()
                );
                return 0;
            }
        };
        let defines_vec: Vec<String> = if defines.is_empty() {
            Vec::new()
        } else {
            defines.split(',').map(|s| s.trim().to_string()).collect()
        };
        let content_root = self.resources.base_dir();
        match ce
            .shader_registry
            .load(path, &defines_vec, &source, &content_root)
        {
            Ok(id) => {
                if let Some(def) = ce.shader_registry.get(id) {
                    if let Some(ref err) = def.compile_error {
                        log::warn!(
                            "[renderer] load_shader '{path}' active as error fallback: {err}"
                        );
                    }
                }
                id
            }
            Err(e) => {
                log::error!("[renderer] load_shader '{path}': {e}");
                0
            }
        }
    }

    /// Stride of the `#@vertex` layout parsed when `shader_id` was loaded. `0` if unknown.
    #[methoddb::bind(name = "shader_vertex_size")]
    pub fn api_renderer_shader_vertex_size(&mut self, shader_id: u32) -> u32 {
        let Some(ce) = self.client_engine.as_ref() else {
            return 0;
        };
        ce.shader_registry
            .get(shader_id)
            .and_then(|def| def.mesh_vertex_layout())
            .map(|layout| layout.stride)
            .unwrap_or(0)
    }

    /// Queue a one-shot capture of the next rendered frame (clean scene, no UI).
    /// Returns 1 if queued, 0 if unavailable (no surface / already pending).
    #[methoddb::bind(name = "capture_request")]
    pub fn api_renderer_capture_request(&mut self) -> i32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return 0;
        };
        ce.renderer_mut().capture_request() as i32
    }

    /// Queue a one-shot capture of a `CameraTextureTarget` frame (keyed by the
    /// game-chosen `handle`). Returns 1 if queued, 0 if unavailable (no such
    /// target / already pending).
    #[methoddb::bind(name = "capture_request_texture")]
    pub fn api_renderer_capture_request_texture(&mut self, handle: u32) -> i32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return 0;
        };
        ce.renderer_mut().capture_request_texture(handle) as i32
    }

    /// Take the captured RGBA8 frame. 1 = written to `out` (dims in `w`/`h`),
    /// 0 = nothing ready yet, -1 = `out` too small (`w`/`h` get required dims).
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    #[methoddb::bind(name = "capture_take")]
    pub fn api_renderer_capture_take(
        &mut self,
        out: *mut u8,
        out_len: usize,
        w: *mut u32,
        h: *mut u32,
    ) -> i32 {
        if w.is_null() || h.is_null() {
            return 0;
        }
        let Some(ce) = self.client_engine.as_mut() else {
            return 0;
        };
        let out: &mut [u8] = if out.is_null() || out_len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(out, out_len) }
        };
        ce.renderer_mut()
            .capture_take(out, unsafe { &mut *w }, unsafe { &mut *h })
    }
}

#[cfg(not(feature = "client"))]
#[methoddb::namespace(name = "v1:renderer", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "upload_texture_raw")]
    pub fn api_renderer_upload_texture_raw(&mut self, _pixels: &[u8], _w: u32, _h: u32) -> u32 {
        0
    }

    #[methoddb::bind(name = "alloc_camera_texture")]
    pub fn api_renderer_alloc_camera_texture(&mut self, _width: u32, _height: u32) -> u32 {
        0
    }

    #[methoddb::bind(name = "surface_aspect")]
    pub fn api_renderer_surface_aspect(&self) -> f32 {
        0.0
    }

    #[methoddb::bind(name = "set_scene_lighting")]
    pub fn api_renderer_set_scene_lighting(
        &mut self,
        _sun_dir_bytes: &[u8],
        _ambient_bytes: &[u8],
    ) -> i32 {
        0
    }

    #[methoddb::bind(name = "set_scene_fog")]
    pub fn api_renderer_set_scene_fog(&mut self, _bytes: &[u8]) -> i32 {
        0
    }

    #[methoddb::bind(name = "set_scene_fog_color")]
    pub fn api_renderer_set_scene_fog_color(&mut self, _bytes: &[u8]) -> i32 {
        0
    }

    #[methoddb::bind(name = "set_sky_palette")]
    pub fn api_renderer_set_sky_palette(&mut self, _bytes: &[u8]) -> i32 {
        0
    }

    #[methoddb::bind(name = "set_procedural_sky")]
    pub fn api_renderer_set_procedural_sky(&mut self, _enable: i32) -> i32 {
        -1
    }

    #[methoddb::bind(name = "set_gamelib_sky")]
    pub fn api_renderer_set_gamelib_sky(&mut self, _bytes: &[u8]) -> i32 {
        -1
    }

    #[methoddb::bind(name = "load_shader")]
    pub fn api_renderer_load_shader(&mut self, _path: &str, _defines: &str) -> u32 {
        0
    }

    #[methoddb::bind(name = "shader_vertex_size")]
    pub fn api_renderer_shader_vertex_size(&mut self, _shader_id: u32) -> u32 {
        0
    }

    #[methoddb::bind(name = "reload_shaders")]
    pub fn api_renderer_reload_shaders(&mut self) -> i32 {
        -1
    }

    #[methoddb::bind(name = "capture_request")]
    pub fn api_renderer_capture_request(&mut self) -> i32 {
        0
    }

    #[methoddb::bind(name = "capture_request_texture")]
    pub fn api_renderer_capture_request_texture(&mut self, _handle: u32) -> i32 {
        0
    }

    #[methoddb::bind(name = "capture_take")]
    pub fn api_renderer_capture_take(
        &mut self,
        _out: *mut u8,
        _out_len: usize,
        _w: *mut u32,
        _h: *mut u32,
    ) -> i32 {
        0
    }
}
