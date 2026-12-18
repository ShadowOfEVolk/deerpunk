//! `v1:materials:*` — material load/create/set via methoddb FFI.
//!
//! Colocated with the host material system (not in engine_methoddb.rs trampoline).

use crate::Resolver;

fn resolve(r: Resolver, name: &str) -> Option<*const ()> {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        None
    } else {
        Some(ptr)
    }
}

/// Stable id for a logical material asset in [`ResourceManager`] (same as host `AssetId.0`).
pub type MaterialAssetId = u64;

pub struct MaterialsApi {
    ctx: *mut u8,
    /// Load `.mat` by path → [`MaterialAssetId`]. 0 = failed. GPU: [`Self::resolve`].
    load_fn: extern "C" fn(*mut u8, *const u8, usize) -> u64,
    load_with_defines_fn: extern "C" fn(*mut u8, *const u8, usize, *const u8, usize) -> u64,
    resolve_fn: Option<extern "C" fn(*mut u8, u64) -> u32>,
    /// Create material at runtime: shader_path + defines + props_json → MaterialHandle.
    create_fn:
        Option<extern "C" fn(*mut u8, *const u8, usize, *const u8, usize, *const u8, usize) -> u32>,
    /// Hot-reload material file → 0 on success, -1 on error.
    reload_fn: extern "C" fn(*mut u8, *const u8, usize) -> i32,
    /// Update a texture property on an existing material → 0 ok, -1 error.
    set_texture_fn: Option<extern "C" fn(*mut u8, u32, *const u8, usize, u32) -> i32>,
    /// Drop one owner of a handle; the last owner frees the material.
    release_fn: Option<extern "C" fn(*mut u8, u32) -> i32>,
}

unsafe impl Send for MaterialsApi {}
unsafe impl Sync for MaterialsApi {}

impl MaterialsApi {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        Self {
            ctx,
            load_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:materials:load").expect("v1:materials:load"))
            },
            load_with_defines_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:materials:load_with_defines")
                        .expect("v1:materials:load_with_defines"),
                )
            },
            resolve_fn: resolve(r, "v1:materials:resolve")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            create_fn: resolve(r, "v1:materials:create")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            reload_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:materials:reload").expect("v1:materials:reload"),
                )
            },
            set_texture_fn: resolve(r, "v1:materials:set_texture")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            release_fn: resolve(r, "v1:materials:release")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
        }
    }

    /// Register material asset in [`ResourceManager`]. Does not upload GPU state.
    pub fn load(&self, path: &str) -> MaterialAssetId {
        let bytes = path.as_bytes();
        (self.load_fn)(self.ctx, bytes.as_ptr(), bytes.len())
    }

    pub fn load_with_defines(&self, path: &str, defines: &str) -> MaterialAssetId {
        let pb = path.as_bytes();
        let db = defines.as_bytes();
        (self.load_with_defines_fn)(self.ctx, pb.as_ptr(), pb.len(), db.as_ptr(), db.len())
    }

    /// Host / renderer prepare: upload RM material → GPU store. Gamelib must not call.
    #[doc(hidden)]
    pub fn resolve(&self, asset_id: MaterialAssetId) -> u32 {
        (crate::optional_fn(&self.resolve_fn, "v1:materials:resolve"))(self.ctx, asset_id)
    }

    /// Create a material at runtime.
    ///
    /// `shader_path` — e.g. `"file://shaders/pbr.wgsl"`.
    /// `defines` — comma-joined preprocessor defines, e.g. `"ALPHA_MASK,DOUBLE_SIDED"`.
    /// `props_json` — JSON-encoded `Vec<(String, PropertyValueSer)>`.
    /// Texture values may use `"slot:N"` to reference a pre-uploaded texture slot.
    pub fn create(&self, shader_path: &str, defines: &str, props_json: &[u8]) -> u32 {
        let sp = shader_path.as_bytes();
        let df = defines.as_bytes();
        (crate::optional_fn(&self.create_fn, "v1:materials:create"))(
            self.ctx,
            sp.as_ptr(),
            sp.len(),
            df.as_ptr(),
            df.len(),
            props_json.as_ptr(),
            props_json.len(),
        )
    }

    /// Hot-reload a material file (dev). 0 = ok, -1 = error.
    pub fn reload(&self, path: &str) -> i32 {
        let bytes = path.as_bytes();
        (self.reload_fn)(self.ctx, bytes.as_ptr(), bytes.len())
    }

    /// Update a texture property on an existing material.
    ///
    /// `handle` — MaterialHandle from `resolve`/`create`.
    /// `prop_name` — `"_BaseMap"`, `"_NormalMap"`, `"_ORMMap"`, or
    /// `"_EmissionMap"`.
    /// `slot` — texture slot from `renderer.upload_texture_raw` or
    /// `host.flush_pending_albedos`. Invalidates the GPU cache so the next
    /// draw re-uploads. All entities sharing the handle pick up the change.
    /// Returns 0 on success, -1 on error.
    pub fn set_texture(&self, handle: u32, prop_name: &str, slot: u32) -> i32 {
        let bytes = prop_name.as_bytes();
        (crate::optional_fn(&self.set_texture_fn, "v1:materials:set_texture"))(
            self.ctx,
            handle,
            bytes.as_ptr(),
            bytes.len(),
            slot,
        )
    }

    /// Drop one owner of a material handle (scene unload). The engine
    /// refcounts handles: creating a material makes its creator the first
    /// owner, and the last owner's release frees the material, its GPU row
    /// and its texture slots. A handle still owned elsewhere stays alive.
    /// Returns 0 when an owner was dropped, -1 for an unknown handle.
    pub fn release(&self, handle: u32) -> i32 {
        (crate::optional_fn(&self.release_fn, "v1:materials:release"))(self.ctx, handle)
    }
}
