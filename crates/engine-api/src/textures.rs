//! `v1:textures:*` — in-place GPU texture updates via methoddb FFI.

use crate::Resolver;

fn resolve(r: Resolver, name: &str) -> *const () {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        panic!("[engine-api] unresolved method: {}", name);
    }
    ptr
}

pub struct TexturesApi {
    ctx: *mut u8,
    /// Rewrite an uploaded texture's pixels by URI → 0 ok, -1 error.
    update_fn: extern "C" fn(*mut u8, *const u8, usize, u32, u32, *const u8, usize) -> i32,
}

unsafe impl Send for TexturesApi {}
unsafe impl Sync for TexturesApi {}

impl TexturesApi {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        Self {
            ctx,
            update_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:textures:update_texture"))
            },
        }
    }

    /// Rewrite the pixels of a texture the gamelib owns, keyed by the URI
    /// materials reference it with (e.g. a resource-loader texture like
    /// `"bsp://maps/x.bsp#lightstyles"`). Every material sampling the URI
    /// picks up the new pixels on the next frame — no handle or slot
    /// bookkeeping, the slot identity (and its filter flag) is untouched.
    ///
    /// The texture must have been uploaded at `width`×`height`: size
    /// changes are an error in v1. A URI never uploaded before is
    /// materialized from `rgba` right away, so the call also works before
    /// the first frame.
    ///
    /// `rgba` — `width * height * 4` RGBA8 bytes.
    pub fn update_texture(
        &self,
        uri: &str,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<(), String> {
        let bytes = uri.as_bytes();
        let code = (self.update_fn)(
            self.ctx,
            bytes.as_ptr(),
            bytes.len(),
            width,
            height,
            rgba.as_ptr(),
            rgba.len(),
        );
        if code == 0 {
            Ok(())
        } else {
            Err(format!("textures.update_texture '{uri}' {width}x{height} failed"))
        }
    }
}
