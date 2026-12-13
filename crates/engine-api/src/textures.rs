//! `v1:textures:*` — in-place GPU texture updates via methoddb FFI.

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

pub struct TexturesApi {
    ctx: *mut u8,
    /// Rewrite an uploaded texture's pixels by URI → 0 ok, -1 error.
    update_fn:
        Option<extern "C" fn(*mut u8, *const u8, usize, u32, u32, *const u8, usize) -> i32>,
    /// [`Self::update_texture`] with the colour space declared for the
    /// materialization case → 0 ok, -1 error.
    update_fmt_fn:
        Option<extern "C" fn(*mut u8, *const u8, usize, u32, u32, *const u8, usize, u32) -> i32>,
}

unsafe impl Send for TexturesApi {}
unsafe impl Sync for TexturesApi {}

impl TexturesApi {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        Self {
            ctx,
            update_fn: resolve(r, "v1:textures:update_texture")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            update_fmt_fn: resolve(r, "v1:textures:update_texture_fmt")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
        }
    }

    /// Rewrite the pixels of a texture the gamelib owns, keyed by the URI
    /// materials reference it with (e.g. a resource-loader texture like
    /// `"bsp://maps/x.bsp#rows"`). Every material sampling the URI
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
        let code = (crate::optional_fn(&self.update_fn, "v1:textures:update_texture"))(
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
            Err(format!(
                "textures.update_texture '{uri}' {width}x{height} failed"
            ))
        }
    }

    /// [`Self::update_texture`] with the texture's colour space declared for
    /// the materialization case — the format is a property of the texture at
    /// creation. `fmt`: 0 = sRGB colour (what a material samples as
    /// `_BaseMap` / `_EmissionMap`), 1 = linear data (what `_NormalMap` /
    /// `_ORMMap` read as raw bytes). A URI already uploaded keeps its
    /// format; `fmt` applies when this call creates it.
    pub fn update_texture_fmt(
        &self,
        uri: &str,
        width: u32,
        height: u32,
        rgba: &[u8],
        fmt: u32,
    ) -> Result<(), String> {
        let bytes = uri.as_bytes();
        let code = (crate::optional_fn(&self.update_fmt_fn, "v1:textures:update_texture_fmt"))(
            self.ctx,
            bytes.as_ptr(),
            bytes.len(),
            width,
            height,
            rgba.as_ptr(),
            rgba.len(),
            fmt,
        );
        if code == 0 {
            Ok(())
        } else {
            Err(format!(
                "textures.update_texture_fmt '{uri}' {width}x{height} fmt={fmt} failed"
            ))
        }
    }
}
