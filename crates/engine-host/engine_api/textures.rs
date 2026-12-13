//! `v1:textures:*` — in-place GPU texture updates for runtime-owned
//! textures, colocated with the material system's texture plumbing.

use deerpunk_engine_macro as methoddb;

/// Full-texture replace keyed by resource URI. A URI already uploaded to a
/// texture-pool slot is rewritten in place (same slot, same size class —
/// size changes are refused). A URI never uploaded is materialized now, so
/// materials created afterwards reference this content instead of
/// re-resolving the resource. See [`deerpunk_engine_renderer::material_store::MaterialStore::update_texture_uri`].
///
/// Returns 0 on success, -1 on error (no client engine, wrong pixel count,
/// size mismatch with the uploaded slot).
#[cfg(feature = "client")]
fn textures_update_texture(
    host: &mut crate::Host,
    uri: &str,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> i32 {
    let Some(ce) = host.client_engine.as_mut() else {
        log::error!("[textures] update_texture: no client engine");
        return -1;
    };
    match ce.update_texture_uri(uri, width, height, rgba) {
        Ok(()) => {
            log::trace!("[textures] update_texture '{uri}' {width}x{height}");
            0
        }
        Err(e) => {
            log::error!("[textures] update_texture '{uri}': {e}");
            -1
        }
    }
}

/// [`textures_update_texture`] with the texture's colour space declared for
/// the materialization case (`fmt`: 0 = sRGB colour, 1 = linear data — e.g.
/// a texture a material samples as `_NormalMap` / `_ORMMap`). A URI already
/// uploaded keeps its format.
#[cfg(feature = "client")]
fn textures_update_texture_fmt(
    host: &mut crate::Host,
    uri: &str,
    width: u32,
    height: u32,
    rgba: &[u8],
    fmt: u32,
) -> i32 {
    let Some(ce) = host.client_engine.as_mut() else {
        log::error!("[textures] update_texture_fmt: no client engine");
        return -1;
    };
    match ce.update_texture_uri_fmt(uri, width, height, rgba, fmt == 0) {
        Ok(()) => {
            log::trace!("[textures] update_texture_fmt '{uri}' {width}x{height} fmt={fmt}");
            0
        }
        Err(e) => {
            log::error!("[textures] update_texture_fmt '{uri}': {e}");
            -1
        }
    }
}

#[methoddb::namespace(name = "v1:textures", on_host, scope = ["server", "client"])]
impl crate::Host {
    /// Rewrite the pixels of a gamelib-owned texture by URI (`rgba` =
    /// `width * height * 4` RGBA8 bytes) → 0 ok, -1 error. A URI this call
    /// creates materializes as sRGB colour.
    #[cfg(feature = "client")]
    #[methoddb::bind(name = "update_texture")]
    pub fn api_textures_update_texture(
        &mut self,
        uri: &str,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> i32 {
        textures_update_texture(self, uri, width, height, rgba)
    }

    /// [`update_texture`](Self::api_textures_update_texture) with the
    /// texture's colour space declared for the materialization case:
    /// `fmt` 0 = sRGB colour, 1 = linear data → 0 ok, -1 error.
    #[cfg(feature = "client")]
    #[methoddb::bind(name = "update_texture_fmt")]
    pub fn api_textures_update_texture_fmt(
        &mut self,
        uri: &str,
        width: u32,
        height: u32,
        rgba: &[u8],
        fmt: u32,
    ) -> i32 {
        textures_update_texture_fmt(self, uri, width, height, rgba, fmt)
    }
}
