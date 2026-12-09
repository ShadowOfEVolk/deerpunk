//! In-memory texture store served to the engine through a resource loader.
//!
//! The engine's texture pool (`engine-renderer/src/texture_pool.rs`) holds
//! every mesh texture as its own pool entry, and `upload_texture_raw` only
//! fills the albedo role. Materials instead reference textures as
//! `gltf://<scene path>/<tag>` URIs; the engine's material resolution loads
//! each URI through the loader registered here, uploads it under the
//! requesting property's format, and dedups by `(format, uri)` — one
//! payload per source image, whatever role it plays.
//!
//! Identity is stable per scene **file**: re-loading the same file reuses
//! the engine's `ResourceManager` cache (per URI) and the material content
//! hash, so nothing is re-uploaded. The loader-side store only lives while a
//! scene's materials are being created — the hand-off — and is dropped right
//! after by `load_scene`.

use deerpunk_engine_api::{drop_dynamic, pack_dynamic_load, EngineApi};
use deerpunk_engine_common::texture_image::{RgbaImage, TextureImage};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, LazyLock, Mutex, Once};

/// URI scheme prefix of a loaded scene's textures; `scene_path` is the
/// `dir`/`file` string as given to `load_scene`, so identity is stable
/// across loads of the same file.
pub(crate) fn scene_prefix(scene_path: &str) -> String {
    format!("gltf://{scene_path}/")
}

/// Payload of one published texture: decoded RGBA8 or GPU-ready compressed
/// blocks. Shared per image index, so nothing is cloned on the load path.
pub(crate) type SharedImage = Arc<TextureImage>;

/// Preloaded state of one glTF image slot.
///
/// With [`crate::GltfLoadOptions::prefer_ktx2`], images with a usable KTX2
/// sibling are loaded at open time and skip the staged CPU decode entirely;
/// every other slot waits for the `Images` stage to fill it.
pub(crate) enum ImageSource {
    /// GPU-ready blocks from the sibling KTX2 file.
    Ktx2(deerpunk_engine_common::texture_image::CompressedImage),
    /// glTF image the staged `Images` stage decodes (empty until then).
    Decode(gltf::image::Data),
}

/// Empty placeholder for a slot the `Images` stage still fills.
pub(crate) fn empty_image_data() -> gltf::image::Data {
    gltf::image::Data {
        pixels: Vec::new(),
        format: gltf::image::Format::R8G8B8A8,
        width: 0,
        height: 0,
    }
}

static STORE: LazyLock<Mutex<HashMap<String, SharedImage>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static REGISTER: Once = Once::new();

fn store() -> &'static Mutex<HashMap<String, SharedImage>> {
    &STORE
}

/// Make `key` (a full `gltf://…` URI) resolvable by the engine.
pub(crate) fn publish(key: &str, image: SharedImage) {
    store().lock().unwrap().insert(key.to_owned(), image);
}

/// Drop the entries under `prefix` (one scene file) once its materials
/// exist: the engine's `ResourceManager` cache serves the URIs from then on.
pub(crate) fn release_scene(prefix: &str) {
    store()
        .lock()
        .unwrap()
        .retain(|k, _| !k.starts_with(prefix));
}

/// Whether any store key starts with `prefix` (test introspection for the
/// `SceneLoad` drop guarantee).
#[cfg(test)]
pub(crate) fn scene_published(prefix: &str) -> bool {
    store()
        .lock()
        .unwrap()
        .keys()
        .any(|k| k.starts_with(prefix))
}

/// Register the `gltf://` resource loader once per process. Materials resolve
/// their texture properties through it at `materials.create` time.
pub(crate) fn ensure_loader_registered(api: &EngineApi) {
    REGISTER.call_once(|| {
        if let Err(e) = api.resources.register_loader(
            // Loader id must match the URI scheme: `gltf://…` → protocol `gltf`.
            "gltf",
            "",
            "dynamic",
            std::ptr::null_mut(),
            gltf_texture_load,
            drop_dynamic,
        ) {
            log::error!("[gltf] register texture loader: {e}");
        }
    });
}

/// Host callback for `resources.load::<TextureImage>("gltf://…")`. The engine
/// strips the scheme and passes the URI path. Returns an owned
/// [`TextureImage`] box packed as a dynamic load (host drops it via
/// `drop_dynamic`) under the `texture-image` tag — the tag the host unpacks
/// into the one texture payload type.
extern "C" fn gltf_texture_load(
    _user: *mut c_void,
    path_ptr: *const u8,
    path_len: usize,
    _query_ptr: *const u8,
    _query_len: usize,
) -> *mut c_void {
    if path_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let path = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(path_ptr, path_len) })
        .into_owned();
    let uri = format!("gltf://{path}");
    let guard = store().lock().unwrap();
    let Some(image) = guard.get(&uri) else {
        log::error!(
            "[gltf] texture '{uri}' not in the loader store (served only while a scene's materials are created; load the scene again after an evict)"
        );
        return std::ptr::null_mut();
    };
    // The FFI hands the host an owned buffer and the host caches it per URI;
    // the store entry is dropped once the scene's materials exist, so this
    // is the one copy of this payload the load makes.
    let boxed = Box::new((**image).clone());
    pack_dynamic_load(
        "texture-image",
        Box::into_raw(boxed) as *mut c_void,
        drop_texture_image,
    )
}

extern "C" fn drop_texture_image(ptr: *mut c_void) {
    if !ptr.is_null() {
        drop(unsafe { Box::from_raw(ptr as *mut TextureImage) });
    }
}

/// Normalize a decoded [`gltf::image::Data`] (any channel layout) to RGBA8,
/// taking ownership: the source pixel buffer is drained, so at most one copy
/// exists at a time (RGBA8 sources move through unchanged).
/// Returns an error describing the image when the pixel buffer does not match
/// its declared format.
pub(crate) fn image_data_to_rgba(
    mut data: gltf::image::Data,
    label: &str,
) -> Result<RgbaImage, String> {
    let w = data.width as usize;
    let h = data.height as usize;
    let px = std::mem::take(&mut data.pixels);
    use gltf::image::Format;
    let expected = match data.format {
        Format::R8 => 1,
        Format::R8G8 => 2,
        Format::R8G8B8 => 3,
        Format::R8G8B8A8 => 4,
        Format::R16 => 2,
        Format::R16G16 => 4,
        Format::R16G16B16 => 6,
        Format::R16G16B16A16 => 8,
        Format::R32G32B32FLOAT => 12,
        Format::R32G32B32A32FLOAT => 16,
    };
    if px.len() != w * h * expected {
        return Err(format!(
            "{label}: {}x{} {:?} but pixel buffer is {} bytes (expected {})",
            data.width,
            data.height,
            data.format,
            px.len(),
            w * h * expected
        ));
    }
    let out = if data.format == Format::R8G8B8A8 {
        // Zero-copy: RGBA8 is exactly the engine's pixel layout.
        px
    } else {
        let mut out = vec![0u8; w * h * 4];
        let put = |out: &mut [u8], i: usize, c: [f32; 4]| {
            let o = i * 4;
            for (k, v) in c.iter().enumerate() {
                out[o + k] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        };
        match data.format {
            Format::R8 => {
                for (i, &r) in px.iter().enumerate() {
                    let r = f32::from(r) / 255.0;
                    put(&mut out, i, [r, r, r, 1.0]);
                }
            }
            Format::R8G8 => {
                for i in 0..w * h {
                    let l = f32::from(px[i * 2]) / 255.0;
                    let a = f32::from(px[i * 2 + 1]) / 255.0;
                    put(&mut out, i, [l, l, l, a]);
                }
            }
            Format::R8G8B8 => {
                for i in 0..w * h {
                    let rgb = [
                        f32::from(px[i * 3]) / 255.0,
                        f32::from(px[i * 3 + 1]) / 255.0,
                        f32::from(px[i * 3 + 2]) / 255.0,
                        1.0,
                    ];
                    put(&mut out, i, rgb);
                }
            }
            Format::R8G8B8A8 => {}
            Format::R16 => {
                for i in 0..w * h {
                    let r = u16::from_le_bytes([px[i * 2], px[i * 2 + 1]]);
                    let r = f32::from(r) / 65535.0;
                    put(&mut out, i, [r, r, r, 1.0]);
                }
            }
            Format::R16G16 => {
                for i in 0..w * h {
                    let l = u16::from_le_bytes([px[i * 4], px[i * 4 + 1]]);
                    let a = u16::from_le_bytes([px[i * 4 + 2], px[i * 4 + 3]]);
                    let (l, a) = (f32::from(l) / 65535.0, f32::from(a) / 65535.0);
                    put(&mut out, i, [l, l, l, a]);
                }
            }
            Format::R16G16B16 => {
                for i in 0..w * h {
                    let ch = |k: usize| {
                        u16::from_le_bytes([px[i * 6 + k * 2], px[i * 6 + k * 2 + 1]]) as f32
                            / 65535.0
                    };
                    put(&mut out, i, [ch(0), ch(1), ch(2), 1.0]);
                }
            }
            Format::R16G16B16A16 => {
                for i in 0..w * h {
                    let ch = |k: usize| {
                        u16::from_le_bytes([px[i * 8 + k * 2], px[i * 8 + k * 2 + 1]]) as f32
                            / 65535.0
                    };
                    put(&mut out, i, [ch(0), ch(1), ch(2), ch(3)]);
                }
            }
            Format::R32G32B32FLOAT => {
                for i in 0..w * h {
                    let mut c = [1.0f32; 4];
                    for (k, slot) in c.iter_mut().enumerate().take(3) {
                        let o = i * 12 + k * 4;
                        *slot = f32::from_le_bytes(px[o..o + 4].try_into().unwrap());
                    }
                    put(&mut out, i, c);
                }
            }
            Format::R32G32B32A32FLOAT => {
                for i in 0..w * h {
                    let mut c = [0.0f32; 4];
                    for (k, slot) in c.iter_mut().enumerate() {
                        let o = i * 16 + k * 4;
                        *slot = f32::from_le_bytes(px[o..o + 4].try_into().unwrap());
                    }
                    put(&mut out, i, c);
                }
            }
        }
        out
    };
    Ok(RgbaImage {
        width: data.width,
        height: data.height,
        pixels: out,
        max_mips: None,
    })
}

/// Clamp the long edge of `image` to `max` texels (`0` = native), preserving
/// aspect. Uses a box filter (`imageops::thumbnail`).
pub(crate) fn clamp_size(image: RgbaImage, max: u32) -> RgbaImage {
    if max == 0 || image.width.max(image.height) <= max || image.width == 0 || image.height == 0 {
        return image;
    }
    let long = image.width.max(image.height);
    let k = max as f32 / long as f32;
    let nw = ((image.width as f32 * k).round() as u32).max(1);
    let nh = ((image.height as f32 * k).round() as u32).max(1);
    let (w, h) = (image.width, image.height);
    // `image_data_to_rgba` already validated `pixels.len() == w*h*4`, so
    // `from_raw` cannot fail here.
    let src = image::ImageBuffer::<image::Rgba<u8>, Vec<u8>>::from_raw(w, h, image.pixels)
        .expect("pixel buffer matches dimensions");
    let thumb = image::imageops::thumbnail(&src, nw, nh);
    RgbaImage {
        width: nw,
        height: nh,
        pixels: thumb.into_raw(),
        max_mips: image.max_mips,
    }
}

/// Flip the green channel of a normal map (DirectX-style → OpenGL-style).
pub(crate) fn flip_normal_green(image: &mut RgbaImage) {
    for px in image.pixels.as_chunks_mut::<4>().0 {
        px[1] = 255 - px[1];
    }
}
