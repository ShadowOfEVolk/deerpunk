//! Group 1: one bind group per material page, sharing the material SSBO,
//! samplers and the global pool's texture views.
//!
//! Layout contract: `internal://shaders/inc/material_data.wgsl` (binding 0)
//! and `internal://shaders/inc/texture_set.wgsl` (bindings 1..3).

use deerpunk_engine_common::texture_image::CompressedFormat;
use deerpunk_engine_common::MeshTexture;

use super::super::Renderer;
use crate::asset_inventory::{AssetEntry, AssetKind};
use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::gpu::{texture_page_size, COOKIE_SLOTS};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::tex_compress;
use crate::texture_pool::{COLOR_TEX_FORMAT, FILTER_LINEAR_BIT};

/// Group 1 bindings, in `internal://shaders/inc/texture_set.wgsl` order.
const TEXTURE_SET_TEXTURES_BINDING: u32 = 1;
const TEXTURE_SET_SAMPLER_BINDING: u32 = 2;
const TEXTURE_SET_FILTERED_SAMPLER_BINDING: u32 = 3;

impl Renderer {
    /// Upload an RGBA8 texture with `format` — [`COLOR_TEX_FORMAT`] (sRGB
    /// colour, decoded by the sampler) or [`DATA_TEX_FORMAT`] (linear data).
    /// Returns its slot; [`MeshTexture::WHITE`] (after an error log) when the
    /// pool is full.
    ///
    /// Colour textures that pass the compression policy
    /// ([`tex_compress`]) are encoded to BC1/BC3 with a full pre-baked mip
    /// chain and stored block-compressed — a quarter (BC3) to an eighth
    /// (BC1) of the RGBA8 bytes, decoded by the sampler like any other
    /// texture. Linear data uploads keep their raw bytes.
    ///
    /// `max_mips` caps the mip chain of the uncompressed (RGBA8) path — the
    /// payload's [`RgbaImage::max_mips`] descriptor (`None` = full chain).
    /// A capped colour texture skips the compression policy, which only
    /// produces full chains.
    pub fn upload_texture(
        &mut self,
        format: wgpu::TextureFormat,
        pixels: &[u8],
        w: u32,
        h: u32,
        max_mips: Option<u32>,
    ) -> MeshTexture {
        let compressible = max_mips.is_none()
            && format == COLOR_TEX_FORMAT
            && self
                .gpu
                .device
                .features()
                .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        let upload = if compressible {
            match tex_compress::compression_format(format, pixels, w, h) {
                Ok(_) => {
                    let started = std::time::Instant::now();
                    match tex_compress::compress_rgba_mips(pixels, w, h) {
                        Ok((bc, levels)) => {
                            let payload = levels.iter().map(|l| l.len()).sum::<usize>();
                            log::debug!(
                                "[tex-compress] {w}x{h} {} in {:.1} ms ({} -> {} bytes)",
                                bc.name(),
                                started.elapsed().as_secs_f64() * 1e3,
                                pixels.len(),
                                payload
                            );
                            Some((bc, levels, payload))
                        }
                        Err(err) => {
                            log::warn!("[tex-compress] {w}x{h}: {err}; uploading RGBA8");
                            None
                        }
                    }
                }
                Err(reason) => {
                    log::trace!("[tex-compress] {w}x{h} stays RGBA8 ({reason:?})");
                    None
                }
            }
        } else {
            None
        };
        let result = match &upload {
            Some((bc, levels, payload)) => self
                .texture_pool
                .upload_compressed(
                    &self.gpu.device,
                    &self.gpu.queue,
                    *bc,
                    // The policy only compresses sRGB colour textures: colour
                    // blocks go into the sRGB variant of the family.
                    true,
                    w,
                    h,
                    levels,
                )
                .map(|slot| ((*payload) as u64, slot)),
            None => self
                .texture_pool
                .upload(
                    &self.gpu.device,
                    &self.gpu.queue,
                    format,
                    w,
                    h,
                    pixels,
                    max_mips,
                )
                .map(|slot| (pixels.len() as u64, slot)),
        };
        match result {
            Ok((size, slot)) => {
                let kind = match &upload {
                    Some((bc, _, _)) => format!("{format:?} {}", bc.name()),
                    None => format!("{format:?} texture"),
                };
                self.asset_meta.insert(
                    slot.0 as u64,
                    AssetEntry {
                        id: slot.0 as u64,
                        kind: AssetKind::Texture2d,
                        name: format!("{kind} slot {:#x}", slot.0),
                        size,
                        width: Some(w),
                        height: Some(h),
                        layers: Some(1),
                        verts: None,
                        indices: None,
                    },
                );
                slot
            }
            Err(err) => {
                // Bounded degradation: the draw stays valid with the default texture.
                log::error!(
                    "[renderer] {format:?} texture {w}x{h} not uploaded: {err}; drawing with the default texture"
                );
                MeshTexture::WHITE
            }
        }
    }

    /// Rewrite an uploaded slot's pixels in place. Same slot: the identity —
    /// and the filter flag materials carry in it — is untouched, only the
    /// bytes change. A size change retargets the slot's texture (new mip
    /// chain, rebuilt bind groups).
    ///
    /// A slot the upload path stored block-compressed
    /// ([`TexturePool::slot_compressed`]) is re-encoded the same way (BC1/
    /// BC3, full chain) — an in-place RGBA overwrite is impossible there.
    pub(crate) fn rewrite_texture_slot(
        &mut self,
        slot: MeshTexture,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> Result<(), String> {
        if let Some(compressed) = self.texture_pool.slot_compressed(slot) {
            let (_, levels) = tex_compress::compress_rgba_mips(pixels, width, height)
                .map_err(|err| format!("slot {:#x}: {err}", slot.0))?;
            return self
                .texture_pool
                .rewrite_compressed(
                    &self.gpu.device,
                    &self.gpu.queue,
                    slot,
                    compressed,
                    true,
                    width,
                    height,
                    &levels,
                )
                .map_err(|err| format!("slot {:#x}: {err}", slot.0));
        }
        self.texture_pool
            .rewrite_rgba(
                &self.gpu.device,
                &self.gpu.queue,
                slot,
                width,
                height,
                pixels,
            )
            .map_err(|err| format!("slot {:#x}: {err}", slot.0))
    }

    /// Upload a GPU block-compressed texture (pre-baked mip chain, no CPU
    /// decode). `srgb` is the texture's colour space, declared by the
    /// uploader: colour blocks go into the sRGB variant of the compression
    /// family, data blocks into the linear one. Falls back to the default
    /// slot like [`Self::upload_texture`] on a validation error or an
    /// adapter without the compression family.
    pub(crate) fn upload_compressed_texture(
        &mut self,
        format: CompressedFormat,
        srgb: bool,
        image: &deerpunk_engine_common::texture_image::CompressedImage,
    ) -> MeshTexture {
        match self.texture_pool.upload_compressed(
            &self.gpu.device,
            &self.gpu.queue,
            format,
            srgb,
            image.width,
            image.height,
            &image.levels,
        ) {
            Ok(slot) => {
                self.asset_meta.insert(
                    slot.0 as u64,
                    AssetEntry {
                        id: slot.0 as u64,
                        kind: AssetKind::Texture2d,
                        name: format!(
                            "{} {} texture slot {:#x}",
                            image.format.name(),
                            if srgb { "srgb" } else { "linear" },
                            slot.0
                        ),
                        size: image.payload_bytes() as u64,
                        width: Some(image.width),
                        height: Some(image.height),
                        layers: Some(1),
                        verts: None,
                        indices: None,
                    },
                );
                slot
            }
            Err(err) => {
                // Bounded degradation: the draw stays valid with the default texture.
                log::error!(
                    "[renderer] {} {} texture {}x{} not uploaded: {err}; drawing with the default texture",
                    image.format.name(),
                    if srgb { "srgb" } else { "linear" },
                    image.width,
                    image.height
                );
                MeshTexture::WHITE
            }
        }
    }

    /// Textures in the pool (`r_speeds`).
    pub fn texture_count(&self) -> usize {
        self.texture_pool.texture_count()
    }

    /// Release one texture slot for reuse. The caller must guarantee
    /// no live material references the slot (`MaterialStore::release` /
    /// `set_texture` decide that). `false` for the fixed default slots and
    /// unknown or already-released slots.
    pub fn release_texture_slot(&mut self, slot: MeshTexture) -> bool {
        let released = self.texture_pool.release(slot);
        if released && !self.texture_pool.has_camera_textures() {
            self.drop_material_camera_scratch();
        }
        released
    }

    /// `(textures, released slots)` of the texture pool, for `memreport` /
    /// leak diagnostics.
    pub fn texture_pool_stats(&self) -> (usize, usize) {
        let pool = &self.texture_pool;
        (pool.texture_count(), pool.free_count())
    }

    /// `texture_2d` view of one slot's texture, for pipelines that bind a
    /// single texture (particles). `None` when the slot was never uploaded.
    pub(in crate::renderer) fn texture_view(
        &self,
        slot: MeshTexture,
    ) -> Option<&wgpu::TextureView> {
        self.texture_pool.texture_view(slot.0)
    }
}

struct BoundPage {
    group: wgpu::BindGroup,
    views: Vec<wgpu::TextureView>,
}

#[derive(Default)]
pub(crate) struct TextureSet {
    pages: Vec<BoundPage>,
    key: Option<(u64, u64, u64)>,
    occupancy: (u32, u32, u32),
    cookies: [u32; COOKIE_SLOTS as usize],
    cookie_base: u32,
    overflow: bool,
}

impl TextureSet {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn group(&self, page: u32) -> &wgpu::BindGroup {
        &self.pages[page as usize].group
    }

    // A light can affect any material, so its index must agree on every page.
    pub(crate) fn cookie(&self, slot: u32) -> u32 {
        if slot & !FILTER_LINEAR_BIT == 0 {
            return 0;
        }
        self.cookies
            .iter()
            .position(|&raw| raw == slot & !FILTER_LINEAR_BIT)
            .map_or(0, |i| {
                ((self.cookie_base + i as u32) << 16) | (slot & FILTER_LINEAR_BIT)
            })
    }

    fn collect_cookies(&mut self, lights: impl Iterator<Item = u32>) -> bool {
        let mut cookies = [0; COOKIE_SLOTS as usize];
        let mut used = 0;
        let mut overflow = false;
        for slot in lights {
            let raw = slot & !FILTER_LINEAR_BIT;
            if raw == 0 || cookies[..used].contains(&raw) {
                continue;
            }
            if used == cookies.len() {
                overflow = true;
                break;
            }
            cookies[used] = raw;
            used += 1;
        }
        if overflow && !self.overflow {
            log::warn!(
                "[renderer] more than {COOKIE_SLOTS} distinct spotlight cookies; excess lights use white"
            );
        }
        self.overflow = overflow;
        let changed = self.cookies != cookies;
        self.cookies = cookies;
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spotlight_slots_follow_the_camera_and_share_the_page_tail() {
        let mut set = TextureSet {
            cookie_base: 64,
            ..TextureSet::default()
        };
        let a = 200 << 16;
        let b = 1000 << 16;
        let filtered = a | FILTER_LINEAR_BIT;
        assert!(set.collect_cookies([0, a, filtered, b].into_iter()));
        assert_eq!(set.cookie(0), 0);
        assert_eq!(set.cookie(FILTER_LINEAR_BIT), 0);
        assert_eq!(set.cookie(filtered), (64 << 16) | FILTER_LINEAR_BIT);
        assert_eq!(set.cookie(b), 65 << 16);
        assert!(!set.collect_cookies([filtered, b].into_iter()));
        assert!(set.collect_cookies([b].into_iter()));
        assert_eq!(set.cookie(a), 0);
        assert_eq!(set.cookie(b), 64 << 16);
    }
}

impl RenderFeature for TextureSet {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::TEXTURE_SET;

    fn prepare(r: &mut Renderer, ctx: &mut FrameCtx<'_>) {
        let set = &mut r.texture_set;
        let cookies_changed =
            set.collect_cookies(ctx.snapshot.spot_lights.iter().map(|s| s.cookie));
        let key = (
            r.texture_pool.generation(),
            r.material_allocator.generation,
            r.material_allocator.pages_generation(),
        );
        if set.key.is_none_or(|old| old.2 != key.2) {
            set.occupancy = r.material_allocator.page_occupancy();
        }
        let stats = &mut ctx.draw_acc.texture_pages;
        (stats.pages, stats.used, stats.capacity) = set.occupancy;
        if set.key == Some(key) && !cookies_changed {
            return;
        }
        let buffer_changed = set.key.is_none_or(|old| old.1 != key.1);
        let device = &r.gpu.device;
        let size = texture_page_size(device) as usize;
        let partial = device
            .features()
            .contains(wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY);
        // wgpu tracks every supplied view on command-buffer finish, even if
        // thousands of descriptors all point to the same white texture.
        // Cookies must start at the same index on *all* material pages.
        let cookie_count = set.cookies.iter().take_while(|&&slot| slot != 0).count();
        let base = if cookie_count == 0 {
            0
        } else {
            r.material_allocator
                .page_slots()
                .map(<[_]>::len)
                .max()
                .unwrap_or(0)
        };
        debug_assert!(base + cookie_count <= size);
        let moved = set.cookie_base != base as u32;
        set.cookie_base = base as u32;
        let white = r
            .texture_pool
            .texture_view(MeshTexture::WHITE.0)
            .expect("the pool owns the white default for its lifetime");
        let view = |slot| r.texture_pool.texture_view(slot).unwrap_or(white);
        let cookie_views = set.cookies[..cookie_count].iter().copied().map(view);
        let mut slot_views = Vec::new();
        let mut count = 0;
        for (id, slots) in r.material_allocator.page_slots().enumerate() {
            count += 1;
            slot_views.clear();
            slot_views.extend(slots.iter().copied().map(view));
            debug_assert!(slot_views.len() <= size - COOKIE_SLOTS as usize);
            // Compare actual views, not just slot numbers: a resize replaces a view
            // in place. Do not retain thousands of padding handles on large adapters.
            let live_views = slot_views.iter().copied().chain(cookie_views.clone());
            if !buffer_changed
                && !moved
                && set
                    .pages
                    .get(id)
                    .is_some_and(|page| page.views.iter().eq(live_views.clone()))
            {
                continue;
            }
            let views = live_views.cloned().collect();
            if cookie_count != 0 {
                slot_views.resize(base, white);
                slot_views.extend(cookie_views.clone());
            }
            if !partial {
                slot_views.resize(size, white);
            }
            let entries = [
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: r.material_allocator.gpu_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: TEXTURE_SET_TEXTURES_BINDING,
                    resource: wgpu::BindingResource::TextureViewArray(&slot_views),
                },
                wgpu::BindGroupEntry {
                    binding: TEXTURE_SET_SAMPLER_BINDING,
                    resource: wgpu::BindingResource::Sampler(&r.repeat_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: TEXTURE_SET_FILTERED_SAMPLER_BINDING,
                    resource: wgpu::BindingResource::Sampler(&r.linear_sampler),
                },
            ];
            let group = r.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("material texture page"),
                layout: &r.texture_set_bg_layout,
                entries: &entries,
            });
            stats.rebuilds += 1;
            let page = BoundPage { group, views };
            if id == set.pages.len() {
                set.pages.push(page);
            } else {
                set.pages[id] = page;
            }
        }
        set.pages.truncate(count);
        set.key = Some(key);
    }

    fn enabled(_pass: ForwardPass, _r: &Renderer, _ctx: &FrameCtx<'_>) -> bool {
        // No passes: the executor never asks.
        false
    }

    fn encode(
        _pass: ForwardPass,
        _r: &mut Renderer,
        _ctx: &mut FrameCtx<'_>,
        _enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        // No passes: nothing to encode (the token proves the executor called).
    }
}
