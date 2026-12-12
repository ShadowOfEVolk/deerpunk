//! Texture set: group 1 shared by every mesh draw of a pass (material SSBO +
//! one flat binding array of pool textures, two samplers), and uploads into
//! the pool behind it.
//!
//! Layout contract: `internal://shaders/inc/material_data.wgsl` (binding 0)
//! and `internal://shaders/inc/texture_set.wgsl` (bindings 1..3).

use deerpunk_engine_common::texture_image::CompressedFormat;
use deerpunk_engine_common::MeshTexture;

use super::super::Renderer;
use crate::asset_inventory::{AssetEntry, AssetKind};
use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::tex_compress;
use crate::texture_pool::COLOR_TEX_FORMAT;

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
        self.texture_pool.release(slot)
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

/// The texture-set provider: the group-1 mesh bind group (material SSBO +
/// one flat binding array of pool textures + samplers) and the generation
/// key it was built at. The provider's `prepare` refreshes it after upload
/// prep and publishes it into `FrameCtx::res.texture_set` for the mesh
/// passes.
pub(crate) struct TextureSet {
    bg: Option<wgpu::BindGroup>,
    key: Option<(u64, u64)>,
}

impl TextureSet {
    pub(crate) fn new() -> Self {
        Self {
            bg: None,
            key: None,
        }
    }
}

impl RenderFeature for TextureSet {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::TEXTURE_SET;

    fn prepare(r: &mut Renderer, ctx: &mut FrameCtx<'_>) {
        let key = (r.texture_pool.generation(), r.material_allocator.generation);
        if r.texture_set.key != Some(key) {
            // A binding array is one entry whose resource lists every pool view.
            let slot_views: Vec<&wgpu::TextureView> =
                r.texture_pool.array_views(&r.texture_unused_view).collect();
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
            r.texture_set.bg = Some(r.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("texture set bg"),
                layout: &r.texture_set_bg_layout,
                entries: &entries,
            }));
            r.texture_set.key = Some(key);
            // Recreated pool textures dropped the views those bind groups
            // hold (the particle feature consumes this through the frame
            // slots and clears its cache).
            ctx.res.texture_pool_rebuilt = true;
        }
        ctx.res.texture_set = r.texture_set.bg.clone();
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
