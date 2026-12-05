//! Texture set: group 1 shared by every mesh draw of a pass (material SSBO +
//! one texture array per size class, two samplers), and uploads into those
//! arrays.
//!
//! Layout contract: `internal://shaders/inc/material_data.wgsl` (binding 0)
//! and `internal://shaders/inc/texture_set.wgsl` (bindings 1..6).

use deerpunk_engine_common::MeshTexture;

use super::super::Renderer;
use crate::asset_inventory::{AssetEntry, AssetKind};
use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::texture_array::TextureRole;

/// Group 1 bindings, in `internal://shaders/inc/texture_set.wgsl` order.
const TEXTURE_SET_ALBEDO_BINDING: u32 = 1;
const TEXTURE_SET_NORMAL_BINDING: u32 = 2;
const TEXTURE_SET_ORM_BINDING: u32 = 3;
const TEXTURE_SET_SAMPLER_BINDING: u32 = 4;
const TEXTURE_SET_FILTERED_SAMPLER_BINDING: u32 = 5;
const TEXTURE_SET_EMISSIVE_BINDING: u32 = 6;

impl Renderer {
    /// Upload an RGBA8 texture into the albedo arrays. Returns its slot;
    /// [`MeshTexture::WHITE`] (after an error log) when no array can take it.
    pub fn upload_texture(&mut self, pixels: &[u8], w: u32, h: u32) -> MeshTexture {
        self.upload_texture_for(TextureRole::Albedo, pixels, w, h)
    }

    /// [`Self::upload_texture`] into the array of one [`TextureRole`].
    pub(crate) fn upload_texture_for(
        &mut self,
        role: TextureRole,
        pixels: &[u8],
        w: u32,
        h: u32,
    ) -> MeshTexture {
        let pool = &mut self.textures[role as usize];
        match pool.upload(&self.gpu.device, &self.gpu.queue, w, h, pixels) {
            Ok(slot) => {
                self.asset_meta.insert(
                    slot.0 as u64,
                    AssetEntry {
                        id: slot.0 as u64,
                        kind: AssetKind::Texture2d,
                        name: format!("{role:?} texture slot {:#x}", slot.0),
                        size: pixels.len() as u64,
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
                    "[renderer] {role:?} texture {w}x{h} not uploaded: {err}; drawing with the default texture"
                );
                MeshTexture::WHITE
            }
        }
    }

    /// Rewrite an uploaded slot's pixels in place (RGBA8 classes only).
    /// Same size class and layer: the slot identity — and the filter flag
    /// materials carry in it — is untouched, only the bytes change.
    pub(crate) fn rewrite_texture_slot(
        &mut self,
        role: TextureRole,
        slot: MeshTexture,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> Result<(), String> {
        self.textures[role as usize]
            .rewrite_rgba(&self.gpu.queue, slot, width, height, pixels)
            .map_err(|err| format!("{role:?} slot {:#x}: {err}", slot.0))
    }

    /// Upload a GPU block-compressed texture (pre-baked mip chain, no CPU
    /// decode) into the array of one [`TextureRole`]. The colour space
    /// follows the role: the albedo pool is sRGB, normal / ORM pools are
    /// linear — the same ASTC/BC7 blocks serve either. Falls back to the
    /// default slot like [`Self::upload_texture_for`] on a validation error
    /// or an adapter without the compression family.
    pub fn upload_compressed_texture_for(
        &mut self,
        role: TextureRole,
        image: &deerpunk_engine_common::texture_image::CompressedImage,
    ) -> MeshTexture {
        let pool = &mut self.textures[role as usize];
        match pool.upload_compressed(
            &self.gpu.device,
            &self.gpu.queue,
            image.format,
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
                            "{role:?} {} texture slot {:#x}",
                            image.format.name(),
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
                    "[renderer] {role:?} {} texture {}x{} not uploaded: {err}; drawing with the default texture",
                    image.format.name(),
                    image.width,
                    image.height
                );
                MeshTexture::WHITE
            }
        }
    }

    /// `(layers, size classes)` across the three texture arrays (`r_speeds`).
    pub fn texture_array_stats(&self) -> (usize, usize) {
        self.textures
            .iter()
            .fold((0, 0), |(layers, classes), pool| {
                (layers + pool.layer_count(), classes + pool.class_count())
            })
    }

    /// Release one texture slot's layer for reuse. The caller must guarantee
    /// no live material references the slot (`MaterialStore::release` /
    /// `set_texture` decide that). `false` for the white default and unknown
    /// or already-released slots.
    pub fn release_texture_slot(&mut self, role: TextureRole, slot: MeshTexture) -> bool {
        self.textures[role as usize].release_layer(slot)
    }

    /// `(allocated, live, released, classes)` per [`TextureRole`] order
    /// (albedo, normal, ORM, emissive), for `memreport` / leak diagnostics.
    pub fn texture_pool_layers(&self) -> [(usize, usize, usize, usize); 4] {
        let mut out = [(0usize, 0usize, 0usize, 0usize); 4];
        for (i, pool) in self.textures.iter().enumerate() {
            out[i] = (
                pool.layer_count(),
                pool.live_layer_count(),
                pool.released_layer_count(),
                pool.class_count(),
            );
        }
        out
    }

    /// `texture_2d` view of one slot's layer, for pipelines that sample a
    /// single texture (particles). `None` when the slot was never uploaded.
    pub(in crate::renderer) fn texture_layer_view(
        &mut self,
        role: TextureRole,
        slot: MeshTexture,
    ) -> Option<&wgpu::TextureView> {
        self.textures[role as usize].layer_view(slot.0)
    }
}

/// The texture-set provider: the group-1 mesh bind group (material SSBO +
/// one texture array per size class + samplers) and the generation key it
/// was built at. The provider's `prepare` refreshes it after upload prep
/// and publishes it into `FrameCtx::res.texture_set` for the mesh passes.
pub(crate) struct TextureSet {
    bg: Option<wgpu::BindGroup>,
    key: Option<(u64, u64, u64, u64, u64)>,
}

impl TextureSet {
    pub(crate) fn new() -> Self {
        Self { bg: None, key: None }
    }
}

impl RenderFeature for TextureSet {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::TEXTURE_SET;

    fn prepare(r: &mut Renderer, ctx: &mut FrameCtx<'_>) {
        let key = (
            r.textures[0].generation(),
            r.textures[1].generation(),
            r.textures[2].generation(),
            r.textures[3].generation(),
            r.material_allocator.generation,
        );
        if r.texture_set.key != Some(key) {
            // A binding array is one entry whose resource lists every class view.
            let class_views: [Vec<&wgpu::TextureView>; 4] =
                std::array::from_fn(|role| {
                    r.textures[role].array_views(&r.texture_unused_view).collect()
                });
            let entries = [
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: r
                        .material_allocator
                        .gpu_buffer()
                        .as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: TEXTURE_SET_ALBEDO_BINDING,
                    resource: wgpu::BindingResource::TextureViewArray(&class_views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: TEXTURE_SET_NORMAL_BINDING,
                    resource: wgpu::BindingResource::TextureViewArray(&class_views[1]),
                },
                wgpu::BindGroupEntry {
                    binding: TEXTURE_SET_ORM_BINDING,
                    resource: wgpu::BindingResource::TextureViewArray(&class_views[2]),
                },
                wgpu::BindGroupEntry {
                    binding: TEXTURE_SET_SAMPLER_BINDING,
                    resource: wgpu::BindingResource::Sampler(&r.repeat_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: TEXTURE_SET_FILTERED_SAMPLER_BINDING,
                    resource: wgpu::BindingResource::Sampler(&r.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: TEXTURE_SET_EMISSIVE_BINDING,
                    resource: wgpu::BindingResource::TextureViewArray(&class_views[3]),
                },
            ];
            r.texture_set.bg = Some(r.gpu.device.create_bind_group(
                &wgpu::BindGroupDescriptor {
                    label: Some("texture set bg"),
                    layout: &r.texture_set_bg_layout,
                    entries: &entries,
                },
            ));
            r.texture_set.key = Some(key);
            // Recreated arrays dropped the layer views those bind groups
            // hold (the particle feature consumes this through the frame
            // slots and clears its cache).
            ctx.res.texture_arrays_rebuilt = true;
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
