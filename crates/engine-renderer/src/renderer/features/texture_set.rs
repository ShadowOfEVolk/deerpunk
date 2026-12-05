//! Texture set: group 1 shared by every mesh draw of a pass (material SSBO +
//! one texture array per size class, two samplers), and uploads into those
//! arrays.
//!
//! Layout contract: `internal://shaders/inc/material_data.wgsl` (binding 0)
//! and `internal://shaders/inc/texture_set.wgsl` (bindings 1..6).

use deerpunk_engine_common::MeshTexture;

use super::super::Renderer;
use crate::asset_inventory::{AssetEntry, AssetKind};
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

    /// Pass-constant group 1 for mesh passes: material SSBO + texture arrays +
    /// sampler, shared by every draw of the pass. Valid until an array or the
    /// material SSBO is recreated (then [`Self::ensure_texture_set_bind_group`]
    /// rebuilds it before the next mesh pass).
    pub(in crate::renderer) fn texture_set_bind_group(&self) -> &wgpu::BindGroup {
        self.texture_set_bg.as_ref().expect(
            "texture set bind group missing: the upload_prep pass must run before the mesh pass",
        )
    }

    /// Rebuild the texture set bind group when an array texture or the
    /// material SSBO was recreated since the last build.
    pub(in crate::renderer) fn ensure_texture_set_bind_group(&mut self) {
        let key = (
            self.textures[0].generation(),
            self.textures[1].generation(),
            self.textures[2].generation(),
            self.textures[3].generation(),
            self.material_allocator.generation,
        );
        if self.texture_set_key == Some(key) {
            return;
        }
        // A binding array is one entry whose resource lists every class view.
        let class_views: [Vec<&wgpu::TextureView>; 4] = std::array::from_fn(|role| {
            self.textures[role]
                .array_views(&self.texture_unused_view)
                .collect()
        });
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: self.material_allocator.gpu_buffer().as_entire_binding(),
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
                resource: wgpu::BindingResource::Sampler(&self.repeat_sampler),
            },
            wgpu::BindGroupEntry {
                binding: TEXTURE_SET_FILTERED_SAMPLER_BINDING,
                resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
            },
            wgpu::BindGroupEntry {
                binding: TEXTURE_SET_EMISSIVE_BINDING,
                resource: wgpu::BindingResource::TextureViewArray(&class_views[3]),
            },
        ];
        self.texture_set_bg = Some(
            self.gpu
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("texture set bg"),
                    layout: &self.texture_set_bg_layout,
                    entries: &entries,
                }),
        );
        self.texture_set_key = Some(key);
        // Recreated arrays dropped the layer views those bind groups hold.
        self.particle_texture_bgs.clear();
    }
}
