//! Auto-split from `encode_frame` (frame graph pass).

use deerpunk_engine_common::material::ShaderId;
use deerpunk_engine_common::resource::mesh_handle::MeshHandle;

use crate::draw_list::SkinnedDrawListView;
use crate::frame::context::FrameCtx;
use crate::gpu_scene::{SceneGeoGpu, SceneMetaGpu, SceneRecord, SceneSlot, SCENE_FLAG_TRANSPARENT};
use crate::render_profile::lap_ms;
use crate::renderer::{Renderer, SceneUploadStats, FRAME_UNIFORM_RING};
use crate::snapshot::SkinnedMeshDraw;

macro_rules! render_scope {
    ($label:literal) => {
        #[cfg(any(feature = "tracy", feature = "puffin"))]
        let _render_profile =
            crate::profile_active().then(|| crate::gamelib_profile::zone_scope($label));
    };
}

impl Renderer {
    /// Push this frame's skinned draws as transient scene slots (`j → slot`).
    /// They come once the cull ran; `GpuScene::begin_frame` drops them at frame start.
    fn push_skinned_slots(&mut self, ctx: &mut FrameCtx<'_>) {
        render_scope!("render/push_skinned_slots");
        self.skinned_slots.clear();
        let skinned = SkinnedDrawListView::new(ctx.snapshot, ctx.geometry);
        for j in 0..skinned.len() {
            let sd: &SkinnedMeshDraw = skinned.get(j);
            let transparent = ctx
                .shaders
                .get(sd.shader_id)
                .is_some_and(|def| def.mesh_transparent());
            let rec = SceneRecord {
                mesh: sd.mesh,
                shader_id: sd.shader_id,
                material_id: sd.material_id,
                uniform_aux: 0,
                layer_mask: sd.layer_mask,
                model: sd.model_mat,
                bounds: sd.world_bounds,
                entity_id: sd.entity_id,
                flags: if transparent {
                    SCENE_FLAG_TRANSPARENT
                } else {
                    0
                },
                bins: &[],
            };
            let slot = self.scene.push_transient(rec);
            self.skinned_slots.push(slot);
        }
    }

    /// First GPU resolution of every live slot whose mesh was never resolved.
    /// Entries whose shader is not registered are skipped (no vertex layout).
    fn resolve_unresolved_slots(&mut self, ctx: &mut FrameCtx<'_>) {
        render_scope!("render/resolve_scene_slots");
        let slots: Vec<SceneSlot> = self
            .scene
            .live_slots()
            .chain(self.scene.transient_slots())
            .filter(|&slot| self.scene.entry(slot).gpu_handle.is_none())
            .collect();
        for slot in slots {
            let entry = self.scene.entry(slot);
            let Some(shader) = ctx.shaders.get(entry.shader_id) else {
                continue;
            };
            let mesh = entry.mesh;
            let layout = shader.mesh_vertex_layout();
            let handle = self.mesh_for_draw(&mesh, layout);
            self.scene.resolve(slot, handle);
        }
    }

    /// Upload dirty scene rows and rebuild the group 0 bind groups after the
    /// scene buffers were (re)created.
    fn scene_sync_and_bind(&mut self) {
        self.scene.sync_gpu(&self.gpu.device, &self.gpu.queue);
        let generation = self.scene.generation();
        if self.mesh_globals_bgs_generation != generation {
            for i in 0..FRAME_UNIFORM_RING {
                let meta = self.scene.meta_buffer();
                let mesh_view = &self.mesh_view_bufs[i];
                let bg = self
                    .gpu
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("mesh globals bg"),
                        layout: &self.mesh_globals_bg_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: meta,
                                    offset: 0,
                                    size: None,
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: mesh_view.as_entire_binding(),
                            },
                        ],
                    });
                self.mesh_globals_bgs[i] = Some(bg);
            }
            // Skinned bind groups embed the scene meta buffer; rebuild on demand.
            self.skinned_mesh_globals_bgs.clear();
            self.mesh_globals_bgs_generation = generation;
        }
    }

    /// Handles whose GPU slot is missing or whose `gpu_revision` moved. Fills
    /// the caller-owned scratch; the per-item `mesh_needs_gpu_upload` checks are
    /// spanned by the `render/get_meshes_to_upload` zone only.
    fn get_meshes_to_upload_into(
        &mut self,
        ctx: &FrameCtx<'_>,
        ids: &mut Vec<(MeshHandle, ShaderId)>,
        to_upload: &mut Vec<(MeshHandle, ShaderId)>,
    ) {
        render_scope!("render/get_meshes_to_upload");
        self.scene_mesh_ids_into(ctx, ids);
        to_upload.clear();
        for (mesh, shader_id) in ids.drain(..) {
            if self.mesh_needs_gpu_upload(mesh) {
                to_upload.push((mesh, shader_id));
            } else {
                self.frame_mesh_gpu_cached += 1;
            }
        }
    }

    /// Unique registry handles referenced by the persistent scene and this
    /// frame's skinned draws.
    ///
    /// Chunk face splits repeat the same handle. The id list is deduped with epoch
    /// marks (no hashing, no per-frame allocation) into the caller-owned scratch.
    /// Visibility is the GPU cull's job, so every live slot's mesh must be on
    /// the GPU — the cull may make any of it visible.
    fn scene_mesh_ids_into(&mut self, ctx: &FrameCtx<'_>, ids: &mut Vec<(MeshHandle, ShaderId)>) {
        render_scope!("render/scene_mesh_ids");
        ids.clear();
        self.visible_seen_epoch += 1;
        let epoch = self.visible_seen_epoch;
        let marks = &mut self.visible_seen_marks;
        for slot in self.scene.live_slots() {
            let entry = self.scene.entry(slot);
            let idx = entry.mesh.idx() as usize;
            if marks.len() <= idx {
                marks.resize(idx + 1, 0);
            }
            if marks[idx] != epoch {
                marks[idx] = epoch;
                ids.push((entry.mesh, entry.shader_id));
            }
        }
        let skinned = SkinnedDrawListView::new(ctx.snapshot, ctx.geometry);
        for j in 0..skinned.len() {
            let sd = skinned.get(j);
            let idx = sd.mesh.idx() as usize;
            if marks.len() <= idx {
                marks.resize(idx + 1, 0);
            }
            if marks[idx] != epoch {
                marks[idx] = epoch;
                ids.push((sd.mesh, sd.shader_id));
            }
        }
    }

    /// Upload scene meshes before the mesh pass; re-resolve their slots when
    /// a mesh re-uploaded into a new GPU region. Re-uploads when `gpu_revision` moves.
    pub(in crate::renderer) fn prepare_mesh_uploads(&mut self, ctx: &mut FrameCtx<'_>) {
        let mut ids = std::mem::take(&mut self.visible_ids_scratch);
        let mut to_upload = std::mem::take(&mut self.upload_list_scratch);
        self.get_meshes_to_upload_into(ctx, &mut ids, &mut to_upload);
        // Registry mesh → fresh GPU region for the meshes uploaded this pass.
        let mut fresh: Vec<(MeshHandle, crate::mesh_allocator::MeshHandle)> = Vec::new();
        for (mesh, shader_id) in to_upload.drain(..) {
            let Some(shader) = ctx.shaders.get(shader_id) else {
                continue;
            };
            let handle = self.mesh_for_draw(&mesh, shader.mesh_vertex_layout());
            fresh.push((mesh, handle));
        }
        if !fresh.is_empty() {
            // Slots referencing a re-uploaded mesh still point at the old
            // region; re-resolve them (resolve is a no-op when unchanged).
            for slot in 0..self.scene.transient_base() {
                if !self.scene.is_live(slot) {
                    continue;
                }
                let entry = self.scene.entry(slot);
                let Some((_, handle)) = fresh.iter().find(|(mesh, _)| *mesh == entry.mesh) else {
                    continue;
                };
                if entry.gpu_handle != Some(*handle) {
                    self.scene.resolve(slot, *handle);
                }
            }
        }
        self.upload_list_scratch = to_upload;
        self.visible_ids_scratch = ids;
        ctx.prof.mesh_gpu_uploads = self.frame_mesh_gpu_uploads;
    }

    pub(crate) fn pass_upload_prep(&mut self, ctx: &mut FrameCtx<'_>) {
        if !self.upload_prepped {
            self.upload_prepped = true;
            // a. This frame's skinned draws become transient scene slots.
            self.push_skinned_slots(ctx);
            // b. Resolve every live slot that has no GPU handle yet.
            self.resolve_unresolved_slots(ctx);
            // c. Record what this sync uploads, then upload it.
            let (dirty_meta, dirty_geo) = self.scene.dirty_bytes();
            let transient = self.scene.transient_slots().len() as u32;
            self.scene_upload_stats = SceneUploadStats {
                slots: self.scene.slot_count() as u32,
                transient,
                meta_bytes: dirty_meta + transient as usize * size_of::<SceneMetaGpu>(),
                geo_bytes: dirty_geo + transient as usize * size_of::<SceneGeoGpu>(),
            };
            self.scene_sync_and_bind();
            self.upload_sprites(ctx.snapshot);
            let _ = lap_ms(ctx.lap);
            self.material_allocator.flush(&self.gpu.queue);
            self.ensure_texture_set_bind_group();
            let _ = lap_ms(ctx.lap);
        }
        self.prepare_mesh_uploads(ctx);
        // A re-uploaded mesh re-resolved a slot after the sync above; flush the
        // geo rows now so this frame's indirect commands are exact.
        let (dirty_meta, dirty_geo) = self.scene.dirty_bytes();
        if dirty_meta != 0 || dirty_geo != 0 {
            self.scene_sync_and_bind();
        }
        // Per-frame draw plan over the persistent geos. A rebuild writes each
        // geo's command index into the mirror; sync it so the GPU `scene_geo`
        // array matches the plan before this camera's cull dispatch. Stable
        // scenes reuse the plan and queue nothing (the sync is then a no-op).
        self.cull_groups.build(&mut self.scene);
        self.scene_sync_and_bind();
    }
}
