//! Scene upload prep: resolve slots' meshes, sync dirty rows, rebuild the
//! group 0 bind groups and plan the frame's draw groups.

use deerpunk_engine_common::material::{ShaderId, VertexLayoutSpec};
use deerpunk_engine_common::resource::mesh_handle::MeshHandle;

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::gpu_scene::{SceneSlot, SHADER_TERRAIN_SPLAT};
use crate::render_graph::ForwardPass;
use crate::render_profile::lap_ms;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::renderer::features::gpu_cull::ring_index;
use crate::renderer::{Renderer, SceneUploadStats, FRAME_RING_SLOTS};
use std::collections::HashSet;
use std::sync::{LazyLock, Mutex};

use crate::mesh_vertex_pack::VertexStrideMismatch;

macro_rules! render_scope {
    ($label:literal) => {
        #[cfg(any(feature = "tracy", profiler_recorder))]
        let _render_profile =
            crate::profile_active().then(|| crate::gamelib_profile::zone_scope($label));
    };
}

/// Vertex layout a slot's mesh is uploaded with: the registry shader's
/// `#@vertex` spec, or the plain position/normal/uv layout for the built-in
/// terrain splat pass (its shader id is the sentinel, not a registry entry).
/// `None` for an unregistered shader or a non-mesh one: such a slot never resolves.
fn slot_vertex_layout(ctx: &FrameCtx<'_>, shader_id: ShaderId) -> Option<VertexLayoutSpec> {
    if shader_id == SHADER_TERRAIN_SPLAT {
        return Some(VertexLayoutSpec::legacy_basic());
    }
    ctx.shaders
        .get(shader_id)
        .and_then(|def| def.mesh_vertex_layout().cloned())
}

/// Stride mismatches already logged: one line per shader and mesh stride, so a
/// slot that stays unresolved does not spam the log every frame.
static REPORTED_STRIDE_MISMATCHES: LazyLock<Mutex<HashSet<(ShaderId, u32)>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

/// `mesh_for_draw` refused the mesh: it is packed with a stride the shader's
/// `#@vertex` line does not declare. The mesh is not drawn.
fn report_vertex_stride_mismatch(
    ctx: &FrameCtx<'_>,
    mesh: MeshHandle,
    shader_id: ShaderId,
    err: VertexStrideMismatch,
) {
    let path = ctx
        .shaders
        .get(shader_id)
        .map_or("<unregistered shader>", |def| def.path.as_str());
    let first = REPORTED_STRIDE_MISMATCHES
        .lock()
        .map(|mut seen| seen.insert((shader_id, err.mesh_vertex_size)))
        .unwrap_or(true);
    if first {
        log::error!(
            "[render] mesh handle idx={} is packed with vertex_size {} but shader '{path}' declares #@vertex stride {}: the mesh is not drawn",
            mesh.idx(),
            err.mesh_vertex_size,
            err.shader_stride
        );
    }
}

impl Renderer {
    /// First GPU resolution of every live slot whose mesh was never resolved.
    /// Entries whose shader is not registered are skipped (no vertex layout).
    fn resolve_unresolved_slots(&mut self, ctx: &mut FrameCtx<'_>) {
        render_scope!("render/resolve_scene_slots");
        let slots: Vec<SceneSlot> = self
            .scene
            .live_slots()
            .filter(|&slot| self.scene.entry(slot).gpu_handle.is_none())
            .collect();
        for slot in slots {
            let entry = self.scene.entry(slot);
            let Some(layout) = slot_vertex_layout(ctx, entry.shader_id) else {
                continue;
            };
            let mesh = entry.mesh;
            let shader_id = entry.shader_id;
            let handle = match self.mesh_for_draw(&mesh, &layout) {
                Ok(handle) => handle,
                Err(err) => {
                    report_vertex_stride_mismatch(ctx, mesh, shader_id, err);
                    continue;
                }
            };
            self.scene.resolve(slot, handle);
        }
    }

    /// Upload dirty scene rows and rebuild the group 0 bind groups after the
    /// scene buffers were (re)created.
    pub(in crate::renderer) fn scene_sync_and_bind(&mut self) {
        self.scene.sync_gpu(&self.gpu.device, &self.gpu.queue);
        let generation = self.scene.generation();
        if self.mesh_globals_bgs_generation != generation {
            for i in 0..FRAME_RING_SLOTS {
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
            // Shadow casters read the same meta rows through their own group
            // 0: scene meta + the cascade's light view uniform (see
            // `renderer/features/shadow.rs`).
            for slot in 0..self.shadow_view_bufs.len() {
                let meta = self.scene.meta_buffer();
                let view = &self.shadow_view_bufs[slot];
                let bg = self
                    .gpu
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("shadow globals bg"),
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
                                resource: view.as_entire_binding(),
                            },
                        ],
                    });
                self.shadow_globals_bgs[slot] = Some(bg);
            }
            // Skinned bind groups embed the scene meta buffer; rebuild on demand.
            self.skinned_mesh_globals_bgs.clear();
            self.skinned_shadow_globals_bgs.clear();
            self.mesh_globals_bgs_generation = generation;
        }
    }

    /// Handles whose GPU slot is missing or whose `gpu_revision` moved. Fills
    /// the caller-owned scratch; the per-item `mesh_needs_gpu_upload` checks are
    /// spanned by the `render/get_meshes_to_upload` zone only.
    fn get_meshes_to_upload_into(
        &mut self,
        ids: &mut Vec<(MeshHandle, ShaderId)>,
        to_upload: &mut Vec<(MeshHandle, ShaderId)>,
    ) {
        render_scope!("render/get_meshes_to_upload");
        self.scene_mesh_ids_into(ids);
        to_upload.clear();
        for (mesh, shader_id) in ids.drain(..) {
            if self.mesh_needs_gpu_upload(mesh) {
                to_upload.push((mesh, shader_id));
            } else {
                self.frame_mesh_gpu_cached += 1;
            }
        }
    }

    /// Unique registry handles referenced by the scene's slots.
    ///
    /// Chunk face splits repeat the same handle. The id list is deduped with epoch
    /// marks (no hashing, no per-frame allocation) into the caller-owned scratch.
    /// Visibility is the GPU cull's job, so every live slot's mesh must be on
    /// the GPU — the cull may make any of it visible.
    fn scene_mesh_ids_into(&mut self, ids: &mut Vec<(MeshHandle, ShaderId)>) {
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
    }

    /// Upload scene meshes before the mesh pass; re-resolve their slots when
    /// a mesh re-uploaded into a new GPU region. Re-uploads when `gpu_revision` moves.
    pub(in crate::renderer) fn prepare_mesh_uploads(&mut self, ctx: &mut FrameCtx<'_>) {
        let mut ids = std::mem::take(&mut self.visible_ids_scratch);
        let mut to_upload = std::mem::take(&mut self.upload_list_scratch);
        self.get_meshes_to_upload_into(&mut ids, &mut to_upload);
        // Registry mesh → fresh GPU region for the meshes uploaded this pass.
        let mut fresh: Vec<(MeshHandle, crate::mesh_allocator::MeshHandle)> = Vec::new();
        for (mesh, shader_id) in to_upload.drain(..) {
            let Some(layout) = slot_vertex_layout(ctx, shader_id) else {
                continue;
            };
            let handle = match self.mesh_for_draw(&mesh, &layout) {
                Ok(handle) => handle,
                Err(err) => {
                    report_vertex_stride_mismatch(ctx, mesh, shader_id, err);
                    continue;
                }
            };
            fresh.push((mesh, handle));
        }
        if !fresh.is_empty() {
            // Slots referencing a re-uploaded mesh still point at the old
            // region; re-resolve them (resolve is a no-op when unchanged).
            for slot in 0..self.scene.slot_high_water() {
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

    pub(crate) fn upload_prep_pass(&mut self, ctx: &mut FrameCtx<'_>) {
        if !self.upload_prepped {
            self.upload_prepped = true;
            // a. Resolve every live slot that has no GPU handle yet.
            self.resolve_unresolved_slots(ctx);
            // b. Record what this sync uploads, then upload it.
            let (dirty_meta, dirty_geo) = self.scene.dirty_bytes();
            self.scene_upload_stats = SceneUploadStats {
                slots: self.scene.slot_count() as u32,
                meta_bytes: dirty_meta,
                geo_bytes: dirty_geo,
            };
            self.scene_sync_and_bind();
            self.upload_sprites(ctx.snapshot);
            let _ = lap_ms(ctx.lap);
            self.material_allocator.flush(&self.gpu.queue);
            let _ = lap_ms(ctx.lap);
        }
        self.prepare_mesh_uploads(ctx);
        // A re-uploaded mesh re-resolved a slot after the sync above; flush the
        // geo rows now so this frame's indirect commands are exact.
        let (dirty_meta, dirty_geo) = self.scene.dirty_bytes();
        if dirty_meta != 0 || dirty_geo != 0 {
            self.scene_sync_and_bind();
        }
        // One-shot post-mortem when the cull's death detector fired: copy the
        // primary camera's arena + the scene arrays and log a CPU-vs-GPU
        // comparison (the render-death black-frames diagnosis).
        if self.gpu_cull.take_death_alarm() {
            let slot = ring_index(0, self.frame_ring());
            self.gpu_cull.debug_dump(&self.scene, slot, "cull death");
        }
        // The per-frame draw plan over the geos is built by the GPU-cull
        // provider's `prepare`, which runs right after this pass in the
        // registry (same order as when this body built it last).
    }

    /// Scene rows whose sync the provider plan build queues afterwards.
    pub(crate) fn sync_dirty_scene(&mut self) {
        let (dirty_meta, dirty_geo) = self.scene.dirty_bytes();
        if dirty_meta != 0 || dirty_geo != 0 {
            self.scene_sync_and_bind();
        }
    }
}

/// The upload-prep feature. Its state is the renderer's scene-upload
/// machinery (scene storage, sprite atlas, mesh uploads) — shared
/// infrastructure every mesh pass reads back.
pub(crate) struct Prep;

impl RenderFeature for Prep {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::PREP;

    fn enabled(_pass: ForwardPass, _r: &Renderer, _ctx: &FrameCtx<'_>) -> bool {
        // First pass of every camera, unconditional.
        true
    }

    fn encode(
        pass: ForwardPass,
        r: &mut Renderer,
        ctx: &mut FrameCtx<'_>,
        _enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        debug_assert_eq!(pass, ForwardPass::UploadPrep);
        r.upload_prep_pass(ctx);
    }
}
