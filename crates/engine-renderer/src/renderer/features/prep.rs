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
use crate::renderer::features::gpu_cull::CAMERA_ARENAS;
use crate::renderer::{Renderer, SceneUploadStats};
use std::collections::{HashMap, HashSet};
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

/// Stale scene handles already logged: one line per packed handle, so a slot
/// that stays unresolved does not spam the log every frame.
static REPORTED_STALE_SCENE_MESHES: LazyLock<Mutex<HashSet<usize>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

/// The scene slot holds a mesh handle the registry no longer knows (freed
/// slot + generation bump) — the slot is left unresolved and draws nothing.
fn report_stale_scene_mesh(mesh: MeshHandle) {
    let first = REPORTED_STALE_SCENE_MESHES
        .lock()
        .map(|mut seen| seen.insert(mesh.0))
        .unwrap_or(true);
    if first {
        log::warn!(
            "[render] scene slot holds a stale mesh handle idx={} gen={}: not resolved, the mesh is not drawn",
            mesh.idx(),
            mesh.gen()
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
            // A handle freed while the scene still held its packed value
            // (recycled slot, generation bumped) can never resolve: skip it
            // instead of panicking in `mesh_for_draw`. The slot stays
            // unresolved; the component setter logged the staleness.
            if self.registry_mesh_opt(mesh).is_none() {
                report_stale_scene_mesh(mesh);
                continue;
            }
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
            // One group 0 per (camera, ring): each binds that slot's mesh
            // view buffer (see `prepare_mesh_frame`).
            for i in 0..CAMERA_ARENAS {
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
            // 0. Slab batches upload first: every member's region exists
            //    before slot resolution, so each slot below cache-hits into
            //    its slice of the shared slab instead of uploading its mesh
            //    one `allocate` at a time.
            self.process_pending_slab_batches(ctx);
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
        // One-shot post-mortem when the cull's death detector fired: copy that
        // arena + the scene arrays and log a CPU-vs-GPU comparison (the
        // render-death black-frames diagnosis). The slot is the readback's
        // ring, not the current frame's — the copy must show the arena whose
        // stats tripped the alarm.
        if let Some(slot) = self.gpu_cull.take_death_alarm() {
            self.gpu_cull.debug_dump(&self.scene, slot, "cull death");
        }
        // The per-frame draw plan over the geos is built by the GPU-cull
        // provider's `prepare`, which runs right after this pass in the
        // registry (same order as when this body built it last).
    }

    /// Scene rows whose sync the provider plan queues afterwards.
    pub(crate) fn sync_dirty_scene(&mut self) {
        let (dirty_meta, dirty_geo) = self.scene.dirty_bytes();
        if dirty_meta != 0 || dirty_geo != 0 {
            self.scene_sync_and_bind();
        }
    }

    /// One slab allocation per pending batch (`v1:mesh:create_packed_batch`).
    ///
    /// Runs once per frame before slot resolution: every member of the batch
    /// uploads as ONE vertex+index allocation — the BSP map's whole brush
    /// geometry lands in a single slab — and each member's draw then slices
    /// its own sub-range. Members without an entity yet (brush submodels
    /// waiting for their replicated owner) upload too: the GPU pool keeps an
    /// ownerless slot (`refs` 0) until the first `mesh_retain` adopts it.
    ///
    /// The vertex layout comes from the first scene slot whose mesh belongs
    /// to the batch (all of a map's brush shaders declare the same
    /// `#@vertex` spec); until such a slot exists the batch stays pending and
    /// retries next frame. `mesh_for_draw` itself is untouched: after this
    /// pass every member cache-hits, and non-batched meshes keep the exact
    /// single-mesh upload path.
    fn process_pending_slab_batches(&mut self, ctx: &mut FrameCtx<'_>) {
        if self.slab_batches.is_empty() {
            return;
        }
        render_scope!("render/slab_batches");
        // Slot → shader layout map (read-only scene walk). Only batches with
        // a resolvable layout are processed; the rest stay pending.
        let mut slot_shader: HashMap<MeshHandle, ShaderId> = HashMap::new();
        for slot in self.scene.live_slots() {
            let entry = self.scene.entry(slot);
            slot_shader.entry(entry.mesh).or_insert(entry.shader_id);
        }
        // Owned snapshot of keys: the map is mutated inside the loop.
        let batch_ids: Vec<u64> = self.slab_batches.keys().copied().collect();
        for batch_id in batch_ids {
            let Some(pending) = self.slab_batches.get(&batch_id) else {
                continue;
            };
            // Alive, prepacked members with a known batch layout. Stale
            // handles (mesh freed before the batch ever drew) drop out.
            let alive: Vec<MeshHandle> = pending
                .iter()
                .copied()
                .filter(|h| {
                    self.registry_mesh_opt(*h)
                        .is_some_and(|m| m.uses_prepacked_vertices() && m.vertex_size > 0)
                })
                .collect();
            if alive.is_empty() {
                self.slab_batches.remove(&batch_id);
                continue;
            }
            let Some(spec) = alive.iter().find_map(|m| {
                slot_shader
                    .get(m)
                    .and_then(|&sid| slot_vertex_layout(ctx, sid))
            }) else {
                continue; // no slot owns a batch member yet — retry next frame
            };
            let layout_key = spec.layout_key();
            // Pass 1 — plan + prune (mutable registry/GPU-pool bookkeeping).
            // (mesh handle, content_id, gpu_revision, allocator_id)
            let mut plan: Vec<(MeshHandle, u64, u64, u32)> = Vec::new();
            for &m in &alive {
                let mesh = self.registry_mesh_opt(m).expect("checked alive above");
                if mesh.vertex_size != spec.stride || mesh.indices.is_empty() {
                    continue; // stride mismatch / no indices: the per-mesh path reports or draws it
                }
                let (content_id, revision, allocator_id) =
                    (mesh.content_id(), mesh.gpu_revision, mesh.allocator_id);
                self.free_stale_mesh_uploads(content_id, revision);
                if !self.mesh_gpu.needs_upload(content_id, layout_key, revision) {
                    continue; // already on the GPU (another batch pass or update)
                }
                plan.push((m, content_id, revision, allocator_id));
            }
            if plan.is_empty() {
                // Everything already uploaded or dropped: batch complete.
                self.slab_batches.remove(&batch_id);
                continue;
            }
            // Pass 2 — build the merged blobs (immutable registry reads).
            let mut merged_v: Vec<u8> = Vec::new();
            let mut merged_i: Vec<u32> = Vec::new();
            let mut layout: Vec<(u32, u32)> = Vec::new();
            for &(m, _, _, _) in &plan {
                let mesh = self
                    .registry_mesh_opt(m)
                    .expect("registry unchanged this frame");
                merged_v.extend_from_slice(&mesh.vertex_bytes);
                merged_i.extend_from_slice(&mesh.indices);
                layout.push((
                    mesh.vertex_bytes.len() as u32 / spec.stride,
                    mesh.indices.len() as u32,
                ));
            }
            let allocator_id = plan[0].3;
            assert!(
                plan.iter().all(|&(_, _, _, a)| a == allocator_id),
                "slab batch {batch_id} mixes mesh allocators; split it per allocator"
            );
            let handles = self.allocate_and_upload_slab(
                allocator_id,
                &layout,
                &merged_v,
                &merged_i,
                spec.stride,
            );
            if handles.iter().any(|h| !h.is_valid()) {
                log::error!(
                    "[render] mesh slab batch {batch_id}: allocator refused a {}-sub-mesh layout; \
                     falling back to per-mesh uploads",
                    layout.len()
                );
                self.slab_batches.remove(&batch_id);
                continue;
            }
            let (total_v, total_i): (u32, u32) = layout
                .iter()
                .fold((0, 0), |(v, i), &(dv, di)| (v + dv, i + di));
            for (i, (mesh, content_id, revision, _)) in plan.iter().copied().enumerate() {
                let handle = handles[i];
                // Ownerless members (brush submodels before their entity
                // spawns) get an refs-0 slot the first `mesh_retain` adopts.
                if !self.mesh_gpu.is_retained(content_id) {
                    self.mesh_gpu.ensure_slot(content_id, allocator_id);
                }
                self.mesh_gpu
                    .set_uploaded(content_id, layout_key, handle, revision);
                let revision_key = self.mesh_revision(mesh);
                self.note_mesh_revision_uploaded(mesh, revision_key);
                self.record_mesh_asset_upload(handle, content_id);
                self.frame_mesh_gpu_uploads += 1;
            }
            self.slab_batches.remove(&batch_id);
            let kib = (total_v as u64 * spec.stride as u64 + total_i as u64 * 4) / 1024;
            log::info!(
                "[render] mesh slab: batch {batch_id} → {} sub-meshes, {} verts, {} indices, \
                 {kib} KiB in one vertex+index allocation (buffer {})",
                layout.len(),
                total_v,
                total_i,
                handles[0].buffer_id
            );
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
