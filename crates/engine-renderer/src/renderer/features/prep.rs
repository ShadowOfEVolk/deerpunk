//! Scene upload prep: resolve slots' meshes, sync dirty rows, rebuild the
//! group 0 bind groups and plan the frame's draw groups.

use deerpunk_engine_common::material::{ShaderId, VertexLayoutSpec};
use deerpunk_engine_common::resource::mesh_handle::MeshHandle;

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::gpu_scene::{SceneBin, SceneSlot, SHADER_TERRAIN_SPLAT};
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

/// Mixed-layout meshes already rejected: one line per content id, so a
/// malformed mesh does not spam the log every frame.
static REPORTED_MIXED_MESH_REJECTS: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

/// A mixed multimesh's group streams failed the layout contract — log once
/// per content id and leave the slot unresolved (draws nothing).
fn report_mixed_mesh_reject(content_id: u64, reason: impl std::fmt::Display) {
    let first = REPORTED_MIXED_MESH_REJECTS
        .lock()
        .map(|mut seen| seen.insert(content_id))
        .unwrap_or(true);
    if first {
        log::error!(
            "[render] mixed multimesh mesh content_id={content_id} rejected: {reason}; the slot is not drawn"
        );
    }
}

/// One-shot validation of a mixed multimesh's group streams against the
/// storage quantum. Runs at resolution (slot insert or mesh re-upload) —
/// never per frame. Checks that
/// - the quantum divides the padded vertex blob and every group's shader
///   stride divides the quantum (the pool base is then a multiple of each
///   stride, so `base_vertex` stays integral),
/// - each group's vertex offset lies strictly inside the blob and is aligned
///   to its stride, and its stream (`off..next strictly greater off`, or
///   `off..blob end`) provides `floor(stream_bytes / stride)` vertices —
///   trailing partial strides (pad bytes) between streams are legal. Streams
///   may repeat an offset (several groups sharing one stream), arrive in any
///   order, and leave trailing blob padding, so a stream's end is never the
///   next array element,
/// - each group's index range lies inside the mesh's index blob, and no
///   stored index value names a local vertex past the stream's vertex count
///   (`index_count == 0` = to the end of the mesh).
fn validate_mixed_groups(
    m: &deerpunk_engine_common::resource::mesh::Mesh,
    offsets: &[u32],
    strides: &[u32],
    bins: &[SceneBin],
    quantum: u32,
) -> bool {
    let vertex_len = m.vertex_bytes.len() as u32;
    let index_len = m.indices.len() as u32;
    let reject = |reason: String| {
        report_mixed_mesh_reject(m.content_id(), reason);
        false
    };
    if quantum == 0 || vertex_len % quantum != 0 {
        return reject(format!(
            "vertex_size {quantum} does not divide the {vertex_len}-byte vertex blob \
             (storage quantum = LCM of the group strides, blob padded to a multiple)"
        ));
    }
    for (i, ((&off, &stride), &bin)) in offsets.iter().zip(strides).zip(bins).enumerate() {
        if stride == 0 || quantum % stride != 0 {
            return reject(format!(
                "group {i} shader stride {stride} does not divide the storage quantum {quantum}"
            ));
        }
        if off % stride != 0 {
            return reject(format!(
                "group {i} vertex offset {off} is not aligned to its shader stride {stride}"
            ));
        }
        if off >= vertex_len {
            return reject(format!(
                "group {i} vertex offset {off} is outside the {vertex_len}-byte blob"
            ));
        }
        // The stream's end is the next strictly-greater offset (groups may
        // be out of order or share an offset), or the blob end. Partial pad
        // bytes between streams are fine: the stream holds `verts` whole
        // vertices and everything past them is rest.
        let next = offsets
            .iter()
            .copied()
            .filter(|&o| o > off)
            .min()
            .unwrap_or(vertex_len);
        let verts = (next - off) / stride;
        let (first, count) = (bin.first_index, bin.index_count);
        let span_end = if count == 0 {
            index_len
        } else {
            first.saturating_add(count)
        };
        if first > index_len || span_end > index_len {
            return reject(format!(
                "group {i} index range {first}..{span_end} exceeds the mesh's {index_len} indices"
            ));
        }
        // An index value naming a vertex past the stream's own count would
        // read into the neighbour's or the pad region (indices are local to
        // the group; `base_vertex` maps vertex 0 to the stream's start).
        if let Some(range) = m.indices.get(first as usize..span_end as usize) {
            if range.iter().any(|&idx| idx >= verts) {
                return reject(format!(
                    "group {i} indices reference local vertex >= {verts} but its \
                     stream {off}..{next} holds only {verts} vertices"
                ));
            }
        }
    }
    true
}

impl Renderer {
    /// Resolve ONE multimesh slot's mesh: derive every group's real vertex
    /// stride from its shader's `#@vertex` layout (scene sync ships
    /// `vertex_stride` 0), validate the group streams, upload the mesh —
    /// homogeneous via the first group's layout, mixed via the storage
    /// quantum — and resolve the slot so its geo rows get pool-absolute
    /// ranges. Validation runs once per resolution (a slot resolves at
    /// insert and on mesh re-upload, never every frame). Returns `false`
    /// when the slot is not multimesh, a group has no registered mesh
    /// layout, or validation failed (the slot stays unresolved and draws
    /// nothing).
    pub(in crate::renderer) fn resolve_multimesh_slot(
        &mut self,
        ctx: &FrameCtx<'_>,
        slot: SceneSlot,
    ) -> bool {
        render_scope!("render/resolve_multimesh_slot");
        let (mesh, groups): (MeshHandle, Vec<(ShaderId, u32, SceneBin)>) = {
            let entry = self.scene.entry(slot);
            let Some(state) = entry.multimesh.as_ref() else {
                return false;
            };
            (
                entry.mesh,
                state
                    .groups
                    .iter()
                    .map(|g| (g.shader_id, g.vertex_offset, g.bin))
                    .collect(),
            )
        };
        // A handle freed while the scene still held its packed value can
        // never resolve: skip it instead of panicking in the upload paths.
        // The slot stays unresolved; the component setter logged the
        // staleness.
        if self.registry_mesh_opt(mesh).is_none() {
            report_stale_scene_mesh(mesh);
            return false;
        }
        // The group's real stride is its shader's `#@vertex` stride.
        let mut strides = Vec::with_capacity(groups.len());
        for &(shader_id, _, _) in &groups {
            match slot_vertex_layout(ctx, shader_id) {
                Some(layout) if layout.stride != 0 => strides.push(layout.stride),
                // A group without a registered mesh layout keeps the whole
                // slot out (a half-inserted world draws holes).
                _ => return false,
            }
        }
        // Mixed when any group has its own vertex stream offset or the
        // groups' shaders read different strides; standard otherwise.
        let mixed = groups
            .iter()
            .zip(&strides)
            .any(|(&(_, off, _), _)| off != 0)
            || strides.windows(2).any(|w| w[0] != w[1]);
        let handle = if mixed {
            let Some(m) = self.registry_mesh_opt(mesh) else {
                report_stale_scene_mesh(mesh);
                return false;
            };
            let quantum = m.vertex_size;
            let revision = self.mesh_revision(mesh);
            // A malformed stream stays rejected until the mesh's revision
            // moves (a repaired mesh re-validates once, then is rejected
            // again) — no per-frame rescan of a bad slot. The marker lives on
            // THIS slot's MultimeshState, not a global pool, so a rejected
            // reveal/settle group plan never poisons another slot that
            // inserts the same content+revision.
            if self.scene.multimesh_rejected_revision(slot) == Some(revision) {
                return false;
            }
            let offsets: Vec<u32> = groups.iter().map(|&(_, off, _)| off).collect();
            let bins: Vec<SceneBin> = groups.iter().map(|&(_, _, bin)| bin).collect();
            if !validate_mixed_groups(m, &offsets, &strides, &bins, quantum) {
                self.scene
                    .set_multimesh_rejected_revision(slot, Some(revision));
                return false;
            }
            // Upload before patching the scene: the quantum region must
            // exist, then the group strides land in the persisted groups
            // (and the geo rows) so `GpuScene::resolve` computes each
            // group's own `base_vertex`.
            let handle = self.mixed_mesh_for_draw(mesh, quantum);
            if !self.scene.set_multimesh_group_strides(slot, &strides) {
                return false;
            }
            handle
        } else {
            // Standard homogeneous: the first group's layout is the mesh's
            // layout; `mesh_for_draw` uploads it and reports a stride
            // mismatch when the packed bytes disagree.
            let layout = slot_vertex_layout(ctx, groups[0].0).expect("derived above");
            match self.mesh_for_draw(&mesh, &layout) {
                Ok(handle) => handle,
                Err(err) => {
                    report_vertex_stride_mismatch(ctx, mesh, groups[0].0, err);
                    return false;
                }
            }
        };
        self.scene.resolve(slot, handle);
        true
    }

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
            // Material-carrier rows of a multimesh slot are not logical meshes:
            // they carry the group's material row only and resolve through their
            // owner. Treating one as a plain mesh would `mesh_for_draw` the
            // multimesh's (possibly mixed-layout) mesh and report a stride
            // mismatch it does not deserve.
            if entry.group_of.is_some() {
                continue;
            }
            // Multimesh slots resolve through their own path: the real
            // per-group stride comes from each group's shader layout, and a
            // mixed-layout mesh uploads at its storage quantum.
            if entry.multimesh.is_some() {
                self.resolve_multimesh_slot(ctx, slot);
                continue;
            }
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
        mm_ids: &mut Vec<MeshHandle>,
    ) {
        render_scope!("render/get_meshes_to_upload");
        self.scene_mesh_ids_into(ids, mm_ids);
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
    fn scene_mesh_ids_into(
        &mut self,
        ids: &mut Vec<(MeshHandle, ShaderId)>,
        mm_ids: &mut Vec<MeshHandle>,
    ) {
        render_scope!("render/scene_mesh_ids");
        ids.clear();
        mm_ids.clear();
        self.visible_seen_epoch += 1;
        let epoch = self.visible_seen_epoch;
        let marks = &mut self.visible_seen_marks;
        // Separate marks: a mesh shared by a plain and a multimesh slot must
        // upload through BOTH paths (each keys its own pool region).
        self.mm_seen_epoch += 1;
        let mm_epoch = self.mm_seen_epoch;
        let mm_marks = &mut self.mm_seen_marks;
        for slot in self.scene.live_slots() {
            let entry = self.scene.entry(slot);
            // Carrier rows upload through their owner's `resolve_multimesh_slot`;
            // listing them as plain meshes would re-upload the multimesh's
            // (possibly mixed-layout) mesh at a carrier's single shader stride
            // and trip the stride-mismatch path.
            if entry.group_of.is_some() {
                continue;
            }
            let idx = entry.mesh.idx() as usize;
            if entry.multimesh.is_some() {
                // Multimesh meshes upload through `resolve_multimesh_slot`
                // (per-group strides; the storage-quantum path for mixed).
                if mm_marks.len() <= idx {
                    mm_marks.resize(idx + 1, 0);
                }
                if mm_marks[idx] != mm_epoch {
                    mm_marks[idx] = mm_epoch;
                    mm_ids.push(entry.mesh);
                }
                continue;
            }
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
        let mut mm_ids = std::mem::take(&mut self.multimesh_ids_scratch);
        self.get_meshes_to_upload_into(&mut ids, &mut to_upload, &mut mm_ids);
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
        // Multimesh meshes whose revision moved: re-derive the group strides
        // and re-resolve every slot using them (their rows already carry the
        // derived strides, so a fresh region re-resolves correctly).
        let reuploaded: HashSet<MeshHandle> = mm_ids
            .drain(..)
            .filter(|&m| {
                let need = self.mesh_needs_gpu_upload(m);
                if !need {
                    self.frame_mesh_gpu_cached += 1;
                }
                need
            })
            .collect();
        if !reuploaded.is_empty() {
            for slot in 0..self.scene.slot_high_water() {
                if !self.scene.is_live(slot) {
                    continue;
                }
                let entry = self.scene.entry(slot);
                if entry.multimesh.is_none() || !reuploaded.contains(&entry.mesh) {
                    continue;
                }
                self.resolve_multimesh_slot(ctx, slot);
            }
        }
        if !fresh.is_empty() {
            // Slots referencing a re-uploaded mesh still point at the old
            // region; re-resolve them (resolve is a no-op when unchanged).
            for slot in 0..self.scene.slot_high_water() {
                if !self.scene.is_live(slot) {
                    continue;
                }
                let entry = self.scene.entry(slot);
                // Carriers never resolve as plain meshes (owner re-resolves
                // them); a multimesh mesh shared with a plain slot must not
                // stamp a plain handle onto it or its carrier rows — the
                // multimesh owner re-resolves through its own (possibly
                // mixed-stride) path above.
                if entry.group_of.is_some() || entry.multimesh.is_some() {
                    continue;
                }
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
        self.multimesh_ids_scratch = mm_ids;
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
    ///
    /// A mixed-layout member (a multimesh whose groups carry stream offsets)
    /// uploads at its storage quantum instead of the batch's shader stride:
    /// it gets its own slab at the LCM of the mixed members' quanta (each
    /// blob padded to a multiple of it), so the standard members keep the
    /// exact shared-stride slab — plain draws over them stay stride-correct.
    fn process_pending_slab_batches(&mut self, ctx: &mut FrameCtx<'_>) {
        if self.slab_batches.is_empty() {
            return;
        }
        render_scope!("render/slab_batches");
        // Slot → shader layout map (read-only scene walk). Only batches with
        // a resolvable layout are processed; the rest stay pending. The same
        // walk collects the content ids of mixed multimesh meshes (any group
        // with a nonzero stream offset): those upload at their quantum.
        let mut slot_shader: HashMap<MeshHandle, ShaderId> = HashMap::new();
        let mut mixed: HashSet<u64> = HashSet::new();
        for slot in self.scene.live_slots() {
            let entry = self.scene.entry(slot);
            slot_shader.entry(entry.mesh).or_insert(entry.shader_id);
            let Some(state) = entry.multimesh.as_ref() else {
                continue;
            };
            if state.groups.iter().any(|g| g.vertex_offset != 0) {
                if let Some(m) = self.registry_mesh_opt(entry.mesh) {
                    mixed.insert(m.content_id());
                }
            }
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
            // (mesh handle, content_id, gpu_revision, allocator_id, upload stride, upload key)
            let mut plan: Vec<(MeshHandle, u64, u64, u32, u32, u64)> = Vec::new();
            for &m in &alive {
                let mesh = self.registry_mesh_opt(m).expect("checked alive above");
                let is_mixed = mixed.contains(&mesh.content_id());
                if mesh.indices.is_empty() {
                    continue; // no indices: the per-mesh path draws nothing
                }
                if !is_mixed && mesh.vertex_size != spec.stride {
                    continue; // stride mismatch: the per-mesh path reports or draws it
                }
                let (content_id, revision, allocator_id) =
                    (mesh.content_id(), mesh.gpu_revision, mesh.allocator_id);
                let stride = if is_mixed {
                    mesh.vertex_size
                } else {
                    spec.stride
                };
                let key = if is_mixed {
                    crate::mesh_gpu_pool::mixed_layout_key(mesh.vertex_size)
                } else {
                    layout_key
                };
                self.free_stale_mesh_uploads(content_id, revision);
                if !self.mesh_gpu.needs_upload(content_id, key, revision) {
                    continue; // already on the GPU (another batch pass or update)
                }
                plan.push((m, content_id, revision, allocator_id, stride, key));
            }
            if plan.is_empty() {
                // Everything already uploaded or dropped: batch complete.
                self.slab_batches.remove(&batch_id);
                continue;
            }
            let allocator_id = plan[0].3;
            assert!(
                plan.iter().all(|&(_, _, _, a, _, _)| a == allocator_id),
                "slab batch {batch_id} mixes mesh allocators; split it per allocator"
            );
            // Group members by storage stride: each slab part is a single
            // stride, so no LCM padding blowup. A lone member of an unlike
            // stride still uploads its own slab (per-mesh fallback happens
            // only when the allocator refuses it below).
            let mut parts: Vec<Vec<(MeshHandle, u64, u64, u32, u32, u64)>> = Vec::new();
            for &m in &plan {
                match parts.iter_mut().find(|p| p[0].4 == m.4) {
                    Some(p) => p.push(m),
                    None => parts.push(vec![m]),
                }
            }
            let mut ok = true;
            for part in &parts {
                ok &= self.upload_slab_part(batch_id, allocator_id, part);
            }
            if !ok {
                log::error!(
                    "[render] mesh slab batch {batch_id}: allocator refused a {}-sub-mesh layout; \
                     falling back to per-mesh uploads",
                    plan.len()
                );
                self.slab_batches.remove(&batch_id);
                continue;
            }
            self.slab_batches.remove(&batch_id);
        }
    }

    /// Merge + upload ONE slab part of a batch: the members share an
    /// allocator and the same storage stride (the caller groups by stride),
    /// so the slab stride is that shared stride and each member's vertex
    /// blob is padded to a multiple of it — every member region starts at a
    /// multiple of its stride and `base_vertex` stays integral for every
    /// group. Returns `false` when the allocator refused the layout (the
    /// caller falls back to per-mesh uploads).
    fn upload_slab_part(
        &mut self,
        batch_id: u64,
        allocator_id: u32,
        members: &[(MeshHandle, u64, u64, u32, u32, u64)],
    ) -> bool {
        let batch_stride: u32 = members[0].4;
        debug_assert!(
            members.iter().all(|&(_, _, _, _, s, _)| s == batch_stride),
            "slab part mixes storage strides; the caller must group by stride"
        );
        let q = batch_stride as usize;
        let mut merged_v: Vec<u8> = Vec::new();
        let mut merged_i: Vec<u32> = Vec::new();
        let mut layout: Vec<(u32, u32)> = Vec::new();
        for &(m, _, _, _, _, _) in members {
            let mesh = self
                .registry_mesh_opt(m)
                .expect("registry unchanged this frame");
            let len = mesh.vertex_bytes.len();
            let padded = len.div_ceil(q) * q;
            merged_v.extend_from_slice(&mesh.vertex_bytes);
            merged_v.resize(merged_v.len() + (padded - len), 0);
            merged_i.extend_from_slice(&mesh.indices);
            layout.push(((padded / q) as u32, mesh.indices.len() as u32));
        }
        let handles = self.allocate_and_upload_slab(
            allocator_id,
            &layout,
            &merged_v,
            &merged_i,
            batch_stride,
        );
        if handles.iter().any(|h| !h.is_valid()) {
            return false;
        }
        let (total_v, total_i): (u32, u32) = layout
            .iter()
            .fold((0, 0), |(v, i), &(dv, di)| (v + dv, i + di));
        for (i, &(mesh, content_id, revision, _, _, key)) in members.iter().enumerate() {
            let handle = handles[i];
            // Ownerless members (brush submodels before their entity spawns)
            // get a refs-0 slot the first `mesh_retain` adopts.
            if !self.mesh_gpu.is_retained(content_id) {
                self.mesh_gpu.ensure_slot(content_id, allocator_id);
            }
            self.mesh_gpu
                .set_uploaded(content_id, key, handle, revision);
            let revision_key = self.mesh_revision(mesh);
            self.note_mesh_revision_uploaded(mesh, revision_key);
            self.record_mesh_asset_upload(handle, content_id);
            self.frame_mesh_gpu_uploads += 1;
        }
        let kib = (total_v as u64 * batch_stride as u64 + total_i as u64 * 4) / 1024;
        log::debug!(
            "[render] mesh slab: batch {batch_id} → {} sub-meshes, {} verts, {} indices, \
             {kib} KiB in one vertex+index allocation (buffer {})",
            layout.len(),
            total_v,
            total_i,
            handles[0].buffer_id
        );
        true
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

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_common::resource::mesh::Mesh;

    fn mesh(vertex_size: u32, vertex_bytes: usize, indices: usize) -> Mesh {
        let mut m = Mesh::empty();
        m.vertex_size = vertex_size;
        m.vertex_bytes = vec![0; vertex_bytes];
        m.indices = vec![0; indices];
        m
    }

    fn bin(first: u32, count: u32) -> SceneBin {
        SceneBin {
            first_index: first,
            index_count: count,
            face: 0,
        }
    }

    #[test]
    fn mixed_group_streams_validate_against_quantum() {
        // 40- and 24-byte streams → quantum 120 (LCM), blob padded to 240.
        let m = mesh(120, 240, 64);
        let ok = |offsets: &[u32], strides: &[u32], bins: &[SceneBin]| {
            validate_mixed_groups(&m, offsets, strides, bins, 120)
        };
        // Two streams tile the blob; the index ranges are inside.
        assert!(ok(&[0, 120], &[40, 24], &[bin(0, 24), bin(24, 40)]));
        // Index range past the mesh's index blob: reject.
        assert!(!ok(&[0, 120], &[40, 24], &[bin(0, 24), bin(24, 100)]));
        // Offset not aligned to its stream stride: reject.
        assert!(!ok(&[0, 121], &[40, 24], &[bin(0, 24), bin(24, 40)]));
        // Shader stride not dividing the quantum: reject.
        assert!(!ok(&[0, 120], &[40, 32], &[bin(0, 24), bin(24, 40)]));
        // Vertex blob not a multiple of the quantum: reject.
        let m2 = mesh(120, 200, 64);
        assert!(!validate_mixed_groups(
            &m2,
            &[0, 120],
            &[40, 24],
            &[bin(0, 24), bin(24, 40)],
            120
        ));
        // `index_count == 0` (to the end) still has to start inside the blob.
        assert!(ok(&[0, 120], &[40, 24], &[bin(0, 24), bin(24, 0)]));
        // An offset at or past the blob end is out of bounds.
        assert!(!ok(&[0, 240], &[40, 24], &[bin(0, 3), bin(0, 0)]));
    }

    /// Streams may repeat an offset (several groups share a stream), arrive
    /// in any order and leave trailing blob padding. Each stream is bound by
    /// the *next strictly-greater* offset (or the blob end) — never the next
    /// array element — so all of these stay valid and must not be rejected.
    #[test]
    fn mixed_group_streams_allow_repeated_unordered_offsets_and_padding() {
        // quantum 120 (LCM of 24 and 40); blob padded to 480 (4 quanta), but
        // the groups only reach 360 — the last 120 bytes are padding.
        let m = mesh(120, 480, 64);
        let ok = |offsets: &[u32], strides: &[u32], bins: &[SceneBin]| {
            validate_mixed_groups(&m, offsets, strides, bins, 120)
        };
        // Out-of-order offsets, two groups sharing offset 0, trailing pad.
        assert!(ok(
            &[120, 0, 240, 0],
            &[40, 24, 24, 40],
            &[bin(0, 10), bin(10, 20), bin(30, 16), bin(46, 14)],
        ));
        // Partial pad bytes between streams are REQUIRED (144 is not a
        // multiple of 20: the 0..144 stream holds floor(144/20)=7 vertices);
        // each group's stored index values stay inside its stream's count.
        let mut m31 = mesh(360, 360, 7); // quantum = LCM(20, 72)
        m31.indices = [0, 1, 2, 3, 4, 0, 1].to_vec();
        assert!(validate_mixed_groups(
            &m31,
            &[0, 144],
            &[20, 72],
            &[bin(0, 5), bin(5, 2)],
            360
        ));
        // An index value naming a local vertex past the owning stream's count
        // (stream 0..120 of stride 40 holds 3 vertices) is rejected.
        let mut m32 = mesh(120, 240, 7);
        m32.indices = [0, 1, 4, 0, 0, 0, 0].to_vec();
        assert!(!validate_mixed_groups(
            &m32,
            &[0, 120],
            &[40, 24],
            &[bin(0, 3), bin(3, 2)],
            120
        ));
    }
}
