//! Per-frame render breakdown for `r_speeds` (CPU command encoding).

/// One render-graph node (forward frame registration order).
#[derive(Clone, Debug, Default)]
pub struct GraphNodeTiming {
    pub name: String,
    pub ms: f32,
    /// `true` when the node ran but did no GPU work (e.g. `clear_hdr` with procedural sky).
    pub skipped: bool,
}

/// Per-frame mesh draw routing (shader id, draw count). The mesh pass binds one
/// texture set, so batches split by shader only — no per-material bind layout.
#[derive(Clone, Debug, Default)]
pub struct MeshShaderBin {
    pub shader_id: u32,
    pub draws: u32,
    pub tris: u64,
}

/// Material GPU resolve during client scene extract (`r_loggpu` / `r_speeds`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SceneExtractGpuStats {
    /// `MaterialStore::resolve_gpu` uploaded a new SSBO row this frame.
    pub material_uploads: u32,
    /// Material already had `gpu_index` (no SSBO write).
    pub material_cached: u32,
    pub skinned_draws: u32,
    pub terrain_draws: u32,
    /// Time in `resolve_gpu` only, ms.
    pub resolve_ms: f32,
    /// `RenderExtractor::extract` queries + scene sync, ms.
    pub extractor_ms: f32,
    /// `SceneSync`: persistent slots created this frame.
    pub scene_inserts: u32,
    /// `SceneSync`: persistent rows rewritten this frame.
    pub scene_updates: u32,
    /// `SceneSync`: persistent slots dropped this frame.
    pub scene_removes: u32,
    /// `SceneSync`: persistent mesh slots live after the sync.
    pub scene_slots: u32,
    /// `fill_bone_palettes` + `fill_procedural_sky`, ms.
    pub post_ms: f32,
    /// [`sync_world_transforms`] before extract, ms.
    pub sync_world_ms: f32,
    /// Root/parented rows where [`WorldTransformComponent`] already matched (no `set`).
    pub sync_world_unchanged: u32,
}

/// Mesh path diagnostics (`r_speeds 3`). Static draws are GPU commands: one
/// `multi_draw_indexed_indirect` per batch group, candidates counted CPU-side.
#[derive(Clone, Debug, Default)]
pub struct MeshEncodeStats {
    pub draws_submitted: u32,
    /// `multi_draw_indexed_indirect` batches (one GPU indirect call each).
    pub indirect_batches: u32,
    /// Draw records inside indirect batches (the cull candidates).
    pub indirect_commands: u32,
    /// Visible sun-shadow caster commands summed over the cascades (one
    /// frame of readback delay; 0 with `r_shadows 0`).
    pub caster_commands: u32,
    pub tris_drawn: u64,
    pub shader_bins: Vec<MeshShaderBin>,
    /// CPU inside graph node `mesh` (`r_speeds 3`).
    pub uniforms_ms: f32,
    pub mesh_for_draw_ms: f32,
    pub draw_encode_ms: f32,
}

/// Material page occupancy and CPU-encoded work across the frame's cameras.
#[derive(Clone, Copy, Debug, Default)]
pub struct TexturePageStats {
    pub pages: u32,
    /// Occupied material slots, counting shared views once per page.
    pub used: u32,
    /// Material slots only, excluding defaults and the spotlight reserve.
    pub capacity: u32,
    /// Changes of page within a pass, excluding first binds and same-page rebinds.
    pub switches: u32,
    /// Texture bind groups created this frame, including initial creation.
    pub rebuilds: u32,
}

/// GoldSrc-style `r_speeds` block (DIP / binds / lights / cull).
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameSpeedsHud {
    pub dip_count: u32,
    pub shader_bind: u32,
    /// `begin_render_pass` recorded into this frame's encoder.
    pub render_passes: u32,
    /// `set_bind_group` calls.
    pub bind_groups: u32,
    pub texture_pages: TexturePageStats,
    pub vertex_binds: u32,
    pub index_binds: u32,
    /// `multi_draw_indexed_indirect` calls (each is one encoded draw).
    pub indirect_draws: u32,
    pub frame_total_tris: u32,
    /// Post-cull truth from the GPU command arena (1 frame of readback
    /// delay): `multi_draw` batches that emitted ≥ 1 command, the commands
    /// they emitted (= drawn instances) and their index sum (÷3 = drawn
    /// triangles). The plan-level counters above count everything the plan
    /// holds before the GPU cull zeroes culled commands.
    pub drawn_batches: u32,
    pub drawn_commands: u32,
    pub drawn_tris: u32,
    pub visible_world_lights: u32,
    pub visible_dyn_lights: u32,
    pub visible_sun_lights: u32,
    pub visible_instances: u32,
    pub visible_occluders: u32,
}

/// CPU-side draw accounting during `encode_frame` (not GPU timestamps).
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameDrawAccum {
    pub dip_count: u32,
    pub shader_bind: u32,
    pub index_count: u64,
    pub render_passes: u32,
    pub bind_groups: u32,
    pub texture_pages: TexturePageStats,
    pub vertex_binds: u32,
    pub index_binds: u32,
    pub indirect_draws: u32,
}

impl FrameDrawAccum {
    pub fn note_pipeline(&mut self) {
        self.shader_bind += 1;
    }

    pub fn note_pass(&mut self) {
        self.render_passes += 1;
    }

    pub fn note_bind(&mut self) {
        self.bind_groups += 1;
    }

    pub fn note_vertex_buffer(&mut self) {
        self.vertex_binds += 1;
    }

    pub fn note_index_buffer(&mut self) {
        self.index_binds += 1;
    }

    pub fn note_indirect(&mut self) {
        self.indirect_draws += 1;
    }

    pub fn note_draw_indexed(&mut self, indices: u32) {
        if indices == 0 {
            return;
        }
        self.dip_count += 1;
        self.index_count += indices as u64;
    }

    /// Non-indexed triangle-list draws (`draw(0..n, …)`).
    pub fn note_draw_verts(&mut self, verts: u32) {
        if verts == 0 {
            return;
        }
        self.dip_count += 1;
        self.index_count += verts as u64;
    }
}

/// `tonemap_ui` pass CPU sub-timings (`r_speeds`), ms.
#[derive(Clone, Copy, Debug, Default)]
pub struct TonemapUiTimings {
    /// Bloom/tonemap/godray chain encode (`encode_tonemap_chain`).
    pub chain_ms: f32,
    /// LDR post-fx compositor encode (`post_fx` pass, single generated pass).
    pub post_ms: f32,
    /// One-shot capture copy encode.
    pub capture_ms: f32,
    /// UI texture sync + mesh buffer creation (compile-time work).
    pub ui_sync_ms: f32,
    /// UI translations write + hud draw loop encode.
    pub ui_draw_ms: f32,
    /// UI hud → surface blit encode.
    pub ui_blit_ms: f32,
}

/// Last completed frame (updated in `Renderer::encode_frame`).
#[derive(Clone, Debug, Default)]
pub struct RenderFrameProfile {
    /// Client scene extract (host-measured), ms.
    pub extract_ms: f32,
    /// `tick_inner` before `render_to_surface*` (RmlUi, snapshot build, audio), ms.
    pub prep_ms: f32,
    /// RmlUi `frame()` path inside [`prep_ms`], ms.
    pub prep_ui_ms: f32,
    /// `build_snapshots` + audio listener inside [`prep_ms`], ms.
    pub prep_snapshot_ms: f32,
    /// `build_snapshots` (camera matrices + shared-data Arcs), ms.
    pub prep_cull_ms: f32,
    /// [`ClientEngine::audio_tick`] inside snap bucket, ms.
    pub prep_audio_ms: f32,
    /// Host `frame_ui` inside the present path, ms.
    pub game_frame_ui_ms: f32,
    /// `get_current_texture` (swapchain acquire; may block), ms.
    pub surface_acquire_ms: f32,
    /// CPU: Nuklear render pass encoding after `encode_frame`, ms.
    pub after_host_ui_ms: f32,
    /// CPU: `CommandEncoder::finish` (assemble/validate the full frame CB), ms.
    pub encoder_finish_ms: f32,
    /// CPU/driver: `queue.submit` only (may block if GPU queue is full), ms.
    pub queue_submit_ms: f32,
    /// `encoder_finish` + `queue_submit` (legacy bucket name).
    pub after_submit_ms: f32,
    /// Wall: `queue.present` (often waits for GPU + swapchain), ms.
    pub after_present_ms: f32,
    /// Host UI + submit + present (tail of the frame).
    pub after_encode_ms: f32,
    /// Material uploads during the last scene extract (see [`SceneExtractGpuStats`]).
    pub extract_gpu: SceneExtractGpuStats,
    /// New vertex/index buffer uploads in the last encode (`mesh_for_draw`).
    pub mesh_gpu_uploads: u32,
    /// Draws that reused an already-uploaded mesh.
    pub mesh_gpu_cached: u32,
    /// Forward render-graph pass timings ([`crate::render_graph::FORWARD_PASSES`] order).
    pub graph_nodes: Vec<GraphNodeTiming>,
    pub total_encode_ms: f32,
    /// `tonemap_ui` pass sub-timings (see [`TonemapUiTimings`]).
    pub tonemap_ui: TonemapUiTimings,

    pub width: u32,
    pub height: u32,
    pub mesh_draws: u32,
    pub mesh_index_count: u64,
    /// GPU cull candidates of the last completed readback (persistent geos
    /// whose stream matched), `GpuCull::last_stats` (one frame of latency).
    pub scene_candidates: u32,
    /// Candidates the GPU cull kept visible (frustum / layer / hidden / face).
    pub scene_visible: u32,
    /// Candidates the HiZ occlusion test dropped this frame (the depth
    /// prepass + `cull_occlusion` decide before the mesh pass). Part of
    /// `GpuCull::last_stats`.
    pub scene_occluded: u32,
    /// Transparent sort CPU time this frame (whichever `r_transparent_sort`
    /// strategy ran: gather + CPU sort/upload encode or GPU pass encode), ms.
    pub transparent_sort_ms: f32,
    /// Transparent persistent geos the strategy ordered (identical across
    /// cameras; `0` when the transparent run is empty or skipped).
    pub transparent_sorted: u32,
    /// Active strategy name (`cpu` / `gpu`) for the `r_speeds` line.
    pub transparent_sort_mode: &'static str,
    pub sprite_instances: u32,
    pub hud_instances: u32,
    /// Instance bytes the particle arena uploaded this frame (0 = nothing
    /// dirty in the packed payload).
    pub particle_upload_bytes: u64,
    pub terrain_draws: u32,
    pub point_lights: u32,
    /// Clustered forward: lights that fit the cluster storage this frame
    /// (see `features/clustered_lights.rs`).
    pub cluster_lights: u32,
    /// Global cluster index-list entries this frame (`r_speeds` `lights n/idx`).
    pub cluster_indices: u32,
    /// CPU milliseconds of the cluster assignment.
    pub cluster_ms: f32,
    pub debug_verts: u32,

    /// CPU→GPU payload bytes counted this frame (see [`note_upload`]): scene
    /// meta+geo rows, mesh geometry + bone palettes, material SSBO, texture
    /// uploads, particle and sprite instances. Excludes GPU→GPU copies,
    /// readbacks, and the tiny per-frame uniform/ring writes. Zero when idle.
    pub upload_bytes: u64,
    /// Counted `queue.write_buffer` / `write_texture` calls (one per counted
    /// write; see [`note_upload`]).
    pub upload_calls: u64,
    /// GPU frame time from device timestamps, ms (`None` when the backend can
    /// not timestamp or the HUD is below level 2).
    pub gpu_ms: Option<f64>,
    /// Per-pass GPU milliseconds in graph order: prepass, Hi-Z, AO, mesh, post
    /// (`None` for a pass the backend did not timestamp).
    pub gpu_pass_ms: [Option<f64>; 5],
    /// Monotonic commit counter: bumped once each time the renderer publishes a
    /// profile. A consumer comparing it to its last value tells a stale profile
    /// (e.g. a frame that failed to acquire the surface) from a fresh one.
    pub frame_seq: u64,

    pub mesh_stats: MeshEncodeStats,
    pub speeds_hud: FrameSpeedsHud,
}

impl RenderFrameProfile {
    pub fn graph_nodes_cpu_ms(&self) -> f32 {
        self.graph_nodes.iter().map(|n| n.ms).sum()
    }

    pub fn graph_node_ms(&self, name: &str) -> f32 {
        self.graph_nodes
            .iter()
            .find(|n| n.name == name)
            .map(|n| n.ms)
            .unwrap_or(0.0)
    }
}

#[inline]
pub(crate) fn lap_ms(start: &mut std::time::Instant) -> f32 {
    let now = std::time::Instant::now();
    let ms = now.duration_since(*start).as_secs_f32() * 1000.0;
    *start = now;
    ms
}

/// CPU→GPU byte/call accounting for the current frame.
///
/// Producers report each counted `queue.write_buffer` / `write_texture`
/// payload with [`note_upload`]; the frame owner drains the totals into
/// [`RenderFrameProfile::upload_bytes`] / `upload_calls` with [`take_uploads`]
/// once per frame, so an idle frame reports zero. State is render-thread
/// local: no atomics on the write path and nothing shared across threads.
mod upload_account {
    use std::cell::Cell;

    thread_local! {
        static BYTES: Cell<u64> = const { Cell::new(0) };
        static CALLS: Cell<u64> = const { Cell::new(0) };
    }

    #[inline]
    pub(super) fn note(bytes: u64) {
        BYTES.with(|b| b.set(b.get().wrapping_add(bytes)));
        CALLS.with(|c| c.set(c.get() + 1));
    }

    pub(super) fn take() -> (u64, u64) {
        let bytes = BYTES.with(|b| b.replace(0));
        let calls = CALLS.with(|c| c.replace(0));
        (bytes, calls)
    }
}

/// Report one counted CPU→GPU payload: the byte length a
/// `queue.write_buffer` / `write_texture` call transferred. Call once per
/// write. No-op cost when nothing reads the totals (a thread-local add).
#[inline]
pub fn note_upload(bytes: u64) {
    upload_account::note(bytes);
}

/// Drain this frame's counted CPU→GPU totals and reset the accumulator:
/// `(bytes, calls)`. The renderer calls this once per frame into
/// [`RenderFrameProfile::upload_bytes`] / [`upload_calls`].
pub fn take_uploads() -> (u64, u64) {
    upload_account::take()
}

#[cfg(test)]
mod upload_account_tests {
    use super::{note_upload, take_uploads};

    #[test]
    fn upload_totals_accumulate_and_reset() {
        // The accumulator is thread-local; tests run on private threads.
        let _ = take_uploads();
        note_upload(1000);
        note_upload(24);
        assert_eq!(take_uploads(), (1024, 2));
        // An idle frame reports zero.
        assert_eq!(take_uploads(), (0, 0));
    }
}
