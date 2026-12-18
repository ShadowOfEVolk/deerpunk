//! `facts` collection — engine/runtime state exposed as entities whose
//! components carry the values, computed on demand on the main thread when
//! read (no per-frame cost, no history).
//!
//! Entity [`RENDERER`] reads the client renderer and the profiler window:
//! `frame`, `surface`, `scene`, `memory`, `gpu`, `render` (last
//! `RenderFrameProfile`). Entity [`SERVER`] carries `perf`, published by the
//! sim thread through [`super::ServerInspectShare`] and `null`-valued until
//! the first window closes. Cvars live in their own `cvars` collection.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};

use deerpunk_inspector_protocol as proto;
use serde_json::{json, Value};

use super::InspectorRpcCtx;

/// Index of the renderer entity in `facts.list` / `facts.get`.
pub(crate) const RENDERER: u64 = 0;
/// Index of the server-performance entity in `facts.list` / `facts.get`.
pub(crate) const SERVER: u64 = 1;
/// First `facts.list` index of a game-published fact entity (renderer and
/// server come first; game entities are sorted by name, so indices stay
/// stable while the published fact set is unchanged).
pub(crate) const GAME_BASE_INDEX: u64 = 2;

/// `v1:server:publish_fact` status codes (0 = success).
pub(crate) mod fact_status {
    /// Empty or oversized name, or a reserved engine entity name.
    pub const INVALID_NAME: i32 = 1;
    /// Payload is not valid JSON.
    pub const INVALID_JSON: i32 = 2;
    /// Payload is not a flat `{group: {key: scalar}}` object.
    pub const INVALID_GROUPS: i32 = 3;
    /// Fact count or payload size over the caps.
    pub const CAPACITY: i32 = 5;
}

/// Input caps: a game DLL's payloads are untrusted at this boundary.
const MAX_FACT_NAME_BYTES: usize = 128;
const MAX_FACT_JSON_BYTES: usize = 16 * 1024;
/// Maximum simultaneously published game facts.
pub(crate) const MAX_GAME_FACTS: usize = 256;

/// Valid fact entity name: non-empty, under the byte cap, not one of the
/// engine-reserved entity names.
pub(crate) fn validate_fact_name(name: &str) -> Result<(), i32> {
    if name.is_empty() || name.len() > MAX_FACT_NAME_BYTES || name == "renderer" || name == "server"
    {
        return Err(fact_status::INVALID_NAME);
    }
    Ok(())
}

/// Validate a `publish_fact` payload: a JSON object of groups, each group an
/// object of scalar (string / number / bool) values. Returns the parsed
/// groups, or the nonzero [`fact_status`] code.
pub(crate) fn validate_game_fact(json: &str) -> Result<Value, i32> {
    if json.len() > MAX_FACT_JSON_BYTES {
        return Err(fact_status::CAPACITY);
    }
    let value: Value = serde_json::from_str(json).map_err(|_| fact_status::INVALID_JSON)?;
    let Some(groups) = value.as_object() else {
        return Err(fact_status::INVALID_GROUPS);
    };
    for (group, keys) in groups {
        let Some(keys) = keys.as_object() else {
            return Err(fact_status::INVALID_GROUPS);
        };
        if group.is_empty() {
            return Err(fact_status::INVALID_GROUPS);
        }
        for (key, value) in keys {
            let scalar = value.is_string() || value.is_number() || value.is_boolean();
            if !scalar || key.is_empty() {
                return Err(fact_status::INVALID_GROUPS);
            }
        }
    }
    Ok(value)
}

/// Monotonic revision for the collection; bumped on every list build (the
/// snapshot has no cheap change detector, and one refresh per poll is fine).
static REVISION: AtomicU64 = AtomicU64::new(0);

fn next_revision() -> u64 {
    REVISION.fetch_add(1, Ordering::Relaxed) + 1
}

/// `frame.*` — profiler window summary (same numbers as `systems.list`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct FrameSummary {
    pub fps_avg: f64,
    pub frame_ms_avg: f64,
    pub frame_ms_last: f64,
}

/// `surface.*` swapchain geometry + format.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct SwapchainFacts {
    pub width: u32,
    pub height: u32,
    pub format: String,
}

/// `surface.*` — present/vsync/benchmark state.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct SurfaceFacts {
    pub present_mode: String,
    pub vsync: bool,
    pub benchmark: bool,
    /// `None` while no swapchain is configured (headless / pre-first-frame).
    pub swapchain: Option<SwapchainFacts>,
}

/// `scene.*` — persistent scene slots, geos, capacities, last upload bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SceneFacts {
    pub slots: u32,
    pub upload_meta_bytes: u64,
    pub upload_geo_bytes: u64,
    pub persistent_slots: u32,
    pub geos: u32,
    pub meta_capacity: u32,
    pub geo_capacity: u32,
    pub clear_epoch: u64,
}

/// `memory.*` — engine-known VRAM bytes per bucket (`vram_breakdown_line`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct MemoryFacts {
    pub mesh: u64,
    pub tex: u64,
    pub mat: u64,
    pub targets: u64,
    pub scene: u64,
}

/// `gpu.*` — adapter identity + indirect feature support.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct GpuFacts {
    pub adapter: String,
    pub multi_draw_indirect: bool,
    pub indirect_first_instance: bool,
}

/// `render.*` — flat scalar facts read off the last `RenderFrameProfile`
/// (plain data so the row builder stays engine-type-free and testable).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct RenderFacts {
    pub scalars: Vec<(String, f64)>,
    /// Graph node timings → `render.node_<name>_ms` rows.
    pub nodes: Vec<(String, f64)>,
}

/// Everything one `facts.list` reports; pure data, no engine borrows.
/// `None` groups (no profiler window yet, no client renderer) emit no rows.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct FactsSnapshot {
    pub frame: Option<FrameSummary>,
    pub surface: Option<SurfaceFacts>,
    pub scene: Option<SceneFacts>,
    pub memory: Option<MemoryFacts>,
    pub gpu: Option<GpuFacts>,
    pub render: Option<RenderFacts>,
    /// Latest `perf` snapshot published by the sim thread (`None` until the
    /// first window closes; the `perf` component then holds null fields).
    pub perf: Option<Value>,
    /// Game-published facts, sorted by name (`name` → groups object). Empty
    /// until the game publishes through `v1:server:publish_fact`.
    pub game: Vec<(String, Value)>,
}

/// `renderer` entity components, in list order; a group the renderer did not
/// report emits no component.
pub(crate) fn renderer_components(snap: &FactsSnapshot) -> Vec<proto::ComponentSnapshot> {
    let mut out = Vec::new();
    if let Some(frame) = &snap.frame {
        out.push(proto::component_data(
            "frame",
            None,
            json!({
                "fps_avg": frame.fps_avg,
                "frame_ms_avg": frame.frame_ms_avg,
                "frame_ms_last": frame.frame_ms_last,
            }),
        ));
    }
    if let Some(surface) = &snap.surface {
        let swapchain = surface.swapchain.as_ref();
        out.push(proto::component_data(
            "surface",
            None,
            json!({
                "benchmark": surface.benchmark,
                "format": swapchain.map_or_else(|| "none".to_string(), |sw| sw.format.clone()),
                "height": swapchain.map_or(0, |sw| sw.height),
                "width": swapchain.map_or(0, |sw| sw.width),
                "present_mode": surface.present_mode,
                "vsync": surface.vsync,
            }),
        ));
    }
    if let Some(scene) = &snap.scene {
        out.push(proto::component_data(
            "scene",
            None,
            json!({
                "slots": scene.slots,
                "upload_meta_bytes": scene.upload_meta_bytes,
                "upload_geo_bytes": scene.upload_geo_bytes,
                "persistent_slots": scene.persistent_slots,
                "geos": scene.geos,
                "meta_capacity": scene.meta_capacity,
                "geo_capacity": scene.geo_capacity,
                "clear_epoch": scene.clear_epoch,
            }),
        ));
    }
    if let Some(memory) = &snap.memory {
        out.push(proto::component_data(
            "memory",
            None,
            json!({
                "mesh": memory.mesh,
                "tex": memory.tex,
                "mat": memory.mat,
                "targets": memory.targets,
                "scene": memory.scene,
            }),
        ));
    }
    if let Some(gpu) = &snap.gpu {
        out.push(proto::component_data(
            "gpu",
            None,
            json!({
                "adapter": gpu.adapter,
                "multi_draw_indirect": gpu.multi_draw_indirect,
                "indirect_first_instance": gpu.indirect_first_instance,
            }),
        ));
    }
    if let Some(render) = &snap.render {
        out.push(proto::component_data("render", None, render_data(render)));
    }
    out
}

/// Flat `render` component data: scalar keys unchanged, graph nodes as
/// `node_<name>_ms` (duplicate node names collapse to the first entry).
fn render_data(render: &RenderFacts) -> Value {
    let mut map = serde_json::Map::new();
    for (key, value) in &render.scalars {
        map.insert(key.clone(), json!(*value));
    }
    let mut seen: HashSet<&str> = HashSet::new();
    for (name, ms) in &render.nodes {
        if !seen.insert(name.as_str()) {
            continue;
        }
        map.insert(format!("node_{name}_ms"), json!(*ms));
    }
    Value::Object(map)
}

/// `perf` component of the `server` entity: the sim thread's latest window
/// report, or the same fields as `null` before the first snapshot lands.
pub(crate) fn perf_component(snap: &FactsSnapshot) -> proto::ComponentSnapshot {
    let data = snap.perf.clone().unwrap_or_else(|| {
        json!({
            "tickrate": null,
            "tps": null,
            "ticks_total": null,
            "tick_ms_last": null,
            "tick_ms_avg": null,
            "tick_ms_max": null,
            "skipped_ticks": null,
        })
    });
    proto::component_data("perf", None, data)
}

/// One component per group of a game fact (validated at publish, so every
/// group is an object of scalars).
pub(crate) fn game_fact_components(groups: &Value) -> Vec<proto::ComponentSnapshot> {
    groups
        .as_object()
        .map(|groups| {
            groups
                .iter()
                .map(|(group, keys)| proto::component_data(group, None, keys.clone()))
                .collect()
        })
        .unwrap_or_default()
}

/// `facts.list` entity index rows: `{index, name, rev}`; game facts follow
/// the engine entities at [`GAME_BASE_INDEX`].
pub(crate) fn entity_rows(rev: u64, game: &[(String, Value)]) -> Vec<Value> {
    let mut rows = vec![
        json!({ "index": RENDERER, "name": "renderer", "rev": rev }),
        json!({ "index": SERVER, "name": "server", "rev": rev }),
    ];
    for (i, (name, _)) in game.iter().enumerate() {
        rows.push(json!({
            "index": GAME_BASE_INDEX + i as u64,
            "name": name,
            "rev": rev,
        }));
    }
    rows
}

/// `facts.list` reply: a full snapshot in the delta envelope Studio's entity
/// path parses (`revision` + `full` + the row array).
pub(crate) fn facts_collection(ctx: &InspectorRpcCtx<'_>) -> Value {
    // The game gates its fact publishing on this poll (interest window).
    ctx.server.note_facts_requested();
    let rev = next_revision();
    let entities = entity_rows(rev, &gather(ctx).game);
    json!({
        "time": ctx.time_secs,
        "count": entities.len(),
        "revision": rev,
        "full": true,
        "entities": entities,
    })
}

/// `facts.get` reply for one entity index, or `None` for an unknown index.
pub(crate) fn facts_get(ctx: &InspectorRpcCtx<'_>, index: u64) -> Option<Value> {
    // Counted as a facts poll, same as `facts.list` (interest window).
    ctx.server.note_facts_requested();
    let snap = gather(ctx);
    let rev = REVISION.load(Ordering::Relaxed);
    if index >= GAME_BASE_INDEX {
        let (_, groups) = snap.game.get((index - GAME_BASE_INDEX) as usize)?;
        return Some(json!({
            "index": index,
            "name": snap.game[(index - GAME_BASE_INDEX) as usize].0,
            "rev": rev,
            "components": game_fact_components(groups),
        }));
    }
    match index {
        RENDERER => Some(json!({
            "index": RENDERER,
            "name": "renderer",
            "rev": rev,
            "components": renderer_components(&snap),
        })),
        SERVER => Some(json!({
            "index": SERVER,
            "name": "server",
            "rev": rev,
            "components": [perf_component(&snap)],
        })),
        _ => None,
    }
}

/// Read the current state into a plain snapshot (main thread, pure reads).
pub(crate) fn gather(ctx: &InspectorRpcCtx<'_>) -> FactsSnapshot {
    let mut snap = FactsSnapshot::default();

    // `frame`: the profiler's published summary (fps / frame ms).
    let systems = crate::system_profiler::snapshot_for_inspector();
    if let Some(summary) = systems.get("summary") {
        let get = |key: &str| summary.get(key).and_then(Value::as_f64).unwrap_or(0.0);
        snap.frame = Some(FrameSummary {
            fps_avg: get("fps_avg"),
            frame_ms_avg: get("frame_ms_avg"),
            frame_ms_last: get("frame_ms_last"),
        });
    }

    // `perf`: the sim thread's latest one-second window (`None` until it
    // publishes the first one).
    snap.perf = ctx
        .server
        .perf_snapshot()
        .map(|(_, value)| (*value).clone());

    // Game facts: latest published snapshot, sorted by name (the sim thread
    // keeps a `BTreeMap`, so object iteration order is the index order).
    snap.game = ctx
        .server
        .game_facts_snapshot()
        .and_then(|(_, value)| {
            value
                .as_object()
                .map(|obj| obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        })
        .unwrap_or_default();

    #[cfg(feature = "client")]
    if let Some(client) = ctx.client_engine {
        let r = client.renderer();
        snap.surface = Some(SurfaceFacts {
            present_mode: r.present_mode(),
            vsync: r.vsync_enabled(),
            benchmark: r.benchmark_enabled(),
            swapchain: r.swapchain_layout().map(|(w, h, f)| SwapchainFacts {
                width: w,
                height: h,
                format: format!("{f:?}"),
            }),
        });
        let upload = r.scene_upload_stats();
        let stats = r.scene.stats();
        snap.scene = Some(SceneFacts {
            slots: upload.slots,
            upload_meta_bytes: upload.meta_bytes as u64,
            upload_geo_bytes: upload.geo_bytes as u64,
            persistent_slots: stats.persistent_slots,
            geos: stats.geos,
            meta_capacity: stats.meta_capacity,
            geo_capacity: stats.geo_capacity,
            clear_epoch: stats.clear_epoch,
        });
        let vram = r.vram_usage();
        snap.memory = Some(MemoryFacts {
            mesh: vram.meshes,
            tex: vram.textures,
            mat: vram.materials,
            targets: vram.targets,
            scene: vram.scene,
        });
        let (multi_draw_indirect, indirect_first_instance) = r.indirect_features();
        snap.gpu = Some(GpuFacts {
            adapter: r.adapter_label(),
            multi_draw_indirect,
            indirect_first_instance,
        });
        snap.render = Some(render_facts(r.frame_profile()));
    }
    snap
}

fn push_scalar(scalars: &mut Vec<(String, f64)>, key: &str, v: impl Into<f64>) {
    scalars.push((key.to_string(), v.into()));
}

/// Flatten the profile: every scalar field (top level + nested stat structs)
/// plus graph node timings. One row per scalar; names are the field paths
/// with `_` separators (`mesh_stats_indirect_batches`, …).
#[cfg(feature = "client")]
fn render_facts(p: &deerpunk_engine_renderer::RenderFrameProfile) -> RenderFacts {
    let mut scalars: Vec<(String, f64)> = Vec::new();
    push_scalar(&mut scalars, "extract_ms", p.extract_ms);
    push_scalar(&mut scalars, "prep_ms", p.prep_ms);
    push_scalar(&mut scalars, "prep_ui_ms", p.prep_ui_ms);
    push_scalar(&mut scalars, "prep_snapshot_ms", p.prep_snapshot_ms);
    push_scalar(&mut scalars, "prep_cull_ms", p.prep_cull_ms);
    push_scalar(&mut scalars, "prep_audio_ms", p.prep_audio_ms);
    push_scalar(&mut scalars, "game_frame_ui_ms", p.game_frame_ui_ms);
    push_scalar(&mut scalars, "surface_acquire_ms", p.surface_acquire_ms);
    push_scalar(&mut scalars, "after_host_ui_ms", p.after_host_ui_ms);
    push_scalar(&mut scalars, "encoder_finish_ms", p.encoder_finish_ms);
    push_scalar(&mut scalars, "queue_submit_ms", p.queue_submit_ms);
    push_scalar(&mut scalars, "after_submit_ms", p.after_submit_ms);
    push_scalar(&mut scalars, "after_present_ms", p.after_present_ms);
    push_scalar(&mut scalars, "after_encode_ms", p.after_encode_ms);
    push_scalar(&mut scalars, "encode_ms", p.total_encode_ms);
    push_scalar(&mut scalars, "total_encode_ms", p.total_encode_ms);
    push_scalar(&mut scalars, "mesh_gpu_uploads", p.mesh_gpu_uploads);
    push_scalar(&mut scalars, "mesh_gpu_cached", p.mesh_gpu_cached);
    push_scalar(&mut scalars, "width", p.width);
    push_scalar(&mut scalars, "height", p.height);
    push_scalar(&mut scalars, "mesh_draws", p.mesh_draws);
    push_scalar(&mut scalars, "mesh_index_count", p.mesh_index_count as f64);
    push_scalar(&mut scalars, "sprite_instances", p.sprite_instances);
    push_scalar(&mut scalars, "hud_instances", p.hud_instances);
    push_scalar(
        &mut scalars,
        "particle_upload_bytes",
        p.particle_upload_bytes as f64,
    );
    push_scalar(&mut scalars, "terrain_draws", p.terrain_draws);
    push_scalar(&mut scalars, "point_lights", p.point_lights);
    push_scalar(&mut scalars, "debug_verts", p.debug_verts);

    let g = &p.extract_gpu;
    push_scalar(
        &mut scalars,
        "extract_gpu_material_uploads",
        g.material_uploads,
    );
    push_scalar(
        &mut scalars,
        "extract_gpu_material_cached",
        g.material_cached,
    );
    push_scalar(&mut scalars, "extract_gpu_skinned_draws", g.skinned_draws);
    push_scalar(&mut scalars, "extract_gpu_terrain_draws", g.terrain_draws);
    push_scalar(&mut scalars, "extract_gpu_scene_slots", g.scene_slots);
    push_scalar(&mut scalars, "extract_gpu_resolve_ms", g.resolve_ms);
    push_scalar(&mut scalars, "extract_gpu_extractor_ms", g.extractor_ms);
    push_scalar(&mut scalars, "extract_gpu_scene_inserts", g.scene_inserts);
    push_scalar(&mut scalars, "extract_gpu_scene_updates", g.scene_updates);
    push_scalar(&mut scalars, "extract_gpu_scene_removes", g.scene_removes);
    push_scalar(&mut scalars, "extract_gpu_post_ms", g.post_ms);
    push_scalar(&mut scalars, "extract_gpu_sync_world_ms", g.sync_world_ms);
    push_scalar(
        &mut scalars,
        "extract_gpu_sync_world_unchanged",
        g.sync_world_unchanged,
    );

    let m = &p.mesh_stats;
    push_scalar(
        &mut scalars,
        "mesh_stats_draws_submitted",
        m.draws_submitted,
    );
    push_scalar(
        &mut scalars,
        "mesh_stats_indirect_batches",
        m.indirect_batches,
    );
    push_scalar(
        &mut scalars,
        "mesh_stats_indirect_commands",
        m.indirect_commands,
    );
    push_scalar(
        &mut scalars,
        "mesh_stats_caster_commands",
        m.caster_commands,
    );
    push_scalar(&mut scalars, "mesh_stats_tris_drawn", m.tris_drawn as f64);
    push_scalar(&mut scalars, "mesh_stats_uniforms_ms", m.uniforms_ms);
    push_scalar(
        &mut scalars,
        "mesh_stats_mesh_for_draw_ms",
        m.mesh_for_draw_ms,
    );
    push_scalar(&mut scalars, "mesh_stats_draw_encode_ms", m.draw_encode_ms);
    push_scalar(&mut scalars, "scene_candidates", p.scene_candidates);
    push_scalar(&mut scalars, "scene_visible", p.scene_visible);
    // Commands the GPU cull zeroed this run (candidates minus kept visible).
    push_scalar(
        &mut scalars,
        "scene_zero_cmds",
        p.scene_candidates.saturating_sub(p.scene_visible),
    );
    push_scalar(&mut scalars, "scene_occluded", p.scene_occluded);
    push_scalar(&mut scalars, "transparent_sort_ms", p.transparent_sort_ms);
    push_scalar(&mut scalars, "transparent_sorted", p.transparent_sorted);
    // `r_transparent_sort` strategy as a bit: 1 = gpu, 0 = cpu.
    push_scalar(
        &mut scalars,
        "transparent_sort_gpu",
        f64::from(p.transparent_sort_mode == "gpu"),
    );

    let t = &p.tonemap_ui;
    push_scalar(&mut scalars, "tonemap_ui_chain_ms", t.chain_ms);
    push_scalar(&mut scalars, "tonemap_ui_post_ms", t.post_ms);
    push_scalar(&mut scalars, "tonemap_ui_capture_ms", t.capture_ms);
    push_scalar(&mut scalars, "tonemap_ui_ui_sync_ms", t.ui_sync_ms);
    push_scalar(&mut scalars, "tonemap_ui_ui_draw_ms", t.ui_draw_ms);
    push_scalar(&mut scalars, "tonemap_ui_ui_blit_ms", t.ui_blit_ms);

    let h = &p.speeds_hud;
    push_scalar(&mut scalars, "speeds_hud_dip_count", h.dip_count);
    push_scalar(&mut scalars, "speeds_hud_shader_bind", h.shader_bind);
    push_scalar(&mut scalars, "speeds_hud_render_passes", h.render_passes);
    push_scalar(&mut scalars, "speeds_hud_bind_groups", h.bind_groups);
    let pages = h.texture_pages;
    push_scalar(&mut scalars, "speeds_hud_texture_pages", pages.pages);
    push_scalar(&mut scalars, "speeds_hud_texture_slots_used", pages.used);
    push_scalar(
        &mut scalars,
        "speeds_hud_texture_slots_total",
        pages.capacity,
    );
    push_scalar(&mut scalars, "speeds_hud_texture_switches", pages.switches);
    push_scalar(&mut scalars, "speeds_hud_texture_rebuilds", pages.rebuilds);
    push_scalar(&mut scalars, "speeds_hud_vertex_binds", h.vertex_binds);
    push_scalar(&mut scalars, "speeds_hud_index_binds", h.index_binds);
    push_scalar(&mut scalars, "speeds_hud_indirect_draws", h.indirect_draws);
    push_scalar(
        &mut scalars,
        "speeds_hud_frame_total_tris",
        h.frame_total_tris,
    );
    push_scalar(&mut scalars, "speeds_hud_drawn_batches", h.drawn_batches);
    push_scalar(&mut scalars, "speeds_hud_drawn_commands", h.drawn_commands);
    push_scalar(&mut scalars, "speeds_hud_drawn_tris", h.drawn_tris);
    push_scalar(
        &mut scalars,
        "speeds_hud_visible_world_lights",
        h.visible_world_lights,
    );
    push_scalar(
        &mut scalars,
        "speeds_hud_visible_dyn_lights",
        h.visible_dyn_lights,
    );
    push_scalar(
        &mut scalars,
        "speeds_hud_visible_sun_lights",
        h.visible_sun_lights,
    );
    push_scalar(
        &mut scalars,
        "speeds_hud_visible_instances",
        h.visible_instances,
    );
    push_scalar(
        &mut scalars,
        "speeds_hud_visible_occluders",
        h.visible_occluders,
    );

    let nodes = p
        .graph_nodes
        .iter()
        .map(|n| (n.name.clone(), n.ms as f64))
        .collect();
    RenderFacts { scalars, nodes }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stub_snapshot() -> FactsSnapshot {
        FactsSnapshot {
            game: Vec::new(),
            frame: Some(FrameSummary {
                fps_avg: 144.0,
                frame_ms_avg: 6.9,
                frame_ms_last: 7.1,
            }),
            surface: Some(SurfaceFacts {
                present_mode: "fifo".into(),
                vsync: true,
                benchmark: false,
                swapchain: Some(SwapchainFacts {
                    width: 1920,
                    height: 1080,
                    format: "Bgra8Unorm".into(),
                }),
            }),
            scene: Some(SceneFacts {
                slots: 128,
                upload_meta_bytes: 20480,
                upload_geo_bytes: 4096,
                persistent_slots: 128,
                geos: 512,
                meta_capacity: 256,
                geo_capacity: 1024,
                clear_epoch: 2,
            }),
            memory: Some(MemoryFacts {
                mesh: 1 << 20,
                tex: 2 << 20,
                mat: 4096,
                targets: 16 << 20,
                scene: 1 << 16,
            }),
            gpu: Some(GpuFacts {
                adapter: "Apple M3 Max [metal]".into(),
                multi_draw_indirect: true,
                indirect_first_instance: true,
            }),
            render: Some(RenderFacts {
                scalars: vec![
                    ("extract_ms".into(), 0.25),
                    ("mesh_draws".into(), 512.0),
                    ("queue_submit_ms".into(), 1.5),
                ],
                nodes: vec![
                    ("mesh".into(), 0.4),
                    ("mesh".into(), 9.9), // duplicate name collapses
                    ("hud".into(), 0.05),
                ],
            }),
            perf: Some(json!({
                "tickrate": 20.0,
                "tps": 20.0,
                "ticks_total": 42,
                "tick_ms_last": 0.5,
                "tick_ms_avg": 0.6,
                "tick_ms_max": 3.0,
                "skipped_ticks": 1,
            })),
        }
    }

    #[test]
    fn renderer_components_carry_every_group_in_order() {
        let json = serde_json::to_value(renderer_components(&stub_snapshot())).unwrap();
        let slugs: Vec<&str> = json
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["slug"].as_str().unwrap())
            .collect();
        assert_eq!(
            slugs,
            ["frame", "surface", "scene", "memory", "gpu", "render"]
        );
    }

    #[test]
    fn component_values_keep_numbers_and_render_keys() {
        let json = serde_json::to_value(renderer_components(&stub_snapshot())).unwrap();
        let frame = &json[0]["data"];
        assert_eq!(frame["fps_avg"], json!(144.0));
        assert_eq!(frame["frame_ms_last"], json!(7.1));

        let surface = &json[1]["data"];
        assert_eq!(surface["width"], json!(1920));
        assert_eq!(surface["present_mode"], json!("fifo"));
        assert_eq!(surface["vsync"], json!(true));

        assert_eq!(json[2]["data"]["clear_epoch"], json!(2));
        assert_eq!(json[3]["data"]["mesh"], json!(1 << 20));

        let gpu = &json[4]["data"];
        assert_eq!(gpu["adapter"], json!("Apple M3 Max [metal]"));
        assert_eq!(gpu["multi_draw_indirect"], json!(true));

        let render = &json[5]["data"];
        assert_eq!(render["extract_ms"], json!(0.25));
        assert_eq!(render["mesh_draws"], json!(512.0));
        // Graph nodes stay flat; duplicate names collapse to the first entry.
        assert_eq!(render["node_mesh_ms"], json!(0.4));
        assert_eq!(render["node_hud_ms"], json!(0.05));
        assert!(render.get("group").is_none(), "no flat row envelope");
    }

    #[test]
    fn entity_rows_are_index_named_and_revisioned() {
        let rows = entity_rows(7, &[]);
        assert_eq!(
            rows,
            vec![
                json!({ "index": 0, "name": "renderer", "rev": 7 }),
                json!({ "index": 1, "name": "server", "rev": 7 }),
            ]
        );
        let game = vec![
            ("bob".to_string(), json!({ "health": { "hp": 80 } })),
            ("world".to_string(), json!({ "time": { "secs": 1.5 } })),
        ];
        let rows = entity_rows(7, &game);
        assert_eq!(rows[2], json!({ "index": 2, "name": "bob", "rev": 7 }));
        assert_eq!(rows[3], json!({ "index": 3, "name": "world", "rev": 7 }));
    }

    #[test]
    fn game_fact_components_one_per_group() {
        let comps = serde_json::to_value(game_fact_components(&json!({
            "health": { "hp": 80, "max": 100 },
            "label": { "name": "Bob" },
        })))
        .unwrap();
        assert_eq!(comps.as_array().unwrap().len(), 2);
        assert_eq!(comps[0]["slug"], json!("health"));
        assert_eq!(comps[0]["data"]["hp"], json!(80));
        assert_eq!(comps[1]["slug"], json!("label"));
        assert_eq!(comps[1]["data"]["name"], json!("Bob"));
    }

    #[test]
    fn game_fact_validation_accepts_flat_scalars_only() {
        assert!(validate_game_fact(r#"{"health":{"hp":80,"alive":true,"tag":"p1"}}"#).is_ok());
        assert_eq!(
            validate_game_fact("not json"),
            Err(fact_status::INVALID_JSON)
        );
        assert_eq!(
            validate_game_fact("[1,2]"),
            Err(fact_status::INVALID_GROUPS)
        );
        assert_eq!(
            validate_game_fact(r#"{"health":[1]}"#),
            Err(fact_status::INVALID_GROUPS),
            "group must be an object"
        );
        assert_eq!(
            validate_game_fact(r#"{"health":{"nested":{"a":1}}}"#),
            Err(fact_status::INVALID_GROUPS),
            "values must be scalars"
        );
        assert_eq!(
            validate_game_fact(r#"{"health":{"when":null}}"#),
            Err(fact_status::INVALID_GROUPS),
            "null is not a scalar"
        );
        assert_eq!(
            validate_game_fact(&format!(
                r#"{{"health":{{"hp":{}}}}}"#,
                "1".repeat(MAX_FACT_JSON_BYTES + 1)
            )),
            Err(fact_status::CAPACITY),
            "oversized payload rejected before parsing"
        );
        assert_eq!(validate_fact_name(""), Err(fact_status::INVALID_NAME));
        assert_eq!(
            validate_fact_name("renderer"),
            Err(fact_status::INVALID_NAME)
        );
        assert!(validate_fact_name("bob").is_ok());
    }

    #[test]
    fn perf_component_nulls_before_first_snapshot_then_carries_values() {
        let empty = serde_json::to_value(perf_component(&FactsSnapshot::default())).unwrap();
        assert_eq!(empty["slug"], json!("perf"));
        assert!(empty["data"]["tps"].is_null());
        assert_eq!(empty["data"].as_object().unwrap().len(), 7);

        let filled = serde_json::to_value(perf_component(&stub_snapshot())).unwrap();
        assert_eq!(filled["data"]["tps"], json!(20.0));
        assert_eq!(filled["data"]["skipped_ticks"], json!(1));
    }
}
