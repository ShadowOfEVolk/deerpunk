//! `facts` collection — renderer state as flat `{name, group, value}` rows,
//! computed on demand on the main thread when listed (no per-frame cost, no
//! history). Groups: `frame` (profiler window summary), `surface`, `scene`,
//! `render` (last `RenderFrameProfile`), `memory` (VRAM buckets), `gpu`
//! (adapter), `cvars` (`r_*` / `cl_render*`, values verbatim strings).

use serde_json::{json, Value};

use super::InspectorRpcCtx;

/// Value of one fact row: number or string.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum FactValue {
    Num(f64),
    Str(String),
}

/// One `facts.list` row. `name` is unique and sorted (the id field).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FactRow {
    pub name: String,
    pub group: &'static str,
    pub value: FactValue,
}

impl FactRow {
    fn new(group: &'static str, key: &str, value: FactValue) -> Self {
        Self {
            name: format!("{group}.{key}"),
            group,
            value,
        }
    }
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
    pub transient: u32,
    pub upload_meta_bytes: u64,
    pub upload_geo_bytes: u64,
    pub persistent_slots: u32,
    pub transient_slots: u32,
    pub geos: u32,
    pub transient_geos: u32,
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
    /// `r_*` / `cl_render*` cvars, `(name, value)` sorted by name.
    pub cvars: Vec<(String, String)>,
}

/// True → `0`/`1` number, matching the bool facts contract.
fn bit(on: bool) -> f64 {
    if on {
        1.0
    } else {
        0.0
    }
}

/// Pure row builder: sorted by `name`, names unique, numbers stay numbers.
pub(crate) fn build_rows(snap: &FactsSnapshot) -> Vec<FactRow> {
    let mut rows: Vec<FactRow> = Vec::new();
    if let Some(frame) = &snap.frame {
        for (key, v) in [
            ("fps_avg", frame.fps_avg),
            ("frame_ms_avg", frame.frame_ms_avg),
            ("frame_ms_last", frame.frame_ms_last),
        ] {
            rows.push(FactRow::new("frame", key, FactValue::Num(v)));
        }
    }
    if let Some(surface) = &snap.surface {
        rows.push(FactRow::new(
            "surface",
            "benchmark",
            FactValue::Num(bit(surface.benchmark)),
        ));
        rows.push(FactRow::new(
            "surface",
            "format",
            FactValue::Str(
                surface
                    .swapchain
                    .as_ref()
                    .map(|sw| sw.format.clone())
                    .unwrap_or_else(|| "none".into()),
            ),
        ));
        rows.push(FactRow::new(
            "surface",
            "height",
            FactValue::Num(
                surface
                    .swapchain
                    .as_ref()
                    .map_or(0.0, |sw| f64::from(sw.height)),
            ),
        ));
        rows.push(FactRow::new(
            "surface",
            "present_mode",
            FactValue::Str(surface.present_mode.clone()),
        ));
        rows.push(FactRow::new(
            "surface",
            "vsync",
            FactValue::Num(bit(surface.vsync)),
        ));
        rows.push(FactRow::new(
            "surface",
            "width",
            FactValue::Num(
                surface
                    .swapchain
                    .as_ref()
                    .map_or(0.0, |sw| f64::from(sw.width)),
            ),
        ));
    }
    if let Some(scene) = &snap.scene {
        for (key, v) in [
            ("slots", f64::from(scene.slots)),
            ("transient", f64::from(scene.transient)),
            ("upload_meta_bytes", scene.upload_meta_bytes as f64),
            ("upload_geo_bytes", scene.upload_geo_bytes as f64),
            ("persistent_slots", f64::from(scene.persistent_slots)),
            ("transient_slots", f64::from(scene.transient_slots)),
            ("geos", f64::from(scene.geos)),
            ("transient_geos", f64::from(scene.transient_geos)),
            ("meta_capacity", f64::from(scene.meta_capacity)),
            ("geo_capacity", f64::from(scene.geo_capacity)),
            ("clear_epoch", scene.clear_epoch as f64),
        ] {
            rows.push(FactRow::new("scene", key, FactValue::Num(v)));
        }
    }
    if let Some(memory) = &snap.memory {
        for (key, v) in [
            ("mesh", memory.mesh),
            ("tex", memory.tex),
            ("mat", memory.mat),
            ("targets", memory.targets),
            ("scene", memory.scene),
        ] {
            rows.push(FactRow::new("memory", key, FactValue::Num(v as f64)));
        }
    }
    if let Some(gpu) = &snap.gpu {
        rows.push(FactRow::new(
            "gpu",
            "adapter",
            FactValue::Str(gpu.adapter.clone()),
        ));
        rows.push(FactRow::new(
            "gpu",
            "multi_draw_indirect",
            FactValue::Num(bit(gpu.multi_draw_indirect)),
        ));
        rows.push(FactRow::new(
            "gpu",
            "indirect_first_instance",
            FactValue::Num(bit(gpu.indirect_first_instance)),
        ));
    }
    if let Some(render) = &snap.render {
        for (key, v) in &render.scalars {
            rows.push(FactRow::new("render", key, FactValue::Num(*v)));
        }
        // Graph nodes: `render.node_<name>_ms`; duplicate node names collapse
        // to the first entry so names stay unique.
        let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for (name, ms) in &render.nodes {
            if !seen.insert(name.as_str()) {
                continue;
            }
            rows.push(FactRow::new(
                "render",
                &format!("node_{name}_ms"),
                FactValue::Num(*ms),
            ));
        }
    }
    // Cvars: values stay verbatim strings (no number parsing); only
    // render-relevant names make the cut.
    for (cvar, value) in &snap.cvars {
        if cvar.starts_with("r_") || cvar.starts_with("cl_render") {
            rows.push(FactRow::new("cvars", cvar, FactValue::Str(value.clone())));
        }
    }
    rows.sort_by(|a, b| a.name.cmp(&b.name));
    rows
}

/// One row as JSON: `{name, group, value}` with the value number-or-string.
fn row_json(row: &FactRow) -> Value {
    let value = match &row.value {
        FactValue::Num(n) => json!(n),
        FactValue::Str(s) => json!(s),
    };
    json!({ "name": row.name, "group": row.group, "value": value })
}

/// `facts.list` reply (same envelope as the other list collections).
pub(crate) fn facts_collection(ctx: &InspectorRpcCtx<'_>) -> Value {
    let snap = gather(ctx);
    let rows = build_rows(&snap);
    let items: Vec<Value> = rows.iter().map(row_json).collect();
    json!({
        "time": ctx.time_secs,
        "count": items.len(),
        "items": items,
    })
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

    // `cvars`: full dump (already sorted); the builder keeps `r_*`/`cl_render*`.
    snap.cvars = ctx.cvar.dump();

    #[cfg(any(feature = "client", feature = "full"))]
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
            transient: upload.transient,
            upload_meta_bytes: upload.meta_bytes as u64,
            upload_geo_bytes: upload.geo_bytes as u64,
            persistent_slots: stats.persistent_slots,
            transient_slots: stats.transient_slots,
            geos: stats.geos,
            transient_geos: stats.transient_geos,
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
#[cfg(any(feature = "client", feature = "full"))]
fn render_facts(p: &deerpunk_engine_renderer::RenderFrameProfile) -> RenderFacts {
    let mut scalars: Vec<(String, f64)> = Vec::new();
    push_scalar(&mut scalars, "extract_ms", p.extract_ms);
    push_scalar(&mut scalars, "prep_ms", p.prep_ms);
    push_scalar(&mut scalars, "prep_ui_ms", p.prep_ui_ms);
    push_scalar(&mut scalars, "prep_snapshot_ms", p.prep_snapshot_ms);
    push_scalar(&mut scalars, "prep_cull_ms", p.prep_cull_ms);
    push_scalar(&mut scalars, "prep_cull_frustum_ms", p.prep_cull_frustum_ms);
    push_scalar(
        &mut scalars,
        "prep_cull_assemble_ms",
        p.prep_cull_assemble_ms,
    );
    push_scalar(&mut scalars, "prep_cull_gather_ms", p.prep_cull_gather_ms);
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
    push_scalar(&mut scalars, "extract_gpu_resolve_ms", g.resolve_ms);
    push_scalar(&mut scalars, "extract_gpu_extractor_ms", g.extractor_ms);
    push_scalar(&mut scalars, "extract_gpu_scene_inserts", g.scene_inserts);
    push_scalar(&mut scalars, "extract_gpu_scene_updates", g.scene_updates);
    push_scalar(&mut scalars, "extract_gpu_scene_removes", g.scene_removes);
    push_scalar(&mut scalars, "extract_gpu_scene_slots", g.scene_slots);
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
    push_scalar(&mut scalars, "scene_occluded", p.scene_occluded);
    push_scalar(&mut scalars, "transparent_sort_ms", p.transparent_sort_ms);
    push_scalar(&mut scalars, "transparent_sorted", p.transparent_sorted);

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
    push_scalar(&mut scalars, "speeds_hud_vertex_binds", h.vertex_binds);
    push_scalar(&mut scalars, "speeds_hud_index_binds", h.index_binds);
    push_scalar(&mut scalars, "speeds_hud_indirect_draws", h.indirect_draws);
    push_scalar(
        &mut scalars,
        "speeds_hud_frame_total_tris",
        h.frame_total_tris,
    );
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
                transient: 4,
                upload_meta_bytes: 20480,
                upload_geo_bytes: 4096,
                persistent_slots: 124,
                transient_slots: 4,
                geos: 512,
                transient_geos: 8,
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
            cvars: vec![
                ("r_fullbright".to_string(), "0".to_string()),
                ("cl_render_foo".to_string(), "2".to_string()),
                ("r_vsync".to_string(), "1".to_string()),
                ("sv_tickrate".to_string(), "20".to_string()), // filtered out
            ],
        }
    }

    #[test]
    fn rows_are_sorted_unique_and_typed() {
        let rows = build_rows(&stub_snapshot());
        assert!(rows.len() > 10);

        // Sorted by name.
        let names: Vec<&str> = rows.iter().map(|r| r.name.as_str()).collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        assert_eq!(names, sorted, "rows must be sorted by name");

        // Names unique.
        let uniq = std::collections::HashSet::<&str>::from_iter(names.iter().copied());
        assert_eq!(uniq.len(), names.len(), "fact names must be unique");

        // Numbers stay numbers, strings stay strings.
        let find = |name: &str| rows.iter().find(|r| r.name == name).unwrap();
        assert_eq!(find("frame.fps_avg").value, FactValue::Num(144.0));
        assert_eq!(find("scene.clear_epoch").value, FactValue::Num(2.0));
        assert_eq!(
            find("surface.present_mode").value,
            FactValue::Str("fifo".into())
        );
        assert_eq!(find("surface.vsync").value, FactValue::Num(1.0));
        assert_eq!(find("gpu.multi_draw_indirect").value, FactValue::Num(1.0));

        // Graph node duplicates collapse; node names follow the node_<name>_ms form.
        let node_names: Vec<&str> = names
            .iter()
            .copied()
            .filter(|n| n.starts_with("render.node_"))
            .collect();
        assert_eq!(
            node_names,
            vec!["render.node_hud_ms", "render.node_mesh_ms"]
        );

        // Cvars: only `r_*` / `cl_render*` survive, as verbatim strings.
        let cvar_names: Vec<&str> = names
            .iter()
            .copied()
            .filter(|n| n.starts_with("cvars."))
            .collect();
        assert_eq!(
            cvar_names,
            vec!["cvars.cl_render_foo", "cvars.r_fullbright", "cvars.r_vsync"],
            "non-render cvars must be filtered out"
        );
        assert_eq!(
            find("cvars.cl_render_foo").value,
            FactValue::Str("2".into()),
            "cvar values must stay verbatim strings, not parsed numbers"
        );
    }

    #[test]
    fn absent_groups_emit_no_rows() {
        let rows = build_rows(&FactsSnapshot::default());
        assert!(rows.is_empty());

        let mut snap = FactsSnapshot::default();
        snap.frame = Some(FrameSummary::default());
        snap.memory = Some(MemoryFacts::default());
        let rows = build_rows(&snap);
        assert_eq!(rows.len(), 8);
        assert!(rows
            .iter()
            .all(|r| r.name.starts_with("frame.") || r.name.starts_with("memory.")));
    }

    #[test]
    fn row_json_keeps_number_and_string_values() {
        let snap = stub_snapshot();
        let rows = build_rows(&snap);
        let items: Vec<Value> = rows.iter().map(row_json).collect();
        let find = |name: &str| {
            items
                .iter()
                .find(|v| v.get("name").and_then(Value::as_str) == Some(name))
                .unwrap()
        };
        let fps = find("frame.fps_avg");
        assert_eq!(
            fps.get("group").and_then(Value::as_str),
            Some("frame"),
            "group field must carry the group id"
        );
        assert!(
            fps.get("value").is_some_and(Value::is_number),
            "numeric facts must serialize as JSON numbers"
        );
        let mode = find("surface.present_mode");
        assert_eq!(
            mode.get("value").and_then(Value::as_str),
            Some("fifo"),
            "string facts must serialize as JSON strings"
        );
    }
}
