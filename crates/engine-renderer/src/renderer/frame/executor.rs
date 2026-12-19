//! Forward frame: registry-driven dispatch of the feature passes.
//!
//! The executor is the only place that runs pass encoding: it mints
//! [`PassToken`]s (sealed to this module — features cannot construct one) and
//! hands each pass a pass-scoped [`PassEncoder`]. One gate layer applies the
//! declared phase, primary-only-ness, camera mask and the feature's own
//! runtime predicate; the old per-arm skip logic and the scope table are
//! gone.

use crate::frame::context::FrameCtx;
use crate::frame::scope::Phase;
use crate::gpu_timing::GpuFrameTimer;
use crate::render_graph::ForwardPass;
use crate::render_profile::{lap_ms, GraphNodeTiming};
use crate::renderer::feature::{FeatureId, PassDecl, REGISTRY};

/// `r_speeds` GPU group of a pass, in profile order: prepass, Hi-Z, AO, mesh,
/// post. `None` for a pass outside the five groups (sky, shadows, SSIL, …):
/// those stay attributed to the nearest earlier group by the timestamp spans.
fn gpu_group(pass: ForwardPass) -> Option<u8> {
    match pass {
        ForwardPass::GeometryPrepass | ForwardPass::DepthSnapshot => Some(0),
        ForwardPass::HizBuild | ForwardPass::CullOcclusion => Some(1),
        ForwardPass::AmbientOcclusion => Some(2),
        ForwardPass::Mesh => Some(3),
        ForwardPass::Bloom
        | ForwardPass::TonemapUi
        | ForwardPass::PostFx
        | ForwardPass::GbufferDebug
        | ForwardPass::ShadowDebug
        | ForwardPass::SsilDebug
        | ForwardPass::LightMarkers
        | ForwardPass::Hud
        | ForwardPass::Surfaces
        | ForwardPass::ScreenSprites => Some(4),
        _ => None,
    }
}

/// Sealed proof that the executor (and only the executor) dispatched a pass.
///
/// The struct is public — trait signatures name it — but its field is private
/// to this module, and no constructor is exported: no code outside the
/// executor can mint one, so no code outside the executor can call
/// `RenderFeature::encode`.
pub struct PassToken {
    _seal: (),
}

impl PassToken {
    /// Mint a token for one pass. Private to the executor module.
    fn seal() -> Self {
        Self { _seal: () }
    }
}

/// Pass-scoped command encoder: the executor's single frame encoder, lent to
/// exactly one pass. Derefs to `wgpu::CommandEncoder` so pass bodies keep
/// their encoder call sites; the type in the signatures is what scopes it.
pub struct PassEncoder<'a> {
    encoder: &'a mut wgpu::CommandEncoder,
    _pass: ForwardPass,
}

impl<'a> PassEncoder<'a> {
    /// Executor-private: scope one pass off the frame encoder.
    fn new(encoder: &'a mut wgpu::CommandEncoder, pass: ForwardPass) -> Self {
        Self {
            encoder,
            _pass: pass,
        }
    }
}

impl std::ops::Deref for PassEncoder<'_> {
    type Target = wgpu::CommandEncoder;

    fn deref(&self) -> &Self::Target {
        self.encoder
    }
}

impl std::ops::DerefMut for PassEncoder<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.encoder
    }
}

fn push_graph_timing(
    ctx: &mut FrameCtx<'_>,
    name: &str,
    lap_start: std::time::Instant,
    skipped: bool,
) {
    let ms = lap_start.elapsed().as_secs_f32() * 1000.0;
    ctx.prof.graph_nodes.push(GraphNodeTiming {
        name: name.to_string(),
        ms,
        skipped,
    });
}

/// Execute one registry entry for the given phase: provider prepares first
/// (camera phase), then the entry's declared pass behind the executor's gates.
fn run_entry(
    entry: &crate::renderer::feature::RegistryEntry,
    r: &mut crate::renderer::Renderer,
    ctx: &mut FrameCtx<'_>,
    encoder: &mut wgpu::CommandEncoder,
    phase: Phase,
    timer: Option<&mut GpuFrameTimer>,
) {
    // A post walk must not record another skipped run of every camera pass
    // (and vice versa). Providers without a pass belong to the camera walk.
    if entry.decl.is_some_and(|decl| decl.phase != phase) {
        return;
    }
    if matches!(phase, Phase::Camera) {
        dispatch_prepare(entry.feature, r, ctx);
    }
    if let Some(decl) = entry.decl {
        run_pass(entry.feature, decl, r, ctx, encoder, timer);
    }
}

/// Encode one declared pass behind the single gate layer.
fn run_pass(
    id: FeatureId,
    decl: PassDecl,
    r: &mut crate::renderer::Renderer,
    ctx: &mut FrameCtx<'_>,
    encoder: &mut wgpu::CommandEncoder,
    timer: Option<&mut GpuFrameTimer>,
) {
    let name = decl.pass.name();
    let lap_start = *ctx.lap;

    if (decl.primary_only && !ctx.primary)
        || (decl.mask != 0 && ctx.snapshot.pass_mask & decl.mask == 0)
        || !dispatch_enabled(id, decl.pass, r, ctx)
    {
        let _ = lap_ms(ctx.lap);
        push_graph_timing(ctx, name, lap_start, true);
        return;
    }

    // Record the GPU group start immediately before the group's first running
    // pass; `mark_group` ignores repeats and levels below `r_speeds 3`.
    if let Some(timer) = timer {
        if let Some(group) = gpu_group(decl.pass) {
            timer.mark_group(encoder, group);
        }
    }

    debug_assert!(
        !decl.zone.is_empty(),
        "every pass declares a profiling zone"
    );
    #[cfg(any(feature = "tracy", profiler_recorder))]
    let _render_profile =
        crate::profile_active().then(|| crate::gamelib_profile::zone_scope(decl.zone));

    let mut enc = PassEncoder::new(encoder, decl.pass);
    dispatch_encode(id, decl.pass, r, ctx, &mut enc, PassToken::seal());
    // Keep the lap chain uniform: the next pass measures from here (the old
    // pass bodies each reset the lap at their tail).
    let _ = lap_ms(ctx.lap);
    push_graph_timing(ctx, name, lap_start, false);
}

/// Run the feature registry in static order on the frame encoder (HDR /
/// surface views come from `FrameCtx`, per-frame slots through `ctx.res`).
pub fn run_frame_graph(
    r: &mut crate::renderer::Renderer,
    ctx: &mut FrameCtx<'_>,
    encoder: &mut wgpu::CommandEncoder,
    phase: Phase,
    mut timer: Option<&mut GpuFrameTimer>,
) {
    // Depth is owned by the per-camera depth pool (provider), not the graph.
    for i in 0..REGISTRY.len() {
        run_entry(&REGISTRY[i], r, ctx, encoder, phase, timer.as_deref_mut());
    }
}

const CLUSTER_PREPARE: &str = "cluster_prepare";

fn dispatch_prepare(id: FeatureId, r: &mut crate::renderer::Renderer, ctx: &mut FrameCtx<'_>) {
    use crate::renderer::feature::RenderFeature;
    use crate::renderer::features::prelude::*;
    match id {
        FeatureId::Prep => {}
        FeatureId::LightGrid => {}
        FeatureId::DepthTargets => DepthTargets::prepare(r, ctx),
        FeatureId::TextureSet => TextureSet::prepare(r, ctx),
        FeatureId::TerrainSplat => TerrainSplatFeature::prepare(r, ctx),
        FeatureId::GpuCull => GpuCull::prepare(r, ctx),
        FeatureId::ClusteredLights => {
            if ctx.snapshot.pass_mask & deerpunk_engine_common::components::cam_pass::MESH == 0 {
                return;
            }
            #[cfg(any(feature = "tracy", profiler_recorder))]
            let _zone = crate::profile_active()
                .then(|| crate::gamelib_profile::zone_scope("render/cluster_prepare"));
            let start = std::time::Instant::now();
            ClusteredLights::prepare(r, ctx);
            // The next pass (Hi-Z) must not inherit CPU light assignment.
            *ctx.lap = std::time::Instant::now();
            let ms = ctx.lap.duration_since(start).as_secs_f32() * 1000.0;
            ctx.prof.cluster_ms += ms;
            ctx.prof.graph_nodes.push(GraphNodeTiming {
                name: CLUSTER_PREPARE.to_owned(),
                ms,
                skipped: false,
            });
        }
        FeatureId::Sky
        | FeatureId::Sprites
        | FeatureId::Transparent
        | FeatureId::Mesh
        | FeatureId::Hiz
        | FeatureId::Ao
        | FeatureId::Ssil
        | FeatureId::Volumetric
        | FeatureId::Particles
        | FeatureId::Debug
        | FeatureId::Bloom
        | FeatureId::Post
        | FeatureId::LightMarkers
        | FeatureId::Hud
        | FeatureId::Surfaces => {}
        FeatureId::Ddgi => Ddgi::prepare(r, ctx),
        FeatureId::Decals => DecalsFeature::prepare(r, ctx),
    }
}

fn dispatch_enabled(
    id: FeatureId,
    pass: ForwardPass,
    r: &crate::renderer::Renderer,
    ctx: &FrameCtx<'_>,
) -> bool {
    use crate::renderer::feature::RenderFeature;
    use crate::renderer::features::prelude::*;
    match id {
        // Prep declares a pass, so it reaches this match; the pure providers
        // below do not (no declared pass → `run_pass` is never called for
        // them), their arm only keeps the match exhaustive.
        FeatureId::Prep => Prep::enabled(pass, r, ctx),
        FeatureId::LightGrid => LightGrid::enabled(pass, r, ctx),
        FeatureId::DepthTargets
        | FeatureId::TextureSet
        | FeatureId::TerrainSplat
        | FeatureId::GpuCull
        | FeatureId::ClusteredLights => false,
        FeatureId::Sky => Sky::enabled(pass, r, ctx),
        FeatureId::Sprites => Sprites::enabled(pass, r, ctx),
        FeatureId::Transparent => TransparentSort::enabled(pass, r, ctx),
        FeatureId::Mesh => MeshFeature::enabled(pass, r, ctx),
        FeatureId::Hiz => Hiz::enabled(pass, r, ctx),
        FeatureId::Ao => AmbientOcclusion::enabled(pass, r, ctx),
        FeatureId::Decals => DecalsFeature::enabled(pass, r, ctx),
        FeatureId::Ssil => Ssilvb::enabled(pass, r, ctx),
        FeatureId::Volumetric => VolumetricLighting::enabled(pass, r, ctx),
        FeatureId::Ddgi => Ddgi::enabled(pass, r, ctx),
        FeatureId::Particles => Particles::enabled(pass, r, ctx),
        FeatureId::Debug => DebugLines::enabled(pass, r, ctx),
        FeatureId::Bloom => Bloom::enabled(pass, r, ctx),
        FeatureId::Post => Post::enabled(pass, r, ctx),
        FeatureId::LightMarkers => LightMarkers::enabled(pass, r, ctx),
        FeatureId::Hud => Hud::enabled(pass, r, ctx),
        FeatureId::Surfaces => Surfaces::enabled(pass, r, ctx),
    }
}

fn dispatch_encode(
    id: FeatureId,
    pass: ForwardPass,
    r: &mut crate::renderer::Renderer,
    ctx: &mut FrameCtx<'_>,
    enc: &mut PassEncoder<'_>,
    token: PassToken,
) {
    use crate::renderer::feature::RenderFeature;
    use crate::renderer::features::prelude::*;
    match id {
        // Prep declares a pass, so it reaches this match; the pure providers
        // below do not (no declared pass → `run_pass` is never called for
        // them), their arm only keeps the match exhaustive.
        FeatureId::Prep => Prep::encode(pass, r, ctx, enc, token),
        FeatureId::LightGrid => LightGrid::encode(pass, r, ctx, enc, token),
        FeatureId::DepthTargets
        | FeatureId::TextureSet
        | FeatureId::TerrainSplat
        | FeatureId::GpuCull
        | FeatureId::ClusteredLights => {}
        FeatureId::Sky => Sky::encode(pass, r, ctx, enc, token),
        FeatureId::Sprites => Sprites::encode(pass, r, ctx, enc, token),
        FeatureId::Transparent => TransparentSort::encode(pass, r, ctx, enc, token),
        FeatureId::Mesh => MeshFeature::encode(pass, r, ctx, enc, token),
        FeatureId::Hiz => Hiz::encode(pass, r, ctx, enc, token),
        FeatureId::Ao => AmbientOcclusion::encode(pass, r, ctx, enc, token),
        FeatureId::Decals => DecalsFeature::encode(pass, r, ctx, enc, token),
        FeatureId::Ssil => Ssilvb::encode(pass, r, ctx, enc, token),
        FeatureId::Volumetric => VolumetricLighting::encode(pass, r, ctx, enc, token),
        FeatureId::Ddgi => Ddgi::encode(pass, r, ctx, enc, token),
        FeatureId::Particles => Particles::encode(pass, r, ctx, enc, token),
        FeatureId::Debug => DebugLines::encode(pass, r, ctx, enc, token),
        FeatureId::Bloom => Bloom::encode(pass, r, ctx, enc, token),
        FeatureId::Post => Post::encode(pass, r, ctx, enc, token),
        FeatureId::LightMarkers => LightMarkers::encode(pass, r, ctx, enc, token),
        FeatureId::Hud => Hud::encode(pass, r, ctx, enc, token),
        FeatureId::Surfaces => Surfaces::encode(pass, r, ctx, enc, token),
    }
}

/// ASCII render-graph block for `r_speeds`: a file-tree listing of the frame's
/// passes with CPU ms, generated from the feature registry (single source of
/// truth with the executor).
///
/// `frame -> cam -> post`: camera passes run per camera in order, post passes
/// run once per target after all cameras. Group rows show the phase total.
/// Passes that were gated out show `skip` instead of a time. Multiple cameras
/// sum and mark `xN`.
pub fn format_graph_speeds_lines(
    profile: &crate::render_profile::RenderFrameProfile,
) -> Vec<String> {
    use crate::frame::scope::Phase;

    // Registry order split by phase (no hand-maintained pass lists).
    let camera: Vec<&'static str> = REGISTRY
        .iter()
        .filter_map(|e| match e.feature {
            FeatureId::ClusteredLights => Some(CLUSTER_PREPARE),
            _ => e
                .decl
                .filter(|d| d.phase == Phase::Camera)
                .map(|d| d.pass.name()),
        })
        .collect();
    let post: Vec<&'static str> = REGISTRY
        .iter()
        .filter_map(|e| e.decl)
        .filter(|d| d.phase == Phase::Post)
        .map(|d| d.pass.name())
        .collect();

    // Aggregate this frame's timings by pass name (sum ms, runs, any real run).
    let mut acc: std::collections::HashMap<&str, (f32, u32, bool)> =
        std::collections::HashMap::new();
    for node in &profile.graph_nodes {
        let e = acc.entry(node.name.as_str()).or_insert((0.0, 0, false));
        e.0 += node.ms;
        e.1 += 1;
        e.2 |= !node.skipped;
    }

    let cell = |name: &str| -> String {
        match acc.get(name) {
            Some(&(_, runs, true)) if runs > 1 => {
                let ms = acc[name].0;
                format!("{ms:.2}x{runs}")
            }
            Some(&(ms, _, true)) => format!("{ms:.2}"),
            _ => "skip".to_string(),
        }
    };
    let rows = |passes: &[&'static str]| -> (Vec<(&'static str, String)>, f32) {
        let rows = passes.iter().map(|p| (*p, cell(p))).collect();
        let total = passes
            .iter()
            .map(|p| acc.get(*p).map_or(0.0, |e| e.0))
            .sum();
        (rows, total)
    };
    let (cam_rows, cam_total) = rows(&camera);
    let (post_rows, post_total) = rows(&post);

    // Uniform columns: widest pass name and widest ms cell.
    let name_w = camera
        .iter()
        .chain(post.iter())
        .map(|p| p.len())
        .max()
        .unwrap_or(0);
    let ms_w = cam_rows
        .iter()
        .chain(post_rows.iter())
        .map(|(_, c)| c.len())
        .chain([
            format!("{cam_total:.2}").len(),
            format!("{post_total:.2}").len(),
        ])
        .max()
        .unwrap_or(0);

    let branch = |last: bool| if last { "`-- " } else { "|-- " };
    let row =
        |prefix: &str, name: &str, cell: &str| format!("{prefix}{name:<name_w$}  {cell:>ms_w$}");

    let mut lines = Vec::new();
    let listed = profile.graph_nodes_cpu_ms();
    let other = (profile.total_encode_ms - listed).max(0.0);
    lines.push(format!(
        "graph {:.2} ms (+{:.2} outside passes)",
        listed, other
    ));
    if profile.graph_nodes.is_empty() {
        return lines;
    }
    lines.push("frame".to_string());
    lines.push(row(branch(false), "cam", &format!("{cam_total:.2}")));
    for (i, (name, cell)) in cam_rows.iter().enumerate() {
        let last = i + 1 == cam_rows.len();
        lines.push(row(&format!("|   {}", branch(last)), name, cell));
    }
    lines.push(row(branch(true), "post", &format!("{post_total:.2}")));
    for (i, (name, cell)) in post_rows.iter().enumerate() {
        let last = i + 1 == post_rows.len();
        lines.push(row(&format!("    {}", branch(last)), name, cell));
    }
    lines
}

#[cfg(test)]
mod speeds_tests {
    use super::*;
    use crate::render_profile::{GraphNodeTiming, RenderFrameProfile};

    fn node(name: &str, ms: f32, skipped: bool) -> GraphNodeTiming {
        GraphNodeTiming {
            name: name.to_string(),
            ms,
            skipped,
        }
    }

    #[test]
    fn graph_speeds_tree_and_aggregation() {
        let mut p = RenderFrameProfile::default();
        p.graph_nodes = vec![
            node("upload_prep", 0.1, false),
            node("sky", 0.0, true),
            node("cluster_prepare", 0.2, false),
            node("cluster_prepare", 0.3, false),
            node("mesh", 1.5, false),
            node("mesh", 1.5, false),
            node("bloom", 0.4, false),
            node("hud", 0.2, false),
            node("tonemap_ui", 0.3, false),
            node("post_fx", 0.2, false),
        ];
        p.total_encode_ms = 4.7;
        let lines = format_graph_speeds_lines(&p);
        assert!(lines
            .iter()
            .any(|l| l.contains("cluster_prepare") && l.ends_with("0.50x2")));
        assert!(
            lines.iter().any(|l| l.contains("ambient_occlusion")),
            "{lines:?}"
        );
        assert!(lines[0].starts_with("graph 4.70 ms"), "{})", lines[0]);
        assert_eq!(lines[1], "frame");
        assert!(lines[2].starts_with("|-- cam"), "{}", lines[2]);
        assert!(lines[2].contains("3.60"), "{}", lines[2]);
        let tree = lines.join("\n");
        assert!(tree.contains("`-- post"), "{tree}");
        assert!(tree.contains("|   `-- debug"), "{tree}");
        assert!(tree.contains("|   |-- hiz_build"), "{tree}");
        assert!(tree.contains("|   |-- geometry_prepass"), "{tree}");
        assert!(tree.contains("|   |-- cull_occlusion"), "{tree}");
        assert!(tree.contains("|   |-- sun_shadow"), "{tree}");
        assert!(tree.contains("    |-- bloom"), "{tree}");
        assert!(tree.contains("    |-- tonemap_ui"), "{tree}");
        assert!(tree.contains("    `-- screen_sprites"), "{tree}");
    }
}
