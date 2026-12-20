//! Apply host cvars to the client renderer + debug overlays before encode.

use deerpunk_engine_common::cvar::CvarSystem;
use deerpunk_engine_common::physics::PhysicsBackend;
use deerpunk_engine_common::resource::mesh_registry::MeshRegistry;
use deerpunk_engine_common::world::World;

use crate::client_engine::{ClientEngine, DebugDrawBuf};
use crate::{entity_debug, phys_debug};

/// Vector cvar values (`"8 8 8"`): whitespace-separated, one float per
/// component. `None` on a missing/wrong-shaped value (the caller's default
/// applies — a malformed cvar string never takes down the frame).
fn parse_vec3_f32(s: &str) -> Option<[f32; 3]> {
    // Allocation-free: `apply_renderer_cvars` runs this every frame.
    let mut tokens = s.split_whitespace();
    let x = tokens.next()?.parse().ok()?;
    let y = tokens.next()?.parse().ok()?;
    let z = tokens.next()?.parse().ok()?;
    if tokens.next().is_some() {
        return None;
    }
    Some([x, y, z])
}

fn parse_vec3_u32(s: &str) -> Option<[u32; 3]> {
    let f = parse_vec3_f32(s)?;
    Some(f.map(|x| x.round().max(0.0) as u32))
}

pub fn apply_renderer_cvars(cvar: &CvarSystem, client: &mut ClientEngine) {
    client.set_transform_audit(cvar.get_bool_or("cl_xf_audit", false));
    client.set_transform_fullwalk(cvar.get_bool_or("cl_xf_fullwalk", false));
    let r = client.renderer_mut();
    r.set_fullbright(cvar.get_bool_or("r_fullbright", false));
    r.set_light_quantize(
        cvar.get_f32_or("r_light_bits", 0.0)
            .round()
            .clamp(0.0, 12.0) as u32,
        cvar.get_f32_or("r_light_quantize_rgb", 0.0) >= 0.5,
    );
    r.set_ambient_min(cvar.get_f32_or("r_ambient_min", 0.015));
    let benchmark = cvar.get_bool_or("r_benchmark", false);
    r.set_presentation(
        cvar.get_bool_or("r_vsync", true),
        !benchmark && cvar.get_bool_or("r_low_latency", true),
    );
    r.set_benchmark(benchmark);
    let e = cvar.get_f32_or("r_exposure", 1.0);
    r.set_exposure_override(if e < 0.0 { None } else { Some(e) });
    r.set_exposure_compensation(cvar.get_f32_or("r_exposure_compensation", 0.0));
    r.set_tonemap_mode(cvar.get_f32_or("r_tonemap", -1.0));
    r.set_bloom(
        cvar.get_bool_or("r_bloom", true),
        deerpunk_engine_renderer::renderer::BloomTuning {
            intensity: cvar.get_f32_or("r_bloom_intensity", 0.05),
            threshold: cvar.get_f32_or("r_bloom_threshold", 1.0),
            knee: cvar.get_f32_or("r_bloom_knee", 0.5),
            clamp_max: cvar.get_f32_or("r_bloom_clamp", 16.0),
        },
        cvar.get_f32_or("r_bloom_mips", 6.0),
        cvar.get_f32_or("r_bloom_downscale", 2.0),
    );
    r.set_godrays(
        cvar.get_f32_or("r_godrays", 1.0) >= 0.5,
        cvar.get_f32_or("r_godray_intensity", 0.58),
        cvar.get_f32_or("r_godray_decay", 0.96),
        cvar.get_f32_or("r_godray_density", 1.05),
    );
    let aa_on = cvar.get_f32_or("r_aa", 1.0) >= 0.5;
    r.set_aa_strength(if aa_on { 1.0 } else { 0.0 });
    r.set_cloud_speed(cvar.get_f32_or("r_cloud_speed", 0.04));
    r.set_cloud_mode(cvar.get_f32_or("r_cloud_mode", 0.0).round() as u32);
    r.set_cloud_scale(cvar.get_f32_or("r_cloud_scale", 1.0));
    r.set_sky_turbidity(cvar.get_f32_or("r_sky_turbidity", 3.0));
    let a = cvar.get_f32_or("r_sky_albedo", 0.25).clamp(0.0, 1.0);
    r.set_sky_albedo([a, a, a]);
    r.set_sky_debug_log(cvar.get_f32_or("r_sky_debug", 0.0) >= 0.5);
    r.set_draw_transparent(cvar.get_bool_or("r_drawtransparent", true));
    r.set_merge_bins(cvar.get_usize_or("r_merge_bins", 0) != 0);
    r.set_occlusion(cvar.get_bool_or("r_occlusion", true));
    r.set_gbuffer(cvar.get_bool_or("r_gbuffer", true));
    r.set_gbuffer_debug(cvar.get_f32_or("r_gbuffer_debug", 0.0).round().max(0.0) as u32);
    let ao_mode = cvar.get_f32_or("r_ao", 0.0).round().max(0.0) as u32;
    r.set_ao(ao_mode != 0);
    r.set_ao_debug(ao_mode == 2);
    r.set_ao_radius(cvar.get_f32_or("r_ao_radius", 0.7285));
    r.set_volumetric_lighting(cvar.get_bool_or("r_volumetric_lighting", true));
    r.set_ssil(cvar.get_bool_or("r_ssil", false));
    r.set_ssil_intensity(cvar.get_f32_or("r_ssil_intensity", 6.0));
    r.set_ssil_thickness(cvar.get_f32_or("r_ssil_thickness", 0.5));
    r.set_ssil_scale(cvar.get_f32_or("r_ssil_scale", 1.0));
    r.set_ssil_debug(cvar.get_f32_or("r_ssil_debug", 0.0).round().max(0.0) as u32);
    r.set_ddgi(cvar.get_bool_or("r_ddgi", false));
    // Before the geometry cvars: toggling autofit off must let the same
    // frame's set_spacing / set_dims / set_origin re-apply the manual
    // values (they are no-ops while autofit is on).
    r.set_ddgi_autofit(cvar.get_bool_or("r_ddgi_autofit", true));
    r.set_ddgi_spacing(cvar.get_f32_or("r_ddgi_spacing", 1.0));
    let dims = cvar
        .get_string("r_ddgi_dims")
        .and_then(|s| parse_vec3_u32(&s))
        .unwrap_or([8, 8, 8]);
    r.set_ddgi_dims(dims[0], dims[1], dims[2]);
    let origin = cvar
        .get_string("r_ddgi_origin")
        .and_then(|s| parse_vec3_f32(&s))
        .unwrap_or([0.0; 3]);
    r.set_ddgi_origin(origin);
    r.set_ddgi_rays(cvar.get_f32_or("r_ddgi_rays", 2.0).round().max(1.0) as u32);
    r.set_ddgi_hysteresis(cvar.get_f32_or("r_ddgi_hysteresis", 0.85));
    r.set_ddgi_intensity(cvar.get_f32_or("r_ddgi_intensity", 1.0));
    r.set_render_scale(cvar.get_f32_or("r_render_scale", 1.0));
    r.set_shadows(cvar.get_bool_or("r_shadows", false));
    r.set_shadow_size(cvar.get_f32_or("r_shadow_size", 2048.0).round() as u32);
    r.set_shadow_cascades(cvar.get_f32_or("r_shadow_cascades", 3.0).round() as u32);
    r.set_shadow_near(cvar.get_f32_or("r_shadow_near", 15.0));
    r.set_shadow_range(cvar.get_f32_or("r_shadow_range", 180.0));
    r.set_shadow_softness(cvar.get_f32_or("r_shadow_softness", 0.53));
    r.set_shadow_schedule(cvar.get_f32_or("r_shadow_schedule", 1.0) >= 0.5);
    r.set_shadow_debug(cvar.get_f32_or("r_shadow_debug", 0.0).round().max(0.0) as u32);
    r.set_show_light_sources(cvar.get_bool_or("r_show_light_sources", false));
    r.set_transparent_sort_mode(
        cvar.get_string("r_transparent_sort")
            .as_deref()
            .unwrap_or("cpu"),
    );
    r.set_draw_sky(cvar.get_bool_or("r_drawsky", true));
    r.set_draw_clouds(cvar.get_bool_or("r_drawclouds", true));
    deerpunk_engine_renderer::upload_log::set_enabled(cvar.get_usize_or("r_log_uploads", 0) != 0);
    deerpunk_engine_renderer::bind_log::set_enabled(cvar.get_usize_or("r_logbindgroups", 0) != 0);
    client.set_draw_ui(cvar.get_bool_or("r_drawui", true));
    client
        .ui_controller
        .set_log_widgets(cvar.get_bool_or("ui_log_widgets", false));
    client
        .particles
        .set_capacity(cvar.get_usize_or("r_particles_max", 1 << 20));
}

pub fn build_debug_draw(
    cvar: &CvarSystem,
    client_world: &World,
    server_world: &World,
    physics: &dyn PhysicsBackend,
    meshes: &MeshRegistry,
) -> DebugDrawBuf {
    let mut draw = DebugDrawBuf::new();
    phys_debug::tick(cvar, client_world, server_world, physics, &mut draw);
    entity_debug::tick(cvar, meshes, client_world, &mut draw);
    draw
}

#[cfg(test)]
mod parse_vec3_tests {
    use super::*;

    #[test]
    fn exactly_three_whitespace_separated_components() {
        assert_eq!(parse_vec3_f32("8 8 8"), Some([8.0; 3]));
        assert_eq!(parse_vec3_f32("  1\t2\n3 "), Some([1.0, 2.0, 3.0]));
        // Wrong shape stays None: the caller's default applies.
        assert_eq!(parse_vec3_f32("8 8"), None);
        assert_eq!(parse_vec3_f32("8 8 8 8"), None);
        assert_eq!(parse_vec3_f32("8 x 8"), None);
        assert_eq!(parse_vec3_u32("4.6 2 0"), Some([5, 2, 0]));
    }
}
