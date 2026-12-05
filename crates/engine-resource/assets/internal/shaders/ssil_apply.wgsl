// Screen-space indirect lighting with visibility bitmask (`r_ssil 1`), step 2
// of 3: the composite. A fullscreen pass that renders into the HDR target
// with additive blending right after the mesh pass, so bloom and the
// exposure probe meter the lit frame WITH the indirect light already in it:
// `indirect * albedo * intensity`. The indirect target may run at a scaled
// size (`r_ssil_scale`) — the linear sampler upsamples it. The visibility
// half of the trace output is deliberately not read here: AO is the engine's
// separate `r_ao` pass, and SSIL must not darken the direct light.
//
// Embedded in the engine (an internal post-mesh composite, like the AO
// compute shaders), not gamedir material logic.

struct SsilApplyUniform {
    // Destination (scene) size in pixels — the uv the fullscreen fragment
    // maps from `frag_coord`.
    screen: vec2<f32>,
    // `r_ssil_intensity` — indirect strength.
    intensity: f32,
    _pad: f32,
}

@group(0) @binding(0) var ssil_tex: texture_2d<f32>;
@group(0) @binding(1) var albedo_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var<uniform> u: SsilApplyUniform;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    return vec4<f32>(pos[vid], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag_coord: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = frag_coord.xy / max(u.screen, vec2<f32>(1.0));
    let indirect = textureSample(ssil_tex, linear_sampler, uv).rgb;
    let albedo = textureSample(albedo_tex, linear_sampler, uv).rgb;
    // Additive: rgb accumulates, alpha contributes nothing to the HDR.
    return vec4<f32>(indirect * albedo * vec3<f32>(u.intensity), 0.0);
}
