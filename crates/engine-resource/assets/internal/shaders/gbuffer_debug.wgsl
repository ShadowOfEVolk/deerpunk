// G-buffer debug view (`r_gbuffer_debug`): a fullscreen pass the tonemap
// slot swaps in to show one of the geometry prepass's colour targets raw —
// 1 = the world-normal target (xyz remapped to the visible 0..1 range; the
// cleared zero of pixels no G-buffer shader drew shows black), 2 = the
// albedo target (linear base colour, no lighting). Embedded in the engine:
// this is an inspection view, not material logic.

struct DebugUniform {
    // Destination size in pixels: the scene-sized G-buffer upscales to it.
    screen: vec2<f32>,
    // 1 = normals, 2 = albedo (mirrors `r_gbuffer_debug`).
    mode: u32,
    _pad: u32,
}

@group(0) @binding(0) var gbuffer_tex: texture_2d<f32>;
@group(0) @binding(1) var gbuffer_sampler: sampler;
@group(0) @binding(2) var<uniform> u: DebugUniform;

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
    let texel = textureSample(gbuffer_tex, gbuffer_sampler, uv);
    if (u.mode == 1u) {
        // Zero normal = no G-buffer shader drew here: show it black, not the
        // 0.5 grey a normalize(0) NaN would degrade into.
        if (dot(texel.xyz, texel.xyz) < 1e-6) {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
        return vec4<f32>(normalize(texel.xyz) * 0.5 + 0.5, 1.0);
    }
    return vec4<f32>(texel.rgb, 1.0);
}
