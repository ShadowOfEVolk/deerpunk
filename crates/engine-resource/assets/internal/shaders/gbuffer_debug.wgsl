// G-buffer debug view (`r_gbuffer_debug`): a fullscreen pass the tonemap
// slot swaps in to show one of the geometry prepass's colour targets raw —
// 1 = the world-normal target (xyz remapped to the visible 0..1 range; the
// cleared zero of pixels no G-buffer shader drew shows black), 2 = the
// albedo target (linear base colour, no lighting), 3 = the AO feature's
// denoised visibility as grayscale (white = unoccluded; `r_ao 2`).
// Embedded in the engine: this is an inspection view, not material logic.

struct DebugUniform {
    // Destination size in pixels: the scene-sized G-buffer upscales to it.
    screen: vec2<f32>,
    // 1 = normals, 2 = albedo, 3 = AO visibility (mirrors the setters).
    mode: u32,
    _pad: u32,
}

@group(0) @binding(0) var gbuffer_tex: texture_2d<f32>;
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
    // AO is R32Float, which does not require float32 filtering support.
    let texel = textureLoad(gbuffer_tex, vec2<i32>(uv * vec2<f32>(textureDimensions(gbuffer_tex))), 0);
    if (u.mode == 1u) {
        // Zero normal = no G-buffer shader drew here: show it black, not the
        // 0.5 grey a normalize(0) NaN would degrade into.
        if (dot(texel.xyz, texel.xyz) < 1e-6) {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
        return vec4<f32>(normalize(texel.xyz) * 0.5 + 0.5, 1.0);
    }
    if (u.mode == 3u) {
        // Denoised AO visibility: 1 = unoccluded shows white.
        return vec4<f32>(vec3<f32>(texel.r), 1.0);
    }
    return vec4<f32>(texel.rgb, 1.0);
}
