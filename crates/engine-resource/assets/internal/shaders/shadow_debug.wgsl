// Sun-shadow cascade debug view (`r_shadow_debug`): a fullscreen pass the
// tonemap slot swaps in to show one cascade's depth layer of the sun shadow
// map raw — casters bright (near), never-drawn texels (the clear value 1)
// black. The receiver pass already wrote the layer earlier this frame, so
// the view reads what the PCSS sampling sees. Embedded in the engine: this
// is an inspection view, not shadow logic.

struct ShadowDebugUniform {
    // Destination size in pixels (the tonemap target).
    screen: vec2<f32>,
    // Sun shadow map size in texels (one cascade layer, square).
    map_size: vec2<f32>,
};

@group(0) @binding(0) var shadow_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> u: ShadowDebugUniform;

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
    let px = clamp(vec2<i32>(floor(uv * u.map_size)), vec2<i32>(0), vec2<i32>(u.map_size) - vec2<i32>(1));
    let depth = textureLoad(shadow_tex, px, 0).x;
    // Texels no caster drew stay at the clear value 1.0: black, not white.
    if (depth >= 1.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return vec4<f32>(vec3<f32>(1.0 - depth), 1.0);
}
