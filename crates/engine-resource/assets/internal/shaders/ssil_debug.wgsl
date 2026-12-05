// Screen-space indirect lighting with visibility bitmask (`r_ssil_debug`):
// the tonemap slot draws the trace's output raw instead of the tonemapped
// scene — 1 = the indirect radiance (rgb), 2 = the sector visibility
// (the trace's alpha, what a bitmask-AO view would show), 3 = the farthest
// contributing ray distance as a fraction of `r_ssil_thickness`'s sibling
// radius (0 = nothing contributed inside the radius: open sky or empty
// space). Inspection views, not material logic.

struct SsilDebugUniform {
    // Destination size in pixels (the scaled indirect target upsamples).
    screen: vec2<f32>,
    // 1 = radiance, 2 = visibility, 3 = ray distance.
    mode: u32,
    // Sample radius (world units) the ray distances are normalized by.
    radius: f32,
}

@group(0) @binding(0) var ssil_tex: texture_2d<f32>;
@group(0) @binding(1) var ray_dist_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var<uniform> u: SsilDebugUniform;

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
    let ssil = textureSample(ssil_tex, linear_sampler, uv);
    if (u.mode == 2u) {
        return vec4<f32>(vec3<f32>(ssil.a), 1.0);
    }
    if (u.mode == 3u) {
        let ray_size = vec2<f32>(textureDimensions(ray_dist_tex));
        let texel = vec2<i32>(min(uv * ray_size, ray_size - 1.0));
        let dist = textureLoad(ray_dist_tex, texel, 0).r;
        return vec4<f32>(vec3<f32>(dist / max(u.radius, 1e-3)), 1.0);
    }
    return vec4<f32>(ssil.rgb, 1.0);
}
