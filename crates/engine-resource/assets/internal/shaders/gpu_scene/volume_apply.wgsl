// The trace stores opacity alongside radiance. Reconstruct only
// matching samples, so foreground silhouettes stay sharp at half resolution.
struct View {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var volume: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let depth = textureLoad(depth_tex, vec2<i32>(pos.xy), 0);
    let z = 1.0 / max(view.inv_proj[2].w * depth + view.inv_proj[3].w, 0.00002);
    let size = textureDimensions(volume);
    let texel = pos.xy * vec2<f32>(size) / vec2<f32>(textureDimensions(depth_tex)) - 0.5;
    let base = vec2<i32>(floor(texel));
    let f = fract(texel);
    var sum = vec4<f32>(0.0);
    var weights = 0.0;
    for (var i = 0; i < 4; i++) {
        let offset = vec2<i32>(i & 1, i >> 1);
        let xy = clamp(base + offset, vec2<i32>(0), vec2<i32>(size) - 1);
        let tap = textureLoad(volume, xy, 0);
        let w = select(1.0 - f, f, offset == vec2<i32>(1));
        let uv = (vec2<f32>(xy) + 0.5) / vec2<f32>(size);
        let d = textureLoad(depth_tex, vec2<i32>(uv * vec2<f32>(textureDimensions(depth_tex))), 0);
        let sample_z = 1.0 / max(view.inv_proj[2].w * d + view.inv_proj[3].w, 0.00002);
        let dz = (sample_z - z) / (0.04 * z + 0.5);
        let weight = w.x * w.y / (1.0 + dz * dz);
        sum += tap * weight;
        weights += weight;
    }
    return sum / max(weights, 0.05);
}
