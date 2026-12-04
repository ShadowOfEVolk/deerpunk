#@vertex none
// Auto-exposure luminance probe step. Writes one f32 (log-luminance box
// average) per texel into an R32Float target; the staging readback reads
// 4 bytes per texel. Mode 0: HDR → 256x256 (log(lum + 1e-4)); mode 1:
// log-luminance 256x256 → 64x64. Each output texel averages a 4x4 tap box
// over its source footprint (nearest texels, textureLoad — no sampler).

struct LuminanceParams {
    source_texel: vec2<f32>, // 1 / source texture size
    mode: f32,
    _pad: f32,
}

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: LuminanceParams;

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
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    // Probe targets are fixed by the engine: mode 0 renders at 256x256,
    // mode 1 at 64x64. The 4x4 tap spacing spans the source footprint of one
    // output texel (spacing = src/dest/4, at least one texel).
    let src_i = vec2<i32>(textureDimensions(input_tex));
    let src = vec2<f32>(src_i);
    let dest = select(vec2<f32>(256.0, 256.0), vec2<f32>(64.0, 64.0), params.mode > 0.5);
    let spacing = max(src / dest / 4.0, vec2<f32>(1.0));
    let center = (floor(pos.xy) + 0.5) * src / dest;

    var sum = 0.0;
    for (var j: i32 = 0; j < 4; j = j + 1) {
        for (var i: i32 = 0; i < 4; i = i + 1) {
            let off = vec2<f32>(f32(i) - 1.5, f32(j) - 1.5) * spacing;
            let t = clamp(vec2<i32>(round(center + off)), vec2<i32>(0), src_i - 1);
            let s = textureLoad(input_tex, t, 0);
            if params.mode < 0.5 {
                let lum = dot(s.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
                // A NaN or infinite HDR texel meters as black: one would
                // otherwise poison the average, and with it the exposure.
                let safe = select(lum, 0.0, !(lum >= 0.0) || lum > 6.0e4);
                sum = sum + log(safe + 1e-4);
            } else {
                sum = sum + s.r;
            }
        }
    }
    return vec4<f32>(sum / 16.0, 0.0, 0.0, 1.0);
}
