#@vertex none
#include "internal://shaders/inc/color_space.wgsl"

struct Globals {
    screen: vec2<f32>,
    _pad: vec2<f32>,
}

@group(0) @binding(0) var<uniform> globals: Globals;
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;
// Per-draw translations. Instance 0 is reserved: it stays (0,0) and the hud
// blit quad draws with it. UI draws read their own translation.
@group(2) @binding(0) var<storage, read> draw_translation: array<vec2<f32>>;

struct VsIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
}

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
}

@vertex
fn vs_main(v: VsIn, @builtin(instance_index) instance: u32) -> VsOut {
    var o: VsOut;
    let pos = v.pos + draw_translation[instance];
    let x = (pos.x / globals.screen.x) * 2.0 - 1.0;
    let y = 1.0 - (pos.y / globals.screen.y) * 2.0;
    o.clip = vec4<f32>(x, y, 0.0, 1.0);
    o.uv = v.uv;
    o.color = v.color;
    return o;
}

@fragment
fn fs_main(v: VsOut) -> @location(0) vec4<f32> {
    // UI texture: Rgba8UnormSrgb → sample is linear. Vertex color: sRGB bytes /255 from RmlUi.
    let t_lin = textureSample(tex, samp, v.uv);
    let v_srgb = clamp(v.color, vec4<f32>(0.0), vec4<f32>(1.0));
    let rgb_lin = t_lin.rgb * srgb_to_linear(v_srgb.rgb);
    let a = t_lin.a * v_srgb.a;
    return vec4<f32>(rgb_lin, a);
}
