#@vertex none
// Film grain (darkdemo grain.frag). Input/output: linear LDR (sRGB encode on sRGB swapchain).

struct GrainParams {
    screen: vec2<f32>,
    frame: f32,
    noise_size: f32,
    strength: f32,
    scale: f32,
    _pad0: f32,
    _pad1: f32,
}

@group(0) @binding(0) var screen_tex: texture_2d<f32>;
@group(0) @binding(1) var noise_tex: texture_2d<f32>;
@group(0) @binding(2) var screen_sampler: sampler;
@group(0) @binding(3) var noise_sampler: sampler;
@group(0) @binding(4) var<uniform> params: GrainParams;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = positions[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

fn hash21(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let col = textureSample(screen_tex, screen_sampler, in.uv).rgb;
    let tile = params.noise_size * max(params.scale, 1.0);
    let offset = vec2<f32>(
        hash21(vec2<f32>(params.frame, 17.0)),
        hash21(vec2<f32>(params.frame, 41.0)),
    ) * params.noise_size;
    let nuv = fract((in.pos.xy + offset) / tile);
    let grain = textureSample(noise_tex, noise_sampler, nuv).r;
    let out_col = col + (grain - 0.5) * params.strength;
    return vec4<f32>(out_col, 1.0);
}
