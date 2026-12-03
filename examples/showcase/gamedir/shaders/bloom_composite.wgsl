#@vertex none
// hdr + bloom * intensity → HDR

struct BloomParams {
    threshold: f32,
    intensity: f32,
    soft_or_horizontal: f32,
    max_brightness: f32,
}

@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var bloom_tex: texture_2d<f32>;
@group(0) @binding(2) var tex_sampler: sampler;
@group(0) @binding(3) var<uniform> params: BloomParams;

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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let hdr = textureSample(hdr_tex, tex_sampler, in.uv).rgb;
    let bloom = textureSample(bloom_tex, tex_sampler, in.uv).rgb;
    // Tiny dither like darkdemo bloom_add
    let dither = fract(sin(dot(floor(in.uv * vec2<f32>(textureDimensions(hdr_tex))), vec2<f32>(12.9898, 78.233))) * 43758.5453) - 0.5;
    let b = bloom + vec3<f32>(dither / 255.0);
    return vec4<f32>(hdr + b * params.intensity, 1.0);
}
