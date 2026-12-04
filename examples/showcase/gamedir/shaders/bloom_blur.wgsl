#@vertex none
// Bloom mip filter.
// mode 0: 13-tap downsample from the previous mip (replace blend).
// mode 1: 9-tap tent upsample into the next larger mip; the engine binds
//         ONE/ONE additive blending so the larger mip accumulates.
// texel_size is 1/size of the mip the taps are spaced in: the source mip for
// downsamples, the destination mip for upsamples.

struct BloomMipParams {
    texel_size: vec2<f32>,
    mode: f32,
    _pad: f32,
}

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var input_sampler: sampler;
@group(0) @binding(2) var<uniform> params: BloomMipParams;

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

fn downsample13(uv: vec2<f32>) -> vec3<f32> {
    let o = params.texel_size;
    // 13-tap downsample (Jimenez, SIGGRAPH 2014); weights sum to 1.
    var colour = textureSample(input_tex, input_sampler, uv).rgb * 0.125;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>(-1.0, -1.0)).rgb * 0.125;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>( 1.0, -1.0)).rgb * 0.125;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>( 1.0,  1.0)).rgb * 0.125;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>(-1.0,  1.0)).rgb * 0.125;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>(-2.0, -2.0)).rgb * 0.03125;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>( 2.0, -2.0)).rgb * 0.03125;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>( 2.0,  2.0)).rgb * 0.03125;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>(-2.0,  2.0)).rgb * 0.03125;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>(-2.0,  0.0)).rgb * 0.0625;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>( 0.0, -2.0)).rgb * 0.0625;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>( 2.0,  0.0)).rgb * 0.0625;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>( 0.0,  2.0)).rgb * 0.0625;
    return colour;
}

fn upsample_tent9(uv: vec2<f32>) -> vec3<f32> {
    let o = params.texel_size;
    // 3x3 tent; weights sum to 1 (energy conserving).
    var colour = textureSample(input_tex, input_sampler, uv).rgb * 0.25;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>(-1.0,  0.0)).rgb * 0.125;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>( 1.0,  0.0)).rgb * 0.125;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>( 0.0, -1.0)).rgb * 0.125;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>( 0.0,  1.0)).rgb * 0.125;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>(-1.0, -1.0)).rgb * 0.0625;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>( 1.0, -1.0)).rgb * 0.0625;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>( 1.0,  1.0)).rgb * 0.0625;
    colour += textureSample(input_tex, input_sampler, uv + o * vec2<f32>(-1.0,  1.0)).rgb * 0.0625;
    return colour;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if params.mode < 0.5 {
        return vec4<f32>(downsample13(in.uv), 1.0);
    }
    return vec4<f32>(upsample_tent9(in.uv), 1.0);
}
