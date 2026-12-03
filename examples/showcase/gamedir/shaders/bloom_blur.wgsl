#@vertex none
// Separable 9-tap Gaussian blur. soft_or_horizontal > 0.5 = H, else V.

struct BloomParams {
    threshold: f32,
    intensity: f32,
    soft_or_horizontal: f32,
    max_brightness: f32,
}

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var input_sampler: sampler;
@group(0) @binding(2) var<uniform> params: BloomParams;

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

const WEIGHTS: array<f32, 9> = array<f32, 9>(
    0.0162, 0.0541, 0.1216, 0.1945, 0.2272, 0.1945, 0.1216, 0.0541, 0.0162,
);

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dim = vec2<f32>(textureDimensions(input_tex));
    let texel = 1.0 / dim;
    var colour = vec3<f32>(0.0);
    for (var i: i32 = 0; i < 9; i = i + 1) {
        let offset = f32(i - 4);
        var uv_off: vec2<f32>;
        if params.soft_or_horizontal > 0.5 {
            uv_off = vec2<f32>(texel.x * offset, 0.0);
        } else {
            uv_off = vec2<f32>(0.0, texel.y * offset);
        }
        colour = colour + textureSample(input_tex, input_sampler, in.uv + uv_off).rgb * WEIGHTS[i];
    }
    return vec4<f32>(colour, 1.0);
}
