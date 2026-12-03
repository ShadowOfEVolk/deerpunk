#@vertex none
// Extract bright pixels (soft knee + firefly cap). Half-res target.

struct BloomParams {
    threshold: f32,
    intensity: f32,
    soft_or_horizontal: f32, // soft_knee in threshold pass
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

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn luminance_excess(lum: f32, threshold: f32, soft_knee: f32) -> f32 {
    let knee = max(threshold * soft_knee, 0.001);
    let x = lum - threshold + knee;
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 2.0 * knee {
        return lum - threshold;
    }
    return (x * x) / (4.0 * knee);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let colour_raw = textureSample(input_tex, input_sampler, in.uv).rgb;
    let lum_raw = luminance(colour_raw);
    let cap = min(lum_raw, params.max_brightness) / max(lum_raw, 0.001);
    let colour = colour_raw * cap;
    let lum = lum_raw * cap;
    let excess = luminance_excess(lum, params.threshold, params.soft_or_horizontal);
    if excess <= 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let out_colour = colour * (excess / max(1.0 - params.threshold, 1e-4));
    return vec4<f32>(out_colour, 1.0);
}
