#@vertex none
// Bloom prefilter: HDR target → mip 0, 13-tap downsample.
// Every tap is scaled by the current effective exposure first, so the
// threshold lives in post-exposure units and does not drift with eye
// adaptation. Firefly clamp caps tap luminance before the knee test.

struct BloomParams {
    texel_size: vec2<f32>, // 1 / source (HDR) size, texel units for the taps
    threshold: f32,        // soft-knee threshold, post-exposure luminance
    knee: f32,             // knee half-width as a fraction of the threshold
    clamp_max: f32,        // firefly clamp on tap luminance
    exposure: f32,         // current effective exposure
    _pad: vec2<f32>,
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

// One prefilter tap: NaN / infinite texels dropped, exposure scale, firefly
// clamp on luminance, negatives clamped away (HDR can hold negative
// components after some filters). `max` does not remove a NaN, and a single
// NaN tap would spread through the whole chain.
fn tap(uv: vec2<f32>) -> vec3<f32> {
    let raw = textureSample(input_tex, input_sampler, uv).rgb;
    let bad = !(raw.r >= 0.0) || !(raw.g >= 0.0) || !(raw.b >= 0.0)
        || raw.r > 6.0e4 || raw.g > 6.0e4 || raw.b > 6.0e4;
    var c = select(max(raw, vec3<f32>(0.0)), vec3<f32>(0.0), bad) * params.exposure;
    let lum = luminance(c);
    let capped = min(lum, params.clamp_max);
    c = c * (capped / max(lum, 1e-4));
    return c;
}

// Standard quadratic knee around `threshold` with half-width
// `threshold * knee`; above the knee the excess is linear.
fn luminance_excess(lum: f32, threshold: f32, knee: f32) -> f32 {
    let width = max(threshold * knee, 0.001);
    let x = lum - threshold + width;
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 2.0 * width {
        return lum - threshold;
    }
    return (x * x) / (4.0 * width);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let o = params.texel_size;
    // 13-tap downsample (Jimenez, SIGGRAPH 2014); weights sum to 1.
    var colour = tap(in.uv) * 0.125;
    colour += tap(in.uv + o * vec2<f32>(-1.0, -1.0)) * 0.125;
    colour += tap(in.uv + o * vec2<f32>( 1.0, -1.0)) * 0.125;
    colour += tap(in.uv + o * vec2<f32>( 1.0,  1.0)) * 0.125;
    colour += tap(in.uv + o * vec2<f32>(-1.0,  1.0)) * 0.125;
    colour += tap(in.uv + o * vec2<f32>(-2.0, -2.0)) * 0.03125;
    colour += tap(in.uv + o * vec2<f32>( 2.0, -2.0)) * 0.03125;
    colour += tap(in.uv + o * vec2<f32>( 2.0,  2.0)) * 0.03125;
    colour += tap(in.uv + o * vec2<f32>(-2.0,  2.0)) * 0.03125;
    colour += tap(in.uv + o * vec2<f32>(-2.0,  0.0)) * 0.0625;
    colour += tap(in.uv + o * vec2<f32>( 0.0, -2.0)) * 0.0625;
    colour += tap(in.uv + o * vec2<f32>( 2.0,  0.0)) * 0.0625;
    colour += tap(in.uv + o * vec2<f32>( 0.0,  2.0)) * 0.0625;

    let lum = luminance(colour);
    let excess = luminance_excess(lum, params.threshold, params.knee);
    if excess <= 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    // Normalise against the threshold (the white point): output stays
    // proportional when the threshold moves. The old `1 - threshold`
    // normalisation degenerated at the new default threshold of 1.0.
    let out_colour = colour * (excess / max(params.threshold, 1e-4));
    return vec4<f32>(max(out_colour, vec3<f32>(0.0)), 1.0);
}
