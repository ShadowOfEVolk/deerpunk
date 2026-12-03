#@vertex none
// 2D cloud sheet: 3-octave value-noise FBM projected on the layer plane
// (view ray ∩ plane at `params.z` meters above the camera eye). Tinted from
// the sky horizon (`sky_color.rgb`) — no hardcoded lit/shade pair.
// Output is premultiplied (cloud pipeline is One, OneMinusSrcAlpha).

#include "inc/sky_common.wgsl"

struct CloudUniform {
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    params: vec4<f32>,   // x = coverage, y = mode (0 soft / 1 dither), z = layer height (m), w = wind speed
    time: vec4<f32>,     // x = game_time (s), y = pattern scale
    sky_color: vec4<f32>, // rgb = horizon, w = sun glow
};

@group(0) @binding(0) var<uniform> cloud: CloudUniform;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var ndc = vec2<f32>(0.0, 0.0);
    if vi == 0u { ndc = vec2(-1.0, -1.0); }
    else if vi == 1u { ndc = vec2(3.0, -1.0); }
    else { ndc = vec2(-1.0, 3.0); }
    var out: VsOut;
    out.pos = vec4(ndc, 0.0, 1.0);
    out.ndc = ndc;
    return out;
}

/// Base noise cell size in meters at scale 1 (larger = broader clouds).
const NOISE_METERS: f32 = 300.0;
/// Alpha cap: clouds stay translucent over the sky.
const MAX_ALPHA: f32 = 0.62;

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + vec3<f32>(33.33, 33.33, 33.33));
    return fract((p3.x + p3.y) * p3.z);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

/// 3 octaves of value noise, normalized back to 0..1.
fn fbm(p: vec2<f32>) -> f32 {
    var acc = 0.5 * value_noise(p);
    acc += 0.25 * value_noise(p * 2.03 + vec2<f32>(19.7, -7.3));
    acc += 0.125 * value_noise(p * 4.11 + vec2<f32>(-3.1, 23.7));
    return acc / 0.875;
}

/// Cheap ordered 2x2 dither for r_cloud_mode 1 (no soft alpha).
fn bayer2(px: vec2<f32>) -> f32 {
    let g = vec2<i32>(floor(px));
    return f32((g.x & 1) | ((g.y & 1) << 1)) * 0.25 + 0.125;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let rd = sky_view_ray_dir(cloud.inv_view_proj, in.ndc);
    if rd.z < 0.02 {
        return vec4(0.0);
    }
    let cam = cloud.camera_pos.xyz;
    let coverage = clamp(cloud.params.x, 0.0, 1.0);
    let layer = max(cloud.params.z, 40.0);
    let scale = max(cloud.time.y, 0.25);
    let wind = cloud.params.w;

    // Ray ∩ layer plane, scrolled by wind (params.w × time), scaled by time.y.
    let t = layer / rd.z;
    let scroll = vec2<f32>(cloud.time.x * wind, cloud.time.x * wind * 0.63);
    let q = (cam.xy + rd.xy * t + scroll) / (NOISE_METERS * scale);

    let n = fbm(q);
    // coverage → threshold: 0 = clear, 1 = overcast.
    let thr = mix(0.86, 0.16, coverage);
    var a = smoothstep(thr, thr + 0.16, n);

    // Fade the sheet into the horizon haze.
    a *= 1.0 - smoothstep(900.0, 2200.0, t);
    a *= smoothstep(0.02, 0.12, rd.z);

    // Density hint: tops of thick cells lighter, bases darker — derived from
    // the same FBM, tinted from the (night-aware) sky horizon.
    let horizon = max(cloud.sky_color.rgb, vec3<f32>(0.012, 0.016, 0.032));
    let core = smoothstep(thr + 0.14, thr + 0.52, n);
    var rgb = horizon * mix(0.66, 1.04, core);

    // Subtle sun-side sheen (2D horizontal lobe, real sun tint).
    let sun = normalize(cloud.sun_dir.xyz);
    let dir_h = normalize(vec2<f32>(rd.x, rd.y) + vec2<f32>(1e-5, 0.0));
    let sun_h = normalize(vec2<f32>(sun.x, sun.y) + vec2<f32>(1e-5, 0.0));
    let lobe = pow(max(dot(dir_h, sun_h), 0.0), 4.0) * smoothstep(0.0, 0.35, sun.z);
    rgb += sun_tint(sun.z) * cloud.sun_dir.w * 0.22 * lobe * (0.35 + 0.65 * core);
    rgb = min(rgb, vec3<f32>(1.0));

    if cloud.params.y > 0.5 {
        a = select(0.0, MAX_ALPHA, bayer2(in.pos.xy) < a);
    }
    a = min(a, MAX_ALPHA);
    return vec4(rgb * a, a);
}
