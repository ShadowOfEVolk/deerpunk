#@vertex none
#include "inc/fxaa.wgsl"

@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var hdr_sampler: sampler;
@group(0) @binding(3) var bloom_tex: texture_2d<f32>;

struct Globals {
    screen: vec2<f32>,
    exposure: f32,
    tonemap_mode: f32,
    sun_screen: vec2<f32>,
    sun_intensity: f32,
    godray_strength: f32,
    godray_decay: f32,
    godray_density: f32,
    sun_elevation: f32,
    aa_strength: f32,
    bloom_intensity: f32,
}
@group(0) @binding(2) var<uniform> globals: Globals;

const GODRAY_SAMPLES: i32 = 20;

fn aces_curve(x: f32) -> f32 {
    let a = x * (x * 2.51 + 0.03);
    let b = x * (x * 2.43 + 0.59) + 0.14;
    return a / b;
}

fn reinhard_curve(x: f32, white: f32) -> f32 {
    let w2 = white * white;
    return x * (1.0 + x / w2) / (1.0 + x);
}

fn hable_partial(x: f32) -> f32 {
    let a = 0.15;
    let b = 0.50;
    let c = 0.10;
    let d = 0.20;
    let e = 0.02;
    return (x * (a * x + c * b) + d * e) / (x * (a * x + b) + d * c) - e / c;
}

fn hable_curve(x: f32) -> f32 {
    let exposure_bias = 2.0;
    let white = 11.2;
    let curr = hable_partial(x * exposure_bias) / hable_partial(white);
    return max(curr, 0.0);
}

fn tonemap_luminance(color: vec3<f32>, mode: f32) -> vec3<f32> {
    let lum = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));

    var mapped_lum: f32;
    if mode < 0.5 {
        mapped_lum = aces_curve(lum);
    } else if mode < 1.5 {
        mapped_lum = reinhard_curve(lum, 4.0);
    } else {
        mapped_lum = hable_curve(lum);
    }

    return color * (mapped_lum / max(lum, 0.0001));
}

/// Peak at horizon / civil twilight (matches Hosek `day_fade` band).
fn golden_hour_factor(sun_z: f32) -> f32 {
    let abs_z = abs(sun_z);
    let at_horizon = 1.0 - smoothstep(0.0, 0.38, abs_z);
    let day_fade = smoothstep(-0.35, 0.12, sun_z);
    let civil = (1.0 - day_fade) * smoothstep(-0.28, 0.05, sun_z);
    return clamp(at_horizon * 1.45 + civil * 1.25, 0.25, 2.8);
}

fn sunset_ray_tint(sun_z: f32) -> vec3<f32> {
    let abs_z = abs(sun_z);
    let t = 1.0 - smoothstep(0.0, 0.42, abs_z);
    let deep = vec3<f32>(1.0, 0.42, 0.12);
    let rose = vec3<f32>(1.0, 0.68, 0.38);
    let gold = vec3<f32>(1.0, 0.88, 0.55);
    return mix(gold, mix(rose, deep, t * 0.85), t);
}

fn apply_god_rays(hdr: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let sun_z = globals.sun_elevation;
    let golden = golden_hour_factor(sun_z);
    let strength = globals.godray_strength * globals.sun_intensity * golden;
    if strength < 0.001 {
        return hdr;
    }
    let sun = globals.sun_screen;
    if sun.x < -0.5 || sun.y < -0.5 {
        return hdr;
    }

    let tint = sunset_ray_tint(sun_z);
    let decay_per = mix(globals.godray_decay, 0.975, clamp(golden * 0.55, 0.0, 1.0));
    let density = globals.godray_density * mix(0.85, 1.35, clamp(golden * 0.5, 0.0, 1.0));

    let delta = (uv - sun) * (density / f32(GODRAY_SAMPLES));
    var sample_uv = uv;
    var illumination = 0.0;
    var decay = 1.0;

    for (var i: i32 = 0; i < GODRAY_SAMPLES; i = i + 1) {
        sample_uv = sample_uv - delta;
        let s = textureSampleLevel(hdr_tex, hdr_sampler, sample_uv, 0.0).rgb;
        let lum = max(dot(s, vec3<f32>(0.299, 0.587, 0.114)), 0.0);
        illumination = illumination + lum * decay;
        decay = decay * decay_per;
    }
    illumination = illumination / f32(GODRAY_SAMPLES);

    let dist = length(uv - sun);
    let streak = 1.0 - smoothstep(0.0, 0.92, dist);
    let radial = pow(max(streak, 0.0), mix(1.1, 0.65, clamp(golden * 0.4, 0.0, 1.0)));

    var out = hdr;
    out = out + tint * illumination * strength * radial * 0.72;

    // Low sun disc + soft corona (sunrise/sunset read even without deep trees).
    let halo = exp(-dist * dist / mix(0.035, 0.022, clamp(golden * 0.5, 0.0, 1.0)));
    let corona = exp(-dist * 14.0) * 1.35;
    let sky_wash = exp(-dist * 2.8) * 0.35 * golden;
    out = out + tint * (halo * 0.55 + corona + sky_wash) * strength;

    // Horizon amber lift when sun is low in the sky.
    let horizon_band = smoothstep(0.55, 0.08, uv.y) * golden * 0.12;
    out = out + tint * horizon_band * strength;

    return out;
}

/// Tonemap HDR at `uv` without god rays (neighbor taps for FXAA). The bloom
/// mip chain adds in here too, so the neighbor taps see the composited color.
fn sample_ldr_at(uv: vec2<f32>) -> vec3<f32> {
    let hdr = textureSampleLevel(hdr_tex, hdr_sampler, uv, 0.0).rgb
        + textureSampleLevel(bloom_tex, hdr_sampler, uv, 0.0).rgb * globals.bloom_intensity;
    if globals.tonemap_mode < -0.5 {
        return clamp(hdr, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let exposed = hdr * globals.exposure;
    return clamp(tonemap_luminance(exposed, globals.tonemap_mode), vec3<f32>(0.0), vec3<f32>(1.0));
}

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
fn fs_main(@builtin(position) frag_coord: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = vec2<f32>(frag_coord.xy) / globals.screen;
    // Bloom composites into HDR before god rays / tonemap / FXAA.
    var hdr_color = textureSample(hdr_tex, hdr_sampler, uv).rgb
        + textureSample(bloom_tex, hdr_sampler, uv).rgb * globals.bloom_intensity;
    hdr_color = apply_god_rays(hdr_color, uv);

    if globals.tonemap_mode < -0.5 {
        let passthrough = clamp(hdr_color, vec3<f32>(0.0), vec3<f32>(1.0));
        if globals.aa_strength <= 0.001 {
            return vec4<f32>(passthrough, 1.0);
        }
        let rcp = vec2<f32>(1.0) / max(globals.screen, vec2<f32>(1.0));
        let n = sample_ldr_at(uv + vec2<f32>(0.0, -1.0) * rcp);
        let s = sample_ldr_at(uv + vec2<f32>(0.0, 1.0) * rcp);
        let w = sample_ldr_at(uv + vec2<f32>(-1.0, 0.0) * rcp);
        let e = sample_ldr_at(uv + vec2<f32>(1.0, 0.0) * rcp);
        let nw = sample_ldr_at(uv + vec2<f32>(-1.0, -1.0) * rcp);
        let ne = sample_ldr_at(uv + vec2<f32>(1.0, -1.0) * rcp);
        let sw = sample_ldr_at(uv + vec2<f32>(-1.0, 1.0) * rcp);
        let se = sample_ldr_at(uv + vec2<f32>(1.0, 1.0) * rcp);
        let out = fxaa_from_neighbors(
            passthrough, n, s, w, e, nw, ne, sw, se, globals.aa_strength,
        );
        return vec4<f32>(out, 1.0);
    }

    let exposed = hdr_color * globals.exposure;
    let mapped = tonemap_luminance(exposed, globals.tonemap_mode);
    let ldr = clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0));

    // Linear LDR. The swapchain is sRGB, so the display encodes gamma.
    if globals.aa_strength <= 0.001 {
        return vec4<f32>(ldr, 1.0);
    }

    let rcp = vec2<f32>(1.0) / max(globals.screen, vec2<f32>(1.0));
    let n = sample_ldr_at(uv + vec2<f32>(0.0, -1.0) * rcp);
    let s = sample_ldr_at(uv + vec2<f32>(0.0, 1.0) * rcp);
    let w = sample_ldr_at(uv + vec2<f32>(-1.0, 0.0) * rcp);
    let e = sample_ldr_at(uv + vec2<f32>(1.0, 0.0) * rcp);
    let nw = sample_ldr_at(uv + vec2<f32>(-1.0, -1.0) * rcp);
    let ne = sample_ldr_at(uv + vec2<f32>(1.0, -1.0) * rcp);
    let sw = sample_ldr_at(uv + vec2<f32>(-1.0, 1.0) * rcp);
    let se = sample_ldr_at(uv + vec2<f32>(1.0, 1.0) * rcp);
    let out = fxaa_from_neighbors(ldr, n, s, w, e, nw, ne, sw, se, globals.aa_strength);
    return vec4<f32>(out, 1.0);
}
