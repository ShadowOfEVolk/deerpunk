#@vertex none
// Hosek horizon/zenith (linear) + day_fade in params[7].w from gamelib `shared-sky`.
// `camera_pos.w` = scene time (seconds) for twinkle / debris.

#include "inc/sky_common.wgsl"

struct SkyUniform {
    inv_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    sun_dir: vec4<f32>,
    camera_pos: vec4<f32>,
    params: array<vec4<f32>, 8>,
    sky_color: vec4<f32>,
    zenith: vec4<f32>,
};

@group(0) @binding(0) var<uniform> sky: SkyUniform;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

const NIGHT_SKY: vec3<f32> = vec3<f32>(0.0025, 0.0040, 0.0110);
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var ndc = vec2<f32>(0.0, 0.0);
    if vi == 0u {
        ndc = vec2(-1.0, -1.0);
    } else if vi == 1u {
        ndc = vec2(3.0, -1.0);
    } else {
        ndc = vec2(-1.0, 3.0);
    }
    var out: VsOut;
    // z = 1 matches the cleared far depth so the sky pass can reject pixels the world already drew.
    out.pos = vec4(ndc, 1.0, 1.0);
    out.ndc = ndc;
    return out;
}

fn day_fade_from_sun(sun_z: f32) -> f32 {
    return smoothstep(-0.35, 0.12, sun_z);
}

fn star_hash3(p: vec3<f32>) -> vec3<f32> {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yxz + 33.33);
    return fract((q.xxy + q.yxx) * q.zyx);
}

fn star_hash1(p: vec3<f32>) -> f32 {
    return star_hash3(p).x;
}

const TAU: f32 = 6.2831853;
const PI: f32 = 3.14159265;

fn dir_from_equirect_uv(uv: vec2<f32>) -> vec3<f32> {
    let phi = (uv.x - 0.5) * TAU;
    let theta = uv.y * PI;
    let s = sin(theta);
    return normalize(vec3<f32>(cos(phi) * s, sin(phi) * s, cos(theta)));
}

fn equirect_uv_from_dir(d: vec3<f32>) -> vec2<f32> {
    let n = normalize(d);
    let phi = atan2(n.y, n.x);
    let theta = acos(clamp(n.z, -1.0, 1.0));
    return vec2(phi / TAU + 0.5, theta / PI);
}

/// One star catalog layer: cell ids are integers → stable hash; brightness from angular distance on S².
fn star_layer_equirect(
    dir: vec3<f32>,
    cells: vec2<f32>,
    layer: f32,
    threshold: f32,
    ang_size: f32,
    time: f32,
) -> f32 {
    let uv = equirect_uv_from_dir(dir);
    let base = floor(uv * cells);
    var acc = 0.0;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let cid = base + vec2<f32>(f32(i), f32(j));
            let id = vec3<f32>(cid.x, cid.y, layer);
            let h = star_hash1(id);
            if h < threshold {
                continue;
            }
            let rnd = star_hash3(id + vec3<f32>(13.0, 7.0, 19.0));
            let star_uv = (cid + rnd.xy) / cells;
            let star_dir = dir_from_equirect_uv(star_uv);
            let cos_ang = clamp(dot(normalize(dir), star_dir), -1.0, 1.0);
            let ang = acos(cos_ang);
            let size = ang_size * mix(0.85, 1.45, rnd.z);
            var bright = smoothstep(size, size * 0.32, ang) * (0.45 + 0.55 * h);
            let tw = star_hash3(id + vec3<f32>(2.0, 11.0, 5.0));
            if tw.z > 0.78 {
                let phase = tw.x * TAU;
                let rate = mix(1.2, 4.5, tw.y);
                bright *= 0.32 + 0.68 * (0.5 + 0.5 * sin(time * rate + phase));
            }
            acc += bright;
        }
    }
    return acc;
}

fn orbit_basis(axis: vec3<f32>) -> mat3x3<f32> {
    let a = normalize(axis);
    let up_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(a.z) > 0.92);
    let t = normalize(cross(a, up_ref));
    let b = cross(a, t);
    return mat3x3<f32>(t, b, a);
}

/// Rare slow satellite / debris streaks on fixed orbits (world-space, camera-independent).
fn space_debris(dir: vec3<f32>, time: f32, strength: f32) -> vec3<f32> {
    if strength < 0.001 {
        return vec3(0.0);
    }
    let d = normalize(dir);
    var glow = 0.0;
    for (var n = 0; n < 7; n++) {
        let sid = f32(n) + 40.0;
        let h = star_hash3(vec3(sid, 9.0, 3.0));
        if h.x < 0.55 {
            continue;
        }
        let axis = normalize(h * 2.0 - vec3(1.0));
        let basis = orbit_basis(axis);
        let speed = mix(0.035, 0.11, h.y);
        let omega = h.z * TAU + time * speed;
        let head = normalize(basis * vec3(cos(omega), sin(omega), 0.0));
        let tail_len = mix(0.06, 0.14, h.y);
        let steps = 14;
        for (var k = 0; k < steps; k++) {
            let u = f32(k) / f32(steps - 1);
            let w = omega - u * tail_len;
            let p = normalize(basis * vec3(cos(w), sin(w), 0.0));
            let ang = acos(clamp(dot(d, p), -1.0, 1.0));
            let width = mix(0.00055, 0.00025, u);
            glow += smoothstep(width, 0.0, ang) * (1.0 - u) * (1.0 - u);
        }
        let head_ang = acos(clamp(dot(d, head), -1.0, 1.0));
        glow += smoothstep(0.0009, 0.0, head_ang) * 1.8;
    }
    let col = mix(vec3<f32>(0.75, 0.82, 1.0), vec3<f32>(1.0, 0.92, 0.78), star_hash1(vec3(time * 0.01, 3.0, 7.0)));
    return col * glow * 0.22 * strength;
}

fn night_stars(dir: vec3<f32>, night: f32, above_horizon: f32, moon_dir: vec3<f32>, time: f32) -> vec3<f32> {
    if night < 0.02 || above_horizon < 0.02 {
        return vec3<f32>(0.0);
    }
    let zenith_fade = smoothstep(0.03, 0.28, dir.z);
    var strength = night * above_horizon * zenith_fade;

    let md = dot(normalize(dir), moon_dir);
    // No sparkles on the moon disc or in its tight glow (avoids grain in the halo).
    strength *= 1.0 - smoothstep(0.99945, 0.99968, md);
    strength *= 1.0 - pow(max(md, 0.0), 48.0) * 0.85;

    if strength < 0.001 {
        return vec3(0.0);
    }

    var s = 0.0;
    s += star_layer_equirect(dir, vec2(384.0, 192.0), 0.0, 0.9972, 0.00185, time);
    s += star_layer_equirect(dir, vec2(768.0, 384.0), 1.0, 0.9988, 0.00125, time) * 0.45;

    let tint = mix(vec3<f32>(0.82, 0.88, 1.0), vec3<f32>(1.0, 0.95, 0.86), star_hash1(normalize(dir) * 50.0));

    var col = s * 1.25 * tint * strength;
    // col += space_debris(dir, time, strength);
    return col;
}

fn sky_color_for_dir(dir: vec3<f32>) -> vec3<f32> {
    var day_fade = sky.params[7].w;
    if day_fade < 0.001 {
        day_fade = day_fade_from_sun(sky.sun_dir.z);
    }

    let sun = normalize(sky.sun_dir.xyz);
    let sun_z = sun.z;
    let night = 1.0 - day_fade;
    let zenith = max(sky.zenith.xyz, vec3<f32>(0.001));
    let horizon = max(sky.sky_color.rgb, vec3<f32>(0.012, 0.016, 0.032));
    let sun_glow = sky.sky_color.w;

    // Smooth across the geometric horizon — no hard split between upper/lower hemisphere.
    let above_horizon = smoothstep(-0.15, 0.10, dir.z);
    let elev = max(dir.z, 0.0);
    let dome = mix(horizon, zenith, pow(elev, 0.38));
    let sky_dome = mix(NIGHT_SKY, dome, day_fade);
    let under_haze = mix(NIGHT_SKY, horizon * 0.42, day_fade);
    var col = mix(under_haze, sky_dome, above_horizon);

    let toward_sun = pow(max(dot(dir, sun), 0.0), 10.0);
    col += horizon * sun_glow * toward_sun * day_fade * above_horizon;

    let twilight = (1.0 - smoothstep(0.0, 0.38, abs(sun_z))) * night;
    col += vec3<f32>(1.0, 0.38, 0.10) * pow(max(dot(dir, sun), 0.0), 6.0) * twilight * 0.45 * above_horizon;

    let cos_sun = dot(dir, sun);
    let sun_disc = smoothstep(0.99982, 0.99993, cos_sun) * smoothstep(-0.02, 0.04, dir.z);
    let warm = mix(vec3<f32>(1.0, 0.55, 0.12), vec3<f32>(1.0, 0.98, 0.92), clamp(sun_z * 3.0, 0.0, 1.0));
    col += warm * sun_disc * 5.0 * sky.sun_dir.w;

    let moon = -sun;
    let md = dot(dir, moon);
    let moon_up = smoothstep(-0.02, 0.06, moon.z);
    let moon_disc = smoothstep(0.99952, 0.99972, md) * moon_up;
    let moon_glow = pow(max(md, 0.0), 64.0) * 0.12;
    col += vec3<f32>(0.82, 0.86, 1.0) * (moon_disc * 0.75 + moon_glow) * night * above_horizon;

    col += night_stars(dir, night, above_horizon, normalize(moon), sky.camera_pos.w);
    return clamp(col, vec3<f32>(0.0), vec3<f32>(64.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dir = sky_view_ray_dir(sky.inv_view_proj, in.ndc);
    return vec4(sky_color_for_dir(dir), 1.0);
}
