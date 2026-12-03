// Shared sky / outdoor lighting math (included by sky, cloud, voxel shaders).
// CPU: `ohmyblock_shared_sky` (`NIGHT_SKY_LINEAR`, `SUN_TAU`, `SkyEnvironment`).

const NIGHT_SKY_LIN: vec3<f32> = vec3<f32>(0.0025, 0.0040, 0.0110);
const SUN_TAU: vec3<f32> = vec3<f32>(0.08, 0.14, 0.28);

/// View direction for fullscreen sky/cloud passes (CPU: inv_view_proj_sky_at_origin).
fn sky_view_ray_dir(inv_view_proj: mat4x4<f32>, ndc: vec2<f32>) -> vec3<f32> {
    let p0 = inv_view_proj * vec4(ndc, 0.0, 1.0);
    let p1 = inv_view_proj * vec4(ndc, 1.0, 1.0);
    return normalize(p1.xyz / p1.w - p0.xyz / p0.w);
}

fn sun_tint(sun_z: f32) -> vec3<f32> {
    let z = clamp(sun_z, 0.0, 1.0);
    let zenith_deg = 90.0 - degrees(asin(z));
    let airmass = 1.0 / (z + 0.50572 * pow(96.07995 - zenith_deg, -1.6364));
    return exp(-SUN_TAU * (airmass - 1.0));
}

fn haze_linear(dir: vec3<f32>, sun: vec3<f32>, horizon: vec3<f32>, glow: f32) -> vec3<f32> {
    let hd = normalize(vec3<f32>(dir.xy, 0.0) + vec3<f32>(1e-5, 0.0, 0.0));
    let hs = normalize(vec3<f32>(sun.xy, 0.0) + vec3<f32>(1e-5, 0.0, 0.0));
    let lobe = pow(max(dot(hd, hs), 0.0), 8.0);
    let base = max(horizon, vec3<f32>(0.012, 0.016, 0.032));
    return base + sun_tint(sun.z) * glow * lobe;
}

fn half_lambert(n_dot_l: f32) -> f32 {
    let w = n_dot_l * 0.5 + 0.5;
    return w * w;
}

/// Sun / moon + sky ambient, scaled by baked skylight (0 in caves).
fn outdoor_light(
    n: vec3<f32>,
    skylight: f32,
    sun_dir: vec4<f32>,
    ambient: vec4<f32>,
    zenith: vec3<f32>,
) -> vec3<f32> {
    let sun = normalize(sun_dir.xyz);
    let day_fade = smoothstep(-0.35, 0.12, sun.z);
    let night = 1.0 - day_fade;
    let horizon = max(ambient.rgb, vec3<f32>(0.012, 0.016, 0.032));
    let zen = max(zenith, vec3<f32>(0.001));
    let hemi = mix(horizon, zen, clamp(n.z * 0.5 + 0.5, 0.0, 1.0));
    var sky = hemi * mix(0.88, 1.08, n.z * 0.5 + 0.5) + vec3<f32>(0.018, 0.022, 0.034) * night;
    sky += horizon * 0.28 * day_fade;

    let elev = max(sun.z, 0.0);
    let sun_strength = sun_dir.w * smoothstep(0.04, 0.58, elev);
    let sun_l = sun_tint(sun.z) * (sun_strength * 1.22 * half_lambert(dot(n, sun)));

    let moon_l = vec3<f32>(0.05, 0.06, 0.09) * (night * max(dot(n, -sun), 0.0));
    var out = (sky + sun_l + moon_l) * skylight;
    out *= 0.90 + 0.28 * day_fade;
    return out;
}

/// Exponential distance fog in linear HDR (matches Hosek haze in `ambient`).
/// `fog_start`: clear band near the camera (m).
/// `fog_falloff`: e-folding distance after start (~63% fog at start + falloff).
fn finish_outdoor(
    color_lin: vec3<f32>,
    world_pos: vec3<f32>,
    camera_pos: vec3<f32>,
    fog_start: f32,
    fog_falloff: f32,
    sun_dir: vec4<f32>,
    ambient: vec4<f32>,
) -> vec3<f32> {
    let to_frag = world_pos - camera_pos;
    let dist = length(to_frag);
    let d = max(dist - fog_start, 0.0);
    let scale = max(fog_falloff, 1.0);
    let t = 1.0 - exp(-d / scale);
    let sun = normalize(sun_dir.xyz);
    let fog = haze_linear(to_frag / max(dist, 1e-3), sun, ambient.rgb, ambient.w);
    let fogged = mix(color_lin, fog, t);
    return max(fogged, vec3<f32>(0.0));
}
