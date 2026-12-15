// Spot-light shading: the fixed `lights_u.spots` array and the clustered
// path's `ClusterLightGpu` share this layout (`engine-renderer`
// `GpuLight`, `#[repr(C)]`, 64 B). Include this before declaring
// `LightsUniform` (the array element type lives here).
//
// Cone factor: `smoothstep(cos_outer, cos_inner, dot(axis, frag_dir))` —
// 1 inside the inner half-angle, 0 beyond the outer, soft between.
//
// Cookie: the `cookie` slot (a texture-pool slot, as produced by
// `renderer.load_texture` / `upload_texture_raw`) is projected across the
// cone from light space. The light frame is derived from the axis with a
// fixed up vector, so a symmetric mask (the flashlight) is orientation-free;
// slot `0` samples the pool's white default, i.e. no cookie.

struct SpotLight {
    position: vec3<f32>,
    range: f32,
    color: vec3<f32>,
    intensity: f32,
    direction: vec3<f32>,
    cos_outer: f32,
    cos_inner: f32,
    kind: u32,
    cookie: u32,
    /// Light shadow strength: positive scales the light's shadowing, zero
    /// disables it. (Cluster storage sign-encodes virtuals here — negative;
    /// the fixed `lights_u` arrays never carry virtuals.)
    _pad: f32,
};

/// Cone factor of a spot: 1 inside `cos_inner`, 0 beyond `cos_outer`.
/// `dir` is the cone axis (light → scene); `to_light` = light_pos - world.
fn spot_cone(
    dir: vec3<f32>,
    to_light: vec3<f32>,
    dist: f32,
    cos_inner: f32,
    cos_outer: f32,
) -> f32 {
    let c = dot(dir, -to_light / dist);
    return smoothstep(cos_outer, cos_inner, c);
}

/// Projected cookie mask in `[0, 1]`; `1` (untextured) when `cookie == 0`.
/// `tex` is the pool texture for the light's slot.
fn spot_cookie(
    tex: texture_2d<f32>,
    s: sampler,
    dir: vec3<f32>,
    to_light: vec3<f32>,
    dist: f32,
    cos_outer: f32,
    cookie: u32,
) -> f32 {
    if (cookie == 0u) {
        return 1.0;
    }
    let fwd = normalize(dir);
    let d = -to_light / dist;
    let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(fwd.z) > 0.999);
    let right = normalize(cross(up, fwd));
    let up2 = cross(fwd, right);
    let cos_o = clamp(cos_outer, 0.0001, 0.9999);
    let tan_o = sqrt(max(1.0 - cos_o * cos_o, 0.0)) / cos_o;
    let denom = max(dot(d, fwd), 1e-4) * tan_o;
    let uv = vec2<f32>(dot(d, right), dot(d, up2)) / denom * 0.5 + vec2<f32>(0.5);
    return textureSampleLevel(tex, s, uv, 0.0).r;
}

/// Full Lambert contribution of one spot with the GoldSrc-style
/// `(1 - d/range)²` window (same falloff as the point lights). `tex` is the
/// light's cookie texture (`u_textures[tex_index(l.cookie)]`).
fn spot_light_diffuse(
    l: SpotLight,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    tex: texture_2d<f32>,
    s: sampler,
) -> vec3<f32> {
    let to_light = l.position - world_pos;
    let dist = length(to_light);
    if (dist >= l.range || dist < 1e-4) {
        return vec3<f32>(0.0);
    }
    let atten = select(0.0, 1.0 - dist / l.range, l.range > 0.0);
    let cone = spot_cone(l.direction, to_light, dist, l.cos_inner, l.cos_outer);
    let cookie = spot_cookie(tex, s, l.direction, to_light, dist, l.cos_outer, l.cookie);
    let ndotl = max(dot(normal, to_light / dist), 0.0);
    return l.color * l.intensity * atten * atten * cone * cookie * ndotl;
}
