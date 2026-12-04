// Sun shadow map receiver sampling (`r_shadows 1`): cascaded ortho depth
// maps the engine's `sun_shadow` pass renders, PCSS-filtered (blocker search
// + penumbra from the sun's angular diameter + rotated disk PCF).
//
// ## Contract
//
// The engine binds, at group 2 next to the lights uniform:
//   1 `sun_shadow_map`  one depth layer per cascade (`r_shadow_cascades`)
//   2 `sun_shadow_cmp`  LessEqual / linear / clamp-to-edge comparison sampler
//   3 `sun_shadow_u`    the frames of all cascades (Rust mirror:
//                       engine-renderer/src/renderer/features/shadow.rs)
//
// Shaders that never include this file keep working: the bind group simply
// carries entries the module does not declare. Gamedirs opt in by including
// it and multiplying their sun term by `sun_shadow_factor`.
//
// Cascade selection is radial (`distance(world_pos, camera_pos)` against each
// cascade's radius), so it does not depend on camera rotation. At a boundary
// the outer 15% of a cascade's radius evaluates both cascades and lerps — at
// the band's start the next cascade's weight is 0 and at the radius itself
// the selection hands over to it, so the factor is continuous by
// construction. Beyond the outermost radius, with an invalid map (`header.w
// == 0`), with `n·l <= 0` (backfaces get no sun anyway), or outside a
// cascade's map area, the sun counts as unshadowed.

struct CascadeFrame {
    light_view_proj: mat4x4<f32>,
    // xyz = light eye (`clip = light_view_proj * (p - light_pos.xyz)`),
    // w = the cascade's shadowed radius around the camera.
    light_pos: vec4<f32>,
    // x = world units per shadow texel, y = 1 / (far - near) (world depth to
    // ndc), z = normal offset in texels, w = slope depth bias in texels.
    params: vec4<f32>,
};

struct SunShadowUniform {
    // x = cascade count, y = map size (texels), z = tan(sun half-angle,
    // from `r_shadow_softness`), w = 1 while the map is valid, else 0.
    header: vec4<f32>,
    cascades: array<CascadeFrame, 4>,
};

@group(2) @binding(1) var sun_shadow_map: texture_depth_2d_array;
@group(2) @binding(2) var sun_shadow_cmp: sampler_comparison;
@group(2) @binding(3) var<uniform> sun_shadow_u: SunShadowUniform;

// Blend band at cascade boundaries (fraction of a cascade's radius).
const SUN_SHADOW_BAND: f32 = 0.15;
const SUN_SHADOW_BLOCKER_TAPS: i32 = 8;
const SUN_SHADOW_PCF_TAPS: i32 = 16;
// Search/penumbra radii are derived per cascade (depth span, texel size),
// then clamped in texels so the tap count stays fixed at any world scale.
const SUN_SHADOW_MAX_SEARCH_TEXELS: f32 = 16.0;
const SUN_SHADOW_MAX_PENUMBRA_TEXELS: f32 = 24.0;

/// Interleaved gradient noise (Jimenez): a cheap hash in [0, 1) seeding the
/// per-texel disk rotation, anchored to shadow-map space so the pattern is
/// stable while the camera moves.
fn sun_shadow_ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

/// Tap `k` of `n` on the unit disk (golden-angle spiral), rotated by `rot`.
fn sun_shadow_disk(k: i32, n: i32, rot: f32) -> vec2<f32> {
    let a = ((f32(k) + 0.5) / f32(n)) * 6.2831853 + rot;
    let r = sqrt((f32(k) + 0.5) / f32(n));
    return vec2<f32>(cos(a), sin(a)) * r;
}

/// NDC of `world_pos` in a cascade's light frame; ortho keeps w = 1.
fn sun_shadow_ndc(world_pos: vec3<f32>, frame: CascadeFrame) -> vec3<f32> {
    let clip = frame.light_view_proj * vec4<f32>(world_pos - frame.light_pos.xyz, 1.0);
    return clip.xyz / clip.w;
}

/// ndc +y is the top row, so the v axis flips (same mapping the HiZ uses).
fn sun_shadow_uv(ndc_xy: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(ndc_xy.x * 0.5 + 0.5, 0.5 - ndc_xy.y * 0.5);
}

/// Shadow factor of one cascade for an already offset/biased sample point.
fn sun_shadow_cascade(
    world_pos: vec3<f32>,
    n: vec3<f32>,
    slope: f32,
    layer: i32,
    tan_half: f32,
    frame: CascadeFrame,
) -> f32 {
    let ndc = sun_shadow_ndc(world_pos, frame);
    let uv = sun_shadow_uv(ndc.xy);
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
        return 1.0;
    }
    let map_size = max(sun_shadow_u.header.y, 1.0);
    let texel_world = frame.params.x;

    // Normal-offset the sample along the geometric normal (the caller's `n`,
    // before any viewer-side flip): the offset must leave the surface, which
    // a flipped backface normal would violate on thin two-sided geometry.
    // Scaled by texel size and the facing angle — grazing surfaces lift more,
    // where acne is worst.
    let off_world = n * (texel_world * frame.params.z * slope);
    let off = (frame.light_view_proj * vec4<f32>(off_world, 0.0)).xyz;
    let uv_s = clamp(uv + vec2<f32>(off.x * 0.5, -off.y * 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    // Slope-scaled depth bias in ndc units (`params.w` texels of light-space
    // travel per slope unit).
    let depth = ndc.z + off.z - texel_world * frame.params.y * frame.params.w * slope;

    // Blocker search: radius = the penumbra a blocker spanning the cascade's
    // whole depth range would cast (clamped in texels). Nearest-depth loads
    // (no sampler needed); a tap is a blocker when it is nearer than us.
    let depth_span = 1.0 / frame.params.y;
    let search_texels = clamp(tan_half * depth_span / texel_world, 1.0, SUN_SHADOW_MAX_SEARCH_TEXELS);
    let search_uv = search_texels / map_size;
    let rot = sun_shadow_ign(uv_s * map_size) * 6.2831853;
    var blocker_sum = 0.0;
    var blocker_count = 0.0;
    for (var k = 0; k < SUN_SHADOW_BLOCKER_TAPS; k = k + 1) {
        let tap = uv_s + sun_shadow_disk(k, SUN_SHADOW_BLOCKER_TAPS, rot) * search_uv;
        let tex = clamp(vec2<i32>(floor(tap * map_size)), vec2<i32>(0), vec2<i32>(i32(map_size) - 1));
        let d = textureLoad(sun_shadow_map, tex, layer, 0);
        if (d < depth) {
            blocker_sum = blocker_sum + d;
            blocker_count = blocker_count + 1.0;
        }
    }
    // No blocker: fully lit, skip the PCF.
    if (blocker_count == 0.0) {
        return 1.0;
    }

    // Penumbra from the average blocker depth (PCSS): world distance between
    // receiver and blocker times the sun angle, in texels.
    let blocker_depth = blocker_sum / blocker_count;
    let penumbra_texels = clamp(
        tan_half * (depth - blocker_depth) * depth_span / texel_world,
        1.0,
        SUN_SHADOW_MAX_PENUMBRA_TEXELS,
    );
    let penumbra_uv = penumbra_texels / map_size;

    // Rotated disk PCF through the comparison sampler (LessEqual: lit when
    // our biased depth is not past the stored one).
    var lit = 0.0;
    for (var k = 0; k < SUN_SHADOW_PCF_TAPS; k = k + 1) {
        let tap = uv_s + sun_shadow_disk(k, SUN_SHADOW_PCF_TAPS, rot) * penumbra_uv;
        lit = lit + textureSampleCompareLevel(sun_shadow_map, sun_shadow_cmp, tap, layer, depth);
    }
    return lit / f32(SUN_SHADOW_PCF_TAPS);
}

/// Fraction of the sun reaching `world_pos`: 1.0 when the map is invalid,
/// the normal faces away, or the point is beyond the outermost cascade;
/// otherwise the PCSS-filtered shadow of the cascade covering the point.
/// `n` is the geometric surface normal (normalized, before any viewer-side
/// flip) — the normal offset walks along it; `l` points at the (normalized)
/// sun.
fn sun_shadow_factor(
    world_pos: vec3<f32>,
    n: vec3<f32>,
    l: vec3<f32>,
    camera_pos: vec3<f32>,
) -> f32 {
    if (sun_shadow_u.header.w == 0.0) {
        return 1.0;
    }
    let n_dot_l = dot(n, l);
    if (n_dot_l <= 0.0) {
        return 1.0;
    }
    let count = i32(sun_shadow_u.header.x);
    let d = distance(world_pos, camera_pos);

    // First cascade whose radius covers the point.
    var idx = -1;
    for (var i = 0; i < count; i = i + 1) {
        if (d <= sun_shadow_u.cascades[i].light_pos.w) {
            idx = i;
            break;
        }
    }
    if (idx < 0) {
        return 1.0;
    }
    let slope = clamp(1.0 / max(n_dot_l, 0.25), 1.0, 4.0);
    let tan_half = sun_shadow_u.header.z;
    let frame = sun_shadow_u.cascades[idx];
    let factor = sun_shadow_cascade(world_pos, n, slope, idx, tan_half, frame);

    // Blend across the boundary band with the next cascade.
    let radius = frame.light_pos.w;
    let next = idx + 1;
    if (next < count && d > radius * (1.0 - SUN_SHADOW_BAND)) {
        let t = clamp((d - radius * (1.0 - SUN_SHADOW_BAND)) / (radius * SUN_SHADOW_BAND), 0.0, 1.0);
        let next_factor = sun_shadow_cascade(
            world_pos, n, slope, next, tan_half, sun_shadow_u.cascades[next],
        );
        return mix(factor, next_factor, t);
    }
    return factor;
}
