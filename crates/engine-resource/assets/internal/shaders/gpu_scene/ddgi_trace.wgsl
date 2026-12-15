// Dynamic diffuse global illumination (DDGI, `r_ddgi 1`), step 1 of 3: the
// trace.
//
// One thread per atlas texel: the 64 inner texels of each probe's 8x8
// octahedral irradiance/mean-distance cards march `spacing.w` random rays
// against the scene depth and write both cards of the trace targets (the 1
// -texel borders store 0 — the border pass fills them from the neighbour
// cards, the blend pass then copies into the persistent atlas). No atomics:
// each texel owns its K rays.
//
// Ray radiance: a hit sums the frame's clustered point lights at the hit
// surface (the same falloff `pbr_lighting.wgsl` shades with) plus the
// previous frame's irradiance atlas sampled at the hit (infinite bounces);
// a miss emits the scene ambient. The texel accumulates each ray's
// radiance cosine-weighted against its own direction and stores irradiance
// (π × the cosine-weighted mean radiance) times `r_ddgi_intensity`.
//
// All world math runs in camera-relative space like `ssil_trace.wgsl`
// (positions rebuild through the mesh-clip matrix `proj`, whose inverse we
// don't need: the march projects forward, the hit snaps back through the
// depth texel). The sampling helpers mirror `inc/ddgi.wgsl` (the compute
// pass cannot include it — its atlas bindings live in group 2); keep the
// two in sync.

const DDGI_PI: f32 = 3.141592653589793;
const DDGI_CARD: u32 = 10u;
const DDGI_FACE: u32 = 8u;
const DDGI_FACE_F: f32 = 8.0;
const DDGI_STEPS: u32 = 24u;
const DDGI_MAX_RAYS: u32 = 8u;
// Effective diffuse albedo of hit surfaces: their G-buffer albedo is not
// available at arbitrary probe hit points, so a constant stands in (keeps
// the multi-bounce feedback loop bounded).
const DDGI_HIT_ALBEDO: f32 = 0.5;

// Mirrors `DdgiUniform` in `renderer/features/ddgi.rs` (and
// `inc/ddgi.wgsl`) — one shared uniform buffer.
struct DdgiUniform {
    camera_pos: vec4<f32>,
    origin: vec4<f32>,
    spacing: vec4<f32>,
    dims: vec4<u32>,
    counts: vec4<u32>,
    settings: vec4<f32>,
    screen: vec4<f32>,
    ambient: vec4<f32>,
    proj: mat4x4<f32>,
    // Its inverse: clip -> camera-relative world (the depth reconstruction).
    inv_proj: mat4x4<f32>,
};

// Mirrors `ClusterLightGpu` in `inc/clustered_lights.wgsl` (the frame's
// light storage the CPU assignment uploaded).
struct ClusterLightGpu {
    position: vec3<f32>,
    range: f32,
    color: vec3<f32>,
    intensity: f32,
    direction: vec3<f32>,
    cos_outer: f32,
    cos_inner: f32,
    kind: u32,
    cookie: u32,
    /// Shadow strength, sign-encoded: negative = virtual (skip, never relight).
    shadow_strength: f32,
};

@group(0) @binding(0) var depth_tex: texture_depth_2d;
@group(0) @binding(1) var gbuffer_normal: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> cluster_lights: array<ClusterLightGpu>;
@group(0) @binding(3) var<uniform> u: DdgiUniform;
// The persistent atlas (history slot) the blend pass maintains: the
// infinite-bounce term samples it, not this frame's trace output.
@group(0) @binding(4) var ddgi_irr_prev: texture_2d<f32>;
@group(0) @binding(5) var ddgi_dist_prev: texture_2d<f32>;
@group(0) @binding(6) var traced_irr_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var traced_dist_out: texture_storage_2d<rgba16float, write>;
// The geometry prepass's albedo target: rgb = linear base colour,
// a = metallic (`inc/gbuffer.wgsl`) — the hit surfaces' real diffuse
// albedo, so the probe field carries the scene's colour.
@group(0) @binding(8) var gbuffer_albedo: texture_2d<f32>;

/// clip → camera-relative world position (the `p.xyz / p.w` of the inverse,
/// same convention as `ssil_trace.wgsl`).
fn reconstruct_rel(clip: vec4<f32>) -> vec3<f32> {
    let p = u.inv_proj * clip;
    return p.xyz / p.w;
}

/// Camera-relative world position → scene uv (texel 0 = the NDC top row).
fn rel_to_uv(rel: vec3<f32>) -> vec2<f32> {
    let clip = u.proj * vec4<f32>(rel, 1.0);
    let ndc = clip.xy / clip.w;
    return vec2<f32>(0.5 + 0.5 * ndc.x, 0.5 - 0.5 * ndc.y);
}

fn uv_to_clip(uv: vec2<f32>, depth: f32) -> vec4<f32> {
    return vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - 2.0 * uv.y, depth, 1.0);
}

/// Clamped depth load: `uv == 1.0` would index one past the last texel.
fn load_depth(texel: vec2<i32>) -> f32 {
    let max_texel = vec2<i32>(vec2<u32>(u.screen.xy)) - vec2<i32>(1, 1);
    return textureLoad(depth_tex, clamp(texel, vec2<i32>(0), max_texel), 0);
}

/// The world-space surface normal from the exact level's depth, the same
/// five-texel reconstruction `ao_vbao.wgsl` / `ssil_trace.wgsl` use (in
/// camera-relative world space). Degenerate footprints fall back to
/// straight at the camera.
fn normal_from_depth(texel: vec2<i32>, center_depth: f32) -> vec3<f32> {
    let max_texel = vec2<i32>(vec2<u32>(u.screen.xy)) - vec2<i32>(1, 1);
    let texel_size = u.screen.zw;
    let uv = (vec2<f32>(texel) + 0.5) * texel_size;
    let center = reconstruct_rel(uv_to_clip(uv, center_depth));
    let px = clamp(texel + vec2<i32>(1, 0), vec2<i32>(0), max_texel);
    let nx = clamp(texel - vec2<i32>(1, 0), vec2<i32>(0), max_texel);
    let py = clamp(texel + vec2<i32>(0, 1), vec2<i32>(0), max_texel);
    let ny = clamp(texel - vec2<i32>(0, 1), vec2<i32>(0), max_texel);
    let d_right = reconstruct_rel(uv_to_clip(uv + vec2<f32>(texel_size.x, 0.0), load_depth(px)));
    let d_left = reconstruct_rel(uv_to_clip(uv - vec2<f32>(texel_size.x, 0.0), load_depth(nx)));
    let d_down = reconstruct_rel(uv_to_clip(uv + vec2<f32>(0.0, texel_size.y), load_depth(py)));
    let d_up = reconstruct_rel(uv_to_clip(uv - vec2<f32>(0.0, texel_size.y), load_depth(ny)));
    // Each axis takes the side whose depth is closer to the centre's, so a
    // silhouette does not bend the normal towards the background.
    let dx = select(d_right - center, center - d_left, abs(d_right.z - center.z) > abs(center.z - d_left.z));
    let dy = select(d_down - center, center - d_up, abs(d_down.z - center.z) > abs(center.z - d_up.z));
    let normal = cross(dx, dy);
    let len2 = dot(normal, normal);
    if (len2 > 1e-16) {
        return normal * inverseSqrt(len2);
    }
    var facing = -center;
    let len = max(length(facing), 1e-6);
    return facing / len;
}

/// Surface normal of one screen texel: the geometry prepass's stored
/// world-space normal wins where a G-buffer shader wrote one (xyz already
/// normalized, viewer-flipped); a zero store — background, or no G-buffer
/// shader — keeps the depth reconstruction.
fn surface_world_normal(texel: vec2<i32>, uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let max_texel = vec2<i32>(vec2<u32>(u.screen.xy)) - vec2<i32>(1, 1);
    let stored = textureLoad(gbuffer_normal, clamp(texel, vec2<i32>(0), max_texel), 0);
    if (dot(stored.xyz, stored.xyz) > 1e-6) {
        return stored.xyz;
    }
    return normal_from_depth(texel, depth);
}

/// Direction → octahedral uv in [0,1]² (poles ±Z). Mirrors
/// `inc/ddgi.wgsl`.
fn ddgi_oct_encode(dir: vec3<f32>) -> vec2<f32> {
    let n = dir / (abs(dir.x) + abs(dir.y) + abs(dir.z));
    var oct = n.xy;
    if (n.z <= 0.0) {
        let s = vec2<f32>(select(-1.0, 1.0, n.x >= 0.0), select(-1.0, 1.0, n.y >= 0.0));
        oct = (1.0 - abs(n.yx)) * s;
    }
    return oct * 0.5 + 0.5;
}

/// Octahedral uv in [0,1]² → direction. Mirrors `inc/ddgi.wgsl`.
fn ddgi_oct_decode(uv: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(uv * 2.0 - 1.0, 0.0);
    n.z = 1.0 - abs(n.x) - abs(n.y);
    if (n.z < 0.0) {
        let s = vec2<f32>(select(-1.0, 1.0, n.x >= 0.0), select(-1.0, 1.0, n.y >= 0.0));
        let x = (1.0 - abs(n.y)) * s.x;
        let y = (1.0 - abs(n.x)) * s.y;
        n = vec3<f32>(x, y, n.z);
    }
    return normalize(n);
}

/// Atlas texel origin of probe `ijk`'s card. Mirrors `inc/ddgi.wgsl`.
fn ddgi_card_origin(ijk: vec3<u32>) -> vec2<i32> {
    return vec2<i32>(
        i32(ijk.x * DDGI_CARD),
        i32((ijk.y + ijk.z * u.dims.y) * DDGI_CARD),
    );
}

/// Bilinear irradiance at octahedral uv inside the card at `base`, sampled
/// from the atlas textures `irr_tex` (the mirror of
/// `ddgi_sample_card_irr` in `inc/ddgi.wgsl`, parameterized over the
/// binding).
fn ddgi_sample_card_irr(irr_tex: texture_2d<f32>, base: vec2<i32>, uv: vec2<f32>) -> vec3<f32> {
    let p = uv * DDGI_FACE_F - 0.5;
    let t0 = vec2<i32>(floor(p));
    let f = p - vec2<f32>(t0);
    let a = clamp(t0, vec2<i32>(-1), vec2<i32>(i32(DDGI_FACE)));
    let b = clamp(t0 + vec2<i32>(1, 1), vec2<i32>(-1), vec2<i32>(i32(DDGI_FACE)));
    let ta = base + a + vec2<i32>(1, 1);
    let tb = base + b + vec2<i32>(1, 1);
    let w00 = (1.0 - f.x) * (1.0 - f.y);
    let w10 = f.x * (1.0 - f.y);
    let w01 = (1.0 - f.x) * f.y;
    let w11 = f.x * f.y;
    return textureLoad(irr_tex, ta, 0).rgb * w00
        + textureLoad(irr_tex, vec2<i32>(tb.x, ta.y), 0).rgb * w10
        + textureLoad(irr_tex, vec2<i32>(ta.x, tb.y), 0).rgb * w01
        + textureLoad(irr_tex, tb, 0).rgb * w11;
}
/// Bilinear (mean ray-hit distance, variance) at octahedral uv inside the
/// card at `base` — the same clamped footprint as `ddgi_sample_card_irr`,
/// over the distance card's `r`/`g`.
fn ddgi_sample_card_dist(dist_tex: texture_2d<f32>, base: vec2<i32>, uv: vec2<f32>) -> vec2<f32> {
    let p = uv * DDGI_FACE_F - 0.5;
    let t0 = vec2<i32>(floor(p));
    let f = p - vec2<f32>(t0);
    let a = clamp(t0, vec2<i32>(-1), vec2<i32>(i32(DDGI_FACE)));
    let b = clamp(t0 + vec2<i32>(1, 1), vec2<i32>(-1), vec2<i32>(i32(DDGI_FACE)));
    let ta = base + a + vec2<i32>(1, 1);
    let tb = base + b + vec2<i32>(1, 1);
    let w00 = (1.0 - f.x) * (1.0 - f.y);
    let w10 = f.x * (1.0 - f.y);
    let w01 = (1.0 - f.x) * f.y;
    let w11 = f.x * f.y;
    return textureLoad(dist_tex, ta, 0).rg * w00
        + textureLoad(dist_tex, vec2<i32>(tb.x, ta.y), 0).rg * w10
        + textureLoad(dist_tex, vec2<i32>(ta.x, tb.y), 0).rg * w01
        + textureLoad(dist_tex, tb, 0).rg * w11;
}

/// One probe-tent lookup of the persistent atlas at `world_pos` (absolute)
/// with normal `n` — the mirror of `ddgi_sample` in `inc/ddgi.wgsl` (tent
/// kernel over the 3³ probe neighbourhood, Chebyshev backface visibility,
/// 1/d² falloff, surface bias): `irr` = irradiance/π, `validity` = the
/// visible-weight fraction of the tent.
struct DdgiPrevSample {
    irr: vec3<f32>,
    validity: f32,
}

fn ddgi_prev_sample(irr_tex: texture_2d<f32>, dist_tex: texture_2d<f32>, world_pos: vec3<f32>, n: vec3<f32>) -> DdgiPrevSample {
    // The surface bias of `ddgi_sample` in `inc/ddgi.wgsl`: query off the
    // surface along the normal so the Chebyshev test doesn't trade
    // visibility with the surface's own distance cards.
    let spacing = min(u.spacing.x, min(u.spacing.y, u.spacing.z));
    let probe_origin = world_pos + n * (0.2 * spacing);
    let g = (probe_origin - u.origin.xyz) / max(u.spacing.xyz, vec3<f32>(1e-4));
    let cell = vec3<i32>(floor(g));
    let dims = vec3<i32>(vec3<u32>(u.dims.xyz));
    let irr_uv = ddgi_oct_encode(n);
    var sum = vec3<f32>(0.0);
    var sum_w = 0.0;
    var sum_vis = 0.0;
    for (var k = -1; k <= 1; k++) {
        for (var j = -1; j <= 1; j++) {
            for (var i = -1; i <= 1; i++) {
                let c_raw = cell + vec3<i32>(i, j, k);
                let center_off = vec3<f32>(c_raw) + vec3<f32>(0.5);
                let w_tent = max(0.0, 1.0 - abs(g.x - center_off.x))
                    * max(0.0, 1.0 - abs(g.y - center_off.y))
                    * max(0.0, 1.0 - abs(g.z - center_off.z));
                if (w_tent <= 0.0) {
                    continue;
                }
                let c = clamp(c_raw, vec3<i32>(0), dims - vec3<i32>(1, 1, 1));
                let center = u.origin.xyz + (vec3<f32>(vec3<u32>(c)) + vec3<f32>(0.5)) * u.spacing.xyz;
                let to_probe = center - probe_origin;
                let dist = length(to_probe);
                if (dist <= 1e-4) {
                    continue;
                }
                let base = ddgi_card_origin(vec3<u32>(c));
                let depth = ddgi_sample_card_dist(dist_tex, base, ddgi_oct_encode(-to_probe / dist));
                let mean_dist = depth.x;
                let variance = max(depth.y, 0.0);
                let dot_n = dot(n, to_probe / dist);
                let test_dist = 0.95 * dist;
                var cheb_raw = 1.0;
                if (test_dist > mean_dist) {
                    let v = test_dist - mean_dist;
                    cheb_raw = variance / max(variance + v * v, 1e-8);
                }
                var cheb = max(cheb_raw * cheb_raw * cheb_raw, 0.05);
                cheb = select(cheb * cheb, cheb, dot_n >= 0.0);
                let tilt = max(dot_n + 0.2, 0.0);
                let weight_base = tilt * tilt * w_tent / max(dist * dist, 1e-8);
                let w = weight_base * cheb;
                if (w <= 0.0) {
                    continue;
                }
                sum += ddgi_sample_card_irr(irr_tex, base, irr_uv) * w;
                sum_vis += weight_base * select(cheb_raw * cheb_raw, cheb_raw, dot_n >= 0.0);
                sum_w += w;
            }
        }
    }
    if (sum_w <= 1e-6) {
        return DdgiPrevSample(vec3<f32>(0.0), 0.0);
    }
    return DdgiPrevSample(
        sum / sum_w * (1.0 / DDGI_PI),
        clamp(sum_vis / sum_w, 0.0, 1.0),
    );
}

/// Direct-light irradiance at `pos` (absolute world) with normal `n`: the
/// frame's clustered point lights, the same soft windowed falloff
/// `pbr_lighting.wgsl` shades with (its diffuse term × π, i.e. plain
/// irradiance).
fn ddgi_direct_irradiance(pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    var e = vec3<f32>(0.0);
    let count = min(u.counts.x, arrayLength(&cluster_lights));
    for (var i = 0u; i < count; i++) {
        let l = cluster_lights[i];
        // Virtual lights (negative strength) shade nothing — their shadows
        // belong to the baked-diffuse modulation in the surface shaders.
        if (l.shadow_strength < 0.0) {
            continue;
        }
        let to_light = l.position - pos;
        let dist = length(to_light);
        if (dist >= l.range || dist < 0.001) {
            continue;
        }
        let x = dist / l.range;
        let window = max(1.0 - x * x * x * x, 0.0);
        // Spots (`kind = 1`) add the cone factor; probes carry no cookie.
        var cone = 1.0;
        if (l.kind == 1u) {
            cone = smoothstep(l.cos_outer, l.cos_inner, dot(l.direction, -to_light / dist));
        }
        e += l.color * (l.intensity * 0.35) * window * window * cone
            * max(dot(n, to_light / dist), 0.0);
    }
    return e;
}

fn ddgi_pcg(state: u32) -> u32 {
    let s = state * 747796405u + 2891336453u;
    let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (word >> 22u) ^ word;
}

/// Uniform random in [0, 1) from a seeded hash stream.
fn ddgi_rand(seed: u32, i: u32) -> f32 {
    return f32(ddgi_pcg(seed + i * 747796405u)) * (1.0 / 4294967296.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_size = vec2<u32>(textureDimensions(traced_irr_out));
    if (any(gid.xy >= out_size)) {
        return;
    }
    let texel = vec2<i32>(gid.xy);
    let card = gid.xy / DDGI_CARD;
    let ct = gid.xy % vec2<u32>(DDGI_CARD);
    if (ct.x == 0u || ct.y == 0u || ct.x == DDGI_CARD - 1u || ct.y == DDGI_CARD - 1u) {
        // Border texels: the border pass fills them from the neighbour
        // cards; store 0 so stale trace data never leaks through.
        textureStore(traced_irr_out, texel, vec4<f32>(0.0));
        textureStore(traced_dist_out, texel, vec4<f32>(0.0));
        return;
    }

    let dims = u.dims.xyz;
    let i = card.x;
    let j = card.y % dims.y;
    let k = card.y / dims.y;
    let probe_ijk = vec3<u32>(i, j, k);
    let center = u.origin.xyz + (vec3<f32>(probe_ijk) + vec3<f32>(0.5)) * u.spacing.xyz;

    // Inner texel direction: texel (cx, cy) of the 8x8 inner grid, its
    // center at ((cx + 0.5) / 8, ...).
    let texel_uv = (vec2<f32>(vec2<u32>(ct.x - 1u, ct.y - 1u)) + 0.5) / DDGI_FACE_F;
    let texel_dir = ddgi_oct_decode(texel_uv);

    let rays = clamp(u32(u.spacing.w), 1u, DDGI_MAX_RAYS);
    let spacing = max(u.spacing.x, 1e-4);
    // Rays stop at the grid edge: beyond it the trace knows nothing, the
    // miss term (scene ambient) takes over.
    let max_dist = max(length(vec3<f32>(vec3<u32>(dims)) * u.spacing.xyz), spacing);
    // Start a little off the probe center: a probe grazing geometry must
    // not self-hit at t ≈ 0.
    let t0 = 0.25 * spacing;
    let probe_id = i + (j + k * dims.y) * dims.x;
    let seed = ddgi_pcg(probe_id) ^ ddgi_pcg(u.counts.y + probe_id * 7919u);

    var sum_radiance = vec3<f32>(0.0);
    var sum_dist = 0.0;
    var sum_dist2 = 0.0;
    var sum_cos = 0.0;
    // TEMPORARY debug: the raw depth and the reconstructed-surface distance
    // at the first march step of texel (45, 365) (probe (4,4,4), inner
    // texel (4,4)), exposed through the distance card's spare channels for
    // the atlas dump.
    var debug_depth = 0.0;
    var debug_surf = 0.0;

    for (var r = 0u; r < rays; r += 1u) {
        let r1 = ddgi_rand(seed, r * 2u);
        let r2 = ddgi_rand(seed, r * 2u + 1u);
        // Jitter within the texel's own footprint (± half a texel in oct
        // uv, clamped into the face): each texel measures the radiance of
        // its own solid angle — the 1-tap irradiance the runtime sampler
        // reads at the shading normal's octant. Rays spread over the whole
        // sphere would leave a texel's cone unsampled (a wall fills ~1% of
        // the sphere) and the card would carry almost nothing but ambient.
        let jitter_uv = clamp(texel_uv + (vec2<f32>(r1, r2) - 0.5) / DDGI_FACE_F,
            vec2<f32>(0.0), vec2<f32>(1.0));
        let dir = ddgi_oct_decode(jitter_uv);

        var radiance = u.ambient.rgb;
        var hit_dist = max_dist;

        for (var s = 0u; s < DDGI_STEPS; s += 1u) {
            // Quadratic step distribution: denser near the probe.
            let x = (f32(s) + ddgi_rand(seed, DDGI_MAX_RAYS + r)) / f32(DDGI_STEPS);
            let t = t0 + (max_dist - t0) * x * x;
            let point_abs = center + dir * t;
            let rel = point_abs - u.camera_pos.xyz;
            let clip = u.proj * vec4<f32>(rel, 1.0);
            if (clip.w <= 1e-4) {
                continue;
            }
            let ndc = clip.xy / clip.w;
            let uv = vec2<f32>(0.5 + 0.5 * ndc.x, 0.5 - 0.5 * ndc.y);
            if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
                continue;
            }
            let sample_texel = vec2<i32>(uv * u.screen.xy);
            let depth = load_depth(sample_texel);
            // Cleared depth (background): nothing occludes here.
            if (depth >= 1.0) {
                continue;
            }
            // The ray passed the surface: the depth-reconstructed surface
            // point lies against the ray direction from the march point.
            // World-space test — unlike a `clip.z / clip.w`-vs-buffer
            // comparison this makes no assumption about the depth range
            // convention, and the hit snaps to the surface exactly.
            let surf_rel = reconstruct_rel(uv_to_clip(uv, depth));
            // `inv_proj` is the inverse of the world-space view-projection
            // (`snapshot.inv_view_proj` = `(P·V(eye))⁻¹`), so this yields
            // the hit's ABSOLUTE world position — the camera-relative ray
            // point is compared against it in absolute terms.
            if (s == 0u && r == 0u && texel.x == 45i && texel.y == 365i) {
                debug_depth = depth;
                debug_surf = distance(surf_rel, center);
            }
            if (dot(point_abs - surf_rel, dir) > 0.0) {
                // The ray point is behind the scene surface: shade the hit.
                let hit_abs = surf_rel;
                let hit_texel = sample_texel;
                let n_hit = surface_world_normal(hit_texel, uv, depth);
                let direct = ddgi_direct_irradiance(hit_abs, n_hit);
                let prev_s = ddgi_prev_sample(ddgi_irr_prev, ddgi_dist_prev, hit_abs, n_hit);
                // Where the probe tent around the hit is occluded or off
                // the grid the estimate collapses toward black; hold it at
                // the scene ambient (the same E/π a uniform ambient field
                // of radiance `u.ambient` carries) so the probe field keeps
                // the ambient the mesh shaders blend back at low validity.
                let prev = mix(u.ambient.rgb, prev_s.irr, prev_s.validity);
                // Diffuse albedo of the hit surface: the G-buffer's linear
                // base colour with its metallic factored out (a =
                // metallic). A zero store — background, or a surface drawn
                // by a shader without a G-buffer output — keeps the
                // constant stand-in.
                let albedo_store = textureLoad(gbuffer_albedo, hit_texel, 0);
                let hit_albedo = mix(vec3<f32>(DDGI_HIT_ALBEDO), albedo_store.rgb * (1.0 - albedo_store.a),
                    select(vec3<f32>(0.0), vec3<f32>(1.0), dot(albedo_store.rgb, albedo_store.rgb) > 0.0));
                // Outgoing diffuse radiance of the hit: albedo/π ×
                // irradiance, with `prev` already divided by π.
                radiance = (direct + prev * DDGI_PI) * (hit_albedo / DDGI_PI);
                hit_dist = distance(hit_abs, center);
                break;
            }
        }

        let cos_rt = max(dot(dir, texel_dir), 0.0);
        sum_radiance += radiance * cos_rt;
        sum_dist += hit_dist * cos_rt;
        sum_dist2 += hit_dist * hit_dist * cos_rt;
        sum_cos += cos_rt;
    }

    // Irradiance of the texel direction: π × the cosine-weighted mean ray
    // radiance (self-normalizing; a texel whose rays all graze stores 0).
    let norm = max(sum_cos, 1e-6);
    let irradiance = sum_radiance * (DDGI_PI / norm) * u.settings.y;
    let mean_dist = sum_dist / norm;
    // Variance of the hit distances, what the Chebyshev visibility test
    // reads: near 0 for a texel whose rays all hit at one depth (a hard
    // occluder test), large where hits and misses mix.
    let variance = max(sum_dist2 / norm - mean_dist * mean_dist, 0.0);
    textureStore(traced_irr_out, texel, vec4<f32>(irradiance, 1.0));
    textureStore(traced_dist_out, texel, vec4<f32>(mean_dist, variance, debug_depth, debug_surf));
}
