// Dynamic diffuse global illumination — DDGI probe grid (Majercik et al.
// 2021-style), runtime sampling for gamedir mesh shaders (`r_ddgi 1`).
//
// The engine (`engine-renderer renderer/features/ddgi.rs`) maintains an
// axis-aligned probe grid in WORLD UNITS: `r_ddgi_origin` is the grid's min
// corner, `r_ddgi_dims` the probe count per axis, `r_ddgi_spacing` the
// distance between neighbouring probes. Probe centers sit at
// `origin + (i + 0.5) * spacing` per axis (the engine is Z-up).
//
// Every probe stores two 8x8-octahedral cards plus a 1-texel border the
// engine's border pass fills from the neighbour cards: irradiance (rgb),
// mean ray-hit distance (r) and its variance (g). Cards of one kind pack
// into one atlas, card (i, j, k) at atlas texel rect [(i*10, (j + k*ny)*10),
// +10 x +10]:
//
//   9 `ddgi_irr_tex`   irradiance atlas (blended state)
//   10 `ddgi_dist_tex` mean-distance + variance atlas (blended state)
//   11 `ddgi`          the grid uniform (see `DdgiUniform` below)
//   12 `ddgi_sampler`  reserved (the sampling below fetches texels exactly)
//
// Opt in by including this file (next to `shadow.wgsl` / `ao.wgsl` /
// `clustered_lights.wgsl`) and calling `ddgi_sample(world_pos, n)`. It
// returns the probe-tent estimate plus a `validity` weight: `irr` is
// irradiance/π (the radiance a white diffuse surface would emit, to
// multiply by albedo), `validity` the visible-weight fraction of the tent.
// The estimate replaces the sky-dome ambient term and its screen-space
// occlusion (the probes' miss term already carries the ambient, their
// distance cards carry the occlusion); blending the two by `validity` and
// flooring the blend at the old ambient keeps the grid from undercutting
// that baseline:
//
//   let gi = ddgi_sample(world_pos, n);
//   color = max(mix(sky_ambient * ao, gi.irr * (1.0 - metallic) * albedo,
//                   gi.validity), sky_ambient * ao);
//
// While the grid is off (`r_ddgi 0`, the engine default) the bindings hold
// a 1x1 black texture and `enabled` is 0: `ddgi_sample` returns black with
// zero validity without touching the atlas.
//
// The octahedral mapping, card layout and texel-space bilinear mirror
// `gpu_scene/ddgi_trace.wgsl` (the compute pass cannot include this file —
// its atlas bindings live in group 0) — keep the two in sync.

const DDGI_PI: f32 = 3.141592653589793;
const DDGI_CARD: u32 = 10u; // card texels per axis: 8 inner + 1-texel border
const DDGI_FACE: u32 = 8u; // inner texels per axis
const DDGI_CARD_F: f32 = 10.0;
const DDGI_FACE_F: f32 = 8.0;

/// Mirrors `DdgiUniform` in `renderer/features/ddgi.rs` (shared buffer: the
/// trace pass binds the same bytes in its own group).
struct DdgiUniform {
    // xyz = absolute camera world position (w unused).
    camera_pos: vec4<f32>,
    // xyz = grid min corner in world units (w unused).
    origin: vec4<f32>,
    // xyz = probe spacing in world units, w = rays per card texel (trace
    // only).
    spacing: vec4<f32>,
    // x y z = probes per axis, w = enabled (the runtime gate: set only on
    // frames the trace passes actually run).
    dims: vec4<u32>,
    // x = cluster light count (trace only), y = frame index (trace RNG).
    counts: vec4<u32>,
    // x = hysteresis, y = intensity (trace/blend only).
    settings: vec4<f32>,
    // Scene target size and its reciprocal (trace texel math only).
    screen: vec4<f32>,
    // rgb = scene ambient radiance the trace's missed rays emit.
    ambient: vec4<f32>,
    // The mesh-clip matrix: clip = proj * (world_pos - camera_pos) (trace
    // only).
    proj: mat4x4<f32>,
    // Its inverse: clip -> camera-relative world (the trace's depth
    // reconstruction).
    inv_proj: mat4x4<f32>,
};

@group(2) @binding(9) var ddgi_irr_tex: texture_2d<f32>;
@group(2) @binding(10) var ddgi_dist_tex: texture_2d<f32>;
@group(2) @binding(11) var<uniform> ddgi: DdgiUniform;
// Reserved for filtered reads; the bilinear below fetches texels exactly so
// the card border stays texel-aligned.
@group(2) @binding(12) var ddgi_sampler: sampler;

/// Direction → octahedral uv in [0,1]². The octahedron's poles are ±Z (the
/// engine is Z-up): the upper hemisphere maps 1:1 onto the square, the
/// lower folds into it.
fn ddgi_oct_encode(dir: vec3<f32>) -> vec2<f32> {
    let n = dir / (abs(dir.x) + abs(dir.y) + abs(dir.z));
    var oct = n.xy;
    if (n.z <= 0.0) {
        let s = vec2<f32>(select(-1.0, 1.0, n.x >= 0.0), select(-1.0, 1.0, n.y >= 0.0));
        oct = (1.0 - abs(n.yx)) * s;
    }
    return oct * 0.5 + 0.5;
}

/// Octahedral uv in [0,1]² → direction (the inverse of `ddgi_oct_encode`).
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

/// Atlas texel origin of probe `ijk`'s card (see the header comment).
fn ddgi_card_origin(ijk: vec3<u32>) -> vec2<i32> {
    return vec2<i32>(
        i32(ijk.x * DDGI_CARD),
        i32((ijk.y + ijk.z * ddgi.dims.y) * DDGI_CARD),
    );
}

/// Bilinear irradiance at octahedral uv `uv` inside the card at `base`. The
/// 2x2 footprint is clamped into the card (inner coords -1..8), so texels
/// near a card edge pick up the border the border pass wrote from the
/// neighbour cards — no sampler, no seams.
fn ddgi_sample_card_irr(base: vec2<i32>, uv: vec2<f32>) -> vec3<f32> {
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
    return textureLoad(ddgi_irr_tex, ta, 0).rgb * w00
        + textureLoad(ddgi_irr_tex, vec2<i32>(tb.x, ta.y), 0).rgb * w10
        + textureLoad(ddgi_irr_tex, vec2<i32>(ta.x, tb.y), 0).rgb * w01
        + textureLoad(ddgi_irr_tex, tb, 0).rgb * w11;
}

/// Bilinear (mean ray-hit distance, variance) at octahedral uv `uv` inside
/// the card at `base` — the same footprint as `ddgi_sample_card_irr`, over
/// the distance card's `r`/`g`. Filtering the distance like the irradiance
/// keeps the Chebyshev visibility test from stepping between texels.
fn ddgi_sample_card_dist(base: vec2<i32>, uv: vec2<f32>) -> vec2<f32> {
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
    return textureLoad(ddgi_dist_tex, ta, 0).rg * w00
        + textureLoad(ddgi_dist_tex, vec2<i32>(tb.x, ta.y), 0).rg * w10
        + textureLoad(ddgi_dist_tex, vec2<i32>(ta.x, tb.y), 0).rg * w01
        + textureLoad(ddgi_dist_tex, tb, 0).rg * w11;
}

/// One probe-tent lookup of the grid.
struct DdgiSample {
    /// Irradiance/π at the shading point — the radiance a white diffuse
    /// surface would emit; multiply by albedo.
    irr: vec3<f32>,
    /// Visible-weight fraction of the tent in [0,1]: 1 = the surrounding
    /// probes see the shading point unoccluded, 0 = every contributing
    /// probe is occluded (or the point lies off the grid). Callers blend
    /// their pre-DDGI ambient term by it so the grid can never undercut
    /// that baseline.
    validity: f32,
}

/// Indirect irradiance at `world_pos` with shading normal `n`, blended over
/// the 3³ probe neighbourhood of the containing cell: per-axis tent kernel
/// (support = one spacing, so the ring outside the containing cell
/// contributes nothing and the boundary clamps onto the edge probes),
/// Chebyshev backface visibility from the distance cards, and a 1/d²
/// falloff so far probes cannot dominate.
///
/// Per probe the irradiance card is read at the shading normal's octant:
/// that texel holds the light arriving at the probe from the direction the
/// surface faces (Majercik et al. 2019, fig. 6 — the trace's cosine
/// weighting is already baked into the texels). The distance card is read
/// at the octant pointing from the probe toward the surface — the ray the
/// probe would cast at the point — so its mean hit distance tests exactly
/// the geometry between the probe and the point. Black with zero validity
/// while the grid is off.
fn ddgi_sample(world_pos: vec3<f32>, n: vec3<f32>) -> DdgiSample {
    if (ddgi.dims.w == 0u) {
        return DdgiSample(vec3<f32>(0.0), 0.0);
    }
    // The query point sits a fraction of the probe spacing off the surface
    // along the normal (the paper's surface bias): the distance cards of the
    // probes around a surface terminate their rays at the surface itself,
    // so an unbiased query on the face trades visibility with the face's own
    // mean-hit distance — probes around a grazing face get rejected in
    // grid-shaped patches. Off the surface, the rays toward the query point
    // pass over it and the Chebyshev test only rejects genuinely occluding
    // geometry between the probe and the point.
    let spacing = min(ddgi.spacing.x, min(ddgi.spacing.y, ddgi.spacing.z));
    let probe_origin = world_pos + n * (0.2 * spacing);
    let g = (probe_origin - ddgi.origin.xyz) / max(ddgi.spacing.xyz, vec3<f32>(1e-4));
    let cell = vec3<i32>(floor(g));
    let dims = vec3<i32>(vec3<u32>(ddgi.dims.xyz));
    // All probes contribute the texel of the shading normal's octant (see
    // the fn comment); only their cards differ. The tent runs over the
    // containing cell's 8 corners (trilinear) — half the probes of the
    // paper's 3^3 ring for the same interpolated signal at this card
    // resolution.
    let irr_uv = ddgi_oct_encode(n);
    var sum = vec3<f32>(0.0);
    var sum_w = 0.0;
    var sum_vis = 0.0;
    for (var k = 0; k <= 1; k++) {
        for (var j = 0; j <= 1; j++) {
            for (var i = 0; i <= 1; i++) {
                let c_raw = cell + vec3<i32>(i, j, k);
                // Trilinear kernel weight of the intended (possibly
                // out-of-grid) corner; the probe index clamps onto the grid
                // edge while the weight stays — the standard boundary
                // behaviour.
                let f = g - vec3<f32>(cell);
                let w_tent = select(1.0 - f.x, f.x, i == 1)
                    * select(1.0 - f.y, f.y, j == 1)
                    * select(1.0 - f.z, f.z, k == 1);
                let c = clamp(c_raw, vec3<i32>(0), dims - vec3<i32>(1, 1, 1));
                let center = ddgi.origin.xyz
                    + (vec3<f32>(vec3<u32>(c)) + vec3<f32>(0.5)) * ddgi.spacing.xyz;
                let to_probe = center - probe_origin;
                let dist = length(to_probe);
                if (dist <= 1e-4) {
                    continue;
                }
                let base = ddgi_card_origin(vec3<u32>(c));
                let depth = ddgi_sample_card_dist(base, ddgi_oct_encode(-to_probe / dist));
                let mean_dist = depth.x;
                let variance = max(depth.y, 0.0);
                // Chebyshev backface visibility (variance shadow maps): a
                // surface farther than the texel's mean hit distance sits
                // behind geometry between the probe and the point; at or in
                // front of it the probe sees the surface. The 0.95 shrink
                // keeps a surface sitting at the mean from flickering with
                // the texel noise.
                let dot_n = dot(n, to_probe / dist);
                let test_dist = 0.95 * dist;
                var cheb_raw = 1.0;
                if (test_dist > mean_dist) {
                    let v = test_dist - mean_dist;
                    cheb_raw = variance / max(variance + v * v, 1e-8);
                }
                // The weight cubes the raw value for occlusion contrast and
                // floors it: a whisper of weight survives so the tent
                // average never collapses (RTXGI practice). Backfacing
                // probes (surface points away) fade quadratically instead
                // of cutting off.
                var cheb = max(cheb_raw * cheb_raw * cheb_raw, 0.05);
                cheb = select(cheb * cheb, cheb, dot_n >= 0.0);
                let tilt = max(dot_n + 0.2, 0.0);
                let weight_base = tilt * tilt * w_tent / max(dist * dist, 1e-8);
                let w = weight_base * cheb;
                if (w <= 0.0) {
                    continue;
                }
                sum += ddgi_sample_card_irr(base, irr_uv) * w;
                // The raw (unfloored, uncubed) Chebyshev feeds the validity:
                // how much of the tent's weight actually sees the point.
                sum_vis += weight_base * select(cheb_raw * cheb_raw, cheb_raw, dot_n >= 0.0);
                sum_w += w;
            }
        }
    }
    if (sum_w <= 1e-6) {
        return DdgiSample(vec3<f32>(0.0), 0.0);
    }
    // The cards store irradiance E; a diffuse surface emits E/π.
    return DdgiSample(
        sum / sum_w * (1.0 / DDGI_PI),
        clamp(sum_vis / sum_w, 0.0, 1.0),
    );
}
