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
// engine's border pass fills from the neighbour cards: irradiance (rgb) and
// mean ray-hit distance (r). Cards of one kind pack into one atlas, card
// (i, j, k) at atlas texel rect [(i*10, (j + k*ny)*10), +10 x +10]:
//
//   9 `ddgi_irr_tex`   irradiance atlas (blended state)
//   10 `ddgi_dist_tex` mean-distance atlas (blended state)
//   11 `ddgi`          the grid uniform (see `DdgiUniform` below)
//   12 `ddgi_sampler`  reserved (the sampling below fetches texels exactly)
//
// Opt in by including this file (next to `shadow.wgsl` / `ao.wgsl` /
// `clustered_lights.wgsl`) and calling `ddgi_indirect(world_pos, n)` —
// world_pos the fragment's absolute world position, n the shading normal.
// It returns irradiance/π (the radiance a white diffuse surface would
// emit), to multiply by albedo, replacing the sky-dome ambient term and its
// screen-space occlusion (the probes' miss term already carries the
// ambient, their distance cards carry the occlusion):
//
//   color = ddgi_indirect(world_pos, n) * (1.0 - metallic) * albedo;
//
// While the grid is off (`r_ddgi 0`, the engine default) the bindings hold
// a 1x1 black texture and `enabled` is 0: `ddgi_indirect` returns black
// without touching the atlas.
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

/// Bilinear irradiance at octahedral uv `uv` inside the card whose atlas
/// texel origin is `base`. The 2x2 footprint is clamped into the card
/// (inner coords -1..8), so texels near a card edge pick up the border the
/// border pass wrote from the neighbour cards — no sampler, no seams.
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

/// Mean ray-hit distance of the texel `uv`'s direction points into (nearest
/// texel, the distance card backs the Chebyshev test below).
fn ddgi_mean_dist(base: vec2<i32>, uv: vec2<f32>) -> f32 {
    let t = clamp(vec2<i32>(floor(uv * DDGI_FACE_F)), vec2<i32>(0), vec2<i32>(i32(DDGI_FACE) - 1));
    return textureLoad(ddgi_dist_tex, base + t + vec2<i32>(1, 1), 0).r;
}

/// Indirect irradiance at `world_pos` with shading normal `n`, blended over
/// the 3³ probe neighbourhood of the containing cell: per-axis tent kernel
/// (support = one spacing, so the ring outside the containing cell
/// contributes nothing and the boundary clamps onto the edge probes),
/// Chebyshev backface visibility from the distance cards, and a 1/d²
/// falloff so far probes cannot dominate. Returns irradiance/π — multiply
/// by albedo. Black while the grid is off.
fn ddgi_indirect(world_pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    if (ddgi.dims.w == 0u) {
        return vec3<f32>(0.0);
    }
    let g = (world_pos - ddgi.origin.xyz) / max(ddgi.spacing.xyz, vec3<f32>(1e-4));
    let cell = vec3<i32>(floor(g));
    let dims = vec3<i32>(vec3<u32>(ddgi.dims.xyz));
    var sum = vec3<f32>(0.0);
    var sum_w = 0.0;
    for (var k = -1; k <= 1; k++) {
        for (var j = -1; j <= 1; j++) {
            for (var i = -1; i <= 1; i++) {
                let c_raw = cell + vec3<i32>(i, j, k);
                // Kernel weight of the intended (possibly out-of-grid)
                // position; the probe index clamps onto the grid edge while
                // the weight stays — the standard boundary behaviour.
                let center_off = vec3<f32>(c_raw) + vec3<f32>(0.5);
                let w_tent = max(0.0, 1.0 - abs(g.x - center_off.x))
                    * max(0.0, 1.0 - abs(g.y - center_off.y))
                    * max(0.0, 1.0 - abs(g.z - center_off.z));
                if (w_tent <= 0.0) {
                    continue;
                }
                let c = clamp(c_raw, vec3<i32>(0), dims - vec3<i32>(1, 1, 1));
                let center = ddgi.origin.xyz
                    + (vec3<f32>(vec3<u32>(c)) + vec3<f32>(0.5)) * ddgi.spacing.xyz;
                let to_probe = center - world_pos;
                let dist = length(to_probe);
                if (dist <= 1e-4) {
                    continue;
                }
                // Card direction: from the probe center toward the surface.
                let dir_from_probe = -to_probe / dist;
                let base = ddgi_card_origin(vec3<u32>(c));
                let mean_dist = ddgi_mean_dist(base, ddgi_oct_encode(dir_from_probe));
                // Chebyshev backface visibility: the probe's rays toward the
                // surface direction measured `mean_dist`; a surface at
                // `dist` far beyond it sits behind geometry.
                let variance = mean_dist * mean_dist;
                var cheb = variance / max(variance + (dist - mean_dist) * (dist - mean_dist), 1e-6);
                let dot_n = dot(n, to_probe / dist);
                // Backfacing probes (surface points away) fade quadratically
                // instead of cutting off.
                cheb = select(cheb * cheb, cheb, dot_n >= 0.0);
                let tilt = max(dot_n + 0.2, 0.0);
                var w = cheb * tilt * tilt / max(dist * dist, 1e-8);
                if (w <= 0.0) {
                    continue;
                }
                sum += ddgi_sample_card_irr(base, ddgi_oct_encode(dir_from_probe)) * w;
                sum_w += w;
            }
        }
    }
    if (sum_w <= 1e-6) {
        return vec3<f32>(0.0);
    }
    // The cards store irradiance E; a diffuse surface emits E/π.
    return sum / sum_w * (1.0 / DDGI_PI);
}
