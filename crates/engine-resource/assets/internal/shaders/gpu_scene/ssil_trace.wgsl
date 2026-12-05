// Screen-space indirect lighting with visibility bitmask (`r_ssil 1`), step 1
// of 3: the trace.
//
// Ported from eugenehp/solis_3d (MIT OR Apache-2.0), after the paper
// "Screen Space Indirect Lighting with Visibility Bitmask" (Therrien,
// Levesque, Gilet 2023, https://arxiv.org/abs/2301.11376): eight azimuthal
// slices around the direction to the camera, each marching eight
// exponentially-spaced samples across the lit HDR frame with world positions
// rebuilt from the depth buffer. A 32-bit sector bitmask per slice tracks
// the hemisphere directions nearer hits already claim; a sample contributes
// light only for the sectors it is the closest emitter of, weighted by
// Lambert's cosine law on both ends and a distance falloff.
//
// Output: rgb = indirect radiance hitting the receiver, a = the visible
// fraction of the swept sectors. The composite pass (`ssil_apply.wgsl`) adds
// `radiance * albedo * intensity` to the HDR before bloom and the exposure
// probe; the engine's AO (`r_ao`) stays separate — SSIL never modulates the
// direct light.
//
// Deviations from solis_3d:
// - All math runs in camera-relative world space (Z-up): receiver and
//   emitter normals come straight from the G-buffer (`inc/gbuffer.wgsl`),
//   no view transform. Positions rebuild through the engine's mesh-clip
//   matrix (`view_proj * (world_pos - camera_pos)`) and its inverse.
// - The screen-space march spans the exact projection of the full-radius
//   endpoint of each slice direction (one projection per slice), not the
//   reference's single per-pixel scale with a view-space aspect hack.
// - Static per-pixel jitter (interleaved gradient noise): the engine has no
//   temporal accumulation to resolve a per-frame pattern.
// - A second output stores the farthest contributing ray distance for the
//   `r_ssil_debug` ray view.
// - Sector runs are clamped into the 32-bit mask explicitly (the reference
//   shifts past the bit width at horizon π).

const PI: f32 = 3.141592653589793;
const TAU: f32 = PI * 2.0;
const HALF_PI: f32 = PI * 0.5;
const SECTOR_COUNT: f32 = 32.0;
const SLICE_COUNT: u32 = 8u;
const SAMPLE_COUNT: u32 = 8u;

// Mirrors `SsilTraceUniform` in `renderer/features/ssil.rs`.
struct SsilTraceUniform {
    // Scene target size in texels and its reciprocal (the trace may run at a
    // scaled size; scene texels are addressed through `uv * viewport.xy`).
    viewport: vec4<f32>,
    // x = intensity (composite-side, unused here), y = object thickness
    // (world units), z = sample radius (world units), w = unused.
    settings: vec4<f32>,
    // The mesh-clip matrix: clip = proj * (world_pos - camera_pos).
    proj: mat4x4<f32>,
    // Its inverse: clip → camera-relative world space.
    inv_proj: mat4x4<f32>,
}

@group(0) @binding(0) var lit_hdr: texture_2d<f32>;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var gbuffer_normal: texture_2d<f32>;
@group(0) @binding(3) var ssil_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var ray_dist_out: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var<uniform> u: SsilTraceUniform;
// The march point-samples depth and normals (positions must stay exact) but
// bilinear-filters the lit colour: the hit radiance is a smooth surface
// property, and point taps turn the sparse march into speckle.
@group(0) @binding(6) var linear_sampler: sampler;

/// clip → camera-relative world position (the `p.xyz / p.w` of the inverse).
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
    let max_texel = vec2<i32>(vec2<u32>(u.viewport.xy)) - vec2<i32>(1, 1);
    return textureLoad(depth_tex, clamp(texel, vec2<i32>(0), max_texel), 0);
}

/// The world-space surface normal from the exact level's depth, the same
/// five-texel reconstruction `ao_vbao.wgsl` uses (in camera-relative world
/// space instead of view space — both frames are right-handed, so the cross
/// products keep their orientation). Degenerate footprints fall back to
/// straight at the camera.
fn normal_from_depth(texel: vec2<i32>, center_depth: f32) -> vec3<f32> {
    let max_texel = vec2<i32>(vec2<u32>(u.viewport.xy)) - vec2<i32>(1, 1);
    let texel_size = u.viewport.zw;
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
    // Each axis takes the side whose distance is closer to the centre's, so
    // a silhouette does not bend the normal towards the background.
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

/// The surface normal of one screen texel: the geometry prepass's
/// world-space normal wins where a G-buffer shader wrote one (xyz already
/// normalized, viewer-flipped); a zero store — background, or no G-buffer
/// shader — keeps the depth reconstruction.
fn surface_world_normal(texel: vec2<i32>, uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let stored = textureLoad(gbuffer_normal, clamp(texel, vec2<i32>(0), vec2<i32>(vec2<u32>(u.viewport.xy)) - vec2<i32>(1, 1)), 0);
    if (dot(stored.xyz, stored.xyz) > 1e-6) {
        return stored.xyz;
    }
    return normal_from_depth(texel, depth);
}

/// The mask of the sector run [min_h, max_h] of the hemisphere (both angles
/// in 0..1 sector units). Runs are clamped into the 32 bits: a horizon at π
/// would otherwise shift past the width and wrap.
fn update_sectors(min_h: f32, max_h: f32) -> u32 {
    let start = min(u32(min_h * SECTOR_COUNT), 31u);
    let count = min(u32(ceil((max_h - min_h) * SECTOR_COUNT)), 32u - start);
    if (count == 0u) {
        return 0u;
    }
    let run = 0xFFFFFFFFu >> (32u - count);
    return run << start;
}

/// Interleaved gradient noise — better than a hash, no banding. Static per
/// pixel: no temporal accumulation exists to resolve a per-frame pattern.
fn ign(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(0.06711056 * pixel.x + 0.00583715 * pixel.y));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_size = vec2<u32>(textureDimensions(ssil_out));
    if (any(gid.xy >= out_size)) {
        return;
    }
    let pixel = vec2<i32>(gid.xy);
    // The output may run at a scaled size (`r_ssil_scale`); scene uv spans
    // the full frame either way and scene texels are addressed through it.
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(out_size);
    let screen = vec2<f32>(vec2<u32>(u.viewport.xy));
    let scene_texel = vec2<i32>(uv * screen);
    let scene_max = vec2<i32>(vec2<u32>(u.viewport.xy)) - vec2<i32>(1, 1);

    let depth = textureLoad(depth_tex, clamp(scene_texel, vec2<i32>(0), scene_max), 0);
    // Cleared depth (background) emits nothing.
    if (depth >= 1.0) {
        textureStore(ssil_out, pixel, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(ray_dist_out, pixel, vec4<f32>(0.0));
        return;
    }

    let position = reconstruct_rel(uv_to_clip(uv, depth));
    let world_normal = surface_world_normal(scene_texel, uv, depth);
    // Direction from the receiver to the camera (position is camera-relative).
    let camera_dir = normalize(-position);
    let radius = max(u.settings.z, 1e-3);
    let jitter = ign(vec2<f32>(gid.xy)) - 0.5;

    // Fan basis ⊥ camera_dir; the reference's (cos φ, sin φ, 0) circle is the
    // same construction in view space.
    let ref_up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(camera_dir.z) > 0.999);
    let t1 = normalize(cross(ref_up, camera_dir));
    let t2 = cross(camera_dir, t1);

    var total_lighting = vec3<f32>(0.0);
    var total_visibility = 0.0;
    var max_ray_dist = 0.0;

    for (var slice_i = 0u; slice_i < SLICE_COUNT; slice_i += 1u) {
        let phi = (TAU / f32(SLICE_COUNT)) * (f32(slice_i) + jitter) + PI;
        let dir = cos(phi) * t1 + sin(phi) * t2;
        let axis = cross(dir, camera_dir);

        // The slice's projected normal: horizons are measured against the
        // receiver's own surface, not the camera direction.
        let proj_normal = world_normal - axis * dot(world_normal, axis);
        let proj_len = max(length(proj_normal), 1e-4);
        let n_dir = proj_normal / proj_len;
        // The in-plane direction perpendicular to it (axis is the slice
        // plane's normal, so the cross lies in the plane and stays unit).
        let n_perp = cross(axis, n_dir);

        var bitmask = 0u;

        // The march spans the exact projection of the full-radius endpoint;
        // samples interpolate across it in uv (the horizons below still use
        // the reconstructed world positions, so the march only picks pixels).
        let uv_span = rel_to_uv(position + dir * radius) - uv;

        for (var s = 0u; s < SAMPLE_COUNT; s += 1u) {
            // Exponential distribution: more samples close, fewer far
            // (XeGTAO's sample distribution, as the reference uses).
            let t = (f32(s) + 0.5 + jitter * 0.4) / f32(SAMPLE_COUNT);
            let frac = clamp(t * t + 0.01, 0.0, 1.02);
            let sample_uv = uv + uv_span * frac;
            if (any(sample_uv < vec2<f32>(0.0)) || any(sample_uv > vec2<f32>(1.0))) {
                continue;
            }
            let sample_texel = min(vec2<i32>(sample_uv * screen), scene_max);
            let sample_depth = textureLoad(depth_tex, sample_texel, 0);
            if (sample_depth >= 1.0) {
                continue;
            }
            let sample_pos = reconstruct_rel(uv_to_clip(sample_uv, sample_depth));
            let delta = sample_pos - position;
            let dist = length(delta);
            if (dist < 1e-3) {
                continue;
            }
            let sample_light = min(textureSampleLevel(lit_hdr, linear_sampler, sample_uv, 0.0).rgb, vec3<f32>(4.0));
            let sample_normal = surface_world_normal(sample_texel, sample_uv, sample_depth);

            // Horizon angles of the sample (front) and of its
            // thickness-offset back face (light passes behind thin
            // occluders), SIGNED from the receiver's projected normal within
            // the slice: valid directions — in front of the surface, where
            // the Lambert cosine is positive — map linearly onto (0, 1) with
            // the tangent planes at exactly 0 and 1 for any normal tilt;
            // directions behind the surface fall outside and clamp to a
            // boundary bit.
            let horizon = delta / dist;
            let horizon_back = normalize(delta - camera_dir * u.settings.y);
            var front_back = vec2<f32>(
                atan2(dot(horizon, n_perp), dot(horizon, n_dir)),
                atan2(dot(horizon_back, n_perp), dot(horizon_back, n_dir)),
            );
            front_back = clamp(vec2<f32>(0.5) + front_back * (1.0 / PI), vec2<f32>(0.0), vec2<f32>(1.0));

            let mask = update_sectors(min(front_back.x, front_back.y), max(front_back.x, front_back.y));

            // Only the sectors this sample claims first (nearest emitter)
            // contribute: later samples behind it see those bits already set.
            let new_bits = f32(countOneBits(mask & ~bitmask));
            bitmask |= mask;
            let gi_weight = new_bits / SECTOR_COUNT;
            if (gi_weight <= 0.0) {
                continue;
            }
            let cos_receiver = max(dot(world_normal, horizon), 0.0);
            let cos_emitter = max(dot(sample_normal, -horizon), 0.0);
            let falloff = 1.0 / (1.0 + dist * dist * 0.1);
            total_lighting += gi_weight * sample_light * cos_receiver * cos_emitter * falloff;
            max_ray_dist = max(max_ray_dist, dist);
        }

        total_visibility += 1.0 - f32(countOneBits(bitmask)) / SECTOR_COUNT;
    }

    total_lighting /= f32(SLICE_COUNT);
    total_visibility /= f32(SLICE_COUNT);
    // Hemisphere irradiance normalization. Each slice's bitmask fraction
    // integrates over its π-radian visible arc (per-bit arc = π/32), and the
    // 8 slice lunes tile the azimuth with 2π/8 each: E = TAU·π·mean(S_slice).
    // The reference stops at ×TAU — π short of the physical irradiance — and
    // compensates with scene brightness; corrected here so the intensity
    // cvar means one thing across scenes.
    total_lighting *= TAU * PI;

    textureStore(ssil_out, pixel, vec4<f32>(total_lighting, total_visibility));
    textureStore(ray_dist_out, pixel, vec4<f32>(max_ray_dist, 0.0, 0.0, 0.0));
}
