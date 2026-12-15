// Screen-space ambient occlusion (`r_ao 1`), step 2 of 3: Visibility Bitmask
// Ambient Occlusion.
//
// Ported from Bevy's `crates/bevy_pbr/src/ssao/ssao.wesl` (Bevy Contributors,
// MIT OR Apache-2.0), which is heavily based on XeGTAO v1.30 (Intel) and on
// the paper "Screen Space Indirect Lighting with Visibility Bitmask"
// (https://arxiv.org/abs/2301.11376): every slice sweeps samples on both
// sides of the pixel and marks the occluded arc of the hemisphere as a run of
// bits; the visible fraction of all slices' bitmasks is the visibility.
//
// Deviations from Bevy:
// - Prefer the G-buffer normal, falling back to five depth texels.
// - The depth chain holds linear view-space distance, so positions rebuild
//   analytically instead of through an inverse view-projection.
// - No temporal jitter: nothing resolves a per-frame pattern without a TAA,
//   so the Hilbert-index noise stays fixed per pixel.
// - Quality level "High" (3 slices x 3 samples per side) is baked in.
// - Two XeGTAO mechanisms the port above dropped are restored: the sample
//   offset snaps to whole texels (the depth texel is a texel-center value,
//   so an off-center reconstruction slides the point off the surface by
//   the depth gradient and same-surface texels become phantom occluders),
//   and each sample must clear the receiver plane by the depth precision.

const PI: f32 = 3.141592653589793;
const HALF_PI: f32 = 1.57079632679;
const SLICE_COUNT: f32 = 3.0;
const SAMPLES_PER_SLICE_SIDE: f32 = 3.0;
/// Levels in the depth chain of `ao_preprocess_depth.wgsl`.
const DEPTH_MIPS: f32 = 4.0;

// Mirrors `AoUniform` in `renderer/features/ao.rs`.
struct AoUniform {
    // Scene target size in texels and its reciprocal.
    viewport: vec4<f32>,
    // x = occlusion radius, y = object thickness, z/w = reciprocal of the
    // linear distance at depth 0 / 1: `1 / distance = z + depth * (w - z)`.
    settings: vec4<f32>,
    // x/y scale of the projection (`clip.x = x * view.x`, `clip.y = y * view.y`),
    // z = the distance the cleared depth maps to (also the cap), w = unused.
    proj: vec4<f32>,
    // The world→view rotation (columns = the rotation's rows), mapping the
    // geometry prepass's world-space normals into view space. Unused by the
    // depth-only path (kept for the uniform's one shared layout).
    world_to_view: mat3x3<f32>,
}

@group(0) @binding(0) var preprocessed_depth: texture_2d<f32>;
@group(0) @binding(1) var hilbert_index_lut: texture_2d<u32>;
@group(0) @binding(2) var ambient_occlusion: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var depth_differences: texture_storage_2d<r32uint, write>;
@group(0) @binding(4) var<uniform> u: AoUniform;
@group(0) @binding(5) var point_clamp_sampler: sampler;
@group(0) @binding(6) var linear_clamp_sampler: sampler;
// The geometry prepass's normal target: xyz = normalized world-space normal
// with the normal map applied, w = roughness. rgb = 0 marks "no G-buffer
// shader drew here" (cleared target, or the 1×1 stand-in bound when the
// prepass ran depth-only) — such pixels keep the depth-reconstructed normal.
@group(0) @binding(7) var gbuffer_normal: texture_2d<f32>;

/// Bevy's approximation (the `max` keeps a dot product rounded above 1 real).
fn fast_acos(in_x: f32) -> f32 {
    let x = min(abs(in_x), 1.0);
    var res = -0.156583 * x + HALF_PI;
    res *= sqrt(1.0 - x);
    return select(PI - res, res, in_x >= 0.0);
}

fn load_noise(pixel_coordinates: vec2<i32>) -> vec2<f32> {
    let index = textureLoad(hilbert_index_lut, pixel_coordinates % 64, 0).r;
    // R2 sequence - http://extremelearning.com.au/unreasonable-effectiveness-of-quasirandom-sequences
    return fract(0.5 + f32(index) * vec2<f32>(0.75487766624669276005, 0.5698402909980532659114));
}

/// Weights of the four direct neighbours for the denoiser (step 3): 1 across
/// a flat surface, 0 across an object edge. Bevy packs the same values.
fn edge_weights(center: f32, left: f32, right: f32, top: f32, bottom: f32) -> vec4<f32> {
    var edge_info = vec4<f32>(left, right, top, bottom) - center;
    let slope_left_right = (edge_info.y - edge_info.x) * 0.5;
    let slope_top_bottom = (edge_info.w - edge_info.z) * 0.5;
    let slope_adjusted = edge_info
        + vec4<f32>(slope_left_right, -slope_left_right, slope_top_bottom, -slope_top_bottom);
    edge_info = min(abs(edge_info), abs(slope_adjusted));
    // Weight the edges by their distance from the camera: a relative step.
    let scale = center * 0.011;
    return saturate(1.25 - edge_info / scale);
}

fn reconstruct_view_space_position(distance: f32, uv: vec2<f32>) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - 2.0 * uv.y);
    // Right-handed view space: the camera looks down -z, so z = -distance.
    return vec3<f32>(ndc.x * distance / u.proj.x, ndc.y * distance / u.proj.y, -distance);
}

fn load_and_reconstruct_view_space_position(uv: vec2<f32>, sample_mip_level: f32) -> vec3<f32> {
    let distance = textureSampleLevel(
        preprocessed_depth, linear_clamp_sampler, uv, sample_mip_level,
    ).r;
    return reconstruct_view_space_position(distance, uv);
}

fn updateSectors(
    min_horizon: f32,
    max_horizon: f32,
    samples_per_slice: f32,
    bitmask: u32,
) -> u32 {
    // Quantize both ends identically: a vanishing arc must not claim a full sector.
    let first = u32(round(min_horizon * samples_per_slice));
    let last = u32(round(max_horizon * samples_per_slice));
    if (last <= first) { return bitmask; }
    return insertBits(bitmask, 0xFFFFFFFFu, first, last - first);
}

fn processSample(
    sample_uv: vec2<f32>,
    mip: f32,
    origin: vec3<f32>,
    normal: vec3<f32>,
    view_vec: vec3<f32>,
    sampling_direction: f32,
    n: vec2<f32>,
    samples_per_slice: f32,
    bitmask: ptr<function, u32>,
) {
    if (any(abs(sample_uv - 0.5) > vec2<f32>(0.5))) { return; }
    let delta_position = load_and_reconstruct_view_space_position(sample_uv, mip) - origin;
    // Reject coplanar samples within the half-float linear depth tolerance.
    if (dot(delta_position, normal) <= -origin.z * 0.001 ||
        dot(delta_position, delta_position) >= u.settings.x * u.settings.x) {
        return;
    }
    let delta_position_back_face = delta_position - view_vec * u.settings.y;

    // Each side of a tilted surface has its own horizon; saturating after
    // the signed rotation clips to the correct half of the hemisphere.
    var front_back_horizon = vec2<f32>(
        fast_acos(dot(normalize(delta_position), view_vec)),
        fast_acos(dot(normalize(delta_position_back_face), view_vec)),
    );
    front_back_horizon = saturate(fma(
        vec2<f32>(sampling_direction),
        -front_back_horizon * (1.0 / PI),
        n,
    ));
    front_back_horizon = select(front_back_horizon.xy, front_back_horizon.yx, sampling_direction >= 0.0);

    *bitmask = updateSectors(front_back_horizon.x, front_back_horizon.y, samples_per_slice, *bitmask);
}

/// The surface normal from the exact level's depth: each axis takes the
/// side whose distance is closer to the centre's, so a silhouette does not
/// bend the normal towards the background.
fn normal_from_depth(pixel: vec2<i32>, center: f32, left: f32, right: f32, top: f32, bottom: f32) -> vec3<f32> {
    let texel = u.viewport.zw;
    let uv = (vec2<f32>(pixel) + 0.5) * texel;
    let center_pos = reconstruct_view_space_position(center, uv);
    let p_left = reconstruct_view_space_position(left, uv - vec2<f32>(texel.x, 0.0));
    let p_right = reconstruct_view_space_position(right, uv + vec2<f32>(texel.x, 0.0));
    let p_top = reconstruct_view_space_position(top, uv - vec2<f32>(0.0, texel.y));
    let p_bottom = reconstruct_view_space_position(bottom, uv + vec2<f32>(0.0, texel.y));
    let dx = select(p_right - center_pos, center_pos - p_left, abs(right - center) > abs(center - left));
    let dy = select(p_top - center_pos, center_pos - p_bottom, abs(top - center) > abs(center - bottom));
    var normal = cross(dx, dy);
    let length2 = dot(normal, normal);
    if (length2 > 1e-16) {
        normal = normal * inverseSqrt(length2);
    } else {
        // Degenerate footprint: straight at the camera.
        normal = reconstruct_view_space_position(center, uv) * -1.0;
        normal = normal * inverseSqrt(max(dot(normal, normal), 1e-16));
    }
    return normal;
}

@compute
@workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let dims = vec2<i32>(u.viewport.xy);
    let pixel = vec2<i32>(global_id.xy);
    if (any(pixel >= dims)) {
        return;
    }
    let texel = u.viewport.zw;
    let uv = (vec2<f32>(pixel) + 0.5) * texel;

    // Five exact distances: the gather at integer coordinates covers the
    // 2x2 block up-left of the pixel (x = left, y = center, z = top,
    // w = top-left), the second one with an offset of (1, 1) the block
    // down-right (x = bottom, z = right).
    let gather_uv = vec2<f32>(pixel) * texel;
    let up_left = textureGather(0, preprocessed_depth, point_clamp_sampler, gather_uv);
    let down_right = textureGather(
        0, preprocessed_depth, point_clamp_sampler, gather_uv, vec2<i32>(1i, 1i),
    );
    let distance_center_raw = up_left.y;
    let weights = edge_weights(
        distance_center_raw, up_left.x, down_right.z, up_left.z, down_right.x,
    );
    textureStore(
        depth_differences,
        pixel,
        vec4<u32>(pack4x8unorm(weights), 0u, 0u, 0u),
    );

    // Avoid depth precision issues.
    let distance_center = distance_center_raw + 0.0001;
    let pixel_position = reconstruct_view_space_position(distance_center, uv);
    var pixel_normal = normal_from_depth(
        pixel, distance_center, up_left.x, down_right.z, up_left.z, down_right.x,
    );
    // The geometry prepass's world-space normal wins where a G-buffer shader
    // wrote one: exact (no neighbourhood probe) and normal-mapped. A zero
    // store — background, or no G-buffer variant / depth-only prepass —
    // keeps the depth reconstruction above.
    let stored_normal = textureLoad(gbuffer_normal, pixel, 0);
    if (dot(stored_normal.xyz, stored_normal.xyz) > 1e-6) {
        pixel_normal = normalize(u.world_to_view * stored_normal.xyz);
    }
    let view_vec = normalize(-pixel_position);
    // Two-sided: the normal always faces the camera.
    var facing_normal = pixel_normal;
    if (dot(facing_normal, view_vec) < 0.0) {
        facing_normal = -facing_normal;
    }

    let noise = load_noise(pixel);
    let safe_radius = max(u.settings.x, 0.0001);
    let sample_scale = (-0.5 * safe_radius * u.proj.xy) / pixel_position.z;
    let sectors = 32.0;

    var occluded_sample_count = 0u;
    for (var slice_t = 0.0; slice_t < SLICE_COUNT; slice_t += 1.0) {
        let slice = slice_t + noise.x;
        let phi = (PI / SLICE_COUNT) * slice;
        let omega = vec2<f32>(cos(phi), sin(phi));

        let direction = vec3<f32>(omega.xy, 0.0);
        let orthographic_direction = direction - (dot(direction, view_vec) * view_vec);
        let axis = normalize(cross(direction, view_vec));
        let projected_normal = facing_normal - axis * dot(facing_normal, axis);
        let projected_normal_length = max(length(projected_normal), 1e-6);

        let sign_norm = sign(dot(orthographic_direction, projected_normal));
        let cos_norm = saturate(dot(projected_normal, view_vec) / projected_normal_length);
        let n = vec2<f32>((HALF_PI - sign_norm * fast_acos(cos_norm)) * (1.0 / PI));

        var bitmask = 0u;

        let sample_mul = vec2<f32>(omega.x, -omega.y) * sample_scale;
        for (var sample_t = 0.0; sample_t < SAMPLES_PER_SLICE_SIDE; sample_t += 1.0) {
            var sample_noise = (slice_t + sample_t * SAMPLES_PER_SLICE_SIDE) * 0.6180339887498948482;
            sample_noise = fract(noise.y + sample_noise);

            var s = (sample_t + sample_noise) / SAMPLES_PER_SLICE_SIDE;
            s *= s; // https://github.com/GameTechDev/XeGTAO#sample-distribution
            // XeGTAO snaps the sample offset to whole texels: the depth
            // texel was taken at its center, so reconstructing at an
            // off-center uv slides the point off the surface by the depth
            // gradient (gradient * sub-texel offset) - on any surface not
            // parallel to the view plane the surface's own texels then
            // reconstruct as phantom near occluders and the wall darkens
            // itself. Zero-length snaps degenerate to the pixel's own
            // biased position (the +0.0001 below), whose direction is pure
            // bias - skip them.
            let sample_texels = round(sample_mul * (s * u.viewport.xy));
            if (all(sample_texels == vec2<f32>(0.0))) {
                continue;
            }
            let sample = sample_texels / u.viewport.xy;

            // The footprint in texels picks the depth level: a sample far
            // from the pixel reads a coarse one.
            // https://github.com/GameTechDev/XeGTAO#memory-bandwidth-bottleneck
            let sample_mip_level = clamp(
                log2(max(length(sample_texels), 1e-4)) - 3.3,
                0.0,
                DEPTH_MIPS - 1.0,
            );
            processSample(uv + sample, sample_mip_level, pixel_position, facing_normal, view_vec, -1.0, n, sectors, &bitmask);
            processSample(uv - sample, sample_mip_level, pixel_position, facing_normal, view_vec, 1.0, n, sectors, &bitmask);
        }

        occluded_sample_count += countOneBits(bitmask);
    }

    var visibility = 1.0 - f32(occluded_sample_count) / (SLICE_COUNT * sectors);
    visibility = clamp(visibility, 0.03, 1.0);

    textureStore(ambient_occlusion, pixel, vec4<f32>(visibility, 0.0, 0.0, 0.0));
}
