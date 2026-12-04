// Screen-space ambient occlusion (`r_ao 1`), step 1 of 3: the camera depth as
// a four-level mip chain of linear view-space distance (world units, positive).
//
// Ported from Bevy's Visibility Bitmask AO depth pre-pass
// (crates/bevy_pbr/src/ssao/preprocess_depth.wesl, Bevy Contributors,
// MIT OR Apache-2.0), which follows McGuire's Scalable Ambient Obscurance
// (section 2.2): AO cost is bound by depth reads, so a sample picks the
// coarsest level that covers its footprint.
//
// Deviation from Bevy: the chain stores linear distance instead of the raw
// depth, and the weighted average weighs differences relative to the block's
// nearest distance, so both mean the same at every distance (a half float
// holds raw depth precisely only near the camera).
//
// One dispatch: each invocation copies a 2x2 block of the depth into level 0,
// then the workgroup folds 2x2 blocks of the previous level through levels
// 1..3, sharing each level through workgroup memory. Four levels where Bevy
// has five: the default device limit allows four storage textures per stage.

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
    // The world→view rotation, shared with `ao_vbao.wgsl`'s normal input;
    // this pass works from depth alone and never reads it.
    world_to_view: mat3x3<f32>,
}

@group(0) @binding(0) var input_depth: texture_depth_2d;
// `rgba16float`: the smallest float format that takes storage writes and
// linear filtering on every desktop backend (`r16float` / `rg16float` are
// not storage-capable on Metal). Only the x channel is used.
@group(0) @binding(1) var preprocessed_depth_mip0: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var preprocessed_depth_mip1: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var preprocessed_depth_mip2: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var preprocessed_depth_mip3: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var<uniform> u: AoUniform;
@group(0) @binding(7) var point_clamp_sampler: sampler;

fn linear_distance(depth: f32) -> f32 {
    // The `max` keeps the cleared depth (1.0 = far plane, or infinity behind
    // an endless projection) finite and inside half-float range.
    let reciprocal = max(
        u.settings.z + depth * (u.settings.w - u.settings.z),
        1.0 / u.proj.z,
    );
    return 1.0 / reciprocal;
}

/// Weights of a 2x2 block of the previous level for the next level's depth
/// (Bevy / XeGTAO): distances within a fraction of the block's nearest one
/// count fully, much farther ones fade out, so a silhouette keeps its
/// foreground depth instead of averaging into the background.
fn weighted_average(distance0: f32, distance1: f32, distance2: f32, distance3: f32) -> f32 {
    let nearest = min(min(distance0, distance1), min(distance2, distance3));
    let inv_nearest = 1.0 / max(nearest, 1e-4);
    let depth_range_scale_factor = 0.75;
    let effect_radius = depth_range_scale_factor * 0.5 * 1.457;
    let falloff_range = 0.615 * effect_radius;
    let falloff_from = effect_radius * (1.0 - 0.615);
    let falloff_mul = -1.0 / falloff_range;
    let falloff_add = falloff_from / falloff_range + 1.0;
    let distances = vec4<f32>(distance0, distance1, distance2, distance3);
    let weight = saturate((distances * inv_nearest - 1.0) * falloff_mul + falloff_add);
    return dot(weight, distances) / (weight.x + weight.y + weight.z + weight.w);
}

/// Used to share the depths from the previous MIP level between all invocations in a workgroup
var<workgroup> previous_mip_depth: array<array<f32, 8>, 8>;

@compute
@workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let base_coordinates = vec2<i32>(global_id.xy);

    // MIP 0 - Copy 4 texels from the input depth (per invocation, 8x8 invocations per workgroup)
    let pixel_coordinates0 = base_coordinates * 2i;
    let pixel_coordinates1 = pixel_coordinates0 + vec2<i32>(1i, 0i);
    let pixel_coordinates2 = pixel_coordinates0 + vec2<i32>(0i, 1i);
    let pixel_coordinates3 = pixel_coordinates0 + vec2<i32>(1i, 1i);
    let input_depth_size = vec2<f32>(textureDimensions(input_depth));
    // Integer coordinates: the gather covers the 2x2 block whose top-left
    // texel is `pixel_coordinates0` (x = bottom-left, y = bottom-right,
    // z = top-right, w = top-left of that block).
    let depths_uv = vec2<f32>(pixel_coordinates0) / input_depth_size;
    let depths = textureGather(input_depth, point_clamp_sampler, depths_uv, vec2<i32>(1i, 1i));
    textureStore(
        preprocessed_depth_mip0,
        pixel_coordinates0,
        vec4<f32>(linear_distance(depths.w), 0.0, 0.0, 0.0),
    );
    textureStore(
        preprocessed_depth_mip0,
        pixel_coordinates1,
        vec4<f32>(linear_distance(depths.z), 0.0, 0.0, 0.0),
    );
    textureStore(
        preprocessed_depth_mip0,
        pixel_coordinates2,
        vec4<f32>(linear_distance(depths.x), 0.0, 0.0, 0.0),
    );
    textureStore(
        preprocessed_depth_mip0,
        pixel_coordinates3,
        vec4<f32>(linear_distance(depths.y), 0.0, 0.0, 0.0),
    );

    // MIP 1 - Weighted average of MIP 0's depth values (per invocation, 8x8 invocations per workgroup)
    let depth_mip1 = weighted_average(
        linear_distance(depths.w),
        linear_distance(depths.z),
        linear_distance(depths.x),
        linear_distance(depths.y),
    );
    textureStore(preprocessed_depth_mip1, base_coordinates, vec4<f32>(depth_mip1, 0.0, 0.0, 0.0));
    previous_mip_depth[local_id.x][local_id.y] = depth_mip1;

    workgroupBarrier();

    // MIP 2 - Weighted average of MIP 1's depth values (per invocation, 4x4 invocations per workgroup)
    if all(local_id.xy % vec2<u32>(2u) == vec2<u32>(0u)) {
        let depth0 = previous_mip_depth[local_id.x + 0u][local_id.y + 0u];
        let depth1 = previous_mip_depth[local_id.x + 1u][local_id.y + 0u];
        let depth2 = previous_mip_depth[local_id.x + 0u][local_id.y + 1u];
        let depth3 = previous_mip_depth[local_id.x + 1u][local_id.y + 1u];
        let depth_mip2 = weighted_average(depth0, depth1, depth2, depth3);
        textureStore(preprocessed_depth_mip2, base_coordinates / 2i, vec4<f32>(depth_mip2, 0.0, 0.0, 0.0));
        previous_mip_depth[local_id.x][local_id.y] = depth_mip2;
    }

    workgroupBarrier();

    // MIP 3 - Weighted average of MIP 2's depth values (per invocation, 2x2 invocations per workgroup)
    if all(local_id.xy % vec2<u32>(4u) == vec2<u32>(0u)) {
        let depth0 = previous_mip_depth[local_id.x + 0u][local_id.y + 0u];
        let depth1 = previous_mip_depth[local_id.x + 2u][local_id.y + 0u];
        let depth2 = previous_mip_depth[local_id.x + 0u][local_id.y + 2u];
        let depth3 = previous_mip_depth[local_id.x + 2u][local_id.y + 2u];
        let depth_mip3 = weighted_average(depth0, depth1, depth2, depth3);
        textureStore(preprocessed_depth_mip3, base_coordinates / 4i, vec4<f32>(depth_mip3, 0.0, 0.0, 0.0));
        previous_mip_depth[local_id.x][local_id.y] = depth_mip3;
    }
}
