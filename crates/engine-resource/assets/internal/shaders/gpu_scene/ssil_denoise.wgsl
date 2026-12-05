// Screen-space indirect lighting with visibility bitmask (`r_ssil 1`), step 2
// of 3: the denoise. The trace's march point-samples the scene: a pixel's
// rays hit the emitter or miss it, so the raw radiance speckles where the
// emitters are small and far (the classic screen-space GI noise). This pass
// blurries the radiance 3x3 with depth-edge weights — the same relative-step
// gate `ao_vbao.wgsl` uses, in camera-relative world space: a neighbour on
// the same surface (its world offset within a texel-footstep fraction of the
// receiver distance) contributes fully, one across a depth edge (another
// surface metres behind) contributes nothing. The visibility channel passes
// through unblurred; background pixels pass through as traced.

// Mirrors `SsilTraceUniform` — the denoise binds the trace's uniform buffer
// (only `viewport` and `inv_proj` are read).
struct SsilTraceUniform {
    viewport: vec4<f32>,
    settings: vec4<f32>,
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
}

@group(0) @binding(0) var ssil_raw: texture_2d<f32>;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var ssil_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> u: SsilTraceUniform;

fn reconstruct_rel(clip: vec4<f32>) -> vec3<f32> {
    let p = u.inv_proj * clip;
    return p.xyz / p.w;
}

fn uv_to_clip(uv: vec2<f32>, depth: f32) -> vec4<f32> {
    return vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - 2.0 * uv.y, depth, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = vec2<u32>(u.viewport.xy);
    if (any(gid.xy >= size)) {
        return;
    }
    let max_texel = vec2<i32>(size) - vec2<i32>(1, 1);
    let pixel = vec2<i32>(gid.xy);
    let texel_size = u.viewport.zw;
    let uv = (vec2<f32>(gid.xy) + 0.5) * texel_size;

    let center = textureLoad(ssil_raw, pixel, 0);
    let center_depth = textureLoad(depth_tex, pixel, 0);
    // Background: nothing to blur across.
    if (center_depth >= 1.0) {
        textureStore(ssil_out, pixel, center);
        return;
    }
    let center_rel = reconstruct_rel(uv_to_clip(uv, center_depth));
    // A texel neighbour's world offset on the same surface scales with the
    // receiver distance (the footprint grows with range); the gate is a
    // fraction of it, so surface curvature passes and depth edges do not.
    let gate = max(length(center_rel) * 0.03, 1e-3);

    var sum = center.rgb;
    var weight_sum = 1.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let q = clamp(pixel + vec2<i32>(dx, dy), vec2<i32>(0), max_texel);
            let q_depth = textureLoad(depth_tex, q, 0);
            if (q_depth >= 1.0) {
                continue;
            }
            let q_uv = (vec2<f32>(q) + 0.5) * texel_size;
            let q_rel = reconstruct_rel(uv_to_clip(q_uv, q_depth));
            let step = length(q_rel - center_rel);
            let weight = saturate(1.25 - step / gate);
            if (weight > 0.0) {
                sum += textureLoad(ssil_raw, q, 0).rgb * weight;
                weight_sum += weight;
            }
        }
    }
    textureStore(ssil_out, pixel, vec4<f32>(sum / weight_sum, center.a));
}
