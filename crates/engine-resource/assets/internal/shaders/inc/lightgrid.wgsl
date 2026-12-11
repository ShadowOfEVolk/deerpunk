// GPU light grid results for the mesh passes (group 3, binding 0).
//
// One vec4 per result slot: rgb = trilinear sampled light, a = validity
// (1 = a real sample, including black; 0 = miss / grid off). The scene row
// carries its slot in `material_data.w`; `u32::MAX` means the engine made no
// request for this draw.
//
// Consumers take the result when valid and otherwise keep their own fallback
// (the game-packed `material_data.y` for studio models). One fetch per
// fragment — never a per-vertex or per-texel grid traversal.
@group(3) @binding(0) var<storage, read> lightgrid_results: array<vec4<f32>>;

fn lightgrid_result(index: u32) -> vec4<f32> {
    if (index == 0xFFFFFFFFu) {
        return vec4<f32>(0.0);
    }
    return lightgrid_results[index];
}

/// The grid sample at `index` when valid, else the caller's fallback
/// (a game-packed baked light, for example).
fn lightgrid_or(index: u32, fallback: vec3<f32>) -> vec3<f32> {
    let grid = lightgrid_result(index);
    if (grid.a > 0.5) {
        return grid.rgb;
    }
    return fallback;
}
