// Clustered forward point lights (group 2, bindings 5–8, next to
// `shadow.wgsl` / `ao.wgsl`): instead of the capped 32-light
// `lights_u.lights` array, a fragment iterates the lights of its own
// screen-space cluster. The CPU (`engine-renderer
// renderer/features/clustered_lights.rs`) buckets the frame's lights once
// per frame and uploads, per frame-ring slot:
//
//   5 `cluster_lights`   the frame's lights, 64 B each (`GpuLight` /
//                        `ClusterLightGpu` layout, `range` pre-maxed at 1.0;
//                        points first, then spots)
//   6 `cluster_indices`  per-slice X/Y light masks or a global index list
//   7 `cluster_ranges`   per cluster `(offset, count)` for the list path only
//   8 `cluster_grid`     grid + slice parameters and the `enabled` flag
//
// The grid is 32×32-scene-pixel tiles over the viewport times 24 depth
// slices, exponential between the camera's near/far planes. Cluster index =
// (tile_x + tile_y * tiles_x) * 24 + slice — the same formula
// `ClusterGrid::cluster_index` evaluates on the CPU; the tests there mirror
// this file's math, so the two stay in sync.
//
// Opt in by including this file (after the shader's own `lights_u`
// declaration is fine — the bindings are distinct) and iterating
// `clustered_light_count` / `clustered_light` instead of the fixed array.
// Shaders that never include it keep working: the bind group simply carries
// entries the module does not declare. With `enabled == 0` (a frame with no
// lights) the accessors read zero lights without touching storage.

// 64 B: a point light (`kind = 0`) or a spot (`kind = 1`) with its cone.
// Layout must match `engine-renderer` `GpuLight` and `inc/spot_lights.wgsl`.
// `_pad` carries the light's shadow strength, sign-encoded: NEGATIVE marks a
// virtual light (`-strength`) that only soft screen-space shadows consume —
// every light loop must skip it (never add its colour); positive scales a
// dynamic light's shadowing; zero disables its shadows.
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
    _pad: f32,
};

/// One light for shading (the `cluster_lights` fields unpacked).
/// `shadow_strength` < 0 marks a virtual light (see `ClusterLightGpu`).
struct ClusteredLight {
    position: vec3<f32>,
    range: f32,
    color: vec3<f32>,
    intensity: f32,
    direction: vec3<f32>,
    cos_outer: f32,
    cos_inner: f32,
    kind: u32,
    cookie: u32,
    shadow_strength: f32,
};

struct ClusterGridUniform {
    tiles_x: u32,
    tiles_y: u32,
    slices: u32,
    light_count: u32,
    near: f32,
    /// `slices / log2(far / near)` — scales `log2(depth/near)` into slice
    /// units.
    slice_scale: f32,
    enabled: u32,
    axis_masks: u32,
};

@group(2) @binding(5) var<storage, read> cluster_lights: array<ClusterLightGpu>;
@group(2) @binding(6) var<storage, read> cluster_indices: array<u32>;
@group(2) @binding(7) var<storage, read> cluster_ranges: array<vec2<u32>>;
@group(2) @binding(8) var<uniform> cluster_grid: ClusterGridUniform;

/// Cluster of the fragment at `frag_px` (`@builtin(position).xy`, scene
/// pixels — the mesh passes render at the scene size) and view depth
/// `clip_w`: the `w` the vertex stage's
/// `mesh_view.view_proj * vec4(world_pos - camera_pos, 1)` produces (its
/// rows are the camera axes, so `w` is the positive view depth). Pass it
/// through a varying — `@builtin(position).w` is the *reciprocal*.
fn cluster_of(frag_px: vec2<f32>, clip_w: f32) -> u32 {
    // Tile from the pixel (WGSL float→uint truncates; pixels are non-negative
    // framebuffer coordinates), clamped against the CPU's grid clamp.
    let tile_x = min(u32(max(frag_px.x, 0.0)) / 32u, cluster_grid.tiles_x - 1u);
    let tile_y = min(u32(max(frag_px.y, 0.0)) / 32u, cluster_grid.tiles_y - 1u);
    // Exponential slices: `log2(t/near)` in [0, log2(far/near)] scaled to
    // [0, slices). Fragments at or behind the near plane clamp to slice 0.
    let t = max(clip_w, cluster_grid.near);
    let s = clamp(
        log2(t / cluster_grid.near) * cluster_grid.slice_scale,
        0.0,
        f32(cluster_grid.slices) - 1.0,
    );
    return (tile_x + tile_y * cluster_grid.tiles_x) * cluster_grid.slices + u32(s);
}

// Each light covers a rectangle per slice. Both axes must contain its bit.
fn cluster_light_mask(c: u32) -> u32 {
    let tile = c / cluster_grid.slices;
    let width = cluster_grid.tiles_x;
    let base = (c % cluster_grid.slices) * (width + cluster_grid.tiles_y);
    return cluster_indices[base + tile % width] & cluster_indices[base + width + tile / width];
}

/// Cluster count of lights for the pixel's cluster (`cluster_of`); 0 while
/// clustering is off or the cluster is empty.
fn clustered_light_count(cluster: u32) -> u32 {
    if (cluster_grid.enabled == 0u) {
        return 0u;
    }
    let last = cluster_grid.tiles_x * cluster_grid.tiles_y * cluster_grid.slices - 1u;
    let c = min(cluster, last);
    if (cluster_grid.axis_masks != 0u) {
        return countOneBits(cluster_light_mask(c));
    }
    return cluster_ranges[c].y;
}

/// Light `i` (`i < clustered_light_count(cluster)`) of the pixel's cluster:
/// the CPU wrote the block, so the indices are in bounds.
fn clustered_light(cluster: u32, i: u32) -> ClusteredLight {
    let last = cluster_grid.tiles_x * cluster_grid.tiles_y * cluster_grid.slices - 1u;
    let c = min(cluster, last);
    var light_idx: u32;
    if (cluster_grid.axis_masks != 0u) {
        var mask = cluster_light_mask(c);
        for (var j = 0u; j < i; j++) {
            mask &= mask - 1u;
        }
        light_idx = firstTrailingBit(mask);
    } else {
        light_idx = cluster_indices[cluster_ranges[c].x + i];
    }
    let l = cluster_lights[light_idx];
    return ClusteredLight(
        l.position,
        l.range,
        l.color,
        l.intensity,
        l.direction,
        l.cos_outer,
        l.cos_inner,
        l.kind,
        l.cookie,
        l._pad,
    );
}
