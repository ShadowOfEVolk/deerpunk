// GPU transparent sort (`r_transparent_sort = gpu`): the compute stages that
// order the transparent stream back-to-front before the cull dispatch of the
// same camera reads their output. Frame-graph pass `transparent_sort`
// (renderer/features/transparent.rs) encodes them; the CPU strategy writes
// the same positions buffer from the CPU mirror instead.
//
// The CPU primes the slot's positions buffer with one `u32` per persistent
// geo: the transparent group rank of that geo (`0` when the geo is not in the
// transparent run — never read for those). Three stages over one bind-group
// family:
//
// 1. `build` — invocation `i` handles persistent geo `i` while `i` also
//    doubles as a pad slot: non-empty transparent geos pack a sort key into
//    `keys[geo.cmd_index]` (the plan-assigned position inside the transparent
//    run), every slot `i >= run_len` becomes a pad. The key packs
//      - the transparent group rank into the high 16 bits — a global network
//        therefore keeps groups contiguous, so each `multi_draw_indexed_indirect`
//        still draws exactly its group's command range,
//      - the inverted top 16 bits of the view distance of the slot's world
//        AABB centre next (ascending key order = descending distance =
//        farthest first), quantized like the depth of the HiZ test (ties
//        within the quantum fall through to the geo index),
//      - the geo index in the low 32 bits — the deterministic tie-break that
//        keeps equal-depth geos in arena order, matching the CPU strategy's
//        stable sort. WGSL has no u64, so the key travels as the `vec2<u32>`
//        pair (hi, lo) of this layout.
//    Pads are `(u32::MAX, u32::MAX)` — no real group rank (the rank is
//    capped below `0xFFFF`) can reach them, so they sort to the end.
// 2. `bitonic_pass` — one dispatch per `(k, j_mask)` of the classic bitonic
//    network over the power-of-two padded run; the CPU issues the pass
//    sequence (`transparent::bitonic_passes`) with one dynamic-offset params
//    entry per dispatch.
// 3. `scatter` — sorted slot `i` writes `positions[key.geo] = i`: the sorted
//    index *is* the command position inside the run, because the plan lays
//    the groups out contiguously in the same order the keys' group bits sort
//    them. The cull then reads `positions[geo]` for its transparent stream
//    (`cull.wgsl` binding 8); opaque geos keep `geo.cmd_index`.

const SCENE_FLAG_TRANSPARENT: u32 = 2u;

/// Mirror of `MeshObjectUniform` in `inc/mesh_uniform_slot.wgsl` (128 bytes).
struct MeshObjectUniform {
    model: mat4x4<f32>,
    material_data: vec4<u32>,
    bounds_min: vec3<f32>,
    aux: u32,
    bounds_max: vec3<f32>,
    face_geo_start: u32,
    face_geo_count: u32,
    layer_mask: u32,
    flags: u32,
    /// Per-draw `DrawFx` override packed RGBA (bit 31 = present); read-only
    /// mirror of `SceneMetaGpu.draw_fx`.
    draw_fx: u32,
};

/// Mirror of `SceneGeoGpu` (engine-renderer/src/gpu_scene.rs, 32 bytes).
struct SceneGeoGpu {
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
    buffer_id: u32,
    batch_key: u32,
    face: u32,
    slot: u32,
    cmd_index: u32,
};

/// Mirror of `transparent::SortParams` (48 bytes: the WGSL struct rounds to
/// the uniform alignment of 16). `build` reads the camera and the run sizes,
/// `bitonic_pass` the network step, `scatter` the bound.
struct SortParams {
    camera_pos: vec3<f32>,
    geo_count: u32,
    run_len: u32,
    padded: u32,
    /// Bitonic network stage (`k`, `j_mask`); unused elsewhere.
    k: u32,
    j_mask: u32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> scene_meta: array<MeshObjectUniform>;
@group(0) @binding(1) var<storage, read> scene_geo: array<SceneGeoGpu>;
/// Per-geo `u32`: in = the geo's transparent group rank (CPU-written), out =
/// the command position inside the transparent run (scatter). The cull reads
/// the out values for its transparent stream.
@group(0) @binding(2) var<storage, read_write> positions: array<u32>;
/// Sort keys as (hi, lo) pairs — the u64 layout WGSL cannot name.
@group(0) @binding(3) var<storage, read_write> keys: array<vec2<u32>>;
@group(0) @binding(4) var<uniform> params: SortParams;

/// Lexicographic (hi, lo) compare of a packed u64 key.
fn key_less(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

/// Key of persistent geo `i`: group rank (high 16) | inverted distance
/// quantum (next 16) | geo (low 32). See the module doc for the layout.
fn sort_key(i: u32, geo: SceneGeoGpu) -> vec2<u32> {
    let obj = scene_meta[geo.slot];
    let center = (obj.bounds_min + obj.bounds_max) * 0.5;
    let d = distance(center, params.camera_pos);
    // IEEE bits of a non-negative distance order like the distance itself;
    // inverting makes larger distances sort first (back-to-front), the top
    // 16 bits are the quantum.
    let inv16 = (~bitcast<u32>(d)) >> 16u;
    let group = positions[i] & 0xFFFFu;
    return vec2<u32>((group << 16u) | inv16, i);
}

/// The sorted output index lands inside the group's own command range: the
/// plan lays the groups out contiguously in rank order, and the group bits
/// make the network keep them that way.
@compute @workgroup_size(64)
fn build(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.geo_count && i >= params.padded) {
        return;
    }
    // Slot `i >= run_len` is a pad of the power-of-two rounded run; it may
    // still carry a geo (invocations cover geos and pads at once — the two
    // writes hit different slots: a key goes to `geo.cmd_index < run_len`).
    if (i >= params.run_len) {
        if (i < params.padded) {
            keys[i] = vec2<u32>(0xFFFFFFFFu, 0xFFFFFFFFu);
        }
        if (i >= params.geo_count) {
            return;
        }
    }
    let geo = scene_geo[i];
    // Unresolved or emptied rows carry no command (and a stale cmd_index).
    if (geo.index_count == 0u) {
        return;
    }
    let obj = scene_meta[geo.slot];
    if ((obj.flags & SCENE_FLAG_TRANSPARENT) == 0u) {
        return;
    }
    keys[geo.cmd_index] = sort_key(i, geo);
}

/// One compare-exchange sweep of the bitonic network: blocks of `k` elements
/// sort ascending when their first index has no `k` bit, descending
/// otherwise; `j_mask` is the buddy distance of the sweep.
@compute @workgroup_size(64)
fn bitonic_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.padded) {
        return;
    }
    let l = i ^ params.j_mask;
    if (l <= i || l >= params.padded) {
        return;
    }
    let a = keys[i];
    let b = keys[l];
    let ascending = (i & params.k) == 0u;
    let swap = select(key_less(a, b), key_less(b, a), ascending);
    if (swap) {
        keys[i] = b;
        keys[l] = a;
    }
}

/// Sorted slot `i` tells its geo its command position: `positions[geo] = i`.
/// Pads (geo = u32::MAX) have no geo and are skipped.
@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.padded) {
        return;
    }
    let key = keys[i];
    if (key.y == 0xFFFFFFFFu) {
        return;
    }
    positions[key.y] = i;
}
