// GPU scene cull: one invocation per persistent geo, one command out.
//
// For every `scene_geo[i]` (`i < params.geo_count`) the invocation decides
// whether the geo draws in this dispatch's stream and fills its indirect
// command with `DrawIndexedIndirectArgs { index_count, 1, first_index,
// base_vertex, first_instance = slot }` — the exact command the mesh shaders
// expect for `first_instance` = scene slot. A culled geo zeroes its command
// slot instead: the CPU issues exactly the command count the plan knows and
// Metal skips zero draws cheaply, so `MULTI_DRAW_INDIRECT_COUNT` is not needed.
// Every command of the covered run is rewritten each dispatch — there is no
// stale command left from the previous frame, and the arena needs no zero fill.
//
// ## Clip matrix form
//
// The frustum test clips the AABB corners **camera-relative** with the matrix
// the mesh vertex shaders clip with (`inc/mesh_clip.wgsl`):
//
//     mesh_clip_from_world(view_proj, p, camera_pos) = view_proj * (p - camera_pos)
//
// `params.view_proj` is the camera-rotation-only matrix
// (`engine-common::coord::view_proj_world_mesh_clip(projection, rotation)`),
// the same value mesh shaders receive as `mu.view_proj` — *not* the world
// `projection * view`. Both forms test the same half-spaces (they differ by a
// translation conjugation), but clipping exactly what the vertex stage clips
// keeps culling from disagreeing with rasterization on large worlds, where the
// absolute matrix loses f32 precision (see `build_snapshots`). The plane test
// is the Rust reference `Frustum::intersects_aabb`
// (engine-renderer/src/frustum.rs): the box is out only when all 8 corners
// fall outside one of the six clip half-spaces `-w <= x,y,z <= w`.
//
// Cardinal faces mirror `cardinal_face_visible`
// (engine-renderer/src/renderer/features/mesh.rs): faces `1..=6` are
// -X +X -Y +Y -Z +Z, face 0 always draws, and an invalid bounds box is never
// face-culled.
//
// ## HiZ occlusion (primary camera only, `params.hiz_mips != 0`)
//
// After the frustum test the box runs a conservative occlusion test against
// `hiz_pyramid` — the R32Float mip chain of the **previous** frame's depth
// built by `hiz_build` after that frame's mesh pass (one-frame latency, like
// the query occlusion this replaced; Rust reference in
// `renderer/features/hiz.rs`). The chain stores the minimum depth (nearest)
// per texel:
//
// 1. The 8 corners are projected with the same camera-relative clip matrix
//    (wgpu clip Z in [0, 1]); a corner at or behind the near plane (`w <= 0`)
//    makes the projection undefined, so such a box is never occluded.
// 2. The ndc box becomes an inclusive level-0 pixel rectangle (ndc +y is the
//    top row, so the y axis flips); edges round outward (`floor`/`ceil - 1`).
// 3. Taps come from the rectangle's **fully-inside** region: `hiz_level`
//    picks the largest level whose texel still fits at least twice into the
//    rectangle's smaller edge, and the four taps are the corner texels of
//    the block-aligned region `ceil(p0/t) .. (p1+1-t)/t`. A texel fully
//    inside the rectangle can only contain the box's own (last frame's)
//    depth or its occluder's — never third-party geometry — so the test
//    cannot falsely occlude a box against nearer screen-space neighbours
//    (the flat ground below the horizon). What is lost: the rectangle's
//    edge and middle regions are unchecked, so a box hidden only there
//    stays visible — a missed occlusion draws a box that might be hidden,
//    never the reverse.
// 4. Occluded only if **every** tap depth is strictly smaller than the box's
//    nearest corner depth — a tie or a far texel keeps the box.
//
// Hysteresis smooths the one-frame-latency verdict at silhouette edges:
// `hiz_state[slot]` (1 = the previous test said occluded) turns a single
// occluded verdict into "still draws this frame" and hides the slot on the
// second consecutive one; the first non-occluded verdict shows it again.
// All face bins of a slot derive the same verdict from the same bounds, so
// their redundant state writes agree. The state is the primary camera's only:
// dispatches with `hiz_mips == 0` (other cameras, the frame before the first
// pyramid exists) never touch it.
//
// Stats: `stats[0]` counts candidates of this run (non-empty geos matching
// `params.stream`), `stats[1]` counts drawn commands, `stats[2]` the commands
// the hysteresis dropped; all accumulate across the opaque and transparent
// dispatches of a frame (each dispatch zeroes first, and the zeroing writes
// land before the encoder runs).

const SCENE_FLAG_HIDDEN: u32 = 1u;
const SCENE_FLAG_TRANSPARENT: u32 = 2u;

/// Mirror of `MeshObjectUniform` in `inc/mesh_uniform_slot.wgsl` (128 bytes);
/// the include itself binds `mesh_view` at group 0 / binding 2, which this
/// pass uses for the command arena, so the struct is restated here.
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
    _pad: u32,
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

/// Mirror of `wgpu::util::DrawIndexedIndirectArgs` (20 bytes); the mesh pass
/// draws the arena with `multi_draw_indexed_indirect`.
struct DrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

/// Mirror of `gpu_cull::CullParams` (112 bytes: trailing pad covers the WGSL
/// struct rounding to the uniform alignment of 16).
struct CullParams {
    view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    layer_mask: u32,
    /// `0` opaque, `1` transparent (`SCENE_FLAG_TRANSPARENT`).
    stream: u32,
    /// Persistent geo count the dispatch walks.
    geo_count: u32,
    /// First command index of the run this dispatch fills.
    group_base: u32,
    /// HiZ pyramid level-0 size (the viewport the bound depth was rendered
    /// at).
    viewport_w: f32,
    viewport_h: f32,
    /// Pyramid level count; `0` = HiZ off (non-primary camera, or no pyramid
    /// yet).
    hiz_mips: u32,
    // Uniform address space rounds array strides to 16, so the pad is two
    // scalars, not an array.
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> scene_meta: array<MeshObjectUniform>;
@group(0) @binding(1) var<storage, read> scene_geo: array<SceneGeoGpu>;
@group(0) @binding(2) var<storage, read_write> arena: array<DrawIndexedIndirectArgs>;
/// Base command index of each stream run (`group_bases[stream]`), mirroring
/// `params.group_base` for GPU-side consumers.
@group(0) @binding(3) var<storage, read> group_bases: array<u32>;
@group(0) @binding(4) var<storage, read_write> stats: array<atomic<u32>, 3>;
/// HiZ pyramid of the previous frame's depth (R32Float min-depth chain).
@group(0) @binding(5) var hiz_pyramid: texture_2d<f32>;
@group(0) @binding(6) var<uniform> params: CullParams;
/// Per-slot hysteresis state: 1 = the slot's previous HiZ test said
/// occluded. GPU-written only (see `GpuScene::hiz_state_buffer`).
@group(0) @binding(7) var<storage, read_write> hiz_state: array<atomic<u32>>;
/// Transparent command positions, one `u32` per persistent geo (see
/// `renderer/features/transparent.rs`): the position inside the transparent
/// run the active sort strategy assigned this frame. The opaque stream
/// never reads it (`params.stream == 0` keeps `geo.cmd_index`).
@group(0) @binding(8) var<storage, read> positions: array<u32>;

/// Camera-relative clip position, the engine's `mesh_clip_from_world`.
fn clip_corner(corner: vec3<f32>) -> vec4<f32> {
    return params.view_proj * vec4<f32>(corner - params.camera_pos, 1.0);
}

/// Rust reference: `Frustum::intersects_aabb`. The box is out only when all
/// 8 corners fall outside one clip half-space; invalid bounds never pass.
fn aabb_in_frustum(bounds_min: vec3<f32>, bounds_max: vec3<f32>) -> bool {
    if (any(bounds_min > bounds_max)) {
        return false;
    }
    let c0 = clip_corner(vec3<f32>(bounds_min.x, bounds_min.y, bounds_min.z));
    let c1 = clip_corner(vec3<f32>(bounds_max.x, bounds_min.y, bounds_min.z));
    let c2 = clip_corner(vec3<f32>(bounds_min.x, bounds_max.y, bounds_min.z));
    let c3 = clip_corner(vec3<f32>(bounds_max.x, bounds_max.y, bounds_min.z));
    let c4 = clip_corner(vec3<f32>(bounds_min.x, bounds_min.y, bounds_max.z));
    let c5 = clip_corner(vec3<f32>(bounds_max.x, bounds_min.y, bounds_max.z));
    let c6 = clip_corner(vec3<f32>(bounds_min.x, bounds_max.y, bounds_max.z));
    let c7 = clip_corner(vec3<f32>(bounds_max.x, bounds_max.y, bounds_max.z));
    if !(c0.x >= -c0.w || c1.x >= -c1.w || c2.x >= -c2.w || c3.x >= -c3.w
        || c4.x >= -c4.w || c5.x >= -c5.w || c6.x >= -c6.w || c7.x >= -c7.w) {
        return false;
    }
    if !(c0.x <= c0.w || c1.x <= c1.w || c2.x <= c2.w || c3.x <= c3.w
        || c4.x <= c4.w || c5.x <= c5.w || c6.x <= c6.w || c7.x <= c7.w) {
        return false;
    }
    if !(c0.y >= -c0.w || c1.y >= -c1.w || c2.y >= -c2.w || c3.y >= -c3.w
        || c4.y >= -c4.w || c5.y >= -c5.w || c6.y >= -c6.w || c7.y >= -c7.w) {
        return false;
    }
    if !(c0.y <= c0.w || c1.y <= c1.w || c2.y <= c2.w || c3.y <= c3.w
        || c4.y <= c4.w || c5.y <= c5.w || c6.y <= c6.w || c7.y <= c7.w) {
        return false;
    }
    if !(c0.z >= -c0.w || c1.z >= -c1.w || c2.z >= -c2.w || c3.z >= -c3.w
        || c4.z >= -c4.w || c5.z >= -c5.w || c6.z >= -c6.w || c7.z >= -c7.w) {
        return false;
    }
    if !(c0.z <= c0.w || c1.z <= c1.w || c2.z <= c2.w || c3.z <= c3.w
        || c4.z <= c4.w || c5.z <= c5.w || c6.z <= c6.w || c7.z <= c7.w) {
        return false;
    }
    return true;
}

/// Rust reference: `cardinal_face_visible`. Faces `1..=6` are -X +X -Y +Y -Z +Z;
/// the face drops when the camera is outside the box on the far side of its
/// normal. Face 0 (and invalid bounds) always draws.
fn cardinal_face_visible(face: u32, bounds_min: vec3<f32>, bounds_max: vec3<f32>) -> bool {
    if (any(bounds_min > bounds_max)) {
        return true;
    }
    let cam = params.camera_pos;
    switch face {
        case 1u: {
            return cam.x <= bounds_max.x;
        }
        case 2u: {
            return cam.x >= bounds_min.x;
        }
        case 3u: {
            return cam.y <= bounds_max.y;
        }
        case 4u: {
            return cam.y >= bounds_min.y;
        }
        case 5u: {
            return cam.z <= bounds_max.z;
        }
        case 6u: {
            return cam.z >= bounds_min.z;
        }
        default: {
            return true;
        }
    }
}

/// Rust reference: `hiz_mip_for_extent` (tests of `renderer/features/hiz.rs`).
/// The largest level whose texel (2^L pixels) still fits at least twice into
/// an extent of `extent` level-0 pixels, clamped to the last level.
fn hiz_level(extent: u32) -> u32 {
    var level = 0u;
    loop {
        if (level + 1u >= params.hiz_mips || (2u << (level + 1u)) > extent) {
            break;
        }
        level = level + 1u;
    }
    return level;
}

/// Conservative HiZ occlusion: true only when the pyramid is strictly nearer
/// than the box everywhere its screen rectangle covers. See the module doc
/// for the four steps; Rust reference `aabb_screen_rect` (tests of
/// `renderer/features/hiz.rs`).
fn hiz_occluded(bounds_min: vec3<f32>, bounds_max: vec3<f32>) -> bool {
    var corners: array<vec3<f32>, 8> = array<vec3<f32>, 8>(
        vec3<f32>(bounds_min.x, bounds_min.y, bounds_min.z),
        vec3<f32>(bounds_max.x, bounds_min.y, bounds_min.z),
        vec3<f32>(bounds_min.x, bounds_max.y, bounds_min.z),
        vec3<f32>(bounds_max.x, bounds_max.y, bounds_min.z),
        vec3<f32>(bounds_min.x, bounds_min.y, bounds_max.z),
        vec3<f32>(bounds_max.x, bounds_min.y, bounds_max.z),
        vec3<f32>(bounds_min.x, bounds_max.y, bounds_max.z),
        vec3<f32>(bounds_max.x, bounds_max.y, bounds_max.z),
    );
    var ndc_min = vec3<f32>(1e30);
    var ndc_max = vec3<f32>(-1e30);
    for (var i = 0u; i < 8u; i = i + 1u) {
        let c = clip_corner(corners[i]);
        // The projection is undefined across the near plane (the camera is
        // inside or the box straddles it): never occlude such a box.
        if (c.w <= 0.0) {
            return false;
        }
        let n = c.xyz / c.w;
        ndc_min = min(ndc_min, n);
        ndc_max = max(ndc_max, n);
    }
    // NDC → inclusive level-0 pixels. wgpu viewports map ndc +y to the top
    // row, so the y axis flips; edges round outward (floor / ceil - 1).
    let fx0 = (ndc_min.x * 0.5 + 0.5) * params.viewport_w;
    let fx1 = (ndc_max.x * 0.5 + 0.5) * params.viewport_w;
    let fy0 = (0.5 - ndc_max.y * 0.5) * params.viewport_h;
    let fy1 = (0.5 - ndc_min.y * 0.5) * params.viewport_h;
    let px0 = max(floor(vec2<f32>(fx0, fy0)), vec2<f32>(0.0));
    let px1 = min(
        ceil(vec2<f32>(fx1, fy1)) - vec2<f32>(1.0),
        vec2<f32>(params.viewport_w, params.viewport_h) - vec2<f32>(1.0),
    );
    if (any(px1 < px0)) {
        return false;
    }
    let p0 = vec2<u32>(px0);
    let p1 = vec2<u32>(px1);
    // The box's nearest depth: the smallest projected corner z.
    let box_nearest = ndc_min.z;
    // Corner texels of the rectangle's block-aligned **fully-inside**
    // region: texels `[ceil(p0/t), (p1+1-t)/t]` lie entirely within the
    // rectangle, so their min depth is the box's own or its occluder's —
    // never a nearer screen-space neighbour. The smaller edge drives the
    // level: two texels fit into it, so the region is never empty (at worst
    // level 0 = the rectangle's own corner pixels).
    let extent = min(p1.x - p0.x + 1u, p1.y - p0.y + 1u);
    let level = hiz_level(extent);
    let t = 1u << level;
    let shift = vec2<u32>(level);
    let level_dims = max(
        vec2<u32>(u32(params.viewport_w), u32(params.viewport_h)) >> shift,
        vec2<u32>(1u),
    );
    let last = level_dims - vec2<u32>(1u);
    let kx = vec2<u32>(
        min((p0.x + t - 1u) >> shift.x, last.x),
        min((p1.x + 1u - t) >> shift.x, last.x),
    );
    let ky = vec2<u32>(
        min((p0.y + t - 1u) >> shift.y, last.y),
        min((p1.y + 1u - t) >> shift.y, last.y),
    );
    let d00 = textureLoad(hiz_pyramid, vec2<i32>(i32(kx.x), i32(ky.x)), i32(level)).x;
    let d10 = textureLoad(hiz_pyramid, vec2<i32>(i32(kx.y), i32(ky.x)), i32(level)).x;
    let d01 = textureLoad(hiz_pyramid, vec2<i32>(i32(kx.x), i32(ky.y)), i32(level)).x;
    let d11 = textureLoad(hiz_pyramid, vec2<i32>(i32(kx.y), i32(ky.y)), i32(level)).x;
    return d00 < box_nearest && d10 < box_nearest && d01 < box_nearest && d11 < box_nearest;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let geo_index = gid.x;
    if (geo_index >= params.geo_count) {
        return;
    }
    let geo = scene_geo[geo_index];
    // Unresolved or emptied rows carry no command (freed ranges are zeroed).
    if (geo.index_count == 0u) {
        return;
    }
    let obj = scene_meta[geo.slot];
    let transparent = (obj.flags & SCENE_FLAG_TRANSPARENT) != 0u;
    // Geos of the other stream belong to the other dispatch's run.
    if (u32(transparent) != params.stream) {
        return;
    }
    atomicAdd(&stats[0u], 1u);

    let visible = (obj.flags & SCENE_FLAG_HIDDEN) == 0u
        && (obj.layer_mask & params.layer_mask) != 0u
        && aabb_in_frustum(obj.bounds_min, obj.bounds_max)
        && cardinal_face_visible(geo.face, obj.bounds_min, obj.bounds_max);
    // The transparent stream's order comes from the sort (binding 8); the
    // opaque stream keeps the plan's arena order.
    let cmd_pos = select(geo.cmd_index, positions[geo_index], params.stream == 1u);
    let cmd = params.group_base + cmd_pos;
    if (!visible) {
        arena[cmd] = DrawIndexedIndirectArgs(0u, 0u, 0u, 0, 0u);
        return;
    }
    // HiZ occlusion: primary camera only (`hiz_mips != 0`); the hysteresis
    // state is that camera's and no other dispatch touches it.
    if (params.hiz_mips != 0u) {
        let occluded = hiz_occluded(obj.bounds_min, obj.bounds_max);
        let occluded_before = atomicLoad(&hiz_state[geo.slot]) == 1u;
        atomicStore(&hiz_state[geo.slot], select(0u, 1u, occluded));
        if (occluded && occluded_before) {
            // Second consecutive occluded frame: drop the command.
            arena[cmd] = DrawIndexedIndirectArgs(0u, 0u, 0u, 0, 0u);
            atomicAdd(&stats[2u], 1u);
            return;
        }
    }
    arena[cmd] = DrawIndexedIndirectArgs(
        geo.index_count,
        1u,
        geo.first_index,
        geo.base_vertex,
        geo.slot,
    );
    atomicAdd(&stats[1u], 1u);
}
