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
// face-culled. Stats: `stats[0]` counts candidates of this run (non-empty geos
// matching `params.stream`), `stats[1]` counts visible ones; both accumulate
// across the opaque and transparent dispatches of a frame (each dispatch
// zeroes first, and the zeroing writes land before the encoder runs).
//
// Binding 5 is reserved for the HiZ occlusion pyramid.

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
    // Uniform address space rounds array strides to 16, so the pad is five
    // scalars, not an array.
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
    _pad4: u32,
};

@group(0) @binding(0) var<storage, read> scene_meta: array<MeshObjectUniform>;
@group(0) @binding(1) var<storage, read> scene_geo: array<SceneGeoGpu>;
@group(0) @binding(2) var<storage, read_write> arena: array<DrawIndexedIndirectArgs>;
/// Base command index of each stream run (`group_bases[stream]`), mirroring
/// `params.group_base` for GPU-side consumers.
@group(0) @binding(3) var<storage, read> group_bases: array<u32>;
@group(0) @binding(4) var<storage, read_write> stats: array<atomic<u32>, 2>;
@group(0) @binding(6) var<uniform> params: CullParams;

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
    let cmd = params.group_base + geo.cmd_index;
    if (visible) {
        arena[cmd] = DrawIndexedIndirectArgs(
            geo.index_count,
            1u,
            geo.first_index,
            geo.base_vertex,
            geo.slot,
        );
        atomicAdd(&stats[1u], 1u);
    } else {
        // Zeroed commands are skipped by multi_draw_indexed_indirect.
        arena[cmd] = DrawIndexedIndirectArgs(0u, 0u, 0u, 0, 0u);
    }
}
