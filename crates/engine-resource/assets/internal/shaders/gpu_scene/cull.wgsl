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
// `hiz_pyramid` — the R32Float mip chain of **this** frame's occluder depth,
// built by `hiz_build` from the depth prepass before this dispatch runs
// (Unreal-style occluder prepass: occlusion decided before the mesh pass
// opens, no frame of latency; Rust reference in `renderer/features/hiz.rs`).
// The chain stores the maximum depth (farthest) per texel:
//
// 1. The 8 corners are projected with the same camera-relative clip matrix
//    (wgpu clip Z in [0, 1]); a corner at or behind the near plane (`w <= 0`)
//    makes the projection undefined, so such a box is never occluded.
// 2. The ndc box becomes an inclusive level-0 pixel rectangle (ndc +y is the
//    top row, so the y axis flips); edges round outward (`floor`/`ceil - 1`).
// 3. `extent` is the rectangle's larger edge; `level` is the smallest level
//    whose texel (2^L pixels) is at least that wide, clamped to the last
//    level. The taps are the texels containing the rectangle's first and
//    last pixels per axis: with `extent <= 2^level` the two indices differ
//    by at most one, so the <= 2x2 taps cover the whole rectangle. Each
//    texel stores the maximum depth of its block, so every tap nearer than
//    the box means every pixel the rectangle covers is nearer than the box's
//    nearest point — the test is exact and never drops a visible box. (A
//    rectangle wider than a top-level texel skips its middle: a missed
//    occlusion draws a box that might be hidden, never the reverse.)
// 4. Occluded only if **every** tap depth is strictly smaller than the box's
//    nearest corner depth minus an epsilon — the bias keeps a lone object
//    from float-rounding against its own depth.
//
// The primary camera's opaque run is dispatched twice: the `cull_compute`
// dispatch (frustum-only, `recheck != 0`) writes the provisional commands
// the depth prepass draws, and `cull_occlusion` rewrites every command of
// the run with the occlusion verdict (each dispatch rewrites the run
// completely — no stale commands survive). The provisional dispatch counts
// nothing: the re-check does the run's whole accounting.
//
// ## Shadow casters (`params.shadow != 0`)
//
// The sun shadow pass dispatches once under the light view (`camera_pos` =
// light eye, so `cardinal_face_visible` reads it as the light would). Every
// non-empty geo of either stream is a candidate; its command keeps the
// plan's arena order (`geo.cmd_index` — no transparent sort) and lands at
// `group_bases[geo_stream]`, so the shadow pass can issue the opaque and
// transparent group runs as the plan lists them. No HiZ, no provisional
// mode; the counters accumulate into the shadow arena's own stats.
//
/// Stats: `stats[0]` counts candidates of this run (non-empty geos matching
/// `params.stream`), `stats[1]` counts drawn commands, `stats[2]` the
/// commands the occlusion test dropped; all accumulate across the dispatches
/// of a frame (each dispatch zeroes first, and the zeroing writes land
/// before the encoder runs). `stats[3]` counts the frustum-visible geos of
/// the provisional prepass-feed dispatch only: it is the reference the
/// render-death detector compares the occlusion re-check against, since
/// `stats[0]` (pre-frustum) cannot tell an empty view from a broken re-check.

const SCENE_FLAG_HIDDEN: u32 = 1u;
const SCENE_FLAG_TRANSPARENT: u32 = 2u;
/// Mirrors `SCENE_FLAG_SKINNED` (gpu_scene.rs): skinned slots deform through
/// bone palettes the stored box cannot see (it is the reference-pose bounds),
/// so every cull test runs on the box grown by its own diagonal — the same
/// conservative stand-in the shadow schedule applies CPU-side.
const SCENE_FLAG_SKINNED: u32 = 4u;
// Mirrors DRAW_FX_PRESENT | DRAW_FX_ADDITIVE in engine-common.
const DRAW_FX_ADDITIVE_PRESENT: u32 = 0xc0000000u;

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
    /// Pyramid level count; `0` = HiZ off (frustum-only dispatch: other
    /// cameras, the provisional prepass feed, or no pyramid yet).
    hiz_mips: u32,
    /// `!= 0` with `hiz_mips == 0`: the provisional dispatch feeding the
    /// depth prepass. Visible commands are written but not counted — the
    /// occlusion re-check dispatches the run again and does the accounting.
    recheck: u32,
    /// `1` = shadow-caster dispatch: both streams are candidates, commands
    /// keep arena order (no transparent sort) and address `group_bases` by
    /// each geo's own stream. `0` = camera dispatch. (Tail pad to the
    /// uniform alignment of 16 in the camera mode.)
    shadow: u32,
};

@group(0) @binding(0) var<storage, read> scene_meta: array<MeshObjectUniform>;
@group(0) @binding(1) var<storage, read> scene_geo: array<SceneGeoGpu>;
@group(0) @binding(2) var<storage, read_write> arena: array<DrawIndexedIndirectArgs>;
/// Base command index of each stream run (`group_bases[stream]`), mirroring
/// `params.group_base` for GPU-side consumers.
@group(0) @binding(3) var<storage, read> group_bases: array<u32>;
@group(0) @binding(4) var<storage, read_write> stats: array<atomic<u32>, 4>;
/// HiZ pyramid of this frame's depth-prepass depth (R32Float max-depth
/// chain, built by `hiz_build` earlier in the same frame).
@group(0) @binding(5) var hiz_pyramid: texture_2d<f32>;
@group(0) @binding(6) var<uniform> params: CullParams;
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

/// Smallest L with `2^L >= extent` (`ceil_log2(1) == 0`); the integer
/// `countLeadingZeros` form keeps the math exact. Rust reference:
/// `hiz_mip_for_extent` (tests of `renderer/features/hiz.rs`).
fn ceil_log2(extent: u32) -> u32 {
    return 32u - u32(countLeadingZeros(extent - 1u));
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
    // Smallest level whose texel is at least as wide as the rectangle's
    // larger edge. The taps are the texels containing the rectangle's first
    // and last pixels per axis: with `extent <= 2^level` the two indices
    // differ by at most one, so the <= 2x2 taps cover the whole rectangle.
    // Each tap stores the maximum depth of its block — every tap nearer
    // than the box means every pixel under the rectangle is nearer than the
    // box's nearest point. A rectangle wider than a top-level texel skips
    // its middle: a missed occlusion, never a false one.
    let extent = max(p1.x - p0.x + 1u, p1.y - p0.y + 1u);
    let level = min(params.hiz_mips - 1u, ceil_log2(extent));
    // Level dimensions shrink with the mip: clamp the shifted coordinates
    // into the level, or a texel at the level's right/bottom border loads
    // out of bounds — 0.0, the *nearest* depth — and an empty texel would
    // read as an occluder (large boxes touching the viewport edges were
    // culled by exactly this).
    let lw = max(u32(params.viewport_w) >> level, 1u);
    let lh = max(u32(params.viewport_h) >> level, 1u);
    let tx = vec2<u32>(min(p0.x >> level, lw - 1u), min(p1.x >> level, lw - 1u));
    let ty = vec2<u32>(min(p0.y >> level, lh - 1u), min(p1.y >> level, lh - 1u));
    let d00 = textureLoad(hiz_pyramid, vec2<i32>(i32(tx.x), i32(ty.x)), i32(level)).x;
    let d10 = textureLoad(hiz_pyramid, vec2<i32>(i32(tx.y), i32(ty.x)), i32(level)).x;
    let d01 = textureLoad(hiz_pyramid, vec2<i32>(i32(tx.x), i32(ty.y)), i32(level)).x;
    let d11 = textureLoad(hiz_pyramid, vec2<i32>(i32(tx.y), i32(ty.y)), i32(level)).x;
    // The bias keeps a lone object from float-rounding against its own
    // depth; a tie or a farther texel keeps the box.
    let occluding = box_nearest - 1e-5;
    return d00 < occluding && d10 < occluding && d01 < occluding && d11 < occluding;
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
    // Skinned geometry animates beyond its stored box; grow the box so the
    // frustum/face/HiZ tests stay conservative for the pose actually drawn.
    var box_min = obj.bounds_min;
    var box_max = obj.bounds_max;
    if ((obj.flags & SCENE_FLAG_SKINNED) != 0u) {
        let d = box_max - box_min;
        let grow = sqrt(dot(d, d));
        box_min = box_min - vec3<f32>(grow);
        box_max = box_max + vec3<f32>(grow);
    }
    // Geos of the other stream belong to the other dispatch's run. Shadow
    // casters dispatch once for both streams and must still clear their slots.
    if (params.shadow == 0u && u32(transparent) != params.stream) {
        return;
    }
    // The provisional prepass-feed dispatch (`hiz_mips == 0`, `recheck !=
    // 0`) counts nothing — it keeps visible commands for the depth prepass,
    // and the occlusion re-check rewrites the same commands and does the
    // run's whole accounting.
    let provisional = params.hiz_mips == 0u && params.recheck != 0u;
    if (!provisional) {
        atomicAdd(&stats[0u], 1u);
    }

    // Per-draw additive meshes are translucent effects, not sun occluders.
    let additive_shadow = params.shadow != 0u
        && (obj.draw_fx & DRAW_FX_ADDITIVE_PRESENT) == DRAW_FX_ADDITIVE_PRESENT;
    let visible = !additive_shadow && (obj.flags & SCENE_FLAG_HIDDEN) == 0u
        && (obj.layer_mask & params.layer_mask) != 0u
        && aabb_in_frustum(box_min, box_max)
        && cardinal_face_visible(geo.face, box_min, box_max);
    // The transparent stream's order comes from the sort (binding 8); the
    // opaque stream keeps the plan's arena order. Shadow casters always use
    // arena order — the shadow pass issues the groups itself, no sort — and
    // address the run base by each geo's own stream.
    var cmd_pos = geo.cmd_index;
    var base_index = params.stream;
    if (params.shadow == 0u && params.stream == 1u) {
        cmd_pos = positions[geo_index];
    }
    if (params.shadow != 0u) {
        base_index = u32(transparent);
    }
    let cmd = group_bases[base_index] + cmd_pos;
    let command = DrawIndexedIndirectArgs(
        geo.index_count,
        1u,
        geo.first_index,
        geo.base_vertex,
        geo.slot,
    );
    if (!visible) {
        arena[cmd] = DrawIndexedIndirectArgs(0u, 0u, 0u, 0, 0u);
        return;
    }
    // The provisional prepass feed reports how many geos its frustum test
    // found drawable: the re-check re-runs the same test, so a re-check that
    // writes nothing while this is nonzero is the render-death signature.
    if (provisional) {
        atomicAdd(&stats[3u], 1u);
    }
    // HiZ occlusion: the occlusion re-check dispatch only (`hiz_mips != 0`,
    // the primary camera after this frame's `hiz_build`).
    if (params.hiz_mips != 0u) {
        if (hiz_occluded(box_min, box_max)) {
            arena[cmd] = DrawIndexedIndirectArgs(0u, 0u, 0u, 0, 0u);
            atomicAdd(&stats[2u], 1u);
            return;
        }
    } else if (params.recheck != 0u) {
        arena[cmd] = command;
        return;
    }
    arena[cmd] = command;
    atomicAdd(&stats[1u], 1u);
}
