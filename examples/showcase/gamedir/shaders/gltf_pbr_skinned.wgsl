// glTF PBR with vertex skinning — the skinned variant of `mesh.wgsl` for the
// showcase loader (`deerpunk-engine-gltf`). Chosen for every primitive that
// carries `JOINTS_0` / `WEIGHTS_0` (`GltfLoadOptions::skinned_shader`);
// bindings, fragment logic and lighting are identical to `mesh.wgsl` —
// both shade through `inc/pbr_lighting.wgsl`. Differences:
// - `skinned` on the `#@shader` line and the 64-byte `legacy_skinned`
//   `#@vertex` layout: the pipeline comes from the skinned family, whose
//   group 0 also binds the bone palette (binding 1).
// - The vertex stage blends the four joint palettes per vertex and applies
//   them before the node's world transform. Palettes are model-space skinning
//   matrices (column-major), so an identity palette — what the loader writes
//   until an animation runtime exists — renders the bind pose untouched.
// - `ALPHA_CUTOFF` define (loader sets it for `alphaMode: MASK` materials):
//   opaque-pass cut-outs at the fixed 0.5 cutoff, like
//   `gltf_pbr_cutout.wgsl`.
// - `DOUBLE_SIDED` define: the `cull=none` variant (glTF `doubleSided`).
// There is no skinned transparent variant: BLEND materials on skinned
// primitives render through this opaque-pass shader (the loader logs that).
// Texture arrays (binding_array) need the wgpu enable extension.
enable wgpu_binding_array;

struct PointLight {
    position: vec3<f32>,
    range: f32,
    color: vec3<f32>,
    intensity: f32,
};

struct LightsUniform {
    // Must match Rust #[repr(C)] header — no vec3 (align 16 inserts gap).
    count: u32,
    _p0: u32,
    zenith: vec4<f32>,
    // Scene-level lighting (moved out of per-material SSBO).
    sun_dir: vec4<f32>,   // xyz = direction, w = intensity (0 = sun off)
    ambient: vec4<f32>,   // rgb horizon haze, w = sun glow
    lights: array<PointLight, 32>,
};

// `DOUBLE_SIDED` (glTF `doubleSided`): the cull=none variant — both faces
// rasterize on the opaque pass.
#ifdef DOUBLE_SIDED
#@shader pass=mesh_opaque queue=1000 filter=linear skinned cull=none
#else
#@shader pass=mesh_opaque queue=1000 filter=linear skinned
#endif
#@vertex position float3, normal float3, uv float2, joints uint4, weights float4

#@prop _BaseColor color [1,1,1,1]
#include "internal://shaders/inc/mesh_uniform_slot.wgsl"
// Bone palette of the draw's skin: one column-major mat4 per joint, row =
// skin joint-list order (`JOINTS_0` values index it). 128 joints is the
// renderer palette limit (`MAX_GPU_BONES` in `bone_gpu.rs`).
@group(0) @binding(1) var<uniform> bones: array<mat4x4<f32>, 128>;

#@prop _Metallic float 0.0
#@prop _Emission color [0,0,0,0]
#include "internal://shaders/inc/material_data.wgsl"

#@prop _BaseMap texture2d white
#@prop _NormalMap texture2d normal
#@prop _ORMMap texture2d white
#@prop _EmissionMap texture2d white
#@prop _Roughness float 0.5
#include "internal://shaders/inc/texture_set.wgsl"

@group(2) @binding(0) var<uniform> lights_u: LightsUniform;

#include "inc/pbr_lighting.wgsl"

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) @interpolate(flat) draw_slot: u32,
    /// Positive view depth: the clip `w` (`pos.w` here — the fragment's
    /// `@builtin(position).w` would be the reciprocal). The cluster lookup
    /// needs it (`cluster_of` in `pbr_lighting.wgsl`).
    @location(4) view_depth: f32,
};

#include "internal://shaders/inc/mesh_clip.wgsl"

/// Weighted blend of the four joint palettes. The loader packs weights
/// normalized to sum 1, so bind pose (identity palettes) leaves vertices
/// untouched.
fn skin_matrix(j: vec4<u32>, w: vec4<f32>) -> mat4x4<f32> {
    return bones[j.x] * w.x + bones[j.y] * w.y + bones[j.z] * w.z + bones[j.w] * w.w;
}

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) draw_slot: u32) -> VsOut {
    let skin = skin_matrix(in.joints, in.weights);
    let skinned_pos = (skin * vec4<f32>(in.position, 1.0)).xyz;
    let skinned_normal = (skin * vec4<f32>(in.normal, 0.0)).xyz;
    let mu = mesh_mu_slot(draw_slot);
    let world_pos = mu.model * vec4<f32>(skinned_pos, 1.0);
    var out: VsOut;
    out.pos = mesh_clip_from_world(mu.view_proj, world_pos.xyz, mu.camera_pos);
    out.view_depth = out.pos.w;
    out.uv = in.uv;
    out.world_normal = normalize((mu.model * vec4<f32>(skinned_normal, 0.0)).xyz);
    out.world_pos = world_pos.xyz;
    out.draw_slot = draw_slot;
    return out;
}

// glTF alphaCutoff: the loader logs other values as dropped.
const ALPHA_CUTOFF_VALUE: f32 = 0.5;

#ifdef DEERPUNK_GBUFFER
// Geometry-prepass variant (r_gbuffer 1): world normal with the normal map
// applied, linear base colour, roughness/metallic — no lighting. The alpha
// is cut-out semantics only; this pass draws the opaque stream.
#include "internal://shaders/inc/gbuffer.wgsl"
#endif

@fragment
#ifdef DEERPUNK_SHADOW_CASTER
// Shadow-caster variant (r_shadows 1): only the alpha decision survives.
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
#ifdef ALPHA_CUTOFF
    let mat = materials[mesh_uniform_slots[in.draw_slot].material_data.x];
    let albedo_tex = sample_albedo(mat.albedo_idx, in.uv);
    if (mat.color.a * albedo_tex.a < ALPHA_CUTOFF_VALUE) {
        discard;
    }
#endif
    return vec4<f32>(0.0);
}
#else
#ifdef DEERPUNK_GBUFFER
fn fs_main(in: VsOut) -> GbufferOut {
    let mat = materials[mesh_uniform_slots[in.draw_slot].material_data.x];
    let albedo_tex = sample_albedo(mat.albedo_idx, in.uv);
#ifdef ALPHA_CUTOFF
    if (mat.color.a * albedo_tex.a < ALPHA_CUTOFF_VALUE) {
        discard;
    }
#endif
    let orm = sample_orm(mat.orm_idx, in.uv);
    let params = surface_params(mat, orm);
    return gbuffer_out(
        // The viewer-flipped shading normal, same orientation the lit path
        // shades with (`gbuffer_surface_normal` in `inc/pbr_lighting.wgsl`).
        gbuffer_surface_normal(mat, in.uv, in.world_normal, in.world_pos, mesh_view.camera_pos),
        params.x,
        surface_albedo(mat, albedo_tex).rgb,
        params.y,
    );
}
#else
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let mat = materials[mesh_uniform_slots[in.draw_slot].material_data.x];
    let albedo_tex = sample_albedo(mat.albedo_idx, in.uv);
#ifdef ALPHA_CUTOFF
    if (mat.color.a * albedo_tex.a < ALPHA_CUTOFF_VALUE) {
        discard;
    }
#endif
    let color = shade_surface(
        mat, albedo_tex, in.uv, in.world_normal, in.world_pos, mesh_view.camera_pos, in.pos,
        in.view_depth,
    );
    return vec4(color, mat.color.a * albedo_tex.a);
}
#endif
#endif
