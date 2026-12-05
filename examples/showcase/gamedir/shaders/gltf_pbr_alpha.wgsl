// glTF PBR with alpha blending — the BLEND variant of `mesh.wgsl` for the
// showcase loader (`deerpunk-engine-gltf`; MASK cut-outs render on the
// opaque pass through `gltf_pbr_cutout.wgsl`). Bindings and vertex layout
// are identical to `mesh.wgsl`; both shade through `inc/pbr_lighting.wgsl`.
// Differences:
// - pass=mesh_transparent: straight alpha blend, no depth write, no back-face
//   culling, sorted back-to-front.
// - `_Emission` prop: glTF emissive factors land in the material row.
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

#@shader pass=mesh_transparent queue=1000 filter=linear
#@vertex position float3, normal float3, uv float2

#@prop _BaseColor color [1,1,1,1]
#include "internal://shaders/inc/mesh_uniform_slot.wgsl"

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

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) draw_slot: u32) -> VsOut {
    let mu = mesh_mu_slot(draw_slot);
    let world_pos = mu.model * vec4(in.position, 1.0);
    var out: VsOut;
    out.pos = mesh_clip_from_world(mu.view_proj, world_pos.xyz, mu.camera_pos);
    out.view_depth = out.pos.w;
    out.uv = in.uv;
    out.world_normal = normalize((mu.model * vec4(in.normal, 0.0)).xyz);
    out.world_pos = world_pos.xyz;
    out.draw_slot = draw_slot;
    return out;
}

// glTF alphaCutoff: cut-outs are the cutout shader's business; BLEND blends
// every texel.
const ALPHA_CUTOFF: f32 = 0.5;

#ifdef DEERPUNK_GBUFFER
// Geometry-prepass variant (r_gbuffer 1). The prepass draws the opaque
// stream only, so this transparent shader's variant is compiled but never
// drawn today; the path exists so extending the pass to the transparent
// stream (phase 2) needs no shader change.
#include "internal://shaders/inc/gbuffer.wgsl"
#endif

@fragment
#ifdef DEERPUNK_GBUFFER
fn fs_main(in: VsOut) -> GbufferOut {
    let mat = materials[mesh_uniform_slots[in.draw_slot].material_data.x];
    let albedo_tex = sample_albedo(mat.albedo_idx, in.uv);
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
#ifdef DEERPUNK_SHADOW_CASTER
    // Shadow-caster variant (r_shadows 1): only the alpha decision survives.
    // BLEND texels above the cutoff cast solid, below cast none. The caster
    // pipelines keep this fragment stage only because the variant always
    // contains the discard.
    if (mat.color.a * albedo_tex.a < ALPHA_CUTOFF) {
        discard;
    }
    return vec4<f32>(0.0);
#else
    let a = mat.color.a * albedo_tex.a;
    let color = shade_surface(
        mat, albedo_tex, in.uv, in.world_normal, in.world_pos, mesh_view.camera_pos, in.pos,
        in.view_depth,
    );
    return vec4(color, a);
#endif
}
#endif
