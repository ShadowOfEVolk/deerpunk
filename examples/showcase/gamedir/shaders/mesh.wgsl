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

// `DOUBLE_SIDED` (glTF `doubleSided` OPAQUE materials): the cull=none
// variant — both faces rasterize on the opaque pass.
#ifdef DOUBLE_SIDED
#@shader pass=mesh_opaque queue=1000 filter=linear cull=none
#else
#@shader pass=mesh_opaque queue=1000 filter=linear
#endif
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

#ifdef DEERPUNK_GBUFFER
// Geometry-prepass variant (r_gbuffer 1): world normal with the normal map
// applied, linear base colour, roughness/metallic — no lighting. The alpha
// is cut-out semantics only; this pass draws the opaque stream.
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
    let color = shade_surface(
        mat, albedo_tex, in.uv, in.world_normal, in.world_pos, mesh_view.camera_pos, in.pos,
        in.view_depth,
    );
    return vec4(color, mat.color.a * albedo_tex.a);
}
#endif
