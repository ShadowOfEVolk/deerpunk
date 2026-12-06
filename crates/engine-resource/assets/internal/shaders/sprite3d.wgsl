// World-space billboard sprite for the `Sprite3D` component: unlit textured
// quad, cylindrical Z-up billboard reoriented in the vertex stage (same math
// as the particle pass). Geometry comes from the builtin `quad` mesh
// (±0.5 in XY); the entity transform supplies position and size (scale).
// Blend: standard alpha, transparent mesh pass.
//
// Material properties:
//   _BaseMap  — texture URI (e.g. `sprite://cursor.spr`, albedo pool, sRGB)
//   _BaseColor — linear RGBA tint

enable wgpu_binding_array;

#@shader pass=mesh_transparent blend=alpha
#@vertex position float3, normal float3, uv float2

#@prop _BaseColor color [1,1,1,1]
#include "internal://shaders/inc/mesh_uniform_slot.wgsl"

#@prop _BaseMap texture2d white
#include "internal://shaders/inc/material_data.wgsl"
#include "internal://shaders/inc/texture_set.wgsl"

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) draw_slot: u32,
};

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) draw_slot: u32) -> VsOut {
    let mu = mesh_uniform_slots[draw_slot];
    // Entity center (model matrix translation; the quad corners are laid out
    // around it in a camera basis).
    let center = (mu.model * vec4<f32>(vec3<f32>(0.0), 1.0)).xyz;
    let to_cam = mesh_view.camera_pos - center;
    let d2 = dot(to_cam, to_cam);
    let fwd = select(
        vec3<f32>(0.0, 1.0, 0.0),
        to_cam * inverseSqrt(max(d2, 1e-8)),
        d2 > 1e-8,
    );
    // Cylindrical Z-up billboard: right from the world up axis, up from fwd.
    var right = cross(vec3<f32>(0.0, 0.0, 1.0), fwd);
    if (dot(right, right) < 1e-6) {
        // Camera straight above/below — any horizontal basis works.
        right = vec3<f32>(1.0, 0.0, 0.0);
    }
    right = normalize(right);
    let up = cross(fwd, right);
    // Sprite size = entity scale (length of the model basis X).
    let scale = length(vec3<f32>(mu.model[0].x, mu.model[0].y, mu.model[0].z));
    let world = center + right * in.position.x * scale + up * in.position.y * scale;

    var out: VsOut;
    // Camera-relative projection (engine convention, see `mesh_clip.wgsl`):
    // `view_proj` is rotation-only, subtract the camera world eye first.
    out.pos = mesh_view.view_proj * vec4<f32>(world - mesh_view.camera_pos, 1.0);
    out.uv = in.uv;
    out.draw_slot = draw_slot;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let mat = materials[mesh_uniform_slots[in.draw_slot].material_data.x];
    let tex = sample_albedo_with(u_sampler, mat.albedo_idx, in.uv);
    // Unlit: linear HDR into the tonemap, like the rest of the mesh pipeline.
    return vec4<f32>(mat.color.rgb * tex.rgb, mat.color.a * tex.a);
}
