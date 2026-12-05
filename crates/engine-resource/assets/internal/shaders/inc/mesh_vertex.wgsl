// Shared mesh vertex-stage transform core.
// `#include "internal://shaders/inc/mesh_vertex.wgsl"` (after
// `mesh_uniform_slot.wgsl`, which provides the group-0 bindings).
//
// Every mesh-family vertex shader is the same three steps — object→world for
// the position, the same matrix applied to the normal (no inverse-transpose:
// the engine feeds uniform-scale transforms; renormalize here), and the
// game's clip step. This include packages step one and two, and hands back
// `view_proj` / `camera_pos` so the shader performs its own clip
// (`mesh_clip_from_world` is a gamedir include, so the engine does not own
// it) — and can replace or post-process it: snap the clip position to a grid
// for a PS1-style affine jitter, offset the world position, and so on.
//
//     #include "internal://shaders/inc/mesh_uniform_slot.wgsl"
//     #include "internal://shaders/inc/mesh_vertex.wgsl"
//
//     @vertex fn vs_main(in: VsIn, @builtin(instance_index) slot: u32) -> VsOut {
//         let x = mesh_vertex_xform(in.position, in.normal, slot);
//         var out: VsOut;
//         out.pos = mesh_clip_from_world(x.view_proj, x.world_pos, x.camera_pos);
//         out.world_normal = x.world_normal;
//         ...
//     }

/// Everything a mesh vertex shader needs after the object→world step.
struct MeshVertexXform {
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
    view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
};

fn mesh_vertex_xform(position: vec3<f32>, normal: vec3<f32>, slot: u32) -> MeshVertexXform {
    let mu = mesh_mu_slot(slot);
    let world_pos = (mu.model * vec4<f32>(position, 1.0)).xyz;
    let world_normal = normalize((mu.model * vec4<f32>(normal, 0.0)).xyz);
    return MeshVertexXform(world_pos, world_normal, mu.view_proj, mu.camera_pos);
}
