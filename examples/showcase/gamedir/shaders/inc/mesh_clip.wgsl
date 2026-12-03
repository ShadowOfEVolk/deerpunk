// Stable clip-space for large worlds: `view_proj` uses rotation-only view at origin;
// subtract camera world position before multiply (see engine `build_snapshots`).

fn mesh_clip_from_world(view_proj: mat4x4<f32>, world_pos: vec3<f32>, camera_pos: vec3<f32>) -> vec4<f32> {
    return view_proj * vec4(world_pos - camera_pos, 1.0);
}
