// Material rows of the texture set (group 1, binding 0). One row per material;
// a draw selects its row with `mesh_uniform_slots[slot].material_data.x`.
//
// Texture indices are packed slots — see `texture_set.wgsl`.

struct MaterialData {
    color: vec4<f32>,
    params: vec4<f32>,
    albedo_idx: u32,
    normal_idx: u32,
    orm_idx: u32,
    emissive_idx: u32,
    emission: vec4<f32>,
    sun_dir: vec4<f32>,
    ambient: vec4<f32>,
};

@group(1) @binding(0) var<storage, read> materials: array<MaterialData>;
