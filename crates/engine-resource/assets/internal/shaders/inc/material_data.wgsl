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
    // Free-form per-material parameters for shaders with their own tuning
    // surface (glass, water, ...): every non-PBR `#@prop` of the shader,
    // in declaration order, packed sequentially — floats one slot each,
    // colors 4, vec3 3 (+1 pad), vec4 4 (see `MaterialStore`
    // `fill_draw_fields`, which mirrors the packing on the CPU). A shader
    // reads them positionally: the WGSL `#@prop` list order IS the layout.
    custom0: vec4<f32>,
    custom1: vec4<f32>,
    custom2: vec4<f32>,
    // Extra linear data maps (`_DataMap0..2`: normal, height, PBR), packed
    // page-local slots like the four indices above (see `texture_set.wgsl`).
    // `w` is spare. Appended after `custom2`; every earlier offset is
    // unchanged, but the row stride grew — shaders that inline this struct
    // must append the field too (see `gpu_scene/decal_project.wgsl`).
    data_maps: vec4<u32>,
};

@group(1) @binding(0) var<storage, read> materials: array<MaterialData>;
