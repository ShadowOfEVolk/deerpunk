// Screen-space projector decals (DBuffer write pass, `render/decals`).
//
// One instanced box per projector, drawn after the geometry prepass into the
// premultiplied linear RGBA8Unorm DBuffer (cleared to transparent each
// camera). The fragment shader reconstructs the world-space surface point
// from the camera depth, transforms it into the projector's unit-cube local
// space and rejects everything outside the box or off the receiver layers.
// Layout matches `DecalUniform` /
// `GpuDecalInstance` in `renderer/features/decals.rs`.
//
// Group 1 mirrors the mesh texture set (`internal://shaders/inc/
// material_data.wgsl` + `texture_set.wgsl`) and is bound from
// `FrameResources::texture_set`; the declarations are inlined (internal
// shaders are compiled as standalone modules, like the ao_* ones).

enable wgpu_binding_array;

struct DecalUniform {
    // Clip (x/y in -1..1, z in 0..1, non-reversed Z) -> world space.
    inv_view_proj: mat4x4<f32>,
    // Camera-relative mesh clip matrix (camera rotation at origin x
    // projection): clip = view_proj * (world - camera_pos).
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    // x/y = target size in texels, z/w = 1/size.
    viewport: vec4<f32>,
    // x = background depth (cleared depth buffer value).
    misc: vec4<f32>,
};

// One projector instance: `local_from_world` maps world space into the unit
// cube (already scaled by the projector size), so UV = local.yz + 0.5 spans
// the decal texture. `world_axis` is the projector's +X (out of the
// surface), normalized.
struct DecalInstance {
    world_from_local: mat4x4<f32>,
    local_from_world: mat4x4<f32>,
    world_axis: vec4<f32>,
    // x = opacity, y = angle fade (cosine range near grazing; 0 = off).
    params: vec4<f32>,
    material_row: u32,
    // Receiver layer bits, tested per pixel against the geometry prepass's
    // receiver target (R8Uint, cleared to zero).
    layer_mask: u32,
    // Matches the CPU instance stride.
    pad: array<u32, 6>,
};

@group(0) @binding(0) var<uniform> u: DecalUniform;
@group(0) @binding(1) var u_depth: texture_depth_2d;
// G-buffer world normals.
@group(0) @binding(2) var u_normal: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> u_instances: array<DecalInstance>;
// Per-pixel receiver layer bits of the geometry prepass (R8Uint).
@group(0) @binding(4) var u_receiver: texture_2d<u32>;

// Texture set (group 1), inlined from material_data.wgsl + texture_set.wgsl.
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
    custom0: vec4<f32>,
    custom1: vec4<f32>,
    custom2: vec4<f32>,
    // Appended to match `inc/material_data.wgsl` (row stride 160).
    data_maps: vec4<u32>,
};

@group(1) @binding(0) var<storage, read> materials: array<MaterialData>;
// Replaced with the device page size when compiling the GPU shader.
const TEXTURE_PAGE_SIZE: u32 = 40u;
@group(1) @binding(1) var u_textures: binding_array<texture_2d<f32>, TEXTURE_PAGE_SIZE>;
@group(1) @binding(2) var u_sampler: sampler;
@group(1) @binding(3) var u_sampler_linear: sampler;

fn tex_index(slot: u32) -> u32 {
    return slot >> 16u;
}

struct VSOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) instance: u32,
};

// Outward-wound box; drawing only exit faces covers cameras inside the box
// and avoids accumulating the same decal twice when viewed from outside.
fn cube_vertex(i: u32) -> vec3<f32> {
    let face = i / 6u;
    let corners = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);
    let corner = corners[i % 6u];
    let axis = face / 2u;
    let s = f32((face & 1u) * 2u) - 1.0;
    let winding = select(s, -s, axis == 1u);
    let u = (vec2<f32>(f32(corner & 1u), f32(corner >> 1u)) - vec2<f32>(0.5))
        * vec2<f32>(winding, 1.0);
    var p = vec3<f32>(u.x, u.y, s * 0.5);
    if (axis == 0u) {
        p = vec3<f32>(s * 0.5, u.x, u.y);
    } else if (axis == 1u) {
        p = vec3<f32>(u.x, s * 0.5, u.y);
    }
    return p;
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VSOut {
    let inst = u_instances[ii];
    let local = cube_vertex(vi);
    let world = (inst.world_from_local * vec4<f32>(local, 1.0)).xyz;
    var clip = u.view_proj * vec4<f32>(world - u.camera_pos.xyz, 1.0);
    // Preserve exit faces that would otherwise clip beyond the far plane.
    clip.z = min(clip.z, clip.w);
    var out: VSOut;
    out.pos = clip;
    out.instance = ii;
    return out;
}

// World position of the depth sample at `px` (texel coordinates).
fn world_at(px: vec2<i32>) -> vec3<f32> {
    let depth = textureLoad(u_depth, px, 0);
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let clip = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let p = u.inv_view_proj * clip;
    return p.xyz / p.w;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    let inst = u_instances[in.instance];
    let px = vec2<i32>(in.pos.xy);
    let depth = textureLoad(u_depth, px, 0);
    if (depth >= u.misc.x) {
        discard; // background: nothing projected there
    }
    let uv_screen = in.pos.xy * u.viewport.zw;
    let clip = vec4<f32>(uv_screen.x * 2.0 - 1.0, 1.0 - uv_screen.y * 2.0, depth, 1.0);
    let p = u.inv_view_proj * clip;
    let world = p.xyz / p.w;

    let local4 = inst.local_from_world * vec4<f32>(world, 1.0);
    if (any(abs(local4.xyz) > vec3<f32>(0.5))) {
        discard; // surface point outside the projector box
    }

    // Receiver test: the prepass's per-pixel layer bits against this
    // projector's receiver selection.
    let receiver_bits = textureLoad(u_receiver, px, 0).r;
    if ((receiver_bits & inst.layer_mask) == 0u) {
        discard;
    }

    var normal = textureLoad(u_normal, px, 0).xyz;
    if (dot(normal, normal) < 1.0e-6) {
        let last = vec2<i32>(textureDimensions(u_depth)) - 1;
        let dx = world_at(min(px + vec2<i32>(1, 0), last))
            - world_at(max(px - vec2<i32>(1, 0), vec2<i32>(0)));
        let dy = world_at(min(px + vec2<i32>(0, 1), last))
            - world_at(max(px - vec2<i32>(0, 1), vec2<i32>(0)));
        normal = cross(dy, dx);
        if (dot(normal, normal) < 1.0e-12) {
            discard;
        }
    }
    normal = normalize(normal);

    // Angle fade: full strength when the surface faces the projector's +X,
    // fading to nothing across `angle_fade` of cosine near grazing.
    let cosine = dot(normalize(inst.world_axis.xyz), normal);
    if (cosine <= 0.0) {
        discard;
    }
    let fade = clamp(cosine / max(inst.params.y, 1.0e-6), 0.0, 1.0);

    let uv = vec2<f32>(local4.y + 0.5, 0.5 - local4.z);
    let mat = materials[inst.material_row];
    // Explicit LOD avoids derivatives across reconstructed depth edges.
    var tex: vec4<f32>;
    if ((mat.albedo_idx & 0x8000u) != 0u) {
        tex = textureSampleLevel(u_textures[tex_index(mat.albedo_idx)], u_sampler_linear, uv, 0.0);
    } else {
        tex = textureSampleLevel(u_textures[tex_index(mat.albedo_idx)], u_sampler, uv, 0.0);
    }
    let tinted = tex * mat.color;
    let alpha = clamp(tinted.a * inst.params.x, 0.0, 1.0) * fade;
    return vec4<f32>(tinted.rgb * alpha, alpha);
}
