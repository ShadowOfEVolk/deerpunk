// Texture page bound for each mesh bin (group 1): material rows plus a
// binding array of individual `texture_2d`s (bindless-style). Every
// slot is its own texture of any size; mixed formats coexist (sRGB colour,
// linear data, block-compressed — the hardware decodes sRGB per view).
//
// A texture slot (`MaterialData.albedo_idx` / `normal_idx` / `orm_idx` /
// `emissive_idx`) packs the page-local index and the filter flag:
// `index = slot >> 16`. Bit 15 is the filter flag: a material whose shader
// declares `filter=linear` samples with `u_sampler_linear` (trilinear,
// anisotropic) instead of the nearest `u_sampler`. Slots 0/1 are the white
// sRGB defaults (albedo, emissive), slots 0x20000/0x30000 the 1×1 linear
// defaults (flat normal, white ORM) — the sampler reads whichever texture
// the slot names.
//
// The slot index is per-draw data, so the binding array is indexed
// non-uniformly. `textureSample` needs a uniform texture operand: sample
// with the helpers below (explicit LOD or derivatives).
//
// Files including this need `enable wgpu_binding_array;` before their first
// declaration.

// Replaced with the device page size when compiling the GPU shader.
const TEXTURE_PAGE_SIZE: u32 = 40u;
@group(1) @binding(1) var u_textures: binding_array<texture_2d<f32>, TEXTURE_PAGE_SIZE>;
@group(1) @binding(2) var u_sampler: sampler;
@group(1) @binding(3) var u_sampler_linear: sampler;

const TEX_FILTER_LINEAR: u32 = 0x8000u;

fn tex_index(slot: u32) -> u32 {
    return slot >> 16u;
}

/// Whether a slot samples with the filtered sampler.
fn tex_filtered(slot: u32) -> bool {
    return (slot & TEX_FILTER_LINEAR) != 0u;
}

/// Same result as `textureSample` on a uniform index (implicit mip selection).
fn sample_albedo(slot: u32, uv: vec2<f32>) -> vec4<f32> {
    if (tex_filtered(slot)) {
        return sample_albedo_with(u_sampler_linear, slot, uv);
    }
    return sample_albedo_with(u_sampler, slot, uv);
}

fn sample_albedo_with(s: sampler, slot: u32, uv: vec2<f32>) -> vec4<f32> {
    return textureSampleGrad(
        u_textures[tex_index(slot)], s, uv, dpdx(uv), dpdy(uv));
}

fn sample_albedo_lod(slot: u32, uv: vec2<f32>, lod: f32) -> vec4<f32> {
    if (tex_filtered(slot)) {
        return sample_albedo_lod_with(u_sampler_linear, slot, uv, lod);
    }
    return sample_albedo_lod_with(u_sampler, slot, uv, lod);
}

fn sample_albedo_lod_with(s: sampler, slot: u32, uv: vec2<f32>, lod: f32) -> vec4<f32> {
    return textureSampleLevel(u_textures[tex_index(slot)], s, uv, lod);
}

fn sample_albedo_grad(slot: u32, uv: vec2<f32>, ddx: vec2<f32>, ddy: vec2<f32>) -> vec4<f32> {
    if (tex_filtered(slot)) {
        return sample_albedo_grad_with(u_sampler_linear, slot, uv, ddx, ddy);
    }
    return sample_albedo_grad_with(u_sampler, slot, uv, ddx, ddy);
}

fn sample_albedo_grad_with(
    s: sampler, slot: u32, uv: vec2<f32>, ddx: vec2<f32>, ddy: vec2<f32>) -> vec4<f32> {
    return textureSampleGrad(
        u_textures[tex_index(slot)], s, uv, ddx, ddy);
}

fn sample_normal(slot: u32, uv: vec2<f32>) -> vec4<f32> {
    if (tex_filtered(slot)) {
        return sample_normal_with(u_sampler_linear, slot, uv);
    }
    return sample_normal_with(u_sampler, slot, uv);
}

fn sample_normal_with(s: sampler, slot: u32, uv: vec2<f32>) -> vec4<f32> {
    return textureSampleGrad(
        u_textures[tex_index(slot)], s, uv, dpdx(uv), dpdy(uv));
}

fn sample_orm(slot: u32, uv: vec2<f32>) -> vec4<f32> {
    if (tex_filtered(slot)) {
        return sample_orm_with(u_sampler_linear, slot, uv);
    }
    return sample_orm_with(u_sampler, slot, uv);
}

fn sample_orm_with(s: sampler, slot: u32, uv: vec2<f32>) -> vec4<f32> {
    return textureSampleGrad(
        u_textures[tex_index(slot)], s, uv, dpdx(uv), dpdy(uv));
}

fn sample_emissive(slot: u32, uv: vec2<f32>) -> vec4<f32> {
    if (tex_filtered(slot)) {
        return sample_emissive_with(u_sampler_linear, slot, uv);
    }
    return sample_emissive_with(u_sampler, slot, uv);
}

fn sample_emissive_with(s: sampler, slot: u32, uv: vec2<f32>) -> vec4<f32> {
    return textureSampleGrad(
        u_textures[tex_index(slot)], s, uv, dpdx(uv), dpdy(uv));
}

/// Base-level size in texels of a slot's albedo texture.
fn albedo_size(slot: u32) -> vec2<u32> {
    return textureDimensions(u_textures[tex_index(slot)], 0u);
}
