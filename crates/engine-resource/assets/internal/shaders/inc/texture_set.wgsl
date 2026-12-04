// Texture set bound once per mesh pass (group 1): material rows plus one
// texture array per size class, per texture role.
//
// A texture slot (`MaterialData.albedo_idx` / `normal_idx` / `orm_idx` /
// `emissive_idx`) packs the size class and the array layer:
// `class = slot >> 16`, `layer = slot & 0x7FFF`.
// Bit 15 is the filter flag: a material whose shader declares `filter=linear`
// samples with `u_sampler_linear` (trilinear, anisotropic) instead of the
// nearest `u_sampler`. Slot 0 is the role default: white albedo, flat normal,
// white ORM, white emissive.
//
// The class index is per-draw data, so the binding arrays are indexed
// non-uniformly. `textureSample` needs a uniform texture operand: sample with
// the helpers below (explicit LOD or derivatives).
//
// Files including this need `enable wgpu_binding_array;` before their first
// declaration.

@group(1) @binding(1) var u_albedo: binding_array<texture_2d_array<f32>, 8>;
@group(1) @binding(2) var u_normal: binding_array<texture_2d_array<f32>, 8>;
@group(1) @binding(3) var u_orm: binding_array<texture_2d_array<f32>, 8>;
@group(1) @binding(4) var u_sampler: sampler;
@group(1) @binding(5) var u_sampler_linear: sampler;
@group(1) @binding(6) var u_emissive: binding_array<texture_2d_array<f32>, 8>;

const TEX_FILTER_LINEAR: u32 = 0x8000u;

fn tex_class(slot: u32) -> u32 {
    return slot >> 16u;
}

fn tex_layer(slot: u32) -> u32 {
    return slot & 0x7FFFu;
}

/// Whether a slot samples with the filtered sampler.
fn tex_filtered(slot: u32) -> bool {
    return (slot & TEX_FILTER_LINEAR) != 0u;
}

/// Same result as `textureSample` on a `texture_2d` (implicit mip selection).
fn sample_albedo(slot: u32, uv: vec2<f32>) -> vec4<f32> {
    if (tex_filtered(slot)) {
        return sample_albedo_with(u_sampler_linear, slot, uv);
    }
    return sample_albedo_with(u_sampler, slot, uv);
}

fn sample_albedo_with(s: sampler, slot: u32, uv: vec2<f32>) -> vec4<f32> {
    return textureSampleGrad(
        u_albedo[tex_class(slot)], s, uv, tex_layer(slot), dpdx(uv), dpdy(uv));
}

fn sample_albedo_lod(slot: u32, uv: vec2<f32>, lod: f32) -> vec4<f32> {
    if (tex_filtered(slot)) {
        return sample_albedo_lod_with(u_sampler_linear, slot, uv, lod);
    }
    return sample_albedo_lod_with(u_sampler, slot, uv, lod);
}

fn sample_albedo_lod_with(s: sampler, slot: u32, uv: vec2<f32>, lod: f32) -> vec4<f32> {
    return textureSampleLevel(u_albedo[tex_class(slot)], s, uv, tex_layer(slot), lod);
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
        u_albedo[tex_class(slot)], s, uv, tex_layer(slot), ddx, ddy);
}

fn sample_normal(slot: u32, uv: vec2<f32>) -> vec4<f32> {
    if (tex_filtered(slot)) {
        return sample_normal_with(u_sampler_linear, slot, uv);
    }
    return sample_normal_with(u_sampler, slot, uv);
}

fn sample_normal_with(s: sampler, slot: u32, uv: vec2<f32>) -> vec4<f32> {
    return textureSampleGrad(
        u_normal[tex_class(slot)], s, uv, tex_layer(slot), dpdx(uv), dpdy(uv));
}

fn sample_orm(slot: u32, uv: vec2<f32>) -> vec4<f32> {
    if (tex_filtered(slot)) {
        return sample_orm_with(u_sampler_linear, slot, uv);
    }
    return sample_orm_with(u_sampler, slot, uv);
}

fn sample_orm_with(s: sampler, slot: u32, uv: vec2<f32>) -> vec4<f32> {
    return textureSampleGrad(
        u_orm[tex_class(slot)], s, uv, tex_layer(slot), dpdx(uv), dpdy(uv));
}

fn sample_emissive(slot: u32, uv: vec2<f32>) -> vec4<f32> {
    if (tex_filtered(slot)) {
        return sample_emissive_with(u_sampler_linear, slot, uv);
    }
    return sample_emissive_with(u_sampler, slot, uv);
}

fn sample_emissive_with(s: sampler, slot: u32, uv: vec2<f32>) -> vec4<f32> {
    return textureSampleGrad(
        u_emissive[tex_class(slot)], s, uv, tex_layer(slot), dpdx(uv), dpdy(uv));
}

/// Base-level size in texels of a slot's albedo texture.
fn albedo_size(slot: u32) -> vec2<u32> {
    return textureDimensions(u_albedo[tex_class(slot)], 0u);
}
