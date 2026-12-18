// Per-draw object data (storage) + one camera uniform for the whole pass.
// `#include "internal://shaders/inc/mesh_uniform_slot.wgsl"`
//
// `mesh_uniform_slots` is the engine's `scene_meta` buffer: one row per scene slot,
// 128 bytes. The fields after `material_data` are what the GPU cull reads; a
// vertex / fragment shader only needs `model` and `material_data`.

struct MeshObjectUniform {
    model: mat4x4<f32>,
    material_data: vec4<u32>,
    bounds_min: vec3<f32>,
    aux: u32,
    bounds_max: vec3<f32>,
    face_geo_start: u32,
    face_geo_count: u32,
    layer_mask: u32,
    flags: u32,
    /// Per-draw `DrawFx` override packed RGBA (bit 31 = present). `0` = no
    /// override; shaders that opt in multiply the decoded RGBA over output.
    draw_fx: u32,
};

struct MeshViewUniform {
    view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    _pad_cam: f32,
    /// Scene fog (gamelib `set_scene_fog` / `set_scene_fog_color`): clear
    /// band start, e-folding falloff (`< 1` = off) and linear RGB color.
    fog_start: f32,
    fog_falloff: f32,
    /// Quantized lighting (`r_light_bits`): 0 = off, else `2^bits - 1`
    /// intervals per unit of linear intensity (computed CPU-side).
    light_steps: f32,
    /// Quantization mode (`r_light_quantize_rgb`): 0 = brightness (Rec709
    /// luma), 1 = independent RGB channels.
    light_rgb: f32,
    fog_color: vec3<f32>,
    /// Minimum ambient/baked radiance floor (`r_ambient_min`, linear RGB):
    /// the lit path clamps its ambient/diffuse-baked term to at least this
    /// before AO. `0` = original behavior (no floor).
    ambient_min: f32,
};

/// Quantize a linear light color to `mesh_view.light_steps` discrete levels
/// per unit intensity. `light_steps == 0` (r_light_bits 0) returns the color
/// unchanged. Mode `light_rgb != 0` quantizes each channel independently;
/// otherwise only the Rec709 linear luma is quantized and the RGB ratios are
/// preserved by scaling with `quantized_luma / luma` (zero luma passes
/// through unchanged). No HDR clamping.
fn quantize_light(light: vec3<f32>) -> vec3<f32> {
    let steps = mesh_view.light_steps;
    if steps <= 0.0 {
        return light;
    }
    let q = vec3<f32>(round(light * steps)) / steps;
    if mesh_view.light_rgb != 0.0 {
        return q;
    }
    let luma = dot(light, vec3<f32>(0.2126, 0.7152, 0.0722));
    if luma <= 0.0 {
        return light;
    }
    return q * (round(luma * steps) / steps / luma);
}

/// Floor the ambient/baked diffuse term of a lit surface so it never drops
/// below `r_ambient_min` (linear RGB). Applied to the ambient/indirect
/// contribution *before* AO scales it; `0` returns `baked` unchanged. The
/// floor is per-channel: a channel below the minimum is raised to it.
fn ambient_floor(baked: vec3<f32>) -> vec3<f32> {
    let floor = mesh_view.ambient_min;
    if floor <= 0.0 {
        return baked;
    }
    return max(baked, vec3<f32>(floor));
}

// Same field names shaders already read (`mu.view_proj`, `mu.model`, `mu.camera_pos`).
struct MeshUniform {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    material_data: vec4<u32>,
    camera_pos: vec3<f32>,
    /// The slot's packed `draw_fx` word, bit-cast for the uniform's f32
    /// alignment (`mesh_draw_fx` decodes it).
    draw_fx: f32,
};

@group(0) @binding(0) var<storage, read> mesh_uniform_slots: array<MeshObjectUniform>;
@group(0) @binding(2) var<uniform> mesh_view: MeshViewUniform;

fn mesh_mu_slot(slot: u32) -> MeshUniform {
    let src = mesh_uniform_slots[slot];
    return MeshUniform(
        mesh_view.view_proj,
        src.model,
        src.material_data,
        mesh_view.camera_pos,
        bitcast<f32>(src.draw_fx),
    );
}

/// The slot's packed `DrawFx` word: bit 31 = present, bits 22..29 alpha,
/// 15..21 / 8..14 / 1..7 red / green / blue (7-bit each). `0` = absent.
fn mesh_draw_fx(mu: MeshUniform) -> u32 {
    return bitcast<u32>(mu.draw_fx);
}

/// RGB tint only (`1.0` when absent) — for G-buffer albedo paths, where the
/// fx must not touch the stream routing (an alpha-blended fx never draws in
/// this stream).
fn mesh_draw_fx_rgb(mu: MeshUniform) -> vec3<f32> {
    let fx = mesh_draw_fx(mu);
    if ((fx & 0x80000000u) == 0u) {
        return vec3<f32>(1.0);
    }
    return vec3<f32>(
        f32((fx >> 15u) & 0x7Fu) / 127.0,
        f32((fx >> 8u) & 0x7Fu) / 127.0,
        f32((fx >> 1u) & 0x7Fu) / 127.0,
    );
}

/// Multiply the lit output by the slot's `DrawFx` override, if present.
fn mesh_apply_draw_fx(mu: MeshUniform, color: vec3<f32>, alpha: f32) -> vec4<f32> {
    let fx = mesh_draw_fx(mu);
    if ((fx & 0x80000000u) == 0u) {
        return vec4<f32>(color, alpha);
    }
    let fa = f32((fx >> 22u) & 0xFFu) / 255.0;
    let fr = f32((fx >> 15u) & 0x7Fu) / 127.0;
    let fg = f32((fx >> 8u) & 0x7Fu) / 127.0;
    let fb = f32((fx >> 1u) & 0x7Fu) / 127.0;
    return vec4<f32>(color * vec3<f32>(fr, fg, fb), alpha * fa);
}
