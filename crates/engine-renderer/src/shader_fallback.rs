//! Built-in WGSL used when a gamelib shader fails preprocess / naga reflect.

/// Magenta error material — matches mesh pipeline bind groups (texture set) + extended vertex (voxel-style).
pub const ERROR_MESH_WGSL: &str = r#"
// Texture arrays (binding_array) need the wgpu enable extension.
enable wgpu_binding_array;

#include "internal://shaders/inc/mesh_uniform_slot.wgsl"
#include "internal://shaders/inc/material_data.wgsl"
#include "internal://shaders/inc/texture_set.wgsl"

struct PointLight {
    position: vec3<f32>,
    range: f32,
    color: vec3<f32>,
    intensity: f32,
};

struct SpotLight {
    position: vec3<f32>,
    range: f32,
    color: vec3<f32>,
    intensity: f32,
    direction: vec3<f32>,
    cos_outer: f32,
    cos_inner: f32,
    kind: u32,
    cookie: u32,
    _pad: f32,
};

struct LightsUniform {
    count: u32,
    scene_time_bits: u32,
    _pad: vec2<u32>,
    zenith: vec4<f32>,
    sun_dir: vec4<f32>,
    ambient: vec4<f32>,
    lights: array<PointLight, 32>,
    spot_header: vec4<u32>,
    spots: array<SpotLight, 32>,
};

#@shader pass=mesh_opaque queue=1000
#@vertex position float3, normal float3, uv float2, atlas_rect float4, ext_float2_0 float2, ext_float4_0 float4

@group(2) @binding(0) var<uniform> lights_u: LightsUniform;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) atlas_rect: vec4<f32>,
    @location(4) lm_uv: vec2<f32>,
    @location(5) lm_styles: vec4<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) @interpolate(flat) draw_slot: u32,
};

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) draw_slot: u32) -> VsOut {
    let mu = mesh_mu_slot(draw_slot);
    let world_pos = mu.model * vec4(in.position, 1.0);
    var out: VsOut;
    out.pos = mu.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    out.draw_slot = draw_slot;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let _mu = mesh_mu_slot(in.draw_slot);
    // Classic engine "missing shader" magenta (linear HDR).
    let err = vec3<f32>(0.92, 0.08, 0.78);
    let stripe = step(0.5, fract(in.world_pos.x * 0.35 + in.world_pos.y * 0.35));
    let col = mix(err * 0.55, err, stripe);
    return vec4(col, 1.0);
}
"#;
