#@vertex none
#include "internal://shaders/inc/mesh_uniform_slot.wgsl"

// Group 1: terrain splat layers (4 albedo textures + splat map + sampler)
@group(1) @binding(0) var layer0: texture_2d<f32>;
@group(1) @binding(1) var layer1: texture_2d<f32>;
@group(1) @binding(2) var layer2: texture_2d<f32>;
@group(1) @binding(3) var layer3: texture_2d<f32>;
@group(1) @binding(4) var splat_map: texture_2d<f32>;
@group(1) @binding(5) var splat_sampler: sampler;

// Lighting (from terrain uniform or push constant — stored in material_data.yz for now)
const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) @interpolate(flat) draw_slot: u32,
};

#include "internal://shaders/inc/mesh_clip.wgsl"

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) draw_slot: u32) -> VsOut {
    let mu = mesh_mu_slot(draw_slot);
    let world_pos = mu.model * vec4(in.position, 1.0);
    var out: VsOut;
    out.pos = mesh_clip_from_world(mu.view_proj, world_pos.xyz, mu.camera_pos);
    out.uv = in.uv;
    out.world_normal = normalize((mu.model * vec4(in.normal, 0.0)).xyz);
    out.world_pos = world_pos.xyz;
    out.draw_slot = draw_slot;
    return out;
}

fn pick_layer(idx: u32, uv: vec2<f32>) -> vec4<f32> {
    switch idx {
        case 0u: { return textureSample(layer0, splat_sampler, uv); }
        case 1u: { return textureSample(layer1, splat_sampler, uv); }
        case 2u: { return textureSample(layer2, splat_sampler, uv); }
        default: { return textureSample(layer3, splat_sampler, uv); }
    }
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let mu = mesh_mu_slot(in.draw_slot);
    let splat = textureSample(splat_map, splat_sampler, in.uv);
    let idx_a = u32(splat.r * 255.0);
    let idx_b = u32(splat.g * 255.0);
    let blend = splat.b;

    let tex_a = pick_layer(idx_a, in.uv);
    let tex_b = pick_layer(idx_b, in.uv);
    let albedo = mix(tex_a.rgb, tex_b.rgb, blend);

    // Simple diffuse lighting
    let n = normalize(in.world_normal);
    let light_dir = normalize(vec3<f32>(0.3, 0.3, 1.0));
    let ndl = max(dot(n, light_dir), 0.0);

    let sun_color = vec3<f32>(1.0);
    let ambient = vec3<f32>(0.15, 0.15, 0.2);

    var color = ambient * albedo + sun_color * albedo * ndl;

    // Tonemap + gamma
    color = color / (color + vec3<f32>(1.0));
    color = pow(color, vec3<f32>(1.0 / 2.2));

    return vec4(color, tex_a.a * (1.0 - blend) + tex_b.a * blend);
}
