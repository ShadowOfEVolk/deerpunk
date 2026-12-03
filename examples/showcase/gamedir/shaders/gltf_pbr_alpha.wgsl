// glTF PBR with alpha cut-out / blending — the MASK and BLEND variant of
// `mesh.wgsl` for the showcase loader (`deerpunk-engine-gltf`). Bindings,
// vertex layout and lighting are identical to `mesh.wgsl`; differences:
// - pass=mesh_transparent: straight alpha blend, no depth write, no back-face
//   culling (this pass also carries double-sided OPAQUE materials).
// - `ALPHA_MASK` define: discard below the fixed 0.5 cutoff (glTF
//   alphaCutoff values other than 0.5 are reported as dropped by the loader).
// - `_Emission` prop: glTF emissive factors land in the material row.
// `mesh_clip_from_world` is inlined from ohmyblock's `inc/mesh_clip.wgsl` —
// this gamedir has no local `inc/` copy.
// Texture arrays (binding_array) need the wgpu enable extension.
enable wgpu_binding_array;

struct PointLight {
    position: vec3<f32>,
    range: f32,
    color: vec3<f32>,
    intensity: f32,
};

struct LightsUniform {
    // Must match Rust #[repr(C)] header — no vec3 (align 16 inserts gap).
    count: u32,
    _p0: u32,
    zenith: vec4<f32>,
    // Scene-level lighting (moved out of per-material SSBO).
    sun_dir: vec4<f32>,   // xyz = direction, w = intensity (0 = sun off)
    ambient: vec4<f32>,   // rgb horizon haze, w = sun glow
    lights: array<PointLight, 32>,
};

#@shader pass=mesh_transparent queue=1000 filter=linear
#@vertex position float3, normal float3, uv float2

#@prop _BaseColor color [1,1,1,1]
#include "internal://shaders/inc/mesh_uniform_slot.wgsl"

#@prop _Metallic float 0.0
#@prop _Emission color [0,0,0,0]
#include "internal://shaders/inc/material_data.wgsl"

#@prop _BaseMap texture2d white
#@prop _NormalMap texture2d white
#@prop _ORMMap texture2d white
#@prop _Roughness float 0.5
#include "internal://shaders/inc/texture_set.wgsl"

@group(2) @binding(0) var<uniform> lights_u: LightsUniform;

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

// Stable clip-space for large worlds: `view_proj` uses rotation-only view at
// origin; subtract camera world position before multiply.
fn mesh_clip_from_world(view_proj: mat4x4<f32>, world_pos: vec3<f32>, camera_pos: vec3<f32>) -> vec4<f32> {
    return view_proj * vec4(world_pos - camera_pos, 1.0);
}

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

const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;
// glTF alphaCutoff: the loader logs other values as dropped.
const ALPHA_CUTOFF: f32 = 0.5;

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    return n_dot_v / (n_dot_v * (1.0 - k) + k);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn half_lambert(n_dot_l: f32) -> f32 {
    let w = n_dot_l * 0.5 + 0.5;
    return w * w * 0.92 + 0.08;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let mu = mesh_mu_slot(in.draw_slot);
    let mat = materials[mu.material_data.x];

    // Albedo (texture set: one sample, reused for alpha below)
    let albedo_tex = sample_albedo(mat.albedo_idx, in.uv);
    let albedo = mat.color.rgb * albedo_tex.rgb;

    // Normal mapping via screen-space derivatives
    let n = normalize(in.world_normal);
    let dp1 = dpdx(in.world_pos);
    let dp2 = dpdy(in.world_pos);
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    let t = normalize(dp1 * duv2.y - dp2 * duv1.y);
    let b = -normalize(dp1 * duv2.x - dp2 * duv1.x);
    let tbn = mat3x3<f32>(t, b, n);

    let normal_map = sample_normal(mat.normal_idx, in.uv).rgb * 2.0 - 1.0;
    let normal = normalize(tbn * normal_map);

    // ORM: R=AO, G=Roughness, B=Metallic
    let orm = sample_orm(mat.orm_idx, in.uv);
    let ao = orm.r;
    let roughness = clamp(orm.g, 0.04, 1.0);
    let metallic = clamp(orm.b, 0.0, 1.0);

    // Fallback from uniform params if ORM not provided (white texture = 1,1,1)
    let metallic_final = mix(mat.params.x, metallic, step(0.01, abs(orm.r + orm.g + orm.b - 3.0)));
    let roughness_final = mix(mat.params.y, roughness, step(0.01, abs(orm.r + orm.g + orm.b - 3.0)));

    let v = normalize(mu.camera_pos - in.world_pos);
    let n_dot_v = max(dot(normal, v), 0.0);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic_final);
    let ambient = lights_u.ambient.rgb * albedo * ao * 1.15 + albedo * 0.04;

    // Directional sun (fill)
    var Lo = vec3<f32>(0.0);
    {
        let l = normalize(lights_u.sun_dir.xyz);
        let h = normalize(v + l);
        let ndl = dot(normal, l);
        let n_dot_l = max(ndl, 0.0);
        let n_dot_h = max(dot(normal, h), 0.0);
        let v_dot_h = max(dot(v, h), 0.0);
        let ndf = distribution_ggx(n_dot_h, roughness_final);
        let g = geometry_smith(n_dot_v, n_dot_l, roughness_final);
        let f = fresnel_schlick(v_dot_h, f0);
        let specular = (ndf * g * f) / max(4.0 * n_dot_v * n_dot_l, 0.001);
        let kD = (1.0 - f) * (1.0 - metallic_final);
        let diffuse = kD * albedo * INV_PI;
        let light = vec3<f32>(lights_u.sun_dir.w);
        Lo += diffuse * light * half_lambert(ndl) + specular * light * n_dot_l * 0.42;
    }

    // Forward point lights
    let n_lights = min(lights_u.count, 32u);
    for (var i = 0u; i < n_lights; i++) {
        let pl = lights_u.lights[i];
        let to_light = pl.position - in.world_pos;
        let dist = length(to_light);
        if (dist >= pl.range || dist < 0.001) {
            continue;
        }
        let l = to_light / dist;
        // Soft windowed falloff (Unreal-style): smooth to black at range.
        let x = dist / pl.range;
        let window = max(1.0 - x * x * x * x, 0.0);
        let atten = window * window;
        let h = normalize(v + l);
        let ndl = dot(normal, l);
        let n_dot_l = max(ndl, 0.0);
        let n_dot_h = max(dot(normal, h), 0.0);
        let v_dot_h = max(dot(v, h), 0.0);
        let ndf = distribution_ggx(n_dot_h, roughness_final);
        let g = geometry_smith(n_dot_v, n_dot_l, roughness_final);
        let f = fresnel_schlick(v_dot_h, f0);
        let specular = (ndf * g * f) / max(4.0 * n_dot_v * n_dot_l, 0.001);
        let kD = (1.0 - f) * (1.0 - metallic_final);
        let diffuse = kD * albedo * INV_PI;
        // Extra 0.35 scale — many overlapping bulb entities otherwise blow out HDR.
        let light = pl.color * (pl.intensity * 0.35) * atten;
        Lo += diffuse * light * half_lambert(ndl) + specular * light * n_dot_l * 0.42;
    }

    let emission = mat.emission.rgb;
    // Linear HDR — tonemap/gamma only in the HDR tonemap pass.
    let color = ambient + Lo + emission;

    let a = mat.color.a * albedo_tex.a;
#ifdef ALPHA_MASK
    if (a < ALPHA_CUTOFF) {
        discard;
    }
#endif
    return vec4(color, a);
}
