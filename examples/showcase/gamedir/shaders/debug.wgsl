#@vertex none
struct SkyUniform {
    inv_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    sun_dir: vec4<f32>,
    camera_pos: vec4<f32>,
    params: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> sky: SkyUniform;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    // Camera-relative convention: `sky.view_proj` is the rotation-only
    // (`mesh_clip_from_world`) matrix, so world positions must be made
    // camera-relative before the multiply.
    out.pos = sky.view_proj * vec4<f32>(in.position - sky.camera_pos.xyz, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}

/// Occluded (behind scene depth): dim + keep alpha for premul blend.
@fragment
fn fs_occluded(in: VsOut) -> @location(0) vec4<f32> {
    let c = in.color * 0.28;
    return vec4<f32>(c.rgb, in.color.a * 0.45);
}
