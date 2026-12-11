#@vertex none
// Engine built-in instanced particle shader (native particle pass).
// Drawn by `renderer/features/particles.rs`: one static corner quad
// (vertex-step) + one `GpuParticle` per instance (instance-step, 56-byte
// stride, see `engine-common/particle_gpu.rs`). Pipeline state is owned by
// the pass: additive blend, depth test on / write off, 4x4 Bayer alpha cut.
// The dither include is resolved by the renderer at module creation (the
// shader is compiled directly, not through the material registry).

struct ParticleView {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    // Scene sun/ambient (same values the mesh pass uploads into
    // `LightsUniform`): xyz = sun direction, w = intensity (0 = sun off);
    // ambient rgb = scene ambient (linear).
    sun_dir: vec4<f32>,
    ambient: vec4<f32>,
};

@group(0) @binding(0) var<uniform> pv: ParticleView;

@group(1) @binding(0) var u_tex: texture_2d<f32>;
@group(1) @binding(1) var u_sampler: sampler;

#include "internal://shaders/inc/dither.wgsl"

struct VsIn {
    // Static quad (vertex step).
    @location(0) corner: vec2<f32>,
    @location(1) quad_uv: vec2<f32>,
    // GpuParticle instance (instance step, stride 56).
    @location(2) center: vec3<f32>,
    @location(3) normal: vec3<f32>,
    @location(4) size: f32,
    @location(5) rot: f32,
    @location(6) uv_rect: vec4<f32>,
    @location(7) tint: vec4<f32>,
    // 1.0 = shade by scene sun/ambient; 0.0 = unlit (default).
    @location(8) lit: f32,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) uv_rect: vec4<f32>,
    @location(2) tint: vec4<f32>,
    // World-space quad normal: the captured surface normal (ground-aligned)
    // or the camera-facing billboard normal. Used only when `lit` is set.
    @location(3) normal: vec3<f32>,
    @location(4) lit: f32,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    // Spin the static corner in the quad plane, then scale by `size`.
    let c = cos(in.rot);
    let s = sin(in.rot);
    let corner = vec2<f32>(
        in.corner.x * c - in.corner.y * s,
        in.corner.x * s + in.corner.y * c,
    ) * in.size;
    var world: vec3<f32>;
    var normal: vec3<f32>;
    if dot(in.normal, in.normal) > 1e-6 {
        // Ground-aligned: lie the quad in the surface plane (its normal is the
        // captured hit normal) instead of facing the camera. Pick a tangent
        // basis; `select` avoids a degenerate cross when the normal ≈ ±X.
        let n = normalize(in.normal);
        let arb = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
        let t = normalize(cross(arb, n));
        let b = cross(n, t);
        world = in.center + corner.x * t + corner.y * b;
        normal = n;
    } else {
        // Cylindrical Z-up billboard basis toward the rendering camera
        // (fallback +X when degenerate). One instance buffer serves every
        // camera of the frame.
        var face = vec3<f32>(pv.camera_pos.x - in.center.x, pv.camera_pos.y - in.center.y, 0.0);
        if dot(face, face) < 1e-6 {
            face = vec3<f32>(1.0, 0.0, 0.0);
        } else {
            face = normalize(face);
        }
        let right = vec3<f32>(-face.y, face.x, 0.0);
        let up = vec3<f32>(0.0, 0.0, 1.0);
        world = in.center + corner.x * right + corner.y * up;
        // cross(right, up) = face, the camera-facing quad normal.
        normal = face;
    }
    var out: VsOut;
    // Camera-relative projection (engine convention, see
    // `mesh_clip_from_world`): view_proj maps camera-space offsets, not
    // absolute world positions.
    out.pos = pv.view_proj * vec4<f32>(world - pv.camera_pos.xyz, 1.0);
    out.uv = in.quad_uv;
    out.uv_rect = in.uv_rect;
    out.tint = in.tint;
    out.normal = normal;
    out.lit = in.lit;
    return out;
}

/// Scene lighting at quad normal `n`: flat ambient plus a Lambert sun term.
fn particle_light(n: vec3<f32>) -> vec3<f32> {
    var light = pv.ambient.rgb;
    let sun = pv.sun_dir;
    if (sun.w > 0.0) {
        light += vec3<f32>(sun.w) * max(dot(n, normalize(sun.xyz)), 0.0);
    }
    return light;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let uv = mix(in.uv_rect.xy, in.uv_rect.zw, in.uv);
    let tex = textureSample(u_tex, u_sampler, uv);
    if tex.a < 0.01 {
        discard;
    }
    // Bayer alpha cut: hard edge instead of soft alpha smear (no sorting).
    let screen = vec2<f32>(in.pos.xy);
    if !dither_keep(screen, tex.a * in.tint.a) {
        discard;
    }
    var rgb = tex.rgb * in.tint.rgb;
    if (in.lit > 0.5) {
        rgb *= particle_light(in.normal);
    }
    return vec4<f32>(rgb, 1.0);
}
