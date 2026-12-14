#@vertex none
// Engine built-in instanced particle shader (native particle pass).
// Drawn by `renderer/features/particles.rs`: one static corner quad
// (vertex-step) + one `GpuParticle` per instance (instance-step, 72-byte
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

// GPU light grid results (particle pass group 2, binding 0): one vec4
// (rgb + validity in a) per result slot. The instance carries the slot
// reserved for its spawn batch, so the lookup is one fetch per instance.
@group(2) @binding(0) var<storage, read> lightgrid_results: array<vec4<f32>>;

#include "internal://shaders/inc/dither.wgsl"

struct VsIn {
    // Static quad (vertex step).
    @location(0) corner: vec2<f32>,
    @location(1) quad_uv: vec2<f32>,
    // GpuParticle instance (instance step, stride 72).
    @location(2) center: vec3<f32>,
    @location(3) normal: vec3<f32>,
    @location(4) size: f32,
    @location(5) rot: f32,
    @location(6) uv_rect: vec4<f32>,
    @location(7) tint: vec4<f32>,
    // 1.0 = shade by scene sun/ambient; 0.0 = unlit (default).
    @location(8) lit: f32,
    // Light grid result slot reserved at the emitter on spawn (u32::MAX =
    // none). The shader fetches the result once per instance; validity 0
    // falls back to the scene ambient. Per-instance constant.
    @location(9) ambient_index: u32,
    // World displacement from the trail tail to the particle center. Non-zero
    // opts into a camera-facing streak (head at `center`, tail at
    // `center - trail`); zero keeps the ordinary billboard.
    @location(10) trail: vec3<f32>,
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
    @location(5) @interpolate(flat) ambient_index: u32,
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
    let view = pv.camera_pos.xyz - in.center;
    let side = cross(in.trail, view);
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
    } else if dot(side, side) > 1e-8 * dot(view, view) {
        // The texture defines the taper, with v=0 at the head. Motion directly
        // towards the eye has no projected trail and uses the regular billboard.
        normal = normalize(view);
        let right = normalize(side);
        let along = cross(normal, right);
        let uv = in.quad_uv;
        world = in.center - in.trail * uv.y
            + in.size * ((2.0 * uv.x - 1.0) * right + (1.0 - 2.0 * uv.y) * along);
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
    out.ambient_index = in.ambient_index;
    return out;
}

/// Scene lighting at quad normal `n`: ambient plus a Lambert sun term. The
/// ambient is the particle's spawn-time light grid result when valid, else
/// the scene ambient (a valid black grid stays black).
fn particle_light(n: vec3<f32>, index: u32) -> vec3<f32> {
    var light = pv.ambient.rgb;
    if (index != 0xFFFFFFFFu) {
        let grid = lightgrid_results[index];
        if (grid.a > 0.5) {
            light = grid.rgb;
        }
    }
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
        rgb *= particle_light(in.normal, in.ambient_index);
    }
    return vec4<f32>(rgb, 1.0);
}
