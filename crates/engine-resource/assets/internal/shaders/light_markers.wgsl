// Engine built-in light source marker shader (`r_show_light_sources 1`).
// Drawn by `renderer/features/light_markers.rs`: one screen-facing quad per
// scene point light, after tone mapping and before the UI, with no depth test
// so sources behind walls stay visible. Instances are world-space centers +
// fill colors (instance-step vertices); the quad corners come from
// `vertex_index`. Pipeline state is owned by the pass: premultiplied-alpha
// blending, no depth attachment.

struct MarkerGlobals {
    // Camera-relative projection convention (`mesh_clip_from_world`): maps
    // camera-space offsets, not absolute world positions.
    view_proj: mat4x4<f32>,
    // xyz = drawing camera's world eye, w = marker radius in output pixels.
    camera_pos: vec4<f32>,
    // xy = output size in pixels (radius converts to NDC against it), zw unused.
    screen: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: MarkerGlobals;

struct VsIn {
    @location(0) center: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) local: vec2<f32>,
};

const CORNERS: array<vec2<f32>, 4> = array<vec2<f32>, 4>(
    vec2(-1.0, -1.0),
    vec2(1.0, -1.0),
    vec2(-1.0, 1.0),
    vec2(1.0, 1.0),
);

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, in: VsIn) -> VsOut {
    var out: VsOut;
    let corner = CORNERS[vi];
    let clip = g.view_proj * vec4<f32>(in.center - g.camera_pos.xyz, 1.0);
    if clip.w <= 0.0 {
        // Behind the camera (or degenerate w): collapse to a zero-area quad
        // so nothing rasterizes instead of mirroring the marker.
        out.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        out.color = vec4<f32>(0.0);
        out.local = vec2<f32>(0.0);
        return out;
    }
    let ndc = clip.xy / clip.w;
    // Constant on-screen radius: pixels scale with the output height, and the
    // x offset is divided by width so the disc stays circular on wide outputs.
    let rx = g.camera_pos.w * 2.0 / g.screen.x;
    let ry = g.camera_pos.w * 2.0 / g.screen.y;
    out.pos = vec4<f32>(ndc + corner * vec2<f32>(rx, ry), clip.z / clip.w, 1.0);
    out.color = in.color;
    out.local = corner;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Bright fill disc with a dark outline ring, so the marker reads on both
    // bright and dark backgrounds. Premultiplied output (pass blend state).
    let d = length(in.local);
    let aa = max(fwidth(d), 1e-4);
    let fill_edge = 0.58;
    let ring_outer = 0.92;
    let fill = 1.0 - smoothstep(fill_edge - aa, fill_edge + aa, d);
    let ring = smoothstep(fill_edge - aa, fill_edge + aa, d)
        * (1.0 - smoothstep(ring_outer - aa, ring_outer + aa, d));
    let alpha = clamp(fill + ring, 0.0, 1.0);
    let dark = vec3<f32>(0.03, 0.03, 0.04);
    let rgb = mix(in.color.rgb, dark, ring);
    return vec4<f32>(rgb * alpha, alpha);
}
