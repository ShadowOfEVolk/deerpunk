// One-shot near-only depth-of-field preblur for camera-texture captures
// (`cam_pass::CAPTURE_NEAR_DOF`): blurs only pixels whose view distance is
// under `NEAR_END`, reconstructed from the camera's own depth buffer via the
// inverse view-projection — the far room stays sharp. Runs on capture frames
// only, right before the tonemap capture; never on a live frame.

@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var hdr_sampler: sampler;
@group(0) @binding(2) var depth_tex: texture_depth_2d;
@group(0) @binding(3) var<uniform> dof: DofGlobals;

struct DofGlobals {
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    screen: vec2<f32>,
}

// View distance (world units) where the blur fades out; near up to this
// softens, everything farther stays sharp.
const NEAR_END: f32 = 40.0;
// Blur radius in pixels at zero distance.
const MAX_RADIUS: f32 = 3.0;
// A tap landing on geometry much farther than the center pixel is dropped
// from the average, so a blurred near foreground does not smear into the
// sharp background behind it; nearer taps are kept.
const FAR_GUARD: f32 = 6.0;

fn view_distance(uv: vec2<f32>) -> f32 {
    let coords = clamp(
        vec2<i32>(uv * dof.screen),
        vec2<i32>(0),
        vec2<i32>(dof.screen) - vec2<i32>(1),
    );
    let depth = textureLoad(depth_tex, coords, 0);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let world = dof.inv_view_proj * ndc;
    return distance(world.xyz / world.w, dof.camera_pos.xyz);
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    return vec4<f32>(pos[vid], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag_coord: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = frag_coord.xy / dof.screen;
    let nearness = clamp(1.0 - view_distance(uv) / NEAR_END, 0.0, 1.0);
    let radius_px = MAX_RADIUS * nearness;
    // All taps sample unconditionally (textureSample must stay in uniform
    // control flow): at nearness 0 every tap lands on the pixel itself and
    // the average reproduces the input exactly.
    let center = textureSample(hdr_tex, hdr_sampler, uv).rgb;
    var sum = center;
    var weight = 1.0;
    let center_d = view_distance(uv);
    for (var i = 0; i < 8; i += 1) {
        let angle = f32(i) * (3.14159265 / 4.0);
        let offset = vec2<f32>(cos(angle), sin(angle)) * radius_px / dof.screen;
        let tap_uv = uv + offset;
        // The far-guard mask stays arithmetic: textureSample below is kept
        // outside any non-uniform control flow (WGSL uniformity analysis).
        let guard = select(0.0, 1.0, view_distance(tap_uv) <= center_d + FAR_GUARD);
        sum += textureSample(hdr_tex, hdr_sampler, tap_uv).rgb * guard;
        weight += guard;
    }
    return vec4<f32>(sum / weight, textureSample(hdr_tex, hdr_sampler, uv).a);
}
