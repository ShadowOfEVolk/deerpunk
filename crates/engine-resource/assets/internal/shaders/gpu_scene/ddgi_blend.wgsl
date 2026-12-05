// Dynamic diffuse global illumination (DDGI, `r_ddgi 1`), step 2 of 3: the
// blend.
//
// One thread per atlas texel: the inner card texels lerp the persistent
// atlas (history slot) toward this frame's trace output with the
// `r_ddgi_hysteresis` factor, passing the traced values through the DDGI
// energy clamp first — energy more than 5% above the history is reduced
// smoothly instead of cut, so a legitimately brightening scene still
// arrives while firefly spikes from bad probe hits cannot explode it.
// Border texels store 0: the border pass overwrites them from the neighbour
// cards and copies the result into the history slot the mesh shaders sample
// (the trace and the runtime sampling read).
//
// The mean-distance card blends with the same hysteresis, no clamp.

// Mirrors `DdgiUniform` in `renderer/features/ddgi.rs` (and
// `inc/ddgi.wgsl`) — one shared uniform buffer.
struct DdgiUniform {
    camera_pos: vec4<f32>,
    origin: vec4<f32>,
    spacing: vec4<f32>,
    dims: vec4<u32>,
    counts: vec4<u32>,
    settings: vec4<f32>,
    screen: vec4<f32>,
    ambient: vec4<f32>,
    proj: mat4x4<f32>,
};

@group(0) @binding(0) var traced_irr: texture_2d<f32>;
@group(0) @binding(1) var traced_dist: texture_2d<f32>;
@group(0) @binding(2) var hist_irr: texture_2d<f32>;
@group(0) @binding(3) var hist_dist: texture_2d<f32>;
@group(0) @binding(4) var scratch_irr_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var scratch_dist_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var<uniform> u: DdgiUniform;

const DDGI_CARD: u32 = 10u;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_size = vec2<u32>(textureDimensions(scratch_irr_out));
    if (any(gid.xy >= out_size)) {
        return;
    }
    let texel = vec2<i32>(gid.xy);
    let ct = gid.xy % DDGI_CARD;
    if (ct.x == 0u || ct.y == 0u || ct.x == DDGI_CARD - 1u || ct.y == DDGI_CARD - 1u) {
        textureStore(scratch_irr_out, texel, vec4<f32>(0.0));
        textureStore(scratch_dist_out, texel, vec4<f32>(0.0));
        return;
    }

    let alpha = clamp(1.0 - u.settings.x, 0.0, 1.0);

    let prev_irr = textureLoad(hist_irr, texel, 0);
    let raw_irr = textureLoad(traced_irr, texel, 0);
    // DDGI energy clamp: at most 5% growth per frame comes through fully,
    // larger excess is damped proportionally to its share.
    let max_prev = max(prev_irr, vec4<f32>(0.0)) * 1.05 + vec4<f32>(0.0001);
    let excess = max(raw_irr - max_prev, vec4<f32>(0.0));
    let excess_sum = excess.r + excess.g + excess.b;
    var irradiance = raw_irr;
    if (excess_sum > 0.0) {
        irradiance = raw_irr - excess * (excess_sum / (excess_sum + 1.0));
    }
    textureStore(scratch_irr_out, texel, mix(prev_irr, irradiance, vec4<f32>(alpha)));

    let prev_dist = textureLoad(hist_dist, texel, 0);
    let raw_dist = textureLoad(traced_dist, texel, 0);
    textureStore(scratch_dist_out, texel, mix(prev_dist, raw_dist, vec4<f32>(alpha)));
}
