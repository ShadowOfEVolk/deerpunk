// Dynamic diffuse global illumination (DDGI, `r_ddgi 1`), step 3 of 3: the
// border fill.
//
// One thread per atlas texel. Inner card texels copy the blend pass's
// output into the persistent atlas (history slot) unchanged. The 1-texel
// borders of each card continue their card's octahedral face beyond its
// edge — the runtime bilinear sampling clamps its footprint into the card
// and reads them — so a border texel takes the value of the neighbour
// probe(s) across that edge, sampled at the edge-wrapped octahedral uv:
// crossing the u=0 edge maps (u, v) → (-u, 1 - v), and symmetrically for
// the other three edges. A corner texel (outside two edges) averages its
// two edge-adjacent neighbours. Edge probes at the grid boundary have no
// neighbour on that side; the index clamps onto the edge probe itself.
//
// After this pass the history slot holds the complete atlas (inner values
// blended this frame, borders from this frame's neighbour cards) that the
// mesh shaders sample and the next trace's infinite-bounce term reads.
//
// The card layout / octahedral mapping mirror `inc/ddgi.wgsl` — keep the
// two in sync.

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

@group(0) @binding(0) var scratch_irr: texture_2d<f32>;
@group(0) @binding(1) var scratch_dist: texture_2d<f32>;
@group(0) @binding(2) var hist_irr_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var hist_dist_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> u: DdgiUniform;

const DDGI_CARD: u32 = 10u;
const DDGI_FACE_F: f32 = 8.0;

/// Atlas texel origin of probe `ijk`'s card. Mirrors `inc/ddgi.wgsl`.
fn ddgi_card_origin(ijk: vec3<u32>) -> vec2<i32> {
    return vec2<i32>(
        i32(ijk.x * DDGI_CARD),
        i32((ijk.y + ijk.z * u.dims.y) * DDGI_CARD),
    );
}

/// Nearest inner texel of an octahedral uv (clamped into the face).
fn ddgi_face_texel(uv: vec2<f32>) -> vec2<i32> {
    return clamp(vec2<i32>(floor(uv * DDGI_FACE_F)), vec2<i32>(0), vec2<i32>(7));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_size = vec2<u32>(textureDimensions(hist_irr_out));
    if (any(gid.xy >= out_size)) {
        return;
    }
    let texel = vec2<i32>(gid.xy);
    let card = gid.xy / DDGI_CARD;
    let ct = gid.xy % DDGI_CARD;
    if (ct.x > 0u && ct.y > 0u && ct.x < DDGI_CARD - 1u && ct.y < DDGI_CARD - 1u) {
        textureStore(hist_irr_out, texel, textureLoad(scratch_irr, texel, 0));
        textureStore(hist_dist_out, texel, textureLoad(scratch_dist, texel, 0));
        return;
    }

    let dims = u.dims.xyz;
    let i = card.x;
    let j = card.y % dims.y;
    let k = card.y / dims.y;
    let probe_ijk = vec3<u32>(i, j, k);

    // Extended face coords: inner texel (-1..8 per axis) center, in oct
    // uv units. Outside [0,1] = beyond the card's octahedron edge.
    let ext = (vec2<f32>(vec2<u32>(ct.x, ct.y)) - 1.0 + 0.5) / DDGI_FACE_F;
    let mirror_x = ext.x < 0.0 || ext.x > 1.0;
    let mirror_y = ext.y < 0.0 || ext.y > 1.0;
    if (!mirror_x && !mirror_y) {
        // Textures store a 10x10 card; only the 1-texel ring and the inner
        // 8x8 exist, nothing else can reach here.
        textureStore(hist_irr_out, texel, textureLoad(scratch_irr, texel, 0));
        textureStore(hist_dist_out, texel, textureLoad(scratch_dist, texel, 0));
        return;
    }

    // Edge wraps of the octahedral map: crossing an edge mirrors both
    // coordinates (u, v) → (±(-u..2-u), 1 - v) for the x edges and
    // (1 - u, ±(-v..2-v)) for the y edges. Each neighbour is sampled at its
    // own single-edge wrap; a corner averages both.
    var fuv_x = ext;
    var fuv_y = ext;
    if (ext.x < 0.0) {
        fuv_x = vec2<f32>(-ext.x, 1.0 - ext.y);
    } else if (ext.x > 1.0) {
        fuv_x = vec2<f32>(2.0 - ext.x, 1.0 - ext.y);
    }
    if (ext.y < 0.0) {
        fuv_y = vec2<f32>(1.0 - ext.x, -ext.y);
    } else if (ext.y > 1.0) {
        fuv_y = vec2<f32>(1.0 - ext.x, 2.0 - ext.y);
    }

    var sum_irr = vec3<f32>(0.0);
    var sum_dist = vec2<f32>(0.0);
    var samples = 0.0;

    if (mirror_x) {
        let sx = select(-1i, 1i, ext.x > 1.0);
        let c = vec3<u32>(u32(clamp(i32(i) + sx, 0, i32(dims.x) - 1)), j, k);
        let base = ddgi_card_origin(c) + ddgi_face_texel(fuv_x) + vec2<i32>(1, 1);
        sum_irr += textureLoad(scratch_irr, base, 0).rgb;
        sum_dist += textureLoad(scratch_dist, base, 0).rg;
        samples += 1.0;
    }
    if (mirror_y) {
        let sy = select(-1i, 1i, ext.y > 1.0);
        let c = vec3<u32>(i, u32(clamp(i32(j) + sy, 0, i32(dims.y) - 1)), k);
        let base = ddgi_card_origin(c) + ddgi_face_texel(fuv_y) + vec2<i32>(1, 1);
        sum_irr += textureLoad(scratch_irr, base, 0).rgb;
        sum_dist += textureLoad(scratch_dist, base, 0).rg;
        samples += 1.0;
    }

    textureStore(hist_irr_out, texel, vec4<f32>(sum_irr / samples, 1.0));
    // rg = the neighbour texels' (mean distance, variance) averaged.
    textureStore(hist_dist_out, texel, vec4<f32>(sum_dist / samples, 0.0, 1.0));
}
