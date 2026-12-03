// HiZ depth pyramid build: fragment downsample passes for the primary
// camera's depth, run right after the depth prepass and before the mesh pass
// (`HizBuild`). The pyramid is ring-buffered across frames (the pipelined
// submit keeps two frames in flight): `cull_occlusion` of the same frame
// reads the slot built here, so occlusion tests the depth the prepass just
// wrote — no frame of latency.
//
// R32Float stores the maximum depth (farthest) per texel: a screen region
// occludes a box only where the pyramid is strictly nearer than the box's
// nearest depth everywhere that region covers the box. If every texel under
// the box's rectangle is nearer than the box, every pixel of that region is
// nearer than any point of the box — the occlusion verdict is exact, never
// drops visible geometry.
//
// Entry points (two render pipelines over one module):
// - `vs_main`: fullscreen triangle, three vertices, no buffers.
// - `fs_level0`: level 0 copies the depth-prepass depth 1:1
//   (`texture_depth_2d` load, no filtering).
// - `fs_down`: level L > 0 takes the exact maximum over the 2x2 texels of
//   level L-1 the destination texel covers (clamped loads).
//
// Level L dimensions follow the WebGPU mip chain `max(1, depth >> L)`. The
// per-level uniform carries level L-1's dimensions for the border clamp
// (`textureLoad` out of range returns 0 — the nearest depth — which under a
// maximum would be ignored, but the clamp keeps the block exact anyway).

struct UpperDims {
    dims: vec2<u32>,
    _pad: vec2<u32>,
};

@group(0) @binding(0) var src_depth: texture_depth_2d;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var<uniform> upper: UpperDims;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(corners[vi], 0.0, 1.0);
    return out;
}

/// Level 0: the depth texel, unfiltered.
@fragment
fn fs_level0(@builtin(position) frag: vec4<f32>) -> @location(0) f32 {
    return textureLoad(src_depth, vec2<i32>(frag.xy), 0i);
}

/// Level L > 0: exact maximum of the 2x2 texels the destination texel
/// covers. Exact 2x2 maxes keep a texel's depth equal to its own block's
/// farthest pixel, so the cull's tap rule stays sound: every tap texel
/// nearer than the box means every pixel the rectangle covers is nearer.
/// Cleared depth texels are 1.0 (far) and propagate as no-occluders; with
/// explicit `textureLoad`s there is no hardware quad to straddle a block,
/// and the clamped loads keep partial blocks exact (a missing neighbour is
/// simply far).
@fragment
fn fs_down(@builtin(position) frag: vec4<f32>) -> @location(0) f32 {
    let base = vec2<i32>(frag.xy) * 2;
    let lo = vec2<i32>(0i, 0i);
    let hi = vec2<i32>(upper.dims) - vec2<i32>(1i, 1i);
    var d = 0.0;
    for (var dy = 0; dy <= 1; dy = dy + 1) {
        for (var dx = 0; dx <= 1; dx = dx + 1) {
            let c = clamp(base + vec2<i32>(dx, dy), lo, hi);
            d = max(d, textureLoad(src_tex, c, 0i).x);
        }
    }
    return d;
}
